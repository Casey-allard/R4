// Transfer-Gate-0A (TG0-A): Pure CUDA C++17 Readout Oracle & FWHT Hidden-State Trajectory Dump.
// Law 8: Zero Python. Does NOT modify frozen UORQ40 container or uor_q40_qat_train.cu.
//
// Captures FWHT-rotated 2048-dim hidden states from frozen UORQ40 (e5_polish512_step256)
// at 11 macro-boundaries (L=0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40) on strictly disjoint
// cal (~16,384 pred tok, offset=0) and val (4,424 pred tok, offset=654250223), then evaluates:
//   - A1: 248,320-vocab ref val_nll (~2.4415) & 32,768-prefix FP32 ceiling + FWHT invariance check
//   - A2: PCA vs exact logit-weighted SVD (WSVD) at roDim in {2048, 512, 256} (FP32 & R4 Z/256Z ternary)
//   - A3: Exact 256-cell CSR readout (topk in {2, 4, 8}): weight-only vs cal-aligned centroids
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_tg0a_readout_oracle.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/uor_tg0a_readout_oracle

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

#include <cusolverDn.h>
#include <sys/stat.h>

namespace tg0a {

static constexpr int V32 = 32768;
static constexpr int N_BOUND = 11; // L=0,4,8,12,16,20,24,28,32,36,40
static constexpr int NC = 256;

static std::vector<std::vector<int>> load_seqs_range(
    const std::string& data_path,
    uint64_t offset,
    size_t n_eval,
    size_t seq_len
) {
    std::ifstream ifs(data_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open data: " + data_path);
    uint8_t hdr[64];
    ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t total_tok = 0;
    std::memcpy(&total_tok, hdr + 8, 8);
    if (offset >= total_tok) throw std::runtime_error("offset >= total_tok");
    size_t read_n = size_t(std::min<uint64_t>(total_tok - offset, uint64_t(n_eval * 2)));
    ifs.seekg(int64_t(64 + offset * 2));
    std::vector<uint16_t> raw(read_n);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(read_n * 2));
    std::vector<std::vector<int>> seqs;
    size_t pos = 0, collected = 0;
    while (pos < raw.size() && collected < n_eval) {
        while (pos < raw.size() && raw[pos] >= 32764) pos++;
        std::vector<int> s;
        while (pos < raw.size() && raw[pos] < 32764 && s.size() < seq_len) {
            s.push_back(int(raw[pos]));
            pos++;
        }
        if (s.size() >= 32) {
            collected += s.size() - 1;
            seqs.push_back(std::move(s));
        }
    }
    return seqs;
}

__global__ void k_f32_to_f16(const float* src, __half* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Multiply eigenvector matrix columns U[D, D] (col-major) by diag(f(lam)): dst[i, j] = U[i, j] * w[j]
__global__ void k_scale_cols_f32(const float* U, const float* w, float* dst, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(D) * D;
    if (idx < tot) {
        int col = int(idx / D);
        dst[idx] = U[idx] * w[col];
    }
}

// Row-wise AbsMean ternary quantization {-1, 0, +1} -> float dequantized W_q[rows, cols] + float scale[rows]
__global__ void k_quant_ternary_rows_f32(const float* W, float* Wq, float* scales, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* wr = W + size_t(r) * cols;
    float* wqr = Wq + size_t(r) * cols;
    __shared__ float ssum[256];
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += fabsf(wr[c]);
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float gamma = ssum[0] / float(cols);
    float inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    // Refine least-squares scale over non-zero ternary support (exact AbsMean + optimal projection)
    float num = 0.0f, den = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        float q = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        num += q * wr[c];
        den += q * q;
    }
    ssum[threadIdx.x] = num;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float tot_num = ssum[0];
    __syncthreads();
    ssum[threadIdx.x] = den;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float sc = (ssum[0] > 0.0f) ? (tot_num / ssum[0]) : 0.0f;
    if (threadIdx.x == 0) scales[r] = sc;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        float q = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        wqr[c] = q; // exact integer {-1, 0, +1} stored as float for fast cublas check
    }
}

// Centered-RMS Z/256Z int8 activation quantization (matching uor-r4-core: subtract mean, scale RMS->64, clamp [-127,127])
__global__ void k_quant_z256_act_rows(const float* X, float* Xq, float* x_scales, int rows, int cols, float target_rms) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float* xqr = Xq + size_t(r) * cols;
    __shared__ float ssum[256];
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += xr[c];
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float mean = ssum[0] / float(cols);
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = xr[c] - mean;
        s2 += d * d;
    }
    ssum[threadIdx.x] = s2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float rms = sqrtf(ssum[0] / float(cols) + 1e-12f);
    float sc = target_rms / rms;
    if (threadIdx.x == 0) x_scales[r] = rms / target_rms;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float q = nearbyintf((xr[c] - mean) * sc);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        xqr[c] = q;
    }
}

__global__ void k_apply_row_col_scales(float* Y, const float* row_sc, const float* col_sc, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * cols;
    if (idx < tot) {
        int r = int(idx / cols);
        int c = int(idx % cols);
        Y[idx] *= row_sc[r] * col_sc[c];
    }
}

__global__ void k_normalize_rows_f32(const float* X, float* Y, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float* yr = Y + size_t(r) * cols;
    __shared__ float ssum[256];
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s2 += xr[c] * xr[c];
    ssum[threadIdx.x] = s2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float inv = 1.0f / sqrtf(ssum[0] + 1e-12f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] * inv;
}

__global__ void k_argmax_rows_f32(const float* X, int* out, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    int bi = 0; float bv = xr[0];
    for (int c = 1; c < cols; ++c) {
        if (xr[c] > bv) { bv = xr[c]; bi = c; }
    }
    out[r] = bi;
}

struct Metrics {
    double nll = 0.0;
    double top1 = 0.0;
    double top5 = 0.0;
    double cell_recall = 100.0;
    double avg_cands = 0.0;
    double hit_nll = 0.0;
};

static Metrics score_logits_dense(const float* h_lg, int N, int V, const int* tgts) {
    double sum_nll = 0.0; int n1 = 0, n5 = 0;
    for (int r = 0; r < N; ++r) {
        const float* row = h_lg + size_t(r) * V;
        int tgt = tgts[r];
        float mx = -1e30f; int bi = 0;
        for (int i = 0; i < V; ++i) if (row[i] > mx) { mx = row[i]; bi = i; }
        double se = 0.0; float tv = row[tgt]; int gt = 0;
        for (int i = 0; i < V; ++i) {
            se += std::exp(double(row[i] - mx));
            if (row[i] > tv) gt++;
        }
        sum_nll += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
        if (bi == tgt) n1++;
        if (gt < 5) n5++;
    }
    Metrics m;
    m.nll = sum_nll / std::max(1, N);
    m.hit_nll = m.nll;
    m.top1 = 100.0 * n1 / std::max(1, N);
    m.top5 = 100.0 * n5 / std::max(1, N);
    m.avg_cands = double(V);
    return m;
}

static Metrics score_logits_csr(
    const float* h_lg, const float* h_cscores, int N, int V,
    const int* tgts, int topk,
    const std::vector<int>& row_cell,
    const std::vector<int>& cell_off,
    const std::vector<int>& cell_rows
) {
    double sum_nll = 0.0, sum_hit_nll = 0.0;
    int n1 = 0, n5 = 0, hits = 0; uint64_t sum_c = 0;
    for (int r = 0; r < N; ++r) {
        const float* cs = h_cscores + size_t(r) * NC;
        uint8_t chosen[NC] = {};
        int topc[32]; int kc = std::min(32, std::max(1, topk));
        for (int k = 0; k < kc; ++k) {
            int bi = -1; float bv = -1e30f;
            for (int c = 0; c < NC; ++c) if (!chosen[c] && cs[c] > bv) { bv = cs[c]; bi = c; }
            chosen[bi] = 1; topc[k] = bi;
        }
        const float* row = h_lg + size_t(r) * V;
        int tgt = tgts[r];
        bool hit = (chosen[row_cell[tgt]] != 0);
        float mx = -1e30f; int bi = 0; int cands = 0;
        for (int k = 0; k < kc; ++k) {
            int c = topc[k];
            cands += (cell_off[c + 1] - cell_off[c]);
            for (int p = cell_off[c]; p < cell_off[c + 1]; ++p) {
                int v = cell_rows[p];
                float lv = row[v];
                if (lv > mx) { mx = lv; bi = v; }
            }
        }
        sum_c += uint64_t(cands);
        double se = 0.0; float tv = hit ? row[tgt] : -30.0f; int gt = 0;
        for (int k = 0; k < kc; ++k) {
            int c = topc[k];
            for (int p = cell_off[c]; p < cell_off[c + 1]; ++p) {
                int v = cell_rows[p];
                float lv = row[v];
                se += std::exp(double(lv - mx));
                if (lv > tv) gt++;
            }
        }
        if (hit) {
            double nll = double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            sum_nll += nll; sum_hit_nll += nll; hits++;
            if (bi == tgt) n1++;
            if (gt < 5) n5++;
        } else {
            sum_nll += double(mx) + std::log(std::max(se, 1e-300)) - double(-30.0);
        }
    }
    Metrics m;
    m.nll = sum_nll / std::max(1, N);
    m.hit_nll = (hits > 0) ? (sum_hit_nll / hits) : m.nll;
    m.top1 = 100.0 * n1 / std::max(1, N);
    m.top5 = 100.0 * n5 / std::max(1, N);
    m.cell_recall = 100.0 * hits / std::max(1, N);
    m.avg_cands = double(sum_c) / std::max(1, N);
    return m;
}

static uint64_t csr_stage2_bytes(int ro_dim, int topk) {
    uint64_t row_bytes = 2ULL * ((uint64_t(ro_dim) + 63ULL) / 64ULL) * 8ULL + 2ULL;
    return uint64_t(topk) * uint64_t(V32 / NC) * row_bytes;
}

// Capture FWHT-rotated hidden states at 11 macro boundaries + optional full-vocab val_nll check
struct CaptureResult {
    int N = 0;
    std::vector<int> inp_toks;
    std::vector<int> tgt_toks;
    std::vector<__half> h_fwht; // [N_BOUND, N, D_MODEL]
    Metrics full_248k;
    Metrics v32_fp32;
};

static CaptureResult capture_fwht_trajectories(
    QatModel& M,
    const std::vector<std::vector<int>>& seqs,
    bool score_val
) {
    CaptureResult out;
    size_t N_tot = 0;
    for (const auto& s : seqs) if (s.size() >= 2) N_tot += s.size() - 1;
    out.N = int(N_tot);
    out.inp_toks.reserve(N_tot);
    out.tgt_toks.reserve(N_tot);
    out.h_fwht.resize(size_t(N_BOUND) * N_tot * D_MODEL);

    constexpr int MAX_S = 512;
    constexpr int LOG_CHUNK = 16384;
    int* d_toks = nullptr; float *d_res = nullptr, *d_xn = nullptr, *d_ir = nullptr, *d_li = nullptr, *d_lo = nullptr, *d_inj = nullptr, *d_gate = nullptr, *d_cur = nullptr, *d_cur_h = nullptr;
    float *d_qkvz = nullptr, *d_ba = nullptr, *d_ps = nullptr, *d_qkvs = nullptr, *d_qn = nullptr, *d_kn = nullptr, *d_l2ir = nullptr, *d_ao = nullptr, *d_ri = nullptr, *d_bo = nullptr;
    float *d_qfull = nullptr, *d_kcur = nullptr, *d_vcur = nullptr, *d_qu = nullptr, *d_qw = nullptr;
    uint8_t *d_qi = nullptr, *d_ki = nullptr; float *d_qg = nullptr, *d_kg = nullptr;
    float *d_rl = nullptr, *d_sw = nullptr, *d_eg = nullptr, *d_eu = nullptr, *d_eh = nullptr, *d_eh_f = nullptr, *d_ed = nullptr, *d_moe = nullptr;
    float *d_sg = nullptr, *d_su = nullptr, *d_sh = nullptr, *d_sd = nullptr, *d_sdot = nullptr, *d_ssig = nullptr;
    float *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_v = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_g = nullptr, *d_ple_ng = nullptr, *d_ple_sd = nullptr, *d_ple_sg = nullptr, *d_ple_ps = nullptr;
    int *d_st = nullptr, *d_se = nullptr, *d_perm = nullptr, *d_active_exp = nullptr;
    __half *d_moe_w16_g = nullptr, *d_moe_w16_u = nullptr, *d_moe_w16_d = nullptr, *d_x_perm = nullptr, *d_x16 = nullptr, *d_h16_tmp = nullptr;
    float *d_y_perm = nullptr, *d_lg = nullptr;

    CK(cudaMalloc(&d_toks, MAX_S * 4));
    CK(cudaMalloc(&d_res, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_xn, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_ir, size_t(MAX_S) * HC_MULT * 4));
    CK(cudaMalloc(&d_li, size_t(MAX_S) * (HC_LR + HC_MULT) * 4));
    CK(cudaMalloc(&d_lo, size_t(MAX_S) * HC_LR * 4));
    CK(cudaMalloc(&d_inj, size_t(MAX_S) * HC_MULT * 4));
    CK(cudaMalloc(&d_gate, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_cur, size_t(MAX_S) * D_MODEL * 4));
    CK(cudaMalloc(&d_cur_h, size_t(MAX_S) * D_MODEL * 4));
    CK(cudaMalloc(&d_h16_tmp, size_t(MAX_S) * D_MODEL * 2));
    CK(cudaMalloc(&d_qkvz, size_t(MAX_S) * (QKV_C + SSM_INNER) * 4));
    CK(cudaMalloc(&d_ba, size_t(MAX_S) * (2 * SSM_DT) * 4));
    CK(cudaMalloc(&d_ps, size_t(MAX_S) * QKV_C * 4));
    CK(cudaMalloc(&d_qkvs, size_t(MAX_S) * QKV_C * 4));
    CK(cudaMalloc(&d_qn, size_t(MAX_S) * std::max(SSM_GRP * SSM_STATE, N_HEAD * HEAD_DIM) * 4));
    CK(cudaMalloc(&d_kn, size_t(MAX_S) * std::max(SSM_GRP * SSM_STATE, N_HEAD_KV * HEAD_DIM) * 4));
    CK(cudaMalloc(&d_l2ir, size_t(MAX_S) * 2 * SSM_GRP * 4));
    CK(cudaMalloc(&d_ao, size_t(MAX_S) * SSM_INNER * 4));
    CK(cudaMalloc(&d_ri, size_t(MAX_S) * SSM_DT * 4));
    CK(cudaMalloc(&d_bo, size_t(MAX_S) * D_MODEL * 4));
    CK(cudaMalloc(&d_qfull, size_t(MAX_S) * N_HEAD * HEAD_DIM * 2 * 4));
    CK(cudaMalloc(&d_kcur, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM * 4));
    CK(cudaMalloc(&d_vcur, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM * 4));
    CK(cudaMalloc(&d_qu, size_t(MAX_S) * N_HEAD * MAX_S * 4));
    CK(cudaMalloc(&d_qw, size_t(MAX_S) * N_HEAD * MAX_S * 4));
    CK(cudaMalloc(&d_qi, size_t(MAX_S) * N_HEAD * (HEAD_DIM / 4)));
    CK(cudaMalloc(&d_ki, size_t(MAX_S) * N_HEAD_KV * (HEAD_DIM / 4)));
    CK(cudaMalloc(&d_qg, size_t(MAX_S) * N_HEAD * (HEAD_DIM / 4) * 4));
    CK(cudaMalloc(&d_kg, size_t(MAX_S) * N_HEAD_KV * (HEAD_DIM / 4) * 4));
    CK(cudaMalloc(&d_rl, size_t(MAX_S) * N_EXP * 4));
    CK(cudaMalloc(&d_st, size_t(MAX_S) * TOP_K * 4));
    CK(cudaMalloc(&d_se, size_t(MAX_S) * TOP_K * 4));
    CK(cudaMalloc(&d_sw, size_t(MAX_S) * TOP_K * 4));
    CK(cudaMalloc(&d_perm, size_t(MAX_S) * TOP_K * 4));
    CK(cudaMalloc(&d_active_exp, N_EXP * 4));
    CK(cudaMalloc(&d_eg, size_t(MAX_S) * TOP_K * FF_EXP * 4));
    CK(cudaMalloc(&d_eu, size_t(MAX_S) * TOP_K * FF_EXP * 4));
    CK(cudaMalloc(&d_eh, size_t(MAX_S) * TOP_K * FF_EXP * 4));
    CK(cudaMalloc(&d_eh_f, size_t(MAX_S) * TOP_K * FF_EXP * 4));
    CK(cudaMalloc(&d_ed, size_t(MAX_S) * TOP_K * D_MODEL * 4));
    CK(cudaMalloc(&d_moe, size_t(MAX_S) * D_MODEL * 4));
    CK(cudaMalloc(&d_moe_w16_g, size_t(N_EXP) * FF_EXP * D_MODEL * 2));
    CK(cudaMalloc(&d_moe_w16_u, size_t(N_EXP) * FF_EXP * D_MODEL * 2));
    CK(cudaMalloc(&d_moe_w16_d, size_t(N_EXP) * D_MODEL * FF_EXP * 2));
    CK(cudaMalloc(&d_x_perm, size_t(MAX_S) * TOP_K * D_MODEL * 2));
    CK(cudaMalloc(&d_y_perm, size_t(MAX_S) * TOP_K * D_MODEL * 4));
    CK(cudaMalloc(&d_sg, size_t(MAX_S) * FF_SHEXP * 4));
    CK(cudaMalloc(&d_su, size_t(MAX_S) * FF_SHEXP * 4));
    CK(cudaMalloc(&d_sh, size_t(MAX_S) * FF_SHEXP * 4));
    CK(cudaMalloc(&d_sd, size_t(MAX_S) * D_MODEL * 4));
    CK(cudaMalloc(&d_sdot, size_t(MAX_S) * 4));
    CK(cudaMalloc(&d_ssig, size_t(MAX_S) * 4));
    CK(cudaMalloc(&d_ple_emb, size_t(MAX_S) * PLE_EMB_DIM * 4));
    CK(cudaMalloc(&d_ple_k, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_ple_v, size_t(MAX_S) * D_MODEL * 4));
    CK(cudaMalloc(&d_ple_kn, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_ple_qn, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_ple_g, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_ple_ng, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_ple_sd, size_t(MAX_S) * HC_MULT * 4));
    CK(cudaMalloc(&d_ple_sg, size_t(MAX_S) * HC_MULT * 4));
    CK(cudaMalloc(&d_ple_ps, size_t(MAX_S) * HC_DIM * 4));
    CK(cudaMalloc(&d_x16, size_t(MAX_S) * LOG_CHUNK * 2));
    CK(cudaMalloc(&d_lg, size_t(MAX_S) * LOG_CHUNK * 4));

    std::vector<int> h_se, h_perm; int h_off[257] = {}, h_active[256] = {};
    double sum_nll_248 = 0.0, sum_nll_32 = 0.0;
    int n1_248 = 0, n5_248 = 0, n1_32 = 0, n5_32 = 0, row_cur = 0;

    auto store_bound = [&](int bi, int np) {
        k_fwht_batch<<<np, 256, D_MODEL * 4>>>(d_cur, M.d_s2048, d_cur_h, np, D_MODEL, 1);
        k_f32_to_f16<<<(size_t(np) * D_MODEL + 255) / 256, 256>>>(d_cur_h, d_h16_tmp, size_t(np) * D_MODEL);
        size_t dst_off = (size_t(bi) * N_tot + size_t(row_cur)) * D_MODEL;
        CK(cudaMemcpy(out.h_fwht.data() + dst_off, d_h16_tmp, size_t(np) * D_MODEL * 2, cudaMemcpyDeviceToHost));
    };

    for (const auto& seq : seqs) {
        int S = int(seq.size()), T = S, np = S - 1;
        if (np <= 0) continue;
        for (int r = 0; r < np; ++r) {
            out.inp_toks.push_back(seq[r]);
            out.tgt_toks.push_back(seq[r + 1]);
        }
        CK(cudaMemcpy(d_toks, seq.data(), size_t(T) * 4, cudaMemcpyHostToDevice));
        k_decode_emb_tokens<<<T, 256>>>(M.d_emb_bytes, M.emb_hot_rows, d_toks, T, D_MODEL, d_cur);
        k_replicate_hc<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_cur, d_res, T, D_MODEL, HC_MULT);
        store_bound(0, np); // L=0 pre-layer-0

        std::vector<float> ple_emb_h;
        M.decode_ple_batch(seq.data(), S, ple_emb_h);
        CK(cudaMemcpy(d_ple_emb, ple_emb_h.data(), ple_emb_h.size() * 4, cudaMemcpyHostToDevice));

        for (int il = 0; il < N_LAYER; ++il) {
            char pfx[32]; snprintf(pfx, sizeof(pfx), "blk.%d.", il);
            std::string p(pfx);
            if (il == PLE_LAYER) {
                gemm_f32(M.cub, d_ple_emb, M.P(p + "ple_key.weight").w, d_ple_k, T, HC_DIM, PLE_EMB_DIM);
                gemm_f32(M.cub, d_ple_emb, M.P(p + "ple_value.weight").w, d_ple_v, T, D_MODEL, PLE_EMB_DIM);
                k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_ple_k, M.P(p + "ple_norm_key.weight").w, d_ple_kn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
                k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_res, M.P(p + "ple_norm_query.weight").w, d_ple_qn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
                k_ple_gate_fwd<<<T * HC_MULT, 256>>>(d_ple_kn, d_ple_qn, d_ple_v, d_ple_g, d_ple_sd, d_ple_sg, T, HC_MULT, D_MODEL);
                k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_ple_g, M.P(p + "ple_norm_conv.weight").w, d_ple_ng, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
                k_add_inplace<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_res, d_ple_g, size_t(T) * HC_DIM);
                k_ple_conv_fwd<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_ple_ng, M.P(p + "ple_conv1d.weight").w, d_res, d_ple_ps, T, S, HC_DIM, PLE_CONV, PLE_NGRAM);
            }
            k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_res, M.F32(p + "hc_attn_norm.weight"), d_xn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
            gemm_f32_xf16(M.cub, d_xn, M.F(p + "hc_attn_down_inject.weight"), d_x16, d_li, T, HC_LR + HC_MULT, HC_DIM);
            k_silu_div_hc_fwd<<<(T * (HC_LR + HC_MULT) + 255) / 256, 256>>>(d_li, d_lo, d_inj, T, HC_LR, HC_MULT);
            gemm_f32_xf16(M.cub, d_lo, M.F(p + "hc_attn_up.weight"), d_x16, d_gate, T, HC_DIM, HC_LR);
            k_hc_gate_mean_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_xn, d_gate, d_cur, T, D_MODEL, HC_MULT);
            if (il >= 4 && (il % 4 == 0)) store_bound(il / 4, np); // L=4,8,...,36

            if (il % 4 != 3) {
                gemm_f32_xf16(M.cub, d_cur, M.F(p + "attn_qkv_gate.weight"), d_x16, d_qkvz, T, QKV_C + SSM_INNER, D_MODEL);
                gemm_f32_xf16(M.cub, d_cur, M.F(p + "ssm_beta_alpha.weight"), d_x16, d_ba, T, SSM_DT * 2, D_MODEL);
                CK(cudaMemcpy2D(d_ps, QKV_C * 4, d_qkvz, (QKV_C + SSM_INNER) * 4, QKV_C * 4, T, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy2D(d_ao, SSM_INNER * 4, d_qkvz + QKV_C, (QKV_C + SSM_INNER) * 4, SSM_INNER * 4, T, cudaMemcpyDeviceToDevice));
                k_ssm_conv_fwd<<<(size_t(T) * QKV_C + 255) / 256, 256>>>(d_ps, M.F32(p + "ssm_conv1d.weight"), d_qkvs, d_qkvz, T, S, QKV_C, SSM_CONV);
                k_l2norm_strided_fwd<<<T * SSM_GRP, 128>>>(d_qkvs, QKV_C, d_qn, d_l2ir, T, SSM_GRP, SSM_STATE, RMS_EPS);
                k_l2norm_strided_fwd<<<T * SSM_GRP, 128>>>(d_qkvs + SSM_GRP * SSM_STATE, QKV_C, d_kn, d_l2ir + T * SSM_GRP, T, SSM_GRP, SSM_STATE, RMS_EPS);
                k_deltanet_fwd<<<dim3(SSM_DT, 1), SSM_STATE, SSM_STATE * 3 * 4>>>(
                    d_qn, d_kn, d_qkvs, d_ba, d_ao, M.F32(p + "ssm_a"), M.F32(p + "ssm_dt.bias"), M.F32(p + "ssm_norm.weight"),
                    nullptr, d_ao, d_ri, S, SSM_GRP, SSM_DT, SSM_STATE, QKV_C, RMS_EPS);
                gemm_f32_xf16(M.cub, d_ao, M.F(p + "ssm_out.weight"), d_x16, d_bo, T, D_MODEL, SSM_INNER);
            } else {
                gemm_f32_xf16(M.cub, d_cur, M.F(p + "attn_q.weight"), d_x16, d_qfull, T, N_HEAD * HEAD_DIM * 2, D_MODEL);
                gemm_f32_xf16(M.cub, d_cur, M.F(p + "attn_k.weight"), d_x16, d_kcur, T, N_HEAD_KV * HEAD_DIM, D_MODEL);
                gemm_f32_xf16(M.cub, d_cur, M.F(p + "attn_v.weight"), d_x16, d_vcur, T, N_HEAD_KV * HEAD_DIM, D_MODEL);
                k_qsa_norm_rope_fwd<<<T * (N_HEAD + N_HEAD_KV), 256>>>(
                    d_qfull, d_kcur, M.F32(p + "attn_q_norm.weight"), M.F32(p + "attn_k_norm.weight"),
                    M.d_rope_cos, M.d_rope_sin, d_qn, d_gate, d_kn, d_l2ir, d_l2ir + T * N_HEAD,
                    d_qi, d_qg, d_ki, d_kg, T, S, N_HEAD, N_HEAD_KV, HEAD_DIM, ROPE_DIM, RMS_EPS);
                k_qsa_ratpoly16_fwd<<<T * N_HEAD, 128, S * 3 * 4>>>(
                    d_qn, d_kn, d_vcur, d_gate, d_qi, d_qg, d_ki, d_kg,
                    M.P(p + "attn_s3_class.weight").w, d_ao, d_qu, d_qw, T, S, N_HEAD, N_HEAD_KV, HEAD_DIM);
                gemm_f32_xf16(M.cub, d_ao, M.F(p + "attn_output.weight"), d_x16, d_bo, T, D_MODEL, N_HEAD * HEAD_DIM);
            }
            k_hc_combine_fwd<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_res, d_bo, d_inj, T, D_MODEL, HC_MULT);

            k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_res, M.P(p + "hc_ffn_norm.weight").w, d_xn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
            gemm_f32_xf16(M.cub, d_xn, M.F(p + "hc_ffn_down_inject.weight"), d_x16, d_li, T, HC_LR + HC_MULT, HC_DIM);
            k_silu_div_hc_fwd<<<(T * (HC_LR + HC_MULT) + 255) / 256, 256>>>(d_li, d_lo, d_inj, T, HC_LR, HC_MULT);
            gemm_f32_xf16(M.cub, d_lo, M.F(p + "hc_ffn_up.weight"), d_x16, d_gate, T, HC_DIM, HC_LR);
            k_hc_gate_mean_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_xn, d_gate, d_cur, T, D_MODEL, HC_MULT);

            gemm_f32(M.cub, d_cur, M.P(p + "ffn_gate_inp.weight").w, d_rl, T, N_EXP, D_MODEL);
            k_router_topk_fwd<<<T, 1>>>(d_rl, d_st, d_se, d_sw, T, N_EXP, TOP_K);
            k_fwht_batch<<<T, 256, D_MODEL * 4>>>(d_cur, M.d_s2048, d_cur_h, T, D_MODEL, 1);
            const auto& ML = M.moe[il];
            int n_sl = T * TOP_K;
            build_expert_buckets(d_se, n_sl, h_se, h_perm, h_off, h_active, d_perm, d_active_exp);
            k_dequant_moe_mat_f16<<<dim3((FF_EXP + 127) / 128, N_EXP), 128>>>(ML.d_bytes, ML.kind, 0, ML.exp_stride, M.d_smul, ML.s_off_g, d_active_exp, D_MODEL, FF_EXP, d_moe_w16_g);
            k_dequant_moe_mat_f16<<<dim3((FF_EXP + 127) / 128, N_EXP), 128>>>(ML.d_bytes, ML.kind, ML.gate_stride, ML.exp_stride, M.d_smul, ML.s_off_u, d_active_exp, D_MODEL, FF_EXP, d_moe_w16_u);
            k_dequant_moe_mat_f16<<<dim3((D_MODEL + 127) / 128, N_EXP), 128>>>(ML.d_bytes, ML.kind, 2 * ML.gate_stride, ML.exp_stride, M.d_smul, ML.s_off_d, d_active_exp, FF_EXP, D_MODEL, d_moe_w16_d);
            k_gather_f32_to_f16<<<n_sl, 256>>>(d_cur_h, d_perm, d_st, 0, n_sl, D_MODEL, d_x_perm);
            moe_gemm_fwd(M.cub, d_moe_w16_g, d_x_perm, d_y_perm, h_off, D_MODEL, FF_EXP);
            k_scatter_f32<<<n_sl, 256>>>(d_y_perm, d_perm, n_sl, FF_EXP, d_eg);
            moe_gemm_fwd(M.cub, d_moe_w16_u, d_x_perm, d_y_perm, h_off, D_MODEL, FF_EXP);
            k_scatter_f32<<<n_sl, 256>>>(d_y_perm, d_perm, n_sl, FF_EXP, d_eu);
            k_swiglu_fwd<<<(n_sl * FF_EXP + 255) / 256, 256>>>(d_eg, d_eu, d_eh, n_sl * FF_EXP);
            k_fwht_batch<<<n_sl, 128, FF_EXP * 4>>>(d_eh, M.d_s512, d_eh_f, n_sl, FF_EXP, 1);
            k_gather_f32_to_f16<<<n_sl, 256>>>(d_eh_f, d_perm, d_st, 1, n_sl, FF_EXP, d_x_perm);
            moe_gemm_fwd(M.cub, d_moe_w16_d, d_x_perm, d_y_perm, h_off, FF_EXP, D_MODEL);
            k_scatter_f32<<<n_sl, 256>>>(d_y_perm, d_perm, n_sl, D_MODEL, d_ed);
            k_moe_accum_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_ed, d_sw, d_moe, T, TOP_K, D_MODEL);
            gemm_f32(M.cub, d_cur, M.P(p + "ffn_gate_shexp.weight").w, d_sg, T, FF_SHEXP, D_MODEL);
            gemm_f32(M.cub, d_cur, M.P(p + "ffn_up_shexp.weight").w, d_su, T, FF_SHEXP, D_MODEL);
            k_swiglu_fwd<<<(T * FF_SHEXP + 255) / 256, 256>>>(d_sg, d_su, d_sh, T * FF_SHEXP);
            gemm_f32(M.cub, d_sh, M.P(p + "ffn_down_shexp.weight").w, d_sd, T, D_MODEL, FF_SHEXP);
            gemm_f32(M.cub, d_cur, M.P(p + "ffn_gate_inp_shexp.weight").w, d_sdot, T, 1, D_MODEL);
            k_shexp_gate_add_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_sd, d_sdot, d_moe, d_ssig, T, D_MODEL);
            k_hc_combine_fwd<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_res, d_moe, d_inj, T, D_MODEL, HC_MULT);
        }

        // Head HC mix -> final L=40 d_cur
        k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_res, M.P("output_hc_norm.weight").w, d_xn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
        gemm_f32(M.cub, d_xn, M.P("output_hc_down.weight").w, d_li, T, HC_LR, HC_DIM);
        k_silu_div_scalar_fwd<<<(T * HC_LR + 255) / 256, 256>>>(d_li, d_lo, T * HC_LR, HC_MULT);
        gemm_f32(M.cub, d_lo, M.P("output_hc_up.weight").w, d_gate, T, HC_DIM, HC_LR);
        k_hc_gate_mean_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_xn, d_gate, d_cur, T, D_MODEL, HC_MULT);
        store_bound(10, np); // L=40 final pre-readout

        if (score_val) {
            std::vector<float> h_lg(size_t(np) * VOCAB);
            for (int vs = 0; vs < VOCAB; vs += LOG_CHUNK) {
                int cl = std::min(LOG_CHUNK, VOCAB - vs);
                gemm_f32_xf16(M.cub, d_cur, M.d_out_f16 + size_t(vs) * D_MODEL, d_x16, d_lg, np, cl, D_MODEL);
                std::vector<float> tmp(size_t(np) * cl);
                CK(cudaMemcpy(tmp.data(), d_lg, size_t(np) * cl * 4, cudaMemcpyDeviceToHost));
                for (int r = 0; r < np; ++r) {
                    std::memcpy(h_lg.data() + size_t(r) * VOCAB + vs, tmp.data() + size_t(r) * cl, size_t(cl) * 4);
                }
            }
            for (int r = 0; r < np; ++r) {
                const float* row = h_lg.data() + size_t(r) * VOCAB;
                int tgt = seq[r + 1];
                float mx = -1e30f; int bi = 0;
                for (int i = 0; i < VOCAB; ++i) if (row[i] > mx) { mx = row[i]; bi = i; }
                double se = 0.0; float tv = row[tgt]; int gt = 0;
                for (int i = 0; i < VOCAB; ++i) { se += std::exp(double(row[i] - mx)); if (row[i] > tv) gt++; }
                sum_nll_248 += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
                if (bi == tgt) n1_248++;
                if (gt < 5) n5_248++;

                float mx32 = -1e30f; int bi32 = 0;
                for (int i = 0; i < V32; ++i) if (row[i] > mx32) { mx32 = row[i]; bi32 = i; }
                double se32 = 0.0; int gt32 = 0;
                for (int i = 0; i < V32; ++i) { se32 += std::exp(double(row[i] - mx32)); if (row[i] > tv) gt32++; }
                sum_nll_32 += double(mx32) + std::log(std::max(se32, 1e-300)) - double(tv);
                if (bi32 == tgt) n1_32++;
                if (gt32 < 5) n5_32++;
            }
        }
        row_cur += np;
    }

    if (score_val && row_cur > 0) {
        out.full_248k.nll = sum_nll_248 / row_cur;
        out.full_248k.top1 = 100.0 * n1_248 / row_cur;
        out.full_248k.top5 = 100.0 * n5_248 / row_cur;
        out.v32_fp32.nll = sum_nll_32 / row_cur;
        out.v32_fp32.top1 = 100.0 * n1_32 / row_cur;
        out.v32_fp32.top5 = 100.0 * n5_32 / row_cur;
    }

    cudaFree(d_toks); cudaFree(d_res); cudaFree(d_xn); cudaFree(d_ir); cudaFree(d_li); cudaFree(d_lo); cudaFree(d_inj);
    cudaFree(d_gate); cudaFree(d_cur); cudaFree(d_cur_h); cudaFree(d_h16_tmp);
    cudaFree(d_qkvz); cudaFree(d_ba); cudaFree(d_ps); cudaFree(d_qkvs); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_l2ir);
    cudaFree(d_ao); cudaFree(d_ri); cudaFree(d_bo); cudaFree(d_qfull); cudaFree(d_kcur); cudaFree(d_vcur);
    cudaFree(d_qu); cudaFree(d_qw); cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_qg); cudaFree(d_kg);
    cudaFree(d_rl); cudaFree(d_st); cudaFree(d_se); cudaFree(d_sw); cudaFree(d_perm); cudaFree(d_active_exp);
    cudaFree(d_eg); cudaFree(d_eu); cudaFree(d_eh); cudaFree(d_eh_f); cudaFree(d_ed); cudaFree(d_moe);
    cudaFree(d_moe_w16_g); cudaFree(d_moe_w16_u); cudaFree(d_moe_w16_d); cudaFree(d_x_perm); cudaFree(d_y_perm);
    cudaFree(d_sg); cudaFree(d_su); cudaFree(d_sh); cudaFree(d_sd); cudaFree(d_sdot); cudaFree(d_ssig);
    cudaFree(d_ple_emb); cudaFree(d_ple_k); cudaFree(d_ple_v); cudaFree(d_ple_kn); cudaFree(d_ple_qn);
    cudaFree(d_ple_g); cudaFree(d_ple_ng); cudaFree(d_ple_sd); cudaFree(d_ple_sg); cudaFree(d_ple_ps);
    cudaFree(d_x16); cudaFree(d_lg);
    return out;
}

// Compute symmetric eigendecomposition on GPU (ascending eigenvalues, col-major eigenvectors in d_A_inout)
static void syevd_gpu(cusolverDnHandle_t cs, float* d_A_inout, float* d_W, int D) {
    int lwork = 0;
    if (cusolverDnSsyevd_bufferSize(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, D, d_A_inout, D, d_W, &lwork) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cusolverDnSsyevd_bufferSize failed");
    float* d_work = nullptr; int* d_info = nullptr;
    CK(cudaMalloc(&d_work, size_t(lwork) * 4));
    CK(cudaMalloc(&d_info, 4));
    if (cusolverDnSsyevd(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, D, d_A_inout, D, d_W, d_work, lwork, d_info) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cusolverDnSsyevd failed");
    int info = 0;
    CK(cudaMemcpy(&info, d_info, 4, cudaMemcpyDeviceToHost));
    cudaFree(d_work); cudaFree(d_info);
    if (info != 0) throw std::runtime_error("cusolverDnSsyevd info=" + std::to_string(info));
}

// Balanced spherical k-means into 256 cells on host (fast for 32,768 rows)
struct CsrCpu {
    std::vector<float> cent;      // [256, rd] normalized
    std::vector<int> row_cell;    // [V32]
    std::vector<int> cell_off;    // [257]
    std::vector<int> cell_rows;   // [V32]
};

static CsrCpu build_csr_weight_only(const std::vector<float>& h_W, int rd, int iters = 12) {
    CsrCpu idx;
    std::vector<float> wn(size_t(V32) * rd);
    for (int v = 0; v < V32; ++v) {
        const float* sr = h_W.data() + size_t(v) * rd;
        float* dr = wn.data() + size_t(v) * rd;
        double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(sr[d]) * double(sr[d]);
        float inv = float(1.0 / std::sqrt(std::max(s2, 1e-12)));
        for (int d = 0; d < rd; ++d) dr[d] = sr[d] * inv;
    }
    idx.cent.assign(size_t(NC) * rd, 0.0f);
    for (int c = 0; c < NC; ++c) {
        int r = int((uint64_t(c) * V32) / NC);
        std::memcpy(idx.cent.data() + size_t(c) * rd, wn.data() + size_t(r) * rd, size_t(rd) * 4);
    }
    idx.row_cell.assign(V32, 0);
    std::vector<int> cnt(NC);
    cublasHandle_t cub; cublasCreate(&cub);
    float *d_wn = nullptr, *d_cent = nullptr, *d_dots = nullptr; int* d_asg = nullptr;
    CK(cudaMalloc(&d_wn, size_t(V32) * rd * 4));
    CK(cudaMalloc(&d_cent, size_t(NC) * rd * 4));
    CK(cudaMalloc(&d_dots, size_t(V32) * NC * 4));
    CK(cudaMalloc(&d_asg, V32 * 4));
    CK(cudaMemcpy(d_wn, wn.data(), size_t(V32) * rd * 4, cudaMemcpyHostToDevice));
    for (int it = 0; it < iters; ++it) {
        CK(cudaMemcpy(d_cent, idx.cent.data(), size_t(NC) * rd * 4, cudaMemcpyHostToDevice));
        gemm_f32(cub, d_wn, d_cent, d_dots, V32, NC, rd);
        k_argmax_rows_f32<<<(V32 + 255) / 256, 256>>>(d_dots, d_asg, V32, NC);
        CK(cudaMemcpy(idx.row_cell.data(), d_asg, V32 * 4, cudaMemcpyDeviceToHost));
        std::fill(idx.cent.begin(), idx.cent.end(), 0.0f);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int v = 0; v < V32; ++v) {
            int c = idx.row_cell[v]; cnt[c]++;
            const float* sr = wn.data() + size_t(v) * rd;
            float* cr = idx.cent.data() + size_t(c) * rd;
            for (int d = 0; d < rd; ++d) cr[d] += sr[d];
        }
        for (int c = 0; c < NC; ++c) {
            float* cr = idx.cent.data() + size_t(c) * rd;
            if (cnt[c] == 0) {
                int r = int((uint64_t(c * 131 + it * 17) * 997) % V32);
                std::memcpy(cr, wn.data() + size_t(r) * rd, size_t(rd) * 4);
            }
            double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(cr[d]) * double(cr[d]);
            float inv = float(1.0 / std::sqrt(std::max(s2, 1e-12)));
            for (int d = 0; d < rd; ++d) cr[d] *= inv;
        }
    }
    cudaFree(d_wn); cudaFree(d_cent); cudaFree(d_dots); cudaFree(d_asg); cublasDestroy(cub);
    idx.cell_off.assign(NC + 1, 0);
    for (int v = 0; v < V32; ++v) idx.cell_off[idx.row_cell[v] + 1]++;
    for (int c = 0; c < NC; ++c) idx.cell_off[c + 1] += idx.cell_off[c];
    idx.cell_rows.resize(V32);
    std::vector<int> cur(idx.cell_off.begin(), idx.cell_off.begin() + NC);
    for (int v = 0; v < V32; ++v) idx.cell_rows[cur[idx.row_cell[v]]++] = v;
    return idx;
}

static CsrCpu build_csr_cal_aligned(
    const std::vector<float>& h_W,
    const std::vector<float>& h_Z_cal,
    const std::vector<int>& cal_tgts,
    int rd,
    int iters = 12
) {
    int N_cal = int(cal_tgts.size());
    std::vector<float> z_sum(size_t(V32) * rd, 0.0f);
    std::vector<int> z_cnt(V32, 0);
    for (int t = 0; t < N_cal; ++t) {
        int v = cal_tgts[t];
        if (v < 0 || v >= V32) continue;
        const float* zr = h_Z_cal.data() + size_t(t) * rd;
        float* dr = z_sum.data() + size_t(v) * rd;
        double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(zr[d]) * double(zr[d]);
        float inv = float(1.0 / std::sqrt(std::max(s2, 1e-12)));
        for (int d = 0; d < rd; ++d) dr[d] += zr[d] * inv;
        z_cnt[v]++;
    }
    // Build clustering input: mean cal activation direction where seen, else normalized vocab weight row
    std::vector<float> feat(size_t(V32) * rd);
    for (int v = 0; v < V32; ++v) {
        const float* sr = (z_cnt[v] > 0) ? (z_sum.data() + size_t(v) * rd) : (h_W.data() + size_t(v) * rd);
        float* dr = feat.data() + size_t(v) * rd;
        double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(sr[d]) * double(sr[d]);
        float inv = float(1.0 / std::sqrt(std::max(s2, 1e-12)));
        for (int d = 0; d < rd; ++d) dr[d] = sr[d] * inv;
    }
    CsrCpu idx = build_csr_weight_only(feat, rd, iters);
    // Recompute cell centroids strictly as normalized mean of cal projected hidden states for each cell
    std::vector<float> csum(size_t(NC) * rd, 0.0f);
    std::vector<int> ccnt(NC, 0);
    for (int t = 0; t < N_cal; ++t) {
        int v = cal_tgts[t];
        if (v < 0 || v >= V32) continue;
        int c = idx.row_cell[v];
        const float* zr = h_Z_cal.data() + size_t(t) * rd;
        float* cr = csum.data() + size_t(c) * rd;
        double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(zr[d]) * double(zr[d]);
        float inv = float(1.0 / std::sqrt(std::max(s2, 1e-12)));
        for (int d = 0; d < rd; ++d) cr[d] += zr[d] * inv;
        ccnt[c]++;
    }
    for (int c = 0; c < NC; ++c) {
        float* cr = idx.cent.data() + size_t(c) * rd;
        if (ccnt[c] > 0) {
            std::memcpy(cr, csum.data() + size_t(c) * rd, size_t(rd) * 4);
        }
        double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(cr[d]) * double(cr[d]);
        float inv = float(1.0 / std::sqrt(std::max(s2, 1e-12)));
        for (int d = 0; d < rd; ++d) cr[d] *= inv;
    }
    return idx;
}

static void save_bin(const std::string& path, const void* ptr, size_t bytes) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot write: " + path);
    ofs.write(reinterpret_cast<const char*>(ptr), std::streamsize(bytes));
}

} // namespace tg0a

int main(int argc, char** argv) {
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string s3_path = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin";
    std::string out_dir = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer";
    size_t n_cal = 16384;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--s3-tables" && i + 1 < argc) s3_path = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--n-cal" && i + 1 < argc) n_cal = size_t(std::stoull(argv[++i]));
    }
    mkdir(out_dir.c_str(), 0755);

    printf("=== TG0-A: READOUT ORACLE & FWHT HIDDEN-STATE TRAJECTORY DUMP ===\n");
    printf("model_dir=%s\ndata=%s\nout_dir=%s\nn_cal_target=%zu\n", model_dir.c_str(), data_path.c_str(), out_dir.c_str(), n_cal);
    fflush(stdout);

    auto val_seqs = tg0a::load_seqs_range(data_path, 654250223ULL, 4096, 512);
    auto cal_seqs = tg0a::load_seqs_range(data_path, 0ULL, n_cal, 512);
    printf("[data] val_seqs=%zu cal_seqs=%zu\n", val_seqs.size(), cal_seqs.size());
    fflush(stdout);

    load_2i_tables_from_bin(s3_path);
    QatModel M;
    M.load(model_dir);

    auto t0 = std::chrono::steady_clock::now();
    printf("\n--- A1: BASELINE VERIFICATION & FWHT HIDDEN-STATE DUMP ---\n");
    auto val_cap = tg0a::capture_fwht_trajectories(M, val_seqs, true);
    printf("[A1-VAL] N_val=%d | 248k_nll=%.4f top1=%.2f%% top5=%.2f%% (ref=2.4415) | V32_fp32_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
           val_cap.N, val_cap.full_248k.nll, val_cap.full_248k.top1, val_cap.full_248k.top5,
           val_cap.v32_fp32.nll, val_cap.v32_fp32.top1, val_cap.v32_fp32.top5);
    fflush(stdout);
    if (std::fabs(val_cap.full_248k.nll - 2.4415) > 0.05) {
        fprintf(stderr, "[A1] ABORT: val 248k_nll=%.4f deviates from 2.4415 by >0.05\n", val_cap.full_248k.nll);
        return 2;
    }

    auto cal_cap = tg0a::capture_fwht_trajectories(M, cal_seqs, false);
    double t_cap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[A1-CAL] N_cal=%d | capture_wall=%.2fs\n", cal_cap.N, t_cap);
    fflush(stdout);

    // Save trajectory dumps for TG0-B
    {
        std::vector<int32_t> ct(size_t(cal_cap.N) * 2), vt(size_t(val_cap.N) * 2);
        for (int i = 0; i < cal_cap.N; ++i) { ct[2 * i] = cal_cap.inp_toks[i]; ct[2 * i + 1] = cal_cap.tgt_toks[i]; }
        for (int i = 0; i < val_cap.N; ++i) { vt[2 * i] = val_cap.inp_toks[i]; vt[2 * i + 1] = val_cap.tgt_toks[i]; }
        tg0a::save_bin(out_dir + "/cal_h_fwht.f16", cal_cap.h_fwht.data(), cal_cap.h_fwht.size() * 2);
        tg0a::save_bin(out_dir + "/val_h_fwht.f16", val_cap.h_fwht.data(), val_cap.h_fwht.size() * 2);
        tg0a::save_bin(out_dir + "/cal_toks.i32", ct.data(), ct.size() * 4);
        tg0a::save_bin(out_dir + "/val_toks.i32", vt.data(), vt.size() * 4);
        printf("[A1-DUMP] saved cal_h_fwht.f16 (%.1f MB), val_h_fwht.f16 (%.1f MB)\n",
               cal_cap.h_fwht.size() * 2 / 1e6, val_cap.h_fwht.size() * 2 / 1e6);
    }

    // Rotate W32 = M.d_out_f16[0..V32] into FWHT frame: W32_fwht[v] = Q * W32[v]
    constexpr int D = D_MODEL;
    constexpr int V32 = tg0a::V32;
    constexpr int NC = tg0a::NC;
    float *d_W32_raw = nullptr, *d_W32 = nullptr;
    CK(cudaMalloc(&d_W32_raw, size_t(V32) * D * 4));
    CK(cudaMalloc(&d_W32, size_t(V32) * D * 4));
    tg0a::k_f16_to_f32<<<(size_t(V32) * D + 255) / 256, 256>>>(M.d_out_f16, d_W32_raw, size_t(V32) * D);
    k_fwht_batch<<<V32, 256, D * 4>>>(d_W32_raw, M.d_s2048, d_W32, V32, D, 1);
    cudaFree(d_W32_raw);

    // Upload H_cal^(40) and H_val^(40) (boundary index 10)
    int N_cal = cal_cap.N, N_val = val_cap.N;
    __half* d_tmp16 = nullptr;
    float *d_Hcal = nullptr, *d_Hval = nullptr;
    CK(cudaMalloc(&d_Hcal, size_t(N_cal) * D * 4));
    CK(cudaMalloc(&d_Hval, size_t(N_val) * D * 4));
    CK(cudaMalloc(&d_tmp16, size_t(std::max(N_cal, N_val)) * D * 2));
    CK(cudaMemcpy(d_tmp16, cal_cap.h_fwht.data() + size_t(10) * N_cal * D, size_t(N_cal) * D * 2, cudaMemcpyHostToDevice));
    tg0a::k_f16_to_f32<<<(size_t(N_cal) * D + 255) / 256, 256>>>(d_tmp16, d_Hcal, size_t(N_cal) * D);
    CK(cudaMemcpy(d_tmp16, val_cap.h_fwht.data() + size_t(10) * N_val * D, size_t(N_val) * D * 2, cudaMemcpyHostToDevice));
    tg0a::k_f16_to_f32<<<(size_t(N_val) * D + 255) / 256, 256>>>(d_tmp16, d_Hval, size_t(N_val) * D);
    cudaFree(d_tmp16);

    // Verify FWHT orthogonality: W32_fwht * (Q h_val) == V32_fp32
    float* d_lg_val = nullptr;
    CK(cudaMalloc(&d_lg_val, size_t(N_val) * V32 * 4));
    gemm_f32(M.cub, d_Hval, d_W32, d_lg_val, N_val, V32, D);
    std::vector<float> h_lg_val(size_t(N_val) * V32);
    CK(cudaMemcpy(h_lg_val.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
    auto m_fwht = tg0a::score_logits_dense(h_lg_val.data(), N_val, V32, val_cap.tgt_toks.data());
    printf("[A1-FWHT-CHECK] V32_fwht_nll=%.4f (ref=%.4f, delta=%.4f) top1=%.2f%% top5=%.2f%%\n",
           m_fwht.nll, val_cap.v32_fp32.nll, m_fwht.nll - val_cap.v32_fp32.nll, m_fwht.top1, m_fwht.top5);
    if (std::fabs(m_fwht.nll - val_cap.v32_fp32.nll) > 0.05) {
        fprintf(stderr, "[A1] ABORT: FWHT invariance violated!\n");
        return 3;
    }
    fflush(stdout);

    // --- A2: PCA vs Exact Logit-Weighted SVD (WSVD) ---
    printf("\n--- A2: SUBSPACE PROJECTION (PCA vs WSVD) AT roDim IN {2048, 512, 256} ---\n");
    cusolverDnHandle_t cs; cusolverDnCreate(&cs);

    float *d_C = nullptr, *d_GW = nullptr, *d_lam = nullptr, *d_U = nullptr, *d_T1 = nullptr, *d_C12 = nullptr, *d_Cm12 = nullptr, *d_A = nullptr, *d_sig = nullptr;
    CK(cudaMalloc(&d_C, size_t(D) * D * 4));
    CK(cudaMalloc(&d_GW, size_t(D) * D * 4));
    CK(cudaMalloc(&d_lam, D * 4));
    CK(cudaMalloc(&d_U, size_t(D) * D * 4));
    CK(cudaMalloc(&d_T1, size_t(D) * D * 4));
    CK(cudaMalloc(&d_C12, size_t(D) * D * 4));
    CK(cudaMalloc(&d_Cm12, size_t(D) * D * 4));
    CK(cudaMalloc(&d_A, size_t(D) * D * 4));
    CK(cudaMalloc(&d_sig, D * 4));

    // C = (1/N_cal) * Hcal^T * Hcal (col-major: Hcal^T is [D, N_cal] with lda=D)
    float alpha_c = 1.0f / float(N_cal), beta0 = 0.0f, alpha1 = 1.0f;
    cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, N_cal, &alpha_c, d_Hcal, D, d_Hcal, D, &beta0, d_C, D);
    // GW = W32^T * W32
    cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, V32, &alpha1, d_W32, D, d_W32, D, &beta0, d_GW, D);

    // Eigendecompose C = U * diag(lam) * U^T
    CK(cudaMemcpy(d_U, d_C, size_t(D) * D * 4, cudaMemcpyDeviceToDevice));
    tg0a::syevd_gpu(cs, d_U, d_lam, D);
    std::vector<float> h_lam(D), h_sqrt(D), h_isqrt(D);
    CK(cudaMemcpy(h_lam.data(), d_lam, D * 4, cudaMemcpyDeviceToHost));
    double mean_lam = 0.0; for (float v : h_lam) mean_lam += std::max(0.0f, v);
    mean_lam /= double(D);
    float eps = float(1e-4 * mean_lam);
    for (int i = 0; i < D; ++i) {
        float lp = std::max(0.0f, h_lam[i]);
        h_sqrt[i] = std::sqrt(lp);
        h_isqrt[i] = 1.0f / std::sqrt(lp + eps);
    }
    printf("[A2-COV] lam_min=%.3e lam_med=%.3e lam_max=%.3e eps=%.3e\n", h_lam[0], h_lam[D / 2], h_lam[D - 1], eps);

    // C^{1/2} = (U * sqrt) * U^T, C^{-1/2} = (U * isqrt) * U^T
    float* d_w = nullptr; CK(cudaMalloc(&d_w, D * 4));
    CK(cudaMemcpy(d_w, h_sqrt.data(), D * 4, cudaMemcpyHostToDevice));
    tg0a::k_scale_cols_f32<<<(size_t(D) * D + 255) / 256, 256>>>(d_U, d_w, d_T1, D);
    cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, D, &alpha1, d_T1, D, d_U, D, &beta0, d_C12, D);

    CK(cudaMemcpy(d_w, h_isqrt.data(), D * 4, cudaMemcpyHostToDevice));
    tg0a::k_scale_cols_f32<<<(size_t(D) * D + 255) / 256, 256>>>(d_U, d_w, d_T1, D);
    cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, D, &alpha1, d_T1, D, d_U, D, &beta0, d_Cm12, D);
    cudaFree(d_w);

    // A = C^{1/2} * GW * C^{1/2} -> eigendecompose into d_A (= V col-major), d_sig (ascending)
    cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &alpha1, d_C12, D, d_GW, D, &beta0, d_T1, D);
    cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &alpha1, d_T1, D, d_C12, D, &beta0, d_A, D);
    tg0a::syevd_gpu(cs, d_A, d_sig, D);
    std::vector<float> h_sig(D);
    CK(cudaMemcpy(h_sig.data(), d_sig, D * 4, cudaMemcpyDeviceToHost));
    double tot_sig = 0.0; for (float s : h_sig) tot_sig += std::max(0.0f, s);
    for (int r : {2048, 512, 256}) {
        double top = 0.0; for (int i = D - r; i < D; ++i) top += std::max(0.0f, h_sig[i]);
        printf("[A2-WSVD-ENERGY] roDim=%4d retained=%.4f%%\n", r, 100.0 * top / std::max(tot_sig, 1e-30));
    }
    fflush(stdout);

    // Free unneeded large covariance temps except d_U (PCA), d_C12, d_Cm12, d_A (WSVD)
    cudaFree(d_C); cudaFree(d_GW); cudaFree(d_lam); cudaFree(d_sig); cudaFree(d_T1);

    // Save reference full-rank V32 FP32 cal logits? No, compute MSE on val using h_lg_val (already in RAM, 580 MB)!
    auto eval_proj = [&](int rd, const char* kind, bool do_csr, bool save_512) {
        float *d_Pr = nullptr, *d_Wr = nullptr, *d_Zcal = nullptr, *d_Zval = nullptr;
        CK(cudaMalloc(&d_Pr, size_t(rd) * D * 4));
        CK(cudaMalloc(&d_Wr, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Zcal, size_t(N_cal) * rd * 4));
        CK(cudaMalloc(&d_Zval, size_t(N_val) * rd * 4));

        if (std::strcmp(kind, "ID") == 0) {
            // Identity (roDim == 2048)
            CK(cudaMemset(d_Pr, 0, size_t(rd) * D * 4));
            std::vector<float> h_id(size_t(D) * D, 0.0f);
            for (int i = 0; i < D; ++i) h_id[size_t(i) * D + i] = 1.0f;
            CK(cudaMemcpy(d_Pr, h_id.data(), size_t(D) * D * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_Wr, d_W32, size_t(V32) * D * 4, cudaMemcpyDeviceToDevice));
        } else if (std::strcmp(kind, "PCA") == 0) {
            // d_U is col-major ascending; top-rd cols are d_U + (D-rd)*D -> copy transposed into row-major Pr[rd, D]
            std::vector<float> h_U(size_t(D) * D), h_P(size_t(rd) * D);
            CK(cudaMemcpy(h_U.data(), d_U, size_t(D) * D * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < rd; ++i) {
                int col = D - 1 - i;
                std::memcpy(h_P.data() + size_t(i) * D, h_U.data() + size_t(col) * D, size_t(D) * 4);
            }
            CK(cudaMemcpy(d_Pr, h_P.data(), size_t(rd) * D * 4, cudaMemcpyHostToDevice));
            // Wr = W32 * Pr^T  (row-major [V32, D] * [D, rd] -> [V32, rd])
            gemm_f32(M.cub, d_W32, d_Pr, d_Wr, V32, rd, D);
        } else {
            // WSVD: Pr = Vr^T * C^{-1/2} [rd, D]; Wr = W32 * (C^{1/2} * Vr) [V32, rd]
            // Reversed order so singular values are descending (i=0 highest)
            std::vector<float> h_V(size_t(D) * D), h_Vr_cm(size_t(D) * rd);
            CK(cudaMemcpy(h_V.data(), d_A, size_t(D) * D * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < rd; ++i) {
                int col = D - 1 - i;
                std::memcpy(h_Vr_cm.data() + size_t(i) * D, h_V.data() + size_t(col) * D, size_t(D) * 4);
            }
            float *d_Vr = nullptr, *d_CVr = nullptr;
            CK(cudaMalloc(&d_Vr, size_t(D) * rd * 4));
            CK(cudaMalloc(&d_CVr, size_t(D) * rd * 4));
            CK(cudaMemcpy(d_Vr, h_Vr_cm.data(), size_t(D) * rd * 4, cudaMemcpyHostToDevice));
            // Col-major: (C^{-1/2} * Vr) [D, rd] has columns = rows of Pr[rd, D]!
            // Since C^{-1/2} is symmetric, (C^{-1/2} * Vr)^T = Vr^T * C^{-1/2} = Pr (row-major [rd, D])!
            cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, rd, D, &alpha1, d_Cm12, D, d_Vr, D, &beta0, d_Pr, D);
            // Col-major: CVr = C^{1/2} * Vr [D, rd] -> transpose is row-major [rd, D]; gemm_f32 computes W32 * CVr
            cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, rd, D, &alpha1, d_C12, D, d_Vr, D, &beta0, d_CVr, D);
            gemm_f32(M.cub, d_W32, d_CVr, d_Wr, V32, rd, D);
            cudaFree(d_Vr); cudaFree(d_CVr);
        }

        // Balance row scales of Pr by matching row norms to 1/sqrt(D) (inversely on Wr columns) for ternary quantization
        if (std::strcmp(kind, "WSVD") == 0) {
            std::vector<float> h_P(size_t(rd) * D), h_Wr(size_t(V32) * rd), h_sn(rd);
            CK(cudaMemcpy(h_P.data(), d_Pr, size_t(rd) * D * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_Wr.data(), d_Wr, size_t(V32) * rd * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < rd; ++r) {
                double s2 = 0.0;
                for (int c = 0; c < D; ++c) s2 += double(h_P[size_t(r) * D + c]) * double(h_P[size_t(r) * D + c]);
                float nrm = float(std::sqrt(std::max(s2, 1e-12)));
                h_sn[r] = nrm;
                float inv = 1.0f / nrm;
                for (int c = 0; c < D; ++c) h_P[size_t(r) * D + c] *= inv;
            }
            for (int v = 0; v < V32; ++v) {
                float* wr = h_Wr.data() + size_t(v) * rd;
                for (int r = 0; r < rd; ++r) wr[r] *= h_sn[r];
            }
            CK(cudaMemcpy(d_Pr, h_P.data(), size_t(rd) * D * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_Wr, h_Wr.data(), size_t(V32) * rd * 4, cudaMemcpyHostToDevice));
        }

        // 1) FP32 dense evaluation
        gemm_f32(M.cub, d_Hcal, d_Pr, d_Zcal, N_cal, rd, D);
        gemm_f32(M.cub, d_Hval, d_Pr, d_Zval, N_val, rd, D);
        gemm_f32(M.cub, d_Zval, d_Wr, d_lg_val, N_val, V32, rd);
        std::vector<float> h_lg_cur(size_t(N_val) * V32);
        CK(cudaMemcpy(h_lg_cur.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
        double mse = 0.0;
        for (size_t i = 0; i < h_lg_cur.size(); ++i) {
            double dlt = double(h_lg_cur[i]) - double(h_lg_val[i]);
            mse += dlt * dlt;
        }
        mse /= double(h_lg_cur.size());
        auto mf = tg0a::score_logits_dense(h_lg_cur.data(), N_val, V32, val_cap.tgt_toks.data());
        printf("[A2-FP32] kind=%-4s roDim=%4d | nll=%.4f top1=%.2f%% top5=%.2f%% logit_mse=%.4e\n",
               kind, rd, mf.nll, mf.top1, mf.top5, mse);

        // 2) Exact R4 Z/256Z ternary bit-plane evaluation (zero float matmul: int8 acts x ternary {-1,0,+1})
        float *d_Pq = nullptr, *d_Ps = nullptr, *d_Wq = nullptr, *d_Ws = nullptr;
        float *d_Xq = nullptr, *d_Xs = nullptr, *d_Zq = nullptr, *d_Zs = nullptr;
        CK(cudaMalloc(&d_Pq, size_t(rd) * D * 4));
        CK(cudaMalloc(&d_Ps, rd * 4));
        CK(cudaMalloc(&d_Wq, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Ws, V32 * 4));
        CK(cudaMalloc(&d_Xq, size_t(N_val) * D * 4));
        CK(cudaMalloc(&d_Xs, N_val * 4));
        CK(cudaMalloc(&d_Zq, size_t(N_val) * rd * 4));
        CK(cudaMalloc(&d_Zs, N_val * 4));

        if (std::strcmp(kind, "ID") == 0) {
            CK(cudaMemcpy(d_Zval, d_Hval, size_t(N_val) * D * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_Zcal, d_Hcal, size_t(N_cal) * D * 4, cudaMemcpyDeviceToDevice));
        } else {
            tg0a::k_quant_ternary_rows_f32<<<rd, 256>>>(d_Pr, d_Pq, d_Ps, rd, D);
            tg0a::k_quant_z256_act_rows<<<N_val, 256>>>(d_Hval, d_Xq, d_Xs, N_val, D, 64.0f);
            gemm_f32(M.cub, d_Xq, d_Pq, d_Zval, N_val, rd, D);
            tg0a::k_apply_row_col_scales<<<(size_t(N_val) * rd + 255) / 256, 256>>>(d_Zval, d_Xs, d_Ps, N_val, rd);
            // Also quantized Z_cal for zero-leakage CSR centroids
            float *d_Xq_c = nullptr, *d_Xs_c = nullptr;
            CK(cudaMalloc(&d_Xq_c, size_t(N_cal) * D * 4));
            CK(cudaMalloc(&d_Xs_c, N_cal * 4));
            tg0a::k_quant_z256_act_rows<<<N_cal, 256>>>(d_Hcal, d_Xq_c, d_Xs_c, N_cal, D, 64.0f);
            gemm_f32(M.cub, d_Xq_c, d_Pq, d_Zcal, N_cal, rd, D);
            tg0a::k_apply_row_col_scales<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zcal, d_Xs_c, d_Ps, N_cal, rd);
            cudaFree(d_Xq_c); cudaFree(d_Xs_c);
        }
        tg0a::k_quant_ternary_rows_f32<<<V32, 256>>>(d_Wr, d_Wq, d_Ws, V32, rd);
        tg0a::k_quant_z256_act_rows<<<N_val, 256>>>(d_Zval, d_Zq, d_Zs, N_val, rd, 64.0f);
        gemm_f32(M.cub, d_Zq, d_Wq, d_lg_val, N_val, V32, rd);
        tg0a::k_apply_row_col_scales<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_Zs, d_Ws, N_val, V32);
        CK(cudaMemcpy(h_lg_cur.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
        auto mq = tg0a::score_logits_dense(h_lg_cur.data(), N_val, V32, val_cap.tgt_toks.data());
        printf("[A2-Z256] kind=%-4s roDim=%4d | nll=%.4f top1=%.2f%% top5=%.2f%% (delta_vs_fp32=%+.4f)\n",
               kind, rd, mq.nll, mq.top1, mq.top5, mq.nll - mf.nll);
        fflush(stdout);

        if (do_csr) {
            std::vector<float> h_Wq_sc(size_t(V32) * rd), h_Ws(V32), h_Zcal(size_t(N_cal) * rd), h_Zval(size_t(N_val) * rd);
            CK(cudaMemcpy(h_Wq_sc.data(), d_Wq, size_t(V32) * rd * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_Ws.data(), d_Ws, V32 * 4, cudaMemcpyDeviceToHost));
            for (int v = 0; v < V32; ++v) {
                float sc = h_Ws[v];
                float* r = h_Wq_sc.data() + size_t(v) * rd;
                for (int c = 0; c < rd; ++c) r[c] *= sc;
            }
            CK(cudaMemcpy(h_Zcal.data(), d_Zcal, size_t(N_cal) * rd * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_Zval.data(), d_Zval, size_t(N_val) * rd * 4, cudaMemcpyDeviceToHost));

            auto run_csr = [&](const char* mode_name, const tg0a::CsrCpu& csr) {
                float *d_c = nullptr, *d_cs = nullptr;
                CK(cudaMalloc(&d_c, size_t(NC) * rd * 4));
                CK(cudaMalloc(&d_cs, size_t(N_val) * NC * 4));
                CK(cudaMemcpy(d_c, csr.cent.data(), size_t(NC) * rd * 4, cudaMemcpyHostToDevice));
                gemm_f32(M.cub, d_Zval, d_c, d_cs, N_val, NC, rd);
                std::vector<float> h_cs(size_t(N_val) * NC);
                CK(cudaMemcpy(h_cs.data(), d_cs, size_t(N_val) * NC * 4, cudaMemcpyDeviceToHost));
                cudaFree(d_c); cudaFree(d_cs);
                for (int topk : {2, 4, 8}) {
                    auto mc = tg0a::score_logits_csr(
                        h_lg_cur.data(), h_cs.data(), N_val, V32, val_cap.tgt_toks.data(),
                        topk, csr.row_cell, csr.cell_off, csr.cell_rows);
                    uint64_t sb = tg0a::csr_stage2_bytes(rd, topk);
                    printf("[A3-CSR] kind=%-4s roDim=%4d csr=%-9s topk=%d | nll=%.4f hit_nll=%.4f recall=%.2f%% cands=%.0f top1=%.2f%% top5=%.2f%% csr_B=%llu (%.1fKiB)\n",
                           kind, rd, mode_name, topk, mc.nll, mc.hit_nll, mc.cell_recall, mc.avg_cands, mc.top1, mc.top5,
                           (unsigned long long)sb, double(sb) / 1024.0);
                }
                fflush(stdout);
            };
            auto csr_w = tg0a::build_csr_weight_only(h_Wq_sc, rd, 12);
            run_csr("weight", csr_w);
            auto csr_a = tg0a::build_csr_cal_aligned(h_Wq_sc, h_Zcal, cal_cap.tgt_toks, rd, 12);
            run_csr("cal-align", csr_a);

            if (save_512) {
                std::string sp = out_dir + "/tg0a_readout_512.bin";
                std::ofstream ofs(sp, std::ios::binary);
                int32_t hdr[4] = {0x54473041, 1, rd, V32};
                ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                std::vector<float> h_Pr(size_t(rd) * D), h_Wr(size_t(V32) * rd);
                CK(cudaMemcpy(h_Pr.data(), d_Pr, size_t(rd) * D * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_Wr.data(), d_Wr, size_t(V32) * rd * 4, cudaMemcpyDeviceToHost));
                ofs.write(reinterpret_cast<const char*>(h_Pr.data()), std::streamsize(h_Pr.size() * 4));
                ofs.write(reinterpret_cast<const char*>(h_Wr.data()), std::streamsize(h_Wr.size() * 4));
                ofs.write(reinterpret_cast<const char*>(csr_a.cent.data()), std::streamsize(csr_a.cent.size() * 4));
                ofs.write(reinterpret_cast<const char*>(csr_a.row_cell.data()), std::streamsize(csr_a.row_cell.size() * 4));
                ofs.write(reinterpret_cast<const char*>(csr_a.cell_off.data()), std::streamsize(csr_a.cell_off.size() * 4));
                ofs.write(reinterpret_cast<const char*>(csr_a.cell_rows.data()), std::streamsize(csr_a.cell_rows.size() * 4));
                printf("[A3-SAVE] wrote %s (roDim=%d, cal-aligned CSR)\n", sp.c_str(), rd);
            }
        }

        cudaFree(d_Pq); cudaFree(d_Ps); cudaFree(d_Wq); cudaFree(d_Ws);
        cudaFree(d_Xq); cudaFree(d_Xs); cudaFree(d_Zq); cudaFree(d_Zs);
        cudaFree(d_Pr); cudaFree(d_Wr); cudaFree(d_Zcal); cudaFree(d_Zval);
    };

    eval_proj(2048, "ID", true, false);
    eval_proj(512, "PCA", false, false);
    eval_proj(512, "WSVD", true, true);
    eval_proj(256, "PCA", false, false);
    eval_proj(256, "WSVD", true, false);

    cudaFree(d_lg_val); cudaFree(d_W32); cudaFree(d_Hcal); cudaFree(d_Hval);
    cudaFree(d_U); cudaFree(d_C12); cudaFree(d_Cm12); cudaFree(d_A);
    cusolverDnDestroy(cs);
    printf("=== TG0A_DONE ===\n");
    return 0;
}
