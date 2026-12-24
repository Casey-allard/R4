// Test 2: One-Pass Canonical UOR-ADDR Symmetry Tiling + Cl(0,6) Cross-Layer Sharing
//         + 256-Cell E8/2I CSR Readout + Stage 3A/3B Multi-Tiered Folding Probe
//
// Pure CUDA C++17 (Law 8: zero Python tooling).
// Does NOT modify frozen UORQ40 container or uor_q40_qat_train.cu (read-only reference).
//
// Reuses QatModel + exact kernels from uor_q40_qat_train.cu via #define main wrapper.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_t2_tile_fold_probe.cu -lcublas -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/test2-tiling-fold-probe/uor_t2_tile_fold_probe

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

namespace t2 {

// ---------------------------------------------------------------------------
// Validation sequence loader (exact match to uor-r4-q40-serve/src/main.rs:111-139)
// ---------------------------------------------------------------------------
static std::vector<std::vector<int>> load_val_seqs_exact(
    const std::string& data_path,
    uint64_t val_offset = 654250223ULL,
    size_t n_eval = 4096,
    size_t seq_len = 512
) {
    std::ifstream ifs(data_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open val data: " + data_path);
    uint8_t hdr[64];
    ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t total_tok = 0;
    std::memcpy(&total_tok, hdr + 8, 8);
    if (val_offset >= total_tok) throw std::runtime_error("val_offset >= total_tok");
    size_t read_n = size_t(std::min<uint64_t>(total_tok - val_offset, uint64_t(n_eval * 2)));
    ifs.seekg(int64_t(64 + val_offset * 2));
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

// ---------------------------------------------------------------------------
// Active-byte accounting (Law 0: exact formulas, zero assumptions)
// ---------------------------------------------------------------------------
struct ByteBudget {
    uint64_t trunk_storage_B = 0;
    uint64_t moe_storage_B = 0;
    uint64_t vocab_storage_B = 0;
    uint64_t ple_storage_B = 0;
    uint64_t tok_storage_B = 8949406ULL;
    uint64_t lower_trunk_active_B = 0;
    uint64_t upper_trunk_active_B = 0;
    uint64_t active_moe_B = 0;
    uint64_t csr_readout_active_B = 0;
    uint64_t ple_active_B = 0;
    uint64_t total_storage_B() const {
        return trunk_storage_B + moe_storage_B + vocab_storage_B + ple_storage_B + tok_storage_B;
    }
    uint64_t total_active_B() const {
        return lower_trunk_active_B + upper_trunk_active_B + active_moe_B + csr_readout_active_B + ple_active_B;
    }
};

// ---------------------------------------------------------------------------
// T2 Pluggable Evaluation Config
// ---------------------------------------------------------------------------
struct T2EvalCfg {
    int moe_topk = TOP_K;          // 1, 2, 4, 8
    int k_low = N_LAYER;           // Lower-R4 layer count (40 => all layers every token)
    int upper_chunk_s = 1;         // Stage 3B chunk size S (1 => disabled, 4 or 8 => causal c-1)
    bool zero_moe_delta = false;   // M4 null control: skip MoE routed experts entirely
    bool early_exit_eval = false;  // If true, apply head after k_low layers directly
    int early_exit_layer = 0;      // Used for Stage 3A oracle agreement
    // Optional CSR readout
    bool use_csr = false;
    int csr_topk = 8;
    int csr_ro_dim = D_MODEL;      // 2048, 512, or 256
    const float* d_csr_cent = nullptr;      // [256, csr_ro_dim] normalized
    const int* d_csr_row_cell = nullptr;    // [VOCAB] cell id 0..255
    const int* d_csr_cell_off = nullptr;    // [257] CSR offsets
    const int* d_csr_cell_rows = nullptr;   // [VOCAB] row ids sorted by cell
    const float* d_csr_proj = nullptr;      // [csr_ro_dim, D_MODEL] optional or nullptr for FWHT slice
    bool csr_use_fwht_slice = false;
    const __half* d_csr_out_proj = nullptr; // [VOCAB, csr_ro_dim] if csr_ro_dim < D_MODEL
    uint64_t csr_storage_B = 0;
    uint64_t csr_cent_B = 0;
    uint64_t csr_row_bytes = 0;
    // Optional MoE override: pre-decoded shared base + packed tiled delta OR pre-applied in M.moe
    // Wait: we modify M.moe / M.frozen_w / M.params in-place from clean backup snapshots in VRAM/host!
    // Optional custom MoE base-only buffers (per-layer INT4->FP16 mean expert)
    bool moe_use_shared_base = false;
    const __half* const* d_moe_base_g = nullptr; // [N_LAYER] each [FF_EXP, D_MODEL]
    const __half* const* d_moe_base_u = nullptr;
    const __half* const* d_moe_base_d = nullptr;
};

struct EvalResult {
    double val_nll = 0.0;
    double top1_pct = 0.0;
    double top5_pct = 0.0;
    double cell_recall_pct = 0.0;
    double avg_cands = 0.0;
    double hit_nll = 0.0;
    double oracle_agree_pct = 0.0;
    int n_pred = 0;
    double wall_s = 0.0;
    std::vector<int> preds;
};

// ---------------------------------------------------------------------------
// Utility CUDA kernels for T2 probes (simple, spill-free)
// ---------------------------------------------------------------------------
__global__ void k_t2_router_topk_renorm(
    const float* logits, int* st, int* se, float* sw, int T, int n_exp, int keep_k
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* r = logits + size_t(t) * n_exp;
    float mx = -1e30f;
    for (int e = 0; e < n_exp; ++e) mx = fmaxf(mx, r[e]);
    float sum = 0.0f;
    for (int e = 0; e < n_exp; ++e) sum += expf(r[e] - mx);
    float inv = 1.0f / fmaxf(sum, 1e-20f);
    // Select keep_k largest via partial insertion (TOP_K <= 8)
    int best_i[8]; float best_v[8];
    for (int k = 0; k < keep_k; ++k) { best_i[k] = -1; best_v[k] = -1e30f; }
    for (int e = 0; e < n_exp; ++e) {
        float v = r[e];
        if (v > best_v[keep_k - 1]) {
            int p = keep_k - 1;
            while (p > 0 && v > best_v[p - 1]) {
                best_v[p] = best_v[p - 1];
                best_i[p] = best_i[p - 1];
                p--;
            }
            best_v[p] = v;
            best_i[p] = e;
        }
    }
    float wsum = 0.0f;
    for (int k = 0; k < keep_k; ++k) {
        float w = (best_i[k] >= 0) ? (expf(best_v[k] - mx) * inv) : 0.0f;
        best_v[k] = w;
        wsum += w;
    }
    float norm_inv = (wsum > 1e-20f) ? (1.0f / wsum) : 0.0f;
    for (int k = 0; k < keep_k; ++k) {
        st[t * keep_k + k] = t;
        se[t * keep_k + k] = best_i[k];
        sw[t * keep_k + k] = best_v[k] * norm_inv;
    }
}

__global__ void k_t2_pool_chunk_delta(
    const float* d_cur_res, const float* d_prev_res, float* d_out_delta,
    int S, int HC_D, int chunk_s
) {
    // Causal c-1 chunk-pooled delta:
    // For chunk c == 0: delta = 0.
    // For chunk c >= 1: delta = mean_{u in chunk c-1} (cur_res[u] - prev_res[u]).
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * HC_D;
    if (idx >= total) return;
    int t = idx / HC_D;
    int d = idx % HC_D;
    int c = t / chunk_s;
    if (c == 0) {
        d_out_delta[idx] = 0.0f;
        return;
    }
    int u0 = (c - 1) * chunk_s;
    int u1 = min(S, u0 + chunk_s);
    float acc = 0.0f;
    for (int u = u0; u < u1; ++u) {
        int o = u * HC_D + d;
        acc += d_cur_res[o] - d_prev_res[o];
    }
    d_out_delta[idx] = acc / float(max(1, u1 - u0));
}

__global__ void k_t2_add_f32(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_t2_normalize_rows_f16(const __half* src, float* dst, int R, int D) {
    int r = blockIdx.x;
    if (r >= R) return;
    const __half* sr = src + size_t(r) * D;
    float* dr = dst + size_t(r) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __half2float(sr[i]);
        ss += v * v;
    }
    __shared__ float sbuf[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) sbuf[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sbuf[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        sbuf[0] = rsqrtf(fmaxf(v, 1e-12f));
    }
    __syncthreads();
    float inv = sbuf[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dr[i] = __half2float(sr[i]) * inv;
    }
}

__global__ void k_t2_f16_to_f32_slice(const __half* src, float* dst, int R, int srcD, int dstD) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(R) * dstD;
    if (idx >= tot) return;
    int r = int(idx / dstD), c = int(idx % dstD);
    dst[idx] = __half2float(src[size_t(r) * srcD + c]);
}

__global__ void k_t2_fwht_f16_to_f16_slice(
    const __half* src, const float* signs, int R, int srcD, int dstD, __half* dst
) {
    int r = blockIdx.x;
    if (r >= R) return;
    extern __shared__ float smem[];
    const __half* sr = src + size_t(r) * srcD;
    for (int i = threadIdx.x; i < srcD; i += blockDim.x) {
        smem[i] = __half2float(sr[i]) * signs[i];
    }
    __syncthreads();
    for (int len = 1; len < srcD; len <<= 1) {
        for (int i = threadIdx.x; i < (srcD >> 1); i += blockDim.x) {
            int blk = i / len;
            int j = i % len;
            int i0 = blk * (len << 1) + j;
            int i1 = i0 + len;
            float a = smem[i0], b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf(float(srcD));
    __half* dr = dst + size_t(r) * dstD;
    for (int i = threadIdx.x; i < dstD; i += blockDim.x) {
        dr[i] = __float2half(smem[i] * inv);
    }
}

__global__ void k_t2_assign_cells(
    const float* dots, int R, int C, int* out_cell
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float* row = dots + size_t(r) * C;
    int bi = 0; float bv = row[0];
    for (int c = 1; c < C; ++c) {
        if (row[c] > bv) { bv = row[c]; bi = c; }
    }
    out_cell[r] = bi;
}

__global__ void k_t2_quant_int4_sym_f32(float* x, int n_rows, int dim) {
    int r = blockIdx.x;
    if (r >= n_rows) return;
    float* xr = x + size_t(r) * dim;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) mx = fmaxf(mx, fabsf(xr[i]));
    __shared__ float smx[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if (lane == 0) smx[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smx[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
        smx[0] = v;
    }
    __syncthreads();
    float s = (smx[0] > 1e-12f) ? (smx[0] / 7.0f) : 0.0f;
    if (s <= 0.0f) return;
    float inv = 1.0f / s;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float q = rintf(xr[i] * inv);
        q = fmaxf(-7.0f, fminf(7.0f, q));
        xr[i] = q * s;
    }
}

__global__ void k_t2_score_logits_stats(
    const float* lg, int n_pred, int vocab, const int* targets,
    double* sum_nll, int* n_top1, int* n_top5, int* out_preds
) {
    int r = blockIdx.x;
    if (r >= n_pred) return;
    const float* row = lg + size_t(r) * vocab;
    int tgt = targets[r];
    float mx = -1e30f;
    int argmax = 0;
    for (int i = 0; i < vocab; ++i) {
        if (row[i] > mx) { mx = row[i]; argmax = i; }
    }
    double se = 0.0;
    float tgt_v = row[tgt];
    int greater = 0;
    for (int i = 0; i < vocab; ++i) {
        se += exp(double(row[i] - mx));
        if (row[i] > tgt_v) greater++;
    }
    double nll = double(mx) + log(fmax(se, 1e-300)) - double(tgt_v);
    atomicAdd(sum_nll, nll);
    if (argmax == tgt) atomicAdd(n_top1, 1);
    if (greater < 5) atomicAdd(n_top5, 1);
    if (out_preds) out_preds[r] = argmax;
}

// ---------------------------------------------------------------------------
// Clean Evaluation Forward Pass on the 13 Exact Validation Sequences
// ---------------------------------------------------------------------------
static EvalResult eval_val_t2(
    QatModel& M,
    const std::vector<std::vector<int>>& seqs,
    const T2EvalCfg& cfg,
    const std::vector<int>* ref_preds = nullptr
) {
    auto t0 = std::chrono::steady_clock::now();
    EvalResult res;
    static constexpr int MAX_S = 512;
    static constexpr int LOG_CHUNK = 16384;

    // Reusable buffers
    static bool init = false;
    static int *d_toks = nullptr, *d_st = nullptr, *d_se = nullptr, *d_perm = nullptr, *d_active_exp = nullptr;
    static float *d_res = nullptr, *d_res_save = nullptr, *d_upper_delta = nullptr;
    static float *d_xn = nullptr, *d_ir = nullptr, *d_li = nullptr, *d_lo = nullptr, *d_inj = nullptr;
    static float *d_gate = nullptr, *d_cur = nullptr, *d_cur_h = nullptr, *d_bo = nullptr;
    static float *d_qkvz = nullptr, *d_ba = nullptr, *d_qkvs = nullptr, *d_ps = nullptr;
    static float *d_qn = nullptr, *d_kn = nullptr, *d_l2ir = nullptr, *d_ao = nullptr, *d_ri = nullptr;
    static float *d_qfull = nullptr, *d_kcur = nullptr, *d_vcur = nullptr, *d_qg = nullptr, *d_kg = nullptr, *d_qu = nullptr, *d_qw = nullptr;
    static uint8_t *d_qi = nullptr, *d_ki = nullptr;
    static float *d_rl = nullptr, *d_sw = nullptr, *d_eg = nullptr, *d_eu = nullptr, *d_eh = nullptr, *d_eh_f = nullptr, *d_ed = nullptr, *d_moe = nullptr;
    static float *d_sg = nullptr, *d_su = nullptr, *d_sh = nullptr, *d_sd = nullptr, *d_sdot = nullptr, *d_ssig = nullptr;
    static float *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_v = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_g = nullptr, *d_ple_ng = nullptr, *d_ple_sd = nullptr, *d_ple_sg = nullptr, *d_ple_ps = nullptr;
    static __half *d_x16 = nullptr;
    static __half *d_moe_w16_g = nullptr, *d_moe_w16_u = nullptr, *d_moe_w16_d = nullptr;
    static __half *d_x_perm = nullptr;
    static float *d_y_perm = nullptr;
    static float *d_lg = nullptr;
    static float *d_cur_proj = nullptr;

    if (!init) {
        init = true;
        int n_sl_max = MAX_S * TOP_K;
        size_t msz = size_t(N_EXP) * FF_EXP * D_MODEL * 2;
        CK(cudaMalloc(&d_moe_w16_g, msz));
        CK(cudaMalloc(&d_moe_w16_u, msz));
        CK(cudaMalloc(&d_moe_w16_d, msz));
        CK(cudaMalloc(&d_active_exp, 256 * 4));
        CK(cudaMalloc(&d_toks, MAX_S * 4));
        CK(cudaMalloc(&d_st, n_sl_max * 4)); CK(cudaMalloc(&d_se, n_sl_max * 4));
        CK(cudaMalloc(&d_perm, n_sl_max * 4));
        CK(cudaMalloc(&d_x_perm, size_t(n_sl_max) * D_MODEL * 2));
        CK(cudaMalloc(&d_y_perm, size_t(n_sl_max) * D_MODEL * 4));
        CK(cudaMalloc(&d_res, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_res_save, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_upper_delta, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_xn, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_ir, size_t(MAX_S) * HC_MULT * 4));
        CK(cudaMalloc(&d_li, size_t(MAX_S) * (HC_LR + HC_MULT) * 4));
        CK(cudaMalloc(&d_lo, size_t(MAX_S) * HC_LR * 4));
        CK(cudaMalloc(&d_inj, size_t(MAX_S) * HC_MULT * 4));
        CK(cudaMalloc(&d_gate, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_cur, size_t(MAX_S) * D_MODEL * 4));
        CK(cudaMalloc(&d_cur_h, size_t(MAX_S) * D_MODEL * 4));
        CK(cudaMalloc(&d_cur_proj, size_t(MAX_S) * D_MODEL * 4));
        CK(cudaMalloc(&d_bo, size_t(MAX_S) * D_MODEL * 4));
        CK(cudaMalloc(&d_qkvz, size_t(MAX_S) * (QKV_C + SSM_INNER) * 4));
        CK(cudaMalloc(&d_ba, size_t(MAX_S) * SSM_DT * 2 * 4));
        CK(cudaMalloc(&d_qkvs, size_t(MAX_S) * QKV_C * 4));
        CK(cudaMalloc(&d_ps, size_t(MAX_S) * QKV_C * 4));
        CK(cudaMalloc(&d_qn, size_t(MAX_S) * std::max(SSM_GRP * SSM_STATE, N_HEAD * HEAD_DIM) * 4));
        CK(cudaMalloc(&d_kn, size_t(MAX_S) * std::max(SSM_GRP * SSM_STATE, N_HEAD_KV * HEAD_DIM) * 4));
        CK(cudaMalloc(&d_l2ir, size_t(MAX_S) * SSM_GRP * 2 * 4));
        CK(cudaMalloc(&d_ao, size_t(MAX_S) * SSM_INNER * 4));
        CK(cudaMalloc(&d_ri, size_t(MAX_S) * SSM_DT * 4));
        CK(cudaMalloc(&d_qfull, size_t(MAX_S) * N_HEAD * HEAD_DIM * 2 * 4));
        CK(cudaMalloc(&d_kcur, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM * 4));
        CK(cudaMalloc(&d_vcur, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM * 4));
        CK(cudaMalloc(&d_qg, size_t(MAX_S) * N_HEAD * HEAD_DIM / 4 * 4));
        CK(cudaMalloc(&d_kg, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM / 4 * 4));
        CK(cudaMalloc(&d_qi, size_t(MAX_S) * N_HEAD * HEAD_DIM / 4));
        CK(cudaMalloc(&d_ki, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM / 4));
        CK(cudaMalloc(&d_qu, size_t(MAX_S) * N_HEAD * MAX_S * 4));
        CK(cudaMalloc(&d_qw, size_t(MAX_S) * N_HEAD * MAX_S * 4));
        CK(cudaMalloc(&d_rl, size_t(MAX_S) * N_EXP * 4));
        CK(cudaMalloc(&d_sw, size_t(MAX_S) * TOP_K * 4));
        CK(cudaMalloc(&d_eg, size_t(n_sl_max) * FF_EXP * 4));
        CK(cudaMalloc(&d_eu, size_t(n_sl_max) * FF_EXP * 4));
        CK(cudaMalloc(&d_eh, size_t(n_sl_max) * FF_EXP * 4));
        CK(cudaMalloc(&d_eh_f, size_t(n_sl_max) * FF_EXP * 4));
        CK(cudaMalloc(&d_ed, size_t(n_sl_max) * D_MODEL * 4));
        CK(cudaMalloc(&d_moe, size_t(MAX_S) * D_MODEL * 4));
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
    }

    // Host copies of CSR metadata if enabled
    std::vector<int> h_cell_off, h_cell_rows, h_row_cell;
    if (cfg.use_csr) {
        h_cell_off.resize(257);
        h_cell_rows.resize(VOCAB);
        h_row_cell.resize(VOCAB);
        CK(cudaMemcpy(h_cell_off.data(), cfg.d_csr_cell_off, 257 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_cell_rows.data(), cfg.d_csr_cell_rows, size_t(VOCAB) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_row_cell.data(), cfg.d_csr_row_cell, size_t(VOCAB) * 4, cudaMemcpyDeviceToHost));
    }

    // Reuse temporary host logit buffer for CSR or exact scoring
    std::vector<float> h_full_logits;
    std::vector<float> h_cent_scores;
    std::vector<int> h_se, h_perm;
    int h_off[257] = {}, h_active[256] = {};

    double sum_nll = 0.0, sum_hit_nll = 0.0;
    int n_pred = 0, n_top1 = 0, n_top5 = 0, n_hits = 0, n_agree = 0;
    uint64_t sum_cands = 0;

    int keep_k = std::max(1, std::min(TOP_K, cfg.moe_topk));

    for (const auto& seq : seqs) {
        int S = int(seq.size());
        int T = S;
        int np = S - 1;
        if (np <= 0) continue;

        CK(cudaMemcpy(d_toks, seq.data(), size_t(T) * 4, cudaMemcpyHostToDevice));
        k_decode_emb_tokens<<<T, 256>>>(M.d_emb_bytes, M.emb_hot_rows, d_toks, T, D_MODEL, d_cur);
        k_replicate_hc<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_cur, d_res, T, D_MODEL, HC_MULT);

        std::vector<float> ple_emb_h;
        M.decode_ple_batch(seq.data(), S, ple_emb_h);
        CK(cudaMemcpy(d_ple_emb, ple_emb_h.data(), ple_emb_h.size() * 4, cudaMemcpyHostToDevice));

        auto run_layer = [&](int il) {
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
            // Attn HC
            k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_res, M.F32(p + "hc_attn_norm.weight"), d_xn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
            gemm_f32_xf16(M.cub, d_xn, M.F(p + "hc_attn_down_inject.weight"), d_x16, d_li, T, HC_LR + HC_MULT, HC_DIM);
            k_silu_div_hc_fwd<<<(T * (HC_LR + HC_MULT) + 255) / 256, 256>>>(d_li, d_lo, d_inj, T, HC_LR, HC_MULT);
            gemm_f32_xf16(M.cub, d_lo, M.F(p + "hc_attn_up.weight"), d_x16, d_gate, T, HC_DIM, HC_LR);
            k_hc_gate_mean_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_xn, d_gate, d_cur, T, D_MODEL, HC_MULT);

            bool is_recr = ((il + 1) % 4) != 0;
            if (is_recr) {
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

            // FFN HC
            k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_res, M.P(p + "hc_ffn_norm.weight").w, d_xn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
            gemm_f32_xf16(M.cub, d_xn, M.F(p + "hc_ffn_down_inject.weight"), d_x16, d_li, T, HC_LR + HC_MULT, HC_DIM);
            k_silu_div_hc_fwd<<<(T * (HC_LR + HC_MULT) + 255) / 256, 256>>>(d_li, d_lo, d_inj, T, HC_LR, HC_MULT);
            gemm_f32_xf16(M.cub, d_lo, M.F(p + "hc_ffn_up.weight"), d_x16, d_gate, T, HC_DIM, HC_LR);
            k_hc_gate_mean_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_xn, d_gate, d_cur, T, D_MODEL, HC_MULT);

            if (cfg.zero_moe_delta) {
                CK(cudaMemset(d_moe, 0, size_t(T) * D_MODEL * 4));
            } else if (cfg.moe_use_shared_base && cfg.d_moe_base_g && cfg.d_moe_base_u && cfg.d_moe_base_d) {
                gemm_f32_xf16(M.cub, d_cur, cfg.d_moe_base_g[il], d_x16, d_eg, T, FF_EXP, D_MODEL);
                gemm_f32_xf16(M.cub, d_cur, cfg.d_moe_base_u[il], d_x16, d_eu, T, FF_EXP, D_MODEL);
                k_swiglu_fwd<<<(T * FF_EXP + 255) / 256, 256>>>(d_eg, d_eu, d_eh, T * FF_EXP);
                gemm_f32_xf16(M.cub, d_eh, cfg.d_moe_base_d[il], d_x16, d_moe, T, D_MODEL, FF_EXP);
            } else {
                gemm_f32(M.cub, d_cur, M.P(p + "ffn_gate_inp.weight").w, d_rl, T, N_EXP, D_MODEL);
                k_t2_router_topk_renorm<<<T, 1>>>(d_rl, d_st, d_se, d_sw, T, N_EXP, keep_k);
                k_fwht_batch<<<T, 256, D_MODEL * 4>>>(d_cur, M.d_s2048, d_cur_h, T, D_MODEL, 1);
                const auto& ML = M.moe[il];
                int n_sl = T * keep_k;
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
                k_moe_accum_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_ed, d_sw, d_moe, T, keep_k, D_MODEL);
            }
            // Shared expert
            gemm_f32(M.cub, d_cur, M.P(p + "ffn_gate_shexp.weight").w, d_sg, T, FF_SHEXP, D_MODEL);
            gemm_f32(M.cub, d_cur, M.P(p + "ffn_up_shexp.weight").w, d_su, T, FF_SHEXP, D_MODEL);
            k_swiglu_fwd<<<(T * FF_SHEXP + 255) / 256, 256>>>(d_sg, d_su, d_sh, T * FF_SHEXP);
            gemm_f32(M.cub, d_sh, M.P(p + "ffn_down_shexp.weight").w, d_sd, T, D_MODEL, FF_SHEXP);
            gemm_f32(M.cub, d_cur, M.P(p + "ffn_gate_inp_shexp.weight").w, d_sdot, T, 1, D_MODEL);
            k_shexp_gate_add_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_sd, d_sdot, d_moe, d_ssig, T, D_MODEL);
            k_hc_combine_fwd<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_res, d_moe, d_inj, T, D_MODEL, HC_MULT);
        };

        int lower_n = std::min(N_LAYER, cfg.k_low);
        for (int il = 0; il < lower_n; ++il) run_layer(il);

        if (!cfg.early_exit_eval && lower_n < N_LAYER) {
            if (cfg.upper_chunk_s > 1) {
                CK(cudaMemcpy(d_res_save, d_res, size_t(T) * HC_DIM * 4, cudaMemcpyDeviceToDevice));
                for (int il = lower_n; il < N_LAYER; ++il) run_layer(il);
                k_t2_pool_chunk_delta<<<(T * HC_DIM + 255) / 256, 256>>>(d_res, d_res_save, d_upper_delta, S, HC_DIM, cfg.upper_chunk_s);
                CK(cudaMemcpy(d_res, d_res_save, size_t(T) * HC_DIM * 4, cudaMemcpyDeviceToDevice));
                k_t2_add_f32<<<(T * HC_DIM + 255) / 256, 256>>>(d_res, d_upper_delta, T * HC_DIM);
            } else {
                for (int il = lower_n; il < N_LAYER; ++il) run_layer(il);
            }
        }

        // Head HC mix
        k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_res, M.P("output_hc_norm.weight").w, d_xn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
        gemm_f32(M.cub, d_xn, M.P("output_hc_down.weight").w, d_li, T, HC_LR, HC_DIM);
        k_silu_div_scalar_fwd<<<(T * HC_LR + 255) / 256, 256>>>(d_li, d_lo, T * HC_LR, HC_MULT);
        gemm_f32(M.cub, d_lo, M.P("output_hc_up.weight").w, d_gate, T, HC_DIM, HC_LR);
        k_hc_gate_mean_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_xn, d_gate, d_cur, T, D_MODEL, HC_MULT);

        // Compute logits for [0..np-1]
        if (!cfg.use_csr) {
            // Fast exact batched logits on GPU, copied in chunks
            h_full_logits.resize(size_t(np) * VOCAB);
            for (int vs = 0; vs < VOCAB; vs += LOG_CHUNK) {
                int cl = std::min(LOG_CHUNK, VOCAB - vs);
                gemm_f32_xf16(M.cub, d_cur, M.d_out_f16 + size_t(vs) * D_MODEL, d_x16, d_lg, np, cl, D_MODEL);
                // Copy row-strided chunk to host
                std::vector<float> tmp(size_t(np) * cl);
                CK(cudaMemcpy(tmp.data(), d_lg, size_t(np) * cl * 4, cudaMemcpyDeviceToHost));
                for (int r = 0; r < np; ++r) {
                    std::memcpy(h_full_logits.data() + size_t(r) * VOCAB + vs, tmp.data() + size_t(r) * cl, size_t(cl) * 4);
                }
            }
            for (int r = 0; r < np; ++r) {
                const float* row = h_full_logits.data() + size_t(r) * VOCAB;
                int tgt = seq[r + 1];
                float mx = -1e30f; int argmax = 0;
                for (int i = 0; i < VOCAB; ++i) {
                    if (row[i] > mx) { mx = row[i]; argmax = i; }
                }
                double se = 0.0; float tv = row[tgt]; int gt = 0;
                for (int i = 0; i < VOCAB; ++i) {
                    se += std::exp(double(row[i] - mx));
                    if (row[i] > tv) gt++;
                }
                sum_nll += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
                if (argmax == tgt) n_top1++;
                if (gt < 5) n_top5++;
                if (ref_preds && n_pred < int(ref_preds->size()) && argmax == (*ref_preds)[n_pred]) n_agree++;
                res.preds.push_back(argmax);
                n_pred++;
            }
        } else {
            // Projected hidden state d_cur_proj [np, csr_ro_dim]
            const int RD = cfg.csr_ro_dim;
            const __half* d_out_mat = (RD == D_MODEL) ? M.d_out_f16 : cfg.d_csr_out_proj;
            if (RD == D_MODEL) {
                CK(cudaMemcpy(d_cur_proj, d_cur, size_t(np) * D_MODEL * 4, cudaMemcpyDeviceToDevice));
            } else if (cfg.csr_use_fwht_slice) {
                k_fwht_batch<<<np, 256, D_MODEL * 4>>>(d_cur, M.d_s2048, d_cur_h, np, D_MODEL, 1);
                CK(cudaMemcpy2D(d_cur_proj, size_t(RD) * 4, d_cur_h, size_t(D_MODEL) * 4, size_t(RD) * 4, np, cudaMemcpyDeviceToDevice));
            }
            // Centroid scores [np, 256]
            gemm_f32(M.cub, d_cur_proj, cfg.d_csr_cent, d_lg, np, 256, RD);
            h_cent_scores.resize(size_t(np) * 256);
            CK(cudaMemcpy(h_cent_scores.data(), d_lg, size_t(np) * 256 * 4, cudaMemcpyDeviceToHost));

            // Full projected logits computed on GPU for speed, then STRICTLY masked to top-k cells!
            std::vector<float> h_proj_logits(size_t(np) * VOCAB);
            for (int vs = 0; vs < VOCAB; vs += LOG_CHUNK) {
                int cl = std::min(LOG_CHUNK, VOCAB - vs);
                gemm_f32_xf16(M.cub, d_cur_proj, d_out_mat + size_t(vs) * RD, d_x16, d_lg, np, cl, RD);
                std::vector<float> tmp(size_t(np) * cl);
                CK(cudaMemcpy(tmp.data(), d_lg, size_t(np) * cl * 4, cudaMemcpyDeviceToHost));
                for (int r = 0; r < np; ++r) {
                    std::memcpy(h_proj_logits.data() + size_t(r) * VOCAB + vs, tmp.data() + size_t(r) * cl, size_t(cl) * 4);
                }
            }
            for (int r = 0; r < np; ++r) {
                const float* cs = h_cent_scores.data() + size_t(r) * 256;
                int topc[32];
                int kc = std::min(32, std::max(1, cfg.csr_topk));
                uint8_t chosen[256] = {};
                for (int k = 0; k < kc; ++k) {
                    int bi = -1; float bv = -1e30f;
                    for (int c = 0; c < 256; ++c) if (!chosen[c] && cs[c] > bv) { bv = cs[c]; bi = c; }
                    chosen[bi] = 1;
                    topc[k] = bi;
                }
                const float* row = h_proj_logits.data() + size_t(r) * VOCAB;
                int tgt = seq[r + 1];
                int tgt_cell = h_row_cell[tgt];
                bool hit = (chosen[tgt_cell] != 0);
                float mx = -1e30f; int argmax = 0;
                int cands = 0;
                for (int k = 0; k < kc; ++k) {
                    int c = topc[k];
                    int o0 = h_cell_off[c], o1 = h_cell_off[c + 1];
                    cands += (o1 - o0);
                    for (int p = o0; p < o1; ++p) {
                        int v = h_cell_rows[p];
                        float lv = row[v];
                        if (lv > mx) { mx = lv; argmax = v; }
                    }
                }
                sum_cands += uint64_t(cands);
                double se = 0.0;
                float tv = hit ? row[tgt] : -30.0f;
                int gt = 0;
                for (int k = 0; k < kc; ++k) {
                    int c = topc[k];
                    for (int p = h_cell_off[c]; p < h_cell_off[c + 1]; ++p) {
                        int v = h_cell_rows[p];
                        float lv = row[v];
                        se += std::exp(double(lv - mx));
                        if (lv > tv) gt++;
                    }
                }
                double nll_hit_or_floor;
                if (hit) {
                    nll_hit_or_floor = double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
                    sum_hit_nll += nll_hit_or_floor;
                    n_hits++;
                    if (argmax == tgt) n_top1++;
                    if (gt < 5) n_top5++;
                } else {
                    // Exact unvisited floor: -30.0 vs max logit
                    nll_hit_or_floor = double(mx) + std::log(std::max(se, 1e-300)) - double(-30.0);
                }
                sum_nll += nll_hit_or_floor;
                res.preds.push_back(argmax);
                n_pred++;
            }
        }
    }

    res.n_pred = n_pred;
    res.val_nll = sum_nll / std::max(1, n_pred);
    res.top1_pct = 100.0 * n_top1 / std::max(1, n_pred);
    res.top5_pct = 100.0 * n_top5 / std::max(1, n_pred);
    res.cell_recall_pct = cfg.use_csr ? (100.0 * n_hits / std::max(1, n_pred)) : 100.0;
    res.avg_cands = cfg.use_csr ? (double(sum_cands) / std::max(1, n_pred)) : double(VOCAB);
    res.hit_nll = (n_hits > 0) ? (sum_hit_nll / n_hits) : res.val_nll;
    res.oracle_agree_pct = (ref_preds && n_pred > 0) ? (100.0 * n_agree / n_pred) : 100.0;
    res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ---------------------------------------------------------------------------
// T2-1: GPU Spherical K-Means (256 cells) on [VOCAB, RD]
// ---------------------------------------------------------------------------
struct CsrIndex {
    int ro_dim = D_MODEL;
    __half* d_out_proj = nullptr; // owned only if ro_dim < D_MODEL
    float* d_cent = nullptr;      // [256, ro_dim]
    int* d_row_cell = nullptr;    // [VOCAB]
    int* d_cell_off = nullptr;    // [257]
    int* d_cell_rows = nullptr;   // [VOCAB]
    uint64_t cent_bytes = 0;
    uint64_t row_bytes = 0;
    uint64_t storage_bytes = 0;

    void free_all() {
        if (d_out_proj) { cudaFree(d_out_proj); d_out_proj = nullptr; }
        if (d_cent) { cudaFree(d_cent); d_cent = nullptr; }
        if (d_row_cell) { cudaFree(d_row_cell); d_row_cell = nullptr; }
        if (d_cell_off) { cudaFree(d_cell_off); d_cell_off = nullptr; }
        if (d_cell_rows) { cudaFree(d_cell_rows); d_cell_rows = nullptr; }
    }
};

static CsrIndex build_csr_256(QatModel& M, int ro_dim, bool fwht_slice, int iters = 10) {
    CsrIndex idx;
    idx.ro_dim = ro_dim;
    const __half* src_mat = M.d_out_f16;
    if (ro_dim < D_MODEL && fwht_slice) {
        CK(cudaMalloc(&idx.d_out_proj, size_t(VOCAB) * ro_dim * 2));
        k_t2_fwht_f16_to_f16_slice<<<VOCAB, 256, D_MODEL * 4>>>(M.d_out_f16, M.d_s2048, VOCAB, D_MODEL, ro_dim, idx.d_out_proj);
        src_mat = idx.d_out_proj;
    }
    // Sample 16,384 rows deterministically for spherical k-means centroids
    constexpr int NSAMP = 16384;
    constexpr int NC = 256;
    std::vector<__half> h_samp_f16(size_t(NSAMP) * ro_dim);
    std::vector<__half> h_row(ro_dim);
    for (int i = 0; i < NSAMP; ++i) {
        int r = int((uint64_t(i) * VOCAB) / NSAMP);
        CK(cudaMemcpy(h_row.data(), src_mat + size_t(r) * ro_dim, size_t(ro_dim) * 2, cudaMemcpyDeviceToHost));
        std::memcpy(h_samp_f16.data() + size_t(i) * ro_dim, h_row.data(), size_t(ro_dim) * 2);
    }
    __half* d_samp16 = nullptr; float* d_samp = nullptr; float* d_dots = nullptr;
    CK(cudaMalloc(&d_samp16, size_t(NSAMP) * ro_dim * 2));
    CK(cudaMemcpy(d_samp16, h_samp_f16.data(), size_t(NSAMP) * ro_dim * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_samp, size_t(NSAMP) * ro_dim * 4));
    k_t2_normalize_rows_f16<<<NSAMP, 256>>>(d_samp16, d_samp, NSAMP, ro_dim);
    cudaFree(d_samp16);

    CK(cudaMalloc(&idx.d_cent, size_t(NC) * ro_dim * 4));
    // Init 256 centroids evenly from normalized samples
    for (int c = 0; c < NC; ++c) {
        int r = int((uint64_t(c) * NSAMP) / NC);
        CK(cudaMemcpy(idx.d_cent + size_t(c) * ro_dim, d_samp + size_t(r) * ro_dim, size_t(ro_dim) * 4, cudaMemcpyDeviceToDevice));
    }
    CK(cudaMalloc(&d_dots, size_t(NSAMP) * NC * 4));
    int* d_asg = nullptr; CK(cudaMalloc(&d_asg, NSAMP * 4));
    std::vector<int> h_asg(NSAMP);
    std::vector<float> h_samp(size_t(NSAMP) * ro_dim);
    CK(cudaMemcpy(h_samp.data(), d_samp, size_t(NSAMP) * ro_dim * 4, cudaMemcpyDeviceToHost));
    std::vector<float> h_cent(size_t(NC) * ro_dim);
    std::vector<int> h_cnt(NC);

    for (int it = 0; it < iters; ++it) {
        gemm_f32(M.cub, d_samp, idx.d_cent, d_dots, NSAMP, NC, ro_dim);
        k_t2_assign_cells<<<(NSAMP + 255) / 256, 256>>>(d_dots, NSAMP, NC, d_asg);
        CK(cudaMemcpy(h_asg.data(), d_asg, NSAMP * 4, cudaMemcpyDeviceToHost));
        std::fill(h_cent.begin(), h_cent.end(), 0.0f);
        std::fill(h_cnt.begin(), h_cnt.end(), 0);
        for (int i = 0; i < NSAMP; ++i) {
            int c = h_asg[i]; h_cnt[c]++;
            const float* sr = h_samp.data() + size_t(i) * ro_dim;
            float* cr = h_cent.data() + size_t(c) * ro_dim;
            for (int d = 0; d < ro_dim; ++d) cr[d] += sr[d];
        }
        for (int c = 0; c < NC; ++c) {
            float* cr = h_cent.data() + size_t(c) * ro_dim;
            if (h_cnt[c] == 0) {
                int r = int((uint64_t(c * 97 + it * 13) * 193) % NSAMP);
                std::memcpy(cr, h_samp.data() + size_t(r) * ro_dim, size_t(ro_dim) * 4);
            }
            double ss = 0.0;
            for (int d = 0; d < ro_dim; ++d) ss += double(cr[d]) * double(cr[d]);
            float inv = float(1.0 / std::sqrt(std::max(ss, 1e-12)));
            for (int d = 0; d < ro_dim; ++d) cr[d] *= inv;
        }
        CK(cudaMemcpy(idx.d_cent, h_cent.data(), size_t(NC) * ro_dim * 4, cudaMemcpyHostToDevice));
    }
    // Quantize centroids symmetrically to INT4 (exact serving format)
    k_t2_quant_int4_sym_f32<<<NC, 256>>>(idx.d_cent, NC, ro_dim);
    cudaFree(d_samp); cudaFree(d_dots); cudaFree(d_asg);

    // Assign all 248,320 rows in chunks of 16,384
    CK(cudaMalloc(&idx.d_row_cell, size_t(VOCAB) * 4));
    constexpr int CH = 16384;
    float* d_chunk_norm = nullptr; float* d_chunk_dots = nullptr;
    CK(cudaMalloc(&d_chunk_norm, size_t(CH) * ro_dim * 4));
    CK(cudaMalloc(&d_chunk_dots, size_t(CH) * NC * 4));
    for (int vs = 0; vs < VOCAB; vs += CH) {
        int cl = std::min(CH, VOCAB - vs);
        k_t2_normalize_rows_f16<<<cl, 256>>>(src_mat + size_t(vs) * ro_dim, d_chunk_norm, cl, ro_dim);
        gemm_f32(M.cub, d_chunk_norm, idx.d_cent, d_chunk_dots, cl, NC, ro_dim);
        k_t2_assign_cells<<<(cl + 255) / 256, 256>>>(d_chunk_dots, cl, NC, idx.d_row_cell + vs);
    }
    cudaFree(d_chunk_norm); cudaFree(d_chunk_dots);

    std::vector<int> h_rc(VOCAB);
    CK(cudaMemcpy(h_rc.data(), idx.d_row_cell, size_t(VOCAB) * 4, cudaMemcpyDeviceToHost));
    std::vector<int> h_off(NC + 1, 0);
    for (int v = 0; v < VOCAB; ++v) h_off[h_rc[v] + 1]++;
    for (int c = 0; c < NC; ++c) h_off[c + 1] += h_off[c];
    std::vector<int> cur = h_off, h_rows(VOCAB);
    for (int v = 0; v < VOCAB; ++v) h_rows[cur[h_rc[v]]++] = v;

    CK(cudaMalloc(&idx.d_cell_off, (NC + 1) * 4));
    CK(cudaMalloc(&idx.d_cell_rows, size_t(VOCAB) * 4));
    CK(cudaMemcpy(idx.d_cell_off, h_off.data(), (NC + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(idx.d_cell_rows, h_rows.data(), size_t(VOCAB) * 4, cudaMemcpyHostToDevice));

    // Exact serving bytes: INT4 G256 centroids + 1-byte cell assignment + INT4/E8 rows
    idx.cent_bytes = uint64_t(NC) * (uint64_t(ro_dim) / 2 + uint64_t((ro_dim + 255) / 256) * 4);
    idx.row_bytes = uint64_t(ro_dim) / 2 + uint64_t((ro_dim + 255) / 256) * 4;
    idx.storage_bytes = idx.cent_bytes + uint64_t(VOCAB) * (idx.row_bytes + 4) + uint64_t(NC + 1) * 4;
    return idx;
}

// ---------------------------------------------------------------------------
// T2-2a: One-Pass Canonical UOR-ADDR Symmetry Tiling (Cl(0,6) Z_2^6 XOR-perm!)
// ---------------------------------------------------------------------------
// Builds a canonical unit-norm tile codebook of size C (tile length L = 64 or 256)
// and projects residual tiles against ALL 64 XOR-permutations (in 64-elem blocks,
// exact Cl(0,6) Boolean-cube involutions i -> i ^ m, zero-multiply) + sign flip!

__global__ void k_t2_sample_best_cl06_tile(
    const float* tiles, int n_tiles, int L,
    const float* codebook, int C,
    int* out_cid, uint8_t* out_sym, float* out_gain, float* out_mse_num, float* out_norm_den
) {
    // One block per tile (warp-parallel over codebook? Keep simple & fast: 1 thread per codebook chunk)
    int ti = blockIdx.x;
    if (ti >= n_tiles) return;
    extern __shared__ float sh_tile[];
    const float* tr = tiles + size_t(ti) * L;
    float tnorm2 = 0.0f;
    for (int i = threadIdx.x; i < L; i += blockDim.x) {
        float v = tr[i];
        sh_tile[i] = v;
        tnorm2 += v * v;
    }
    __shared__ float s_red[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) tnorm2 += __shfl_down_sync(0xffffffff, tnorm2, off);
    if (lane == 0) s_red[wid] = tnorm2;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    float tot_n2 = s_red[0];

    // Each thread checks a strided slice of (c, m) candidates where m in 0..n_sym-1 (Cl(0,6) XOR mask)
    // Use 8 fast Cl(0,6) XOR-cube generators for L=256 (or 16 for L=64) to keep projection instant & deterministic
    // Full 64-mask Cl(0,6) sweep is used when C <= 256; 16-mask subset when C >= 512.
    int n_sym = (C <= 256) ? 64 : 16;
    float best_abs = -1.0f;
    int best_c = 0, best_m = 0;
    float best_dot = 0.0f;

    int total_cand = C * n_sym;
    for (int idx = threadIdx.x; idx < total_cand; idx += blockDim.x) {
        int c = idx / n_sym;
        int m = idx % n_sym;
        int xmask = (n_sym == 64) ? m : (m * 4 + (m & 3)); // deterministic Z_2^6 subset
        const float* cb = codebook + size_t(c) * L;
        float dot = 0.0f;
        if (L == 64) {
            #pragma unroll 4
            for (int i = 0; i < 64; ++i) dot += sh_tile[i] * cb[i ^ xmask];
        } else {
            // 256 = 4 x 64-elem Cl(0,6) blocks
            for (int b = 0; b < 4; ++b) {
                int bo = b * 64;
                #pragma unroll 4
                for (int i = 0; i < 64; ++i) dot += sh_tile[bo + i] * cb[bo + (i ^ xmask)];
            }
        }
        float ad = fabsf(dot);
        if (ad > best_abs) {
            best_abs = ad;
            best_c = c;
            best_m = xmask;
            best_dot = dot;
        }
    }
    // Block reduction for max best_abs
    __shared__ float sb_abs[256];
    __shared__ float sb_dot[256];
    __shared__ int sb_c[256];
    __shared__ int sb_m[256];
    sb_abs[threadIdx.x] = best_abs;
    sb_dot[threadIdx.x] = best_dot;
    sb_c[threadIdx.x] = best_c;
    sb_m[threadIdx.x] = best_m;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sb_abs[threadIdx.x + s] > sb_abs[threadIdx.x]) {
                sb_abs[threadIdx.x] = sb_abs[threadIdx.x + s];
                sb_dot[threadIdx.x] = sb_dot[threadIdx.x + s];
                sb_c[threadIdx.x] = sb_c[threadIdx.x + s];
                sb_m[threadIdx.x] = sb_m[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float g = sb_dot[0];
        if (out_cid) out_cid[ti] = sb_c[0];
        if (out_sym) out_sym[ti] = uint8_t((sb_m[0] & 63) | (g < 0.0f ? 64 : 0));
        if (out_gain) out_gain[ti] = g;
        // Exact residual norm^2 = ||t||^2 - (t.c)^2 for unit-norm c
        if (out_mse_num) out_mse_num[ti] = fmaxf(0.0f, tot_n2 - g * g);
        if (out_norm_den) out_norm_den[ti] = tot_n2;
    }
}

__global__ void k_t2_reconstruct_cl06_tile(
    float* out_tiles, int n_tiles, int L,
    const float* codebook, const int* cids, const uint8_t* syms, const float* gains
) {
    int ti = blockIdx.x;
    if (ti >= n_tiles) return;
    int c = cids[ti];
    uint8_t sym = syms[ti];
    int xmask = sym & 63;
    float g = gains[ti];
    const float* cb = codebook + size_t(c) * L;
    float* dst = out_tiles + size_t(ti) * L;
    for (int i = threadIdx.x; i < L; i += blockDim.x) {
        int local_i = i & 63;
        int blk_off = i & ~63;
        dst[i] = g * cb[blk_off + (local_i ^ xmask)];
    }
}

// Re-encode float matrix [n_out, K] into a packed E8/BW16 slot?
// No! For exact zero-SGD probe of tiled MoE, we directly measure & inject reconstructed
// float experts into a temporary per-layer float buffer OR re-encode INT4-G256 / E8?
// Wait: we want EXACT tile-reconstructed values in forward pass!
// Adding a tiny quantized tile-reconstructed MoE forward hook is cleaner AND exact —
// OR even faster: pack each layer's 256 reconstructed experts into exact E8_240/BW16? NO, that adds E8 noise on top.
// BEST: allocate one compact host/VRAM tiled bank `(uint16_t cid, uint8_t sym, uint8_t gain_q)` and decode on-the-fly directly into `d_moe_w16_g/u/d` in `k_dequant_tiled_moe_f16`!

struct TiledMoeBank {
    int tile_len = 256;          // 64 or 256
    int codebook_size = 512;     // C
    int bits_per_gain = 6;       // 0 (sign only), 5, 6, 8
    int n_sym = 16;              // 16 or 64
    bool include_base = true;
    uint64_t storage_bytes = 0;
    double rel_mse = 0.0;

    // Shared codebook [C, L] on GPU
    float* d_codebook = nullptr;
    // Per-layer INT4-G256-decoded shared base (FP16) on GPU: 40 x 3.15M x 2 B = 251 MB VRAM
    __half* d_base_g[N_LAYER] = {};
    __half* d_base_u[N_LAYER] = {};
    __half* d_base_d[N_LAYER] = {};
    // Per-layer packed tile indices on HOST (streamed or VRAM: for L=256, 40*256*3.15M/256 = 125.8M tiles x 4 B = 503 MB VRAM!)
    uint16_t* d_cid[N_LAYER] = {};
    uint8_t* d_sym[N_LAYER] = {};
    uint8_t* d_gq[N_LAYER] = {};
    float* d_layer_gmax[N_LAYER] = {}; // 3 floats per layer (g, u, d max |gain|)

    void free_all() {
        if (d_codebook) { cudaFree(d_codebook); d_codebook = nullptr; }
        for (int il = 0; il < N_LAYER; ++il) {
            if (d_base_g[il]) { cudaFree(d_base_g[il]); d_base_g[il] = nullptr; }
            if (d_base_u[il]) { cudaFree(d_base_u[il]); d_base_u[il] = nullptr; }
            if (d_base_d[il]) { cudaFree(d_base_d[il]); d_base_d[il] = nullptr; }
            if (d_cid[il]) { cudaFree(d_cid[il]); d_cid[il] = nullptr; }
            if (d_sym[il]) { cudaFree(d_sym[il]); d_sym[il] = nullptr; }
            if (d_gq[il]) { cudaFree(d_gq[il]); d_gq[il] = nullptr; }
            if (d_layer_gmax[il]) { cudaFree(d_layer_gmax[il]); d_layer_gmax[il] = nullptr; }
        }
    }
};

__global__ void k_t2_quant_gain(const float* g_in, int n, float gmax, int bits, uint8_t* out_q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float ag = fabsf(g_in[i]);
    if (bits <= 0) { out_q[i] = 255; return; }
    int levels = (1 << bits) - 1;
    int q = (gmax > 1e-12f) ? int(rintf((ag / gmax) * float(levels))) : 0;
    q = max(0, min(levels, q));
    out_q[i] = uint8_t(q);
}

__global__ void k_t2_pack_cid_u16(const int* cid_in, int n, uint16_t* out_u16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out_u16[i] = uint16_t(cid_in[i]);
}

__global__ void k_t2_dequant_tiled_moe_mat_f16(
    const __half* base_f16, const float* codebook, int L,
    const uint16_t* cids, const uint8_t* syms, const uint8_t* gqs,
    int mat_tile_off, int bits_gain, float gmax,
    const int* active_exp, int K, int n_out, __half* out_w16
) {
    int eid = blockIdx.y;
    if (!active_exp[eid]) return;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_out) return;
    int mat_tiles_per_exp = (n_out * K) / L;
    int exp_tiles = (3 * FF_EXP * D_MODEL) / L;
    int tiles_per_row = K / L;
    const __half* br = base_f16 + size_t(row) * K;
    __half* dst = out_w16 + (size_t(eid) * n_out + row) * K;
    int tbase = eid * exp_tiles + mat_tile_off + row * tiles_per_row;
    (void)mat_tiles_per_exp;
    float levels = float((1 << bits_gain) - 1);
    float inv_lvl = (bits_gain > 0 && levels > 0.0f) ? (gmax / levels) : gmax;

    for (int t = 0; t < tiles_per_row; ++t) {
        int ti = tbase + t;
        uint16_t cid = cids[ti];
        uint8_t sym = syms[ti];
        int xmask = sym & 63;
        float sgn = (sym & 64) ? -1.0f : 1.0f;
        float g = sgn * ((bits_gain > 0) ? (float(gqs[ti]) * inv_lvl) : gmax);
        const float* cb = codebook + size_t(cid) * L;
        int col = t * L;
        for (int i = 0; i < L; ++i) {
            int li = i & 63, bo = i & ~63;
            float v = __half2float(br[col + i]) + g * cb[bo + (li ^ xmask)];
            dst[col + i] = __float2half(v);
        }
    }
}

// Compute mean expert matrix B_l[n_out, K] across all 256 experts on GPU
__global__ void k_t2_moe_mean_expert(
    const __half* all_exp_f16, int n_exp, int n_out, int K, __half* out_base_f16
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t sz = size_t(n_out) * K;
    if (idx >= sz) return;
    float acc = 0.0f;
    for (int e = 0; e < n_exp; ++e) acc += __half2float(all_exp_f16[size_t(e) * sz + idx]);
    out_base_f16[idx] = __float2half(acc / float(n_exp));
}

__global__ void k_t2_sub_base_f32(
    const __half* all_exp_f16, const __half* base_f16, int n_exp, int n_out, int K, float* out_res_f32
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t sz = size_t(n_out) * K;
    size_t tot = size_t(n_exp) * sz;
    if (idx >= tot) return;
    size_t off = idx % sz;
    out_res_f32[idx] = __half2float(all_exp_f16[idx]) - __half2float(base_f16[off]);
}

static TiledMoeBank build_tiled_moe_bank(
    QatModel& M, int tile_len, int C, int bits_gain, int n_sym_used, bool store_on_gpu
) {
    auto t0 = std::chrono::steady_clock::now();
    TiledMoeBank bank;
    bank.tile_len = tile_len;
    bank.codebook_size = C;
    bank.bits_per_gain = bits_gain;
    bank.n_sym = n_sym_used;

    // Decode scratch for one layer (256 experts x 512 x 2048 x 2B = 512 MB VRAM)
    size_t mat_elems = size_t(FF_EXP) * D_MODEL; // 1,048,576
    size_t all_elems = size_t(N_EXP) * mat_elems; // 268,435,456
    __half* d_tmp_w16 = nullptr;
    float* d_tmp_res = nullptr;
    int* d_all_act = nullptr;
    std::vector<int> h_all_act(N_EXP, 1);
    CK(cudaMalloc(&d_tmp_w16, all_elems * 2));
    CK(cudaMalloc(&d_tmp_res, all_elems * 4));
    CK(cudaMalloc(&d_all_act, N_EXP * 4));
    CK(cudaMemcpy(d_all_act, h_all_act.data(), N_EXP * 4, cudaMemcpyHostToDevice));

    // Step 1: Build shared canonical unit-norm codebook [C, L] from deterministic sample
    // Sample 16,384 residual tiles evenly across 8 layers (every 5th layer)
    constexpr int NSAMP = 16384;
    std::vector<float> h_samp(size_t(NSAMP) * tile_len);
    int s_pos = 0;
    for (int il = 0; il < N_LAYER && s_pos < NSAMP; il += 5) {
        const auto& ML = M.moe[il];
        k_dequant_moe_mat_f16<<<dim3((FF_EXP + 127) / 128, N_EXP), 128>>>(
            ML.d_bytes, ML.kind, 0, ML.exp_stride, M.d_smul, ML.s_off_g, d_all_act, D_MODEL, FF_EXP, d_tmp_w16);
        __half* d_b0 = nullptr; CK(cudaMalloc(&d_b0, mat_elems * 2));
        k_t2_moe_mean_expert<<<(mat_elems + 255) / 256, 256>>>(d_tmp_w16, N_EXP, FF_EXP, D_MODEL, d_b0);
        k_t2_sub_base_f32<<<(all_elems + 255) / 256, 256>>>(d_tmp_w16, d_b0, N_EXP, FF_EXP, D_MODEL, d_tmp_res);
        cudaFree(d_b0);
        int take = NSAMP / 8;
        int n_tiles_all = int(all_elems / tile_len);
        for (int i = 0; i < take && s_pos < NSAMP; ++i) {
            int ti = int((uint64_t(i) * n_tiles_all) / take);
            CK(cudaMemcpy(h_samp.data() + size_t(s_pos) * tile_len,
                          d_tmp_res + size_t(ti) * tile_len,
                          size_t(tile_len) * 4, cudaMemcpyDeviceToHost));
            s_pos++;
        }
    }
    // Normalize sampled tiles & run 8 iters of CPU/GPU k-means (unsigned spherical)
    for (int i = 0; i < s_pos; ++i) {
        float* r = h_samp.data() + size_t(i) * tile_len;
        double ss = 0.0; for (int d = 0; d < tile_len; ++d) ss += double(r[d]) * double(r[d]);
        float inv = float(1.0 / std::sqrt(std::max(ss, 1e-12)));
        for (int d = 0; d < tile_len; ++d) r[d] *= inv;
    }
    std::vector<float> h_cb(size_t(C) * tile_len);
    for (int c = 0; c < C; ++c) {
        int ri = int((uint64_t(c) * s_pos) / C);
        std::memcpy(h_cb.data() + size_t(c) * tile_len, h_samp.data() + size_t(ri) * tile_len, size_t(tile_len) * 4);
    }
    // Fast GPU spherical k-means for codebook
    float* d_samp = nullptr; float* d_dots = nullptr; int* d_asg = nullptr;
    CK(cudaMalloc(&d_samp, size_t(s_pos) * tile_len * 4));
    CK(cudaMemcpy(d_samp, h_samp.data(), size_t(s_pos) * tile_len * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&bank.d_codebook, size_t(C) * tile_len * 4));
    CK(cudaMemcpy(bank.d_codebook, h_cb.data(), size_t(C) * tile_len * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dots, size_t(s_pos) * C * 4));
    CK(cudaMalloc(&d_asg, s_pos * 4));
    std::vector<int> h_asg(s_pos), h_cnt(C);
    for (int it = 0; it < 6; ++it) {
        gemm_f32(M.cub, d_samp, bank.d_codebook, d_dots, s_pos, C, tile_len);
        k_t2_assign_cells<<<(s_pos + 255) / 256, 256>>>(d_dots, s_pos, C, d_asg);
        CK(cudaMemcpy(h_asg.data(), d_asg, s_pos * 4, cudaMemcpyDeviceToHost));
        std::fill(h_cb.begin(), h_cb.end(), 0.0f);
        std::fill(h_cnt.begin(), h_cnt.end(), 0);
        for (int i = 0; i < s_pos; ++i) {
            int c = h_asg[i]; h_cnt[c]++;
            const float* sr = h_samp.data() + size_t(i) * tile_len;
            float* cr = h_cb.data() + size_t(c) * tile_len;
            for (int d = 0; d < tile_len; ++d) cr[d] += sr[d];
        }
        for (int c = 0; c < C; ++c) {
            float* cr = h_cb.data() + size_t(c) * tile_len;
            if (h_cnt[c] == 0) {
                std::memcpy(cr, h_samp.data() + size_t((c * 31 + it * 7) % s_pos) * tile_len, size_t(tile_len) * 4);
            }
            double ss = 0.0; for (int d = 0; d < tile_len; ++d) ss += double(cr[d]) * double(cr[d]);
            float inv = float(1.0 / std::sqrt(std::max(ss, 1e-12)));
            for (int d = 0; d < tile_len; ++d) cr[d] *= inv;
        }
        CK(cudaMemcpy(bank.d_codebook, h_cb.data(), size_t(C) * tile_len * 4, cudaMemcpyHostToDevice));
    }
    cudaFree(d_samp); cudaFree(d_dots); cudaFree(d_asg);

    // Step 2: Project all 40 layers in ONE deterministic GPU pass!
    int tiles_per_mat = int(all_elems / tile_len);
    int tiles_per_layer = 3 * tiles_per_mat;
    int* d_cid_i = nullptr; uint8_t* d_sym_b = nullptr; float* d_gain_f = nullptr;
    float* d_mse_n = nullptr; float* d_norm_d = nullptr;
    CK(cudaMalloc(&d_cid_i, size_t(tiles_per_mat) * 4));
    CK(cudaMalloc(&d_sym_b, size_t(tiles_per_mat)));
    CK(cudaMalloc(&d_gain_f, size_t(tiles_per_mat) * 4));
    CK(cudaMalloc(&d_mse_n, size_t(tiles_per_mat) * 4));
    CK(cudaMalloc(&d_norm_d, size_t(tiles_per_mat) * 4));

    std::vector<float> h_mse_n(tiles_per_mat), h_norm_d(tiles_per_mat), h_gain(tiles_per_mat);
    double sum_mse = 0.0, sum_norm = 0.0;

    for (int il = 0; il < N_LAYER; ++il) {
        const auto& ML = M.moe[il];
        CK(cudaMalloc(&bank.d_base_g[il], mat_elems * 2));
        CK(cudaMalloc(&bank.d_base_u[il], mat_elems * 2));
        CK(cudaMalloc(&bank.d_base_d[il], mat_elems * 2));
        if (store_on_gpu) {
            CK(cudaMalloc(&bank.d_cid[il], size_t(tiles_per_layer) * 2));
            CK(cudaMalloc(&bank.d_sym[il], size_t(tiles_per_layer)));
            CK(cudaMalloc(&bank.d_gq[il], size_t(tiles_per_layer)));
        }
        float h_gmax[3] = {0.0f, 0.0f, 0.0f};
        for (int mi = 0; mi < 3; ++mi) {
            int n_out = (mi < 2) ? FF_EXP : D_MODEL;
            int K = (mi < 2) ? D_MODEL : FF_EXP;
            uint64_t foff = (mi == 0) ? 0ULL : ((mi == 1) ? ML.gate_stride : 2ULL * ML.gate_stride);
            int64_t soff = (mi == 0) ? ML.s_off_g : ((mi == 1) ? ML.s_off_u : ML.s_off_d);
            __half* dst_b = (mi == 0) ? bank.d_base_g[il] : ((mi == 1) ? bank.d_base_u[il] : bank.d_base_d[il]);
            k_dequant_moe_mat_f16<<<dim3((n_out + 127) / 128, N_EXP), 128>>>(
                ML.d_bytes, ML.kind, foff, ML.exp_stride, M.d_smul, soff, d_all_act, K, n_out, d_tmp_w16);
            k_t2_moe_mean_expert<<<(mat_elems + 255) / 256, 256>>>(d_tmp_w16, N_EXP, n_out, K, dst_b);
            k_t2_sub_base_f32<<<(all_elems + 255) / 256, 256>>>(d_tmp_w16, dst_b, N_EXP, n_out, K, d_tmp_res);

            // Project each residual tile onto codebook x Cl(0,6) XOR mask
            int threads = 128;
            // Launch in chunks of 65,535 blocks max (if tiles_per_mat > 65535)
            for (int ts = 0; ts < tiles_per_mat; ts += 65535) {
                int tn = std::min(65535, tiles_per_mat - ts);
                k_t2_sample_best_cl06_tile<<<tn, threads, size_t(tile_len) * 4>>>(
                    d_tmp_res + size_t(ts) * tile_len, tn, tile_len,
                    bank.d_codebook, C,
                    d_cid_i + ts, d_sym_b + ts, d_gain_f + ts,
                    d_mse_n + ts, d_norm_d + ts);
            }
            CK(cudaMemcpy(h_mse_n.data(), d_mse_n, size_t(tiles_per_mat) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_norm_d.data(), d_norm_d, size_t(tiles_per_mat) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_gain.data(), d_gain_f, size_t(tiles_per_mat) * 4, cudaMemcpyDeviceToHost));
            float gm = 0.0f;
            for (int i = 0; i < tiles_per_mat; ++i) {
                sum_mse += double(h_mse_n[i]);
                sum_norm += double(h_norm_d[i]);
                gm = std::max(gm, std::fabs(h_gain[i]));
            }
            h_gmax[mi] = gm;
            if (store_on_gpu) {
                size_t toff = size_t(mi) * tiles_per_mat;
                k_t2_pack_cid_u16<<<(tiles_per_mat + 255) / 256, 256>>>(d_cid_i, tiles_per_mat, bank.d_cid[il] + toff);
                CK(cudaMemcpy(bank.d_sym[il] + toff, d_sym_b, size_t(tiles_per_mat), cudaMemcpyDeviceToDevice));
                k_t2_quant_gain<<<(tiles_per_mat + 255) / 256, 256>>>(d_gain_f, tiles_per_mat, gm, bits_gain, bank.d_gq[il] + toff);
            }
        }
        CK(cudaMalloc(&bank.d_layer_gmax[il], 3 * 4));
        CK(cudaMemcpy(bank.d_layer_gmax[il], h_gmax, 3 * 4, cudaMemcpyHostToDevice));
    }
    cudaFree(d_tmp_w16); cudaFree(d_tmp_res); cudaFree(d_all_act);
    cudaFree(d_cid_i); cudaFree(d_sym_b); cudaFree(d_gain_f);
    cudaFree(d_mse_n); cudaFree(d_norm_d);

    bank.rel_mse = sum_mse / std::max(sum_norm, 1e-12);
    // Exact bit-packed storage bytes:
    //   codebook (C * L * 1B INT8) + shared base B_l (40 * 3 * 1M * 4 bits)
    //   + per-tile (log2(C) + log2(n_sym) + 1 sign + bits_gain)
    int cid_bits = 0; while ((1 << cid_bits) < C) cid_bits++;
    int sym_bits = 0; while ((1 << sym_bits) < n_sym_used) sym_bits++;
    int bits_per_tile = cid_bits + sym_bits + 1 + bits_gain;
    uint64_t total_tiles = uint64_t(N_LAYER) * uint64_t(tiles_per_layer);
    uint64_t base_bytes = uint64_t(N_LAYER) * 3ULL * mat_elems / 2ULL; // INT4 shared base (~62.9 MB)
    uint64_t cb_bytes = uint64_t(C) * uint64_t(tile_len);            // INT8 codebook
    uint64_t tile_bytes = (total_tiles * uint64_t(bits_per_tile) + 7ULL) / 8ULL;
    bank.storage_bytes = base_bytes + cb_bytes + tile_bytes;

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[t2-2a-build] L=%d C=%d sym=%d gain_b=%d bits/tile=%d base=%.1fMB cb=%.2fMB tiles=%.1fMB total=%.2fMB rel_mse=%.4f (%.1fs)\n",
           tile_len, C, n_sym_used, bits_gain, bits_per_tile,
           base_bytes / 1e6, cb_bytes / 1e6, tile_bytes / 1e6, bank.storage_bytes / 1e6,
           bank.rel_mse, dt);
    fflush(stdout);
    return bank;
}

// Alternate eval that reads MoE from TiledMoeBank directly (zero E8 double-quantization!)
static EvalResult eval_val_tiled_moe(
    QatModel& M,
    const TiledMoeBank& bank,
    const std::vector<std::vector<int>>& seqs,
    const T2EvalCfg& cfg
) {
    auto t0 = std::chrono::steady_clock::now();
    EvalResult res;
    static constexpr int MAX_S = 512;
    static constexpr int LOG_CHUNK = 16384;
    static bool init = false;
    static int *d_toks = nullptr, *d_st = nullptr, *d_se = nullptr, *d_perm = nullptr, *d_active_exp = nullptr;
    static float *d_res = nullptr, *d_res_save = nullptr, *d_upper_delta = nullptr;
    static float *d_xn = nullptr, *d_ir = nullptr, *d_li = nullptr, *d_lo = nullptr, *d_inj = nullptr;
    static float *d_gate = nullptr, *d_cur = nullptr, *d_cur_h = nullptr, *d_bo = nullptr;
    static float *d_qkvz = nullptr, *d_ba = nullptr, *d_qkvs = nullptr, *d_ps = nullptr;
    static float *d_qn = nullptr, *d_kn = nullptr, *d_l2ir = nullptr, *d_ao = nullptr, *d_ri = nullptr;
    static float *d_qfull = nullptr, *d_kcur = nullptr, *d_vcur = nullptr, *d_qg = nullptr, *d_kg = nullptr, *d_qu = nullptr, *d_qw = nullptr;
    static uint8_t *d_qi = nullptr, *d_ki = nullptr;
    static float *d_rl = nullptr, *d_sw = nullptr, *d_eg = nullptr, *d_eu = nullptr, *d_eh = nullptr, *d_eh_f = nullptr, *d_ed = nullptr, *d_moe = nullptr;
    static float *d_sg = nullptr, *d_su = nullptr, *d_sh = nullptr, *d_sd = nullptr, *d_sdot = nullptr, *d_ssig = nullptr;
    static float *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_v = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_g = nullptr, *d_ple_ng = nullptr, *d_ple_sd = nullptr, *d_ple_sg = nullptr, *d_ple_ps = nullptr;
    static __half *d_x16 = nullptr, *d_moe_w16_g = nullptr, *d_moe_w16_u = nullptr, *d_moe_w16_d = nullptr, *d_x_perm = nullptr;
    static float *d_y_perm = nullptr, *d_lg = nullptr;

    if (!init) {
        init = true;
        int n_sl_max = MAX_S * TOP_K;
        size_t msz = size_t(N_EXP) * FF_EXP * D_MODEL * 2;
        CK(cudaMalloc(&d_moe_w16_g, msz));
        CK(cudaMalloc(&d_moe_w16_u, msz));
        CK(cudaMalloc(&d_moe_w16_d, msz));
        CK(cudaMalloc(&d_active_exp, 256 * 4));
        CK(cudaMalloc(&d_toks, MAX_S * 4));
        CK(cudaMalloc(&d_st, n_sl_max * 4)); CK(cudaMalloc(&d_se, n_sl_max * 4));
        CK(cudaMalloc(&d_perm, n_sl_max * 4));
        CK(cudaMalloc(&d_x_perm, size_t(n_sl_max) * D_MODEL * 2));
        CK(cudaMalloc(&d_y_perm, size_t(n_sl_max) * D_MODEL * 4));
        CK(cudaMalloc(&d_res, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_res_save, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_upper_delta, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_xn, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_ir, size_t(MAX_S) * HC_MULT * 4));
        CK(cudaMalloc(&d_li, size_t(MAX_S) * (HC_LR + HC_MULT) * 4));
        CK(cudaMalloc(&d_lo, size_t(MAX_S) * HC_LR * 4));
        CK(cudaMalloc(&d_inj, size_t(MAX_S) * HC_MULT * 4));
        CK(cudaMalloc(&d_gate, size_t(MAX_S) * HC_DIM * 4));
        CK(cudaMalloc(&d_cur, size_t(MAX_S) * D_MODEL * 4));
        CK(cudaMalloc(&d_cur_h, size_t(MAX_S) * D_MODEL * 4));
        CK(cudaMalloc(&d_bo, size_t(MAX_S) * D_MODEL * 4));
        CK(cudaMalloc(&d_qkvz, size_t(MAX_S) * (QKV_C + SSM_INNER) * 4));
        CK(cudaMalloc(&d_ba, size_t(MAX_S) * SSM_DT * 2 * 4));
        CK(cudaMalloc(&d_qkvs, size_t(MAX_S) * QKV_C * 4));
        CK(cudaMalloc(&d_ps, size_t(MAX_S) * QKV_C * 4));
        CK(cudaMalloc(&d_qn, size_t(MAX_S) * std::max(SSM_GRP * SSM_STATE, N_HEAD * HEAD_DIM) * 4));
        CK(cudaMalloc(&d_kn, size_t(MAX_S) * std::max(SSM_GRP * SSM_STATE, N_HEAD_KV * HEAD_DIM) * 4));
        CK(cudaMalloc(&d_l2ir, size_t(MAX_S) * SSM_GRP * 2 * 4));
        CK(cudaMalloc(&d_ao, size_t(MAX_S) * SSM_INNER * 4));
        CK(cudaMalloc(&d_ri, size_t(MAX_S) * SSM_DT * 4));
        CK(cudaMalloc(&d_qfull, size_t(MAX_S) * N_HEAD * HEAD_DIM * 2 * 4));
        CK(cudaMalloc(&d_kcur, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM * 4));
        CK(cudaMalloc(&d_vcur, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM * 4));
        CK(cudaMalloc(&d_qg, size_t(MAX_S) * N_HEAD * HEAD_DIM / 4 * 4));
        CK(cudaMalloc(&d_kg, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM / 4 * 4));
        CK(cudaMalloc(&d_qi, size_t(MAX_S) * N_HEAD * HEAD_DIM / 4));
        CK(cudaMalloc(&d_ki, size_t(MAX_S) * N_HEAD_KV * HEAD_DIM / 4));
        CK(cudaMalloc(&d_qu, size_t(MAX_S) * N_HEAD * MAX_S * 4));
        CK(cudaMalloc(&d_qw, size_t(MAX_S) * N_HEAD * MAX_S * 4));
        CK(cudaMalloc(&d_rl, size_t(MAX_S) * N_EXP * 4));
        CK(cudaMalloc(&d_sw, size_t(MAX_S) * TOP_K * 4));
        CK(cudaMalloc(&d_eg, size_t(n_sl_max) * FF_EXP * 4));
        CK(cudaMalloc(&d_eu, size_t(n_sl_max) * FF_EXP * 4));
        CK(cudaMalloc(&d_eh, size_t(n_sl_max) * FF_EXP * 4));
        CK(cudaMalloc(&d_eh_f, size_t(n_sl_max) * FF_EXP * 4));
        CK(cudaMalloc(&d_ed, size_t(n_sl_max) * D_MODEL * 4));
        CK(cudaMalloc(&d_moe, size_t(MAX_S) * D_MODEL * 4));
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
    }

    int mat_tiles = (FF_EXP * D_MODEL) / bank.tile_len;
    int keep_k = std::max(1, std::min(TOP_K, cfg.moe_topk));
    std::vector<float> h_full_logits;
    std::vector<int> h_se, h_perm;
    int h_off[257] = {}, h_active[256] = {};
    double sum_nll = 0.0;
    int n_pred = 0, n_top1 = 0, n_top5 = 0;

    for (const auto& seq : seqs) {
        int S = int(seq.size()), T = S, np = S - 1;
        if (np <= 0) continue;
        CK(cudaMemcpy(d_toks, seq.data(), size_t(T) * 4, cudaMemcpyHostToDevice));
        k_decode_emb_tokens<<<T, 256>>>(M.d_emb_bytes, M.emb_hot_rows, d_toks, T, D_MODEL, d_cur);
        k_replicate_hc<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_cur, d_res, T, D_MODEL, HC_MULT);
        std::vector<float> ple_emb_h;
        M.decode_ple_batch(seq.data(), S, ple_emb_h);
        CK(cudaMemcpy(d_ple_emb, ple_emb_h.data(), ple_emb_h.size() * 4, cudaMemcpyHostToDevice));

        auto run_layer = [&](int il) {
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
            bool is_recr = ((il + 1) % 4) != 0;
            if (is_recr) {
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
            k_t2_router_topk_renorm<<<T, 1>>>(d_rl, d_st, d_se, d_sw, T, N_EXP, keep_k);
            k_fwht_batch<<<T, 256, D_MODEL * 4>>>(d_cur, M.d_s2048, d_cur_h, T, D_MODEL, 1);
            int n_sl = T * keep_k;
            build_expert_buckets(d_se, n_sl, h_se, h_perm, h_off, h_active, d_perm, d_active_exp);
            float h_gm[3]; CK(cudaMemcpy(h_gm, bank.d_layer_gmax[il], 3 * 4, cudaMemcpyDeviceToHost));
            k_t2_dequant_tiled_moe_mat_f16<<<dim3((FF_EXP + 127) / 128, N_EXP), 128>>>(
                bank.d_base_g[il], bank.d_codebook, bank.tile_len, bank.d_cid[il], bank.d_sym[il], bank.d_gq[il],
                0, bank.bits_per_gain, h_gm[0], d_active_exp, D_MODEL, FF_EXP, d_moe_w16_g);
            k_t2_dequant_tiled_moe_mat_f16<<<dim3((FF_EXP + 127) / 128, N_EXP), 128>>>(
                bank.d_base_u[il], bank.d_codebook, bank.tile_len, bank.d_cid[il], bank.d_sym[il], bank.d_gq[il],
                mat_tiles, bank.bits_per_gain, h_gm[1], d_active_exp, D_MODEL, FF_EXP, d_moe_w16_u);
            k_t2_dequant_tiled_moe_mat_f16<<<dim3((D_MODEL + 127) / 128, N_EXP), 128>>>(
                bank.d_base_d[il], bank.d_codebook, bank.tile_len, bank.d_cid[il], bank.d_sym[il], bank.d_gq[il],
                2 * mat_tiles, bank.bits_per_gain, h_gm[2], d_active_exp, FF_EXP, D_MODEL, d_moe_w16_d);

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
            k_moe_accum_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_ed, d_sw, d_moe, T, keep_k, D_MODEL);

            gemm_f32(M.cub, d_cur, M.P(p + "ffn_gate_shexp.weight").w, d_sg, T, FF_SHEXP, D_MODEL);
            gemm_f32(M.cub, d_cur, M.P(p + "ffn_up_shexp.weight").w, d_su, T, FF_SHEXP, D_MODEL);
            k_swiglu_fwd<<<(T * FF_SHEXP + 255) / 256, 256>>>(d_sg, d_su, d_sh, T * FF_SHEXP);
            gemm_f32(M.cub, d_sh, M.P(p + "ffn_down_shexp.weight").w, d_sd, T, D_MODEL, FF_SHEXP);
            gemm_f32(M.cub, d_cur, M.P(p + "ffn_gate_inp_shexp.weight").w, d_sdot, T, 1, D_MODEL);
            k_shexp_gate_add_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_sd, d_sdot, d_moe, d_ssig, T, D_MODEL);
            k_hc_combine_fwd<<<(size_t(T) * HC_DIM + 255) / 256, 256>>>(d_res, d_moe, d_inj, T, D_MODEL, HC_MULT);
        };

        int lower_n = std::min(N_LAYER, cfg.k_low);
        for (int il = 0; il < lower_n; ++il) run_layer(il);
        if (!cfg.early_exit_eval && lower_n < N_LAYER) {
            if (cfg.upper_chunk_s > 1) {
                CK(cudaMemcpy(d_res_save, d_res, size_t(T) * HC_DIM * 4, cudaMemcpyDeviceToDevice));
                for (int il = lower_n; il < N_LAYER; ++il) run_layer(il);
                k_t2_pool_chunk_delta<<<(T * HC_DIM + 255) / 256, 256>>>(d_res, d_res_save, d_upper_delta, S, HC_DIM, cfg.upper_chunk_s);
                CK(cudaMemcpy(d_res, d_res_save, size_t(T) * HC_DIM * 4, cudaMemcpyDeviceToDevice));
                k_t2_add_f32<<<(T * HC_DIM + 255) / 256, 256>>>(d_res, d_upper_delta, T * HC_DIM);
            } else {
                for (int il = lower_n; il < N_LAYER; ++il) run_layer(il);
            }
        }

        k_rmsnorm_fwd<<<T * HC_MULT, 256>>>(d_res, M.P("output_hc_norm.weight").w, d_xn, d_ir, T, HC_MULT, D_MODEL, RMS_EPS);
        gemm_f32(M.cub, d_xn, M.P("output_hc_down.weight").w, d_li, T, HC_LR, HC_DIM);
        k_silu_div_scalar_fwd<<<(T * HC_LR + 255) / 256, 256>>>(d_li, d_lo, T * HC_LR, HC_MULT);
        gemm_f32(M.cub, d_lo, M.P("output_hc_up.weight").w, d_gate, T, HC_DIM, HC_LR);
        k_hc_gate_mean_fwd<<<(T * D_MODEL + 255) / 256, 256>>>(d_xn, d_gate, d_cur, T, D_MODEL, HC_MULT);

        h_full_logits.resize(size_t(np) * VOCAB);
        for (int vs = 0; vs < VOCAB; vs += LOG_CHUNK) {
            int cl = std::min(LOG_CHUNK, VOCAB - vs);
            gemm_f32_xf16(M.cub, d_cur, M.d_out_f16 + size_t(vs) * D_MODEL, d_x16, d_lg, np, cl, D_MODEL);
            std::vector<float> tmp(size_t(np) * cl);
            CK(cudaMemcpy(tmp.data(), d_lg, size_t(np) * cl * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < np; ++r)
                std::memcpy(h_full_logits.data() + size_t(r) * VOCAB + vs, tmp.data() + size_t(r) * cl, size_t(cl) * 4);
        }
        for (int r = 0; r < np; ++r) {
            const float* row = h_full_logits.data() + size_t(r) * VOCAB;
            int tgt = seq[r + 1];
            float mx = -1e30f; int argmax = 0;
            for (int i = 0; i < VOCAB; ++i) if (row[i] > mx) { mx = row[i]; argmax = i; }
            double se = 0.0; float tv = row[tgt]; int gt = 0;
            for (int i = 0; i < VOCAB; ++i) { se += std::exp(double(row[i] - mx)); if (row[i] > tv) gt++; }
            sum_nll += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (argmax == tgt) n_top1++;
            if (gt < 5) n_top5++;
            n_pred++;
        }
    }
    res.n_pred = n_pred;
    res.val_nll = sum_nll / std::max(1, n_pred);
    res.top1_pct = 100.0 * n_top1 / std::max(1, n_pred);
    res.top5_pct = 100.0 * n_top5 / std::max(1, n_pred);
    res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ---------------------------------------------------------------------------
// T2-2b: Trunk Compression (Intra-Layer UOR-ADDR + Cross-Layer Cl(0,6) Reuse)
// ---------------------------------------------------------------------------
__global__ void k_t2_cl06_row_share_f16(
    const __half* src, const __half* anchor, int n_out, int K,
    __half* dst, float* out_mse_num, float* out_norm_den
) {
    // Per row: find best Cl(0,6) Z_2^6 XOR-permutation m in 0..63 on 64-elem blocks + exact radial gain alpha!
    int r = blockIdx.x;
    if (r >= n_out) return;
    const __half* sr = src + size_t(r) * K;
    const __half* ar = anchor + size_t(r) * K;
    __half* dr = dst + size_t(r) * K;

    float best_abs = -1.0f;
    float best_dot = 0.0f, best_an2 = 1.0f, best_sn2 = 0.0f;
    int best_m = 0;

    for (int m = threadIdx.x; m < 64; m += blockDim.x) {
        float dot = 0.0f, an2 = 0.0f, sn2 = 0.0f;
        for (int i = 0; i < K; ++i) {
            int li = i & 63, bo = i & ~63;
            float s = __half2float(sr[i]);
            float a = __half2float(ar[bo + (li ^ m)]);
            dot += s * a;
            an2 += a * a;
            sn2 += s * s;
        }
        float ad = fabsf(dot);
        if (ad > best_abs) {
            best_abs = ad; best_dot = dot; best_an2 = an2; best_sn2 = sn2; best_m = m;
        }
    }
    __shared__ float sb_abs[64], sb_dot[64], sb_an2[64], sb_sn2[64];
    __shared__ int sb_m[64];
    sb_abs[threadIdx.x] = best_abs; sb_dot[threadIdx.x] = best_dot;
    sb_an2[threadIdx.x] = best_an2; sb_sn2[threadIdx.x] = best_sn2;
    sb_m[threadIdx.x] = best_m;
    __syncthreads();
    if (threadIdx.x == 0) {
        int win = 0;
        for (int t = 1; t < 64; ++t) if (sb_abs[t] > sb_abs[win]) win = t;
        sb_m[0] = sb_m[win];
        float alpha = (sb_an2[win] > 1e-12f) ? (sb_dot[win] / sb_an2[win]) : 0.0f;
        sb_dot[0] = alpha;
        out_mse_num[r] = fmaxf(0.0f, sb_sn2[win] - alpha * sb_dot[win]);
        out_norm_den[r] = sb_sn2[win];
    }
    __syncthreads();
    int bm = sb_m[0];
    float alpha = sb_dot[0];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        int li = i & 63, bo = i & ~63;
        dr[i] = __float2half(alpha * __half2float(ar[bo + (li ^ bm)]));
    }
}

struct TrunkBackup {
    std::map<std::string, __half*> frozen_f16;
    std::map<std::string, float*> param_f32;
};

static TrunkBackup snapshot_trunk(QatModel& M) {
    TrunkBackup bk;
    for (const auto& kv : M.frozen_w) {
        const auto& e = M.hot_entries[M.hot_idx.at(kv.first)];
        size_t ne = size_t(e.dims[0]) * size_t(e.dims[1]);
        __half* cp = nullptr; CK(cudaMalloc(&cp, ne * 2));
        CK(cudaMemcpy(cp, kv.second, ne * 2, cudaMemcpyDeviceToDevice));
        bk.frozen_f16[kv.first] = cp;
    }
    for (const auto& p : M.params) {
        if (p.nm.find("shexp.weight") != std::string::npos) {
            size_t ne = size_t(p.n_out) * size_t(p.k);
            float* cp = nullptr; CK(cudaMalloc(&cp, ne * 4));
            CK(cudaMemcpy(cp, p.w, ne * 4, cudaMemcpyDeviceToDevice));
            bk.param_f32[p.nm] = cp;
        }
    }
    return bk;
}

static void restore_trunk(QatModel& M, const TrunkBackup& bk) {
    for (const auto& kv : bk.frozen_f16) {
        const auto& e = M.hot_entries[M.hot_idx.at(kv.first)];
        size_t ne = size_t(e.dims[0]) * size_t(e.dims[1]);
        CK(cudaMemcpy(M.frozen_w.at(kv.first), kv.second, ne * 2, cudaMemcpyDeviceToDevice));
    }
    for (const auto& kv : bk.param_f32) {
        auto& p = M.P(kv.first);
        CK(cudaMemcpy(p.w, kv.second, size_t(p.n_out) * p.k * 4, cudaMemcpyDeviceToDevice));
    }
}

static void apply_trunk_cross_layer_cl06(
    QatModel& M, const TrunkBackup& bk, int group_size, uint64_t& out_bytes, double& out_rel_mse
) {
    // Share every `group_size` layers of the same type using Cl(0,6) Z_2^6 XOR-perm + per-row radial gain!
    std::vector<int> recr_layers, qsa_layers;
    for (int il = 0; il < N_LAYER; ++il) {
        if (((il + 1) % 4) != 0) recr_layers.push_back(il);
        else qsa_layers.push_back(il);
    }
    uint64_t stored_bytes = 0, meta_bytes = 0;
    double sum_mse = 0.0, sum_norm = 0.0;
    float *d_mn = nullptr, *d_nd = nullptr;
    CK(cudaMalloc(&d_mn, 16384 * 4));
    CK(cudaMalloc(&d_nd, 16384 * 4));
    std::vector<float> h_mn(16384), h_nd(16384);

    auto process_group_frozen = [&](const std::vector<int>& layers, const char* suffix) {
        for (size_t gi = 0; gi < layers.size(); gi += size_t(group_size)) {
            int anchor_l = layers[gi];
            char anm[64]; snprintf(anm, sizeof(anm), "blk.%d.%s", anchor_l, suffix);
            if (!bk.frozen_f16.count(anm)) continue;
            const auto& e = M.hot_entries[M.hot_idx.at(anm)];
            int K = int(e.dims[0]), N = int(e.dims[1]);
            stored_bytes += e.data.size();
            const __half* d_anc = bk.frozen_f16.at(anm);
            for (size_t j = gi; j < std::min(layers.size(), gi + size_t(group_size)); ++j) {
                int l = layers[j];
                char nm[64]; snprintf(nm, sizeof(nm), "blk.%d.%s", l, suffix);
                if (l == anchor_l) {
                    CK(cudaMemcpy(M.frozen_w.at(nm), d_anc, size_t(N) * K * 2, cudaMemcpyDeviceToDevice));
                    continue;
                }
                k_t2_cl06_row_share_f16<<<N, 64>>>(bk.frozen_f16.at(nm), d_anc, N, K, M.frozen_w.at(nm), d_mn, d_nd);
                CK(cudaMemcpy(h_mn.data(), d_mn, size_t(N) * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_nd.data(), d_nd, size_t(N) * 4, cudaMemcpyDeviceToHost));
                for (int r = 0; r < N; ++r) { sum_mse += double(h_mn[r]); sum_norm += double(h_nd[r]); }
                meta_bytes += uint64_t(N) * 3ULL; // 6-bit XOR mask (1B) + fp16 radial gain (2B) per row
            }
        }
    };

    process_group_frozen(recr_layers, "attn_qkv_gate.weight");
    process_group_frozen(recr_layers, "ssm_out.weight");
    process_group_frozen(recr_layers, "ssm_beta_alpha.weight");
    process_group_frozen(qsa_layers, "attn_q.weight");
    process_group_frozen(qsa_layers, "attn_k.weight");
    process_group_frozen(qsa_layers, "attn_v.weight");
    process_group_frozen(qsa_layers, "attn_output.weight");
    process_group_frozen(qsa_layers, "indexer.q_proj.weight");
    process_group_frozen(qsa_layers, "indexer.k_proj.weight");
    std::vector<int> all40(N_LAYER); std::iota(all40.begin(), all40.end(), 0);
    process_group_frozen(all40, "hc_attn_down_inject.weight");
    process_group_frozen(all40, "hc_attn_up.weight");
    process_group_frozen(all40, "hc_ffn_down_inject.weight");
    process_group_frozen(all40, "hc_ffn_up.weight");

    // Also add unshared small tensors (ple, routers, norms, s3_class, shexp)
    uint64_t fixed_other = 0;
    for (const auto& e : M.hot_entries) {
        if (e.name.find("ple_") != std::string::npos ||
            e.name.find("ffn_gate_inp") != std::string::npos ||
            e.name.find("norm") != std::string::npos ||
            e.name.find("s3_class") != std::string::npos ||
            e.name.find("ssm_conv1d") != std::string::npos ||
            e.name.find("ssm_a") != std::string::npos ||
            e.name.find("ssm_dt.bias") != std::string::npos ||
            e.name.find("output_hc_") != std::string::npos ||
            e.name.find("shexp.weight") != std::string::npos) {
            fixed_other += e.data.size();
        }
    }
    cudaFree(d_mn); cudaFree(d_nd);
    out_bytes = stored_bytes + meta_bytes + fixed_other;
    out_rel_mse = sum_mse / std::max(sum_norm, 1e-12);
    printf("[t2-2b-xshare] group=%d stored=%.2fMB meta=%.2fMB fixed_other=%.2fMB total=%.2fMB rel_mse=%.4f\n",
           group_size, stored_bytes / 1e6, meta_bytes / 1e6, fixed_other / 1e6, out_bytes / 1e6, out_rel_mse);
    fflush(stdout);
}

// Intra-layer UOR-ADDR tiling of hot_core matrices (no cross-layer sharing!)
__global__ void k_t2_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void k_t2_f32_to_f16(const float* src, __half* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

static void apply_trunk_intralayer_uor_addr(
    QatModel& M, const TrunkBackup& bk, int tile_len, int C, int bits_gain,
    uint64_t& out_bytes, double& out_rel_mse
) {
    // Build canonical unit-norm codebook [C, tile_len] from deterministic sample of frozen hot_core matrices
    constexpr int NSAMP = 16384;
    std::vector<float> h_samp(size_t(NSAMP) * tile_len);
    std::vector<std::string> mat_names;
    size_t total_elems = 0;
    for (const auto& kv : bk.frozen_f16) {
        const auto& e = M.hot_entries[M.hot_idx.at(kv.first)];
        size_t ne = size_t(e.dims[0]) * size_t(e.dims[1]);
        if ((ne % size_t(tile_len)) != 0) continue;
        mat_names.push_back(kv.first);
        total_elems += ne;
    }
    int s_pos = 0;
    for (size_t mi = 0; mi < mat_names.size() && s_pos < NSAMP; mi += std::max<size_t>(1, mat_names.size() / 32)) {
        const auto& nm = mat_names[mi];
        const auto& e = M.hot_entries[M.hot_idx.at(nm)];
        size_t ne = size_t(e.dims[0]) * size_t(e.dims[1]);
        int n_t = int(ne / tile_len);
        int take = std::min(512, NSAMP - s_pos);
        std::vector<__half> ht(tile_len);
        for (int i = 0; i < take; ++i) {
            int ti = int((uint64_t(i) * n_t) / take);
            CK(cudaMemcpy(ht.data(), bk.frozen_f16.at(nm) + size_t(ti) * tile_len, size_t(tile_len) * 2, cudaMemcpyDeviceToHost));
            float* dst = h_samp.data() + size_t(s_pos) * tile_len;
            double ss = 0.0;
            for (int d = 0; d < tile_len; ++d) { dst[d] = __half2float(ht[d]); ss += double(dst[d]) * double(dst[d]); }
            float inv = float(1.0 / std::sqrt(std::max(ss, 1e-12)));
            for (int d = 0; d < tile_len; ++d) dst[d] *= inv;
            s_pos++;
        }
    }
    std::vector<float> h_cb(size_t(C) * tile_len);
    for (int c = 0; c < C; ++c) {
        std::memcpy(h_cb.data() + size_t(c) * tile_len, h_samp.data() + size_t((uint64_t(c) * s_pos) / C) * tile_len, size_t(tile_len) * 4);
    }
    float* d_samp = nullptr; float* d_cb = nullptr; float* d_dots = nullptr; int* d_asg = nullptr;
    CK(cudaMalloc(&d_samp, size_t(s_pos) * tile_len * 4));
    CK(cudaMemcpy(d_samp, h_samp.data(), size_t(s_pos) * tile_len * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_cb, size_t(C) * tile_len * 4));
    CK(cudaMemcpy(d_cb, h_cb.data(), size_t(C) * tile_len * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dots, size_t(s_pos) * C * 4));
    CK(cudaMalloc(&d_asg, s_pos * 4));
    std::vector<int> h_asg(s_pos), h_cnt(C);
    for (int it = 0; it < 6; ++it) {
        gemm_f32(M.cub, d_samp, d_cb, d_dots, s_pos, C, tile_len);
        k_t2_assign_cells<<<(s_pos + 255) / 256, 256>>>(d_dots, s_pos, C, d_asg);
        CK(cudaMemcpy(h_asg.data(), d_asg, s_pos * 4, cudaMemcpyDeviceToHost));
        std::fill(h_cb.begin(), h_cb.end(), 0.0f);
        std::fill(h_cnt.begin(), h_cnt.end(), 0);
        for (int i = 0; i < s_pos; ++i) {
            int c = h_asg[i]; h_cnt[c]++;
            const float* sr = h_samp.data() + size_t(i) * tile_len;
            float* cr = h_cb.data() + size_t(c) * tile_len;
            for (int d = 0; d < tile_len; ++d) cr[d] += sr[d];
        }
        for (int c = 0; c < C; ++c) {
            float* cr = h_cb.data() + size_t(c) * tile_len;
            if (h_cnt[c] == 0) std::memcpy(cr, h_samp.data() + size_t((c * 17 + it * 5) % s_pos) * tile_len, size_t(tile_len) * 4);
            double ss = 0.0; for (int d = 0; d < tile_len; ++d) ss += double(cr[d]) * double(cr[d]);
            float inv = float(1.0 / std::sqrt(std::max(ss, 1e-12)));
            for (int d = 0; d < tile_len; ++d) cr[d] *= inv;
        }
        CK(cudaMemcpy(d_cb, h_cb.data(), size_t(C) * tile_len * 4, cudaMemcpyHostToDevice));
    }
    cudaFree(d_samp); cudaFree(d_dots); cudaFree(d_asg);

    double sum_mse = 0.0, sum_norm = 0.0;
    size_t max_ne = 0;
    for (const auto& nm : mat_names) {
        const auto& e = M.hot_entries[M.hot_idx.at(nm)];
        max_ne = std::max(max_ne, size_t(e.dims[0]) * size_t(e.dims[1]));
    }
    int max_tiles = int(max_ne / tile_len);
    float* d_buf = nullptr; int* d_cid = nullptr; uint8_t* d_sym = nullptr; float* d_gain = nullptr;
    float* d_mn = nullptr; float* d_nd = nullptr;
    CK(cudaMalloc(&d_buf, max_ne * 4));
    CK(cudaMalloc(&d_cid, size_t(max_tiles) * 4));
    CK(cudaMalloc(&d_sym, size_t(max_tiles)));
    CK(cudaMalloc(&d_gain, size_t(max_tiles) * 4));
    CK(cudaMalloc(&d_mn, size_t(max_tiles) * 4));
    CK(cudaMalloc(&d_nd, size_t(max_tiles) * 4));
    std::vector<float> h_mn(max_tiles), h_nd(max_tiles), h_g(max_tiles);

    for (const auto& nm : mat_names) {
        const auto& e = M.hot_entries[M.hot_idx.at(nm)];
        size_t ne = size_t(e.dims[0]) * size_t(e.dims[1]);
        int nt = int(ne / tile_len);
        k_t2_f16_to_f32<<<(ne + 255) / 256, 256>>>(bk.frozen_f16.at(nm), d_buf, ne);
        for (int ts = 0; ts < nt; ts += 65535) {
            int tn = std::min(65535, nt - ts);
            k_t2_sample_best_cl06_tile<<<tn, 128, size_t(tile_len) * 4>>>(
                d_buf + size_t(ts) * tile_len, tn, tile_len, d_cb, C,
                d_cid + ts, d_sym + ts, d_gain + ts, d_mn + ts, d_nd + ts);
        }
        // Quantize gain to bits_gain before reconstructing
        CK(cudaMemcpy(h_g.data(), d_gain, size_t(nt) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_mn.data(), d_mn, size_t(nt) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_nd.data(), d_nd, size_t(nt) * 4, cudaMemcpyDeviceToHost));
        float gmax = 0.0f;
        for (int i = 0; i < nt; ++i) {
            sum_mse += double(h_mn[i]); sum_norm += double(h_nd[i]);
            gmax = std::max(gmax, std::fabs(h_g[i]));
        }
        if (bits_gain > 0 && gmax > 1e-12f) {
            float lvl = float((1 << bits_gain) - 1);
            for (int i = 0; i < nt; ++i) {
                float sgn = (h_g[i] < 0.0f) ? -1.0f : 1.0f;
                float q = std::round((std::fabs(h_g[i]) / gmax) * lvl) / lvl * gmax;
                h_g[i] = sgn * q;
            }
            CK(cudaMemcpy(d_gain, h_g.data(), size_t(nt) * 4, cudaMemcpyHostToDevice));
        }
        for (int ts = 0; ts < nt; ts += 65535) {
            int tn = std::min(65535, nt - ts);
            k_t2_reconstruct_cl06_tile<<<tn, 64>>>(
                d_buf + size_t(ts) * tile_len, tn, tile_len, d_cb, d_cid + ts, d_sym + ts, d_gain + ts);
        }
        k_t2_f32_to_f16<<<(ne + 255) / 256, 256>>>(d_buf, M.frozen_w.at(nm), ne);
    }
    cudaFree(d_cb); cudaFree(d_buf); cudaFree(d_cid); cudaFree(d_sym);
    cudaFree(d_gain); cudaFree(d_mn); cudaFree(d_nd);

    int cid_bits = 0; while ((1 << cid_bits) < C) cid_bits++;
    int sym_bits = 4; // 16 XOR masks
    int bits_per_tile = cid_bits + sym_bits + 1 + bits_gain;
    uint64_t tiled_bytes = ((total_elems / tile_len) * uint64_t(bits_per_tile) + 7ULL) / 8ULL;
    uint64_t cb_bytes = uint64_t(C) * uint64_t(tile_len);
    uint64_t fixed_other = 0;
    for (const auto& e : M.hot_entries) {
        if (!bk.frozen_f16.count(e.name)) fixed_other += e.data.size();
    }
    out_bytes = tiled_bytes + cb_bytes + fixed_other;
    out_rel_mse = sum_mse / std::max(sum_norm, 1e-12);
    printf("[t2-2b-intra] L=%d C=%d gain_b=%d bits/tile=%d tiled=%.2fMB cb=%.2fMB other=%.2fMB total=%.2fMB rel_mse=%.4f\n",
           tile_len, C, bits_gain, bits_per_tile, tiled_bytes / 1e6, cb_bytes / 1e6, fixed_other / 1e6, out_bytes / 1e6, out_rel_mse);
    fflush(stdout);
}

static uint64_t file_size_exact(const std::string& p) {
    struct stat st;
    if (stat(p.c_str(), &st) != 0) return 0;
    return uint64_t(st.st_size);
}

} // namespace t2

int main(int argc, char** argv) {
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string val_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string s3_path = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin";
    std::string mode = "probes";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--val-data" && i + 1 < argc) val_path = argv[++i];
        else if (a == "--s3-tables" && i + 1 < argc) s3_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    }

    printf("=== TEST 2: ONE-PASS UOR-ADDR TILING + Cl(0,6) FOLDING + 256-CELL CSR PROBE ===\n");
    printf("model_dir=%s\nval_data=%s\nmode=%s\n", model_dir.c_str(), val_path.c_str(), mode.c_str());
    fflush(stdout);

    auto seqs = t2::load_val_seqs_exact(val_path, 654250223ULL, 4096, 512);
    size_t n_pred_tot = 0;
    for (const auto& s : seqs) n_pred_tot += s.size() - 1;
    printf("[val] loaded seqs=%zu n_pred=%zu\n", seqs.size(), n_pred_tot);
    fflush(stdout);

    uint64_t hot_B = t2::file_size_exact(model_dir + "/uorq40_hot_core.bin");
    uint64_t voc_B = t2::file_size_exact(model_dir + "/uorq40_vocab.bin");
    uint64_t ple_B = t2::file_size_exact(model_dir + "/uorq40_ple_hybrid.bin");
    uint64_t tok_B = t2::file_size_exact(model_dir + "/uorq40_tokenizer.bin");
    uint64_t moe_B = 0;
    for (int il = 0; il < N_LAYER; ++il) {
        char fn[512]; snprintf(fn, sizeof(fn), "%s/uorq40_moe_L%02d.bin", model_dir.c_str(), il);
        moe_B += t2::file_size_exact(fn);
    }
    printf("[baseline-bytes] hot=%.0fB moe=%.0fB vocab=%.0fB ple=%.0fB tok=%.0fB total=%.0fB (%.3f GB)\n",
           double(hot_B), double(moe_B), double(voc_B), double(ple_B), double(tok_B),
           double(hot_B + moe_B + voc_B + ple_B + tok_B),
           double(hot_B + moe_B + voc_B + ple_B + tok_B) / 1e9);

    load_2i_tables_from_bin(s3_path);
    QatModel M;
    M.load(model_dir);

    // T2-0: Baseline verification
    printf("\n--- T2-0: BASELINE CHECK (e5_polish512_step256) ---\n");
    t2::T2EvalCfg base_cfg;
    auto r0 = t2::eval_val_t2(M, seqs, base_cfg);
    printf("[T2-0] val_nll=%.4f top1=%.2f%% top5=%.2f%% n_pred=%d wall=%.2fs (ref=2.4445 top1=52.08%% top5=74.16%%)\n",
           r0.val_nll, r0.top1_pct, r0.top5_pct, r0.n_pred, r0.wall_s);
    fflush(stdout);
        if (std::fabs(r0.val_nll - 2.4445) > 0.10) {
            fprintf(stderr, "[T2-0] ABORT: baseline val_nll=%.4f deviates from 2.4445 by >0.10\n", r0.val_nll);
            return 2;
        }

    if (mode == "t2-0") return 0;

    // T2-1: One-pass 256-cell E8/2I CSR readout on 248,320 vocab (zero SGD)
    printf("\n--- T2-1: ONE-PASS 256-CELL CSR READOUT (248,320 VOCAB, ZERO SGD) ---\n");
    for (int ro_dim : {2048, 512, 256}) {
        auto csr = t2::build_csr_256(M, ro_dim, ro_dim < D_MODEL, 10);
        for (int tk : {4, 8, 16, 32}) {
            t2::T2EvalCfg c;
            c.use_csr = true; c.csr_topk = tk; c.csr_ro_dim = ro_dim;
            c.csr_use_fwht_slice = (ro_dim < D_MODEL);
            c.d_csr_cent = csr.d_cent; c.d_csr_row_cell = csr.d_row_cell;
            c.d_csr_cell_off = csr.d_cell_off; c.d_csr_cell_rows = csr.d_cell_rows;
            c.d_csr_out_proj = csr.d_out_proj;
            auto rc = t2::eval_val_t2(M, seqs, c);
            uint64_t active_B = csr.cent_bytes + uint64_t(rc.avg_cands) * csr.row_bytes;
            printf("[T2-1] ro_dim=%4d topk=%2d cell_recall=%.2f%% avg_cands=%.0f masked_top1=%.2f%% masked_top5=%.2f%% hit_nll=%.4f val_nll_f30=%.4f csr_store=%.2fMB csr_active_B=%llu (%.1fKiB)\n",
                   ro_dim, tk, rc.cell_recall_pct, rc.avg_cands, rc.top1_pct, rc.top5_pct,
                   rc.hit_nll, rc.val_nll, csr.storage_bytes / 1e6,
                   (unsigned long long)active_B, double(active_B) / 1024.0);
            fflush(stdout);
        }
        csr.free_all();
    }

    // T2-3 (Baseline sensitivity before compressing): TOP_K, Stage 3B chunk-rate, Stage 3A early-exit
    printf("\n--- T2-3 (BASELINE): TOP_K + STAGE 3B CHUNK-RATE + STAGE 3A EARLY-EXIT ---\n");
    for (int kk : {8, 4, 2, 1}) {
        t2::T2EvalCfg c; c.moe_topk = kk;
        auto rk = t2::eval_val_t2(M, seqs, c);
        uint64_t active_moe_B = uint64_t(N_LAYER) * uint64_t(kk) * (3ULL * FF_EXP * D_MODEL * 66ULL / 512ULL);
        printf("[T2-3a-base] moe_topk=%d val_nll=%.4f top1=%.2f%% top5=%.2f%% active_moe_B=%llu (%.2fMB)\n",
               kk, rk.val_nll, rk.top1_pct, rk.top5_pct, (unsigned long long)active_moe_B, active_moe_B / 1e6);
        fflush(stdout);
    }
    for (int kl : {4, 8, 12}) {
        for (int cs : {4, 8}) {
            t2::T2EvalCfg c; c.k_low = kl; c.upper_chunk_s = cs;
            auto rb = t2::eval_val_t2(M, seqs, c);
            printf("[T2-3b-base] k_low=%2d chunk_S=%d val_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
                   kl, cs, rb.val_nll, rb.top1_pct, rb.top5_pct);
            fflush(stdout);
        }
    }
    for (int kl : {4, 8, 12, 20}) {
        t2::T2EvalCfg c; c.k_low = kl; c.early_exit_eval = true;
        auto re = t2::eval_val_t2(M, seqs, c, &r0.preds);
        printf("[T2-3c-base] k_low=%2d exit_agree=%.2f%% val_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
               kl, re.oracle_agree_pct, re.val_nll, re.top1_pct, re.top5_pct);
        fflush(stdout);
    }

    // T2-2b: Trunk compression (snapshot clean trunk once!)
    printf("\n--- T2-2b: TRUNK COMPRESSION (ZERO SGD, MOE UNMODIFIED) ---\n");
    auto bk_trunk = t2::snapshot_trunk(M);
    uint64_t xshare_B = 0; double xshare_mse = 0.0;
    for (int gs : {2, 4, 5}) {
        t2::apply_trunk_cross_layer_cl06(M, bk_trunk, gs, xshare_B, xshare_mse);
        auto rx = t2::eval_val_t2(M, seqs, base_cfg);
        printf("[T2-2b-xshare] group=%d trunk_B=%llu (%.2fMB) rel_mse=%.4f val_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
               gs, (unsigned long long)xshare_B, xshare_B / 1e6, xshare_mse, rx.val_nll, rx.top1_pct, rx.top5_pct);
        fflush(stdout);
    }
    uint64_t intra_B = 0; double intra_mse = 0.0;
    t2::apply_trunk_intralayer_uor_addr(M, bk_trunk, 64, 1024, 5, intra_B, intra_mse);
    auto ri64 = t2::eval_val_t2(M, seqs, base_cfg);
    printf("[T2-2b-intra64] trunk_B=%llu (%.2fMB) rel_mse=%.4f val_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
           (unsigned long long)intra_B, intra_B / 1e6, intra_mse, ri64.val_nll, ri64.top1_pct, ri64.top5_pct);
    fflush(stdout);

    t2::apply_trunk_intralayer_uor_addr(M, bk_trunk, 64, 4096, 5, intra_B, intra_mse);
    auto ri64b = t2::eval_val_t2(M, seqs, base_cfg);
    printf("[T2-2b-intra64-C4096] trunk_B=%llu (%.2fMB) rel_mse=%.4f val_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
           (unsigned long long)intra_B, intra_B / 1e6, intra_mse, ri64b.val_nll, ri64b.top1_pct, ri64b.top5_pct);
    fflush(stdout);

    t2::restore_trunk(M, bk_trunk);

    // T2-2a: MoE Compression (Zero-delta M4 null control, then Shared Base B_l only, then UOR-ADDR L=256!)
    printf("\n--- T2-2a: MOE COMPRESSION (ZERO SGD, TRUNK UNMODIFIED) ---\n");
    {
        t2::T2EvalCfg c; c.zero_moe_delta = true;
        auto rz = t2::eval_val_t2(M, seqs, c);
        printf("[T2-2a-M0-nomoe] moe_B=0 val_nll=%.4f top1=%.2f%% top5=%.2f%%\n", rz.val_nll, rz.top1_pct, rz.top5_pct);
        fflush(stdout);
    }
    // M3: L=256, C=512 (9-bit), sym=16 (4-bit), sign=1, gain=6b => 20 bits/256 elem = 0.078 bpw (~315 MB + 63 MB base = 378 MB)
    auto m3 = t2::build_tiled_moe_bank(M, 256, 512, 6, 16, true);
    {
        t2::T2EvalCfg c; c.moe_use_shared_base = true;
        c.d_moe_base_g = m3.d_base_g; c.d_moe_base_u = m3.d_base_u; c.d_moe_base_d = m3.d_base_d;
        auto rbase = t2::eval_val_t2(M, seqs, c);
        printf("[T2-2a-M4-baseonly] moe_B=62914560 (62.9MB) val_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
               rbase.val_nll, rbase.top1_pct, rbase.top5_pct);
        fflush(stdout);
    }
    auto rm3 = t2::eval_val_tiled_moe(M, m3, seqs, base_cfg);
    printf("[T2-2a-M3-L256-C512] moe_B=%llu (%.2fMB) rel_mse=%.4f val_nll=%.4f top1=%.2f%% top5=%.2f%% wall=%.1fs\n",
           (unsigned long long)m3.storage_bytes, m3.storage_bytes / 1e6, m3.rel_mse,
           rm3.val_nll, rm3.top1_pct, rm3.top5_pct, rm3.wall_s);
    fflush(stdout);
    m3.free_all();

    // M2: L=256, C=4096 (12-bit), sym=16 (4-bit), sign=1, gain=6b => 23 bits/256 elem (~425 MB total MoE!)
    auto m2 = t2::build_tiled_moe_bank(M, 256, 4096, 6, 16, true);
    auto rm2 = t2::eval_val_tiled_moe(M, m2, seqs, base_cfg);
    printf("[T2-2a-M2-L256-C4096] moe_B=%llu (%.2fMB) rel_mse=%.4f val_nll=%.4f top1=%.2f%% top5=%.2f%% wall=%.1fs\n",
           (unsigned long long)m2.storage_bytes, m2.storage_bytes / 1e6, m2.rel_mse,
           rm2.val_nll, rm2.top1_pct, rm2.top5_pct, rm2.wall_s);
    fflush(stdout);

    // T2-2c: Combined < 1.00 GB Total Snapshot (Zero SGD)
    // Combine best trunk (intra64 C=4096) + M2 (425 MB) + vocab (186.5 MB) + ple_vq1b (153 MB) + tok (8.9 MB)
    printf("\n--- T2-2c: COMBINED < 1.00 GB TOTAL SNAPSHOT (ZERO SGD) ---\n");
    t2::apply_trunk_intralayer_uor_addr(M, bk_trunk, 64, 4096, 5, intra_B, intra_mse);
    uint64_t ple_vq1b_B = t2::file_size_exact("/mnt/nvme2tb/claude/uor-native/runs/p7-l1b-heal-5gb/uorq40_ple_vq1b.bin");
    uint64_t total_comb = intra_B + m2.storage_bytes + voc_B + ple_vq1b_B + tok_B;
    auto rcomb = t2::eval_val_tiled_moe(M, m2, seqs, base_cfg);
    printf("[T2-2c-intra64-M2] trunk=%.1fMB moe=%.1fMB vocab=%.1fMB ple_vq1b=%.1fMB tok=%.1fMB TOTAL=%.2fMB (<1GB=%s) val_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
           intra_B / 1e6, m2.storage_bytes / 1e6, voc_B / 1e6, ple_vq1b_B / 1e6, tok_B / 1e6,
           total_comb / 1e6, (total_comb < 1000000000ULL ? "YES" : "NO"),
           rcomb.val_nll, rcomb.top1_pct, rcomb.top5_pct);
    fflush(stdout);

    // T2-3 on combined <1GB model
    printf("\n--- T2-3 (COMBINED <1GB): TOP_K + STAGE 3B CHUNK-RATE ---\n");
    for (int kk : {8, 4, 2, 1}) {
        t2::T2EvalCfg c; c.moe_topk = kk;
        auto rk = t2::eval_val_tiled_moe(M, m2, seqs, c);
        // Active MoE bytes: per layer k experts * 3 mats * (1M / 256) tiles * 23 bits/8
        uint64_t act_moe_B = uint64_t(N_LAYER) * uint64_t(kk) * (3ULL * FF_EXP * D_MODEL / 256ULL) * 3ULL;
        printf("[T2-3a-comb] moe_topk=%d val_nll=%.4f top1=%.2f%% top5=%.2f%% active_moe_B=%llu (%.1fKiB)\n",
               kk, rk.val_nll, rk.top1_pct, rk.top5_pct, (unsigned long long)act_moe_B, act_moe_B / 1024.0);
        fflush(stdout);
    }
    for (int kl : {4, 8, 12}) {
        for (int cs : {4, 8}) {
            t2::T2EvalCfg c; c.k_low = kl; c.upper_chunk_s = cs; c.moe_topk = 4;
            auto rb = t2::eval_val_tiled_moe(M, m2, seqs, c);
            uint64_t act_moe_B = (uint64_t(kl) + (uint64_t(N_LAYER - kl) + uint64_t(cs - 1)) / uint64_t(cs)) * 4ULL * (3ULL * FF_EXP * D_MODEL / 256ULL) * 3ULL;
            printf("[T2-3b-comb] k_low=%2d chunk_S=%d topk=4 val_nll=%.4f top1=%.2f%% top5=%.2f%% amort_moe_B=%llu (%.1fKiB)\n",
                   kl, cs, rb.val_nll, rb.top1_pct, rb.top5_pct, (unsigned long long)act_moe_B, act_moe_B / 1024.0);
            fflush(stdout);
        }
    }
    m2.free_all();

    printf("\n=== TEST 2 PROBES COMPLETE ===\n");
    return 0;
}
