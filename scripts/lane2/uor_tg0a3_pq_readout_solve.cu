// Transfer-Gate-0A3 (TG0-A3): Pure CUDA C++17 Subspace-LUT (PQ) Readout Solver.
// Law 8: Zero Python. Does NOT modify frozen UORQ40 container or uor_q40_qat_train.cu.
//
// Reuses saved TG0-A FWHT trajectory dumps (boundary 10 = L=40) from --out-dir:
//   cal_h_fwht.f16, val_h_fwht.f16, cal_toks.i32, val_toks.i32
//
// Sections:
//   C1: Exact dense quantization ceilings at roDim in {512, 1024, 2048} + Oracle Top-M ceiling.
//   C2: Zero-overfitting pure-integer PQ Stage-1 (K=16 i8x16.swizzle & K=256 byte LUT)
//       + exact bit-plane Stage-2 refinement on Top-M in {0, 64, 128, 256}.
//   C3: Winning config parity check with UORL-INT4 (3-plane {-7..+7}) & ternary PQ centroids
//       + save tg0a3_best_pq_readout.bin.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_tg0a3_pq_readout_solve.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/uor_tg0a3_pq_readout_solve

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

#include <cusolverDn.h>
#include <sys/stat.h>
#include <numeric>

namespace tg0a3 {

static constexpr int V32 = 32768;
static constexpr int D = D_MODEL; // 2048
static constexpr int BOUND_IDX = 10; // L=40 final pre-readout

// -----------------------------------------------------------------------------
// CUDA Kernels (zero register spills, no std:: inside __global__)
// -----------------------------------------------------------------------------

__global__ void k_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_scale_cols_f32(const float* U, const float* w, float* dst, int n_dim) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(n_dim) * n_dim;
    if (idx < tot) dst[idx] = U[idx] * w[int(idx / n_dim)];
}

__global__ void k_transpose_f32(const float* src, float* dst, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * cols;
    if (idx < tot) {
        int r = int(idx / cols);
        int c = int(idx % cols);
        dst[size_t(c) * rows + r] = src[idx];
    }
}

__global__ void k_col_mean_f32(const float* X, float* mean, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    double s = 0.0;
    for (int r = 0; r < rows; ++r) s += double(X[size_t(r) * cols + c]);
    mean[c] = float(s / double(rows > 0 ? rows : 1));
}

__global__ void k_sub_vec_rows_f32(const float* X, const float* v, float* Y, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * cols;
    if (idx < tot) Y[idx] = X[idx] - v[idx % cols];
}

__global__ void k_add_bias_rows_f32(float* Y, const float* b, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * cols;
    if (idx < tot) Y[idx] += b[idx % cols];
}

__global__ void k_add_diag_f32(float* A, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) A[size_t(i) * n + i] += val;
}

__global__ void k_row_scale_inplace_f32(float* X, const float* sc, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * cols;
    if (idx < tot) X[idx] *= sc[idx / cols];
}

__global__ void k_apply_row_col_scales_f32(float* Y, const float* row_sc, const float* col_sc, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * cols;
    if (idx < tot) {
        int r = int(idx / cols);
        int c = int(idx % cols);
        Y[idx] *= row_sc[r] * col_sc[c];
    }
}

// Normalized orthogonal FWHT for power-of-2 r in {256, 512, 1024}
__global__ void k_fwht_r_rows(const float* X, float* Y, int rows, int r) {
    int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float smem[];
    const float* xr = X + size_t(row) * r;
    float* yr = Y + size_t(row) * r;
    for (int i = threadIdx.x; i < r; i += blockDim.x) smem[i] = xr[i];
    __syncthreads();
    int half_r = r >> 1;
    for (int len = 1; len < r; len <<= 1) {
        int mask = len - 1;
        for (int p = threadIdx.x; p < half_r; p += blockDim.x) {
            int blk = p & ~mask;
            int off = p & mask;
            int i0 = (blk << 1) + off;
            int i1 = i0 + len;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf(float(r));
    for (int i = threadIdx.x; i < r; i += blockDim.x) yr[i] = smem[i] * inv;
}

// 1-plane AbsMean ternary {-1, 0, +1} with LS-refined row scale s1[r]
__global__ void k_quant_ternary_1p_rows(const float* W, float* Wq, float* s1, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* wr = W + size_t(r) * cols;
    float* wqr = Wq + size_t(r) * cols;
    __shared__ float ssum[256];
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += fabsf(wr[c]);
    ssum[threadIdx.x] = acc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float gamma = ssum[0] / float(cols);
    float inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    float num = 0.0f, den = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        float q = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        num += q * wr[c]; den += q * q;
    }
    ssum[threadIdx.x] = num; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float tot_num = ssum[0]; __syncthreads();
    ssum[threadIdx.x] = den; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float sc = (ssum[0] > 0.0f) ? (tot_num / ssum[0]) : 0.0f;
    if (threadIdx.x == 0) s1[r] = sc;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        wqr[c] = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
    }
}

// 2-plane residual ternary: Wq = T1 + 0.5 * T2, single LS-refined scale s1[r]
__global__ void k_quant_ternary_2p_rows(const float* W, float* Wq, float* s1, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* wr = W + size_t(r) * cols;
    float* wqr = Wq + size_t(r) * cols;
    __shared__ float ssum[256];
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += fabsf(wr[c]);
    ssum[threadIdx.x] = acc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float gamma = ssum[0] / float(cols);
    float inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    float num1 = 0.0f, den1 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        float t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        num1 += t1 * wr[c]; den1 += t1 * t1;
    }
    ssum[threadIdx.x] = num1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float tn1 = ssum[0]; __syncthreads();
    ssum[threadIdx.x] = den1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float sc1 = (ssum[0] > 0.0f) ? (tn1 / ssum[0]) : 0.0f;
    float num2 = 0.0f, den2 = 0.0f, th2 = 0.25f * fabsf(sc1);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        float t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1;
        float t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        float q = t1 + 0.5f * t2;
        num2 += q * wr[c]; den2 += q * q;
    }
    ssum[threadIdx.x] = num2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float tn2 = ssum[0]; __syncthreads();
    ssum[threadIdx.x] = den2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float sc2 = (ssum[0] > 0.0f) ? (tn2 / ssum[0]) : 0.0f;
    if (threadIdx.x == 0) s1[r] = sc2;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        float t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1;
        float t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        wqr[c] = t1 + 0.5f * t2;
    }
}

// mode=0: UORL-INT4 ({-7..+7}), mode=1: UORL-INT5 ({-15..+15}), mode=2: Z256-INT8 ({-127..+127})
__global__ void k_quant_act_rows(const float* X, float* Xq, float* x_sc, int rows, int cols, int mode) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float* xqr = Xq + size_t(r) * cols;
    __shared__ float ssum[256];
    float mean = 0.0f;
    if (mode == 2) {
        float acc = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += xr[c];
        ssum[threadIdx.x] = acc; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
        mean = ssum[0] / float(cols);
    }
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = xr[c] - mean;
        s2 += d * d;
    }
    ssum[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(ssum[0] / float(cols) + 1e-12f);
    float gain = (mode == 0) ? 3.0f : ((mode == 1) ? 6.0f : 64.0f);
    float max_m = (mode == 0) ? 7.0f : ((mode == 1) ? 15.0f : 127.0f);
    float sc = gain / rms;
    if (threadIdx.x == 0) x_sc[r] = rms / gain;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float q = nearbyintf((xr[c] - mean) * sc);
        if (q > max_m) q = max_m;
        if (q < -max_m) q = -max_m;
        xqr[c] = q;
    }
}

// Slice contiguous subspace columns [b*sub .. (b+1)*sub) from W[V32, rd] -> out[V32, sub]
__global__ void k_extract_sub(const float* W, float* out, int rows, int rd, int col_off, int sub) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * sub;
    if (idx < tot) {
        int r = int(idx / sub);
        int c = int(idx % sub);
        out[idx] = W[size_t(r) * rd + col_off + c];
    }
}

__global__ void k_row_norm2_f32(const float* X, float* out, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) s += xr[c] * xr[c];
    out[r] = s;
}

__global__ void k_pq_assign(const float* dots, const float* cn2, int* asg, int rows, int K) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* dr = dots + size_t(r) * K;
    int bk = 0;
    float bv = cn2[0] - 2.0f * dr[0];
    for (int k = 1; k < K; ++k) {
        float v = cn2[k] - 2.0f * dr[k];
        if (v < bv) { bv = v; bk = k; }
    }
    asg[r] = bk;
}

__global__ void k_pq_accum(const float* subW, const int* asg, float* csum, int* ccnt, int rows, int sub, int K) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int k = asg[r];
    if (threadIdx.x == 0) atomicAdd(&ccnt[k], 1);
    const float* wr = subW + size_t(r) * sub;
    float* cr = csum + size_t(k) * sub;
    for (int c = threadIdx.x; c < sub; c += blockDim.x) atomicAdd(&cr[c], wr[c]);
}

__global__ void k_pq_finalize(const float* csum, const int* ccnt, const float* subW, float* C, int rows, int sub, int K, int iter) {
    int k = blockIdx.x;
    if (k >= K) return;
    int cnt = ccnt[k];
    float* dst = C + size_t(k) * sub;
    if (cnt > 0) {
        float inv = 1.0f / float(cnt);
        const float* src = csum + size_t(k) * sub;
        for (int c = threadIdx.x; c < sub; c += blockDim.x) dst[c] = src[c] * inv;
    } else {
        int seed_row = int((uint64_t(k * 997 + iter * 131 + 17) * 2654435761ULL) % uint64_t(rows));
        const float* src = subW + size_t(seed_row) * sub;
        for (int c = threadIdx.x; c < sub; c += blockDim.x) dst[c] = src[c];
    }
}

__global__ void k_store_codes_u8(const int* asg, uint8_t* codes, int rows, int B, int b) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) codes[size_t(r) * B + b] = uint8_t(asg[r]);
}

// Quantize per-token LUT table T_f[N, B*K] into T_i8[N, B*K] (int8 [-127..127]) with single scalar scale lut_sc[N]
__global__ void k_quant_lut_i8(const float* T_f, int8_t* T_i8, float* lut_sc, int N, int BK) {
    int r = blockIdx.x;
    if (r >= N) return;
    const float* tr = T_f + size_t(r) * BK;
    int8_t* qr = T_i8 + size_t(r) * BK;
    __shared__ float smx[256];
    float mx = 0.0f;
    for (int i = threadIdx.x; i < BK; i += blockDim.x) mx = fmaxf(mx, fabsf(tr[i]));
    smx[threadIdx.x] = mx; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + s]); __syncthreads(); }
    float rmx = smx[0];
    float sc = (rmx > 1e-12f) ? (rmx / 127.0f) : 1.0f;
    float inv = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
    if (threadIdx.x == 0) lut_sc[r] = sc;
    for (int i = threadIdx.x; i < BK; i += blockDim.x) {
        float q = nearbyintf(tr[i] * inv);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        qr[i] = int8_t(int(q));
    }
}

// Compute Stage-1 PQ-INT8 scores[N_chunk, V32] = lut_sc[t] * sum_b T_i8[t, b, codes[v, b]] + b_vocab[v]
// Launch: grid=(V32/256, N_chunk), block=256 (each thread handles 1 token-vocab pair)
__global__ void k_pq_score_all(const int8_t* T_i8, const float* lut_sc, const uint8_t* codes, const float* b_vocab, float* scores, int N_chunk, int V, int B, int K) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (v >= V || t >= N_chunk) return;
    const int8_t* tr = T_i8 + size_t(t) * B * K;
    const uint8_t* cv = codes + size_t(v) * B;
    int acc = 0;
    for (int b = 0; b < B; ++b) {
        acc += int(tr[b * K + int(cv[b])]);
    }
    scores[size_t(t) * V + v] = lut_sc[t] * float(acc) + b_vocab[v];
}

// -----------------------------------------------------------------------------
// Host helpers
// -----------------------------------------------------------------------------

struct DenseMetrics { double nll = 0.0, top1 = 0.0, top5 = 0.0; };

static DenseMetrics eval_dense_host(const std::vector<float>& lg, int N, int V, const std::vector<int>& tgts, std::vector<int>* out_arg = nullptr) {
    double sum_nll = 0.0; int n1 = 0, n5 = 0;
    if (out_arg) out_arg->resize(N);
    for (int r = 0; r < N; ++r) {
        const float* row = lg.data() + size_t(r) * V;
        int tgt = tgts[r];
        float mx = -1e30f; int bi = 0;
        for (int i = 0; i < V; ++i) if (row[i] > mx) { mx = row[i]; bi = i; }
        double se = 0.0; float tv = row[tgt]; int gt = 0;
        for (int i = 0; i < V; ++i) { se += std::exp(double(row[i] - mx)); if (row[i] > tv) gt++; }
        sum_nll += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
        if (bi == tgt) n1++;
        if (gt < 5) n5++;
        if (out_arg) (*out_arg)[r] = bi;
    }
    return {sum_nll / std::max(1, N), 100.0 * n1 / std::max(1, N), 100.0 * n5 / std::max(1, N)};
}

static void eval_oracle_topM(const std::vector<float>& lg_q, const std::vector<float>& lg_t, int N, const std::vector<int>& tgts, const char* tag) {
    std::vector<int> idx(V32);
    std::vector<float> tprob(V32);
    for (int M : {64, 128, 256, 512}) {
        int gt_h = 0, t1_h = 0; double sum_pm = 0.0;
        for (int r = 0; r < N; ++r) {
            const float* qr = lg_q.data() + size_t(r) * V32;
            const float* tr = lg_t.data() + size_t(r) * V32;
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + M, idx.end(), [&](int a, int b) { return qr[a] > qr[b]; });
            float tmx = -1e30f; int tbi = 0;
            for (int v = 0; v < V32; ++v) if (tr[v] > tmx) { tmx = tr[v]; tbi = v; }
            double tse = 0.0;
            for (int v = 0; v < V32; ++v) { float e = std::exp(tr[v] - tmx); tprob[v] = e; tse += e; }
            int tgt = tgts[r];
            double pm = 0.0; bool ghit = false, t1hit = false;
            for (int i = 0; i < M; ++i) {
                int v = idx[i];
                pm += tprob[v];
                if (v == tgt) ghit = true;
                if (v == tbi) t1hit = true;
            }
            if (ghit) gt_h++;
            if (t1hit) t1_h++;
            sum_pm += pm / std::max(tse, 1e-300);
        }
        printf("[C1-ORACLE] %-16s M=%3d | val_rec=%5.2f%% top1_rec=%5.2f%% pmass=%5.2f%%\n",
               tag, M, 100.0 * gt_h / N, 100.0 * t1_h / N, 100.0 * sum_pm / N);
    }
}

static void syevd_gpu(cusolverDnHandle_t cs, float* d_A_inout, float* d_W, int n_dim) {
    int lwork = 0;
    if (cusolverDnSsyevd_bufferSize(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n_dim, d_A_inout, n_dim, d_W, &lwork) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cusolverDnSsyevd_bufferSize failed");
    float* d_work = nullptr; int* d_info = nullptr;
    CK(cudaMalloc(&d_work, size_t(lwork) * 4)); CK(cudaMalloc(&d_info, 4));
    if (cusolverDnSsyevd(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n_dim, d_A_inout, n_dim, d_W, d_work, lwork, d_info) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cusolverDnSsyevd failed");
    int info = 0; CK(cudaMemcpy(&info, d_info, 4, cudaMemcpyDeviceToHost));
    cudaFree(d_work); cudaFree(d_info);
    if (info != 0) throw std::runtime_error("cusolverDnSsyevd info=" + std::to_string(info));
}

static void invert_spd_gpu(cusolverDnHandle_t cs, cublasHandle_t cub, const float* d_A, float* d_Ainv, int n_dim, float eps) {
    float *d_U = nullptr, *d_lam = nullptr, *d_inv = nullptr, *d_T = nullptr;
    CK(cudaMalloc(&d_U, size_t(n_dim) * n_dim * 4));
    CK(cudaMalloc(&d_lam, n_dim * 4)); CK(cudaMalloc(&d_inv, n_dim * 4));
    CK(cudaMalloc(&d_T, size_t(n_dim) * n_dim * 4));
    CK(cudaMemcpy(d_U, d_A, size_t(n_dim) * n_dim * 4, cudaMemcpyDeviceToDevice));
    syevd_gpu(cs, d_U, d_lam, n_dim);
    std::vector<float> h_lam(n_dim), h_inv(n_dim);
    CK(cudaMemcpy(h_lam.data(), d_lam, n_dim * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n_dim; ++i) h_inv[i] = 1.0f / std::max(h_lam[i], eps);
    CK(cudaMemcpy(d_inv, h_inv.data(), n_dim * 4, cudaMemcpyHostToDevice));
    k_scale_cols_f32<<<(size_t(n_dim) * n_dim + 255) / 256, 256>>>(d_U, d_inv, d_T, n_dim);
    float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, n_dim, n_dim, n_dim, &one, d_T, n_dim, d_U, n_dim, &zero, d_Ainv, n_dim));
    cudaFree(d_U); cudaFree(d_lam); cudaFree(d_inv); cudaFree(d_T);
}

static void ridge_refit_W(cusolverDnHandle_t cs, cublasHandle_t cub, int rd, int N_cal, const float* d_Hcal_c, const float* d_W32, const float* d_Zcal_q, float* d_W_out) {
    float *d_G = nullptr, *d_Ginv = nullptr, *d_HZ = nullptr, *d_WZ = nullptr;
    CK(cudaMalloc(&d_G, size_t(rd) * rd * 4));
    CK(cudaMalloc(&d_Ginv, size_t(rd) * rd * 4));
    CK(cudaMalloc(&d_HZ, size_t(D) * rd * 4));
    CK(cudaMalloc(&d_WZ, size_t(V32) * rd * 4));
    float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, rd, rd, N_cal, &one, d_Zcal_q, rd, d_Zcal_q, rd, &zero, d_G, rd));
    std::vector<float> h_G(size_t(rd) * rd);
    CK(cudaMemcpy(h_G.data(), d_G, size_t(rd) * rd * 4, cudaMemcpyDeviceToHost));
    double tr = 0.0; for (int i = 0; i < rd; ++i) tr += h_G[size_t(i) * rd + i];
    float lam = float(1e-3 * tr / std::max(1, rd));
    k_add_diag_f32<<<(rd + 255) / 256, 256>>>(d_G, lam, rd);
    invert_spd_gpu(cs, cub, d_G, d_Ginv, rd, lam * 0.1f);
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, D, rd, N_cal, &one, d_Hcal_c, D, d_Zcal_q, rd, &zero, d_HZ, D));
    gemm_f32(cub, d_W32, d_HZ, d_WZ, V32, rd, D);
    gemm_f32(cub, d_WZ, d_Ginv, d_W_out, V32, rd, rd);
    cudaFree(d_G); cudaFree(d_Ginv); cudaFree(d_HZ); cudaFree(d_WZ);
}

static void load_boundary10_f16_to_f32(const std::string& path, int N, float* d_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open: " + path);
    size_t row_bytes = size_t(N) * D * sizeof(__half);
    ifs.seekg(int64_t(size_t(BOUND_IDX) * row_bytes));
    std::vector<__half> buf(size_t(N) * D);
    ifs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(row_bytes));
    if (!ifs) throw std::runtime_error("short read on: " + path);
    __half* d_tmp = nullptr; CK(cudaMalloc(&d_tmp, row_bytes));
    CK(cudaMemcpy(d_tmp, buf.data(), row_bytes, cudaMemcpyHostToDevice));
    k_f16_to_f32<<<(size_t(N) * D + 255) / 256, 256>>>(d_tmp, d_out, size_t(N) * D);
    cudaFree(d_tmp);
}

static std::vector<int> load_tgts(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open: " + path);
    ifs.seekg(0, std::ios::end); size_t bytes = size_t(ifs.tellg()); ifs.seekg(0, std::ios::beg);
    std::vector<int32_t> raw(bytes / 4);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(bytes));
    int N = int(raw.size() / 2);
    std::vector<int> tgts(N);
    for (int i = 0; i < N; ++i) tgts[i] = int(raw[2 * i + 1]);
    return tgts;
}

static void eval_quant_readout(
    cublasHandle_t cub, int rd, int N_cal, int N_val,
    const float* d_Hcal_c, const float* d_Hval_c,
    const float* d_Pr, const float* d_Wr, const float* d_bvocab,
    bool direct, int act_mode, int wp, bool drop_z_gain,
    float* d_lg_val, std::vector<float>& h_lg_val,
    float* d_Zcal_out = nullptr, float* d_Zval_out = nullptr,
    float* d_Weff_out = nullptr
) {
    float *d_Zc = nullptr, *d_Zv = nullptr;
    CK(cudaMalloc(&d_Zc, size_t(N_cal) * rd * 4));
    CK(cudaMalloc(&d_Zv, size_t(N_val) * rd * 4));
    if (direct) {
        CK(cudaMemcpy(d_Zc, d_Hcal_c, size_t(N_cal) * rd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_Zv, d_Hval_c, size_t(N_val) * rd * 4, cudaMemcpyDeviceToDevice));
    } else {
        float *d_Pq = nullptr, *d_Ps = nullptr, *d_Xq = nullptr, *d_Xs = nullptr;
        CK(cudaMalloc(&d_Pq, size_t(rd) * D * 4)); CK(cudaMalloc(&d_Ps, rd * 4));
        if (wp == 2) k_quant_ternary_2p_rows<<<rd, 256>>>(d_Pr, d_Pq, d_Ps, rd, D);
        else         k_quant_ternary_1p_rows<<<rd, 256>>>(d_Pr, d_Pq, d_Ps, rd, D);
        CK(cudaMalloc(&d_Xq, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_Xs, N_cal * 4));
        k_quant_act_rows<<<N_cal, 256>>>(d_Hcal_c, d_Xq, d_Xs, N_cal, D, act_mode);
        gemm_f32(cub, d_Xq, d_Pq, d_Zc, N_cal, rd, D);
        k_apply_row_col_scales_f32<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zc, d_Xs, d_Ps, N_cal, rd);
        cudaFree(d_Xq); cudaFree(d_Xs);

        CK(cudaMalloc(&d_Xq, size_t(N_val) * D * 4)); CK(cudaMalloc(&d_Xs, N_val * 4));
        k_quant_act_rows<<<N_val, 256>>>(d_Hval_c, d_Xq, d_Xs, N_val, D, act_mode);
        gemm_f32(cub, d_Xq, d_Pq, d_Zv, N_val, rd, D);
        k_apply_row_col_scales_f32<<<(size_t(N_val) * rd + 255) / 256, 256>>>(d_Zv, d_Xs, d_Ps, N_val, rd);
        cudaFree(d_Xq); cudaFree(d_Xs);
        cudaFree(d_Pq); cudaFree(d_Ps);
    }
    if (d_Zcal_out) CK(cudaMemcpy(d_Zcal_out, d_Zc, size_t(N_cal) * rd * 4, cudaMemcpyDeviceToDevice));
    if (d_Zval_out) CK(cudaMemcpy(d_Zval_out, d_Zv, size_t(N_val) * rd * 4, cudaMemcpyDeviceToDevice));

    float *d_Wq = nullptr, *d_Ws = nullptr, *d_Zq = nullptr, *d_Zs = nullptr;
    CK(cudaMalloc(&d_Wq, size_t(V32) * rd * 4)); CK(cudaMalloc(&d_Ws, V32 * 4));
    if (wp == 2) k_quant_ternary_2p_rows<<<V32, 256>>>(d_Wr, d_Wq, d_Ws, V32, rd);
    else         k_quant_ternary_1p_rows<<<V32, 256>>>(d_Wr, d_Wq, d_Ws, V32, rd);
    if (d_Weff_out) {
        CK(cudaMemcpy(d_Weff_out, d_Wq, size_t(V32) * rd * 4, cudaMemcpyDeviceToDevice));
        k_row_scale_inplace_f32<<<(size_t(V32) * rd + 255) / 256, 256>>>(d_Weff_out, d_Ws, V32, rd);
    }

    CK(cudaMalloc(&d_Zq, size_t(N_val) * rd * 4)); CK(cudaMalloc(&d_Zs, N_val * 4));
    k_quant_act_rows<<<N_val, 256>>>(d_Zv, d_Zq, d_Zs, N_val, rd, act_mode);
    if (drop_z_gain) {
        float *d_Zqc = nullptr, *d_Zsc = nullptr;
        CK(cudaMalloc(&d_Zqc, size_t(N_cal) * rd * 4)); CK(cudaMalloc(&d_Zsc, N_cal * 4));
        k_quant_act_rows<<<N_cal, 256>>>(d_Zc, d_Zqc, d_Zsc, N_cal, rd, act_mode);
        std::vector<float> hz(N_cal); CK(cudaMemcpy(hz.data(), d_Zsc, N_cal * 4, cudaMemcpyDeviceToHost));
        double mz = 0.0; for (float v : hz) mz += v;
        std::vector<float> hfz(N_val, float(mz / N_cal));
        CK(cudaMemcpy(d_Zs, hfz.data(), N_val * 4, cudaMemcpyHostToDevice));
        cudaFree(d_Zqc); cudaFree(d_Zsc);
    }
    gemm_f32(cub, d_Zq, d_Wq, d_lg_val, N_val, V32, rd);
    k_apply_row_col_scales_f32<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_Zs, d_Ws, N_val, V32);
    k_add_bias_rows_f32<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_bvocab, N_val, V32);
    h_lg_val.resize(size_t(N_val) * V32);
    CK(cudaMemcpy(h_lg_val.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));

    cudaFree(d_Wq); cudaFree(d_Ws); cudaFree(d_Zq); cudaFree(d_Zs);
    cudaFree(d_Zc); cudaFree(d_Zv);
}

// Build unweighted GPU PQ codebook (15 Lloyd iters) strictly from d_Weff[V32, rd] (ZERO cal tokens!)
struct PqModel {
    int rd, B, K, sub;
    std::vector<uint8_t> codes;   // [V32, B]
    std::vector<float> centroids; // [B, K, sub]
};

static PqModel build_pq_gpu(cublasHandle_t cub, const float* d_Weff, int rd, int B, int K, int iters = 15) {
    PqModel pq; pq.rd = rd; pq.B = B; pq.K = K; pq.sub = rd / B;
    pq.codes.resize(size_t(V32) * B);
    pq.centroids.resize(size_t(B) * K * pq.sub);
    int sub = pq.sub;
    float *d_subW = nullptr, *d_C = nullptr, *d_dots = nullptr, *d_cn2 = nullptr, *d_csum = nullptr;
    int *d_asg = nullptr, *d_ccnt = nullptr; uint8_t* d_codes = nullptr;
    CK(cudaMalloc(&d_subW, size_t(V32) * sub * 4));
    CK(cudaMalloc(&d_C, size_t(K) * sub * 4));
    CK(cudaMalloc(&d_dots, size_t(V32) * K * 4));
    CK(cudaMalloc(&d_cn2, K * 4));
    CK(cudaMalloc(&d_csum, size_t(K) * sub * 4));
    CK(cudaMalloc(&d_asg, V32 * 4));
    CK(cudaMalloc(&d_ccnt, K * 4));
    CK(cudaMalloc(&d_codes, size_t(V32) * B));

    std::vector<float> h_subW(size_t(V32) * sub), h_C(size_t(K) * sub);
    for (int b = 0; b < B; ++b) {
        k_extract_sub<<<(size_t(V32) * sub + 255) / 256, 256>>>(d_Weff, d_subW, V32, rd, b * sub, sub);
        CK(cudaMemcpy(h_subW.data(), d_subW, size_t(V32) * sub * 4, cudaMemcpyDeviceToHost));
        for (int k = 0; k < K; ++k) {
            int row = int((uint64_t(k) * V32) / K);
            std::memcpy(h_C.data() + size_t(k) * sub, h_subW.data() + size_t(row) * sub, size_t(sub) * 4);
        }
        CK(cudaMemcpy(d_C, h_C.data(), size_t(K) * sub * 4, cudaMemcpyHostToDevice));
        for (int it = 0; it < iters; ++it) {
            k_row_norm2_f32<<<(K + 255) / 256, 256>>>(d_C, d_cn2, K, sub);
            gemm_f32(cub, d_subW, d_C, d_dots, V32, K, sub);
            k_pq_assign<<<(V32 + 255) / 256, 256>>>(d_dots, d_cn2, d_asg, V32, K);
            if (it + 1 < iters) {
                CK(cudaMemset(d_csum, 0, size_t(K) * sub * 4));
                CK(cudaMemset(d_ccnt, 0, K * 4));
                k_pq_accum<<<V32, 64>>>(d_subW, d_asg, d_csum, d_ccnt, V32, sub, K);
                k_pq_finalize<<<K, 64>>>(d_csum, d_ccnt, d_subW, d_C, V32, sub, K, it);
            }
        }
        k_store_codes_u8<<<(V32 + 255) / 256, 256>>>(d_asg, d_codes, V32, B, b);
        CK(cudaMemcpy(pq.centroids.data() + size_t(b) * K * sub, d_C, size_t(K) * sub * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaMemcpy(pq.codes.data(), d_codes, size_t(V32) * B, cudaMemcpyDeviceToHost));
    cudaFree(d_subW); cudaFree(d_C); cudaFree(d_dots); cudaFree(d_cn2);
    cudaFree(d_csum); cudaFree(d_asg); cudaFree(d_ccnt); cudaFree(d_codes);
    return pq;
}

// Per-subspace symmetric INT8 quantization: single scalar scale sc = max|C| / 127
__global__ void k_quant_int8_sym_matrix(const float* C, float* Cq, int n) {
    __shared__ float smx[256];
    float mx = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, fabsf(C[i]));
    smx[threadIdx.x] = mx; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + s]); __syncthreads(); }
    float rmx = smx[0];
    float sc = (rmx > 1e-12f) ? (rmx / 127.0f) : 1.0f;
    float inv = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float q = nearbyintf(C[i] * inv);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        Cq[i] = q * sc;
    }
}

// Compute serve-faithful PQ-INT8 LUT table T_i8[N, B*K] + lut_sc[N] from exact quantized Z_q_eff[N, rd]
// cent_mode: 0=FP32, 1=INT8 symmetric per subspace, 2=TERN-1P, 3=TERN-2P
static void compute_pq_lut_i8(
    cublasHandle_t cub,
    const float* d_Z_eff, int N, const PqModel& pq,
    int8_t* d_T_i8, float* d_lut_sc,
    int cent_mode
) {
    int B = pq.B, K = pq.K, sub = pq.sub;
    float *d_Tf = nullptr, *d_zb = nullptr, *d_C = nullptr, *d_Cq = nullptr, *d_Cs = nullptr, *d_tb = nullptr;
    CK(cudaMalloc(&d_Tf, size_t(N) * B * K * 4));
    CK(cudaMalloc(&d_zb, size_t(N) * sub * 4));
    CK(cudaMalloc(&d_C, size_t(K) * sub * 4));
    CK(cudaMalloc(&d_Cq, size_t(K) * sub * 4));
    CK(cudaMalloc(&d_Cs, K * 4));
    CK(cudaMalloc(&d_tb, size_t(N) * K * 4));
    for (int b = 0; b < B; ++b) {
        k_extract_sub<<<(size_t(N) * sub + 255) / 256, 256>>>(d_Z_eff, d_zb, N, pq.rd, b * sub, sub);
        CK(cudaMemcpy(d_C, pq.centroids.data() + size_t(b) * K * sub, size_t(K) * sub * 4, cudaMemcpyHostToDevice));
        const float* d_Cuse = d_C;
        if (cent_mode == 1) {
            k_quant_int8_sym_matrix<<<1, 256>>>(d_C, d_Cq, K * sub);
            d_Cuse = d_Cq;
        } else if (cent_mode == 2) {
            k_quant_ternary_1p_rows<<<K, 256>>>(d_C, d_Cq, d_Cs, K, sub);
            k_row_scale_inplace_f32<<<(size_t(K) * sub + 255) / 256, 256>>>(d_Cq, d_Cs, K, sub);
            d_Cuse = d_Cq;
        } else if (cent_mode == 3) {
            k_quant_ternary_2p_rows<<<K, 256>>>(d_C, d_Cq, d_Cs, K, sub);
            k_row_scale_inplace_f32<<<(size_t(K) * sub + 255) / 256, 256>>>(d_Cq, d_Cs, K, sub);
            d_Cuse = d_Cq;
        }
        gemm_f32(cub, d_zb, d_Cuse, d_tb, N, K, sub);
        // Copy [N, K] into slice b of T_f[N, B*K] via cudaMemcpy2D
        CK(cudaMemcpy2D(d_Tf + b * K, size_t(B) * K * 4, d_tb, size_t(K) * 4, size_t(K) * 4, N, cudaMemcpyDeviceToDevice));
    }
    k_quant_lut_i8<<<N, 256>>>(d_Tf, d_T_i8, d_lut_sc, N, B * K);
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_C); cudaFree(d_Cq); cudaFree(d_Cs); cudaFree(d_tb);
}

struct PqEvalStats {
    double val_nll_s1 = 0.0, top1_s1 = 0.0, top5_s1 = 0.0;
    double cal_rec[3] = {}, val_rec[3] = {}, top1_rec[3] = {}, pmass[3] = {}, agree[3] = {};
    double hit_nll[3] = {}, f30[3] = {}, hybrid[3] = {};
};

static PqEvalStats eval_pq_stage12(
    cublasHandle_t cub,
    const PqModel& pq,
    const float* d_Zcal_eff, int N_cal, const std::vector<int>& cal_tgts,
    const float* d_Zval_eff, int N_val, const std::vector<int>& val_tgts,
    const float* d_bvocab,
    const std::vector<float>& h_lg_q,
    const std::vector<float>& h_lg_teacher,
    const std::vector<int>& q_arg,
    int cent_mode
) {
    PqEvalStats st;
    int B = pq.B, K = pq.K;
    uint8_t* d_codes = nullptr;
    CK(cudaMalloc(&d_codes, pq.codes.size()));
    CK(cudaMemcpy(d_codes, pq.codes.data(), pq.codes.size(), cudaMemcpyHostToDevice));

    // Val Stage-1 scores
    int8_t* d_Tv = nullptr; float *d_lsc_v = nullptr, *d_sv = nullptr;
    CK(cudaMalloc(&d_Tv, size_t(N_val) * B * K));
    CK(cudaMalloc(&d_lsc_v, N_val * 4));
    CK(cudaMalloc(&d_sv, size_t(N_val) * V32 * 4));
    compute_pq_lut_i8(cub, d_Zval_eff, N_val, pq, d_Tv, d_lsc_v, cent_mode);
    k_pq_score_all<<<dim3(V32 / 256, N_val), 256>>>(d_Tv, d_lsc_v, d_codes, d_bvocab, d_sv, N_val, V32, B, K);
    std::vector<float> h_sv(size_t(N_val) * V32);
    CK(cudaMemcpy(h_sv.data(), d_sv, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_Tv); cudaFree(d_lsc_v); cudaFree(d_sv);

    // M=0 Stage-1 dense metrics
    auto m0 = eval_dense_host(h_sv, N_val, V32, val_tgts);
    st.val_nll_s1 = m0.nll; st.top1_s1 = m0.top1; st.top5_s1 = m0.top5;

    // Val M in {64, 128, 256}
    const int Ms[3] = {64, 128, 256};
    std::vector<int> idx(V32);
    std::vector<float> tprob(V32), hyb(V32);
    int gt_h[3] = {}, t1_h[3] = {}, ag[3] = {};
    double spm[3] = {}, shn[3] = {}, sf30[3] = {}, shyb[3] = {};
    for (int r = 0; r < N_val; ++r) {
        const float* s1 = h_sv.data() + size_t(r) * V32;
        const float* qr = h_lg_q.data() + size_t(r) * V32;
        const float* tr = h_lg_teacher.data() + size_t(r) * V32;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 256, idx.end(), [&](int a, int b) { return s1[a] > s1[b]; });
        float tmx = -1e30f; int tbi = 0;
        for (int v = 0; v < V32; ++v) if (tr[v] > tmx) { tmx = tr[v]; tbi = v; }
        double tse = 0.0;
        for (int v = 0; v < V32; ++v) { float e = std::exp(tr[v] - tmx); tprob[v] = e; tse += e; }
        int tgt = val_tgts[r];

        for (int mi = 0; mi < 3; ++mi) {
            int M = Ms[mi];
            double pm = 0.0; bool ghit = false, t1hit = false;
            float qmx = -1e30f; int qbi = 0;
            for (int i = 0; i < M; ++i) {
                int v = idx[i]; pm += tprob[v];
                if (v == tgt) ghit = true;
                if (v == tbi) t1hit = true;
                if (qr[v] > qmx) { qmx = qr[v]; qbi = v; }
            }
            if (ghit) gt_h[mi]++;
            if (t1hit) t1_h[mi]++;
            if (qbi == q_arg[r]) ag[mi]++;
            spm[mi] += pm / std::max(tse, 1e-300);

            double qse = 0.0;
            for (int i = 0; i < M; ++i) qse += std::exp(double(qr[idx[i]] - qmx));
            if (ghit) {
                double nll_c = double(qmx) + std::log(std::max(qse, 1e-300)) - double(qr[tgt]);
                shn[mi] += nll_c; sf30[mi] += nll_c;
            } else {
                sf30[mi] += double(qmx) + std::log(std::max(qse, 1e-300)) - (-30.0);
            }

            // Hybrid globally calibrated 32,768-way: Stage-2 exact on Top-M, Stage-1 PQ-INT8 on rest
            std::memcpy(hyb.data(), s1, size_t(V32) * 4);
            for (int i = 0; i < M; ++i) hyb[idx[i]] = qr[idx[i]];
            float hmx = -1e30f;
            for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0.0;
            for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v] - hmx));
            shyb[mi] += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
        }
    }
    for (int mi = 0; mi < 3; ++mi) {
        st.val_rec[mi] = 100.0 * gt_h[mi] / N_val;
        st.top1_rec[mi] = 100.0 * t1_h[mi] / N_val;
        st.pmass[mi] = 100.0 * spm[mi] / N_val;
        st.agree[mi] = 100.0 * ag[mi] / N_val;
        st.hit_nll[mi] = (gt_h[mi] > 0) ? (shn[mi] / gt_h[mi]) : 0.0;
        st.f30[mi] = sf30[mi] / N_val;
        st.hybrid[mi] = shyb[mi] / N_val;
    }

    // Cal GT recall check (chunked over N_cal to verify zero overfitting!)
    constexpr int CH = 2048;
    int8_t* d_Tc = nullptr; float *d_lsc_c = nullptr, *d_sc = nullptr;
    CK(cudaMalloc(&d_Tc, size_t(CH) * B * K));
    CK(cudaMalloc(&d_lsc_c, CH * 4));
    CK(cudaMalloc(&d_sc, size_t(CH) * V32 * 4));
    std::vector<float> h_sc(size_t(CH) * V32);
    int cal_hits[3] = {};
    for (int off = 0; off < N_cal; off += CH) {
        int b = std::min(CH, N_cal - off);
        compute_pq_lut_i8(cub, d_Zcal_eff + size_t(off) * pq.rd, b, pq, d_Tc, d_lsc_c, cent_mode);
        k_pq_score_all<<<dim3(V32 / 256, b), 256>>>(d_Tc, d_lsc_c, d_codes, d_bvocab, d_sc, b, V32, B, K);
        CK(cudaMemcpy(h_sc.data(), d_sc, size_t(b) * V32 * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < b; ++r) {
            const float* row = h_sc.data() + size_t(r) * V32;
            int tgt = cal_tgts[off + r];
            float tv = row[tgt]; int gt = 0;
            for (int v = 0; v < V32; ++v) if (row[v] > tv) gt++;
            for (int mi = 0; mi < 3; ++mi) if (gt < Ms[mi]) cal_hits[mi]++;
        }
    }
    for (int mi = 0; mi < 3; ++mi) st.cal_rec[mi] = 100.0 * cal_hits[mi] / N_cal;
    cudaFree(d_Tc); cudaFree(d_lsc_c); cudaFree(d_sc);
    cudaFree(d_codes);
    return st;
}

} // namespace tg0a3

int main(int argc, char** argv) {
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string s3_path = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin";
    std::string out_dir = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer";
    bool c3_b128_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--s3-tables" && i + 1 < argc) s3_path = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--c3-b128-only") c3_b128_only = true;
    }

    using namespace tg0a3;
    printf("=== TG0-A3: PURE-INTEGER PQ SUBSPACE-LUT STAGE-1 + EXACT BIT-PLANE STAGE-2 ===\n");
    auto cal_tgts = load_tgts(out_dir + "/cal_toks.i32");
    auto val_tgts = load_tgts(out_dir + "/val_toks.i32");
    int N_cal = int(cal_tgts.size()), N_val = int(val_tgts.size());
    printf("[data] N_cal=%d N_val=%d\n", N_cal, N_val); fflush(stdout);

    load_2i_tables_from_bin(s3_path);
    QatModel M; M.load(model_dir);
    cusolverDnHandle_t cs; cusolverDnCreate(&cs);

    float *d_Hcal = nullptr, *d_Hval = nullptr, *d_W32 = nullptr, *d_W32_raw = nullptr;
    CK(cudaMalloc(&d_Hcal, size_t(N_cal) * D * 4));
    CK(cudaMalloc(&d_Hval, size_t(N_val) * D * 4));
    CK(cudaMalloc(&d_W32, size_t(V32) * D * 4));
    CK(cudaMalloc(&d_W32_raw, size_t(V32) * D * 4));
    load_boundary10_f16_to_f32(out_dir + "/cal_h_fwht.f16", N_cal, d_Hcal);
    load_boundary10_f16_to_f32(out_dir + "/val_h_fwht.f16", N_val, d_Hval);
    tg0a3::k_f16_to_f32<<<(size_t(V32) * D + 255) / 256, 256>>>(M.d_out_f16, d_W32_raw, size_t(V32) * D);
    k_fwht_batch<<<V32, 256, D * 4>>>(d_W32_raw, M.d_s2048, d_W32, V32, D, 1);
    cudaFree(d_W32_raw);

    float* d_lg_val = nullptr; CK(cudaMalloc(&d_lg_val, size_t(N_val) * V32 * 4));
    gemm_f32(M.cub, d_Hval, d_W32, d_lg_val, N_val, V32, D);
    std::vector<float> h_lg_teacher(size_t(N_val) * V32);
    CK(cudaMemcpy(h_lg_teacher.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
    auto m_ref = eval_dense_host(h_lg_teacher, N_val, V32, val_tgts);
    printf("[REF] V32_fp32_nll=%.4f top1=%.2f%% top5=%.2f%% (ref=2.4041)\n", m_ref.nll, m_ref.top1, m_ref.top5);
    if (std::fabs(m_ref.nll - 2.4041) > 0.005) return 2;

    float *d_hbar = nullptr, *d_bvocab = nullptr, *d_Hcal_c = nullptr, *d_Hval_c = nullptr;
    CK(cudaMalloc(&d_hbar, D * 4)); CK(cudaMalloc(&d_bvocab, V32 * 4));
    CK(cudaMalloc(&d_Hcal_c, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_Hval_c, size_t(N_val) * D * 4));
    k_col_mean_f32<<<(D + 255) / 256, 256>>>(d_Hcal, d_hbar, N_cal, D);
    gemm_f32(M.cub, d_hbar, d_W32, d_bvocab, 1, V32, D);
    k_sub_vec_rows_f32<<<(size_t(N_cal) * D + 255) / 256, 256>>>(d_Hcal, d_hbar, d_Hcal_c, N_cal, D);
    k_sub_vec_rows_f32<<<(size_t(N_val) * D + 255) / 256, 256>>>(d_Hval, d_hbar, d_Hval_c, N_val, D);

    // FWHT_1024 self-check
    {
        int r = 1024; std::vector<float> hx(4 * r);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(std::sin(double(i) * 1.13 + 0.37));
        float *dx = nullptr, *dy = nullptr, *dz = nullptr;
        CK(cudaMalloc(&dx, hx.size() * 4)); CK(cudaMalloc(&dy, hx.size() * 4)); CK(cudaMalloc(&dz, hx.size() * 4));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        k_fwht_r_rows<<<4, 256, r * 4>>>(dx, dy, 4, r);
        k_fwht_r_rows<<<4, 256, r * 4>>>(dy, dz, 4, r);
        std::vector<float> hz(hx.size()); CK(cudaMemcpy(hz.data(), dz, hx.size() * 4, cudaMemcpyDeviceToHost));
        float me = 0.0f; for (size_t i = 0; i < hx.size(); ++i) me = std::max(me, std::fabs(hz[i] - hx[i]));
        printf("[C1-FWHT-CHECK] r=1024 max|H_r(H_r(x))-x|=%.3e\n", me);
        cudaFree(dx); cudaFree(dy); cudaFree(dz);
        if (me > 1e-4f) return 3;
    }

    // Centered WSVD eigendecomposition
    float *d_C = nullptr, *d_U = nullptr, *d_lam = nullptr, *d_GW = nullptr, *d_T1 = nullptr, *d_C12 = nullptr, *d_Cm12 = nullptr, *d_A = nullptr, *d_sig = nullptr, *d_w = nullptr;
    CK(cudaMalloc(&d_C, size_t(D) * D * 4)); CK(cudaMalloc(&d_U, size_t(D) * D * 4));
    CK(cudaMalloc(&d_lam, D * 4)); CK(cudaMalloc(&d_GW, size_t(D) * D * 4));
    CK(cudaMalloc(&d_T1, size_t(D) * D * 4)); CK(cudaMalloc(&d_C12, size_t(D) * D * 4));
    CK(cudaMalloc(&d_Cm12, size_t(D) * D * 4)); CK(cudaMalloc(&d_A, size_t(D) * D * 4));
    CK(cudaMalloc(&d_sig, D * 4)); CK(cudaMalloc(&d_w, D * 4));
    float alpha_c = 1.0f / float(N_cal), beta0 = 0.0f, alpha1 = 1.0f;
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, N_cal, &alpha_c, d_Hcal_c, D, d_Hcal_c, D, &beta0, d_C, D));
    CK(cudaMemcpy(d_U, d_C, size_t(D) * D * 4, cudaMemcpyDeviceToDevice));
    syevd_gpu(cs, d_U, d_lam, D);
    std::vector<float> h_lam(D), h_sq(D), h_isq(D);
    CK(cudaMemcpy(h_lam.data(), d_lam, D * 4, cudaMemcpyDeviceToHost));
    double ec = 0.0; for (float v : h_lam) ec += std::max(0.0f, v);
    float eps_c = float(1e-4 * ec / D);
    for (int i = 0; i < D; ++i) { float lp = std::max(0.0f, h_lam[i]); h_sq[i] = std::sqrt(lp); h_isq[i] = 1.0f / std::sqrt(lp + eps_c); }
    CK(cudaMemcpy(d_w, h_sq.data(), D * 4, cudaMemcpyHostToDevice));
    k_scale_cols_f32<<<(size_t(D) * D + 255) / 256, 256>>>(d_U, d_w, d_T1, D);
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, D, &alpha1, d_T1, D, d_U, D, &beta0, d_C12, D));
    CK(cudaMemcpy(d_w, h_isq.data(), D * 4, cudaMemcpyHostToDevice));
    k_scale_cols_f32<<<(size_t(D) * D + 255) / 256, 256>>>(d_U, d_w, d_T1, D);
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, D, &alpha1, d_T1, D, d_U, D, &beta0, d_Cm12, D));
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, V32, &alpha1, d_W32, D, d_W32, D, &beta0, d_GW, D));
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &alpha1, d_C12, D, d_GW, D, &beta0, d_T1, D));
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &alpha1, d_T1, D, d_C12, D, &beta0, d_A, D));
    syevd_gpu(cs, d_A, d_sig, D);
    std::vector<float> h_V_all(size_t(D) * D);
    CK(cudaMemcpy(h_V_all.data(), d_A, size_t(D) * D * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_C); cudaFree(d_U); cudaFree(d_lam); cudaFree(d_GW); cudaFree(d_T1); cudaFree(d_A); cudaFree(d_sig); cudaFree(d_w);

    auto build_wsvd_hr = [&](int rd, float alpha_bal, float* d_Ptil, float* d_Wtil) {
        std::vector<float> h_Vr(size_t(D) * rd);
        for (int i = 0; i < rd; ++i) std::memcpy(h_Vr.data() + size_t(i) * D, h_V_all.data() + size_t(D - 1 - i) * D, size_t(D) * 4);
        float *d_Vr = nullptr, *d_CVr = nullptr, *d_Pb = nullptr, *d_Wb = nullptr;
        CK(cudaMalloc(&d_Vr, size_t(D) * rd * 4)); CK(cudaMalloc(&d_CVr, size_t(D) * rd * 4));
        CK(cudaMalloc(&d_Pb, size_t(rd) * D * 4)); CK(cudaMalloc(&d_Wb, size_t(V32) * rd * 4));
        CK(cudaMemcpy(d_Vr, h_Vr.data(), size_t(D) * rd * 4, cudaMemcpyHostToDevice));
        CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, rd, D, &alpha1, d_Cm12, D, d_Vr, D, &beta0, d_Pb, D));
        CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, rd, D, &alpha1, d_C12, D, d_Vr, D, &beta0, d_CVr, D));
        gemm_f32(M.cub, d_W32, d_CVr, d_Wb, V32, rd, D);
        cudaFree(d_Vr); cudaFree(d_CVr);
        std::vector<float> h_P(size_t(rd) * D), h_W(size_t(V32) * rd);
        CK(cudaMemcpy(h_P.data(), d_Pb, size_t(rd) * D * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_W.data(), d_Wb, size_t(V32) * rd * 4, cudaMemcpyDeviceToHost));
        std::vector<double> wn2(rd, 0.0);
        for (int v = 0; v < V32; ++v) for (int j = 0; j < rd; ++j) wn2[j] += double(h_W[size_t(v) * rd + j]) * double(h_W[size_t(v) * rd + j]);
        for (int j = 0; j < rd; ++j) {
            double pn2 = 0.0; for (int c = 0; c < D; ++c) pn2 += double(h_P[size_t(j) * D + c]) * double(h_P[size_t(j) * D + c]);
            float s = float(std::pow(std::sqrt(std::max(wn2[j], 1e-12)) / std::sqrt(std::max(pn2, 1e-12)), double(alpha_bal)));
            float is = 1.0f / s;
            for (int c = 0; c < D; ++c) h_P[size_t(j) * D + c] *= s;
            for (int v = 0; v < V32; ++v) h_W[size_t(v) * rd + j] *= is;
        }
        CK(cudaMemcpy(d_Pb, h_P.data(), size_t(rd) * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Wb, h_W.data(), size_t(V32) * rd * 4, cudaMemcpyHostToDevice));
        float *d_Pt = nullptr, *d_Pth = nullptr;
        CK(cudaMalloc(&d_Pt, size_t(D) * rd * 4)); CK(cudaMalloc(&d_Pth, size_t(D) * rd * 4));
        k_transpose_f32<<<(size_t(rd) * D + 255) / 256, 256>>>(d_Pb, d_Pt, rd, D);
        k_fwht_r_rows<<<D, 256, rd * 4>>>(d_Pt, d_Pth, D, rd);
        k_transpose_f32<<<(size_t(D) * rd + 255) / 256, 256>>>(d_Pth, d_Ptil, D, rd);
        k_fwht_r_rows<<<V32, 256, rd * 4>>>(d_Wb, d_Wtil, V32, rd);
        // Verify FP32 invariance for H_r
        float* d_Zv = nullptr; CK(cudaMalloc(&d_Zv, size_t(N_val) * rd * 4));
        gemm_f32(M.cub, d_Hval_c, d_Pb, d_Zv, N_val, rd, D);
        gemm_f32(M.cub, d_Zv, d_Wb, d_lg_val, N_val, V32, rd);
        k_add_bias_rows_f32<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_bvocab, N_val, V32);
        std::vector<float> hl(size_t(N_val) * V32); CK(cudaMemcpy(hl.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
        auto m1 = eval_dense_host(hl, N_val, V32, val_tgts);
        gemm_f32(M.cub, d_Hval_c, d_Ptil, d_Zv, N_val, rd, D);
        gemm_f32(M.cub, d_Zv, d_Wtil, d_lg_val, N_val, V32, rd);
        k_add_bias_rows_f32<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_bvocab, N_val, V32);
        CK(cudaMemcpy(hl.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
        auto m2 = eval_dense_host(hl, N_val, V32, val_tgts);
        printf("[C1-FP32] roDim=%4d nll=%.4f top1=%.2f%% top5=%.2f%% (H_r delta=%+.5f)\n", rd, m1.nll, m1.top1, m1.top5, m2.nll - m1.nll);
        if (std::fabs(m2.nll - m1.nll) > 1e-3) throw std::runtime_error("H_r invariance failed!");
        cudaFree(d_Zv); cudaFree(d_Pt); cudaFree(d_Pth); cudaFree(d_Pb); cudaFree(d_Wb);
    };

    // --- C1: Dense Ceilings + Oracle Top-M at roDim in {2048, 1024, 512} ---
    printf("\n--- C1: DENSE QUANTIZATION CEILINGS & ORACLE TOP-M ---\n");
    std::vector<float> h_lg_cur;
    struct SavedRep {
        std::string name; int rd, wp, act_mode, row_B; double dense_nll;
        std::vector<float> P, W, lg_q; std::vector<int> q_arg;
    };
    std::vector<SavedRep> reps;

    // 1) roDim=2048 DIRECT_READOUT
    if (!c3_b128_only) {
        struct Reg { const char* name; int act; int wp; bool drop; };
        std::vector<Reg> rs = {
            {"UORL-INT4-1P-FIXED", 0, 1, true},
            {"UORL-INT4-1P-GAIN",  0, 1, false},
            {"UORL-INT5-1P-GAIN",  1, 1, false},
            {"Z256-INT8-1P-GAIN",  2, 1, false},
            {"UORL-INT4-2P-GAIN",  0, 2, false},
            {"UORL-INT5-2P-GAIN",  1, 2, false},
        };
        for (const auto& rg : rs) {
            eval_quant_readout(M.cub, 2048, N_cal, N_val, d_Hcal_c, d_Hval_c, nullptr, d_W32, d_bvocab, true, rg.act, rg.wp, rg.drop, d_lg_val, h_lg_cur);
            std::vector<int> qarg; auto mq = eval_dense_host(h_lg_cur, N_val, V32, val_tgts, &qarg);
            int row_B = rg.wp * 2 * (2048 / 64) * 8 + 2;
            printf("[C1] roDim=2048 %-24s row_B=%4d | nll=%.4f top1=%.2f%% top5=%.2f%% delta_fp32=%+.4f\n",
                   rg.name, row_B, mq.nll, mq.top1, mq.top5, mq.nll - m_ref.nll);
            if (std::strcmp(rg.name, "UORL-INT5-1P-GAIN") == 0) {
                eval_oracle_topM(h_lg_cur, h_lg_teacher, N_val, val_tgts, "2048-INT5-1P");
                SavedRep sr{"Rep-2048-1P", 2048, 1, 1, row_B, mq.nll, {}, {}, h_lg_cur, qarg};
                sr.W.resize(size_t(V32) * 2048); CK(cudaMemcpy(sr.W.data(), d_W32, sr.W.size() * 4, cudaMemcpyDeviceToHost));
                reps.push_back(std::move(sr));
            }
        }
        fflush(stdout);
    }

    // 2) roDim=1024 and 3) roDim=512
    for (int rd : {1024, 512}) {
        if (c3_b128_only && rd != 512) continue;
        float *d_Ptil = nullptr, *d_Wtil = nullptr, *d_Wref = nullptr, *d_Zc = nullptr, *d_Zv = nullptr;
        CK(cudaMalloc(&d_Ptil, size_t(rd) * D * 4));
        CK(cudaMalloc(&d_Wtil, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Wref, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Zc, size_t(N_cal) * rd * 4));
        CK(cudaMalloc(&d_Zv, size_t(N_val) * rd * 4));
        build_wsvd_hr(rd, 0.50f, d_Ptil, d_Wtil);

        struct Reg { const char* name; int act; int wp; };
        std::vector<Reg> rs = {
            {"UORL-INT4-1P-GAIN-REFIT", 0, 1},
            {"UORL-INT5-1P-GAIN-REFIT", 1, 1},
            {"UORL-INT4-2P-GAIN-REFIT", 0, 2},
            {"UORL-INT5-2P-GAIN-REFIT", 1, 2},
        };
        for (const auto& rg : rs) {
            eval_quant_readout(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_Ptil, d_Wtil, d_bvocab, false, rg.act, rg.wp, false, d_lg_val, h_lg_cur, d_Zc, d_Zv);
            float *d_Zcq = nullptr, *d_Zcs = nullptr;
            CK(cudaMalloc(&d_Zcq, size_t(N_cal) * rd * 4)); CK(cudaMalloc(&d_Zcs, N_cal * 4));
            k_quant_act_rows<<<N_cal, 256>>>(d_Zc, d_Zcq, d_Zcs, N_cal, rd, rg.act);
            k_row_scale_inplace_f32<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zcq, d_Zcs, N_cal, rd);
            ridge_refit_W(cs, M.cub, rd, N_cal, d_Hcal_c, d_W32, d_Zcq, d_Wref);
            cudaFree(d_Zcq); cudaFree(d_Zcs);

            eval_quant_readout(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_Ptil, d_Wref, d_bvocab, false, rg.act, rg.wp, false, d_lg_val, h_lg_cur);
            std::vector<int> qarg; auto mq = eval_dense_host(h_lg_cur, N_val, V32, val_tgts, &qarg);
            int row_B = rg.wp * 2 * (rd / 64) * 8 + 2;
            printf("[C1] roDim=%4d %-24s row_B=%4d | nll=%.4f top1=%.2f%% top5=%.2f%%\n",
                   rd, rg.name, row_B, mq.nll, mq.top1, mq.top5);
            if (rd == 1024 && std::strcmp(rg.name, "UORL-INT5-1P-GAIN-REFIT") == 0) {
                eval_oracle_topM(h_lg_cur, h_lg_teacher, N_val, val_tgts, "1024-INT5-1P");
                SavedRep sr{"Rep-1024-1P", 1024, 1, 1, row_B, mq.nll, {}, {}, h_lg_cur, qarg};
                sr.P.resize(size_t(rd) * D); sr.W.resize(size_t(V32) * rd);
                CK(cudaMemcpy(sr.P.data(), d_Ptil, sr.P.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sr.W.data(), d_Wref, sr.W.size() * 4, cudaMemcpyDeviceToHost));
                reps.push_back(std::move(sr));
            }
            if (rd == 512 && std::strcmp(rg.name, "UORL-INT5-2P-GAIN-REFIT") == 0) {
                eval_oracle_topM(h_lg_cur, h_lg_teacher, N_val, val_tgts, "512-INT5-2P");
                SavedRep sr{"Rep-512-2P", 512, 2, 1, row_B, mq.nll, {}, {}, h_lg_cur, qarg};
                sr.P.resize(size_t(rd) * D); sr.W.resize(size_t(V32) * rd);
                CK(cudaMemcpy(sr.P.data(), d_Ptil, sr.P.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(sr.W.data(), d_Wref, sr.W.size() * 4, cudaMemcpyDeviceToHost));
                reps.push_back(std::move(sr));
            }
        }
        fflush(stdout);
        cudaFree(d_Ptil); cudaFree(d_Wtil); cudaFree(d_Wref); cudaFree(d_Zc); cudaFree(d_Zv);
    }

    // --- C2: Pure-Integer PQ Subspace-LUT Stage-1 + Exact Bit-Plane Stage-2 ---
    if (c3_b128_only) {
        printf("\n--- C3-B128-ONLY: REP-512-2P B IN {128, 64} K=16 PARITY (FP32/INT8/TERN-1P/TERN-2P) ---\n");
        const auto& sr = reps[0];
        int rd = sr.rd;
        float *d_P = nullptr, *d_W = nullptr, *d_Weff = nullptr, *d_Zc = nullptr, *d_Zv = nullptr, *d_Zce = nullptr, *d_Zve = nullptr, *d_sc = nullptr;
        CK(cudaMalloc(&d_P, size_t(rd) * D * 4)); CK(cudaMemcpy(d_P, sr.P.data(), size_t(rd) * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_W, size_t(V32) * rd * 4)); CK(cudaMemcpy(d_W, sr.W.data(), size_t(V32) * rd * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_Weff, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Zc, size_t(N_cal) * rd * 4)); CK(cudaMalloc(&d_Zv, size_t(N_val) * rd * 4));
        CK(cudaMalloc(&d_Zce, size_t(N_cal) * rd * 4)); CK(cudaMalloc(&d_Zve, size_t(N_val) * rd * 4));
        CK(cudaMalloc(&d_sc, std::max(N_cal, N_val) * 4));

        // Build PQ codebooks on Rep-512-2P INT5 W_eff once per B in {128, 64}
        eval_quant_readout(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_P, d_W, d_bvocab, false, 1, sr.wp, false, d_lg_val, h_lg_cur, d_Zc, d_Zv, d_Weff);
        PqModel pq_list[2];
        const int Bs[2] = {128, 64};
        for (int bi = 0; bi < 2; ++bi) pq_list[bi] = build_pq_gpu(M.cub, d_Weff, rd, Bs[bi], 16, 15);

        const char* cnames[4] = {"FP32", "INT8", "TERN-1P", "TERN-2P"};
        const int Ms[3] = {64, 128, 256};
        for (int bi = 0; bi < 2; ++bi) {
            int B = Bs[bi];
            double code_kib = double(V32) * B * 4 / 8.0 / 1024.0;
            double cent_i8_kib = double(B) * 16 * (rd / B) / 1024.0;
            printf("\n[C3-B] B=%3d K=16 sub=%d code=%.1fKiB cent_int8=%.1fKiB\n", B, rd / B, code_kib, cent_i8_kib);
            for (int am : {1, 0}) { // 1=INT5, 0=INT4
                eval_quant_readout(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_P, d_W, d_bvocab, false, am, sr.wp, false, d_lg_val, h_lg_cur, d_Zc, d_Zv, d_Weff);
                std::vector<int> qarg; auto md = eval_dense_host(h_lg_cur, N_val, V32, val_tgts, &qarg);
                k_quant_act_rows<<<N_cal, 256>>>(d_Zc, d_Zce, d_sc, N_cal, rd, am);
                k_row_scale_inplace_f32<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zce, d_sc, N_cal, rd);
                k_quant_act_rows<<<N_val, 256>>>(d_Zv, d_Zve, d_sc, N_val, rd, am);
                k_row_scale_inplace_f32<<<(size_t(N_val) * rd + 255) / 256, 256>>>(d_Zve, d_sc, N_val, rd);
                for (int cm = 0; cm < 4; ++cm) {
                    auto st = eval_pq_stage12(M.cub, pq_list[bi], d_Zce, N_cal, cal_tgts, d_Zve, N_val, val_tgts, d_bvocab, h_lg_cur, h_lg_teacher, qarg, cm);
                    printf("[C3-S1] B=%3d act=%s cent=%-7s | dense=%.4f s1=%.4f top1=%.2f%% top5=%.2f%%\n",
                           B, am == 0 ? "INT4" : "INT5", cnames[cm], md.nll, st.val_nll_s1, st.top1_s1, st.top5_s1);
                    for (int mi = 0; mi < 3; ++mi) {
                        printf("[C3-S2] B=%3d act=%s cent=%-7s M=%3d s2=%4.1fKiB | cal=%5.2f%% val=%5.2f%% top1_rec=%5.2f%% pmass=%5.2f%% agree=%5.2f%% | hit=%.4f f30=%.4f hyb=%.4f\n",
                               B, am == 0 ? "INT4" : "INT5", cnames[cm], Ms[mi], double(Ms[mi]) * sr.row_B / 1024.0,
                               st.cal_rec[mi], st.val_rec[mi], st.top1_rec[mi], st.pmass[mi], st.agree[mi],
                               st.hit_nll[mi], st.f30[mi], st.hybrid[mi]);
                    }
                    fflush(stdout);
                }
            }
        }
        // Save Rep-512-2P B=128 K=16 artifact
        std::string sp = out_dir + "/tg0a3_best_pq_b128_k16.bin";
        std::ofstream ofs(sp, std::ios::binary);
        int32_t hdr[6] = {0x54473033, 2, sr.rd, sr.wp, 128, 16};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        std::vector<float> h_hb(D), h_bv(V32);
        CK(cudaMemcpy(h_hb.data(), d_hbar, D * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_bv.data(), d_bvocab, V32 * 4, cudaMemcpyDeviceToHost));
        ofs.write(reinterpret_cast<const char*>(h_hb.data()), std::streamsize(h_hb.size() * 4));
        ofs.write(reinterpret_cast<const char*>(h_bv.data()), std::streamsize(h_bv.size() * 4));
        ofs.write(reinterpret_cast<const char*>(sr.P.data()), std::streamsize(sr.P.size() * 4));
        ofs.write(reinterpret_cast<const char*>(sr.W.data()), std::streamsize(sr.W.size() * 4));
        ofs.write(reinterpret_cast<const char*>(pq_list[0].codes.data()), std::streamsize(pq_list[0].codes.size()));
        ofs.write(reinterpret_cast<const char*>(pq_list[0].centroids.data()), std::streamsize(pq_list[0].centroids.size() * 4));
        printf("[C3-SAVE] wrote %s\n", sp.c_str());

        cudaFree(d_P); cudaFree(d_W); cudaFree(d_Weff); cudaFree(d_Zc); cudaFree(d_Zv); cudaFree(d_Zce); cudaFree(d_Zve); cudaFree(d_sc);
        cudaFree(d_C12); cudaFree(d_Cm12); cudaFree(d_hbar); cudaFree(d_bvocab);
        cudaFree(d_Hcal_c); cudaFree(d_Hval_c); cudaFree(d_lg_val);
        cudaFree(d_Hcal); cudaFree(d_Hval); cudaFree(d_W32);
        cusolverDnDestroy(cs);
        printf("=== TG0A3_B128_DONE ===\n");
        return 0;
    }

    printf("\n--- C2: PURE-INTEGER PQ SUBSPACE-LUT STAGE-1 + EXACT BIT-PLANE STAGE-2 ---\n");
    struct WinCfg { std::string rep_name; int rd, wp, row_B, B, K, M; double hybrid, top1_rec, pmass; PqModel pq; std::vector<float> P, W; };
    WinCfg best_win; best_win.hybrid = 1e9;
    std::vector<std::pair<int, int>> configs = {
        {16, 16}, {32, 16}, {64, 16}, {128, 16},
        {8, 256}, {16, 256}, {32, 256},
    };
    const int Ms[3] = {64, 128, 256};

    for (const auto& sr : reps) {
        int rd = sr.rd; bool direct = (rd == 2048);
        printf("\n[C2-REP] %s (roDim=%d wp=%d row_B=%d dense_nll=%.4f)\n", sr.name.c_str(), rd, sr.wp, sr.row_B, sr.dense_nll);
        float *d_P = nullptr, *d_W = nullptr, *d_Weff = nullptr, *d_Zc = nullptr, *d_Zv = nullptr, *d_Zce = nullptr, *d_Zve = nullptr, *d_sc = nullptr;
        if (!direct) { CK(cudaMalloc(&d_P, size_t(rd) * D * 4)); CK(cudaMemcpy(d_P, sr.P.data(), size_t(rd) * D * 4, cudaMemcpyHostToDevice)); }
        CK(cudaMalloc(&d_W, size_t(V32) * rd * 4)); CK(cudaMemcpy(d_W, sr.W.data(), size_t(V32) * rd * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_Weff, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Zc, size_t(N_cal) * rd * 4)); CK(cudaMalloc(&d_Zv, size_t(N_val) * rd * 4));
        CK(cudaMalloc(&d_Zce, size_t(N_cal) * rd * 4)); CK(cudaMalloc(&d_Zve, size_t(N_val) * rd * 4));
        CK(cudaMalloc(&d_sc, std::max(N_cal, N_val) * 4));

        eval_quant_readout(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_P, d_W, d_bvocab, direct, sr.act_mode, sr.wp, false, d_lg_val, h_lg_cur, d_Zc, d_Zv, d_Weff);
        k_quant_act_rows<<<N_cal, 256>>>(d_Zc, d_Zce, d_sc, N_cal, rd, sr.act_mode);
        k_row_scale_inplace_f32<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zce, d_sc, N_cal, rd);
        k_quant_act_rows<<<N_val, 256>>>(d_Zv, d_Zve, d_sc, N_val, rd, sr.act_mode);
        k_row_scale_inplace_f32<<<(size_t(N_val) * rd + 255) / 256, 256>>>(d_Zve, d_sc, N_val, rd);

        for (auto [B, K] : configs) {
            if (rd % B != 0 || rd / B < 4) continue;
            int bits = (K == 16) ? 4 : 8;
            double code_kib = double(V32) * B * bits / 8.0 / 1024.0;
            auto pq = build_pq_gpu(M.cub, d_Weff, rd, B, K, 15);
            auto st = eval_pq_stage12(M.cub, pq, d_Zce, N_cal, cal_tgts, d_Zve, N_val, val_tgts, d_bvocab, sr.lg_q, h_lg_teacher, sr.q_arg, 0);
            printf("[C2-S1] %-11s B=%3d K=%3d sub=%2d code=%6.1fKiB | M=0: s1_nll=%.4f top1=%.2f%% top5=%.2f%%\n",
                   sr.name.c_str(), B, K, rd / B, code_kib, st.val_nll_s1, st.top1_s1, st.top5_s1);
            for (int mi = 0; mi < 3; ++mi) {
                int M_k = Ms[mi];
                double s2_kib = double(M_k) * sr.row_B / 1024.0;
                printf("[C2-S2] %-11s B=%3d K=%3d M=%3d s2=%5.1fKiB | cal=%5.2f%% val=%5.2f%% top1_rec=%5.2f%% pmass=%5.2f%% agree=%5.2f%% | hit=%.4f f30=%.4f hyb=%.4f\n",
                       sr.name.c_str(), B, K, M_k, s2_kib,
                       st.cal_rec[mi], st.val_rec[mi], st.top1_rec[mi], st.pmass[mi], st.agree[mi],
                       st.hit_nll[mi], st.f30[mi], st.hybrid[mi]);
                if (s2_kib <= 65.0 && code_kib <= 1024.0 && st.hybrid[mi] < best_win.hybrid) {
                    best_win = {sr.name, rd, sr.wp, sr.row_B, B, K, M_k, st.hybrid[mi], st.top1_rec[mi], st.pmass[mi], pq, sr.P, sr.W};
                }
            }
            fflush(stdout);
        }
        if (d_P) cudaFree(d_P);
        cudaFree(d_W); cudaFree(d_Weff); cudaFree(d_Zc); cudaFree(d_Zv); cudaFree(d_Zce); cudaFree(d_Zve); cudaFree(d_sc);
    }

    // --- C3: Winning Config Parity Check with UORL-INT4 + Ternary PQ Centroids ---
    if (best_win.hybrid < 1e8) {
        printf("\n--- C3: WINNING CONFIG PARITY (UORL-INT4 + TERNARY PQ CENTROIDS) ---\n");
        printf("[C3-WIN] %s rd=%d wp=%d B=%d K=%d M=%d (code=%.1fKiB s2=%.1fKiB) | hyb=%.4f top1_rec=%.2f%% pmass=%.2f%%\n",
               best_win.rep_name.c_str(), best_win.rd, best_win.wp, best_win.B, best_win.K, best_win.M,
               double(V32) * best_win.B * (best_win.K == 16 ? 4 : 8) / 8.0 / 1024.0,
               double(best_win.M) * best_win.row_B / 1024.0,
               best_win.hybrid, best_win.top1_rec, best_win.pmass);
        int rd = best_win.rd; bool direct = (rd == 2048);
        float *d_P = nullptr, *d_W = nullptr, *d_Weff = nullptr, *d_Zc = nullptr, *d_Zv = nullptr, *d_Zce = nullptr, *d_Zve = nullptr, *d_sc = nullptr;
        if (!direct) { CK(cudaMalloc(&d_P, size_t(rd) * D * 4)); CK(cudaMemcpy(d_P, best_win.P.data(), size_t(rd) * D * 4, cudaMemcpyHostToDevice)); }
        CK(cudaMalloc(&d_W, size_t(V32) * rd * 4)); CK(cudaMemcpy(d_W, best_win.W.data(), size_t(V32) * rd * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_Weff, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Zc, size_t(N_cal) * rd * 4)); CK(cudaMalloc(&d_Zv, size_t(N_val) * rd * 4));
        CK(cudaMalloc(&d_Zce, size_t(N_cal) * rd * 4)); CK(cudaMalloc(&d_Zve, size_t(N_val) * rd * 4));
        CK(cudaMalloc(&d_sc, std::max(N_cal, N_val) * 4));

        for (int am : {1, 0}) { // 1=UORL-INT5, 0=UORL-INT4
            eval_quant_readout(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_P, d_W, d_bvocab, direct, am, best_win.wp, false, d_lg_val, h_lg_cur, d_Zc, d_Zv, d_Weff);
            std::vector<int> qarg; auto md = eval_dense_host(h_lg_cur, N_val, V32, val_tgts, &qarg);
            k_quant_act_rows<<<N_cal, 256>>>(d_Zc, d_Zce, d_sc, N_cal, rd, am);
            k_row_scale_inplace_f32<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zce, d_sc, N_cal, rd);
            k_quant_act_rows<<<N_val, 256>>>(d_Zv, d_Zve, d_sc, N_val, rd, am);
            k_row_scale_inplace_f32<<<(size_t(N_val) * rd + 255) / 256, 256>>>(d_Zve, d_sc, N_val, rd);
            for (int cm : {0, 2}) {
                auto st = eval_pq_stage12(M.cub, best_win.pq, d_Zce, N_cal, cal_tgts, d_Zve, N_val, val_tgts, d_bvocab, h_lg_cur, h_lg_teacher, qarg, cm);
                int mi = (best_win.M == 64) ? 0 : ((best_win.M == 128) ? 1 : 2);
                printf("[C3] act=%s cent=%s | dense=%.4f s1=%.4f | M=%d cal=%5.2f%% val=%5.2f%% top1_rec=%5.2f%% pmass=%5.2f%% agree=%5.2f%% f30=%.4f hyb=%.4f\n",
                       am == 0 ? "INT4" : "INT5", cm == 2 ? "TERN" : "FP32",
                       md.nll, st.val_nll_s1, best_win.M, st.cal_rec[mi], st.val_rec[mi], st.top1_rec[mi], st.pmass[mi], st.agree[mi], st.f30[mi], st.hybrid[mi]);
            }
        }
        if (d_P) cudaFree(d_P);
        cudaFree(d_W); cudaFree(d_Weff); cudaFree(d_Zc); cudaFree(d_Zv); cudaFree(d_Zce); cudaFree(d_Zve); cudaFree(d_sc);

        std::string sp = out_dir + "/tg0a3_best_pq_readout.bin";
        std::ofstream ofs(sp, std::ios::binary);
        int32_t hdr[6] = {0x54473033, 1, best_win.rd, best_win.wp, best_win.B, best_win.K};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        std::vector<float> h_hb(D), h_bv(V32);
        CK(cudaMemcpy(h_hb.data(), d_hbar, D * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_bv.data(), d_bvocab, V32 * 4, cudaMemcpyDeviceToHost));
        ofs.write(reinterpret_cast<const char*>(h_hb.data()), std::streamsize(h_hb.size() * 4));
        ofs.write(reinterpret_cast<const char*>(h_bv.data()), std::streamsize(h_bv.size() * 4));
        if (!best_win.P.empty()) ofs.write(reinterpret_cast<const char*>(best_win.P.data()), std::streamsize(best_win.P.size() * 4));
        ofs.write(reinterpret_cast<const char*>(best_win.W.data()), std::streamsize(best_win.W.size() * 4));
        ofs.write(reinterpret_cast<const char*>(best_win.pq.codes.data()), std::streamsize(best_win.pq.codes.size()));
        ofs.write(reinterpret_cast<const char*>(best_win.pq.centroids.data()), std::streamsize(best_win.pq.centroids.size() * 4));
        printf("[C3-SAVE] wrote %s\n", sp.c_str());
    }

    cudaFree(d_C12); cudaFree(d_Cm12); cudaFree(d_hbar); cudaFree(d_bvocab);
    cudaFree(d_Hcal_c); cudaFree(d_Hval_c); cudaFree(d_lg_val);
    cudaFree(d_Hcal); cudaFree(d_Hval); cudaFree(d_W32);
    cusolverDnDestroy(cs);
    printf("=== TG0A3_DONE ===\n");
    return 0;
}
