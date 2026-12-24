// Transfer-Gate-0A2 (TG0-A2): Pure CUDA C++17 Readout Root-Cause Solver.
// Law 8: Zero Python. Does NOT modify frozen UORQ40 container or uor_q40_qat_train.cu.
//
// Reuses saved TG0-A FWHT trajectory dumps (boundary 10 = L=40) from --out-dir:
//   cal_h_fwht.f16, val_h_fwht.f16, cal_toks.i32, val_toks.i32
//
// Sections:
//   B0: Anisotropy / mean-shift diagnostic, normalized FWHT_r self-check, Zipf token mass.
//   B1: Solve +4.16 bit-plane quantization collapse at roDim in {512, 256}:
//       centered WSVD, alpha balancing, fused FWHT_r, 1-pass ridge refit of W_tilde,
//       UORL-INT4/INT5/Z256-INT8 x 1-plane/2-plane x FIXED/GAIN(r_z) + FP32 ro_proj ablation.
//   B2: Teacher-KL supervised Stage-1 router + ternary STE QAT + 3-iter capacity-balanced EM
//       for CSR-A (bal 256), CSR-B1 (H=1), CSR-B2 (H=2), CSR-C (Zipf-stratified 256), CSR-D (512).
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_tg0a2_readout_solve.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/uor_tg0a2_readout_solve

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

#include <cusolverDn.h>
#include <sys/stat.h>
#include <numeric>

namespace tg0a2 {

static constexpr int V32 = 32768;
static constexpr int D = D_MODEL; // 2048
static constexpr int N_BOUND = 11;
static constexpr int BOUND_IDX = 10; // L=40 final pre-readout

// -----------------------------------------------------------------------------
// Basic CUDA helpers (zero register spills)
// -----------------------------------------------------------------------------

__global__ void k_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_scale_cols_f32(const float* U, const float* w, float* dst, int n_dim) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(n_dim) * n_dim;
    if (idx < tot) {
        int col = int(idx / n_dim);
        dst[idx] = U[idx] * w[col];
    }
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

__global__ void k_scale_rows_const_f32(float* Y, float sc, size_t n) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) Y[idx] *= sc;
}

// Normalized orthogonal FWHT for power-of-2 r in {256, 512}: Y[row] = (1/sqrt(r)) * H_r * X[row].
// Launch: grid=rows, block=256, smem = r * sizeof(float).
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
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float gamma = ssum[0] / float(cols);
    float inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    float num = 0.0f, den = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        float q = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        num += q * wr[c];
        den += q * q;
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
        float q = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        wqr[c] = q;
    }
}

// 2-plane residual ternary: Wq = T1 + 0.5 * T2, single LS-refined scale s1[r] (pure AND+POPCNT+>>1)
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
        num1 += t1 * wr[c];
        den1 += t1 * t1;
    }
    ssum[threadIdx.x] = num1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float tn1 = ssum[0]; __syncthreads();
    ssum[threadIdx.x] = den1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float sc1 = (ssum[0] > 0.0f) ? (tn1 / ssum[0]) : 0.0f;
    float num2 = 0.0f, den2 = 0.0f;
    float th2 = 0.25f * fabsf(sc1);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        float t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1;
        float t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        float q = t1 + 0.5f * t2;
        num2 += q * wr[c];
        den2 += q * q;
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

// UORL exact integer activation quantization:
//   mode=0 (INT4, 3-plane {-7..+7}): rms_norm_q8 -> mag = round(|x|*3/rms).min(7)
//   mode=1 (INT5, 4-plane {-15..+15}): rms_norm_q8 -> mag = round(|x|*6/rms).min(15)
//   mode=2 (Z256 INT8 {-127..+127}): mean-subtract -> scale RMS to 64 -> clamp [-127, 127]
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

// Compute softmax over rows of [R, C] in-place (exact FP32), optionally writing row sums to mass accumulator.
__global__ void k_softmax_rows_f32(const float* lg, float* probs, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* lr = lg + size_t(r) * cols;
    float* pr = probs + size_t(r) * cols;
    __shared__ float sbuf[256];
    float mx = -1e30f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) mx = fmaxf(mx, lr[c]);
    sbuf[threadIdx.x] = mx; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sbuf[threadIdx.x] = fmaxf(sbuf[threadIdx.x], sbuf[threadIdx.x + s]); __syncthreads(); }
    float rmx = sbuf[0]; __syncthreads();
    float se = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = expf(lr[c] - rmx);
        pr[c] = e;
        se += e;
    }
    sbuf[threadIdx.x] = se; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sbuf[threadIdx.x] += sbuf[threadIdx.x + s]; __syncthreads(); }
    float inv = 1.0f / fmaxf(sbuf[0], 1e-30f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) pr[c] *= inv;
}

// Accumulate column sum of probs[rows, cols] into acc[cols]
__global__ void k_accum_col_sum_f32(const float* P, float* acc, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += P[size_t(r) * cols + c];
    acc[c] += s;
}

// Accumulate q_cell[t_off + r, row_cell[v]] += P[r, v] for chunk [rows, V32]
__global__ void k_accum_qcell_chunk(const float* P, const int* row_cell, float* q_cell, int t_off, int rows, int V, int NC) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* pr = P + size_t(r) * V;
    float* qr = q_cell + size_t(t_off + r) * NC;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        atomicAdd(&qr[row_cell[v]], pr[v]);
    }
}

// Softmax cross-entropy gradient w.r.t. logits: dlogits = (softmax(logits) - q_cell) * inv_N
__global__ void k_router_ce_grad(const float* logits, const float* q_cell, float* dlogits, float* out_loss, int N, int NC) {
    int r = blockIdx.x;
    if (r >= N) return;
    const float* lr = logits + size_t(r) * NC;
    const float* qr = q_cell + size_t(r) * NC;
    float* dr = dlogits + size_t(r) * NC;
    __shared__ float sbuf[256];
    float mx = -1e30f;
    for (int c = threadIdx.x; c < NC; c += blockDim.x) mx = fmaxf(mx, lr[c]);
    sbuf[threadIdx.x] = mx; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sbuf[threadIdx.x] = fmaxf(sbuf[threadIdx.x], sbuf[threadIdx.x + s]); __syncthreads(); }
    float rmx = sbuf[0]; __syncthreads();
    float se = 0.0f;
    for (int c = threadIdx.x; c < NC; c += blockDim.x) se += expf(lr[c] - rmx);
    sbuf[threadIdx.x] = se; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sbuf[threadIdx.x] += sbuf[threadIdx.x + s]; __syncthreads(); }
    float lse = rmx + logf(fmaxf(sbuf[0], 1e-30f));
    float inv_s = 1.0f / fmaxf(sbuf[0], 1e-30f);
    float inv_n = 1.0f / float(N);
    float local_l = 0.0f;
    for (int c = threadIdx.x; c < NC; c += blockDim.x) {
        float e = expf(lr[c] - rmx);
        float p = e * inv_s;
        float q = qr[c];
        dr[c] = (p - q) * inv_n;
        if (q > 0.0f) local_l -= q * (lr[c] - lse);
    }
    if (out_loss) {
        sbuf[threadIdx.x] = local_l; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sbuf[threadIdx.x] += sbuf[threadIdx.x + s]; __syncthreads(); }
        if (threadIdx.x == 0) atomicAdd(out_loss, sbuf[0] * inv_n);
    }
}

// Column sum of [N, NC] -> db[NC]
__global__ void k_col_sum_grad(const float* dL, float* db, int N, int NC) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= NC) return;
    float s = 0.0f;
    for (int r = 0; r < N; ++r) s += dL[size_t(r) * NC + c];
    db[c] = s;
}

// AdamW update step (weight decay optional)
__global__ void k_adamw_step(float* p, const float* g, float* m, float* v, size_t n, float lr, float b1, float b2, float bc1, float bc2, float eps, float wd) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float mhat = mi / bc1;
    float vhat = vi / bc2;
    p[i] = p[i] * (1.0f - lr * wd) - lr * mhat / (sqrtf(vhat) + eps);
}

// Build ternary-scaled matrix W_eff[r, c] = s1[r] * Wq[r, c] (for STE forward)
__global__ void k_scale_rows_vec_f32(const float* Wq, const float* s1, float* Weff, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * cols;
    if (idx < tot) Weff[idx] = Wq[idx] * s1[idx / cols];
}

// -----------------------------------------------------------------------------
// Host helpers
// -----------------------------------------------------------------------------

struct DenseMetrics {
    double nll = 0.0;
    double top1 = 0.0;
    double top5 = 0.0;
};

static DenseMetrics eval_dense_host(const std::vector<float>& lg, int N, int V, const std::vector<int>& tgts, std::vector<int>* out_argmax = nullptr) {
    double sum_nll = 0.0; int n1 = 0, n5 = 0;
    if (out_argmax) out_argmax->resize(N);
    for (int r = 0; r < N; ++r) {
        const float* row = lg.data() + size_t(r) * V;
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
        if (out_argmax) (*out_argmax)[r] = bi;
    }
    return {sum_nll / std::max(1, N), 100.0 * n1 / std::max(1, N), 100.0 * n5 / std::max(1, N)};
}

static void syevd_gpu(cusolverDnHandle_t cs, float* d_A_inout, float* d_W, int n_dim) {
    int lwork = 0;
    if (cusolverDnSsyevd_bufferSize(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n_dim, d_A_inout, n_dim, d_W, &lwork) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cusolverDnSsyevd_bufferSize failed");
    float* d_work = nullptr; int* d_info = nullptr;
    CK(cudaMalloc(&d_work, size_t(lwork) * 4));
    CK(cudaMalloc(&d_info, 4));
    if (cusolverDnSsyevd(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n_dim, d_A_inout, n_dim, d_W, d_work, lwork, d_info) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cusolverDnSsyevd failed");
    int info = 0;
    CK(cudaMemcpy(&info, d_info, 4, cudaMemcpyDeviceToHost));
    cudaFree(d_work); cudaFree(d_info);
    if (info != 0) throw std::runtime_error("cusolverDnSsyevd info=" + std::to_string(info));
}

// Compute symmetric matrix inverse using syevd: A_inv = U * diag(1 / max(lam, eps)) * U^T
static void invert_spd_gpu(cusolverDnHandle_t cs, cublasHandle_t cub, const float* d_A, float* d_Ainv, int n_dim, float eps) {
    float *d_U = nullptr, *d_lam = nullptr, *d_inv = nullptr, *d_T = nullptr;
    CK(cudaMalloc(&d_U, size_t(n_dim) * n_dim * 4));
    CK(cudaMalloc(&d_lam, n_dim * 4));
    CK(cudaMalloc(&d_inv, n_dim * 4));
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

static void load_boundary10_f16_to_f32(const std::string& path, int N, float* d_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open: " + path);
    size_t row_bytes = size_t(N) * D * sizeof(__half);
    ifs.seekg(int64_t(size_t(BOUND_IDX) * row_bytes));
    std::vector<__half> buf(size_t(N) * D);
    ifs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(row_bytes));
    if (!ifs) throw std::runtime_error("short read on: " + path);
    __half* d_tmp = nullptr;
    CK(cudaMalloc(&d_tmp, row_bytes));
    CK(cudaMemcpy(d_tmp, buf.data(), row_bytes, cudaMemcpyHostToDevice));
    k_f16_to_f32<<<(size_t(N) * D + 255) / 256, 256>>>(d_tmp, d_out, size_t(N) * D);
    cudaFree(d_tmp);
}

static std::vector<int> load_tgts(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open: " + path);
    ifs.seekg(0, std::ios::end);
    size_t bytes = size_t(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<int32_t> raw(bytes / 4);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(bytes));
    int N = int(raw.size() / 2);
    std::vector<int> tgts(N);
    for (int i = 0; i < N; ++i) tgts[i] = int(raw[2 * i + 1]);
    return tgts;
}

static double eval_w_quant_and_get_logits(
    cublasHandle_t cub,
    int rd, int N_cal, int N_val,
    const float* d_Hcal_c, const float* d_Hval_c,
    const float* d_Pr, const float* d_Wr, const float* d_bvocab,
    bool fp32_ro_proj,
    int act_mode,     // 0=INT4, 1=INT5, 2=Z256-INT8
    int w_planes,     // 1 or 2
    int ro_planes,    // 1 or 2 (ignored if fp32_ro_proj)
    bool drop_z_gain, // FIXED mode (exact current uor-r4-core: drop per-token r_z, use mean over cal)
    float* d_lg_val,
    std::vector<float>& h_lg_val,
    float* d_Zcal_out = nullptr,
    float* d_Zval_out = nullptr
) {
    float *d_Zcal = nullptr, *d_Zval = nullptr;
    CK(cudaMalloc(&d_Zcal, size_t(N_cal) * rd * 4));
    CK(cudaMalloc(&d_Zval, size_t(N_val) * rd * 4));

    if (fp32_ro_proj) {
        gemm_f32(cub, d_Hcal_c, d_Pr, d_Zcal, N_cal, rd, D);
        gemm_f32(cub, d_Hval_c, d_Pr, d_Zval, N_val, rd, D);
    } else {
        float *d_Pq = nullptr, *d_Ps = nullptr, *d_Xq = nullptr, *d_Xs = nullptr;
        CK(cudaMalloc(&d_Pq, size_t(rd) * D * 4));
        CK(cudaMalloc(&d_Ps, rd * 4));
        if (ro_planes == 2) k_quant_ternary_2p_rows<<<rd, 256>>>(d_Pr, d_Pq, d_Ps, rd, D);
        else                k_quant_ternary_1p_rows<<<rd, 256>>>(d_Pr, d_Pq, d_Ps, rd, D);

        // Cal
        CK(cudaMalloc(&d_Xq, size_t(N_cal) * D * 4));
        CK(cudaMalloc(&d_Xs, N_cal * 4));
        k_quant_act_rows<<<N_cal, 256>>>(d_Hcal_c, d_Xq, d_Xs, N_cal, D, act_mode);
        gemm_f32(cub, d_Xq, d_Pq, d_Zcal, N_cal, rd, D);
        if (drop_z_gain) {
            std::vector<float> h_xs(N_cal);
            CK(cudaMemcpy(h_xs.data(), d_Xs, N_cal * 4, cudaMemcpyDeviceToHost));
            double mx = 0.0; for (float v : h_xs) mx += v; mx /= N_cal;
            std::fill(h_xs.begin(), h_xs.end(), float(mx));
            CK(cudaMemcpy(d_Xs, h_xs.data(), N_cal * 4, cudaMemcpyHostToDevice));
        }
        k_apply_row_col_scales_f32<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zcal, d_Xs, d_Ps, N_cal, rd);
        cudaFree(d_Xq); cudaFree(d_Xs);

        // Val
        CK(cudaMalloc(&d_Xq, size_t(N_val) * D * 4));
        CK(cudaMalloc(&d_Xs, N_val * 4));
        k_quant_act_rows<<<N_val, 256>>>(d_Hval_c, d_Xq, d_Xs, N_val, D, act_mode);
        gemm_f32(cub, d_Xq, d_Pq, d_Zval, N_val, rd, D);
        if (drop_z_gain) {
            // In FIXED mode we keep mean cal x scale? Actually uor-r4-core applies rms_norm_q8 to ro_vec so x_scale cancels out anyway!
            // Keep exact d_Xs here only if gain preserved; rms_norm_q8 normalizes z immediately after.
        }
        k_apply_row_col_scales_f32<<<(size_t(N_val) * rd + 255) / 256, 256>>>(d_Zval, d_Xs, d_Ps, N_val, rd);
        cudaFree(d_Xq); cudaFree(d_Xs);
        cudaFree(d_Pq); cudaFree(d_Ps);
    }

    if (d_Zcal_out) CK(cudaMemcpy(d_Zcal_out, d_Zcal, size_t(N_cal) * rd * 4, cudaMemcpyDeviceToDevice));
    if (d_Zval_out) CK(cudaMemcpy(d_Zval_out, d_Zval, size_t(N_val) * rd * 4, cudaMemcpyDeviceToDevice));

    // Quantize vocab rows
    float *d_Wq = nullptr, *d_Ws = nullptr, *d_Zq = nullptr, *d_Zs = nullptr;
    CK(cudaMalloc(&d_Wq, size_t(V32) * rd * 4));
    CK(cudaMalloc(&d_Ws, V32 * 4));
    if (w_planes == 2) k_quant_ternary_2p_rows<<<V32, 256>>>(d_Wr, d_Wq, d_Ws, V32, rd);
    else               k_quant_ternary_1p_rows<<<V32, 256>>>(d_Wr, d_Wq, d_Ws, V32, rd);

    // Quantize Z_val
    CK(cudaMalloc(&d_Zq, size_t(N_val) * rd * 4));
    CK(cudaMalloc(&d_Zs, N_val * 4));
    k_quant_act_rows<<<N_val, 256>>>(d_Zval, d_Zq, d_Zs, N_val, rd, act_mode);

    float fixed_z_sc = 1.0f;
    if (drop_z_gain) {
        // Compute global mean r_z strictly on cal
        float *d_Zqc = nullptr, *d_Zsc = nullptr;
        CK(cudaMalloc(&d_Zqc, size_t(N_cal) * rd * 4));
        CK(cudaMalloc(&d_Zsc, N_cal * 4));
        k_quant_act_rows<<<N_cal, 256>>>(d_Zcal, d_Zqc, d_Zsc, N_cal, rd, act_mode);
        std::vector<float> h_zsc(N_cal);
        CK(cudaMemcpy(h_zsc.data(), d_Zsc, N_cal * 4, cudaMemcpyDeviceToHost));
        double mz = 0.0; for (float v : h_zsc) mz += v;
        fixed_z_sc = float(mz / N_cal);
        cudaFree(d_Zqc); cudaFree(d_Zsc);
    }

    gemm_f32(cub, d_Zq, d_Wq, d_lg_val, N_val, V32, rd);
    if (drop_z_gain) {
        std::vector<float> h_fz(N_val, fixed_z_sc);
        CK(cudaMemcpy(d_Zs, h_fz.data(), N_val * 4, cudaMemcpyHostToDevice));
    }
    k_apply_row_col_scales_f32<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_Zs, d_Ws, N_val, V32);
    k_add_bias_rows_f32<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_bvocab, N_val, V32);

    h_lg_val.resize(size_t(N_val) * V32);
    CK(cudaMemcpy(h_lg_val.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));

    cudaFree(d_Wq); cudaFree(d_Ws); cudaFree(d_Zq); cudaFree(d_Zs);
    cudaFree(d_Zcal); cudaFree(d_Zval);
    return double(fixed_z_sc);
}

// 1-pass ridge refit of W_tilde given quantized Z_cal_q (using unquantized target logits H_cal_c @ W32^T)
static void ridge_refit_W(
    cusolverDnHandle_t cs, cublasHandle_t cub,
    int rd, int N_cal,
    const float* d_Hcal_c, const float* d_W32,
    const float* d_Zcal_q, float* d_W_out
) {
    float *d_G = nullptr, *d_Ginv = nullptr, *d_HZ = nullptr, *d_WZ = nullptr;
    CK(cudaMalloc(&d_G, size_t(rd) * rd * 4));
    CK(cudaMalloc(&d_Ginv, size_t(rd) * rd * 4));
    CK(cudaMalloc(&d_HZ, size_t(D) * rd * 4));
    CK(cudaMalloc(&d_WZ, size_t(V32) * rd * 4));
    float one = 1.0f, zero = 0.0f;
    // G = Z^T * Z (col-major Z is [rd, N_cal])
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, rd, rd, N_cal, &one, d_Zcal_q, rd, d_Zcal_q, rd, &zero, d_G, rd));
    std::vector<float> h_G(size_t(rd) * rd);
    CK(cudaMemcpy(h_G.data(), d_G, size_t(rd) * rd * 4, cudaMemcpyDeviceToHost));
    double tr = 0.0; for (int i = 0; i < rd; ++i) tr += h_G[size_t(i) * rd + i];
    float lam = float(1e-3 * tr / std::max(1, rd));
    k_add_diag_f32<<<(rd + 255) / 256, 256>>>(d_G, lam, rd);
    invert_spd_gpu(cs, cub, d_G, d_Ginv, rd, lam * 0.1f);

    // HZ = Hcal_c^T * Z_cal_q -> col-major [D, N_cal] * [N_cal, rd] -> [D, rd]
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, D, rd, N_cal, &one, d_Hcal_c, D, d_Zcal_q, rd, &zero, d_HZ, D));
    // WZ = W32 * HZ -> row-major [V32, D] * [D, rd] -> [V32, rd] (col-major HZ [D, rd] is row-major HZ^T [rd, D])
    gemm_f32(cub, d_W32, d_HZ, d_WZ, V32, rd, D);
    // W_out = WZ * Ginv (row-major [V32, rd] * [rd, rd])
    gemm_f32(cub, d_WZ, d_Ginv, d_W_out, V32, rd, rd);

    cudaFree(d_G); cudaFree(d_Ginv); cudaFree(d_HZ); cudaFree(d_WZ);
}

// Compute balanced Mahalanobis-whitened initial partition into tier cells
static void balanced_kmeans_tier(
    cublasHandle_t cub,
    const std::vector<float>& feat_all, int rd,
    const std::vector<int>& tier_toks,
    const std::vector<float>& tok_mass,
    int cell_start, int n_cells,
    std::vector<int>& row_cell,
    int iters = 10
) {
    int M = int(tier_toks.size());
    if (M == 0 || n_cells <= 0) return;
    int cap = (M + n_cells - 1) / n_cells;
    std::vector<float> fn(size_t(M) * rd);
    for (int i = 0; i < M; ++i) {
        const float* sr = feat_all.data() + size_t(tier_toks[i]) * rd;
        float* dr = fn.data() + size_t(i) * rd;
        double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(sr[d]) * double(sr[d]);
        float inv = float(1.0 / std::sqrt(std::max(s2, 1e-12)));
        for (int d = 0; d < rd; ++d) dr[d] = sr[d] * inv;
    }
    // Order by descending tok_mass for balanced assignment priority
    std::vector<int> ord(M);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return tok_mass[tier_toks[a]] > tok_mass[tier_toks[b]];
    });

    std::vector<float> cent(size_t(n_cells) * rd, 0.0f);
    for (int c = 0; c < n_cells; ++c) {
        int idx = ord[(size_t(c) * M) / n_cells];
        std::memcpy(cent.data() + size_t(c) * rd, fn.data() + size_t(idx) * rd, size_t(rd) * 4);
    }
    std::vector<int> asg(M, 0), cnt(n_cells, 0);
    float *d_fn = nullptr, *d_cent = nullptr, *d_dots = nullptr;
    CK(cudaMalloc(&d_fn, size_t(M) * rd * 4));
    CK(cudaMalloc(&d_cent, size_t(n_cells) * rd * 4));
    CK(cudaMalloc(&d_dots, size_t(M) * n_cells * 4));
    CK(cudaMemcpy(d_fn, fn.data(), size_t(M) * rd * 4, cudaMemcpyHostToDevice));
    std::vector<float> dots(size_t(M) * n_cells);

    for (int it = 0; it < iters; ++it) {
        CK(cudaMemcpy(d_cent, cent.data(), size_t(n_cells) * rd * 4, cudaMemcpyHostToDevice));
        gemm_f32(cub, d_fn, d_cent, d_dots, M, n_cells, rd);
        CK(cudaMemcpy(dots.data(), d_dots, size_t(M) * n_cells * 4, cudaMemcpyDeviceToHost));
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int ii = 0; ii < M; ++ii) {
            int i = ord[ii];
            const float* dr = dots.data() + size_t(i) * n_cells;
            int bc = -1; float bv = -1e30f;
            for (int c = 0; c < n_cells; ++c) {
                if (cnt[c] < cap && dr[c] > bv) { bv = dr[c]; bc = c; }
            }
            asg[i] = bc;
            cnt[bc]++;
        }
        std::fill(cent.begin(), cent.end(), 0.0f);
        for (int i = 0; i < M; ++i) {
            int c = asg[i];
            float wt = std::max(tok_mass[tier_toks[i]], 1e-6f);
            const float* sr = fn.data() + size_t(i) * rd;
            float* cr = cent.data() + size_t(c) * rd;
            for (int d = 0; d < rd; ++d) cr[d] += wt * sr[d];
        }
        for (int c = 0; c < n_cells; ++c) {
            float* cr = cent.data() + size_t(c) * rd;
            double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(cr[d]) * double(cr[d]);
            if (s2 > 1e-12) {
                float inv = float(1.0 / std::sqrt(s2));
                for (int d = 0; d < rd; ++d) cr[d] *= inv;
            }
        }
    }
    for (int i = 0; i < M; ++i) row_cell[tier_toks[i]] = cell_start + asg[i];
    cudaFree(d_fn); cudaFree(d_cent); cudaFree(d_dots);
}

struct CsrEvalRes {
    double cal_gt_rec = 0.0;
    double val_gt_rec = 0.0;
    double top1_rec = 0.0;
    double prob_mass = 0.0;
    double top1_agree = 0.0;
    double hit_nll = 0.0;
    double val_nll_f30 = 0.0;
    double val_nll_mix = 0.0;
    double avg_cands = 0.0;
};

static CsrEvalRes eval_csr_full(
    const float* h_lg_q,           // [N_val, V32] dense quantized student logits
    const float* h_lg_teacher,     // [N_val, V32] teacher FP32 logits
    const std::vector<int>& q_arg, // [N_val] dense quantized argmax
    const float* h_cs_cal,         // [N_cal, NC] router logits on cal
    const float* h_cs_val,         // [N_val, NC] router logits on val
    const std::vector<int>& cal_tgts,
    const std::vector<int>& val_tgts,
    const std::vector<int>& row_cell,
    const std::vector<int>& cell_off,
    const std::vector<int>& cell_rows,
    int NC, int topk
) {
    int N_cal = int(cal_tgts.size()), N_val = int(val_tgts.size());
    std::vector<uint8_t> chosen(NC);
    std::vector<int> topc(topk);

    // Cal GT recall
    int cal_hits = 0;
    for (int r = 0; r < N_cal; ++r) {
        const float* cs = h_cs_cal + size_t(r) * NC;
        std::fill(chosen.begin(), chosen.end(), 0);
        for (int k = 0; k < topk; ++k) {
            int bi = 0; float bv = -1e30f;
            for (int c = 0; c < NC; ++c) if (!chosen[c] && cs[c] > bv) { bv = cs[c]; bi = c; }
            chosen[bi] = 1;
        }
        if (chosen[row_cell[cal_tgts[r]]]) cal_hits++;
    }

    // Val metrics
    int gt_hits = 0, t1_hits = 0, agree = 0;
    double sum_pmass = 0.0, sum_hit_nll = 0.0, sum_f30 = 0.0, sum_mix = 0.0;
    uint64_t sum_cands = 0;
    std::vector<float> tprob(V32);
    for (int r = 0; r < N_val; ++r) {
        const float* cs = h_cs_val + size_t(r) * NC;
        float cmx = -1e30f;
        for (int c = 0; c < NC; ++c) if (cs[c] > cmx) cmx = cs[c];
        double cse = 0.0;
        for (int c = 0; c < NC; ++c) cse += std::exp(double(cs[c] - cmx));
        std::fill(chosen.begin(), chosen.end(), 0);
        double p_adm = 0.0;
        for (int k = 0; k < topk; ++k) {
            int bi = 0; float bv = -1e30f;
            for (int c = 0; c < NC; ++c) if (!chosen[c] && cs[c] > bv) { bv = cs[c]; bi = c; }
            chosen[bi] = 1; topc[k] = bi;
            p_adm += std::exp(double(bv - cmx)) / std::max(cse, 1e-300);
        }
        double eps = std::min(1.0 - 1e-6, std::max(1e-6, 1.0 - p_adm));

        // Teacher probs + argmax
        const float* tr = h_lg_teacher + size_t(r) * V32;
        float tmx = -1e30f; int tbi = 0;
        for (int v = 0; v < V32; ++v) if (tr[v] > tmx) { tmx = tr[v]; tbi = v; }
        double tse = 0.0;
        for (int v = 0; v < V32; ++v) { float e = std::exp(tr[v] - tmx); tprob[v] = e; tse += e; }
        if (chosen[row_cell[tbi]]) t1_hits++;
        double pm = 0.0;
        int cands = 0;
        const float* qr = h_lg_q + size_t(r) * V32;
        float qmx = -1e30f; int qbi = 0;
        for (int k = 0; k < topk; ++k) {
            int c = topc[k];
            cands += (cell_off[c + 1] - cell_off[c]);
            for (int p = cell_off[c]; p < cell_off[c + 1]; ++p) {
                int v = cell_rows[p];
                pm += tprob[v];
                if (qr[v] > qmx) { qmx = qr[v]; qbi = v; }
            }
        }
        sum_pmass += pm / std::max(tse, 1e-300);
        sum_cands += uint64_t(cands);
        if (qbi == q_arg[r]) agree++;

        double qse = 0.0;
        for (int k = 0; k < topk; ++k) {
            int c = topc[k];
            for (int p = cell_off[c]; p < cell_off[c + 1]; ++p) qse += std::exp(double(qr[cell_rows[p]] - qmx));
        }
        int tgt = val_tgts[r];
        bool hit = (chosen[row_cell[tgt]] != 0);
        if (hit) {
            double p_cond = std::exp(double(qr[tgt] - qmx)) / std::max(qse, 1e-300);
            double nll_c = -std::log(std::max(p_cond, 1e-300));
            sum_hit_nll += nll_c;
            sum_f30 += nll_c;
            double p_mix = (1.0 - eps) * p_cond;
            sum_mix += -std::log(std::max(p_mix, 1e-300));
            gt_hits++;
        } else {
            double lse = double(qmx) + std::log(std::max(qse, 1e-300));
            sum_f30 += lse - (-30.0);
            double p_mix = eps / double(std::max(1, V32 - cands));
            sum_mix += -std::log(std::max(p_mix, 1e-300));
        }
    }
    CsrEvalRes res;
    res.cal_gt_rec = 100.0 * cal_hits / std::max(1, N_cal);
    res.val_gt_rec = 100.0 * gt_hits / std::max(1, N_val);
    res.top1_rec = 100.0 * t1_hits / std::max(1, N_val);
    res.prob_mass = 100.0 * sum_pmass / std::max(1, N_val);
    res.top1_agree = 100.0 * agree / std::max(1, N_val);
    res.hit_nll = (gt_hits > 0) ? (sum_hit_nll / gt_hits) : 0.0;
    res.val_nll_f30 = sum_f30 / std::max(1, N_val);
    res.val_nll_mix = sum_mix / std::max(1, N_val);
    res.avg_cands = double(sum_cands) / std::max(1, N_val);
    return res;
}

struct CsrSpec {
    std::string name;
    int NC;
    int hot_cells;      // cells 0..hot_cells-1 hold top hot_cells * hot_cap tokens
    int hot_cap;
    bool zipf_strat;    // CSR-C: cell 0 = 128, cells 1..63 = 64 (4032), cells 64..255 = 149 (28608)
};

} // namespace tg0a2

int main(int argc, char** argv) {
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string s3_path = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin";
    std::string out_dir = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--s3-tables" && i + 1 < argc) s3_path = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }

    using namespace tg0a2;
    printf("=== TG0-A2: READOUT ROOT-CAUSE SOLVER (FWHT_r + GAIN + 2-PLANE + EM CSR) ===\n");
    printf("out_dir=%s\n", out_dir.c_str()); fflush(stdout);

    auto cal_tgts = load_tgts(out_dir + "/cal_toks.i32");
    auto val_tgts = load_tgts(out_dir + "/val_toks.i32");
    int N_cal = int(cal_tgts.size()), N_val = int(val_tgts.size());
    printf("[data] N_cal=%d N_val=%d\n", N_cal, N_val); fflush(stdout);

    load_2i_tables_from_bin(s3_path);
    QatModel M; M.load(model_dir);
    cusolverDnHandle_t cs; cusolverDnCreate(&cs);

    // Load boundary 10 (L=40) FWHT hidden states & rotate W32
    float *d_Hcal = nullptr, *d_Hval = nullptr, *d_W32 = nullptr, *d_W32_raw = nullptr;
    CK(cudaMalloc(&d_Hcal, size_t(N_cal) * D * 4));
    CK(cudaMalloc(&d_Hval, size_t(N_val) * D * 4));
    CK(cudaMalloc(&d_W32, size_t(V32) * D * 4));
    CK(cudaMalloc(&d_W32_raw, size_t(V32) * D * 4));
    load_boundary10_f16_to_f32(out_dir + "/cal_h_fwht.f16", N_cal, d_Hcal);
    load_boundary10_f16_to_f32(out_dir + "/val_h_fwht.f16", N_val, d_Hval);
    tg0a2::k_f16_to_f32<<<(size_t(V32) * D + 255) / 256, 256>>>(M.d_out_f16, d_W32_raw, size_t(V32) * D);
    k_fwht_batch<<<V32, 256, D * 4>>>(d_W32_raw, M.d_s2048, d_W32, V32, D, 1);
    cudaFree(d_W32_raw);

    // --- B0: Anisotropy, mean shift, FWHT_r self-check, Zipf token mass ---
    printf("\n--- B0: ANISOTROPY, MEAN-SHIFT, FWHT_r SELF-CHECK & ZIPF MASS ---\n");
    float* d_lg_val = nullptr;
    CK(cudaMalloc(&d_lg_val, size_t(N_val) * V32 * 4));
    gemm_f32(M.cub, d_Hval, d_W32, d_lg_val, N_val, V32, D);
    std::vector<float> h_lg_teacher(size_t(N_val) * V32);
    CK(cudaMemcpy(h_lg_teacher.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
    auto m_ref = eval_dense_host(h_lg_teacher, N_val, V32, val_tgts);
    printf("[B0-REF] V32_fp32_nll=%.4f top1=%.2f%% top5=%.2f%% (ref=2.4041)\n", m_ref.nll, m_ref.top1, m_ref.top5);
    if (std::fabs(m_ref.nll - 2.4041) > 0.005) {
        fprintf(stderr, "[B0] ABORT: ref nll mismatch %.4f vs 2.4041\n", m_ref.nll);
        return 2;
    }

    float *d_hbar = nullptr, *d_bvocab = nullptr, *d_Hcal_c = nullptr, *d_Hval_c = nullptr;
    CK(cudaMalloc(&d_hbar, D * 4));
    CK(cudaMalloc(&d_bvocab, V32 * 4));
    CK(cudaMalloc(&d_Hcal_c, size_t(N_cal) * D * 4));
    CK(cudaMalloc(&d_Hval_c, size_t(N_val) * D * 4));
    k_col_mean_f32<<<(D + 255) / 256, 256>>>(d_Hcal, d_hbar, N_cal, D);
    gemm_f32(M.cub, d_hbar, d_W32, d_bvocab, 1, V32, D);
    k_sub_vec_rows_f32<<<(size_t(N_cal) * D + 255) / 256, 256>>>(d_Hcal, d_hbar, d_Hcal_c, N_cal, D);
    k_sub_vec_rows_f32<<<(size_t(N_val) * D + 255) / 256, 256>>>(d_Hval, d_hbar, d_Hval_c, N_val, D);

    // Raw vs centered spectrum
    float *d_C = nullptr, *d_U = nullptr, *d_lam = nullptr;
    CK(cudaMalloc(&d_C, size_t(D) * D * 4));
    CK(cudaMalloc(&d_U, size_t(D) * D * 4));
    CK(cudaMalloc(&d_lam, D * 4));
    float alpha_c = 1.0f / float(N_cal), beta0 = 0.0f, alpha1 = 1.0f;
    std::vector<float> h_hbar(D), h_lam_raw(D), h_lam_c(D);
    CK(cudaMemcpy(h_hbar.data(), d_hbar, D * 4, cudaMemcpyDeviceToHost));
    double hbar_sq = 0.0; for (float v : h_hbar) hbar_sq += double(v) * double(v);

    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, N_cal, &alpha_c, d_Hcal, D, d_Hcal, D, &beta0, d_C, D));
    CK(cudaMemcpy(d_U, d_C, size_t(D) * D * 4, cudaMemcpyDeviceToDevice));
    syevd_gpu(cs, d_U, d_lam, D);
    CK(cudaMemcpy(h_lam_raw.data(), d_lam, D * 4, cudaMemcpyDeviceToHost));
    double e_raw = 0.0; for (float v : h_lam_raw) e_raw += std::max(0.0f, v);

    // Centered covariance stays in d_C, eigenvectors in d_U
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, N_cal, &alpha_c, d_Hcal_c, D, d_Hcal_c, D, &beta0, d_C, D));
    CK(cudaMemcpy(d_U, d_C, size_t(D) * D * 4, cudaMemcpyDeviceToDevice));
    syevd_gpu(cs, d_U, d_lam, D);
    CK(cudaMemcpy(h_lam_c.data(), d_lam, D * 4, cudaMemcpyDeviceToHost));
    double e_c = 0.0; for (float v : h_lam_c) e_c += std::max(0.0f, v);
    printf("[B0-ANISO] ||h_bar||^2=%.2f E[||h||^2]=%.2f mean_energy_frac=%.4f%% | raw_max/med=%.1f | cent_min=%.3e cent_med=%.3e cent_max=%.3e cent_max/med=%.1f\n",
           hbar_sq, e_raw, 100.0 * hbar_sq / std::max(e_raw, 1e-12),
           h_lam_raw[D - 1] / std::max(h_lam_raw[D / 2], 1e-12f),
           h_lam_c[0], h_lam_c[D / 2], h_lam_c[D - 1],
           h_lam_c[D - 1] / std::max(h_lam_c[D / 2], 1e-12f));

    // FWHT_r self-check for r in {256, 512}
    for (int r : {256, 512}) {
        std::vector<float> hx(size_t(4) * r);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(std::sin(double(i) * 1.13 + 0.37));
        float *dx = nullptr, *dy = nullptr, *dz = nullptr;
        CK(cudaMalloc(&dx, hx.size() * 4)); CK(cudaMalloc(&dy, hx.size() * 4)); CK(cudaMalloc(&dz, hx.size() * 4));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        k_fwht_r_rows<<<4, 256, r * 4>>>(dx, dy, 4, r);
        k_fwht_r_rows<<<4, 256, r * 4>>>(dy, dz, 4, r);
        std::vector<float> hz(hx.size());
        CK(cudaMemcpy(hz.data(), dz, hx.size() * 4, cudaMemcpyDeviceToHost));
        float max_e = 0.0f; for (size_t i = 0; i < hx.size(); ++i) max_e = std::max(max_e, std::fabs(hz[i] - hx[i]));
        printf("[B0-FWHT-CHECK] r=%d max|H_r(H_r(x))-x|=%.3e\n", r, max_e);
        cudaFree(dx); cudaFree(dy); cudaFree(dz);
        if (max_e > 1e-4f) { fprintf(stderr, "[B0] FWHT_r check failed!\n"); return 3; }
    }

    // Teacher expected token mass on cal & val (exact chunked softmax)
    std::vector<float> tok_mass_cal(V32, 0.0f), tok_mass_val(V32, 0.0f);
    {
        constexpr int CH = 1024;
        float *d_lg = nullptr, *d_pr = nullptr, *d_acc = nullptr;
        CK(cudaMalloc(&d_lg, size_t(CH) * V32 * 4));
        CK(cudaMalloc(&d_pr, size_t(CH) * V32 * 4));
        CK(cudaMalloc(&d_acc, V32 * 4));
        CK(cudaMemset(d_acc, 0, V32 * 4));
        for (int off = 0; off < N_cal; off += CH) {
            int b = std::min(CH, N_cal - off);
            gemm_f32(M.cub, d_Hcal_c + size_t(off) * D, d_W32, d_lg, b, V32, D);
            k_add_bias_rows_f32<<<(size_t(b) * V32 + 255) / 256, 256>>>(d_lg, d_bvocab, b, V32);
            k_softmax_rows_f32<<<b, 256>>>(d_lg, d_pr, b, V32);
            k_accum_col_sum_f32<<<(V32 + 255) / 256, 256>>>(d_pr, d_acc, b, V32);
        }
        CK(cudaMemcpy(tok_mass_cal.data(), d_acc, V32 * 4, cudaMemcpyDeviceToHost));
        for (float& m : tok_mass_cal) m /= float(N_cal);
        CK(cudaMemset(d_acc, 0, V32 * 4));
        for (int off = 0; off < N_val; off += CH) {
            int b = std::min(CH, N_val - off);
            gemm_f32(M.cub, d_Hval_c + size_t(off) * D, d_W32, d_lg, b, V32, D);
            k_add_bias_rows_f32<<<(size_t(b) * V32 + 255) / 256, 256>>>(d_lg, d_bvocab, b, V32);
            k_softmax_rows_f32<<<b, 256>>>(d_lg, d_pr, b, V32);
            k_accum_col_sum_f32<<<(V32 + 255) / 256, 256>>>(d_pr, d_acc, b, V32);
        }
        CK(cudaMemcpy(tok_mass_val.data(), d_acc, V32 * 4, cudaMemcpyDeviceToHost));
        for (float& m : tok_mass_val) m /= float(N_val);
        cudaFree(d_lg); cudaFree(d_pr); cudaFree(d_acc);
    }
    std::vector<int> zipf_ord(V32);
    std::iota(zipf_ord.begin(), zipf_ord.end(), 0);
    std::sort(zipf_ord.begin(), zipf_ord.end(), [&](int a, int b) { return tok_mass_cal[a] > tok_mass_cal[b]; });
    for (int k : {128, 256, 512, 1024, 2048, 4096}) {
        double sc = 0.0, sv = 0.0;
        for (int i = 0; i < k; ++i) { sc += tok_mass_cal[zipf_ord[i]]; sv += tok_mass_val[zipf_ord[i]]; }
        printf("[B0-ZIPF] top_%4d | cal_mass=%.2f%% val_mass=%.2f%%\n", k, 100.0 * sc, 100.0 * sv);
    }
    fflush(stdout);

    // Precompute centered WSVD factors: C_c^{1/2}, C_c^{-1/2}, A = C_c^{1/2} G_W C_c^{1/2} = V diag(sig) V^T
    float *d_GW = nullptr, *d_T1 = nullptr, *d_C12 = nullptr, *d_Cm12 = nullptr, *d_A = nullptr, *d_sig = nullptr, *d_w = nullptr;
    CK(cudaMalloc(&d_GW, size_t(D) * D * 4));
    CK(cudaMalloc(&d_T1, size_t(D) * D * 4));
    CK(cudaMalloc(&d_C12, size_t(D) * D * 4));
    CK(cudaMalloc(&d_Cm12, size_t(D) * D * 4));
    CK(cudaMalloc(&d_A, size_t(D) * D * 4));
    CK(cudaMalloc(&d_sig, D * 4));
    CK(cudaMalloc(&d_w, D * 4));
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, V32, &alpha1, d_W32, D, d_W32, D, &beta0, d_GW, D));
    double mean_lam = e_c / double(D);
    float eps_c = float(1e-4 * mean_lam);
    std::vector<float> h_sq(D), h_isq(D);
    for (int i = 0; i < D; ++i) { float lp = std::max(0.0f, h_lam_c[i]); h_sq[i] = std::sqrt(lp); h_isq[i] = 1.0f / std::sqrt(lp + eps_c); }
    CK(cudaMemcpy(d_w, h_sq.data(), D * 4, cudaMemcpyHostToDevice));
    k_scale_cols_f32<<<(size_t(D) * D + 255) / 256, 256>>>(d_U, d_w, d_T1, D);
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, D, &alpha1, d_T1, D, d_U, D, &beta0, d_C12, D));
    CK(cudaMemcpy(d_w, h_isq.data(), D * 4, cudaMemcpyHostToDevice));
    k_scale_cols_f32<<<(size_t(D) * D + 255) / 256, 256>>>(d_U, d_w, d_T1, D);
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, D, &alpha1, d_T1, D, d_U, D, &beta0, d_Cm12, D));
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &alpha1, d_C12, D, d_GW, D, &beta0, d_T1, D));
    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &alpha1, d_T1, D, d_C12, D, &beta0, d_A, D));
    syevd_gpu(cs, d_A, d_sig, D);
    std::vector<float> h_V_all(size_t(D) * D);
    CK(cudaMemcpy(h_V_all.data(), d_A, size_t(D) * D * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_GW); cudaFree(d_T1); cudaFree(d_sig); cudaFree(d_w); cudaFree(d_C); cudaFree(d_U); cudaFree(d_lam); cudaFree(d_A);

    // Helper: build centered WSVD (P_bal, W_bal) and fused FWHT_r (P_tilde, W_tilde) for given (rd, alpha)
    auto build_wsvd_pair = [&](int rd, float alpha_bal, float* d_Pbal, float* d_Wbal, float* d_Ptil, float* d_Wtil) {
        std::vector<float> h_Vr(size_t(D) * rd);
        for (int i = 0; i < rd; ++i) {
            std::memcpy(h_Vr.data() + size_t(i) * D, h_V_all.data() + size_t(D - 1 - i) * D, size_t(D) * 4);
        }
        float *d_Vr = nullptr, *d_CVr = nullptr;
        CK(cudaMalloc(&d_Vr, size_t(D) * rd * 4));
        CK(cudaMalloc(&d_CVr, size_t(D) * rd * 4));
        CK(cudaMemcpy(d_Vr, h_Vr.data(), size_t(D) * rd * 4, cudaMemcpyHostToDevice));
        CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, rd, D, &alpha1, d_Cm12, D, d_Vr, D, &beta0, d_Pbal, D));
        CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_N, D, rd, D, &alpha1, d_C12, D, d_Vr, D, &beta0, d_CVr, D));
        gemm_f32(M.cub, d_W32, d_CVr, d_Wbal, V32, rd, D);
        cudaFree(d_Vr); cudaFree(d_CVr);

        // Apply balancing exponent alpha: s_j = (||W[:,j]|| / ||P[j,:]||)^alpha
        std::vector<float> h_P(size_t(rd) * D), h_W(size_t(V32) * rd);
        CK(cudaMemcpy(h_P.data(), d_Pbal, size_t(rd) * D * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_W.data(), d_Wbal, size_t(V32) * rd * 4, cudaMemcpyDeviceToHost));
        std::vector<double> wnorm2(rd, 0.0);
        for (int v = 0; v < V32; ++v) {
            const float* wr = h_W.data() + size_t(v) * rd;
            for (int j = 0; j < rd; ++j) wnorm2[j] += double(wr[j]) * double(wr[j]);
        }
        std::vector<float> sj(rd, 1.0f);
        for (int j = 0; j < rd; ++j) {
            double pnorm2 = 0.0;
            const float* pr = h_P.data() + size_t(j) * D;
            for (int c = 0; c < D; ++c) pnorm2 += double(pr[c]) * double(pr[c]);
            double wn = std::sqrt(std::max(wnorm2[j], 1e-12));
            double pn = std::sqrt(std::max(pnorm2, 1e-12));
            float s = float(std::pow(wn / pn, double(alpha_bal)));
            sj[j] = s;
            float inv_s = 1.0f / s;
            for (int c = 0; c < D; ++c) h_P[size_t(j) * D + c] *= s;
            for (int v = 0; v < V32; ++v) h_W[size_t(v) * rd + j] *= inv_s;
        }
        CK(cudaMemcpy(d_Pbal, h_P.data(), size_t(rd) * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Wbal, h_W.data(), size_t(V32) * rd * 4, cudaMemcpyHostToDevice));

        // Fuse FWHT_r: P_tilde = H_r * P_bal (via transpose), W_tilde = W_bal * H_r^T
        float *d_Pt = nullptr, *d_Pth = nullptr;
        CK(cudaMalloc(&d_Pt, size_t(D) * rd * 4));
        CK(cudaMalloc(&d_Pth, size_t(D) * rd * 4));
        k_transpose_f32<<<(size_t(rd) * D + 255) / 256, 256>>>(d_Pbal, d_Pt, rd, D);
        k_fwht_r_rows<<<D, 256, rd * 4>>>(d_Pt, d_Pth, D, rd);
        k_transpose_f32<<<(size_t(D) * rd + 255) / 256, 256>>>(d_Pth, d_Ptil, D, rd);
        k_fwht_r_rows<<<V32, 256, rd * 4>>>(d_Wbal, d_Wtil, V32, rd);
        cudaFree(d_Pt); cudaFree(d_Pth);
    };

    // --- B1: Quantization Sweep & Ablations ---
    printf("\n--- B1: SOLVING BIT-PLANE QUANTIZATION COLLAPSE (roDim IN {512, 256}) ---\n");
    std::vector<float> h_lg_cur, h_lg_best512, h_lg_best256;
    std::vector<int> q_arg_best512, q_arg_best256;
    double best_nll_512 = 1e9, best_nll_256 = 1e9;
    std::string best_tag_512, best_tag_256;
    int best_act_512 = 2, best_act_256 = 2, best_wp_512 = 1, best_wp_256 = 2;
    std::vector<float> h_P_512, h_W_512, h_P_256, h_W_256; // saved on host for B2

    for (int rd : {512, 256}) {
        float *d_Pbal = nullptr, *d_Wbal = nullptr, *d_Ptil = nullptr, *d_Wtil = nullptr, *d_Wref = nullptr;
        float *d_Zc = nullptr, *d_Zv = nullptr;
        CK(cudaMalloc(&d_Pbal, size_t(rd) * D * 4));
        CK(cudaMalloc(&d_Wbal, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Ptil, size_t(rd) * D * 4));
        CK(cudaMalloc(&d_Wtil, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Wref, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Zc, size_t(N_cal) * rd * 4));
        CK(cudaMalloc(&d_Zv, size_t(N_val) * rd * 4));

        // Sweep alpha in {0.0, 0.25, 0.5} on Z256-INT8-1P-GAIN (no-Hadamard vs +H_r)
        float best_alpha = 0.0f; double best_a_nll = 1e9; double fp32_nll = 0.0;
        for (float a : {0.0f, 0.25f, 0.5f}) {
            build_wsvd_pair(rd, a, d_Pbal, d_Wbal, d_Ptil, d_Wtil);
            // FP32 invariance check
            gemm_f32(M.cub, d_Hval_c, d_Pbal, d_Zv, N_val, rd, D);
            gemm_f32(M.cub, d_Zv, d_Wbal, d_lg_val, N_val, V32, rd);
            k_add_bias_rows_f32<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_bvocab, N_val, V32);
            h_lg_cur.resize(size_t(N_val) * V32);
            CK(cudaMemcpy(h_lg_cur.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
            auto mfp = eval_dense_host(h_lg_cur, N_val, V32, val_tgts);

            gemm_f32(M.cub, d_Hval_c, d_Ptil, d_Zv, N_val, rd, D);
            gemm_f32(M.cub, d_Zv, d_Wtil, d_lg_val, N_val, V32, rd);
            k_add_bias_rows_f32<<<(size_t(N_val) * V32 + 255) / 256, 256>>>(d_lg_val, d_bvocab, N_val, V32);
            CK(cudaMemcpy(h_lg_cur.data(), d_lg_val, size_t(N_val) * V32 * 4, cudaMemcpyDeviceToHost));
            auto mfph = eval_dense_host(h_lg_cur, N_val, V32, val_tgts);
            if (std::fabs(mfp.nll - mfph.nll) > 1e-3) {
                fprintf(stderr, "[B1] ABORT: H_r invariance violated %.5f vs %.5f\n", mfp.nll, mfph.nll);
                return 4;
            }
            if (a == 0.0f) { fp32_nll = mfp.nll; printf("[B1-FP32] roDim=%d nll=%.4f top1=%.2f%% top5=%.2f%% (H_r delta=%+.5f)\n", rd, mfp.nll, mfp.top1, mfp.top5, mfph.nll - mfp.nll); }

            eval_w_quant_and_get_logits(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_Pbal, d_Wbal, d_bvocab, false, 2, 1, 1, false, d_lg_val, h_lg_cur);
            auto m_no = eval_dense_host(h_lg_cur, N_val, V32, val_tgts);
            eval_w_quant_and_get_logits(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_Ptil, d_Wtil, d_bvocab, false, 2, 1, 1, false, d_lg_val, h_lg_cur);
            auto m_hr = eval_dense_host(h_lg_cur, N_val, V32, val_tgts);
            printf("[B1-ALPHA] roDim=%d alpha=%.2f | noH_Z256_1P=%.4f | +Hr_Z256_1P=%.4f (gain=%+.4f)\n",
                   rd, a, m_no.nll, m_hr.nll, m_hr.nll - m_no.nll);
            if (m_hr.nll < best_a_nll) { best_a_nll = m_hr.nll; best_alpha = a; }
        }

        // Rebuild best alpha
        build_wsvd_pair(rd, best_alpha, d_Pbal, d_Wbal, d_Ptil, d_Wtil);
        // Quantized regime matrix for +H_r + b_vocab (+ ridge refit on W)
        struct Regime { const char* name; bool fp32_ro; int act_mode; int wp; int rp; bool drop_g; bool refit; };
        std::vector<Regime> regimes = {
            {"UORL-INT4-1P-FIXED",        false, 0, 1, 1, true,  false},
            {"UORL-INT4-1P-GAIN",         false, 0, 1, 1, false, false},
            {"UORL-INT5-1P-GAIN",         false, 1, 1, 1, false, false},
            {"Z256-INT8-1P-GAIN",         false, 2, 1, 1, false, false},
            {"Z256-INT8-1P-GAIN-FP32RO",  true,  2, 1, 1, false, false},
            {"UORL-INT4-1P-GAIN-REFIT",   false, 0, 1, 1, false, true},
            {"UORL-INT5-1P-GAIN-REFIT",   false, 1, 1, 1, false, true},
            {"Z256-INT8-1P-GAIN-REFIT",   false, 2, 1, 1, false, true},
            {"UORL-INT4-2P-GAIN-REFIT",   false, 0, 2, 2, false, true},
            {"UORL-INT5-2P-GAIN-REFIT",   false, 1, 2, 2, false, true},
            {"Z256-INT8-2P-GAIN-REFIT",   false, 2, 2, 2, false, true},
            {"Z256-INT8-2P-GAIN-FP32RO",  true,  2, 2, 2, false, true},
        };
        for (const auto& rg : regimes) {
            const float* d_Wuse = d_Wtil;
            if (rg.refit) {
                eval_w_quant_and_get_logits(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_Ptil, d_Wtil, d_bvocab, rg.fp32_ro, rg.act_mode, rg.wp, rg.rp, rg.drop_g, d_lg_val, h_lg_cur, d_Zc, d_Zv);
                // Quantize Z_cal to match exact serving activation precision before ridge refit
                float *d_Zcq = nullptr, *d_Zcs = nullptr;
                CK(cudaMalloc(&d_Zcq, size_t(N_cal) * rd * 4));
                CK(cudaMalloc(&d_Zcs, N_cal * 4));
                k_quant_act_rows<<<N_cal, 256>>>(d_Zc, d_Zcq, d_Zcs, N_cal, rd, rg.act_mode);
                k_row_scale_inplace_f32<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zcq, d_Zcs, N_cal, rd);
                ridge_refit_W(cs, M.cub, rd, N_cal, d_Hcal_c, d_W32, d_Zcq, d_Wref);
                cudaFree(d_Zcq); cudaFree(d_Zcs);
                d_Wuse = d_Wref;
            }
            eval_w_quant_and_get_logits(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_Ptil, d_Wuse, d_bvocab, rg.fp32_ro, rg.act_mode, rg.wp, rg.rp, rg.drop_g, d_lg_val, h_lg_cur);
            std::vector<int> qarg;
            auto mq = eval_dense_host(h_lg_cur, N_val, V32, val_tgts, &qarg);
            int row_B = rg.wp * 2 * ((rd + 63) / 64) * 8 + 2;
            printf("[B1] roDim=%d mode=%-26s row_B=%3d | nll=%.4f top1=%.2f%% top5=%.2f%% delta_fp32=%+.4f\n",
                   rd, rg.name, row_B, mq.nll, mq.top1, mq.top5, mq.nll - fp32_nll);
            fflush(stdout);

            // Track best deployable (ternary ro_proj) 1P@512 (130 B/row) and 2P@256 (130 B/row)
            if (!rg.fp32_ro && rd == 512 && rg.wp == 1 && !rg.drop_g && mq.nll < best_nll_512) {
                best_nll_512 = mq.nll; best_tag_512 = rg.name; best_act_512 = rg.act_mode; best_wp_512 = rg.wp;
                h_lg_best512 = h_lg_cur; q_arg_best512 = qarg;
                h_P_512.resize(size_t(rd) * D); h_W_512.resize(size_t(V32) * rd);
                CK(cudaMemcpy(h_P_512.data(), d_Ptil, size_t(rd) * D * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_W_512.data(), d_Wuse, size_t(V32) * rd * 4, cudaMemcpyDeviceToHost));
            }
            if (!rg.fp32_ro && rd == 256 && rg.wp == 2 && !rg.drop_g && mq.nll < best_nll_256) {
                best_nll_256 = mq.nll; best_tag_256 = rg.name; best_act_256 = rg.act_mode; best_wp_256 = rg.wp;
                h_lg_best256 = h_lg_cur; q_arg_best256 = qarg;
                h_P_256.resize(size_t(rd) * D); h_W_256.resize(size_t(V32) * rd);
                CK(cudaMemcpy(h_P_256.data(), d_Ptil, size_t(rd) * D * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_W_256.data(), d_Wuse, size_t(V32) * rd * 4, cudaMemcpyDeviceToHost));
            }
        }
        cudaFree(d_Pbal); cudaFree(d_Wbal); cudaFree(d_Ptil); cudaFree(d_Wtil); cudaFree(d_Wref);
        cudaFree(d_Zc); cudaFree(d_Zv);
    }
    printf("[B1-BEST] 512(1P,130B)=%s (%.4f) | 256(2P,130B)=%s (%.4f)\n",
           best_tag_512.c_str(), best_nll_512, best_tag_256.c_str(), best_nll_256);
    fflush(stdout);

    // --- B2: Teacher-KL Supervised Stage-1 Router + Ternary STE + 3-Iter Balanced EM ---
    printf("\n--- B2: CSR RECALL & BYTE-BUDGET SOLVER (TEACHER-KL + STE + 3-ITER EM) ---\n");
    std::vector<CsrSpec> specs = {
        {"CSR-A-bal256",   256, 0,   0, false},
        {"CSR-B1-H1-256",  256, 1, 128, false},
        {"CSR-B2-H2-256",  256, 2, 128, false},
        {"CSR-C-zipf256",  256, 1, 128, true},
        {"CSR-D-H2-512",   512, 2,  64, false},
    };

    // Run B2 on both winning 130 B/row representations (512 1P and 256 2P)
    struct Rep { int rd; int wp; int act_mode; const char* tag; std::vector<float>* P; std::vector<float>* W; std::vector<float>* lg_q; std::vector<int>* q_arg; double nll; };
    std::vector<Rep> reps = {
        {512, best_wp_512, best_act_512, best_tag_512.c_str(), &h_P_512, &h_W_512, &h_lg_best512, &q_arg_best512, best_nll_512},
        {256, best_wp_256, best_act_256, best_tag_256.c_str(), &h_P_256, &h_W_256, &h_lg_best256, &q_arg_best256, best_nll_256},
    };

    double best_score = 1e9;
    std::string best_csr_desc;
    int save_rd = 0, save_NC = 0;
    std::vector<float> save_C, save_b, save_P, save_W;
    std::vector<int> save_row_cell, save_cell_off, save_cell_rows;

    for (const auto& rep : reps) {
        int rd = rep.rd;
        int row_B = rep.wp * 2 * ((rd + 63) / 64) * 8 + 2;
        printf("\n[B2-REP] roDim=%d wp=%d row_B=%d dense_nll=%.4f (%s)\n", rd, rep.wp, row_B, rep.nll, rep.tag);

        float *d_P = nullptr, *d_W = nullptr, *d_Zc = nullptr, *d_Zv = nullptr, *d_Zc_unit = nullptr, *d_Zv_unit = nullptr;
        CK(cudaMalloc(&d_P, size_t(rd) * D * 4));
        CK(cudaMalloc(&d_W, size_t(V32) * rd * 4));
        CK(cudaMalloc(&d_Zc, size_t(N_cal) * rd * 4));
        CK(cudaMalloc(&d_Zv, size_t(N_val) * rd * 4));
        CK(cudaMalloc(&d_Zc_unit, size_t(N_cal) * rd * 4));
        CK(cudaMalloc(&d_Zv_unit, size_t(N_val) * rd * 4));
        CK(cudaMemcpy(d_P, rep.P->data(), size_t(rd) * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_W, rep.W->data(), size_t(V32) * rd * 4, cudaMemcpyHostToDevice));
        eval_w_quant_and_get_logits(M.cub, rd, N_cal, N_val, d_Hcal_c, d_Hval_c, d_P, d_W, d_bvocab, false, rep.act_mode, rep.wp, rep.wp, false, d_lg_val, h_lg_cur, d_Zc, d_Zv);

        // Normalize Z_cal and Z_val to unit RMS for well-conditioned Stage-1 router training
        float *d_zc_sc = nullptr, *d_zv_sc = nullptr;
        CK(cudaMalloc(&d_zc_sc, N_cal * 4)); CK(cudaMalloc(&d_zv_sc, N_val * 4));
        k_quant_act_rows<<<N_cal, 256>>>(d_Zc, d_Zc_unit, d_zc_sc, N_cal, rd, rep.act_mode);
        k_quant_act_rows<<<N_val, 256>>>(d_Zv, d_Zv_unit, d_zv_sc, N_val, rd, rep.act_mode);
        float z_norm_scale = (rep.act_mode == 0) ? (1.0f / 3.0f) : ((rep.act_mode == 1) ? (1.0f / 6.0f) : (1.0f / 64.0f));
        k_scale_rows_const_f32<<<(size_t(N_cal) * rd + 255) / 256, 256>>>(d_Zc_unit, z_norm_scale, size_t(N_cal) * rd);
        k_scale_rows_const_f32<<<(size_t(N_val) * rd + 255) / 256, 256>>>(d_Zv_unit, z_norm_scale, size_t(N_val) * rd);

        // Feature vectors for initial balanced clustering: normalized quantized W rows
        std::vector<float> h_Wq_feat(size_t(V32) * rd);
        {
            float *d_Wq = nullptr, *d_Ws = nullptr;
            CK(cudaMalloc(&d_Wq, size_t(V32) * rd * 4)); CK(cudaMalloc(&d_Ws, V32 * 4));
            if (rep.wp == 2) k_quant_ternary_2p_rows<<<V32, 256>>>(d_W, d_Wq, d_Ws, V32, rd);
            else             k_quant_ternary_1p_rows<<<V32, 256>>>(d_W, d_Wq, d_Ws, V32, rd);
            k_row_scale_inplace_f32<<<(size_t(V32) * rd + 255) / 256, 256>>>(d_Wq, d_Ws, V32, rd);
            CK(cudaMemcpy(h_Wq_feat.data(), d_Wq, size_t(V32) * rd * 4, cudaMemcpyDeviceToHost));
            cudaFree(d_Wq); cudaFree(d_Ws);
        }

        // Teacher chunk buffer
        constexpr int CH = 1024;
        float *d_tlg = nullptr, *d_tpr = nullptr;
        CK(cudaMalloc(&d_tlg, size_t(CH) * V32 * 4));
        CK(cudaMalloc(&d_tpr, size_t(CH) * V32 * 4));

        for (const auto& sp : specs) {
            int NC = sp.NC;
            std::vector<int> row_cell(V32, 0);
            // Define tier token lists & capacities
            std::vector<int> tier_of_tok(V32, 0);
            struct Tier { int cell_start, n_cells, cap; std::vector<int> toks; };
            std::vector<Tier> tiers;
            if (sp.zipf_strat) {
                for (int i = 0; i < 128; ++i) row_cell[zipf_ord[i]] = 0;
                Tier t1{1, 63, 64, {}}; for (int i = 128; i < 128 + 63 * 64; ++i) t1.toks.push_back(zipf_ord[i]);
                Tier t2{64, 192, (V32 - 128 - 63 * 64 + 191) / 192, {}}; for (int i = 128 + 63 * 64; i < V32; ++i) t2.toks.push_back(zipf_ord[i]);
                balanced_kmeans_tier(M.cub, h_Wq_feat, rd, t1.toks, tok_mass_cal, t1.cell_start, t1.n_cells, row_cell, 10);
                balanced_kmeans_tier(M.cub, h_Wq_feat, rd, t2.toks, tok_mass_cal, t2.cell_start, t2.n_cells, row_cell, 10);
                tiers.push_back(std::move(t1)); tiers.push_back(std::move(t2));
            } else {
                int n_hot = sp.hot_cells * sp.hot_cap;
                for (int i = 0; i < n_hot; ++i) row_cell[zipf_ord[i]] = i / sp.hot_cap;
                int tail_cells = NC - sp.hot_cells;
                Tier tt{sp.hot_cells, tail_cells, (V32 - n_hot + tail_cells - 1) / tail_cells, {}};
                for (int i = n_hot; i < V32; ++i) tt.toks.push_back(zipf_ord[i]);
                balanced_kmeans_tier(M.cub, h_Wq_feat, rd, tt.toks, tok_mass_cal, tt.cell_start, tt.n_cells, row_cell, 10);
                tiers.push_back(std::move(tt));
            }

            // Router & EM buffers
            float *d_C = nullptr, *d_Cq = nullptr, *d_Cs = nullptr, *d_Ceff = nullptr, *d_b = nullptr;
            float *d_mC = nullptr, *d_vC = nullptr, *d_gC = nullptr, *d_mb = nullptr, *d_vb = nullptr, *d_gb = nullptr;
            float *d_lg = nullptr, *d_dlg = nullptr, *d_qcell = nullptr, *d_pr = nullptr, *d_A = nullptr;
            int* d_rc = nullptr;
            CK(cudaMalloc(&d_C, size_t(NC) * rd * 4));
            CK(cudaMalloc(&d_Cq, size_t(NC) * rd * 4));
            CK(cudaMalloc(&d_Cs, NC * 4));
            CK(cudaMalloc(&d_Ceff, size_t(NC) * rd * 4));
            CK(cudaMalloc(&d_b, NC * 4));
            CK(cudaMalloc(&d_mC, size_t(NC) * rd * 4));
            CK(cudaMalloc(&d_vC, size_t(NC) * rd * 4));
            CK(cudaMalloc(&d_gC, size_t(NC) * rd * 4));
            CK(cudaMalloc(&d_mb, NC * 4));
            CK(cudaMalloc(&d_vb, NC * 4));
            CK(cudaMalloc(&d_gb, NC * 4));
            CK(cudaMalloc(&d_lg, size_t(N_cal) * NC * 4));
            CK(cudaMalloc(&d_dlg, size_t(N_cal) * NC * 4));
            CK(cudaMalloc(&d_qcell, size_t(N_cal) * NC * 4));
            CK(cudaMalloc(&d_pr, size_t(N_cal) * NC * 4));
            CK(cudaMalloc(&d_A, size_t(V32) * NC * 4));
            CK(cudaMalloc(&d_rc, V32 * 4));

            // Init C from normalized mean of quantized W rows per cell; init b = 0
            std::vector<float> h_C(size_t(NC) * rd, 0.0f);
            for (int v = 0; v < V32; ++v) {
                int c = row_cell[v]; float wt = std::max(tok_mass_cal[v], 1e-6f);
                const float* wr = h_Wq_feat.data() + size_t(v) * rd;
                float* cr = h_C.data() + size_t(c) * rd;
                for (int d = 0; d < rd; ++d) cr[d] += wt * wr[d];
            }
            for (int c = 0; c < NC; ++c) {
                float* cr = h_C.data() + size_t(c) * rd;
                double s2 = 0.0; for (int d = 0; d < rd; ++d) s2 += double(cr[d]) * double(cr[d]);
                float inv = (s2 > 1e-12) ? float(0.5 / std::sqrt(s2)) : 0.0f;
                for (int d = 0; d < rd; ++d) cr[d] *= inv;
            }
            CK(cudaMemcpy(d_C, h_C.data(), size_t(NC) * rd * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_b, 0, NC * 4));

            // 3 EM rounds
            std::vector<float> h_A(size_t(V32) * NC);
            for (int em = 0; em < 3; ++em) {
                // M-step: build q_cell from exact full teacher softmax
                CK(cudaMemcpy(d_rc, row_cell.data(), V32 * 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(d_qcell, 0, size_t(N_cal) * NC * 4));
                for (int off = 0; off < N_cal; off += CH) {
                    int b = std::min(CH, N_cal - off);
                    gemm_f32(M.cub, d_Hcal_c + size_t(off) * D, d_W32, d_tlg, b, V32, D);
                    k_add_bias_rows_f32<<<(size_t(b) * V32 + 255) / 256, 256>>>(d_tlg, d_bvocab, b, V32);
                    k_softmax_rows_f32<<<b, 256>>>(d_tlg, d_tpr, b, V32);
                    k_accum_qcell_chunk<<<b, 256>>>(d_tpr, d_rc, d_qcell, off, b, V32, NC);
                }

                // Reset Adam moments each EM round
                CK(cudaMemset(d_mC, 0, size_t(NC) * rd * 4));
                CK(cudaMemset(d_vC, 0, size_t(NC) * rd * 4));
                CK(cudaMemset(d_mb, 0, NC * 4));
                CK(cudaMemset(d_vb, 0, NC * 4));

                const int n_fp = 150, n_ste = (em == 2) ? 50 : 0;
                const int n_tot = n_fp + n_ste;
                for (int st = 1; st <= n_tot; ++st) {
                    const float* d_Cuse = d_C;
                    if (st > n_fp) {
                        k_quant_ternary_1p_rows<<<NC, 256>>>(d_C, d_Cq, d_Cs, NC, rd);
                        k_scale_rows_vec_f32<<<(size_t(NC) * rd + 255) / 256, 256>>>(d_Cq, d_Cs, d_Ceff, NC, rd);
                        d_Cuse = d_Ceff;
                    }
                    gemm_f32(M.cub, d_Zc_unit, d_Cuse, d_lg, N_cal, NC, rd);
                    k_add_bias_rows_f32<<<(size_t(N_cal) * NC + 255) / 256, 256>>>(d_lg, d_b, N_cal, NC);
                    k_router_ce_grad<<<N_cal, 256>>>(d_lg, d_qcell, d_dlg, nullptr, N_cal, NC);
                    // dC = d_dlg^T * d_Zc_unit -> col-major [rd, N_cal] * [N_cal, NC] -> [rd, NC] == row-major [NC, rd]
                    CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, rd, NC, N_cal, &alpha1, d_Zc_unit, rd, d_dlg, NC, &beta0, d_gC, rd));
                    k_col_sum_grad<<<(NC + 255) / 256, 256>>>(d_dlg, d_gb, N_cal, NC);
                    float lr = (st > n_fp) ? 0.005f : 0.02f;
                    float bc1 = 1.0f - std::pow(0.9f, float(st));
                    float bc2 = 1.0f - std::pow(0.999f, float(st));
                    k_adamw_step<<<(size_t(NC) * rd + 255) / 256, 256>>>(d_C, d_gC, d_mC, d_vC, size_t(NC) * rd, lr, 0.9f, 0.999f, bc1, bc2, 1e-6f, 1e-3f);
                    k_adamw_step<<<(NC + 255) / 256, 256>>>(d_b, d_gb, d_mb, d_vb, NC, lr, 0.9f, 0.999f, bc1, bc2, 1e-6f, 0.0f);
                }

                // E-step (rounds 0 & 1): capacity-balanced reassignment within each tier
                if (em < 2) {
                    gemm_f32(M.cub, d_Zc_unit, d_C, d_lg, N_cal, NC, rd);
                    k_add_bias_rows_f32<<<(size_t(N_cal) * NC + 255) / 256, 256>>>(d_lg, d_b, N_cal, NC);
                    k_softmax_rows_f32<<<N_cal, 256>>>(d_lg, d_pr, N_cal, NC);
                    CK(cudaMemset(d_A, 0, size_t(V32) * NC * 4));
                    for (int off = 0; off < N_cal; off += CH) {
                        int b = std::min(CH, N_cal - off);
                        gemm_f32(M.cub, d_Hcal_c + size_t(off) * D, d_W32, d_tlg, b, V32, D);
                        k_add_bias_rows_f32<<<(size_t(b) * V32 + 255) / 256, 256>>>(d_tlg, d_bvocab, b, V32);
                        k_softmax_rows_f32<<<b, 256>>>(d_tlg, d_tpr, b, V32);
                        // A[V32, NC] += P_teacher[b, V32]^T * P_router[b, NC]
                        // col-major: [NC, b] * [b, V32] -> [NC, V32] == row-major [V32, NC]
                        float beta1 = 1.0f;
                        CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, NC, V32, b, &alpha1, d_pr + size_t(off) * NC, NC, d_tpr, V32, &beta1, d_A, NC));
                    }
                    CK(cudaMemcpy(h_A.data(), d_A, size_t(V32) * NC * 4, cudaMemcpyDeviceToHost));
                    for (const auto& t : tiers) {
                        std::vector<int> ord = t.toks;
                        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return tok_mass_cal[a] > tok_mass_cal[b]; });
                        std::vector<int> cnt(t.n_cells, 0);
                        for (int v : ord) {
                            const float* ar = h_A.data() + size_t(v) * NC + t.cell_start;
                            int bc = 0; float bv = -1e30f;
                            for (int c = 0; c < t.n_cells; ++c) {
                                if (cnt[c] < t.cap && ar[c] > bv) { bv = ar[c]; bc = c; }
                            }
                            row_cell[v] = t.cell_start + bc;
                            cnt[bc]++;
                        }
                    }
                }
            }

            // Build CSR offset/rows arrays
            std::vector<int> cell_off(NC + 1, 0);
            for (int v = 0; v < V32; ++v) cell_off[row_cell[v] + 1]++;
            for (int c = 0; c < NC; ++c) cell_off[c + 1] += cell_off[c];
            std::vector<int> cell_rows(V32), cur(cell_off.begin(), cell_off.begin() + NC);
            for (int v = 0; v < V32; ++v) cell_rows[cur[row_cell[v]]++] = v;

            // Evaluate BOTH Ternary-Quantized Stage-1 router (serve-exact) and FP32 router
            float *d_cs_val = nullptr;
            CK(cudaMalloc(&d_cs_val, size_t(N_val) * NC * 4));
            std::vector<float> h_cs_cal(size_t(N_cal) * NC), h_cs_val(size_t(N_val) * NC);

            k_quant_ternary_1p_rows<<<NC, 256>>>(d_C, d_Cq, d_Cs, NC, rd);
            k_scale_rows_vec_f32<<<(size_t(NC) * rd + 255) / 256, 256>>>(d_Cq, d_Cs, d_Ceff, NC, rd);

            for (int r_mode = 0; r_mode < 2; ++r_mode) {
                const float* d_Cev = (r_mode == 0) ? d_Ceff : d_C;
                gemm_f32(M.cub, d_Zc_unit, d_Cev, d_lg, N_cal, NC, rd);
                k_add_bias_rows_f32<<<(size_t(N_cal) * NC + 255) / 256, 256>>>(d_lg, d_b, N_cal, NC);
                gemm_f32(M.cub, d_Zv_unit, d_Cev, d_cs_val, N_val, NC, rd);
                k_add_bias_rows_f32<<<(size_t(N_val) * NC + 255) / 256, 256>>>(d_cs_val, d_b, N_val, NC);
                CK(cudaMemcpy(h_cs_cal.data(), d_lg, size_t(N_cal) * NC * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_cs_val.data(), d_cs_val, size_t(N_val) * NC * 4, cudaMemcpyDeviceToHost));
                const char* rtag = (r_mode == 0) ? "TERN" : "FP32";

                for (int topk : {2, 4, 6, 8}) {
                    if (r_mode == 1 && topk != 4) continue; // FP32 check only at topk=4 to keep log concise
                    auto res = eval_csr_full(rep.lg_q->data(), h_lg_teacher.data(), *rep.q_arg,
                                             h_cs_cal.data(), h_cs_val.data(), cal_tgts, val_tgts,
                                             row_cell, cell_off, cell_rows, NC, topk);
                    double act_kib = res.avg_cands * double(row_B) / 1024.0;
                    printf("[B2] r=%3d wp=%d %-14s %-4s k=%d | cal_rec=%5.2f%% val_rec=%5.2f%% top1_rec=%5.2f%% pmass=%5.2f%% agree=%5.2f%% | hit_nll=%.4f f30=%.4f mix=%.4f | cands=%.0f act_B=%.1fKiB\n",
                           rd, rep.wp, sp.name.c_str(), rtag, topk,
                           res.cal_gt_rec, res.val_gt_rec, res.top1_rec, res.prob_mass, res.top1_agree,
                           res.hit_nll, res.val_nll_f30, res.val_nll_mix, res.avg_cands, act_kib);
                    if (r_mode == 0 && act_kib <= 66.0 && res.val_nll_mix < best_score) {
                        best_score = res.val_nll_mix;
                        char desc[256];
                        snprintf(desc, sizeof(desc), "roDim=%d wp=%d %s k=%d mix=%.4f top1_rec=%.2f%% pmass=%.2f%% act=%.1fKiB",
                                 rd, rep.wp, sp.name.c_str(), topk, res.val_nll_mix, res.top1_rec, res.prob_mass, act_kib);
                        best_csr_desc = desc;
                        save_rd = rd; save_NC = NC;
                        save_C.resize(size_t(NC) * rd); save_b.resize(NC);
                        CK(cudaMemcpy(save_C.data(), d_C, size_t(NC) * rd * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(save_b.data(), d_b, NC * 4, cudaMemcpyDeviceToHost));
                        save_P = *rep.P; save_W = *rep.W;
                        save_row_cell = row_cell; save_cell_off = cell_off; save_cell_rows = cell_rows;
                    }
                }
            }
            fflush(stdout);
            cudaFree(d_cs_val);
            cudaFree(d_C); cudaFree(d_Cq); cudaFree(d_Cs); cudaFree(d_Ceff); cudaFree(d_b);
            cudaFree(d_mC); cudaFree(d_vC); cudaFree(d_gC); cudaFree(d_mb); cudaFree(d_vb); cudaFree(d_gb);
            cudaFree(d_lg); cudaFree(d_dlg); cudaFree(d_qcell); cudaFree(d_pr); cudaFree(d_A); cudaFree(d_rc);
        }
        cudaFree(d_tlg); cudaFree(d_tpr);
        cudaFree(d_zc_sc); cudaFree(d_zv_sc);
        cudaFree(d_P); cudaFree(d_W); cudaFree(d_Zc); cudaFree(d_Zv); cudaFree(d_Zc_unit); cudaFree(d_Zv_unit);
    }

    if (save_rd > 0) {
        std::string sp = out_dir + "/tg0a2_best_readout.bin";
        std::ofstream ofs(sp, std::ios::binary);
        int32_t hdr[4] = {0x54473032, 1, save_rd, save_NC};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        std::vector<float> h_hbar_s(D), h_bv_s(V32);
        CK(cudaMemcpy(h_hbar_s.data(), d_hbar, D * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_bv_s.data(), d_bvocab, V32 * 4, cudaMemcpyDeviceToHost));
        ofs.write(reinterpret_cast<const char*>(h_hbar_s.data()), std::streamsize(h_hbar_s.size() * 4));
        ofs.write(reinterpret_cast<const char*>(h_bv_s.data()), std::streamsize(h_bv_s.size() * 4));
        ofs.write(reinterpret_cast<const char*>(save_P.data()), std::streamsize(save_P.size() * 4));
        ofs.write(reinterpret_cast<const char*>(save_W.data()), std::streamsize(save_W.size() * 4));
        ofs.write(reinterpret_cast<const char*>(save_C.data()), std::streamsize(save_C.size() * 4));
        ofs.write(reinterpret_cast<const char*>(save_b.data()), std::streamsize(save_b.size() * 4));
        ofs.write(reinterpret_cast<const char*>(save_row_cell.data()), std::streamsize(save_row_cell.size() * 4));
        ofs.write(reinterpret_cast<const char*>(save_cell_off.data()), std::streamsize(save_cell_off.size() * 4));
        ofs.write(reinterpret_cast<const char*>(save_cell_rows.data()), std::streamsize(save_cell_rows.size() * 4));
        printf("\n[B2-SAVE] BEST (<=66 KiB/tok, TERN): %s -> %s\n", best_csr_desc.c_str(), sp.c_str());
    }

    cudaFree(d_C12); cudaFree(d_Cm12); cudaFree(d_hbar); cudaFree(d_bvocab);
    cudaFree(d_Hcal_c); cudaFree(d_Hval_c); cudaFree(d_lg_val);
    cudaFree(d_Hcal); cudaFree(d_Hval); cudaFree(d_W32);
    cusolverDnDestroy(cs);
    printf("=== TG0A2_DONE ===\n");
    return 0;
}
