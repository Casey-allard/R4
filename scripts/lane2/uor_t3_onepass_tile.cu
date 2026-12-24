// T3: One-Pass Streaming Spherical-Harmonic Tiling Instead of Gradient
// Pure CUDA C++17 (Law 0 §4, Law 8: Zero Python).
// ZERO backprop, ZERO AdamW states! Uses closed-form Gauss-Newton readout target
// + streaming sufficient statistics + exact double-precision Cholesky solves
// + serving-matched INT4/INT5 activation quantization-aware tiling
// directly into the exact .uorlh2 (74.77 MiB, 113.65 KiB/tok) architecture.
//
// Modes:
//   --mode check-target   : Verify exact dh* oracle strictly drops val_nll
//   --mode tile-experts   : T3-B — One-pass 72,000-expert + top1 W_o/W_d + affine refit
//   --mode tile-full      : T3-A — Zero-gradient full-model one-pass tiling from scratch
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_t3_onepass_tile.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/t3-onepass-tile/uor_t3_onepass_tile

#define TG1_AS_LIB
#include "uor_tg1_uorlh_v2.cu"
#undef TG1_AS_LIB

#include <cusolverDn.h>
#include <functional>
#include <iomanip>

#define CS(x) do { cusolverStatus_t st_ = (x); if (st_ != CUSOLVER_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSOLVER err %d at %s:%d\n", int(st_), __FILE__, __LINE__); std::exit(1); } } while(0)

namespace t3 {

using namespace tg1;

// -----------------------------------------------------------------------------
// Row-Major GEMM Helpers (exact match to tg1::gemm_f32 conventions)
// -----------------------------------------------------------------------------
static inline void gemm_rm_nt(cublasHandle_t cub, const float* A, const float* B, float* C,
                              int M, int N, int K, float beta = 0.0f) {
    // C[M,N] = A[M,K] * B[N,K]^T + beta * C
    const float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, B, K, A, K, &beta, C, N));
}
static inline void gemm_rm_tn(cublasHandle_t cub, const float* A, const float* B, float* C,
                              int M, int K, int N, float beta = 0.0f) {
    // C[K,N] = A[M,K]^T * B[M,N] + beta * C
    const float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &one, B, N, A, K, &beta, C, N));
}
static inline void gemm_rm_nn(cublasHandle_t cub, const float* A, const float* B, float* C,
                              int M, int K, int N, float beta = 0.0f) {
    // C[M,N] = A[M,K] * B[K,N] + beta * C
    const float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &beta, C, N));
}

// -----------------------------------------------------------------------------
// Exact Host Double-Precision Cholesky Solver: (G + lam*I) X = Y
// G[n,n] symmetric row-major, Y[n,m] row-major -> X[n,m] row-major
// -----------------------------------------------------------------------------
static bool solve_ridge_chol_host(
    const double* G_in, const double* Y_in, double* X_out, int n, int m, double lam
) {
    std::vector<double> L(size_t(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = G_in[size_t(i) * n + j];
            if (i == j) s += lam;
            for (int k = 0; k < j; ++k) s -= L[size_t(i) * n + k] * L[size_t(j) * n + k];
            if (i == j) {
                if (s <= 1e-18 || !std::isfinite(s)) return false;
                L[size_t(i) * n + j] = std::sqrt(s);
            } else {
                L[size_t(i) * n + j] = s / L[size_t(j) * n + j];
            }
        }
    }
    // Forward & back substitution per RHS column (cache-friendly transposed work)
    std::vector<double> Z(size_t(n) * m, 0.0);
    for (int i = 0; i < n; ++i) {
        double d = 1.0 / L[size_t(i) * n + i];
        for (int c = 0; c < m; ++c) {
            double s = Y_in[size_t(i) * m + c];
            for (int k = 0; k < i; ++k) s -= L[size_t(i) * n + k] * Z[size_t(k) * m + c];
            Z[size_t(i) * m + c] = s * d;
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double d = 1.0 / L[size_t(i) * n + i];
        for (int c = 0; c < m; ++c) {
            double s = Z[size_t(i) * m + c];
            for (int k = i + 1; k < n; ++k) s -= L[size_t(k) * n + i] * X_out[size_t(k) * m + c];
            X_out[size_t(i) * m + c] = s * d;
        }
    }
    return true;
}

// Fast batched GPU 32x32 Cholesky solve for ALL 14,400 experts in parallel!
// One warp (32 threads) per expert, 0 stack frame, 0 spills.
__global__ void k_batched_chol32_solve(
    const float* A_all, const float* b_all, float* x_out, int n_exp, float rel_reg, float abs_reg
) {
    int e = blockIdx.x;
    int tid = threadIdx.x; // 0..31
    if (e >= n_exp || tid >= R_E) return;
    __shared__ float L[R_E][R_E + 1];
    __shared__ float rhs[R_E];
    const float* Ae = A_all + size_t(e) * R_E * R_E;
    float diag_sum = 0.0f;
    for (int r = 0; r < R_E; ++r) {
        float v = Ae[r * R_E + tid];
        L[r][tid] = v;
        if (r == tid) diag_sum += v;
    }
    rhs[tid] = b_all[size_t(e) * R_E + tid];
    __syncwarp();
    // Warp sum of diag
    float tr = L[tid][tid];
    for (int off = 16; off > 0; off >>= 1) tr += __shfl_xor_sync(0xffffffff, tr, off);
    float lam = rel_reg * (tr / float(R_E)) + abs_reg;
    L[tid][tid] += lam;
    __syncwarp();

    for (int j = 0; j < R_E; ++j) {
        if (tid == 0) {
            float s = L[j][j];
            for (int k = 0; k < j; ++k) s -= L[j][k] * L[j][k];
            L[j][j] = sqrtf(fmaxf(s, 1e-12f));
        }
        __syncwarp();
        float ljj_inv = 1.0f / L[j][j];
        if (tid > j) {
            float s = L[tid][j];
            for (int k = 0; k < j; ++k) s -= L[tid][k] * L[j][k];
            L[tid][j] = s * ljj_inv;
        }
        __syncwarp();
    }
    if (tid == 0) {
        for (int i = 0; i < R_E; ++i) {
            float s = rhs[i];
            for (int k = 0; k < i; ++k) s -= L[i][k] * rhs[k];
            rhs[i] = s / L[i][i];
        }
        for (int i = R_E - 1; i >= 0; --i) {
            float s = rhs[i];
            for (int k = i + 1; k < R_E; ++k) s -= L[k][i] * rhs[k];
            rhs[i] = s / L[i][i];
        }
    }
    __syncwarp();
    x_out[size_t(e) * R_E + tid] = rhs[tid];
}

// -----------------------------------------------------------------------------
// Serving-Matched Activation Quantizer (exact match to TG1-B qi_quant_act)
// -----------------------------------------------------------------------------
__global__ void k_t3_quant_act_deq(const float* X, float* Xq, int rows, int cols, int max_q, float rms_mult) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float* xqr = Xq + size_t(r) * cols;
    __shared__ float sm[256];
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) { float v = xr[c]; s2 += v * v; }
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(cols) + 1e-12f);
    float inv_step = rms_mult / rms;
    float step = rms / rms_mult;
    float mq = float(max_q);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float q = fmaxf(-mq, fminf(mq, nearbyintf(xr[c] * inv_step)));
        xqr[c] = q * step;
    }
}
__global__ void k_t3_quant_act_split_pk(const float* Z, float* Zq, int N, int max_q, float rms_mult) {
    int row = blockIdx.x, hid = blockIdx.y;
    if (row >= N || hid >= 2) return;
    int tid = threadIdx.x;
    const float* xr = Z + size_t(row) * R_PK + hid * R_PK2;
    float* xqr = Zq + size_t(row) * R_PK + hid * R_PK2;
    float v = (tid < R_PK2) ? xr[tid] : 0.0f;
    float s2 = v * v;
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffff, s2, off);
    __shared__ float sw[2];
    if ((tid & 31) == 0) sw[tid >> 5] = s2;
    __syncthreads();
    float rms = sqrtf((sw[0] + sw[1]) / float(R_PK2) + 1e-12f);
    float inv_step = rms_mult / rms;
    float step = rms / rms_mult;
    float mq = float(max_q);
    if (tid < R_PK2) xqr[tid] = fmaxf(-mq, fminf(mq, nearbyintf(v * inv_step))) * step;
}

static const float* maybe_qact(const float* X, float* Xq, int rows, int cols, int act_qat) {
    if (act_qat == 4) { k_t3_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 7, 3.0f); return Xq; }
    if (act_qat == 5) { k_t3_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 15, 5.0f); return Xq; }
    return X;
}
static const float* maybe_qact_pk(const float* Z, float* Zq, int N, int act_qat) {
    if (act_qat == 4) { k_t3_quant_act_split_pk<<<dim3(N, 2), 64>>>(Z, Zq, N, 7, 3.0f); return Zq; }
    if (act_qat == 5) { k_t3_quant_act_split_pk<<<dim3(N, 2), 64>>>(Z, Zq, N, 15, 5.0f); return Zq; }
    return Z;
}

// -----------------------------------------------------------------------------
// Fast FP32 KL+CE Target Difference & Loss Kernel (zero FP64 in V32 loop!)
// Writes diff[t, v] = p_tgt[t, v] - p_s[t, v] (0 if invalid), plus loss stats
// -----------------------------------------------------------------------------
__global__ void k_t3_target_diff_uord(
    float* logits, const int* tgt, const int* valid,
    const uint32_t* t_cids, const int16_t* t_q88, int topk,
    float kl_w, double* d_loss_sum, double* d_ce_sum, int* d_nvalid, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    float* lr = logits + size_t(t) * V32;
    if (!valid[t]) {
        for (int v = threadIdx.x; v < V32; v += blockDim.x) lr[v] = 0.0f;
        return;
    }
    __shared__ float sm[256];
    float mx = -1e30f;
    for (int v = threadIdx.x; v < V32; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    sm[threadIdx.x] = mx; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); __syncthreads(); }
    mx = sm[0];
    float se = 0.0f;
    for (int v = threadIdx.x; v < V32; v += blockDim.x) se += expf(lr[v] - mx);
    sm[threadIdx.x] = se; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float lse = mx + logf(fmaxf(sm[0], 1e-30f));

    __shared__ uint32_t cids[16];
    __shared__ float tprob[16];
    if (threadIdx.x == 0) {
        float tmx = -1e30f;
        for (int k = 0; k < topk; ++k) {
            cids[k] = t_cids[size_t(t) * topk + k];
            float lp = float(t_q88[size_t(t) * topk + k]) / 256.0f;
            tprob[k] = lp; if (lp > tmx) tmx = lp;
        }
        float tse = 0.0f;
        for (int k = 0; k < topk; ++k) tse += expf(tprob[k] - tmx);
        float inv_tse = 1.0f / fmaxf(tse, 1e-30f);
        double kl = 0.0;
        for (int k = 0; k < topk; ++k) {
            float pt = expf(tprob[k] - tmx) * inv_tse;
            tprob[k] = pt;
            if (pt > 1e-12f && cids[k] < V32)
                kl += double(pt) * (log(double(pt)) - (double(lr[cids[k]]) - double(lse)));
        }
        double ce = double(lse) - double(lr[tgt[t]]);
        if (d_loss_sum) atomicAdd(d_loss_sum, double(kl_w) * kl + double(1.0f - kl_w) * ce);
        if (d_ce_sum) atomicAdd(d_ce_sum, ce);
        if (d_nvalid) atomicAdd(d_nvalid, 1);
    }
    __syncthreads();
    for (int v = threadIdx.x; v < V32; v += blockDim.x) lr[v] = -expf(lr[v] - lse);
    __syncthreads();
    if (threadIdx.x == 0) {
        lr[tgt[t]] += (1.0f - kl_w);
        for (int k = 0; k < topk; ++k) if (cids[k] < V32) lr[cids[k]] += kl_w * tprob[k];
    }
}

// Scale dh_f*[t,d] -> dh_raw*[t,d] accounting for RMSNorm(h_raw) * ln_out * sc_out
__global__ void k_t3_scale_dh_to_raw(
    const float* dh_f, const float* h_raw, const float* ln_out, const float* sc_out,
    const int* valid, float* dh_raw, float scale, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    float* out = dh_raw + size_t(t) * D;
    if (valid && !valid[t]) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) out[d] = 0.0f;
        return;
    }
    const float* hr = h_raw + size_t(t) * D;
    __shared__ float sm[256];
    float s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s2 += hr[d] * hr[d];
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(D) + RMS_EPS);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float gain = ln_out[d] * sc_out[d];
        float ag = fabsf(gain);
        float inv_g = (ag > 0.1f) ? (gain / (gain * gain)) : ((gain >= 0.0f) ? 10.0f : -10.0f);
        float v = dh_f[size_t(t) * D + d] * rms * inv_g * scale;
        out[d] = fmaxf(-50.0f * rms, fminf(50.0f * rms, v));
    }
}

__global__ void k_t3_axpy(float* y, const float* x, float a, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
__global__ void k_t3_scale_copy(const float* src, float* dst, float a, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a * src[i];
}
__global__ void k_t3_add_scaled_target(const float* y_old, const float* dh, float* tgt, float eta, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) tgt[i] = y_old[i] + eta * dh[i];
}
__global__ void k_t3_sub(const float* a, const float* b, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}
// Causal chunk target pooling: dh_up[c] = mean of dh[t] over next chunk (c+1) within same sequence!
__global__ void k_t3_causal_chunk_target(const float* dh, const int* valid, float* dh_up, int T_up) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up) * D) return;
    int c = int(i / D), d = int(i % D);
    int c_in_seq = c % (512 / CHUNK_S);
    if (c_in_seq + 1 >= (512 / CHUNK_S)) { dh_up[i] = 0.0f; return; }
    int cn = c + 1;
    float s = 0.0f; int cnt = 0;
    for (int k = 0; k < CHUNK_S; ++k) {
        int t = cn * CHUNK_S + k;
        if (!valid || valid[t]) { s += dh[size_t(t) * D + d]; cnt++; }
    }
    dh_up[i] = (cnt > 0) ? (s / float(cnt)) : 0.0f;
}
__global__ void k_t3_pool_valid_up(const int* valid, int* valid_up, int T_up) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= T_up) return;
    int c_in_seq = c % (512 / CHUNK_S);
    if (c_in_seq + 1 >= (512 / CHUNK_S)) { valid_up[c] = 0; return; }
    int cn = c + 1, cnt = 0;
    for (int k = 0; k < CHUNK_S; ++k) if (!valid || valid[cn * CHUNK_S + k]) cnt++;
    valid_up[c] = (cnt > 0) ? 1 : 0;
}

// Accumulate per-cluster cross-covariance M_u[bi, r, d] += w_k * xn[t, d] * dz_sk[t, r]
__global__ void k_t3_accum_mu(
    const float* xn, const float* dz_sk, const int* idx_i, const float* slot_w,
    const int* valid, float* M_u, int N
) {
    int t = blockIdx.x, k = blockIdx.y;
    if (t >= N || k >= K_MOE) return;
    if (valid && !valid[t]) return;
    int slot = t * K_MOE + k;
    int bi = idx_i[slot];
    float wk = slot_w[slot];
    __shared__ float sd[R_E];
    if (threadIdx.x < R_E) sd[threadIdx.x] = wk * dz_sk[size_t(t) * R_E + threadIdx.x];
    __syncthreads();
    const float* xr = xn + size_t(t) * D;
    float* mu = M_u + size_t(bi) * R_E * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = xr[d];
        for (int r = 0; r < R_E; ++r) {
            float dv = sd[r];
            if (dv != 0.0f) atomicAdd(&mu[size_t(r) * D + d], dv * xv);
        }
    }
}

// Accumulate G_v[bj, r, s] += f[r]*f[s] and Y_v[bj, r, d] += f[r]*tgt[d]
// where f[r] = wk * ReLU(dot(xn_q, U[bi, r]))^2 * (use_alpha ? alpha[eid, r] : 1.0f)
__global__ void k_t3_accum_v_stats(
    const float* xn_q, const float* U, const float* alpha, const float* tgt,
    const int* idx_i, const int* idx_j, const float* slot_w, const int* valid,
    float* G_v, float* Y_v, int* cnt_bj, int use_alpha, int N
) {
    int t = blockIdx.x, k = blockIdx.y;
    if (t >= N || k >= K_MOE) return;
    if (valid && !valid[t]) return;
    int tid = threadIdx.x;
    int slot = t * K_MOE + k;
    int bi = idx_i[slot], bj = idx_j[slot];
    int eid = bi * N_2I + bj;
    float wk = slot_w[slot];

    __shared__ float sx[D];
    __shared__ float sf[R_E];
    const float* xr = xn_q + size_t(t) * D;
    for (int d = tid; d < D; d += 256) sx[d] = xr[d];
    __syncthreads();

    int r = tid >> 3, sub = tid & 7;
    const float* ur = U + (size_t(bi) * R_E + r) * D;
    float acc = 0.0f;
    for (int d = sub; d < D; d += 8) acc += ur[d] * sx[d];
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub == 0) {
        float h = (acc > 0.0f) ? (acc * acc) : 0.0f;
        float al = use_alpha ? alpha[size_t(eid) * R_E + r] : 1.0f;
        sf[r] = wk * h * al;
    }
    __syncthreads();
    if (tid == 0 && cnt_bj) atomicAdd(&cnt_bj[bj], 1);

    // G_v[bj][rr][cc] (32x32 = 1024 floats, 256 threads -> 4 floats/thread)
    float* gv = G_v + size_t(bj) * R_E * R_E;
    for (int idx = tid; idx < R_E * R_E; idx += 256) {
        int rr = idx >> 5, cc = idx & 31;
        float val = sf[rr] * sf[cc];
        if (val != 0.0f) atomicAdd(&gv[idx], val);
    }
    // Y_v[bj][rr][d]
    const float* tr = tgt + size_t(t) * D;
    float* yv = Y_v + size_t(bj) * R_E * D;
    for (int d = tid; d < D; d += 256) {
        float tv = tr[d];
        for (int rr = 0; rr < R_E; ++rr) {
            float fv = sf[rr];
            if (fv != 0.0f) atomicAdd(&yv[size_t(rr) * D + d], fv * tv);
        }
    }
}

// Precompute Gram_V[bj][r, s] = dot(V[bj, r], V[bj, s]) for all 120 bj
__global__ void k_t3_compute_gram_v_fast(const float* V, float* Gram_V) {
    int bj = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    if (bj >= N_2I || r >= R_E) return;
    __shared__ float vr[D];
    const float* base = V + size_t(bj) * R_E * D;
    for (int d = tid; d < D; d += 256) vr[d] = base[size_t(r) * D + d];
    __syncthreads();
    int s = tid >> 3, sub = tid & 7;
    const float* vs = base + size_t(s) * D;
    float acc = 0.0f;
    for (int d = sub; d < D; d += 8) acc += vr[d] * vs[d];
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub == 0) Gram_V[(size_t(bj) * R_E + r) * R_E + s] = acc;
}

// Accumulate full 32x32 normal equations for ALL 14,400 experts simultaneously!
__global__ void k_t3_accum_alpha_stats(
    const float* xn_q, const float* U, const float* V, const float* Gram_V,
    const float* tgt, const int* idx_i, const int* idx_j, const float* slot_w,
    const int* valid, float* A_al, float* b_al, int* cnt_eid, int N
) {
    int t = blockIdx.x, k = blockIdx.y;
    if (t >= N || k >= K_MOE) return;
    if (valid && !valid[t]) return;
    int tid = threadIdx.x;
    int slot = t * K_MOE + k;
    int bi = idx_i[slot], bj = idx_j[slot];
    int eid = bi * N_2I + bj;
    float wk = slot_w[slot];

    __shared__ float sx[D];
    __shared__ float st[D];
    __shared__ float sf[R_E];
    const float* xr = xn_q + size_t(t) * D;
    const float* tr = tgt + size_t(t) * D;
    for (int d = tid; d < D; d += 256) { sx[d] = xr[d]; st[d] = tr[d]; }
    __syncthreads();

    int r = tid >> 3, sub = tid & 7;
    const float* ur = U + (size_t(bi) * R_E + r) * D;
    float acc_u = 0.0f;
    for (int d = sub; d < D; d += 8) acc_u += ur[d] * sx[d];
    acc_u += __shfl_down_sync(0xffffffff, acc_u, 4);
    acc_u += __shfl_down_sync(0xffffffff, acc_u, 2);
    acc_u += __shfl_down_sync(0xffffffff, acc_u, 1);
    float fv_r = 0.0f;
    if (sub == 0) {
        fv_r = wk * ((acc_u > 0.0f) ? (acc_u * acc_u) : 0.0f);
        sf[r] = fv_r;
    }
    __syncthreads();
    if (tid == 0 && cnt_eid) atomicAdd(&cnt_eid[eid], 1);

    // b_al[eid][r] += sf[r] * dot(V[bj, r], tgt)
    const float* vr = V + (size_t(bj) * R_E + r) * D;
    float acc_v = 0.0f;
    for (int d = sub; d < D; d += 8) acc_v += vr[d] * st[d];
    acc_v += __shfl_down_sync(0xffffffff, acc_v, 4);
    acc_v += __shfl_down_sync(0xffffffff, acc_v, 2);
    acc_v += __shfl_down_sync(0xffffffff, acc_v, 1);
    if (sub == 0) {
        float bv = sf[r] * acc_v;
        if (bv != 0.0f) atomicAdd(&b_al[size_t(eid) * R_E + r], bv);
    }

    // A_al[eid][rr, cc] += sf[rr] * sf[cc] * Gram_V[bj][rr, cc]
    const float* gv = Gram_V + size_t(bj) * R_E * R_E;
    float* ae = A_al + size_t(eid) * R_E * R_E;
    for (int idx = tid; idx < R_E * R_E; idx += 256) {
        int rr = idx >> 5, cc = idx & 31;
        float val = sf[rr] * sf[cc] * gv[idx];
        if (val != 0.0f) atomicAdd(&ae[idx], val);
    }
}

// Compute dot sums for scalar step fitting: num = sum(valid * dy * dh), den = sum(valid * dy * dy)
__global__ void k_t3_dot2_masked(
    const float* dy, const float* dh, const int* valid, double* out_num, double* out_den, int N
) {
    double an = 0.0, ad = 0.0;
    size_t tot = size_t(N) * D;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += size_t(gridDim.x) * blockDim.x) {
        int t = int(i / D);
        if (valid && !valid[t]) continue;
        double yv = double(dy[i]), hv = double(dh[i]);
        an += yv * hv;
        ad += yv * yv;
    }
    __shared__ double sn[256], sd[256];
    sn[threadIdx.x] = an; sd[threadIdx.x] = ad; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) { sn[threadIdx.x] += sn[threadIdx.x + s]; sd[threadIdx.x] += sd[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(out_num, sn[0]); atomicAdd(out_den, sd[0]); }
}

// Accumulate per-dim affine stats for sc_out, b_out refit: y_target = h_final + eta * dh_f
__global__ void k_t3_affine_stats(
    const float* h_norm, const float* h_target, const int* valid,
    double* sx, double* sx2, double* sy, double* sxy, int* cnt, int T
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    double ax = 0, ax2 = 0, ay = 0, axy = 0; int c = 0;
    for (int t = 0; t < T; ++t) {
        if (valid && !valid[t]) continue;
        double x = double(h_norm[size_t(t) * D + d]);
        double y = double(h_target[size_t(t) * D + d]);
        ax += x; ax2 += x * x; ay += y; axy += x * y; c++;
    }
    atomicAdd(&sx[d], ax); atomicAdd(&sx2[d], ax2);
    atomicAdd(&sy[d], ay); atomicAdd(&sxy[d], axy);
    if (d == 0) atomicAdd(cnt, c);
}

// Zero-bias masked copy for Gram accumulation (mask invalid tokens)
__global__ void k_t3_mask_rows(float* X, const int* valid, int N, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * cols) return;
    int t = int(i / cols);
    if (!valid[t]) X[i] = 0.0f;
}

// Row-wise normalize (for spherical k-means centroids / orthogonal sketch)
__global__ void k_t3_norm_rows(float* W, int rows, int cols) {
    int r = blockIdx.x; if (r >= rows) return;
    float* wr = W + size_t(r) * cols;
    __shared__ float sm[256];
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s2 += wr[c] * wr[c];
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float inv = (sm[0] > 1e-12f) ? rsqrtf(sm[0]) : 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) wr[c] *= inv;
}

// -----------------------------------------------------------------------------
// Precomputed Exact Readout Gauss-Newton Target Operator
// -----------------------------------------------------------------------------
struct ReadoutTargetOp {
    float* d_Hz_inv = nullptr;    // [RO_DIM, RO_DIM] symmetric
    float* d_P_pinv_t = nullptr;  // [RO_DIM, D] row-major so dh_f[T,D] = dz[T,512] * d_P_pinv_t[512,2048]
    float* d_sketch = nullptr;    // [RO_DIM, R_E] fixed orthogonal sketch for U cross-cov

    void build(const FrozenAssets& fa, cublasHandle_t cub) {
        printf("[T3] Building exact Readout Gauss-Newton operator (H_z^-1, P_ro^+, Omega)...\n");
        // 1. H_z = (1/V) W_ro_2p^T W_ro_2p + mu_z * I
        float *d_G = nullptr;
        CK(cudaMalloc(&d_G, size_t(RO_DIM) * RO_DIM * 4));
        gemm_rm_tn(cub, fa.d_W_ro_2p, fa.d_W_ro_2p, d_G, V32, RO_DIM, RO_DIM, 0.0f);
        std::vector<float> hG_f(size_t(RO_DIM) * RO_DIM);
        CK(cudaMemcpy(hG_f.data(), d_G, hG_f.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> hG(size_t(RO_DIM) * RO_DIM), hI(size_t(RO_DIM) * RO_DIM, 0.0), hInv(size_t(RO_DIM) * RO_DIM, 0.0);
        double tr = 0.0;
        for (int i = 0; i < RO_DIM; ++i) {
            for (int j = 0; j < RO_DIM; ++j) hG[size_t(i)*RO_DIM + j] = double(hG_f[size_t(i)*RO_DIM + j]) / double(V32);
            tr += hG[size_t(i)*RO_DIM + i];
            hI[size_t(i)*RO_DIM + i] = 1.0;
        }
        double mu_z = 0.20 * (tr / double(RO_DIM));
        if (!solve_ridge_chol_host(hG.data(), hI.data(), hInv.data(), RO_DIM, RO_DIM, mu_z))
            throw std::runtime_error("H_z Cholesky failed");
        // Unit self-check on host Cholesky solver
        double max_res = 0.0, norm_y = 0.0;
        for (int i = 0; i < RO_DIM; ++i) {
            for (int j = 0; j < 8; ++j) {
                double s = 0.0;
                for (int k = 0; k < RO_DIM; ++k) {
                    double gik = hG[size_t(i)*RO_DIM + k] + (i == k ? mu_z : 0.0);
                    s += gik * hInv[size_t(k)*RO_DIM + j];
                }
                double diff = s - hI[size_t(i)*RO_DIM + j];
                max_res += diff * diff;
                norm_y += hI[size_t(i)*RO_DIM + j] * hI[size_t(i)*RO_DIM + j];
            }
        }
        double rel_host = std::sqrt(max_res / std::max(1e-30, norm_y));
        printf("  [SELF-CHECK] host Cholesky (512x512 H_z^-1): rel_res=%.3e mu_z=%.4e\n", rel_host, mu_z);
        if (rel_host > 1e-4) throw std::runtime_error("host Cholesky self-check failed");
        std::vector<float> hInv_f(hInv.size());
        for (size_t i = 0; i < hInv.size(); ++i) hInv_f[i] = float(hInv[i]);
        CK(cudaMalloc(&d_Hz_inv, hInv_f.size() * 4));
        CK(cudaMemcpy(d_Hz_inv, hInv_f.data(), hInv_f.size() * 4, cudaMemcpyHostToDevice));

        // 2. P_ro^+ = P_ro^T (P_ro P_ro^T + mu_p I)^-1 -> store (P_ro^+)^T = (P_ro P_ro^T + mu_p I)^-1 P_ro [512, 2048]
        gemm_rm_nt(cub, fa.d_P_ro_2p, fa.d_P_ro_2p, d_G, RO_DIM, RO_DIM, D, 0.0f);
        CK(cudaMemcpy(hG_f.data(), d_G, hG_f.size() * 4, cudaMemcpyDeviceToHost));
        double trp = 0.0;
        for (int i = 0; i < RO_DIM; ++i) {
            for (int j = 0; j < RO_DIM; ++j) hG[size_t(i)*RO_DIM + j] = double(hG_f[size_t(i)*RO_DIM + j]);
            trp += hG[size_t(i)*RO_DIM + i];
        }
        double mu_p = 0.01 * (trp / double(RO_DIM));
        std::vector<double> hPinv(size_t(RO_DIM) * RO_DIM, 0.0);
        if (!solve_ridge_chol_host(hG.data(), hI.data(), hPinv.data(), RO_DIM, RO_DIM, mu_p))
            throw std::runtime_error("P_ro P_ro^T Cholesky failed");
        std::vector<float> hPinv_f(hPinv.size());
        for (size_t i = 0; i < hPinv.size(); ++i) hPinv_f[i] = float(hPinv[i]);
        CK(cudaMemcpy(d_G, hPinv_f.data(), hPinv_f.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_P_pinv_t, size_t(RO_DIM) * D * 4));
        gemm_rm_nn(cub, d_G, fa.d_P_ro_2p, d_P_pinv_t, RO_DIM, RO_DIM, D, 0.0f);
        cudaFree(d_G);

        // Self-check GPU batched 32x32 Cholesky solver
        {
            std::vector<float> tA(R_E * R_E, 0.0f), tb(R_E, 0.0f), tx(R_E, 0.0f);
            for (int i = 0; i < R_E; ++i) {
                tb[i] = float((i % 7) - 3) * 0.25f + 0.1f;
                for (int j = 0; j < R_E; ++j) {
                    float v = (i == j) ? 4.0f : 0.15f / (1.0f + float(std::abs(i - j)));
                    tA[i * R_E + j] = v;
                }
            }
            float *dA, *db, *dx;
            CK(cudaMalloc(&dA, R_E*R_E*4)); CK(cudaMalloc(&db, R_E*4)); CK(cudaMalloc(&dx, R_E*4));
            CK(cudaMemcpy(dA, tA.data(), R_E*R_E*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(db, tb.data(), R_E*4, cudaMemcpyHostToDevice));
            k_batched_chol32_solve<<<1, 32>>>(dA, db, dx, 1, 0.0f, 0.0f);
            CK(cudaMemcpy(tx.data(), dx, R_E*4, cudaMemcpyDeviceToHost));
            double re = 0.0, rb = 0.0;
            for (int i = 0; i < R_E; ++i) {
                double s = 0.0; for (int j = 0; j < R_E; ++j) s += double(tA[i*R_E+j]) * double(tx[j]);
                double d = s - double(tb[i]); re += d * d; rb += double(tb[i]) * double(tb[i]);
            }
            double rel_gpu = std::sqrt(re / std::max(1e-30, rb));
            printf("  [SELF-CHECK] GPU batched chol32: rel_res=%.3e\n", rel_gpu);
            if (rel_gpu > 1e-4) throw std::runtime_error("GPU chol32 self-check failed");
            cudaFree(dA); cudaFree(db); cudaFree(dx);
        }

        // 3. Fixed orthogonal sketch [512, 32] via Gram-Schmidt
        std::vector<float> sk(size_t(RO_DIM) * R_E);
        uint64_t rng = 0x733A2026ULL;
        for (int r = 0; r < R_E; ++r) {
            for (int i = 0; i < RO_DIM; ++i) {
                float u1 = std::max(1e-6f, float(splitmix64(rng) & 0xFFFFFFu) / 16777216.0f);
                float u2 = float(splitmix64(rng) & 0xFFFFFFu) / 16777216.0f;
                sk[size_t(i) * R_E + r] = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
            }
            for (int p = 0; p < r; ++p) {
                double dot = 0.0;
                for (int i = 0; i < RO_DIM; ++i) dot += double(sk[size_t(i)*R_E+r]) * double(sk[size_t(i)*R_E+p]);
                for (int i = 0; i < RO_DIM; ++i) sk[size_t(i)*R_E+r] -= float(dot) * sk[size_t(i)*R_E+p];
            }
            double n2 = 0.0;
            for (int i = 0; i < RO_DIM; ++i) n2 += double(sk[size_t(i)*R_E+r]) * double(sk[size_t(i)*R_E+r]);
            float inv = 1.0f / float(std::sqrt(std::max(1e-12, n2)));
            for (int i = 0; i < RO_DIM; ++i) sk[size_t(i)*R_E+r] *= inv;
        }
        CK(cudaMalloc(&d_sketch, sk.size() * 4));
        CK(cudaMemcpy(d_sketch, sk.data(), sk.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
    }
};

// -----------------------------------------------------------------------------
// Lean Forward-Only Workspace (Peak VRAM ~3 GiB at B=16, S=512, T=8192!)
// -----------------------------------------------------------------------------
struct FwdBA {
    float *xn = nullptr, *ir1 = nullptr, *Q = nullptr, *K = nullptr, *V = nullptr;
    float *R_hist = nullptr, *inv_n_hist = nullptr, *Qr = nullptr, *Kr = nullptr;
    float *c_eff = nullptr, *qg = nullptr, *kg = nullptr;
    uint8_t *qi = nullptr, *ki = nullptr;
    float *s3_o = nullptr, *v11_o = nullptr, *comb_o = nullptr, *ao = nullptr, *x_mid = nullptr;
    float *xn2 = nullptr, *ir2 = nullptr, *fg = nullptr, *fu = nullptr, *fh = nullptr, *fd = nullptr, *out = nullptr;
    float *x_in_cl = nullptr, *cl_logits = nullptr, *cl_g = nullptr, *y_blk_unrot = nullptr;
    int* cl_f = nullptr;
};
struct FwdMA {
    float *xn = nullptr, *ir = nullptr, *z = nullptr, *s1 = nullptr, *s2 = nullptr;
    int *idx_i = nullptr, *idx_j = nullptr;
    float *slot_w = nullptr, *hpre = nullptr, *hact = nullptr, *yslots = nullptr, *pre_moe = nullptr, *out = nullptr;
};
struct T3WS {
    int max_T = 0, max_Tup = 0;
    float *emb = nullptr, *h_up_pool = nullptr, *h_up_cur[N_UP_M + 1] = {}, *h_inj = nullptr;
    float *h_norm = nullptr, *ir_out = nullptr, *h_final = nullptr, *hc = nullptr, *Z = nullptr, *logits = nullptr;
    float *act_q = nullptr, *gz = nullptr, *dz = nullptr, *dz_sk = nullptr, *dh_f = nullptr, *dh_raw = nullptr, *dh_up = nullptr;
    float *tmp_d = nullptr, *tmp_d2 = nullptr;
    double *d_loss = nullptr, *d_ce = nullptr, *d_num = nullptr, *d_den = nullptr;
    int *d_nv = nullptr, *d_valid_up = nullptr;
    FwdBA ba;     // reusable single block workspace (we stream sequentially!)
    FwdMA ma;     // reusable single MoE workspace
    void alloc_ba(FwdBA& b, int T) {
        CK(cudaMalloc(&b.xn, size_t(T)*D*4)); CK(cudaMalloc(&b.ir1, T*4));
        CK(cudaMalloc(&b.Q, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.K, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.V, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&b.R_hist, size_t(T)*H_S3*4*4)); CK(cudaMalloc(&b.inv_n_hist, size_t(T)*H_S3*4));
        CK(cudaMalloc(&b.Qr, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.Kr, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&b.c_eff, H_S3*9*4));
        CK(cudaMalloc(&b.qi, size_t(T)*H_S3*NB_H)); CK(cudaMalloc(&b.ki, size_t(T)*H_S3*NB_H));
        CK(cudaMalloc(&b.qg, size_t(T)*H_S3*NB_H*4)); CK(cudaMalloc(&b.kg, size_t(T)*H_S3*NB_H*4));
        CK(cudaMalloc(&b.s3_o, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.v11_o, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&b.comb_o, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.ao, size_t(T)*D*4));
        CK(cudaMalloc(&b.x_mid, size_t(T)*D*4)); CK(cudaMalloc(&b.xn2, size_t(T)*D*4)); CK(cudaMalloc(&b.ir2, T*4));
        CK(cudaMalloc(&b.fg, size_t(T)*S_INTER*4)); CK(cudaMalloc(&b.fu, size_t(T)*S_INTER*4));
        CK(cudaMalloc(&b.fh, size_t(T)*S_INTER*4)); CK(cudaMalloc(&b.fd, size_t(T)*D*4));
        CK(cudaMalloc(&b.out, size_t(T)*D*4)); CK(cudaMalloc(&b.x_in_cl, size_t(T)*D*4));
        CK(cudaMalloc(&b.cl_logits, size_t(T)*N_CL*4)); CK(cudaMalloc(&b.cl_g, T*4));
        CK(cudaMalloc(&b.cl_f, T*4)); CK(cudaMalloc(&b.y_blk_unrot, size_t(T)*D*4));
    }
    void alloc_ma(FwdMA& m, int N) {
        CK(cudaMalloc(&m.xn, size_t(N)*D*4)); CK(cudaMalloc(&m.ir, N*4));
        CK(cudaMalloc(&m.z, size_t(N)*R_PK*4));
        CK(cudaMalloc(&m.s1, size_t(N)*N_2I*4)); CK(cudaMalloc(&m.s2, size_t(N)*N_2I*4));
        CK(cudaMalloc(&m.idx_i, size_t(N)*K_MOE*4)); CK(cudaMalloc(&m.idx_j, size_t(N)*K_MOE*4));
        CK(cudaMalloc(&m.slot_w, size_t(N)*K_MOE*4));
        CK(cudaMalloc(&m.hpre, size_t(N)*K_MOE*R_E*4)); CK(cudaMalloc(&m.hact, size_t(N)*K_MOE*R_E*4));
        CK(cudaMalloc(&m.yslots, size_t(N)*K_MOE*D*4));
        CK(cudaMalloc(&m.pre_moe, size_t(N)*D*4)); CK(cudaMalloc(&m.out, size_t(N)*D*4));
    }
    void alloc(int T) {
        max_T = T; max_Tup = T / CHUNK_S;
        CK(cudaMalloc(&emb, size_t(T)*D*4)); CK(cudaMalloc(&h_up_pool, size_t(max_Tup)*D*4));
        for (int m = 0; m <= N_UP_M; ++m) CK(cudaMalloc(&h_up_cur[m], size_t(max_Tup)*D*4));
        CK(cudaMalloc(&h_inj, size_t(T)*D*4)); CK(cudaMalloc(&h_norm, size_t(T)*D*4));
        CK(cudaMalloc(&ir_out, T*4)); CK(cudaMalloc(&h_final, size_t(T)*D*4));
        CK(cudaMalloc(&hc, size_t(T)*D*4)); CK(cudaMalloc(&Z, size_t(T)*RO_DIM*4));
        CK(cudaMalloc(&logits, size_t(T)*V32*4));
        CK(cudaMalloc(&act_q, size_t(T)*D*4));
        CK(cudaMalloc(&gz, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&dz, size_t(T)*RO_DIM*4));
        CK(cudaMalloc(&dz_sk, size_t(T)*R_E*4));
        CK(cudaMalloc(&dh_f, size_t(T)*D*4)); CK(cudaMalloc(&dh_raw, size_t(T)*D*4));
        CK(cudaMalloc(&dh_up, size_t(max_Tup)*D*4));
        CK(cudaMalloc(&tmp_d, size_t(T)*D*4)); CK(cudaMalloc(&tmp_d2, size_t(T)*D*4));
        CK(cudaMalloc(&d_loss, 8)); CK(cudaMalloc(&d_ce, 8));
        CK(cudaMalloc(&d_num, 8)); CK(cudaMalloc(&d_den, 8));
        CK(cudaMalloc(&d_nv, 4)); CK(cudaMalloc(&d_valid_up, max_Tup*4));
        alloc_ba(ba, T);
        alloc_ma(ma, T);
    }
};

// Cache 1P weights once instead of quantizing on every batch!
static void cache_all_1p(TG1Model& M) {
    for (auto& p : M.all_p) {
        if (p.is_q) k_quant_1p_rows_deq<<<p.rows, 256>>>(p.w, p.wq, p.rows, p.cols);
    }
}
static inline const float* w_cached(const ParamT* p, bool use_1p) {
    return (use_1p && p->is_q) ? p->wq : p->w;
}

static void fwd_block_qact(
    cublasHandle_t cub, const BlockParams& bp, FwdBA& ba, float* act_q,
    const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    bool use_1p, int act_qat, int l_max = 8, bool use_rotor = true
) {
    k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, ba.xn, ba.ir1, T, D, RMS_EPS);
    const float* xnq = maybe_qact(ba.xn, act_q, T, D, act_qat);
    gemm_f32(cub, xnq, w_cached(bp.wq, use_1p), ba.Q, T, R_ATTN, D);
    gemm_f32(cub, xnq, w_cached(bp.wk, use_1p), ba.K, T, R_ATTN, D);
    gemm_f32(cub, xnq, w_cached(bp.wv, use_1p), ba.V, T, R_ATTN, D);
    const float* q_use = ba.Q; const float* k_use = ba.K;
    if (use_rotor) {
        k_rotor_kuramoto_fwd<<<n_seqs, H_S3>>>(bp.omega->w, bp.kura_k->w, d_soff, d_slen, ba.R_hist, ba.inv_n_hist, n_seqs);
        size_t nb_all = size_t(T) * H_S3 * NB_H;
        k_rotor_apply_fwd<<<(nb_all + 255) / 256, 256>>>(ba.Q, ba.R_hist, ba.Qr, T);
        k_rotor_apply_fwd<<<(nb_all + 255) / 256, 256>>>(ba.K, ba.R_hist, ba.Kr, T);
        q_use = ba.Qr; k_use = ba.Kr;
    }
    k_s3_gains_to_class<<<H_S3, 9>>>(bp.g_s3->w, ba.c_eff, l_max);
    k_encode_2i<<<(size_t(T)*H_S3*NB_H + 255)/256, 256>>>(q_use, ba.qi, ba.qg, T, R_ATTN, 0);
    k_encode_2i<<<(size_t(T)*H_S3*NB_H + 255)/256, 256>>>(k_use, ba.ki, ba.kg, T, R_ATTN, 0);
    k_s3_fwd<<<dim3(T, H_S3), 64>>>(ba.qi, ba.qg, ba.ki, ba.kg, ba.V, ba.c_eff, d_sid, ba.s3_o, nullptr, nullptr, nullptr, T);
    k_v11f_fwd<<<dim3(n_seqs, H_S3), HD>>>(q_use, k_use, ba.V, bp.g_v11f->w, d_soff, d_slen, ba.v11_o, nullptr, n_seqs);
    k_add<<<(size_t(T)*R_ATTN + 255)/256, 256>>>(ba.s3_o, ba.v11_o, ba.comb_o, size_t(T)*R_ATTN);
    const float* coq = maybe_qact(ba.comb_o, act_q, T, R_ATTN, act_qat);
    gemm_f32(cub, coq, w_cached(bp.wo, use_1p), ba.ao, T, D, R_ATTN);
    k_add<<<(size_t(T)*D + 255)/256, 256>>>(d_in, ba.ao, ba.x_mid, size_t(T)*D);
    k_rmsnorm_fwd<<<T, 256>>>(ba.x_mid, bp.ln2->w, ba.xn2, ba.ir2, T, D, RMS_EPS);
    const float* xn2q = maybe_qact(ba.xn2, act_q, T, D, act_qat);
    gemm_f32(cub, xn2q, w_cached(bp.wg, use_1p), ba.fg, T, S_INTER, D);
    gemm_f32(cub, xn2q, w_cached(bp.wu, use_1p), ba.fu, T, S_INTER, D);
    k_relu2_gate_fwd<<<(size_t(T)*S_INTER + 255)/256, 256>>>(ba.fg, ba.fu, ba.fh, size_t(T)*S_INTER);
    const float* fhq = maybe_qact(ba.fh, act_q, T, S_INTER, act_qat);
    gemm_f32(cub, fhq, w_cached(bp.wd, use_1p), ba.fd, T, D, S_INTER);
    k_add<<<(size_t(T)*D + 255)/256, 256>>>(ba.x_mid, ba.fd, ba.out, size_t(T)*D);
}

static void fwd_moe_qact(
    cublasHandle_t cub, const Moe2I2IParams& mp, FwdMA& ma, float* act_q,
    const float* d_in, int N, bool use_1p, int act_qat
) {
    k_rmsnorm_fwd<<<N, 256>>>(d_in, mp.ln->w, ma.xn, ma.ir, N, D, RMS_EPS);
    const float* xnq = maybe_qact(ma.xn, act_q, N, D, act_qat);
    gemm_f32(cub, xnq, w_cached(mp.P, use_1p), ma.z, N, R_PK, D);
    // Use tmp zq slice without clobbering xnq (since xnq is needed by k_moe_2i2i_fwd)
    float* zq_ptr = ma.z;
    if (act_qat > 0) {
        // Temporarily stash quantized z into ma.pre_moe (size N*D >= N*R_PK)
        maybe_qact_pk(ma.z, ma.pre_moe, N, act_qat);
        zq_ptr = ma.pre_moe;
    }
    gemm_strided_split_pk(cub, zq_ptr, w_cached(mp.K1, use_1p), w_cached(mp.K2, use_1p), ma.s1, ma.s2, N);
    k_pk_2i2i_route_fwd<<<N, 1>>>(ma.s1, ma.s2, mp.d_b1, mp.d_b2, ma.idx_i, ma.idx_j, ma.slot_w, nullptr, nullptr, N, 0);
    k_moe_2i2i_fwd<<<dim3(N, K_MOE), 256>>>(xnq, w_cached(mp.U, use_1p), w_cached(mp.V, use_1p), mp.alpha->w,
                                            ma.idx_i, ma.idx_j, ma.slot_w, ma.hpre, ma.hact, ma.yslots, N);
    k_moe_sum_gate_fwd<<<(size_t(N)*D + 255)/256, 256>>>(d_in, ma.yslots, mp.gate_sc->w, ma.out, N, D);
}

static void fwd_readout_qact(
    cublasHandle_t cub, const TG1Model& M, const FrozenAssets& fa, T3WS& W,
    const float* h_raw, int T, int act_qat
) {
    k_rmsnorm_fwd<<<T, 256>>>(h_raw, M.ln_out->w, W.h_norm, W.ir_out, T, D, RMS_EPS);
    k_affine_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, T, D);
    k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.h_final, fa.d_hbar, W.hc, T, D);
    const float* hcq = maybe_qact(W.hc, W.act_q, T, D, act_qat);
    gemm_f32(cub, hcq, fa.d_P_ro_2p, W.Z, T, RO_DIM, D);
    const float* zq = maybe_qact(W.Z, W.act_q, T, RO_DIM, act_qat);
    gemm_f32(cub, zq, fa.d_W_ro_2p, W.logits, T, V32, RO_DIM);
    k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.logits, fa.d_bvocab, T, V32);
}

// Run full forward through up to stop_stage (returns pointer to activation at stop_stage):
//   0: emb, 1: after bot, 2: after Upper-R4 (h_up_cur[4]), 3: after top0, 4: after moe[4], 5: after top1
static void fwd_full_to_top(
    const TG1Model& M, const FrozenAssets& fa, T3WS& W, const SeqMeta& sm,
    const int* d_toks, bool use_1p, int act_qat, float* out_h_raw, int expected_T = -1
) {
    int T = sm.T, T_up = sm.T_up;
    if (expected_T > 0 && T != expected_T) {
        fprintf(stderr, "FATAL: fwd_full_to_top sm.T=%d != expected_T=%d\n", T, expected_T);
        std::exit(2);
    }
    k_embed_gather_f32<<<(size_t(T)*D + 255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, T, D);
    fwd_block_qact(M.cub, M.blk[0], W.ba, W.act_q, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, use_1p, act_qat);
    CK(cudaMemcpy(W.tmp_d, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice)); // save bot_out

    k_chunk_pool_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.tmp_d, W.h_up_pool, T_up, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < N_UP_M; ++m) {
        const float* huq = maybe_qact(W.h_up_cur[m], W.act_q, T_up, D, act_qat);
        gemm_f32(M.cub, huq, w_cached(M.clr[m].W_cl, use_1p), W.ba.cl_logits, T_up, N_CL, D);
        k_cl06_route_fwd<<<T_up, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_up, 0);
        k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba.cl_f, W.ba.x_in_cl, T_up, D, 0);
        fwd_block_qact(M.cub, M.blk[1 + (m & 1)], W.ba, W.act_q, W.ba.x_in_cl, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, use_1p, act_qat);
        k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba.out, W.ba.cl_f, W.ba.y_blk_unrot, T_up, D, 1);
        k_cl06_blend_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba.y_blk_unrot, W.ba.cl_g, W.ma.pre_moe, T_up, D);
        fwd_moe_qact(M.cub, M.moe[m], W.ma, W.act_q, W.ma.pre_moe, T_up, use_1p, act_qat);
        CK(cudaMemcpy(W.h_up_cur[m + 1], W.ma.out, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    }
    k_causal_inject_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, use_1p, act_qat);
    CK(cudaMemcpy(W.tmp_d2, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice)); // top0_out
    fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T, use_1p, act_qat);
    fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.ma.out, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, use_1p, act_qat);
    CK(cudaMemcpy(out_h_raw, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
}

static void compute_target_dh(
    const TG1Model& M, const FrozenAssets& fa, const ReadoutTargetOp& rop, T3WS& W,
    const float* h_raw, const int* d_tgt, const int* d_valid,
    const uint32_t* d_cids, const int16_t* d_q88, int T, int act_qat, float kl_w = 0.8f,
    double* out_loss_sum = nullptr, double* out_ce_sum = nullptr, int* out_nv = nullptr
) {
    fwd_readout_qact(M.cub, M, fa, W, h_raw, T, act_qat);
    CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_nv, 0, 4));
    k_t3_target_diff_uord<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, kl_w,
                                      W.d_loss, W.d_ce, W.d_nv, T);
    if (out_loss_sum) { double v; CK(cudaMemcpy(&v, W.d_loss, 8, cudaMemcpyDeviceToHost)); *out_loss_sum += v; }
    if (out_ce_sum)   { double v; CK(cudaMemcpy(&v, W.d_ce,   8, cudaMemcpyDeviceToHost)); *out_ce_sum += v; }
    if (out_nv)       { int v;    CK(cudaMemcpy(&v, W.d_nv,   4, cudaMemcpyDeviceToHost)); *out_nv += v; }
    // g_z[T, 512] = diff[T, V32] * W_ro_2p[V32, 512]
    gemm_rm_nn(M.cub, W.logits, fa.d_W_ro_2p, W.gz, T, V32, RO_DIM, 0.0f);
    // dz*[T, 512] = g_z * H_z^-1
    gemm_rm_nn(M.cub, W.gz, rop.d_Hz_inv, W.dz, T, RO_DIM, RO_DIM, 0.0f);
    // dh_f*[T, D] = dz* * P_pinv_t[512, 2048]
    gemm_rm_nn(M.cub, W.dz, rop.d_P_pinv_t, W.dh_f, T, RO_DIM, D, 0.0f);
    // dh_raw*[T, D] accounting for RMSNorm * ln_out * sc_out
    // Exact Gauss-Newton sweet-spot scale measured by --mode check-target (eta*=0.02..0.03 -> -2.00 / -7.06 nats!)
    k_t3_scale_dh_to_raw<<<T, 256>>>(W.dh_f, h_raw, M.ln_out->w, M.sc_out->w, d_valid, W.dh_raw, 0.025f, T);
}

// Evaluate held-out val_seqs (STRICTLY read-only reporting! Uses local SeqMeta so caller sm is NEVER mutated!)
struct T3Val { double dense_2p = 0, pq_hyb = 0, top1 = 0, top5 = 0; };
static T3Val eval_t3_val(
    const TG1Model& M, const FrozenAssets& fa, T3WS& W,
    const std::vector<std::vector<int>>& seqs, int act_qat, bool use_1p = true
) {
    double sd = 0.0, sh = 0.0; int n1 = 0, n5 = 0, tot = 0;
    int ms = 512;
    SeqMeta sm_ev; sm_ev.alloc_max(ms, 1);
    float *d_Tf, *d_zb, *d_tb, *d_lsc, *d_s1, *d_hr;
    int8_t* d_Ti8; int* d_toks;
    CK(cudaMalloc(&d_Tf, size_t(ms)*PQ_B*PQ_K*4));
    CK(cudaMalloc(&d_zb, size_t(ms)*PQ_SUB*4)); CK(cudaMalloc(&d_tb, size_t(ms)*PQ_K*4));
    CK(cudaMalloc(&d_Ti8, size_t(ms)*PQ_B*PQ_K)); CK(cudaMalloc(&d_lsc, ms*4));
    CK(cudaMalloc(&d_s1, size_t(ms)*V32*4)); CK(cudaMalloc(&d_hr, size_t(ms)*D*4));
    CK(cudaMalloc(&d_toks, ms * 4));
    std::vector<int> idx(V32); std::vector<float> hyb(V32);
    for (const auto& seq : seqs) {
        int np = int(seq.size()) - 1;
        int T_pad = ((int(seq.size()) + CHUNK_S - 1) / CHUNK_S) * CHUNK_S;
        if (T_pad > ms) T_pad = ms;
        std::vector<int> tk(T_pad, 0);
        for (int i = 0; i < std::min(T_pad, int(seq.size())); ++i) tk[i] = seq[i];
        CK(cudaMemcpy(d_toks, tk.data(), T_pad * 4, cudaMemcpyHostToDevice));
        sm_ev.upload({0}, {T_pad}, T_pad);
        fwd_full_to_top(M, fa, W, sm_ev, d_toks, use_1p, act_qat, d_hr, T_pad);
        fwd_readout_qact(M.cub, M, fa, W, d_hr, T_pad, act_qat);
        for (int b = 0; b < PQ_B; ++b) {
            k_extract_sub<<<(size_t(np)*PQ_SUB + 255)/256, 256>>>(W.Z, d_zb, np, RO_DIM, b*PQ_SUB, PQ_SUB);
            gemm_f32(M.cub, d_zb, fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, np, PQ_K, PQ_SUB);
            CK(cudaMemcpy2D(d_Tf + b*PQ_K, size_t(PQ_B)*PQ_K*4, d_tb, size_t(PQ_K)*4, size_t(PQ_K)*4, np, cudaMemcpyDeviceToDevice));
        }
        k_quant_lut_i8<<<np, 256>>>(d_Tf, d_Ti8, d_lsc, np, PQ_B * PQ_K);
        k_pq_score_all<<<dim3(V32/256, np), 256>>>(d_Ti8, d_lsc, fa.d_codes, fa.d_bvocab, d_s1, np, V32, PQ_B, PQ_K);
        std::vector<float> h_lg(size_t(np)*V32), h_s1(size_t(np)*V32);
        CK(cudaMemcpy(h_lg.data(), W.logits, size_t(np)*V32*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s1.data(), d_s1, size_t(np)*V32*4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < np; ++r) {
            const float* qr = h_lg.data() + size_t(r)*V32;
            const float* sr = h_s1.data() + size_t(r)*V32;
            int tgt = seq[r + 1];
            float mx = -1e30f; int bi = 0;
            for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
            double se = 0.0; float tv = qr[tgt]; int gt = 0;
            for (int v = 0; v < V32; ++v) { se += std::exp(double(qr[v] - mx)); if (qr[v] > tv) gt++; }
            sd += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (bi == tgt) n1++; if (gt < 5) n5++;
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b) { return sr[a] > sr[b]; });
            std::memcpy(hyb.data(), sr, size_t(V32) * 4);
            for (int i = 0; i < PQ_M; ++i) hyb[idx[i]] = qr[idx[i]];
            float hmx = -1e30f; for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0.0; for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v] - hmx));
            sh += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
            tot++;
        }
    }
    cudaFree(sm_ev.d_soff); cudaFree(sm_ev.d_slen); cudaFree(sm_ev.d_sid); cudaFree(sm_ev.d_pos);
    cudaFree(sm_ev.d_uoff); cudaFree(sm_ev.d_ulen); cudaFree(sm_ev.d_usid);
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1); cudaFree(d_hr); cudaFree(d_toks);
    return {sd / tot, sh / tot, 100.0 * n1 / tot, 100.0 * n5 / tot};
}

static double eval_kl_ce_batch(
    const TG1Model& M, const FrozenAssets& fa, T3WS& W, const float* h_raw,
    const int* d_tgt, const int* d_valid, const uint32_t* d_cids, const int16_t* d_q88,
    int T, int act_qat, double* out_ce = nullptr
) {
    fwd_readout_qact(M.cub, M, fa, W, h_raw, T, act_qat);
    CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_nv, 0, 4));
    k_t3_target_diff_uord<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, 0.8f,
                                      W.d_loss, W.d_ce, W.d_nv, T);
    double ls = 0.0, ce = 0.0; int nv = 0;
    CK(cudaMemcpy(&ls, W.d_loss, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ce, W.d_ce, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&nv, W.d_nv, 4, cudaMemcpyDeviceToHost));
    if (out_ce) *out_ce = (nv > 0) ? (ce / double(nv)) : 0.0;
    return (nv > 0) ? (ls / double(nv)) : 1e9;
}

// -----------------------------------------------------------------------------
// Mode 1: --mode check-target (Oracle Sanity Check on exact dh*)
// -----------------------------------------------------------------------------
static int run_check_target(const std::string& bank, const std::string& ro, const std::string& ckpt, const std::string& data_path, const std::string& uord_dir) {
    printf("=== T3 CHECK-TARGET ORACLE (verifying H_z^-1 & P_ro^+ sign/scale) ===\n");
    FrozenAssets fa; fa.load(bank, ro);
    TG1Model M; M.init();
    if (!ckpt.empty()) M.load_ckpt(ckpt);
    cache_all_1p(M);
    ReadoutTargetOp rop; rop.build(fa, M.cub);

    const int B = 8, S = 512, T = B * S;
    T3WS W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, B);
    // Use shard 487 (last training shard, disjoint from val!)
    UordStream us; us.dir = uord_dir; us.open_shard(487);
    UordBatch ub; us.next_batch(B, S, ub);
    int *d_toks, *d_tgt, *d_valid; uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMalloc(&d_valid, T*4));
    CK(cudaMalloc(&d_cids, size_t(T)*16*4)); CK(cudaMalloc(&d_q88, size_t(T)*16*2));
    CK(cudaMemcpy(d_toks, ub.toks.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tgt, ub.tgt.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_valid, ub.valid.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cids, ub.cids.data(), size_t(T)*16*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q88, ub.q88.data(), size_t(T)*16*2, cudaMemcpyHostToDevice));
    sm.upload(ub.soff, ub.slen, T);

    float *d_hr, *d_htry;
    CK(cudaMalloc(&d_hr, size_t(T)*D*4)); CK(cudaMalloc(&d_htry, size_t(T)*D*4));

    auto run_case = [&](const char* lbl, bool use_emb_only) -> bool {
        if (use_emb_only) {
            k_embed_gather_f32<<<(size_t(T)*D + 255)/256, 256>>>(fa.d_emb_2p, d_toks, d_hr, T, D);
        } else {
            fwd_full_to_top(M, fa, W, sm, d_toks, true, 0, d_hr);
        }
        double lsum = 0, csum = 0; int nv = 0;
        compute_target_dh(M, fa, rop, W, d_hr, d_tgt, d_valid, d_cids, d_q88, T, 0, 0.8f, &lsum, &csum, &nv);
        double base_l = lsum / nv, base_c = csum / nv;
        double best_l = base_l, best_c = base_c; float best_eta = 0.0f;
        printf("\n  [%s] base kl_ce=%.4f ce=%.4f (nv=%d)\n", lbl, base_l, base_c, nv);
        float etas[] = {0.005f, 0.01f, 0.02f, 0.03f, 0.05f, 0.08f, 0.10f};
        for (float eta : etas) {
            CK(cudaMemcpy(d_htry, d_hr, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            k_t3_axpy<<<(size_t(T)*D + 255)/256, 256>>>(d_htry, W.dh_raw, eta, size_t(T)*D);
            double ce = 0.0;
            double l = eval_kl_ce_batch(M, fa, W, d_htry, d_tgt, d_valid, d_cids, d_q88, T, 0, &ce);
            printf("    eta=%4.2f -> kl_ce=%.4f ce=%.4f (d_klce=%+.4f)\n", eta, l, ce, l - base_l);
            if (l < best_l) { best_l = l; best_c = ce; best_eta = eta; }
        }
        printf("  [%s] BEST eta=%.2f kl_ce=%.4f (delta=%+.4f) ce=%.4f\n", lbl, best_eta, best_l, best_l - base_l, best_c);
        return (best_l < base_l - 1.0);
    };

    bool ok1 = run_case("tg1_canonical_4k", false);
    bool ok2 = run_case("raw_emb_2p_only", true);
    (void)data_path;
    printf("\n=== T3_TARGET_ORACLE_%s ===\n", (ok1 && ok2) ? "PASS" : "FAIL");
    return (ok1 && ok2) ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Helper: Streaming GPU Batch Upload Container
// -----------------------------------------------------------------------------
struct BatchDev {
    int B, S, T;
    int *d_toks, *d_tgt, *d_valid;
    uint32_t* d_cids; int16_t* d_q88;
    void alloc(int b, int s) {
        B = b; S = s; T = b * s;
        CK(cudaMalloc(&d_toks, T*4)); CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMalloc(&d_valid, T*4));
        CK(cudaMalloc(&d_cids, size_t(T)*16*4)); CK(cudaMalloc(&d_q88, size_t(T)*16*2));
    }
    void upload(const UordBatch& ub) {
        CK(cudaMemcpy(d_toks, ub.toks.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, ub.tgt.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_valid, ub.valid.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cids, ub.cids.data(), size_t(T)*16*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_q88, ub.q88.data(), size_t(T)*16*2, cudaMemcpyHostToDevice));
    }
};

// -----------------------------------------------------------------------------
// Balanced Spherical Product-Key Router (Streaming PCA -> 15-iter Spherical k-means)
// -----------------------------------------------------------------------------
static void fit_balanced_pk_router(
    TG1Model& M, Moe2I2IParams& mp, const std::vector<UordBatch>& sample_batches,
    const std::function<void(const UordBatch&, float*)>& get_input_fn,
    int N_per_batch, int act_qat, cusolverDnHandle_t cusol
) {
    printf("    [PK-ROUTER] Fitting streaming PCA (2048->128) + balanced spherical k-means (2x120)...\n");
    float *d_C = nullptr, *d_in = nullptr, *d_xn = nullptr, *d_ir = nullptr, *d_z = nullptr, *d_aq = nullptr;
    CK(cudaMalloc(&d_C, size_t(D)*D*4)); CK(cudaMemset(d_C, 0, size_t(D)*D*4));
    CK(cudaMalloc(&d_in, size_t(N_per_batch)*D*4));
    CK(cudaMalloc(&d_xn, size_t(N_per_batch)*D*4));
    CK(cudaMalloc(&d_ir, N_per_batch*4));
    CK(cudaMalloc(&d_z, size_t(N_per_batch)*R_PK*4));
    CK(cudaMalloc(&d_aq, size_t(N_per_batch)*D*4));
    int n_b = std::min<int>(8, int(sample_batches.size()));
    for (int i = 0; i < n_b; ++i) {
        get_input_fn(sample_batches[i], d_in);
        k_rmsnorm_fwd<<<N_per_batch, 256>>>(d_in, mp.ln->w, d_xn, d_ir, N_per_batch, D, RMS_EPS);
        gemm_rm_tn(M.cub, d_xn, d_xn, d_C, N_per_batch, D, D, 1.0f);
    }
    // cuSOLVER symmetric eigendecomposition on D x D
    float* d_W_eig = nullptr; int* d_info = nullptr; int lwork = 0;
    CK(cudaMalloc(&d_W_eig, D * 4)); CK(cudaMalloc(&d_info, 4));
    CS(cusolverDnSsyevd_bufferSize(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_W_eig, &lwork));
    float* d_work = nullptr; CK(cudaMalloc(&d_work, size_t(lwork) * 4));
    CS(cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_W_eig, d_work, lwork, d_info));
    // Top R_PK=128 eigenvectors are the LAST 128 columns in col-major d_C -> copy into row-major P[128, 2048]
    std::vector<float> h_topP(size_t(R_PK) * D);
    for (int r = 0; r < R_PK; ++r) {
        int col = D - 1 - r;
        CK(cudaMemcpy(h_topP.data() + size_t(r) * D, d_C + size_t(col) * D, D * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaMemcpy(mp.P->w, h_topP.data(), h_topP.size() * 4, cudaMemcpyHostToDevice));
    k_quant_1p_rows_deq<<<R_PK, 256>>>(mp.P->w, mp.P->wq, R_PK, D);
    cudaFree(d_C); cudaFree(d_W_eig); cudaFree(d_info); cudaFree(d_work);

    // Collect projected z samples (up to 65,536) for balanced spherical k-means on K1 and K2
    std::vector<float> hz1, hz2;
    hz1.reserve(65536 * R_PK2); hz2.reserve(65536 * R_PK2);
    for (int i = 0; i < n_b && int(hz1.size() / R_PK2) < 65536; ++i) {
        get_input_fn(sample_batches[i], d_in);
        k_rmsnorm_fwd<<<N_per_batch, 256>>>(d_in, mp.ln->w, d_xn, d_ir, N_per_batch, D, RMS_EPS);
        const float* xnq = maybe_qact(d_xn, d_aq, N_per_batch, D, act_qat);
        gemm_f32(M.cub, xnq, mp.P->wq, d_z, N_per_batch, R_PK, D);
        std::vector<float> hz(size_t(N_per_batch) * R_PK);
        CK(cudaMemcpy(hz.data(), d_z, hz.size() * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < N_per_batch && int(hz1.size() / R_PK2) < 65536; ++r) {
            float n1 = 0, n2 = 0;
            for (int c = 0; c < R_PK2; ++c) { n1 += hz[r*R_PK+c]*hz[r*R_PK+c]; n2 += hz[r*R_PK+R_PK2+c]*hz[r*R_PK+R_PK2+c]; }
            float i1 = 1.0f / std::sqrt(std::max(1e-8f, n1)), i2 = 1.0f / std::sqrt(std::max(1e-8f, n2));
            for (int c = 0; c < R_PK2; ++c) { hz1.push_back(hz[r*R_PK+c]*i1); hz2.push_back(hz[r*R_PK+R_PK2+c]*i2); }
        }
    }
    auto skmeans = [](const std::vector<float>& X, ParamT* Kparam, uint64_t seed) {
        int ns = int(X.size() / R_PK2);
        std::vector<float> cent(size_t(N_2I) * R_PK2, 0.0f);
        for (int k = 0; k < N_2I; ++k) {
            int idx = int(splitmix64(seed) % uint64_t(ns));
            std::memcpy(cent.data() + size_t(k)*R_PK2, X.data() + size_t(idx)*R_PK2, R_PK2*4);
        }
        std::vector<int> asgn(ns, 0), cnt(N_2I, 0);
        std::vector<float> acc(size_t(N_2I)*R_PK2, 0.0f);
        for (int it = 0; it < 15; ++it) {
            std::fill(cnt.begin(), cnt.end(), 0);
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int i = 0; i < ns; ++i) {
                const float* xr = X.data() + size_t(i)*R_PK2;
                int best = 0; float bs = -1e30f;
                for (int k = 0; k < N_2I; ++k) {
                    const float* cr = cent.data() + size_t(k)*R_PK2;
                    float s = 0.0f; for (int c = 0; c < R_PK2; ++c) s += xr[c]*cr[c];
                    if (s > bs) { bs = s; best = k; }
                }
                asgn[i] = best; cnt[best]++;
                for (int c = 0; c < R_PK2; ++c) acc[size_t(best)*R_PK2+c] += xr[c];
            }
            for (int k = 0; k < N_2I; ++k) {
                float* cr = cent.data() + size_t(k)*R_PK2;
                if (cnt[k] > 0) {
                    float n2 = 0.0f;
                    for (int c = 0; c < R_PK2; ++c) { cr[c] = acc[size_t(k)*R_PK2+c]; n2 += cr[c]*cr[c]; }
                    float inv = 1.0f / std::sqrt(std::max(1e-12f, n2));
                    for (int c = 0; c < R_PK2; ++c) cr[c] *= inv;
                } else {
                    int idx = int(splitmix64(seed) % uint64_t(ns));
                    std::memcpy(cr, X.data() + size_t(idx)*R_PK2, R_PK2*4);
                }
            }
        }
        CK(cudaMemcpy(Kparam->w, cent.data(), cent.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<N_2I, 256>>>(Kparam->w, Kparam->wq, N_2I, R_PK2);
    };
    skmeans(hz1, mp.K1, 0x11112222ULL);
    skmeans(hz2, mp.K2, 0x33334444ULL);
    CK(cudaMemset(mp.d_b1, 0, N_2I * 4));
    CK(cudaMemset(mp.d_b2, 0, N_2I * 4));
    cudaFree(d_in); cudaFree(d_xn); cudaFree(d_ir); cudaFree(d_z); cudaFree(d_aq);
}

// -----------------------------------------------------------------------------
// Closed-Form One-Pass 2I x 2I (14,400-Expert) Bank Tiler
// -----------------------------------------------------------------------------
// Full-model monotonic cal_batch line-search helper for a MoE bank (shard 487, zero val leak!)
static void guard_moe_cal_linesearch(
    TG1Model& M, const FrozenAssets& fa, Moe2I2IParams& mp, T3WS& W, const SeqMeta& sm,
    BatchDev& bd, const UordBatch& cal_batch, float* d_hr, int act_qat, const char* lbl,
    const std::vector<float>& V_old, const std::vector<float>& al_old, const std::vector<float>& g_old,
    double l_before
) {
    bd.upload(cal_batch);
    std::vector<float> g_base(D), g_try(D);
    CK(cudaMemcpy(g_base.data(), mp.gate_sc->w, D*4, cudaMemcpyDeviceToHost));
    float mults[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f};
    double best_l = l_before;
    float best_m = -1.0f; // -1 means keep original pre-tile weights
    for (float mult : mults) {
        for (int d = 0; d < D; ++d) g_try[d] = g_base[d] * mult;
        CK(cudaMemcpy(mp.gate_sc->w, g_try.data(), D*4, cudaMemcpyHostToDevice));
        fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
        double l = eval_kl_ce_batch(M, fa, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, bd.T, act_qat);
        if (l < best_l) { best_l = l; best_m = mult; }
    }
    if (best_m < 0.0f) {
        CK(cudaMemcpy(mp.V->w, V_old.data(), V_old.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<N_2I * R_E, 256>>>(mp.V->w, mp.V->wq, N_2I * R_E, D);
        CK(cudaMemcpy(mp.alpha->w, al_old.data(), al_old.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(mp.gate_sc->w, g_old.data(), g_old.size()*4, cudaMemcpyHostToDevice));
        printf("    [CAL-GUARD %s] REJECTED (before=%.4f best_try=%.4f), restored old bank\n", lbl, l_before, best_l);
    } else {
        for (int d = 0; d < D; ++d) g_try[d] = g_base[d] * best_m;
        CK(cudaMemcpy(mp.gate_sc->w, g_try.data(), D*4, cudaMemcpyHostToDevice));
        printf("    [CAL-GUARD %s] ACCEPTED mult=%.2f (cal %.4f -> %.4f, delta=%+.4f)\n", lbl, best_m, l_before, best_l, best_l - l_before);
    }
}

static void tile_moe_2i2i_onepass(
    TG1Model& M, Moe2I2IParams& mp, T3WS& W, const SeqMeta& sm, BatchDev& bd, const char* lbl,
    const std::vector<UordBatch>& stream_batches,
    const UordBatch& cal_batch,
    const std::function<void(const UordBatch&, float* d_in, float* d_tgt_dh, float* d_base_h, int* d_val)>& batch_fn,
    int N_per_batch, int act_qat, bool reinit_u, bool preserve_old_y, bool do_alpha,
    const ReadoutTargetOp& rop, const FrozenAssets& fa, bool is_chunk_rate
) {
    auto t0 = std::chrono::steady_clock::now();
    printf("  [TILE-MOE %s] N/batch=%d batches=%zu reinit_u=%d preserve=%d act_qat=%d\n",
           lbl, N_per_batch, stream_batches.size(), int(reinit_u), int(preserve_old_y), act_qat);

    float* d_hr_cal = nullptr;
    CK(cudaMalloc(&d_hr_cal, size_t(bd.T)*D*4));
    bd.upload(cal_batch);
    fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr_cal, bd.T);
    double l_before_moe = eval_kl_ce_batch(M, fa, W, d_hr_cal, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, bd.T, act_qat);
    std::vector<float> h_gate_old(D), h_al_backup(size_t(NE_2I2I)*R_E);
    CK(cudaMemcpy(h_gate_old.data(), mp.gate_sc->w, D*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_al_backup.data(), mp.alpha->w, h_al_backup.size()*4, cudaMemcpyDeviceToHost));

    float *d_in, *d_tgt, *d_base, *d_yold, *d_comb_tgt;
    int *d_val;
    CK(cudaMalloc(&d_in, size_t(N_per_batch)*D*4));
    CK(cudaMalloc(&d_tgt, size_t(N_per_batch)*D*4));
    CK(cudaMalloc(&d_base, size_t(N_per_batch)*D*4));
    CK(cudaMalloc(&d_yold, size_t(N_per_batch)*D*4));
    CK(cudaMalloc(&d_comb_tgt, size_t(N_per_batch)*D*4));
    CK(cudaMalloc(&d_val, N_per_batch*4));

    // Sub-step B: Optional predictive cross-covariance U[bi] (31.4 MB)
    if (reinit_u) {
        float *d_Mu;
        CK(cudaMalloc(&d_Mu, size_t(N_2I)*R_E*D*4));
        CK(cudaMemset(d_Mu, 0, size_t(N_2I)*R_E*D*4));
        for (const auto& ub : stream_batches) {
            batch_fn(ub, d_in, d_tgt, d_base, d_val);
            k_rmsnorm_fwd<<<N_per_batch, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, N_per_batch, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ma.xn, W.act_q, N_per_batch, D, act_qat);
            gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, N_per_batch, R_PK, D);
            const float* zq = maybe_qact_pk(W.ma.z, W.ma.pre_moe, N_per_batch, act_qat);
            gemm_strided_split_pk(M.cub, zq, mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, N_per_batch);
            k_pk_2i2i_route_fwd<<<N_per_batch, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, N_per_batch, 0);
            // Project tgt dh* via P_ro -> sketch[512->32]
            gemm_rm_nt(M.cub, d_tgt, fa.d_P_ro_2p, W.dz, N_per_batch, RO_DIM, D, 0.0f);
            gemm_rm_nn(M.cub, W.dz, rop.d_sketch, W.dz_sk, N_per_batch, RO_DIM, R_E, 0.0f);
            k_t3_accum_mu<<<dim3(N_per_batch, K_MOE), 256>>>(xnq, W.dz_sk, W.ma.idx_i, W.ma.slot_w, d_val, d_Mu, N_per_batch);
        }
        k_t3_norm_rows<<<N_2I * R_E, 256>>>(d_Mu, N_2I * R_E, D);
        CK(cudaMemcpy(mp.U->w, d_Mu, size_t(N_2I)*R_E*D*4, cudaMemcpyDeviceToDevice));
        k_quant_1p_rows_deq<<<N_2I * R_E, 256>>>(mp.U->w, mp.U->wq, N_2I * R_E, D);
        cudaFree(d_Mu);
        printf("    [U] cross-cov fitted & quantized to 1P\n");
    }

    // Save original V_1p if preserve_old_y so Sub-step D targets the exact same y_old + 0.25*dh*!
    float* d_Vold_wq = nullptr;
    if (preserve_old_y && do_alpha) {
        CK(cudaMalloc(&d_Vold_wq, size_t(N_2I)*R_E*D*4));
        CK(cudaMemcpy(d_Vold_wq, mp.V->wq, size_t(N_2I)*R_E*D*4, cudaMemcpyDeviceToDevice));
    }

    // Sub-step C: Exact closed-form V[bj] (120 x 32 x 2048) in ONE streaming pass!
    float *d_Gv, *d_Yv; int *d_cnt_bj;
    CK(cudaMalloc(&d_Gv, size_t(N_2I)*R_E*R_E*4)); CK(cudaMemset(d_Gv, 0, size_t(N_2I)*R_E*R_E*4));
    CK(cudaMalloc(&d_Yv, size_t(N_2I)*R_E*D*4));   CK(cudaMemset(d_Yv, 0, size_t(N_2I)*R_E*D*4));
    CK(cudaMalloc(&d_cnt_bj, N_2I * 4));           CK(cudaMemset(d_cnt_bj, 0, N_2I * 4));

    int use_al_for_v = (preserve_old_y || !reinit_u) ? 1 : 0;
    for (const auto& ub : stream_batches) {
        batch_fn(ub, d_in, d_tgt, d_base, d_val);
        if (preserve_old_y) {
            fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in, N_per_batch, true, act_qat);
            k_t3_sub<<<(size_t(N_per_batch)*D + 255)/256, 256>>>(W.ma.out, d_in, d_yold, size_t(N_per_batch)*D);
            k_t3_add_scaled_target<<<(size_t(N_per_batch)*D + 255)/256, 256>>>(d_yold, d_tgt, d_comb_tgt, 1.0f, size_t(N_per_batch)*D);
        } else {
            CK(cudaMemcpy(d_comb_tgt, d_tgt, size_t(N_per_batch)*D*4, cudaMemcpyDeviceToDevice));
        }
        k_rmsnorm_fwd<<<N_per_batch, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, N_per_batch, D, RMS_EPS);
        const float* xnq = maybe_qact(W.ma.xn, W.act_q, N_per_batch, D, act_qat);
        gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, N_per_batch, R_PK, D);
        const float* zq = maybe_qact_pk(W.ma.z, W.ma.pre_moe, N_per_batch, act_qat);
        gemm_strided_split_pk(M.cub, zq, mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, N_per_batch);
        k_pk_2i2i_route_fwd<<<N_per_batch, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, N_per_batch, 0);
        k_t3_accum_v_stats<<<dim3(N_per_batch, K_MOE), 256>>>(
            xnq, mp.U->wq, mp.alpha->w, d_comb_tgt, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w,
            d_val, d_Gv, d_Yv, d_cnt_bj, use_al_for_v, N_per_batch);
    }

    // Solve 120 exact 32x32 Cholesky systems on host in double precision
    std::vector<float> hGv(size_t(N_2I)*R_E*R_E), hYv(size_t(N_2I)*R_E*D), hV_old(size_t(N_2I)*R_E*D);
    std::vector<int> h_cnt(N_2I);
    CK(cudaMemcpy(hGv.data(), d_Gv, hGv.size()*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hYv.data(), d_Yv, hYv.size()*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hV_old.data(), mp.V->w, hV_old.size()*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_cnt.data(), d_cnt_bj, N_2I*4, cudaMemcpyDeviceToHost));
    int solved_bj = 0;
    std::vector<double> G64(R_E*R_E), Y64(R_E*D), X64(R_E*D);
    std::vector<float> hV_new(hV_old);
    for (int bj = 0; bj < N_2I; ++bj) {
        if (h_cnt[bj] < 4) continue;
        double tr = 0.0;
        for (int r = 0; r < R_E; ++r) {
            for (int c = 0; c < R_E; ++c) G64[r*R_E+c] = double(hGv[(size_t(bj)*R_E+r)*R_E+c]);
            tr += G64[r*R_E+r];
        }
        double lam = 1e-2 * (tr / double(R_E)) + 1e-6;
        for (int i = 0; i < R_E * D; ++i) Y64[i] = double(hYv[size_t(bj)*R_E*D + i]);
        if (solve_ridge_chol_host(G64.data(), Y64.data(), X64.data(), R_E, D, lam)) {
            for (int i = 0; i < R_E * D; ++i) hV_new[size_t(bj)*R_E*D + i] = float(X64[i]);
            solved_bj++;
        }
    }
    CK(cudaMemcpy(mp.V->w, hV_new.data(), hV_new.size()*4, cudaMemcpyHostToDevice));
    k_quant_1p_rows_deq<<<N_2I * R_E, 256>>>(mp.V->w, mp.V->wq, N_2I * R_E, D);
    cudaFree(d_Gv); cudaFree(d_Yv); cudaFree(d_cnt_bj);
    printf("    [V] solved %d/120 exact 32x32 Cholesky systems -> 1P\n", solved_bj);

    // Sub-step D: Exact closed-form per-expert alpha[bi, bj] (14,400 x 32) in ONE streaming pass!
    if (do_alpha) {
        float *d_GramV, *d_Aal, *d_bal, *d_xal; int *d_cnt_e;
        CK(cudaMalloc(&d_GramV, size_t(N_2I)*R_E*R_E*4));
        CK(cudaMalloc(&d_Aal, size_t(NE_2I2I)*R_E*R_E*4)); CK(cudaMemset(d_Aal, 0, size_t(NE_2I2I)*R_E*R_E*4));
        CK(cudaMalloc(&d_bal, size_t(NE_2I2I)*R_E*4));     CK(cudaMemset(d_bal, 0, size_t(NE_2I2I)*R_E*4));
        CK(cudaMalloc(&d_xal, size_t(NE_2I2I)*R_E*4));
        CK(cudaMalloc(&d_cnt_e, NE_2I2I*4));               CK(cudaMemset(d_cnt_e, 0, NE_2I2I*4));

        k_t3_compute_gram_v_fast<<<dim3(N_2I, R_E), 256>>>(mp.V->wq, d_GramV);
        for (const auto& ub : stream_batches) {
            batch_fn(ub, d_in, d_tgt, d_base, d_val);
            if (preserve_old_y && d_Vold_wq) {
                float* d_Vnew_wq = mp.V->wq;
                mp.V->wq = d_Vold_wq;
                fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in, N_per_batch, true, act_qat);
                mp.V->wq = d_Vnew_wq;
                k_t3_sub<<<(size_t(N_per_batch)*D + 255)/256, 256>>>(W.ma.out, d_in, d_yold, size_t(N_per_batch)*D);
                k_t3_add_scaled_target<<<(size_t(N_per_batch)*D + 255)/256, 256>>>(d_yold, d_tgt, d_comb_tgt, 1.0f, size_t(N_per_batch)*D);
            } else {
                CK(cudaMemcpy(d_comb_tgt, d_tgt, size_t(N_per_batch)*D*4, cudaMemcpyDeviceToDevice));
            }
            k_rmsnorm_fwd<<<N_per_batch, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, N_per_batch, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ma.xn, W.act_q, N_per_batch, D, act_qat);
            gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, N_per_batch, R_PK, D);
            const float* zq = maybe_qact_pk(W.ma.z, W.ma.pre_moe, N_per_batch, act_qat);
            gemm_strided_split_pk(M.cub, zq, mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, N_per_batch);
            k_pk_2i2i_route_fwd<<<N_per_batch, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, N_per_batch, 0);
            k_t3_accum_alpha_stats<<<dim3(N_per_batch, K_MOE), 256>>>(
                xnq, mp.U->wq, mp.V->wq, d_GramV, d_comb_tgt, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w,
                d_val, d_Aal, d_bal, d_cnt_e, N_per_batch);
        }
        // Solve all 14,400 experts simultaneously on GPU!
        k_batched_chol32_solve<<<NE_2I2I, 32>>>(d_Aal, d_bal, d_xal, NE_2I2I, 0.05f, 1e-4f);
        std::vector<int> h_ce(NE_2I2I);
        std::vector<float> hx(size_t(NE_2I2I)*R_E), h_old_al(size_t(NE_2I2I)*R_E);
        CK(cudaMemcpy(h_ce.data(), d_cnt_e, NE_2I2I*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hx.data(), d_xal, hx.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_old_al.data(), mp.alpha->w, h_old_al.size()*4, cudaMemcpyDeviceToHost));
        int act_e = 0; double sum_abs = 0.0;
        for (int e = 0; e < NE_2I2I; ++e) {
            if (h_ce[e] >= 2) {
                act_e++;
                for (int r = 0; r < R_E; ++r) {
                    float v = std::max(-4.0f, std::min(4.0f, hx[size_t(e)*R_E + r]));
                    if (!std::isfinite(v)) v = h_old_al[size_t(e)*R_E + r];
                    // If preserve_old_y, blend smoothly? No, target is exact -> direct replace for populated experts
                    hx[size_t(e)*R_E + r] = v;
                    sum_abs += std::fabs(double(v));
                }
            } else {
                for (int r = 0; r < R_E; ++r) hx[size_t(e)*R_E + r] = preserve_old_y ? h_old_al[size_t(e)*R_E + r] : 0.0f;
            }
        }
        // Save original alpha if preserve_old_y so gate_sc calibration matches exact pre-replace y_old
        float* d_al_old = nullptr;
        if (preserve_old_y) {
            CK(cudaMalloc(&d_al_old, size_t(NE_2I2I)*R_E*4));
            CK(cudaMemcpy(d_al_old, h_old_al.data(), size_t(NE_2I2I)*R_E*4, cudaMemcpyHostToDevice));
        }
        CK(cudaMemcpy(mp.alpha->w, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
        cudaFree(d_GramV); cudaFree(d_Aal); cudaFree(d_bal); cudaFree(d_xal); cudaFree(d_cnt_e);
        printf("    [alpha] solved %d/%d active experts (mean|a|=%.4f)\n", act_e, NE_2I2I,
               act_e ? (sum_abs / double(size_t(act_e)*R_E)) : 0.0);

        if (!is_chunk_rate) {
            batch_fn(cal_batch, d_in, d_tgt, d_base, d_val);
            std::vector<float> ones(D, 1.0f), g_new(D, 1.0f);
            if (preserve_old_y && d_Vold_wq && d_al_old) {
                float* d_Vnew_wq = mp.V->wq; float* d_al_new = mp.alpha->w;
                mp.V->wq = d_Vold_wq; mp.alpha->w = d_al_old;
                fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in, N_per_batch, true, act_qat);
                mp.V->wq = d_Vnew_wq; mp.alpha->w = d_al_new;
                k_t3_sub<<<(size_t(N_per_batch)*D + 255)/256, 256>>>(W.ma.out, d_in, d_yold, size_t(N_per_batch)*D);
                k_t3_add_scaled_target<<<(size_t(N_per_batch)*D + 255)/256, 256>>>(d_yold, d_tgt, d_comb_tgt, 1.0f, size_t(N_per_batch)*D);
            } else {
                CK(cudaMemcpy(d_comb_tgt, d_tgt, size_t(N_per_batch)*D*4, cudaMemcpyDeviceToDevice));
            }
            CK(cudaMemcpy(mp.gate_sc->w, ones.data(), D*4, cudaMemcpyHostToDevice));
            fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in, N_per_batch, true, act_qat);
            k_t3_sub<<<(size_t(N_per_batch)*D + 255)/256, 256>>>(W.ma.out, d_in, d_yold, size_t(N_per_batch)*D);
            CK(cudaMemset(W.d_num, 0, 8)); CK(cudaMemset(W.d_den, 0, 8));
            k_t3_dot2_masked<<<128, 256>>>(d_yold, d_comb_tgt, d_val, W.d_num, W.d_den, N_per_batch);
            double num = 0, den = 0;
            CK(cudaMemcpy(&num, W.d_num, 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&den, W.d_den, 8, cudaMemcpyDeviceToHost));
            float g_opt = (den > 1e-12) ? float(std::max(0.0, std::min(1.5, num / den))) : 0.0f;
            std::fill(g_new.begin(), g_new.end(), g_opt);
            CK(cudaMemcpy(mp.gate_sc->w, g_new.data(), D*4, cudaMemcpyHostToDevice));
            printf("    [gate_sc] closed-form base=%.4f (num=%.3e den=%.3e)\n", g_opt, num, den);
        } else {
            std::vector<float> ones(D, 1.0f);
            CK(cudaMemcpy(mp.gate_sc->w, ones.data(), D*4, cudaMemcpyHostToDevice));
        }
        guard_moe_cal_linesearch(M, fa, mp, W, sm, bd, cal_batch, d_hr_cal, act_qat, lbl, hV_old, h_al_backup, h_gate_old, l_before_moe);
        if (d_al_old) cudaFree(d_al_old);
    }
    double el_moe = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("    [done] %s tiled+guarded in %.1fs\n", lbl, el_moe);
    cudaFree(d_hr_cal);
    if (d_Vold_wq) cudaFree(d_Vold_wq);
    cudaFree(d_in); cudaFree(d_tgt); cudaFree(d_base); cudaFree(d_yold); cudaFree(d_comb_tgt); cudaFree(d_val);
}

// One-pass streaming PCA + cross-covariance initialization for wq/wk/wv/wg/wu (T3-A!)
static void tile_block_init_pca_crosscov(
    TG1Model& M, BlockParams& bp, T3WS& W, const char* lbl,
    const std::vector<UordBatch>& stream_batches,
    const std::function<void(const UordBatch&, float* d_in, float* d_tgt_dh, int* d_val)>& batch_fn,
    int T, int act_qat, cusolverDnHandle_t cusol
) {
    printf("  [PCA-INIT %s] Fitting streaming PCA (wq/wk/wv/wu) + cross-cov (wg)...\n", lbl);
    float *d_C, *d_in, *d_tgt, *d_W_eig, *d_work;
    int *d_val, *d_info, lwork = 0;
    CK(cudaMalloc(&d_C, size_t(D)*D*4));
    CK(cudaMalloc(&d_in, size_t(T)*D*4));
    CK(cudaMalloc(&d_tgt, size_t(T)*D*4));
    CK(cudaMalloc(&d_val, T*4));
    CK(cudaMalloc(&d_W_eig, D*4));
    CK(cudaMalloc(&d_info, 4));
    CS(cusolverDnSsyevd_bufferSize(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_W_eig, &lwork));
    CK(cudaMalloc(&d_work, size_t(lwork)*4));

    CK(cudaMemset(d_C, 0, size_t(D)*D*4));
    int nb = std::min<int>(8, int(stream_batches.size()));
    for (int i = 0; i < nb; ++i) {
        batch_fn(stream_batches[i], d_in, d_tgt, d_val);
        k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, W.ba.xn, W.ba.ir1, T, D, RMS_EPS);
        k_t3_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn, d_val, T, D);
        gemm_rm_tn(M.cub, W.ba.xn, W.ba.xn, d_C, T, D, D, 1.0f);
    }
    CS(cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_W_eig, d_work, lwork, d_info));
    std::vector<float> h_top(size_t(R_ATTN)*D);
    for (int r = 0; r < R_ATTN; ++r) {
        int col = D - 1 - r;
        CK(cudaMemcpy(h_top.data() + size_t(r)*D, d_C + size_t(col)*D, D*4, cudaMemcpyDeviceToHost));
    }
    float* d_top; CK(cudaMalloc(&d_top, h_top.size()*4));
    CK(cudaMemcpy(d_top, h_top.data(), h_top.size()*4, cudaMemcpyHostToDevice));
    k_cl06_apply_static<<<(size_t(R_ATTN)*D+255)/256, 256>>>(d_top, bp.wq->w, R_ATTN, D, 0);
    k_cl06_apply_static<<<(size_t(R_ATTN)*D+255)/256, 256>>>(d_top, bp.wk->w, R_ATTN, D, 7);
    k_cl06_apply_static<<<(size_t(R_ATTN)*D+255)/256, 256>>>(d_top, bp.wv->w, R_ATTN, D, 15);
    k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wq->w, bp.wq->wq, R_ATTN, D);
    k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wk->w, bp.wk->wq, R_ATTN, D);
    k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wv->w, bp.wv->wq, R_ATTN, D);

    CK(cudaMemset(d_C, 0, size_t(D)*D*4));
    float* d_Mg; CK(cudaMalloc(&d_Mg, size_t(S_INTER)*D*4)); CK(cudaMemset(d_Mg, 0, size_t(S_INTER)*D*4));
    for (int i = 0; i < nb; ++i) {
        batch_fn(stream_batches[i], d_in, d_tgt, d_val);
        k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln2->w, W.ba.xn2, W.ba.ir2, T, D, RMS_EPS);
        k_t3_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn2, d_val, T, D);
        gemm_rm_tn(M.cub, W.ba.xn2, W.ba.xn2, d_C, T, D, D, 1.0f);
        gemm_rm_nt(M.cub, d_tgt, bp.wq->wq, W.ba.fg, T, S_INTER, D, 0.0f);
        gemm_rm_tn(M.cub, W.ba.fg, W.ba.xn2, d_Mg, T, S_INTER, D, 1.0f);
    }
    CS(cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_W_eig, d_work, lwork, d_info));
    for (int r = 0; r < S_INTER; ++r) {
        int col = D - 1 - r;
        CK(cudaMemcpy(h_top.data() + size_t(r)*D, d_C + size_t(col)*D, D*4, cudaMemcpyDeviceToHost));
    }
    CK(cudaMemcpy(bp.wu->w, h_top.data(), h_top.size()*4, cudaMemcpyHostToDevice));
    k_t3_norm_rows<<<S_INTER, 256>>>(d_Mg, S_INTER, D);
    CK(cudaMemcpy(bp.wg->w, d_Mg, size_t(S_INTER)*D*4, cudaMemcpyDeviceToDevice));
    k_quant_1p_rows_deq<<<S_INTER, 256>>>(bp.wu->w, bp.wu->wq, S_INTER, D);
    k_quant_1p_rows_deq<<<S_INTER, 256>>>(bp.wg->w, bp.wg->wq, S_INTER, D);
    (void)act_qat;
    cudaFree(d_Mg); cudaFree(d_top); cudaFree(d_C); cudaFree(d_in); cudaFree(d_tgt);
    cudaFree(d_val); cudaFree(d_W_eig); cudaFree(d_work); cudaFree(d_info);
}

// -----------------------------------------------------------------------------
// Closed-Form One-Pass Block Output Matrices (W_o: 2048x512, W_d: 2048x512)
// With monotonic cal_batch line-search guard!
// -----------------------------------------------------------------------------
static void tile_block_wo_wd_onepass(
    TG1Model& M, const FrozenAssets& fa, BlockParams& bp, T3WS& W, const SeqMeta& sm,
    BatchDev& bd, const UordBatch& cal_batch, const char* lbl,
    const std::vector<UordBatch>& stream_batches,
    const std::function<void(const UordBatch&, float* d_in, float* d_tgt_dh, int* d_val)>& batch_fn,
    int T, int act_qat, bool preserve_old, bool is_chunk_rate = false
) {
    if (!is_chunk_rate && sm.T != T) {
        fprintf(stderr, "FATAL: tile_block_wo_wd_onepass sm.T=%d != T=%d\n", sm.T, T);
        std::exit(2);
    }
    auto t0 = std::chrono::steady_clock::now();
    float *d_in, *d_tgt, *d_yt, *d_hr; int *d_val;
    float *d_G, *d_Y;
    CK(cudaMalloc(&d_in, size_t(T)*D*4)); CK(cudaMalloc(&d_tgt, size_t(T)*D*4));
    CK(cudaMalloc(&d_yt, size_t(T)*D*4)); CK(cudaMalloc(&d_hr, size_t(bd.T)*D*4)); CK(cudaMalloc(&d_val, T*4));
    CK(cudaMalloc(&d_G, size_t(R_ATTN)*R_ATTN*4));
    CK(cudaMalloc(&d_Y, size_t(R_ATTN)*D*4));

    auto solve_and_guard = [&](ParamT* Wp, const float* d_Gmat, const float* d_Ymat, int Kdim, double rel_reg, const char* tag) {
        std::vector<float> hG(size_t(Kdim)*Kdim), hY(size_t(Kdim)*D), hW_old(size_t(D)*Kdim);
        CK(cudaMemcpy(hG.data(), d_Gmat, hG.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hY.data(), d_Ymat, hY.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hW_old.data(), Wp->w, hW_old.size()*4, cudaMemcpyDeviceToHost));
        std::vector<double> G64(size_t(Kdim)*Kdim), Y64(size_t(Kdim)*D), X64(size_t(Kdim)*D);
        double tr = 0.0;
        for (int i = 0; i < Kdim; ++i) {
            for (int j = 0; j < Kdim; ++j) G64[size_t(i)*Kdim+j] = double(hG[size_t(i)*Kdim+j]);
            tr += G64[size_t(i)*Kdim+i];
        }
        double lam = rel_reg * (tr / double(Kdim)) + 1e-6;
        for (size_t i = 0; i < Y64.size(); ++i) Y64[i] = double(hY[i]);
        if (!solve_ridge_chol_host(G64.data(), Y64.data(), X64.data(), Kdim, D, lam)) {
            printf("    [WARN] Cholesky failed on %s\n", Wp->nm.c_str()); return;
        }
        std::vector<float> hW_sol(size_t(D) * Kdim), hW_try(size_t(D) * Kdim);
        for (int k = 0; k < Kdim; ++k)
            for (int d = 0; d < D; ++d) hW_sol[size_t(d)*Kdim + k] = float(X64[size_t(k)*D + d]);
        bd.upload(cal_batch);
        fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
        double l_base = eval_kl_ce_batch(M, fa, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, bd.T, act_qat);
        double best_l = l_base; float best_a = 0.0f;
        float alphas[] = {0.25f, 0.5f, 0.75f, 1.0f};
        for (float a : alphas) {
            for (size_t i = 0; i < hW_try.size(); ++i) hW_try[i] = (1.0f - a) * hW_old[i] + a * hW_sol[i];
            CK(cudaMemcpy(Wp->w, hW_try.data(), hW_try.size()*4, cudaMemcpyHostToDevice));
            k_quant_1p_rows_deq<<<D, 256>>>(Wp->w, Wp->wq, D, Kdim);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            double l = eval_kl_ce_batch(M, fa, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, bd.T, act_qat);
            if (l < best_l) { best_l = l; best_a = a; }
        }
        for (size_t i = 0; i < hW_try.size(); ++i) hW_try[i] = (1.0f - best_a) * hW_old[i] + best_a * hW_sol[i];
        CK(cudaMemcpy(Wp->w, hW_try.data(), hW_try.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<D, 256>>>(Wp->w, Wp->wq, D, Kdim);
        printf("    [CAL-GUARD %s.%s] alpha=%.2f (cal %.4f -> %.4f, delta=%+.4f)\n", lbl, tag, best_a, l_base, best_l, best_l - l_base);
    };

    // 1. Solve W_o (R_ATTN=512 -> D=2048)
    CK(cudaMemset(d_G, 0, size_t(R_ATTN)*R_ATTN*4));
    CK(cudaMemset(d_Y, 0, size_t(R_ATTN)*D*4));
    for (const auto& ub : stream_batches) {
        batch_fn(ub, d_in, d_tgt, d_val);
        // Run attention half
        k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, W.ba.xn, W.ba.ir1, T, D, RMS_EPS);
        const float* xnq = maybe_qact(W.ba.xn, W.act_q, T, D, act_qat);
        gemm_f32(M.cub, xnq, bp.wq->wq, W.ba.Q, T, R_ATTN, D);
        gemm_f32(M.cub, xnq, bp.wk->wq, W.ba.K, T, R_ATTN, D);
        gemm_f32(M.cub, xnq, bp.wv->wq, W.ba.V, T, R_ATTN, D);
        k_rotor_kuramoto_fwd<<<is_chunk_rate ? sm.n_up_seqs : sm.n_seqs, H_S3>>>(
            bp.omega->w, bp.kura_k->w,
            is_chunk_rate ? sm.d_uoff : sm.d_soff, is_chunk_rate ? sm.d_ulen : sm.d_slen,
            W.ba.R_hist, W.ba.inv_n_hist, is_chunk_rate ? sm.n_up_seqs : sm.n_seqs);
        size_t nb_all = size_t(T) * H_S3 * NB_H;
        k_rotor_apply_fwd<<<(nb_all + 255)/256, 256>>>(W.ba.Q, W.ba.R_hist, W.ba.Qr, T);
        k_rotor_apply_fwd<<<(nb_all + 255)/256, 256>>>(W.ba.K, W.ba.R_hist, W.ba.Kr, T);
        k_s3_gains_to_class<<<H_S3, 9>>>(bp.g_s3->w, W.ba.c_eff, 8);
        k_encode_2i<<<(nb_all + 255)/256, 256>>>(W.ba.Qr, W.ba.qi, W.ba.qg, T, R_ATTN, 0);
        k_encode_2i<<<(nb_all + 255)/256, 256>>>(W.ba.Kr, W.ba.ki, W.ba.kg, T, R_ATTN, 0);
        k_s3_fwd<<<dim3(T, H_S3), 64>>>(W.ba.qi, W.ba.qg, W.ba.ki, W.ba.kg, W.ba.V, W.ba.c_eff,
                                        is_chunk_rate ? sm.d_usid : sm.d_sid, W.ba.s3_o, nullptr, nullptr, nullptr, T);
        k_v11f_fwd<<<dim3(is_chunk_rate ? sm.n_up_seqs : sm.n_seqs, H_S3), HD>>>(
            W.ba.Qr, W.ba.Kr, W.ba.V, bp.g_v11f->w,
            is_chunk_rate ? sm.d_uoff : sm.d_soff, is_chunk_rate ? sm.d_ulen : sm.d_slen,
            W.ba.v11_o, nullptr, is_chunk_rate ? sm.n_up_seqs : sm.n_seqs);
        k_add<<<(size_t(T)*R_ATTN + 255)/256, 256>>>(W.ba.s3_o, W.ba.v11_o, W.ba.comb_o, size_t(T)*R_ATTN);
        const float* coq = maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, act_qat);
        if (preserve_old) {
            gemm_f32(M.cub, coq, bp.wo->wq, W.ba.ao, T, D, R_ATTN);
            k_t3_add_scaled_target<<<(size_t(T)*D + 255)/256, 256>>>(W.ba.ao, d_tgt, d_yt, 1.0f, size_t(T)*D);
        } else {
            CK(cudaMemcpy(d_yt, d_tgt, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
        }
        // Mask invalid tokens from Gram/Y
        CK(cudaMemcpy(W.tmp_d, coq, size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice));
        k_t3_mask_rows<<<(size_t(T)*R_ATTN + 255)/256, 256>>>(W.tmp_d, d_val, T, R_ATTN);
        gemm_rm_tn(M.cub, W.tmp_d, W.tmp_d, d_G, T, R_ATTN, R_ATTN, 1.0f);
        gemm_rm_tn(M.cub, W.tmp_d, d_yt,    d_Y, T, R_ATTN, D,      1.0f);
    }
    solve_and_guard(bp.wo, d_G, d_Y, R_ATTN, 1e-2, "wo");

    // 2. Solve W_d (S_INTER=512 -> D=2048) after updated W_o!
    CK(cudaMemset(d_G, 0, size_t(S_INTER)*S_INTER*4));
    CK(cudaMemset(d_Y, 0, size_t(S_INTER)*D*4));
    for (const auto& ub : stream_batches) {
        batch_fn(ub, d_in, d_tgt, d_val);
        k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, W.ba.xn, W.ba.ir1, T, D, RMS_EPS);
        const float* xnq = maybe_qact(W.ba.xn, W.act_q, T, D, act_qat);
        gemm_f32(M.cub, xnq, bp.wq->wq, W.ba.Q, T, R_ATTN, D);
        gemm_f32(M.cub, xnq, bp.wk->wq, W.ba.K, T, R_ATTN, D);
        gemm_f32(M.cub, xnq, bp.wv->wq, W.ba.V, T, R_ATTN, D);
        k_rotor_kuramoto_fwd<<<is_chunk_rate ? sm.n_up_seqs : sm.n_seqs, H_S3>>>(
            bp.omega->w, bp.kura_k->w,
            is_chunk_rate ? sm.d_uoff : sm.d_soff, is_chunk_rate ? sm.d_ulen : sm.d_slen,
            W.ba.R_hist, W.ba.inv_n_hist, is_chunk_rate ? sm.n_up_seqs : sm.n_seqs);
        size_t nb_all = size_t(T) * H_S3 * NB_H;
        k_rotor_apply_fwd<<<(nb_all + 255)/256, 256>>>(W.ba.Q, W.ba.R_hist, W.ba.Qr, T);
        k_rotor_apply_fwd<<<(nb_all + 255)/256, 256>>>(W.ba.K, W.ba.R_hist, W.ba.Kr, T);
        k_s3_gains_to_class<<<H_S3, 9>>>(bp.g_s3->w, W.ba.c_eff, 8);
        k_encode_2i<<<(nb_all + 255)/256, 256>>>(W.ba.Qr, W.ba.qi, W.ba.qg, T, R_ATTN, 0);
        k_encode_2i<<<(nb_all + 255)/256, 256>>>(W.ba.Kr, W.ba.ki, W.ba.kg, T, R_ATTN, 0);
        k_s3_fwd<<<dim3(T, H_S3), 64>>>(W.ba.qi, W.ba.qg, W.ba.ki, W.ba.kg, W.ba.V, W.ba.c_eff,
                                        is_chunk_rate ? sm.d_usid : sm.d_sid, W.ba.s3_o, nullptr, nullptr, nullptr, T);
        k_v11f_fwd<<<dim3(is_chunk_rate ? sm.n_up_seqs : sm.n_seqs, H_S3), HD>>>(
            W.ba.Qr, W.ba.Kr, W.ba.V, bp.g_v11f->w,
            is_chunk_rate ? sm.d_uoff : sm.d_soff, is_chunk_rate ? sm.d_ulen : sm.d_slen,
            W.ba.v11_o, nullptr, is_chunk_rate ? sm.n_up_seqs : sm.n_seqs);
        k_add<<<(size_t(T)*R_ATTN + 255)/256, 256>>>(W.ba.s3_o, W.ba.v11_o, W.ba.comb_o, size_t(T)*R_ATTN);
        const float* coq = maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, act_qat);
        gemm_f32(M.cub, coq, bp.wo->wq, W.ba.ao, T, D, R_ATTN);
        k_add<<<(size_t(T)*D + 255)/256, 256>>>(d_in, W.ba.ao, W.ba.x_mid, size_t(T)*D);
        k_rmsnorm_fwd<<<T, 256>>>(W.ba.x_mid, bp.ln2->w, W.ba.xn2, W.ba.ir2, T, D, RMS_EPS);
        const float* xn2q = maybe_qact(W.ba.xn2, W.act_q, T, D, act_qat);
        gemm_f32(M.cub, xn2q, bp.wg->wq, W.ba.fg, T, S_INTER, D);
        gemm_f32(M.cub, xn2q, bp.wu->wq, W.ba.fu, T, S_INTER, D);
        k_relu2_gate_fwd<<<(size_t(T)*S_INTER + 255)/256, 256>>>(W.ba.fg, W.ba.fu, W.ba.fh, size_t(T)*S_INTER);
        const float* fhq = maybe_qact(W.ba.fh, W.act_q, T, S_INTER, act_qat);
        if (preserve_old) {
            gemm_f32(M.cub, fhq, bp.wd->wq, W.ba.fd, T, D, S_INTER);
            k_t3_add_scaled_target<<<(size_t(T)*D + 255)/256, 256>>>(W.ba.fd, d_tgt, d_yt, 1.0f, size_t(T)*D);
        } else {
            CK(cudaMemcpy(d_yt, d_tgt, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
        }
        CK(cudaMemcpy(W.tmp_d, fhq, size_t(T)*S_INTER*4, cudaMemcpyDeviceToDevice));
        k_t3_mask_rows<<<(size_t(T)*S_INTER + 255)/256, 256>>>(W.tmp_d, d_val, T, S_INTER);
        gemm_rm_tn(M.cub, W.tmp_d, W.tmp_d, d_G, T, S_INTER, S_INTER, 1.0f);
        gemm_rm_tn(M.cub, W.tmp_d, d_yt,    d_Y, T, S_INTER, D,       1.0f);
    }
    solve_and_guard(bp.wd, d_G, d_Y, S_INTER, 1e-2, "wd");
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("  [TILE-BLK %s] closed-form W_o + W_d solved -> 1P in %.1fs\n", lbl, el);
    cudaFree(d_in); cudaFree(d_tgt); cudaFree(d_yt); cudaFree(d_hr); cudaFree(d_val); cudaFree(d_G); cudaFree(d_Y);
}

// -----------------------------------------------------------------------------
// Closed-Form One-Pass sc_out, b_out Affine Refit (2048 independent 2x2 solves!)
// -----------------------------------------------------------------------------
static void refit_final_affine_onepass(
    TG1Model& M, const FrozenAssets& fa, const ReadoutTargetOp& rop, T3WS& W, const SeqMeta& sm,
    const std::vector<UordBatch>& stream_batches, BatchDev& bd, const UordBatch& cal_batch, int act_qat, float eta = 0.025f
) {
    double *d_sx, *d_sx2, *d_sy, *d_sxy; int* d_cnt;
    CK(cudaMalloc(&d_sx, D*8)); CK(cudaMalloc(&d_sx2, D*8));
    CK(cudaMalloc(&d_sy, D*8)); CK(cudaMalloc(&d_sxy, D*8)); CK(cudaMalloc(&d_cnt, 4));
    CK(cudaMemset(d_sx, 0, D*8)); CK(cudaMemset(d_sx2, 0, D*8));
    CK(cudaMemset(d_sy, 0, D*8)); CK(cudaMemset(d_sxy, 0, D*8)); CK(cudaMemset(d_cnt, 0, 4));
    float* d_hr; CK(cudaMalloc(&d_hr, size_t(bd.T)*D*4));
    int nb = std::min<int>(64, int(stream_batches.size()));
    for (int i = 0; i < nb; ++i) {
        bd.upload(stream_batches[i]);
        fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr);
        compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, bd.T, act_qat);
        // h_target = h_final + eta * dh_f
        k_t3_add_scaled_target<<<(size_t(bd.T)*D + 255)/256, 256>>>(W.h_final, W.dh_f, W.tmp_d, eta, size_t(bd.T)*D);
        k_t3_affine_stats<<<(D+255)/256, 256>>>(W.h_norm, W.tmp_d, bd.d_valid, d_sx, d_sx2, d_sy, d_sxy, d_cnt, bd.T);
    }
    std::vector<double> sx(D), sx2(D), sy(D), sxy(D); int cnt = 0;
    CK(cudaMemcpy(sx.data(), d_sx, D*8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sx2.data(), d_sx2, D*8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sy.data(), d_sy, D*8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sxy.data(), d_sxy, D*8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&cnt, d_cnt, 4, cudaMemcpyDeviceToHost));
    std::vector<float> sc_new(D), b_new(D), sc_old(D), b_old(D);
    CK(cudaMemcpy(sc_old.data(), M.sc_out->w, D*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b_old.data(),  M.b_out->w,  D*4, cudaMemcpyDeviceToHost));
    if (cnt > 10) {
        // Measure pre-refit loss on disjoint cal_batch (shard 487, zero val leakage!)
        bd.upload(cal_batch);
        fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
        double l_before = eval_kl_ce_batch(M, fa, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, bd.T, act_qat);
        for (int d = 0; d < D; ++d) {
            double mx = sx[d] / cnt, my = sy[d] / cnt;
            double var = sx2[d] / cnt - mx * mx;
            double cov = sxy[d] / cnt - mx * my;
            double a = (var > 1e-6) ? (cov / (var + 1e-4)) : 1.0;
            a = std::max(0.1, std::min(5.0, a));
            double b = std::max(-5.0, std::min(5.0, my - a * mx));
            sc_new[d] = float(a);
            b_new[d] = float(b);
        }
        CK(cudaMemcpy(M.sc_out->w, sc_new.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(M.b_out->w,  b_new.data(),  D*4, cudaMemcpyHostToDevice));
        double l_after = eval_kl_ce_batch(M, fa, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, bd.T, act_qat);
        if (l_after >= l_before) {
            CK(cudaMemcpy(M.sc_out->w, sc_old.data(), D*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(M.b_out->w,  b_old.data(),  D*4, cudaMemcpyHostToDevice));
            printf("  [AFFINE-REFIT] REJECTED (cal %.4f -> %.4f), kept existing sc_out/b_out\n", l_before, l_after);
        } else {
            printf("  [AFFINE-REFIT] ACCEPTED (cal %.4f -> %.4f) across %d valid tok (eta=%.3f)\n", l_before, l_after, cnt, eta);
        }
    }
    cudaFree(d_sx); cudaFree(d_sx2); cudaFree(d_sy); cudaFree(d_sxy); cudaFree(d_cnt); cudaFree(d_hr);
}

// -----------------------------------------------------------------------------
// Load Streaming UORD Batches into Host RAM
// -----------------------------------------------------------------------------
static std::vector<UordBatch> preload_uord_batches(const std::string& uord_dir, int B, int S, int64_t target_tokens, int start_shard = 0) {
    UordStream us; us.dir = uord_dir; us.open_shard(start_shard);
    int n_batches = int(std::max<int64_t>(1, target_tokens / int64_t(B * S)));
    std::vector<UordBatch> out(n_batches);
    for (int i = 0; i < n_batches; ++i) us.next_batch(B, S, out[i]);
    printf("[DATA] loaded %d batches (B=%d S=%d -> %.2fM raw tok) from %s\n",
           n_batches, B, S, double(n_batches) * B * S / 1e6, uord_dir.c_str());
    return out;
}

// -----------------------------------------------------------------------------
// Mode 2 (T3-B): One-Pass 72,000-Expert + Top1 + INT4 Affine Refit on TG1-A Core
// -----------------------------------------------------------------------------
static int run_tile_experts(
    const std::string& bank, const std::string& ro, const std::string& uord_dir,
    const std::string& data_path, const std::string& init_ckpt, const std::string& out_ckpt,
    int64_t target_tokens, int act_qat, int rounds, bool reinit_u
) {
    printf("=== T3-B: ONE-PASS 72,000-EXPERT + INT%d REFIT (ZERO BACKPROP, ZERO ADAMW) ===\n", act_qat ? act_qat : 32);
    auto wall_t0 = std::chrono::steady_clock::now();
    FrozenAssets fa; fa.load(bank, ro);
    TG1Model M; M.init(); M.load_ckpt(init_ckpt);
    cache_all_1p(M);
    ReadoutTargetOp rop; rop.build(fa, M.cub);

    const int B = 16, S = 512, T = B * S, T_up = T / CHUNK_S;
    T3WS W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, B);
    std::vector<int> soff(B), slen(B, S); for (int b = 0; b < B; ++b) soff[b] = b * S;
    sm.upload(soff, slen, T);
    BatchDev bd; bd.alloc(B, S);

    auto val_seqs = load_val_seqs(data_path);
    auto batches = preload_uord_batches(uord_dir, B, S, target_tokens, 0);
    auto cal_vec = preload_uord_batches(uord_dir, B, S, int64_t(T), 487);
    const UordBatch& cal_batch = cal_vec[0];

    size_t fb = 0, tb = 0; CK(cudaMemGetInfo(&fb, &tb));
    printf("[VRAM] used=%.2f GiB / %.2f GiB\n", double(tb - fb)/1073741824.0, double(tb)/1073741824.0);

    // Baseline eval (both FP32-act and INT-act)
    auto v0_fp = eval_t3_val(M, fa, W, val_seqs, 0, true);
    auto v0_q  = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
    printf("[EVAL BASE FP32-ACT] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n",
           v0_fp.dense_2p, v0_fp.pq_hyb, v0_fp.top1, v0_fp.top5);
    printf("[EVAL BASE INT%d-ACT] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n",
           act_qat, v0_q.dense_2p, v0_q.pq_hyb, v0_q.top1, v0_q.top5);
    fflush(stdout);

    float* d_hr; CK(cudaMalloc(&d_hr, size_t(T)*D*4));
    for (int rnd = 0; rnd < rounds; ++rnd) {
        printf("\n--- T3-B ROUND %d/%d (ZERO BACKPROP, sm.T=%d) ---\n", rnd + 1, rounds, sm.T);
        // 1. Guarded affine refit
        refit_final_affine_onepass(M, fa, rop, W, sm, batches, bd, cal_batch, act_qat, 0.025f);
        auto va = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+AFFINE] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, va.dense_2p, va.pq_hyb, va.top1, va.top5);
        fflush(stdout);

        // 2. Tile Lower-R4 2I x 2I moe[4] (14,400 experts)
        auto fn_lo = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, float* d_base, int* d_val) {
            bd.upload(ub);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            CK(cudaMemcpy(d_in, W.tmp_d2, size_t(T)*D*4, cudaMemcpyDeviceToDevice)); // top0_out
            CK(cudaMemcpy(d_base, d_hr, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
            CK(cudaMemcpy(d_tgt_dh, W.dh_raw, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_val, bd.d_valid, T*4, cudaMemcpyDeviceToDevice));
        };
        tile_moe_2i2i_onepass(M, M.moe[4], W, sm, bd, "moe4_lower", batches, cal_batch, fn_lo, T, act_qat, reinit_u, true, true, rop, fa, false);
        auto vm4 = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+MOE4  ] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, vm4.dense_2p, vm4.pq_hyb, vm4.top1, vm4.top5);
        fflush(stdout);

        // 3. Tile Upper-R4 moe[0..3] (57,600 experts, chunk-rate S=16 causal target!)
        for (int m = 0; m < N_UP_M; ++m) {
            auto fn_up = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, float* d_base, int* d_val) {
                (void)d_base;
                bd.upload(ub);
                fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
                compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
                k_t3_causal_chunk_target<<<(size_t(T_up)*D+255)/256, 256>>>(W.dh_raw, bd.d_valid, d_tgt_dh, T_up);
                k_t3_pool_valid_up<<<(T_up+255)/256, 256>>>(bd.d_valid, d_val, T_up);
                const float* huq = maybe_qact(W.h_up_cur[m], W.act_q, T_up, D, act_qat);
                gemm_f32(M.cub, huq, M.clr[m].W_cl->wq, W.ba.cl_logits, T_up, N_CL, D);
                k_cl06_route_fwd<<<T_up, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_up, 0);
                k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba.cl_f, W.ba.x_in_cl, T_up, D, 0);
                fwd_block_qact(M.cub, M.blk[1 + (m & 1)], W.ba, W.act_q, W.ba.x_in_cl, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, true, act_qat);
                k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.ba.out, W.ba.cl_f, W.ba.y_blk_unrot, T_up, D, 1);
                k_cl06_blend_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba.y_blk_unrot, W.ba.cl_g, d_in, T_up, D);
            };
            char lbl[32]; snprintf(lbl, sizeof(lbl), "moe%d_upper", m);
            tile_moe_2i2i_onepass(M, M.moe[m], W, sm, bd, lbl, batches, cal_batch, fn_up, T_up, act_qat, reinit_u, true, true, rop, fa, true);
        }
        auto vup = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+UPMOE ] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, vup.dense_2p, vup.pq_hyb, vup.top1, vup.top5);
        fflush(stdout);

        // 4. Closed-form guarded refit of blk[0], blk[3], blk[4] W_o and W_d
        auto fn_bot = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, int* d_val) {
            bd.upload(ub);
            k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, bd.d_toks, d_in, T, D);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
            CK(cudaMemcpy(d_tgt_dh, W.dh_raw, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_val, bd.d_valid, T*4, cudaMemcpyDeviceToDevice));
        };
        tile_block_wo_wd_onepass(M, fa, M.blk[0], W, sm, bd, cal_batch, "blk0_bot", batches, fn_bot, T, act_qat, true);
        auto fn_top0 = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, int* d_val) {
            bd.upload(ub);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            CK(cudaMemcpy(d_in, W.h_inj, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
            CK(cudaMemcpy(d_tgt_dh, W.dh_raw, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_val, bd.d_valid, T*4, cudaMemcpyDeviceToDevice));
        };
        tile_block_wo_wd_onepass(M, fa, M.blk[3], W, sm, bd, cal_batch, "blk3_top0", batches, fn_top0, T, act_qat, true);
        auto fn_top1 = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, int* d_val) {
            bd.upload(ub);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            CK(cudaMemcpy(d_in, W.ma.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
            CK(cudaMemcpy(d_tgt_dh, W.dh_raw, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_val, bd.d_valid, T*4, cudaMemcpyDeviceToDevice));
        };
        tile_block_wo_wd_onepass(M, fa, M.blk[4], W, sm, bd, cal_batch, "blk4_top1", batches, fn_top1, T, act_qat, true);
        refit_final_affine_onepass(M, fa, rop, W, sm, batches, bd, cal_batch, act_qat, 0.02f);
        auto vf = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+FINAL ] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, vf.dense_2p, vf.pq_hyb, vf.top1, vf.top5);
        fflush(stdout);
    }

    // Equal-compute NULL control: shuffle moe[4] alpha rows and measure!
    std::vector<float> tiled_al4(M.moe[4].alpha->n), shuf_al4(M.moe[4].alpha->n);
    CK(cudaMemcpy(tiled_al4.data(), M.moe[4].alpha->w, tiled_al4.size()*4, cudaMemcpyDeviceToHost));
    for (int e = 0; e < NE_2I2I; ++e) {
        int src_e = (e * 4999 + 1234) % NE_2I2I;
        std::memcpy(shuf_al4.data() + size_t(e)*R_E, tiled_al4.data() + size_t(src_e)*R_E, R_E*4);
    }
    CK(cudaMemcpy(M.moe[4].alpha->w, shuf_al4.data(), shuf_al4.size()*4, cudaMemcpyHostToDevice));
    auto vn = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
    printf("[NULL-CTRL SHUF-MOE4-ALPHA] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", vn.dense_2p, vn.pq_hyb, vn.top1, vn.top5);
    CK(cudaMemcpy(M.moe[4].alpha->w, tiled_al4.data(), tiled_al4.size()*4, cudaMemcpyHostToDevice));

    M.save_ckpt(out_ckpt);
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    printf("[SAVED] %s | wall=%.1fs | eff_stream_tps=%.1f tok/s\n", out_ckpt.c_str(), wall_s,
           double(batches.size()) * T * rounds / std::max(0.1, wall_s));
    printf("=== T3B_TILE_EXPERTS_DONE ===\n");
    cudaFree(d_hr);
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 3 (T3-A): Pure Zero-Gradient Full-Model One-Pass Tiling From Scratch!
// Starts from ZERO trained trunk weights (only frozen V32 emb_2p + TG0-A3 readout).
// -----------------------------------------------------------------------------
static int run_tile_full_zerograd(
    const std::string& bank, const std::string& ro, const std::string& uord_dir,
    const std::string& data_path, const std::string& out_ckpt,
    int64_t target_tokens, int act_qat, int rounds
) {
    printf("=== T3-A: PURE ZERO-GRADIENT FULL-MODEL ONE-PASS TILING (INT%d, rounds=%d) ===\n", act_qat ? act_qat : 32, rounds);
    auto wall_t0 = std::chrono::steady_clock::now();
    FrozenAssets fa; fa.load(bank, ro);
    TG1Model M; M.init();
    // Initialize harmonic S^3 filters (L=1..8 Sobolev), geometric rotors, multi-scale V11-F decays
    for (int b = 0; b < N_PHYS_BLK; ++b) {
        std::vector<float> gs(H_S3 * 9, 0.0f), om(H_S3 * 3, 0.0f), gv(H_S3, 0.0f);
        for (int h = 0; h < H_S3; ++h) {
            gs[h * 9 + 1] = 0.125f;
            gs[h * 9 + 2] = 0.03f;
            gs[h * 9 + 4] = 0.01f;
            double rate = 0.05 * std::pow(0.61803398875, double(h) / 4.0);
            om[h * 3 + 0] = float(rate); om[h * 3 + 1] = float(rate * 0.5); om[h * 3 + 2] = float(-rate * 0.25);
            gv[h] = -1.5f + 3.0f * float(h) / float(H_S3 - 1);
        }
        CK(cudaMemcpy(M.blk[b].g_s3->w, gs.data(), gs.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(M.blk[b].omega->w, om.data(), om.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(M.blk[b].g_v11f->w, gv.data(), gv.size()*4, cudaMemcpyHostToDevice));
        // Zero output projections so sequential greedy boosting starts clean!
        CK(cudaMemset(M.blk[b].wo->w, 0, M.blk[b].wo->n * 4));
        CK(cudaMemset(M.blk[b].wd->w, 0, M.blk[b].wd->n * 4));
    }
    for (int b = 0; b < N_MOE_B; ++b) {
        CK(cudaMemset(M.moe[b].alpha->w, 0, M.moe[b].alpha->n * 4));
        std::vector<float> gsc(D, 1.0f);
        CK(cudaMemcpy(M.moe[b].gate_sc->w, gsc.data(), D*4, cudaMemcpyHostToDevice));
    }
    cache_all_1p(M);
    ReadoutTargetOp rop; rop.build(fa, M.cub);
    cusolverDnHandle_t cusol; CS(cusolverDnCreate(&cusol));

    const int B = 16, S = 512, T = B * S, T_up = T / CHUNK_S;
    T3WS W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, B);
    std::vector<int> soff(B), slen(B, S); for (int b = 0; b < B; ++b) soff[b] = b * S;
    sm.upload(soff, slen, T);
    BatchDev bd; bd.alloc(B, S);

    auto val_seqs = load_val_seqs(data_path);
    auto batches = preload_uord_batches(uord_dir, B, S, target_tokens, 0);
    auto cal_vec = preload_uord_batches(uord_dir, B, S, int64_t(T), 487);
    const UordBatch& cal_batch = cal_vec[0];

    auto v0 = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
    printf("[EVAL BLANK-INIT INT%d] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n",
           act_qat, v0.dense_2p, v0.pq_hyb, v0.top1, v0.top5);
    fflush(stdout);

    float* d_hr; CK(cudaMalloc(&d_hr, size_t(T)*D*4));
    for (int rnd = 0; rnd < rounds; ++rnd) {
        printf("\n--- T3-A ZERO-GRAD ROUND %d/%d (sm.T=%d) ---\n", rnd + 1, rounds, sm.T);
        // 1. Fit Lower-R4 bottom block (blk[0]: PCA/cross-cov init on rnd 0 + guarded W_o, W_d)
        auto fn_bot = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, int* d_val) {
            bd.upload(ub);
            k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, bd.d_toks, d_in, T, D);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
            CK(cudaMemcpy(d_tgt_dh, W.dh_raw, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_val, bd.d_valid, T*4, cudaMemcpyDeviceToDevice));
        };
        if (rnd == 0) tile_block_init_pca_crosscov(M, M.blk[0], W, "blk0_bot", batches, fn_bot, T, act_qat, cusol);
        tile_block_wo_wd_onepass(M, fa, M.blk[0], W, sm, bd, cal_batch, "blk0_bot", batches, fn_bot, T, act_qat, rnd > 0);
        auto v1 = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+BOT   ] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, v1.dense_2p, v1.pq_hyb, v1.top1, v1.top5);
        fflush(stdout);

        // 2. Fit Upper-R4 (4 macro-blocks: Cl+(0,6) + blk[1/2] PCA/W_o/W_d + balanced PK routers + 2I x 2I!)
        for (int m = 0; m < N_UP_M; ++m) {
            auto fn_up_blk = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, int* d_val) {
                bd.upload(ub);
                fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
                compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
                k_t3_causal_chunk_target<<<(size_t(T_up)*D+255)/256, 256>>>(W.dh_raw, bd.d_valid, d_tgt_dh, T_up);
                k_t3_pool_valid_up<<<(T_up+255)/256, 256>>>(bd.d_valid, d_val, T_up);
                const float* huq = maybe_qact(W.h_up_cur[m], W.act_q, T_up, D, act_qat);
                gemm_f32(M.cub, huq, M.clr[m].W_cl->wq, W.ba.cl_logits, T_up, N_CL, D);
                k_cl06_route_fwd<<<T_up, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_up, 0);
                k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba.cl_f, d_in, T_up, D, 0);
            };
            if (rnd == 0 && m < 2) {
                char blbl[32]; snprintf(blbl, sizeof(blbl), "blk%d_up", 1 + m);
                tile_block_init_pca_crosscov(M, M.blk[1 + m], W, blbl, batches, fn_up_blk, T_up, act_qat, cusol);
                tile_block_wo_wd_onepass(M, fa, M.blk[1 + m], W, sm, bd, cal_batch, blbl, batches, fn_up_blk, T_up, act_qat, false, true);
            }
            auto get_up_in = [&](const UordBatch& ub, float* d_out_in) {
                bd.upload(ub);
                fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
                const float* huq = maybe_qact(W.h_up_cur[m], W.act_q, T_up, D, act_qat);
                gemm_f32(M.cub, huq, M.clr[m].W_cl->wq, W.ba.cl_logits, T_up, N_CL, D);
                k_cl06_route_fwd<<<T_up, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_up, 0);
                k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba.cl_f, W.ba.x_in_cl, T_up, D, 0);
                fwd_block_qact(M.cub, M.blk[1 + (m & 1)], W.ba, W.act_q, W.ba.x_in_cl, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, true, act_qat);
                k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.ba.out, W.ba.cl_f, W.ba.y_blk_unrot, T_up, D, 1);
                k_cl06_blend_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba.y_blk_unrot, W.ba.cl_g, d_out_in, T_up, D);
            };
            if (rnd == 0) fit_balanced_pk_router(M, M.moe[m], batches, get_up_in, T_up, act_qat, cusol);
            auto fn_up = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, float* d_base, int* d_val) {
                (void)d_base;
                get_up_in(ub, d_in);
                compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
                k_t3_causal_chunk_target<<<(size_t(T_up)*D+255)/256, 256>>>(W.dh_raw, bd.d_valid, d_tgt_dh, T_up);
                k_t3_pool_valid_up<<<(T_up+255)/256, 256>>>(bd.d_valid, d_val, T_up);
            };
            char lbl[32]; snprintf(lbl, sizeof(lbl), "moe%d_upper", m);
            tile_moe_2i2i_onepass(M, M.moe[m], W, sm, bd, lbl, batches, cal_batch, fn_up, T_up, act_qat, rnd == 0, rnd > 0, true, rop, fa, true);
        }
        auto vu = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+UPR4  ] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, vu.dense_2p, vu.pq_hyb, vu.top1, vu.top5);
        fflush(stdout);

        // 3. Fit top0 (blk[3]: PCA/cross-cov init on rnd 0 + guarded W_o, W_d)
        auto fn_top0 = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, int* d_val) {
            bd.upload(ub);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            CK(cudaMemcpy(d_in, W.h_inj, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
            CK(cudaMemcpy(d_tgt_dh, W.dh_raw, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_val, bd.d_valid, T*4, cudaMemcpyDeviceToDevice));
        };
        if (rnd == 0) tile_block_init_pca_crosscov(M, M.blk[3], W, "blk3_top0", batches, fn_top0, T, act_qat, cusol);
        tile_block_wo_wd_onepass(M, fa, M.blk[3], W, sm, bd, cal_batch, "blk3_top0", batches, fn_top0, T, act_qat, rnd > 0);
        auto vt0 = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+TOP0  ] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, vt0.dense_2p, vt0.pq_hyb, vt0.top1, vt0.top5);
        fflush(stdout);

        // 4. Fit Lower-R4 2I x 2I (moe[4]: balanced PK router + U + V + 14,400 alpha!)
        auto get_lo_in = [&](const UordBatch& ub, float* d_out_in) {
            bd.upload(ub);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            CK(cudaMemcpy(d_out_in, W.tmp_d2, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
        };
        if (rnd == 0) fit_balanced_pk_router(M, M.moe[4], batches, get_lo_in, T, act_qat, cusol);
        auto fn_lo = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, float* d_base, int* d_val) {
            get_lo_in(ub, d_in);
            CK(cudaMemcpy(d_base, d_hr, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
            CK(cudaMemcpy(d_tgt_dh, W.dh_raw, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_val, bd.d_valid, T*4, cudaMemcpyDeviceToDevice));
        };
        tile_moe_2i2i_onepass(M, M.moe[4], W, sm, bd, "moe4_lower", batches, cal_batch, fn_lo, T, act_qat, rnd == 0, rnd > 0, true, rop, fa, false);
        auto vm4 = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+MOE4  ] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, vm4.dense_2p, vm4.pq_hyb, vm4.top1, vm4.top5);
        fflush(stdout);

        // 5. Fit top1 (blk[4]: PCA/cross-cov init on rnd 0 + guarded W_o, W_d + affine refit)
        auto fn_top1 = [&](const UordBatch& ub, float* d_in, float* d_tgt_dh, int* d_val) {
            bd.upload(ub);
            fwd_full_to_top(M, fa, W, sm, bd.d_toks, true, act_qat, d_hr, bd.T);
            CK(cudaMemcpy(d_in, W.ma.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            compute_target_dh(M, fa, rop, W, d_hr, bd.d_tgt, bd.d_valid, bd.d_cids, bd.d_q88, T, act_qat);
            CK(cudaMemcpy(d_tgt_dh, W.dh_raw, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_val, bd.d_valid, T*4, cudaMemcpyDeviceToDevice));
        };
        if (rnd == 0) tile_block_init_pca_crosscov(M, M.blk[4], W, "blk4_top1", batches, fn_top1, T, act_qat, cusol);
        tile_block_wo_wd_onepass(M, fa, M.blk[4], W, sm, bd, cal_batch, "blk4_top1", batches, fn_top1, T, act_qat, rnd > 0);
        refit_final_affine_onepass(M, fa, rop, W, sm, batches, bd, cal_batch, act_qat, 0.025f);
        auto vf = eval_t3_val(M, fa, W, val_seqs, act_qat, true);
        printf("[EVAL R%d+FINAL ] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%%\n", rnd+1, vf.dense_2p, vf.pq_hyb, vf.top1, vf.top5);
        fflush(stdout);
    }

    M.save_ckpt(out_ckpt);
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    printf("[SAVED] %s | wall=%.1fs | eff_stream_tps=%.1f tok/s\n", out_ckpt.c_str(), wall_s,
           double(batches.size()) * T * rounds / std::max(0.1, wall_s));
    printf("=== T3A_ZEROGRAD_FULL_DONE ===\n");
    cusolverDnDestroy(cusol);
    cudaFree(d_hr);
    return 0;
}

} // namespace t3

int main(int argc, char** argv) {
    using namespace t3;
    std::string mode = "check-target";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string ro = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string uord_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/uord_250m";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string init_ckpt = "/mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/tg1_canonical_4k_best.bin";
    std::string out_ckpt = "/mnt/nvme2tb/claude/uor-native/runs/t3-onepass-tile/t3_out.bin";
    int64_t tokens = 10000000;
    int act_qat = 4, rounds = 1;
    bool reinit_u = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) ro = argv[++i];
        else if (a == "--uord" && i+1<argc) uord_dir = argv[++i];
        else if (a == "--data" && i+1<argc) data_path = argv[++i];
        else if (a == "--init-ckpt" && i+1<argc) init_ckpt = argv[++i];
        else if (a == "--out-ckpt" && i+1<argc) out_ckpt = argv[++i];
        else if (a == "--tokens" && i+1<argc) tokens = std::atoll(argv[++i]);
        else if (a == "--act-qat" && i+1<argc) act_qat = std::atoi(argv[++i]);
        else if (a == "--rounds" && i+1<argc) rounds = std::atoi(argv[++i]);
        else if (a == "--reinit-u") reinit_u = true;
    }
    if (mode == "check-target") return run_check_target(bank, ro, init_ckpt, data_path, uord_dir);
    if (mode == "tile-experts") return run_tile_experts(bank, ro, uord_dir, data_path, init_ckpt, out_ckpt, tokens, act_qat, rounds, reinit_u);
    if (mode == "tile-full") return run_tile_full_zerograd(bank, ro, uord_dir, data_path, out_ckpt, tokens, act_qat, rounds);
    fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 1;
}
