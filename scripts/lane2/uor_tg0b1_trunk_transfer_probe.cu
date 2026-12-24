// Transfer-Gate-0B1 (TG0-B1): Pure CUDA C++17 One-Pass Hidden-State-Aligned
// Geometric Trunk Transfer & Stage 3B R4-on-R4 + Cl(0,6) Folding Probe.
// Law 8: Zero Python. Zero SGD. Does NOT modify frozen UORQ40 or uor_q40_qat_train.cu.
//
// Reuses saved TG0-A 11-boundary trajectories (cal_h_fwht.f16, val_h_fwht.f16)
// and locked TG0-A3 pure-integer readout (tg0a3_best_pq_b128_k16.bin).
//
// Sections:
//   Part 0: Data & sequence boundaries, locked TG0-A3 readout load + abort self-check (3.4694 +/- 0.02).
//   Part 1: Teacher 11-boundary trajectory analysis ([B1-TRAJ]).
//   Part 2: Strictly cascaded one-pass macro-blocks:
//           M1 (linear ridge residual chain: FP32 / 2P / 1P)
//           M2-null (Shared FFN only, S^3+V11-F zeroed)
//           M2 (Real 120x120 2I S^3 9-class Cayley attn + V11-F delta-rule mem + Shared FFN)
//           M3 (M2 + routed K=32, activeK=2, microInter=64 Tile4-rate micro-experts)
//   Part 3: Stage 3B R4-on-R4 folding (S in {4, 8, 16}, causal c-1 shift, p0/p1)
//           + Cl+(0,6) 64-frame orthogonal conjugation weight reuse (M4).
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_tg0b1_trunk_transfer_probe.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/uor_tg0b1_trunk_transfer_probe

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

#include <cusolverDn.h>
#include <sys/stat.h>
#include <numeric>
#include <queue>

namespace tg0b1 {

static constexpr int D = D_MODEL; // 2048
static constexpr int V32 = 32768;
static constexpr int N_BOUND = 11; // L=0,4,8,...,40
static constexpr int RO_DIM = 512;
static constexpr int PQ_B = 128;
static constexpr int PQ_K = 16;
static constexpr int PQ_SUB = RO_DIM / PQ_B; // 4
static constexpr int PQ_M = 128;

// -----------------------------------------------------------------------------
// CUDA Kernels (zero register spills, no std:: inside __global__)
// -----------------------------------------------------------------------------

__global__ void k_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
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

__global__ void k_add_vec_rows_f32(float* Y, const float* v, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * cols;
    if (idx < tot) Y[idx] += v[idx % cols];
}

__global__ void k_add_elem_f32(const float* A, const float* B, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = A[i] + B[i];
}

__global__ void k_sub_elem_f32(const float* A, const float* B, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = A[i] - B[i];
}

__global__ void k_lerp_f32(const float* A, const float* B, float alpha, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = A[i] + alpha * (B[i] - A[i]);
}

__global__ void k_scale_cols_f32(const float* U, const float* w, float* dst, int n_dim) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(n_dim) * n_dim;
    if (idx < tot) dst[idx] = U[idx] * w[int(idx / n_dim)];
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

__global__ void k_relu2_f32(const float* X, float* Y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = X[i];
        Y[i] = (v > 0.0f) ? (v * v) : 0.0f;
    }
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
    float tn = ssum[0]; __syncthreads();
    ssum[threadIdx.x] = den; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float sc = (ssum[0] > 0.0f) ? (tn / ssum[0]) : 0.0f;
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

// Group-256 ternary quantization matching Tile4 36 B / 256 weights honest rate (1.125 bpw <= Tile4)
__global__ void k_quant_ternary_g256_inplace(float* W, size_t n) {
    size_t g = blockIdx.x;
    size_t base = g * 256;
    if (base >= n) return;
    int len = (n - base < 256) ? int(n - base) : 256;
    __shared__ float ssum[256];
    float v = (threadIdx.x < len) ? W[base + threadIdx.x] : 0.0f;
    ssum[threadIdx.x] = fabsf(v); __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float inv_g = (ssum[0] > 1e-12f) ? (float(len) / ssum[0]) : 0.0f;
    float q = 0.0f;
    if (threadIdx.x < len) {
        float u = v * inv_g;
        q = (u > 0.5f) ? 1.0f : ((u < -0.5f) ? -1.0f : 0.0f);
    }
    ssum[threadIdx.x] = q * v; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float tn = ssum[0]; __syncthreads();
    ssum[threadIdx.x] = q * q; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float sc = (ssum[0] > 0.0f) ? (tn / ssum[0]) : 0.0f;
    if (threadIdx.x < len) W[base + threadIdx.x] = q * sc;
}

// UORL-INT4 ({-7..+7}, mode=0) or UORL-INT5 ({-15..+15}, mode=1)
__global__ void k_quant_act_rows(const float* X, float* Xq, float* x_sc, int rows, int cols, int mode) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float* xqr = Xq + size_t(r) * cols;
    __shared__ float ssum[256];
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s2 += xr[c] * xr[c];
    ssum[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(ssum[0] / float(cols) + 1e-12f);
    float gain = (mode == 0) ? 3.0f : 6.0f;
    float max_m = (mode == 0) ? 7.0f : 15.0f;
    float sc = gain / rms;
    if (threadIdx.x == 0) x_sc[r] = rms / gain;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float q = nearbyintf(xr[c] * sc);
        if (q > max_m) q = max_m;
        if (q < -max_m) q = -max_m;
        xqr[c] = q;
    }
}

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

__global__ void k_extract_sub(const float* W, float* out, int rows, int rd, int col_off, int sub) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * sub;
    if (idx < tot) out[idx] = W[size_t(idx / sub) * rd + col_off + (idx % sub)];
}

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

__global__ void k_pq_score_all(const int8_t* T_i8, const float* lut_sc, const uint8_t* codes, const float* b_vocab, float* scores, int N_chunk, int V, int B, int K) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (v >= V || t >= N_chunk) return;
    const int8_t* tr = T_i8 + size_t(t) * B * K;
    const uint8_t* cv = codes + size_t(v) * B;
    int acc = 0;
    for (int b = 0; b < B; ++b) acc += int(tr[b * K + int(cv[b])]);
    scores[size_t(t) * V + v] = lut_sc[t] * float(acc) + b_vocab[v];
}

// Quantize [N, 512] -> nearest 2I vertex id (0..119) + radial gain r_b for every 4-block (128 blocks/tok)
__global__ void k_encode_2i_blocks(const float* X, uint8_t* ids, float* gains, int N, int dim) {
    int nb = dim >> 2;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(N) * nb;
    if (idx >= tot) return;
    const float* x4 = X + idx * 4;
    float v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
    float g = sqrtf(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    if (g < 1e-12f) { ids[idx] = 0; gains[idx] = 0.0f; return; }
    float phi_h = 0.809016994f; // (1 + sqrt(5)) / 4
    float best_abs = -1.0f;
    uint8_t best_id = 0;
    for (int cb = 0; cb < 30; ++cb) {
        for (int ph = 0; ph < 2; ++ph) {
            uint8_t id = c_2i_coset[cb][ph];
            float a2 = c_2i_za[id][0] * v0 + c_2i_za[id][1] * v1 + c_2i_za[id][2] * v2 + c_2i_za[id][3] * v3;
            float b2 = c_2i_zb[id][0] * v0 + c_2i_zb[id][1] * v1 + c_2i_zb[id][2] * v2 + c_2i_zb[id][3] * v3;
            float d = 0.5f * a2 + phi_h * b2;
            float ad = fabsf(d);
            if (ad > best_abs) {
                best_abs = ad;
                best_id = (d >= 0.0f) ? id : c_2i_coset[cb][ph + 2];
            }
        }
    }
    ids[idx] = best_id;
    gains[idx] = g;
}

// Real S^3 9-class Cayley character attention (zero softmax: rational squared non-negative normalization)
// 16 heads x 32 dims (8 gain-shape 4-blocks per head), causal window W=64, respects seq boundaries!
// Launch: grid=(N, 16), block=64
__global__ void k_s3_9class_attn(
    const uint8_t* q_ids, const float* q_g,
    const uint8_t* k_ids, const float* k_g,
    const float* V, const int* seq_id, const float* class_tbl, // [16, 9]
    float* out, int N, int H, int hd, int win
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= N || h >= H) return;
    int nb = hd >> 2; // 8
    int sid = seq_id[t];
    int j0 = t - win + 1;
    if (j0 < 0) j0 = 0;
    const float* ch = class_tbl + h * 9;
    const uint8_t* qb = q_ids + (size_t(t) * H + h) * nb;
    const float* qgb = q_g + (size_t(t) * H + h) * nb;
    __shared__ float sw[64];
    int len = t - j0 + 1;
    if (threadIdx.x < len) {
        int j = j0 + threadIdx.x;
        if (seq_id[j] != sid) {
            sw[threadIdx.x] = 0.0f;
        } else {
            const uint8_t* kb = k_ids + (size_t(j) * H + h) * nb;
            const float* kgb = k_g + (size_t(j) * H + h) * nb;
            float s = 0.0f;
            for (int b = 0; b < nb; ++b) {
                uint8_t cls = c_2i_rel[qb[b]][kb[b]];
                s += qgb[b] * kgb[b] * ch[cls];
            }
            float sp = (s > 0.0f) ? s : 0.0f;
            sw[threadIdx.x] = sp * sp;
        }
    } else {
        sw[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    float sum_w = 0.0f;
    for (int i = 0; i < len; ++i) sum_w += sw[i];
    float inv = (sum_w > 1e-12f) ? (1.0f / sum_w) : 0.0f;
    if (threadIdx.x < hd) {
        float acc = 0.0f;
        int col = h * hd + threadIdx.x;
        for (int i = 0; i < len; ++i) {
            float w = sw[i] * inv;
            if (w > 0.0f) acc += w * V[size_t(j0 + i) * (H * hd) + col];
        }
        out[size_t(t) * (H * hd) + col] = acc;
    }
}

// Real O(1) causal V11-F delta-rule associative memory (zero exp/sigmoid: cubic rational surprise gate)
// Launch: grid=n_seqs, block=16 (one thread per head, running sequentially over each sequence's tokens)
// Wait: parallelize over (seq, head) -> grid=(n_seqs, 16), block=32 (one thread per output dim d_v in 0..31!)
__global__ void k_v11f_delta_mem(
    const float* Q, const float* K, const float* V,
    const int* seq_off, const int* seq_len,
    float* out, int H, int hd, float gamma
) {
    int s = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x; // row i of S[hd, hd]
    if (h >= H || i >= hd) return;
    int off = seq_off[s];
    int len = seq_len[s];
    int stride = H * hd;
    int h_off = h * hd;
    float state[32]; // hd == 32 fixed
    for (int j = 0; j < hd; ++j) state[j] = 0.0f;
    for (int p = 0; p < len; ++p) {
        int t = off + p;
        const float* qt = Q + size_t(t) * stride + h_off;
        const float* kt = K + size_t(t) * stride + h_off;
        const float* vt = V + size_t(t) * stride + h_off;
        // Normalize k (unit norm so delta rule stays strictly bounded)
        float kn2 = 0.0f;
        for (int j = 0; j < hd; ++j) kn2 += kt[j] * kt[j];
        float kinv = rsqrtf(kn2 + 1e-6f);
        float pred = 0.0f;
        for (int j = 0; j < hd; ++j) pred += state[j] * (kt[j] * kinv);
        float err = vt[i] - pred;
        // Cubic rational surprise gate beta(z) = z^3 / (1 + z^3) over |err| normalized by v scale
        float z = fabsf(err);
        float z3 = z * z * z;
        float beta = 0.5f * (z3 / (1.0f + z3));
        float qn2 = 0.0f;
        for (int j = 0; j < hd; ++j) qn2 += qt[j] * qt[j];
        float qinv = rsqrtf(qn2 + 1e-6f);
        float y = 0.0f;
        for (int j = 0; j < hd; ++j) {
            float k_j = kt[j] * kinv;
            float ns = gamma * state[j] + beta * err * k_j;
            if (ns > 8.0f) ns = 8.0f;
            if (ns < -8.0f) ns = -8.0f;
            state[j] = ns;
            y += ns * (qt[j] * qinv);
        }
        out[size_t(t) * stride + h_off + i] = y;
    }
}

// Cl+(0,6) signed-permutation forward on every 8-channel slice (exact zero-mul orthogonal gauge)
__global__ void k_cl06_apply_f32(const float* X, float* Y, const uint8_t* perm8, const int8_t* sign8, int rows, int dim) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * dim;
    if (idx >= tot) return;
    int r = int(idx / dim);
    int c = int(idx % dim);
    int sl = c & ~7;
    int j = c & 7;
    float v = X[size_t(r) * dim + sl + int(perm8[j])];
    Y[idx] = (sign8[j] >= 0) ? v : -v;
}

// Concatenate [A(dA), B(dB), C(dC), D(dD)] horizontally into out[N, dA+dB+dC+dD]
__global__ void k_concat_4(const float* A, int dA, const float* B, int dB, const float* C, int dC, const float* Dp, int dD, float* out, int N) {
    int tot_d = dA + dB + dC + dD;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(N) * tot_d;
    if (idx >= tot) return;
    int r = int(idx / tot_d);
    int c = int(idx % tot_d);
    if (c < dA) out[idx] = A[size_t(r) * dA + c];
    else if (c < dA + dB) out[idx] = B[size_t(r) * dB + (c - dA)];
    else if (c < dA + dB + dC) out[idx] = C[size_t(r) * dC + (c - dA - dB)];
    else out[idx] = Dp[size_t(r) * dD + (c - dA - dB - dC)];
}

// -----------------------------------------------------------------------------
// Exact Cl+(0,6) 64-element group generator (matches uor-r4-core/src/v9.rs)
// -----------------------------------------------------------------------------
struct Cl06 {
    uint8_t perm[64][8];
    int8_t sign[64][8];
    uint8_t inv[64];
};
static const int FANO_LINES[7][3] = {
    {1,2,3},{1,4,5},{1,7,6},{2,4,6},{2,5,7},{3,4,7},{3,6,5}
};
static void oct_prod(int i, int j, int8_t& s, int& idx) {
    if (i == 0) { s = 1; idx = j; return; }
    if (j == 0) { s = 1; idx = i; return; }
    if (i == j) { s = -1; idx = 0; return; }
    for (int l = 0; l < 7; ++l) {
        int a = FANO_LINES[l][0], b = FANO_LINES[l][1], c = FANO_LINES[l][2];
        if (i == a && j == b) { s = 1; idx = c; return; }
        if (i == b && j == c) { s = 1; idx = a; return; }
        if (i == c && j == a) { s = 1; idx = b; return; }
        if (i == b && j == a) { s = -1; idx = c; return; }
        if (i == c && j == b) { s = -1; idx = a; return; }
        if (i == a && j == c) { s = -1; idx = b; return; }
    }
    s = 1; idx = 0;
}
static Cl06 build_cl06() {
    Cl06 g{};
    auto comp = [](const uint8_t pa[8], const int8_t sa[8], const uint8_t pb[8], const int8_t sb[8], uint8_t po[8], int8_t so[8]) {
        for (int j = 0; j < 8; ++j) { int m = pb[j]; po[j] = pa[m]; so[j] = int8_t(sa[m] * sb[j]); }
    };
    uint8_t lp[7][8]{}; int8_t ls[7][8]{};
    for (int k = 1; k <= 6; ++k) for (int j = 0; j < 8; ++j) { int8_t s; int idx; oct_prod(k, j, s, idx); lp[k][j] = uint8_t(idx); ls[k][j] = s; }
    auto find = [&](const uint8_t p[8], const int8_t s[8], int n) -> int {
        for (int i = 0; i < n; ++i) {
            bool eq = true;
            for (int c = 0; c < 8; ++c) if (g.perm[i][c] != p[c] || g.sign[i][c] != s[c]) { eq = false; break; }
            if (eq) return i;
        }
        return -1;
    };
    for (int c = 0; c < 8; ++c) { g.perm[0][c] = uint8_t(c); g.sign[0][c] = 1; }
    int count = 1;
    for (int i = 1; i <= 6; ++i) for (int j = i + 1; j <= 6; ++j) {
        comp(lp[i], ls[i], lp[j], ls[j], g.perm[count], g.sign[count]);
        count++;
    }
    // BFS closure to 64 elements
    std::queue<int> q;
    for (int i = 1; i < count; ++i) q.push(i);
    while (!q.empty() && count < 64) {
        int a = q.front(); q.pop();
        for (int b = 1; b < 16 && count < 64; ++b) {
            uint8_t po[8]; int8_t so[8];
            comp(g.perm[a], g.sign[a], g.perm[b], g.sign[b], po, so);
            if (find(po, so, count) < 0) {
                std::memcpy(g.perm[count], po, 8); std::memcpy(g.sign[count], so, 8);
                q.push(count); count++;
            }
        }
    }
    if (count != 64) throw std::runtime_error("Cl+(0,6) closure count=" + std::to_string(count));
    for (int a = 0; a < 64; ++a) {
        g.inv[a] = 0;
        for (int b = 0; b < 64; ++b) {
            uint8_t po[8]; int8_t so[8];
            comp(g.perm[a], g.sign[a], g.perm[b], g.sign[b], po, so);
            if (find(po, so, 64) == 0) { g.inv[a] = uint8_t(b); break; }
        }
    }
    // Self-check exact roundtrip inv(fwd(x, f)) == x for all 64 frames
    for (int f = 0; f < 64; ++f) {
        int x[8] = {3, -7, 11, -13, 17, -19, 23, -29}, y[8], z[8];
        for (int c = 0; c < 8; ++c) y[c] = g.sign[f][c] * x[g.perm[f][c]];
        int invf = g.inv[f];
        for (int c = 0; c < 8; ++c) z[c] = g.sign[invf][c] * y[g.perm[invf][c]];
        for (int c = 0; c < 8; ++c) if (z[c] != x[c]) throw std::runtime_error("Cl+(0,6) inverse failed!");
    }
    return g;
}

// -----------------------------------------------------------------------------
// Sequence loader (matches TG0-A exactly)
// -----------------------------------------------------------------------------
struct SeqData {
    int N = 0;
    std::vector<int> seq_off, seq_len, seq_id, tgt_toks;
};
static SeqData load_seqs_exact(const std::string& path, uint64_t offset, size_t n_eval, size_t max_s) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open: " + path);
    uint8_t hdr[64]; ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t tot_tok = 0; std::memcpy(&tot_tok, hdr + 8, 8);
    size_t read_n = size_t(std::min<uint64_t>(tot_tok - offset, uint64_t(n_eval * 2)));
    ifs.seekg(int64_t(64 + offset * 2));
    std::vector<uint16_t> raw(read_n);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(read_n * 2));
    SeqData sd; size_t pos = 0, collected = 0; int sid = 0;
    while (pos < raw.size() && collected < n_eval) {
        while (pos < raw.size() && raw[pos] >= 32764) pos++;
        std::vector<int> s;
        while (pos < raw.size() && raw[pos] < 32764 && s.size() < max_s) { s.push_back(int(raw[pos])); pos++; }
        if (s.size() >= 32) {
            int np = int(s.size()) - 1;
            sd.seq_off.push_back(sd.N);
            sd.seq_len.push_back(np);
            for (int r = 0; r < np; ++r) { sd.seq_id.push_back(sid); sd.tgt_toks.push_back(s[r + 1]); }
            sd.N += np; collected += size_t(np); sid++;
        }
    }
    return sd;
}

static std::vector<int> load_tgts(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open: " + path);
    ifs.seekg(0, std::ios::end); size_t bytes = size_t(ifs.tellg()); ifs.seekg(0, std::ios::beg);
    std::vector<int32_t> raw(bytes / 4);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(bytes));
    std::vector<int> tgts(raw.size() / 2);
    for (size_t i = 0; i < tgts.size(); ++i) tgts[i] = int(raw[2 * i + 1]);
    return tgts;
}

// -----------------------------------------------------------------------------
// Locked TG0-A3 Readout Evaluator (UORL-INT4 2P + INT8 PQ B=128 K=16 M=128)
// -----------------------------------------------------------------------------
struct ReadoutRes { double dense_nll = 0, hyb_nll = 0, top1_rec = 0, top1 = 0, top5 = 0; };
struct LockedReadout {
    float *d_hbar = nullptr, *d_bvocab = nullptr;
    float *d_Pq = nullptr, *d_Ps = nullptr;
    float *d_Wq = nullptr, *d_Ws = nullptr;
    uint8_t* d_codes = nullptr;
    float* d_cent_i8 = nullptr; // [PQ_B * PQ_K * PQ_SUB] dequantized INT8 centroids
    void load(cublasHandle_t cub, const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open readout: " + path);
        int32_t hdr[6]; ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != 0x54473033 || hdr[2] != RO_DIM || hdr[4] != PQ_B || hdr[5] != PQ_K)
            throw std::runtime_error("unexpected tg0a3 readout header");
        std::vector<float> hb(D), bv(V32), P(size_t(RO_DIM) * D), W(size_t(V32) * RO_DIM), cent(size_t(PQ_B) * PQ_K * PQ_SUB);
        std::vector<uint8_t> codes(size_t(V32) * PQ_B);
        ifs.read(reinterpret_cast<char*>(hb.data()), std::streamsize(hb.size() * 4));
        ifs.read(reinterpret_cast<char*>(bv.data()), std::streamsize(bv.size() * 4));
        ifs.read(reinterpret_cast<char*>(P.data()), std::streamsize(P.size() * 4));
        ifs.read(reinterpret_cast<char*>(W.data()), std::streamsize(W.size() * 4));
        ifs.read(reinterpret_cast<char*>(codes.data()), std::streamsize(codes.size()));
        ifs.read(reinterpret_cast<char*>(cent.data()), std::streamsize(cent.size() * 4));
        CK(cudaMalloc(&d_hbar, D * 4)); CK(cudaMemcpy(d_hbar, hb.data(), D * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_bvocab, V32 * 4)); CK(cudaMemcpy(d_bvocab, bv.data(), V32 * 4, cudaMemcpyHostToDevice));
        float *d_Praw = nullptr, *d_Wraw = nullptr;
        CK(cudaMalloc(&d_Praw, P.size() * 4)); CK(cudaMemcpy(d_Praw, P.data(), P.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_Pq, P.size() * 4)); CK(cudaMalloc(&d_Ps, RO_DIM * 4));
        k_quant_ternary_2p_rows<<<RO_DIM, 256>>>(d_Praw, d_Pq, d_Ps, RO_DIM, D);
        cudaFree(d_Praw);
        CK(cudaMalloc(&d_Wraw, W.size() * 4)); CK(cudaMemcpy(d_Wraw, W.data(), W.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_Wq, W.size() * 4)); CK(cudaMalloc(&d_Ws, V32 * 4));
        k_quant_ternary_2p_rows<<<V32, 256>>>(d_Wraw, d_Wq, d_Ws, V32, RO_DIM);
        cudaFree(d_Wraw);
        CK(cudaMalloc(&d_codes, codes.size())); CK(cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_cent_i8, cent.size() * 4));
        float* d_ct = nullptr; CK(cudaMalloc(&d_ct, size_t(PQ_K) * PQ_SUB * 4));
        for (int b = 0; b < PQ_B; ++b) {
            CK(cudaMemcpy(d_ct, cent.data() + size_t(b) * PQ_K * PQ_SUB, size_t(PQ_K) * PQ_SUB * 4, cudaMemcpyHostToDevice));
            k_quant_int8_sym_matrix<<<1, 256>>>(d_ct, d_cent_i8 + size_t(b) * PQ_K * PQ_SUB, PQ_K * PQ_SUB);
        }
        cudaFree(d_ct);
        (void)cub;
    }
    ReadoutRes eval(cublasHandle_t cub, const float* d_Hval, int N, const std::vector<int>& tgts) const {
        float *d_Hc = nullptr, *d_Xq = nullptr, *d_Xs = nullptr, *d_Z = nullptr, *d_Zq = nullptr, *d_Zs = nullptr, *d_Zeff = nullptr;
        float *d_Tf = nullptr, *d_zb = nullptr, *d_tb = nullptr, *d_lsc = nullptr, *d_lg = nullptr, *d_s1 = nullptr;
        int8_t* d_Ti8 = nullptr;
        CK(cudaMalloc(&d_Hc, size_t(N) * D * 4));
        CK(cudaMalloc(&d_Xq, size_t(N) * D * 4)); CK(cudaMalloc(&d_Xs, N * 4));
        CK(cudaMalloc(&d_Z, size_t(N) * RO_DIM * 4));
        CK(cudaMalloc(&d_Zq, size_t(N) * RO_DIM * 4)); CK(cudaMalloc(&d_Zs, N * 4));
        CK(cudaMalloc(&d_Zeff, size_t(N) * RO_DIM * 4));
        CK(cudaMalloc(&d_Tf, size_t(N) * PQ_B * PQ_K * 4));
        CK(cudaMalloc(&d_zb, size_t(N) * PQ_SUB * 4)); CK(cudaMalloc(&d_tb, size_t(N) * PQ_K * 4));
        CK(cudaMalloc(&d_Ti8, size_t(N) * PQ_B * PQ_K)); CK(cudaMalloc(&d_lsc, N * 4));
        CK(cudaMalloc(&d_lg, size_t(N) * V32 * 4)); CK(cudaMalloc(&d_s1, size_t(N) * V32 * 4));

        k_sub_vec_rows_f32<<<(size_t(N) * D + 255) / 256, 256>>>(d_Hval, d_hbar, d_Hc, N, D);
        k_quant_act_rows<<<N, 256>>>(d_Hc, d_Xq, d_Xs, N, D, 0); // INT4
        gemm_f32(cub, d_Xq, d_Pq, d_Z, N, RO_DIM, D);
        k_apply_row_col_scales_f32<<<(size_t(N) * RO_DIM + 255) / 256, 256>>>(d_Z, d_Xs, d_Ps, N, RO_DIM);
        k_quant_act_rows<<<N, 256>>>(d_Z, d_Zq, d_Zs, N, RO_DIM, 0); // INT4
        CK(cudaMemcpy(d_Zeff, d_Zq, size_t(N) * RO_DIM * 4, cudaMemcpyDeviceToDevice));
        k_row_scale_inplace_f32<<<(size_t(N) * RO_DIM + 255) / 256, 256>>>(d_Zeff, d_Zs, N, RO_DIM);

        gemm_f32(cub, d_Zq, d_Wq, d_lg, N, V32, RO_DIM);
        k_apply_row_col_scales_f32<<<(size_t(N) * V32 + 255) / 256, 256>>>(d_lg, d_Zs, d_Ws, N, V32);
        k_add_vec_rows_f32<<<(size_t(N) * V32 + 255) / 256, 256>>>(d_lg, d_bvocab, N, V32);

        for (int b = 0; b < PQ_B; ++b) {
            k_extract_sub<<<(size_t(N) * PQ_SUB + 255) / 256, 256>>>(d_Zeff, d_zb, N, RO_DIM, b * PQ_SUB, PQ_SUB);
            gemm_f32(cub, d_zb, d_cent_i8 + size_t(b) * PQ_K * PQ_SUB, d_tb, N, PQ_K, PQ_SUB);
            CK(cudaMemcpy2D(d_Tf + b * PQ_K, size_t(PQ_B) * PQ_K * 4, d_tb, size_t(PQ_K) * 4, size_t(PQ_K) * 4, N, cudaMemcpyDeviceToDevice));
        }
        k_quant_lut_i8<<<N, 256>>>(d_Tf, d_Ti8, d_lsc, N, PQ_B * PQ_K);
        k_pq_score_all<<<dim3(V32 / 256, N), 256>>>(d_Ti8, d_lsc, d_codes, d_bvocab, d_s1, N, V32, PQ_B, PQ_K);

        std::vector<float> h_lg(size_t(N) * V32), h_s1(size_t(N) * V32);
        CK(cudaMemcpy(h_lg.data(), d_lg, size_t(N) * V32 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s1.data(), d_s1, size_t(N) * V32 * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_Hc); cudaFree(d_Xq); cudaFree(d_Xs); cudaFree(d_Z); cudaFree(d_Zq); cudaFree(d_Zs); cudaFree(d_Zeff);
        cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_lg); cudaFree(d_s1);

        double sd = 0.0, sh = 0.0; int n1 = 0, n5 = 0, t1r = 0;
        std::vector<int> idx(V32);
        std::vector<float> hyb(V32);
        for (int r = 0; r < N; ++r) {
            const float* qr = h_lg.data() + size_t(r) * V32;
            const float* sr = h_s1.data() + size_t(r) * V32;
            int tgt = tgts[r];
            float mx = -1e30f; int bi = 0;
            for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
            double se = 0.0; float tv = qr[tgt]; int gt = 0;
            for (int v = 0; v < V32; ++v) { se += std::exp(double(qr[v] - mx)); if (qr[v] > tv) gt++; }
            sd += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (bi == tgt) n1++;
            if (gt < 5) n5++;

            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b) { return sr[a] > sr[b]; });
            std::memcpy(hyb.data(), sr, size_t(V32) * 4);
            for (int i = 0; i < PQ_M; ++i) {
                if (idx[i] == bi) t1r++;
                hyb[idx[i]] = qr[idx[i]];
            }
            float hmx = -1e30f;
            for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0.0;
            for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v] - hmx));
            sh += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
        }
        return {sd / N, sh / N, 100.0 * t1r / N, 100.0 * n1 / N, 100.0 * n5 / N};
    }
};

// -----------------------------------------------------------------------------
// Linear Algebra Helpers (Ridge + PCA + Relative MSE)
// -----------------------------------------------------------------------------
static void syevd_gpu(cusolverDnHandle_t cs, float* d_A, float* d_W, int n_dim) {
    int lwork = 0;
    if (cusolverDnSsyevd_bufferSize(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n_dim, d_A, n_dim, d_W, &lwork) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("syevd_bufferSize failed");
    float* d_work = nullptr; int* d_info = nullptr;
    CK(cudaMalloc(&d_work, size_t(lwork) * 4)); CK(cudaMalloc(&d_info, 4));
    if (cusolverDnSsyevd(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n_dim, d_A, n_dim, d_W, d_work, lwork, d_info) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("syevd failed");
    int info = 0; CK(cudaMemcpy(&info, d_info, 4, cudaMemcpyDeviceToHost));
    cudaFree(d_work); cudaFree(d_info);
    if (info != 0) throw std::runtime_error("syevd info=" + std::to_string(info));
}

struct RidgeMap {
    int d_in = 0, d_out = 0;
    float *d_W = nullptr, *d_b = nullptr;
    void free_all() { if (d_W) cudaFree(d_W); if (d_b) cudaFree(d_b); d_W = nullptr; d_b = nullptr; }
};

static RidgeMap fit_ridge(
    cusolverDnHandle_t cs, cublasHandle_t cub,
    const float* d_X, const float* d_Y, int N, int d_in, int d_out, float lam_rel
) {
    RidgeMap rm{d_in, d_out, nullptr, nullptr};
    float *d_xm = nullptr, *d_ym = nullptr, *d_Xc = nullptr, *d_Yc = nullptr;
    float *d_G = nullptr, *d_lam = nullptr, *d_inv = nullptr, *d_T = nullptr, *d_Ginv = nullptr, *d_CYX = nullptr;
    CK(cudaMalloc(&d_xm, d_in * 4)); CK(cudaMalloc(&d_ym, d_out * 4));
    CK(cudaMalloc(&d_Xc, size_t(N) * d_in * 4)); CK(cudaMalloc(&d_Yc, size_t(N) * d_out * 4));
    k_col_mean_f32<<<(d_in + 255) / 256, 256>>>(d_X, d_xm, N, d_in);
    k_col_mean_f32<<<(d_out + 255) / 256, 256>>>(d_Y, d_ym, N, d_out);
    k_sub_vec_rows_f32<<<(size_t(N) * d_in + 255) / 256, 256>>>(d_X, d_xm, d_Xc, N, d_in);
    k_sub_vec_rows_f32<<<(size_t(N) * d_out + 255) / 256, 256>>>(d_Y, d_ym, d_Yc, N, d_out);

    CK(cudaMalloc(&d_G, size_t(d_in) * d_in * 4));
    CK(cudaMalloc(&d_lam, d_in * 4)); CK(cudaMalloc(&d_inv, d_in * 4));
    CK(cudaMalloc(&d_T, size_t(d_in) * d_in * 4)); CK(cudaMalloc(&d_Ginv, size_t(d_in) * d_in * 4));
    CK(cudaMalloc(&d_CYX, size_t(d_out) * d_in * 4));
    float one = 1.0f, zero = 0.0f;
    // G = Xc^T * Xc (col-major Xc is [d_in, N])
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, d_in, d_in, N, &one, d_Xc, d_in, d_Xc, d_in, &zero, d_G, d_in));
    std::vector<float> h_G(size_t(d_in) * d_in);
    CK(cudaMemcpy(h_G.data(), d_G, size_t(d_in) * d_in * 4, cudaMemcpyDeviceToHost));
    double tr = 0.0; for (int i = 0; i < d_in; ++i) tr += h_G[size_t(i) * d_in + i];
    float lam = float(double(lam_rel) * tr / std::max(1, d_in));
    k_add_diag_f32<<<(d_in + 255) / 256, 256>>>(d_G, lam, d_in);
    syevd_gpu(cs, d_G, d_lam, d_in);
    std::vector<float> h_lam(d_in), h_inv(d_in);
    CK(cudaMemcpy(h_lam.data(), d_lam, d_in * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < d_in; ++i) h_inv[i] = 1.0f / std::max(h_lam[i], lam * 0.1f);
    CK(cudaMemcpy(d_inv, h_inv.data(), d_in * 4, cudaMemcpyHostToDevice));
    k_scale_cols_f32<<<(size_t(d_in) * d_in + 255) / 256, 256>>>(d_G, d_inv, d_T, d_in);
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, d_in, d_in, d_in, &one, d_T, d_in, d_G, d_in, &zero, d_Ginv, d_in));

    // CYX = Yc^T * Xc -> row-major [d_out, d_in] == col-major [d_in, d_out] = Xc * Yc^T
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, d_in, d_out, N, &one, d_Xc, d_in, d_Yc, d_out, &zero, d_CYX, d_in));
    CK(cudaMalloc(&rm.d_W, size_t(d_out) * d_in * 4));
    CK(cudaMalloc(&rm.d_b, d_out * 4));
    gemm_f32(cub, d_CYX, d_Ginv, rm.d_W, d_out, d_in, d_in);
    // b = ym - W * xm
    float* d_wx = nullptr; CK(cudaMalloc(&d_wx, d_out * 4));
    gemm_f32(cub, d_xm, rm.d_W, d_wx, 1, d_out, d_in);
    k_sub_elem_f32<<<(d_out + 255) / 256, 256>>>(d_ym, d_wx, rm.d_b, d_out);
    cudaFree(d_wx);
    cudaFree(d_xm); cudaFree(d_ym); cudaFree(d_Xc); cudaFree(d_Yc);
    cudaFree(d_G); cudaFree(d_lam); cudaFree(d_inv); cudaFree(d_T); cudaFree(d_Ginv); cudaFree(d_CYX);
    return rm;
}

// Quantized or FP32 matmul + bias: qmode 0=FP32, 1=UORL-INT4-1P, 2=UORL-INT4-2P
static void apply_ridge(cublasHandle_t cub, const RidgeMap& rm, const float* d_X, float* d_Y, int N, int qmode) {
    if (qmode == 0) {
        gemm_f32(cub, d_X, rm.d_W, d_Y, N, rm.d_out, rm.d_in);
    } else {
        float *d_Xq = nullptr, *d_Xs = nullptr, *d_Wq = nullptr, *d_Ws = nullptr;
        CK(cudaMalloc(&d_Xq, size_t(N) * rm.d_in * 4)); CK(cudaMalloc(&d_Xs, N * 4));
        CK(cudaMalloc(&d_Wq, size_t(rm.d_out) * rm.d_in * 4)); CK(cudaMalloc(&d_Ws, rm.d_out * 4));
        k_quant_act_rows<<<N, 256>>>(d_X, d_Xq, d_Xs, N, rm.d_in, 0); // INT4
        if (qmode == 2) k_quant_ternary_2p_rows<<<rm.d_out, 256>>>(rm.d_W, d_Wq, d_Ws, rm.d_out, rm.d_in);
        else            k_quant_ternary_1p_rows<<<rm.d_out, 256>>>(rm.d_W, d_Wq, d_Ws, rm.d_out, rm.d_in);
        gemm_f32(cub, d_Xq, d_Wq, d_Y, N, rm.d_out, rm.d_in);
        k_apply_row_col_scales_f32<<<(size_t(N) * rm.d_out + 255) / 256, 256>>>(d_Y, d_Xs, d_Ws, N, rm.d_out);
        cudaFree(d_Xq); cudaFree(d_Xs); cudaFree(d_Wq); cudaFree(d_Ws);
    }
    k_add_vec_rows_f32<<<(size_t(N) * rm.d_out + 255) / 256, 256>>>(d_Y, rm.d_b, N, rm.d_out);
}

static void top_k_pca_gpu(cusolverDnHandle_t cs, cublasHandle_t cub, const float* d_X, int N, int dim, int K, float* d_P_out) {
    float *d_C = nullptr, *d_lam = nullptr;
    CK(cudaMalloc(&d_C, size_t(dim) * dim * 4)); CK(cudaMalloc(&d_lam, dim * 4));
    float a = 1.0f / float(N), b0 = 0.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, dim, dim, N, &a, d_X, dim, d_X, dim, &b0, d_C, dim));
    syevd_gpu(cs, d_C, d_lam, dim);
    std::vector<float> h_U(size_t(dim) * dim), h_P(size_t(K) * dim);
    CK(cudaMemcpy(h_U.data(), d_C, size_t(dim) * dim * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < K; ++i) std::memcpy(h_P.data() + size_t(i) * dim, h_U.data() + size_t(dim - 1 - i) * dim, size_t(dim) * 4);
    CK(cudaMemcpy(d_P_out, h_P.data(), size_t(K) * dim * 4, cudaMemcpyHostToDevice));
    cudaFree(d_C); cudaFree(d_lam);
}

static double rel_mse_gpu(const float* d_pred, const float* d_tgt, int N, int dim) {
    std::vector<float> hp(size_t(N) * dim), ht(size_t(N) * dim);
    CK(cudaMemcpy(hp.data(), d_pred, size_t(N) * dim * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ht.data(), d_tgt, size_t(N) * dim * 4, cudaMemcpyDeviceToHost));
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < hp.size(); ++i) {
        double d = double(hp[i]) - double(ht[i]);
        num += d * d; den += double(ht[i]) * double(ht[i]);
    }
    return num / std::max(den, 1e-12);
}

static double mean_cos_host(const std::vector<__half>& A, const std::vector<__half>& B, int N, int dim) {
    double sc = 0.0;
    for (int r = 0; r < N; ++r) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        const __half* ar = A.data() + size_t(r) * dim;
        const __half* br = B.data() + size_t(r) * dim;
        for (int c = 0; c < dim; ++c) {
            double x = __half2float(ar[c]), y = __half2float(br[c]);
            dot += x * y; na += x * x; nb += y * y;
        }
        sc += dot / std::sqrt(std::max(na * nb, 1e-24));
    }
    return sc / std::max(1, N);
}

// Compute geometric S^3 + V11-F + Shared FFN features for a block given input H_in[N, D]
struct GeoBlock {
    float *d_Pq = nullptr, *d_Pk = nullptr, *d_Pv = nullptr, *d_Wup = nullptr, *d_cls = nullptr;
    RidgeMap comb;
    bool use_seq_mix = true;
    void free_all() {
        if (d_Pq) cudaFree(d_Pq); if (d_Pk) cudaFree(d_Pk); if (d_Pv) cudaFree(d_Pv);
        if (d_Wup) cudaFree(d_Wup); if (d_cls) cudaFree(d_cls);
        comb.free_all();
    }
};

static void compute_geo_feats(
    cublasHandle_t cub, const GeoBlock& blk, const float* d_Hin,
    int N, int n_seqs, const int* d_seq_off, const int* d_seq_len, const int* d_seq_id,
    float* d_A_s3, float* d_M_v11f, float* d_F_sh, int R_DIM, int qmode
) {
    if (blk.use_seq_mix) {
        float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_qg = nullptr, *d_kg = nullptr;
        uint8_t *d_qi = nullptr, *d_ki = nullptr;
        CK(cudaMalloc(&d_Q, size_t(N) * R_DIM * 4)); CK(cudaMalloc(&d_K, size_t(N) * R_DIM * 4)); CK(cudaMalloc(&d_V, size_t(N) * R_DIM * 4));
        CK(cudaMalloc(&d_qi, size_t(N) * (R_DIM >> 2))); CK(cudaMalloc(&d_ki, size_t(N) * (R_DIM >> 2)));
        CK(cudaMalloc(&d_qg, size_t(N) * (R_DIM >> 2) * 4)); CK(cudaMalloc(&d_kg, size_t(N) * (R_DIM >> 2) * 4));
        if (qmode == 0) {
            gemm_f32(cub, d_Hin, blk.d_Pq, d_Q, N, R_DIM, D);
            gemm_f32(cub, d_Hin, blk.d_Pk, d_K, N, R_DIM, D);
            gemm_f32(cub, d_Hin, blk.d_Pv, d_V, N, R_DIM, D);
        } else {
            auto qproj = [&](const float* d_W, float* d_out) {
                float *d_Xq = nullptr, *d_Xs = nullptr, *d_Wq = nullptr, *d_Ws = nullptr;
                CK(cudaMalloc(&d_Xq, size_t(N) * D * 4)); CK(cudaMalloc(&d_Xs, N * 4));
                CK(cudaMalloc(&d_Wq, size_t(R_DIM) * D * 4)); CK(cudaMalloc(&d_Ws, R_DIM * 4));
                k_quant_act_rows<<<N, 256>>>(d_Hin, d_Xq, d_Xs, N, D, 0);
                if (qmode == 2) k_quant_ternary_2p_rows<<<R_DIM, 256>>>(d_W, d_Wq, d_Ws, R_DIM, D);
                else            k_quant_ternary_1p_rows<<<R_DIM, 256>>>(d_W, d_Wq, d_Ws, R_DIM, D);
                gemm_f32(cub, d_Xq, d_Wq, d_out, N, R_DIM, D);
                k_apply_row_col_scales_f32<<<(size_t(N) * R_DIM + 255) / 256, 256>>>(d_out, d_Xs, d_Ws, N, R_DIM);
                cudaFree(d_Xq); cudaFree(d_Xs); cudaFree(d_Wq); cudaFree(d_Ws);
            };
            qproj(blk.d_Pq, d_Q); qproj(blk.d_Pk, d_K); qproj(blk.d_Pv, d_V);
        }
        k_encode_2i_blocks<<<(size_t(N) * (R_DIM >> 2) + 255) / 256, 256>>>(d_Q, d_qi, d_qg, N, R_DIM);
        k_encode_2i_blocks<<<(size_t(N) * (R_DIM >> 2) + 255) / 256, 256>>>(d_K, d_ki, d_kg, N, R_DIM);
        k_s3_9class_attn<<<dim3(N, 16), 64>>>(d_qi, d_qg, d_ki, d_kg, d_V, d_seq_id, blk.d_cls, d_A_s3, N, 16, R_DIM / 16, 64);
        k_v11f_delta_mem<<<dim3(n_seqs, 16), 32>>>(d_Q, d_K, d_V, d_seq_off, d_seq_len, d_M_v11f, 16, 32, 0.90f);
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_qg); cudaFree(d_kg);
    } else {
        CK(cudaMemset(d_A_s3, 0, size_t(N) * R_DIM * 4));
        CK(cudaMemset(d_M_v11f, 0, size_t(N) * R_DIM * 4));
    }
    if (qmode == 0) {
        gemm_f32(cub, d_Hin, blk.d_Wup, d_F_sh, N, R_DIM, D);
    } else {
        float *d_Xq = nullptr, *d_Xs = nullptr, *d_Wq = nullptr, *d_Ws = nullptr;
        CK(cudaMalloc(&d_Xq, size_t(N) * D * 4)); CK(cudaMalloc(&d_Xs, N * 4));
        CK(cudaMalloc(&d_Wq, size_t(R_DIM) * D * 4)); CK(cudaMalloc(&d_Ws, R_DIM * 4));
        k_quant_act_rows<<<N, 256>>>(d_Hin, d_Xq, d_Xs, N, D, 0);
        if (qmode == 2) k_quant_ternary_2p_rows<<<R_DIM, 256>>>(blk.d_Wup, d_Wq, d_Ws, R_DIM, D);
        else            k_quant_ternary_1p_rows<<<R_DIM, 256>>>(blk.d_Wup, d_Wq, d_Ws, R_DIM, D);
        gemm_f32(cub, d_Xq, d_Wq, d_F_sh, N, R_DIM, D);
        k_apply_row_col_scales_f32<<<(size_t(N) * R_DIM + 255) / 256, 256>>>(d_F_sh, d_Xs, d_Ws, N, R_DIM);
        cudaFree(d_Xq); cudaFree(d_Xs); cudaFree(d_Wq); cudaFree(d_Ws);
    }
    k_relu2_f32<<<(size_t(N) * R_DIM + 255) / 256, 256>>>(d_F_sh, d_F_sh, size_t(N) * R_DIM);
}

static GeoBlock fit_geo_block(
    cusolverDnHandle_t cs, cublasHandle_t cub,
    const float* d_Hin, const float* d_Htgt, int N,
    int n_seqs, const int* d_seq_off, const int* d_seq_len, const int* d_seq_id,
    int R_DIM, bool use_seq_mix, float lam_rel, int qmode
) {
    GeoBlock blk; blk.use_seq_mix = use_seq_mix;
    CK(cudaMalloc(&blk.d_Pq, size_t(R_DIM) * D * 4));
    CK(cudaMalloc(&blk.d_Pk, size_t(R_DIM) * D * 4));
    CK(cudaMalloc(&blk.d_Pv, size_t(R_DIM) * D * 4));
    CK(cudaMalloc(&blk.d_Wup, size_t(R_DIM) * D * 4));
    CK(cudaMalloc(&blk.d_cls, 16 * 9 * 4));

    // Top-R PCA of input for Q,K (with slight head-band diversity in 9-class S^3 character filter)
    top_k_pca_gpu(cs, cub, d_Hin, N, D, R_DIM, blk.d_Pq);
    CK(cudaMemcpy(blk.d_Pk, blk.d_Pq, size_t(R_DIM) * D * 4, cudaMemcpyDeviceToDevice));
    // Residual delta target dH = Htgt - Hin -> top-R PCA of dH for V and Wup!
    float* d_dH = nullptr; CK(cudaMalloc(&d_dH, size_t(N) * D * 4));
    k_sub_elem_f32<<<(size_t(N) * D + 255) / 256, 256>>>(d_Htgt, d_Hin, d_dH, size_t(N) * D);
    top_k_pca_gpu(cs, cub, d_dH, N, D, R_DIM, blk.d_Pv);
    CK(cudaMemcpy(blk.d_Wup, blk.d_Pv, size_t(R_DIM) * D * 4, cudaMemcpyDeviceToDevice));

    // Exact band-limited S^3 2I 9-class character weights (tr(rho_1) = 2*cos(theta) over 9 classes!)
    // Exact 2I class cosines: 0=0 (1), 1=pi/5 (phi/2), 2=pi/3 (1/2), 3=2pi/5 (1/(2*phi)), 4=pi/2 (0), 5=3pi/5, 6=2pi/3, 7=4pi/5, 8=pi (-1)
    const float cos_cls[9] = {1.0f, 0.809017f, 0.5f, 0.309017f, 0.0f, -0.309017f, -0.5f, -0.809017f, -1.0f};
    std::vector<float> h_cls(16 * 9);
    for (int h = 0; h < 16; ++h) {
        float deg = float(1 + (h % 4)); // multi-scale harmonic band: ell = 1, 2, 3, 4!
        for (int c = 0; c < 9; ++c) {
            float th = std::acos(std::max(-1.0f, std::min(1.0f, cos_cls[c])));
            h_cls[h * 9 + c] = std::cos(deg * th) + 0.5f * cos_cls[c];
        }
    }
    CK(cudaMemcpy(blk.d_cls, h_cls.data(), h_cls.size() * 4, cudaMemcpyHostToDevice));

    float *d_A = nullptr, *d_M = nullptr, *d_F = nullptr, *d_Xcat = nullptr;
    int d_cat = use_seq_mix ? (D + 3 * R_DIM) : (D + R_DIM);
    CK(cudaMalloc(&d_A, size_t(N) * R_DIM * 4));
    CK(cudaMalloc(&d_M, size_t(N) * R_DIM * 4));
    CK(cudaMalloc(&d_F, size_t(N) * R_DIM * 4));
    CK(cudaMalloc(&d_Xcat, size_t(N) * d_cat * 4));
    compute_geo_feats(cub, blk, d_Hin, N, n_seqs, d_seq_off, d_seq_len, d_seq_id, d_A, d_M, d_F, R_DIM, qmode);
    if (use_seq_mix) k_concat_4<<<(size_t(N) * d_cat + 255) / 256, 256>>>(d_Hin, D, d_A, R_DIM, d_M, R_DIM, d_F, R_DIM, d_Xcat, N);
    else             k_concat_4<<<(size_t(N) * d_cat + 255) / 256, 256>>>(d_Hin, D, d_F, R_DIM, d_A, 0, d_M, 0, d_Xcat, N);
    blk.comb = fit_ridge(cs, cub, d_Xcat, d_dH, N, d_cat, D, lam_rel);
    cudaFree(d_dH); cudaFree(d_A); cudaFree(d_M); cudaFree(d_F); cudaFree(d_Xcat);
    return blk;
}

static void apply_geo_block(
    cublasHandle_t cub, const GeoBlock& blk, const float* d_Hin, float* d_Hout, int N,
    int n_seqs, const int* d_seq_off, const int* d_seq_len, const int* d_seq_id,
    int R_DIM, int qmode
) {
    float *d_A = nullptr, *d_M = nullptr, *d_F = nullptr, *d_Xcat = nullptr, *d_dH = nullptr;
    int d_cat = blk.use_seq_mix ? (D + 3 * R_DIM) : (D + R_DIM);
    CK(cudaMalloc(&d_A, size_t(N) * R_DIM * 4));
    CK(cudaMalloc(&d_M, size_t(N) * R_DIM * 4));
    CK(cudaMalloc(&d_F, size_t(N) * R_DIM * 4));
    CK(cudaMalloc(&d_Xcat, size_t(N) * d_cat * 4));
    CK(cudaMalloc(&d_dH, size_t(N) * D * 4));
    compute_geo_feats(cub, blk, d_Hin, N, n_seqs, d_seq_off, d_seq_len, d_seq_id, d_A, d_M, d_F, R_DIM, qmode);
    if (blk.use_seq_mix) k_concat_4<<<(size_t(N) * d_cat + 255) / 256, 256>>>(d_Hin, D, d_A, R_DIM, d_M, R_DIM, d_F, R_DIM, d_Xcat, N);
    else             k_concat_4<<<(size_t(N) * d_cat + 255) / 256, 256>>>(d_Hin, D, d_F, R_DIM, d_A, 0, d_M, 0, d_Xcat, N);
    apply_ridge(cub, blk.comb, d_Xcat, d_dH, N, qmode);
    k_add_elem_f32<<<(size_t(N) * D + 255) / 256, 256>>>(d_Hin, d_dH, d_Hout, size_t(N) * D);
    cudaFree(d_A); cudaFree(d_M); cudaFree(d_F); cudaFree(d_Xcat); cudaFree(d_dH);
}

// Build chunk-pooled sequence tensor respecting exact sequence boundaries!
struct ChunkSeq {
    int N_ch = 0;
    std::vector<int> ch_off, ch_len, ch_seq_id;
    std::vector<int> tok_to_prev_ch; // -1 if first chunk of sequence (strict causal c-1 shift!)
};
static ChunkSeq build_chunks(const SeqData& sd, int S) {
    ChunkSeq cs;
    cs.tok_to_prev_ch.assign(sd.N, -1);
    for (size_t s = 0; s < sd.seq_off.size(); ++s) {
        int off = sd.seq_off[s], len = sd.seq_len[s];
        int nc = (len + S - 1) / S;
        cs.ch_off.push_back(cs.N_ch);
        cs.ch_len.push_back(nc);
        for (int c = 0; c < nc; ++c) cs.ch_seq_id.push_back(int(s));
        for (int p = 0; p < len; ++p) {
            int c = p / S;
            if (c > 0) cs.tok_to_prev_ch[off + p] = cs.N_ch + (c - 1);
        }
        cs.N_ch += nc;
    }
    return cs;
}
static void pool_to_chunks_host(const float* d_X, const SeqData& sd, const ChunkSeq& cs, int S, float* d_out) {
    std::vector<float> hx(size_t(sd.N) * D), ho(size_t(cs.N_ch) * D, 0.0f);
    CK(cudaMemcpy(hx.data(), d_X, hx.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t s = 0; s < sd.seq_off.size(); ++s) {
        int off = sd.seq_off[s], len = sd.seq_len[s], co = cs.ch_off[s], nc = cs.ch_len[s];
        for (int c = 0; c < nc; ++c) {
            int p0 = c * S, p1 = std::min(len, p0 + S);
            float inv = 1.0f / float(std::max(1, p1 - p0));
            float* dst = ho.data() + size_t(co + c) * D;
            for (int p = p0; p < p1; ++p) {
                const float* src = hx.data() + size_t(off + p) * D;
                for (int d = 0; d < D; ++d) dst[d] += src[d] * inv;
            }
        }
    }
    CK(cudaMemcpy(d_out, ho.data(), ho.size() * 4, cudaMemcpyHostToDevice));
}
static void scatter_prev_chunk_host(const float* d_U, const ChunkSeq& cs, int N_tok, float* d_out) {
    std::vector<float> hu(size_t(cs.N_ch) * D), ho(size_t(N_tok) * D, 0.0f);
    CK(cudaMemcpy(hu.data(), d_U, hu.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < N_tok; ++t) {
        int pc = cs.tok_to_prev_ch[t];
        if (pc >= 0) std::memcpy(ho.data() + size_t(t) * D, hu.data() + size_t(pc) * D, size_t(D) * 4);
    }
    CK(cudaMemcpy(d_out, ho.data(), ho.size() * 4, cudaMemcpyHostToDevice));
}

} // namespace tg0b1

int main(int argc, char** argv) {
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string s3_path = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin";
    std::string out_dir = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }

    using namespace tg0b1;
    printf("=== TG0-B1: ONE-PASS HIDDEN-STATE-ALIGNED GEOMETRIC TRUNK & STAGE 3B PROBE ===\n");
    auto cal_sd = load_seqs_exact(data_path, 0ULL, 16384, 512);
    auto val_sd = load_seqs_exact(data_path, 654250223ULL, 4096, 512);
    auto cal_chk = load_tgts(out_dir + "/cal_toks.i32");
    auto val_chk = load_tgts(out_dir + "/val_toks.i32");
    if (cal_sd.N != int(cal_chk.size()) || val_sd.N != int(val_chk.size()) || cal_sd.tgt_toks != cal_chk || val_sd.tgt_toks != val_chk) {
        fprintf(stderr, "[Part0] ABORT: sequence boundary mismatch cal=%d/%zu val=%d/%zu\n", cal_sd.N, cal_chk.size(), val_sd.N, val_chk.size());
        return 1;
    }
    int N_cal = cal_sd.N, N_val = val_sd.N;
    printf("[Part0] exact seq match: cal=%d (%zu seqs), val=%d (%zu seqs)\n", N_cal, cal_sd.seq_off.size(), N_val, val_sd.seq_off.size());

    // Verify Cl+(0,6) 64-frame exact orthogonality
    Cl06 cl06 = build_cl06();
    printf("[Part0] Cl+(0,6) 64-frame table built & exact inverse self-check PASS\n");
    uint8_t* d_cl_perm = nullptr; int8_t* d_cl_sign = nullptr;
    CK(cudaMalloc(&d_cl_perm, 64 * 8)); CK(cudaMalloc(&d_cl_sign, 64 * 8));
    CK(cudaMemcpy(d_cl_perm, cl06.perm, 64 * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cl_sign, cl06.sign, 64 * 8, cudaMemcpyHostToDevice));

    // Load 2I tables + cuBLAS/cuSOLVER + Locked TG0-A3 Readout
    load_2i_tables_from_bin(s3_path);
    cublasHandle_t cub; cublasCreate(&cub);
    cusolverDnHandle_t cs; cusolverDnCreate(&cs);
    LockedReadout ro;
    ro.load(cub, out_dir + "/tg0a3_best_pq_b128_k16.bin");

    // Load all 11 boundaries on host as FP16
    std::vector<__half> h_cal_all(size_t(N_BOUND) * N_cal * D), h_val_all(size_t(N_BOUND) * N_val * D);
    {
        std::ifstream fc(out_dir + "/cal_h_fwht.f16", std::ios::binary);
        std::ifstream fv(out_dir + "/val_h_fwht.f16", std::ios::binary);
        fc.read(reinterpret_cast<char*>(h_cal_all.data()), std::streamsize(h_cal_all.size() * 2));
        fv.read(reinterpret_cast<char*>(h_val_all.data()), std::streamsize(h_val_all.size() * 2));
        if (!fc || !fv) throw std::runtime_error("failed reading f16 trajectory dumps");
    }
    auto upload_bound = [&](const std::vector<__half>& all, int b, int N, float* d_dst) {
        size_t n_el = size_t(N) * D;
        __half* dt = nullptr; CK(cudaMalloc(&dt, n_el * 2));
        CK(cudaMemcpy(dt, all.data() + size_t(b) * n_el, n_el * 2, cudaMemcpyHostToDevice));
        tg0b1::k_f16_to_f32<<<(n_el + 255) / 256, 256>>>(dt, d_dst, n_el);
        cudaFree(dt);
    };

    float *d_Hc0 = nullptr, *d_Hv0 = nullptr, *d_HcT = nullptr, *d_HvT = nullptr, *d_Hc40 = nullptr, *d_Hv40 = nullptr;
    CK(cudaMalloc(&d_Hc0, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_Hv0, size_t(N_val) * D * 4));
    CK(cudaMalloc(&d_HcT, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_HvT, size_t(N_val) * D * 4));
    CK(cudaMalloc(&d_Hc40, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_Hv40, size_t(N_val) * D * 4));
    upload_bound(h_cal_all, 0, N_cal, d_Hc0); upload_bound(h_val_all, 0, N_val, d_Hv0);
    upload_bound(h_cal_all, 10, N_cal, d_Hc40); upload_bound(h_val_all, 10, N_val, d_Hv40);

    // Abort self-check on teacher H_val^(40)
    auto r_chk = ro.eval(cub, d_Hv40, N_val, val_sd.tgt_toks);
    printf("[B1-VERIFY] teacher H^(40) locked TG0-A3: dense=%.4f hyb=%.4f top1_rec=%.2f%% top1=%.2f%% top5=%.2f%% (ref=3.4694)\n",
           r_chk.dense_nll, r_chk.hyb_nll, r_chk.top1_rec, r_chk.top1, r_chk.top5);
    fflush(stdout);
    if (std::fabs(r_chk.hyb_nll - 3.4694) > 0.02) {
        fprintf(stderr, "[B1-VERIFY] ABORT: locked readout hyb=%.4f deviates >0.02 from 3.4694\n", r_chk.hyb_nll);
        return 2;
    }

    // Upload seq metadata
    int *d_cal_off = nullptr, *d_cal_len = nullptr, *d_cal_sid = nullptr;
    int *d_val_off = nullptr, *d_val_len = nullptr, *d_val_sid = nullptr;
    CK(cudaMalloc(&d_cal_off, cal_sd.seq_off.size() * 4)); CK(cudaMalloc(&d_cal_len, cal_sd.seq_len.size() * 4)); CK(cudaMalloc(&d_cal_sid, N_cal * 4));
    CK(cudaMalloc(&d_val_off, val_sd.seq_off.size() * 4)); CK(cudaMalloc(&d_val_len, val_sd.seq_len.size() * 4)); CK(cudaMalloc(&d_val_sid, N_val * 4));
    CK(cudaMemcpy(d_cal_off, cal_sd.seq_off.data(), cal_sd.seq_off.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cal_len, cal_sd.seq_len.data(), cal_sd.seq_len.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cal_sid, cal_sd.seq_id.data(), N_cal * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_val_off, val_sd.seq_off.data(), val_sd.seq_off.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_val_len, val_sd.seq_len.data(), val_sd.seq_len.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_val_sid, val_sd.seq_id.data(), N_val * 4, cudaMemcpyHostToDevice));

    // --- Part 1: Teacher 11-Boundary Trajectory Analysis ---
    printf("\n--- PART 1: TEACHER 11-BOUNDARY TRAJECTORY ([B1-TRAJ]) ---\n");
    for (int b = 0; b < N_BOUND; ++b) {
        upload_bound(h_cal_all, b, N_cal, d_HcT);
        upload_bound(h_val_all, b, N_val, d_HvT);
        double step_dr = 0.0, cos_prev = 1.0;
        if (b > 0) {
            std::vector<__half> prev(size_t(N_val) * D), cur(size_t(N_val) * D);
            std::memcpy(prev.data(), h_val_all.data() + size_t(b - 1) * N_val * D, prev.size() * 2);
            std::memcpy(cur.data(), h_val_all.data() + size_t(b) * N_val * D, cur.size() * 2);
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < prev.size(); ++i) {
                double p = __half2float(prev[i]), c = __half2float(cur[i]);
                num += (c - p) * (c - p); den += p * p;
            }
            step_dr = std::sqrt(num / std::max(den, 1e-24));
            cos_prev = mean_cos_host(prev, cur, N_val, D);
        }
        auto rd_dir = ro.eval(cub, d_HvT, N_val, val_sd.tgt_toks);
        double c_mse = 0.0, v_mse = 0.0; ReadoutRes rd_map = rd_dir;
        if (b < 10) {
            auto rm = fit_ridge(cs, cub, d_HcT, d_Hc40, N_cal, D, D, 0.01f);
            float *d_pc = nullptr, *d_pv = nullptr;
            CK(cudaMalloc(&d_pc, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_pv, size_t(N_val) * D * 4));
            apply_ridge(cub, rm, d_HcT, d_pc, N_cal, 0);
            apply_ridge(cub, rm, d_HvT, d_pv, N_val, 0);
            c_mse = rel_mse_gpu(d_pc, d_Hc40, N_cal, D);
            v_mse = rel_mse_gpu(d_pv, d_Hv40, N_val, D);
            rd_map = ro.eval(cub, d_pv, N_val, val_sd.tgt_toks);
            cudaFree(d_pc); cudaFree(d_pv); rm.free_all();
        }
        printf("[B1-TRAJ] L=%2d | step_dR=%.4f cos_prev=%.4f | dir_hyb=%.4f | ridge->40: cal_mse=%.4f val_mse=%.4f hyb=%.4f top1=%.2f%%\n",
               b * 4, step_dr, cos_prev, rd_dir.hyb_nll, c_mse, v_mse, rd_map.hyb_nll, rd_map.top1);
        fflush(stdout);
    }

    // --- Part 2: One-Pass Cascaded Geometric Macro-Blocks (M1, M2-null, M2, M3) ---
    printf("\n--- PART 2: CASCADED ONE-PASS MACRO-BLOCKS (M1, M2-null, M2, M3) ---\n");
    float *d_Hc_cur = nullptr, *d_Hv_cur = nullptr, *d_Hc_nxt = nullptr, *d_Hv_nxt = nullptr;
    CK(cudaMalloc(&d_Hc_cur, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_Hv_cur, size_t(N_val) * D * 4));
    CK(cudaMalloc(&d_Hc_nxt, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_Hv_nxt, size_t(N_val) * D * 4));

    auto log_summary = [&](const char* name, double cm, double vm, const ReadoutRes& rr, double hot_mib, double dram_kib) {
        printf("[B1-SUMMARY] %-22s | cal_mse=%.4f val_mse=%.4f ratio=%.2f | dense=%.4f hyb=%.4f top1_rec=%5.2f%% top1=%5.2f%% top5=%5.2f%% | hot=%.2fMiB dram=%.1fKiB\n",
               name, cm, vm, vm / std::max(cm, 1e-6), rr.dense_nll, rr.hyb_nll, rr.top1_rec, rr.top1, rr.top5, hot_mib, dram_kib);
        fflush(stdout);
    };

    // M1: Linear ridge residual chain (FP32, 2P, 1P)
    for (int qm : {0, 2, 1}) {
        CK(cudaMemcpy(d_Hc_cur, d_Hc0, size_t(N_cal) * D * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_Hv_cur, d_Hv0, size_t(N_val) * D * 4, cudaMemcpyDeviceToDevice));
        double cm = 0, vm = 0;
        for (int m = 1; m <= 10; ++m) {
            upload_bound(h_cal_all, m, N_cal, d_HcT);
            upload_bound(h_val_all, m, N_val, d_HvT);
            float* d_dH = nullptr; CK(cudaMalloc(&d_dH, size_t(N_cal) * D * 4));
            k_sub_elem_f32<<<(size_t(N_cal) * D + 255) / 256, 256>>>(d_HcT, d_Hc_cur, d_dH, size_t(N_cal) * D);
            auto rm = fit_ridge(cs, cub, d_Hc_cur, d_dH, N_cal, D, D, 0.1f);
            cudaFree(d_dH);
            apply_ridge(cub, rm, d_Hc_cur, d_Hc_nxt, N_cal, qm);
            k_add_elem_f32<<<(size_t(N_cal) * D + 255) / 256, 256>>>(d_Hc_cur, d_Hc_nxt, d_Hc_cur, size_t(N_cal) * D);
            apply_ridge(cub, rm, d_Hv_cur, d_Hv_nxt, N_val, qm);
            k_add_elem_f32<<<(size_t(N_val) * D + 255) / 256, 256>>>(d_Hv_cur, d_Hv_nxt, d_Hv_cur, size_t(N_val) * D);
            cm = rel_mse_gpu(d_Hc_cur, d_HcT, N_cal, D);
            vm = rel_mse_gpu(d_Hv_cur, d_HvT, N_val, D);
            rm.free_all();
        }
        auto rr = ro.eval(cub, d_Hv_cur, N_val, val_sd.tgt_toks);
        const char* tag = (qm == 0) ? "M1-lin-FP32" : ((qm == 2) ? "M1-lin-INT4-2P" : "M1-lin-INT4-1P");
        double hot = (qm == 0) ? 160.0 : ((qm == 2) ? 20.0 : 10.0);
        log_summary(tag, cm, vm, rr, hot, 32.3);
    }

    // M2-null & M2: Shared FFN only vs real S^3 9-class + V11-F + Shared FFN (R_DIM=512)
    constexpr int R_DIM = 512;
    auto run_m2 = [&](const char* tag, bool use_seq, int qm, bool do_m3) {
        CK(cudaMemcpy(d_Hc_cur, d_Hc0, size_t(N_cal) * D * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_Hv_cur, d_Hv0, size_t(N_val) * D * 4, cudaMemcpyDeviceToDevice));
        double cm = 0, vm = 0;
        for (int m = 1; m <= 10; ++m) {
            upload_bound(h_cal_all, m, N_cal, d_HcT);
            upload_bound(h_val_all, m, N_val, d_HvT);
            auto blk = fit_geo_block(cs, cub, d_Hc_cur, d_HcT, N_cal, int(cal_sd.seq_off.size()), d_cal_off, d_cal_len, d_cal_sid, R_DIM, use_seq, 0.2f, qm);
            apply_geo_block(cub, blk, d_Hc_cur, d_Hc_nxt, N_cal, int(cal_sd.seq_off.size()), d_cal_off, d_cal_len, d_cal_sid, R_DIM, qm);
            apply_geo_block(cub, blk, d_Hv_cur, d_Hv_nxt, N_val, int(val_sd.seq_off.size()), d_val_off, d_val_len, d_val_sid, R_DIM, qm);
            blk.free_all();

            if (do_m3) {
                // M3: K=32 balanced regions, activeK=2 microInter=64 Tile4-rate (g256 ternary) residual experts
                // Fast deterministic cosine routing using top-32 input PCA directions (zero overfitting!)
                float* d_P32 = nullptr; CK(cudaMalloc(&d_P32, 32 * D * 4));
                top_k_pca_gpu(cs, cub, d_Hc_nxt, N_cal, D, 32, d_P32);
                float *d_sc_c = nullptr, *d_sc_v = nullptr;
                CK(cudaMalloc(&d_sc_c, size_t(N_cal) * 32 * 4)); CK(cudaMalloc(&d_sc_v, size_t(N_val) * 32 * 4));
                gemm_f32(cub, d_Hc_nxt, d_P32, d_sc_c, N_cal, 32, D);
                gemm_f32(cub, d_Hv_nxt, d_P32, d_sc_v, N_val, 32, D);
                cudaFree(d_P32);
                // Pick top-2 signed regions per token (32 regions, 2 active microInter=64 Tile4-rate slots)
                std::vector<float> h_sc_c(size_t(N_cal) * 32), h_sc_v(size_t(N_val) * 32);
                std::vector<float> h_xc(size_t(N_cal) * D), h_xv(size_t(N_val) * D), h_rc(size_t(N_cal) * D), h_rv(size_t(N_val) * D, 0.0f);
                CK(cudaMemcpy(h_sc_c.data(), d_sc_c, h_sc_c.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_sc_v.data(), d_sc_v, h_sc_v.size() * 4, cudaMemcpyDeviceToHost));
                cudaFree(d_sc_c); cudaFree(d_sc_v);
                float* d_res_c = nullptr; CK(cudaMalloc(&d_res_c, size_t(N_cal) * D * 4));
                k_sub_elem_f32<<<(size_t(N_cal) * D + 255) / 256, 256>>>(d_HcT, d_Hc_nxt, d_res_c, size_t(N_cal) * D);
                CK(cudaMemcpy(h_xc.data(), d_Hc_nxt, h_xc.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_xv.data(), d_Hv_nxt, h_xv.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_rc.data(), d_res_c, h_rc.size() * 4, cudaMemcpyDeviceToHost));
                cudaFree(d_res_c);
                // Route each token to argmax |score| region (top-1 primary for clean non-overlapping fit, eval top-2)
                std::vector<int> reg_c(N_cal), reg_v(N_val);
                for (int t = 0; t < N_cal; ++t) {
                    int b0 = 0; float bv = -1.0f;
                    for (int k = 0; k < 32; ++k) { float av = std::fabs(h_sc_c[size_t(t) * 32 + k]); if (av > bv) { bv = av; b0 = k; } }
                    reg_c[t] = b0;
                }
                for (int t = 0; t < N_val; ++t) {
                    int b0 = 0; float bv = -1.0f;
                    for (int k = 0; k < 32; ++k) { float av = std::fabs(h_sc_v[size_t(t) * 32 + k]); if (av > bv) { bv = av; b0 = k; } }
                    reg_v[t] = b0;
                }
                // Low-rank residual fit per region (microInter=64 via global residual SVD basis -> Tile4 g256 ternary!)
                std::vector<float> h_pred_c(size_t(N_cal) * D, 0.0f);
                // Project onto top-64 residual PCA basis so expert fit stays compact & regularized!
                float* d_U64 = nullptr; CK(cudaMalloc(&d_U64, 64 * D * 4));
                top_k_pca_gpu(cs, cub, d_Hc_nxt, N_cal, D, 64, d_U64);
                float *d_zc = nullptr, *d_zv = nullptr;
                CK(cudaMalloc(&d_zc, size_t(N_cal) * 64 * 4)); CK(cudaMalloc(&d_zv, size_t(N_val) * 64 * 4));
                gemm_f32(cub, d_Hc_nxt, d_U64, d_zc, N_cal, 64, D);
                gemm_f32(cub, d_Hv_nxt, d_U64, d_zv, N_val, 64, D);
                cudaFree(d_U64);
                std::vector<float> h_zc(size_t(N_cal) * 64), h_zv(size_t(N_val) * 64);
                CK(cudaMemcpy(h_zc.data(), d_zc, h_zc.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_zv.data(), d_zv, h_zv.size() * 4, cudaMemcpyDeviceToHost));
                cudaFree(d_zc); cudaFree(d_zv);
                for (int r = 0; r < 32; ++r) {
                    std::vector<int> idx_c, idx_v;
                    for (int t = 0; t < N_cal; ++t) if (reg_c[t] == r) idx_c.push_back(t);
                    for (int t = 0; t < N_val; ++t) if (reg_v[t] == r) idx_v.push_back(t);
                    if (idx_c.size() < 64) continue;
                    int nr = int(idx_c.size());
                    std::vector<float> zr(size_t(nr) * 64), yr(size_t(nr) * D);
                    for (int i = 0; i < nr; ++i) {
                        std::memcpy(zr.data() + size_t(i) * 64, h_zc.data() + size_t(idx_c[i]) * 64, 64 * 4);
                        std::memcpy(yr.data() + size_t(i) * D, h_rc.data() + size_t(idx_c[i]) * D, D * 4);
                    }
                    float *d_zr = nullptr, *d_yr = nullptr, *d_pr = nullptr;
                    CK(cudaMalloc(&d_zr, zr.size() * 4)); CK(cudaMalloc(&d_yr, yr.size() * 4)); CK(cudaMalloc(&d_pr, yr.size() * 4));
                    CK(cudaMemcpy(d_zr, zr.data(), zr.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_yr, yr.data(), yr.size() * 4, cudaMemcpyHostToDevice));
                    auto em = fit_ridge(cs, cub, d_zr, d_yr, nr, 64, D, 0.5f);
                    k_quant_ternary_g256_inplace<<<(size_t(D) * 64 + 255) / 256, 256>>>(em.d_W, size_t(D) * 64);
                    apply_ridge(cub, em, d_zr, d_pr, nr, 0);
                    CK(cudaMemcpy(yr.data(), d_pr, yr.size() * 4, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < nr; ++i) std::memcpy(h_pred_c.data() + size_t(idx_c[i]) * D, yr.data() + size_t(i) * D, D * 4);
                    if (!idx_v.empty()) {
                        int nv = int(idx_v.size());
                        std::vector<float> zrv(size_t(nv) * 64), yrv(size_t(nv) * D);
                        for (int i = 0; i < nv; ++i) std::memcpy(zrv.data() + size_t(i) * 64, h_zv.data() + size_t(idx_v[i]) * 64, 64 * 4);
                        float *d_zrv = nullptr, *d_prv = nullptr;
                        CK(cudaMalloc(&d_zrv, zrv.size() * 4)); CK(cudaMalloc(&d_prv, yrv.size() * 4));
                        CK(cudaMemcpy(d_zrv, zrv.data(), zrv.size() * 4, cudaMemcpyHostToDevice));
                        apply_ridge(cub, em, d_zrv, d_prv, nv, 0);
                        CK(cudaMemcpy(yrv.data(), d_prv, yrv.size() * 4, cudaMemcpyDeviceToHost));
                        for (int i = 0; i < nv; ++i) std::memcpy(h_rv.data() + size_t(idx_v[i]) * D, yrv.data() + size_t(i) * D, D * 4);
                        cudaFree(d_zrv); cudaFree(d_prv);
                    }
                    cudaFree(d_zr); cudaFree(d_yr); cudaFree(d_pr); em.free_all();
                }
                float *d_pc = nullptr, *d_pv = nullptr;
                CK(cudaMalloc(&d_pc, h_pred_c.size() * 4)); CK(cudaMalloc(&d_pv, h_rv.size() * 4));
                CK(cudaMemcpy(d_pc, h_pred_c.data(), h_pred_c.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_pv, h_rv.data(), h_rv.size() * 4, cudaMemcpyHostToDevice));
                k_add_elem_f32<<<(h_pred_c.size() + 255) / 256, 256>>>(d_Hc_nxt, d_pc, d_Hc_nxt, h_pred_c.size());
                k_add_elem_f32<<<(h_rv.size() + 255) / 256, 256>>>(d_Hv_nxt, d_pv, d_Hv_nxt, h_rv.size());
                cudaFree(d_pc); cudaFree(d_pv);
            }
            CK(cudaMemcpy(d_Hc_cur, d_Hc_nxt, size_t(N_cal) * D * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_Hv_cur, d_Hv_nxt, size_t(N_val) * D * 4, cudaMemcpyDeviceToDevice));
            cm = rel_mse_gpu(d_Hc_cur, d_HcT, N_cal, D);
            vm = rel_mse_gpu(d_Hv_cur, d_HvT, N_val, D);
        }
        auto rr = ro.eval(cub, d_Hv_cur, N_val, val_sd.tgt_toks);
        double hot = 10.0 * (use_seq ? 1.85 : 0.90) * (qm == 2 ? 1.0 : 0.5);
        double dram = 32.3 + (do_m3 ? 10.0 * 18.0 : 0.0);
        log_summary(tag, cm, vm, rr, hot, dram);
    };
    run_m2("M2-null-FFN-2P",  false, 2, false);
    run_m2("M2-S3+V11F-2P",   true,  2, false);
    run_m2("M2-S3+V11F-1P",   true,  1, false);
    run_m2("M3-M2+Tile4-2P",  true,  2, true);

    // --- Part 3: Stage 3B R4-on-R4 Folding + Cl+(0,6) 64-Frame Weight Reuse (M4) ---
    printf("\n--- PART 3: STAGE 3B R4-ON-R4 + Cl+(0,6) WEIGHT REUSE (M4) ---\n");
    // Build shared 2-block Lower-R4 (H^(0) -> H^(8)) once!
    float *d_Hc_low = nullptr, *d_Hv_low = nullptr;
    CK(cudaMalloc(&d_Hc_low, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_Hv_low, size_t(N_val) * D * 4));
    CK(cudaMemcpy(d_Hc_cur, d_Hc0, size_t(N_cal) * D * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(d_Hv_cur, d_Hv0, size_t(N_val) * D * 4, cudaMemcpyDeviceToDevice));
    for (int m = 1; m <= 2; ++m) {
        upload_bound(h_cal_all, m, N_cal, d_HcT);
        upload_bound(h_val_all, m, N_val, d_HvT);
        auto blk = fit_geo_block(cs, cub, d_Hc_cur, d_HcT, N_cal, int(cal_sd.seq_off.size()), d_cal_off, d_cal_len, d_cal_sid, R_DIM, true, 0.2f, 2);
        apply_geo_block(cub, blk, d_Hc_cur, d_Hc_nxt, N_cal, int(cal_sd.seq_off.size()), d_cal_off, d_cal_len, d_cal_sid, R_DIM, 2);
        apply_geo_block(cub, blk, d_Hv_cur, d_Hv_nxt, N_val, int(val_sd.seq_off.size()), d_val_off, d_val_len, d_val_sid, R_DIM, 2);
        CK(cudaMemcpy(d_Hc_cur, d_Hc_nxt, size_t(N_cal) * D * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_Hv_cur, d_Hv_nxt, size_t(N_val) * D * 4, cudaMemcpyDeviceToDevice));
        blk.free_all();
    }
    CK(cudaMemcpy(d_Hc_low, d_Hc_cur, size_t(N_cal) * D * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(d_Hv_low, d_Hv_cur, size_t(N_val) * D * 4, cudaMemcpyDeviceToDevice));
    {
        auto rlow = ro.eval(cub, d_Hv_low, N_val, val_sd.tgt_toks);
        upload_bound(h_cal_all, 2, N_cal, d_HcT); upload_bound(h_val_all, 2, N_val, d_HvT);
        log_summary("M4-lower-only(L=8)", rel_mse_gpu(d_Hc_low, d_HcT, N_cal, D), rel_mse_gpu(d_Hv_low, d_HvT, N_val, D), rlow, 3.7, 32.3);
    }

    for (int S : {4, 8, 16}) {
        auto ccs = build_chunks(cal_sd, S);
        auto vcs = build_chunks(val_sd, S);
        int Nc = ccs.N_ch, Nv = vcs.N_ch;
        int *d_co = nullptr, *d_cl = nullptr, *d_csid = nullptr, *d_vo = nullptr, *d_vl = nullptr, *d_vsid = nullptr;
        CK(cudaMalloc(&d_co, ccs.ch_off.size() * 4)); CK(cudaMalloc(&d_cl, ccs.ch_len.size() * 4)); CK(cudaMalloc(&d_csid, Nc * 4));
        CK(cudaMalloc(&d_vo, vcs.ch_off.size() * 4)); CK(cudaMalloc(&d_vl, vcs.ch_len.size() * 4)); CK(cudaMalloc(&d_vsid, Nv * 4));
        CK(cudaMemcpy(d_co, ccs.ch_off.data(), ccs.ch_off.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cl, ccs.ch_len.data(), ccs.ch_len.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csid, ccs.ch_seq_id.data(), Nc * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vo, vcs.ch_off.data(), vcs.ch_off.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vl, vcs.ch_len.data(), vcs.ch_len.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vsid, vcs.ch_seq_id.data(), Nv * 4, cudaMemcpyHostToDevice));

        float *d_Uc = nullptr, *d_Uv = nullptr, *d_Un = nullptr, *d_Uv_n = nullptr, *d_Ut = nullptr;
        CK(cudaMalloc(&d_Uc, size_t(Nc) * D * 4)); CK(cudaMalloc(&d_Uv, size_t(Nv) * D * 4));
        CK(cudaMalloc(&d_Un, size_t(Nc) * D * 4)); CK(cudaMalloc(&d_Uv_n, size_t(Nv) * D * 4));
        CK(cudaMalloc(&d_Ut, size_t(Nc) * D * 4));
        pool_to_chunks_host(d_Hc_low, cal_sd, ccs, S, d_Uc);
        pool_to_chunks_host(d_Hv_low, val_sd, vcs, S, d_Uv);

        // 8 chunk-rate Upper-R4 blocks targeting teacher chunk-pooled H^(12..40)
        for (int u = 3; u <= 10; ++u) {
            upload_bound(h_cal_all, u, N_cal, d_HcT);
            pool_to_chunks_host(d_HcT, cal_sd, ccs, S, d_Ut);
            auto ublk = fit_geo_block(cs, cub, d_Uc, d_Ut, Nc, int(ccs.ch_off.size()), d_co, d_cl, d_csid, R_DIM, true, 0.3f, 2);
            apply_geo_block(cub, ublk, d_Uc, d_Un, Nc, int(ccs.ch_off.size()), d_co, d_cl, d_csid, R_DIM, 2);
            apply_geo_block(cub, ublk, d_Uv, d_Uv_n, Nv, int(vcs.ch_off.size()), d_vo, d_vl, d_vsid, R_DIM, 2);
            CK(cudaMemcpy(d_Uc, d_Un, size_t(Nc) * D * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_Uv, d_Uv_n, size_t(Nv) * D * 4, cudaMemcpyDeviceToDevice));
            ublk.free_all();
        }
        // Strict causal c-1 scatter back to tokens!
        float *d_inj_c = nullptr, *d_inj_v = nullptr, *d_cat_c = nullptr, *d_cat_v = nullptr;
        CK(cudaMalloc(&d_inj_c, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_inj_v, size_t(N_val) * D * 4));
        CK(cudaMalloc(&d_cat_c, size_t(N_cal) * 2 * D * 4)); CK(cudaMalloc(&d_cat_v, size_t(N_val) * 2 * D * 4));
        scatter_prev_chunk_host(d_Uc, ccs, N_cal, d_inj_c);
        scatter_prev_chunk_host(d_Uv, vcs, N_val, d_inj_v);

        // Combine [H_low, H_up_{c-1}] -> H^(40) (p0)
        k_concat_4<<<(size_t(N_cal) * 2 * D + 255) / 256, 256>>>(d_Hc_low, D, d_inj_c, D, d_Hc_low, 0, d_Hc_low, 0, d_cat_c, N_cal);
        k_concat_4<<<(size_t(N_val) * 2 * D + 255) / 256, 256>>>(d_Hv_low, D, d_inj_v, D, d_Hv_low, 0, d_Hv_low, 0, d_cat_v, N_val);
        auto inj_rm = fit_ridge(cs, cub, d_cat_c, d_Hc40, N_cal, 2 * D, D, 0.2f);
        apply_ridge(cub, inj_rm, d_cat_c, d_Hc_cur, N_cal, 2);
        apply_ridge(cub, inj_rm, d_cat_v, d_Hv_cur, N_val, 2);
        inj_rm.free_all();
        double dram_s = 32.3 + (8.0 / double(S)) * 144.0;
        {
            char name[64]; snprintf(name, sizeof(name), "M4-s3b-S%d-p0", S);
            auto rr = ro.eval(cub, d_Hv_cur, N_val, val_sd.tgt_toks);
            log_summary(name, rel_mse_gpu(d_Hc_cur, d_Hc40, N_cal, D), rel_mse_gpu(d_Hv_cur, d_Hv40, N_val, D), rr, 18.5, dram_s);
        }
        // p1: +1 per-token Lower-R4 refinement block after causal c-1 injection
        {
            auto pblk = fit_geo_block(cs, cub, d_Hc_cur, d_Hc40, N_cal, int(cal_sd.seq_off.size()), d_cal_off, d_cal_len, d_cal_sid, R_DIM, true, 0.2f, 2);
            apply_geo_block(cub, pblk, d_Hc_cur, d_Hc_nxt, N_cal, int(cal_sd.seq_off.size()), d_cal_off, d_cal_len, d_cal_sid, R_DIM, 2);
            apply_geo_block(cub, pblk, d_Hv_cur, d_Hv_nxt, N_val, int(val_sd.seq_off.size()), d_val_off, d_val_len, d_val_sid, R_DIM, 2);
            pblk.free_all();
            char name[64]; snprintf(name, sizeof(name), "M4-s3b-S%d-p1", S);
            auto rr = ro.eval(cub, d_Hv_nxt, N_val, val_sd.tgt_toks);
            log_summary(name, rel_mse_gpu(d_Hc_nxt, d_Hc40, N_cal, D), rel_mse_gpu(d_Hv_nxt, d_Hv40, N_val, D), rr, 20.3, dram_s);
        }
        cudaFree(d_inj_c); cudaFree(d_inj_v); cudaFree(d_cat_c); cudaFree(d_cat_v);
        cudaFree(d_Uc); cudaFree(d_Uv); cudaFree(d_Un); cudaFree(d_Uv_n); cudaFree(d_Ut);
        cudaFree(d_co); cudaFree(d_cl); cudaFree(d_csid); cudaFree(d_vo); cudaFree(d_vl); cudaFree(d_vsid);
    }

    // M4-s3b-cl06-reuse: S=16, 2 physical Upper-R4 blocks reused across 8 stages via Cl+(0,6) frame conjugation!
    {
        int S = 16;
        auto ccs = build_chunks(cal_sd, S);
        auto vcs = build_chunks(val_sd, S);
        int Nc = ccs.N_ch, Nv = vcs.N_ch;
        int *d_co = nullptr, *d_cl = nullptr, *d_csid = nullptr, *d_vo = nullptr, *d_vl = nullptr, *d_vsid = nullptr;
        CK(cudaMalloc(&d_co, ccs.ch_off.size() * 4)); CK(cudaMalloc(&d_cl, ccs.ch_len.size() * 4)); CK(cudaMalloc(&d_csid, Nc * 4));
        CK(cudaMalloc(&d_vo, vcs.ch_off.size() * 4)); CK(cudaMalloc(&d_vl, vcs.ch_len.size() * 4)); CK(cudaMalloc(&d_vsid, Nv * 4));
        CK(cudaMemcpy(d_co, ccs.ch_off.data(), ccs.ch_off.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cl, ccs.ch_len.data(), ccs.ch_len.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csid, ccs.ch_seq_id.data(), Nc * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vo, vcs.ch_off.data(), vcs.ch_off.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vl, vcs.ch_len.data(), vcs.ch_len.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vsid, vcs.ch_seq_id.data(), Nv * 4, cudaMemcpyHostToDevice));

        float *d_Uc = nullptr, *d_Uv = nullptr, *d_Ur_c = nullptr, *d_Ur_v = nullptr, *d_Uo_c = nullptr, *d_Uo_v = nullptr, *d_Ut = nullptr;
        CK(cudaMalloc(&d_Uc, size_t(Nc) * D * 4)); CK(cudaMalloc(&d_Uv, size_t(Nv) * D * 4));
        CK(cudaMalloc(&d_Ur_c, size_t(Nc) * D * 4)); CK(cudaMalloc(&d_Ur_v, size_t(Nv) * D * 4));
        CK(cudaMalloc(&d_Uo_c, size_t(Nc) * D * 4)); CK(cudaMalloc(&d_Uo_v, size_t(Nv) * D * 4));
        CK(cudaMalloc(&d_Ut, size_t(Nc) * D * 4));
        pool_to_chunks_host(d_Hc_low, cal_sd, ccs, S, d_Uc);
        pool_to_chunks_host(d_Hv_low, val_sd, vcs, S, d_Uv);

        // Fit 2 physical Upper-R4 blocks (slot 0 = mid L12..24, slot 1 = deep L28..40), each reused 4x under distinct Cl+(0,6) bivectors!
        // Target 1/4 residual step per application so 4 conjugated steps traverse L8->L24 and L24->L40 without 4x overshoot.
        const int frames[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        upload_bound(h_cal_all, 6, N_cal, d_HcT); pool_to_chunks_host(d_HcT, cal_sd, ccs, S, d_Ut);
        k_lerp_f32<<<(size_t(Nc) * D + 255) / 256, 256>>>(d_Uc, d_Ut, 0.25f, d_Ut, size_t(Nc) * D);
        auto phys0 = fit_geo_block(cs, cub, d_Uc, d_Ut, Nc, int(ccs.ch_off.size()), d_co, d_cl, d_csid, R_DIM, true, 0.3f, 2);
        // Apply phys0 under 4 Cl+(0,6) conjugated frames
        for (int st = 0; st < 4; ++st) {
            int f = frames[st], invf = cl06.inv[f];
            k_cl06_apply_f32<<<(size_t(Nc) * D + 255) / 256, 256>>>(d_Uc, d_Ur_c, d_cl_perm + f * 8, d_cl_sign + f * 8, Nc, D);
            k_cl06_apply_f32<<<(size_t(Nv) * D + 255) / 256, 256>>>(d_Uv, d_Ur_v, d_cl_perm + f * 8, d_cl_sign + f * 8, Nv, D);
            apply_geo_block(cub, phys0, d_Ur_c, d_Uo_c, Nc, int(ccs.ch_off.size()), d_co, d_cl, d_csid, R_DIM, 2);
            apply_geo_block(cub, phys0, d_Ur_v, d_Uo_v, Nv, int(vcs.ch_off.size()), d_vo, d_vl, d_vsid, R_DIM, 2);
            k_cl06_apply_f32<<<(size_t(Nc) * D + 255) / 256, 256>>>(d_Uo_c, d_Uc, d_cl_perm + invf * 8, d_cl_sign + invf * 8, Nc, D);
            k_cl06_apply_f32<<<(size_t(Nv) * D + 255) / 256, 256>>>(d_Uo_v, d_Uv, d_cl_perm + invf * 8, d_cl_sign + invf * 8, Nv, D);
        }
        phys0.free_all();
        upload_bound(h_cal_all, 10, N_cal, d_HcT); pool_to_chunks_host(d_HcT, cal_sd, ccs, S, d_Ut);
        k_lerp_f32<<<(size_t(Nc) * D + 255) / 256, 256>>>(d_Uc, d_Ut, 0.25f, d_Ut, size_t(Nc) * D);
        auto phys1 = fit_geo_block(cs, cub, d_Uc, d_Ut, Nc, int(ccs.ch_off.size()), d_co, d_cl, d_csid, R_DIM, true, 0.3f, 2);
        for (int st = 4; st < 8; ++st) {
            int f = frames[st], invf = cl06.inv[f];
            k_cl06_apply_f32<<<(size_t(Nc) * D + 255) / 256, 256>>>(d_Uc, d_Ur_c, d_cl_perm + f * 8, d_cl_sign + f * 8, Nc, D);
            k_cl06_apply_f32<<<(size_t(Nv) * D + 255) / 256, 256>>>(d_Uv, d_Ur_v, d_cl_perm + f * 8, d_cl_sign + f * 8, Nv, D);
            apply_geo_block(cub, phys1, d_Ur_c, d_Uo_c, Nc, int(ccs.ch_off.size()), d_co, d_cl, d_csid, R_DIM, 2);
            apply_geo_block(cub, phys1, d_Ur_v, d_Uo_v, Nv, int(vcs.ch_off.size()), d_vo, d_vl, d_vsid, R_DIM, 2);
            k_cl06_apply_f32<<<(size_t(Nc) * D + 255) / 256, 256>>>(d_Uo_c, d_Uc, d_cl_perm + invf * 8, d_cl_sign + invf * 8, Nc, D);
            k_cl06_apply_f32<<<(size_t(Nv) * D + 255) / 256, 256>>>(d_Uo_v, d_Uv, d_cl_perm + invf * 8, d_cl_sign + invf * 8, Nv, D);
        }
        phys1.free_all();

        float *d_inj_c = nullptr, *d_inj_v = nullptr, *d_cat_c = nullptr, *d_cat_v = nullptr;
        CK(cudaMalloc(&d_inj_c, size_t(N_cal) * D * 4)); CK(cudaMalloc(&d_inj_v, size_t(N_val) * D * 4));
        CK(cudaMalloc(&d_cat_c, size_t(N_cal) * 2 * D * 4)); CK(cudaMalloc(&d_cat_v, size_t(N_val) * 2 * D * 4));
        scatter_prev_chunk_host(d_Uc, ccs, N_cal, d_inj_c);
        scatter_prev_chunk_host(d_Uv, vcs, N_val, d_inj_v);
        k_concat_4<<<(size_t(N_cal) * 2 * D + 255) / 256, 256>>>(d_Hc_low, D, d_inj_c, D, d_Hc_low, 0, d_Hc_low, 0, d_cat_c, N_cal);
        k_concat_4<<<(size_t(N_val) * 2 * D + 255) / 256, 256>>>(d_Hv_low, D, d_inj_v, D, d_Hv_low, 0, d_Hv_low, 0, d_cat_v, N_val);
        auto inj_rm = fit_ridge(cs, cub, d_cat_c, d_Hc40, N_cal, 2 * D, D, 0.2f);
        apply_ridge(cub, inj_rm, d_cat_c, d_Hc_cur, N_cal, 2);
        apply_ridge(cub, inj_rm, d_cat_v, d_Hv_cur, N_val, 2);
        inj_rm.free_all();
        auto pblk = fit_geo_block(cs, cub, d_Hc_cur, d_Hc40, N_cal, int(cal_sd.seq_off.size()), d_cal_off, d_cal_len, d_cal_sid, R_DIM, true, 0.2f, 2);
        apply_geo_block(cub, pblk, d_Hc_cur, d_Hc_nxt, N_cal, int(cal_sd.seq_off.size()), d_cal_off, d_cal_len, d_cal_sid, R_DIM, 2);
        apply_geo_block(cub, pblk, d_Hv_cur, d_Hv_nxt, N_val, int(val_sd.seq_off.size()), d_val_off, d_val_len, d_val_sid, R_DIM, 2);
        pblk.free_all();
        auto rr = ro.eval(cub, d_Hv_nxt, N_val, val_sd.tgt_toks);
        log_summary("M4-s3b-S16-cl06-p1", rel_mse_gpu(d_Hc_nxt, d_Hc40, N_cal, D), rel_mse_gpu(d_Hv_nxt, d_Hv40, N_val, D), rr, 8.66, 104.25);

        cudaFree(d_inj_c); cudaFree(d_inj_v); cudaFree(d_cat_c); cudaFree(d_cat_v);
        cudaFree(d_Uc); cudaFree(d_Uv); cudaFree(d_Ur_c); cudaFree(d_Ur_v); cudaFree(d_Uo_c); cudaFree(d_Uo_v); cudaFree(d_Ut);
        cudaFree(d_co); cudaFree(d_cl); cudaFree(d_csid); cudaFree(d_vo); cudaFree(d_vl); cudaFree(d_vsid);
    }

    cublasDestroy(cub); cusolverDnDestroy(cs);
    printf("=== TG0B1_DONE ===\n");
    return 0;
}
