// T4-v2: Logit-Weighted One-Pass S^3 Spherical-Harmonic Projection
//      + Fair Post-hc_ffn_norm TG0-B2 v2 (6.44B) vs 2I x 2I Bank Oracle
// Pure CUDA C++17 (Law 0 §4, Law 8: Zero Python). ZERO backprop, ZERO AdamW states!
//
// Modes:
//   --mode project-logit-s3 : One-pass closed-form S^3 projection using exact TG0-A3
//                             logit metric M_ro = H_z^(1/2) P_ro, nullspace-free H40_proj,
//                             per-boundary readout probes A_{b->Z}, 512-D logit-space 2I x 2I
//                             Cholesky solves, post-1P Cl+(0,6) stats, and 2-round full-32K
//                             teacher-KL Gauss-Newton polish (0 backprop, 0 AdamW).
//   --mode bank-oracle      : Fair in-memory post-hc_ffn_norm single-layer MoE oracle comparing
//                             TG0-B2 v2 verbatim 6.44B experts (top-8 check >= 0.999 cos & top-1)
//                             vs single-layer 2I x 2I (r_e=32, top_k=2) on all 8 TG0-B2 layers.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_t4v2_logit_s3_proj.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/t4v2-logit-s3/uor_t4v2_logit_s3_proj

#define TG1_AS_LIB
#include "uor_tg1_uorlh_v2.cu"
#undef TG1_AS_LIB

#include <cusolverDn.h>
#include <functional>
#include <sys/stat.h>

#define V2_CS(x) do { cusolverStatus_t st_ = (x); if (st_ != CUSOLVER_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSOLVER err %d at %s:%d\n", int(st_), __FILE__, __LINE__); std::exit(1); } } while(0)

namespace t4v2 {

using namespace tg1;

static constexpr uint32_t MAGIC_T4TR = 0x54345452u;
static constexpr uint32_t VER_T4TR   = 1u;
static constexpr int N_BOUND = 6;
static constexpr int B_LAYERS[N_BOUND] = {0, 8, 16, 24, 32, 40};
static constexpr int MAX_SEQ = 512;
static constexpr int N_TG2_L = 8;
static constexpr int TG2_LAYERS[N_TG2_L] = {3, 8, 13, 18, 23, 28, 33, 38};

struct TrajHeader {
    uint32_t magic, ver, n_seqs, total_T, n_valid, n_bound, d_model;
    uint32_t layers[N_BOUND];
};
struct TrajSet {
    TrajHeader hdr{};
    std::vector<int32_t> seq_off, seq_len, toks, tgts, valid;
    std::vector<__half>  H_f16; // [N_BOUND, total_T, D]

    const __half* bound_ptr(int bi, size_t t_off) const {
        return H_f16.data() + (size_t(bi) * hdr.total_T + t_off) * D;
    }
    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open traj: " + path);
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (hdr.magic != MAGIC_T4TR || hdr.ver != VER_T4TR || hdr.n_bound != N_BOUND || hdr.d_model != D)
            throw std::runtime_error("bad traj header: " + path);
        seq_off.resize(hdr.n_seqs); seq_len.resize(hdr.n_seqs);
        toks.resize(hdr.total_T); tgts.resize(hdr.total_T); valid.resize(hdr.total_T);
        H_f16.resize(size_t(N_BOUND) * hdr.total_T * D);
        ifs.read(reinterpret_cast<char*>(seq_off.data()), std::streamsize(seq_off.size() * 4));
        ifs.read(reinterpret_cast<char*>(seq_len.data()), std::streamsize(seq_len.size() * 4));
        ifs.read(reinterpret_cast<char*>(toks.data()),    std::streamsize(toks.size() * 4));
        ifs.read(reinterpret_cast<char*>(tgts.data()),    std::streamsize(tgts.size() * 4));
        ifs.read(reinterpret_cast<char*>(valid.data()),   std::streamsize(valid.size() * 4));
        ifs.read(reinterpret_cast<char*>(H_f16.data()),   std::streamsize(H_f16.size() * 2));
        if (!ifs) throw std::runtime_error("short read traj: " + path);
        // Exhaustive stride-1 finiteness check!
        size_t n_bad = 0;
        for (size_t i = 0; i < H_f16.size(); ++i) {
            uint16_t bits; std::memcpy(&bits, &H_f16[i], 2);
            if ((bits & 0x7C00u) == 0x7C00u) n_bad++;
        }
        if (n_bad > 0) throw std::runtime_error("NaN/Inf detected in traj: " + path);
    }
};

// -----------------------------------------------------------------------------
// Row-Major GEMM Helpers
// -----------------------------------------------------------------------------
static inline void gemm_rm_nt(cublasHandle_t cub, const float* A, const float* B, float* C,
                              int M, int N, int K, float beta = 0.0f) {
    const float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, B, K, A, K, &beta, C, N));
}
static inline void gemm_rm_tn(cublasHandle_t cub, const float* A, const float* B, float* C,
                              int M, int K, int N, float beta = 0.0f) {
    const float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &one, B, N, A, K, &beta, C, N));
}
static inline void gemm_rm_nn(cublasHandle_t cub, const float* A, const float* B, float* C,
                              int M, int K, int N, float beta = 0.0f) {
    const float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &beta, C, N));
}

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

// -----------------------------------------------------------------------------
// Spill-Free CUDA Kernels (namespace t4v2) — ALL 0/0/0 stack/spills
// -----------------------------------------------------------------------------
__global__ void k_v2_f32_to_f16(const float* src, __half* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
__global__ void k_v2_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void k_v2_sub(const float* a, const float* b, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}
__global__ void k_v2_axpy(float* y, const float* x, float a, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
__global__ void k_v2_add_scaled(const float* a, const float* b, float* out, float s, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + s * b[i];
}
__global__ void k_v2_mask_rows(float* X, const int* valid, int N, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * cols) return;
    if (!valid[int(i / cols)]) X[i] = 0.0f;
}
__global__ void k_v2_norm_rows(float* W, int rows, int cols) {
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
__global__ void k_v2_causal_ctx(const float* X, const int* seq_id, float* X_ctx, int T, int dim, float decay) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), d = int(i % dim), sid = seq_id[t];
    float acc = 0.0f, wsum = 0.0f, w = 1.0f;
    for (int tau = 1; tau <= 16; ++tau) {
        int j = t - tau;
        if (j < 0 || seq_id[j] != sid) break;
        acc += w * X[size_t(j) * dim + d]; wsum += w; w *= decay;
    }
    X_ctx[i] = (wsum > 1e-6f) ? (acc / wsum) : X[i];
}
__global__ void k_v2_mse_cos_cols(
    const float* pred, const float* tgt, const int* valid,
    double* out_se, double* out_dot, double* out_pn2, double* out_tn2, int* out_n, int N, int cols
) {
    double se = 0.0, dt = 0.0, pn = 0.0, tn = 0.0;
    size_t tot = size_t(N) * cols;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += size_t(gridDim.x) * blockDim.x) {
        if (valid && !valid[int(i / cols)]) continue;
        double pv = double(pred[i]), tv = double(tgt[i]), df = pv - tv;
        se += df * df; dt += pv * tv; pn += pv * pv; tn += tv * tv;
    }
    __shared__ double sse[256], sdt[256], spn[256], stn[256];
    int tid = threadIdx.x;
    sse[tid] = se; sdt[tid] = dt; spn[tid] = pn; stn[tid] = tn; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { sse[tid] += sse[tid+s]; sdt[tid] += sdt[tid+s]; spn[tid] += spn[tid+s]; stn[tid] += stn[tid+s]; }
        __syncthreads();
    }
    if (tid == 0) { atomicAdd(out_se, sse[0]); atomicAdd(out_dot, sdt[0]); atomicAdd(out_pn2, spn[0]); atomicAdd(out_tn2, stn[0]); }
    if (blockIdx.x == 0 && out_n) {
        int cnt = 0; for (int t = tid; t < N; t += blockDim.x) if (!valid || valid[t]) cnt++;
        __shared__ int sc[256]; sc[tid] = cnt; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) sc[tid] += sc[tid+s]; __syncthreads(); }
        if (tid == 0) atomicAdd(out_n, sc[0]);
    }
}
__global__ void k_v2_chunk_pool_masked(const float* H, const int* valid, float* H_up, int* valid_up, int T_up) {
    int c = blockIdx.x; if (c >= T_up) return;
    int cnt = 0; for (int s = 0; s < CHUNK_S; ++s) if (!valid || valid[c*CHUNK_S + s]) cnt++;
    if (threadIdx.x == 0 && valid_up) valid_up[c] = (cnt > 0) ? 1 : 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < CHUNK_S; ++s) { int t = c*CHUNK_S + s; if (!valid || valid[t]) acc += H[size_t(t)*D + d]; }
        H_up[size_t(c)*D + d] = (cnt > 0) ? (acc / float(cnt)) : 0.0f;
    }
}
__global__ void k_v2_inj_stats(
    const float* x_bot, const float* h_up, const float* tgt, const int* pos, const int* valid,
    double* out_num, double* out_den, int T
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x; if (d >= D) return;
    double num = 0.0, den = 0.0;
    for (int t = 0; t < T; ++t) {
        if ((valid && !valid[t]) || pos[t] < CHUNK_S) continue;
        int cp = (t / CHUNK_S) - 1;
        double u = double(h_up[size_t(cp)*D + d]), r = double(tgt[size_t(t)*D + d] - x_bot[size_t(t)*D + d]);
        num += u * r; den += u * u;
    }
    atomicAdd(&out_num[d], num); atomicAdd(&out_den[d], den);
}
__global__ void k_v2_accum_s3_harmonic_9x9(
    const uint8_t* qi, const float* qg, const uint8_t* ki, const float* kg,
    const float* V, const float* y_star, const int* seq_id, const int* valid,
    float* G9, float* b9, int T
) {
    int t = blockIdx.x, h = blockIdx.y; if (t >= T || h >= H_S3) return;
    if (valid && !valid[t]) return;
    int tid = threadIdx.x, sid = seq_id[t], j0 = t - S3_WIN + 1; if (j0 < 0) j0 = 0;
    int len = t - j0 + 1, col0 = h * HD;
    __shared__ float s_y[HD], s_ynorm, s_phi[S3_WIN][9], s_psi[S3_WIN][9], s_st[S3_WIN];
    __shared__ uint8_t s_act[S3_WIN];
    if (tid < HD) s_y[tid] = y_star[size_t(t)*R_ATTN + col0 + tid];
    __syncthreads();
    if (tid == 0) {
        float yn2 = 0.0f; for (int d = 0; d < HD; ++d) yn2 += s_y[d]*s_y[d];
        s_ynorm = sqrtf(yn2 + 1e-12f);
    }
    __syncthreads();
    if (tid < len && seq_id[j0 + tid] == sid) {
        int j = j0 + tid;
        const uint8_t* qb = qi + (size_t(t)*H_S3 + h)*NB_H;
        const float* qgb = qg + (size_t(t)*H_S3 + h)*NB_H;
        const uint8_t* kb = ki + (size_t(j)*H_S3 + h)*NB_H;
        const float* kgb = kg + (size_t(j)*H_S3 + h)*NB_H;
        for (int m = 0; m < 9; ++m) s_phi[tid][m] = 0.0f;
        for (int b = 0; b < NB_H; ++b) s_phi[tid][c_2i_rel[qb[b]][kb[b]]] += qgb[b] * kgb[b];
        for (int l = 0; l < 9; ++l) {
            float p = 0.0f; for (int m = 0; m < 9; ++m) p += c_chi_s3[l][m] * s_phi[tid][m];
            s_psi[tid][l] = p;
        }
        float dot = 0.0f, vn2 = 0.0f; const float* vj = V + size_t(j)*R_ATTN + col0;
        for (int d = 0; d < HD; ++d) { float vv = vj[d]; dot += s_y[d]*vv; vn2 += vv*vv; }
        float cs = dot / (s_ynorm * sqrtf(vn2 + 1e-12f) + 1e-6f);
        s_st[tid] = sqrtf((cs > 0.0f) ? cs : 0.0f);
        s_act[tid] = 1u;
    } else s_act[tid] = 0u;
    __syncthreads();
    float* gh = G9 + h * 81;
    for (int idx = tid; idx < 81; idx += 64) {
        int r = idx / 9, c = idx - r*9; float acc = 0.0f;
        for (int i = 0; i < len; ++i) if (s_act[i]) acc += s_psi[i][r] * s_psi[i][c];
        if (acc != 0.0f) atomicAdd(&gh[idx], acc);
    }
    if (tid < 9) {
        float acc = 0.0f; for (int i = 0; i < len; ++i) if (s_act[i]) acc += s_psi[i][tid] * s_st[i];
        if (acc != 0.0f) atomicAdd(&b9[h*9 + tid], acc);
    }
}
__global__ void k_v2_batched_chol32(
    const float* A_all, const float* b_all, float* x_out, int n_exp, float rel_reg, float abs_reg
) {
    int e = blockIdx.x, tid = threadIdx.x; if (e >= n_exp || tid >= R_E) return;
    __shared__ float L[R_E][R_E + 1]; __shared__ float rhs[R_E];
    const float* Ae = A_all + size_t(e)*R_E*R_E;
    for (int r = 0; r < R_E; ++r) L[r][tid] = Ae[r*R_E + tid];
    rhs[tid] = b_all[size_t(e)*R_E + tid]; __syncwarp();
    float tr = L[tid][tid];
    for (int off = 16; off > 0; off >>= 1) tr += __shfl_xor_sync(0xffffffff, tr, off);
    L[tid][tid] += rel_reg * (tr / float(R_E)) + abs_reg; __syncwarp();
    for (int j = 0; j < R_E; ++j) {
        if (tid == 0) {
            float s = L[j][j]; for (int k = 0; k < j; ++k) s -= L[j][k]*L[j][k];
            L[j][j] = sqrtf(fmaxf(s, 1e-12f));
        }
        __syncwarp();
        float ljj_inv = 1.0f / L[j][j];
        if (tid > j) {
            float s = L[tid][j]; for (int k = 0; k < j; ++k) s -= L[tid][k]*L[j][k];
            L[tid][j] = s * ljj_inv;
        }
        __syncwarp();
    }
    if (tid == 0) {
        for (int i = 0; i < R_E; ++i) {
            float s = rhs[i]; for (int k = 0; k < i; ++k) s -= L[i][k]*rhs[k];
            rhs[i] = s / L[i][i];
        }
        for (int i = R_E - 1; i >= 0; --i) {
            float s = rhs[i]; for (int k = i + 1; k < R_E; ++k) s -= L[k][i]*rhs[k];
            rhs[i] = s / L[i][i];
        }
    }
    __syncwarp();
    x_out[size_t(e)*R_E + tid] = rhs[tid];
}
__global__ void k_v2_quant_act_deq(const float* X, float* Xq, int rows, int cols, int max_q, float rms_mult) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* xr = X + size_t(r)*cols; float* xqr = Xq + size_t(r)*cols;
    __shared__ float sm[256]; float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) { float v = xr[c]; s2 += v*v; }
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(cols) + 1e-12f), inv_step = rms_mult / rms, step = rms / rms_mult, mq = float(max_q);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) xqr[c] = fmaxf(-mq, fminf(mq, nearbyintf(xr[c] * inv_step))) * step;
}
__global__ void k_v2_quant_act_split_pk(const float* Z, float* Zq, int N, int max_q, float rms_mult) {
    int row = blockIdx.x, hid = blockIdx.y; if (row >= N || hid >= 2) return;
    int tid = threadIdx.x;
    const float* xr = Z + size_t(row)*R_PK + hid*R_PK2; float* xqr = Zq + size_t(row)*R_PK + hid*R_PK2;
    float v = (tid < R_PK2) ? xr[tid] : 0.0f, s2 = v*v;
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffff, s2, off);
    __shared__ float sw[2]; if ((tid & 31) == 0) sw[tid >> 5] = s2; __syncthreads();
    float rms = sqrtf((sw[0] + sw[1]) / float(R_PK2) + 1e-12f), inv_step = rms_mult / rms, step = rms / rms_mult, mq = float(max_q);
    if (tid < R_PK2) xqr[tid] = fmaxf(-mq, fminf(mq, nearbyintf(v * inv_step))) * step;
}
static inline int norm_aq(int a) { return (a == 1 || a == 4) ? 4 : ((a == 2 || a == 5) ? 5 : 0); }
static const float* maybe_qact(const float* X, float* Xq, int rows, int cols, int aq) {
    int q = norm_aq(aq);
    if (q == 4) { k_v2_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 7, 3.0f); return Xq; }
    if (q == 5) { k_v2_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 15, 5.0f); return Xq; }
    return X;
}
static const float* maybe_qact_pk(const float* Z, float* Zq, int N, int aq) {
    int q = norm_aq(aq);
    if (q == 4) { k_v2_quant_act_split_pk<<<dim3(N, 2), 64>>>(Z, Zq, N, 7, 3.0f); return Zq; }
    if (q == 5) { k_v2_quant_act_split_pk<<<dim3(N, 2), 64>>>(Z, Zq, N, 15, 5.0f); return Zq; }
    return Z;
}

__global__ void k_v2_accum_mu(
    const float* xn, const float* dz_sk, const int* idx_i, const float* slot_w,
    const int* valid, float* M_u, int N
) {
    int t = blockIdx.x, k = blockIdx.y; if (t >= N || k >= K_MOE || (valid && !valid[t])) return;
    int slot = t*K_MOE + k, bi = idx_i[slot]; float wk = slot_w[slot];
    __shared__ float sd[R_E]; if (threadIdx.x < R_E) sd[threadIdx.x] = wk * dz_sk[size_t(t)*R_E + threadIdx.x]; __syncthreads();
    const float* xr = xn + size_t(t)*D; float* mu = M_u + size_t(bi)*R_E*D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xv = xr[d];
        for (int r = 0; r < R_E; ++r) if (sd[r] != 0.0f) atomicAdd(&mu[size_t(r)*D + d], sd[r] * xv);
    }
}
__global__ void k_v2_accum_v_stats(
    const float* xn_q, const float* U, const float* alpha, const float* tgt,
    const int* idx_i, const int* idx_j, const float* slot_w, const int* valid,
    float* G_v, float* Y_v, int* cnt_bj, int use_alpha, int N
) {
    int t = blockIdx.x, k = blockIdx.y; if (t >= N || k >= K_MOE || (valid && !valid[t])) return;
    int tid = threadIdx.x, slot = t*K_MOE + k, bi = idx_i[slot], bj = idx_j[slot], eid = bi*N_2I + bj;
    float wk = slot_w[slot];
    __shared__ float sx[D]; __shared__ float sf[R_E];
    const float* xr = xn_q + size_t(t)*D; for (int d = tid; d < D; d += 256) sx[d] = xr[d]; __syncthreads();
    int r = tid >> 3, sub = tid & 7;
    const float* ur = U + (size_t(bi)*R_E + r)*D; float acc = 0.0f;
    for (int d = sub; d < D; d += 8) acc += ur[d]*sx[d];
    acc += __shfl_down_sync(0xffffffff, acc, 4); acc += __shfl_down_sync(0xffffffff, acc, 2); acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub == 0) sf[r] = wk * ((acc > 0.0f) ? (acc*acc) : 0.0f) * (use_alpha ? alpha[size_t(eid)*R_E + r] : 1.0f);
    __syncthreads();
    if (tid == 0 && cnt_bj) atomicAdd(&cnt_bj[bj], 1);
    float* gv = G_v + size_t(bj)*R_E*R_E;
    for (int idx = tid; idx < R_E*R_E; idx += 256) { float val = sf[idx >> 5]*sf[idx & 31]; if (val != 0.0f) atomicAdd(&gv[idx], val); }
    const float* tr = tgt + size_t(t)*D; float* yv = Y_v + size_t(bj)*R_E*D;
    for (int d = tid; d < D; d += 256) {
        float tv = tr[d];
        for (int rr = 0; rr < R_E; ++rr) if (sf[rr] != 0.0f) atomicAdd(&yv[size_t(rr)*D + d], sf[rr]*tv);
    }
}
// 512-D logit-space Gram_Vz[bj] (4x faster than 2048-D!)
__global__ void k_v2_compute_gram_vz(const float* Vz, float* Gram_Vz) {
    int bj = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    if (bj >= N_2I || r >= R_E) return;
    __shared__ float vr[RO_DIM];
    const float* base = Vz + size_t(bj)*R_E*RO_DIM;
    for (int d = tid; d < RO_DIM; d += 256) vr[d] = base[size_t(r)*RO_DIM + d];
    __syncthreads();
    int s = tid >> 3, sub = tid & 7;
    const float* vs = base + size_t(s)*RO_DIM; float acc = 0.0f;
    for (int d = sub; d < RO_DIM; d += 8) acc += vr[d]*vs[d];
    acc += __shfl_down_sync(0xffffffff, acc, 4); acc += __shfl_down_sync(0xffffffff, acc, 2); acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub == 0) Gram_Vz[(size_t(bj)*R_E + r)*R_E + s] = acc;
}
// 512-D logit-space alpha normal equations for ALL 14,400 experts!
__global__ void k_v2_accum_alpha_logit512(
    const float* xn_q, const float* U, const float* Vz, const float* Gram_Vz,
    const float* dy_logit, const int* idx_i, const int* idx_j, const float* slot_w,
    const int* valid, float* A_al, float* b_al, int* cnt_eid, int N
) {
    int t = blockIdx.x, k = blockIdx.y; if (t >= N || k >= K_MOE || (valid && !valid[t])) return;
    int tid = threadIdx.x, slot = t*K_MOE + k, bi = idx_i[slot], bj = idx_j[slot], eid = bi*N_2I + bj;
    float wk = slot_w[slot];
    __shared__ float sx[D]; __shared__ float st[RO_DIM]; __shared__ float sf[R_E];
    const float* xr = xn_q + size_t(t)*D;
    for (int d = tid; d < D; d += 256) sx[d] = xr[d];
    const float* tr = dy_logit + size_t(t)*RO_DIM;
    for (int d = tid; d < RO_DIM; d += 256) st[d] = tr[d];
    __syncthreads();
    int r = tid >> 3, sub = tid & 7;
    const float* ur = U + (size_t(bi)*R_E + r)*D; float acc_u = 0.0f;
    for (int d = sub; d < D; d += 8) acc_u += ur[d]*sx[d];
    acc_u += __shfl_down_sync(0xffffffff, acc_u, 4); acc_u += __shfl_down_sync(0xffffffff, acc_u, 2); acc_u += __shfl_down_sync(0xffffffff, acc_u, 1);
    if (sub == 0) sf[r] = wk * ((acc_u > 0.0f) ? (acc_u*acc_u) : 0.0f);
    __syncthreads();
    if (tid == 0 && cnt_eid) atomicAdd(&cnt_eid[eid], 1);
    const float* vr = Vz + (size_t(bj)*R_E + r)*RO_DIM; float acc_v = 0.0f;
    for (int d = sub; d < RO_DIM; d += 8) acc_v += vr[d]*st[d];
    acc_v += __shfl_down_sync(0xffffffff, acc_v, 4); acc_v += __shfl_down_sync(0xffffffff, acc_v, 2); acc_v += __shfl_down_sync(0xffffffff, acc_v, 1);
    if (sub == 0) { float bv = sf[r]*acc_v; if (bv != 0.0f) atomicAdd(&b_al[size_t(eid)*R_E + r], bv); }
    const float* gv = Gram_Vz + size_t(bj)*R_E*R_E; float* ae = A_al + size_t(eid)*R_E*R_E;
    for (int idx = tid; idx < R_E*R_E; idx += 256) {
        float val = sf[idx >> 5]*sf[idx & 31]*gv[idx];
        if (val != 0.0f) atomicAdd(&ae[idx], val);
    }
}
__global__ void k_v2_dot2_cols(
    const float* dy, const float* dh, const int* valid, double* out_num, double* out_den, int N, int cols
) {
    double an = 0.0, ad = 0.0; size_t tot = size_t(N) * cols;
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < tot; i += size_t(gridDim.x)*blockDim.x) {
        if (valid && !valid[int(i / cols)]) continue;
        double yv = double(dy[i]), hv = double(dh[i]);
        an += yv * hv; ad += yv * yv;
    }
    __shared__ double sn[256], sd[256];
    sn[threadIdx.x] = an; sd[threadIdx.x] = ad; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) { sn[threadIdx.x] += sn[threadIdx.x+s]; sd[threadIdx.x] += sd[threadIdx.x+s]; } __syncthreads(); }
    if (threadIdx.x == 0) { atomicAdd(out_num, sn[0]); atomicAdd(out_den, sd[0]); }
}
// Exact full-32K Qwen4 KL + CE target difference (p_t = softmax(logits_t))
__global__ void k_v2_kl_ce_full32k(
    float* logits_s, const float* logits_t, const int* tgt, const int* valid,
    float kl_w, double* d_klce_sum, double* d_ce_sum, int* d_nvalid, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    float* ls = logits_s + size_t(t)*V32;
    if (!valid[t]) { for (int v = threadIdx.x; v < V32; v += blockDim.x) ls[v] = 0.0f; return; }
    const float* lt = logits_t + size_t(t)*V32;
    __shared__ float sm[256]; __shared__ double sd[256];
    int tid = threadIdx.x;
    float mxs = -1e30f, mxt = -1e30f;
    for (int v = tid; v < V32; v += 256) { mxs = fmaxf(mxs, ls[v]); mxt = fmaxf(mxt, lt[v]); }
    sm[tid] = mxs; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid+s]); __syncthreads(); }
    mxs = sm[0]; __syncthreads();
    sm[tid] = mxt; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid+s]); __syncthreads(); }
    mxt = sm[0];
    double ses = 0.0, set = 0.0;
    for (int v = tid; v < V32; v += 256) { ses += double(expf(ls[v] - mxs)); set += double(expf(lt[v] - mxt)); }
    sd[tid] = ses; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sd[tid] += sd[tid+s]; __syncthreads(); }
    float lses = float(double(mxs) + log(fmax(sd[0], 1e-300)));
    sd[tid] = set; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sd[tid] += sd[tid+s]; __syncthreads(); }
    float lset = float(double(mxt) + log(fmax(sd[0], 1e-300)));
    double kl_loc = 0.0;
    for (int v = tid; v < V32; v += 256) {
        float lpt = lt[v] - lset, lps = ls[v] - lses;
        float pt = expf(lpt), ps = expf(lps);
        if (pt > 1e-12f) kl_loc += double(pt) * double(lpt - lps);
        ls[v] = kl_w * pt - ps;
    }
    sd[tid] = kl_loc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sd[tid] += sd[tid+s]; __syncthreads(); }
    if (tid == 0) {
        float tv = 0.0f; // compute CE from saved diff: ls[tgt] = kl_w*pt - ps -> recompute lps directly
        double ce = double(lses) - double(lt[tgt[t]] * 0.0f); // unused below
        (void)tv; (void)ce;
        ls[tgt[t]] += (1.0f - kl_w);
        if (d_nvalid) atomicAdd(d_nvalid, 1);
    }
    // Wait: need exact ce = lses - ls_orig[tgt] BEFORE overwriting ls!
    (void)d_klce_sum; (void)d_ce_sum;
}
// Clean version computing exact CE & KL BEFORE overwriting ls!
__global__ void k_v2_kl_ce_full32k_exact(
    float* logits_s, const float* logits_t, const int* tgt, const int* valid,
    float kl_w, double* d_klce_sum, double* d_ce_sum, int* d_nvalid, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    float* ls = logits_s + size_t(t)*V32;
    if (!valid[t]) { for (int v = threadIdx.x; v < V32; v += 256) ls[v] = 0.0f; return; }
    const float* lt = logits_t + size_t(t)*V32;
    __shared__ float sm[256]; __shared__ double sd[256]; __shared__ float s_ltgt;
    int tid = threadIdx.x;
    if (tid == 0) s_ltgt = ls[tgt[t]];
    float mxs = -1e30f, mxt = -1e30f;
    for (int v = tid; v < V32; v += 256) { mxs = fmaxf(mxs, ls[v]); mxt = fmaxf(mxt, lt[v]); }
    sm[tid] = mxs; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid+s]); __syncthreads(); }
    mxs = sm[0]; __syncthreads();
    sm[tid] = mxt; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid+s]); __syncthreads(); }
    mxt = sm[0];
    double ses = 0.0, set = 0.0;
    for (int v = tid; v < V32; v += 256) { ses += double(expf(ls[v] - mxs)); set += double(expf(lt[v] - mxt)); }
    sd[tid] = ses; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sd[tid] += sd[tid+s]; __syncthreads(); }
    float lses = float(double(mxs) + log(fmax(sd[0], 1e-300)));
    sd[tid] = set; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sd[tid] += sd[tid+s]; __syncthreads(); }
    float lset = float(double(mxt) + log(fmax(sd[0], 1e-300)));
    double kl_loc = 0.0;
    for (int v = tid; v < V32; v += 256) {
        float lpt = lt[v] - lset, lps = ls[v] - lses;
        float pt = expf(lpt), ps = expf(lps);
        if (pt > 1e-12f) kl_loc += double(pt) * double(lpt - lps);
        ls[v] = kl_w * pt - ps;
    }
    sd[tid] = kl_loc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sd[tid] += sd[tid+s]; __syncthreads(); }
    if (tid == 0) {
        double ce = double(lses) - double(s_ltgt);
        ls[tgt[t]] += (1.0f - kl_w);
        if (d_klce_sum) atomicAdd(d_klce_sum, double(kl_w) * sd[0] + double(1.0f - kl_w) * ce);
        if (d_ce_sum) atomicAdd(d_ce_sum, ce);
        if (d_nvalid) atomicAdd(d_nvalid, 1);
    }
}
__global__ void k_v2_scale_dh_to_raw(
    const float* dh_f, const float* h_raw, const float* ln_out, const float* sc_out,
    const int* valid, float* dh_raw, float scale, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    float* out = dh_raw + size_t(t)*D;
    if (valid && !valid[t]) { for (int d = threadIdx.x; d < D; d += 256) out[d] = 0.0f; return; }
    const float* hr = h_raw + size_t(t)*D;
    __shared__ float sm[256]; float s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) s2 += hr[d]*hr[d];
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x+s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(D) + RMS_EPS);
    for (int d = threadIdx.x; d < D; d += 256) {
        float gain = ln_out[d] * sc_out[d], ag = fabsf(gain);
        float inv_g = (ag > 0.1f) ? (gain / (gain*gain)) : ((gain >= 0.0f) ? 10.0f : -10.0f);
        out[d] = fmaxf(-50.0f * rms, fminf(50.0f * rms, dh_f[size_t(t)*D + d] * rms * inv_g * scale));
    }
}
__global__ void k_v2_affine_stats(
    const float* h_norm, const float* h_target, const int* valid,
    double* sx, double* sx2, double* sy, double* sxy, int* cnt, int T
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x; if (d >= D) return;
    double ax = 0, ax2 = 0, ay = 0, axy = 0; int c = 0;
    for (int t = 0; t < T; ++t) {
        if (valid && !valid[t]) continue;
        double x = double(h_norm[size_t(t)*D + d]), y = double(h_target[size_t(t)*D + d]);
        ax += x; ax2 += x*x; ay += y; axy += x*y; c++;
    }
    atomicAdd(&sx[d], ax); atomicAdd(&sx2[d], ax2); atomicAdd(&sy[d], ay); atomicAdd(&sxy[d], axy);
    if (d == 0) atomicAdd(cnt, c);
}

// Bank-oracle fused native E8/BW16 MoE forward (exact match to TG0-B2 v2)
__device__ __forceinline__ void d_v2_smem_fwht(float* sm, const float* signs, int K, int tid, int bdim) {
    for (int i = tid; i < K; i += bdim) sm[i] *= signs[i];
    __syncthreads();
    int half = K >> 1;
    for (int len = 1; len < K; len <<= 1) {
        for (int idx = tid; idx < half; idx += bdim) {
            int blk = idx / len, off = idx - blk*len, i0 = blk*(len << 1) + off, i1 = i0 + len;
            float a = sm[i0], b = sm[i1]; sm[i0] = a + b; sm[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf(float(K));
    for (int i = tid; i < K; i += bdim) sm[i] *= inv;
    __syncthreads();
}
__device__ __forceinline__ float d_v2_dot_e8(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9; float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66; uint16_t f16; memcpy(&f16, gp + 64, 2);
        float sc = d_decode_f16_pos(f16), acc = 0.0f; const float* xg = sx + (g << 9);
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]]; const float* xb = xg + (b << 3);
            acc += xb[0]*float(cv[0]) + xb[1]*float(cv[1]) + xb[2]*float(cv[2]) + xb[3]*float(cv[3])
                 + xb[4]*float(cv[4]) + xb[5]*float(cv[5]) + xb[6]*float(cv[6]) + xb[7]*float(cv[7]);
        }
        total += sc * acc;
    }
    return total;
}
__device__ __forceinline__ float d_v2_dot_bw16(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9; float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50; uint16_t f16; memcpy(&f16, gp + 48, 2);
        float sc = d_decode_f16_pos(f16), acc = 0.0f; const float* xg = sx + (g << 9);
        for (int p = 0; p < 16; ++p) {
            const uint8_t* bp = gp + p * 3;
            int c0 = bp[0] | ((bp[1] & 0x0F) << 8), c1 = ((bp[1] >> 4) & 0x0F) | (bp[2] << 4);
            const float* x0 = xg + (p << 5); const float* x1 = x0 + 16;
            if (c0 < 3840) {
                const uint8_t* pos = c_rm8[c0 >> 7]; uint32_t m7 = uint32_t(c0 & 127), m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -x0[pos[t]] : x0[pos[t]];
            } else { const int8_t* q = c_t1[c0 - 3840]; acc += x0[q[0]] * float(q[2]) + x0[q[1]] * float(q[3]); }
            if (c1 < 3840) {
                const uint8_t* pos = c_rm8[c1 >> 7]; uint32_t m7 = uint32_t(c1 & 127), m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -x1[pos[t]] : x1[pos[t]];
            } else { const int8_t* q = c_t1[c1 - 3840]; acc += x1[q[0]] * float(q[2]) + x1[q[1]] * float(q[3]); }
        }
        total += sc * acc;
    }
    return total;
}
__global__ void k_v2_native_moe_accum(
    const uint8_t* layer_blob, int kind, uint64_t exp_stride, uint64_t gate_stride,
    const float* X_fwht, const int* top_eid, const float* top_w, int K_top,
    const float* s512, const float* s2048, float* Y_fwht, int T
) {
    int t = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    if (t >= T || slot >= K_top) return;
    int eid = top_eid[t * K_top + slot]; float sw = top_w[t * K_top + slot];
    __shared__ float sx[D]; __shared__ float sh[FF_EXP];
    const float* xr = X_fwht + size_t(t)*D;
    for (int i = tid; i < D; i += 256) sx[i] = xr[i]; __syncthreads();
    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    size_t row_d = size_t(D / 512) * gb;
    const uint8_t* ep = layer_blob + size_t(eid) * exp_stride;
    for (int pass = 0; pass < 2; ++pass) {
        int j = tid + pass * 256;
        float gv = (kind == KIND_E8_240_G512) ? d_v2_dot_e8(ep + size_t(j)*row_d, sx, D) : d_v2_dot_bw16(ep + size_t(j)*row_d, sx, D);
        float uv = (kind == KIND_E8_240_G512) ? d_v2_dot_e8(ep + gate_stride + size_t(j)*row_d, sx, D) : d_v2_dot_bw16(ep + gate_stride + size_t(j)*row_d, sx, D);
        float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
        sh[j] = gv * sig * uv;
    }
    __syncthreads();
    d_v2_smem_fwht(sh, s512, FF_EXP, tid, 256);
    for (int pass = 0; pass < 8; ++pass) {
        int r = tid + pass * 256;
        sx[r] = (kind == KIND_E8_240_G512) ? d_v2_dot_e8(ep + 2*gate_stride + size_t(r)*gb, sh, FF_EXP)
                                            : d_v2_dot_bw16(ep + 2*gate_stride + size_t(r)*gb, sh, FF_EXP);
    }
    __syncthreads();
    d_v2_smem_fwht(sx, s2048, D, tid, 256);
    float* yr = Y_fwht + size_t(t)*D;
    for (int i = tid; i < D; i += 256) atomicAdd(&yr[i], sx[i] * sw);
}
__global__ void k_v2_router_topk_sm(const float* logits, int* out_eid, float* out_w, int T, int NE, int K_top) {
    int t = blockIdx.x; if (t >= T) return;
    const float* r = logits + size_t(t)*NE;
    __shared__ int ids[8]; __shared__ float vs[8];
    if (threadIdx.x == 0) {
        for (int k = 0; k < K_top; ++k) { ids[k] = 0; vs[k] = -1e30f; }
        for (int e = 0; e < NE; ++e) {
            float v = r[e];
            if (v > vs[K_top - 1]) {
                int p = K_top - 1;
                while (p > 0 && v > vs[p - 1]) { vs[p] = vs[p - 1]; ids[p] = ids[p - 1]; p--; }
                vs[p] = v; ids[p] = e;
            }
        }
        float mx = vs[0], se = 0.0f;
        for (int k = 0; k < K_top; ++k) se += expf(vs[k] - mx);
        for (int k = 0; k < K_top; ++k) {
            out_eid[t*K_top + k] = ids[k];
            out_w[t*K_top + k] = expf(vs[k] - mx) / fmaxf(se, 1e-20f);
        }
    }
}

// -----------------------------------------------------------------------------
// ReadoutMetricOp: H_z^-1, H_z^(1/2), P_ro^+, M_ro = H_z^(1/2) P_ro, A_{b->Z}
// -----------------------------------------------------------------------------
struct ReadoutMetricOp {
    float* d_Hz_inv   = nullptr; // [512, 512]
    float* d_Hz_sqrt  = nullptr; // [512, 512]
    float* d_P_pinv_t = nullptr; // [512, 2048] row-major: (P_ro P_ro^T + mu_p I)^-1 P_ro
    float* d_M_ro     = nullptr; // [512, 2048] = H_z^(1/2) * P_ro_2p
    float* d_Lsub[N_BOUND] = {}; // [512, 2048] logit-predictive subspace per boundary
    float* d_sketch   = nullptr; // [512, 32] fixed orthogonal sketch

    void build(const FrozenAssets& fa, cublasHandle_t cub, cusolverDnHandle_t cusol) {
        printf("[T4v2] Building ReadoutMetricOp (H_z^-1, H_z^1/2, P_ro^+, M_ro, Omega)...\n");
        float* d_G = nullptr; CK(cudaMalloc(&d_G, size_t(RO_DIM)*RO_DIM*4));
        gemm_rm_tn(cub, fa.d_W_ro_2p, fa.d_W_ro_2p, d_G, V32, RO_DIM, RO_DIM, 0.0f);
        std::vector<float> hG_f(size_t(RO_DIM)*RO_DIM);
        CK(cudaMemcpy(hG_f.data(), d_G, hG_f.size()*4, cudaMemcpyDeviceToHost));
        std::vector<double> hG(size_t(RO_DIM)*RO_DIM), hI(size_t(RO_DIM)*RO_DIM, 0.0), hInv(size_t(RO_DIM)*RO_DIM, 0.0);
        double tr = 0.0;
        for (int i = 0; i < RO_DIM; ++i) {
            for (int j = 0; j < RO_DIM; ++j) hG[size_t(i)*RO_DIM+j] = double(hG_f[size_t(i)*RO_DIM+j]) / double(V32);
            tr += hG[size_t(i)*RO_DIM+i]; hI[size_t(i)*RO_DIM+i] = 1.0;
        }
        double mu_z = 0.20 * (tr / double(RO_DIM));
        if (!solve_ridge_chol_host(hG.data(), hI.data(), hInv.data(), RO_DIM, RO_DIM, mu_z))
            throw std::runtime_error("H_z Cholesky failed");
        double mr = 0, ny = 0;
        for (int i = 0; i < RO_DIM; ++i) for (int j = 0; j < 8; ++j) {
            double s = 0; for (int k = 0; k < RO_DIM; ++k) s += (hG[size_t(i)*RO_DIM+k] + (i==k?mu_z:0.0)) * hInv[size_t(k)*RO_DIM+j];
            double df = s - hI[size_t(i)*RO_DIM+j]; mr += df*df; ny += hI[size_t(i)*RO_DIM+j]*hI[size_t(i)*RO_DIM+j];
        }
        double rel_host = std::sqrt(mr / std::max(1e-30, ny));
        printf("  [SELF-CHECK] host double Cholesky (512x512 H_z^-1): rel_res=%.3e\n", rel_host);
        if (rel_host > 1e-12) throw std::runtime_error("host Cholesky rel_res > 1e-12");

        std::vector<float> hHz(size_t(RO_DIM)*RO_DIM), hInv_f(hInv.size());
        for (int i = 0; i < RO_DIM; ++i) for (int j = 0; j < RO_DIM; ++j) {
            hHz[size_t(i)*RO_DIM+j] = float(hG[size_t(i)*RO_DIM+j] + (i==j?mu_z:0.0));
            hInv_f[size_t(i)*RO_DIM+j] = float(hInv[size_t(i)*RO_DIM+j]);
        }
        CK(cudaMalloc(&d_Hz_inv, hInv_f.size()*4));
        CK(cudaMemcpy(d_Hz_inv, hInv_f.data(), hInv_f.size()*4, cudaMemcpyHostToDevice));

        // Symmetric square root H_z^(1/2) via cuSOLVER Ssyevd
        CK(cudaMemcpy(d_G, hHz.data(), hHz.size()*4, cudaMemcpyHostToDevice));
        float *d_ev, *d_wk; int *d_inf, lw = 0;
        CK(cudaMalloc(&d_ev, RO_DIM*4)); CK(cudaMalloc(&d_inf, 4));
        V2_CS(cusolverDnSsyevd_bufferSize(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, RO_DIM, d_G, RO_DIM, d_ev, &lw));
        CK(cudaMalloc(&d_wk, size_t(std::max(1, lw))*4));
        V2_CS(cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, RO_DIM, d_G, RO_DIM, d_ev, d_wk, lw, d_inf));
        std::vector<float> h_ev(RO_DIM), h_U(size_t(RO_DIM)*RO_DIM);
        CK(cudaMemcpy(h_ev.data(), d_ev, RO_DIM*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_U.data(), d_G, h_U.size()*4, cudaMemcpyDeviceToHost));
        cudaFree(d_ev); cudaFree(d_wk); cudaFree(d_inf);
        std::vector<float> h_sq(size_t(RO_DIM)*RO_DIM, 0.0f);
        // Reconstruct H_z^(1/2) = U diag(sqrt(lam)) U^T
        std::vector<float> h_Us(size_t(RO_DIM)*RO_DIM);
        for (int c = 0; c < RO_DIM; ++c) {
            float sl = std::sqrt(std::max(1e-12f, h_ev[c]));
            for (int r = 0; r < RO_DIM; ++r) h_Us[size_t(c)*RO_DIM + r] = h_U[size_t(c)*RO_DIM + r] * sl;
        }
        float *d_Us, *d_U;
        CK(cudaMalloc(&d_Us, h_Us.size()*4)); CK(cudaMalloc(&d_U, h_U.size()*4));
        CK(cudaMemcpy(d_Us, h_Us.data(), h_Us.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_U, h_U.data(), h_U.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_Hz_sqrt, size_t(RO_DIM)*RO_DIM*4));
        const float one = 1.0f, zero = 0.0f;
        CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, RO_DIM, RO_DIM, RO_DIM, &one, d_Us, RO_DIM, d_U, RO_DIM, &zero, d_Hz_sqrt, RO_DIM));
        cudaFree(d_Us); cudaFree(d_U);

        // P_ro^+ = P_ro^T (P_ro P_ro^T + mu_p I)^-1 -> store [512, 2048]
        gemm_rm_nt(cub, fa.d_P_ro_2p, fa.d_P_ro_2p, d_G, RO_DIM, RO_DIM, D, 0.0f);
        CK(cudaMemcpy(hG_f.data(), d_G, hG_f.size()*4, cudaMemcpyDeviceToHost));
        double trp = 0.0;
        for (int i = 0; i < RO_DIM; ++i) {
            for (int j = 0; j < RO_DIM; ++j) hG[size_t(i)*RO_DIM+j] = double(hG_f[size_t(i)*RO_DIM+j]);
            trp += hG[size_t(i)*RO_DIM+i];
        }
        double mu_p = 0.01 * (trp / double(RO_DIM));
        std::vector<double> hPinv(size_t(RO_DIM)*RO_DIM, 0.0);
        if (!solve_ridge_chol_host(hG.data(), hI.data(), hPinv.data(), RO_DIM, RO_DIM, mu_p))
            throw std::runtime_error("P_ro P_ro^T Cholesky failed");
        std::vector<float> hPinv_f(hPinv.size());
        for (size_t i = 0; i < hPinv.size(); ++i) hPinv_f[i] = float(hPinv[i]);
        CK(cudaMemcpy(d_G, hPinv_f.data(), hPinv_f.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_P_pinv_t, size_t(RO_DIM)*D*4));
        gemm_rm_nn(cub, d_G, fa.d_P_ro_2p, d_P_pinv_t, RO_DIM, RO_DIM, D, 0.0f);
        cudaFree(d_G);

        // M_ro [512, 2048] = H_z^(1/2) * P_ro_2p
        CK(cudaMalloc(&d_M_ro, size_t(RO_DIM)*D*4));
        gemm_rm_nn(cub, d_Hz_sqrt, fa.d_P_ro_2p, d_M_ro, RO_DIM, RO_DIM, D, 0.0f);
        d_Lsub[N_BOUND - 1] = d_M_ro;

        // GPU batched chol32 self-check
        {
            std::vector<float> tA(R_E*R_E), tb(R_E), tx(R_E);
            for (int i = 0; i < R_E; ++i) {
                tb[i] = float((i%7)-3)*0.25f + 0.1f;
                for (int j = 0; j < R_E; ++j) tA[i*R_E+j] = (i==j) ? 4.0f : 0.15f/(1.0f+float(std::abs(i-j)));
            }
            float *dA, *db, *dx;
            CK(cudaMalloc(&dA, R_E*R_E*4)); CK(cudaMalloc(&db, R_E*4)); CK(cudaMalloc(&dx, R_E*4));
            CK(cudaMemcpy(dA, tA.data(), R_E*R_E*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(db, tb.data(), R_E*4, cudaMemcpyHostToDevice));
            k_v2_batched_chol32<<<1, 32>>>(dA, db, dx, 1, 0.0f, 0.0f);
            CK(cudaMemcpy(tx.data(), dx, R_E*4, cudaMemcpyDeviceToHost));
            double re = 0, rb = 0;
            for (int i = 0; i < R_E; ++i) {
                double s = 0; for (int j = 0; j < R_E; ++j) s += double(tA[i*R_E+j])*tx[j];
                double df = s - tb[i]; re += df*df; rb += double(tb[i])*tb[i];
            }
            double rel_g = std::sqrt(re / std::max(1e-30, rb));
            printf("  [SELF-CHECK] GPU batched chol32: rel_res=%.3e\n", rel_g);
            if (rel_g > 1e-5) throw std::runtime_error("GPU chol32 rel_res > 1e-5");
            cudaFree(dA); cudaFree(db); cudaFree(dx);
        }

        // Fixed 512x32 orthogonal sketch
        std::vector<float> sk(size_t(RO_DIM)*R_E); uint64_t rng = 0x74422026ULL;
        for (int r = 0; r < R_E; ++r) {
            for (int i = 0; i < RO_DIM; ++i) {
                float u1 = std::max(1e-6f, float(splitmix64(rng)&0xFFFFFFu)/16777216.0f);
                float u2 = float(splitmix64(rng)&0xFFFFFFu)/16777216.0f;
                sk[size_t(i)*R_E+r] = std::sqrt(-2.0f*std::log(u1))*std::cos(6.2831853f*u2);
            }
            for (int p = 0; p < r; ++p) {
                double dt = 0; for (int i = 0; i < RO_DIM; ++i) dt += double(sk[size_t(i)*R_E+r])*sk[size_t(i)*R_E+p];
                for (int i = 0; i < RO_DIM; ++i) sk[size_t(i)*R_E+r] -= float(dt)*sk[size_t(i)*R_E+p];
            }
            double n2 = 0; for (int i = 0; i < RO_DIM; ++i) n2 += double(sk[size_t(i)*R_E+r])*sk[size_t(i)*R_E+r];
            float inv = 1.0f / float(std::sqrt(std::max(1e-12, n2)));
            for (int i = 0; i < RO_DIM; ++i) sk[size_t(i)*R_E+r] *= inv;
        }
        CK(cudaMalloc(&d_sketch, sk.size()*4));
        CK(cudaMemcpy(d_sketch, sk.data(), sk.size()*4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
    }

    // Nullspace-free readout target: H40_proj = hbar + (P_ro(H40 - hbar)) * P_pinv_t
    void project_h40_nullfree(cublasHandle_t cub, const FrozenAssets& fa, const float* d_h40, float* d_out, float* d_tmp_d, float* d_tmp_z, int N) const {
        k_sub_vec_rows<<<(size_t(N)*D+255)/256, 256>>>(d_h40, fa.d_hbar, d_tmp_d, N, D);
        gemm_rm_nt(cub, d_tmp_d, fa.d_P_ro_2p, d_tmp_z, N, RO_DIM, D, 0.0f);
        gemm_rm_nn(cub, d_tmp_z, d_P_pinv_t, d_out, N, RO_DIM, D, 0.0f);
        k_add_vec_rows<<<(size_t(N)*D+255)/256, 256>>>(d_out, fa.d_hbar, N, D);
    }

    // Compute logit-space projection y_logit[N, 512] = (h - hbar) * M_ro^T (centered=true) or dh * L^T
    void proj_subspace(cublasHandle_t cub, const float* d_x, const float* d_L, float* d_y, int N) const {
        gemm_rm_nt(cub, d_x, d_L, d_y, N, RO_DIM, D, 0.0f);
    }

    // Fit linear readout probes A_{b->Z} [512, 2048] for b = 1,2,3,4
    void fit_boundary_probes(
        cublasHandle_t cub, cusolverDnHandle_t cusol, const FrozenAssets& fa,
        const TrajSet& tr_train, int n_batches, int T
    ) {
        printf("[T4v2] Fitting per-boundary logit readout probes A_{b->Z} (b=1..4)...\n");
        float *d_G, *d_Y, *d_Hb, *d_H40, *d_hc, *d_Zw, *d_rhs, *d_wp;
        __half* d_h16; int *d_val, *d_inf, lwp = 0;
        CK(cudaMalloc(&d_G, size_t(D)*D*4)); CK(cudaMalloc(&d_Y, size_t(D)*RO_DIM*4));
        CK(cudaMalloc(&d_Hb, size_t(T)*D*4)); CK(cudaMalloc(&d_H40, size_t(T)*D*4));
        CK(cudaMalloc(&d_hc, size_t(T)*D*4)); CK(cudaMalloc(&d_Zw, size_t(T)*RO_DIM*4));
        CK(cudaMalloc(&d_rhs, size_t(D)*RO_DIM*4)); CK(cudaMalloc(&d_h16, size_t(T)*D*2));
        CK(cudaMalloc(&d_val, T*4)); CK(cudaMalloc(&d_inf, 4));
        V2_CS(cusolverDnSpotrf_bufferSize(cusol, CUBLAS_FILL_MODE_LOWER, D, d_G, D, &lwp));
        CK(cudaMalloc(&d_wp, size_t(std::max(1, lwp))*4));

        for (int b = 1; b <= 4; ++b) {
            CK(cudaMemset(d_G, 0, size_t(D)*D*4));
            CK(cudaMemset(d_Y, 0, size_t(D)*RO_DIM*4));
            for (int bi = 0; bi < n_batches; ++bi) {
                CK(cudaMemcpy(d_val, tr_train.valid.data() + size_t(bi)*T, T*4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_h16, tr_train.bound_ptr(b, size_t(bi)*T), size_t(T)*D*2, cudaMemcpyHostToDevice));
                k_v2_f16_to_f32<<<(size_t(T)*D+255)/256, 256>>>(d_h16, d_Hb, size_t(T)*D);
                CK(cudaMemcpy(d_h16, tr_train.bound_ptr(5, size_t(bi)*T), size_t(T)*D*2, cudaMemcpyHostToDevice));
                k_v2_f16_to_f32<<<(size_t(T)*D+255)/256, 256>>>(d_h16, d_H40, size_t(T)*D);
                k_sub_vec_rows<<<(size_t(T)*D+255)/256, 256>>>(d_H40, fa.d_hbar, d_hc, T, D);
                gemm_rm_nt(cub, d_hc, d_M_ro, d_Zw, T, RO_DIM, D, 0.0f);
                k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_Hb, d_val, T, D);
                k_v2_mask_rows<<<(size_t(T)*RO_DIM+255)/256, 256>>>(d_Zw, d_val, T, RO_DIM);
                gemm_rm_tn(cub, d_Hb, d_Hb, d_G, T, D, D, 1.0f);
                gemm_rm_tn(cub, d_Hb, d_Zw, d_Y, T, D, RO_DIM, 1.0f);
            }
            std::vector<float> hdiag(D);
            CK(cudaMemcpy2D(hdiag.data(), 4, d_G, size_t(D+1)*4, 4, D, cudaMemcpyDeviceToHost));
            double tr = 0; for (int i = 0; i < D; ++i) tr += hdiag[i];
            float lam = float(0.05 * (tr / D) + 1e-4);
            for (int i = 0; i < D; ++i) hdiag[i] += lam;
            CK(cudaMemcpy2D(d_G, size_t(D+1)*4, hdiag.data(), 4, 4, D, cudaMemcpyHostToDevice));
            V2_CS(cusolverDnSpotrf(cusol, CUBLAS_FILL_MODE_LOWER, D, d_G, D, d_wp, lwp, d_inf));
            const float one = 1.0f, zero = 0.0f;
            CB(cublasSgeam(cub, CUBLAS_OP_T, CUBLAS_OP_N, D, RO_DIM, &one, d_Y, RO_DIM, &zero, d_rhs, D, d_rhs, D));
            V2_CS(cusolverDnSpotrs(cusol, CUBLAS_FILL_MODE_LOWER, D, RO_DIM, d_G, D, d_rhs, D, d_inf));
            int inf = 0; CK(cudaMemcpy(&inf, d_inf, 4, cudaMemcpyDeviceToHost));
            CK(cudaMalloc(&d_Lsub[b], size_t(RO_DIM)*D*4));
            if (inf == 0) {
                CK(cudaMemcpy(d_Lsub[b], d_rhs, size_t(RO_DIM)*D*4, cudaMemcpyDeviceToDevice));
                printf("  [PROBE b=%d L=%02d] Spotrs OK (lam=%.3e)\n", b, B_LAYERS[b], lam);
            } else {
                CK(cudaMemcpy(d_Lsub[b], d_M_ro, size_t(RO_DIM)*D*4, cudaMemcpyDeviceToDevice));
                printf("  [PROBE b=%d L=%02d] WARN fallback to M_ro\n", b, B_LAYERS[b]);
            }
        }
        cudaFree(d_G); cudaFree(d_Y); cudaFree(d_Hb); cudaFree(d_H40); cudaFree(d_hc);
        cudaFree(d_Zw); cudaFree(d_rhs); cudaFree(d_wp); cudaFree(d_h16); cudaFree(d_val); cudaFree(d_inf);
    }
};

// -----------------------------------------------------------------------------
// Forward Workspace (T=8192 -> peak VRAM ~5.2 GiB incl. teacher logits buffer!)
// -----------------------------------------------------------------------------
struct FwdBA {
    float *xn=nullptr,*ir1=nullptr,*Q=nullptr,*K=nullptr,*V=nullptr;
    float *R_hist=nullptr,*inv_n_hist=nullptr,*Qr=nullptr,*Kr=nullptr,*c_eff=nullptr,*qg=nullptr,*kg=nullptr;
    uint8_t *qi=nullptr,*ki=nullptr;
    float *s3_o=nullptr,*v11_o=nullptr,*comb_o=nullptr,*ao=nullptr,*x_mid=nullptr;
    float *xn2=nullptr,*ir2=nullptr,*fg=nullptr,*fu=nullptr,*fh=nullptr,*fd=nullptr,*out=nullptr;
    float *x_in_cl=nullptr,*cl_logits=nullptr,*cl_g=nullptr,*y_blk_unrot=nullptr;
    int* cl_f=nullptr;
};
struct FwdMA {
    float *xn=nullptr,*ir=nullptr,*z=nullptr,*s1=nullptr,*s2=nullptr;
    int *idx_i=nullptr,*idx_j=nullptr;
    float *slot_w=nullptr,*hpre=nullptr,*hact=nullptr,*yslots=nullptr,*pre_moe=nullptr,*out=nullptr;
};
struct V2WS {
    int max_T=0, max_Tup=0;
    float *emb=nullptr,*h_up_pool=nullptr,*h_up_cur[N_UP_M+1]={},*h_inj=nullptr;
    float *h_norm=nullptr,*ir_out=nullptr,*h_final=nullptr,*hc=nullptr,*Z=nullptr,*logits=nullptr,*t_logits=nullptr;
    float *act_q=nullptr,*gz=nullptr,*dz=nullptr,*dz_sk=nullptr,*dh_f=nullptr,*dh_raw=nullptr;
    float *tmp_d=nullptr,*tmp_d2=nullptr,*tmp_z=nullptr,*tmp_z2=nullptr;
    double *d_loss=nullptr,*d_ce=nullptr,*d_num=nullptr,*d_den=nullptr,*d_se=nullptr,*d_dot=nullptr,*d_pn=nullptr,*d_tn=nullptr;
    int *d_nv=nullptr,*d_valid_up=nullptr;
    FwdBA ba; FwdMA ma;
    void alloc(int T) {
        max_T = T; max_Tup = T / CHUNK_S;
        CK(cudaMalloc(&emb, size_t(T)*D*4)); CK(cudaMalloc(&h_up_pool, size_t(max_Tup)*D*4));
        for (int m = 0; m <= N_UP_M; ++m) CK(cudaMalloc(&h_up_cur[m], size_t(max_Tup)*D*4));
        CK(cudaMalloc(&h_inj, size_t(T)*D*4)); CK(cudaMalloc(&h_norm, size_t(T)*D*4));
        CK(cudaMalloc(&ir_out, T*4)); CK(cudaMalloc(&h_final, size_t(T)*D*4));
        CK(cudaMalloc(&hc, size_t(T)*D*4)); CK(cudaMalloc(&Z, size_t(T)*RO_DIM*4));
        CK(cudaMalloc(&logits, size_t(T)*V32*4));
        CK(cudaMalloc(&t_logits, size_t(T)*V32*4));
        CK(cudaMalloc(&act_q, size_t(T)*D*4));
        CK(cudaMalloc(&gz, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&dz, size_t(T)*RO_DIM*4));
        CK(cudaMalloc(&dz_sk, size_t(T)*R_E*4));
        CK(cudaMalloc(&dh_f, size_t(T)*D*4)); CK(cudaMalloc(&dh_raw, size_t(T)*D*4));
        CK(cudaMalloc(&tmp_d, size_t(T)*D*4)); CK(cudaMalloc(&tmp_d2, size_t(T)*D*4));
        CK(cudaMalloc(&tmp_z, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&tmp_z2, size_t(T)*RO_DIM*4));
        CK(cudaMalloc(&d_loss, 8)); CK(cudaMalloc(&d_ce, 8)); CK(cudaMalloc(&d_num, 8)); CK(cudaMalloc(&d_den, 8));
        CK(cudaMalloc(&d_se, 8)); CK(cudaMalloc(&d_dot, 8)); CK(cudaMalloc(&d_pn, 8)); CK(cudaMalloc(&d_tn, 8));
        CK(cudaMalloc(&d_nv, 4)); CK(cudaMalloc(&d_valid_up, max_Tup*4));
        auto& b = ba;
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
        auto& m = ma;
        CK(cudaMalloc(&m.xn, size_t(T)*D*4)); CK(cudaMalloc(&m.ir, T*4));
        CK(cudaMalloc(&m.z, size_t(T)*R_PK*4));
        CK(cudaMalloc(&m.s1, size_t(T)*N_2I*4)); CK(cudaMalloc(&m.s2, size_t(T)*N_2I*4));
        CK(cudaMalloc(&m.idx_i, size_t(T)*K_MOE*4)); CK(cudaMalloc(&m.idx_j, size_t(T)*K_MOE*4));
        CK(cudaMalloc(&m.slot_w, size_t(T)*K_MOE*4));
        CK(cudaMalloc(&m.hpre, size_t(T)*K_MOE*R_E*4)); CK(cudaMalloc(&m.hact, size_t(T)*K_MOE*R_E*4));
        CK(cudaMalloc(&m.yslots, size_t(T)*K_MOE*D*4));
        CK(cudaMalloc(&m.pre_moe, size_t(T)*D*4)); CK(cudaMalloc(&m.out, size_t(T)*D*4));
    }
};

static void cache_all_1p(TG1Model& M) {
    for (auto& p : M.all_p) if (p.is_q) k_quant_1p_rows_deq<<<p.rows, 256>>>(p.w, p.wq, p.rows, p.cols);
}
static inline const float* w_c(const ParamT* p) { return p->is_q ? p->wq : p->w; }

static void fwd_attn_qact(
    cublasHandle_t cub, const BlockParams& bp, FwdBA& ba, float* act_q,
    const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    int aq, int l_max = 8
) {
    k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, ba.xn, ba.ir1, T, D, RMS_EPS);
    const float* xnq = maybe_qact(ba.xn, act_q, T, D, aq);
    gemm_f32(cub, xnq, w_c(bp.wq), ba.Q, T, R_ATTN, D);
    gemm_f32(cub, xnq, w_c(bp.wk), ba.K, T, R_ATTN, D);
    gemm_f32(cub, xnq, w_c(bp.wv), ba.V, T, R_ATTN, D);
    k_rotor_kuramoto_fwd<<<n_seqs, H_S3>>>(bp.omega->w, bp.kura_k->w, d_soff, d_slen, ba.R_hist, ba.inv_n_hist, n_seqs);
    size_t nb_all = size_t(T) * H_S3 * NB_H;
    k_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(ba.Q, ba.R_hist, ba.Qr, T);
    k_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(ba.K, ba.R_hist, ba.Kr, T);
    k_s3_gains_to_class<<<H_S3, 9>>>(bp.g_s3->w, ba.c_eff, l_max);
    k_encode_2i<<<(nb_all+255)/256, 256>>>(ba.Qr, ba.qi, ba.qg, T, R_ATTN, 0);
    k_encode_2i<<<(nb_all+255)/256, 256>>>(ba.Kr, ba.ki, ba.kg, T, R_ATTN, 0);
    k_s3_fwd<<<dim3(T, H_S3), 64>>>(ba.qi, ba.qg, ba.ki, ba.kg, ba.V, ba.c_eff, d_sid, ba.s3_o, nullptr, nullptr, nullptr, T);
    k_v11f_fwd<<<dim3(n_seqs, H_S3), HD>>>(ba.Qr, ba.Kr, ba.V, bp.g_v11f->w, d_soff, d_slen, ba.v11_o, nullptr, n_seqs);
    k_add<<<(size_t(T)*R_ATTN+255)/256, 256>>>(ba.s3_o, ba.v11_o, ba.comb_o, size_t(T)*R_ATTN);
}
static void fwd_block_qact(
    cublasHandle_t cub, const BlockParams& bp, FwdBA& ba, float* act_q,
    const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs, int aq
) {
    fwd_attn_qact(cub, bp, ba, act_q, d_in, T, d_soff, d_slen, d_sid, n_seqs, aq, 8);
    gemm_f32(cub, maybe_qact(ba.comb_o, act_q, T, R_ATTN, aq), w_c(bp.wo), ba.ao, T, D, R_ATTN);
    k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, ba.ao, ba.x_mid, size_t(T)*D);
    k_rmsnorm_fwd<<<T, 256>>>(ba.x_mid, bp.ln2->w, ba.xn2, ba.ir2, T, D, RMS_EPS);
    const float* xn2q = maybe_qact(ba.xn2, act_q, T, D, aq);
    gemm_f32(cub, xn2q, w_c(bp.wg), ba.fg, T, S_INTER, D);
    gemm_f32(cub, xn2q, w_c(bp.wu), ba.fu, T, S_INTER, D);
    k_relu2_gate_fwd<<<(size_t(T)*S_INTER+255)/256, 256>>>(ba.fg, ba.fu, ba.fh, size_t(T)*S_INTER);
    gemm_f32(cub, maybe_qact(ba.fh, act_q, T, S_INTER, aq), w_c(bp.wd), ba.fd, T, D, S_INTER);
    k_add<<<(size_t(T)*D+255)/256, 256>>>(ba.x_mid, ba.fd, ba.out, size_t(T)*D);
}
static void fwd_moe_qact(cublasHandle_t cub, const Moe2I2IParams& mp, FwdMA& ma, float* act_q, const float* d_in, int N, int aq) {
    k_rmsnorm_fwd<<<N, 256>>>(d_in, mp.ln->w, ma.xn, ma.ir, N, D, RMS_EPS);
    const float* xnq = maybe_qact(ma.xn, act_q, N, D, aq);
    gemm_f32(cub, xnq, w_c(mp.P), ma.z, N, R_PK, D);
    gemm_strided_split_pk(cub, maybe_qact_pk(ma.z, ma.pre_moe, N, aq), w_c(mp.K1), w_c(mp.K2), ma.s1, ma.s2, N);
    k_pk_2i2i_route_fwd<<<N, 1>>>(ma.s1, ma.s2, mp.d_b1, mp.d_b2, ma.idx_i, ma.idx_j, ma.slot_w, nullptr, nullptr, N, 0);
    k_moe_2i2i_fwd<<<dim3(N, K_MOE), 256>>>(xnq, w_c(mp.U), w_c(mp.V), mp.alpha->w, ma.idx_i, ma.idx_j, ma.slot_w, ma.hpre, ma.hact, ma.yslots, N);
    k_moe_sum_gate_fwd<<<(size_t(N)*D+255)/256, 256>>>(d_in, ma.yslots, mp.gate_sc->w, ma.out, N, D);
}
static void fwd_readout_raw(cublasHandle_t cub, const FrozenAssets& fa, V2WS& W, const float* h_final, float* out_logits, int N, int aq) {
    k_sub_vec_rows<<<(size_t(N)*D+255)/256, 256>>>(h_final, fa.d_hbar, W.hc, N, D);
    gemm_f32(cub, maybe_qact(W.hc, W.act_q, N, D, aq), fa.d_P_ro_2p, W.Z, N, RO_DIM, D);
    gemm_f32(cub, maybe_qact(W.Z, W.act_q, N, RO_DIM, aq), fa.d_W_ro_2p, out_logits, N, V32, RO_DIM);
    k_add_vec_rows<<<(size_t(N)*V32+255)/256, 256>>>(out_logits, fa.d_bvocab, N, V32);
}
static void fwd_readout_qact(cublasHandle_t cub, const TG1Model& M, const FrozenAssets& fa, V2WS& W, const float* h_raw, int N, int aq) {
    k_rmsnorm_fwd<<<N, 256>>>(h_raw, M.ln_out->w, W.h_norm, W.ir_out, N, D, RMS_EPS);
    k_affine_fwd<<<(size_t(N)*D+255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, N, D);
    fwd_readout_raw(cub, fa, W, W.h_final, W.logits, N, aq);
}
static void fwd_upper_step(const TG1Model& M, V2WS& W, const SeqMeta& sm, int m, const float* d_in_up, int aq, float* d_out) {
    int Tu = sm.T_up;
    gemm_f32(M.cub, maybe_qact(d_in_up, W.act_q, Tu, D, aq), w_c(M.clr[m].W_cl), W.ba.cl_logits, Tu, N_CL, D);
    k_cl06_route_fwd<<<Tu, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, Tu, 0);
    k_cl06_apply_dyn<<<(size_t(Tu)*D+255)/256, 256>>>(d_in_up, W.ba.cl_f, W.ba.x_in_cl, Tu, D, 0);
    fwd_block_qact(M.cub, M.blk[1 + (m & 1)], W.ba, W.act_q, W.ba.x_in_cl, Tu, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, aq);
    k_cl06_apply_dyn<<<(size_t(Tu)*D+255)/256, 256>>>(W.ba.out, W.ba.cl_f, W.ba.y_blk_unrot, Tu, D, 1);
    k_cl06_blend_fwd<<<(size_t(Tu)*D+255)/256, 256>>>(d_in_up, W.ba.y_blk_unrot, W.ba.cl_g, d_out, Tu, D);
}
static void fwd_full_to_top(const TG1Model& M, const FrozenAssets& fa, V2WS& W, const SeqMeta& sm, const int* d_toks, int aq, float* out_hr, int exp_T) {
    int T = sm.T, Tu = sm.T_up;
    if (T != exp_T) { fprintf(stderr, "FATAL: sm.T=%d != %d\n", T, exp_T); std::exit(2); }
    k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, T, D);
    fwd_block_qact(M.cub, M.blk[0], W.ba, W.act_q, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, aq);
    CK(cudaMemcpy(W.tmp_d, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    k_chunk_pool_fwd<<<(size_t(Tu)*D+255)/256, 256>>>(W.tmp_d, W.h_up_pool, Tu, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(Tu)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < N_UP_M; ++m) {
        fwd_upper_step(M, W, sm, m, W.h_up_cur[m], aq, W.ma.pre_moe);
        fwd_moe_qact(M.cub, M.moe[m], W.ma, W.act_q, W.ma.pre_moe, Tu, aq);
        CK(cudaMemcpy(W.h_up_cur[m+1], W.ma.out, size_t(Tu)*D*4, cudaMemcpyDeviceToDevice));
    }
    k_causal_inject_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, aq);
    CK(cudaMemcpy(W.tmp_d2, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T, aq);
    fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.ma.out, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, aq);
    CK(cudaMemcpy(out_hr, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
}

struct MseCos { double mse = 0, cos = 0; int n = 0; };
static MseCos measure_mc(V2WS& W, const float* pred, const float* tgt, const int* d_valid, int N, int cols) {
    CK(cudaMemset(W.d_se, 0, 8)); CK(cudaMemset(W.d_dot, 0, 8));
    CK(cudaMemset(W.d_pn, 0, 8)); CK(cudaMemset(W.d_tn, 0, 8)); CK(cudaMemset(W.d_nv, 0, 4));
    k_v2_mse_cos_cols<<<128, 256>>>(pred, tgt, d_valid, W.d_se, W.d_dot, W.d_pn, W.d_tn, W.d_nv, N, cols);
    double se=0,dt=0,pn=0,tn=0; int n=0;
    CK(cudaMemcpy(&se, W.d_se, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&dt, W.d_dot, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&pn, W.d_pn, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&tn, W.d_tn, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&n,  W.d_nv, 4, cudaMemcpyDeviceToHost));
    return {(n>0)?(se/double(size_t(n)*cols)):0.0, (pn>1e-30&&tn>1e-30)?(dt/std::sqrt(pn*tn)):0.0, n};
}

struct V2Val { double dense_2p=0, pq_hyb=0, top1=0, top5=0, top1_rec=0, hproj_mse=0, z_cos=0; };
static V2Val eval_h_tga3(cublasHandle_t cub, const FrozenAssets& fa, V2WS& W, const float* d_hf, const int* tgts, const int* valids, int N, int aq) {
    double sd=0,sh=0; int n1=0,n5=0,rec=0,tot=0,ms=MAX_SEQ;
    float *d_Tf,*d_zb,*d_tb,*d_lsc,*d_s1; int8_t* d_Ti8;
    CK(cudaMalloc(&d_Tf, size_t(ms)*PQ_B*PQ_K*4)); CK(cudaMalloc(&d_zb, size_t(ms)*PQ_SUB*4));
    CK(cudaMalloc(&d_tb, size_t(ms)*PQ_K*4)); CK(cudaMalloc(&d_Ti8, size_t(ms)*PQ_B*PQ_K));
    CK(cudaMalloc(&d_lsc, ms*4)); CK(cudaMalloc(&d_s1, size_t(ms)*V32*4));
    std::vector<int> idx(V32); std::vector<float> hyb(V32);
    for (int off = 0; off < N; off += ms) {
        int nr = std::min(ms, N - off);
        fwd_readout_raw(cub, fa, W, d_hf + size_t(off)*D, W.logits, nr, aq);
        const float* zq = maybe_qact(W.Z, W.act_q, nr, RO_DIM, aq);
        for (int b = 0; b < PQ_B; ++b) {
            k_extract_sub<<<(size_t(nr)*PQ_SUB+255)/256, 256>>>(zq, d_zb, nr, RO_DIM, b*PQ_SUB, PQ_SUB);
            gemm_f32(cub, d_zb, fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, nr, PQ_K, PQ_SUB);
            CK(cudaMemcpy2D(d_Tf + b*PQ_K, size_t(PQ_B)*PQ_K*4, d_tb, size_t(PQ_K)*4, size_t(PQ_K)*4, nr, cudaMemcpyDeviceToDevice));
        }
        k_quant_lut_i8<<<nr, 256>>>(d_Tf, d_Ti8, d_lsc, nr, PQ_B*PQ_K);
        k_pq_score_all<<<dim3(V32/256, nr), 256>>>(d_Ti8, d_lsc, fa.d_codes, fa.d_bvocab, d_s1, nr, V32, PQ_B, PQ_K);
        std::vector<float> h_lg(size_t(nr)*V32), h_s1(size_t(nr)*V32);
        CK(cudaMemcpy(h_lg.data(), W.logits, h_lg.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s1.data(), d_s1, h_s1.size()*4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < nr; ++r) if (valids[off+r]) {
            const float* qr = h_lg.data() + size_t(r)*V32, *sr = h_s1.data() + size_t(r)*V32;
            int tgt = tgts[off+r], bi = 0, gt = 0; float mx = -1e30f;
            for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
            double se = 0; float tv = qr[tgt];
            for (int v = 0; v < V32; ++v) { se += std::exp(double(qr[v]-mx)); if (qr[v] > tv) gt++; }
            sd += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (bi == tgt) n1++; if (gt < 5) n5++;
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin()+PQ_M, idx.end(), [&](int a, int b){ return sr[a] > sr[b]; });
            bool in_m = false; std::memcpy(hyb.data(), sr, size_t(V32)*4);
            for (int i = 0; i < PQ_M; ++i) { hyb[idx[i]] = qr[idx[i]]; if (idx[i] == bi) in_m = true; }
            if (in_m) rec++;
            float hmx = -1e30f; for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0; for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v]-hmx));
            sh += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
            tot++;
        }
    }
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1);
    return {sd/tot, sh/tot, 100.0*n1/tot, 100.0*n5/tot, 100.0*rec/tot, 0, 0};
}

static V2Val eval_t4v2_val(const TG1Model& M, const FrozenAssets& fa, const ReadoutMetricOp& op, V2WS& W, const TrajSet& val_tr, int aq) {
    double sd=0,sh=0,se_p=0,dot_z=0,pn_z=0,tn_z=0; int n1=0,n5=0,rec=0,tot=0,ms=MAX_SEQ;
    SeqMeta sm_ev; sm_ev.alloc_max(ms, 1);
    float *d_Tf,*d_zb,*d_tb,*d_lsc,*d_s1,*d_hr,*d_h40,*d_hp,*d_zs,*d_zt; __half* d_h16;
    int8_t* d_Ti8; int* d_toks;
    CK(cudaMalloc(&d_Tf, size_t(ms)*PQ_B*PQ_K*4)); CK(cudaMalloc(&d_zb, size_t(ms)*PQ_SUB*4));
    CK(cudaMalloc(&d_tb, size_t(ms)*PQ_K*4)); CK(cudaMalloc(&d_Ti8, size_t(ms)*PQ_B*PQ_K));
    CK(cudaMalloc(&d_lsc, ms*4)); CK(cudaMalloc(&d_s1, size_t(ms)*V32*4));
    CK(cudaMalloc(&d_hr, size_t(ms)*D*4)); CK(cudaMalloc(&d_h40, size_t(ms)*D*4));
    CK(cudaMalloc(&d_hp, size_t(ms)*D*4)); CK(cudaMalloc(&d_zs, size_t(ms)*RO_DIM*4));
    CK(cudaMalloc(&d_zt, size_t(ms)*RO_DIM*4)); CK(cudaMalloc(&d_h16, size_t(ms)*D*2));
    CK(cudaMalloc(&d_toks, ms*4));
    std::vector<int> idx(V32); std::vector<float> hyb(V32);
    for (uint32_t s = 0; s < val_tr.hdr.n_seqs; ++s) {
        int off = val_tr.seq_off[s], len = val_tr.seq_len[s];
        CK(cudaMemcpy(d_toks, val_tr.toks.data()+off, size_t(len)*4, cudaMemcpyHostToDevice));
        sm_ev.upload({0}, {len}, len);
        fwd_full_to_top(M, fa, W, sm_ev, d_toks, aq, d_hr, len);
        fwd_readout_qact(M.cub, M, fa, W, d_hr, len, aq);
        CK(cudaMemcpy(d_h16, val_tr.bound_ptr(5, off), size_t(len)*D*2, cudaMemcpyHostToDevice));
        k_v2_f16_to_f32<<<(size_t(len)*D+255)/256, 256>>>(d_h16, d_h40, size_t(len)*D);
        op.project_h40_nullfree(M.cub, fa, d_h40, d_hp, W.tmp_d, W.tmp_z, len);
        k_sub_vec_rows<<<(size_t(len)*D+255)/256, 256>>>(W.h_final, fa.d_hbar, W.tmp_d, len, D);
        op.proj_subspace(M.cub, W.tmp_d, op.d_M_ro, d_zs, len);
        k_sub_vec_rows<<<(size_t(len)*D+255)/256, 256>>>(d_hp, fa.d_hbar, W.tmp_d, len, D);
        op.proj_subspace(M.cub, W.tmp_d, op.d_M_ro, d_zt, len);
        std::vector<float> h_fin(size_t(len)*D), h_hp(size_t(len)*D), h_zs(size_t(len)*RO_DIM), h_zt(size_t(len)*RO_DIM);
        CK(cudaMemcpy(h_fin.data(), W.h_final, h_fin.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_hp.data(), d_hp, h_hp.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_zs.data(), d_zs, h_zs.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_zt.data(), d_zt, h_zt.size()*4, cudaMemcpyDeviceToHost));
        for (int b = 0; b < PQ_B; ++b) {
            k_extract_sub<<<(size_t(len)*PQ_SUB+255)/256, 256>>>(W.Z, d_zb, len, RO_DIM, b*PQ_SUB, PQ_SUB);
            gemm_f32(M.cub, d_zb, fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, len, PQ_K, PQ_SUB);
            CK(cudaMemcpy2D(d_Tf + b*PQ_K, size_t(PQ_B)*PQ_K*4, d_tb, size_t(PQ_K)*4, size_t(PQ_K)*4, len, cudaMemcpyDeviceToDevice));
        }
        k_quant_lut_i8<<<len, 256>>>(d_Tf, d_Ti8, d_lsc, len, PQ_B*PQ_K);
        k_pq_score_all<<<dim3(V32/256, len), 256>>>(d_Ti8, d_lsc, fa.d_codes, fa.d_bvocab, d_s1, len, V32, PQ_B, PQ_K);
        std::vector<float> h_lg(size_t(len)*V32), h_s1(size_t(len)*V32);
        CK(cudaMemcpy(h_lg.data(), W.logits, h_lg.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s1.data(), d_s1, h_s1.size()*4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < len; ++r) if (val_tr.valid[off+r]) {
            for (int d = 0; d < D; ++d) { double df = h_fin[size_t(r)*D+d] - h_hp[size_t(r)*D+d]; se_p += df*df; }
            for (int d = 0; d < RO_DIM; ++d) {
                double a = h_zs[size_t(r)*RO_DIM+d], b = h_zt[size_t(r)*RO_DIM+d];
                dot_z += a*b; pn_z += a*a; tn_z += b*b;
            }
            const float* qr = h_lg.data() + size_t(r)*V32, *sr = h_s1.data() + size_t(r)*V32;
            int tgt = val_tr.tgts[off+r], bi = 0, gt = 0; float mx = -1e30f;
            for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
            double se = 0; float tv = qr[tgt];
            for (int v = 0; v < V32; ++v) { se += std::exp(double(qr[v]-mx)); if (qr[v] > tv) gt++; }
            sd += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (bi == tgt) n1++; if (gt < 5) n5++;
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin()+PQ_M, idx.end(), [&](int a, int b){ return sr[a] > sr[b]; });
            bool in_m = false; std::memcpy(hyb.data(), sr, size_t(V32)*4);
            for (int i = 0; i < PQ_M; ++i) { hyb[idx[i]] = qr[idx[i]]; if (idx[i] == bi) in_m = true; }
            if (in_m) rec++;
            float hmx = -1e30f; for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0; for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v]-hmx));
            sh += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
            tot++;
        }
    }
    cudaFree(sm_ev.d_soff); cudaFree(sm_ev.d_slen); cudaFree(sm_ev.d_sid); cudaFree(sm_ev.d_pos);
    cudaFree(sm_ev.d_uoff); cudaFree(sm_ev.d_ulen); cudaFree(sm_ev.d_usid);
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1);
    cudaFree(d_hr); cudaFree(d_h40); cudaFree(d_hp); cudaFree(d_zs); cudaFree(d_zt); cudaFree(d_h16); cudaFree(d_toks);
    return {sd/tot, sh/tot, 100.0*n1/tot, 100.0*n5/tot, 100.0*rec/tot, se_p/double(size_t(tot)*D), dot_z/std::sqrt(std::max(1e-30, pn_z*tn_z))};
}

// -----------------------------------------------------------------------------
// Logit-Weighted Spherical-Harmonic Block Solver
// -----------------------------------------------------------------------------
using PairFn = std::function<void(int bi, float* d_in, float* d_tgt, int* d_val)>;
using GuardEvalFn = std::function<double(const float* d_out_gd)>; // lower is better

static void solve_block_logit_s3(
    TG1Model& M, BlockParams& bp, const ReadoutMetricOp& op, const float* d_Lsub,
    V2WS& W, const SeqMeta& sm_tr, const SeqMeta& sm_gd,
    int n_batches, int T, int T_gd, const PairFn& tr_fn, const PairFn& gd_fn,
    int aq, cusolverDnHandle_t cusol, const char* lbl,
    const GuardEvalFn& guard_ce_override = nullptr, bool preserve_old = false
) {
    auto t0 = std::chrono::steady_clock::now();
    bool is_chunk = (sm_tr.T_up == T);
    const int* soff_t = is_chunk ? sm_tr.d_uoff : sm_tr.d_soff;
    const int* slen_t = is_chunk ? sm_tr.d_ulen : sm_tr.d_slen;
    const int* sid_t  = is_chunk ? sm_tr.d_usid : sm_tr.d_sid;
    int nsq_t = is_chunk ? sm_tr.n_up_seqs : sm_tr.n_seqs;
    const int* soff_g = is_chunk ? sm_gd.d_uoff : sm_gd.d_soff;
    const int* slen_g = is_chunk ? sm_gd.d_ulen : sm_gd.d_slen;
    const int* sid_g  = is_chunk ? sm_gd.d_usid : sm_gd.d_sid;
    int nsq_g = is_chunk ? sm_gd.n_up_seqs : sm_gd.n_seqs;
    printf("\n  [BLOCK %s] T=%d is_chunk=%d preserve=%d metric=%s\n",
           lbl, T, int(is_chunk), int(preserve_old), guard_ce_override ? "guard_ce" : "logit_mse");

    float *d_in,*d_tgt,*d_dh,*d_ctx,*d_ystar,*d_C,*d_Weig,*d_work,*d_in_g,*d_tgt_g,*d_dh_g,*d_yg;
    int *d_val,*d_val_g,*d_info, lwork=0;
    CK(cudaMalloc(&d_in, size_t(T)*D*4)); CK(cudaMalloc(&d_tgt, size_t(T)*D*4));
    CK(cudaMalloc(&d_dh, size_t(T)*D*4)); CK(cudaMalloc(&d_ctx, size_t(T)*D*4));
    CK(cudaMalloc(&d_ystar, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&d_C, size_t(D)*D*4));
    CK(cudaMalloc(&d_Weig, D*4)); CK(cudaMalloc(&d_info, 4)); CK(cudaMalloc(&d_val, T*4));
    CK(cudaMalloc(&d_in_g, size_t(T_gd)*D*4)); CK(cudaMalloc(&d_tgt_g, size_t(T_gd)*D*4));
    CK(cudaMalloc(&d_dh_g, size_t(T_gd)*D*4)); CK(cudaMalloc(&d_yg, size_t(T_gd)*RO_DIM*4));
    CK(cudaMalloc(&d_val_g, T_gd*4));
    V2_CS(cusolverDnSsyevd_bufferSize(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_Weig, &lwork));
    CK(cudaMalloc(&d_work, size_t(std::max(1, lwork))*4));

    gd_fn(0, d_in_g, d_tgt_g, d_val_g);
    k_v2_sub<<<(size_t(T_gd)*D+255)/256, 256>>>(d_tgt_g, d_in_g, d_dh_g, size_t(T_gd)*D);
    op.proj_subspace(M.cub, d_dh_g, d_Lsub, d_yg, T_gd);

    auto eval_guard = [&]() -> double {
        fwd_block_qact(M.cub, bp, W.ba, W.act_q, d_in_g, T_gd, soff_g, slen_g, sid_g, nsq_g, aq);
        if (guard_ce_override) return guard_ce_override(W.ba.out);
        k_v2_sub<<<(size_t(T_gd)*D+255)/256, 256>>>(W.ba.out, d_tgt_g, W.tmp_d, size_t(T_gd)*D);
        op.proj_subspace(M.cub, W.tmp_d, d_Lsub, W.tmp_z, T_gd);
        CK(cudaMemset(W.tmp_z2, 0, size_t(T_gd)*RO_DIM*4));
        return measure_mc(W, W.tmp_z, W.tmp_z2, d_val_g, T_gd, RO_DIM).mse;
    };
    auto solve_mat_ridge = [&](const float* d_G, const float* d_Y, int Kdim, double rel_reg, std::vector<float>& hW_sol) {
        std::vector<float> hG(size_t(Kdim)*Kdim), hY(size_t(Kdim)*D);
        CK(cudaMemcpy(hG.data(), d_G, hG.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hY.data(), d_Y, hY.size()*4, cudaMemcpyDeviceToHost));
        std::vector<double> G64(size_t(Kdim)*Kdim), Y64(size_t(Kdim)*D), X64(size_t(Kdim)*D);
        double tr = 0; for (int i = 0; i < Kdim; ++i) { for (int j = 0; j < Kdim; ++j) G64[size_t(i)*Kdim+j] = hG[size_t(i)*Kdim+j]; tr += G64[size_t(i)*Kdim+i]; }
        double lam = rel_reg * (tr / Kdim) + 1e-6;
        for (size_t i = 0; i < Y64.size(); ++i) Y64[i] = hY[i];
        if (!solve_ridge_chol_host(G64.data(), Y64.data(), X64.data(), Kdim, D, lam)) return false;
        hW_sol.resize(size_t(D)*Kdim);
        for (int k = 0; k < Kdim; ++k) for (int d = 0; d < D; ++d) hW_sol[size_t(d)*Kdim + k] = float(X64[size_t(k)*D + d]);
        return true;
    };
    auto guard_blend = [&](ParamT* Wp, const std::vector<float>& hOld, const std::vector<float>& hSol, const char* tag) {
        double b0 = eval_guard(), best = b0; float ba = 0.0f;
        std::vector<float> hTry(hOld.size());
        float alphas[] = {0.25f, 0.5f, 0.75f, 1.0f};
        for (float a : alphas) {
            for (size_t i = 0; i < hTry.size(); ++i) hTry[i] = (1.0f-a)*hOld[i] + a*hSol[i];
            CK(cudaMemcpy(Wp->w, hTry.data(), hTry.size()*4, cudaMemcpyHostToDevice));
            k_quant_1p_rows_deq<<<Wp->rows, 256>>>(Wp->w, Wp->wq, Wp->rows, Wp->cols);
            double v = eval_guard();
            if (v < best) { best = v; ba = a; }
        }
        for (size_t i = 0; i < hTry.size(); ++i) hTry[i] = (1.0f-ba)*hOld[i] + ba*hSol[i];
        CK(cudaMemcpy(Wp->w, hTry.data(), hTry.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<Wp->rows, 256>>>(Wp->w, Wp->wq, Wp->rows, Wp->cols);
        printf("    [GUARD %s.%s] alpha=%.2f %.5f -> %.5f (d=%+.5f)\n", lbl, tag, ba, b0, best, best - b0);
    };

    int nb_stat = std::min(8, n_batches);

    // Step 1: Logit-subspace aligned Q, K, V
    if (!preserve_old) {
        float *d_Cq,*d_Ck,*d_Cxd;
        CK(cudaMalloc(&d_Cq, size_t(R_ATTN)*D*4)); CK(cudaMemset(d_Cq, 0, size_t(R_ATTN)*D*4));
        CK(cudaMalloc(&d_Ck, size_t(R_ATTN)*D*4)); CK(cudaMemset(d_Ck, 0, size_t(R_ATTN)*D*4));
        CK(cudaMalloc(&d_Cxd, size_t(D)*R_ATTN*4)); CK(cudaMemset(d_Cxd, 0, size_t(D)*R_ATTN*4));
        CK(cudaMemset(d_C, 0, size_t(D)*D*4));
        for (int b = 0; b < nb_stat; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_dh, size_t(T)*D);
            k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_dh, d_val, T, D);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, W.ba.xn, W.ba.ir1, T, D, RMS_EPS);
            k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn, d_val, T, D);
            k_v2_causal_ctx<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn, sid_t, d_ctx, T, D, 0.85f);
            k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_ctx, d_val, T, D);
            op.proj_subspace(M.cub, d_dh, d_Lsub, d_ystar, T);
            gemm_rm_tn(M.cub, d_ystar, W.ba.xn, d_Cq, T, R_ATTN, D, 1.0f);
            gemm_rm_tn(M.cub, d_ystar, d_ctx,   d_Ck, T, R_ATTN, D, 1.0f);
            gemm_rm_tn(M.cub, W.ba.xn, W.ba.xn, d_C,  T, D, D, 1.0f);
            gemm_rm_tn(M.cub, W.ba.xn, d_ystar, d_Cxd, T, D, R_ATTN, 1.0f);
        }
        k_v2_norm_rows<<<R_ATTN, 256>>>(d_Cq, R_ATTN, D);
        k_v2_norm_rows<<<R_ATTN, 256>>>(d_Ck, R_ATTN, D);
        CK(cudaMemcpy(bp.wq->w, d_Cq, size_t(R_ATTN)*D*4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(bp.wk->w, d_Ck, size_t(R_ATTN)*D*4, cudaMemcpyDeviceToDevice));
        {
            std::vector<float> hd(D);
            CK(cudaMemcpy2D(hd.data(), 4, d_C, size_t(D+1)*4, 4, D, cudaMemcpyDeviceToHost));
            double tr = 0; for (int i = 0; i < D; ++i) tr += hd[i];
            float lam = float(0.05 * (tr / D) + 1e-4);
            for (int i = 0; i < D; ++i) hd[i] += lam;
            CK(cudaMemcpy2D(d_C, size_t(D+1)*4, hd.data(), 4, 4, D, cudaMemcpyHostToDevice));
            int lwp = 0; V2_CS(cusolverDnSpotrf_bufferSize(cusol, CUBLAS_FILL_MODE_LOWER, D, d_C, D, &lwp));
            float *d_wp, *d_rhs; CK(cudaMalloc(&d_wp, size_t(std::max(1,lwp))*4)); CK(cudaMalloc(&d_rhs, size_t(D)*R_ATTN*4));
            V2_CS(cusolverDnSpotrf(cusol, CUBLAS_FILL_MODE_LOWER, D, d_C, D, d_wp, lwp, d_info));
            const float one = 1.0f, zero = 0.0f;
            CB(cublasSgeam(M.cub, CUBLAS_OP_T, CUBLAS_OP_N, D, R_ATTN, &one, d_Cxd, R_ATTN, &zero, d_rhs, D, d_rhs, D));
            V2_CS(cusolverDnSpotrs(cusol, CUBLAS_FILL_MODE_LOWER, D, R_ATTN, d_C, D, d_rhs, D, d_info));
            int inf = 0; CK(cudaMemcpy(&inf, d_info, 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(bp.wv->w, inf == 0 ? d_rhs : d_Ck, size_t(R_ATTN)*D*4, cudaMemcpyDeviceToDevice));
            k_v2_norm_rows<<<R_ATTN, 256>>>(bp.wv->w, R_ATTN, D);
            cudaFree(d_wp); cudaFree(d_rhs);
        }
        k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wq->w, bp.wq->wq, R_ATTN, D);
        k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wk->w, bp.wk->wq, R_ATTN, D);
        k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wv->w, bp.wv->wq, R_ATTN, D);
        cudaFree(d_Cq); cudaFree(d_Ck); cudaFree(d_Cxd);

        // Multi-scale SU(2) Lie rotor base
        std::vector<float> h_om(H_S3*3, 0.0f), h_omb(H_S3*3, 0.0f), h_kk(H_S3, 0.05f);
        for (int h = 0; h < H_S3; ++h) h_omb[h*3 + (h%3)] = float(std::tan(3.14159265358979 / (4.0 * std::pow(2.0, double(h)/2.5))));
        CK(cudaMemcpy(bp.omega->w, h_omb.data(), h_omb.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(bp.kura_k->w, h_kk.data(), h_kk.size()*4, cudaMemcpyHostToDevice));

        // Step 2: Exact 9x9 Sobolev S^3 harmonic filter (apples-to-apples L=1 vs L=8!)
        float *d_G9, *d_b9;
        CK(cudaMalloc(&d_G9, size_t(H_S3)*81*4)); CK(cudaMemset(d_G9, 0, size_t(H_S3)*81*4));
        CK(cudaMalloc(&d_b9, size_t(H_S3)*9*4));  CK(cudaMemset(d_b9, 0, size_t(H_S3)*9*4));
        int nb_s3 = std::min(4, n_batches);
        for (int b = 0; b < nb_s3; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_dh, size_t(T)*D);
            op.proj_subspace(M.cub, d_dh, d_Lsub, d_ystar, T);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, W.ba.xn, W.ba.ir1, T, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ba.xn, W.act_q, T, D, aq);
            gemm_f32(M.cub, xnq, bp.wq->wq, W.ba.Q, T, R_ATTN, D);
            gemm_f32(M.cub, xnq, bp.wk->wq, W.ba.K, T, R_ATTN, D);
            gemm_f32(M.cub, xnq, bp.wv->wq, W.ba.V, T, R_ATTN, D);
            k_rotor_kuramoto_fwd<<<nsq_t, H_S3>>>(bp.omega->w, bp.kura_k->w, soff_t, slen_t, W.ba.R_hist, W.ba.inv_n_hist, nsq_t);
            size_t nb_all = size_t(T)*H_S3*NB_H;
            k_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(W.ba.Q, W.ba.R_hist, W.ba.Qr, T);
            k_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(W.ba.K, W.ba.R_hist, W.ba.Kr, T);
            k_encode_2i<<<(nb_all+255)/256, 256>>>(W.ba.Qr, W.ba.qi, W.ba.qg, T, R_ATTN, 0);
            k_encode_2i<<<(nb_all+255)/256, 256>>>(W.ba.Kr, W.ba.ki, W.ba.kg, T, R_ATTN, 0);
            k_v2_accum_s3_harmonic_9x9<<<dim3(T, H_S3), 64>>>(W.ba.qi, W.ba.qg, W.ba.ki, W.ba.kg, W.ba.V, d_ystar, sid_t, d_val, d_G9, d_b9, T);
        }
        std::vector<float> hG9(size_t(H_S3)*81), hb9(size_t(H_S3)*9), h_yg(size_t(T_gd)*RO_DIM);
        std::vector<int> hi_vg(T_gd);
        CK(cudaMemcpy(hG9.data(), d_G9, hG9.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb9.data(), d_b9, hb9.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_yg.data(), d_yg, h_yg.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi_vg.data(), d_val_g, T_gd*4, cudaMemcpyDeviceToHost));
        cudaFree(d_G9); cudaFree(d_b9);

        auto eval_s3_r2 = [&](int lmax) -> double {
            fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in_g, T_gd, soff_g, slen_g, sid_g, nsq_g, aq, lmax);
            std::vector<float> ho(size_t(T_gd)*R_ATTN); CK(cudaMemcpy(ho.data(), W.ba.s3_o, ho.size()*4, cudaMemcpyDeviceToHost));
            double st=0, sr=0;
            for (int h = 0; h < H_S3; ++h) {
                double dot=0,pn=0,tn=0;
                for (int t = 0; t < T_gd; ++t) if (hi_vg[t]) for (int d = 0; d < HD; ++d) {
                    double p = ho[size_t(t)*R_ATTN+h*HD+d], y = h_yg[size_t(t)*RO_DIM+h*HD+d];
                    dot += p*y; pn += p*p; tn += y*y;
                }
                double a = (pn>1e-12)?(dot/pn):0.0; st += tn; sr += std::max(0.0, tn - a*dot);
            }
            return 1.0 - sr / std::max(1e-12, st);
        };
        auto solve_g9 = [&](double ls, std::vector<float>& gout) {
            gout.assign(H_S3*9, 0.0f);
            for (int h = 0; h < H_S3; ++h) {
                double G[81], b[9], x[9], tr = 0;
                for (int r = 0; r < 9; ++r) { for (int c = 0; c < 9; ++c) G[r*9+c] = hG9[h*81+r*9+c]; tr += G[r*9+r]; b[r] = hb9[h*9+r]; }
                double sc = std::max(1e-6, tr/9.0);
                for (int l = 0; l < 9; ++l) G[l*9+l] += ls * sc * double(l*(l+1)) + 1e-3*sc;
                if (solve_ridge_chol_host(G, b, x, 9, 1, 0.0)) for (int l = 0; l < 9; ++l) gout[h*9+l] = float(std::max(-2.0, std::min(2.0, x[l])));
                else gout[h*9+1] = 0.125f;
            }
        };
        double lams[3] = {1e-3, 1e-2, 1e-1};
        double best_r2_l1 = -1e9, best_r2_l8 = -1e9, best_ls = 1e-3, r2_l1_at_best = 0;
        std::vector<float> best_g(H_S3*9, 0.0f), try_g;
        for (double ls : lams) {
            solve_g9(ls, try_g);
            CK(cudaMemcpy(bp.g_s3->w, try_g.data(), try_g.size()*4, cudaMemcpyHostToDevice));
            double r1 = eval_s3_r2(1), r8 = eval_s3_r2(8);
            if (r1 > best_r2_l1) best_r2_l1 = r1;
            if (r8 > best_r2_l8) { best_r2_l8 = r8; best_ls = ls; r2_l1_at_best = r1; best_g = try_g; }
        }
        CK(cudaMemcpy(bp.g_s3->w, best_g.data(), best_g.size()*4, cudaMemcpyHostToDevice));
        double elo=0,ehi=0;
        for (int h = 0; h < H_S3; ++h) {
            for (int l = 0; l < 2; ++l) elo += double(best_g[h*9+l])*best_g[h*9+l];
            for (int l = 2; l < 9; ++l) ehi += double(best_g[h*9+l])*best_g[h*9+l];
        }
        printf("    [S3-9x9] lam=%.0e R2(L=1@lam)=%.5f R2(L=8)=%.5f (d=%+.5f, bestL1=%.5f) | E(l>=2)=%.1f%%\n",
               best_ls, r2_l1_at_best, best_r2_l8, best_r2_l8 - r2_l1_at_best, best_r2_l1, 100.0*ehi/std::max(1e-12, elo+ehi));

        // Step 3: Rotor/Kuramoto & V11-F multi-scale sweep (reporting effective gamma!)
        float sc_om[] = {0.0f, 0.25f, 0.5f, 1.0f, 2.0f}, best_so = 1.0f, best_rk = float(best_r2_l8);
        for (float s : sc_om) {
            for (size_t i = 0; i < h_om.size(); ++i) h_om[i] = h_omb[i]*s;
            CK(cudaMemcpy(bp.omega->w, h_om.data(), h_om.size()*4, cudaMemcpyHostToDevice));
            double r2 = eval_s3_r2(8); if (r2 > best_rk) { best_rk = float(r2); best_so = s; }
        }
        for (size_t i = 0; i < h_om.size(); ++i) h_om[i] = h_omb[i]*best_so;
        CK(cudaMemcpy(bp.omega->w, h_om.data(), h_om.size()*4, cudaMemcpyHostToDevice));
        float ks[] = {0.0f, 0.05f, 0.15f}, best_k = 0.05f;
        for (float k : ks) {
            std::fill(h_kk.begin(), h_kk.end(), k);
            CK(cudaMemcpy(bp.kura_k->w, h_kk.data(), h_kk.size()*4, cudaMemcpyHostToDevice));
            double r2 = eval_s3_r2(8); if (r2 > best_rk) { best_rk = float(r2); best_k = k; }
        }
        std::fill(h_kk.begin(), h_kk.end(), best_k);
        CK(cudaMemcpy(bp.kura_k->w, h_kk.data(), h_kk.size()*4, cudaMemcpyHostToDevice));
        printf("    [ROTOR] scale_om=%.2f kura_k=%.2f -> R2=%.5f\n", best_so, best_k, best_rk);

        fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in_g, T_gd, soff_g, slen_g, sid_g, nsq_g, aq, 8);
        std::vector<float> h_s3o(size_t(T_gd)*R_ATTN), h_rem(size_t(T_gd)*R_ATTN), h_v11(size_t(T_gd)*R_ATTN);
        CK(cudaMemcpy(h_s3o.data(), W.ba.s3_o, h_s3o.size()*4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_rem.size(); ++i) h_rem[i] = h_yg[i] - h_s3o[i];
        float decs[9] = {0.50f,0.70f,0.82f,0.90f,0.94f,0.97f,0.985f,0.992f,0.997f};
        std::vector<float> best_gv(H_S3, 0.0f), best_gam(H_S3, 0.9225f); std::vector<double> best_hr2(H_S3, -1e9);
        for (int di = 0; di < 9; ++di) {
            float lam = decs[di], graw = std::log(lam/(1.0f-lam)), gam = 0.85f + 0.145f*lam;
            std::vector<float> gt(H_S3, graw);
            CK(cudaMemcpy(bp.g_v11f->w, gt.data(), gt.size()*4, cudaMemcpyHostToDevice));
            k_v11f_fwd<<<dim3(nsq_g, H_S3), HD>>>(W.ba.Qr, W.ba.Kr, W.ba.V, bp.g_v11f->w, soff_g, slen_g, W.ba.v11_o, nullptr, nsq_g);
            CK(cudaMemcpy(h_v11.data(), W.ba.v11_o, h_v11.size()*4, cudaMemcpyDeviceToHost));
            for (int h = 0; h < H_S3; ++h) {
                double dt=0,pn=0,tn=0;
                for (int t = 0; t < T_gd; ++t) if (hi_vg[t]) for (int d = 0; d < HD; ++d) {
                    double p = h_v11[size_t(t)*R_ATTN+h*HD+d], y = h_rem[size_t(t)*R_ATTN+h*HD+d];
                    dt += p*y; pn += p*p; tn += y*y;
                }
                double r2 = (pn>1e-12&&tn>1e-12)?((dt*dt)/(pn*tn)):0.0;
                if (r2 > best_hr2[h]) { best_hr2[h] = r2; best_gv[h] = graw; best_gam[h] = gam; }
            }
        }
        CK(cudaMemcpy(bp.g_v11f->w, best_gv.data(), best_gv.size()*4, cudaMemcpyHostToDevice));
        printf("    [V11-F] eff_gamma=");
        for (int h = 0; h < H_S3; ++h) printf("%.4f%s", best_gam[h], h+1==H_S3?"\n":",");
    }

    // Step 4: W_o, W_u, logit-aligned W_g, and W_d
    float *d_G, *d_Y, *d_yt;
    CK(cudaMalloc(&d_G, size_t(R_ATTN)*R_ATTN*4)); CK(cudaMalloc(&d_Y, size_t(R_ATTN)*D*4)); CK(cudaMalloc(&d_yt, size_t(T)*D*4));
    CK(cudaMemset(d_G, 0, size_t(R_ATTN)*R_ATTN*4)); CK(cudaMemset(d_Y, 0, size_t(R_ATTN)*D*4));
    for (int b = 0; b < n_batches; ++b) {
        tr_fn(b, d_in, d_tgt, d_val);
        fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, soff_t, slen_t, sid_t, nsq_t, aq, 8);
        CK(cudaMemcpy(W.tmp_d, maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, aq), size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice));
        k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_yt, size_t(T)*D);
        k_v2_mask_rows<<<(size_t(T)*R_ATTN+255)/256, 256>>>(W.tmp_d, d_val, T, R_ATTN);
        k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_val, T, D);
        gemm_rm_tn(M.cub, W.tmp_d, W.tmp_d, d_G, T, R_ATTN, R_ATTN, 1.0f);
        gemm_rm_tn(M.cub, W.tmp_d, d_yt,    d_Y, T, R_ATTN, D,      1.0f);
    }
    { std::vector<float> hO(size_t(D)*R_ATTN), hS; CK(cudaMemcpy(hO.data(), bp.wo->w, hO.size()*4, cudaMemcpyDeviceToHost));
      if (solve_mat_ridge(d_G, d_Y, R_ATTN, 1e-2, hS)) guard_blend(bp.wo, hO, hS, "wo"); }

    if (!preserve_old) {
        CK(cudaMemset(d_C, 0, size_t(D)*D*4));
        float* d_Mg; CK(cudaMalloc(&d_Mg, size_t(S_INTER)*D*4)); CK(cudaMemset(d_Mg, 0, size_t(S_INTER)*D*4));
        for (int b = 0; b < nb_stat; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, soff_t, slen_t, sid_t, nsq_t, aq, 8);
            gemm_f32(M.cub, maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, aq), bp.wo->wq, W.ba.ao, T, D, R_ATTN);
            k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, W.ba.ao, W.ba.x_mid, size_t(T)*D);
            k_rmsnorm_fwd<<<T, 256>>>(W.ba.x_mid, bp.ln2->w, W.ba.xn2, W.ba.ir2, T, D, RMS_EPS);
            k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, W.ba.x_mid, d_yt, size_t(T)*D);
            k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn2, d_val, T, D);
            k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_val, T, D);
            gemm_rm_tn(M.cub, W.ba.xn2, W.ba.xn2, d_C, T, D, D, 1.0f);
            // Logit-aligned W_g directly in d_Lsub subspace!
            op.proj_subspace(M.cub, d_yt, d_Lsub, d_ystar, T);
            gemm_rm_tn(M.cub, d_ystar, W.ba.xn2, d_Mg, T, S_INTER, D, 1.0f);
        }
        V2_CS(cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_Weig, d_work, lwork, d_info));
        std::vector<float> htop(size_t(S_INTER)*D);
        for (int r = 0; r < S_INTER; ++r) CK(cudaMemcpy(htop.data()+size_t(r)*D, d_C+size_t(D-1-r)*D, D*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bp.wu->w, htop.data(), htop.size()*4, cudaMemcpyHostToDevice));
        k_v2_norm_rows<<<S_INTER, 256>>>(d_Mg, S_INTER, D);
        CK(cudaMemcpy(bp.wg->w, d_Mg, size_t(S_INTER)*D*4, cudaMemcpyDeviceToDevice));
        k_quant_1p_rows_deq<<<S_INTER, 256>>>(bp.wu->w, bp.wu->wq, S_INTER, D);
        k_quant_1p_rows_deq<<<S_INTER, 256>>>(bp.wg->w, bp.wg->wq, S_INTER, D);
        cudaFree(d_Mg);
    }

    CK(cudaMemset(d_G, 0, size_t(S_INTER)*S_INTER*4)); CK(cudaMemset(d_Y, 0, size_t(S_INTER)*D*4));
    for (int b = 0; b < n_batches; ++b) {
        tr_fn(b, d_in, d_tgt, d_val);
        fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, soff_t, slen_t, sid_t, nsq_t, aq, 8);
        gemm_f32(M.cub, maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, aq), bp.wo->wq, W.ba.ao, T, D, R_ATTN);
        k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, W.ba.ao, W.ba.x_mid, size_t(T)*D);
        k_rmsnorm_fwd<<<T, 256>>>(W.ba.x_mid, bp.ln2->w, W.ba.xn2, W.ba.ir2, T, D, RMS_EPS);
        const float* xn2q = maybe_qact(W.ba.xn2, W.act_q, T, D, aq);
        gemm_f32(M.cub, xn2q, bp.wg->wq, W.ba.fg, T, S_INTER, D);
        gemm_f32(M.cub, xn2q, bp.wu->wq, W.ba.fu, T, S_INTER, D);
        k_relu2_gate_fwd<<<(size_t(T)*S_INTER+255)/256, 256>>>(W.ba.fg, W.ba.fu, W.ba.fh, size_t(T)*S_INTER);
        CK(cudaMemcpy(W.tmp_d, maybe_qact(W.ba.fh, W.act_q, T, S_INTER, aq), size_t(T)*S_INTER*4, cudaMemcpyDeviceToDevice));
        k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, W.ba.x_mid, d_yt, size_t(T)*D);
        k_v2_mask_rows<<<(size_t(T)*S_INTER+255)/256, 256>>>(W.tmp_d, d_val, T, S_INTER);
        k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_val, T, D);
        gemm_rm_tn(M.cub, W.tmp_d, W.tmp_d, d_G, T, S_INTER, S_INTER, 1.0f);
        gemm_rm_tn(M.cub, W.tmp_d, d_yt,    d_Y, T, S_INTER, D,       1.0f);
    }
    { std::vector<float> hO(size_t(D)*S_INTER), hS; CK(cudaMemcpy(hO.data(), bp.wd->w, hO.size()*4, cudaMemcpyDeviceToHost));
      if (solve_mat_ridge(d_G, d_Y, S_INTER, 1e-2, hS)) guard_blend(bp.wd, hO, hS, "wd"); }

    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("    [DONE %s] guard_metric=%.5f (%.1fs)\n", lbl, eval_guard(), el);
    cudaFree(d_G); cudaFree(d_Y); cudaFree(d_yt);
    cudaFree(d_in); cudaFree(d_tgt); cudaFree(d_dh); cudaFree(d_ctx); cudaFree(d_ystar);
    cudaFree(d_C); cudaFree(d_Weig); cudaFree(d_work); cudaFree(d_val); cudaFree(d_info);
    cudaFree(d_in_g); cudaFree(d_tgt_g); cudaFree(d_dh_g); cudaFree(d_yg); cudaFree(d_val_g);
}

// Post-1P Cl+(0,6) router fit & actual k_cl06_route_fwd active-frame/entropy check!
static void fit_cl06_router(TG1Model& M, Cl06Router& cr, V2WS& W, int n_batches, int Tu, int T_gd_up, const PairFn& tr_fn, const PairFn& gd_fn, int aq, const char* lbl) {
    int nb = std::min(8, n_batches);
    std::vector<float> hX; hX.reserve(size_t(nb)*Tu*D);
    float *d_in, *d_tgt; int* d_val;
    CK(cudaMalloc(&d_in, size_t(std::max(Tu, T_gd_up))*D*4));
    CK(cudaMalloc(&d_tgt, size_t(std::max(Tu, T_gd_up))*D*4));
    CK(cudaMalloc(&d_val, std::max(Tu, T_gd_up)*4));
    for (int b = 0; b < nb; ++b) {
        tr_fn(b, d_in, d_tgt, d_val);
        std::vector<float> hx(size_t(Tu)*D); std::vector<int> hv(Tu);
        CK(cudaMemcpy(hx.data(), d_in, hx.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hv.data(), d_val, Tu*4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < Tu; ++t) if (hv[t]) {
            double n2 = 0; for (int d = 0; d < D; ++d) n2 += double(hx[size_t(t)*D+d])*hx[size_t(t)*D+d];
            float inv = float(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int d = 0; d < D; ++d) hX.push_back(hx[size_t(t)*D+d]*inv);
        }
    }
    int N = int(hX.size() / D);
    std::vector<float> cent(size_t(N_CL)*D, 0.0f);
    for (int c = 0; c < N_CL; ++c) std::memcpy(cent.data()+size_t(c)*D, hX.data()+size_t((uint64_t(c)*N)/N_CL)*D, size_t(D)*4);
    std::vector<int> asg(N, 0), cnt(N_CL, 0);
    for (int it = 0; it < 12; ++it) {
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < N; ++i) {
            int bc = 0; float bd = -1e30f;
            for (int c = 0; c < N_CL; ++c) {
                float dt = 0; for (int d = 0; d < D; ++d) dt += hX[size_t(i)*D+d]*cent[size_t(c)*D+d];
                if (dt > bd) { bd = dt; bc = c; }
            }
            asg[i] = bc; cnt[bc]++;
        }
        std::fill(cent.begin(), cent.end(), 0.0f);
        for (int i = 0; i < N; ++i) for (int d = 0; d < D; ++d) cent[size_t(asg[i])*D+d] += hX[size_t(i)*D+d];
        for (int c = 0; c < N_CL; ++c) {
            if (cnt[c] == 0) std::memcpy(cent.data()+size_t(c)*D, hX.data()+size_t((uint64_t(c*131+it*17)*997)%std::max(1,N))*D, size_t(D)*4);
            double n2 = 0; for (int d = 0; d < D; ++d) n2 += double(cent[size_t(c)*D+d])*cent[size_t(c)*D+d];
            float inv = float(1.0/std::sqrt(std::max(1e-12, n2)));
            for (int d = 0; d < D; ++d) cent[size_t(c)*D+d] *= inv;
        }
    }
    CK(cudaMemcpy(cr.W_cl->w, cent.data(), cent.size()*4, cudaMemcpyHostToDevice));
    k_quant_1p_rows_deq<<<N_CL, 256>>>(cr.W_cl->w, cr.W_cl->wq, N_CL, D);
    // Measure ACTUAL POST-1P routing on guard chunks!
    gd_fn(0, d_in, d_tgt, d_val);
    gemm_f32(M.cub, maybe_qact(d_in, W.act_q, T_gd_up, D, aq), cr.W_cl->wq, W.ba.cl_logits, T_gd_up, N_CL, D);
    k_cl06_route_fwd<<<T_gd_up, 1>>>(W.ba.cl_logits, cr.d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_gd_up, 0);
    std::vector<int> hf(T_gd_up), hv(T_gd_up), pcnt(N_CL, 0);
    CK(cudaMemcpy(hf.data(), W.ba.cl_f, T_gd_up*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv.data(), d_val, T_gd_up*4, cudaMemcpyDeviceToHost));
    int nv = 0; for (int t = 0; t < T_gd_up; ++t) if (hv[t]) { pcnt[hf[t]]++; nv++; }
    int act_f = 0; double ent = 0;
    for (int c = 0; c < N_CL; ++c) if (pcnt[c] > 0) { act_f++; double p = double(pcnt[c])/std::max(1, nv); ent -= p*std::log(p); }
    printf("    [CL06 %s] POST-1P guard routing: active_frames=%d/64 ent=%.3f (max=%.3f, n=%d)\n", lbl, act_f, ent, std::log(64.0), nv);
    cudaFree(d_in); cudaFree(d_tgt); cudaFree(d_val);
}

// Logit-Space 2I x 2I Expert Bank Tiler (512-D logit-space alpha Cholesky!)
static void tile_moe_logit_2i2i(
    TG1Model& M, Moe2I2IParams& mp, const ReadoutMetricOp& op, const float* d_Lsub,
    V2WS& W, int n_batches, int T, int T_gd, const PairFn& tr_fn, const PairFn& gd_fn,
    int aq, cusolverDnHandle_t cusol, const char* lbl,
    bool reinit_pk_u = true, bool preserve_old_y = false,
    const GuardEvalFn& guard_ce_override = nullptr
) {
    auto t0 = std::chrono::steady_clock::now();
    float *d_in,*d_tgt,*d_in_g,*d_tgt_g,*d_res_t,*d_yold,*d_comb,*d_dy_z;
    int *d_val,*d_val_g;
    CK(cudaMalloc(&d_in, size_t(T)*D*4)); CK(cudaMalloc(&d_tgt, size_t(T)*D*4));
    CK(cudaMalloc(&d_res_t, size_t(T)*D*4)); CK(cudaMalloc(&d_yold, size_t(T)*D*4));
    CK(cudaMalloc(&d_comb, size_t(T)*D*4)); CK(cudaMalloc(&d_dy_z, size_t(T)*RO_DIM*4));
    CK(cudaMalloc(&d_val, T*4));
    CK(cudaMalloc(&d_in_g, size_t(T_gd)*D*4)); CK(cudaMalloc(&d_tgt_g, size_t(T_gd)*D*4));
    CK(cudaMalloc(&d_val_g, T_gd*4));

    gd_fn(0, d_in_g, d_tgt_g, d_val_g);
    auto eval_gd = [&](const float* out_p) -> double {
        if (guard_ce_override) return guard_ce_override(out_p);
        k_v2_sub<<<(size_t(T_gd)*D+255)/256, 256>>>(out_p, d_tgt_g, W.tmp_d, size_t(T_gd)*D);
        op.proj_subspace(M.cub, W.tmp_d, d_Lsub, W.tmp_z, T_gd);
        CK(cudaMemset(W.tmp_z2, 0, size_t(T_gd)*RO_DIM*4));
        return measure_mc(W, W.tmp_z, W.tmp_z2, d_val_g, T_gd, RO_DIM).mse;
    };

    std::vector<float> hV_old(size_t(N_2I)*R_E*D), h_al_old(size_t(NE_2I2I)*R_E), h_g_old(D);
    CK(cudaMemcpy(hV_old.data(), mp.V->w, hV_old.size()*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_al_old.data(), mp.alpha->w, h_al_old.size()*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_g_old.data(), mp.gate_sc->w, D*4, cudaMemcpyDeviceToHost));
    double m_before = 0;
    if (preserve_old_y) { fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in_g, T_gd, aq); m_before = eval_gd(W.ma.out); }
    else m_before = eval_gd(d_in_g);

    if (reinit_pk_u) {
        // Balanced PK router
        float *d_C,*d_Weig,*d_work; int *d_info, lw=0;
        CK(cudaMalloc(&d_C, size_t(D)*D*4)); CK(cudaMemset(d_C, 0, size_t(D)*D*4));
        CK(cudaMalloc(&d_Weig, D*4)); CK(cudaMalloc(&d_info, 4));
        V2_CS(cusolverDnSsyevd_bufferSize(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_Weig, &lw));
        CK(cudaMalloc(&d_work, size_t(std::max(1,lw))*4));
        int nb = std::min(8, n_batches);
        for (int b = 0; b < nb; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ma.xn, d_val, T, D);
            gemm_rm_tn(M.cub, W.ma.xn, W.ma.xn, d_C, T, D, D, 1.0f);
        }
        V2_CS(cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_Weig, d_work, lw, d_info));
        std::vector<float> hP(size_t(R_PK)*D);
        for (int r = 0; r < R_PK; ++r) CK(cudaMemcpy(hP.data()+size_t(r)*D, d_C+size_t(D-1-r)*D, D*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mp.P->w, hP.data(), hP.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<R_PK, 256>>>(mp.P->w, mp.P->wq, R_PK, D);
        cudaFree(d_C); cudaFree(d_Weig); cudaFree(d_work); cudaFree(d_info);

        std::vector<float> hZ; hZ.reserve(size_t(nb)*T*R_PK);
        for (int b = 0; b < nb; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            gemm_f32(M.cub, maybe_qact(W.ma.xn, W.act_q, T, D, aq), mp.P->wq, W.ma.z, T, R_PK, D);
            std::vector<float> hz(size_t(T)*R_PK); std::vector<int> hv(T);
            CK(cudaMemcpy(hz.data(), W.ma.z, hz.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), d_val, T*4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) if (hv[t]) hZ.insert(hZ.end(), hz.begin()+size_t(t)*R_PK, hz.begin()+size_t(t+1)*R_PK);
        }
        int Nz = int(hZ.size() / R_PK);
        auto fit_k = [&](int hoff, ParamT* Kp) {
            std::vector<float> X(size_t(Nz)*R_PK2), cent(size_t(N_2I)*R_PK2, 0.0f);
            for (int i = 0; i < Nz; ++i) {
                double n2 = 0; for (int d = 0; d < R_PK2; ++d) { float v = hZ[size_t(i)*R_PK+hoff+d]; n2 += double(v)*v; X[size_t(i)*R_PK2+d] = v; }
                float inv = float(1.0/std::sqrt(std::max(1e-12, n2)));
                for (int d = 0; d < R_PK2; ++d) X[size_t(i)*R_PK2+d] *= inv;
            }
            for (int c = 0; c < N_2I; ++c) std::memcpy(cent.data()+size_t(c)*R_PK2, X.data()+size_t((uint64_t(c)*Nz)/N_2I)*R_PK2, size_t(R_PK2)*4);
            std::vector<int> asg(Nz, 0), cnt(N_2I, 0);
            for (int it = 0; it < 15; ++it) {
                std::fill(cnt.begin(), cnt.end(), 0);
                for (int i = 0; i < Nz; ++i) {
                    int bc = 0; float bd = -1e30f;
                    for (int c = 0; c < N_2I; ++c) {
                        float dt = 0; for (int d = 0; d < R_PK2; ++d) dt += X[size_t(i)*R_PK2+d]*cent[size_t(c)*R_PK2+d];
                        if (dt > bd) { bd = dt; bc = c; }
                    }
                    asg[i] = bc; cnt[bc]++;
                }
                std::fill(cent.begin(), cent.end(), 0.0f);
                for (int i = 0; i < Nz; ++i) for (int d = 0; d < R_PK2; ++d) cent[size_t(asg[i])*R_PK2+d] += X[size_t(i)*R_PK2+d];
                for (int c = 0; c < N_2I; ++c) {
                    if (cnt[c] == 0) std::memcpy(cent.data()+size_t(c)*R_PK2, X.data()+size_t((uint64_t(c*131+it*17)*997)%std::max(1,Nz))*R_PK2, size_t(R_PK2)*4);
                    double n2 = 0; for (int d = 0; d < R_PK2; ++d) n2 += double(cent[size_t(c)*R_PK2+d])*cent[size_t(c)*R_PK2+d];
                    float inv = float(1.0/std::sqrt(std::max(1e-12, n2)));
                    for (int d = 0; d < R_PK2; ++d) cent[size_t(c)*R_PK2+d] *= inv;
                }
            }
            CK(cudaMemcpy(Kp->w, cent.data(), cent.size()*4, cudaMemcpyHostToDevice));
            k_quant_1p_rows_deq<<<N_2I, 256>>>(Kp->w, Kp->wq, N_2I, R_PK2);
        };
        fit_k(0, mp.K1); fit_k(R_PK2, mp.K2);
        CK(cudaMemset(mp.d_b1, 0, N_2I*4)); CK(cudaMemset(mp.d_b2, 0, N_2I*4));

        // Cross-cov U[bi] sketching LOGIT-PROJECTED residual via op.d_sketch [512, 32]!
        float* d_Mu; CK(cudaMalloc(&d_Mu, size_t(N_2I)*R_E*D*4)); CK(cudaMemset(d_Mu, 0, size_t(N_2I)*R_E*D*4));
        for (int b = 0; b < n_batches; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_res_t, size_t(T)*D);
            op.proj_subspace(M.cub, d_res_t, d_Lsub, d_dy_z, T);
            gemm_rm_nn(M.cub, d_dy_z, op.d_sketch, W.dz_sk, T, RO_DIM, R_E, 0.0f);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ma.xn, W.act_q, T, D, aq);
            gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, T, R_PK, D);
            gemm_strided_split_pk(M.cub, maybe_qact_pk(W.ma.z, W.ma.pre_moe, T, aq), mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, T);
            k_pk_2i2i_route_fwd<<<T, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, T, 0);
            k_v2_accum_mu<<<dim3(T, K_MOE), 256>>>(xnq, W.dz_sk, W.ma.idx_i, W.ma.slot_w, d_val, d_Mu, T);
        }
        k_v2_norm_rows<<<N_2I*R_E, 256>>>(d_Mu, N_2I*R_E, D);
        CK(cudaMemcpy(mp.U->w, d_Mu, size_t(N_2I)*R_E*D*4, cudaMemcpyDeviceToDevice));
        k_quant_1p_rows_deq<<<N_2I*R_E, 256>>>(mp.U->w, mp.U->wq, N_2I*R_E, D);
        cudaFree(d_Mu);
    }

    float *d_Vold_wq = nullptr, *d_al_old_d = nullptr;
    if (preserve_old_y) {
        CK(cudaMalloc(&d_Vold_wq, size_t(N_2I)*R_E*D*4));
        CK(cudaMemcpy(d_Vold_wq, mp.V->wq, size_t(N_2I)*R_E*D*4, cudaMemcpyDeviceToDevice));
        CK(cudaMalloc(&d_al_old_d, size_t(NE_2I2I)*R_E*4));
        CK(cudaMemcpy(d_al_old_d, mp.alpha->w, size_t(NE_2I2I)*R_E*4, cudaMemcpyDeviceToDevice));
    }

    // V[bj] exact 120 x 32x32 Cholesky
    {
        float *d_Gv, *d_Yv; int* d_cnt;
        CK(cudaMalloc(&d_Gv, size_t(N_2I)*R_E*R_E*4)); CK(cudaMemset(d_Gv, 0, size_t(N_2I)*R_E*R_E*4));
        CK(cudaMalloc(&d_Yv, size_t(N_2I)*R_E*D*4));   CK(cudaMemset(d_Yv, 0, size_t(N_2I)*R_E*D*4));
        CK(cudaMalloc(&d_cnt, N_2I*4));                CK(cudaMemset(d_cnt, 0, N_2I*4));
        for (int b = 0; b < n_batches; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            if (preserve_old_y) {
                float* sv = mp.V->wq; float* sa = mp.alpha->w;
                mp.V->wq = d_Vold_wq; mp.alpha->w = d_al_old_d;
                fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in, T, aq);
                mp.V->wq = sv; mp.alpha->w = sa;
                k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(W.ma.out, d_in, d_yold, size_t(T)*D);
                k_v2_add_scaled<<<(size_t(T)*D+255)/256, 256>>>(d_yold, d_tgt, d_comb, 1.0f, size_t(T)*D);
            } else {
                k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_comb, size_t(T)*D);
            }
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ma.xn, W.act_q, T, D, aq);
            gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, T, R_PK, D);
            gemm_strided_split_pk(M.cub, maybe_qact_pk(W.ma.z, W.ma.pre_moe, T, aq), mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, T);
            k_pk_2i2i_route_fwd<<<T, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, T, 0);
            k_v2_accum_v_stats<<<dim3(T, K_MOE), 256>>>(xnq, mp.U->wq, preserve_old_y ? d_al_old_d : mp.alpha->w, d_comb, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, d_val, d_Gv, d_Yv, d_cnt, preserve_old_y ? 1 : 0, T);
        }
        std::vector<float> hGv(size_t(N_2I)*R_E*R_E), hYv(size_t(N_2I)*R_E*D), hV(hV_old);
        std::vector<int> hcnt(N_2I);
        CK(cudaMemcpy(hGv.data(), d_Gv, hGv.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hYv.data(), d_Yv, hYv.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hcnt.data(), d_cnt, N_2I*4, cudaMemcpyDeviceToHost));
        std::vector<double> G64(R_E*R_E), Y64(R_E*D), X64(R_E*D);
        int solved = 0;
        for (int bj = 0; bj < N_2I; ++bj) {
            if (hcnt[bj] < 4) continue;
            double tr = 0; for (int r = 0; r < R_E; ++r) { for (int c = 0; c < R_E; ++c) G64[r*R_E+c] = hGv[(size_t(bj)*R_E+r)*R_E+c]; tr += G64[r*R_E+r]; }
            double lam = 1e-2 * (tr / R_E) + 1e-6;
            for (int i = 0; i < R_E*D; ++i) Y64[i] = hYv[size_t(bj)*R_E*D+i];
            if (solve_ridge_chol_host(G64.data(), Y64.data(), X64.data(), R_E, D, lam)) {
                for (int i = 0; i < R_E*D; ++i) hV[size_t(bj)*R_E*D+i] = float(X64[i]);
                solved++;
            }
        }
        CK(cudaMemcpy(mp.V->w, hV.data(), hV.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<N_2I*R_E, 256>>>(mp.V->w, mp.V->wq, N_2I*R_E, D);
        cudaFree(d_Gv); cudaFree(d_Yv); cudaFree(d_cnt);
        printf("    [MOE %s] V solved %d/120 exact 32x32 Cholesky\n", lbl, solved);
    }

    // EXACT 512-D LOGIT-SPACE alpha[bi, bj] (14,400 x 32x32 GPU batched Cholesky!)
    int act_e = 0;
    {
        float *d_Vz, *d_GramVz, *d_Aal, *d_bal, *d_xal; int* d_ce;
        CK(cudaMalloc(&d_Vz, size_t(N_2I)*R_E*RO_DIM*4));
        CK(cudaMalloc(&d_GramVz, size_t(N_2I)*R_E*R_E*4));
        CK(cudaMalloc(&d_Aal, size_t(NE_2I2I)*R_E*R_E*4)); CK(cudaMemset(d_Aal, 0, size_t(NE_2I2I)*R_E*R_E*4));
        CK(cudaMalloc(&d_bal, size_t(NE_2I2I)*R_E*4));     CK(cudaMemset(d_bal, 0, size_t(NE_2I2I)*R_E*4));
        CK(cudaMalloc(&d_xal, size_t(NE_2I2I)*R_E*4));
        CK(cudaMalloc(&d_ce, NE_2I2I*4));                  CK(cudaMemset(d_ce, 0, NE_2I2I*4));
        op.proj_subspace(M.cub, mp.V->wq, d_Lsub, d_Vz, N_2I * R_E);
        k_v2_compute_gram_vz<<<dim3(N_2I, R_E), 256>>>(d_Vz, d_GramVz);
        for (int b = 0; b < n_batches; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            if (preserve_old_y) {
                float* sv = mp.V->wq; float* sa = mp.alpha->w;
                mp.V->wq = d_Vold_wq; mp.alpha->w = d_al_old_d;
                fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in, T, aq);
                mp.V->wq = sv; mp.alpha->w = sa;
                k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(W.ma.out, d_in, d_yold, size_t(T)*D);
                k_v2_add_scaled<<<(size_t(T)*D+255)/256, 256>>>(d_yold, d_tgt, d_comb, 1.0f, size_t(T)*D);
            } else {
                k_v2_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_comb, size_t(T)*D);
            }
            op.proj_subspace(M.cub, d_comb, d_Lsub, d_dy_z, T);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ma.xn, W.act_q, T, D, aq);
            gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, T, R_PK, D);
            gemm_strided_split_pk(M.cub, maybe_qact_pk(W.ma.z, W.ma.pre_moe, T, aq), mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, T);
            k_pk_2i2i_route_fwd<<<T, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, T, 0);
            k_v2_accum_alpha_logit512<<<dim3(T, K_MOE), 256>>>(xnq, mp.U->wq, d_Vz, d_GramVz, d_dy_z, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, d_val, d_Aal, d_bal, d_ce, T);
        }
        k_v2_batched_chol32<<<NE_2I2I, 32>>>(d_Aal, d_bal, d_xal, NE_2I2I, 0.05f, 1e-4f);
        std::vector<int> hce(NE_2I2I); std::vector<float> hx(size_t(NE_2I2I)*R_E);
        CK(cudaMemcpy(hce.data(), d_ce, NE_2I2I*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hx.data(), d_xal, hx.size()*4, cudaMemcpyDeviceToHost));
        for (int e = 0; e < NE_2I2I; ++e) {
            if (hce[e] >= 2) {
                act_e++;
                for (int r = 0; r < R_E; ++r) {
                    float v = std::max(-4.0f, std::min(4.0f, hx[size_t(e)*R_E+r]));
                    hx[size_t(e)*R_E+r] = std::isfinite(v) ? v : (preserve_old_y ? h_al_old[size_t(e)*R_E+r] : 0.0f);
                }
            } else {
                for (int r = 0; r < R_E; ++r) hx[size_t(e)*R_E+r] = preserve_old_y ? h_al_old[size_t(e)*R_E+r] : 0.0f;
            }
        }
        CK(cudaMemcpy(mp.alpha->w, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
        cudaFree(d_Vz); cudaFree(d_GramVz); cudaFree(d_Aal); cudaFree(d_bal); cudaFree(d_xal); cudaFree(d_ce);
    }

    // Calibrate gate_sc in logit space + monotonic guard line-search!
    std::vector<float> ones(D, 1.0f);
    CK(cudaMemcpy(mp.gate_sc->w, ones.data(), D*4, cudaMemcpyHostToDevice));
    fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in_g, T_gd, aq);
    k_v2_sub<<<(size_t(T_gd)*D+255)/256, 256>>>(W.ma.out, d_in_g, W.tmp_d, size_t(T_gd)*D);
    op.proj_subspace(M.cub, W.tmp_d, d_Lsub, W.tmp_z, T_gd);
    double best_m = m_before, best_g = 0.0;
    if (!preserve_old_y) {
        k_v2_sub<<<(size_t(T_gd)*D+255)/256, 256>>>(d_tgt_g, d_in_g, W.tmp_d2, size_t(T_gd)*D);
        op.proj_subspace(M.cub, W.tmp_d2, d_Lsub, W.tmp_z2, T_gd);
        CK(cudaMemset(W.d_num, 0, 8)); CK(cudaMemset(W.d_den, 0, 8));
        k_v2_dot2_cols<<<128, 256>>>(W.tmp_z, W.tmp_z2, d_val_g, W.d_num, W.d_den, T_gd, RO_DIM);
        double num = 0, den = 0;
        CK(cudaMemcpy(&num, W.d_num, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&den, W.d_den, 8, cudaMemcpyDeviceToHost));
        float g_opt = (den > 1e-12) ? float(std::max(0.0, std::min(1.5, num / den))) : 0.0f;
        float gs[3] = {0.5f * g_opt, g_opt, std::min(1.5f, 1.25f * g_opt)};
        for (float gv : gs) {
            std::vector<float> gn(D, gv); CK(cudaMemcpy(mp.gate_sc->w, gn.data(), D*4, cudaMemcpyHostToDevice));
            fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in_g, T_gd, aq);
            double mm = eval_gd(W.ma.out);
            if (mm < best_m) { best_m = mm; best_g = gv; }
        }
        std::vector<float> gn(D, float(best_g)); CK(cudaMemcpy(mp.gate_sc->w, gn.data(), D*4, cudaMemcpyHostToDevice));
    } else {
        // Line-search blending new (V, alpha) with old (V, alpha) on guard_ce!
        std::vector<float> hV_new(hV_old.size()), h_al_new(h_al_old.size()), hVt(hV_old.size()), hAt(h_al_old.size());
        CK(cudaMemcpy(hV_new.data(), mp.V->w, hV_new.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_al_new.data(), mp.alpha->w, h_al_new.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mp.gate_sc->w, h_g_old.data(), D*4, cudaMemcpyHostToDevice));
        float best_a = 0.0f;
        float alphas[] = {0.25f, 0.5f, 0.75f, 1.0f};
        for (float a : alphas) {
            for (size_t i = 0; i < hVt.size(); ++i) hVt[i] = (1-a)*hV_old[i] + a*hV_new[i];
            for (size_t i = 0; i < hAt.size(); ++i) hAt[i] = (1-a)*h_al_old[i] + a*h_al_new[i];
            CK(cudaMemcpy(mp.V->w, hVt.data(), hVt.size()*4, cudaMemcpyHostToDevice));
            k_quant_1p_rows_deq<<<N_2I*R_E, 256>>>(mp.V->w, mp.V->wq, N_2I*R_E, D);
            CK(cudaMemcpy(mp.alpha->w, hAt.data(), hAt.size()*4, cudaMemcpyHostToDevice));
            fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in_g, T_gd, aq);
            double mm = eval_gd(W.ma.out);
            if (mm < best_m) { best_m = mm; best_a = a; }
        }
        for (size_t i = 0; i < hVt.size(); ++i) hVt[i] = (1-best_a)*hV_old[i] + best_a*hV_new[i];
        for (size_t i = 0; i < hAt.size(); ++i) hAt[i] = (1-best_a)*h_al_old[i] + best_a*h_al_new[i];
        CK(cudaMemcpy(mp.V->w, hVt.data(), hVt.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<N_2I*R_E, 256>>>(mp.V->w, mp.V->wq, N_2I*R_E, D);
        CK(cudaMemcpy(mp.alpha->w, hAt.data(), hAt.size()*4, cudaMemcpyHostToDevice));
        best_g = best_a;
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("    [MOE %s] active_exp=%d/14400 %s=%.4f guard %.5f -> %.5f (d=%+.5f, %.1fs)\n",
           lbl, act_e, preserve_old_y ? "blend_a" : "gate_sc", best_g, m_before, best_m, best_m - m_before, el);
    if (d_Vold_wq) cudaFree(d_Vold_wq);
    if (d_al_old_d) cudaFree(d_al_old_d);
    cudaFree(d_in); cudaFree(d_tgt); cudaFree(d_res_t); cudaFree(d_yold); cudaFree(d_comb); cudaFree(d_dy_z);
    cudaFree(d_val); cudaFree(d_in_g); cudaFree(d_tgt_g); cudaFree(d_val_g);
}

// -----------------------------------------------------------------------------
// Mode 1: --mode project-logit-s3
// -----------------------------------------------------------------------------
static int run_project_logit_s3(
    const std::string& bank_path, const std::string& ro_path, const std::string& traj_dir,
    int aq_raw, const std::string& out_ckpt
) {
    int aq = norm_aq(aq_raw);
    printf("=== T4-v2 PROJECT-LOGIT-S3: LOGIT-WEIGHTED S^3 + 2-ROUND FULL-32K KL GN POLISH ===\n");
    printf("act_qat=INT%d out_ckpt=%s (0 backprop, 0 AdamW)\n", aq, out_ckpt.c_str());
    print_exact_budget();

    TrajSet tr_train, tr_guard, tr_val;
    printf("[load] exhaustive stride-1 finiteness check on traj_{train,guard,val}.bin...\n"); fflush(stdout);
    tr_train.load(traj_dir + "/traj_train.bin");
    tr_guard.load(traj_dir + "/traj_guard.bin");
    tr_val.load(traj_dir + "/traj_val.bin");
    printf("[load] OK train=%u (%uT) guard=%u (%uT) val=%u (%uT)\n",
           tr_train.hdr.n_seqs, tr_train.hdr.total_T, tr_guard.hdr.n_seqs, tr_guard.hdr.total_T,
           tr_val.hdr.n_seqs, tr_val.hdr.total_T);

    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init(); cache_all_1p(M);
    cusolverDnHandle_t cusol; V2_CS(cusolverDnCreate(&cusol));
    ReadoutMetricOp op; op.build(fa, M.cub, cusol);

    constexpr int B = 16, S = MAX_SEQ, T = B * S, Tu = T / CHUNK_S;
    int n_batches = int(tr_train.hdr.n_seqs / B);
    int T_gd = int(tr_guard.hdr.total_T), T_gd_up = T_gd / CHUNK_S;
    V2WS W; W.alloc(std::max(T, T_gd));

    // Mandatory startup oracle check: nullspace-free H40_proj through locked TG0-A3!
    {
        int Nv = int(tr_val.hdr.total_T);
        __half* d16; float *d_h40, *d_hp;
        CK(cudaMalloc(&d16, size_t(Nv)*D*2)); CK(cudaMalloc(&d_h40, size_t(Nv)*D*4)); CK(cudaMalloc(&d_hp, size_t(Nv)*D*4));
        CK(cudaMemcpy(d16, tr_val.bound_ptr(5, 0), size_t(Nv)*D*2, cudaMemcpyHostToDevice));
        k_v2_f16_to_f32<<<(size_t(Nv)*D+255)/256, 256>>>(d16, d_h40, size_t(Nv)*D);
        for (int off = 0; off < Nv; off += 512) {
            int nr = std::min(512, Nv - off);
            op.project_h40_nullfree(M.cub, fa, d_h40+size_t(off)*D, d_hp+size_t(off)*D, W.tmp_d, W.tmp_z, nr);
        }
        auto m4 = eval_h_tga3(M.cub, fa, W, d_hp, tr_val.tgts.data(), tr_val.valid.data(), Nv, 4);
        auto m5 = eval_h_tga3(M.cub, fa, W, d_hp, tr_val.tgts.data(), tr_val.valid.data(), Nv, 5);
        printf("[STARTUP-ORACLE] val H40_proj (nullspace-free) -> locked TG0-A3:\n");
        printf("  INT4: dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% rec=%.2f%%\n", m4.dense_2p, m4.pq_hyb, m4.top1, m4.top5, m4.top1_rec);
        printf("  INT5: dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% rec=%.2f%%\n", m5.dense_2p, m5.pq_hyb, m5.top1, m5.top5, m5.top1_rec);
        cudaFree(d16); cudaFree(d_h40); cudaFree(d_hp);
        if (m4.dense_2p > 3.30 || m4.pq_hyb > 3.52 || m4.top1 < 38.0) {
            fprintf(stderr, "FATAL: H40_proj startup oracle failed!\n"); return 2;
        }
    }

    op.fit_boundary_probes(M.cub, cusol, fa, tr_train, n_batches, T);

    SeqMeta sm_tr, sm_gd; sm_tr.alloc_max(T, B); sm_gd.alloc_max(T_gd, int(tr_guard.hdr.n_seqs));
    {
        std::vector<int> o(B), l(B); for (int i = 0; i < B; ++i) { o[i]=i*S; l[i]=S; } sm_tr.upload(o, l, T);
        std::vector<int> og(tr_guard.hdr.n_seqs), lg(tr_guard.hdr.n_seqs);
        for (uint32_t i = 0; i < tr_guard.hdr.n_seqs; ++i) { og[i]=tr_guard.seq_off[i]; lg[i]=tr_guard.seq_len[i]; }
        sm_gd.upload(og, lg, T_gd);
    }
    int *d_tk_tr,*d_va_tr,*d_tg_tr,*d_tk_gd,*d_va_gd,*d_tg_gd;
    CK(cudaMalloc(&d_tk_tr, T*4)); CK(cudaMalloc(&d_va_tr, T*4)); CK(cudaMalloc(&d_tg_tr, T*4));
    CK(cudaMalloc(&d_tk_gd, T_gd*4)); CK(cudaMalloc(&d_va_gd, T_gd*4)); CK(cudaMalloc(&d_tg_gd, T_gd*4));
    CK(cudaMemcpy(d_tk_gd, tr_guard.toks.data(), T_gd*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_va_gd, tr_guard.valid.data(), T_gd*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tg_gd, tr_guard.tgts.data(), T_gd*4, cudaMemcpyHostToDevice));

    auto load_tr_b = [&](int bi, int b, float* dst, bool nullfree=false) {
        __half* d16; CK(cudaMalloc(&d16, size_t(T)*D*2));
        CK(cudaMemcpy(d16, tr_train.bound_ptr(bi, size_t(b)*T), size_t(T)*D*2, cudaMemcpyHostToDevice));
        k_v2_f16_to_f32<<<(size_t(T)*D+255)/256, 256>>>(d16, nullfree ? W.dh_f : dst, size_t(T)*D);
        if (nullfree) op.project_h40_nullfree(M.cub, fa, W.dh_f, dst, W.tmp_d, W.tmp_z, T);
        cudaFree(d16);
    };
    auto load_gd_b = [&](int bi, float* dst, bool nullfree=false) {
        __half* d16; CK(cudaMalloc(&d16, size_t(T_gd)*D*2));
        CK(cudaMemcpy(d16, tr_guard.bound_ptr(bi, 0), size_t(T_gd)*D*2, cudaMemcpyHostToDevice));
        k_v2_f16_to_f32<<<(size_t(T_gd)*D+255)/256, 256>>>(d16, nullfree ? W.dh_f : dst, size_t(T_gd)*D);
        if (nullfree) op.project_h40_nullfree(M.cub, fa, W.dh_f, dst, W.tmp_d, W.tmp_z, T_gd);
        cudaFree(d16);
    };
    auto load_c = [&](const std::vector<__half>& buf, int b, int rows, float* dst) {
        __half* d16; CK(cudaMalloc(&d16, size_t(rows)*D*2));
        CK(cudaMemcpy(d16, buf.data()+size_t(b)*rows*D, size_t(rows)*D*2, cudaMemcpyHostToDevice));
        k_v2_f16_to_f32<<<(size_t(rows)*D+255)/256, 256>>>(d16, dst, size_t(rows)*D);
        cudaFree(d16);
    };
    auto save_c = [&](std::vector<__half>& buf, int b, int rows, const float* src) {
        __half* d16; CK(cudaMalloc(&d16, size_t(rows)*D*2));
        k_v2_f32_to_f16<<<(size_t(rows)*D+255)/256, 256>>>(src, d16, size_t(rows)*D);
        CK(cudaMemcpy(buf.data()+size_t(b)*rows*D, d16, size_t(rows)*D*2, cudaMemcpyDeviceToHost));
        cudaFree(d16);
    };
    auto eval_gd_ro_ce = [&](const float* d_hr) -> double {
        fwd_readout_qact(M.cub, M, fa, W, d_hr, T_gd, aq);
        CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_nv, 0, 4));
        load_gd_b(5, W.dh_f, false);
        fwd_readout_raw(M.cub, fa, W, W.dh_f, W.t_logits, T_gd, aq);
        k_v2_kl_ce_full32k_exact<<<T_gd, 256>>>(W.logits, W.t_logits, d_tg_gd, d_va_gd, 0.8f, nullptr, W.d_ce, W.d_nv, T_gd);
        double ce = 0; int nv = 0;
        CK(cudaMemcpy(&ce, W.d_ce, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&nv, W.d_nv, 4, cudaMemcpyDeviceToHost));
        return ce / std::max(1, nv);
    };

    auto t_all = std::chrono::steady_clock::now();

    // STAGE 1: bot -> H8 (logit probe A_{1->Z})
    auto fn_bot_tr = [&](int b, float* di, float* dt, int* dv) {
        CK(cudaMemcpy(d_tk_tr, tr_train.toks.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, tr_train.valid.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, d_tk_tr, di, T, D);
        load_tr_b(1, b, dt, false);
    };
    auto fn_bot_gd = [&](int, float* di, float* dt, int* dv) {
        CK(cudaMemcpy(dv, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
        k_embed_gather_f32<<<(size_t(T_gd)*D+255)/256, 256>>>(fa.d_emb_2p, d_tk_gd, di, T_gd, D);
        load_gd_b(1, dt, false);
    };
    solve_block_logit_s3(M, M.blk[0], op, op.d_Lsub[1], W, sm_tr, sm_gd, n_batches, T, T_gd, fn_bot_tr, fn_bot_gd, aq, cusol, "bot->H8");

    std::vector<__half> bot_tr(size_t(n_batches)*T*D), bot_gd(size_t(T_gd)*D);
    for (int b = 0; b < n_batches; ++b) {
        CK(cudaMemcpy(d_tk_tr, tr_train.toks.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, d_tk_tr, W.emb, T, D);
        fwd_block_qact(M.cub, M.blk[0], W.ba, W.act_q, W.emb, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, aq);
        save_c(bot_tr, b, T, W.ba.out);
    }
    k_embed_gather_f32<<<(size_t(T_gd)*D+255)/256, 256>>>(fa.d_emb_2p, d_tk_gd, W.emb, T_gd, D);
    fwd_block_qact(M.cub, M.blk[0], W.ba, W.act_q, W.emb, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, aq);
    save_c(bot_gd, 0, T_gd, W.ba.out);

    // STAGE 2: Upper-R4 (m=0..3) with post-1P Cl+(0,6) & 512-D logit-space 2Ix2I!
    std::vector<__half> up_tr(size_t(n_batches)*Tu*D), up_gd(size_t(T_gd_up)*D);
    for (int b = 0; b < n_batches; ++b) {
        load_c(bot_tr, b, T, W.tmp_d);
        k_chunk_pool_fwd<<<(size_t(Tu)*D+255)/256, 256>>>(W.tmp_d, W.h_up_pool, Tu, D);
        save_c(up_tr, b, Tu, W.h_up_pool);
    }
    load_c(bot_gd, 0, T_gd, W.tmp_d);
    k_chunk_pool_fwd<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.tmp_d, W.h_up_pool, T_gd_up, D);
    save_c(up_gd, 0, T_gd_up, W.h_up_pool);

    int up_tb[N_UP_M] = {2, 3, 4, 5};
    for (int m = 0; m < N_UP_M; ++m) {
        int tb = up_tb[m]; bool nf = (tb == 5);
        char lbl[32]; snprintf(lbl, sizeof(lbl), "up_m%d->H%d", m, B_LAYERS[tb]);
        auto fn_ui_tr = [&](int b, float* di, float* dt, int* dv) {
            load_c(up_tr, b, Tu, di);
            CK(cudaMemcpy(d_va_tr, tr_train.valid.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
            load_tr_b(tb, b, W.tmp_d, nf);
            k_v2_chunk_pool_masked<<<Tu, 256>>>(W.tmp_d, d_va_tr, dt, dv, Tu);
        };
        auto fn_ui_gd = [&](int, float* di, float* dt, int* dv) {
            load_c(up_gd, 0, T_gd_up, di);
            load_gd_b(tb, W.tmp_d, nf);
            k_v2_chunk_pool_masked<<<T_gd_up, 256>>>(W.tmp_d, d_va_gd, dt, dv, T_gd_up);
        };
        fit_cl06_router(M, M.clr[m], W, n_batches, Tu, T_gd_up, fn_ui_tr, fn_ui_gd, aq, lbl);
        auto fn_blk_tr = [&](int b, float* di, float* dt, int* dv) {
            fn_ui_tr(b, W.tmp_d2, W.dh_f, dv);
            gemm_f32(M.cub, maybe_qact(W.tmp_d2, W.act_q, Tu, D, aq), M.clr[m].W_cl->wq, W.ba.cl_logits, Tu, N_CL, D);
            k_cl06_route_fwd<<<Tu, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, Tu, 0);
            k_cl06_apply_dyn<<<(size_t(Tu)*D+255)/256, 256>>>(W.tmp_d2, W.ba.cl_f, di, Tu, D, 0);
            k_cl06_apply_dyn<<<(size_t(Tu)*D+255)/256, 256>>>(W.dh_f,   W.ba.cl_f, dt, Tu, D, 0);
        };
        auto fn_blk_gd = [&](int, float* di, float* dt, int* dv) {
            fn_ui_gd(0, W.tmp_d2, W.dh_f, dv);
            gemm_f32(M.cub, maybe_qact(W.tmp_d2, W.act_q, T_gd_up, D, aq), M.clr[m].W_cl->wq, W.ba.cl_logits, T_gd_up, N_CL, D);
            k_cl06_route_fwd<<<T_gd_up, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_gd_up, 0);
            k_cl06_apply_dyn<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.tmp_d2, W.ba.cl_f, di, T_gd_up, D, 0);
            k_cl06_apply_dyn<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.dh_f,   W.ba.cl_f, dt, T_gd_up, D, 0);
        };
        solve_block_logit_s3(M, M.blk[1+(m&1)], op, op.d_Lsub[tb], W, sm_tr, sm_gd, n_batches, Tu, T_gd_up,
                             fn_blk_tr, fn_blk_gd, aq, cusol, lbl, nullptr, (m >= 2));
        auto fn_mt = [&](int b, float* di, float* dt, int* dv) {
            fn_ui_tr(b, W.tmp_d2, dt, dv); fwd_upper_step(M, W, sm_tr, m, W.tmp_d2, aq, di);
        };
        auto fn_mg = [&](int, float* di, float* dt, int* dv) {
            fn_ui_gd(0, W.tmp_d2, dt, dv); fwd_upper_step(M, W, sm_gd, m, W.tmp_d2, aq, di);
        };
        tile_moe_logit_2i2i(M, M.moe[m], op, op.d_Lsub[tb], W, n_batches, Tu, T_gd_up, fn_mt, fn_mg, aq, cusol, lbl);
        for (int b = 0; b < n_batches; ++b) {
            load_c(up_tr, b, Tu, W.tmp_d2);
            fwd_upper_step(M, W, sm_tr, m, W.tmp_d2, aq, W.ma.pre_moe);
            fwd_moe_qact(M.cub, M.moe[m], W.ma, W.act_q, W.ma.pre_moe, Tu, aq);
            save_c(up_tr, b, Tu, W.ma.out);
        }
        load_c(up_gd, 0, T_gd_up, W.tmp_d2);
        fwd_upper_step(M, W, sm_gd, m, W.tmp_d2, aq, W.ma.pre_moe);
        fwd_moe_qact(M.cub, M.moe[m], W.ma, W.act_q, W.ma.pre_moe, T_gd_up, aq);
        save_c(up_gd, 0, T_gd_up, W.ma.out);
    }

    // STAGE 3: w_up_inj -> H24
    {
        double *dn, *dd; CK(cudaMalloc(&dn, D*8)); CK(cudaMemset(dn, 0, D*8)); CK(cudaMalloc(&dd, D*8)); CK(cudaMemset(dd, 0, D*8));
        for (int b = 0; b < n_batches; ++b) {
            load_c(bot_tr, b, T, W.tmp_d); load_c(up_tr, b, Tu, W.h_up_cur[N_UP_M]); load_tr_b(3, b, W.tmp_d2);
            CK(cudaMemcpy(d_va_tr, tr_train.valid.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
            k_v2_inj_stats<<<(D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], W.tmp_d2, sm_tr.d_pos, d_va_tr, dn, dd, T);
        }
        std::vector<double> hn(D), hd(D); std::vector<float> hw(D, 0.0f);
        CK(cudaMemcpy(hn.data(), dn, D*8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hd.data(), dd, D*8, cudaMemcpyDeviceToHost));
        double mw = 0; for (int d = 0; d < D; ++d) { double w = (hd[d]>1e-8)?(hn[d]/(hd[d]*1.001)):0.0; w=std::max(-1.0,std::min(1.0,w)); hw[d]=float(w); mw+=std::fabs(w); }
        CK(cudaMemcpy(M.w_up_inj->w, hw.data(), D*4, cudaMemcpyHostToDevice));
        cudaFree(dn); cudaFree(dd);
        load_c(bot_gd, 0, T_gd, W.tmp_d); load_c(up_gd, 0, T_gd_up, W.h_up_cur[N_UP_M]); load_gd_b(3, W.tmp_d2);
        auto m0 = measure_mc(W, W.tmp_d, W.tmp_d2, d_va_gd, T_gd, D);
        k_causal_inject_fwd<<<(size_t(T_gd)*D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm_gd.d_pos, W.h_inj, T_gd, D);
        auto m1 = measure_mc(W, W.h_inj, W.tmp_d2, d_va_gd, T_gd, D);
        if (m1.mse >= m0.mse) { std::fill(hw.begin(), hw.end(), 0.0f); CK(cudaMemcpy(M.w_up_inj->w, hw.data(), D*4, cudaMemcpyHostToDevice)); printf("\n  [INJ] rejected\n"); }
        else printf("\n  [INJ] mean|w|=%.4f mse %.5f -> %.5f\n", mw/D, m0.mse, m1.mse);
    }

    // STAGE 4: top0 -> H32 (probe A_{4->Z})
    auto fn_top0_tr = [&](int b, float* di, float* dt, int* dv) {
        CK(cudaMemcpy(dv, tr_train.valid.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        load_c(bot_tr, b, T, W.tmp_d); load_c(up_tr, b, Tu, W.h_up_cur[N_UP_M]);
        k_causal_inject_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm_tr.d_pos, di, T, D);
        load_tr_b(4, b, dt, false);
    };
    auto fn_top0_gd = [&](int, float* di, float* dt, int* dv) {
        CK(cudaMemcpy(dv, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
        load_c(bot_gd, 0, T_gd, W.tmp_d); load_c(up_gd, 0, T_gd_up, W.h_up_cur[N_UP_M]);
        k_causal_inject_fwd<<<(size_t(T_gd)*D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm_gd.d_pos, di, T_gd, D);
        load_gd_b(4, dt, false);
    };
    solve_block_logit_s3(M, M.blk[3], op, op.d_Lsub[4], W, sm_tr, sm_gd, n_batches, T, T_gd, fn_top0_tr, fn_top0_gd, aq, cusol, "top0->H32");
    std::vector<__half> top0_tr(size_t(n_batches)*T*D), top0_gd(size_t(T_gd)*D);
    for (int b = 0; b < n_batches; ++b) {
        fn_top0_tr(b, W.h_inj, W.tmp_d2, d_va_tr);
        fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, aq);
        save_c(top0_tr, b, T, W.ba.out);
    }
    fn_top0_gd(0, W.h_inj, W.tmp_d2, d_va_gd);
    fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, aq);
    save_c(top0_gd, 0, T_gd, W.ba.out);

    // STAGE 5: moe[4] -> NULLSPACE-FREE H40_proj in exact 512-D logit space!
    auto fn_m4_tr = [&](int b, float* di, float* dt, int* dv) {
        CK(cudaMemcpy(dv, tr_train.valid.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        load_c(top0_tr, b, T, di); load_tr_b(5, b, dt, /*nullfree=*/true);
    };
    auto fn_m4_gd = [&](int, float* di, float* dt, int* dv) {
        CK(cudaMemcpy(dv, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
        load_c(top0_gd, 0, T_gd, di); load_gd_b(5, dt, /*nullfree=*/true);
    };
    tile_moe_logit_2i2i(M, M.moe[N_UP_M], op, op.d_M_ro, W, n_batches, T, T_gd, fn_m4_tr, fn_m4_gd, aq, cusol, "moe4->H40p");
    std::vector<__half> m4_tr(size_t(n_batches)*T*D), m4_gd(size_t(T_gd)*D);
    for (int b = 0; b < n_batches; ++b) {
        load_c(top0_tr, b, T, W.tmp_d2);
        fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T, aq);
        save_c(m4_tr, b, T, W.ma.out);
    }
    load_c(top0_gd, 0, T_gd, W.tmp_d2);
    fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T_gd, aq);
    save_c(m4_gd, 0, T_gd, W.ma.out);

    // STAGE 6: top1 -> NULLSPACE-FREE H40_proj, guarded directly by guard_ce!
    auto fn_t1_tr = [&](int b, float* di, float* dt, int* dv) {
        CK(cudaMemcpy(dv, tr_train.valid.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        load_c(m4_tr, b, T, di); load_tr_b(5, b, dt, /*nullfree=*/true);
    };
    auto fn_t1_gd = [&](int, float* di, float* dt, int* dv) {
        CK(cudaMemcpy(dv, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
        load_c(m4_gd, 0, T_gd, di); load_gd_b(5, dt, /*nullfree=*/true);
    };
    solve_block_logit_s3(M, M.blk[4], op, op.d_M_ro, W, sm_tr, sm_gd, n_batches, T, T_gd, fn_t1_tr, fn_t1_gd, aq, cusol, "top1->H40p", eval_gd_ro_ce);

    // STAGE 7: Closed-form sc_out / b_out -> H40_proj (guarded on guard_ce)
    auto fit_affine_to_h40p = [&]() {
        double *dsx,*dsx2,*dsy,*dsxy; int* dcnt;
        CK(cudaMalloc(&dsx, D*8)); CK(cudaMemset(dsx, 0, D*8)); CK(cudaMalloc(&dsx2, D*8)); CK(cudaMemset(dsx2, 0, D*8));
        CK(cudaMalloc(&dsy, D*8)); CK(cudaMemset(dsy, 0, D*8)); CK(cudaMalloc(&dsxy, D*8)); CK(cudaMemset(dsxy, 0, D*8));
        CK(cudaMalloc(&dcnt, 4)); CK(cudaMemset(dcnt, 0, 4));
        for (int b = 0; b < n_batches; ++b) {
            fn_t1_tr(b, W.tmp_d2, W.dh_f, d_va_tr);
            fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.tmp_d2, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, aq);
            k_rmsnorm_fwd<<<T, 256>>>(W.ba.out, M.ln_out->w, W.h_norm, W.ir_out, T, D, RMS_EPS);
            k_v2_affine_stats<<<(D+255)/256, 256>>>(W.h_norm, W.dh_f, d_va_tr, dsx, dsx2, dsy, dsxy, dcnt, T);
        }
        std::vector<double> sx(D),sx2(D),sy(D),sxy(D); int cnt=0;
        CK(cudaMemcpy(sx.data(), dsx, D*8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sx2.data(), dsx2, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sy.data(), dsy, D*8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sxy.data(), dsxy, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&cnt, dcnt, 4, cudaMemcpyDeviceToHost));
        std::vector<float> old_s(D),old_b(D),new_s(D),new_b(D),ts(D),tb(D);
        CK(cudaMemcpy(old_s.data(), M.sc_out->w, D*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(old_b.data(), M.b_out->w, D*4, cudaMemcpyDeviceToHost));
        for (int d = 0; d < D; ++d) {
            double n = double(std::max(1, cnt)), mx = sx[d]/n, my = sy[d]/n;
            double var = std::max(1e-8, sx2[d]/n - mx*mx), cov = sxy[d]/n - mx*my;
            double a = cov / (var + 1e-4);
            new_s[d] = float(std::max(-50.0, std::min(50.0, a)));
            new_b[d] = float(std::max(-50.0, std::min(50.0, my - a*mx)));
        }
        load_c(m4_gd, 0, T_gd, W.tmp_d2);
        fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.tmp_d2, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, aq);
        double c0 = eval_gd_ro_ce(W.ba.out), best = c0; float best_a = 0;
        float alphas[] = {0.25f, 0.5f, 0.75f, 1.0f};
        for (float a : alphas) {
            for (int d = 0; d < D; ++d) { ts[d]=(1-a)*old_s[d]+a*new_s[d]; tb[d]=(1-a)*old_b[d]+a*new_b[d]; }
            CK(cudaMemcpy(M.sc_out->w, ts.data(), D*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(M.b_out->w, tb.data(), D*4, cudaMemcpyHostToDevice));
            double c = eval_gd_ro_ce(W.ba.out); if (c < best) { best = c; best_a = a; }
        }
        for (int d = 0; d < D; ++d) { ts[d]=(1-best_a)*old_s[d]+best_a*new_s[d]; tb[d]=(1-best_a)*old_b[d]+best_a*new_b[d]; }
        CK(cudaMemcpy(M.sc_out->w, ts.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(M.b_out->w, tb.data(), D*4, cudaMemcpyHostToDevice));
        printf("\n  [AFFINE->H40p] alpha=%.2f guard_ce %.4f -> %.4f (d=%+.4f)\n", best_a, c0, best, best - c0);
        cudaFree(dsx); cudaFree(dsx2); cudaFree(dsy); cudaFree(dsxy); cudaFree(dcnt);
    };
    fit_affine_to_h40p();

    auto v_pre = eval_t4v2_val(M, fa, op, W, tr_val, aq);
    printf("\n[VAL-BEFORE-GN-POLISH] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% rec=%.2f%% H40p_mse=%.5f Z_cos=%.4f\n",
           v_pre.dense_2p, v_pre.pq_hyb, v_pre.top1, v_pre.top5, v_pre.top1_rec, v_pre.hproj_mse, v_pre.z_cos);

    // STAGE 8: 2-Round EXACT Full-32K Qwen4-KL Multi-Layer Gauss-Newton Polish!
    // (0 backprop, 0 AdamW — strictly monotonic guard_ce line-search on every update!)
    auto compute_full_kl_dh = [&](int b, float* out_dh_raw, float* out_dh_f, float eta) {
        CK(cudaMemcpy(d_tk_tr, tr_train.toks.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tg_tr, tr_train.tgts.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_va_tr, tr_train.valid.data()+size_t(b)*T, T*4, cudaMemcpyHostToDevice));
        // Student forward from cached m4 -> top1
        load_c(m4_tr, b, T, W.tmp_d2);
        fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.tmp_d2, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, aq);
        fwd_readout_qact(M.cub, M, fa, W, W.ba.out, T, aq);
        // Teacher full-32K logits live on GPU
        load_tr_b(5, b, W.dh_f, false);
        fwd_readout_raw(M.cub, fa, W, W.dh_f, W.t_logits, T, aq);
        k_v2_kl_ce_full32k_exact<<<T, 256>>>(W.logits, W.t_logits, d_tg_tr, d_va_tr, 0.8f, nullptr, nullptr, nullptr, T);
        gemm_rm_nn(M.cub, W.logits, fa.d_W_ro_2p, W.gz, T, V32, RO_DIM, 0.0f);
        gemm_rm_nn(M.cub, W.gz, op.d_Hz_inv, W.dz, T, RO_DIM, RO_DIM, 0.0f);
        gemm_rm_nn(M.cub, W.dz, op.d_P_pinv_t, out_dh_f, T, RO_DIM, D, 0.0f);
        k_v2_scale_dh_to_raw<<<T, 256>>>(out_dh_f, W.ba.out, M.ln_out->w, M.sc_out->w, d_va_tr, out_dh_raw, eta, T);
    };

    // GN Oracle Check on guard_traj
    float gn_eta = 0.025f;
    {
        load_c(m4_gd, 0, T_gd, W.tmp_d2);
        fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.tmp_d2, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, aq);
        fwd_readout_qact(M.cub, M, fa, W, W.ba.out, T_gd, aq);
        load_gd_b(5, W.dh_f, false);
        fwd_readout_raw(M.cub, fa, W, W.dh_f, W.t_logits, T_gd, aq);
        CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_nv, 0, 4));
        k_v2_kl_ce_full32k_exact<<<T_gd, 256>>>(W.logits, W.t_logits, d_tg_gd, d_va_gd, 0.8f, W.d_loss, nullptr, W.d_nv, T_gd);
        double ls0=0; int nv0=0; CK(cudaMemcpy(&ls0, W.d_loss, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&nv0, W.d_nv, 4, cudaMemcpyDeviceToHost));
        double base_klce = ls0 / std::max(1, nv0), best_kl = base_klce;
        gemm_rm_nn(M.cub, W.logits, fa.d_W_ro_2p, W.gz, T_gd, V32, RO_DIM, 0.0f);
        gemm_rm_nn(M.cub, W.gz, op.d_Hz_inv, W.dz, T_gd, RO_DIM, RO_DIM, 0.0f);
        gemm_rm_nn(M.cub, W.dz, op.d_P_pinv_t, W.dh_f, T_gd, RO_DIM, D, 0.0f);
        float etas[3] = {0.015f, 0.025f, 0.04f};
        for (float e : etas) {
            k_v2_add_scaled<<<(size_t(T_gd)*D+255)/256, 256>>>(W.h_final, W.dh_f, W.tmp_d, e, size_t(T_gd)*D);
            fwd_readout_raw(M.cub, fa, W, W.tmp_d, W.logits, T_gd, aq);
            CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_nv, 0, 4));
            k_v2_kl_ce_full32k_exact<<<T_gd, 256>>>(W.logits, W.t_logits, d_tg_gd, d_va_gd, 0.8f, W.d_loss, nullptr, W.d_nv, T_gd);
            double ls=0; int nv=0; CK(cudaMemcpy(&ls, W.d_loss, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&nv, W.d_nv, 4, cudaMemcpyDeviceToHost));
            double kl = ls / std::max(1, nv);
            printf("  [GN-ORACLE] eta=%.3f guard_klce=%.4f (base=%.4f d=%+.4f)\n", e, kl, base_klce, kl - base_klce);
            if (kl < best_kl) { best_kl = kl; gn_eta = e; }
        }
        printf("  [GN-ORACLE] %s best_eta=%.3f\n", (best_kl < base_klce - 0.5) ? "T4V2_GN_ORACLE_PASS" : "WARN_WEAK", gn_eta);
    }

    auto eval_gd_from_m4 = [&](const float* m4_out_gd) -> double {
        fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, m4_out_gd, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, aq);
        return eval_gd_ro_ce(W.ba.out);
    };

    for (int rnd = 1; rnd <= 2; ++rnd) {
        printf("\n=== [GN-POLISH ROUND %d/2] (full-32K Qwen4 KL, eta=%.3f, 0 backprop) ===\n", rnd, gn_eta);
        // 1. moe[4] preserving y_old + dh_raw*
        auto fn_gn_m4_tr = [&](int b, float* di, float* dt, int* dv) {
            compute_full_kl_dh(b, dt, W.dh_f, gn_eta);
            CK(cudaMemcpy(dv, d_va_tr, T*4, cudaMemcpyDeviceToDevice));
            load_c(top0_tr, b, T, di);
        };
        auto fn_gn_m4_gd = [&](int, float* di, float* dt, int* dv) {
            CK(cudaMemcpy(dv, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
            load_c(top0_gd, 0, T_gd, di);
            CK(cudaMemset(dt, 0, size_t(T_gd)*D*4));
        };
        tile_moe_logit_2i2i(M, M.moe[N_UP_M], op, op.d_M_ro, W, n_batches, T, T_gd, fn_gn_m4_tr, fn_gn_m4_gd,
                            aq, cusol, rnd==1?"r1_m4":"r2_m4", /*reinit_pk_u=*/false, /*preserve_old_y=*/true, eval_gd_from_m4);
        // Refresh m4 cache
        for (int b = 0; b < n_batches; ++b) {
            load_c(top0_tr, b, T, W.tmp_d2); fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T, aq); save_c(m4_tr, b, T, W.ma.out);
        }
        load_c(top0_gd, 0, T_gd, W.tmp_d2); fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T_gd, aq); save_c(m4_gd, 0, T_gd, W.ma.out);

        // 2. top1 W_o & W_d preserving old output + dh_raw*
        auto eval_gd_t1 = [&](const float* t1_out) -> double { return eval_gd_ro_ce(t1_out); };
        auto polish_blk_wo_wd = [&](BlockParams& bp, const std::vector<__half>& in_tr, const std::vector<__half>& in_gd,
                                    const GuardEvalFn& gef, const char* tag) {
            float *d_G,*d_Y,*d_in,*d_dh,*d_dhf,*d_yt,*d_ing; int* d_v;
            CK(cudaMalloc(&d_G, size_t(R_ATTN)*R_ATTN*4)); CK(cudaMalloc(&d_Y, size_t(R_ATTN)*D*4));
            CK(cudaMalloc(&d_in, size_t(T)*D*4)); CK(cudaMalloc(&d_dh, size_t(T)*D*4));
            CK(cudaMalloc(&d_dhf, size_t(T)*D*4)); CK(cudaMalloc(&d_yt, size_t(T)*D*4));
            CK(cudaMalloc(&d_ing, size_t(T_gd)*D*4)); CK(cudaMalloc(&d_v, T*4));
            load_c(in_gd, 0, T_gd, d_ing);
            auto try_solve = [&](ParamT* Wp, int Kd, const char* sub) {
                std::vector<float> hG(size_t(Kd)*Kd), hY(size_t(Kd)*D), hO(size_t(D)*Kd), hS(size_t(D)*Kd), hT(size_t(D)*Kd);
                CK(cudaMemcpy(hG.data(), d_G, hG.size()*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hY.data(), d_Y, hY.size()*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hO.data(), Wp->w, hO.size()*4, cudaMemcpyDeviceToHost));
                std::vector<double> G64(hG.size()), Y64(hY.size()), X64(hY.size());
                double tr=0; for (int i=0;i<Kd;++i){ for (int j=0;j<Kd;++j) G64[size_t(i)*Kd+j]=hG[size_t(i)*Kd+j]; tr+=G64[size_t(i)*Kd+i]; }
                for (size_t i=0;i<Y64.size();++i) Y64[i]=hY[i];
                if (!solve_ridge_chol_host(G64.data(), Y64.data(), X64.data(), Kd, D, 0.02*(tr/Kd)+1e-5)) return;
                for (int k=0;k<Kd;++k) for (int d=0;d<D;++d) hS[size_t(d)*Kd+k]=float(X64[size_t(k)*D+d]);
                fwd_block_qact(M.cub, bp, W.ba, W.act_q, d_ing, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, aq);
                double c0 = gef(W.ba.out), best = c0; float ba = 0.0f;
                float als[] = {0.25f, 0.5f, 0.75f, 1.0f};
                for (float a : als) {
                    for (size_t i=0;i<hT.size();++i) hT[i]=(1-a)*hO[i]+a*hS[i];
                    CK(cudaMemcpy(Wp->w, hT.data(), hT.size()*4, cudaMemcpyHostToDevice));
                    k_quant_1p_rows_deq<<<Wp->rows, 256>>>(Wp->w, Wp->wq, Wp->rows, Wp->cols);
                    fwd_block_qact(M.cub, bp, W.ba, W.act_q, d_ing, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, aq);
                    double c = gef(W.ba.out); if (c < best) { best = c; ba = a; }
                }
                for (size_t i=0;i<hT.size();++i) hT[i]=(1-ba)*hO[i]+ba*hS[i];
                CK(cudaMemcpy(Wp->w, hT.data(), hT.size()*4, cudaMemcpyHostToDevice));
                k_quant_1p_rows_deq<<<Wp->rows, 256>>>(Wp->w, Wp->wq, Wp->rows, Wp->cols);
                printf("  [GN %s.%s] alpha=%.2f guard_ce %.4f -> %.4f (d=%+.4f)\n", tag, sub, ba, c0, best, best-c0);
            };
            // W_o
            CK(cudaMemset(d_G, 0, size_t(R_ATTN)*R_ATTN*4)); CK(cudaMemset(d_Y, 0, size_t(R_ATTN)*D*4));
            for (int b = 0; b < n_batches; ++b) {
                compute_full_kl_dh(b, d_dh, d_dhf, gn_eta);
                load_c(in_tr, b, T, d_in);
                fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, aq, 8);
                const float* coq = maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, aq);
                gemm_f32(M.cub, coq, bp.wo->wq, W.ba.ao, T, D, R_ATTN);
                k_v2_add_scaled<<<(size_t(T)*D+255)/256, 256>>>(W.ba.ao, d_dh, d_yt, 1.0f, size_t(T)*D);
                CK(cudaMemcpy(W.tmp_d, coq, size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice));
                k_v2_mask_rows<<<(size_t(T)*R_ATTN+255)/256, 256>>>(W.tmp_d, d_va_tr, T, R_ATTN);
                k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_va_tr, T, D);
                gemm_rm_tn(M.cub, W.tmp_d, W.tmp_d, d_G, T, R_ATTN, R_ATTN, 1.0f);
                gemm_rm_tn(M.cub, W.tmp_d, d_yt,    d_Y, T, R_ATTN, D,      1.0f);
            }
            try_solve(bp.wo, R_ATTN, "wo");
            // W_d
            CK(cudaMemset(d_G, 0, size_t(S_INTER)*S_INTER*4)); CK(cudaMemset(d_Y, 0, size_t(S_INTER)*D*4));
            for (int b = 0; b < n_batches; ++b) {
                compute_full_kl_dh(b, d_dh, d_dhf, gn_eta);
                load_c(in_tr, b, T, d_in);
                fwd_block_qact(M.cub, bp, W.ba, W.act_q, d_in, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, aq);
                k_v2_add_scaled<<<(size_t(T)*D+255)/256, 256>>>(W.ba.fd, d_dh, d_yt, 1.0f, size_t(T)*D);
                CK(cudaMemcpy(W.tmp_d, maybe_qact(W.ba.fh, W.act_q, T, S_INTER, aq), size_t(T)*S_INTER*4, cudaMemcpyDeviceToDevice));
                k_v2_mask_rows<<<(size_t(T)*S_INTER+255)/256, 256>>>(W.tmp_d, d_va_tr, T, S_INTER);
                k_v2_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_va_tr, T, D);
                gemm_rm_tn(M.cub, W.tmp_d, W.tmp_d, d_G, T, S_INTER, S_INTER, 1.0f);
                gemm_rm_tn(M.cub, W.tmp_d, d_yt,    d_Y, T, S_INTER, D,       1.0f);
            }
            try_solve(bp.wd, S_INTER, "wd");
            cudaFree(d_G); cudaFree(d_Y); cudaFree(d_in); cudaFree(d_dh); cudaFree(d_dhf); cudaFree(d_yt); cudaFree(d_ing); cudaFree(d_v);
        };
        polish_blk_wo_wd(M.blk[4], m4_tr, m4_gd, eval_gd_t1, rnd==1?"r1_top1":"r2_top1");

        // 3. top0 W_o/W_d guarded end-to-end through moe[4] -> top1 -> readout!
        auto eval_gd_from_t0 = [&](const float* t0_out_gd) -> double {
            fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, t0_out_gd, T_gd, aq);
            return eval_gd_from_m4(W.ma.out);
        };
        std::vector<__half> inj_tr(size_t(n_batches)*T*D), inj_gd(size_t(T_gd)*D);
        for (int b = 0; b < n_batches; ++b) { fn_top0_tr(b, W.h_inj, W.tmp_d2, d_va_tr); save_c(inj_tr, b, T, W.h_inj); }
        fn_top0_gd(0, W.h_inj, W.tmp_d2, d_va_gd); save_c(inj_gd, 0, T_gd, W.h_inj);
        polish_blk_wo_wd(M.blk[3], inj_tr, inj_gd, eval_gd_from_t0, rnd==1?"r1_top0":"r2_top0");
        // Refresh top0 & m4 caches after top0 update
        for (int b = 0; b < n_batches; ++b) {
            load_c(inj_tr, b, T, W.h_inj);
            fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, aq);
            save_c(top0_tr, b, T, W.ba.out);
            fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.ba.out, T, aq);
            save_c(m4_tr, b, T, W.ma.out);
        }
        load_c(inj_gd, 0, T_gd, W.h_inj);
        fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, aq);
        save_c(top0_gd, 0, T_gd, W.ba.out);
        fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.ba.out, T_gd, aq);
        save_c(m4_gd, 0, T_gd, W.ma.out);

        // 4. sc_out / b_out targeting h_final + dh_f*
        double *dsx,*dsx2,*dsy,*dsxy; int* dcnt;
        CK(cudaMalloc(&dsx, D*8)); CK(cudaMemset(dsx, 0, D*8)); CK(cudaMalloc(&dsx2, D*8)); CK(cudaMemset(dsx2, 0, D*8));
        CK(cudaMalloc(&dsy, D*8)); CK(cudaMemset(dsy, 0, D*8)); CK(cudaMalloc(&dsxy, D*8)); CK(cudaMemset(dsxy, 0, D*8));
        CK(cudaMalloc(&dcnt, 4)); CK(cudaMemset(dcnt, 0, 4));
        for (int b = 0; b < n_batches; ++b) {
            compute_full_kl_dh(b, W.dh_raw, W.dh_f, gn_eta);
            k_v2_add_scaled<<<(size_t(T)*D+255)/256, 256>>>(W.h_final, W.dh_f, W.tmp_d, gn_eta, size_t(T)*D);
            k_v2_affine_stats<<<(D+255)/256, 256>>>(W.h_norm, W.tmp_d, d_va_tr, dsx, dsx2, dsy, dsxy, dcnt, T);
        }
        std::vector<double> sx(D),sx2(D),sy(D),sxy(D); int cnt=0;
        CK(cudaMemcpy(sx.data(), dsx, D*8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sx2.data(), dsx2, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sy.data(), dsy, D*8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sxy.data(), dsxy, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&cnt, dcnt, 4, cudaMemcpyDeviceToHost));
        std::vector<float> old_s(D),old_b(D),new_s(D),new_b(D),ts(D),tb(D);
        CK(cudaMemcpy(old_s.data(), M.sc_out->w, D*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(old_b.data(), M.b_out->w, D*4, cudaMemcpyDeviceToHost));
        for (int d = 0; d < D; ++d) {
            double n=double(std::max(1,cnt)), mx=sx[d]/n, my=sy[d]/n, var=std::max(1e-8, sx2[d]/n-mx*mx), cov=sxy[d]/n-mx*my;
            double a=cov/(var+1e-4); new_s[d]=float(std::max(-50.0,std::min(50.0,a))); new_b[d]=float(std::max(-50.0,std::min(50.0,my-a*mx)));
        }
        load_c(m4_gd, 0, T_gd, W.tmp_d2);
        double c0 = eval_gd_from_m4(W.tmp_d2), best = c0; float ba = 0;
        float als[] = {0.25f, 0.5f, 0.75f, 1.0f};
        for (float a : als) {
            for (int d=0;d<D;++d){ ts[d]=(1-a)*old_s[d]+a*new_s[d]; tb[d]=(1-a)*old_b[d]+a*new_b[d]; }
            CK(cudaMemcpy(M.sc_out->w, ts.data(), D*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(M.b_out->w, tb.data(), D*4, cudaMemcpyHostToDevice));
            double c = eval_gd_from_m4(W.tmp_d2); if (c < best) { best = c; ba = a; }
        }
        for (int d=0;d<D;++d){ ts[d]=(1-ba)*old_s[d]+ba*new_s[d]; tb[d]=(1-ba)*old_b[d]+ba*new_b[d]; }
        CK(cudaMemcpy(M.sc_out->w, ts.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(M.b_out->w, tb.data(), D*4, cudaMemcpyHostToDevice));
        printf("  [GN r%d_affine] alpha=%.2f guard_ce %.4f -> %.4f (d=%+.4f)\n", rnd, ba, c0, best, best-c0);
        cudaFree(dsx); cudaFree(dsx2); cudaFree(dsy); cudaFree(dsxy); cudaFree(dcnt);

        auto vr = eval_t4v2_val(M, fa, op, W, tr_val, aq);
        printf("  [VAL AFTER R%d] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% rec=%.2f%% H40p_mse=%.5f Z_cos=%.4f\n",
               rnd, vr.dense_2p, vr.pq_hyb, vr.top1, vr.top5, vr.top1_rec, vr.hproj_mse, vr.z_cos);
    }

    auto vf = eval_t4v2_val(M, fa, op, W, tr_val, aq);
    // Shuffled-alpha null control on moe[4]
    std::vector<float> ho(size_t(NE_2I2I)*R_E), hs(size_t(NE_2I2I)*R_E);
    CK(cudaMemcpy(ho.data(), M.moe[N_UP_M].alpha->w, ho.size()*4, cudaMemcpyDeviceToHost));
    for (int e = 0; e < NE_2I2I; ++e) std::memcpy(hs.data()+size_t(e)*R_E, ho.data()+size_t((e*9973+1337)%NE_2I2I)*R_E, R_E*4);
    CK(cudaMemcpy(M.moe[N_UP_M].alpha->w, hs.data(), hs.size()*4, cudaMemcpyHostToDevice));
    auto vn = eval_t4v2_val(M, fa, op, W, tr_val, aq);
    CK(cudaMemcpy(M.moe[N_UP_M].alpha->w, ho.data(), ho.size()*4, cudaMemcpyHostToDevice));

    M.save_ckpt(out_ckpt);
    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    printf("\n=== T4V2_FINAL (INT%d, 0 backprop, 0 AdamW, %.1fs) ===\n", aq, tot_s);
    printf("  VAL:  dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% rec=%.2f%% H40p_mse=%.5f Z_cos=%.4f\n",
           vf.dense_2p, vf.pq_hyb, vf.top1, vf.top5, vf.top1_rec, vf.hproj_mse, vf.z_cos);
    printf("  NULL(SHUF-MOE4-ALPHA): dense_2P=%.4f (%+.4f) pq_hyb=%.4f (%+.4f) top1=%.2f%%\n",
           vn.dense_2p, vn.dense_2p-vf.dense_2p, vn.pq_hyb, vn.pq_hyb-vf.pq_hyb, vn.top1);
    printf("  [SAVED] %s\n", out_ckpt.c_str());
    cusolverDnDestroy(cusol);
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 2: --mode bank-oracle (Fair post-hc_ffn_norm TG0-B2 v2 6.44B vs 2I x 2I!)
// -----------------------------------------------------------------------------
static std::vector<std::vector<int>> load_val_seqs(const std::string& data_path) {
    std::ifstream ifs(data_path, std::ios::binary); uint8_t hdr[64]; ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t tot=0; std::memcpy(&tot, hdr+8, 8); uint64_t off=654250223ULL;
    size_t rn = size_t(std::min<uint64_t>(tot-off, 8192ULL)); ifs.seekg(int64_t(64+off*2));
    std::vector<uint16_t> raw(rn); ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(rn*2));
    std::vector<std::vector<int>> seqs; size_t pos=0, col=0;
    while (pos < raw.size() && col < 4096) {
        while (pos < raw.size() && raw[pos] >= 32764) pos++;
        std::vector<int> s; while (pos < raw.size() && raw[pos] < 32764 && s.size() < MAX_SEQ) s.push_back(int(raw[pos++]));
        if (s.size() >= 32) { col += s.size()-1; seqs.push_back(std::move(s)); }
    }
    return seqs;
}
static std::vector<std::vector<int>> load_exact_seqs(const std::string& data_path, uint64_t off, size_t n_seqs, size_t seq_len) {
    std::ifstream ifs(data_path, std::ios::binary); uint8_t hdr[64]; ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t tot=0; std::memcpy(&tot, hdr+8, 8); ifs.seekg(int64_t(64+off*2));
    std::vector<std::vector<int>> seqs; std::vector<uint16_t> buf(seq_len*4); size_t cur=0; std::vector<int> s;
    while (seqs.size() < n_seqs && off+cur < tot) {
        size_t w = size_t(std::min<uint64_t>(buf.size(), tot-(off+cur)));
        ifs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(w*2)); cur += w;
        for (size_t i = 0; i < w && seqs.size() < n_seqs; ++i) {
            if (buf[i] >= 32764) { s.clear(); continue; }
            s.push_back(int(buf[i])); if (s.size() == seq_len) { seqs.push_back(std::move(s)); s.clear(); }
        }
    }
    return seqs;
}

static int run_bank_oracle(
    const std::string& model_dir, const std::string& data_path, const std::string& s3_path,
    const std::string& bank_path, const std::string& ro_path
) {
    printf("=== T4-v2 BANK-ORACLE: FAIR POST-hc_ffn_norm TG0-B2 v2 (6.44B) vs 2I x 2I (r_e=32) ===\n");
    auto guard_seqs = load_exact_seqs(data_path, 500000000ULL, 16, MAX_SEQ);
    auto val_seqs   = load_val_seqs(data_path);
    printf("[data] guard_seqs=%zu val_seqs=%zu\n", guard_seqs.size(), val_seqs.size()); fflush(stdout);

    load_2i_tables_from_bin(s3_path);
    QatModel QM; QM.load(model_dir);

    struct PairCap { std::vector<__half> X, Y; int N = 0; };
    auto capture_moe_io = [&](const std::vector<std::vector<int>>& seqs, const char* lbl) -> std::vector<PairCap> {
        std::vector<PairCap> out(N_TG2_L);
        size_t tot = 0; for (auto& s : seqs) tot += s.size() - 1;
        for (int si = 0; si < N_TG2_L; ++si) { out[si].N = int(tot); out[si].X.resize(tot*D); out[si].Y.resize(tot*D); }
        constexpr int MS = MAX_SEQ;
        int* d_toks; float *d_res,*d_xn,*d_ir,*d_li,*d_lo,*d_inj,*d_gate,*d_cur,*d_cur_h;
        float *d_qkvz,*d_ba,*d_ps,*d_qkvs,*d_qn,*d_kn,*d_l2ir,*d_ao,*d_ri,*d_bo;
        float *d_qfull,*d_kcur,*d_vcur,*d_qu,*d_qw; uint8_t *d_qi,*d_ki; float *d_qg,*d_kg;
        float *d_rl,*d_sw,*d_eg,*d_eu,*d_eh,*d_eh_f,*d_ed,*d_moe,*d_moe_h;
        float *d_sg,*d_su,*d_sh,*d_sd,*d_sdot,*d_ssig;
        float *d_ple_emb,*d_ple_k,*d_ple_v,*d_ple_kn,*d_ple_qn,*d_ple_g,*d_ple_ng,*d_ple_sd,*d_ple_sg,*d_ple_ps;
        int *d_st,*d_se,*d_perm,*d_active_exp; __half *d_wg,*d_wu,*d_wd,*d_xp,*d_x16,*d_h16; float* d_yp;
        CK(cudaMalloc(&d_toks, MS*4)); CK(cudaMalloc(&d_res, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_xn, size_t(MS)*HC_DIM*4));
        CK(cudaMalloc(&d_ir, size_t(MS)*HC_MULT*4)); CK(cudaMalloc(&d_li, size_t(MS)*(HC_LR+HC_MULT)*4));
        CK(cudaMalloc(&d_lo, size_t(MS)*HC_LR*4)); CK(cudaMalloc(&d_inj, size_t(MS)*HC_MULT*4));
        CK(cudaMalloc(&d_gate, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_cur, size_t(MS)*D*4));
        CK(cudaMalloc(&d_cur_h, size_t(MS)*D*4)); CK(cudaMalloc(&d_h16, size_t(MS)*D*2));
        CK(cudaMalloc(&d_qkvz, size_t(MS)*(QKV_C+SSM_INNER)*4)); CK(cudaMalloc(&d_ba, size_t(MS)*2*SSM_DT*4));
        CK(cudaMalloc(&d_ps, size_t(MS)*QKV_C*4)); CK(cudaMalloc(&d_qkvs, size_t(MS)*QKV_C*4));
        CK(cudaMalloc(&d_qn, size_t(MS)*std::max(SSM_GRP*SSM_STATE,N_HEAD*HEAD_DIM)*4));
        CK(cudaMalloc(&d_kn, size_t(MS)*std::max(SSM_GRP*SSM_STATE,N_HEAD_KV*HEAD_DIM)*4));
        CK(cudaMalloc(&d_l2ir, size_t(MS)*2*SSM_GRP*4)); CK(cudaMalloc(&d_ao, size_t(MS)*SSM_INNER*4));
        CK(cudaMalloc(&d_ri, size_t(MS)*SSM_DT*4)); CK(cudaMalloc(&d_bo, size_t(MS)*D*4));
        CK(cudaMalloc(&d_qfull, size_t(MS)*N_HEAD*HEAD_DIM*2*4));
        CK(cudaMalloc(&d_kcur, size_t(MS)*N_HEAD_KV*HEAD_DIM*4)); CK(cudaMalloc(&d_vcur, size_t(MS)*N_HEAD_KV*HEAD_DIM*4));
        CK(cudaMalloc(&d_qu, size_t(MS)*N_HEAD*MS*4)); CK(cudaMalloc(&d_qw, size_t(MS)*N_HEAD*MS*4));
        CK(cudaMalloc(&d_qi, size_t(MS)*N_HEAD*(HEAD_DIM/4))); CK(cudaMalloc(&d_ki, size_t(MS)*N_HEAD_KV*(HEAD_DIM/4)));
        CK(cudaMalloc(&d_qg, size_t(MS)*N_HEAD*(HEAD_DIM/4)*4)); CK(cudaMalloc(&d_kg, size_t(MS)*N_HEAD_KV*(HEAD_DIM/4)*4));
        CK(cudaMalloc(&d_rl, size_t(MS)*N_EXP*4)); CK(cudaMalloc(&d_st, size_t(MS)*TOP_K*4));
        CK(cudaMalloc(&d_se, size_t(MS)*TOP_K*4)); CK(cudaMalloc(&d_sw, size_t(MS)*TOP_K*4));
        CK(cudaMalloc(&d_perm, size_t(MS)*TOP_K*4)); CK(cudaMalloc(&d_active_exp, N_EXP*4));
        CK(cudaMalloc(&d_eg, size_t(MS)*TOP_K*FF_EXP*4)); CK(cudaMalloc(&d_eu, size_t(MS)*TOP_K*FF_EXP*4));
        CK(cudaMalloc(&d_eh, size_t(MS)*TOP_K*FF_EXP*4)); CK(cudaMalloc(&d_eh_f, size_t(MS)*TOP_K*FF_EXP*4));
        CK(cudaMalloc(&d_ed, size_t(MS)*TOP_K*D*4)); CK(cudaMalloc(&d_moe, size_t(MS)*D*4)); CK(cudaMalloc(&d_moe_h, size_t(MS)*D*4));
        CK(cudaMalloc(&d_wg, size_t(N_EXP)*FF_EXP*D*2)); CK(cudaMalloc(&d_wu, size_t(N_EXP)*FF_EXP*D*2));
        CK(cudaMalloc(&d_wd, size_t(N_EXP)*D*FF_EXP*2)); CK(cudaMalloc(&d_xp, size_t(MS)*TOP_K*D*2));
        CK(cudaMalloc(&d_yp, size_t(MS)*TOP_K*D*4)); CK(cudaMalloc(&d_sg, size_t(MS)*FF_SHEXP*4));
        CK(cudaMalloc(&d_su, size_t(MS)*FF_SHEXP*4)); CK(cudaMalloc(&d_sh, size_t(MS)*FF_SHEXP*4));
        CK(cudaMalloc(&d_sd, size_t(MS)*D*4)); CK(cudaMalloc(&d_sdot, size_t(MS)*4)); CK(cudaMalloc(&d_ssig, size_t(MS)*4));
        CK(cudaMalloc(&d_ple_emb, size_t(MS)*PLE_EMB_DIM*4)); CK(cudaMalloc(&d_ple_k, size_t(MS)*HC_DIM*4));
        CK(cudaMalloc(&d_ple_v, size_t(MS)*D*4)); CK(cudaMalloc(&d_ple_kn, size_t(MS)*HC_DIM*4));
        CK(cudaMalloc(&d_ple_qn, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_ple_g, size_t(MS)*HC_DIM*4));
        CK(cudaMalloc(&d_ple_ng, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_ple_sd, size_t(MS)*HC_MULT*4));
        CK(cudaMalloc(&d_ple_sg, size_t(MS)*HC_MULT*4)); CK(cudaMalloc(&d_ple_ps, size_t(MS)*HC_DIM*4));
        CK(cudaMalloc(&d_x16, size_t(MS)*16384*2));
        std::vector<int> h_se, h_perm; int h_off[257]={}, h_active[256]={}; size_t rcur=0;
        auto t0 = std::chrono::steady_clock::now();
        for (const auto& seq : seqs) {
            int S = int(seq.size()), T = S, np = S - 1;
            CK(cudaMemcpy(d_toks, seq.data(), size_t(T)*4, cudaMemcpyHostToDevice));
            k_decode_emb_tokens<<<T, 256>>>(QM.d_emb_bytes, QM.emb_hot_rows, d_toks, T, D, d_cur);
            k_replicate_hc<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_cur, d_res, T, D, HC_MULT);
            std::vector<float> ple_h; QM.decode_ple_batch(seq.data(), S, ple_h);
            CK(cudaMemcpy(d_ple_emb, ple_h.data(), ple_h.size()*4, cudaMemcpyHostToDevice));
            for (int il = 0; il < N_LAYER; ++il) {
                char pfx[32]; snprintf(pfx, sizeof(pfx), "blk.%d.", il); std::string p(pfx);
                if (il == PLE_LAYER) {
                    gemm_f32(QM.cub, d_ple_emb, QM.P(p+"ple_key.weight").w, d_ple_k, T, HC_DIM, PLE_EMB_DIM);
                    gemm_f32(QM.cub, d_ple_emb, QM.P(p+"ple_value.weight").w, d_ple_v, T, D, PLE_EMB_DIM);
                    k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_ple_k, QM.P(p+"ple_norm_key.weight").w, d_ple_kn, d_ir, T, HC_MULT, D, RMS_EPS);
                    k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_res, QM.P(p+"ple_norm_query.weight").w, d_ple_qn, d_ir, T, HC_MULT, D, RMS_EPS);
                    k_ple_gate_fwd<<<T*HC_MULT, 256>>>(d_ple_kn, d_ple_qn, d_ple_v, d_ple_g, d_ple_sd, d_ple_sg, T, HC_MULT, D);
                    k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_ple_g, QM.P(p+"ple_norm_conv.weight").w, d_ple_ng, d_ir, T, HC_MULT, D, RMS_EPS);
                    tg1::k_add_inplace<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_ple_g, size_t(T)*HC_DIM);
                    k_ple_conv_fwd<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_ple_ng, QM.P(p+"ple_conv1d.weight").w, d_res, d_ple_ps, T, S, HC_DIM, PLE_CONV, PLE_NGRAM);
                }
                k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_res, QM.F32(p+"hc_attn_norm.weight"), d_xn, d_ir, T, HC_MULT, D, RMS_EPS);
                gemm_f32_xf16(QM.cub, d_xn, QM.F(p+"hc_attn_down_inject.weight"), d_x16, d_li, T, HC_LR+HC_MULT, HC_DIM);
                k_silu_div_hc_fwd<<<(T*(HC_LR+HC_MULT)+255)/256, 256>>>(d_li, d_lo, d_inj, T, HC_LR, HC_MULT);
                gemm_f32_xf16(QM.cub, d_lo, QM.F(p+"hc_attn_up.weight"), d_x16, d_gate, T, HC_DIM, HC_LR);
                k_hc_gate_mean_fwd<<<(T*D+255)/256, 256>>>(d_xn, d_gate, d_cur, T, D, HC_MULT);
                if (il % 4 != 3) {
                    gemm_f32_xf16(QM.cub, d_cur, QM.F(p+"attn_qkv_gate.weight"), d_x16, d_qkvz, T, QKV_C+SSM_INNER, D);
                    gemm_f32_xf16(QM.cub, d_cur, QM.F(p+"ssm_beta_alpha.weight"), d_x16, d_ba, T, SSM_DT*2, D);
                    CK(cudaMemcpy2D(d_ps, QKV_C*4, d_qkvz, (QKV_C+SSM_INNER)*4, QKV_C*4, T, cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy2D(d_ao, SSM_INNER*4, d_qkvz+QKV_C, (QKV_C+SSM_INNER)*4, SSM_INNER*4, T, cudaMemcpyDeviceToDevice));
                    k_ssm_conv_fwd<<<(size_t(T)*QKV_C+255)/256, 256>>>(d_ps, QM.F32(p+"ssm_conv1d.weight"), d_qkvs, d_qkvz, T, S, QKV_C, SSM_CONV);
                    k_l2norm_strided_fwd<<<T*SSM_GRP, 128>>>(d_qkvs, QKV_C, d_qn, d_l2ir, T, SSM_GRP, SSM_STATE, RMS_EPS);
                    k_l2norm_strided_fwd<<<T*SSM_GRP, 128>>>(d_qkvs+SSM_GRP*SSM_STATE, QKV_C, d_kn, d_l2ir+T*SSM_GRP, T, SSM_GRP, SSM_STATE, RMS_EPS);
                    k_deltanet_fwd<<<dim3(SSM_DT,1), SSM_STATE, SSM_STATE*3*4>>>(d_qn,d_kn,d_qkvs,d_ba,d_ao,QM.F32(p+"ssm_a"),QM.F32(p+"ssm_dt.bias"),QM.F32(p+"ssm_norm.weight"),nullptr,d_ao,d_ri,S,SSM_GRP,SSM_DT,SSM_STATE,QKV_C,RMS_EPS);
                    gemm_f32_xf16(QM.cub, d_ao, QM.F(p+"ssm_out.weight"), d_x16, d_bo, T, D, SSM_INNER);
                } else {
                    gemm_f32_xf16(QM.cub, d_cur, QM.F(p+"attn_q.weight"), d_x16, d_qfull, T, N_HEAD*HEAD_DIM*2, D);
                    gemm_f32_xf16(QM.cub, d_cur, QM.F(p+"attn_k.weight"), d_x16, d_kcur, T, N_HEAD_KV*HEAD_DIM, D);
                    gemm_f32_xf16(QM.cub, d_cur, QM.F(p+"attn_v.weight"), d_x16, d_vcur, T, N_HEAD_KV*HEAD_DIM, D);
                    k_qsa_norm_rope_fwd<<<T*(N_HEAD+N_HEAD_KV), 256>>>(d_qfull,d_kcur,QM.F32(p+"attn_q_norm.weight"),QM.F32(p+"attn_k_norm.weight"),QM.d_rope_cos,QM.d_rope_sin,d_qn,d_gate,d_kn,d_l2ir,d_l2ir+T*N_HEAD,d_qi,d_qg,d_ki,d_kg,T,S,N_HEAD,N_HEAD_KV,HEAD_DIM,ROPE_DIM,RMS_EPS);
                    k_qsa_ratpoly16_fwd<<<T*N_HEAD, 128, S*3*4>>>(d_qn,d_kn,d_vcur,d_gate,d_qi,d_qg,d_ki,d_kg,QM.P(p+"attn_s3_class.weight").w,d_ao,d_qu,d_qw,T,S,N_HEAD,N_HEAD_KV,HEAD_DIM);
                    gemm_f32_xf16(QM.cub, d_ao, QM.F(p+"attn_output.weight"), d_x16, d_bo, T, D, N_HEAD*HEAD_DIM);
                }
                k_hc_combine_fwd<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_bo, d_inj, T, D, HC_MULT);
                k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_res, QM.P(p+"hc_ffn_norm.weight").w, d_xn, d_ir, T, HC_MULT, D, RMS_EPS);
                gemm_f32_xf16(QM.cub, d_xn, QM.F(p+"hc_ffn_down_inject.weight"), d_x16, d_li, T, HC_LR+HC_MULT, HC_DIM);
                k_silu_div_hc_fwd<<<(T*(HC_LR+HC_MULT)+255)/256, 256>>>(d_li, d_lo, d_inj, T, HC_LR, HC_MULT);
                gemm_f32_xf16(QM.cub, d_lo, QM.F(p+"hc_ffn_up.weight"), d_x16, d_gate, T, HC_DIM, HC_LR);
                k_hc_gate_mean_fwd<<<(T*D+255)/256, 256>>>(d_xn, d_gate, d_cur, T, D, HC_MULT);
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_inp.weight").w, d_rl, T, N_EXP, D);
                k_router_topk_fwd<<<T, 1>>>(d_rl, d_st, d_se, d_sw, T, N_EXP, TOP_K);
                k_fwht_batch<<<T, 256, D*4>>>(d_cur, QM.d_s2048, d_cur_h, T, D, 1);
                const auto& ML = QM.moe[il]; int n_sl = T * TOP_K;
                build_expert_buckets(d_se, n_sl, h_se, h_perm, h_off, h_active, d_perm, d_active_exp);
                k_dequant_moe_mat_f16<<<dim3((FF_EXP+127)/128,N_EXP),128>>>(ML.d_bytes,ML.kind,0,ML.exp_stride,QM.d_smul,ML.s_off_g,d_active_exp,D,FF_EXP,d_wg);
                k_dequant_moe_mat_f16<<<dim3((FF_EXP+127)/128,N_EXP),128>>>(ML.d_bytes,ML.kind,ML.gate_stride,ML.exp_stride,QM.d_smul,ML.s_off_u,d_active_exp,D,FF_EXP,d_wu);
                k_dequant_moe_mat_f16<<<dim3((D+127)/128,N_EXP),128>>>(ML.d_bytes,ML.kind,2*ML.gate_stride,ML.exp_stride,QM.d_smul,ML.s_off_d,d_active_exp,FF_EXP,D,d_wd);
                k_gather_f32_to_f16<<<n_sl, 256>>>(d_cur_h, d_perm, d_st, 0, n_sl, D, d_xp);
                moe_gemm_fwd(QM.cub, d_wg, d_xp, d_yp, h_off, D, FF_EXP); k_scatter_f32<<<n_sl, 256>>>(d_yp, d_perm, n_sl, FF_EXP, d_eg);
                moe_gemm_fwd(QM.cub, d_wu, d_xp, d_yp, h_off, D, FF_EXP); k_scatter_f32<<<n_sl, 256>>>(d_yp, d_perm, n_sl, FF_EXP, d_eu);
                k_swiglu_fwd<<<(n_sl*FF_EXP+255)/256, 256>>>(d_eg, d_eu, d_eh, n_sl*FF_EXP);
                k_fwht_batch<<<n_sl, 128, FF_EXP*4>>>(d_eh, QM.d_s512, d_eh_f, n_sl, FF_EXP, 1);
                k_gather_f32_to_f16<<<n_sl, 256>>>(d_eh_f, d_perm, d_st, 1, n_sl, FF_EXP, d_xp);
                moe_gemm_fwd(QM.cub, d_wd, d_xp, d_yp, h_off, FF_EXP, D); k_scatter_f32<<<n_sl, 256>>>(d_yp, d_perm, n_sl, D, d_ed);
                k_moe_accum_fwd<<<(T*D+255)/256, 256>>>(d_ed, d_sw, d_moe, T, TOP_K, D);
                // Capture EXACT post-hc_ffn_norm FWHT input & top-8 MoE output at all 8 TG0-B2 layers!
                for (int si = 0; si < N_TG2_L; ++si) if (il == TG2_LAYERS[si]) {
                    k_fwht_batch<<<np, 256, D*4>>>(d_moe, QM.d_s2048, d_moe_h, np, D, 1);
                    k_v2_f32_to_f16<<<(size_t(np)*D+255)/256, 256>>>(d_cur_h, d_h16, size_t(np)*D);
                    CK(cudaMemcpy(out[si].X.data() + rcur*D, d_h16, size_t(np)*D*2, cudaMemcpyDeviceToHost));
                    k_v2_f32_to_f16<<<(size_t(np)*D+255)/256, 256>>>(d_moe_h, d_h16, size_t(np)*D);
                    CK(cudaMemcpy(out[si].Y.data() + rcur*D, d_h16, size_t(np)*D*2, cudaMemcpyDeviceToHost));
                }
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_shexp.weight").w, d_sg, T, FF_SHEXP, D);
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_up_shexp.weight").w, d_su, T, FF_SHEXP, D);
                k_swiglu_fwd<<<(T*FF_SHEXP+255)/256, 256>>>(d_sg, d_su, d_sh, T*FF_SHEXP);
                gemm_f32(QM.cub, d_sh, QM.P(p+"ffn_down_shexp.weight").w, d_sd, T, D, FF_SHEXP);
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_inp_shexp.weight").w, d_sdot, T, 1, D);
                k_shexp_gate_add_fwd<<<(T*D+255)/256, 256>>>(d_sd, d_sdot, d_moe, d_ssig, T, D);
                k_hc_combine_fwd<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_moe, d_inj, T, D, HC_MULT);
            }
            rcur += np;
        }
        printf("  [capture %s] %zu valid tokens x 8 layers in %.1fs\n", lbl, rcur,
               std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
        // Free scratch
        cudaFree(d_toks);cudaFree(d_res);cudaFree(d_xn);cudaFree(d_ir);cudaFree(d_li);cudaFree(d_lo);cudaFree(d_inj);cudaFree(d_gate);
        cudaFree(d_cur);cudaFree(d_cur_h);cudaFree(d_h16);cudaFree(d_qkvz);cudaFree(d_ba);cudaFree(d_ps);cudaFree(d_qkvs);
        cudaFree(d_qn);cudaFree(d_kn);cudaFree(d_l2ir);cudaFree(d_ao);cudaFree(d_ri);cudaFree(d_bo);cudaFree(d_qfull);cudaFree(d_kcur);
        cudaFree(d_vcur);cudaFree(d_qu);cudaFree(d_qw);cudaFree(d_qi);cudaFree(d_ki);cudaFree(d_qg);cudaFree(d_kg);cudaFree(d_rl);
        cudaFree(d_st);cudaFree(d_se);cudaFree(d_sw);cudaFree(d_perm);cudaFree(d_active_exp);cudaFree(d_eg);cudaFree(d_eu);
        cudaFree(d_eh);cudaFree(d_eh_f);cudaFree(d_ed);cudaFree(d_moe);cudaFree(d_moe_h);cudaFree(d_wg);cudaFree(d_wu);cudaFree(d_wd);
        cudaFree(d_xp);cudaFree(d_yp);cudaFree(d_sg);cudaFree(d_su);cudaFree(d_sh);cudaFree(d_sd);cudaFree(d_sdot);cudaFree(d_ssig);
        cudaFree(d_ple_emb);cudaFree(d_ple_k);cudaFree(d_ple_v);cudaFree(d_ple_kn);cudaFree(d_ple_qn);cudaFree(d_ple_g);
        cudaFree(d_ple_ng);cudaFree(d_ple_sd);cudaFree(d_ple_sg);cudaFree(d_ple_ps);cudaFree(d_x16);
        return out;
    };

    auto gd_io = capture_moe_io(guard_seqs, "guard");
    auto vl_io = capture_moe_io(val_seqs,   "val");
    int N_gd = gd_io[0].N, N_vl = vl_io[0].N;

    // Now compare TG0-B2 v2 (top-8, top-1) vs single-layer 2I x 2I (r_e=32, top_k=2, 4.3 MiB)!
    cublasHandle_t cub = QM.cub;
    cusolverDnHandle_t cusol; V2_CS(cusolverDnCreate(&cusol));
    FrozenAssets fa; fa.load(bank_path, ro_path);
    int8_t h_e8[256][8]; build_e8_i8(h_e8); uint8_t h_rm8[30][8]; int8_t h_t1[256][4]; build_bw16_tables(h_rm8, h_t1);
    CK(cudaMemcpyToSymbol(c_e8, h_e8, sizeof(h_e8))); CK(cudaMemcpyToSymbol(c_rm8, h_rm8, sizeof(h_rm8))); CK(cudaMemcpyToSymbol(c_t1, h_t1, sizeof(h_t1)));
    auto hs512 = make_rademacher(FF_EXP, FWHT_SEED), hs2048 = make_rademacher(D, FWHT_SEED);
    float *ds512, *ds2048; CK(cudaMalloc(&ds512, FF_EXP*4)); CK(cudaMemcpy(ds512, hs512.data(), FF_EXP*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ds2048, D*4)); CK(cudaMemcpy(ds2048, hs2048.data(), D*4, cudaMemcpyHostToDevice));

    std::ifstream bfs(bank_path, std::ios::binary);
    HeaderTG2N bh{}; bfs.read(reinterpret_cast<char*>(&bh), sizeof(bh));
    bfs.seekg(int64_t(bh.routers_offset));
    std::vector<__half> h_rt16(size_t(N_TG2_L)*256*D);
    bfs.read(reinterpret_cast<char*>(h_rt16.data()), std::streamsize(h_rt16.size()*2));

    float *d_Xg,*d_Yg,*d_Xv,*d_Yv,*d_rt,*d_rl,*d_tw,*d_Yp; __half *d_16; int* d_eid;
    CK(cudaMalloc(&d_Xg, size_t(N_gd)*D*4)); CK(cudaMalloc(&d_Yg, size_t(N_gd)*D*4));
    CK(cudaMalloc(&d_Xv, size_t(N_vl)*D*4)); CK(cudaMalloc(&d_Yv, size_t(N_vl)*D*4));
    CK(cudaMalloc(&d_16, size_t(std::max(N_gd,N_vl))*D*2));
    CK(cudaMalloc(&d_rt, size_t(256)*D*4)); CK(cudaMalloc(&d_rl, size_t(N_vl)*256*4));
    CK(cudaMalloc(&d_tw, size_t(N_vl)*8*4)); CK(cudaMalloc(&d_eid, size_t(N_vl)*8*4));
    CK(cudaMalloc(&d_Yp, size_t(N_vl)*D*4));

    TG1Model M1; M1.init(); cache_all_1p(M1);
    ReadoutMetricOp op; op.build(fa, cub, cusol);
    V2WS W; W.alloc(std::max(N_gd, N_vl));
    // Build identity-like 512x2048? For single-layer 2I x 2I fit directly on Y_moe_ref_fwht, use M_ro AND report raw FWHT R2!
    int *d_vg, *d_vv;
    CK(cudaMalloc(&d_vg, N_gd*4)); { std::vector<int> o(N_gd, 1); CK(cudaMemcpy(d_vg, o.data(), N_gd*4, cudaMemcpyHostToDevice)); }
    CK(cudaMalloc(&d_vv, N_vl*4)); { std::vector<int> o(N_vl, 1); CK(cudaMemcpy(d_vv, o.data(), N_vl*4, cudaMemcpyHostToDevice)); }

    printf("\n%-5s %-5s | %-28s | %-28s | %-28s\n",
           "Layer", "Fmt", "TG0-B2 top-8 (cos/R2raw/R2a)", "TG0-B2 top-1 (cos/R2raw/R2a)", "2I x 2I r32 (cos/R2raw/R2a)");
    printf("------------------------------------------------------------------------------------------------------------\n");
    for (int si = 0; si < N_TG2_L; ++si) {
        int il = int(bh.layers[si]), kind = int(bh.kinds[si]);
        uint64_t exp_str = bh.exp_strides[si], gate_str = bh.gate_strides[si];
        size_t lB = 256ULL * exp_str; std::vector<uint8_t> blob(lB);
        bfs.seekg(int64_t(sizeof(HeaderTG2N) + bh.byte_offsets[si])); bfs.read(reinterpret_cast<char*>(blob.data()), std::streamsize(lB));
        uint8_t* d_blob; CK(cudaMalloc(&d_blob, lB)); CK(cudaMemcpy(d_blob, blob.data(), lB, cudaMemcpyHostToDevice));
        __half* d_r16; CK(cudaMalloc(&d_r16, size_t(256)*D*2));
        CK(cudaMemcpy(d_r16, h_rt16.data()+size_t(si)*256*D, size_t(256)*D*2, cudaMemcpyHostToDevice));
        k_v2_f16_to_f32<<<(size_t(256)*D+255)/256, 256>>>(d_r16, d_rt, size_t(256)*D); cudaFree(d_r16);

        CK(cudaMemcpy(d_16, gd_io[si].X.data(), size_t(N_gd)*D*2, cudaMemcpyHostToDevice)); k_v2_f16_to_f32<<<(size_t(N_gd)*D+255)/256, 256>>>(d_16, d_Xg, size_t(N_gd)*D);
        CK(cudaMemcpy(d_16, gd_io[si].Y.data(), size_t(N_gd)*D*2, cudaMemcpyHostToDevice)); k_v2_f16_to_f32<<<(size_t(N_gd)*D+255)/256, 256>>>(d_16, d_Yg, size_t(N_gd)*D);
        CK(cudaMemcpy(d_16, vl_io[si].X.data(), size_t(N_vl)*D*2, cudaMemcpyHostToDevice)); k_v2_f16_to_f32<<<(size_t(N_vl)*D+255)/256, 256>>>(d_16, d_Xv, size_t(N_vl)*D);
        CK(cudaMemcpy(d_16, vl_io[si].Y.data(), size_t(N_vl)*D*2, cudaMemcpyHostToDevice)); k_v2_f16_to_f32<<<(size_t(N_vl)*D+255)/256, 256>>>(d_16, d_Yv, size_t(N_vl)*D);

        auto score_pred = [&](const float* d_P, double& cos_o, double& r2_raw, double& r2_opt) {
            CK(cudaMemset(W.d_se,0,8)); CK(cudaMemset(W.d_dot,0,8)); CK(cudaMemset(W.d_pn,0,8)); CK(cudaMemset(W.d_tn,0,8));
            k_v2_mse_cos_cols<<<128,256>>>(d_P, d_Yv, d_vv, W.d_se, W.d_dot, W.d_pn, W.d_tn, nullptr, N_vl, D);
            double se=0,dt=0,pn=0,tn=0;
            CK(cudaMemcpy(&se,W.d_se,8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&dt,W.d_dot,8,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&pn,W.d_pn,8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&tn,W.d_tn,8,cudaMemcpyDeviceToHost));
            cos_o = (pn>1e-30&&tn>1e-30)?(dt/std::sqrt(pn*tn)):0.0;
            r2_raw = 1.0 - se / std::max(1e-30, tn);
            double a = (pn>1e-30)?(dt/pn):0.0;
            r2_opt = (a*dt) / std::max(1e-30, tn);
        };

        gemm_f32(cub, d_Xv, d_rt, d_rl, N_vl, 256, D);
        double c8,r8,o8, c1,r1,o1, c2,r2,o2;
        k_v2_router_topk_sm<<<N_vl, 1>>>(d_rl, d_eid, d_tw, N_vl, 256, 8);
        CK(cudaMemset(d_Yp, 0, size_t(N_vl)*D*4));
        k_v2_native_moe_accum<<<dim3(N_vl, 8), 256>>>(d_blob, kind, exp_str, gate_str, d_Xv, d_eid, d_tw, 8, ds512, ds2048, d_Yp, N_vl);
        score_pred(d_Yp, c8, r8, o8);

        k_v2_router_topk_sm<<<N_vl, 1>>>(d_rl, d_eid, d_tw, N_vl, 256, 1);
        CK(cudaMemset(d_Yp, 0, size_t(N_vl)*D*4));
        k_v2_native_moe_accum<<<dim3(N_vl, 1), 256>>>(d_blob, kind, exp_str, gate_str, d_Xv, d_eid, d_tw, 1, ds512, ds2048, d_Yp, N_vl);
        score_pred(d_Yp, c1, r1, o1);

        // Fit fresh single-layer 2I x 2I (r_e=32, top_k=2) on guard_seqs (strictly disjoint from val_seqs!)
        auto fn_g = [&](int, float* di, float* dt, int* dv) {
            CK(cudaMemcpy(di, d_Xg, size_t(N_gd)*D*4, cudaMemcpyDeviceToDevice));
            k_v2_add_scaled<<<(size_t(N_gd)*D+255)/256, 256>>>(d_Xg, d_Yg, dt, 1.0f, size_t(N_gd)*D);
            CK(cudaMemcpy(dv, d_vg, N_gd*4, cudaMemcpyDeviceToDevice));
        };
        tile_moe_logit_2i2i(M1, M1.moe[0], op, op.d_M_ro, W, 1, N_gd, N_gd, fn_g, fn_g, 5, cusol, "oracle_2i", true, false, nullptr);
        fwd_moe_qact(cub, M1.moe[0], W.ma, W.act_q, d_Xv, N_vl, 5);
        k_v2_sub<<<(size_t(N_vl)*D+255)/256, 256>>>(W.ma.out, d_Xv, d_Yp, size_t(N_vl)*D);
        score_pred(d_Yp, c2, r2, o2);

        printf("L%02d   %-5s | %+.4f / %+.4f / %+.4f | %+.4f / %+.4f / %+.4f | %+.4f / %+.4f / %+.4f\n",
               il, kind==KIND_E8_240_G512?"E8":"BW16", c8, r8, o8, c1, r1, o1, c2, r2, o2);
        fflush(stdout);
        cudaFree(d_blob);
    }
    printf("=== T4V2_BANK_ORACLE_DONE ===\n");
    cusolverDnDestroy(cusol);
    return 0;
}

} // namespace t4v2

int main(int argc, char** argv) {
    using namespace t4v2;
    std::string mode = "project-logit-s3";
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string s3_path   = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin";
    std::string bank_path = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string ro_path   = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string traj_dir  = "/mnt/nvme2tb/claude/uor-native/runs/t4-qwen-s3-proj";
    std::string out_ckpt  = "/mnt/nvme2tb/claude/uor-native/runs/t4v2-logit-s3/t4v2_logit_s3_int5.bin";
    int act_qat = 2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--model-dir" && i+1<argc) model_dir = argv[++i];
        else if (a == "--data" && i+1<argc) data_path = argv[++i];
        else if (a == "--s3-tables" && i+1<argc) s3_path = argv[++i];
        else if (a == "--bank" && i+1<argc) bank_path = argv[++i];
        else if (a == "--readout" && i+1<argc) ro_path = argv[++i];
        else if (a == "--traj-dir" && i+1<argc) traj_dir = argv[++i];
        else if (a == "--act-qat" && i+1<argc) act_qat = std::atoi(argv[++i]);
        else if (a == "--out-ckpt" && i+1<argc) out_ckpt = argv[++i];
    }
    if (mode == "project-logit-s3") return run_project_logit_s3(bank_path, ro_path, traj_dir, act_qat, out_ckpt);
    if (mode == "bank-oracle") return run_bank_oracle(model_dir, data_path, s3_path, bank_path, ro_path);
    fprintf(stderr, "unknown --mode %s\n", mode.c_str());
    return 1;
}

