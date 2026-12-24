// T4: One-Pass Qwen4-35B Layer-by-Layer Spherical-Harmonic Projection & Capacity Audit
// Pure CUDA C++17 (Law 0 §4, Law 8: Zero Python). ZERO backprop, ZERO AdamW states!
//
// Modes:
//   --mode dump-traj      : Capture 6 FWHT_2048 Qwen4-35B teacher boundaries {0,8,16,24,32,40}
//                           into 3 strictly disjoint splits (val/guard/train) + TG0-A3 self-check
//   --mode project-s3     : One-pass closed-form spherical-harmonic layer solver (full-s3 vs pca-null)
//                           targeting real Qwen4-35B intermediate hidden states -> exact .uorlh2 ckpt
//   --mode capacity-audit : Teacher-forced vs cascaded per-tier MSE/cos + TG0-B2 v2 verbatim 6.44B bank oracle
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_t4_qwen_s3_proj.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/t4-qwen-s3-proj/uor_t4_qwen_s3_proj

#define TG1_AS_LIB
#include "uor_tg1_uorlh_v2.cu"
#undef TG1_AS_LIB

#include <cusolverDn.h>
#include <functional>
#include <iomanip>
#include <sys/stat.h>

#define T4_CS(x) do { cusolverStatus_t st_ = (x); if (st_ != CUSOLVER_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSOLVER err %d at %s:%d\n", int(st_), __FILE__, __LINE__); std::exit(1); } } while(0)

namespace t4 {

using namespace tg1;

static constexpr uint32_t MAGIC_T4TR = 0x54345452u; // "T4TR"
static constexpr uint32_t VER_T4TR   = 1u;
static constexpr int N_BOUND = 6;
static constexpr int B_LAYERS[N_BOUND] = {0, 8, 16, 24, 32, 40};
static constexpr int MAX_SEQ = 512;

struct TrajHeader {
    uint32_t magic, ver, n_seqs, total_T, n_valid, n_bound, d_model;
    uint32_t layers[N_BOUND];
};

struct TrajSet {
    TrajHeader hdr{};
    std::vector<int32_t> seq_off;   // [n_seqs]
    std::vector<int32_t> seq_len;   // [n_seqs] (padded to mult of CHUNK_S)
    std::vector<int32_t> toks;      // [total_T]
    std::vector<int32_t> tgts;      // [total_T]
    std::vector<int32_t> valid;     // [total_T]
    std::vector<__half>  H_f16;     // [N_BOUND, total_T, D]

    const __half* bound_ptr(int bi, size_t t_off) const {
        return H_f16.data() + (size_t(bi) * hdr.total_T + t_off) * D;
    }

    void save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("cannot write traj: " + path);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(seq_off.data()), std::streamsize(seq_off.size() * 4));
        ofs.write(reinterpret_cast<const char*>(seq_len.data()), std::streamsize(seq_len.size() * 4));
        ofs.write(reinterpret_cast<const char*>(toks.data()),    std::streamsize(toks.size() * 4));
        ofs.write(reinterpret_cast<const char*>(tgts.data()),    std::streamsize(tgts.size() * 4));
        ofs.write(reinterpret_cast<const char*>(valid.data()),   std::streamsize(valid.size() * 4));
        ofs.write(reinterpret_cast<const char*>(H_f16.data()),   std::streamsize(H_f16.size() * 2));
        if (!ofs) throw std::runtime_error("write failed: " + path);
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
        size_t n_bad = 0;
        for (size_t i = 0; i < H_f16.size(); i += 64) {
            float v = __half2float(H_f16[i]);
            if (!std::isfinite(v)) n_bad++;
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

// -----------------------------------------------------------------------------
// Exact Host Double-Precision Cholesky Solver: (G + lam*I) X = Y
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
// Spill-Free CUDA Kernels (namespace t4) — ALL 0/0/0 stack/spills
// -----------------------------------------------------------------------------
__global__ void k_t4_f32_to_f16(const float* src, __half* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
__global__ void k_t4_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void k_t4_sub(const float* a, const float* b, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}
__global__ void k_t4_axpy(float* y, const float* x, float a, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
__global__ void k_t4_add_scaled_target(const float* y_old, const float* dh, float* tgt, float eta, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) tgt[i] = y_old[i] + eta * dh[i];
}
__global__ void k_t4_mask_rows(float* X, const int* valid, int N, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * cols) return;
    if (!valid[int(i / cols)]) X[i] = 0.0f;
}
__global__ void k_t4_norm_rows(float* W, int rows, int cols) {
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

// Compute causal exponentially-weighted past context X_ctx[t] = sum_{tau=1..16} w_tau * X[t-tau]
// respecting seq_id boundaries!
__global__ void k_t4_causal_ctx(const float* X, const int* seq_id, float* X_ctx, int T, int dim, float decay) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    int sid = seq_id[t];
    float acc = 0.0f, wsum = 0.0f, w = 1.0f;
    for (int tau = 1; tau <= 16; ++tau) {
        int j = t - tau;
        if (j < 0 || seq_id[j] != sid) break;
        acc += w * X[size_t(j) * dim + d];
        wsum += w;
        w *= decay;
    }
    X_ctx[i] = (wsum > 1e-6f) ? (acc / wsum) : X[i];
}

// Masked MSE & cosine statistics between pred[N, D] and tgt[N, D]
__global__ void k_t4_mse_cos_masked(
    const float* pred, const float* tgt, const int* valid,
    double* out_se, double* out_dot, double* out_pn2, double* out_tn2, int* out_n, int N
) {
    double se = 0.0, dt = 0.0, pn = 0.0, tn = 0.0;
    size_t tot = size_t(N) * D;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += size_t(gridDim.x) * blockDim.x) {
        int t = int(i / D);
        if (valid && !valid[t]) continue;
        double pv = double(pred[i]), tv = double(tgt[i]), df = pv - tv;
        se += df * df; dt += pv * tv; pn += pv * pv; tn += tv * tv;
    }
    __shared__ double sse[256], sdt[256], spn[256], stn[256];
    int tid = threadIdx.x;
    sse[tid] = se; sdt[tid] = dt; spn[tid] = pn; stn[tid] = tn;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sse[tid] += sse[tid + s]; sdt[tid] += sdt[tid + s];
            spn[tid] += spn[tid + s]; stn[tid] += stn[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_se, sse[0]); atomicAdd(out_dot, sdt[0]);
        atomicAdd(out_pn2, spn[0]); atomicAdd(out_tn2, stn[0]);
    }
    if (blockIdx.x == 0 && out_n) {
        int cnt = 0;
        for (int t = tid; t < N; t += blockDim.x) if (!valid || valid[t]) cnt++;
        __shared__ int sc[256]; sc[tid] = cnt; __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) sc[tid] += sc[tid + s]; __syncthreads(); }
        if (tid == 0) atomicAdd(out_n, sc[0]);
    }
}

// Per-channel ridge stats: y[t,d] ~ w[d] * u[t,d] + x[t,d] (for w_up_inj!)
__global__ void k_t4_inj_stats(
    const float* x_bot, const float* h_up, const float* tgt, const int* pos, const int* valid,
    double* out_num, double* out_den, int T
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    double num = 0.0, den = 0.0;
    for (int t = 0; t < T; ++t) {
        if (valid && !valid[t]) continue;
        if (pos[t] < CHUNK_S) continue;
        int cp = (t / CHUNK_S) - 1;
        double u = double(h_up[size_t(cp) * D + d]);
        double r = double(tgt[size_t(t) * D + d] - x_bot[size_t(t) * D + d]);
        num += u * r;
        den += u * u;
    }
    atomicAdd(&out_num[d], num);
    atomicAdd(&out_den[d], den);
}

// Exact chunk-pooled teacher target over valid tokens
__global__ void k_t4_chunk_pool_masked(const float* H, const int* valid, float* H_up, int* valid_up, int T_up) {
    int c = blockIdx.x; if (c >= T_up) return;
    int cnt = 0;
    for (int s = 0; s < CHUNK_S; ++s) if (!valid || valid[c * CHUNK_S + s]) cnt++;
    if (threadIdx.x == 0 && valid_up) valid_up[c] = (cnt > 0) ? 1 : 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < CHUNK_S; ++s) {
            int t = c * CHUNK_S + s;
            if (!valid || valid[t]) acc += H[size_t(t) * D + d];
        }
        H_up[size_t(c) * D + d] = (cnt > 0) ? (acc / float(cnt)) : 0.0f;
    }
}

// Exact 9x9 Sobolev-regularized S^3 harmonic normal equation accumulator!
// Shared memory ONLY -> 0 bytes stack frame, 0 spills!
// Launch: grid = (T, H_S3), block = 64
__global__ void k_t4_accum_s3_harmonic_9x9(
    const uint8_t* qi, const float* qg, const uint8_t* ki, const float* kg,
    const float* V, const float* y_star, const int* seq_id, const int* valid,
    float* G9, float* b9, int T
) {
    int t = blockIdx.x, h = blockIdx.y;
    if (t >= T || h >= H_S3) return;
    if (valid && !valid[t]) return;
    int tid = threadIdx.x;
    int sid = seq_id[t];
    int j0 = t - S3_WIN + 1; if (j0 < 0) j0 = 0;
    int len = t - j0 + 1;

    __shared__ float s_y[HD];
    __shared__ float s_ynorm;
    __shared__ float s_phi[S3_WIN][9];
    __shared__ float s_psi[S3_WIN][9];
    __shared__ float s_st[S3_WIN];
    __shared__ uint8_t s_act[S3_WIN];

    int col0 = h * HD;
    if (tid < HD) s_y[tid] = y_star[size_t(t) * R_ATTN + col0 + tid];
    __syncthreads();
    if (tid == 0) {
        float yn2 = 0.0f;
        for (int d = 0; d < HD; ++d) yn2 += s_y[d] * s_y[d];
        s_ynorm = sqrtf(yn2 + 1e-12f);
    }
    __syncthreads();

    if (tid < len) {
        int j = j0 + tid;
        if (seq_id[j] == sid) {
            const uint8_t* qb = qi + (size_t(t) * H_S3 + h) * NB_H;
            const float* qgb = qg + (size_t(t) * H_S3 + h) * NB_H;
            const uint8_t* kb = ki + (size_t(j) * H_S3 + h) * NB_H;
            const float* kgb = kg + (size_t(j) * H_S3 + h) * NB_H;
            for (int m = 0; m < 9; ++m) s_phi[tid][m] = 0.0f;
            for (int b = 0; b < NB_H; ++b) {
                int cls = c_2i_rel[qb[b]][kb[b]];
                s_phi[tid][cls] += qgb[b] * kgb[b];
            }
            for (int l = 0; l < 9; ++l) {
                float p = 0.0f;
                for (int m = 0; m < 9; ++m) p += c_chi_s3[l][m] * s_phi[tid][m];
                s_psi[tid][l] = p;
            }
            float dot = 0.0f, vn2 = 0.0f;
            const float* vj = V + size_t(j) * R_ATTN + col0;
            for (int d = 0; d < HD; ++d) {
                float vv = vj[d];
                dot += s_y[d] * vv;
                vn2 += vv * vv;
            }
            float cs = dot / (s_ynorm * sqrtf(vn2 + 1e-12f) + 1e-6f);
            float a = (cs > 0.0f) ? cs : 0.0f;
            s_st[tid] = sqrtf(a);
            s_act[tid] = 1u;
        } else {
            s_act[tid] = 0u;
        }
    } else {
        s_act[tid] = 0u;
    }
    __syncthreads();

    float* gh = G9 + h * 81;
    for (int idx = tid; idx < 81; idx += 64) {
        int r = idx / 9, c = idx - r * 9;
        float acc = 0.0f;
        for (int i = 0; i < len; ++i) {
            if (s_act[i]) acc += s_psi[i][r] * s_psi[i][c];
        }
        if (acc != 0.0f) atomicAdd(&gh[idx], acc);
    }
    if (tid < 9) {
        float acc = 0.0f;
        for (int i = 0; i < len; ++i) {
            if (s_act[i]) acc += s_psi[i][tid] * s_st[i];
        }
        if (acc != 0.0f) atomicAdd(&b9[h * 9 + tid], acc);
    }
}

// Fast batched GPU 32x32 Cholesky solve for ALL 14,400 experts (0 stack, 0 spills)
__global__ void k_t4_batched_chol32(
    const float* A_all, const float* b_all, float* x_out, int n_exp, float rel_reg, float abs_reg
) {
    int e = blockIdx.x, tid = threadIdx.x;
    if (e >= n_exp || tid >= R_E) return;
    __shared__ float L[R_E][R_E + 1];
    __shared__ float rhs[R_E];
    const float* Ae = A_all + size_t(e) * R_E * R_E;
    for (int r = 0; r < R_E; ++r) L[r][tid] = Ae[r * R_E + tid];
    rhs[tid] = b_all[size_t(e) * R_E + tid];
    __syncwarp();
    float tr = L[tid][tid];
    for (int off = 16; off > 0; off >>= 1) tr += __shfl_xor_sync(0xffffffff, tr, off);
    L[tid][tid] += rel_reg * (tr / float(R_E)) + abs_reg;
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

// Serving-matched activation quantizers (exact match to TG1-B qi_quant_act)
__global__ void k_t4_quant_act_deq(const float* X, float* Xq, int rows, int cols, int max_q, float rms_mult) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float* xqr = Xq + size_t(r) * cols;
    __shared__ float sm[256];
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) { float v = xr[c]; s2 += v * v; }
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(cols) + 1e-12f);
    float inv_step = rms_mult / rms, step = rms / rms_mult, mq = float(max_q);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        xqr[c] = fmaxf(-mq, fminf(mq, nearbyintf(xr[c] * inv_step))) * step;
}
__global__ void k_t4_quant_act_split_pk(const float* Z, float* Zq, int N, int max_q, float rms_mult) {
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
    float inv_step = rms_mult / rms, step = rms / rms_mult, mq = float(max_q);
    if (tid < R_PK2) xqr[tid] = fmaxf(-mq, fminf(mq, nearbyintf(v * inv_step))) * step;
}
static inline int normalize_act_qat(int a) {
    if (a == 1 || a == 4) return 4;
    if (a == 2 || a == 5) return 5;
    return 0;
}
static const float* maybe_qact(const float* X, float* Xq, int rows, int cols, int act_qat) {
    int q = normalize_act_qat(act_qat);
    if (q == 4) { k_t4_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 7, 3.0f); return Xq; }
    if (q == 5) { k_t4_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 15, 5.0f); return Xq; }
    return X;
}
static const float* maybe_qact_pk(const float* Z, float* Zq, int N, int act_qat) {
    int q = normalize_act_qat(act_qat);
    if (q == 4) { k_t4_quant_act_split_pk<<<dim3(N, 2), 64>>>(Z, Zq, N, 7, 3.0f); return Zq; }
    if (q == 5) { k_t4_quant_act_split_pk<<<dim3(N, 2), 64>>>(Z, Zq, N, 15, 5.0f); return Zq; }
    return Z;
}

// Accumulators for 2I x 2I expert bank (U, V, alpha)
__global__ void k_t4_accum_mu(
    const float* xn, const float* dz_sk, const int* idx_i, const float* slot_w,
    const int* valid, float* M_u, int N
) {
    int t = blockIdx.x, k = blockIdx.y;
    if (t >= N || k >= K_MOE) return;
    if (valid && !valid[t]) return;
    int slot = t * K_MOE + k, bi = idx_i[slot];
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
__global__ void k_t4_accum_v_stats(
    const float* xn_q, const float* U, const float* alpha, const float* tgt,
    const int* idx_i, const int* idx_j, const float* slot_w, const int* valid,
    float* G_v, float* Y_v, int* cnt_bj, int use_alpha, int N
) {
    int t = blockIdx.x, k = blockIdx.y;
    if (t >= N || k >= K_MOE) return;
    if (valid && !valid[t]) return;
    int tid = threadIdx.x, slot = t * K_MOE + k;
    int bi = idx_i[slot], bj = idx_j[slot], eid = bi * N_2I + bj;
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
    float* gv = G_v + size_t(bj) * R_E * R_E;
    for (int idx = tid; idx < R_E * R_E; idx += 256) {
        float val = sf[idx >> 5] * sf[idx & 31];
        if (val != 0.0f) atomicAdd(&gv[idx], val);
    }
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
__global__ void k_t4_compute_gram_v(const float* V, float* Gram_V) {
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
__global__ void k_t4_accum_alpha_stats(
    const float* xn_q, const float* U, const float* V, const float* Gram_V,
    const float* tgt, const int* idx_i, const int* idx_j, const float* slot_w,
    const int* valid, float* A_al, float* b_al, int* cnt_eid, int N
) {
    int t = blockIdx.x, k = blockIdx.y;
    if (t >= N || k >= K_MOE) return;
    if (valid && !valid[t]) return;
    int tid = threadIdx.x, slot = t * K_MOE + k;
    int bi = idx_i[slot], bj = idx_j[slot], eid = bi * N_2I + bj;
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
    if (sub == 0) sf[r] = wk * ((acc_u > 0.0f) ? (acc_u * acc_u) : 0.0f);
    __syncthreads();
    if (tid == 0 && cnt_eid) atomicAdd(&cnt_eid[eid], 1);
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
    const float* gv = Gram_V + size_t(bj) * R_E * R_E;
    float* ae = A_al + size_t(eid) * R_E * R_E;
    for (int idx = tid; idx < R_E * R_E; idx += 256) {
        float val = sf[idx >> 5] * sf[idx & 31] * gv[idx];
        if (val != 0.0f) atomicAdd(&ae[idx], val);
    }
}
__global__ void k_t4_dot2_masked(
    const float* dy, const float* dh, const int* valid, double* out_num, double* out_den, int N
) {
    double an = 0.0, ad = 0.0;
    size_t tot = size_t(N) * D;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += size_t(gridDim.x) * blockDim.x) {
        if (valid && !valid[int(i / D)]) continue;
        double yv = double(dy[i]), hv = double(dh[i]);
        an += yv * hv; ad += yv * yv;
    }
    __shared__ double sn[256], sd[256];
    sn[threadIdx.x] = an; sd[threadIdx.x] = ad; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) { sn[threadIdx.x] += sn[threadIdx.x + s]; sd[threadIdx.x] += sd[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(out_num, sn[0]); atomicAdd(out_den, sd[0]); }
}

// Gauss-Newton readout polish kernels (zero backprop)
__global__ void k_t4_target_diff_ce(
    float* logits, const int* tgt, const int* valid,
    double* d_loss_sum, int* d_nvalid, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    float* lr = logits + size_t(t) * V32;
    if (!valid[t]) { for (int v = threadIdx.x; v < V32; v += blockDim.x) lr[v] = 0.0f; return; }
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
    if (threadIdx.x == 0) {
        double ce = double(lse) - double(lr[tgt[t]]);
        if (d_loss_sum) atomicAdd(d_loss_sum, ce);
        if (d_nvalid) atomicAdd(d_nvalid, 1);
    }
    __syncthreads();
    for (int v = threadIdx.x; v < V32; v += blockDim.x) lr[v] = -expf(lr[v] - lse);
    __syncthreads();
    if (threadIdx.x == 0) lr[tgt[t]] += 1.0f;
}
__global__ void k_t4_scale_dh_to_raw(
    const float* dh_f, const float* h_raw, const float* ln_out, const float* sc_out,
    const int* valid, float* dh_raw, float scale, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    float* out = dh_raw + size_t(t) * D;
    if (valid && !valid[t]) { for (int d = threadIdx.x; d < D; d += blockDim.x) out[d] = 0.0f; return; }
    const float* hr = h_raw + size_t(t) * D;
    __shared__ float sm[256];
    float s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s2 += hr[d] * hr[d];
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(D) + RMS_EPS);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float gain = ln_out[d] * sc_out[d], ag = fabsf(gain);
        float inv_g = (ag > 0.1f) ? (gain / (gain * gain)) : ((gain >= 0.0f) ? 10.0f : -10.0f);
        out[d] = fmaxf(-50.0f * rms, fminf(50.0f * rms, dh_f[size_t(t) * D + d] * rms * inv_g * scale));
    }
}
__global__ void k_t4_affine_stats(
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

// Capacity audit: fused native E8/BW16 MoE forward (copies TG0-B2 v2 verified math!)
__device__ __forceinline__ void d_t4_smem_fwht(float* sm, const float* signs, int K, int tid, int bdim) {
    for (int i = tid; i < K; i += bdim) sm[i] *= signs[i];
    __syncthreads();
    int half = K >> 1;
    for (int len = 1; len < K; len <<= 1) {
        for (int idx = tid; idx < half; idx += bdim) {
            int blk = idx / len, off = idx - blk * len, i0 = blk * (len << 1) + off, i1 = i0 + len;
            float a = sm[i0], b = sm[i1];
            sm[i0] = a + b; sm[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf(float(K));
    for (int i = tid; i < K; i += bdim) sm[i] *= inv;
    __syncthreads();
}
__device__ __forceinline__ float d_t4_dot_e8_row(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9; float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16; memcpy(&f16, gp + 64, 2);
        float sc = d_decode_f16_pos(f16), acc = 0.0f;
        const float* xg = sx + (g << 9);
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]]; const float* xb = xg + (b << 3);
            acc += xb[0]*float(cv[0]) + xb[1]*float(cv[1]) + xb[2]*float(cv[2]) + xb[3]*float(cv[3])
                 + xb[4]*float(cv[4]) + xb[5]*float(cv[5]) + xb[6]*float(cv[6]) + xb[7]*float(cv[7]);
        }
        total += sc * acc;
    }
    return total;
}
__device__ __forceinline__ float d_t4_dot_bw16_row(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9; float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50;
        uint16_t f16; memcpy(&f16, gp + 48, 2);
        float sc = d_decode_f16_pos(f16), acc = 0.0f;
        const float* xg = sx + (g << 9);
        for (int p = 0; p < 16; ++p) {
            const uint8_t* bp = gp + p * 3;
            int c0 = bp[0] | ((bp[1] & 0x0F) << 8);
            int c1 = ((bp[1] >> 4) & 0x0F) | (bp[2] << 4);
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
__global__ void k_t4_native_moe_accum(
    const uint8_t* layer_blob, int kind, uint64_t exp_stride, uint64_t gate_stride,
    const float* X_fwht, const int* top_eid, const float* top_w, int K_top,
    const float* s512, const float* s2048, float* Y_fwht, int T
) {
    int t = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    if (t >= T || slot >= K_top) return;
    int eid = top_eid[t * K_top + slot];
    float sw = top_w[t * K_top + slot];
    __shared__ float sx[D];
    __shared__ float sh[FF_EXP];
    const float* xr = X_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) sx[i] = xr[i];
    __syncthreads();
    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    size_t row_d = size_t(D / 512) * gb;
    const uint8_t* ep = layer_blob + size_t(eid) * exp_stride;
    for (int pass = 0; pass < 2; ++pass) {
        int j = tid + pass * 256;
        float gv = (kind == KIND_E8_240_G512) ? d_t4_dot_e8_row(ep + size_t(j) * row_d, sx, D) : d_t4_dot_bw16_row(ep + size_t(j) * row_d, sx, D);
        float uv = (kind == KIND_E8_240_G512) ? d_t4_dot_e8_row(ep + gate_stride + size_t(j) * row_d, sx, D) : d_t4_dot_bw16_row(ep + gate_stride + size_t(j) * row_d, sx, D);
        float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
        sh[j] = gv * sig * uv;
    }
    __syncthreads();
    d_t4_smem_fwht(sh, s512, FF_EXP, tid, 256);
    for (int pass = 0; pass < 8; ++pass) {
        int r = tid + pass * 256;
        sx[r] = (kind == KIND_E8_240_G512) ? d_t4_dot_e8_row(ep + 2 * gate_stride + size_t(r) * gb, sh, FF_EXP)
                                            : d_t4_dot_bw16_row(ep + 2 * gate_stride + size_t(r) * gb, sh, FF_EXP);
    }
    __syncthreads();
    d_t4_smem_fwht(sx, s2048, D, tid, 256);
    float* yr = Y_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) atomicAdd(&yr[i], sx[i] * sw);
}
__global__ void k_t4_router_topk(const float* logits, int* out_eid, float* out_w, int T, int NE, int K_top) {
    int t = blockIdx.x; if (t >= T) return;
    const float* r = logits + size_t(t) * NE;
    __shared__ int ids[8];
    __shared__ float vs[8];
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
        out_eid[t * K_top + k] = ids[k];
        out_w[t * K_top + k] = (K_top == 1) ? 1.0f : (expf(vs[k] - mx) / fmaxf(se, 1e-20f));
    }
}

// -----------------------------------------------------------------------------
// Precomputed Readout Gauss-Newton Target Operator (for final guarded polish)
// -----------------------------------------------------------------------------
struct ReadoutTargetOp {
    float* d_Hz_inv = nullptr;
    float* d_P_pinv_t = nullptr;
    float* d_sketch = nullptr;

    void build(const FrozenAssets& fa, cublasHandle_t cub) {
        printf("[T4] Building Readout Gauss-Newton operator (H_z^-1, P_ro^+, Omega)...\n");
        float* d_G = nullptr;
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
        double max_res = 0.0, norm_y = 0.0;
        for (int i = 0; i < RO_DIM; ++i) {
            for (int j = 0; j < 8; ++j) {
                double s = 0.0;
                for (int k = 0; k < RO_DIM; ++k)
                    s += (hG[size_t(i)*RO_DIM + k] + (i == k ? mu_z : 0.0)) * hInv[size_t(k)*RO_DIM + j];
                double df = s - hI[size_t(i)*RO_DIM + j];
                max_res += df * df; norm_y += hI[size_t(i)*RO_DIM + j] * hI[size_t(i)*RO_DIM + j];
            }
        }
        double rel_host = std::sqrt(max_res / std::max(1e-30, norm_y));
        printf("  [SELF-CHECK] host double Cholesky (512x512 H_z^-1): rel_res=%.3e\n", rel_host);
        if (rel_host > 1e-12) throw std::runtime_error("host Cholesky self-check > 1e-12");
        std::vector<float> hInv_f(hInv.size());
        for (size_t i = 0; i < hInv.size(); ++i) hInv_f[i] = float(hInv[i]);
        CK(cudaMalloc(&d_Hz_inv, hInv_f.size() * 4));
        CK(cudaMemcpy(d_Hz_inv, hInv_f.data(), hInv_f.size() * 4, cudaMemcpyHostToDevice));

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

        // Self-check GPU batched chol32
        {
            std::vector<float> tA(R_E * R_E, 0.0f), tb(R_E, 0.0f), tx(R_E, 0.0f);
            for (int i = 0; i < R_E; ++i) {
                tb[i] = float((i % 7) - 3) * 0.25f + 0.1f;
                for (int j = 0; j < R_E; ++j)
                    tA[i * R_E + j] = (i == j) ? 4.0f : 0.15f / (1.0f + float(std::abs(i - j)));
            }
            float *dA, *db, *dx;
            CK(cudaMalloc(&dA, R_E*R_E*4)); CK(cudaMalloc(&db, R_E*4)); CK(cudaMalloc(&dx, R_E*4));
            CK(cudaMemcpy(dA, tA.data(), R_E*R_E*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(db, tb.data(), R_E*4, cudaMemcpyHostToDevice));
            k_t4_batched_chol32<<<1, 32>>>(dA, db, dx, 1, 0.0f, 0.0f);
            CK(cudaMemcpy(tx.data(), dx, R_E*4, cudaMemcpyDeviceToHost));
            double re = 0.0, rb = 0.0;
            for (int i = 0; i < R_E; ++i) {
                double s = 0.0; for (int j = 0; j < R_E; ++j) s += double(tA[i*R_E+j]) * double(tx[j]);
                double df = s - double(tb[i]); re += df * df; rb += double(tb[i]) * double(tb[i]);
            }
            double rel_gpu = std::sqrt(re / std::max(1e-30, rb));
            printf("  [SELF-CHECK] GPU batched chol32: rel_res=%.3e\n", rel_gpu);
            if (rel_gpu > 1e-5) throw std::runtime_error("GPU chol32 self-check > 1e-5");
            cudaFree(dA); cudaFree(db); cudaFree(dx);
        }

        // Fixed orthogonal sketch [512, 32]
        std::vector<float> sk(size_t(RO_DIM) * R_E);
        uint64_t rng = 0x74412026ULL;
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
// Forward Workspace (peak VRAM ~3.2 GiB at B=16, S=512, T=8192)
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
struct T4WS {
    int max_T = 0, max_Tup = 0;
    float *emb = nullptr, *h_up_pool = nullptr, *h_up_cur[N_UP_M + 1] = {}, *h_inj = nullptr;
    float *h_norm = nullptr, *ir_out = nullptr, *h_final = nullptr, *hc = nullptr, *Z = nullptr, *logits = nullptr;
    float *act_q = nullptr, *gz = nullptr, *dz = nullptr, *dz_sk = nullptr, *dh_f = nullptr, *dh_raw = nullptr;
    float *tmp_d = nullptr, *tmp_d2 = nullptr;
    double *d_loss = nullptr, *d_num = nullptr, *d_den = nullptr, *d_se = nullptr, *d_dot = nullptr, *d_pn = nullptr, *d_tn = nullptr;
    int *d_nv = nullptr, *d_valid_up = nullptr;
    FwdBA ba;
    FwdMA ma;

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
        CK(cudaMalloc(&tmp_d, size_t(T)*D*4)); CK(cudaMalloc(&tmp_d2, size_t(T)*D*4));
        CK(cudaMalloc(&d_loss, 8)); CK(cudaMalloc(&d_num, 8)); CK(cudaMalloc(&d_den, 8));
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
    for (auto& p : M.all_p)
        if (p.is_q) k_quant_1p_rows_deq<<<p.rows, 256>>>(p.w, p.wq, p.rows, p.cols);
}
static inline const float* w_cached(const ParamT* p, bool use_1p) {
    return (use_1p && p->is_q) ? p->wq : p->w;
}

static void fwd_attn_qact(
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
}

static void fwd_block_qact(
    cublasHandle_t cub, const BlockParams& bp, FwdBA& ba, float* act_q,
    const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    bool use_1p, int act_qat, int l_max = 8, bool use_rotor = true
) {
    fwd_attn_qact(cub, bp, ba, act_q, d_in, T, d_soff, d_slen, d_sid, n_seqs, use_1p, act_qat, l_max, use_rotor);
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
    float* zq_ptr = ma.z;
    if (normalize_act_qat(act_qat) > 0) {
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
    cublasHandle_t cub, const TG1Model& M, const FrozenAssets& fa, T4WS& W,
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

static void fwd_upper_cl06_step(
    const TG1Model& M, T4WS& W, const SeqMeta& sm, int m, const float* d_in_up,
    bool use_1p, int act_qat, bool use_cl06_dyn, float* d_out_pre_moe
) {
    int T_up = sm.T_up;
    if (use_cl06_dyn) {
        const float* huq = maybe_qact(d_in_up, W.act_q, T_up, D, act_qat);
        gemm_f32(M.cub, huq, w_cached(M.clr[m].W_cl, use_1p), W.ba.cl_logits, T_up, N_CL, D);
        k_cl06_route_fwd<<<T_up, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_up, 0);
        k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(d_in_up, W.ba.cl_f, W.ba.x_in_cl, T_up, D, 0);
    } else {
        k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(d_in_up, W.ba.x_in_cl, T_up, D, M.static_frames[m]);
    }
    fwd_block_qact(M.cub, M.blk[1 + (m & 1)], W.ba, W.act_q, W.ba.x_in_cl, T_up,
                   sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, use_1p, act_qat);
    if (use_cl06_dyn) {
        k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba.out, W.ba.cl_f, W.ba.y_blk_unrot, T_up, D, 1);
        k_cl06_blend_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(d_in_up, W.ba.y_blk_unrot, W.ba.cl_g, d_out_pre_moe, T_up, D);
    } else {
        k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba.out, d_out_pre_moe, T_up, D, M.static_inv[m]);
    }
}

static void fwd_full_to_top(
    const TG1Model& M, const FrozenAssets& fa, T4WS& W, const SeqMeta& sm,
    const int* d_toks, bool use_1p, int act_qat, float* out_h_raw, int expected_T = -1,
    bool use_cl06_dyn = true
) {
    int T = sm.T, T_up = sm.T_up;
    if (expected_T > 0 && T != expected_T) {
        fprintf(stderr, "FATAL: fwd_full_to_top sm.T=%d != expected_T=%d\n", T, expected_T);
        std::exit(2);
    }
    k_embed_gather_f32<<<(size_t(T)*D + 255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, T, D);
    fwd_block_qact(M.cub, M.blk[0], W.ba, W.act_q, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, use_1p, act_qat);
    CK(cudaMemcpy(W.tmp_d, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    k_chunk_pool_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.tmp_d, W.h_up_pool, T_up, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < N_UP_M; ++m) {
        fwd_upper_cl06_step(M, W, sm, m, W.h_up_cur[m], use_1p, act_qat, use_cl06_dyn, W.ma.pre_moe);
        fwd_moe_qact(M.cub, M.moe[m], W.ma, W.act_q, W.ma.pre_moe, T_up, use_1p, act_qat);
        CK(cudaMemcpy(W.h_up_cur[m + 1], W.ma.out, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    }
    k_causal_inject_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, use_1p, act_qat);
    CK(cudaMemcpy(W.tmp_d2, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T, use_1p, act_qat);
    fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.ma.out, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, use_1p, act_qat);
    CK(cudaMemcpy(out_h_raw, W.ba.out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
}

struct MseCos { double mse = 0, cos = 0; int n = 0; };
static MseCos measure_mse_cos(T4WS& W, const float* pred, const float* tgt, const int* d_valid, int N) {
    CK(cudaMemset(W.d_se, 0, 8)); CK(cudaMemset(W.d_dot, 0, 8));
    CK(cudaMemset(W.d_pn, 0, 8)); CK(cudaMemset(W.d_tn, 0, 8)); CK(cudaMemset(W.d_nv, 0, 4));
    k_t4_mse_cos_masked<<<128, 256>>>(pred, tgt, d_valid, W.d_se, W.d_dot, W.d_pn, W.d_tn, W.d_nv, N);
    double se=0, dt=0, pn=0, tn=0; int n=0;
    CK(cudaMemcpy(&se, W.d_se, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&dt, W.d_dot, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&pn, W.d_pn, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&tn, W.d_tn, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&n,  W.d_nv, 4, cudaMemcpyDeviceToHost));
    MseCos r; r.n = n;
    r.mse = (n > 0) ? (se / double(size_t(n) * D)) : 0.0;
    r.cos = (pn > 1e-30 && tn > 1e-30) ? (dt / std::sqrt(pn * tn)) : 0.0;
    return r;
}

// -----------------------------------------------------------------------------
// Val Evaluation (strictly read-only, local SeqMeta so caller sm NEVER mutated!)
// -----------------------------------------------------------------------------
struct T4Val { double dense_2p = 0, pq_hyb = 0, top1 = 0, top5 = 0, top1_rec = 0, h40_mse = 0, h40_cos = 0; };
static T4Val eval_h_through_tga3(
    cublasHandle_t cub, const FrozenAssets& fa, T4WS& W,
    const float* d_h_final_all, const int* tgts, const int* valids, int N_rows, bool is_raw_emb = false
) {
    (void)is_raw_emb;
    double sd = 0, sh = 0; int n1 = 0, n5 = 0, rec = 0, tot = 0;
    int ms = 512;
    float *d_Tf, *d_zb, *d_tb, *d_lsc, *d_s1; int8_t* d_Ti8;
    CK(cudaMalloc(&d_Tf, size_t(ms)*PQ_B*PQ_K*4));
    CK(cudaMalloc(&d_zb, size_t(ms)*PQ_SUB*4)); CK(cudaMalloc(&d_tb, size_t(ms)*PQ_K*4));
    CK(cudaMalloc(&d_Ti8, size_t(ms)*PQ_B*PQ_K)); CK(cudaMalloc(&d_lsc, ms*4));
    CK(cudaMalloc(&d_s1, size_t(ms)*V32*4));
    std::vector<int> idx(V32); std::vector<float> hyb(V32);
    for (int off = 0; off < N_rows; off += ms) {
        int nr = std::min(ms, N_rows - off);
        k_sub_vec_rows<<<(size_t(nr)*D + 255)/256, 256>>>(d_h_final_all + size_t(off)*D, fa.d_hbar, W.hc, nr, D);
        const float* hcq = maybe_qact(W.hc, W.act_q, nr, D, 4); // exact TG0-B1 INT4 readout check
        gemm_f32(cub, hcq, fa.d_P_ro_2p, W.Z, nr, RO_DIM, D);
        const float* zq = maybe_qact(W.Z, W.act_q, nr, RO_DIM, 4);
        gemm_f32(cub, zq, fa.d_W_ro_2p, W.logits, nr, V32, RO_DIM);
        k_add_vec_rows<<<(size_t(nr)*V32 + 255)/256, 256>>>(W.logits, fa.d_bvocab, nr, V32);
        for (int b = 0; b < PQ_B; ++b) {
            k_extract_sub<<<(size_t(nr)*PQ_SUB + 255)/256, 256>>>(zq, d_zb, nr, RO_DIM, b*PQ_SUB, PQ_SUB);
            gemm_f32(cub, d_zb, fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, nr, PQ_K, PQ_SUB);
            CK(cudaMemcpy2D(d_Tf + b*PQ_K, size_t(PQ_B)*PQ_K*4, d_tb, size_t(PQ_K)*4, size_t(PQ_K)*4, nr, cudaMemcpyDeviceToDevice));
        }
        k_quant_lut_i8<<<nr, 256>>>(d_Tf, d_Ti8, d_lsc, nr, PQ_B * PQ_K);
        k_pq_score_all<<<dim3(V32/256, nr), 256>>>(d_Ti8, d_lsc, fa.d_codes, fa.d_bvocab, d_s1, nr, V32, PQ_B, PQ_K);
        std::vector<float> h_lg(size_t(nr)*V32), h_s1(size_t(nr)*V32);
        CK(cudaMemcpy(h_lg.data(), W.logits, size_t(nr)*V32*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s1.data(), d_s1, size_t(nr)*V32*4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < nr; ++r) {
            if (!valids[off + r]) continue;
            const float* qr = h_lg.data() + size_t(r)*V32;
            const float* sr = h_s1.data() + size_t(r)*V32;
            int tgt = tgts[off + r];
            float mx = -1e30f; int bi = 0;
            for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
            double se = 0.0; float tv = qr[tgt]; int gt = 0;
            for (int v = 0; v < V32; ++v) { se += std::exp(double(qr[v] - mx)); if (qr[v] > tv) gt++; }
            sd += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (bi == tgt) n1++; if (gt < 5) n5++;
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b) { return sr[a] > sr[b]; });
            bool in_m = false;
            std::memcpy(hyb.data(), sr, size_t(V32) * 4);
            for (int i = 0; i < PQ_M; ++i) { hyb[idx[i]] = qr[idx[i]]; if (idx[i] == bi) in_m = true; }
            if (in_m) rec++;
            float hmx = -1e30f; for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0.0; for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v] - hmx));
            sh += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
            tot++;
        }
    }
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1);
    return {sd/tot, sh/tot, 100.0*n1/tot, 100.0*n5/tot, 100.0*rec/tot, 0.0, 0.0};
}

static T4Val eval_t4_val(
    const TG1Model& M, const FrozenAssets& fa, T4WS& W, const TrajSet& val_tr,
    int act_qat, bool use_1p = true, bool use_cl06_dyn = true
) {
    double sd = 0, sh = 0, se_tot = 0, dot_tot = 0, pn_tot = 0, tn_tot = 0;
    int n1 = 0, n5 = 0, rec = 0, tot = 0;
    int ms = MAX_SEQ;
    SeqMeta sm_ev; sm_ev.alloc_max(ms, 1);
    float *d_Tf, *d_zb, *d_tb, *d_lsc, *d_s1, *d_hr, *d_h40; __half* d_h16;
    int8_t* d_Ti8; int* d_toks;
    CK(cudaMalloc(&d_Tf, size_t(ms)*PQ_B*PQ_K*4));
    CK(cudaMalloc(&d_zb, size_t(ms)*PQ_SUB*4)); CK(cudaMalloc(&d_tb, size_t(ms)*PQ_K*4));
    CK(cudaMalloc(&d_Ti8, size_t(ms)*PQ_B*PQ_K)); CK(cudaMalloc(&d_lsc, ms*4));
    CK(cudaMalloc(&d_s1, size_t(ms)*V32*4)); CK(cudaMalloc(&d_hr, size_t(ms)*D*4));
    CK(cudaMalloc(&d_h40, size_t(ms)*D*4)); CK(cudaMalloc(&d_h16, size_t(ms)*D*2));
    CK(cudaMalloc(&d_toks, ms * 4));
    std::vector<int> idx(V32); std::vector<float> hyb(V32);
    for (uint32_t s = 0; s < val_tr.hdr.n_seqs; ++s) {
        int off = val_tr.seq_off[s], len = val_tr.seq_len[s];
        CK(cudaMemcpy(d_toks, val_tr.toks.data() + off, size_t(len)*4, cudaMemcpyHostToDevice));
        sm_ev.upload({0}, {len}, len);
        fwd_full_to_top(M, fa, W, sm_ev, d_toks, use_1p, act_qat, d_hr, len, use_cl06_dyn);
        fwd_readout_qact(M.cub, M, fa, W, d_hr, len, act_qat);
        CK(cudaMemcpy(d_h16, val_tr.bound_ptr(N_BOUND - 1, off), size_t(len)*D*2, cudaMemcpyHostToDevice));
        k_t4_f16_to_f32<<<(size_t(len)*D + 255)/256, 256>>>(d_h16, d_h40, size_t(len)*D);
        std::vector<float> h_fin(size_t(len)*D), h_t40(size_t(len)*D);
        CK(cudaMemcpy(h_fin.data(), W.h_final, h_fin.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_t40.data(), d_h40, h_t40.size()*4, cudaMemcpyDeviceToHost));

        for (int b = 0; b < PQ_B; ++b) {
            k_extract_sub<<<(size_t(len)*PQ_SUB + 255)/256, 256>>>(W.Z, d_zb, len, RO_DIM, b*PQ_SUB, PQ_SUB);
            gemm_f32(M.cub, d_zb, fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, len, PQ_K, PQ_SUB);
            CK(cudaMemcpy2D(d_Tf + b*PQ_K, size_t(PQ_B)*PQ_K*4, d_tb, size_t(PQ_K)*4, size_t(PQ_K)*4, len, cudaMemcpyDeviceToDevice));
        }
        k_quant_lut_i8<<<len, 256>>>(d_Tf, d_Ti8, d_lsc, len, PQ_B * PQ_K);
        k_pq_score_all<<<dim3(V32/256, len), 256>>>(d_Ti8, d_lsc, fa.d_codes, fa.d_bvocab, d_s1, len, V32, PQ_B, PQ_K);
        std::vector<float> h_lg(size_t(len)*V32), h_s1(size_t(len)*V32);
        CK(cudaMemcpy(h_lg.data(), W.logits, size_t(len)*V32*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s1.data(), d_s1, size_t(len)*V32*4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < len; ++r) {
            if (!val_tr.valid[off + r]) continue;
            for (int d = 0; d < D; ++d) {
                double pv = h_fin[size_t(r)*D+d], tv = h_t40[size_t(r)*D+d], df = pv - tv;
                se_tot += df*df; dot_tot += pv*tv; pn_tot += pv*pv; tn_tot += tv*tv;
            }
            const float* qr = h_lg.data() + size_t(r)*V32;
            const float* sr = h_s1.data() + size_t(r)*V32;
            int tgt = val_tr.tgts[off + r];
            float mx = -1e30f; int bi = 0;
            for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
            double se = 0.0; float tv = qr[tgt]; int gt = 0;
            for (int v = 0; v < V32; ++v) { se += std::exp(double(qr[v] - mx)); if (qr[v] > tv) gt++; }
            sd += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (bi == tgt) n1++; if (gt < 5) n5++;
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b) { return sr[a] > sr[b]; });
            bool in_m = false;
            std::memcpy(hyb.data(), sr, size_t(V32) * 4);
            for (int i = 0; i < PQ_M; ++i) { hyb[idx[i]] = qr[idx[i]]; if (idx[i] == bi) in_m = true; }
            if (in_m) rec++;
            float hmx = -1e30f; for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0.0; for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v] - hmx));
            sh += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
            tot++;
        }
    }
    cudaFree(sm_ev.d_soff); cudaFree(sm_ev.d_slen); cudaFree(sm_ev.d_sid); cudaFree(sm_ev.d_pos);
    cudaFree(sm_ev.d_uoff); cudaFree(sm_ev.d_ulen); cudaFree(sm_ev.d_usid);
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1);
    cudaFree(d_hr); cudaFree(d_h40); cudaFree(d_h16); cudaFree(d_toks);
    double h_mse = se_tot / double(size_t(tot) * D);
    double h_cos = dot_tot / std::sqrt(std::max(1e-30, pn_tot * tn_tot));
    return {sd/tot, sh/tot, 100.0*n1/tot, 100.0*n5/tot, 100.0*rec/tot, h_mse, h_cos};
}

// -----------------------------------------------------------------------------
// Mode 1: --mode dump-traj (Fast 6-Boundary Qwen4-35B Trajectory Capture)
// -----------------------------------------------------------------------------
static std::vector<std::vector<int>> load_val_seqs(const std::string& data_path) {
    std::ifstream ifs(data_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open data: " + data_path);
    uint8_t hdr[64]; ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t total_tok = 0; std::memcpy(&total_tok, hdr + 8, 8);
    uint64_t offset = 654250223ULL;
    size_t read_n = size_t(std::min<uint64_t>(total_tok - offset, 8192ULL));
    ifs.seekg(int64_t(64 + offset * 2));
    std::vector<uint16_t> raw(read_n);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(read_n * 2));
    std::vector<std::vector<int>> seqs;
    size_t pos = 0, collected = 0;
    while (pos < raw.size() && collected < 4096) {
        while (pos < raw.size() && raw[pos] >= 32764) pos++;
        std::vector<int> s;
        while (pos < raw.size() && raw[pos] < 32764 && s.size() < MAX_SEQ) s.push_back(int(raw[pos++]));
        if (s.size() >= 32) { collected += s.size() - 1; seqs.push_back(std::move(s)); }
    }
    return seqs;
}

static std::vector<std::vector<int>> load_exact_seqs(const std::string& data_path, uint64_t offset, size_t n_seqs, size_t seq_len) {
    std::ifstream ifs(data_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open data: " + data_path);
    uint8_t hdr[64]; ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t total_tok = 0; std::memcpy(&total_tok, hdr + 8, 8);
    ifs.seekg(int64_t(64 + offset * 2));
    std::vector<std::vector<int>> seqs;
    seqs.reserve(n_seqs);
    std::vector<uint16_t> buf(seq_len * 4);
    size_t cur_tok = 0;
    std::vector<int> s; s.reserve(seq_len);
    while (seqs.size() < n_seqs && offset + cur_tok < total_tok) {
        size_t want = size_t(std::min<uint64_t>(buf.size(), total_tok - (offset + cur_tok)));
        ifs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(want * 2));
        cur_tok += want;
        for (size_t i = 0; i < want && seqs.size() < n_seqs; ++i) {
            if (buf[i] >= 32764) { s.clear(); continue; }
            s.push_back(int(buf[i]));
            if (s.size() == seq_len) { seqs.push_back(std::move(s)); s.clear(); s.reserve(seq_len); }
        }
    }
    if (seqs.size() != n_seqs) throw std::runtime_error("could not load requested exact seqs");
    return seqs;
}

static int run_dump_traj(
    const std::string& model_dir, const std::string& data_path, const std::string& s3_path,
    const std::string& ro_path, const std::string& bank_path, const std::string& out_dir,
    int n_train_seqs, int n_guard_seqs
) {
    mkdir(out_dir.c_str(), 0755);
    printf("=== T4 DUMP-TRAJ: 6-BOUNDARY {0,8,16,24,32,40} FWHT_2048 TEACHER CAPTURE ===\n");
    printf("model_dir=%s\ndata=%s\nout_dir=%s\nn_train_seqs=%d n_guard_seqs=%d\n",
           model_dir.c_str(), data_path.c_str(), out_dir.c_str(), n_train_seqs, n_guard_seqs);
    fflush(stdout);

    auto val_seqs   = load_val_seqs(data_path);
    auto guard_seqs = load_exact_seqs(data_path, 500000000ULL, size_t(n_guard_seqs), MAX_SEQ);
    auto train_seqs = load_exact_seqs(data_path, 0ULL, size_t(n_train_seqs), MAX_SEQ);
    printf("[data] val_seqs=%zu guard_seqs=%zu train_seqs=%zu\n", val_seqs.size(), guard_seqs.size(), train_seqs.size());
    fflush(stdout);

    load_2i_tables_from_bin(s3_path);
    QatModel M; M.load(model_dir);

    // Scratch buffers for 40-layer UORQ40 forward (exact match to TG0-A)
    constexpr int MAX_S = MAX_SEQ;
    int* d_toks = nullptr; float *d_res=nullptr,*d_xn=nullptr,*d_ir=nullptr,*d_li=nullptr,*d_lo=nullptr,*d_inj=nullptr,*d_gate=nullptr,*d_cur=nullptr,*d_cur_h=nullptr;
    float *d_qkvz=nullptr,*d_ba=nullptr,*d_ps=nullptr,*d_qkvs=nullptr,*d_qn=nullptr,*d_kn=nullptr,*d_l2ir=nullptr,*d_ao=nullptr,*d_ri=nullptr,*d_bo=nullptr;
    float *d_qfull=nullptr,*d_kcur=nullptr,*d_vcur=nullptr,*d_qu=nullptr,*d_qw=nullptr;
    uint8_t *d_qi=nullptr,*d_ki=nullptr; float *d_qg=nullptr,*d_kg=nullptr;
    float *d_rl=nullptr,*d_sw=nullptr,*d_eg=nullptr,*d_eu=nullptr,*d_eh=nullptr,*d_eh_f=nullptr,*d_ed=nullptr,*d_moe=nullptr;
    float *d_sg=nullptr,*d_su=nullptr,*d_sh=nullptr,*d_sd=nullptr,*d_sdot=nullptr,*d_ssig=nullptr;
    float *d_ple_emb=nullptr,*d_ple_k=nullptr,*d_ple_v=nullptr,*d_ple_kn=nullptr,*d_ple_qn=nullptr,*d_ple_g=nullptr,*d_ple_ng=nullptr,*d_ple_sd=nullptr,*d_ple_sg=nullptr,*d_ple_ps=nullptr;
    int *d_st=nullptr,*d_se=nullptr,*d_perm=nullptr,*d_active_exp=nullptr;
    __half *d_moe_w16_g=nullptr,*d_moe_w16_u=nullptr,*d_moe_w16_d=nullptr,*d_x_perm=nullptr,*d_x16=nullptr,*d_h16_tmp=nullptr;
    float *d_y_perm=nullptr;

    CK(cudaMalloc(&d_toks, MAX_S * 4));
    CK(cudaMalloc(&d_res, size_t(MAX_S)*HC_DIM*4)); CK(cudaMalloc(&d_xn, size_t(MAX_S)*HC_DIM*4));
    CK(cudaMalloc(&d_ir, size_t(MAX_S)*HC_MULT*4)); CK(cudaMalloc(&d_li, size_t(MAX_S)*(HC_LR+HC_MULT)*4));
    CK(cudaMalloc(&d_lo, size_t(MAX_S)*HC_LR*4)); CK(cudaMalloc(&d_inj, size_t(MAX_S)*HC_MULT*4));
    CK(cudaMalloc(&d_gate, size_t(MAX_S)*HC_DIM*4)); CK(cudaMalloc(&d_cur, size_t(MAX_S)*D*4));
    CK(cudaMalloc(&d_cur_h, size_t(MAX_S)*D*4)); CK(cudaMalloc(&d_h16_tmp, size_t(MAX_S)*D*2));
    CK(cudaMalloc(&d_qkvz, size_t(MAX_S)*(QKV_C+SSM_INNER)*4)); CK(cudaMalloc(&d_ba, size_t(MAX_S)*(2*SSM_DT)*4));
    CK(cudaMalloc(&d_ps, size_t(MAX_S)*QKV_C*4)); CK(cudaMalloc(&d_qkvs, size_t(MAX_S)*QKV_C*4));
    CK(cudaMalloc(&d_qn, size_t(MAX_S)*std::max(SSM_GRP*SSM_STATE, N_HEAD*HEAD_DIM)*4));
    CK(cudaMalloc(&d_kn, size_t(MAX_S)*std::max(SSM_GRP*SSM_STATE, N_HEAD_KV*HEAD_DIM)*4));
    CK(cudaMalloc(&d_l2ir, size_t(MAX_S)*2*SSM_GRP*4)); CK(cudaMalloc(&d_ao, size_t(MAX_S)*SSM_INNER*4));
    CK(cudaMalloc(&d_ri, size_t(MAX_S)*SSM_DT*4)); CK(cudaMalloc(&d_bo, size_t(MAX_S)*D*4));
    CK(cudaMalloc(&d_qfull, size_t(MAX_S)*N_HEAD*HEAD_DIM*2*4));
    CK(cudaMalloc(&d_kcur, size_t(MAX_S)*N_HEAD_KV*HEAD_DIM*4)); CK(cudaMalloc(&d_vcur, size_t(MAX_S)*N_HEAD_KV*HEAD_DIM*4));
    CK(cudaMalloc(&d_qu, size_t(MAX_S)*N_HEAD*MAX_S*4)); CK(cudaMalloc(&d_qw, size_t(MAX_S)*N_HEAD*MAX_S*4));
    CK(cudaMalloc(&d_qi, size_t(MAX_S)*N_HEAD*(HEAD_DIM/4))); CK(cudaMalloc(&d_ki, size_t(MAX_S)*N_HEAD_KV*(HEAD_DIM/4)));
    CK(cudaMalloc(&d_qg, size_t(MAX_S)*N_HEAD*(HEAD_DIM/4)*4)); CK(cudaMalloc(&d_kg, size_t(MAX_S)*N_HEAD_KV*(HEAD_DIM/4)*4));
    CK(cudaMalloc(&d_rl, size_t(MAX_S)*N_EXP*4)); CK(cudaMalloc(&d_st, size_t(MAX_S)*TOP_K*4));
    CK(cudaMalloc(&d_se, size_t(MAX_S)*TOP_K*4)); CK(cudaMalloc(&d_sw, size_t(MAX_S)*TOP_K*4));
    CK(cudaMalloc(&d_perm, size_t(MAX_S)*TOP_K*4)); CK(cudaMalloc(&d_active_exp, N_EXP*4));
    CK(cudaMalloc(&d_eg, size_t(MAX_S)*TOP_K*FF_EXP*4)); CK(cudaMalloc(&d_eu, size_t(MAX_S)*TOP_K*FF_EXP*4));
    CK(cudaMalloc(&d_eh, size_t(MAX_S)*TOP_K*FF_EXP*4)); CK(cudaMalloc(&d_eh_f, size_t(MAX_S)*TOP_K*FF_EXP*4));
    CK(cudaMalloc(&d_ed, size_t(MAX_S)*TOP_K*D*4)); CK(cudaMalloc(&d_moe, size_t(MAX_S)*D*4));
    CK(cudaMalloc(&d_moe_w16_g, size_t(N_EXP)*FF_EXP*D*2)); CK(cudaMalloc(&d_moe_w16_u, size_t(N_EXP)*FF_EXP*D*2));
    CK(cudaMalloc(&d_moe_w16_d, size_t(N_EXP)*D*FF_EXP*2));
    CK(cudaMalloc(&d_x_perm, size_t(MAX_S)*TOP_K*D*2)); CK(cudaMalloc(&d_y_perm, size_t(MAX_S)*TOP_K*D*4));
    CK(cudaMalloc(&d_sg, size_t(MAX_S)*FF_SHEXP*4)); CK(cudaMalloc(&d_su, size_t(MAX_S)*FF_SHEXP*4));
    CK(cudaMalloc(&d_sh, size_t(MAX_S)*FF_SHEXP*4)); CK(cudaMalloc(&d_sd, size_t(MAX_S)*D*4));
    CK(cudaMalloc(&d_sdot, size_t(MAX_S)*4)); CK(cudaMalloc(&d_ssig, size_t(MAX_S)*4));
    CK(cudaMalloc(&d_ple_emb, size_t(MAX_S)*PLE_EMB_DIM*4)); CK(cudaMalloc(&d_ple_k, size_t(MAX_S)*HC_DIM*4));
    CK(cudaMalloc(&d_ple_v, size_t(MAX_S)*D*4)); CK(cudaMalloc(&d_ple_kn, size_t(MAX_S)*HC_DIM*4));
    CK(cudaMalloc(&d_ple_qn, size_t(MAX_S)*HC_DIM*4)); CK(cudaMalloc(&d_ple_g, size_t(MAX_S)*HC_DIM*4));
    CK(cudaMalloc(&d_ple_ng, size_t(MAX_S)*HC_DIM*4)); CK(cudaMalloc(&d_ple_sd, size_t(MAX_S)*HC_MULT*4));
    CK(cudaMalloc(&d_ple_sg, size_t(MAX_S)*HC_MULT*4)); CK(cudaMalloc(&d_ple_ps, size_t(MAX_S)*HC_DIM*4));
    CK(cudaMalloc(&d_x16, size_t(MAX_S)*16384*2));

    auto capture_split = [&](const std::vector<std::vector<int>>& seqs, const char* lbl) -> TrajSet {
        TrajSet tr;
        tr.hdr.magic = MAGIC_T4TR; tr.hdr.ver = VER_T4TR;
        tr.hdr.n_seqs = uint32_t(seqs.size());
        tr.hdr.n_bound = N_BOUND; tr.hdr.d_model = D;
        for (int b = 0; b < N_BOUND; ++b) tr.hdr.layers[b] = uint32_t(B_LAYERS[b]);
        uint32_t tot_T = 0, n_val = 0;
        for (const auto& s : seqs) {
            int tp = ((int(s.size()) + CHUNK_S - 1) / CHUNK_S) * CHUNK_S;
            tr.seq_off.push_back(int32_t(tot_T));
            tr.seq_len.push_back(tp);
            tot_T += uint32_t(tp);
            n_val += uint32_t(s.size() - 1);
        }
        tr.hdr.total_T = tot_T; tr.hdr.n_valid = n_val;
        tr.toks.assign(tot_T, 0); tr.tgts.assign(tot_T, 0); tr.valid.assign(tot_T, 0);
        tr.H_f16.assign(size_t(N_BOUND) * tot_T * D, __float2half(0.0f));

        std::vector<int> h_se, h_perm; int h_off[257] = {}, h_active[256] = {};
        auto t0 = std::chrono::steady_clock::now();
        for (size_t si = 0; si < seqs.size(); ++si) {
            const auto& seq = seqs[si];
            int S = int(seq.size()), T = S, row_off = tr.seq_off[si];
            for (int r = 0; r < S; ++r) {
                tr.toks[row_off + r] = seq[r];
                if (r + 1 < S) { tr.tgts[row_off + r] = seq[r + 1]; tr.valid[row_off + r] = 1; }
            }
            CK(cudaMemcpy(d_toks, seq.data(), size_t(T)*4, cudaMemcpyHostToDevice));
            auto store_b = [&](int bi) {
                k_fwht_batch<<<T, 256, D*4>>>(d_cur, M.d_s2048, d_cur_h, T, D, 1);
                k_t4_f32_to_f16<<<(size_t(T)*D + 255)/256, 256>>>(d_cur_h, d_h16_tmp, size_t(T)*D);
                size_t dst = (size_t(bi) * tot_T + size_t(row_off)) * D;
                CK(cudaMemcpy(tr.H_f16.data() + dst, d_h16_tmp, size_t(T)*D*2, cudaMemcpyDeviceToHost));
            };
            k_decode_emb_tokens<<<T, 256>>>(M.d_emb_bytes, M.emb_hot_rows, d_toks, T, D, d_cur);
            k_replicate_hc<<<(size_t(T)*HC_DIM + 255)/256, 256>>>(d_cur, d_res, T, D, HC_MULT);
            store_b(0); // L=0

            std::vector<float> ple_emb_h; M.decode_ple_batch(seq.data(), S, ple_emb_h);
            CK(cudaMemcpy(d_ple_emb, ple_emb_h.data(), ple_emb_h.size()*4, cudaMemcpyHostToDevice));
            for (int il = 0; il < N_LAYER; ++il) {
                char pfx[32]; snprintf(pfx, sizeof(pfx), "blk.%d.", il); std::string p(pfx);
                if (il == PLE_LAYER) {
                    gemm_f32(M.cub, d_ple_emb, M.P(p + "ple_key.weight").w, d_ple_k, T, HC_DIM, PLE_EMB_DIM);
                    gemm_f32(M.cub, d_ple_emb, M.P(p + "ple_value.weight").w, d_ple_v, T, D, PLE_EMB_DIM);
                    k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_ple_k, M.P(p + "ple_norm_key.weight").w, d_ple_kn, d_ir, T, HC_MULT, D, RMS_EPS);
                    k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_res, M.P(p + "ple_norm_query.weight").w, d_ple_qn, d_ir, T, HC_MULT, D, RMS_EPS);
                    k_ple_gate_fwd<<<T*HC_MULT, 256>>>(d_ple_kn, d_ple_qn, d_ple_v, d_ple_g, d_ple_sd, d_ple_sg, T, HC_MULT, D);
                    k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_ple_g, M.P(p + "ple_norm_conv.weight").w, d_ple_ng, d_ir, T, HC_MULT, D, RMS_EPS);
                    tg1::k_add_inplace<<<(size_t(T)*HC_DIM + 255)/256, 256>>>(d_res, d_ple_g, size_t(T)*HC_DIM);
                    k_ple_conv_fwd<<<(size_t(T)*HC_DIM + 255)/256, 256>>>(d_ple_ng, M.P(p + "ple_conv1d.weight").w, d_res, d_ple_ps, T, S, HC_DIM, PLE_CONV, PLE_NGRAM);
                }
                k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_res, M.F32(p + "hc_attn_norm.weight"), d_xn, d_ir, T, HC_MULT, D, RMS_EPS);
                gemm_f32_xf16(M.cub, d_xn, M.F(p + "hc_attn_down_inject.weight"), d_x16, d_li, T, HC_LR + HC_MULT, HC_DIM);
                k_silu_div_hc_fwd<<<(T*(HC_LR+HC_MULT)+255)/256, 256>>>(d_li, d_lo, d_inj, T, HC_LR, HC_MULT);
                gemm_f32_xf16(M.cub, d_lo, M.F(p + "hc_attn_up.weight"), d_x16, d_gate, T, HC_DIM, HC_LR);
                k_hc_gate_mean_fwd<<<(T*D+255)/256, 256>>>(d_xn, d_gate, d_cur, T, D, HC_MULT);
                if (il == 8 || il == 16 || il == 24 || il == 32) store_b(il / 8); // bi = 1,2,3,4
                if (il % 4 != 3) {
                    gemm_f32_xf16(M.cub, d_cur, M.F(p + "attn_qkv_gate.weight"), d_x16, d_qkvz, T, QKV_C + SSM_INNER, D);
                    gemm_f32_xf16(M.cub, d_cur, M.F(p + "ssm_beta_alpha.weight"), d_x16, d_ba, T, SSM_DT * 2, D);
                    CK(cudaMemcpy2D(d_ps, QKV_C*4, d_qkvz, (QKV_C+SSM_INNER)*4, QKV_C*4, T, cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy2D(d_ao, SSM_INNER*4, d_qkvz+QKV_C, (QKV_C+SSM_INNER)*4, SSM_INNER*4, T, cudaMemcpyDeviceToDevice));
                    k_ssm_conv_fwd<<<(size_t(T)*QKV_C+255)/256, 256>>>(d_ps, M.F32(p + "ssm_conv1d.weight"), d_qkvs, d_qkvz, T, S, QKV_C, SSM_CONV);
                    k_l2norm_strided_fwd<<<T*SSM_GRP, 128>>>(d_qkvs, QKV_C, d_qn, d_l2ir, T, SSM_GRP, SSM_STATE, RMS_EPS);
                    k_l2norm_strided_fwd<<<T*SSM_GRP, 128>>>(d_qkvs+SSM_GRP*SSM_STATE, QKV_C, d_kn, d_l2ir+T*SSM_GRP, T, SSM_GRP, SSM_STATE, RMS_EPS);
                    k_deltanet_fwd<<<dim3(SSM_DT, 1), SSM_STATE, SSM_STATE*3*4>>>(
                        d_qn, d_kn, d_qkvs, d_ba, d_ao, M.F32(p+"ssm_a"), M.F32(p+"ssm_dt.bias"), M.F32(p+"ssm_norm.weight"),
                        nullptr, d_ao, d_ri, S, SSM_GRP, SSM_DT, SSM_STATE, QKV_C, RMS_EPS);
                    gemm_f32_xf16(M.cub, d_ao, M.F(p + "ssm_out.weight"), d_x16, d_bo, T, D, SSM_INNER);
                } else {
                    gemm_f32_xf16(M.cub, d_cur, M.F(p + "attn_q.weight"), d_x16, d_qfull, T, N_HEAD*HEAD_DIM*2, D);
                    gemm_f32_xf16(M.cub, d_cur, M.F(p + "attn_k.weight"), d_x16, d_kcur, T, N_HEAD_KV*HEAD_DIM, D);
                    gemm_f32_xf16(M.cub, d_cur, M.F(p + "attn_v.weight"), d_x16, d_vcur, T, N_HEAD_KV*HEAD_DIM, D);
                    k_qsa_norm_rope_fwd<<<T*(N_HEAD+N_HEAD_KV), 256>>>(
                        d_qfull, d_kcur, M.F32(p+"attn_q_norm.weight"), M.F32(p+"attn_k_norm.weight"),
                        M.d_rope_cos, M.d_rope_sin, d_qn, d_gate, d_kn, d_l2ir, d_l2ir+T*N_HEAD,
                        d_qi, d_qg, d_ki, d_kg, T, S, N_HEAD, N_HEAD_KV, HEAD_DIM, ROPE_DIM, RMS_EPS);
                    k_qsa_ratpoly16_fwd<<<T*N_HEAD, 128, S*3*4>>>(
                        d_qn, d_kn, d_vcur, d_gate, d_qi, d_qg, d_ki, d_kg,
                        M.P(p+"attn_s3_class.weight").w, d_ao, d_qu, d_qw, T, S, N_HEAD, N_HEAD_KV, HEAD_DIM);
                    gemm_f32_xf16(M.cub, d_ao, M.F(p + "attn_output.weight"), d_x16, d_bo, T, D, N_HEAD*HEAD_DIM);
                }
                k_hc_combine_fwd<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_bo, d_inj, T, D, HC_MULT);
                k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_res, M.P(p+"hc_ffn_norm.weight").w, d_xn, d_ir, T, HC_MULT, D, RMS_EPS);
                gemm_f32_xf16(M.cub, d_xn, M.F(p+"hc_ffn_down_inject.weight"), d_x16, d_li, T, HC_LR+HC_MULT, HC_DIM);
                k_silu_div_hc_fwd<<<(T*(HC_LR+HC_MULT)+255)/256, 256>>>(d_li, d_lo, d_inj, T, HC_LR, HC_MULT);
                gemm_f32_xf16(M.cub, d_lo, M.F(p+"hc_ffn_up.weight"), d_x16, d_gate, T, HC_DIM, HC_LR);
                k_hc_gate_mean_fwd<<<(T*D+255)/256, 256>>>(d_xn, d_gate, d_cur, T, D, HC_MULT);
                gemm_f32(M.cub, d_cur, M.P(p+"ffn_gate_inp.weight").w, d_rl, T, N_EXP, D);
                k_router_topk_fwd<<<T, 1>>>(d_rl, d_st, d_se, d_sw, T, N_EXP, TOP_K);
                k_fwht_batch<<<T, 256, D*4>>>(d_cur, M.d_s2048, d_cur_h, T, D, 1);
                const auto& ML = M.moe[il]; int n_sl = T * TOP_K;
                build_expert_buckets(d_se, n_sl, h_se, h_perm, h_off, h_active, d_perm, d_active_exp);
                k_dequant_moe_mat_f16<<<dim3((FF_EXP+127)/128, N_EXP), 128>>>(ML.d_bytes, ML.kind, 0, ML.exp_stride, M.d_smul, ML.s_off_g, d_active_exp, D, FF_EXP, d_moe_w16_g);
                k_dequant_moe_mat_f16<<<dim3((FF_EXP+127)/128, N_EXP), 128>>>(ML.d_bytes, ML.kind, ML.gate_stride, ML.exp_stride, M.d_smul, ML.s_off_u, d_active_exp, D, FF_EXP, d_moe_w16_u);
                k_dequant_moe_mat_f16<<<dim3((D+127)/128, N_EXP), 128>>>(ML.d_bytes, ML.kind, 2*ML.gate_stride, ML.exp_stride, M.d_smul, ML.s_off_d, d_active_exp, FF_EXP, D, d_moe_w16_d);
                k_gather_f32_to_f16<<<n_sl, 256>>>(d_cur_h, d_perm, d_st, 0, n_sl, D, d_x_perm);
                moe_gemm_fwd(M.cub, d_moe_w16_g, d_x_perm, d_y_perm, h_off, D, FF_EXP);
                k_scatter_f32<<<n_sl, 256>>>(d_y_perm, d_perm, n_sl, FF_EXP, d_eg);
                moe_gemm_fwd(M.cub, d_moe_w16_u, d_x_perm, d_y_perm, h_off, D, FF_EXP);
                k_scatter_f32<<<n_sl, 256>>>(d_y_perm, d_perm, n_sl, FF_EXP, d_eu);
                k_swiglu_fwd<<<(n_sl*FF_EXP+255)/256, 256>>>(d_eg, d_eu, d_eh, n_sl*FF_EXP);
                k_fwht_batch<<<n_sl, 128, FF_EXP*4>>>(d_eh, M.d_s512, d_eh_f, n_sl, FF_EXP, 1);
                k_gather_f32_to_f16<<<n_sl, 256>>>(d_eh_f, d_perm, d_st, 1, n_sl, FF_EXP, d_x_perm);
                moe_gemm_fwd(M.cub, d_moe_w16_d, d_x_perm, d_y_perm, h_off, FF_EXP, D);
                k_scatter_f32<<<n_sl, 256>>>(d_y_perm, d_perm, n_sl, D, d_ed);
                k_moe_accum_fwd<<<(T*D+255)/256, 256>>>(d_ed, d_sw, d_moe, T, TOP_K, D);
                gemm_f32(M.cub, d_cur, M.P(p+"ffn_gate_shexp.weight").w, d_sg, T, FF_SHEXP, D);
                gemm_f32(M.cub, d_cur, M.P(p+"ffn_up_shexp.weight").w, d_su, T, FF_SHEXP, D);
                k_swiglu_fwd<<<(T*FF_SHEXP+255)/256, 256>>>(d_sg, d_su, d_sh, T*FF_SHEXP);
                gemm_f32(M.cub, d_sh, M.P(p+"ffn_down_shexp.weight").w, d_sd, T, D, FF_SHEXP);
                gemm_f32(M.cub, d_cur, M.P(p+"ffn_gate_inp_shexp.weight").w, d_sdot, T, 1, D);
                k_shexp_gate_add_fwd<<<(T*D+255)/256, 256>>>(d_sd, d_sdot, d_moe, d_ssig, T, D);
                k_hc_combine_fwd<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_moe, d_inj, T, D, HC_MULT);
            }
            k_rmsnorm_fwd<<<T*HC_MULT, 256>>>(d_res, M.P("output_hc_norm.weight").w, d_xn, d_ir, T, HC_MULT, D, RMS_EPS);
            gemm_f32(M.cub, d_xn, M.P("output_hc_down.weight").w, d_li, T, HC_LR, HC_DIM);
            k_silu_div_scalar_fwd<<<(T*HC_LR+255)/256, 256>>>(d_li, d_lo, T*HC_LR, HC_MULT);
            gemm_f32(M.cub, d_lo, M.P("output_hc_up.weight").w, d_gate, T, HC_DIM, HC_LR);
            k_hc_gate_mean_fwd<<<(T*D+255)/256, 256>>>(d_xn, d_gate, d_cur, T, D, HC_MULT);
            store_b(5); // L=40
            if ((si + 1) == 16 || (si + 1) % 64 == 0 || si + 1 == seqs.size()) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double tok_done = double((si + 1) * (seqs.size() > 20 ? MAX_SEQ : 340));
                printf("  [%s] seq %zu/%zu elapsed=%.1fs (approx %.1f tok/s, eta=%.0fs)\n",
                       lbl, si + 1, seqs.size(), el, tok_done / std::max(0.01, el),
                       el * double(seqs.size() - si - 1) / double(si + 1));
                fflush(stdout);
            }
        }
        return tr;
    };

    auto tr_val = capture_split(val_seqs, "val");
    // Mandatory startup oracle self-check through locked TG0-A3!
    {
        FrozenAssets fa; fa.load(bank_path, ro_path);
        T4WS W; W.alloc(MAX_SEQ);
        float* d_h40 = nullptr; __half* d_h16 = nullptr;
        CK(cudaMalloc(&d_h40, size_t(tr_val.hdr.total_T)*D*4));
        CK(cudaMalloc(&d_h16, size_t(tr_val.hdr.total_T)*D*2));
        CK(cudaMemcpy(d_h16, tr_val.bound_ptr(5, 0), size_t(tr_val.hdr.total_T)*D*2, cudaMemcpyHostToDevice));
        k_t4_f16_to_f32<<<(size_t(tr_val.hdr.total_T)*D + 255)/256, 256>>>(d_h16, d_h40, size_t(tr_val.hdr.total_T)*D);
        auto mv = eval_h_through_tga3(M.cub, fa, W, d_h40, tr_val.tgts.data(), tr_val.valid.data(), int(tr_val.hdr.total_T));
        printf("[SELF-CHECK] val H^(40) -> locked TG0-A3: dense_2P=%.4f (ref 3.2641) pq_hyb=%.4f (ref 3.4708) top1=%.2f%% (ref 39.20%%) top1_rec=%.2f%%\n",
               mv.dense_2p, mv.pq_hyb, mv.top1, mv.top1_rec);
        fflush(stdout);
        cudaFree(d_h40); cudaFree(d_h16);
        if (std::fabs(mv.dense_2p - 3.2641) > 0.02 || std::fabs(mv.pq_hyb - 3.4708) > 0.02 || std::fabs(mv.top1 - 39.20) > 0.5) {
            fprintf(stderr, "FATAL: TG0-A3 oracle self-check failed!\n");
            return 2;
        }
    }
    tr_val.save(out_dir + "/traj_val.bin");
    printf("[SAVED] traj_val.bin (total_T=%u n_valid=%u)\n", tr_val.hdr.total_T, tr_val.hdr.n_valid);

    auto tr_guard = capture_split(guard_seqs, "guard");
    tr_guard.save(out_dir + "/traj_guard.bin");
    printf("[SAVED] traj_guard.bin (total_T=%u n_valid=%u)\n", tr_guard.hdr.total_T, tr_guard.hdr.n_valid);

    auto tr_train = capture_split(train_seqs, "train");
    tr_train.save(out_dir + "/traj_train.bin");
    printf("[SAVED] traj_train.bin (total_T=%u n_valid=%u, bytes=%zu)\n",
           tr_train.hdr.total_T, tr_train.hdr.n_valid,
           sizeof(TrajHeader) + (tr_train.seq_off.size()+tr_train.seq_len.size()+tr_train.toks.size()+tr_train.tgts.size()+tr_train.valid.size())*4 + tr_train.H_f16.size()*2);
    printf("=== T4_DUMP_TRAJ_DONE ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Closed-Form Spherical-Harmonic Block Solver (Option 2 Core!)
// -----------------------------------------------------------------------------
using StreamPairFn = std::function<void(int bi_idx, float* d_in, float* d_tgt, int* d_val)>;

static void solve_block_s3_onepass(
    TG1Model& M, BlockParams& bp, T4WS& W, const SeqMeta& sm_tr, const SeqMeta& sm_gd,
    int n_batches, int T, int T_gd, const StreamPairFn& tr_fn, const StreamPairFn& gd_fn,
    int act_qat, bool full_s3, cusolverDnHandle_t cusol, const char* lbl,
    bool preserve_old = false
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

    printf("\n  [BLOCK %s] variant=%s T=%d n_batches=%d is_chunk=%d preserve=%d\n",
           lbl, full_s3 ? "full-s3" : "pca-null", T, n_batches, int(is_chunk), int(preserve_old));

    float *d_in, *d_tgt, *d_dh, *d_ctx, *d_Udel, *d_ystar, *d_C, *d_Weig, *d_work;
    float *d_in_g, *d_tgt_g, *d_dh_g; int *d_val, *d_val_g, *d_info; int lwork = 0;
    CK(cudaMalloc(&d_in, size_t(T)*D*4)); CK(cudaMalloc(&d_tgt, size_t(T)*D*4));
    CK(cudaMalloc(&d_dh, size_t(T)*D*4)); CK(cudaMalloc(&d_ctx, size_t(T)*D*4));
    CK(cudaMalloc(&d_Udel, size_t(R_ATTN)*D*4)); CK(cudaMalloc(&d_ystar, size_t(T)*R_ATTN*4));
    CK(cudaMalloc(&d_C, size_t(D)*D*4)); CK(cudaMalloc(&d_Weig, D*4)); CK(cudaMalloc(&d_info, 4));
    CK(cudaMalloc(&d_val, T*4));
    CK(cudaMalloc(&d_in_g, size_t(T_gd)*D*4)); CK(cudaMalloc(&d_tgt_g, size_t(T_gd)*D*4));
    CK(cudaMalloc(&d_dh_g, size_t(T_gd)*D*4)); CK(cudaMalloc(&d_val_g, T_gd*4));
    T4_CS(cusolverDnSsyevd_bufferSize(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_Weig, &lwork));
    CK(cudaMalloc(&d_work, size_t(lwork)*4));

    gd_fn(0, d_in_g, d_tgt_g, d_val_g);
    k_t4_sub<<<(size_t(T_gd)*D+255)/256, 256>>>(d_tgt_g, d_in_g, d_dh_g, size_t(T_gd)*D);

    auto guard_mse = [&]() -> MseCos {
        fwd_block_qact(M.cub, bp, W.ba, W.act_q, d_in_g, T_gd, soff_g, slen_g, sid_g, nsq_g, true, act_qat);
        return measure_mse_cos(W, W.ba.out, d_tgt_g, d_val_g, T_gd);
    };

    auto eig_top = [&](float* d_sym, float* d_top_out, int k_rows) {
        T4_CS(cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_sym, D, d_Weig, d_work, lwork, d_info));
        std::vector<float> h_top(size_t(k_rows)*D);
        for (int r = 0; r < k_rows; ++r) {
            int col = D - 1 - r;
            CK(cudaMemcpy(h_top.data() + size_t(r)*D, d_sym + size_t(col)*D, D*4, cudaMemcpyDeviceToHost));
        }
        CK(cudaMemcpy(d_top_out, h_top.data(), h_top.size()*4, cudaMemcpyHostToDevice));
    };

    auto solve_mat_ridge = [&](const float* d_G, const float* d_Y, int Kdim, double rel_reg, std::vector<float>& hW_sol) {
        std::vector<float> hG(size_t(Kdim)*Kdim), hY(size_t(Kdim)*D);
        CK(cudaMemcpy(hG.data(), d_G, hG.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hY.data(), d_Y, hY.size()*4, cudaMemcpyDeviceToHost));
        std::vector<double> G64(size_t(Kdim)*Kdim), Y64(size_t(Kdim)*D), X64(size_t(Kdim)*D);
        double tr = 0.0;
        for (int i = 0; i < Kdim; ++i) {
            for (int j = 0; j < Kdim; ++j) G64[size_t(i)*Kdim+j] = double(hG[size_t(i)*Kdim+j]);
            tr += G64[size_t(i)*Kdim+i];
        }
        double lam = rel_reg * (tr / double(Kdim)) + 1e-6;
        for (size_t i = 0; i < Y64.size(); ++i) Y64[i] = double(hY[i]);
        if (!solve_ridge_chol_host(G64.data(), Y64.data(), X64.data(), Kdim, D, lam)) return false;
        hW_sol.resize(size_t(D) * Kdim);
        for (int k = 0; k < Kdim; ++k)
            for (int d = 0; d < D; ++d) hW_sol[size_t(d)*Kdim + k] = float(X64[size_t(k)*D + d]);
        return true;
    };

    auto guard_blend = [&](ParamT* Wp, const std::vector<float>& hW_old, const std::vector<float>& hW_sol, const char* tag) {
        auto b0 = guard_mse();
        double best_m = b0.mse; float best_a = 0.0f;
        std::vector<float> hTry(hW_old.size());
        float alphas[] = {0.25f, 0.5f, 0.75f, 1.0f};
        for (float a : alphas) {
            for (size_t i = 0; i < hTry.size(); ++i) hTry[i] = (1.0f - a)*hW_old[i] + a*hW_sol[i];
            CK(cudaMemcpy(Wp->w, hTry.data(), hTry.size()*4, cudaMemcpyHostToDevice));
            k_quant_1p_rows_deq<<<Wp->rows, 256>>>(Wp->w, Wp->wq, Wp->rows, Wp->cols);
            auto bm = guard_mse();
            if (bm.mse < best_m) { best_m = bm.mse; best_a = a; }
        }
        for (size_t i = 0; i < hTry.size(); ++i) hTry[i] = (1.0f - best_a)*hW_old[i] + best_a*hW_sol[i];
        CK(cudaMemcpy(Wp->w, hTry.data(), hTry.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<Wp->rows, 256>>>(Wp->w, Wp->wq, Wp->rows, Wp->cols);
        printf("    [GUARD %s.%s] alpha=%.2f guard_mse %.5f -> %.5f (delta=%+.5f)\n",
               lbl, tag, best_a, b0.mse, best_m, best_m - b0.mse);
    };

    int nb_stat = std::min(8, n_batches);

    // -------------------------------------------------------------------------
    // Step 1: Q / K / V Alignment
    // -------------------------------------------------------------------------
    if (!preserve_old) {
        if (!full_s3) {
            // PCA-NULL baseline (matches T3-A dummy init)
            CK(cudaMemset(d_C, 0, size_t(D)*D*4));
            for (int b = 0; b < nb_stat; ++b) {
                tr_fn(b, d_in, d_tgt, d_val);
                k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, W.ba.xn, W.ba.ir1, T, D, RMS_EPS);
                k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn, d_val, T, D);
                gemm_rm_tn(M.cub, W.ba.xn, W.ba.xn, d_C, T, D, D, 1.0f);
            }
            eig_top(d_C, d_Udel, R_ATTN);
            k_cl06_apply_static<<<(size_t(R_ATTN)*D+255)/256, 256>>>(d_Udel, bp.wq->w, R_ATTN, D, 0);
            k_cl06_apply_static<<<(size_t(R_ATTN)*D+255)/256, 256>>>(d_Udel, bp.wk->w, R_ATTN, D, 7);
            k_cl06_apply_static<<<(size_t(R_ATTN)*D+255)/256, 256>>>(d_Udel, bp.wv->w, R_ATTN, D, 15);
            k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wq->w, bp.wq->wq, R_ATTN, D);
            k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wk->w, bp.wk->wq, R_ATTN, D);
            k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wv->w, bp.wv->wq, R_ATTN, D);
        } else {
            // Option 2 FULL-S3: teacher-delta basis U_delta + cross-cov Q/K + ridge V!
            CK(cudaMemset(d_C, 0, size_t(D)*D*4));
            for (int b = 0; b < nb_stat; ++b) {
                tr_fn(b, d_in, d_tgt, d_val);
                k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_dh, size_t(T)*D);
                k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_dh, d_val, T, D);
                gemm_rm_tn(M.cub, d_dh, d_dh, d_C, T, D, D, 1.0f);
            }
            eig_top(d_C, d_Udel, R_ATTN); // [512, 2048] top teacher-delta eigenvectors

            float *d_Cq, *d_Ck, *d_Cxd;
            CK(cudaMalloc(&d_Cq, size_t(R_ATTN)*D*4)); CK(cudaMemset(d_Cq, 0, size_t(R_ATTN)*D*4));
            CK(cudaMalloc(&d_Ck, size_t(R_ATTN)*D*4)); CK(cudaMemset(d_Ck, 0, size_t(R_ATTN)*D*4));
            CK(cudaMalloc(&d_Cxd, size_t(D)*R_ATTN*4)); CK(cudaMemset(d_Cxd, 0, size_t(D)*R_ATTN*4));
            CK(cudaMemset(d_C, 0, size_t(D)*D*4)); // reuse d_C for G_x
            for (int b = 0; b < nb_stat; ++b) {
                tr_fn(b, d_in, d_tgt, d_val);
                k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_dh, size_t(T)*D);
                k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_dh, d_val, T, D);
                k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, W.ba.xn, W.ba.ir1, T, D, RMS_EPS);
                k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn, d_val, T, D);
                k_t4_causal_ctx<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn, sid_t, d_ctx, T, D, 0.85f);
                k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_ctx, d_val, T, D);
                // y*[T, 512] = dH*[T, 2048] * U_del[512, 2048]^T
                gemm_rm_nt(M.cub, d_dh, d_Udel, d_ystar, T, R_ATTN, D, 0.0f);
                gemm_rm_tn(M.cub, d_ystar, W.ba.xn, d_Cq, T, R_ATTN, D, 1.0f);
                gemm_rm_tn(M.cub, d_ystar, d_ctx,   d_Ck, T, R_ATTN, D, 1.0f);
                gemm_rm_tn(M.cub, W.ba.xn, W.ba.xn, d_C,  T, D, D, 1.0f);
                gemm_rm_tn(M.cub, W.ba.xn, d_ystar, d_Cxd, T, D, R_ATTN, 1.0f);
            }
            k_t4_norm_rows<<<R_ATTN, 256>>>(d_Cq, R_ATTN, D);
            k_t4_norm_rows<<<R_ATTN, 256>>>(d_Ck, R_ATTN, D);
            CK(cudaMemcpy(bp.wq->w, d_Cq, size_t(R_ATTN)*D*4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(bp.wk->w, d_Ck, size_t(R_ATTN)*D*4, cudaMemcpyDeviceToDevice));
            // Exact ridge W_v^T = (G_x + lam I)^-1 C_xd  (via GPU cuSOLVER Cholesky or host?)
            // Fast GPU Cholesky/LU on 2048x2048 is < 5 ms via cusolverDnSpotrf!
            {
                std::vector<float> h_diag(D);
                CK(cudaMemcpy2D(h_diag.data(), 4, d_C, size_t(D+1)*4, 4, D, cudaMemcpyDeviceToHost));
                double tr = 0.0; for (int i = 0; i < D; ++i) tr += double(h_diag[i]);
                float lam = float(0.05 * (tr / double(D)) + 1e-4);
                // Add lam to diagonal via host copy of diag
                for (int i = 0; i < D; ++i) h_diag[i] += lam;
                CK(cudaMemcpy2D(d_C, size_t(D+1)*4, h_diag.data(), 4, 4, D, cudaMemcpyHostToDevice));
                int lwp = 0;
                T4_CS(cusolverDnSpotrf_bufferSize(cusol, CUBLAS_FILL_MODE_LOWER, D, d_C, D, &lwp));
                float* d_wp = nullptr; CK(cudaMalloc(&d_wp, size_t(std::max(1, lwp))*4));
                T4_CS(cusolverDnSpotrf(cusol, CUBLAS_FILL_MODE_LOWER, D, d_C, D, d_wp, lwp, d_info));
                // d_Cxd is row-major [D, R_ATTN], so col-major [R_ATTN, D] -> transpose to col-major [D, R_ATTN]
                float* d_rhs = nullptr; CK(cudaMalloc(&d_rhs, size_t(D)*R_ATTN*4));
                float one = 1.0f, zero = 0.0f;
                CB(cublasSgeam(M.cub, CUBLAS_OP_T, CUBLAS_OP_N, D, R_ATTN, &one, d_Cxd, R_ATTN, &zero, d_rhs, D, d_rhs, D));
                T4_CS(cusolverDnSpotrs(cusol, CUBLAS_FILL_MODE_LOWER, D, R_ATTN, d_C, D, d_rhs, D, d_info));
                int inf = 0; CK(cudaMemcpy(&inf, d_info, 4, cudaMemcpyDeviceToHost));
                if (inf == 0) {
                    // d_rhs is col-major [D, R_ATTN], which IS row-major [R_ATTN, D]!
                    CK(cudaMemcpy(bp.wv->w, d_rhs, size_t(R_ATTN)*D*4, cudaMemcpyDeviceToDevice));
                    k_t4_norm_rows<<<R_ATTN, 256>>>(bp.wv->w, R_ATTN, D);
                } else {
                    CK(cudaMemcpy(bp.wv->w, d_Ck, size_t(R_ATTN)*D*4, cudaMemcpyDeviceToDevice));
                }
                cudaFree(d_wp); cudaFree(d_rhs);
            }
            k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wq->w, bp.wq->wq, R_ATTN, D);
            k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wk->w, bp.wk->wq, R_ATTN, D);
            k_quant_1p_rows_deq<<<R_ATTN, 256>>>(bp.wv->w, bp.wv->wq, R_ATTN, D);
            cudaFree(d_Cq); cudaFree(d_Ck); cudaFree(d_Cxd);

            // -----------------------------------------------------------------
            // Step 2: Multi-scale SU(2) Lie Rotor init
            // -----------------------------------------------------------------
            std::vector<float> h_om(H_S3 * 3, 0.0f), h_om_base(H_S3 * 3, 0.0f);
            for (int h = 0; h < H_S3; ++h) {
                double P_h = 4.0 * std::pow(2.0, double(h) / 2.5);
                double ang = std::tan(3.14159265358979 / P_h);
                h_om_base[h * 3 + (h % 3)] = float(ang);
            }
            CK(cudaMemcpy(bp.omega->w, h_om_base.data(), h_om_base.size()*4, cudaMemcpyHostToDevice));
            std::vector<float> h_kk(H_S3, 0.05f);
            CK(cudaMemcpy(bp.kura_k->w, h_kk.data(), h_kk.size()*4, cudaMemcpyHostToDevice));

            // -----------------------------------------------------------------
            // Step 3: Exact 9x9 Sobolev-Regularized S^3 Character Filter g_s3
            // -----------------------------------------------------------------
            float *d_G9, *d_b9;
            CK(cudaMalloc(&d_G9, size_t(H_S3)*81*4)); CK(cudaMemset(d_G9, 0, size_t(H_S3)*81*4));
            CK(cudaMalloc(&d_b9, size_t(H_S3)*9*4));  CK(cudaMemset(d_b9, 0, size_t(H_S3)*9*4));
            int nb_s3 = std::min(4, n_batches);
            for (int b = 0; b < nb_s3; ++b) {
                tr_fn(b, d_in, d_tgt, d_val);
                k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_dh, size_t(T)*D);
                gemm_rm_nt(M.cub, d_dh, d_Udel, d_ystar, T, R_ATTN, D, 0.0f);
                k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, W.ba.xn, W.ba.ir1, T, D, RMS_EPS);
                const float* xnq = maybe_qact(W.ba.xn, W.act_q, T, D, act_qat);
                gemm_f32(M.cub, xnq, bp.wq->wq, W.ba.Q, T, R_ATTN, D);
                gemm_f32(M.cub, xnq, bp.wk->wq, W.ba.K, T, R_ATTN, D);
                gemm_f32(M.cub, xnq, bp.wv->wq, W.ba.V, T, R_ATTN, D);
                k_rotor_kuramoto_fwd<<<nsq_t, H_S3>>>(bp.omega->w, bp.kura_k->w, soff_t, slen_t, W.ba.R_hist, W.ba.inv_n_hist, nsq_t);
                size_t nb_all = size_t(T) * H_S3 * NB_H;
                k_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(W.ba.Q, W.ba.R_hist, W.ba.Qr, T);
                k_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(W.ba.K, W.ba.R_hist, W.ba.Kr, T);
                k_encode_2i<<<(nb_all+255)/256, 256>>>(W.ba.Qr, W.ba.qi, W.ba.qg, T, R_ATTN, 0);
                k_encode_2i<<<(nb_all+255)/256, 256>>>(W.ba.Kr, W.ba.ki, W.ba.kg, T, R_ATTN, 0);
                k_t4_accum_s3_harmonic_9x9<<<dim3(T, H_S3), 64>>>(
                    W.ba.qi, W.ba.qg, W.ba.ki, W.ba.kg, W.ba.V, d_ystar, sid_t, d_val, d_G9, d_b9, T);
            }
            std::vector<float> hG9(size_t(H_S3)*81), hb9(size_t(H_S3)*9);
            CK(cudaMemcpy(hG9.data(), d_G9, hG9.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb9.data(), d_b9, hb9.size()*4, cudaMemcpyDeviceToHost));
            cudaFree(d_G9); cudaFree(d_b9);

            // Project guard target into U_delta space for fast S^3 / Rotor / V11-F scoring
            float* d_yg = nullptr; CK(cudaMalloc(&d_yg, size_t(T_gd)*R_ATTN*4));
            gemm_rm_nt(M.cub, d_dh_g, d_Udel, d_yg, T_gd, R_ATTN, D, 0.0f);
            std::vector<float> h_yg(size_t(T_gd)*R_ATTN), h_val_g(T_gd);
            std::vector<int> hi_vg(T_gd);
            CK(cudaMemcpy(h_yg.data(), d_yg, h_yg.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hi_vg.data(), d_val_g, T_gd*4, cudaMemcpyDeviceToHost));

            auto eval_s3_r2 = [&](int l_max_ev) -> double {
                fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in_g, T_gd, soff_g, slen_g, sid_g, nsq_g, true, act_qat, l_max_ev, true);
                std::vector<float> ho(size_t(T_gd)*R_ATTN);
                CK(cudaMemcpy(ho.data(), W.ba.s3_o, ho.size()*4, cudaMemcpyDeviceToHost));
                double ss_tot = 0, ss_res = 0;
                for (int h = 0; h < H_S3; ++h) {
                    double dot = 0, pn = 0, tn = 0;
                    for (int t = 0; t < T_gd; ++t) if (hi_vg[t]) {
                        for (int d = 0; d < HD; ++d) {
                            double p = ho[size_t(t)*R_ATTN + h*HD + d];
                            double y = h_yg[size_t(t)*R_ATTN + h*HD + d];
                            dot += p * y; pn += p * p; tn += y * y;
                        }
                    }
                    double a = (pn > 1e-12) ? (dot / pn) : 0.0;
                    ss_tot += tn;
                    ss_res += std::max(0.0, tn - a * dot);
                }
                return 1.0 - ss_res / std::max(1e-12, ss_tot);
            };

            auto solve_g9 = [&](double lam_sob, std::vector<float>& g_out) {
                g_out.assign(H_S3 * 9, 0.0f);
                for (int h = 0; h < H_S3; ++h) {
                    double G[81], b[9], x[9];
                    double tr = 0.0;
                    for (int r = 0; r < 9; ++r) {
                        for (int c = 0; c < 9; ++c) G[r*9+c] = double(hG9[h*81 + r*9 + c]);
                        tr += G[r*9+r];
                        b[r] = double(hb9[h*9 + r]);
                    }
                    double scale = std::max(1e-6, tr / 9.0);
                    for (int l = 0; l < 9; ++l) G[l*9+l] += lam_sob * scale * double(l * (l + 1)) + 1e-3 * scale;
                    if (solve_ridge_chol_host(G, b, x, 9, 1, 0.0)) {
                        for (int l = 0; l < 9; ++l) g_out[h*9+l] = float(std::max(-2.0, std::min(2.0, x[l])));
                    } else {
                        g_out[h*9+1] = 0.125f;
                    }
                }
            };

            // Measure L=1 baseline first
            std::vector<float> best_g(H_S3*9, 0.0f), try_g;
            solve_g9(1e-2, try_g);
            CK(cudaMemcpy(bp.g_s3->w, try_g.data(), try_g.size()*4, cudaMemcpyHostToDevice));
            double r2_l1 = eval_s3_r2(1);
            double best_r2 = -1e9, best_ls = 1e-2;
            double lams[3] = {1e-3, 1e-2, 1e-1};
            for (double ls : lams) {
                solve_g9(ls, try_g);
                CK(cudaMemcpy(bp.g_s3->w, try_g.data(), try_g.size()*4, cudaMemcpyHostToDevice));
                double r2 = eval_s3_r2(8);
                if (r2 > best_r2) { best_r2 = r2; best_ls = ls; best_g = try_g; }
            }
            CK(cudaMemcpy(bp.g_s3->w, best_g.data(), best_g.size()*4, cudaMemcpyHostToDevice));
            double e_lo = 0, e_hi = 0;
            for (int h = 0; h < H_S3; ++h) {
                for (int l = 0; l < 2; ++l) e_lo += double(best_g[h*9+l]) * double(best_g[h*9+l]);
                for (int l = 2; l < 9; ++l) e_hi += double(best_g[h*9+l]) * double(best_g[h*9+l]);
            }
            printf("    [S3-9x9] lam_sob=%.0e R2(L=1)=%.5f -> R2(L=8)=%.5f (d=%+.5f) | E(l>=2)=%.1f%%\n",
                   best_ls, r2_l1, best_r2, best_r2 - r2_l1, 100.0 * e_hi / std::max(1e-12, e_lo + e_hi));

            // Rotor & Kuramoto coordinate search on guard_traj
            float sc_om[] = {0.0f, 0.25f, 0.5f, 1.0f, 2.0f};
            float best_so = 1.0f, best_rk = float(best_r2);
            for (float s : sc_om) {
                for (size_t i = 0; i < h_om.size(); ++i) h_om[i] = h_om_base[i] * s;
                CK(cudaMemcpy(bp.omega->w, h_om.data(), h_om.size()*4, cudaMemcpyHostToDevice));
                double r2 = eval_s3_r2(8);
                if (r2 > best_rk) { best_rk = float(r2); best_so = s; }
            }
            for (size_t i = 0; i < h_om.size(); ++i) h_om[i] = h_om_base[i] * best_so;
            CK(cudaMemcpy(bp.omega->w, h_om.data(), h_om.size()*4, cudaMemcpyHostToDevice));
            float ks[] = {0.0f, 0.05f, 0.15f};
            float best_k = 0.05f;
            for (float k : ks) {
                std::fill(h_kk.begin(), h_kk.end(), k);
                CK(cudaMemcpy(bp.kura_k->w, h_kk.data(), h_kk.size()*4, cudaMemcpyHostToDevice));
                double r2 = eval_s3_r2(8);
                if (r2 > best_rk) { best_rk = float(r2); best_k = k; }
            }
            std::fill(h_kk.begin(), h_kk.end(), best_k);
            CK(cudaMemcpy(bp.kura_k->w, h_kk.data(), h_kk.size()*4, cudaMemcpyHostToDevice));
            printf("    [ROTOR] scale_om=%.2f kura_k=%.2f -> R2=%.5f\n", best_so, best_k, best_rk);

            // -----------------------------------------------------------------
            // Step 4: Exact V11-F Multi-Scale Decay Solver (per head!)
            // -----------------------------------------------------------------
            fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in_g, T_gd, soff_g, slen_g, sid_g, nsq_g, true, act_qat, 8, true);
            std::vector<float> h_s3o(size_t(T_gd)*R_ATTN), h_rem(size_t(T_gd)*R_ATTN);
            CK(cudaMemcpy(h_s3o.data(), W.ba.s3_o, h_s3o.size()*4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_rem.size(); ++i) h_rem[i] = h_yg[i] - h_s3o[i];

            float decs[9] = {0.50f, 0.70f, 0.82f, 0.90f, 0.94f, 0.97f, 0.985f, 0.992f, 0.997f};
            std::vector<float> best_gv(H_S3, 0.0f), best_dec(H_S3, 0.50f);
            std::vector<double> best_hr2(H_S3, -1e9);
            std::vector<float> h_v11(size_t(T_gd)*R_ATTN);
            for (int di = 0; di < 9; ++di) {
                float lam = decs[di];
                float graw = std::log(lam / (1.0f - lam));
                std::vector<float> gv_try(H_S3, graw);
                CK(cudaMemcpy(bp.g_v11f->w, gv_try.data(), gv_try.size()*4, cudaMemcpyHostToDevice));
                k_v11f_fwd<<<dim3(nsq_g, H_S3), HD>>>(W.ba.Qr, W.ba.Kr, W.ba.V, bp.g_v11f->w, soff_g, slen_g, W.ba.v11_o, nullptr, nsq_g);
                CK(cudaMemcpy(h_v11.data(), W.ba.v11_o, h_v11.size()*4, cudaMemcpyDeviceToHost));
                for (int h = 0; h < H_S3; ++h) {
                    double dot = 0, pn = 0, tn = 0;
                    for (int t = 0; t < T_gd; ++t) if (hi_vg[t]) {
                        for (int d = 0; d < HD; ++d) {
                            double p = h_v11[size_t(t)*R_ATTN + h*HD + d];
                            double y = h_rem[size_t(t)*R_ATTN + h*HD + d];
                            dot += p * y; pn += p * p; tn += y * y;
                        }
                    }
                    double r2 = (pn > 1e-12 && tn > 1e-12) ? ((dot * dot) / (pn * tn)) : 0.0;
                    if (r2 > best_hr2[h]) { best_hr2[h] = r2; best_gv[h] = graw; best_dec[h] = lam; }
                }
            }
            CK(cudaMemcpy(bp.g_v11f->w, best_gv.data(), best_gv.size()*4, cudaMemcpyHostToDevice));
            printf("    [V11-F] best_dec=");
            for (int h = 0; h < H_S3; ++h) printf("%.3f%s", best_dec[h], h + 1 == H_S3 ? "\n" : ",");
            cudaFree(d_yg);
        }
    }

    // -------------------------------------------------------------------------
    // Step 5: Exact Closed-Form W_o (512 -> 2048) across ALL train batches
    // -------------------------------------------------------------------------
    float *d_G, *d_Y, *d_yt;
    CK(cudaMalloc(&d_G, size_t(R_ATTN)*R_ATTN*4));
    CK(cudaMalloc(&d_Y, size_t(R_ATTN)*D*4));
    CK(cudaMalloc(&d_yt, size_t(T)*D*4));
    CK(cudaMemset(d_G, 0, size_t(R_ATTN)*R_ATTN*4));
    CK(cudaMemset(d_Y, 0, size_t(R_ATTN)*D*4));
    for (int b = 0; b < n_batches; ++b) {
        tr_fn(b, d_in, d_tgt, d_val);
        fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, soff_t, slen_t, sid_t, nsq_t, true, act_qat);
        const float* coq = maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, act_qat);
        k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_yt, size_t(T)*D);
        CK(cudaMemcpy(W.tmp_d, coq, size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice));
        k_t4_mask_rows<<<(size_t(T)*R_ATTN+255)/256, 256>>>(W.tmp_d, d_val, T, R_ATTN);
        k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_val, T, D);
        gemm_rm_tn(M.cub, W.tmp_d, W.tmp_d, d_G, T, R_ATTN, R_ATTN, 1.0f);
        gemm_rm_tn(M.cub, W.tmp_d, d_yt,    d_Y, T, R_ATTN, D,      1.0f);
    }
    {
        std::vector<float> hW_old(size_t(D)*R_ATTN), hW_sol;
        CK(cudaMemcpy(hW_old.data(), bp.wo->w, hW_old.size()*4, cudaMemcpyDeviceToHost));
        if (solve_mat_ridge(d_G, d_Y, R_ATTN, 1e-2, hW_sol))
            guard_blend(bp.wo, hW_old, hW_sol, "wo");
    }

    // -------------------------------------------------------------------------
    // Step 6: Cross-Cov W_u / W_g + Closed-Form W_d (512 -> 2048)
    // -------------------------------------------------------------------------
    if (!preserve_old) {
        CK(cudaMemset(d_C, 0, size_t(D)*D*4));
        float* d_Uff; CK(cudaMalloc(&d_Uff, size_t(S_INTER)*D*4));
        for (int b = 0; b < nb_stat; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, soff_t, slen_t, sid_t, nsq_t, true, act_qat);
            const float* coq = maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, act_qat);
            gemm_f32(M.cub, coq, bp.wo->wq, W.ba.ao, T, D, R_ATTN);
            k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, W.ba.ao, W.ba.x_mid, size_t(T)*D);
            k_rmsnorm_fwd<<<T, 256>>>(W.ba.x_mid, bp.ln2->w, W.ba.xn2, W.ba.ir2, T, D, RMS_EPS);
            k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn2, d_val, T, D);
            gemm_rm_tn(M.cub, W.ba.xn2, W.ba.xn2, d_C, T, D, D, 1.0f);
        }
        eig_top(d_C, bp.wu->w, S_INTER);
        k_quant_1p_rows_deq<<<S_INTER, 256>>>(bp.wu->w, bp.wu->wq, S_INTER, D);

        CK(cudaMemset(d_C, 0, size_t(D)*D*4));
        for (int b = 0; b < nb_stat; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, soff_t, slen_t, sid_t, nsq_t, true, act_qat);
            const float* coq = maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, act_qat);
            gemm_f32(M.cub, coq, bp.wo->wq, W.ba.ao, T, D, R_ATTN);
            k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, W.ba.ao, W.ba.x_mid, size_t(T)*D);
            k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, W.ba.x_mid, d_yt, size_t(T)*D);
            k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_val, T, D);
            gemm_rm_tn(M.cub, d_yt, d_yt, d_C, T, D, D, 1.0f);
        }
        eig_top(d_C, d_Uff, S_INTER);
        float* d_Mg; CK(cudaMalloc(&d_Mg, size_t(S_INTER)*D*4)); CK(cudaMemset(d_Mg, 0, size_t(S_INTER)*D*4));
        for (int b = 0; b < nb_stat; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, soff_t, slen_t, sid_t, nsq_t, true, act_qat);
            const float* coq = maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, act_qat);
            gemm_f32(M.cub, coq, bp.wo->wq, W.ba.ao, T, D, R_ATTN);
            k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, W.ba.ao, W.ba.x_mid, size_t(T)*D);
            k_rmsnorm_fwd<<<T, 256>>>(W.ba.x_mid, bp.ln2->w, W.ba.xn2, W.ba.ir2, T, D, RMS_EPS);
            k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, W.ba.x_mid, d_yt, size_t(T)*D);
            k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ba.xn2, d_val, T, D);
            k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_val, T, D);
            gemm_rm_nt(M.cub, d_yt, d_Uff, W.ba.fg, T, S_INTER, D, 0.0f);
            gemm_rm_tn(M.cub, W.ba.fg, W.ba.xn2, d_Mg, T, S_INTER, D, 1.0f);
        }
        k_t4_norm_rows<<<S_INTER, 256>>>(d_Mg, S_INTER, D);
        CK(cudaMemcpy(bp.wg->w, d_Mg, size_t(S_INTER)*D*4, cudaMemcpyDeviceToDevice));
        k_quant_1p_rows_deq<<<S_INTER, 256>>>(bp.wg->w, bp.wg->wq, S_INTER, D);
        cudaFree(d_Mg); cudaFree(d_Uff);
    }

    CK(cudaMemset(d_G, 0, size_t(S_INTER)*S_INTER*4));
    CK(cudaMemset(d_Y, 0, size_t(S_INTER)*D*4));
    for (int b = 0; b < n_batches; ++b) {
        tr_fn(b, d_in, d_tgt, d_val);
        fwd_attn_qact(M.cub, bp, W.ba, W.act_q, d_in, T, soff_t, slen_t, sid_t, nsq_t, true, act_qat);
        const float* coq = maybe_qact(W.ba.comb_o, W.act_q, T, R_ATTN, act_qat);
        gemm_f32(M.cub, coq, bp.wo->wq, W.ba.ao, T, D, R_ATTN);
        k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, W.ba.ao, W.ba.x_mid, size_t(T)*D);
        k_rmsnorm_fwd<<<T, 256>>>(W.ba.x_mid, bp.ln2->w, W.ba.xn2, W.ba.ir2, T, D, RMS_EPS);
        const float* xn2q = maybe_qact(W.ba.xn2, W.act_q, T, D, act_qat);
        gemm_f32(M.cub, xn2q, bp.wg->wq, W.ba.fg, T, S_INTER, D);
        gemm_f32(M.cub, xn2q, bp.wu->wq, W.ba.fu, T, S_INTER, D);
        k_relu2_gate_fwd<<<(size_t(T)*S_INTER+255)/256, 256>>>(W.ba.fg, W.ba.fu, W.ba.fh, size_t(T)*S_INTER);
        const float* fhq = maybe_qact(W.ba.fh, W.act_q, T, S_INTER, act_qat);
        k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, W.ba.x_mid, d_yt, size_t(T)*D);
        CK(cudaMemcpy(W.tmp_d, fhq, size_t(T)*S_INTER*4, cudaMemcpyDeviceToDevice));
        k_t4_mask_rows<<<(size_t(T)*S_INTER+255)/256, 256>>>(W.tmp_d, d_val, T, S_INTER);
        k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(d_yt, d_val, T, D);
        gemm_rm_tn(M.cub, W.tmp_d, W.tmp_d, d_G, T, S_INTER, S_INTER, 1.0f);
        gemm_rm_tn(M.cub, W.tmp_d, d_yt,    d_Y, T, S_INTER, D,       1.0f);
    }
    {
        std::vector<float> hW_old(size_t(D)*S_INTER), hW_sol;
        CK(cudaMemcpy(hW_old.data(), bp.wd->w, hW_old.size()*4, cudaMemcpyDeviceToHost));
        if (solve_mat_ridge(d_G, d_Y, S_INTER, 1e-2, hW_sol))
            guard_blend(bp.wd, hW_old, hW_sol, "wd");
    }
    auto fin_mc = guard_mse();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("    [DONE %s] guard_mse=%.5f guard_cos=%.4f (%.1fs)\n", lbl, fin_mc.mse, fin_mc.cos, el);

    cudaFree(d_G); cudaFree(d_Y); cudaFree(d_yt);
    cudaFree(d_in); cudaFree(d_tgt); cudaFree(d_dh); cudaFree(d_ctx); cudaFree(d_Udel); cudaFree(d_ystar);
    cudaFree(d_C); cudaFree(d_Weig); cudaFree(d_work); cudaFree(d_val); cudaFree(d_info);
    cudaFree(d_in_g); cudaFree(d_tgt_g); cudaFree(d_dh_g); cudaFree(d_val_g);
}

// -----------------------------------------------------------------------------
// Balanced Spherical K-Means Cl+(0,6) Router Fit (64 Orthogonal Frames!)
// -----------------------------------------------------------------------------
static void fit_cl06_router(
    TG1Model& M, Cl06Router& cr, T4WS& W, int n_batches, int T_up,
    const StreamPairFn& tr_fn, int act_qat, cusolverDnHandle_t cusol, const char* lbl
) {
    (void)cusol;
    int nb = std::min(8, n_batches);
    std::vector<float> hX; hX.reserve(size_t(nb) * T_up * D);
    float *d_in, *d_tgt; int* d_val;
    CK(cudaMalloc(&d_in, size_t(T_up)*D*4)); CK(cudaMalloc(&d_tgt, size_t(T_up)*D*4)); CK(cudaMalloc(&d_val, T_up*4));
    for (int b = 0; b < nb; ++b) {
        tr_fn(b, d_in, d_tgt, d_val);
        std::vector<float> hx(size_t(T_up)*D); std::vector<int> hv(T_up);
        CK(cudaMemcpy(hx.data(), d_in, hx.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hv.data(), d_val, T_up*4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T_up; ++t) if (hv[t]) {
            double n2 = 0; for (int d = 0; d < D; ++d) n2 += double(hx[size_t(t)*D+d])*hx[size_t(t)*D+d];
            float inv = float(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int d = 0; d < D; ++d) hX.push_back(hx[size_t(t)*D+d] * inv);
        }
    }
    int N = int(hX.size() / D);
    std::vector<float> cent(size_t(N_CL) * D, 0.0f);
    for (int c = 0; c < N_CL; ++c) {
        int r = int((uint64_t(c) * N) / N_CL);
        std::memcpy(cent.data() + size_t(c)*D, hX.data() + size_t(r)*D, size_t(D)*4);
    }
    std::vector<int> asg(N, 0), cnt(N_CL, 0);
    for (int it = 0; it < 12; ++it) {
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < N; ++i) {
            const float* xi = hX.data() + size_t(i)*D;
            int bc = 0; float bd = -1e30f;
            for (int c = 0; c < N_CL; ++c) {
                const float* crp = cent.data() + size_t(c)*D;
                float dt = 0; for (int d = 0; d < D; ++d) dt += xi[d] * crp[d];
                if (dt > bd) { bd = dt; bc = c; }
            }
            asg[i] = bc; cnt[bc]++;
        }
        std::fill(cent.begin(), cent.end(), 0.0f);
        for (int i = 0; i < N; ++i) {
            int c = asg[i];
            for (int d = 0; d < D; ++d) cent[size_t(c)*D+d] += hX[size_t(i)*D+d];
        }
        for (int c = 0; c < N_CL; ++c) {
            if (cnt[c] == 0) {
                int r = int((uint64_t(c * 131 + it * 17) * 997) % std::max(1, N));
                std::memcpy(cent.data() + size_t(c)*D, hX.data() + size_t(r)*D, size_t(D)*4);
            }
            double n2 = 0; for (int d = 0; d < D; ++d) n2 += double(cent[size_t(c)*D+d])*cent[size_t(c)*D+d];
            float inv = float(1.0 / std::sqrt(std::max(1e-12, n2)));
            for (int d = 0; d < D; ++d) cent[size_t(c)*D+d] *= inv;
        }
    }
    int act_f = 0; double ent = 0.0;
    for (int c = 0; c < N_CL; ++c) if (cnt[c] > 0) {
        act_f++; double p = double(cnt[c]) / double(std::max(1, N));
        ent -= p * std::log(p);
    }
    CK(cudaMemcpy(cr.W_cl->w, cent.data(), cent.size()*4, cudaMemcpyHostToDevice));
    k_quant_1p_rows_deq<<<N_CL, 256>>>(cr.W_cl->w, cr.W_cl->wq, N_CL, D);
    (void)act_qat; (void)W; (void)M;
    printf("    [CL06 %s] fitted spherical k-means router: active_frames=%d/64 ent=%.3f (max=%.3f)\n",
           lbl, act_f, ent, std::log(64.0));
    cudaFree(d_in); cudaFree(d_tgt); cudaFree(d_val);
}

// -----------------------------------------------------------------------------
// One-Pass 2I x 2I Expert Bank Tiler (14,400 experts -> exact Cholesky alpha!)
// -----------------------------------------------------------------------------
static void tile_moe_2i2i_onepass(
    TG1Model& M, Moe2I2IParams& mp, T4WS& W, int n_batches, int T, int T_gd,
    const StreamPairFn& tr_fn, const StreamPairFn& gd_fn,
    int act_qat, const float* d_sketch, cusolverDnHandle_t cusol, const char* lbl
) {
    auto t0 = std::chrono::steady_clock::now();
    float *d_in, *d_tgt, *d_in_g, *d_tgt_g, *d_res_t;
    int *d_val, *d_val_g;
    CK(cudaMalloc(&d_in, size_t(T)*D*4)); CK(cudaMalloc(&d_tgt, size_t(T)*D*4));
    CK(cudaMalloc(&d_res_t, size_t(T)*D*4)); CK(cudaMalloc(&d_val, T*4));
    CK(cudaMalloc(&d_in_g, size_t(T_gd)*D*4)); CK(cudaMalloc(&d_tgt_g, size_t(T_gd)*D*4));
    CK(cudaMalloc(&d_val_g, T_gd*4));

    gd_fn(0, d_in_g, d_tgt_g, d_val_g);
    auto b_pre = measure_mse_cos(W, d_in_g, d_tgt_g, d_val_g, T_gd);
    std::vector<float> h_g_old(D);
    CK(cudaMemcpy(h_g_old.data(), mp.gate_sc->w, D*4, cudaMemcpyDeviceToHost));

    // A. Balanced product-key router via streaming PCA 2048 -> 128 + 15-iter spherical k-means
    {
        float *d_C, *d_Weig, *d_work; int *d_info, lwork = 0;
        CK(cudaMalloc(&d_C, size_t(D)*D*4)); CK(cudaMemset(d_C, 0, size_t(D)*D*4));
        CK(cudaMalloc(&d_Weig, D*4)); CK(cudaMalloc(&d_info, 4));
        T4_CS(cusolverDnSsyevd_bufferSize(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_Weig, &lwork));
        CK(cudaMalloc(&d_work, size_t(lwork)*4));
        int nb = std::min(8, n_batches);
        for (int b = 0; b < nb; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            k_t4_mask_rows<<<(size_t(T)*D+255)/256, 256>>>(W.ma.xn, d_val, T, D);
            gemm_rm_tn(M.cub, W.ma.xn, W.ma.xn, d_C, T, D, D, 1.0f);
        }
        T4_CS(cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, D, d_C, D, d_Weig, d_work, lwork, d_info));
        std::vector<float> hP(size_t(R_PK)*D);
        for (int r = 0; r < R_PK; ++r) {
            int col = D - 1 - r;
            CK(cudaMemcpy(hP.data() + size_t(r)*D, d_C + size_t(col)*D, D*4, cudaMemcpyDeviceToHost));
        }
        CK(cudaMemcpy(mp.P->w, hP.data(), hP.size()*4, cudaMemcpyHostToDevice));
        k_quant_1p_rows_deq<<<R_PK, 256>>>(mp.P->w, mp.P->wq, R_PK, D);
        cudaFree(d_C); cudaFree(d_Weig); cudaFree(d_work); cudaFree(d_info);

        std::vector<float> hZ; hZ.reserve(size_t(nb)*T*R_PK);
        for (int b = 0; b < nb; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            gemm_f32(M.cub, maybe_qact(W.ma.xn, W.act_q, T, D, act_qat), mp.P->wq, W.ma.z, T, R_PK, D);
            std::vector<float> hz(size_t(T)*R_PK); std::vector<int> hv(T);
            CK(cudaMemcpy(hz.data(), W.ma.z, hz.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), d_val, T*4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) if (hv[t])
                hZ.insert(hZ.end(), hz.begin() + size_t(t)*R_PK, hz.begin() + size_t(t+1)*R_PK);
        }
        int Nz = int(hZ.size() / R_PK);
        auto fit_k = [&](int half_off, ParamT* Kp) {
            std::vector<float> X(size_t(Nz)*R_PK2), cent(size_t(N_2I)*R_PK2, 0.0f);
            for (int i = 0; i < Nz; ++i) {
                double n2 = 0;
                for (int d = 0; d < R_PK2; ++d) { float v = hZ[size_t(i)*R_PK + half_off + d]; n2 += double(v)*v; X[size_t(i)*R_PK2+d] = v; }
                float inv = float(1.0 / std::sqrt(std::max(1e-12, n2)));
                for (int d = 0; d < R_PK2; ++d) X[size_t(i)*R_PK2+d] *= inv;
            }
            for (int c = 0; c < N_2I; ++c) {
                int r = int((uint64_t(c) * Nz) / N_2I);
                std::memcpy(cent.data() + size_t(c)*R_PK2, X.data() + size_t(r)*R_PK2, size_t(R_PK2)*4);
            }
            std::vector<int> asg(Nz, 0), cnt(N_2I, 0);
            for (int it = 0; it < 15; ++it) {
                std::fill(cnt.begin(), cnt.end(), 0);
                for (int i = 0; i < Nz; ++i) {
                    const float* xi = X.data() + size_t(i)*R_PK2;
                    int bc = 0; float bd = -1e30f;
                    for (int c = 0; c < N_2I; ++c) {
                        const float* cp = cent.data() + size_t(c)*R_PK2;
                        float dt = 0; for (int d = 0; d < R_PK2; ++d) dt += xi[d]*cp[d];
                        if (dt > bd) { bd = dt; bc = c; }
                    }
                    asg[i] = bc; cnt[bc]++;
                }
                std::fill(cent.begin(), cent.end(), 0.0f);
                for (int i = 0; i < Nz; ++i) for (int d = 0; d < R_PK2; ++d) cent[size_t(asg[i])*R_PK2+d] += X[size_t(i)*R_PK2+d];
                for (int c = 0; c < N_2I; ++c) {
                    if (cnt[c] == 0) {
                        int r = int((uint64_t(c*131 + it*17)*997) % std::max(1, Nz));
                        std::memcpy(cent.data() + size_t(c)*R_PK2, X.data() + size_t(r)*R_PK2, size_t(R_PK2)*4);
                    }
                    double n2 = 0; for (int d = 0; d < R_PK2; ++d) n2 += double(cent[size_t(c)*R_PK2+d])*cent[size_t(c)*R_PK2+d];
                    float inv = float(1.0 / std::sqrt(std::max(1e-12, n2)));
                    for (int d = 0; d < R_PK2; ++d) cent[size_t(c)*R_PK2+d] *= inv;
                }
            }
            CK(cudaMemcpy(Kp->w, cent.data(), cent.size()*4, cudaMemcpyHostToDevice));
            k_quant_1p_rows_deq<<<N_2I, 256>>>(Kp->w, Kp->wq, N_2I, R_PK2);
        };
        fit_k(0, mp.K1); fit_k(R_PK2, mp.K2);
        CK(cudaMemset(mp.d_b1, 0, N_2I*4)); CK(cudaMemset(mp.d_b2, 0, N_2I*4));
    }

    // B. Cross-covariance U[bi] (120 x 32 x 2048) using residual projected onto random orthogonal sketch
    {
        float* d_Mu; CK(cudaMalloc(&d_Mu, size_t(N_2I)*R_E*D*4)); CK(cudaMemset(d_Mu, 0, size_t(N_2I)*R_E*D*4));
        float* d_sk_full; CK(cudaMalloc(&d_sk_full, size_t(D)*R_E*4));
        // Deterministic D x R_E sketch
        std::vector<float> hsk(size_t(D)*R_E); uint64_t rng = 0x9E3779B9ULL;
        for (size_t i = 0; i < hsk.size(); ++i) hsk[i] = ((float(splitmix64(rng)&0xFFFFu)/32768.0f)-1.0f) * (1.0f / std::sqrt(float(D)));
        CK(cudaMemcpy(d_sk_full, hsk.data(), hsk.size()*4, cudaMemcpyHostToDevice));
        (void)d_sketch;
        for (int b = 0; b < n_batches; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_res_t, size_t(T)*D);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ma.xn, W.act_q, T, D, act_qat);
            gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, T, R_PK, D);
            const float* zq = maybe_qact_pk(W.ma.z, W.ma.pre_moe, T, act_qat);
            gemm_strided_split_pk(M.cub, zq, mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, T);
            k_pk_2i2i_route_fwd<<<T, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, T, 0);
            gemm_rm_nn(M.cub, d_res_t, d_sk_full, W.dz_sk, T, D, R_E, 0.0f);
            k_t4_accum_mu<<<dim3(T, K_MOE), 256>>>(xnq, W.dz_sk, W.ma.idx_i, W.ma.slot_w, d_val, d_Mu, T);
        }
        k_t4_norm_rows<<<N_2I * R_E, 256>>>(d_Mu, N_2I * R_E, D);
        CK(cudaMemcpy(mp.U->w, d_Mu, size_t(N_2I)*R_E*D*4, cudaMemcpyDeviceToDevice));
        k_quant_1p_rows_deq<<<N_2I * R_E, 256>>>(mp.U->w, mp.U->wq, N_2I * R_E, D);
        cudaFree(d_Mu); cudaFree(d_sk_full);
    }

    // C. Exact closed-form V[bj] (120 x 32 x 32 double Cholesky)
    {
        float *d_Gv, *d_Yv; int* d_cnt;
        CK(cudaMalloc(&d_Gv, size_t(N_2I)*R_E*R_E*4)); CK(cudaMemset(d_Gv, 0, size_t(N_2I)*R_E*R_E*4));
        CK(cudaMalloc(&d_Yv, size_t(N_2I)*R_E*D*4));   CK(cudaMemset(d_Yv, 0, size_t(N_2I)*R_E*D*4));
        CK(cudaMalloc(&d_cnt, N_2I*4));                CK(cudaMemset(d_cnt, 0, N_2I*4));
        for (int b = 0; b < n_batches; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_res_t, size_t(T)*D);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ma.xn, W.act_q, T, D, act_qat);
            gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, T, R_PK, D);
            const float* zq = maybe_qact_pk(W.ma.z, W.ma.pre_moe, T, act_qat);
            gemm_strided_split_pk(M.cub, zq, mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, T);
            k_pk_2i2i_route_fwd<<<T, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, T, 0);
            k_t4_accum_v_stats<<<dim3(T, K_MOE), 256>>>(xnq, mp.U->wq, mp.alpha->w, d_res_t, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, d_val, d_Gv, d_Yv, d_cnt, 0, T);
        }
        std::vector<float> hGv(size_t(N_2I)*R_E*R_E), hYv(size_t(N_2I)*R_E*D), hV(size_t(N_2I)*R_E*D, 0.0f);
        std::vector<int> hcnt(N_2I);
        CK(cudaMemcpy(hGv.data(), d_Gv, hGv.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hYv.data(), d_Yv, hYv.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hcnt.data(), d_cnt, N_2I*4, cudaMemcpyDeviceToHost));
        std::vector<double> G64(R_E*R_E), Y64(R_E*D), X64(R_E*D);
        int solved = 0;
        for (int bj = 0; bj < N_2I; ++bj) {
            if (hcnt[bj] < 4) continue;
            double tr = 0.0;
            for (int r = 0; r < R_E; ++r) {
                for (int c = 0; c < R_E; ++c) G64[r*R_E+c] = double(hGv[(size_t(bj)*R_E+r)*R_E+c]);
                tr += G64[r*R_E+r];
            }
            double lam = 1e-2 * (tr / double(R_E)) + 1e-6;
            for (int i = 0; i < R_E*D; ++i) Y64[i] = double(hYv[size_t(bj)*R_E*D+i]);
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

    // D. Exact batched GPU 14,400 x 32x32 alpha[bi, bj]
    int act_e = 0;
    {
        float *d_GramV, *d_Aal, *d_bal, *d_xal; int* d_ce;
        CK(cudaMalloc(&d_GramV, size_t(N_2I)*R_E*R_E*4));
        CK(cudaMalloc(&d_Aal, size_t(NE_2I2I)*R_E*R_E*4)); CK(cudaMemset(d_Aal, 0, size_t(NE_2I2I)*R_E*R_E*4));
        CK(cudaMalloc(&d_bal, size_t(NE_2I2I)*R_E*4));     CK(cudaMemset(d_bal, 0, size_t(NE_2I2I)*R_E*4));
        CK(cudaMalloc(&d_xal, size_t(NE_2I2I)*R_E*4));
        CK(cudaMalloc(&d_ce, NE_2I2I*4));                  CK(cudaMemset(d_ce, 0, NE_2I2I*4));
        k_t4_compute_gram_v<<<dim3(N_2I, R_E), 256>>>(mp.V->wq, d_GramV);
        for (int b = 0; b < n_batches; ++b) {
            tr_fn(b, d_in, d_tgt, d_val);
            k_t4_sub<<<(size_t(T)*D+255)/256, 256>>>(d_tgt, d_in, d_res_t, size_t(T)*D);
            k_rmsnorm_fwd<<<T, 256>>>(d_in, mp.ln->w, W.ma.xn, W.ma.ir, T, D, RMS_EPS);
            const float* xnq = maybe_qact(W.ma.xn, W.act_q, T, D, act_qat);
            gemm_f32(M.cub, xnq, mp.P->wq, W.ma.z, T, R_PK, D);
            const float* zq = maybe_qact_pk(W.ma.z, W.ma.pre_moe, T, act_qat);
            gemm_strided_split_pk(M.cub, zq, mp.K1->wq, mp.K2->wq, W.ma.s1, W.ma.s2, T);
            k_pk_2i2i_route_fwd<<<T, 1>>>(W.ma.s1, W.ma.s2, mp.d_b1, mp.d_b2, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, nullptr, nullptr, T, 0);
            k_t4_accum_alpha_stats<<<dim3(T, K_MOE), 256>>>(xnq, mp.U->wq, mp.V->wq, d_GramV, d_res_t, W.ma.idx_i, W.ma.idx_j, W.ma.slot_w, d_val, d_Aal, d_bal, d_ce, T);
        }
        k_t4_batched_chol32<<<NE_2I2I, 32>>>(d_Aal, d_bal, d_xal, NE_2I2I, 0.05f, 1e-4f);
        std::vector<int> hce(NE_2I2I); std::vector<float> hx(size_t(NE_2I2I)*R_E);
        CK(cudaMemcpy(hce.data(), d_ce, NE_2I2I*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hx.data(), d_xal, hx.size()*4, cudaMemcpyDeviceToHost));
        for (int e = 0; e < NE_2I2I; ++e) {
            if (hce[e] >= 2) {
                act_e++;
                for (int r = 0; r < R_E; ++r) {
                    float v = std::max(-4.0f, std::min(4.0f, hx[size_t(e)*R_E+r]));
                    hx[size_t(e)*R_E+r] = std::isfinite(v) ? v : 0.0f;
                }
            } else {
                for (int r = 0; r < R_E; ++r) hx[size_t(e)*R_E+r] = 0.0f;
            }
        }
        CK(cudaMemcpy(mp.alpha->w, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
        cudaFree(d_GramV); cudaFree(d_Aal); cudaFree(d_bal); cudaFree(d_xal); cudaFree(d_ce);
    }

    // E. Closed-form gate_sc on guard_traj + monotonic MSE line-search
    std::vector<float> ones(D, 1.0f);
    CK(cudaMemcpy(mp.gate_sc->w, ones.data(), D*4, cudaMemcpyHostToDevice));
    fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in_g, T_gd, true, act_qat);
    k_t4_sub<<<(size_t(T_gd)*D+255)/256, 256>>>(W.ma.out, d_in_g, W.tmp_d, size_t(T_gd)*D);
    k_t4_sub<<<(size_t(T_gd)*D+255)/256, 256>>>(d_tgt_g, d_in_g, W.tmp_d2, size_t(T_gd)*D);
    CK(cudaMemset(W.d_num, 0, 8)); CK(cudaMemset(W.d_den, 0, 8));
    k_t4_dot2_masked<<<128, 256>>>(W.tmp_d, W.tmp_d2, d_val_g, W.d_num, W.d_den, T_gd);
    double num = 0, den = 0;
    CK(cudaMemcpy(&num, W.d_num, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&den, W.d_den, 8, cudaMemcpyDeviceToHost));
    float g_opt = (den > 1e-12) ? float(std::max(0.0, std::min(1.5, num / den))) : 0.0f;
    std::vector<float> g_new(D, g_opt);
    CK(cudaMemcpy(mp.gate_sc->w, g_new.data(), D*4, cudaMemcpyHostToDevice));
    fwd_moe_qact(M.cub, mp, W.ma, W.act_q, d_in_g, T_gd, true, act_qat);
    auto b_post = measure_mse_cos(W, W.ma.out, d_tgt_g, d_val_g, T_gd);
    if (b_post.mse >= b_pre.mse) {
        std::fill(g_new.begin(), g_new.end(), 0.0f);
        CK(cudaMemcpy(mp.gate_sc->w, g_new.data(), D*4, cudaMemcpyHostToDevice));
        b_post = b_pre;
        g_opt = 0.0f;
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("    [MOE %s] active_exp=%d/14400 gate_sc=%.4f guard_mse %.5f -> %.5f (d=%+.5f, %.1fs)\n",
           lbl, act_e, g_opt, b_pre.mse, b_post.mse, b_post.mse - b_pre.mse, el);
    cudaFree(d_in); cudaFree(d_tgt); cudaFree(d_res_t); cudaFree(d_val);
    cudaFree(d_in_g); cudaFree(d_tgt_g); cudaFree(d_val_g);
}

// -----------------------------------------------------------------------------
// Mode 2: --mode project-s3 (Cascaded Qwen4-35B -> Exact .uorlh2, ZERO Backprop)
// -----------------------------------------------------------------------------
static int run_project_s3(
    const std::string& bank_path, const std::string& ro_path, const std::string& traj_dir,
    const std::string& variant, int act_qat_raw, const std::string& out_ckpt
) {
    bool full_s3 = (variant == "full-s3");
    int act_qat = normalize_act_qat(act_qat_raw);
    printf("=== T4 PROJECT-S3: ONE-PASS QWEN4-35B -> UORL-H v2 (.uorlh2, ZERO BACKPROP) ===\n");
    printf("variant=%s act_qat=INT%d out_ckpt=%s\n", variant.c_str(), act_qat, out_ckpt.c_str());
    print_exact_budget();

    TrajSet tr_train, tr_guard, tr_val;
    printf("[load] traj_train.bin, traj_guard.bin, traj_val.bin...\n"); fflush(stdout);
    tr_train.load(traj_dir + "/traj_train.bin");
    tr_guard.load(traj_dir + "/traj_guard.bin");
    tr_val.load(traj_dir + "/traj_val.bin");
    printf("[load] train=%u seqs (%u T) guard=%u seqs (%u T) val=%u seqs (%u T)\n",
           tr_train.hdr.n_seqs, tr_train.hdr.total_T, tr_guard.hdr.n_seqs, tr_guard.hdr.total_T,
           tr_val.hdr.n_seqs, tr_val.hdr.total_T);

    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init(); cache_all_1p(M);
    ReadoutTargetOp rop; rop.build(fa, M.cub);
    cusolverDnHandle_t cusol; T4_CS(cusolverDnCreate(&cusol));

    constexpr int B = 16, S = MAX_SEQ, T = B * S, T_up = T / CHUNK_S;
    int n_batches = int(tr_train.hdr.n_seqs / B);
    int T_gd = int(tr_guard.hdr.total_T), T_gd_up = T_gd / CHUNK_S;
    T4WS W; W.alloc(std::max(T, T_gd));
    SeqMeta sm_tr, sm_gd;
    sm_tr.alloc_max(T, B);
    sm_gd.alloc_max(T_gd, int(tr_guard.hdr.n_seqs));
    {
        std::vector<int> o(B), l(B);
        for (int i = 0; i < B; ++i) { o[i] = i * S; l[i] = S; }
        sm_tr.upload(o, l, T);
        std::vector<int> og(tr_guard.hdr.n_seqs), lg(tr_guard.hdr.n_seqs);
        for (uint32_t i = 0; i < tr_guard.hdr.n_seqs; ++i) { og[i] = tr_guard.seq_off[i]; lg[i] = tr_guard.seq_len[i]; }
        sm_gd.upload(og, lg, T_gd);
    }

    auto t_all = std::chrono::steady_clock::now();
    // Helper: upload teacher boundary slice bi for batch b (or guard) -> float32 on GPU
    auto load_tr_bound = [&](int bi, int b, float* dst) {
        __half* d16 = nullptr; CK(cudaMalloc(&d16, size_t(T)*D*2));
        CK(cudaMemcpy(d16, tr_train.bound_ptr(bi, size_t(b)*T), size_t(T)*D*2, cudaMemcpyHostToDevice));
        k_t4_f16_to_f32<<<(size_t(T)*D+255)/256, 256>>>(d16, dst, size_t(T)*D);
        cudaFree(d16);
    };
    auto load_gd_bound = [&](int bi, float* dst) {
        __half* d16 = nullptr; CK(cudaMalloc(&d16, size_t(T_gd)*D*2));
        CK(cudaMemcpy(d16, tr_guard.bound_ptr(bi, 0), size_t(T_gd)*D*2, cudaMemcpyHostToDevice));
        k_t4_f16_to_f32<<<(size_t(T_gd)*D+255)/256, 256>>>(d16, dst, size_t(T_gd)*D);
        cudaFree(d16);
    };
    auto load_tr_val_toks = [&](int b, int* d_tk, int* d_va) {
        CK(cudaMemcpy(d_tk, tr_train.toks.data() + size_t(b)*T, size_t(T)*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_va, tr_train.valid.data() + size_t(b)*T, size_t(T)*4, cudaMemcpyHostToDevice));
    };
    int *d_tk_tr, *d_va_tr, *d_tk_gd, *d_va_gd, *d_va_up_tr, *d_va_up_gd;
    CK(cudaMalloc(&d_tk_tr, T*4)); CK(cudaMalloc(&d_va_tr, T*4));
    CK(cudaMalloc(&d_tk_gd, T_gd*4)); CK(cudaMalloc(&d_va_gd, T_gd*4));
    CK(cudaMalloc(&d_va_up_tr, T_up*4)); CK(cudaMalloc(&d_va_up_gd, T_gd_up*4));
    CK(cudaMemcpy(d_tk_gd, tr_guard.toks.data(), size_t(T_gd)*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_va_gd, tr_guard.valid.data(), size_t(T_gd)*4, cudaMemcpyHostToDevice));

    // =========================================================================
    // STAGE 1: bot (blk[0]): emb_2p -> H^(8) (boundary 1)
    // =========================================================================
    auto fn_bot_tr = [&](int b, float* d_in, float* d_tgt, int* d_val) {
        load_tr_val_toks(b, d_tk_tr, d_val);
        k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, d_tk_tr, d_in, T, D);
        load_tr_bound(1, b, d_tgt);
    };
    auto fn_bot_gd = [&](int, float* d_in, float* d_tgt, int* d_val) {
        CK(cudaMemcpy(d_val, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
        k_embed_gather_f32<<<(size_t(T_gd)*D+255)/256, 256>>>(fa.d_emb_2p, d_tk_gd, d_in, T_gd, D);
        load_gd_bound(1, d_tgt);
    };
    solve_block_s3_onepass(M, M.blk[0], W, sm_tr, sm_gd, n_batches, T, T_gd, fn_bot_tr, fn_bot_gd, act_qat, full_s3, cusol, "bot->H8");

    // Precompute cached student bot_out on host (__half) for all train & guard batches -> ultra-fast cascade!
    std::vector<__half> bot_tr_h(size_t(tr_train.hdr.total_T)*D), bot_gd_h(size_t(T_gd)*D);
    {
        __half* d16; CK(cudaMalloc(&d16, size_t(std::max(T, T_gd))*D*2));
        for (int b = 0; b < n_batches; ++b) {
            load_tr_val_toks(b, d_tk_tr, d_va_tr);
            k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, d_tk_tr, W.emb, T, D);
            fwd_block_qact(M.cub, M.blk[0], W.ba, W.act_q, W.emb, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, true, act_qat);
            k_t4_f32_to_f16<<<(size_t(T)*D+255)/256, 256>>>(W.ba.out, d16, size_t(T)*D);
            CK(cudaMemcpy(bot_tr_h.data() + size_t(b)*T*D, d16, size_t(T)*D*2, cudaMemcpyDeviceToHost));
        }
        k_embed_gather_f32<<<(size_t(T_gd)*D+255)/256, 256>>>(fa.d_emb_2p, d_tk_gd, W.emb, T_gd, D);
        fwd_block_qact(M.cub, M.blk[0], W.ba, W.act_q, W.emb, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, true, act_qat);
        k_t4_f32_to_f16<<<(size_t(T_gd)*D+255)/256, 256>>>(W.ba.out, d16, size_t(T_gd)*D);
        CK(cudaMemcpy(bot_gd_h.data(), d16, size_t(T_gd)*D*2, cudaMemcpyDeviceToHost));
        cudaFree(d16);
    }

    auto load_cached_tr = [&](const std::vector<__half>& buf, int b, int rows, float* dst) {
        __half* d16; CK(cudaMalloc(&d16, size_t(rows)*D*2));
        CK(cudaMemcpy(d16, buf.data() + size_t(b)*rows*D, size_t(rows)*D*2, cudaMemcpyHostToDevice));
        k_t4_f16_to_f32<<<(size_t(rows)*D+255)/256, 256>>>(d16, dst, size_t(rows)*D);
        cudaFree(d16);
    };
    auto load_cached_gd = [&](const std::vector<__half>& buf, int rows, float* dst) {
        __half* d16; CK(cudaMalloc(&d16, size_t(rows)*D*2));
        CK(cudaMemcpy(d16, buf.data(), size_t(rows)*D*2, cudaMemcpyHostToDevice));
        k_t4_f16_to_f32<<<(size_t(rows)*D+255)/256, 256>>>(d16, dst, size_t(rows)*D);
        cudaFree(d16);
    };

    // =========================================================================
    // STAGE 2: Upper-R4 Stage 3B (m=0..3 targeting chunk-pooled H16, H24, H32, H40)
    // =========================================================================
    std::vector<__half> up_tr_h(size_t(n_batches)*T_up*D), up_gd_h(size_t(T_gd_up)*D);
    {
        __half* d16; CK(cudaMalloc(&d16, size_t(std::max(T_up, T_gd_up))*D*2));
        for (int b = 0; b < n_batches; ++b) {
            load_cached_tr(bot_tr_h, b, T, W.tmp_d);
            k_chunk_pool_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.tmp_d, W.h_up_pool, T_up, D);
            k_t4_f32_to_f16<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_pool, d16, size_t(T_up)*D);
            CK(cudaMemcpy(up_tr_h.data() + size_t(b)*T_up*D, d16, size_t(T_up)*D*2, cudaMemcpyDeviceToHost));
        }
        load_cached_gd(bot_gd_h, T_gd, W.tmp_d);
        k_chunk_pool_fwd<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.tmp_d, W.h_up_pool, T_gd_up, D);
        k_t4_f32_to_f16<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.h_up_pool, d16, size_t(T_gd_up)*D);
        CK(cudaMemcpy(up_gd_h.data(), d16, size_t(T_gd_up)*D*2, cudaMemcpyDeviceToHost));
        cudaFree(d16);
    }

    int up_tgt_b[N_UP_M] = {2, 3, 4, 5}; // H16, H24, H32, H40
    for (int m = 0; m < N_UP_M; ++m) {
        int tb = up_tgt_b[m];
        char lbl[32]; snprintf(lbl, sizeof(lbl), "up_m%d->H%d", m, B_LAYERS[tb]);
        auto fn_up_in_tr = [&](int b, float* d_in, float* d_tgt, int* d_val) {
            load_cached_tr(up_tr_h, b, T_up, d_in);
            CK(cudaMemcpy(d_va_tr, tr_train.valid.data() + size_t(b)*T, size_t(T)*4, cudaMemcpyHostToDevice));
            load_tr_bound(tb, b, W.tmp_d);
            k_t4_chunk_pool_masked<<<T_up, 256>>>(W.tmp_d, d_va_tr, d_tgt, d_val, T_up);
        };
        auto fn_up_in_gd = [&](int, float* d_in, float* d_tgt, int* d_val) {
            load_cached_gd(up_gd_h, T_gd_up, d_in);
            load_gd_bound(tb, W.tmp_d);
            k_t4_chunk_pool_masked<<<T_gd_up, 256>>>(W.tmp_d, d_va_gd, d_tgt, d_val, T_gd_up);
        };
        if (full_s3) {
            fit_cl06_router(M, M.clr[m], W, n_batches, T_up, fn_up_in_tr, act_qat, cusol, lbl);
        }
        // Fit physical block up0 (m=0,2) / up1 (m=1,3) in rotated Cl+(0,6) frame!
        auto fn_blk_tr = [&](int b, float* d_in, float* d_tgt, int* d_val) {
            fn_up_in_tr(b, W.tmp_d2, W.dh_f, d_val);
            if (full_s3) {
                const float* huq = maybe_qact(W.tmp_d2, W.act_q, T_up, D, act_qat);
                gemm_f32(M.cub, huq, M.clr[m].W_cl->wq, W.ba.cl_logits, T_up, N_CL, D);
                k_cl06_route_fwd<<<T_up, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_up, 0);
                k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.tmp_d2, W.ba.cl_f, d_in, T_up, D, 0);
                k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.dh_f,   W.ba.cl_f, d_tgt, T_up, D, 0);
            } else {
                k_cl06_apply_static<<<(size_t(T_up)*D+255)/256, 256>>>(W.tmp_d2, d_in, T_up, D, M.static_frames[m]);
                k_cl06_apply_static<<<(size_t(T_up)*D+255)/256, 256>>>(W.dh_f,   d_tgt, T_up, D, M.static_frames[m]);
            }
        };
        auto fn_blk_gd = [&](int, float* d_in, float* d_tgt, int* d_val) {
            fn_up_in_gd(0, W.tmp_d2, W.dh_f, d_val);
            if (full_s3) {
                const float* huq = maybe_qact(W.tmp_d2, W.act_q, T_gd_up, D, act_qat);
                gemm_f32(M.cub, huq, M.clr[m].W_cl->wq, W.ba.cl_logits, T_gd_up, N_CL, D);
                k_cl06_route_fwd<<<T_gd_up, 1>>>(W.ba.cl_logits, M.clr[m].d_bias, W.ba.cl_f, W.ba.cl_g, nullptr, T_gd_up, 0);
                k_cl06_apply_dyn<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.tmp_d2, W.ba.cl_f, d_in, T_gd_up, D, 0);
                k_cl06_apply_dyn<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.dh_f,   W.ba.cl_f, d_tgt, T_gd_up, D, 0);
            } else {
                k_cl06_apply_static<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.tmp_d2, d_in, T_gd_up, D, M.static_frames[m]);
                k_cl06_apply_static<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.dh_f,   d_tgt, T_gd_up, D, M.static_frames[m]);
            }
        };
        solve_block_s3_onepass(M, M.blk[1 + (m & 1)], W, sm_tr, sm_gd, n_batches, T_up, T_gd_up,
                               fn_blk_tr, fn_blk_gd, act_qat, full_s3, cusol, lbl, /*preserve_old=*/(m >= 2));

        // Tile chunk-rate 2I x 2I moe[m] on post-Cl06 output
        auto fn_moe_tr = [&](int b, float* d_in, float* d_tgt, int* d_val) {
            fn_up_in_tr(b, W.tmp_d2, d_tgt, d_val);
            fwd_upper_cl06_step(M, W, sm_tr, m, W.tmp_d2, true, act_qat, full_s3, d_in);
        };
        auto fn_moe_gd = [&](int, float* d_in, float* d_tgt, int* d_val) {
            fn_up_in_gd(0, W.tmp_d2, d_tgt, d_val);
            fwd_upper_cl06_step(M, W, sm_gd, m, W.tmp_d2, true, act_qat, full_s3, d_in);
        };
        tile_moe_2i2i_onepass(M, M.moe[m], W, n_batches, T_up, T_gd_up, fn_moe_tr, fn_moe_gd, act_qat, rop.d_sketch, cusol, lbl);

        // Advance cached up_tr_h & up_gd_h
        __half* d16; CK(cudaMalloc(&d16, size_t(std::max(T_up, T_gd_up))*D*2));
        for (int b = 0; b < n_batches; ++b) {
            load_cached_tr(up_tr_h, b, T_up, W.tmp_d2);
            fwd_upper_cl06_step(M, W, sm_tr, m, W.tmp_d2, true, act_qat, full_s3, W.ma.pre_moe);
            fwd_moe_qact(M.cub, M.moe[m], W.ma, W.act_q, W.ma.pre_moe, T_up, true, act_qat);
            k_t4_f32_to_f16<<<(size_t(T_up)*D+255)/256, 256>>>(W.ma.out, d16, size_t(T_up)*D);
            CK(cudaMemcpy(up_tr_h.data() + size_t(b)*T_up*D, d16, size_t(T_up)*D*2, cudaMemcpyDeviceToHost));
        }
        load_cached_gd(up_gd_h, T_gd_up, W.tmp_d2);
        fwd_upper_cl06_step(M, W, sm_gd, m, W.tmp_d2, true, act_qat, full_s3, W.ma.pre_moe);
        fwd_moe_qact(M.cub, M.moe[m], W.ma, W.act_q, W.ma.pre_moe, T_gd_up, true, act_qat);
        k_t4_f32_to_f16<<<(size_t(T_gd_up)*D+255)/256, 256>>>(W.ma.out, d16, size_t(T_gd_up)*D);
        CK(cudaMemcpy(up_gd_h.data(), d16, size_t(T_gd_up)*D*2, cudaMemcpyDeviceToHost));
        cudaFree(d16);
    }

    // =========================================================================
    // STAGE 3: Causal Upper Injection w_up_inj -> H^(24) (boundary 3)
    // =========================================================================
    {
        double *d_in_n, *d_in_d;
        CK(cudaMalloc(&d_in_n, D*8)); CK(cudaMemset(d_in_n, 0, D*8));
        CK(cudaMalloc(&d_in_d, D*8)); CK(cudaMemset(d_in_d, 0, D*8));
        for (int b = 0; b < n_batches; ++b) {
            load_cached_tr(bot_tr_h, b, T, W.tmp_d);
            load_cached_tr(up_tr_h, b, T_up, W.h_up_cur[N_UP_M]);
            load_tr_bound(3, b, W.tmp_d2);
            CK(cudaMemcpy(d_va_tr, tr_train.valid.data() + size_t(b)*T, size_t(T)*4, cudaMemcpyHostToDevice));
            k_t4_inj_stats<<<(D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], W.tmp_d2, sm_tr.d_pos, d_va_tr, d_in_n, d_in_d, T);
        }
        std::vector<double> hn(D), hd(D); std::vector<float> hw(D, 0.0f);
        CK(cudaMemcpy(hn.data(), d_in_n, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hd.data(), d_in_d, D*8, cudaMemcpyDeviceToHost));
        double mean_w = 0;
        for (int d = 0; d < D; ++d) {
            double w = (hd[d] > 1e-8) ? (hn[d] / (hd[d] + 1e-3 * hd[d])) : 0.0;
            w = std::max(-1.0, std::min(1.0, w));
            hw[d] = float(w); mean_w += std::fabs(w);
        }
        CK(cudaMemcpy(M.w_up_inj->w, hw.data(), D*4, cudaMemcpyHostToDevice));
        cudaFree(d_in_n); cudaFree(d_in_d);
        load_cached_gd(bot_gd_h, T_gd, W.tmp_d);
        load_cached_gd(up_gd_h, T_gd_up, W.h_up_cur[N_UP_M]);
        load_gd_bound(3, W.tmp_d2);
        auto m0 = measure_mse_cos(W, W.tmp_d, W.tmp_d2, d_va_gd, T_gd);
        k_causal_inject_fwd<<<(size_t(T_gd)*D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm_gd.d_pos, W.h_inj, T_gd, D);
        auto m1 = measure_mse_cos(W, W.h_inj, W.tmp_d2, d_va_gd, T_gd);
        if (m1.mse >= m0.mse) {
            std::fill(hw.begin(), hw.end(), 0.0f);
            CK(cudaMemcpy(M.w_up_inj->w, hw.data(), D*4, cudaMemcpyHostToDevice));
            printf("\n  [INJ] guard rejected (%.5f >= %.5f) -> w_up_inj=0\n", m1.mse, m0.mse);
        } else {
            printf("\n  [INJ] mean|w|=%.4f guard_mse %.5f -> %.5f (d=%+.5f, cos %.4f -> %.4f)\n",
                   mean_w / D, m0.mse, m1.mse, m1.mse - m0.mse, m0.cos, m1.cos);
        }
    }

    // =========================================================================
    // STAGE 4: top0 (blk[3]): h_inj -> H^(32) (boundary 4)
    // =========================================================================
    auto fn_top0_tr = [&](int b, float* d_in, float* d_tgt, int* d_val) {
        load_tr_val_toks(b, d_tk_tr, d_val);
        load_cached_tr(bot_tr_h, b, T, W.tmp_d);
        load_cached_tr(up_tr_h, b, T_up, W.h_up_cur[N_UP_M]);
        k_causal_inject_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm_tr.d_pos, d_in, T, D);
        load_tr_bound(4, b, d_tgt);
    };
    auto fn_top0_gd = [&](int, float* d_in, float* d_tgt, int* d_val) {
        CK(cudaMemcpy(d_val, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
        load_cached_gd(bot_gd_h, T_gd, W.tmp_d);
        load_cached_gd(up_gd_h, T_gd_up, W.h_up_cur[N_UP_M]);
        k_causal_inject_fwd<<<(size_t(T_gd)*D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm_gd.d_pos, d_in, T_gd, D);
        load_gd_bound(4, d_tgt);
    };
    solve_block_s3_onepass(M, M.blk[3], W, sm_tr, sm_gd, n_batches, T, T_gd, fn_top0_tr, fn_top0_gd, act_qat, full_s3, cusol, "top0->H32");

    // Cache top0_out on host (__half)
    std::vector<__half> top0_tr_h(size_t(tr_train.hdr.total_T)*D), top0_gd_h(size_t(T_gd)*D);
    {
        __half* d16; CK(cudaMalloc(&d16, size_t(std::max(T, T_gd))*D*2));
        for (int b = 0; b < n_batches; ++b) {
            fn_top0_tr(b, W.h_inj, W.tmp_d2, d_va_tr);
            fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, true, act_qat);
            k_t4_f32_to_f16<<<(size_t(T)*D+255)/256, 256>>>(W.ba.out, d16, size_t(T)*D);
            CK(cudaMemcpy(top0_tr_h.data() + size_t(b)*T*D, d16, size_t(T)*D*2, cudaMemcpyDeviceToHost));
        }
        fn_top0_gd(0, W.h_inj, W.tmp_d2, d_va_gd);
        fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, true, act_qat);
        k_t4_f32_to_f16<<<(size_t(T_gd)*D+255)/256, 256>>>(W.ba.out, d16, size_t(T_gd)*D);
        CK(cudaMemcpy(top0_gd_h.data(), d16, size_t(T_gd)*D*2, cudaMemcpyDeviceToHost));
        cudaFree(d16);
    }

    // =========================================================================
    // STAGE 5: moe[4] (Lower-R4 token-rate 2I x 2I): top0_out -> H^(40) (boundary 5)
    // =========================================================================
    auto fn_moe4_tr = [&](int b, float* d_in, float* d_tgt, int* d_val) {
        load_tr_val_toks(b, d_tk_tr, d_val);
        load_cached_tr(top0_tr_h, b, T, d_in);
        load_tr_bound(5, b, d_tgt);
    };
    auto fn_moe4_gd = [&](int, float* d_in, float* d_tgt, int* d_val) {
        CK(cudaMemcpy(d_val, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
        load_cached_gd(top0_gd_h, T_gd, d_in);
        load_gd_bound(5, d_tgt);
    };
    tile_moe_2i2i_onepass(M, M.moe[N_UP_M], W, n_batches, T, T_gd, fn_moe4_tr, fn_moe4_gd, act_qat, rop.d_sketch, cusol, "moe4->H40");

    // Cache moe4_out on host (__half)
    std::vector<__half> m4_tr_h(size_t(tr_train.hdr.total_T)*D), m4_gd_h(size_t(T_gd)*D);
    {
        __half* d16; CK(cudaMalloc(&d16, size_t(std::max(T, T_gd))*D*2));
        for (int b = 0; b < n_batches; ++b) {
            load_cached_tr(top0_tr_h, b, T, W.tmp_d2);
            fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T, true, act_qat);
            k_t4_f32_to_f16<<<(size_t(T)*D+255)/256, 256>>>(W.ma.out, d16, size_t(T)*D);
            CK(cudaMemcpy(m4_tr_h.data() + size_t(b)*T*D, d16, size_t(T)*D*2, cudaMemcpyDeviceToHost));
        }
        load_cached_gd(top0_gd_h, T_gd, W.tmp_d2);
        fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, T_gd, true, act_qat);
        k_t4_f32_to_f16<<<(size_t(T_gd)*D+255)/256, 256>>>(W.ma.out, d16, size_t(T_gd)*D);
        CK(cudaMemcpy(m4_gd_h.data(), d16, size_t(T_gd)*D*2, cudaMemcpyDeviceToHost));
        cudaFree(d16);
    }

    // =========================================================================
    // STAGE 6: top1 (blk[4]): moe4_out -> H^(40) (boundary 5)
    // =========================================================================
    auto fn_top1_tr = [&](int b, float* d_in, float* d_tgt, int* d_val) {
        load_tr_val_toks(b, d_tk_tr, d_val);
        load_cached_tr(m4_tr_h, b, T, d_in);
        load_tr_bound(5, b, d_tgt);
    };
    auto fn_top1_gd = [&](int, float* d_in, float* d_tgt, int* d_val) {
        CK(cudaMemcpy(d_val, d_va_gd, T_gd*4, cudaMemcpyDeviceToDevice));
        load_cached_gd(m4_gd_h, T_gd, d_in);
        load_gd_bound(5, d_tgt);
    };
    solve_block_s3_onepass(M, M.blk[4], W, sm_tr, sm_gd, n_batches, T, T_gd, fn_top1_tr, fn_top1_gd, act_qat, full_s3, cusol, "top1->H40");

    // =========================================================================
    // STAGE 7: Closed-Form sc_out / b_out Per-Channel Ridge Adapter -> H^(40)
    // =========================================================================
    {
        double *dsx, *dsx2, *dsy, *dsxy; int* dcnt;
        CK(cudaMalloc(&dsx, D*8)); CK(cudaMemset(dsx, 0, D*8));
        CK(cudaMalloc(&dsx2, D*8)); CK(cudaMemset(dsx2, 0, D*8));
        CK(cudaMalloc(&dsy, D*8)); CK(cudaMemset(dsy, 0, D*8));
        CK(cudaMalloc(&dsxy, D*8)); CK(cudaMemset(dsxy, 0, D*8));
        CK(cudaMalloc(&dcnt, 4)); CK(cudaMemset(dcnt, 0, 4));
        for (int b = 0; b < n_batches; ++b) {
            fn_top1_tr(b, W.tmp_d2, W.dh_f, d_va_tr);
            fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.tmp_d2, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, true, act_qat);
            k_rmsnorm_fwd<<<T, 256>>>(W.ba.out, M.ln_out->w, W.h_norm, W.ir_out, T, D, RMS_EPS);
            k_t4_affine_stats<<<(D+255)/256, 256>>>(W.h_norm, W.dh_f, d_va_tr, dsx, dsx2, dsy, dsxy, dcnt, T);
        }
        std::vector<double> sx(D), sx2(D), sy(D), sxy(D); int cnt = 0;
        CK(cudaMemcpy(sx.data(), dsx, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sx2.data(), dsx2, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sy.data(), dsy, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sxy.data(), dsxy, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&cnt, dcnt, 4, cudaMemcpyDeviceToHost));
        std::vector<float> hsc(D, 1.0f), hb(D, 0.0f);
        for (int d = 0; d < D; ++d) {
            double n = double(std::max(1, cnt));
            double mx = sx[d]/n, my = sy[d]/n;
            double var = std::max(1e-8, sx2[d]/n - mx*mx);
            double cov = sxy[d]/n - mx*my;
            double a = cov / (var + 1e-4);
            double c = my - a * mx;
            hsc[d] = float(std::max(-50.0, std::min(50.0, a)));
            hb[d]  = float(std::max(-50.0, std::min(50.0, c)));
        }
        CK(cudaMemcpy(M.sc_out->w, hsc.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(M.b_out->w,  hb.data(),  D*4, cudaMemcpyHostToDevice));
        cudaFree(dsx); cudaFree(dsx2); cudaFree(dsy); cudaFree(dsxy); cudaFree(dcnt);
        fn_top1_gd(0, W.tmp_d2, W.dh_f, d_va_gd);
        fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.tmp_d2, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, true, act_qat);
        k_rmsnorm_fwd<<<T_gd, 256>>>(W.ba.out, M.ln_out->w, W.h_norm, W.ir_out, T_gd, D, RMS_EPS);
        k_affine_fwd<<<(size_t(T_gd)*D+255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, T_gd, D);
        auto maf = measure_mse_cos(W, W.h_final, W.dh_f, d_va_gd, T_gd);
        printf("\n  [AFFINE->H40] guard_mse=%.5f guard_cos=%.4f\n", maf.mse, maf.cos);
    }

    auto v_pre = eval_t4_val(M, fa, W, tr_val, act_qat, true, full_s3);
    printf("\n[VAL-BEFORE-GN-POLISH] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% top1_rec=%.2f%% H40_mse=%.5f H40_cos=%.4f\n",
           v_pre.dense_2p, v_pre.pq_hyb, v_pre.top1, v_pre.top5, v_pre.top1_rec, v_pre.h40_mse, v_pre.h40_cos);

    // =========================================================================
    // STAGE 8: 1 Guarded Gauss-Newton Readout Polish on top1.W_d & sc_out/b_out
    // (ZERO backprop, ZERO AdamW!)
    // =========================================================================
    {
        auto eval_gd_ce = [&]() -> double {
            fn_top1_gd(0, W.tmp_d2, W.dh_f, d_va_gd);
            fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.tmp_d2, T_gd, sm_gd.d_soff, sm_gd.d_slen, sm_gd.d_sid, sm_gd.n_seqs, true, act_qat);
            fwd_readout_qact(M.cub, M, fa, W, W.ba.out, T_gd, act_qat);
            int* d_tg_gd; CK(cudaMalloc(&d_tg_gd, T_gd*4));
            CK(cudaMemcpy(d_tg_gd, tr_guard.tgts.data(), size_t(T_gd)*4, cudaMemcpyHostToDevice));
            CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_nv, 0, 4));
            k_t4_target_diff_ce<<<T_gd, 256>>>(W.logits, d_tg_gd, d_va_gd, W.d_loss, W.d_nv, T_gd);
            double ls = 0; int nv = 0;
            CK(cudaMemcpy(&ls, W.d_loss, 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&nv, W.d_nv, 4, cudaMemcpyDeviceToHost));
            cudaFree(d_tg_gd);
            return ls / std::max(1, nv);
        };
        double ce0 = eval_gd_ce();
        double *dsx, *dsx2, *dsy, *dsxy; int *dcnt, *d_tg;
        CK(cudaMalloc(&dsx, D*8)); CK(cudaMemset(dsx, 0, D*8));
        CK(cudaMalloc(&dsx2, D*8)); CK(cudaMemset(dsx2, 0, D*8));
        CK(cudaMalloc(&dsy, D*8)); CK(cudaMemset(dsy, 0, D*8));
        CK(cudaMalloc(&dsxy, D*8)); CK(cudaMemset(dsxy, 0, D*8));
        CK(cudaMalloc(&dcnt, 4)); CK(cudaMemset(dcnt, 0, 4));
        CK(cudaMalloc(&d_tg, T*4));
        int nb_p = std::min(8, n_batches);
        for (int b = 0; b < nb_p; ++b) {
            fn_top1_tr(b, W.tmp_d2, W.dh_f, d_va_tr);
            CK(cudaMemcpy(d_tg, tr_train.tgts.data() + size_t(b)*T, size_t(T)*4, cudaMemcpyHostToDevice));
            fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.tmp_d2, T, sm_tr.d_soff, sm_tr.d_slen, sm_tr.d_sid, sm_tr.n_seqs, true, act_qat);
            fwd_readout_qact(M.cub, M, fa, W, W.ba.out, T, act_qat);
            k_t4_target_diff_ce<<<T, 256>>>(W.logits, d_tg, d_va_tr, nullptr, nullptr, T);
            gemm_rm_nn(M.cub, W.logits, fa.d_W_ro_2p, W.gz, T, V32, RO_DIM, 0.0f);
            gemm_rm_nn(M.cub, W.gz, rop.d_Hz_inv, W.dz, T, RO_DIM, RO_DIM, 0.0f);
            gemm_rm_nn(M.cub, W.dz, rop.d_P_pinv_t, W.dh_f, T, RO_DIM, D, 0.0f);
            k_t4_add_scaled_target<<<(size_t(T)*D+255)/256, 256>>>(W.h_final, W.dh_f, W.tmp_d, 0.025f, size_t(T)*D);
            k_t4_affine_stats<<<(D+255)/256, 256>>>(W.h_norm, W.tmp_d, d_va_tr, dsx, dsx2, dsy, dsxy, dcnt, T);
        }
        std::vector<double> sx(D), sx2(D), sy(D), sxy(D); int cnt = 0;
        CK(cudaMemcpy(sx.data(), dsx, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sx2.data(), dsx2, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sy.data(), dsy, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sxy.data(), dsxy, D*8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&cnt, dcnt, 4, cudaMemcpyDeviceToHost));
        std::vector<float> old_sc(D), old_b(D), new_sc(D), new_b(D), try_sc(D), try_b(D);
        CK(cudaMemcpy(old_sc.data(), M.sc_out->w, D*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(old_b.data(), M.b_out->w, D*4, cudaMemcpyDeviceToHost));
        for (int d = 0; d < D; ++d) {
            double n = double(std::max(1, cnt));
            double mx = sx[d]/n, my = sy[d]/n, var = std::max(1e-8, sx2[d]/n - mx*mx), cov = sxy[d]/n - mx*my;
            double a = cov / (var + 1e-4);
            new_sc[d] = float(std::max(-50.0, std::min(50.0, a)));
            new_b[d]  = float(std::max(-50.0, std::min(50.0, my - a*mx)));
        }
        double best_ce = ce0; float best_a = 0.0f;
        float alphas[] = {0.25f, 0.5f, 0.75f, 1.0f};
        for (float a : alphas) {
            for (int d = 0; d < D; ++d) { try_sc[d] = (1-a)*old_sc[d] + a*new_sc[d]; try_b[d] = (1-a)*old_b[d] + a*new_b[d]; }
            CK(cudaMemcpy(M.sc_out->w, try_sc.data(), D*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(M.b_out->w, try_b.data(), D*4, cudaMemcpyHostToDevice));
            double ce = eval_gd_ce();
            if (ce < best_ce) { best_ce = ce; best_a = a; }
        }
        for (int d = 0; d < D; ++d) { try_sc[d] = (1-best_a)*old_sc[d] + best_a*new_sc[d]; try_b[d] = (1-best_a)*old_b[d] + best_a*new_b[d]; }
        CK(cudaMemcpy(M.sc_out->w, try_sc.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(M.b_out->w, try_b.data(), D*4, cudaMemcpyHostToDevice));
        printf("  [GN-POLISH affine] alpha=%.2f guard_ce %.4f -> %.4f (d=%+.4f)\n", best_a, ce0, best_ce, best_ce - ce0);
        cudaFree(dsx); cudaFree(dsx2); cudaFree(dsy); cudaFree(dsxy); cudaFree(dcnt); cudaFree(d_tg);
    }

    auto v_fin = eval_t4_val(M, fa, W, tr_val, act_qat, true, full_s3);
    // Shuffled-alpha null control on moe[4]
    std::vector<float> h_al_orig(size_t(NE_2I2I)*R_E), h_al_shuf(size_t(NE_2I2I)*R_E);
    CK(cudaMemcpy(h_al_orig.data(), M.moe[N_UP_M].alpha->w, h_al_orig.size()*4, cudaMemcpyDeviceToHost));
    for (int e = 0; e < NE_2I2I; ++e) {
        int src = (e * 9973 + 1337) % NE_2I2I;
        std::memcpy(h_al_shuf.data() + size_t(e)*R_E, h_al_orig.data() + size_t(src)*R_E, R_E*4);
    }
    CK(cudaMemcpy(M.moe[N_UP_M].alpha->w, h_al_shuf.data(), h_al_shuf.size()*4, cudaMemcpyHostToDevice));
    auto v_null = eval_t4_val(M, fa, W, tr_val, act_qat, true, full_s3);
    CK(cudaMemcpy(M.moe[N_UP_M].alpha->w, h_al_orig.data(), h_al_orig.size()*4, cudaMemcpyHostToDevice));

    M.save_ckpt(out_ckpt);
    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    printf("\n=== T4_FINAL (%s, INT%d, 0 backprop, 0 AdamW, %.1fs) ===\n", variant.c_str(), act_qat, tot_s);
    printf("  VAL:  dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% top1_rec=%.2f%% H40_mse=%.5f H40_cos=%.4f\n",
           v_fin.dense_2p, v_fin.pq_hyb, v_fin.top1, v_fin.top5, v_fin.top1_rec, v_fin.h40_mse, v_fin.h40_cos);
    printf("  NULL(SHUF-MOE4-ALPHA): dense_2P=%.4f (%+.4f) pq_hyb=%.4f (%+.4f) top1=%.2f%%\n",
           v_null.dense_2p, v_null.dense_2p - v_fin.dense_2p, v_null.pq_hyb, v_null.pq_hyb - v_fin.pq_hyb, v_null.top1);
    printf("  [SAVED] %s\n", out_ckpt.c_str());

    cusolverDnDestroy(cusol);
    cudaFree(d_tk_tr); cudaFree(d_va_tr); cudaFree(d_tk_gd); cudaFree(d_va_gd);
    cudaFree(d_va_up_tr); cudaFree(d_va_up_gd);
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 3: --mode capacity-audit (Per-Tier TF vs Cascaded + TG0-B2 v2 6.44B Oracle)
// -----------------------------------------------------------------------------
static int run_capacity_audit(
    const std::string& bank_path, const std::string& ro_path, const std::string& traj_dir,
    const std::string& ckpt_path, int act_qat_raw
) {
    int act_qat = normalize_act_qat(act_qat_raw);
    printf("=== T4 CAPACITY AUDIT: PER-TIER TF vs CASCADED + TG0-B2 v2 (6.44B) ORACLE ===\n");
    TrajSet val_tr; val_tr.load(traj_dir + "/traj_val.bin");
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init(); M.load_ckpt(ckpt_path); cache_all_1p(M);

    int ms = MAX_SEQ;
    T4WS W; W.alloc(ms);
    SeqMeta sm; sm.alloc_max(ms, 1);

    // Load constant tables for native E8/BW16 bank
    int8_t h_e8[256][8]; build_e8_i8(h_e8);
    uint8_t h_rm8[30][8]; int8_t h_t1[256][4]; build_bw16_tables(h_rm8, h_t1);
    CK(cudaMemcpyToSymbol(c_e8, h_e8, sizeof(h_e8)));
    CK(cudaMemcpyToSymbol(c_rm8, h_rm8, sizeof(h_rm8)));
    CK(cudaMemcpyToSymbol(c_t1, h_t1, sizeof(c_t1)));
    auto h_s512 = make_rademacher(FF_EXP, FWHT_SEED);
    auto h_s2048 = make_rademacher(D, FWHT_SEED);
    float *d_s512, *d_s2048;
    CK(cudaMalloc(&d_s512, FF_EXP*4)); CK(cudaMemcpy(d_s512, h_s512.data(), FF_EXP*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_s2048, D*4));     CK(cudaMemcpy(d_s2048, h_s2048.data(), D*4, cudaMemcpyHostToDevice));

    // Per-tier accumulators
    struct Acc { double se=0, tn=0, dot=0, pn=0; int n=0;
        void add(const std::vector<float>& p, const std::vector<float>& t, const int32_t* va, int len) {
            for (int r = 0; r < len; ++r) if (va[r]) {
                for (int d = 0; d < D; ++d) {
                    double pv = p[size_t(r)*D+d], tv = t[size_t(r)*D+d], df = pv - tv;
                    se += df*df; tn += tv*tv; dot += pv*tv; pn += pv*pv;
                }
                n++;
            }
        }
        void print(const char* name) const {
            double mse = se / double(size_t(std::max(1,n))*D);
            double cos = dot / std::sqrt(std::max(1e-30, pn*tn));
            double r2  = 1.0 - se / std::max(1e-30, tn);
            printf("  %-26s | mse=%.5f | cos=%.4f | R2=%.4f (n=%d)\n", name, mse, cos, r2, n);
        }
    };
    Acc a_bot, a_top0_tf, a_top0_cas, a_m4_tf, a_m4_cas, a_top1_tf, a_top1_cas, a_fin_cas;

    int* d_toks; float *d_hb[N_BOUND]; __half* d_h16;
    CK(cudaMalloc(&d_toks, ms*4)); CK(cudaMalloc(&d_h16, size_t(ms)*D*2));
    for (int b = 0; b < N_BOUND; ++b) CK(cudaMalloc(&d_hb[b], size_t(ms)*D*4));

    auto fetch_vec = [&](const float* d_p, int len, std::vector<float>& out) {
        out.resize(size_t(len)*D); CK(cudaMemcpy(out.data(), d_p, out.size()*4, cudaMemcpyDeviceToHost));
    };

    for (uint32_t s = 0; s < val_tr.hdr.n_seqs; ++s) {
        int off = val_tr.seq_off[s], len = val_tr.seq_len[s];
        const int32_t* va = val_tr.valid.data() + off;
        CK(cudaMemcpy(d_toks, val_tr.toks.data() + off, size_t(len)*4, cudaMemcpyHostToDevice));
        sm.upload({0}, {len}, len);
        for (int b = 0; b < N_BOUND; ++b) {
            CK(cudaMemcpy(d_h16, val_tr.bound_ptr(b, off), size_t(len)*D*2, cudaMemcpyHostToDevice));
            k_t4_f16_to_f32<<<(size_t(len)*D+255)/256, 256>>>(d_h16, d_hb[b], size_t(len)*D);
        }
        std::vector<float> h8, h24, h32, h40, p;
        fetch_vec(d_hb[1], len, h8); fetch_vec(d_hb[3], len, h24);
        fetch_vec(d_hb[4], len, h32); fetch_vec(d_hb[5], len, h40);

        // Cascaded full forward
        k_embed_gather_f32<<<(size_t(len)*D+255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, len, D);
        fwd_block_qact(M.cub, M.blk[0], W.ba, W.act_q, W.emb, len, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, true, act_qat);
        CK(cudaMemcpy(W.tmp_d, W.ba.out, size_t(len)*D*4, cudaMemcpyDeviceToDevice));
        fetch_vec(W.tmp_d, len, p); a_bot.add(p, h8, va, len);

        int Tu = len / CHUNK_S;
        k_chunk_pool_fwd<<<(size_t(Tu)*D+255)/256, 256>>>(W.tmp_d, W.h_up_pool, Tu, D);
        CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(Tu)*D*4, cudaMemcpyDeviceToDevice));
        for (int m = 0; m < N_UP_M; ++m) {
            fwd_upper_cl06_step(M, W, sm, m, W.h_up_cur[m], true, act_qat, true, W.ma.pre_moe);
            fwd_moe_qact(M.cub, M.moe[m], W.ma, W.act_q, W.ma.pre_moe, Tu, true, act_qat);
            CK(cudaMemcpy(W.h_up_cur[m+1], W.ma.out, size_t(Tu)*D*4, cudaMemcpyDeviceToDevice));
        }
        k_causal_inject_fwd<<<(size_t(len)*D+255)/256, 256>>>(W.tmp_d, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, len, D);
        fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, W.h_inj, len, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, true, act_qat);
        CK(cudaMemcpy(W.tmp_d2, W.ba.out, size_t(len)*D*4, cudaMemcpyDeviceToDevice));
        fetch_vec(W.tmp_d2, len, p); a_top0_cas.add(p, h32, va, len);
        fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, W.tmp_d2, len, true, act_qat);
        fetch_vec(W.ma.out, len, p); a_m4_cas.add(p, h40, va, len);
        fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, W.ma.out, len, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, true, act_qat);
        fetch_vec(W.ba.out, len, p); a_top1_cas.add(p, h40, va, len);
        k_rmsnorm_fwd<<<len, 256>>>(W.ba.out, M.ln_out->w, W.h_norm, W.ir_out, len, D, RMS_EPS);
        k_affine_fwd<<<(size_t(len)*D+255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, len, D);
        fetch_vec(W.h_final, len, p); a_fin_cas.add(p, h40, va, len);

        // Teacher-forced single tiers
        fwd_block_qact(M.cub, M.blk[3], W.ba, W.act_q, d_hb[3], len, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, true, act_qat);
        fetch_vec(W.ba.out, len, p); a_top0_tf.add(p, h32, va, len);
        fwd_moe_qact(M.cub, M.moe[N_UP_M], W.ma, W.act_q, d_hb[4], len, true, act_qat);
        fetch_vec(W.ma.out, len, p); a_m4_tf.add(p, h40, va, len);
        fwd_block_qact(M.cub, M.blk[4], W.ba, W.act_q, d_hb[4], len, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, true, act_qat);
        fetch_vec(W.ba.out, len, p); a_top1_tf.add(p, h40, va, len);
    }

    printf("\n--- A. T4 .uorlh2 (74.77 MiB, INT%d) PER-TIER AUDIT (val n=4,424) ---\n", act_qat);
    a_bot.print("bot (emb->H8) [cas]");
    a_top0_tf.print("top0 (H24->H32) [TF]");
    a_top0_cas.print("top0 (inj->H32) [cas]");
    a_m4_tf.print("moe4 (H32->H40) [TF]");
    a_m4_cas.print("moe4 (top0->H40) [cas]");
    a_top1_tf.print("top1 (H32->H40) [TF]");
    a_top1_cas.print("top1 (m4->H40) [cas]");
    a_fin_cas.print("final affine->H40 [cas]");

    // B. Verbatim TG0-B2 v2 6.44B Qwen4-35B expert bank delta-alignment oracle
    printf("\n--- B. TG0-B2 v2 VERBATIM 6.44B QWEN4 BANK DELTA ORACLE (NOTE: H^(b) is pre-HC-norm FWHT) ---\n");
    std::ifstream bfs(bank_path, std::ios::binary);
    HeaderTG2N bh{}; bfs.read(reinterpret_cast<char*>(&bh), sizeof(bh));
    if (bh.magic != MAGIC_TG2N) throw std::runtime_error("bad TG2N bank");
    // Load routers [8, 256, D]
    bfs.seekg(int64_t(bh.routers_offset));
    std::vector<__half> h_rt16(size_t(N_SEL_L)*256*D);
    bfs.read(reinterpret_cast<char*>(h_rt16.data()), std::streamsize(h_rt16.size()*2));

    // Check 4 layers aligned with boundaries: L08(si=1, b=1: 8->16), L18(si=3, b=2: 16->24), L28(si=5, b=3: 24->32), L38(si=7, b=4: 32->40)
    int sel_si[4] = {1, 3, 5, 7};
    int b_src[4]  = {1, 2, 3, 4};
    for (int qi = 0; qi < 4; ++qi) {
        int si = sel_si[qi], il = int(bh.layers[si]), kind = int(bh.kinds[si]);
        uint64_t exp_str = bh.exp_strides[si], gate_str = bh.gate_strides[si];
        size_t layer_B = 256ULL * exp_str;
        std::vector<uint8_t> blob(layer_B);
        bfs.seekg(int64_t(sizeof(HeaderTG2N) + bh.byte_offsets[si]));
        bfs.read(reinterpret_cast<char*>(blob.data()), std::streamsize(layer_B));
        uint8_t* d_blob; CK(cudaMalloc(&d_blob, layer_B));
        CK(cudaMemcpy(d_blob, blob.data(), layer_B, cudaMemcpyHostToDevice));
        float* d_rt; __half* d_r16;
        CK(cudaMalloc(&d_rt, size_t(256)*D*4)); CK(cudaMalloc(&d_r16, size_t(256)*D*2));
        CK(cudaMemcpy(d_r16, h_rt16.data() + size_t(si)*256*D, size_t(256)*D*2, cudaMemcpyHostToDevice));
        k_t4_f16_to_f32<<<(size_t(256)*D+255)/256, 256>>>(d_r16, d_rt, size_t(256)*D);
        cudaFree(d_r16);

        for (int K_top : {1, 8}) {
            double dot = 0, pn = 0, tn = 0; int nv_tot = 0;
            float *d_rl, *d_tw, *d_Y; int* d_eid;
            CK(cudaMalloc(&d_rl, size_t(ms)*256*4)); CK(cudaMalloc(&d_tw, size_t(ms)*K_top*4));
            CK(cudaMalloc(&d_eid, size_t(ms)*K_top*4)); CK(cudaMalloc(&d_Y, size_t(ms)*D*4));
            for (uint32_t s = 0; s < val_tr.hdr.n_seqs; ++s) {
                int off = val_tr.seq_off[s], len = val_tr.seq_len[s];
                CK(cudaMemcpy(d_h16, val_tr.bound_ptr(b_src[qi], off), size_t(len)*D*2, cudaMemcpyHostToDevice));
                k_t4_f16_to_f32<<<(size_t(len)*D+255)/256, 256>>>(d_h16, d_hb[0], size_t(len)*D);
                CK(cudaMemcpy(d_h16, val_tr.bound_ptr(b_src[qi]+1, off), size_t(len)*D*2, cudaMemcpyHostToDevice));
                k_t4_f16_to_f32<<<(size_t(len)*D+255)/256, 256>>>(d_h16, d_hb[1], size_t(len)*D);
                gemm_f32(M.cub, d_hb[0], d_rt, d_rl, len, 256, D);
                k_t4_router_topk<<<len, 1>>>(d_rl, d_eid, d_tw, len, 256, K_top);
                CK(cudaMemset(d_Y, 0, size_t(len)*D*4));
                k_t4_native_moe_accum<<<dim3(len, K_top), 256>>>(d_blob, kind, exp_str, gate_str, d_hb[0], d_eid, d_tw, K_top, d_s512, d_s2048, d_Y, len);
                std::vector<float> hy(size_t(len)*D), hx(size_t(len)*D), ht(size_t(len)*D);
                CK(cudaMemcpy(hy.data(), d_Y, hy.size()*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hx.data(), d_hb[0], hx.size()*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(ht.data(), d_hb[1], ht.size()*4, cudaMemcpyDeviceToHost));
                for (int r = 0; r < len; ++r) if (val_tr.valid[off + r]) {
                    for (int d = 0; d < D; ++d) {
                        double pv = hy[size_t(r)*D+d], tv = ht[size_t(r)*D+d] - hx[size_t(r)*D+d];
                        dot += pv*tv; pn += pv*pv; tn += tv*tv;
                    }
                    nv_tot++;
                }
            }
            double a_opt = (pn > 1e-12) ? (dot / pn) : 0.0;
            double cos = dot / std::sqrt(std::max(1e-30, pn*tn));
            double res_mse = (tn - a_opt * dot) / double(size_t(nv_tot)*D);
            double base_mse = tn / double(size_t(nv_tot)*D);
            double r2 = 1.0 - res_mse / std::max(1e-30, base_mse);
            printf("  L%02d (%s, top%d) H%d->H%d delta | base_mse=%.5f opt_a=%.4f res_mse=%.5f cos=%.4f R2=%.4f\n",
                   il, kind==KIND_E8_240_G512?"E8  ":"BW16", K_top, B_LAYERS[b_src[qi]], B_LAYERS[b_src[qi]+1],
                   base_mse, a_opt, res_mse, cos, r2);
            cudaFree(d_rl); cudaFree(d_tw); cudaFree(d_eid); cudaFree(d_Y);
        }
        cudaFree(d_blob); cudaFree(d_rt);
    }
    printf("=== T4_CAPACITY_AUDIT_DONE ===\n");
    return 0;
}

} // namespace t4

int main(int argc, char** argv) {
    using namespace t4;
    std::string mode = "project-s3";
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string s3_path   = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin";
    std::string bank_path = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string ro_path   = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string traj_dir  = "/mnt/nvme2tb/claude/uor-native/runs/t4-qwen-s3-proj";
    std::string variant   = "full-s3";
    std::string out_ckpt  = "/mnt/nvme2tb/claude/uor-native/runs/t4-qwen-s3-proj/t4_full_s3_int5.bin";
    int act_qat = 2, n_train_seqs = 256, n_guard_seqs = 16;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--model-dir" && i+1<argc) model_dir = argv[++i];
        else if (a == "--data" && i+1<argc) data_path = argv[++i];
        else if (a == "--s3-tables" && i+1<argc) s3_path = argv[++i];
        else if (a == "--bank" && i+1<argc) bank_path = argv[++i];
        else if (a == "--readout" && i+1<argc) ro_path = argv[++i];
        else if (a == "--traj-dir" && i+1<argc) traj_dir = argv[++i];
        else if (a == "--variant" && i+1<argc) variant = argv[++i];
        else if (a == "--act-qat" && i+1<argc) act_qat = std::atoi(argv[++i]);
        else if (a == "--out-ckpt" && i+1<argc) out_ckpt = argv[++i];
        else if (a == "--ckpt" && i+1<argc) out_ckpt = argv[++i];
        else if (a == "--n-train-seqs" && i+1<argc) n_train_seqs = std::atoi(argv[++i]);
        else if (a == "--n-guard-seqs" && i+1<argc) n_guard_seqs = std::atoi(argv[++i]);
    }
    if (mode == "dump-traj") return run_dump_traj(model_dir, data_path, s3_path, ro_path, bank_path, traj_dir, n_train_seqs, n_guard_seqs);
    if (mode == "project-s3") return run_project_s3(bank_path, ro_path, traj_dir, variant, act_qat, out_ckpt);
    if (mode == "capacity-audit") return run_capacity_audit(bank_path, ro_path, traj_dir, out_ckpt, act_qat);
    fprintf(stderr, "unknown --mode %s\n", mode.c_str());
    return 1;
}

