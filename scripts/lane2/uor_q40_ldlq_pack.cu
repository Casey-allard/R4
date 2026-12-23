// Stage P7-L1D Step 1B: GPU Hessian-Weighted Block-LDLQ Repacker for E8_240_G512 & BW16_4096_G512
// Zero Python (Operating Law 8). Exact on-disk UORM v3 format (0 extra bytes, 0 runtime changes).
//
// Critical LDLQ error identity for H_tilde = U D U^T (U unit block upper-triangular, D block-diag):
//   Initialize W_cur = W_orig. Sweep blocks J = 0..M-1 left-to-right:
//     w_J_eff = W_cur[:, J]
//     w_hat_J = s_g * u_{c_J}   (minimizing (w_hat_J - w_J_eff) D_JJ (w_hat_J - w_J_eff)^T)
//     e_J     = w_hat_J - W_orig[:, J]     // ERROR AGAINST ORIGINAL W_orig, NOT W_cur!
//     W_cur[:, K'] -= e_J @ U[J, K']       // for all K' > J
//
// Build on wick:
//   LL=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   nvcc -O3 -arch=sm_89 -std=c++17 -Xcompiler -fopenmp -I"$LL/ggml/include" \
//     scripts/lane2/uor_q40_ldlq_pack.cu \
//     -L"$LL/build/bin" -Wl,-rpath,"$LL/build/bin" \
//     -lggml -lggml-base -lggml-cpu -lcublas -lpthread -lm \
//     -o "$OUTD/uor_q40_ldlq_pack"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <fstream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

constexpr uint64_t FWHT_SEED = 0x5157454E34512048ULL;
constexpr uint32_t KIND_BW16_4096_G512 = 13;
constexpr uint32_t KIND_E8_240_G512 = 17;
constexpr int N_LAYERS = 40;
constexpr int N_EXPERTS = 256;
constexpr int D_MODEL = 2048;
constexpr int FF_EXP = 512;
constexpr int BATCH_ROWS = 2048;

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CB(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, int(_s)); \
        std::exit(1); \
    } \
} while (0)

__constant__ float c_e8_f[256][8];
__constant__ float c_e8_n2[256];
__constant__ uint8_t c_rm8[30][8];
__constant__ int8_t c_t1[256][4];

inline uint64_t splitmix64(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static std::vector<float> make_rademacher(int n, uint64_t seed) {
    std::vector<float> s(n);
    uint64_t st = seed;
    for (int i = 0; i < n; ++i) s[i] = (splitmix64(st) & 1ULL) ? 1.0f : -1.0f;
    return s;
}

static void fwht_inplace(float* x, int n, const float* s) {
    for (int i = 0; i < n; ++i) x[i] *= s[i];
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

__host__ __device__ static inline uint16_t encode_scale_u16_pos(float v) {
    if (!(v > 0.0f) || !(v < 1e30f)) return 0;
    uint32_t fbits = 0;
#ifdef __CUDA_ARCH__
    fbits = __float_as_uint(v);
#else
    std::memcpy(&fbits, &v, 4);
#endif
    int exp = int((fbits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = fbits & 0x7FFFFF;
    if (exp <= 0) {
        if (exp < -10) return 0;
        mant = (mant | 0x800000u) >> (1 - exp);
        return uint16_t((mant + 0x1000u) >> 13);
    }
    if (exp >= 31) return 0x7BFF;
    uint32_t m10 = (mant + 0x1000u) >> 13;
    if (m10 >= 1024u) { m10 = 0; exp += 1; if (exp >= 31) return 0x7BFF; }
    return uint16_t((exp << 10) | m10);
}

__host__ __device__ static inline float decode_f16_pos(uint16_t h) {
    uint32_t exp = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    if (exp == 0) return float(mant) * (1.0f / 16777216.0f);
    if (exp == 31) return 0.0f;
    uint32_t fb = ((exp + 112u) << 23) | (mant << 13);
#ifdef __CUDA_ARCH__
    return __uint_as_float(fb);
#else
    float out; std::memcpy(&out, &fb, 4); return out;
#endif
}

static void build_e8_256(float tab_f[256][8], float n2[256]) {
    int idx = 0;
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j)
            for (int si : {-2, 2})
                for (int sj : {-2, 2}) {
                    for (int k = 0; k < 8; ++k) tab_f[idx][k] = 0.0f;
                    tab_f[idx][i] = float(si); tab_f[idx][j] = float(sj);
                    n2[idx] = 8.0f; idx++;
                }
    for (int m = 0; m < 256; ++m) {
        if (__builtin_popcount(m) & 1) continue;
        for (int k = 0; k < 8; ++k) tab_f[idx][k] = ((m >> k) & 1) ? -1.0f : 1.0f;
        n2[idx] = 8.0f; idx++;
    }
    for (int i = 0; i < 8; ++i)
        for (int s : {-3, 3}) {
            for (int k = 0; k < 8; ++k) tab_f[idx][k] = 0.0f;
            tab_f[idx][i] = float(s);
            n2[idx] = 9.0f; idx++;
        }
}

static void build_bw16_tables(uint8_t rm8[30][8], int8_t t1[256][4]) {
    int r = 0;
    for (int a = 1; a < 16; ++a) {
        for (int b = 0; b < 2; ++b) {
            int np = 0;
            for (int x = 0; x < 16; ++x)
                if ((__builtin_popcount(a & x) & 1) == b) rm8[r][np++] = uint8_t(x);
            r++;
        }
    }
    int ti = 0;
    for (int i = 0; i < 16 && ti < 256; ++i)
        for (int j = i + 1; j < 16 && ti < 256; ++j)
            for (int si : {-2, 2})
                for (int sj : {-2, 2}) {
                    if (ti >= 256) break;
                    t1[ti][0] = int8_t(i); t1[ti][1] = int8_t(j);
                    t1[ti][2] = int8_t(si); t1[ti][3] = int8_t(sj);
                    ti++;
                }
}

// Invert small symmetric positive-definite matrix (b <= 16) in double via Gauss-Jordan with partial pivoting
static void invert_small(const double* A, double* Ainv, int b) {
    double M[16][32] = {};
    for (int i = 0; i < b; ++i) {
        for (int j = 0; j < b; ++j) M[i][j] = A[i * b + j];
        M[i][b + i] = 1.0;
    }
    for (int col = 0; col < b; ++col) {
        int piv = col;
        double best = std::fabs(M[col][col]);
        for (int r = col + 1; r < b; ++r) {
            if (std::fabs(M[r][col]) > best) { best = std::fabs(M[r][col]); piv = r; }
        }
        if (piv != col) {
            for (int c = 0; c < 2 * b; ++c) std::swap(M[col][c], M[piv][c]);
        }
        double inv = 1.0 / M[col][col];
        for (int c = 0; c < 2 * b; ++c) M[col][c] *= inv;
        for (int r = 0; r < b; ++r) {
            if (r == col) continue;
            double f = M[r][col];
            if (f == 0.0) continue;
            for (int c = 0; c < 2 * b; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int i = 0; i < b; ++i)
        for (int j = 0; j < b; ++j) Ainv[i * b + j] = M[i][b + j];
}

// Exact right-to-left Block-LDL factorization: H_tilde = U * D * U^T
// H_tilde stored row-major [K, K]; U unit block upper-triangular [K, K]; D_blocks [M, b, b].
static double block_ldl_factor(
    const float* H_raw, int K, int b, double damp,
    std::vector<float>& H_tilde_out, std::vector<float>& U_out, std::vector<float>& D_out
) {
    const int M = K / b;
    std::vector<double> H0(size_t(K) * K), S(size_t(K) * K), U(size_t(K) * K, 0.0);
    std::vector<double> D(size_t(M) * b * b, 0.0);
    double tr = 0.0;
    for (int i = 0; i < K; ++i) tr += double(H_raw[size_t(i) * K + i]);
    const double lam = damp * (tr / double(K));
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            double sym = 0.5 * (double(H_raw[size_t(i) * K + j]) + double(H_raw[size_t(j) * K + i]));
            H0[size_t(i) * K + j] = sym;
        }
        H0[size_t(i) * K + i] += lam;
    }
    S = H0;
    double D_inv[256];
    std::vector<double> H12(size_t(K) * b);
    for (int J = M - 1; J >= 0; --J) {
        const int j0 = J * b;
        double Djj[256];
        for (int r = 0; r < b; ++r)
            for (int c = 0; c < b; ++c) {
                double v = S[size_t(j0 + r) * K + (j0 + c)];
                Djj[r * b + c] = v;
                D[(size_t(J) * b + r) * b + c] = v;
                U[size_t(j0 + r) * K + (j0 + c)] = (r == c) ? 1.0 : 0.0;
            }
        invert_small(Djj, D_inv, b);
        if (J > 0) {
            const int n_pre = j0;
            for (int r = 0; r < n_pre; ++r)
                for (int c = 0; c < b; ++c)
                    H12[size_t(r) * b + c] = S[size_t(r) * K + (j0 + c)];
            // U_12 = H12 @ D_inv
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < n_pre; ++r) {
                for (int c = 0; c < b; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < b; ++k) acc += H12[size_t(r) * b + k] * D_inv[k * b + c];
                    U[size_t(r) * K + (j0 + c)] = acc;
                }
            }
            // Schur complement: S[:n_pre, :n_pre] -= U_12 @ H12^T
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < n_pre; ++r) {
                for (int c = r; c < n_pre; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < b; ++k) acc += U[size_t(r) * K + (j0 + k)] * H12[size_t(c) * b + k];
                    S[size_t(r) * K + c] -= acc;
                    if (c != r) S[size_t(c) * K + r] -= acc;
                }
            }
        }
    }

    // Verify ||U D U^T - H_tilde||_inf / ||H_tilde||_inf < 1e-5
    double max_h = 0.0, max_err = 0.0;
    // Compute UD = U * D block-wise
    std::vector<double> UD(size_t(K) * K, 0.0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < K; ++i) {
        int I = i / b;
        for (int J = I; J < M; ++J) {
            for (int c = 0; c < b; ++c) {
                double acc = 0.0;
                for (int k = 0; k < b; ++k)
                    acc += U[size_t(i) * K + (J * b + k)] * D[(size_t(J) * b + k) * b + c];
                UD[size_t(i) * K + (J * b + c)] = acc;
            }
        }
    }
    // Check max error over full matrix (strided sample for K=2048? Full check takes ~0.5s with OpenMP!)
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            max_h = std::max(max_h, std::fabs(H0[size_t(i) * K + j]));
    #pragma omp parallel for reduction(max:max_err) schedule(static)
    for (int i = 0; i < K; ++i) {
        int I = i / b;
        for (int j = i; j < K; ++j) {
            int J = j / b;
            int k0 = std::max(I, J) * b;
            double acc = 0.0;
            for (int k = k0; k < K; ++k) acc += UD[size_t(i) * K + k] * U[size_t(j) * K + k];
            double err = std::fabs(acc - H0[size_t(i) * K + j]);
            if (err > max_err) max_err = err;
        }
    }
    double rel_err = max_err / std::max(max_h, 1e-30);
    if (!(rel_err < 1e-5)) {
        std::fprintf(stderr, "BLOCK-LDL VERIFY FAILED K=%d b=%d rel_err=%.3e\n", K, b, rel_err);
        std::exit(2);
    }
    H_tilde_out.resize(size_t(K) * K);
    U_out.resize(size_t(K) * K);
    D_out.resize(size_t(M) * b * b);
    for (size_t i = 0; i < size_t(K) * K; ++i) { H_tilde_out[i] = float(H0[i]); U_out[i] = float(U[i]); }
    for (size_t i = 0; i < size_t(M) * b * b; ++i) D_out[i] = float(D[i]);
    return rel_err;
}

// ---------- GPU Kernels ----------

__global__ void k_init_group_scale(
    const float* W_cur, int B_r, int K, int g, double denom, float* s_g
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= B_r) return;
    const float* wg = W_cur + size_t(r) * K + g * 512;
    double sq = 0.0;
    for (int i = 0; i < 512; ++i) sq += double(wg[i]) * double(wg[i]);
    // Match lattice group sum(norm^2): E8_240 (~64*8=512), BW16_4096 (32*8=256)
    float s = float(std::sqrt(sq / denom));
    s_g[r] = (s > 1e-10f) ? s : 0.0f;
}

__global__ void k_finalize_f16_scale(
    const double* num, const double* den, const double* wDw, float beta, float* s_g, int B_r
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= B_r) return;
    double s_mse = (den[r] > 1e-18 && num[r] > 0.0) ? (num[r] / den[r]) : 0.0;
    double s = s_mse;
    if (beta > 0.0f && s_mse > 1e-12 && wDw[r] > 0.0 && den[r] > 1e-18) {
        double s_var = std::sqrt(wDw[r] / den[r]);
        if (s_var > s_mse) s = s_mse * std::pow(s_var / s_mse, double(beta));
    }
    s_g[r] = decode_f16_pos(encode_scale_u16_pos(float(s)));
}

// 1 warp (32 threads) per row; evaluates ALL 256 E8_256 vectors under exact D_JJ metric!
// Also stores e_J = s_g * u_{c_J} - W_orig[:, J] (NOT W_cur!)
__global__ void k_ldlq_e8_block(
    const float* W_cur, const float* W_orig, const float* D_J, const float* s_g,
    int B_r, int K, int J, int g, int write_out,
    float* E_blk, float* E_grp, double* num_acc, double* den_acc, double* wDw_acc, uint8_t* codes_out
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= B_r) return;

    const int col0 = J * 8;
    const float sg = s_g[warp_id];
    const float* w_eff = W_cur + size_t(warp_id) * K + col0;
    const float* w_org = W_orig + size_t(warp_id) * K + col0;

    // Load 8x8 D_JJ into shared memory per block (same D_J for all warps!)
    __shared__ float sD[64];
    if (threadIdx.x < 64) sD[threadIdx.x] = D_J[threadIdx.x];
    __syncthreads();

    // Precompute wd = w_eff @ D_J (8 floats)
    float wd[8];
    float we[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) we[i] = w_eff[i];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc += we[i] * sD[i * 8 + j];
        wd[j] = acc;
    }

    float best_cost = 1e30f;
    int best_c = 0;
    float best_uDu = 0.0f;
    float best_uDw = 0.0f;

    // Each lane evaluates 8 codewords: c = lane + k*32
    for (int k = 0; k < 8; ++k) {
        int c = lane + (k << 5);
        const float* u = c_e8_f[c];
        float uDw = 0.0f;
        float uDu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float ui = u[i];
            if (ui == 0.0f) continue;
            uDw += ui * wd[i];
            float drow = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (u[j] != 0.0f) drow += sD[i * 8 + j] * u[j];
            }
            uDu += ui * drow;
        }
        float cost = (sg * sg) * uDu - (2.0f * sg) * uDw;
        if (cost < best_cost) {
            best_cost = cost; best_c = c; best_uDu = uDu; best_uDw = uDw;
        }
    }

    // Warp-level argmin reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float oc = __shfl_down_sync(0xFFFFFFFFu, best_cost, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_c, off);
        float od = __shfl_down_sync(0xFFFFFFFFu, best_uDu, off);
        float ow = __shfl_down_sync(0xFFFFFFFFu, best_uDw, off);
        if (oc < best_cost) { best_cost = oc; best_c = oi; best_uDu = od; best_uDw = ow; }
    }
    best_c = __shfl_sync(0xFFFFFFFFu, best_c, 0);
    best_uDu = __shfl_sync(0xFFFFFFFFu, best_uDu, 0);
    best_uDw = __shfl_sync(0xFFFFFFFFu, best_uDw, 0);

    if (lane < 8) {
        float wh = sg * c_e8_f[best_c][lane];
        float err = wh - w_org[lane]; // CRITICAL: error vs ORIGINAL W_orig!
        E_blk[size_t(warp_id) * 8 + lane] = err;
        if (write_out) {
            int j_in_g = col0 - g * 512 + lane;
            E_grp[size_t(warp_id) * 512 + j_in_g] = err;
        }
    }
    if (lane == 0) {
        if (!write_out) {
            double wDw = 0.0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) wDw += double(we[i]) * double(wd[i]);
            num_acc[warp_id] += double(best_uDw);
            den_acc[warp_id] += double(best_uDu);
            wDw_acc[warp_id] += wDw;
        } else {
            int b_in_g = (col0 - g * 512) >> 3;
            int n_grp = K / 512;
            uint8_t* gp = codes_out + (size_t(warp_id) * n_grp + g) * 66;
            gp[b_in_g] = uint8_t(best_c);
            if (b_in_g == 63) {
                uint16_t gs16 = encode_scale_u16_pos(sg);
                gp[64] = uint8_t(gs16 & 0xFF);
                gp[65] = uint8_t(gs16 >> 8);
            }
        }
    }
}

// 1 thread per row for BW16_4096 (exact O(30*8 + 256) search on D_JJ-weighted target)
__global__ void k_ldlq_bw16_block(
    const float* W_cur, const float* W_orig, const float* D_J, const float* s_g,
    int B_r, int K, int J, int g, int write_out,
    float* E_blk, float* E_grp, double* num_acc, double* den_acc, double* wDw_acc, uint8_t* codes_out
) {
    __shared__ float sD[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sD[i] = D_J[i];
    __syncthreads();

    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= B_r) return;

    const int col0 = J * 16;
    const float sg = s_g[r];
    const float* w_eff = W_cur + size_t(r) * K + col0;
    const float* w_org = W_orig + size_t(r) * K + col0;

    float wd[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc += w_eff[i] * sD[i * 16 + j];
        wd[j] = acc;
    }

    // Exact global argmax over all 4,096 BW16 vectors on D-weighted residual wd = w_eff @ D_J
    float best_dot = -1e30f;
    int best_code = 0;
    for (int rm = 0; rm < 30; ++rm) {
        const uint8_t* pos = c_rm8[rm];
        float sum = 0.0f;
        int parity = 0, m7 = 0, min_t = 0;
        float min_a = 1e30f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float u = wd[pos[t]];
            float au = fabsf(u);
            sum += au;
            int neg = (u < 0.0f) ? 1 : 0;
            parity ^= neg;
            if (t < 7) m7 |= (neg << t);
            if (au < min_a) { min_a = au; min_t = t; }
        }
        if (parity) {
            sum -= 2.0f * min_a;
            if (min_t < 7) m7 ^= (1 << min_t);
        }
        if (sum > best_dot) { best_dot = sum; best_code = (rm << 7) | m7; }
    }
    for (int t = 0; t < 256; ++t) {
        const int8_t* p = c_t1[t];
        float d = float(p[2]) * wd[p[0]] + float(p[3]) * wd[p[1]];
        if (d > best_dot) { best_dot = d; best_code = 3840 + t; }
    }

    // Reconstruct exact u_best[16]
    float u[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) u[i] = 0.0f;
    if (best_code < 3840) {
        int rm = best_code >> 7;
        int m7 = best_code & 127;
        int p8 = __popc(m7) & 1;
        const uint8_t* pos = c_rm8[rm];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int neg = (t < 7) ? ((m7 >> t) & 1) : p8;
            u[pos[t]] = neg ? -1.0f : 1.0f;
        }
    } else {
        const int8_t* p = c_t1[best_code - 3840];
        u[p[0]] = float(p[2]);
        u[p[1]] = float(p[3]);
    }

    double uDu = 0.0, uDw = 0.0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float ui = u[i];
        float wh = sg * ui;
        float err = wh - w_org[i]; // CRITICAL: error vs ORIGINAL W_orig!
        E_blk[size_t(r) * 16 + i] = err;
        if (write_out) E_grp[size_t(r) * 512 + (col0 - g * 512) + i] = err;
        if (ui != 0.0f) {
            uDw += double(ui) * double(wd[i]);
            double drow = 0.0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) if (u[j] != 0.0f) drow += double(sD[i * 16 + j]) * double(u[j]);
            uDu += double(ui) * drow;
        }
    }

    if (!write_out) {
        double wDw = 0.0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) wDw += double(w_eff[i]) * double(wd[i]);
        num_acc[r] += uDw;
        den_acc[r] += uDu;
        wDw_acc[r] += wDw;
    } else {
        int blk_in_g = (col0 - g * 512) >> 4; // 0..31
        int n_grp = K / 512;
        uint8_t* gp = codes_out + (size_t(r) * n_grp + g) * 50;
        int pair = blk_in_g >> 1;
        uint8_t* out3 = gp + pair * 3;
        if ((blk_in_g & 1) == 0) {
            out3[0] = uint8_t(best_code & 0xFF);
            out3[1] = uint8_t((best_code >> 8) & 0x0F);
        } else {
            out3[1] |= uint8_t((best_code & 0x0F) << 4);
            out3[2] = uint8_t((best_code >> 4) & 0xFF);
        }
        if (blk_in_g == 31) {
            uint16_t gs16 = encode_scale_u16_pos(sg);
            gp[48] = uint8_t(gs16 & 0xFF);
            gp[49] = uint8_t(gs16 >> 8);
        }
    }
}

// Compute exact naive quantization error vector E_naive[B_r, K] = W_hat_naive - W_orig on CPU for L00/L06 comparison
static void naive_pack_e8_row(const float* w, int K, const float e8_f[256][8], const float e8_n2[256], float beta, float* err_out) {
    for (int g = 0; g < K / 512; ++g) {
        const float* wg = w + g * 512;
        uint8_t idx[64]; double g_num = 0.0, g_den = 0.0, w_sq = 0.0;
        for (int i = 0; i < 512; ++i) w_sq += double(wg[i]) * double(wg[i]);
        for (int b = 0; b < 64; ++b) {
            const float* v = wg + b * 8; float best = -1e30f; int bc = 0;
            for (int c = 0; c < 256; ++c) {
                const float* cp = e8_f[c];
                float dot = v[0]*cp[0]+v[1]*cp[1]+v[2]*cp[2]+v[3]*cp[3]+v[4]*cp[4]+v[5]*cp[5]+v[6]*cp[6]+v[7]*cp[7];
                float sc = (c >= 240) ? (dot * 0.94280904f) : dot;
                if (sc > best) { best = sc; bc = c; }
            }
            idx[b] = uint8_t(bc);
            double d = 0.0; for (int j = 0; j < 8; ++j) d += double(v[j]) * e8_f[bc][j];
            g_num += d; g_den += e8_n2[bc];
        }
        double s_mse = (g_den > 1e-12 && g_num > 0.0) ? (g_num / g_den) : 0.0;
        double gs = s_mse;
        if (beta > 0.0f && s_mse > 1e-12 && w_sq > 0.0) {
            double s_var = std::sqrt(w_sq / g_den);
            if (s_var > s_mse) gs = s_mse * std::pow(s_var / s_mse, double(beta));
        }
        float sg = decode_f16_pos(encode_scale_u16_pos(float(gs)));
        for (int b = 0; b < 64; ++b)
            for (int j = 0; j < 8; ++j)
                err_out[g * 512 + b * 8 + j] = sg * e8_f[idx[b]][j] - wg[b * 8 + j];
    }
}

static void naive_pack_bw16_row(const float* w, int K, const uint8_t rm8[30][8], const int8_t t1[256][4], float beta, float* err_out) {
    for (int g = 0; g < K / 512; ++g) {
        const float* wg = w + g * 512;
        int codes[32]; double g_num = 0.0, w_sq = 0.0;
        for (int i = 0; i < 512; ++i) w_sq += double(wg[i]) * double(wg[i]);
        for (int b = 0; b < 32; ++b) {
            const float* v = wg + b * 16; float best_dot = -1e30f; int bc = 0;
            for (int rm = 0; rm < 30; ++rm) {
                const uint8_t* pos = rm8[rm]; float sum = 0.0f, min_a = 1e30f; int par = 0, m7 = 0, mt = 0;
                for (int t = 0; t < 8; ++t) {
                    float u = v[pos[t]], au = std::fabs(u); sum += au; int neg = (u < 0.0f) ? 1 : 0; par ^= neg;
                    if (t < 7) m7 |= (neg << t); if (au < min_a) { min_a = au; mt = t; }
                }
                if (par) { sum -= 2.0f * min_a; if (mt < 7) m7 ^= (1 << mt); }
                if (sum > best_dot) { best_dot = sum; bc = (rm << 7) | m7; }
            }
            for (int t = 0; t < 256; ++t) {
                const int8_t* p = t1[t]; float d = float(p[2]) * v[p[0]] + float(p[3]) * v[p[1]];
                if (d > best_dot) { best_dot = d; bc = 3840 + t; }
            }
            codes[b] = bc; g_num += std::max(0.0f, best_dot);
        }
        double s_mse = (g_num > 0.0) ? (g_num / 256.0) : 0.0;
        double gs = s_mse;
        if (beta > 0.0f && s_mse > 1e-12 && w_sq > 0.0) {
            double s_var = std::sqrt(w_sq) / 16.0;
            if (s_var > s_mse) gs = s_mse * std::pow(s_var / s_mse, double(beta));
        }
        float sg = decode_f16_pos(encode_scale_u16_pos(float(gs)));
        for (int b = 0; b < 32; ++b) {
            float u[16] = {};
            int c = codes[b];
            if (c < 3840) {
                int rm = c >> 7, m7 = c & 127, p8 = __builtin_popcount(m7) & 1;
                for (int t = 0; t < 8; ++t) u[rm8[rm][t]] = (((t < 7) ? ((m7 >> t) & 1) : p8) ? -1.0f : 1.0f);
            } else { const int8_t* p = t1[c - 3840]; u[p[0]] = float(p[2]); u[p[1]] = float(p[3]); }
            for (int j = 0; j < 16; ++j) err_out[g * 512 + b * 16 + j] = sg * u[j] - wg[b * 16 + j];
        }
    }
}

static void decode_ldlq_e8_row(const uint8_t* gp_base, const float* w_orig, int K, const float e8_f[256][8], float* err_out) {
    for (int g = 0; g < K / 512; ++g) {
        const uint8_t* gp = gp_base + g * 66;
        uint16_t gs16 = uint16_t(gp[64]) | (uint16_t(gp[65]) << 8);
        float sg = decode_f16_pos(gs16);
        for (int b = 0; b < 64; ++b) {
            int c = gp[b];
            for (int j = 0; j < 8; ++j)
                err_out[g * 512 + b * 8 + j] = sg * e8_f[c][j] - w_orig[g * 512 + b * 8 + j];
        }
    }
}

static void decode_ldlq_bw16_row(const uint8_t* gp_base, const float* w_orig, int K, const uint8_t rm8[30][8], const int8_t t1[256][4], float* err_out) {
    for (int g = 0; g < K / 512; ++g) {
        const uint8_t* gp = gp_base + g * 50;
        uint16_t gs16 = uint16_t(gp[48]) | (uint16_t(gp[49]) << 8);
        float sg = decode_f16_pos(gs16);
        for (int p = 0; p < 16; ++p) {
            const uint8_t* o = gp + p * 3;
            int cs[2] = { int(o[0]) | ((int(o[1]) & 0x0F) << 8), ((int(o[1]) >> 4) & 0x0F) | (int(o[2]) << 4) };
            for (int q = 0; q < 2; ++q) {
                int c = cs[q]; float u[16] = {};
                if (c < 3840) {
                    int rm = c >> 7, m7 = c & 127, p8 = __builtin_popcount(m7) & 1;
                    for (int t = 0; t < 8; ++t) u[rm8[rm][t]] = (((t < 7) ? ((m7 >> t) & 1) : p8) ? -1.0f : 1.0f);
                } else { const int8_t* tp = t1[c - 3840]; u[tp[0]] = float(tp[2]); u[tp[1]] = float(tp[3]); }
                for (int j = 0; j < 16; ++j)
                    err_out[g * 512 + (p * 2 + q) * 16 + j] = sg * u[j] - w_orig[(p * 2 + q) * 16 + g * 512 + j];
            }
        }
    }
}

static double hess_quad_form(const float* e, const float* H, int K) {
    double total = 0.0;
    for (int i = 0; i < K; ++i) {
        double ei = e[i], row = 0.0;
        const float* Hr = H + size_t(i) * K;
        for (int j = 0; j < K; ++j) row += double(Hr[j]) * double(e[j]);
        total += ei * row;
    }
    return total;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model_part1.gguf> <moe_hessians.bin> <out_dir> [--damp 0.01]\n", argv[0]);
        return 1;
    }
    const std::string gguf_path = argv[1];
    const std::string hess_path = argv[2];
    const std::string out_dir = argv[3];
    double damp = 0.01;
    float e8_beta = 0.85f, bw_beta = 0.85f;
    int bw_lo = -1, bw_hi = -1;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--damp" && i + 1 < argc) damp = std::strtod(argv[++i], nullptr);
        else if (a == "--e8-beta" && i + 1 < argc) e8_beta = std::strtof(argv[++i], nullptr);
        else if (a == "--bw-beta" && i + 1 < argc) bw_beta = std::strtof(argv[++i], nullptr);
        else if (a == "--bw-only-range" && i + 1 < argc) {
            std::string v = argv[++i];
            auto cm = v.find(',');
            if (cm != std::string::npos) {
                bw_lo = std::atoi(v.substr(0, cm).c_str());
                bw_hi = std::atoi(v.substr(cm + 1).c_str());
            }
        }
    }
    std::printf("[ldlq-pack] damp=%.4f e8_beta=%.3f bw_beta=%.3f bw_only=%d..%d out=%s\n", damp, e8_beta, bw_beta, bw_lo, bw_hi, out_dir.c_str());
    mkdir(out_dir.c_str(), 0755);

    // Upload lattice tables
    float e8_f[256][8], e8_n2[256]; build_e8_256(e8_f, e8_n2);
    uint8_t rm8[30][8]; int8_t t1[256][4]; build_bw16_tables(rm8, t1);
    CK(cudaMemcpyToSymbol(c_e8_f, e8_f, sizeof(e8_f)));
    CK(cudaMemcpyToSymbol(c_e8_n2, e8_n2, sizeof(e8_n2)));
    CK(cudaMemcpyToSymbol(c_rm8, rm8, sizeof(rm8)));
    CK(cudaMemcpyToSymbol(c_t1, t1, sizeof(t1)));

    auto s512 = make_rademacher(512, FWHT_SEED);
    auto s2048 = make_rademacher(2048, FWHT_SEED);

    // Open UORH v1 Hessians
    std::ifstream hfs(hess_path, std::ios::binary);
    if (!hfs) throw std::runtime_error("cannot open " + hess_path);
    uint8_t hhdr[64]; hfs.read(reinterpret_cast<char*>(hhdr), 64);
    if (std::memcmp(hhdr, "UORH", 4) != 0) throw std::runtime_error("bad UORH magic");

    // Open GGUF shard 1
    struct ggml_context* gctx = nullptr;
    struct gguf_init_params gp = { true, &gctx };
    struct gguf_context* uctx = gguf_init_from_file(gguf_path.c_str(), gp);
    uint64_t data_off = gguf_get_data_offset(uctx);
    std::ifstream gfs(gguf_path, std::ios::binary);

    // GPU scratch
    cublasHandle_t cub; CB(cublasCreate(&cub));
    float *d_W_orig, *d_W_cur, *d_W_g_start, *d_E_blk, *d_E_grp, *d_U, *d_D, *d_sg;
    double *d_num, *d_den, *d_wDw;
    uint8_t* d_codes;
    CK(cudaMalloc(&d_W_orig, size_t(BATCH_ROWS) * D_MODEL * 4));
    CK(cudaMalloc(&d_W_cur, size_t(BATCH_ROWS) * D_MODEL * 4));
    CK(cudaMalloc(&d_W_g_start, size_t(BATCH_ROWS) * 512 * 4));
    CK(cudaMalloc(&d_E_blk, size_t(BATCH_ROWS) * 16 * 4));
    CK(cudaMalloc(&d_E_grp, size_t(BATCH_ROWS) * 512 * 4));
    CK(cudaMalloc(&d_U, size_t(D_MODEL) * D_MODEL * 4));
    CK(cudaMalloc(&d_D, size_t(D_MODEL / 16) * 16 * 16 * 4));
    CK(cudaMalloc(&d_sg, size_t(BATCH_ROWS) * 4));
    CK(cudaMalloc(&d_num, size_t(BATCH_ROWS) * 8));
    CK(cudaMalloc(&d_den, size_t(BATCH_ROWS) * 8));
    CK(cudaMalloc(&d_wDw, size_t(BATCH_ROWS) * 8));
    CK(cudaMalloc(&d_codes, size_t(BATCH_ROWS) * (D_MODEL / 512) * 66));

    std::vector<float> h_H_gu(size_t(D_MODEL) * D_MODEL), h_H_dn(size_t(FF_EXP) * FF_EXP);
    std::vector<float> Ht_gu, U_gu, D_gu, Ht_dn, U_dn, D_dn;
    std::vector<float> h_batch_w(size_t(BATCH_ROWS) * D_MODEL);

    const float neg_one = -1.0f, one = 1.0f;
    auto t_all = std::chrono::steady_clock::now();

    for (int il = 0; il < N_LAYERS; ++il) {
        auto tl = std::chrono::steady_clock::now();
        // Exact P7-L1B cand_A layout: L00..L05 + L24..L39 = E8_240_G512 (22), L06..L23 = BW16_4096_G512 (18)
        bool use_e8 = (il < 6 || il >= 24);
        int blk_b = use_e8 ? 8 : 16;
        uint32_t kind = use_e8 ? KIND_E8_240_G512 : KIND_BW16_4096_G512;
        uint64_t gb_w = use_e8 ? 66ULL : 50ULL;

        hfs.read(reinterpret_cast<char*>(h_H_gu.data()), h_H_gu.size() * 4);
        hfs.read(reinterpret_cast<char*>(h_H_dn.data()), h_H_dn.size() * 4);

        if (bw_lo >= 0) {
            if (il < bw_lo || il > bw_hi) continue;
            use_e8 = false; blk_b = 16; kind = KIND_BW16_4096_G512; gb_w = 50ULL;
        }

        double err_gu = block_ldl_factor(h_H_gu.data(), D_MODEL, blk_b, damp, Ht_gu, U_gu, D_gu);
        double err_dn = block_ldl_factor(h_H_dn.data(), FF_EXP, blk_b, damp, Ht_dn, U_dn, D_dn);

        std::string names[3] = {
            "blk." + std::to_string(il) + ".ffn_gate_exps.weight",
            "blk." + std::to_string(il) + ".ffn_up_exps.weight",
            "blk." + std::to_string(il) + ".ffn_down_exps.weight"
        };
        std::vector<uint8_t> packed[3];
        double ldlq_vs_naive_ratio = 0.0;

        for (int m = 0; m < 3; ++m) {
            int64_t tid = gguf_find_tensor(uctx, names[m].c_str());
            struct ggml_tensor* t = ggml_get_tensor(gctx, names[m].c_str());
            const auto* tr = ggml_get_type_traits(t->type);
            int K = int(t->ne[0]), N = int(t->ne[1]), E = int(t->ne[2]);
            size_t rb = ggml_row_size(t->type, K);
            int total_rows = E * N;
            int n_grp = K / 512;
            size_t row_out_b = size_t(n_grp) * gb_w;
            packed[m].resize(size_t(total_rows) * row_out_b);

            std::vector<uint8_t> raw(ggml_nbytes(t));
            gfs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(uctx, tid)));
            gfs.read(reinterpret_cast<char*>(raw.data()), raw.size());

            const auto& U_cur = (m == 2) ? U_dn : U_gu;
            const auto& D_cur = (m == 2) ? D_dn : D_gu;
            const auto& Ht_cur = (m == 2) ? Ht_dn : Ht_gu;
            const float* signs = (m == 2) ? s512.data() : s2048.data();
            CK(cudaMemcpy(d_U, U_cur.data(), U_cur.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_D, D_cur.data(), D_cur.size() * 4, cudaMemcpyHostToDevice));

            const int blks_per_grp = 512 / blk_b;
            for (int r0 = 0; r0 < total_rows; r0 += BATCH_ROWS) {
                int br = std::min(BATCH_ROWS, total_rows - r0);
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < br; ++r) {
                    float* dst = h_batch_w.data() + size_t(r) * K;
                    const uint8_t* sr = raw.data() + size_t(r0 + r) * rb;
                    if (t->type == GGML_TYPE_F32) std::memcpy(dst, sr, size_t(K) * 4);
                    else tr->to_float(sr, dst, K);
                    fwht_inplace(dst, K, signs);
                }
                CK(cudaMemcpy(d_W_orig, h_batch_w.data(), size_t(br) * K * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_W_cur, d_W_orig, size_t(br) * K * 4, cudaMemcpyDeviceToDevice));

                for (int g = 0; g < n_grp; ++g) {
                    // Save d_W_cur[:, g*512:(g+1)*512] before Pass 1
                    CK(cudaMemcpy2D(d_W_g_start, 512 * 4, d_W_cur + g * 512, size_t(K) * 4,
                                    512 * 4, br, cudaMemcpyDeviceToDevice));
                    k_init_group_scale<<<(br + 127) / 128, 128>>>(d_W_cur, br, K, g, use_e8 ? 512.0 : 256.0, d_sg);

                    float cur_beta = use_e8 ? e8_beta : bw_beta;
                    for (int pass = 0; pass < 2; ++pass) {
                        if (pass == 1) {
                            k_finalize_f16_scale<<<(br + 127) / 128, 128>>>(d_num, d_den, d_wDw, cur_beta, d_sg, br);
                            CK(cudaMemcpy2D(d_W_cur + g * 512, size_t(K) * 4, d_W_g_start, 512 * 4,
                                            512 * 4, br, cudaMemcpyDeviceToDevice));
                        } else {
                            CK(cudaMemset(d_num, 0, size_t(br) * 8));
                            CK(cudaMemset(d_den, 0, size_t(br) * 8));
                            CK(cudaMemset(d_wDw, 0, size_t(br) * 8));
                        }
                        for (int j = 0; j < blks_per_grp; ++j) {
                            int J = g * blks_per_grp + j;
                            const float* d_DJ = d_D + size_t(J) * blk_b * blk_b;
                            if (use_e8) {
                                int warps_per_blk = 4; // 128 threads = 4 warps
                                int grid = (br + warps_per_blk - 1) / warps_per_blk;
                                k_ldlq_e8_block<<<grid, warps_per_blk * 32>>>(
                                    d_W_cur, d_W_orig, d_DJ, d_sg, br, K, J, g, pass,
                                    d_E_blk, d_E_grp, d_num, d_den, d_wDw, d_codes);
                            } else {
                                k_ldlq_bw16_block<<<(br + 127) / 128, 128>>>(
                                    d_W_cur, d_W_orig, d_DJ, d_sg, br, K, J, g, pass,
                                    d_E_blk, d_E_grp, d_num, d_den, d_wDw, d_codes);
                            }
                            if (j + 1 < blks_per_grp) {
                                int c_next = (J + 1) * blk_b;
                                int cols = (g + 1) * 512 - c_next;
                                // Row-major: W_cur[:, c_next:end_g] -= E_blk @ U[J*b:(J+1)*b, c_next:end_g]
                                CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N,
                                               cols, br, blk_b,
                                               &neg_one, d_U + size_t(J * blk_b) * K + c_next, K,
                                               d_E_blk, blk_b,
                                               &one, d_W_cur + c_next, K));
                            }
                        }
                    }
                    // Inter-group propagation: W_cur[:, (g+1)*512:] -= E_grp @ U[g*512:(g+1)*512, (g+1)*512:]
                    if (g + 1 < n_grp) {
                        int c_next = (g + 1) * 512;
                        int cols = K - c_next;
                        CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N,
                                       cols, br, 512,
                                       &neg_one, d_U + size_t(g * 512) * K + c_next, K,
                                       d_E_grp, 512,
                                       &one, d_W_cur + c_next, K));
                    }
                }
                CK(cudaMemcpy(packed[m].data() + size_t(r0) * row_out_b, d_codes, size_t(br) * row_out_b, cudaMemcpyDeviceToHost));

                // Strict per-layer Hessian-error check on first batch of gate (m == 0) for L00, L06, and every 5th layer
                if (m == 0 && r0 == 0 && (il == 0 || il == 6 || (il % 10) == 0 || il == 39)) {
                    int n_chk = 32;
                    double s_naive = 0.0, s_ldlq = 0.0;
                    std::vector<float> en(K), el(K);
                    for (int r = 0; r < n_chk; ++r) {
                        const float* wr = h_batch_w.data() + size_t(r) * K;
                        const uint8_t* pr = packed[m].data() + size_t(r) * row_out_b;
                        if (use_e8) {
                            naive_pack_e8_row(wr, K, e8_f, e8_n2, e8_beta, en.data());
                            decode_ldlq_e8_row(pr, wr, K, e8_f, el.data());
                        } else {
                            naive_pack_bw16_row(wr, K, rm8, t1, bw_beta, en.data());
                            decode_ldlq_bw16_row(pr, wr, K, rm8, t1, el.data());
                        }
                        s_naive += hess_quad_form(en.data(), Ht_cur.data(), K);
                        s_ldlq  += hess_quad_form(el.data(), Ht_cur.data(), K);
                    }
                    ldlq_vs_naive_ratio = s_ldlq / std::max(s_naive, 1e-30);
                    std::printf("[ldlq-chk] L%02d (%s) ldl_rel=(%.2e,%.2e) naive_H_err=%.6e ldlq_H_err=%.6e ratio=%.4f (%.1f%% cut)\n",
                                il, use_e8 ? "E8_G512" : "BW16", err_gu, err_dn,
                                s_naive / n_chk, s_ldlq / n_chk, ldlq_vs_naive_ratio,
                                100.0 * (1.0 - ldlq_vs_naive_ratio));
                    std::fflush(stdout);
                    if ((il == 0 || il == 6) && !(s_ldlq < s_naive)) {
                        std::fprintf(stderr, "FATAL: LDLQ did not beat naive on L%02d!\n", il);
                        return 3;
                    }
                }
            }
        }

        // Write UORM v3 shard
        char fn[512];
        std::snprintf(fn, sizeof(fn), "%s/uorq40_moe_L%02d.bin", out_dir.c_str(), il);
        std::ofstream ofs(fn, std::ios::binary);
        uint8_t hdr[64] = {};
        std::memcpy(hdr, "UORM", 4);
        uint32_t ver = 3, u_il = il, u_e = N_EXPERTS, u_d = D_MODEL, u_ff = FF_EXP;
        uint64_t gate_eb = uint64_t(FF_EXP) * (D_MODEL / 512) * gb_w;
        uint64_t down_eb = uint64_t(D_MODEL) * (FF_EXP / 512) * gb_w;
        uint64_t exp_bytes = gate_eb * 2 + down_eb;
        std::memcpy(hdr + 4, &ver, 4); std::memcpy(hdr + 8, &u_il, 4);
        std::memcpy(hdr + 12, &u_e, 4); std::memcpy(hdr + 16, &u_d, 4);
        std::memcpy(hdr + 20, &u_ff, 4); std::memcpy(hdr + 24, &exp_bytes, 8);
        std::memcpy(hdr + 32, &kind, 4);
        ofs.write(reinterpret_cast<const char*>(hdr), 64);
        for (int e = 0; e < N_EXPERTS; ++e) {
            ofs.write(reinterpret_cast<const char*>(packed[0].data() + size_t(e) * gate_eb), gate_eb);
            ofs.write(reinterpret_cast<const char*>(packed[1].data() + size_t(e) * gate_eb), gate_eb);
            ofs.write(reinterpret_cast<const char*>(packed[2].data() + size_t(e) * down_eb), down_eb);
        }
        if ((il % 5) == 0 || il == 39) {
            std::printf("[ldlq-pack] L%02d %s written in %.1fs\n",
                        il, use_e8 ? "E8_G512" : "BW16",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count());
            std::fflush(stdout);
        }
    }

    std::printf("[ldlq-pack] DONE 40/40 layers in %.1fs\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
    cublasDestroy(cub);
    gguf_free(uctx); ggml_free(gctx);
    return 0;
}
