// Stage P7-L1A: Bit-Exact SM 8.9 CUDA Pure-Integer `UORQ40` Serving Engine
//
// ZERO dense float matmul, ZERO softmax, ZERO expf/sqrtf in serving kernels.
// Matches `uor-r4-core/src/q40/int_ops.rs` and `forward.rs` bit-for-bit (`max_abs_diff == 0`).
//
// Compile on wick:
//   nvcc -O3 -arch=sm_89 --shared -Xcompiler -fPIC \
//     cuda/q40_serve.cu -o /mnt/nvme2tb/claude/uor-native/tools/libuor_q40_cuda.so

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#ifndef __SIZEOF_INT128__
#error "Requires __int128 support on x86_64/nvcc"
#endif

using i128 = __int128;
using u128 = unsigned __int128;

static constexpr int32_t Q16_ONE = 65536;

struct Q40CudaLuts {
    int32_t sigmoid[257];
    int32_t softplus[257];
    int32_t decay_exp[257];
};

__constant__ Q40CudaLuts c_luts;

// ---------------------------------------------------------------------------
// Exact Integer Device Primitives (bit-identical to Rust uor-r4-core::q40)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t clamp_i32(i128 v) {
    if (v > 2147483647) return 2147483647;
    if (v < -2147483648LL) return -2147483648;
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int32_t clamp_i32_64(int64_t v) {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return -2147483648;
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int32_t sat_add_i32(int32_t a, int32_t b) {
    int64_t s = static_cast<int64_t>(a) + static_cast<int64_t>(b);
    return clamp_i32_64(s);
}

__device__ __forceinline__ uint64_t isqrt_u128_dev(u128 n) {
    if (n < 2) return static_cast<uint64_t>(n);
    uint64_t hi = static_cast<uint64_t>(n >> 64);
    int lead = (hi != 0) ? __clzll(hi) : (64 + __clzll(static_cast<uint64_t>(n)));
    int shift = (128 - lead + 1) / 2;
    u128 x = (u128(1) << shift);
    for (int it = 0; it < 128; ++it) {
        u128 nx = (x + n / x) >> 1;
        if (nx >= x) return static_cast<uint64_t>(x);
        x = nx;
    }
    return static_cast<uint64_t>(x);
}

__device__ __forceinline__ int32_t lut_sigmoid_q16(int32_t x) {
    const int32_t lo = -8 * Q16_ONE;
    const int32_t hi = 8 * Q16_ONE;
    if (x <= lo) return 0;
    if (x >= hi) return Q16_ONE;
    uint32_t u = static_cast<uint32_t>(x - lo);
    int idx = static_cast<int>(u >> 12);
    int64_t frac = static_cast<int64_t>(u & 4095);
    int64_t a = c_luts.sigmoid[idx];
    int64_t b = c_luts.sigmoid[idx + 1];
    return static_cast<int32_t>(a + (((b - a) * frac) >> 12));
}

__device__ __forceinline__ int32_t lut_silu_q16(int32_t x) {
    return static_cast<int32_t>((static_cast<int64_t>(x) * static_cast<int64_t>(lut_sigmoid_q16(x))) >> 16);
}

__device__ __forceinline__ int32_t lut_softplus_q16(int32_t x) {
    const int32_t lo = -8 * Q16_ONE;
    const int32_t hi = 8 * Q16_ONE;
    if (x <= lo) return 0;
    if (x >= hi) return x;
    uint32_t u = static_cast<uint32_t>(x - lo);
    int idx = static_cast<int>(u >> 12);
    int64_t frac = static_cast<int64_t>(u & 4095);
    int64_t a = c_luts.softplus[idx];
    int64_t b = c_luts.softplus[idx + 1];
    return static_cast<int32_t>(a + (((b - a) * frac) >> 12));
}

__device__ __forceinline__ int32_t lut_decay_exp_q16(int32_t g) {
    if (g >= 0) return Q16_ONE;
    const int32_t lo = -12 * Q16_ONE;
    if (g <= lo) return 0;
    uint32_t u = static_cast<uint32_t>(g - lo);
    int idx = static_cast<int>(u / 3072u);
    int64_t frac = static_cast<int64_t>(u % 3072u);
    int64_t a = c_luts.decay_exp[idx];
    int64_t b = c_luts.decay_exp[idx + 1];
    return static_cast<int32_t>(a + ((b - a) * frac) / 3072);
}

__device__ __forceinline__ i128 warp_sum_i128(i128 v) {
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t lo = static_cast<uint64_t>(v);
        uint64_t hi = static_cast<uint64_t>(static_cast<u128>(v) >> 64);
        uint64_t olo = __shfl_down_sync(mask, lo, offset);
        uint64_t ohi = __shfl_down_sync(mask, hi, offset);
        i128 ov = static_cast<i128>((static_cast<u128>(ohi) << 64) | static_cast<u128>(olo));
        v += ov;
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_sum_u64(uint64_t v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Activation FWHT + Bit-Plane Quantization (`ActBitPlanes64`)
// Single CTA handles up to K=8192 in shared memory (64 KB int64!).
// ---------------------------------------------------------------------------

__global__ void k_fwht_quant_bp64(
    const int32_t* __restrict__ x_q16,
    const int8_t* __restrict__ signs, // nullptr for raw (no FWHT)
    int k,
    uint64_t* __restrict__ act_pos,   // [k/64 * 7]
    uint64_t* __restrict__ act_neg,   // [k/64 * 7]
    int64_t* __restrict__ act_max_abs // [1]
) {
    extern __shared__ int64_t sh[];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    for (int i = tid; i < k; i += nt) {
        int64_t v = static_cast<int64_t>(x_q16[i]);
        if (signs != nullptr) v *= static_cast<int64_t>(signs[i]);
        sh[i] = v;
    }
    __syncthreads();

    if (signs != nullptr) {
        int stage = 0;
        for (int len = 1; len < k; len <<= 1) {
            int half = k >> 1;
            for (int p = tid; p < half; p += nt) {
                int blk = p / len;
                int j = p % len;
                int idx = blk * (len << 1) + j;
                int64_t a = sh[idx];
                int64_t b = sh[idx + len];
                sh[idx] = a + b;
                sh[idx + len] = a - b;
            }
            __syncthreads();
            stage++;
            if (stage % 2 == 0) {
                for (int i = tid; i < k; i += nt) sh[i] >>= 1;
                __syncthreads();
            }
        }
        if (stage % 2 == 1) {
            for (int i = tid; i < k; i += nt) sh[i] = (sh[i] * 23170LL) >> 15;
            __syncthreads();
        }
    }

    // Parallel max_abs
    __shared__ int64_t smax[256];
    int64_t lm = 0;
    for (int i = tid; i < k; i += nt) {
        int64_t av = sh[i] < 0 ? -sh[i] : sh[i];
        if (av > lm) lm = av;
    }
    smax[tid] = lm;
    __syncthreads();
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];
        }
        __syncthreads();
    }
    const int64_t max_abs = smax[0];
    if (tid == 0) *act_max_abs = max_abs;

    const int n_lanes = k / 64;
    for (int lane = tid; lane < n_lanes; lane += nt) {
        uint64_t lp[7] = {0,0,0,0,0,0,0};
        uint64_t ln[7] = {0,0,0,0,0,0,0};
        if (max_abs > 0) {
            const int base = lane * 64;
            for (int bi = 0; bi < 64; ++bi) {
                int64_t v = sh[base + bi];
                u128 av = static_cast<u128>(v < 0 ? -v : v);
                u128 q128 = (av * 127 + static_cast<u128>(max_abs / 2)) / static_cast<u128>(max_abs);
                uint32_t q = q128 > 127 ? 127u : static_cast<uint32_t>(q128);
                uint64_t mask = 1ULL << bi;
                if (v >= 0) {
                    for (int b = 0; b < 7; ++b) if (q & (1u << b)) lp[b] |= mask;
                } else {
                    for (int b = 0; b < 7; ++b) if (q & (1u << b)) ln[b] |= mask;
                }
            }
        }
        for (int b = 0; b < 7; ++b) {
            act_pos[lane * 7 + b] = lp[b];
            act_neg[lane * 7 + b] = ln[b];
        }
    }
}

// ---------------------------------------------------------------------------
// Pillar 1: Bitwise `AND + __popcll + bit-shift` MatVec Kernels
// 1 warp (32 lanes) per output row.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t ld_u64_unaligned(const uint8_t* p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

__global__ void k_int4_bp_g64_matvec(
    const uint64_t* __restrict__ act_pos, // [n_groups * 7]
    const uint64_t* __restrict__ act_neg, // [n_groups * 7]
    const int64_t* __restrict__ act_max_abs,
    const uint8_t* __restrict__ w_bytes,
    int k,
    int n_out,
    int32_t* __restrict__ out_q16
) {
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (global_warp >= n_out) return;

    const int64_t max_abs = *act_max_abs;
    if (max_abs == 0) {
        if (lane == 0) out_q16[global_warp] = 0;
        return;
    }

    const int n_groups = k / 64;
    const size_t row_bytes = static_cast<size_t>(n_groups) * 36ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(global_warp) * row_bytes;

    i128 acc_q28 = 0;
    for (int g = lane; g < n_groups; g += 32) {
        const uint8_t* gp = row + g * 36;
        uint16_t mant;
        int8_t shift;
        memcpy(&mant, gp + 32, 2);
        memcpy(&shift, gp + 34, 1);
        if (mant == 0) continue;

        uint64_t w_sign = ld_u64_unaligned(gp + 0);
        uint64_t w_b0   = ld_u64_unaligned(gp + 8);
        uint64_t w_b1   = ld_u64_unaligned(gp + 16);
        uint64_t w_b2   = ld_u64_unaligned(gp + 24);
        const uint64_t* xp = act_pos + g * 7;
        const uint64_t* xn = act_neg + g * 7;

        int64_t g_dot = 0;
        uint64_t w_planes[3] = {w_b0, w_b1, w_b2};
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            uint64_t wm = w_planes[m];
            uint64_t wp = (~w_sign) & wm;
            uint64_t wn = w_sign & wm;
            int64_t m_dot = 0;
            #pragma unroll
            for (int b = 0; b < 7; ++b) {
                uint64_t xpb = xp[b];
                uint64_t xnb = xn[b];
                int64_t c = __popcll(xpb & wp) - __popcll(xpb & wn)
                          - __popcll(xnb & wp) + __popcll(xnb & wn);
                m_dot += c << b;
            }
            g_dot += m_dot << m;
        }
        i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
        int sh = static_cast<int>(shift) + 28;
        if (sh >= 0) {
            acc_q28 += (prod << (sh > 60 ? 60 : sh));
        } else {
            int r = -sh;
            acc_q28 += (prod >> (r > 120 ? 120 : r));
        }
    }
    acc_q28 = warp_sum_i128(acc_q28);
    if (lane == 0) {
        i128 num = acc_q28 * static_cast<i128>(max_abs);
        i128 q28 = num / static_cast<i128>(127);
        out_q16[global_warp] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_ternary_bp_g256_matvec(
    const uint64_t* __restrict__ act_pos, // [k/64 * 7]
    const uint64_t* __restrict__ act_neg,
    const int64_t* __restrict__ act_max_abs,
    const uint8_t* __restrict__ w_bytes,
    int k,
    int n_out,
    int32_t* __restrict__ out_q16
) {
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (global_warp >= n_out) return;

    const int64_t max_abs = *act_max_abs;
    if (max_abs == 0) {
        if (lane == 0) out_q16[global_warp] = 0;
        return;
    }

    const int n_groups = k / 256;
    const size_t row_bytes = static_cast<size_t>(n_groups) * 68ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(global_warp) * row_bytes;

    i128 acc_q28 = 0;
    for (int g = lane; g < n_groups; g += 32) {
        const uint8_t* gp = row + g * 68;
        uint16_t mant;
        int8_t shift;
        memcpy(&mant, gp + 64, 2);
        memcpy(&shift, gp + 66, 1);
        if (mant == 0) continue;

        int64_t g_dot = 0;
        #pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            int act_lane = g * 4 + c4;
            uint64_t wp = ld_u64_unaligned(gp + c4 * 8);
            uint64_t wn = ld_u64_unaligned(gp + 32 + c4 * 8);
            const uint64_t* xp = act_pos + act_lane * 7;
            const uint64_t* xn = act_neg + act_lane * 7;
            #pragma unroll
            for (int b = 0; b < 7; ++b) {
                uint64_t xpb = xp[b];
                uint64_t xnb = xn[b];
                int64_t c = __popcll(xpb & wp) - __popcll(xpb & wn)
                          - __popcll(xnb & wp) + __popcll(xnb & wn);
                g_dot += c << b;
            }
        }
        i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
        int sh = static_cast<int>(shift) + 28;
        if (sh >= 0) {
            acc_q28 += (prod << (sh > 60 ? 60 : sh));
        } else {
            int r = -sh;
            acc_q28 += (prod >> (r > 120 ? 120 : r));
        }
    }
    acc_q28 = warp_sum_i128(acc_q28);
    if (lane == 0) {
        i128 q28 = (acc_q28 * static_cast<i128>(max_abs)) / static_cast<i128>(127);
        out_q16[global_warp] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_decode_int4_emb_row(
    const uint8_t* __restrict__ row_bytes,
    int d,
    int hc,
    int32_t* __restrict__ res_hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    int g = i >> 6;
    int bi = i & 63;
    const uint8_t* gp = row_bytes + g * 36;
    uint64_t w_sign = ld_u64_unaligned(gp + 0);
    uint64_t w_b0   = ld_u64_unaligned(gp + 8);
    uint64_t w_b1   = ld_u64_unaligned(gp + 16);
    uint64_t w_b2   = ld_u64_unaligned(gp + 24);
    uint16_t mant;
    int8_t shift;
    memcpy(&mant, gp + 32, 2);
    memcpy(&shift, gp + 34, 1);
    int64_t mag = ((w_b0 >> bi) & 1ULL) | (((w_b1 >> bi) & 1ULL) << 1) | (((w_b2 >> bi) & 1ULL) << 2);
    int64_t q = ((w_sign >> bi) & 1ULL) ? -mag : mag;
    int64_t prod = q * static_cast<int64_t>(mant);
    int sh = static_cast<int>(shift) + 16;
    int64_t val = (sh >= 0) ? (prod << (sh > 62 ? 62 : sh)) : (prod >> ((-sh) > 63 ? 63 : (-sh)));
    int32_t q16 = clamp_i32_64(val);
    for (int c = 0; c < hc; ++c) res_hc[c * d + i] = q16;
}

// ---------------------------------------------------------------------------
// Norm / HC / PLE / DeltaNet / Zero-Softmax Cubic-QSA / Router Kernels
// ---------------------------------------------------------------------------

__global__ void k_grouped_rmsnorm(
    const int32_t* __restrict__ x,
    const int32_t* __restrict__ w,
    int n_groups,
    int group_len,
    uint64_t eps_q32,
    int32_t* __restrict__ out
) {
    const int g = blockIdx.x;
    if (g >= n_groups) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int32_t* xg = x + g * group_len;
    const int32_t* wg = w + g * group_len;
    int32_t* og = out + g * group_len;

    u128 sum = 0;
    for (int i = tid; i < group_len; i += nt) {
        int64_t v = static_cast<int64_t>(xg[i]);
        uint64_t av = static_cast<uint64_t>(v < 0 ? -v : v);
        sum += static_cast<u128>(av) * static_cast<u128>(av);
    }
    __shared__ u128 ssum[256];
    ssum[tid] = sum;
    __syncthreads();
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    u128 mean_q32 = ssum[0] / static_cast<u128>(group_len) + static_cast<u128>(eps_q32);
    uint64_t rms_q16 = isqrt_u128_dev(mean_q32);
    if (rms_q16 == 0) rms_q16 = 1;
    i128 r = static_cast<i128>(rms_q16);
    for (int i = tid; i < group_len; i += nt) {
        i128 xn = (static_cast<i128>(xg[i]) << 16) / r;
        og[i] = clamp_i32((xn * static_cast<i128>(wg[i])) >> 16);
    }
}

__global__ void k_silu_div_hc(int32_t* x, int n, int div_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t v = x[i] / div_hc;
    x[i] = lut_silu_q16(v);
}

__global__ void k_hc_gate_mean(
    const int32_t* __restrict__ xn,
    const int32_t* __restrict__ gate,
    int d,
    int hc,
    int32_t* __restrict__ mixed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    int32_t acc = 0;
    for (int c = 0; c < hc; ++c) {
        int32_t g = lut_sigmoid_q16(gate[c * d + i]);
        int32_t gv = static_cast<int32_t>((static_cast<int64_t>(xn[c * d + i]) * static_cast<int64_t>(g)) >> 16);
        acc += gv; // wrap-matches Rust wrapping_add
    }
    mixed[i] = acc / hc;
}

__global__ void k_hc_combine(
    int32_t* __restrict__ res_hc,
    const int32_t* __restrict__ block_out,
    const int32_t* __restrict__ inject_raw, // already divided? no, divide by hc here!
    int d,
    int hc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d * hc) return;
    int c = idx / d;
    int i = idx % d;
    int32_t inj = inject_raw[c] / hc;
    int32_t w = 2 * lut_sigmoid_q16(inj);
    int32_t add = static_cast<int32_t>((static_cast<int64_t>(block_out[i]) * static_cast<int64_t>(w)) >> 16);
    res_hc[idx] = sat_add_i32(res_hc[idx], add);
}

__global__ void k_ple_gate_apply(
    const int32_t* __restrict__ kn,
    const int32_t* __restrict__ qn,
    const int32_t* __restrict__ val,
    int d,
    int32_t* __restrict__ gated
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int32_t* kc = kn + c * d;
    const int32_t* qc = qn + c * d;
    i128 dot = 0;
    for (int i = tid; i < d; i += nt) {
        dot += static_cast<i128>(kc[i]) * static_cast<i128>(qc[i]);
    }
    __shared__ i128 sdot[256];
    sdot[tid] = dot;
    __syncthreads();
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) sdot[tid] += sdot[tid + s];
        __syncthreads();
    }
    uint64_t inv_sqrt_d = isqrt_u128_dev((u128(1) << 64) / static_cast<u128>(d));
    int64_t s_q16 = static_cast<int64_t>(((sdot[0] >> 16) * static_cast<i128>(inv_sqrt_d)) >> 32);
    uint64_t abs_s = static_cast<uint64_t>(s_q16 < 0 ? -s_q16 : s_q16);
    u128 abs_q32 = static_cast<u128>(abs_s) << 16;
    if (abs_q32 < 4295) abs_q32 = 4295;
    int32_t mag = static_cast<int32_t>(isqrt_u128_dev(abs_q32));
    int32_t sg = (s_q16 >= 0) ? mag : -mag;
    int32_t g = lut_sigmoid_q16(sg);
    int32_t* oc = gated + c * d;
    for (int i = tid; i < d; i += nt) {
        oc[i] = static_cast<int32_t>((static_cast<int64_t>(val[i]) * static_cast<int64_t>(g)) >> 16);
    }
}

__global__ void k_ple_conv_update_add(
    const int32_t* __restrict__ norm_g,
    const int32_t* __restrict__ gated,
    const int32_t* __restrict__ conv_w,
    int32_t* __restrict__ ple_hist,
    int32_t* __restrict__ res_hc,
    int hc_dim,
    int kern,
    int dil
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    int hist = (kern - 1) * dil;
    int64_t acc = 0;
    for (int k = 0; k < kern; ++k) {
        int lag = (kern - 1 - k) * dil;
        int32_t x = (lag == 0) ? norm_g[c] : ple_hist[(hist - lag) * hc_dim + c];
        int32_t w = conv_w[c * kern + k];
        acc += (static_cast<int64_t>(x) * static_cast<int64_t>(w)) >> 16;
    }
    int32_t co = lut_silu_q16(clamp_i32_64(acc));
    for (int h = 0; h < hist - 1; ++h) {
        ple_hist[h * hc_dim + c] = ple_hist[(h + 1) * hc_dim + c];
    }
    ple_hist[(hist - 1) * hc_dim + c] = norm_g[c];
    res_hc[c] = sat_add_i32(sat_add_i32(res_hc[c], gated[c]), co);
}

__global__ void k_ssm_conv_silu(
    const int32_t* __restrict__ qkv,
    const int32_t* __restrict__ conv_w,
    int32_t* __restrict__ conv_hist,
    int32_t* __restrict__ qkv_s,
    int qkv_c,
    int conv_k
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv_c) return;
    int hist = conv_k - 1;
    int64_t acc = 0;
    for (int k = 0; k < hist; ++k) {
        acc += (static_cast<int64_t>(conv_hist[k * qkv_c + c]) * static_cast<int64_t>(conv_w[c * conv_k + k])) >> 16;
    }
    acc += (static_cast<int64_t>(qkv[c]) * static_cast<int64_t>(conv_w[c * conv_k + hist])) >> 16;
    qkv_s[c] = lut_silu_q16(clamp_i32_64(acc));
    for (int k = 0; k < hist - 1; ++k) {
        conv_hist[k * qkv_c + c] = conv_hist[(k + 1) * qkv_c + c];
    }
    conv_hist[(hist - 1) * qkv_c + c] = qkv[c];
}

__global__ void k_l2_norm_heads(
    const int32_t* __restrict__ src,
    int n_heads,
    int head_dim,
    uint64_t eps_q32,
    int32_t* __restrict__ dst
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const int32_t* x = src + h * head_dim;
    int32_t* y = dst + h * head_dim;
    u128 sum = 0;
    for (int i = tid; i < head_dim; i += nt) {
        int64_t v = x[i];
        uint64_t av = static_cast<uint64_t>(v < 0 ? -v : v);
        sum += static_cast<u128>(av) * static_cast<u128>(av);
    }
    __shared__ u128 ssum[128];
    ssum[tid] = sum;
    __syncthreads();
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    uint64_t nrm = isqrt_u128_dev(ssum[0] + static_cast<u128>(eps_q32));
    if (nrm == 0) nrm = 1;
    for (int i = tid; i < head_dim; i += nt) {
        y[i] = clamp_i32((static_cast<i128>(x[i]) << 16) / static_cast<i128>(nrm));
    }
}

// 1 CTA per v-head (32 CTAs in parallel!), 1 thread per state row j in [0..s_dim)
__global__ void k_deltanet_q18_step(
    const int32_t* __restrict__ qn,      // [nk * s_dim]
    const int32_t* __restrict__ kn,      // [nk * s_dim]
    const int32_t* __restrict__ v_all,   // [nv * s_dim]
    const int32_t* __restrict__ ba,      // [nv * 2]
    const int32_t* __restrict__ z,       // [nv * s_dim]
    const int32_t* __restrict__ ssm_a,   // [nv]
    const int32_t* __restrict__ ssm_dt,  // [nv]
    const int32_t* __restrict__ ssm_norm,// [s_dim]
    int32_t* __restrict__ state_q18,     // [nv * s_dim * s_dim]
    int32_t* __restrict__ attn_o,        // [nv * s_dim]
    int nk,
    int nv,
    int s_dim,
    uint64_t eps_q32
) {
    const int hv = blockIdx.x;
    if (hv >= nv) return;
    const int j = threadIdx.x; // [0..s_dim)
    const int hk = hv % nk;    // CRITICAL: modulo nk!

    const int32_t beta_q16 = lut_sigmoid_q16(ba[hv]);
    const int32_t sp_q16 = lut_softplus_q16(sat_add_i32(ba[nv + hv], ssm_dt[hv]));
    const int32_t g_q16 = static_cast<int32_t>((static_cast<int64_t>(sp_q16) * static_cast<int64_t>(ssm_a[hv])) >> 16);
    const int64_t dec_q16 = static_cast<int64_t>(lut_decay_exp_q16(g_q16));

    const int32_t* qh = qn + hk * s_dim;
    const int32_t* kh = kn + hk * s_dim;
    const int32_t* vh = v_all + hv * s_dim;
    int32_t* row = state_q18 + (hv * s_dim + j) * s_dim;

    i128 sum_k = 0;
    for (int i = 0; i < s_dim; ++i) {
        int32_t sv = static_cast<int32_t>((static_cast<int64_t>(row[i]) * dec_q16) >> 16);
        row[i] = sv;
        sum_k += static_cast<i128>(sv) * static_cast<i128>(kh[i]);
    }
    int64_t pred_q16 = static_cast<int64_t>(sum_k >> 18);
    int64_t err_q16 = static_cast<int64_t>(vh[j]) - pred_q16;
    int32_t dj = clamp_i32_64((err_q16 * static_cast<int64_t>(beta_q16)) >> 16);

    i128 sum_q = 0;
    for (int i = 0; i < s_dim; ++i) {
        int64_t upd = (static_cast<int64_t>(dj) * static_cast<int64_t>(kh[i])) >> 14;
        int32_t sv = clamp_i32_64(static_cast<int64_t>(row[i]) + upd);
        row[i] = sv;
        sum_q += static_cast<i128>(sv) * static_cast<i128>(qh[i]);
    }
    uint64_t inv_sqrt_s = isqrt_u128_dev((u128(1) << 64) / static_cast<u128>(s_dim));
    int32_t oh_raw = clamp_i32(((sum_q >> 18) * static_cast<i128>(inv_sqrt_s)) >> 32);

    __shared__ u128 ssq[128];
    __shared__ int32_t sraw[128];
    sraw[j] = oh_raw;
    uint64_t av = static_cast<uint64_t>(oh_raw < 0 ? -static_cast<int64_t>(oh_raw) : static_cast<int64_t>(oh_raw));
    ssq[j] = static_cast<u128>(av) * static_cast<u128>(av);
    __syncthreads();
    for (int s = s_dim >> 1; s > 0; s >>= 1) {
        if (j < s) ssq[j] += ssq[j + s];
        __syncthreads();
    }
    uint64_t rms = isqrt_u128_dev(ssq[0] / static_cast<u128>(s_dim) + static_cast<u128>(eps_q32));
    if (rms == 0) rms = 1;
    i128 xn = (static_cast<i128>(sraw[j]) << 16) / static_cast<i128>(rms);
    int32_t oh_norm = clamp_i32((xn * static_cast<i128>(ssm_norm[j])) >> 16);
    int32_t zg = lut_sigmoid_q16(z[hv * s_dim + j]);
    attn_o[hv * s_dim + j] = static_cast<int32_t>((static_cast<int64_t>(oh_norm) * static_cast<int64_t>(zg)) >> 16);
}

__global__ void k_qsa_norm_rope(
    const int32_t* __restrict__ qfull,
    const int32_t* __restrict__ kcur,
    const int32_t* __restrict__ wqn,
    const int32_t* __restrict__ wkn,
    const int16_t* __restrict__ rope_cos,
    const int16_t* __restrict__ rope_sin,
    int nh,
    int nhkv,
    int hd,
    int rdim,
    int pos,
    uint64_t eps_q32,
    int32_t* __restrict__ qn,
    int32_t* __restrict__ gate,
    int32_t* __restrict__ kn_dst
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const bool is_q = (h < nh);
    const int idx = is_q ? h : (h - nh);
    const int32_t* src = is_q ? (qfull + idx * hd * 2) : (kcur + idx * hd);
    const int32_t* wn = is_q ? wqn : wkn;
    int32_t* dst = is_q ? (qn + idx * hd) : (kn_dst + idx * hd);

    if (is_q) {
        for (int i = tid; i < hd; i += nt) gate[idx * hd + i] = src[hd + i];
    }

    __shared__ u128 ssum[256];
    u128 sum = 0;
    for (int i = tid; i < hd; i += nt) {
        int64_t v = src[i];
        uint64_t av = static_cast<uint64_t>(v < 0 ? -v : v);
        sum += static_cast<u128>(av) * static_cast<u128>(av);
    }
    ssum[tid] = sum;
    __syncthreads();
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    uint64_t rms = isqrt_u128_dev(ssum[0] / static_cast<u128>(hd) + static_cast<u128>(eps_q32));
    if (rms == 0) rms = 1;
    for (int i = tid; i < hd; i += nt) {
        i128 xn = (static_cast<i128>(src[i]) << 16) / static_cast<i128>(rms);
        dst[i] = clamp_i32((xn * static_cast<i128>(wn[i])) >> 16);
    }
    __syncthreads();
    int half = rdim / 2;
    if (tid < half) {
        int64_t x0 = dst[tid];
        int64_t x1 = dst[tid + half];
        int64_t c = rope_cos[pos * half + tid];
        int64_t s = rope_sin[pos * half + tid];
        dst[tid] = static_cast<int32_t>((x0 * c - x1 * s) >> 15);
        dst[tid + half] = static_cast<int32_t>((x0 * s + x1 * c) >> 15);
    }
}

__global__ void k_qsa_attend(
    const int32_t* __restrict__ qn,       // [nh * hd]
    const int32_t* __restrict__ gate,     // [nh * hd]
    const int32_t* __restrict__ kv_k,     // [max_ctx * nhkv * hd]
    const int32_t* __restrict__ kv_v,     // [max_ctx * nhkv * hd]
    int nh,
    int nhkv,
    int hd,
    int seq_len,
    int cubic_mode,                       // 1 = zero-softmax cubic, 0 = diag softmax
    int32_t bias_q16,
    int32_t* __restrict__ attn_gated      // [nh * hd]
) {
    const int h = blockIdx.x;
    if (h >= nh) return;
    const int tid = threadIdx.x;
    const int kvh = h / (nh / nhkv);
    const int32_t* qh = qn + h * hd;
    const size_t kv_stride = static_cast<size_t>(nhkv * hd);

    extern __shared__ int32_t s_mem[];
    int32_t* weights = s_mem; // [seq_len]
    // Simple exact score compute: 1 thread/token for weights
    uint64_t inv_sqrt_hd = isqrt_u128_dev((u128(1) << 64) / static_cast<u128>(hd));
    for (int t = tid; t < seq_len; t += blockDim.x) {
        const int32_t* kt = kv_k + static_cast<size_t>(t) * kv_stride + kvh * hd;
        i128 dot = 0;
        for (int i = 0; i < hd; ++i) dot += static_cast<i128>(qh[i]) * static_cast<i128>(kt[i]);
        weights[t] = clamp_i32(((dot >> 16) * static_cast<i128>(inv_sqrt_hd)) >> 32);
    }
    __syncthreads();

    if (tid == 0) {
        if (cubic_mode) {
            u128 sum_u3 = 0;
            for (int t = 0; t < seq_len; ++t) {
                int64_t s = static_cast<int64_t>(weights[t]) + static_cast<int64_t>(bias_q16);
                u128 u = (s > 0) ? static_cast<u128>(s) : 0;
                u128 cap = static_cast<u128>(16) * static_cast<u128>(Q16_ONE);
                if (u > cap) u = cap;
                u128 u2 = (u * u) >> 16;
                u128 u3 = (u2 * u) >> 16;
                weights[t] = static_cast<int32_t>(u3 > 0x7fffffffULL ? 0x7fffffffULL : u3);
                // Safe: store u3 directly if max_u3 <= 16^3 * 65536 = 2^28 < 2^31!
                sum_u3 += u3;
            }
            u128 den = sum_u3 + 7u;
            for (int t = 0; t < seq_len; ++t) {
                u128 w = (static_cast<u128>(static_cast<uint32_t>(weights[t])) << 16) / den;
                weights[t] = static_cast<int32_t>(w > static_cast<u128>(Q16_ONE) ? Q16_ONE : w);
            }
        } else {
            int32_t mx = weights[0];
            for (int t = 1; t < seq_len; ++t) if (weights[t] > mx) mx = weights[t];
            int64_t sum = 0;
            for (int t = 0; t < seq_len; ++t) {
                int64_t d = static_cast<int64_t>(weights[t]) - static_cast<int64_t>(mx);
                int32_t w = lut_decay_exp_q16(clamp_i32_64(d));
                weights[t] = w;
                sum += w;
            }
            int64_t den = sum > 0 ? sum : 1;
            for (int t = 0; t < seq_len; ++t) {
                weights[t] = static_cast<int32_t>((static_cast<int64_t>(weights[t]) << 16) / den);
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < hd; i += blockDim.x) {
        i128 acc = 0;
        for (int t = 0; t < seq_len; ++t) {
            const int32_t* vt = kv_v + static_cast<size_t>(t) * kv_stride + kvh * hd;
            acc += static_cast<i128>(weights[t]) * static_cast<i128>(vt[i]);
        }
        int32_t o_q16 = clamp_i32(acc >> 16);
        int32_t g_q16 = lut_sigmoid_q16(gate[h * hd + i]);
        attn_gated[h * hd + i] = static_cast<int32_t>((static_cast<int64_t>(o_q16) * static_cast<int64_t>(g_q16)) >> 16);
    }
}

__global__ void k_swiglu_q16(const int32_t* g, const int32_t* u, int n, int32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t s = static_cast<int64_t>(lut_silu_q16(g[i]));
    out[i] = static_cast<int32_t>((s * static_cast<int64_t>(u[i])) >> 16);
}

__global__ void k_weighted_accum_q16(int32_t* dst, const int32_t* src, int n, int32_t w_q16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t add = static_cast<int32_t>((static_cast<int64_t>(src[i]) * static_cast<int64_t>(w_q16)) >> 16);
    dst[i] = sat_add_i32(dst[i], add);
}

__global__ void k_shared_gate_accum(
    int32_t* __restrict__ moe_out,
    const int32_t* __restrict__ sd,
    const int32_t* __restrict__ sw,
    const int32_t* __restrict__ cur,
    int d
) {
    __shared__ i128 sdot[256];
    int tid = threadIdx.x;
    i128 dot = 0;
    for (int i = tid; i < d; i += blockDim.x) dot += static_cast<i128>(sw[i]) * static_cast<i128>(cur[i]);
    sdot[tid] = dot;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdot[tid] += sdot[tid + s];
        __syncthreads();
    }
    int32_t sg = lut_sigmoid_q16(static_cast<int32_t>(sdot[0] >> 16));
    for (int i = tid; i < d; i += blockDim.x) {
        int32_t add = static_cast<int32_t>((static_cast<int64_t>(sd[i]) * static_cast<int64_t>(sg)) >> 16);
        moe_out[i] = sat_add_i32(moe_out[i], add);
    }
}

__global__ void k_argmax_i32(const int32_t* __restrict__ logits, int n, int* __restrict__ out_idx) {
    __shared__ int32_t sval[256];
    __shared__ int sidx[256];
    int tid = threadIdx.x;
    int32_t bv = -2147483648;
    int bi = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        int32_t v = logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sval[tid] = bv; sidx[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (sval[tid + s] > sval[tid] || (sval[tid + s] == sval[tid] && sidx[tid + s] < sidx[tid])) {
                sval[tid] = sval[tid + s]; sidx[tid] = sidx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = sidx[0];
}

__global__ void k_router_topk(
    const int32_t* __restrict__ logits,
    int n_exp,
    int top_k,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_w
) {
    __shared__ int used[16];
    __shared__ int32_t zvals[16];
    if (threadIdx.x != 0) return;
    for (int k = 0; k < top_k; ++k) {
        int best_i = -1;
        int32_t best_v = -2147483648;
        for (int i = 0; i < n_exp; ++i) {
            bool skip = false;
            for (int p = 0; p < k; ++p) if (used[p] == i) { skip = true; break; }
            if (skip) continue;
            if (best_i < 0 || logits[i] > best_v) { best_i = i; best_v = logits[i]; }
        }
        used[k] = best_i;
        zvals[k] = best_v;
        out_ids[k] = best_i;
    }
    int32_t zmax = zvals[0];
    int64_t sum = 0;
    for (int k = 0; k < top_k; ++k) {
        int32_t w = lut_decay_exp_q16(clamp_i32_64(static_cast<int64_t>(zvals[k]) - static_cast<int64_t>(zmax)));
        out_w[k] = w;
        sum += w;
    }
    int64_t den = sum > 4 ? sum : 4;
    for (int k = 0; k < top_k; ++k) {
        out_w[k] = static_cast<int32_t>((static_cast<int64_t>(out_w[k]) << 16) / den);
    }
}

// ---------------------------------------------------------------------------
// C-ABI Handle called from Rust `uor-r4-q40-serve --cuda`
// ---------------------------------------------------------------------------

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return -1; } } while (0)

struct Q40CudaCtx {
    int max_k;
    int max_ctx;
    int d_model;
    int hc_mult;
    int vocab_size;
    // Device buffers
    uint8_t* d_hot = nullptr;
    uint8_t* d_moe_layers[40] = {};
    int8_t* d_signs[8] = {}; // 64,128,256,512,1024,2048,4096,8192
    int16_t* d_rope_cos = nullptr;
    int16_t* d_rope_sin = nullptr;
    // State
    int32_t* d_ple_hist = nullptr;
    int32_t* d_ssm_hist[40] = {};
    int32_t* d_ssm_state[40] = {};
    int32_t* d_kv_k[40] = {};
    int32_t* d_kv_v[40] = {};
    // Scratch
    uint64_t* d_act_pos = nullptr;
    uint64_t* d_act_neg = nullptr;
    int64_t* d_act_max = nullptr;
    int32_t* d_res_hc = nullptr;
    int32_t* d_xn = nullptr;
    int32_t* d_lo = nullptr;
    int32_t* d_gate = nullptr;
    int32_t* d_cur = nullptr;
    int32_t* d_tmp1 = nullptr;
    int32_t* d_tmp2 = nullptr;
    int32_t* d_tmp3 = nullptr;
    int32_t* d_tmp4 = nullptr;
    int32_t* d_moe_out = nullptr;
    int32_t* d_eg = nullptr;
    int32_t* d_eu = nullptr;
    int32_t* d_eh = nullptr;
    int32_t* d_ed = nullptr;
    int32_t* d_rlogits = nullptr;
    int32_t* d_rids = nullptr;
    int32_t* d_rw = nullptr;
    int32_t* d_logits = nullptr;
    int* d_argmax = nullptr;
    int32_t* d_ple_emb = nullptr;
    int32_t* d_ple_kn = nullptr;
    int32_t* d_ple_qn = nullptr;
    int32_t* d_ple_g = nullptr;
    int32_t* d_ple_ng = nullptr;
};

static inline int sign_slot(int k) {
    switch (k) {
        case 64: return 0; case 128: return 1; case 256: return 2; case 512: return 3;
        case 1024: return 4; case 2048: return 5; case 4096: return 6; case 8192: return 7;
        default: return -1;
    }
}

static inline void launch_act_quant(Q40CudaCtx* ctx, const int32_t* d_x, int k) {
    int slot = sign_slot(k);
    int nt = (k >= 256) ? 256 : k;
    k_fwht_quant_bp64<<<1, nt, static_cast<size_t>(k) * sizeof(int64_t)>>>(
        d_x, ctx->d_signs[slot], k, ctx->d_act_pos, ctx->d_act_neg, ctx->d_act_max);
}

static inline void launch_i4_mv(Q40CudaCtx* ctx, const uint8_t* d_w, int k, int n_out, int32_t* d_out) {
    int warps_per_blk = 4;
    int blocks = (n_out + warps_per_blk - 1) / warps_per_blk;
    k_int4_bp_g64_matvec<<<blocks, warps_per_blk * 32>>>(
        ctx->d_act_pos, ctx->d_act_neg, ctx->d_act_max, d_w, k, n_out, d_out);
}

static inline void launch_ter_mv(Q40CudaCtx* ctx, const uint8_t* d_w, int k, int n_out, int32_t* d_out) {
    int warps_per_blk = 4;
    int blocks = (n_out + warps_per_blk - 1) / warps_per_blk;
    k_ternary_bp_g256_matvec<<<blocks, warps_per_blk * 32>>>(
        ctx->d_act_pos, ctx->d_act_neg, ctx->d_act_max, d_w, k, n_out, d_out);
}

extern "C" {

void* q40_cuda_create(
    int n_layer, int d_model, int hc_mult, int hc_lr, int vocab_size,
    int n_head, int n_head_kv, int head_dim, int rope_dim,
    int ssm_d_conv, int ssm_d_inner, int ssm_d_state, int ssm_dt_rank, int ssm_n_group,
    int n_expert, int n_ff_exp, int n_ff_shexp,
    int ple_n_heads, int ple_head_dim, int ple_conv_kern, int ple_ngram,
    int max_ctx,
    const int32_t* is_recr,
    const uint8_t* hot_bytes, uint64_t hot_len,
    const Q40CudaLuts* luts,
    const int16_t* rope_cos, const int16_t* rope_sin,
    const int8_t* const* signs8
) {
    (void)n_expert; (void)n_ff_shexp; (void)ple_n_heads; (void)ple_head_dim;
    auto* ctx = new Q40CudaCtx();
    ctx->max_k = d_model * hc_mult;
    ctx->max_ctx = max_ctx;
    ctx->d_model = d_model;
    ctx->hc_mult = hc_mult;
    ctx->vocab_size = vocab_size;

    cudaMemcpyToSymbol(c_luts, luts, sizeof(Q40CudaLuts));
    cudaFuncSetAttribute(k_fwht_quant_bp64, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaMalloc(&ctx->d_hot, hot_len);
    cudaMemcpy(ctx->d_hot, hot_bytes, hot_len, cudaMemcpyHostToDevice);

    int ks[8] = {64,128,256,512,1024,2048,4096,8192};
    for (int s = 0; s < 8; ++s) {
        cudaMalloc(&ctx->d_signs[s], ks[s]);
        cudaMemcpy(ctx->d_signs[s], signs8[s], ks[s], cudaMemcpyHostToDevice);
    }
    int rhalf = rope_dim / 2;
    cudaMalloc(&ctx->d_rope_cos, max_ctx * rhalf * 2);
    cudaMalloc(&ctx->d_rope_sin, max_ctx * rhalf * 2);
    cudaMemcpy(ctx->d_rope_cos, rope_cos, max_ctx * rhalf * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_rope_sin, rope_sin, max_ctx * rhalf * 2, cudaMemcpyHostToDevice);

    int hc_dim = d_model * hc_mult;
    int qkv_c = ssm_d_state * ssm_n_group * 2 + ssm_d_inner;
    int ple_hist = (ple_conv_kern - 1) * ple_ngram;
    cudaMalloc(&ctx->d_ple_hist, static_cast<size_t>(ple_hist) * hc_dim * 4);
    cudaMemset(ctx->d_ple_hist, 0, static_cast<size_t>(ple_hist) * hc_dim * 4);

    for (int il = 0; il < n_layer; ++il) {
        if (is_recr[il]) {
            cudaMalloc(&ctx->d_ssm_hist[il], static_cast<size_t>(ssm_d_conv - 1) * qkv_c * 4);
            cudaMalloc(&ctx->d_ssm_state[il], static_cast<size_t>(ssm_dt_rank) * ssm_d_state * ssm_d_state * 4);
            cudaMemset(ctx->d_ssm_hist[il], 0, static_cast<size_t>(ssm_d_conv - 1) * qkv_c * 4);
            cudaMemset(ctx->d_ssm_state[il], 0, static_cast<size_t>(ssm_dt_rank) * ssm_d_state * ssm_d_state * 4);
        } else {
            cudaMalloc(&ctx->d_kv_k[il], static_cast<size_t>(max_ctx) * n_head_kv * head_dim * 4);
            cudaMalloc(&ctx->d_kv_v[il], static_cast<size_t>(max_ctx) * n_head_kv * head_dim * 4);
            cudaMemset(ctx->d_kv_k[il], 0, static_cast<size_t>(max_ctx) * n_head_kv * head_dim * 4);
            cudaMemset(ctx->d_kv_v[il], 0, static_cast<size_t>(max_ctx) * n_head_kv * head_dim * 4);
        }
    }

    int max_lanes = std::max(hc_dim, std::max(qkv_c, ssm_d_inner)) / 64;
    cudaMalloc(&ctx->d_act_pos, max_lanes * 7 * 8);
    cudaMalloc(&ctx->d_act_neg, max_lanes * 7 * 8);
    cudaMalloc(&ctx->d_act_max, 8);
    cudaMalloc(&ctx->d_res_hc, hc_dim * 4);
    cudaMalloc(&ctx->d_xn, hc_dim * 4);
    cudaMalloc(&ctx->d_lo, (hc_lr + hc_mult) * 4);
    cudaMalloc(&ctx->d_gate, hc_dim * 4);
    cudaMalloc(&ctx->d_cur, d_model * 4);
    cudaMalloc(&ctx->d_tmp1, std::max(qkv_c + ssm_d_inner, n_head * head_dim * 2) * 4);
    cudaMalloc(&ctx->d_tmp2, std::max(qkv_c, n_head * head_dim) * 4);
    cudaMalloc(&ctx->d_tmp3, std::max(ssm_dt_rank * 2, n_head * head_dim) * 4);
    cudaMalloc(&ctx->d_tmp4, std::max(ssm_d_inner, n_head * head_dim) * 4);
    cudaMalloc(&ctx->d_moe_out, d_model * 4);
    cudaMalloc(&ctx->d_eg, n_ff_exp * 4);
    cudaMalloc(&ctx->d_eu, n_ff_exp * 4);
    cudaMalloc(&ctx->d_eh, n_ff_exp * 4);
    cudaMalloc(&ctx->d_ed, d_model * 4);
    cudaMalloc(&ctx->d_rlogits, 256 * 4);
    cudaMalloc(&ctx->d_rids, 16 * 4);
    cudaMalloc(&ctx->d_rw, 16 * 4);
    cudaMalloc(&ctx->d_logits, vocab_size * 4);
    cudaMalloc(&ctx->d_argmax, 4);
    cudaMalloc(&ctx->d_ple_emb, 2048 * 4);
    cudaMalloc(&ctx->d_ple_kn, hc_dim * 4);
    cudaMalloc(&ctx->d_ple_qn, hc_dim * 4);
    cudaMalloc(&ctx->d_ple_g, hc_dim * 4);
    cudaMalloc(&ctx->d_ple_ng, hc_dim * 4);

    return ctx;
}

int q40_cuda_upload_moe_layer(void* handle, int layer, const uint8_t* bytes, uint64_t len) {
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    CK(cudaMalloc(&ctx->d_moe_layers[layer], len));
    CK(cudaMemcpy(ctx->d_moe_layers[layer], bytes, len, cudaMemcpyHostToDevice));
    return 0;
}

int q40_cuda_reset_state(
    void* handle, int n_layer, int ssm_d_conv, int ssm_d_inner, int ssm_d_state,
    int ssm_dt_rank, int ssm_n_group, int ple_conv_kern, int ple_ngram, const int32_t* is_recr
) {
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    int hc_dim = ctx->d_model * ctx->hc_mult;
    int qkv_c = ssm_d_state * ssm_n_group * 2 + ssm_d_inner;
    int ple_hist = (ple_conv_kern - 1) * ple_ngram;
    CK(cudaMemset(ctx->d_ple_hist, 0, static_cast<size_t>(ple_hist) * hc_dim * 4));
    for (int il = 0; il < n_layer; ++il) {
        if (is_recr[il]) {
            CK(cudaMemset(ctx->d_ssm_hist[il], 0, static_cast<size_t>(ssm_d_conv - 1) * qkv_c * 4));
            CK(cudaMemset(ctx->d_ssm_state[il], 0, static_cast<size_t>(ssm_dt_rank) * ssm_d_state * ssm_d_state * 4));
        }
    }
    return 0;
}

// Per-layer offset table (relative to d_hot) passed by Rust for clean zero-string-lookup execution!
struct Q40LayerOff {
    int32_t is_recr;
    int32_t is_ple;
    uint64_t hc_attn_norm, hc_attn_di, hc_attn_up;
    uint64_t hc_ffn_norm, hc_ffn_di, hc_ffn_up;
    // DeltaNet
    uint64_t wqkv_z, ssm_ba, ssm_conv, ssm_a, ssm_dt, ssm_norm, ssm_out;
    // QSA
    uint64_t wq, wk, wv, wqn, wkn, wo;
    // MoE (in-memory offsets inside d_hot if moe_in_hot != 0, else relative to d_moe_layers[il])
    uint64_t ffn_gate_inp, ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    uint64_t moe_gate_off, moe_up_off, moe_down_off;
    uint64_t moe_exp_stride, moe_gate_exp_stride, moe_down_exp_stride;
    // PLE
    uint64_t ple_key, ple_val, ple_nkey, ple_nq, ple_nconv, ple_conv;
};

int q40_cuda_forward_token(
    void* handle,
    int tok,
    int pos,
    int n_layer,
    int d_model, int hc_mult, int hc_lr, int vocab_size,
    int n_head, int n_head_kv, int head_dim, int rope_dim,
    int ssm_d_conv, int ssm_d_inner, int ssm_d_state, int ssm_dt_rank, int ssm_n_group,
    int n_expert, int n_expert_used, int n_ff_exp, int n_ff_shexp,
    int ple_emb_len, int ple_conv_kern, int ple_ngram,
    uint64_t eps_q32,
    int cubic_mode, int32_t bias_q16,
    int moe_in_hot,
    int need_logits,
    const uint64_t* global_offs, // [tok_emb, out_w, out_hc_norm, out_hc_down, out_hc_up]
    const Q40LayerOff* layers,
    const int32_t* ple_emb_q16_host, // [ple_emb_len] or nullptr
    int32_t* out_logits_host,        // [vocab_size] or nullptr
    int32_t* out_top1_host           // [1] or nullptr
) {
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    const int hc_dim = d_model * hc_mult;
    const int qkv_c = ssm_d_state * ssm_n_group * 2 + ssm_d_inner;
    const size_t emb_row_bytes = static_cast<size_t>(d_model / 64) * 36ULL;

    // 1. Embedding lookup -> res_hc
    k_decode_int4_emb_row<<<(d_model + 255) / 256, 256>>>(
        ctx->d_hot + global_offs[0] + static_cast<size_t>(tok) * emb_row_bytes,
        d_model, hc_mult, ctx->d_res_hc);

    int32_t h_rids[16];
    int32_t h_rw[16];

    for (int il = 0; il < n_layer; ++il) {
        const auto& L = layers[il];
        // PLE on blk.1
        if (L.is_ple && ple_emb_q16_host != nullptr) {
            cudaMemcpy(ctx->d_ple_emb, ple_emb_q16_host, ple_emb_len * 4, cudaMemcpyHostToDevice);
            launch_act_quant(ctx, ctx->d_ple_emb, ple_emb_len);
            launch_i4_mv(ctx, ctx->d_hot + L.ple_key, ple_emb_len, hc_dim, ctx->d_ple_kn);
            launch_i4_mv(ctx, ctx->d_hot + L.ple_val, ple_emb_len, d_model, ctx->d_ple_g);
            k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_ple_kn, (const int32_t*)(ctx->d_hot + L.ple_nkey), hc_mult, d_model, eps_q32, ctx->d_xn);
            k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_res_hc, (const int32_t*)(ctx->d_hot + L.ple_nq), hc_mult, d_model, eps_q32, ctx->d_ple_qn);
            k_ple_gate_apply<<<hc_mult, 256>>>(ctx->d_xn, ctx->d_ple_qn, ctx->d_ple_g, d_model, ctx->d_ple_ng);
            k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_ple_ng, (const int32_t*)(ctx->d_hot + L.ple_nconv), hc_mult, d_model, eps_q32, ctx->d_ple_g);
            k_ple_conv_update_add<<<(hc_dim + 255) / 256, 256>>>(
                ctx->d_ple_g, ctx->d_ple_ng, (const int32_t*)(ctx->d_hot + L.ple_conv),
                ctx->d_ple_hist, ctx->d_res_hc, hc_dim, ple_conv_kern, ple_ngram);
        }

        // Attention HC mix
        k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_res_hc, (const int32_t*)(ctx->d_hot + L.hc_attn_norm), hc_mult, d_model, eps_q32, ctx->d_xn);
        launch_act_quant(ctx, ctx->d_xn, hc_dim);
        launch_i4_mv(ctx, ctx->d_hot + L.hc_attn_di, hc_dim, hc_lr + hc_mult, ctx->d_lo);
        k_silu_div_hc<<<(hc_lr + 255) / 256, 256>>>(ctx->d_lo, hc_lr, hc_mult);
        launch_act_quant(ctx, ctx->d_lo, hc_lr);
        launch_i4_mv(ctx, ctx->d_hot + L.hc_attn_up, hc_lr, hc_dim, ctx->d_gate);
        k_hc_gate_mean<<<(d_model + 255) / 256, 256>>>(ctx->d_xn, ctx->d_gate, d_model, hc_mult, ctx->d_cur);

        if (L.is_recr) {
            launch_act_quant(ctx, ctx->d_cur, d_model);
            launch_i4_mv(ctx, ctx->d_hot + L.wqkv_z, d_model, qkv_c + ssm_d_inner, ctx->d_tmp1);
            launch_i4_mv(ctx, ctx->d_hot + L.ssm_ba, d_model, ssm_dt_rank * 2, ctx->d_tmp3);
            k_ssm_conv_silu<<<(qkv_c + 255) / 256, 256>>>(
                ctx->d_tmp1, (const int32_t*)(ctx->d_hot + L.ssm_conv),
                ctx->d_ssm_hist[il], ctx->d_tmp2, qkv_c, ssm_d_conv);
            int qk_dim = ssm_n_group * ssm_d_state;
            int nt_l2 = (ssm_d_state <= 128) ? ssm_d_state : 128;
            // Put Qn in d_xn[0..qk_dim], Kn in d_xn[qk_dim..2*qk_dim] (safe: hc_dim=8192 >= 2*qk_dim=4096!)
            k_l2_norm_heads<<<ssm_n_group, nt_l2>>>(ctx->d_tmp2, ssm_n_group, ssm_d_state, eps_q32, ctx->d_xn);
            k_l2_norm_heads<<<ssm_n_group, nt_l2>>>(ctx->d_tmp2 + qk_dim, ssm_n_group, ssm_d_state, eps_q32, ctx->d_xn + qk_dim);
            k_deltanet_q18_step<<<ssm_dt_rank, ssm_d_state>>>(
                ctx->d_xn, ctx->d_xn + qk_dim, ctx->d_tmp2 + 2 * qk_dim,
                ctx->d_tmp3, ctx->d_tmp1 + qkv_c,
                (const int32_t*)(ctx->d_hot + L.ssm_a),
                (const int32_t*)(ctx->d_hot + L.ssm_dt),
                (const int32_t*)(ctx->d_hot + L.ssm_norm),
                ctx->d_ssm_state[il], ctx->d_tmp4,
                ssm_n_group, ssm_dt_rank, ssm_d_state, eps_q32);
            launch_act_quant(ctx, ctx->d_tmp4, ssm_d_inner);
            launch_i4_mv(ctx, ctx->d_hot + L.ssm_out, ssm_d_inner, d_model, ctx->d_ed);
        } else {
            launch_act_quant(ctx, ctx->d_cur, d_model);
            launch_i4_mv(ctx, ctx->d_hot + L.wq, d_model, n_head * head_dim * 2, ctx->d_tmp1);
            launch_i4_mv(ctx, ctx->d_hot + L.wk, d_model, n_head_kv * head_dim, ctx->d_tmp2);
            launch_i4_mv(ctx, ctx->d_hot + L.wv, d_model, n_head_kv * head_dim,
                         ctx->d_kv_v[il] + static_cast<size_t>(pos) * n_head_kv * head_dim);
            k_qsa_norm_rope<<<n_head + n_head_kv, 256>>>(
                ctx->d_tmp1, ctx->d_tmp2,
                (const int32_t*)(ctx->d_hot + L.wqn),
                (const int32_t*)(ctx->d_hot + L.wkn),
                ctx->d_rope_cos, ctx->d_rope_sin,
                n_head, n_head_kv, head_dim, rope_dim, pos, eps_q32,
                ctx->d_tmp3, ctx->d_gate,
                ctx->d_kv_k[il] + static_cast<size_t>(pos) * n_head_kv * head_dim);
            int seq_len = pos + 1;
            k_qsa_attend<<<n_head, 256, static_cast<size_t>(seq_len) * 4>>>(
                ctx->d_tmp3, ctx->d_gate, ctx->d_kv_k[il], ctx->d_kv_v[il],
                n_head, n_head_kv, head_dim, seq_len, cubic_mode, bias_q16, ctx->d_tmp4);
            launch_act_quant(ctx, ctx->d_tmp4, n_head * head_dim);
            launch_i4_mv(ctx, ctx->d_hot + L.wo, n_head * head_dim, d_model, ctx->d_ed);
        }
        k_hc_combine<<<(hc_dim + 255) / 256, 256>>>(ctx->d_res_hc, ctx->d_ed, ctx->d_lo + hc_lr, d_model, hc_mult);

        // FFN HC mix
        k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_res_hc, (const int32_t*)(ctx->d_hot + L.hc_ffn_norm), hc_mult, d_model, eps_q32, ctx->d_xn);
        launch_act_quant(ctx, ctx->d_xn, hc_dim);
        launch_i4_mv(ctx, ctx->d_hot + L.hc_ffn_di, hc_dim, hc_lr + hc_mult, ctx->d_lo);
        k_silu_div_hc<<<(hc_lr + 255) / 256, 256>>>(ctx->d_lo, hc_lr, hc_mult);
        launch_act_quant(ctx, ctx->d_lo, hc_lr);
        launch_i4_mv(ctx, ctx->d_hot + L.hc_ffn_up, hc_lr, hc_dim, ctx->d_gate);
        k_hc_gate_mean<<<(d_model + 255) / 256, 256>>>(ctx->d_xn, ctx->d_gate, d_model, hc_mult, ctx->d_cur);

        // Router (d_cur bit-planes stay valid if we only quantize d_cur once per expert? d_eh overwrites d_act, so hoist d_cur quant only for expert 0)
        launch_act_quant(ctx, ctx->d_cur, d_model);
        launch_i4_mv(ctx, ctx->d_hot + L.ffn_gate_inp, d_model, n_expert, ctx->d_rlogits);
        k_router_topk<<<1, 1>>>(ctx->d_rlogits, n_expert, n_expert_used, ctx->d_rids, ctx->d_rw);
        cudaMemcpy(h_rids, ctx->d_rids, n_expert_used * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rw, ctx->d_rw, n_expert_used * 4, cudaMemcpyDeviceToHost);

        cudaMemset(ctx->d_moe_out, 0, d_model * 4);
        const uint8_t* moe_base = moe_in_hot ? ctx->d_hot : ctx->d_moe_layers[il];
        for (int k = 0; k < n_expert_used; ++k) {
            int eid = h_rids[k];
            const uint8_t* gp = moe_in_hot ? (moe_base + L.moe_gate_off + static_cast<size_t>(eid) * L.moe_gate_exp_stride)
                                           : (moe_base + 64 + static_cast<size_t>(eid) * L.moe_exp_stride);
            const uint8_t* up = moe_in_hot ? (moe_base + L.moe_up_off + static_cast<size_t>(eid) * L.moe_gate_exp_stride)
                                           : (gp + L.moe_gate_exp_stride);
            const uint8_t* dp = moe_in_hot ? (moe_base + L.moe_down_off + static_cast<size_t>(eid) * L.moe_down_exp_stride)
                                           : (up + L.moe_gate_exp_stride);
            if (k > 0) launch_act_quant(ctx, ctx->d_cur, d_model);
            launch_ter_mv(ctx, gp, d_model, n_ff_exp, ctx->d_eg);
            launch_ter_mv(ctx, up, d_model, n_ff_exp, ctx->d_eu);
            k_swiglu_q16<<<(n_ff_exp + 255) / 256, 256>>>(ctx->d_eg, ctx->d_eu, n_ff_exp, ctx->d_eh);
            launch_act_quant(ctx, ctx->d_eh, n_ff_exp);
            launch_ter_mv(ctx, dp, n_ff_exp, d_model, ctx->d_ed);
            k_weighted_accum_q16<<<(d_model + 255) / 256, 256>>>(ctx->d_moe_out, ctx->d_ed, d_model, h_rw[k]);
        }

        // Shared expert
        launch_act_quant(ctx, ctx->d_cur, d_model);
        launch_i4_mv(ctx, ctx->d_hot + L.ffn_gate_shexp, d_model, n_ff_shexp, ctx->d_eg);
        launch_i4_mv(ctx, ctx->d_hot + L.ffn_up_shexp, d_model, n_ff_shexp, ctx->d_eu);
        k_swiglu_q16<<<(n_ff_shexp + 255) / 256, 256>>>(ctx->d_eg, ctx->d_eu, n_ff_shexp, ctx->d_eh);
        launch_act_quant(ctx, ctx->d_eh, n_ff_shexp);
        launch_i4_mv(ctx, ctx->d_hot + L.ffn_down_shexp, n_ff_shexp, d_model, ctx->d_ed);
        k_shared_gate_accum<<<1, 256>>>(ctx->d_moe_out, ctx->d_ed, (const int32_t*)(ctx->d_hot + L.ffn_gate_inp_shexp), ctx->d_cur, d_model);

        k_hc_combine<<<(hc_dim + 255) / 256, 256>>>(ctx->d_res_hc, ctx->d_moe_out, ctx->d_lo + hc_lr, d_model, hc_mult);
    }

    if (need_logits) {
        k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_res_hc, (const int32_t*)(ctx->d_hot + global_offs[2]), hc_mult, d_model, eps_q32, ctx->d_xn);
        launch_act_quant(ctx, ctx->d_xn, hc_dim);
        launch_i4_mv(ctx, ctx->d_hot + global_offs[3], hc_dim, hc_lr, ctx->d_lo);
        k_silu_div_hc<<<(hc_lr + 255) / 256, 256>>>(ctx->d_lo, hc_lr, hc_mult);
        launch_act_quant(ctx, ctx->d_lo, hc_lr);
        launch_i4_mv(ctx, ctx->d_hot + global_offs[4], hc_lr, hc_dim, ctx->d_gate);
        k_hc_gate_mean<<<(d_model + 255) / 256, 256>>>(ctx->d_xn, ctx->d_gate, d_model, hc_mult, ctx->d_cur);
        launch_act_quant(ctx, ctx->d_cur, d_model);
        launch_i4_mv(ctx, ctx->d_hot + global_offs[1], d_model, vocab_size, ctx->d_logits);
        if (out_top1_host != nullptr) {
            k_argmax_i32<<<1, 256>>>(ctx->d_logits, vocab_size, ctx->d_argmax);
            cudaMemcpy(out_top1_host, ctx->d_argmax, 4, cudaMemcpyDeviceToHost);
        }
        if (out_logits_host != nullptr) {
            cudaMemcpy(out_logits_host, ctx->d_logits, static_cast<size_t>(vocab_size) * 4, cudaMemcpyDeviceToHost);
        }
    }
    CK(cudaGetLastError());
    return 0;
}

void q40_cuda_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    cudaFree(ctx->d_hot);
    for (int i = 0; i < 40; ++i) {
        if (ctx->d_moe_layers[i]) cudaFree(ctx->d_moe_layers[i]);
        if (ctx->d_ssm_hist[i]) cudaFree(ctx->d_ssm_hist[i]);
        if (ctx->d_ssm_state[i]) cudaFree(ctx->d_ssm_state[i]);
        if (ctx->d_kv_k[i]) cudaFree(ctx->d_kv_k[i]);
        if (ctx->d_kv_v[i]) cudaFree(ctx->d_kv_v[i]);
    }
    for (int s = 0; s < 8; ++s) cudaFree(ctx->d_signs[s]);
    cudaFree(ctx->d_rope_cos); cudaFree(ctx->d_rope_sin);
    cudaFree(ctx->d_ple_hist);
    cudaFree(ctx->d_act_pos); cudaFree(ctx->d_act_neg); cudaFree(ctx->d_act_max);
    cudaFree(ctx->d_res_hc); cudaFree(ctx->d_xn); cudaFree(ctx->d_lo);
    cudaFree(ctx->d_gate); cudaFree(ctx->d_cur);
    cudaFree(ctx->d_tmp1); cudaFree(ctx->d_tmp2); cudaFree(ctx->d_tmp3); cudaFree(ctx->d_tmp4);
    cudaFree(ctx->d_moe_out); cudaFree(ctx->d_eg); cudaFree(ctx->d_eu); cudaFree(ctx->d_eh); cudaFree(ctx->d_ed);
    cudaFree(ctx->d_rlogits); cudaFree(ctx->d_rids); cudaFree(ctx->d_rw);
    cudaFree(ctx->d_logits); cudaFree(ctx->d_argmax);
    cudaFree(ctx->d_ple_emb); cudaFree(ctx->d_ple_kn); cudaFree(ctx->d_ple_qn);
    cudaFree(ctx->d_ple_g); cudaFree(ctx->d_ple_ng);
    delete ctx;
}

} // extern "C"
