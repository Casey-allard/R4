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
static constexpr uint32_t KIND_INT4_BP_G64 = 2;
static constexpr uint32_t KIND_TERNARY_BP_G256 = 4;
static constexpr uint32_t KIND_INT4_BP_G256 = 6;
static constexpr uint32_t KIND_INT3_BP_G256 = 7;
static constexpr uint32_t KIND_E8_240_G256 = 8;
static constexpr uint32_t KIND_UOR_ADDR_16D_K64_SYM16 = 9;
static constexpr uint32_t KIND_E8_240_G256_RAW = 12;
static constexpr uint32_t KIND_BW16_4096_G512 = 13;
static constexpr uint32_t KIND_HYBRID_INT4_E8_RAW = 14;
static constexpr uint32_t KIND_HYBRID_INT4_E8 = 15;
static constexpr uint32_t KIND_E8_240_G512 = 17;

struct Q40CudaLuts {
    int32_t sigmoid[257];
    int32_t softplus[257];
    int32_t decay_exp[257];
};

__constant__ Q40CudaLuts c_luts;
__constant__ int8_t c_e8_tab[256][8];
__constant__ int32_t c_e8_tab_i32[256][2];
__constant__ uint8_t c_rm8_pos[30][8];
__constant__ int8_t c_bw16_t1[256][4];
// Pillar 3: Exact 2I / S^3 9-class character filter tables (15.6 KB L1/const cache, uploaded from uor-r4-core)
__constant__ int8_t c_2i_zphi_a[120][4];
__constant__ int8_t c_2i_zphi_b[120][4];
__constant__ uint8_t c_2i_coset[30][4];
__constant__ uint8_t c_2i_rel_class[120][120];
__constant__ uint8_t c_2i_null_perm[120];
static constexpr int64_t PHI_Q30_HALF = 1737350783LL >> 1;

__device__ __forceinline__ void decode_f16_to_mant_shift_dev(uint16_t bits, uint16_t* mant_out, int32_t* shift_out) {
    int32_t exp = (bits >> 10) & 0x1F;
    uint16_t mant = bits & 0x03FF;
    if (exp == 0 && mant == 0) { *mant_out = 0; *shift_out = 0; }
    else if (exp == 0) { *mant_out = mant; *shift_out = -24; }
    else if (exp == 31) { *mant_out = 2047; *shift_out = 5; }
    else { *mant_out = static_cast<uint16_t>(1024 + mant); *shift_out = exp - 25; }
}

__device__ __forceinline__ int32_t scale_i64_f16_to_q16_dev(int64_t val, uint16_t bits) {
    uint16_t mant; int32_t shift;
    decode_f16_to_mant_shift_dev(bits, &mant, &shift);
    if (mant == 0) return 0;
    i128 prod = static_cast<i128>(val) * static_cast<i128>(mant);
    int sh = shift + 16;
    i128 q16 = (sh >= 0) ? (prod << (sh > 60 ? 60 : sh)) : (prod >> ((-sh) > 120 ? 120 : (-sh)));
    if (q16 > 2147483647) return 2147483647;
    if (q16 < -2147483648LL) return -2147483648;
    return static_cast<int32_t>(q16);
}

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

__device__ __forceinline__ uint64_t udiv127_u128_lo(u128 a, u128* q_out) {
    // Exact shift-add geometric series for a / 127 (zero __udivti3, <= 18 iters for all u128).
    u128 q = 0;
    while (a >= 127u) {
        u128 t = a >> 7;
        if (t == 0) t = 1;
        q += t;
        a -= (t << 7) - t;
    }
    if (q_out) *q_out = q;
    return static_cast<uint64_t>(a);
}

__device__ __forceinline__ i128 sdiv127_i128_dev(i128 x) {
    bool neg = (x < 0);
    u128 a = neg ? static_cast<u128>(-x) : static_cast<u128>(x);
    u128 q = 0;
    udiv127_u128_lo(a, &q);
    return neg ? -static_cast<i128>(q) : static_cast<i128>(q);
}

__device__ __forceinline__ u128 udiv_u128_u128_dev(u128 num, u128 den) {
    if (den == 0 || num < den) return 0;
    if (den == num) return 1;
    // Fast-path when both fit in uint64_t (no __udivti3)
    if ((num >> 64) == 0 && (den >> 64) == 0) {
        uint64_t n64 = static_cast<uint64_t>(num);
        uint64_t d64 = static_cast<uint64_t>(den);
        int lead_n = __clzll(n64);
        int lead_d = __clzll(d64);
        int shift = lead_d - lead_n;
        uint64_t q = 0;
        uint64_t sd = d64 << shift;
        for (int i = shift; i >= 0; --i) {
            if (n64 >= sd) {
                n64 -= sd;
                q |= (1ULL << i);
            }
            sd >>= 1;
        }
        return static_cast<u128>(q);
    }
    uint64_t hi_n = static_cast<uint64_t>(num >> 64);
    uint64_t hi_d = static_cast<uint64_t>(den >> 64);
    int lead_n = (hi_n != 0) ? __clzll(hi_n) : (64 + __clzll(static_cast<uint64_t>(num)));
    int lead_d = (hi_d != 0) ? __clzll(hi_d) : (64 + __clzll(static_cast<uint64_t>(den)));
    int shift = lead_d - lead_n;
    u128 q = 0;
    u128 sd = den << shift;
    for (int i = shift; i >= 0; --i) {
        if (num >= sd) {
            num -= sd;
            q |= (u128(1) << i);
        }
        sd >>= 1;
    }
    return q;
}

__device__ __forceinline__ i128 sdiv_i128_u64_dev(i128 num, uint64_t den) {
    bool neg = (num < 0);
    u128 a = neg ? static_cast<u128>(-num) : static_cast<u128>(num);
    u128 q = udiv_u128_u128_dev(a, static_cast<u128>(den));
    return neg ? -static_cast<i128>(q) : static_cast<i128>(q);
}

__device__ __forceinline__ uint64_t isqrt_u128_dev(u128 n) {
    // Exact binary digit-by-digit isqrt (zero division, zero float, bit-exact to Rust isqrt_u128).
    u128 res = 0;
    u128 bit = u128(1) << 126;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return static_cast<uint64_t>(res);
}

__device__ __forceinline__ u128 udiv_pow2_dev(u128 n, int len) {
    // Exact right-shift when len is a power of 2 (all Qwen4/micro dims are powers of 2).
    if ((len & (len - 1)) == 0) return n >> (__ffs(len) - 1);
    return udiv_u128_u128_dev(n, static_cast<u128>(len));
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

__device__ __forceinline__ i128 warp_sum_i128_sub(i128 v, int width) {
    unsigned mask = 0xffffffffu;
    for (int offset = width >> 1; offset > 0; offset >>= 1) {
        uint64_t lo = static_cast<uint64_t>(v);
        uint64_t hi = static_cast<uint64_t>(static_cast<u128>(v) >> 64);
        uint64_t olo = __shfl_down_sync(mask, lo, offset);
        uint64_t ohi = __shfl_down_sync(mask, hi, offset);
        i128 ov = static_cast<i128>((static_cast<u128>(ohi) << 64) | static_cast<u128>(olo));
        v += ov;
    }
    return v;
}

__device__ __forceinline__ i128 warp_sum_i128(i128 v) {
    return warp_sum_i128_sub(v, 32);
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

__device__ __forceinline__ uint32_t fast_quant127(int64_t v, uint64_t max_abs, uint64_t recip, bool use_recip) {
    uint64_t av = static_cast<uint64_t>(v < 0 ? -v : v);
    if (use_recip) {
        // Exact integer rounding q = floor((av*127 + max_abs/2) / max_abs), zero float/div.
        uint64_t num = av * 127ULL + (max_abs >> 1);
        uint64_t q = __umul64hi(num, recip);
        while (q < 127ULL && (q + 1ULL) * max_abs <= num) ++q;
        while (q * max_abs > num) --q;
        return q > 127ULL ? 127u : static_cast<uint32_t>(q);
    }
    u128 q128 = udiv_u128_u128_dev(static_cast<u128>(av) * 127u + static_cast<u128>(max_abs >> 1), static_cast<u128>(max_abs));
    return q128 > 127 ? 127u : static_cast<uint32_t>(q128);
}

__device__ __forceinline__ void fwht_quant_bp64_body(
    const int32_t* __restrict__ x_q16,
    const int8_t* __restrict__ signs,
    int k,
    uint64_t* __restrict__ act_pos,
    uint64_t* __restrict__ act_neg,
    int8_t* __restrict__ act_i8,
    int64_t* __restrict__ act_max_abs,
    int64_t* sh
) {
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
        const int half = k >> 1;
        // Stages 0..4 (len=1,2,4,8,16) stay entirely inside each warp via __shfl_xor_sync (zero CTA barriers!)
        if (k >= 64 && (nt & 31) == 0) {
            const int lane = tid & 31;
            const int warp_id = tid >> 5;
            const int n_warps = nt >> 5;
            for (int base = warp_id * 32; base < k; base += n_warps * 32) {
                int64_t val = sh[base + lane];
                #pragma unroll
                for (int st = 0; st < 5; ++st) {
                    int len = 1 << st;
                    int64_t other = __shfl_xor_sync(0xffffffffu, val, len);
                    val = (lane & len) ? (other - val) : (val + other);
                    if ((st & 1) == 1) val >>= 1;
                }
                sh[base + lane] = val;
            }
            __syncthreads();
            stage = 5;
        }
        for (int len = 1 << stage; len < k; len <<= 1, ++stage) {
            const int mask = len - 1;
            for (int p = tid; p < half; p += nt) {
                int blk = p >> stage;
                int j = p & mask;
                int idx = (blk << (stage + 1)) + j;
                int64_t a = sh[idx];
                int64_t b = sh[idx + len];
                sh[idx] = a + b;
                sh[idx + len] = a - b;
            }
            __syncthreads();
            if ((stage & 1) == 1) {
                for (int i = tid; i < k; i += nt) sh[i] >>= 1;
                __syncthreads();
            }
        }
        if ((stage & 1) == 1) {
            for (int i = tid; i < k; i += nt) sh[i] = (sh[i] * 23170LL) >> 15;
            __syncthreads();
        }
    }

    __shared__ int64_t smax[512];
    __shared__ uint64_t s_recip;
    __shared__ int s_use_recip;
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
    if (tid == 0) {
        *act_max_abs = max_abs;
        const uint64_t lim = (0xffffffffffffffffULL / 128ULL);
        if (max_abs > 0 && static_cast<uint64_t>(max_abs) <= lim) {
            u128 r = udiv_u128_u128_dev(u128(1) << 64, static_cast<u128>(max_abs));
            s_recip = (r >> 64) ? 0xffffffffffffffffULL : static_cast<uint64_t>(r);
            s_use_recip = (r >> 64) ? 0 : 1;
        } else {
            s_recip = 0;
            s_use_recip = 0;
        }
    }
    __syncthreads();
    const uint64_t recip = s_recip;
    const bool use_recip = (s_use_recip != 0);
    const uint64_t umax = static_cast<uint64_t>(max_abs);

    const int n_lanes = k / 64;
    const int n_half = n_lanes * 2; // 32 elements per half-lane (1 warp each!)
    const int lane32 = tid & 31;
    const int warp_id = tid >> 5;
    const int n_warps = nt >> 5;
    if (n_warps > 0 && (nt & 31) == 0) {
        for (int hl = warp_id; hl < n_half; hl += n_warps) {
            int64_t v = (max_abs > 0) ? sh[hl * 32 + lane32] : 0;
            uint32_t q = (max_abs > 0) ? fast_quant127(v, umax, recip, use_recip) : 0u;
            bool pos = (v >= 0);
            if (act_i8 != nullptr) {
                act_i8[hl * 32 + lane32] = pos ? static_cast<int8_t>(q) : -static_cast<int8_t>(q);
            }
            int lane64 = hl >> 1;
            int half_hi = hl & 1;
            #pragma unroll
            for (int b = 0; b < 7; ++b) {
                uint32_t bp = __ballot_sync(0xffffffffu, pos && ((q & (1u << b)) != 0));
                uint32_t bn = __ballot_sync(0xffffffffu, (!pos) && ((q & (1u << b)) != 0));
                if (lane32 == 0) {
                    reinterpret_cast<uint32_t*>(act_pos)[(lane64 * 7 + b) * 2 + half_hi] = bp;
                    reinterpret_cast<uint32_t*>(act_neg)[(lane64 * 7 + b) * 2 + half_hi] = bn;
                }
            }
        }
    } else {
        for (int lane = tid; lane < n_lanes; lane += nt) {
            uint64_t lp[7] = {0,0,0,0,0,0,0};
            uint64_t ln[7] = {0,0,0,0,0,0,0};
            const int base = lane * 64;
            if (max_abs > 0) {
                for (int bi = 0; bi < 64; ++bi) {
                    int64_t v = sh[base + bi];
                    uint32_t q = fast_quant127(v, umax, recip, use_recip);
                    if (act_i8 != nullptr) {
                        act_i8[base + bi] = (v >= 0) ? static_cast<int8_t>(q) : -static_cast<int8_t>(q);
                    }
                    uint64_t mask = 1ULL << bi;
                    if (v >= 0) {
                        for (int b = 0; b < 7; ++b) if (q & (1u << b)) lp[b] |= mask;
                    } else {
                        for (int b = 0; b < 7; ++b) if (q & (1u << b)) ln[b] |= mask;
                    }
                }
            } else if (act_i8 != nullptr) {
                for (int bi = 0; bi < 64; ++bi) act_i8[base + bi] = 0;
            }
            for (int b = 0; b < 7; ++b) {
                act_pos[lane * 7 + b] = lp[b];
                act_neg[lane * 7 + b] = ln[b];
            }
        }
    }
}

__global__ void k_fwht_quant_bp64(
    const int32_t* __restrict__ x_q16,
    const int8_t* __restrict__ signs, // nullptr for raw (no FWHT)
    int k,
    uint64_t* __restrict__ act_pos,   // [k/64 * 7]
    uint64_t* __restrict__ act_neg,   // [k/64 * 7]
    int8_t* __restrict__ act_i8,      // [k] or nullptr
    int64_t* __restrict__ act_max_abs // [1]
) {
    extern __shared__ int64_t sh[];
    fwht_quant_bp64_body(x_q16, signs, k, act_pos, act_neg, act_i8, act_max_abs, sh);
}

__global__ void k_fwht_quant_bp64_batch8(
    const int32_t* __restrict__ x_q16_batch, // [n_exp * k]
    const int8_t* __restrict__ signs,
    int k,
    uint64_t* __restrict__ act_pos_batch,    // [n_exp * (k/64 * 7)]
    uint64_t* __restrict__ act_neg_batch,
    int8_t* __restrict__ act_i8_batch,       // [n_exp * k] or nullptr
    int64_t* __restrict__ act_max_batch      // [n_exp]
) {
    extern __shared__ int64_t sh[];
    const int slot = blockIdx.x;
    const int act_words = (k / 64) * 7;
    fwht_quant_bp64_body(
        x_q16_batch + static_cast<size_t>(slot) * k,
        signs,
        k,
        act_pos_batch + static_cast<size_t>(slot) * act_words,
        act_neg_batch + static_cast<size_t>(slot) * act_words,
        act_i8_batch ? (act_i8_batch + static_cast<size_t>(slot) * k) : nullptr,
        act_max_batch + slot,
        sh);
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
    const int n_groups = k / 64;
    const int act_words = n_groups * 7;
    extern __shared__ uint64_t s_act[];
    uint64_t* s_pos = s_act;
    uint64_t* s_neg = s_act + act_words;
    for (int i = threadIdx.x; i < act_words; i += blockDim.x) {
        s_pos[i] = act_pos[i];
        s_neg[i] = act_neg[i];
    }
    __syncthreads();

    const int ng_active = (n_groups < 32) ? n_groups : 32;
    const int rows_per_warp = 32 / ng_active;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / ng_active;
    const int g_lane = lane & (ng_active - 1);
    const int row_idx = global_warp * rows_per_warp + sub_row;
    if (row_idx >= n_out) return;

    const int64_t max_abs = *act_max_abs;
    if (max_abs == 0) {
        if (g_lane == 0) out_q16[row_idx] = 0;
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_groups) * 36ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(row_idx) * row_bytes;

    i128 acc_q28 = 0;
    for (int g = g_lane; g < n_groups; g += ng_active) {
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
        const uint64_t* xp = s_pos + g * 7;
        const uint64_t* xn = s_neg + g * 7;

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
    acc_q28 = warp_sum_i128_sub(acc_q28, ng_active);
    if (g_lane == 0) {
        i128 num = acc_q28 * static_cast<i128>(max_abs);
        i128 q28 = sdiv127_i128_dev(num);
        out_q16[row_idx] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_ternary_bp_g256_matvec_batch(
    const uint64_t* __restrict__ act_pos_base, // shared if act_batched==0, else [slot * act_words]
    const uint64_t* __restrict__ act_neg_base,
    const int64_t* __restrict__ act_max_base,  // shared if act_batched==0, else [slot]
    int act_batched,
    const uint8_t* __restrict__ moe_base,
    const int32_t* __restrict__ rids,
    int is_down,
    int moe_in_hot,
    uint64_t field_off,
    uint64_t exp_stride,
    uint64_t gate_exp_stride,
    int k,
    int n_out,
    int32_t* __restrict__ out_q16_batch        // [n_exp * n_out]
) {
    const int slot = blockIdx.z;
    const int n_lanes = k / 64;
    const int act_words = n_lanes * 7;
    const uint64_t* act_pos = act_batched ? (act_pos_base + static_cast<size_t>(slot) * act_words) : act_pos_base;
    const uint64_t* act_neg = act_batched ? (act_neg_base + static_cast<size_t>(slot) * act_words) : act_neg_base;
    const int64_t max_abs = act_batched ? act_max_base[slot] : act_max_base[0];
    int32_t* out_q16 = out_q16_batch + static_cast<size_t>(slot) * n_out;

    extern __shared__ uint64_t s_act[];
    uint64_t* s_pos = s_act;
    uint64_t* s_neg = s_act + act_words;
    for (int i = threadIdx.x; i < act_words; i += blockDim.x) {
        s_pos[i] = act_pos[i];
        s_neg[i] = act_neg[i];
    }
    __syncthreads();

    const int n_groups = k / 256;
    const int ng_active = (n_groups < 32) ? n_groups : 32;
    const int rows_per_warp = 32 / ng_active;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / ng_active;
    const int g_lane = lane & (ng_active - 1);
    const int row_idx = global_warp * rows_per_warp + sub_row;
    if (row_idx >= n_out) return;

    if (max_abs == 0) {
        if (g_lane == 0) out_q16[row_idx] = 0;
        return;
    }

    const int eid = rids[slot];
    const uint8_t* w_bytes = moe_in_hot
        ? (moe_base + field_off + static_cast<size_t>(eid) * (is_down ? exp_stride : gate_exp_stride))
        : (moe_base + 64 + static_cast<size_t>(eid) * exp_stride + field_off);

    const size_t row_bytes = static_cast<size_t>(n_groups) * 68ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(row_idx) * row_bytes;

    i128 acc_q28 = 0;
    for (int g = g_lane; g < n_groups; g += ng_active) {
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
            const uint64_t* xp = s_pos + act_lane * 7;
            const uint64_t* xn = s_neg + act_lane * 7;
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
    acc_q28 = warp_sum_i128_sub(acc_q28, ng_active);
    if (g_lane == 0) {
        i128 q28 = sdiv127_i128_dev(acc_q28 * static_cast<i128>(max_abs));
        out_q16[row_idx] = clamp_i32(q28 >> 28);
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

__global__ void k_decode_e8_emb_row(
    const uint8_t* __restrict__ row_bytes,
    int d,
    int hc,
    int32_t* __restrict__ res_hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    int g = i >> 8;
    int bi = i & 255;
    int b = bi >> 3;
    int j = bi & 7;
    const uint8_t* gp = row_bytes + g * 34;
    uint16_t f16_bits;
    memcpy(&f16_bits, gp + 32, 2);
    int8_t cv = c_e8_tab[gp[b]][j];
    int32_t q16 = scale_i64_f16_to_q16_dev(static_cast<int64_t>(cv), f16_bits);
    for (int c = 0; c < hc; ++c) res_hc[c * d + i] = q16;
}

__global__ void k_decode_int4_g256_emb_row(
    const uint8_t* __restrict__ row_bytes,
    int d, int hc, int32_t* __restrict__ res_hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    int g = i >> 8;
    int bi_all = i & 255;
    int c4 = bi_all >> 6;
    int bi = bi_all & 63;
    const uint8_t* gp = row_bytes + g * 132;
    uint64_t w_sign = ld_u64_unaligned(gp + c4 * 8);
    uint64_t w_b0   = ld_u64_unaligned(gp + 32 + c4 * 8);
    uint64_t w_b1   = ld_u64_unaligned(gp + 64 + c4 * 8);
    uint64_t w_b2   = ld_u64_unaligned(gp + 96 + c4 * 8);
    uint16_t mant; int8_t shift;
    memcpy(&mant, gp + 128, 2);
    memcpy(&shift, gp + 130, 1);
    int64_t mag = ((w_b0 >> bi) & 1ULL) | (((w_b1 >> bi) & 1ULL) << 1) | (((w_b2 >> bi) & 1ULL) << 2);
    int64_t q = ((w_sign >> bi) & 1ULL) ? -mag : mag;
    int64_t prod = q * static_cast<int64_t>(mant);
    int sh = static_cast<int>(shift) + 16;
    int64_t val = (sh >= 0) ? (prod << (sh > 62 ? 62 : sh)) : (prod >> ((-sh) > 63 ? 63 : (-sh)));
    int32_t q16 = clamp_i32_64(val);
    for (int c = 0; c < hc; ++c) res_hc[c * d + i] = q16;
}

__global__ void k_bw16_4096_g512_matvec_batch(
    const int8_t* __restrict__ act_i8_base,
    const int64_t* __restrict__ act_max_base,
    int act_batched,
    const uint8_t* __restrict__ moe_base, // header(64) + expert data (0B codebook!)
    const int32_t* __restrict__ rids,
    uint64_t field_off,
    uint64_t exp_stride,
    int k, int n_out,
    int32_t* __restrict__ out_q16_batch
) {
    const int slot = blockIdx.z;
    const int8_t* act_i8 = act_batched ? (act_i8_base + static_cast<size_t>(slot) * k) : act_i8_base;
    extern __shared__ int8_t s_xi8[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) s_xi8[i] = act_i8[i];
    __syncthreads();

    const int n_groups = k / 512;
    const int threads_per_row = (n_groups * 8 < 32) ? (n_groups * 8) : 32;
    const int rows_per_warp = 32 / threads_per_row;
    const int g_per_warp = threads_per_row >> 3; // 1..4 groups active in parallel per row
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / threads_per_row;
    const int t_in_row = lane & (threads_per_row - 1);
    const int p_lane = lane & 7;
    const int g_lane = t_in_row >> 3;
    const int row_idx = global_warp * rows_per_warp + sub_row;
    const bool valid_row = (row_idx < n_out);

    const int64_t max_abs = act_batched ? act_max_base[slot] : act_max_base[0];
    int32_t* out_q16 = out_q16_batch + static_cast<size_t>(slot) * n_out;
    if (max_abs == 0) {
        if (valid_row && t_in_row == 0) out_q16[row_idx] = 0;
        return;
    }

    const int eid = rids[slot];
    const uint8_t* w_bytes = moe_base + 64 + static_cast<size_t>(eid) * exp_stride + field_off;
    const size_t row_bytes = static_cast<size_t>(n_groups) * 50ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(valid_row ? row_idx : 0) * row_bytes;

    i128 acc_q28 = 0;
    for (int g_base = 0; g_base < n_groups; g_base += g_per_warp) {
        int g = g_base + g_lane;
        int32_t g_dot = 0;
        uint16_t mant = 0;
        int32_t shift = 0;
        if (valid_row && g < n_groups) {
            const uint8_t* gp = row + g * 50;
            uint16_t f16_bits; memcpy(&f16_bits, gp + 48, 2);
            decode_f16_to_mant_shift_dev(f16_bits, &mant, &shift);
            if (mant != 0) {
                const int8_t* xg = s_xi8 + g * 512;
                #pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    int p = p_lane + pp * 8;
                    const uint8_t* bp = gp + p * 3;
                    int c0 = bp[0] | ((bp[1] & 0x0F) << 8);
                    int c1 = ((bp[1] >> 4) & 0x0F) | (bp[2] << 4);
                    int codes[2] = {c0, c1};
                    #pragma unroll
                    for (int ti = 0; ti < 2; ++ti) {
                        int code = codes[ti];
                        const int8_t* xb = xg + (p * 2 + ti) * 16;
                        if (code < 3840) {
                            int r = code >> 7;
                            uint32_t m7 = static_cast<uint32_t>(code & 127);
                            uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                            const uint8_t* pos = c_rm8_pos[r];
                            #pragma unroll
                            for (int t = 0; t < 8; ++t) {
                                int32_t xv = static_cast<int32_t>(xb[pos[t]]);
                                g_dot += ((m8 >> t) & 1u) ? -xv : xv;
                            }
                        } else {
                            const int8_t* q = c_bw16_t1[code - 3840];
                            g_dot += static_cast<int32_t>(q[2]) * static_cast<int32_t>(xb[q[0]])
                                   + static_cast<int32_t>(q[3]) * static_cast<int32_t>(xb[q[1]]);
                        }
                    }
                }
            }
        }
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 4);
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 2);
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 1);
        if (valid_row && g < n_groups && p_lane == 0 && mant != 0) {
            i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
            int sh = shift + 28;
            acc_q28 += (sh >= 0) ? (prod << (sh > 60 ? 60 : sh)) : (prod >> ((-sh) > 120 ? 120 : (-sh)));
        }
    }
    acc_q28 = warp_sum_i128_sub(acc_q28, threads_per_row);
    if (valid_row && t_in_row == 0) {
        i128 q28 = sdiv127_i128_dev(acc_q28 * static_cast<i128>(max_abs));
        out_q16[row_idx] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_e8_240_g512_matvec_batch(
    const int8_t* __restrict__ act_i8_base,
    const int64_t* __restrict__ act_max_base,
    int act_batched,
    const uint8_t* __restrict__ moe_base, // header(64) + expert data (0B codebook!)
    const int32_t* __restrict__ rids,
    uint64_t field_off,
    uint64_t exp_stride,
    int k, int n_out,
    int32_t* __restrict__ out_q16_batch
) {
    const int slot = blockIdx.z;
    const int8_t* act_i8 = act_batched ? (act_i8_base + static_cast<size_t>(slot) * k) : act_i8_base;
    extern __shared__ int8_t s_xi8[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) s_xi8[i] = act_i8[i];
    __syncthreads();

    const int n_groups = k / 512;
    const int threads_per_row = (n_groups * 8 < 32) ? (n_groups * 8) : 32;
    const int rows_per_warp = 32 / threads_per_row;
    const int g_per_warp = threads_per_row >> 3;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / threads_per_row;
    const int t_in_row = lane & (threads_per_row - 1);
    const int b_lane = lane & 7;
    const int g_lane = t_in_row >> 3;
    const int row_idx = global_warp * rows_per_warp + sub_row;
    const bool valid_row = (row_idx < n_out);

    const int64_t max_abs = act_batched ? act_max_base[slot] : act_max_base[0];
    int32_t* out_q16 = out_q16_batch + static_cast<size_t>(slot) * n_out;
    if (max_abs == 0) {
        if (valid_row && t_in_row == 0) out_q16[row_idx] = 0;
        return;
    }

    const int eid = rids[slot];
    const uint8_t* w_bytes = moe_base + 64 + static_cast<size_t>(eid) * exp_stride + field_off;
    const size_t row_bytes = static_cast<size_t>(n_groups) * 66ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(valid_row ? row_idx : 0) * row_bytes;

    i128 acc_q28 = 0;
    for (int g_base = 0; g_base < n_groups; g_base += g_per_warp) {
        int g = g_base + g_lane;
        int32_t g_dot = 0;
        uint16_t mant = 0;
        int32_t shift = 0;
        if (valid_row && g < n_groups) {
            const uint8_t* gp = row + g * 66;
            uint16_t f16_bits; memcpy(&f16_bits, gp + 64, 2);
            decode_f16_to_mant_shift_dev(f16_bits, &mant, &shift);
            if (mant != 0) {
                const int32_t* xg32 = reinterpret_cast<const int32_t*>(s_xi8 + g * 512);
                uint32_t c_lo, c_hi;
                memcpy(&c_lo, gp + b_lane * 8, 4);
                memcpy(&c_hi, gp + b_lane * 8 + 4, 4);
                uint32_t words[2] = {c_lo, c_hi};
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t cw = words[wi];
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        uint8_t code = static_cast<uint8_t>((cw >> (bi * 8)) & 0xFFu);
                        int b = b_lane * 8 + wi * 4 + bi;
                        const int32_t* cv32 = c_e8_tab_i32[code];
                        const int32_t* xb32 = xg32 + b * 2;
                        g_dot = __dp4a(xb32[0], cv32[0], g_dot);
                        g_dot = __dp4a(xb32[1], cv32[1], g_dot);
                    }
                }
            }
        }
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 4);
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 2);
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 1);
        if (valid_row && g < n_groups && b_lane == 0 && mant != 0) {
            i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
            int sh = shift + 28;
            acc_q28 += (sh >= 0) ? (prod << (sh > 60 ? 60 : sh)) : (prod >> ((-sh) > 120 ? 120 : (-sh)));
        }
    }
    acc_q28 = warp_sum_i128_sub(acc_q28, threads_per_row);
    if (valid_row && t_in_row == 0) {
        i128 q28 = sdiv127_i128_dev(acc_q28 * static_cast<i128>(max_abs));
        out_q16[row_idx] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_int4_bp_g256_matvec(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const int64_t* __restrict__ act_max_abs,
    const uint8_t* __restrict__ w_bytes,
    int k, int n_out,
    int32_t* __restrict__ out_q16
) {
    const int n_lanes = k / 64;
    const int act_words = n_lanes * 7;
    extern __shared__ uint64_t s_act[];
    uint64_t* s_pos = s_act;
    uint64_t* s_neg = s_act + act_words;
    for (int i = threadIdx.x; i < act_words; i += blockDim.x) {
        s_pos[i] = act_pos[i];
        s_neg[i] = act_neg[i];
    }
    __syncthreads();

    const int n_groups = k / 256;
    const int threads_per_row = (n_groups * 4 < 32) ? (n_groups * 4) : 32;
    const int rows_per_warp = 32 / threads_per_row;
    const int g_per_warp = threads_per_row >> 2;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / threads_per_row;
    const int t_in_row = lane & (threads_per_row - 1);
    const int c4 = lane & 3;
    const int g_lane = t_in_row >> 2;
    const int row_idx = global_warp * rows_per_warp + sub_row;
    const bool valid_row = (row_idx < n_out);

    const int64_t max_abs = *act_max_abs;
    if (max_abs == 0) {
        if (valid_row && t_in_row == 0) out_q16[row_idx] = 0;
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_groups) * 132ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(valid_row ? row_idx : 0) * row_bytes;
    i128 acc_q28 = 0;
    for (int g_base = 0; g_base < n_groups; g_base += g_per_warp) {
        int g = g_base + g_lane;
        int32_t g_dot = 0;
        uint16_t mant = 0;
        int8_t shift = 0;
        if (valid_row && g < n_groups) {
            const uint8_t* gp = row + g * 132;
            memcpy(&mant, gp + 128, 2);
            memcpy(&shift, gp + 130, 1);
            if (mant != 0) {
                int al = g * 4 + c4;
                uint64_t ws = ld_u64_unaligned(gp + c4 * 8);
                uint64_t wb[3] = {
                    ld_u64_unaligned(gp + 32 + c4 * 8),
                    ld_u64_unaligned(gp + 64 + c4 * 8),
                    ld_u64_unaligned(gp + 96 + c4 * 8)
                };
                const uint64_t* xp = s_pos + al * 7;
                const uint64_t* xn = s_neg + al * 7;
                #pragma unroll
                for (int m = 0; m < 3; ++m) {
                    uint64_t wp = (~ws) & wb[m];
                    uint64_t wn = ws & wb[m];
                    int32_t md = 0;
                    #pragma unroll
                    for (int b = 0; b < 7; ++b) {
                        int32_t c = __popcll(xp[b] & wp) - __popcll(xp[b] & wn)
                                  - __popcll(xn[b] & wp) + __popcll(xn[b] & wn);
                        md += c << b;
                    }
                    g_dot += md << m;
                }
            }
        }
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 2);
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 1);
        if (valid_row && g < n_groups && c4 == 0 && mant != 0) {
            i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
            int sh = static_cast<int>(shift) + 28;
            acc_q28 += (sh >= 0) ? (prod << (sh > 60 ? 60 : sh)) : (prod >> ((-sh) > 120 ? 120 : (-sh)));
        }
    }
    acc_q28 = warp_sum_i128_sub(acc_q28, threads_per_row);
    if (valid_row && t_in_row == 0) {
        i128 q28 = sdiv127_i128_dev(acc_q28 * static_cast<i128>(max_abs));
        out_q16[row_idx] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_int3_bp_g256_matvec(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const int64_t* __restrict__ act_max_abs,
    const uint8_t* __restrict__ w_bytes,
    int k, int n_out,
    int32_t* __restrict__ out_q16
) {
    const int n_lanes = k / 64;
    const int act_words = n_lanes * 7;
    extern __shared__ uint64_t s_act[];
    uint64_t* s_pos = s_act;
    uint64_t* s_neg = s_act + act_words;
    for (int i = threadIdx.x; i < act_words; i += blockDim.x) {
        s_pos[i] = act_pos[i];
        s_neg[i] = act_neg[i];
    }
    __syncthreads();

    const int n_groups = k / 256;
    const int ng_active = (n_groups < 32) ? n_groups : 32;
    const int rows_per_warp = 32 / ng_active;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / ng_active;
    const int g_lane = lane & (ng_active - 1);
    const int row_idx = global_warp * rows_per_warp + sub_row;
    if (row_idx >= n_out) return;

    const int64_t max_abs = *act_max_abs;
    if (max_abs == 0) { if (g_lane == 0) out_q16[row_idx] = 0; return; }

    const size_t row_bytes = static_cast<size_t>(n_groups) * 100ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(row_idx) * row_bytes;
    i128 acc_q28 = 0;
    for (int g = g_lane; g < n_groups; g += ng_active) {
        const uint8_t* gp = row + g * 100;
        uint16_t mant; int8_t shift;
        memcpy(&mant, gp + 96, 2);
        memcpy(&shift, gp + 98, 1);
        if (mant == 0) continue;
        int64_t g_dot = 0;
        #pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            int al = g * 4 + c4;
            uint64_t ws = ld_u64_unaligned(gp + c4 * 8);
            uint64_t wb[2] = {
                ld_u64_unaligned(gp + 32 + c4 * 8),
                ld_u64_unaligned(gp + 64 + c4 * 8)
            };
            const uint64_t* xp = s_pos + al * 7;
            const uint64_t* xn = s_neg + al * 7;
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                uint64_t wp = (~ws) & wb[m];
                uint64_t wn = ws & wb[m];
                int64_t md = 0;
                #pragma unroll
                for (int b = 0; b < 7; ++b) {
                    int64_t c = __popcll(xp[b] & wp) - __popcll(xp[b] & wn)
                              - __popcll(xn[b] & wp) + __popcll(xn[b] & wn);
                    md += c << b;
                }
                g_dot += md << m;
            }
        }
        i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
        int sh = static_cast<int>(shift) + 28;
        acc_q28 += (sh >= 0) ? (prod << (sh > 60 ? 60 : sh)) : (prod >> ((-sh) > 120 ? 120 : (-sh)));
    }
    acc_q28 = warp_sum_i128_sub(acc_q28, ng_active);
    if (g_lane == 0) {
        i128 q28 = sdiv127_i128_dev(acc_q28 * static_cast<i128>(max_abs));
        out_q16[row_idx] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_ternary_bp_g256_matvec_dense(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const int64_t* __restrict__ act_max_abs,
    const uint8_t* __restrict__ w_bytes,
    int k, int n_out,
    int32_t* __restrict__ out_q16
) {
    const int n_lanes = k / 64;
    const int act_words = n_lanes * 7;
    extern __shared__ uint64_t s_act[];
    uint64_t* s_pos = s_act;
    uint64_t* s_neg = s_act + act_words;
    for (int i = threadIdx.x; i < act_words; i += blockDim.x) {
        s_pos[i] = act_pos[i];
        s_neg[i] = act_neg[i];
    }
    __syncthreads();
    const int n_groups = k / 256;
    const int ng_active = (n_groups < 32) ? n_groups : 32;
    const int rows_per_warp = 32 / ng_active;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / ng_active;
    const int g_lane = lane & (ng_active - 1);
    const int row_idx = global_warp * rows_per_warp + sub_row;
    if (row_idx >= n_out) return;
    const int64_t max_abs = *act_max_abs;
    if (max_abs == 0) { if (g_lane == 0) out_q16[row_idx] = 0; return; }
    const size_t row_bytes = static_cast<size_t>(n_groups) * 68ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(row_idx) * row_bytes;
    i128 acc_q28 = 0;
    for (int g = g_lane; g < n_groups; g += ng_active) {
        const uint8_t* gp = row + g * 68;
        uint16_t mant; int8_t shift;
        memcpy(&mant, gp + 64, 2);
        memcpy(&shift, gp + 66, 1);
        if (mant == 0) continue;
        int64_t g_dot = 0;
        #pragma unroll
        for (int c4 = 0; c4 < 4; ++c4) {
            int al = g * 4 + c4;
            uint64_t wp = ld_u64_unaligned(gp + c4 * 8);
            uint64_t wn = ld_u64_unaligned(gp + 32 + c4 * 8);
            const uint64_t* xp = s_pos + al * 7;
            const uint64_t* xn = s_neg + al * 7;
            #pragma unroll
            for (int b = 0; b < 7; ++b) {
                int64_t c = __popcll(xp[b] & wp) - __popcll(xp[b] & wn)
                          - __popcll(xn[b] & wp) + __popcll(xn[b] & wn);
                g_dot += c << b;
            }
        }
        i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
        int sh = static_cast<int>(shift) + 28;
        acc_q28 += (sh >= 0) ? (prod << (sh > 60 ? 60 : sh)) : (prod >> ((-sh) > 120 ? 120 : (-sh)));
    }
    acc_q28 = warp_sum_i128_sub(acc_q28, ng_active);
    if (g_lane == 0) {
        i128 q28 = sdiv127_i128_dev(acc_q28 * static_cast<i128>(max_abs));
        out_q16[row_idx] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_e8_240_g256_matvec(
    const int8_t* __restrict__ act_i8,
    const int64_t* __restrict__ act_max_abs,
    const uint8_t* __restrict__ w_bytes,
    int k, int n_out,
    int32_t* __restrict__ out_q16
) {
    extern __shared__ int8_t s_xi8[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) s_xi8[i] = act_i8[i];
    __syncthreads();
    const int n_groups = k / 256;
    const int threads_per_row = (n_groups * 4 < 32) ? (n_groups * 4) : 32;
    const int rows_per_warp = 32 / threads_per_row;
    const int g_per_warp = threads_per_row >> 2;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / threads_per_row;
    const int t_in_row = lane & (threads_per_row - 1);
    const int b_lane = lane & 3;
    const int g_lane = t_in_row >> 2;
    const int row_idx = global_warp * rows_per_warp + sub_row;
    const bool valid_row = (row_idx < n_out);

    const int64_t max_abs = *act_max_abs;
    if (max_abs == 0) {
        if (valid_row && t_in_row == 0) out_q16[row_idx] = 0;
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_groups) * 34ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(valid_row ? row_idx : 0) * row_bytes;
    i128 acc_q28 = 0;
    for (int g_base = 0; g_base < n_groups; g_base += g_per_warp) {
        int g = g_base + g_lane;
        int32_t g_dot = 0;
        uint16_t mant = 0;
        int32_t shift = 0;
        if (valid_row && g < n_groups) {
            const uint8_t* gp = row + g * 34;
            uint16_t f16_bits; memcpy(&f16_bits, gp + 32, 2);
            decode_f16_to_mant_shift_dev(f16_bits, &mant, &shift);
            if (mant != 0) {
                const int32_t* xg32 = reinterpret_cast<const int32_t*>(s_xi8 + g * 256);
                uint32_t c_lo, c_hi;
                memcpy(&c_lo, gp + b_lane * 8, 4);
                memcpy(&c_hi, gp + b_lane * 8 + 4, 4);
                uint32_t words[2] = {c_lo, c_hi};
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    uint32_t cw = words[wi];
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        uint8_t code = static_cast<uint8_t>((cw >> (bi * 8)) & 0xFFu);
                        int b = b_lane * 8 + wi * 4 + bi;
                        const int32_t* cv32 = c_e8_tab_i32[code];
                        const int32_t* xb32 = xg32 + b * 2;
                        g_dot = __dp4a(xb32[0], cv32[0], g_dot);
                        g_dot = __dp4a(xb32[1], cv32[1], g_dot);
                    }
                }
            }
        }
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 2);
        g_dot += __shfl_down_sync(0xffffffffu, g_dot, 1);
        if (valid_row && g < n_groups && b_lane == 0 && mant != 0) {
            i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
            int sh = shift + 28;
            acc_q28 += (sh >= 0) ? (prod << (sh > 60 ? 60 : sh)) : (prod >> ((-sh) > 120 ? 120 : (-sh)));
        }
    }
    acc_q28 = warp_sum_i128_sub(acc_q28, threads_per_row);
    if (valid_row && t_in_row == 0) {
        i128 q28 = sdiv127_i128_dev(acc_q28 * static_cast<i128>(max_abs));
        out_q16[row_idx] = clamp_i32(q28 >> 28);
    }
}

__global__ void k_uor_addr_16d_k64_sym16_matvec_batch(
    const int8_t* __restrict__ act_i8_base,
    const int64_t* __restrict__ act_max_base,
    int act_batched,
    const uint8_t* __restrict__ moe_base, // header(64) + 3x1024 cb + expert data
    const int32_t* __restrict__ rids,
    int mat_slot, // 0=gate, 1=up, 2=down
    uint64_t field_off,
    uint64_t exp_stride,
    int k, int n_out,
    int32_t* __restrict__ out_q16_batch
) {
    // Expand 64 x 16-dim canonical codebook into 16 KB shared memory via sym16!
    __shared__ int8_t s_cb[1024 * 16];
    const int8_t* cb_raw = reinterpret_cast<const int8_t*>(moe_base + 64 + mat_slot * 1024);
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        int kc = idx >> 4;
        int s = idx & 15;
        int8_t sg = (s & 1) ? -1 : 1;
        bool rev = (s & 2) != 0;
        int rot = (s >> 2) & 3;
        int8_t* dst = s_cb + idx * 16;
        const int8_t* src = cb_raw + kc * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int si = rev ? (15 - j) : j;
            si = (si + rot * 4) & 15;
            dst[j] = static_cast<int8_t>(sg * static_cast<int>(src[si]));
        }
    }
    const int slot = blockIdx.z;
    const int8_t* act_i8 = act_batched ? (act_i8_base + static_cast<size_t>(slot) * k) : act_i8_base;
    extern __shared__ int8_t s_xi8[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) s_xi8[i] = act_i8[i];
    __syncthreads();

    const int n_groups = k / 256;
    const int ng_active = (n_groups < 32) ? n_groups : 32;
    const int rows_per_warp = 32 / ng_active;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / ng_active;
    const int g_lane = lane & (ng_active - 1);
    const int row_idx = global_warp * rows_per_warp + sub_row;
    if (row_idx >= n_out) return;

    const int64_t max_abs = act_batched ? act_max_base[slot] : act_max_base[0];
    int32_t* out_q16 = out_q16_batch + static_cast<size_t>(slot) * n_out;
    if (max_abs == 0) { if (g_lane == 0) out_q16[row_idx] = 0; return; }

    const int eid = rids[slot];
    const uint8_t* w_bytes = moe_base + 64 + 3072 + static_cast<size_t>(eid) * exp_stride + field_off;
    const size_t row_bytes = static_cast<size_t>(n_groups) * 22ULL;
    const uint8_t* row = w_bytes + static_cast<size_t>(row_idx) * row_bytes;

    i128 acc_q28 = 0;
    for (int g = g_lane; g < n_groups; g += ng_active) {
        const uint8_t* gp = row + g * 22;
        uint16_t f16_bits; memcpy(&f16_bits, gp + 20, 2);
        uint16_t mant; int32_t shift;
        decode_f16_to_mant_shift_dev(f16_bits, &mant, &shift);
        if (mant == 0) continue;
        int32_t g_dot = 0;
        const int8_t* xg = s_xi8 + g * 256;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint8_t* p = gp + q * 5;
            int codes[4] = {
                p[0] | ((p[1] & 0x03) << 8),
                ((p[1] >> 2) & 0x3F) | ((p[2] & 0x0F) << 6),
                ((p[2] >> 4) & 0x0F) | ((p[3] & 0x3F) << 4),
                ((p[3] >> 6) & 0x03) | (p[4] << 2)
            };
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int8_t* cv = s_cb + codes[t] * 16;
                const int8_t* xb = xg + (q * 4 + t) * 16;
                int x4[4], c4[4];
                memcpy(x4, xb, 16);
                memcpy(c4, cv, 16);
                g_dot = __dp4a(x4[0], c4[0], g_dot);
                g_dot = __dp4a(x4[1], c4[1], g_dot);
                g_dot = __dp4a(x4[2], c4[2], g_dot);
                g_dot = __dp4a(x4[3], c4[3], g_dot);
            }
        }
        i128 prod = static_cast<i128>(g_dot) * static_cast<i128>(mant);
        int sh = shift + 28;
        acc_q28 += (sh >= 0) ? (prod << (sh > 60 ? 60 : sh)) : (prod >> ((-sh) > 120 ? 120 : (-sh)));
    }
    acc_q28 = warp_sum_i128_sub(acc_q28, ng_active);
    if (g_lane == 0) {
        i128 q28 = sdiv127_i128_dev(acc_q28 * static_cast<i128>(max_abs));
        out_q16[row_idx] = clamp_i32(q28 >> 28);
    }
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
    u128 mean_q32 = udiv_pow2_dev(ssum[0], group_len) + static_cast<u128>(eps_q32);
    uint64_t rms_q16 = isqrt_u128_dev(mean_q32);
    if (rms_q16 == 0) rms_q16 = 1;
    for (int i = tid; i < group_len; i += nt) {
        i128 xn = sdiv_i128_u64_dev(static_cast<i128>(xg[i]) << 16, rms_q16);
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
    uint64_t inv_sqrt_d = isqrt_u128_dev(udiv_pow2_dev(u128(1) << 64, d));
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
        y[i] = clamp_i32(sdiv_i128_u64_dev(static_cast<i128>(x[i]) << 16, nrm));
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
    uint64_t inv_sqrt_s = isqrt_u128_dev(udiv_pow2_dev(u128(1) << 64, s_dim));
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
    uint64_t rms = isqrt_u128_dev(udiv_pow2_dev(ssq[0], s_dim) + static_cast<u128>(eps_q32));
    if (rms == 0) rms = 1;
    i128 xn = sdiv_i128_u64_dev(static_cast<i128>(sraw[j]) << 16, rms);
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
    uint64_t rms = isqrt_u128_dev(udiv_pow2_dev(ssum[0], hd) + static_cast<u128>(eps_q32));
    if (rms == 0) rms = 1;
    for (int i = tid; i < hd; i += nt) {
        i128 xn = sdiv_i128_u64_dev(static_cast<i128>(src[i]) << 16, rms);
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

__device__ __forceinline__ void quantize_nearest_2i_q16_dev(
    const int32_t* x, uint8_t* out_idx, uint32_t* out_gain
) {
    u128 norm_sq = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t v = x[k];
        uint64_t av = static_cast<uint64_t>(v < 0 ? -v : v);
        norm_sq += static_cast<u128>(av) * static_cast<u128>(av);
    }
    if (norm_sq == 0) { *out_idx = 0; *out_gain = 0; return; }
    uint64_t g64 = isqrt_u128_dev(norm_sq);
    *out_gain = static_cast<uint32_t>(g64 > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : g64);
    uint8_t best_idx = 0;
    i128 best_dot = -1;
    for (int b = 0; b < 30; ++b) {
        #pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            uint8_t id = c_2i_coset[b][ph];
            int64_t a2 = 0, b2 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int64_t xv = x[k];
                int8_t ca = c_2i_zphi_a[id][k];
                int8_t cb = c_2i_zphi_b[id][k];
                if (ca == 1) a2 += xv;
                else if (ca == -1) a2 -= xv;
                else if (ca == 2) a2 += (xv << 1);
                else if (ca == -2) a2 -= (xv << 1);
                if (cb == 1) b2 += xv;
                else if (cb == -1) b2 -= xv;
                else if (cb == 2) b2 += (xv << 1);
                else if (cb == -2) b2 -= (xv << 1);
            }
            i128 dot_q30 = (static_cast<i128>(a2) << 29) + static_cast<i128>(b2) * static_cast<i128>(PHI_Q30_HALF);
            i128 abs_dot = (dot_q30 < 0) ? -dot_q30 : dot_q30;
            if (abs_dot > best_dot) {
                best_dot = abs_dot;
                best_idx = (dot_q30 >= 0) ? id : c_2i_coset[b][ph + 2];
            }
        }
    }
    *out_idx = best_idx;
}

__global__ void k_qsa_quant_2i(
    const int32_t* __restrict__ qn,
    const int32_t* __restrict__ kn_cur,
    int n_q_blk,
    int n_k_blk,
    uint8_t* __restrict__ q_idx,
    uint32_t* __restrict__ q_gain,
    uint8_t* __restrict__ k_idx_dst,
    uint32_t* __restrict__ k_gain_dst
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_q_blk) {
        quantize_nearest_2i_q16_dev(qn + i * 4, &q_idx[i], &q_gain[i]);
    } else if (i < n_q_blk + n_k_blk) {
        int ki = i - n_q_blk;
        quantize_nearest_2i_q16_dev(kn_cur + ki * 4, &k_idx_dst[ki], &k_gain_dst[ki]);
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
    int cubic_mode,                       // 1=cubic, 2=ratpoly8, 3=ratpoly16, 0=diag softmax
    int32_t bias_q16,
    int32_t* __restrict__ attn_gated,     // [nh * hd]
    const uint8_t* __restrict__ q_idx,    // [nh * hd/4] or nullptr
    const uint32_t* __restrict__ q_gain,  // [nh * hd/4] or nullptr
    const uint8_t* __restrict__ kv_k_idx, // [max_ctx * nhkv * hd/4] or nullptr
    const uint32_t* __restrict__ kv_k_gain,
    const int32_t* __restrict__ s3_class, // [nh * 9] Q16 or nullptr
    int s3_null_ctrl
) {
    const int h = blockIdx.x;
    if (h >= nh) return;
    const int tid = threadIdx.x;
    const int kvh = h / (nh / nhkv);
    const int32_t* qh = qn + h * hd;
    const size_t kv_stride = static_cast<size_t>(nhkv * hd);
    const int n_blk = hd >> 2;
    const size_t k_blk_stride = static_cast<size_t>(nhkv * n_blk);
    const int32_t* c_h = s3_class ? (s3_class + h * 9) : nullptr;

    extern __shared__ int32_t s_mem[];
    int32_t* weights = s_mem; // [seq_len]
    // Simple exact score compute: 1 thread/token for weights
    uint64_t inv_sqrt_hd = isqrt_u128_dev(udiv_pow2_dev(u128(1) << 64, hd));
    for (int t = tid; t < seq_len; t += blockDim.x) {
        const int32_t* kt = kv_k + static_cast<size_t>(t) * kv_stride + kvh * hd;
        i128 dot = 0;
        for (int i = 0; i < hd; ++i) dot += static_cast<i128>(qh[i]) * static_cast<i128>(kt[i]);
        int32_t s_val = clamp_i32(((dot >> 16) * static_cast<i128>(inv_sqrt_hd)) >> 32);
        if (c_h != nullptr) {
            const uint8_t* qi_h = q_idx + h * n_blk;
            const uint32_t* qg_h = q_gain + h * n_blk;
            const uint8_t* ki_t = kv_k_idx + static_cast<size_t>(t) * k_blk_stride + kvh * n_blk;
            const uint32_t* kg_t = kv_k_gain + static_cast<size_t>(t) * k_blk_stride + kvh * n_blk;
            i128 s3_q32 = 0;
            for (int b = 0; b < n_blk; ++b) {
                uint8_t qi = qi_h[b];
                uint8_t ki = ki_t[b];
                if (s3_null_ctrl) { qi = c_2i_null_perm[qi]; ki = c_2i_null_perm[ki]; }
                uint8_t cls = c_2i_rel_class[qi][ki];
                u128 gp_q16 = (static_cast<u128>(qg_h[b]) * static_cast<u128>(kg_t[b])) >> 16;
                s3_q32 += static_cast<i128>(gp_q16) * static_cast<i128>(c_h[cls]);
            }
            int32_t s3_q16 = clamp_i32(((s3_q32 >> 16) * static_cast<i128>(inv_sqrt_hd)) >> 32);
            s_val = sat_add_i32(s_val, s3_q16);
        }
        weights[t] = s_val;
    }
    __syncthreads();

    if (tid == 0) {
        if (cubic_mode == 1) {
            u128 sum_u3 = 0;
            for (int t = 0; t < seq_len; ++t) {
                int64_t s = static_cast<int64_t>(weights[t]) + static_cast<int64_t>(bias_q16);
                u128 u = (s > 0) ? static_cast<u128>(s) : 0;
                u128 cap = static_cast<u128>(16) * static_cast<u128>(Q16_ONE);
                if (u > cap) u = cap;
                u128 u2 = (u * u) >> 16;
                u128 u3 = (u2 * u) >> 16;
                weights[t] = static_cast<int32_t>(u3 > 0x7fffffffULL ? 0x7fffffffULL : u3);
                sum_u3 += u3;
            }
            u128 den = sum_u3 + 7u;
            for (int t = 0; t < seq_len; ++t) {
                u128 w = udiv_u128_u128_dev(static_cast<u128>(static_cast<uint32_t>(weights[t])) << 16, den);
                weights[t] = static_cast<int32_t>(w > static_cast<u128>(Q16_ONE) ? Q16_ONE : w);
            }
        } else if (cubic_mode == 2) {
            // ratpoly8: max-centered (1 + (s-m)/8)^8 in Q16 (3 squarings, ZERO exp/LUT)
            int32_t mx = weights[0];
            for (int t = 1; t < seq_len; ++t) if (weights[t] > mx) mx = weights[t];
            u128 sum = 0;
            for (int t = 0; t < seq_len; ++t) {
                int64_t d = static_cast<int64_t>(weights[t]) - static_cast<int64_t>(mx);
                int64_t ur = static_cast<int64_t>(Q16_ONE) + (d >> 3);
                if (ur < 0) ur = 0;
                if (ur > Q16_ONE) ur = Q16_ONE;
                u128 u = static_cast<u128>(ur);
                u128 u2 = (u * u) >> 16;
                u128 u4 = (u2 * u2) >> 16;
                u128 u8 = (u4 * u4) >> 16;
                weights[t] = static_cast<int32_t>(u8);
                sum += u8;
            }
            u128 den = sum + 1u;
            for (int t = 0; t < seq_len; ++t) {
                u128 w = udiv_u128_u128_dev(static_cast<u128>(static_cast<uint32_t>(weights[t])) << 16, den);
                weights[t] = static_cast<int32_t>(w > static_cast<u128>(Q16_ONE) ? Q16_ONE : w);
            }
        } else if (cubic_mode == 3) {
            // ratpoly16: max-centered (1 + (s-m)/16)^16 in Q20 (4 squarings, ZERO exp/LUT)
            int32_t mx = weights[0];
            for (int t = 1; t < seq_len; ++t) if (weights[t] > mx) mx = weights[t];
            const int64_t Q20_ONE = 1LL << 20;
            u128 sum = 0;
            for (int t = 0; t < seq_len; ++t) {
                int64_t d = static_cast<int64_t>(weights[t]) - static_cast<int64_t>(mx);
                int64_t ur = Q20_ONE + d;
                if (ur < 0) ur = 0;
                if (ur > Q20_ONE) ur = Q20_ONE;
                u128 u = static_cast<u128>(ur);
                u128 u2 = (u * u) >> 20;
                u128 u4 = (u2 * u2) >> 20;
                u128 u8 = (u4 * u4) >> 20;
                u128 u16 = (u8 * u8) >> 20;
                weights[t] = static_cast<int32_t>(u16);
                sum += u16;
            }
            u128 den = sum + 1u;
            for (int t = 0; t < seq_len; ++t) {
                u128 w = udiv_u128_u128_dev(static_cast<u128>(static_cast<uint32_t>(weights[t])) << 16, den);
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

__global__ void k_weighted_accum_q16_batch(
    int32_t* __restrict__ dst,
    const int32_t* __restrict__ src_batch, // [n_used * n]
    int n,
    const int32_t* __restrict__ rw,
    int n_used,
    int32_t alpha_q16
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t acc = 0;
    for (int k = 0; k < n_used; ++k) {
        int64_t wk = (alpha_q16 == 65536)
            ? static_cast<int64_t>(rw[k])
            : ((static_cast<int64_t>(rw[k]) * static_cast<int64_t>(alpha_q16)) >> 16);
        int32_t add = static_cast<int32_t>((static_cast<int64_t>(src_batch[static_cast<size_t>(k) * n + i]) * wk) >> 16);
        acc = sat_add_i32(acc, add);
    }
    dst[i] = acc;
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
    // Parallel CTA reduction: 256 threads (140x faster than <<<1,1>>>!).
    // Exact tie-break: strictly higher logit wins, equal logit -> smaller index wins.
    __shared__ int32_t s_log[256];
    __shared__ uint8_t s_used[256];
    __shared__ int32_t s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t zvals[16];
    const int tid = threadIdx.x;
    for (int i = tid; i < n_exp; i += blockDim.x) {
        s_log[i] = logits[i];
        s_used[i] = 0;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        int32_t bv = -2147483648;
        int32_t bi = 0x7fffffff;
        for (int i = tid; i < n_exp; i += blockDim.x) {
            if (s_used[i]) continue;
            int32_t v = s_log[i];
            if (bi == 0x7fffffff || v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        s_val[tid] = bv;
        s_idx[tid] = bi;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                int32_t ov = s_val[tid + s];
                int32_t oi = s_idx[tid + s];
                if (oi != 0x7fffffff && (s_idx[tid] == 0x7fffffff || ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid]))) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        int best_i = s_idx[0];
        if (tid == 0) {
            zvals[k] = s_val[0];
            out_ids[k] = best_i;
            s_used[best_i] = 1;
        }
        __syncthreads();
    }
    if (tid == 0) {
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
}

// ---------------------------------------------------------------------------
// C-ABI Handle called from Rust `uor-r4-q40-serve --cuda`
// ---------------------------------------------------------------------------

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return -1; } } while (0)

typedef void (*Q40TapCb)(int il, int kind, const int32_t* d_ptr, int n, void* user);

struct Q40CudaCtx {
    int max_k;
    int max_ctx;
    int d_model;
    int hc_mult;
    int vocab_size;
    // Device buffers
    uint8_t* d_hot = nullptr;
    uint8_t* d_output = nullptr;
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
    uint8_t* d_kv_k_idx[40] = {};
    uint32_t* d_kv_k_gain[40] = {};
    uint8_t* d_q_2i_idx = nullptr;
    uint32_t* d_q_2i_gain = nullptr;
    // Scratch
    uint64_t* d_act_pos = nullptr;
    uint64_t* d_act_neg = nullptr;
    int8_t* d_act_i8 = nullptr;
    int64_t* d_act_max = nullptr;
    uint64_t* d_cur_act_pos = nullptr;
    uint64_t* d_cur_act_neg = nullptr;
    int8_t* d_cur_act_i8 = nullptr;
    int64_t* d_cur_act_max = nullptr;
    uint64_t* d_eh_act_pos = nullptr;
    uint64_t* d_eh_act_neg = nullptr;
    int8_t* d_eh_act_i8 = nullptr;
    int64_t* d_eh_act_max = nullptr;
    int max_used = 16;
    int profile_enabled = 0;
    float prof_ms[8] = {}; // 0=emb, 1=ple, 2=hc, 3=attn_or_ssm, 4=router_moe, 5=shexp, 6=head, 7=d2h
    int prof_toks = 0;
    Q40TapCb tap_cb = nullptr;
    void* tap_user = nullptr;
    cudaEvent_t ev_a = nullptr, ev_b = nullptr;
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

static inline void launch_act_quant_to(
    Q40CudaCtx* ctx, const int32_t* d_x, int k,
    uint64_t* d_pos, uint64_t* d_neg, int8_t* d_i8, int64_t* d_max
) {
    int slot = sign_slot(k);
    int nt = (k >= 512) ? 512 : ((k >= 256) ? 256 : k);
    k_fwht_quant_bp64<<<1, nt, static_cast<size_t>(k) * sizeof(int64_t)>>>(
        d_x, ctx->d_signs[slot], k, d_pos, d_neg, d_i8, d_max);
}

static inline void launch_act_quant(Q40CudaCtx* ctx, const int32_t* d_x, int k) {
    launch_act_quant_to(ctx, d_x, k, ctx->d_act_pos, ctx->d_act_neg, ctx->d_act_i8, ctx->d_act_max);
}

static inline void launch_mv_kind_from(
    const uint64_t* d_pos, const uint64_t* d_neg, const int8_t* d_i8, const int64_t* d_max,
    const uint8_t* d_w, uint32_t kind, int k, int n_out, int32_t* d_out
) {
    int warps_per_blk = 8;
    if (kind == KIND_INT4_BP_G64) {
        int n_groups = k / 64;
        int ng_active = (n_groups < 32) ? n_groups : 32;
        int rows_per_blk = warps_per_blk * (32 / ng_active);
        int blocks = (n_out + rows_per_blk - 1) / rows_per_blk;
        size_t smem = static_cast<size_t>(n_groups) * 7 * 2 * sizeof(uint64_t);
        k_int4_bp_g64_matvec<<<blocks, warps_per_blk * 32, smem>>>(
            d_pos, d_neg, d_max, d_w, k, n_out, d_out);
    } else if (kind == KIND_INT4_BP_G256) {
        int n_groups = k / 256;
        int tpr = (n_groups * 4 < 32) ? (n_groups * 4) : 32;
        int wpb = (n_out <= 512 && n_groups >= 16) ? 1 : ((k == 256 && n_out >= 4096) ? 4 : warps_per_blk);
        int rows_per_blk = wpb * (32 / tpr);
        int blocks = (n_out + rows_per_blk - 1) / rows_per_blk;
        size_t smem = static_cast<size_t>(k / 64) * 7 * 2 * sizeof(uint64_t);
        k_int4_bp_g256_matvec<<<blocks, wpb * 32, smem>>>(
            d_pos, d_neg, d_max, d_w, k, n_out, d_out);
    } else if (kind == KIND_INT3_BP_G256) {
        int n_groups = k / 256;
        int ng_active = (n_groups < 32) ? n_groups : 32;
        int rows_per_blk = warps_per_blk * (32 / ng_active);
        int blocks = (n_out + rows_per_blk - 1) / rows_per_blk;
        size_t smem = static_cast<size_t>(k / 64) * 7 * 2 * sizeof(uint64_t);
        k_int3_bp_g256_matvec<<<blocks, warps_per_blk * 32, smem>>>(
            d_pos, d_neg, d_max, d_w, k, n_out, d_out);
    } else if (kind == KIND_TERNARY_BP_G256) {
        int n_groups = k / 256;
        int ng_active = (n_groups < 32) ? n_groups : 32;
        int rows_per_blk = warps_per_blk * (32 / ng_active);
        int blocks = (n_out + rows_per_blk - 1) / rows_per_blk;
        size_t smem = static_cast<size_t>(k / 64) * 7 * 2 * sizeof(uint64_t);
        k_ternary_bp_g256_matvec_dense<<<blocks, warps_per_blk * 32, smem>>>(
            d_pos, d_neg, d_max, d_w, k, n_out, d_out);
    } else if (kind == KIND_E8_240_G256) {
        int n_groups = k / 256;
        int tpr = (n_groups * 4 < 32) ? (n_groups * 4) : 32;
        int rows_per_blk = warps_per_blk * (32 / tpr);
        int blocks = (n_out + rows_per_blk - 1) / rows_per_blk;
        size_t smem = static_cast<size_t>(k);
        k_e8_240_g256_matvec<<<blocks, warps_per_blk * 32, smem>>>(
            d_i8, d_max, d_w, k, n_out, d_out);
    }
}

static inline void launch_mv_kind(Q40CudaCtx* ctx, const uint8_t* d_w, uint32_t kind, int k, int n_out, int32_t* d_out) {
    launch_mv_kind_from(ctx->d_act_pos, ctx->d_act_neg, ctx->d_act_i8, ctx->d_act_max, d_w, kind, k, n_out, d_out);
}

static inline void launch_moe_mv_batch(
    Q40CudaCtx* ctx,
    const uint64_t* d_pos, const uint64_t* d_neg, const int8_t* d_i8, const int64_t* d_max,
    int act_batched,
    const uint8_t* moe_base, uint32_t moe_kind, int mat_slot,
    int n_used, int is_down, int moe_in_hot,
    uint64_t field_off, uint64_t exp_stride, uint64_t gate_exp_stride,
    int k, int n_out, int32_t* d_out_batch
) {
    int n_groups = k / 256;
    int ng_active = (n_groups < 32) ? n_groups : 32;
    int rows_per_warp = 32 / ng_active;
    int warps_per_blk = 8;
    int rows_per_blk = warps_per_blk * rows_per_warp;
    int blocks = (n_out + rows_per_blk - 1) / rows_per_blk;
    dim3 grid(blocks, 1, n_used);
    if (moe_kind == KIND_E8_240_G512) {
        int ng = k / 512;
        int tpr = (ng * 8 < 32) ? (ng * 8) : 32;
        int wpb = 4;
        int rpb = wpb * (32 / tpr);
        int blks = (n_out + rpb - 1) / rpb;
        dim3 ge8(blks, 1, n_used);
        k_e8_240_g512_matvec_batch<<<ge8, wpb * 32, static_cast<size_t>(k)>>>(
            d_i8, d_max, act_batched, moe_base, ctx->d_rids,
            field_off, exp_stride, k, n_out, d_out_batch);
    } else if (moe_kind == KIND_BW16_4096_G512) {
        int ng = k / 512;
        int tpr = (ng * 8 < 32) ? (ng * 8) : 32;
        int wpb = 4;
        int rpb = wpb * (32 / tpr);
        int blks = (n_out + rpb - 1) / rpb;
        dim3 gbw(blks, 1, n_used);
        k_bw16_4096_g512_matvec_batch<<<gbw, wpb * 32, static_cast<size_t>(k)>>>(
            d_i8, d_max, act_batched, moe_base, ctx->d_rids,
            field_off, exp_stride, k, n_out, d_out_batch);
    } else if (moe_kind == KIND_UOR_ADDR_16D_K64_SYM16) {
        size_t smem = static_cast<size_t>(k);
        k_uor_addr_16d_k64_sym16_matvec_batch<<<grid, warps_per_blk * 32, smem>>>(
            d_i8, d_max, act_batched, moe_base, ctx->d_rids,
            mat_slot, field_off, exp_stride, k, n_out, d_out_batch);
    } else {
        size_t smem = static_cast<size_t>(k / 64) * 7 * 2 * sizeof(uint64_t);
        k_ternary_bp_g256_matvec_batch<<<grid, warps_per_blk * 32, smem>>>(
            d_pos, d_neg, d_max, act_batched, moe_base, ctx->d_rids,
            is_down, moe_in_hot, field_off, exp_stride, gate_exp_stride,
            k, n_out, d_out_batch);
    }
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
    // Build & upload exact integer E8_240 + 16 axes codebook (2 KB)
    {
        int8_t e8[256][8] = {};
        int idx = 0;
        for (int i = 0; i < 8; ++i)
            for (int j = i + 1; j < 8; ++j)
                for (int si : {-2, 2})
                    for (int sj : {-2, 2}) {
                        e8[idx][i] = static_cast<int8_t>(si);
                        e8[idx][j] = static_cast<int8_t>(sj);
                        idx++;
                    }
        for (int m = 0; m < 256; ++m) {
            if (__builtin_popcount(m) & 1) continue;
            for (int k = 0; k < 8; ++k) e8[idx][k] = ((m >> k) & 1) ? -1 : 1;
            idx++;
        }
        for (int i = 0; i < 8; ++i)
            for (int s : {-3, 3}) {
                e8[idx][i] = static_cast<int8_t>(s);
                idx++;
            }
        cudaMemcpyToSymbol(c_e8_tab, e8, sizeof(e8));
        int32_t e8_i32[256][2];
        memcpy(e8_i32, e8, sizeof(e8));
        cudaMemcpyToSymbol(c_e8_tab_i32, e8_i32, sizeof(e8_i32));
    }
    // Build & upload exact BW16_4096 structural tables (1,264 B, ZERO learned codebook bytes)
    {
        uint8_t rm8[30][8] = {};
        int r = 0;
        for (int a = 1; a < 16; ++a)
            for (int b = 0; b < 2; ++b) {
                int np = 0;
                for (int x = 0; x < 16; ++x)
                    if ((__builtin_popcount(a & x) & 1) == b) rm8[r][np++] = static_cast<uint8_t>(x);
                r++;
            }
        int8_t t1[256][4] = {};
        int ti = 0;
        for (int i = 0; i < 16 && ti < 256; ++i)
            for (int j = i + 1; j < 16 && ti < 256; ++j)
                for (int si : {-2, 2})
                    for (int sj : {-2, 2}) {
                        if (ti >= 256) break;
                        t1[ti][0] = static_cast<int8_t>(i);
                        t1[ti][1] = static_cast<int8_t>(j);
                        t1[ti][2] = static_cast<int8_t>(si);
                        t1[ti][3] = static_cast<int8_t>(sj);
                        ti++;
                    }
        cudaMemcpyToSymbol(c_rm8_pos, rm8, sizeof(rm8));
        cudaMemcpyToSymbol(c_bw16_t1, t1, sizeof(t1));
    }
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
            int n_k_blk = n_head_kv * (head_dim / 4);
            cudaMalloc(&ctx->d_kv_k_idx[il], static_cast<size_t>(max_ctx) * n_k_blk);
            cudaMalloc(&ctx->d_kv_k_gain[il], static_cast<size_t>(max_ctx) * n_k_blk * 4);
            cudaMemset(ctx->d_kv_k_idx[il], 0, static_cast<size_t>(max_ctx) * n_k_blk);
            cudaMemset(ctx->d_kv_k_gain[il], 0, static_cast<size_t>(max_ctx) * n_k_blk * 4);
        }
    }
    cudaMalloc(&ctx->d_q_2i_idx, static_cast<size_t>(n_head * (head_dim / 4)));
    cudaMalloc(&ctx->d_q_2i_gain, static_cast<size_t>(n_head * (head_dim / 4)) * 4);

    int max_lanes = std::max(hc_dim, std::max(qkv_c, ssm_d_inner)) / 64;
    int max_used = 16;
    int eh_lanes = std::max(1, n_ff_exp / 64);
    cudaMalloc(&ctx->d_act_pos, max_lanes * 7 * 8);
    cudaMalloc(&ctx->d_act_neg, max_lanes * 7 * 8);
    cudaMalloc(&ctx->d_act_i8, max_lanes * 64);
    cudaMalloc(&ctx->d_act_max, 8);
    cudaMalloc(&ctx->d_cur_act_pos, std::max(1, d_model / 64) * 7 * 8);
    cudaMalloc(&ctx->d_cur_act_neg, std::max(1, d_model / 64) * 7 * 8);
    cudaMalloc(&ctx->d_cur_act_i8, std::max(64, d_model));
    cudaMalloc(&ctx->d_cur_act_max, 8);
    cudaMalloc(&ctx->d_eh_act_pos, static_cast<size_t>(max_used) * eh_lanes * 7 * 8);
    cudaMalloc(&ctx->d_eh_act_neg, static_cast<size_t>(max_used) * eh_lanes * 7 * 8);
    cudaMalloc(&ctx->d_eh_act_i8, static_cast<size_t>(max_used) * std::max(64, n_ff_exp));
    cudaMalloc(&ctx->d_eh_act_max, max_used * 8);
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
    cudaMalloc(&ctx->d_eg, static_cast<size_t>(max_used) * std::max(n_ff_exp, n_ff_shexp) * 4);
    cudaMalloc(&ctx->d_eu, static_cast<size_t>(max_used) * std::max(n_ff_exp, n_ff_shexp) * 4);
    cudaMalloc(&ctx->d_eh, static_cast<size_t>(max_used) * std::max(n_ff_exp, n_ff_shexp) * 4);
    cudaMalloc(&ctx->d_ed, static_cast<size_t>(max_used) * d_model * 4);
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
    cudaEventCreate(&ctx->ev_a);
    cudaEventCreate(&ctx->ev_b);

    return ctx;
}

int q40_cuda_upload_s3_tables(
    void* handle,
    const int8_t* zphi_a,
    const int8_t* zphi_b,
    const uint8_t* coset,
    const uint8_t* rel_class,
    const uint8_t* null_perm
) {
    (void)handle;
    CK(cudaMemcpyToSymbol(c_2i_zphi_a, zphi_a, 120 * 4));
    CK(cudaMemcpyToSymbol(c_2i_zphi_b, zphi_b, 120 * 4));
    CK(cudaMemcpyToSymbol(c_2i_coset, coset, 30 * 4));
    CK(cudaMemcpyToSymbol(c_2i_rel_class, rel_class, 120 * 120));
    CK(cudaMemcpyToSymbol(c_2i_null_perm, null_perm, 120));
    return 0;
}

int q40_cuda_upload_output(void* handle, const uint8_t* bytes, uint64_t len) {
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    if (ctx->d_output) cudaFree(ctx->d_output);
    CK(cudaMalloc(&ctx->d_output, len));
    CK(cudaMemcpy(ctx->d_output, bytes, len, cudaMemcpyHostToDevice));
    return 0;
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
    uint64_t attn_s3_class;
    int32_t has_s3_class;
    int32_t s3_null_ctrl;
    // MoE (in-memory offsets inside d_hot if moe_in_hot != 0, else relative to d_moe_layers[il])
    uint64_t ffn_gate_inp, ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    uint64_t moe_gate_off, moe_up_off, moe_down_off;
    uint64_t moe_exp_stride, moe_gate_exp_stride, moe_down_exp_stride;
    uint32_t moe_kind;
    uint32_t attn_kind;
    // PLE
    uint64_t ple_key, ple_val, ple_nkey, ple_nq, ple_nconv, ple_conv;
};

#define PROF_BEGIN(ctx) do { if ((ctx)->profile_enabled) cudaEventRecord((ctx)->ev_a, 0); } while (0)
#define PROF_END(ctx, idx) do { if ((ctx)->profile_enabled) { \
    cudaEventRecord((ctx)->ev_b, 0); cudaEventSynchronize((ctx)->ev_b); \
    float _ms = 0.0f; cudaEventElapsedTime(&_ms, (ctx)->ev_a, (ctx)->ev_b); \
    (ctx)->prof_ms[(idx)] += _ms; } } while (0)

int q40_cuda_set_profile(void* handle, int enable) {
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    ctx->profile_enabled = enable;
    if (enable) {
        memset(ctx->prof_ms, 0, sizeof(ctx->prof_ms));
        ctx->prof_toks = 0;
    }
    return 0;
}

int q40_cuda_set_tap_cb(void* handle, Q40TapCb cb, void* user) {
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    ctx->tap_cb = cb;
    ctx->tap_user = user;
    return 0;
}

int q40_cuda_copy_d2h_i32(const int32_t* d_src, int32_t* h_dst, int n) {
    CK(cudaMemcpy(h_dst, d_src, static_cast<size_t>(n) * 4, cudaMemcpyDeviceToHost));
    return 0;
}

int q40_cuda_dump_profile(void* handle) {
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    int n = ctx->prof_toks > 0 ? ctx->prof_toks : 1;
    double tot = 0.0;
    for (int i = 0; i < 8; ++i) tot += ctx->prof_ms[i];
    fprintf(stderr,
        "[prof] n_tok=%d total=%.3f ms/tok (%.2f tok/s) | emb=%.2f ple=%.2f hc=%.2f ssm_qsa=%.2f moe=%.2f shexp=%.2f head=%.2f d2h=%.2f\n",
        ctx->prof_toks, tot / n, (1000.0 * n) / (tot > 1e-6 ? tot : 1e-6),
        ctx->prof_ms[0] / n, ctx->prof_ms[1] / n, ctx->prof_ms[2] / n, ctx->prof_ms[3] / n,
        ctx->prof_ms[4] / n, ctx->prof_ms[5] / n, ctx->prof_ms[6] / n, ctx->prof_ms[7] / n);
    return 0;
}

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
    uint32_t emb_kind, uint32_t hc_kind, uint32_t trunk_kind, uint32_t out_kind, uint32_t moe_kind,
    int out_separate,
    uint32_t emb_hot_rows, uint32_t out_hot_rows,
    int32_t moe_alpha_q16,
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

    // 1. Embedding lookup -> res_hc
    PROF_BEGIN(ctx);
    if (emb_kind == KIND_HYBRID_INT4_E8_RAW) {
        const uint8_t* eb = ctx->d_output + global_offs[0] + 8;
        if (static_cast<uint32_t>(tok) < emb_hot_rows) {
            size_t hrb = static_cast<size_t>(d_model / 256) * 132ULL;
            k_decode_int4_g256_emb_row<<<(d_model + 255) / 256, 256>>>(eb + static_cast<size_t>(tok) * hrb, d_model, hc_mult, ctx->d_res_hc);
        } else {
            size_t hrb = static_cast<size_t>(d_model / 256) * 132ULL;
            size_t trb = static_cast<size_t>(d_model / 256) * 34ULL;
            const uint8_t* rowp = eb + static_cast<size_t>(emb_hot_rows) * hrb + static_cast<size_t>(tok - emb_hot_rows) * trb;
            k_decode_e8_emb_row<<<(d_model + 255) / 256, 256>>>(rowp, d_model, hc_mult, ctx->d_res_hc);
        }
    } else if (emb_kind == KIND_E8_240_G256_RAW) {
        size_t emb_rb = static_cast<size_t>(d_model / 256) * 34ULL;
        k_decode_e8_emb_row<<<(d_model + 255) / 256, 256>>>(
            ctx->d_hot + global_offs[0] + static_cast<size_t>(tok) * emb_rb,
            d_model, hc_mult, ctx->d_res_hc);
    } else {
        size_t emb_rb = static_cast<size_t>(d_model / 64) * 36ULL;
        k_decode_int4_emb_row<<<(d_model + 255) / 256, 256>>>(
            ctx->d_hot + global_offs[0] + static_cast<size_t>(tok) * emb_rb,
            d_model, hc_mult, ctx->d_res_hc);
    }
    PROF_END(ctx, 0);

    for (int il = 0; il < n_layer; ++il) {
        const auto& L = layers[il];
        // PLE on blk.1
        if (L.is_ple && ple_emb_q16_host != nullptr) {
            PROF_BEGIN(ctx);
            cudaMemcpy(ctx->d_ple_emb, ple_emb_q16_host, ple_emb_len * 4, cudaMemcpyHostToDevice);
            launch_act_quant(ctx, ctx->d_ple_emb, ple_emb_len);
            launch_mv_kind(ctx, ctx->d_hot + L.ple_key, trunk_kind, ple_emb_len, hc_dim, ctx->d_ple_kn);
            launch_mv_kind(ctx, ctx->d_hot + L.ple_val, trunk_kind, ple_emb_len, d_model, ctx->d_ple_g);
            k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_ple_kn, (const int32_t*)(ctx->d_hot + L.ple_nkey), hc_mult, d_model, eps_q32, ctx->d_xn);
            k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_res_hc, (const int32_t*)(ctx->d_hot + L.ple_nq), hc_mult, d_model, eps_q32, ctx->d_ple_qn);
            k_ple_gate_apply<<<hc_mult, 256>>>(ctx->d_xn, ctx->d_ple_qn, ctx->d_ple_g, d_model, ctx->d_ple_ng);
            k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_ple_ng, (const int32_t*)(ctx->d_hot + L.ple_nconv), hc_mult, d_model, eps_q32, ctx->d_ple_g);
            k_ple_conv_update_add<<<(hc_dim + 255) / 256, 256>>>(
                ctx->d_ple_g, ctx->d_ple_ng, (const int32_t*)(ctx->d_hot + L.ple_conv),
                ctx->d_ple_hist, ctx->d_res_hc, hc_dim, ple_conv_kern, ple_ngram);
            PROF_END(ctx, 1);
        }

        // Attention HC mix
        PROF_BEGIN(ctx);
        k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_res_hc, (const int32_t*)(ctx->d_hot + L.hc_attn_norm), hc_mult, d_model, eps_q32, ctx->d_xn);
        launch_act_quant(ctx, ctx->d_xn, hc_dim);
        launch_mv_kind(ctx, ctx->d_hot + L.hc_attn_di, hc_kind, hc_dim, hc_lr + hc_mult, ctx->d_lo);
        k_silu_div_hc<<<(hc_lr + 255) / 256, 256>>>(ctx->d_lo, hc_lr, hc_mult);
        launch_act_quant(ctx, ctx->d_lo, hc_lr);
        launch_mv_kind(ctx, ctx->d_hot + L.hc_attn_up, hc_kind, hc_lr, hc_dim, ctx->d_gate);
        k_hc_gate_mean<<<(d_model + 255) / 256, 256>>>(ctx->d_xn, ctx->d_gate, d_model, hc_mult, ctx->d_cur);
        PROF_END(ctx, 2);

        PROF_BEGIN(ctx);
        uint32_t ak = L.attn_kind ? L.attn_kind : trunk_kind;
        if (L.is_recr) {
            launch_act_quant(ctx, ctx->d_cur, d_model);
            launch_mv_kind(ctx, ctx->d_hot + L.wqkv_z, ak, d_model, qkv_c + ssm_d_inner, ctx->d_tmp1);
            launch_mv_kind(ctx, ctx->d_hot + L.ssm_ba, ak, d_model, ssm_dt_rank * 2, ctx->d_tmp3);
            k_ssm_conv_silu<<<(qkv_c + 255) / 256, 256>>>(
                ctx->d_tmp1, (const int32_t*)(ctx->d_hot + L.ssm_conv),
                ctx->d_ssm_hist[il], ctx->d_tmp2, qkv_c, ssm_d_conv);
            int qk_dim = ssm_n_group * ssm_d_state;
            int nt_l2 = (ssm_d_state <= 128) ? ssm_d_state : 128;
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
            launch_mv_kind(ctx, ctx->d_hot + L.ssm_out, ak, ssm_d_inner, d_model, ctx->d_ed);
        } else {
            launch_act_quant(ctx, ctx->d_cur, d_model);
            launch_mv_kind(ctx, ctx->d_hot + L.wq, ak, d_model, n_head * head_dim * 2, ctx->d_tmp1);
            launch_mv_kind(ctx, ctx->d_hot + L.wk, ak, d_model, n_head_kv * head_dim, ctx->d_tmp2);
            launch_mv_kind(ctx, ctx->d_hot + L.wv, ak, d_model, n_head_kv * head_dim,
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
            const int n_blk = head_dim >> 2;
            const uint8_t* q_idx_p = nullptr;
            const uint32_t* q_gain_p = nullptr;
            const uint8_t* ki_p = nullptr;
            const uint32_t* kg_p = nullptr;
            const int32_t* s3_c_p = nullptr;
            if (L.has_s3_class) {
                int nqb = n_head * n_blk;
                int nkb = n_head_kv * n_blk;
                k_qsa_quant_2i<<<(nqb + nkb + 255) / 256, 256>>>(
                    ctx->d_tmp3,
                    ctx->d_kv_k[il] + static_cast<size_t>(pos) * n_head_kv * head_dim,
                    nqb, nkb,
                    ctx->d_q_2i_idx, ctx->d_q_2i_gain,
                    ctx->d_kv_k_idx[il] + static_cast<size_t>(pos) * nkb,
                    ctx->d_kv_k_gain[il] + static_cast<size_t>(pos) * nkb);
                q_idx_p = ctx->d_q_2i_idx;
                q_gain_p = ctx->d_q_2i_gain;
                ki_p = ctx->d_kv_k_idx[il];
                kg_p = ctx->d_kv_k_gain[il];
                s3_c_p = (const int32_t*)(ctx->d_hot + L.attn_s3_class);
            }
            k_qsa_attend<<<n_head, 256, static_cast<size_t>(seq_len) * 4>>>(
                ctx->d_tmp3, ctx->d_gate, ctx->d_kv_k[il], ctx->d_kv_v[il],
                n_head, n_head_kv, head_dim, seq_len, cubic_mode, bias_q16, ctx->d_tmp4,
                q_idx_p, q_gain_p, ki_p, kg_p, s3_c_p, L.s3_null_ctrl);
            if (ctx->tap_cb) {
                ctx->tap_cb(il, 2, ctx->d_tmp3, n_head * head_dim, ctx->tap_user);
                ctx->tap_cb(il, 3, ctx->d_gate, n_head * head_dim, ctx->tap_user);
                ctx->tap_cb(il, 4, ctx->d_kv_k[il] + static_cast<size_t>(pos) * n_head_kv * head_dim, n_head_kv * head_dim, ctx->tap_user);
                ctx->tap_cb(il, 5, ctx->d_kv_v[il] + static_cast<size_t>(pos) * n_head_kv * head_dim, n_head_kv * head_dim, ctx->tap_user);
                ctx->tap_cb(il, 1, ctx->d_tmp4, n_head * head_dim, ctx->tap_user);
            }
            launch_act_quant(ctx, ctx->d_tmp4, n_head * head_dim);
            launch_mv_kind(ctx, ctx->d_hot + L.wo, ak, n_head * head_dim, d_model, ctx->d_ed);
        }
        PROF_END(ctx, 3);
        PROF_BEGIN(ctx);
        k_hc_combine<<<(hc_dim + 255) / 256, 256>>>(ctx->d_res_hc, ctx->d_ed, ctx->d_lo + hc_lr, d_model, hc_mult);

        // FFN HC mix
        k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_res_hc, (const int32_t*)(ctx->d_hot + L.hc_ffn_norm), hc_mult, d_model, eps_q32, ctx->d_xn);
        launch_act_quant(ctx, ctx->d_xn, hc_dim);
        launch_mv_kind(ctx, ctx->d_hot + L.hc_ffn_di, hc_kind, hc_dim, hc_lr + hc_mult, ctx->d_lo);
        k_silu_div_hc<<<(hc_lr + 255) / 256, 256>>>(ctx->d_lo, hc_lr, hc_mult);
        launch_act_quant(ctx, ctx->d_lo, hc_lr);
        launch_mv_kind(ctx, ctx->d_hot + L.hc_ffn_up, hc_kind, hc_lr, hc_dim, ctx->d_gate);
        k_hc_gate_mean<<<(d_model + 255) / 256, 256>>>(ctx->d_xn, ctx->d_gate, d_model, hc_mult, ctx->d_cur);
        PROF_END(ctx, 2);
        if (ctx->tap_cb) ctx->tap_cb(il, 6, ctx->d_cur, d_model, ctx->tap_user);

        // Quantize d_cur ONCE -> shared across router, all MoE experts, AND shared expert!
        PROF_BEGIN(ctx);
        launch_act_quant_to(ctx, ctx->d_cur, d_model, ctx->d_cur_act_pos, ctx->d_cur_act_neg, ctx->d_cur_act_i8, ctx->d_cur_act_max);
        launch_mv_kind_from(ctx->d_cur_act_pos, ctx->d_cur_act_neg, ctx->d_cur_act_i8, ctx->d_cur_act_max,
            ctx->d_hot + L.ffn_gate_inp, trunk_kind, d_model, n_expert, ctx->d_rlogits);
        k_router_topk<<<1, 256>>>(ctx->d_rlogits, n_expert, n_expert_used, ctx->d_rids, ctx->d_rw);

        const uint8_t* moe_base = moe_in_hot ? ctx->d_hot : ctx->d_moe_layers[il];
        uint64_t g_off = moe_in_hot ? L.moe_gate_off : 0;
        uint64_t u_off = moe_in_hot ? L.moe_up_off : L.moe_gate_exp_stride;
        uint64_t d_off = moe_in_hot ? L.moe_down_off : (2ULL * L.moe_gate_exp_stride);
        uint64_t d_str = moe_in_hot ? L.moe_down_exp_stride : L.moe_exp_stride;

        uint32_t mk = L.moe_kind ? L.moe_kind : moe_kind;
        launch_moe_mv_batch(ctx, ctx->d_cur_act_pos, ctx->d_cur_act_neg, ctx->d_cur_act_i8, ctx->d_cur_act_max, 0,
            moe_base, mk, 0, n_expert_used, 0, moe_in_hot, g_off, L.moe_exp_stride, L.moe_gate_exp_stride, d_model, n_ff_exp, ctx->d_eg);
        launch_moe_mv_batch(ctx, ctx->d_cur_act_pos, ctx->d_cur_act_neg, ctx->d_cur_act_i8, ctx->d_cur_act_max, 0,
            moe_base, mk, 1, n_expert_used, 0, moe_in_hot, u_off, L.moe_exp_stride, L.moe_gate_exp_stride, d_model, n_ff_exp, ctx->d_eu);
        int tot_eh = n_expert_used * n_ff_exp;
        k_swiglu_q16<<<(tot_eh + 255) / 256, 256>>>(ctx->d_eg, ctx->d_eu, tot_eh, ctx->d_eh);
        int eh_slot = sign_slot(n_ff_exp);
        int eh_nt = (n_ff_exp >= 256) ? 256 : n_ff_exp;
        k_fwht_quant_bp64_batch8<<<n_expert_used, eh_nt, static_cast<size_t>(n_ff_exp) * sizeof(int64_t)>>>(
            ctx->d_eh, ctx->d_signs[eh_slot], n_ff_exp, ctx->d_eh_act_pos, ctx->d_eh_act_neg, ctx->d_eh_act_i8, ctx->d_eh_act_max);
        launch_moe_mv_batch(ctx, ctx->d_eh_act_pos, ctx->d_eh_act_neg, ctx->d_eh_act_i8, ctx->d_eh_act_max, 1,
            moe_base, mk, 2, n_expert_used, 1, moe_in_hot, d_off, d_str, L.moe_gate_exp_stride, n_ff_exp, d_model, ctx->d_ed);
        k_weighted_accum_q16_batch<<<(d_model + 255) / 256, 256>>>(ctx->d_moe_out, ctx->d_ed, d_model, ctx->d_rw, n_expert_used, moe_alpha_q16);
        PROF_END(ctx, 4);
        if (ctx->tap_cb) ctx->tap_cb(il, 7, ctx->d_moe_out, d_model, ctx->tap_user);

        // Shared expert reuses d_cur_act_* directly
        PROF_BEGIN(ctx);
        launch_mv_kind_from(ctx->d_cur_act_pos, ctx->d_cur_act_neg, ctx->d_cur_act_i8, ctx->d_cur_act_max,
            ctx->d_hot + L.ffn_gate_shexp, trunk_kind, d_model, n_ff_shexp, ctx->d_eg);
        launch_mv_kind_from(ctx->d_cur_act_pos, ctx->d_cur_act_neg, ctx->d_cur_act_i8, ctx->d_cur_act_max,
            ctx->d_hot + L.ffn_up_shexp, trunk_kind, d_model, n_ff_shexp, ctx->d_eu);
        k_swiglu_q16<<<(n_ff_shexp + 255) / 256, 256>>>(ctx->d_eg, ctx->d_eu, n_ff_shexp, ctx->d_eh);
        launch_act_quant(ctx, ctx->d_eh, n_ff_shexp);
        launch_mv_kind(ctx, ctx->d_hot + L.ffn_down_shexp, trunk_kind, n_ff_shexp, d_model, ctx->d_ed);
        k_shared_gate_accum<<<1, 256>>>(ctx->d_moe_out, ctx->d_ed, (const int32_t*)(ctx->d_hot + L.ffn_gate_inp_shexp), ctx->d_cur, d_model);
        PROF_END(ctx, 5);
        if (ctx->tap_cb) ctx->tap_cb(il, 8, ctx->d_moe_out, d_model, ctx->tap_user);

        PROF_BEGIN(ctx);
        k_hc_combine<<<(hc_dim + 255) / 256, 256>>>(ctx->d_res_hc, ctx->d_moe_out, ctx->d_lo + hc_lr, d_model, hc_mult);
        PROF_END(ctx, 2);
    }

    if (need_logits) {
        PROF_BEGIN(ctx);
        k_grouped_rmsnorm<<<hc_mult, 256>>>(ctx->d_res_hc, (const int32_t*)(ctx->d_hot + global_offs[2]), hc_mult, d_model, eps_q32, ctx->d_xn);
        launch_act_quant(ctx, ctx->d_xn, hc_dim);
        launch_mv_kind(ctx, ctx->d_hot + global_offs[3], hc_kind, hc_dim, hc_lr, ctx->d_lo);
        k_silu_div_hc<<<(hc_lr + 255) / 256, 256>>>(ctx->d_lo, hc_lr, hc_mult);
        launch_act_quant(ctx, ctx->d_lo, hc_lr);
        launch_mv_kind(ctx, ctx->d_hot + global_offs[4], hc_kind, hc_lr, hc_dim, ctx->d_gate);
        k_hc_gate_mean<<<(d_model + 255) / 256, 256>>>(ctx->d_xn, ctx->d_gate, d_model, hc_mult, ctx->d_cur);
        launch_act_quant(ctx, ctx->d_cur, d_model);
        const uint8_t* out_ptr = out_separate ? (ctx->d_output + global_offs[1]) : (ctx->d_hot + global_offs[1]);
        if (out_kind == KIND_HYBRID_INT4_E8) {
            size_t hrb = static_cast<size_t>(d_model / 256) * 132ULL;
            uint32_t nh = (static_cast<uint32_t>(vocab_size) < out_hot_rows) ? static_cast<uint32_t>(vocab_size) : out_hot_rows;
            launch_mv_kind(ctx, out_ptr + 8, KIND_INT4_BP_G256, d_model, static_cast<int>(nh), ctx->d_logits);
            if (static_cast<uint32_t>(vocab_size) > nh) {
                launch_mv_kind(ctx, out_ptr + 8 + static_cast<size_t>(out_hot_rows) * hrb, KIND_E8_240_G256,
                    d_model, vocab_size - static_cast<int>(nh), ctx->d_logits + nh);
            }
        } else {
            launch_mv_kind(ctx, out_ptr, out_kind, d_model, vocab_size, ctx->d_logits);
        }
        PROF_END(ctx, 6);
        PROF_BEGIN(ctx);
        if (out_top1_host != nullptr) {
            k_argmax_i32<<<1, 256>>>(ctx->d_logits, vocab_size, ctx->d_argmax);
            cudaMemcpy(out_top1_host, ctx->d_argmax, 4, cudaMemcpyDeviceToHost);
        }
        if (out_logits_host != nullptr) {
            cudaMemcpy(out_logits_host, ctx->d_logits, static_cast<size_t>(vocab_size) * 4, cudaMemcpyDeviceToHost);
        }
        PROF_END(ctx, 7);
    }
    if (ctx->profile_enabled) ctx->prof_toks++;
    CK(cudaGetLastError());
    return 0;
}

void q40_cuda_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<Q40CudaCtx*>(handle);
    cudaFree(ctx->d_hot);
    if (ctx->d_output) cudaFree(ctx->d_output);
    for (int i = 0; i < 40; ++i) {
        if (ctx->d_moe_layers[i]) cudaFree(ctx->d_moe_layers[i]);
        if (ctx->d_ssm_hist[i]) cudaFree(ctx->d_ssm_hist[i]);
        if (ctx->d_ssm_state[i]) cudaFree(ctx->d_ssm_state[i]);
        if (ctx->d_kv_k[i]) cudaFree(ctx->d_kv_k[i]);
        if (ctx->d_kv_v[i]) cudaFree(ctx->d_kv_v[i]);
        if (ctx->d_kv_k_idx[i]) cudaFree(ctx->d_kv_k_idx[i]);
        if (ctx->d_kv_k_gain[i]) cudaFree(ctx->d_kv_k_gain[i]);
    }
    if (ctx->d_q_2i_idx) cudaFree(ctx->d_q_2i_idx);
    if (ctx->d_q_2i_gain) cudaFree(ctx->d_q_2i_gain);
    for (int s = 0; s < 8; ++s) cudaFree(ctx->d_signs[s]);
    cudaFree(ctx->d_rope_cos); cudaFree(ctx->d_rope_sin);
    cudaFree(ctx->d_ple_hist);
    cudaFree(ctx->d_act_pos); cudaFree(ctx->d_act_neg); cudaFree(ctx->d_act_i8); cudaFree(ctx->d_act_max);
    cudaFree(ctx->d_cur_act_pos); cudaFree(ctx->d_cur_act_neg); cudaFree(ctx->d_cur_act_i8); cudaFree(ctx->d_cur_act_max);
    cudaFree(ctx->d_eh_act_pos); cudaFree(ctx->d_eh_act_neg); cudaFree(ctx->d_eh_act_i8); cudaFree(ctx->d_eh_act_max);
    cudaFree(ctx->d_res_hc); cudaFree(ctx->d_xn); cudaFree(ctx->d_lo);
    cudaFree(ctx->d_gate); cudaFree(ctx->d_cur);
    cudaFree(ctx->d_tmp1); cudaFree(ctx->d_tmp2); cudaFree(ctx->d_tmp3); cudaFree(ctx->d_tmp4);
    cudaFree(ctx->d_moe_out); cudaFree(ctx->d_eg); cudaFree(ctx->d_eu); cudaFree(ctx->d_eh); cudaFree(ctx->d_ed);
    cudaFree(ctx->d_rlogits); cudaFree(ctx->d_rids); cudaFree(ctx->d_rw);
    cudaFree(ctx->d_logits); cudaFree(ctx->d_argmax);
    cudaFree(ctx->d_ple_emb); cudaFree(ctx->d_ple_kn); cudaFree(ctx->d_ple_qn);
    cudaFree(ctx->d_ple_g); cudaFree(ctx->d_ple_ng);
    if (ctx->ev_a) cudaEventDestroy(ctx->ev_a);
    if (ctx->ev_b) cudaEventDestroy(ctx->ev_b);
    delete ctx;
}

} // extern "C"
