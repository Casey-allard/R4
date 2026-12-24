// UOR-R4 Gate 1 v5 Pure-Integer Forward + Normalized Full-Vocab AdamW Backward (CUDA SM_89)
//
// Zero PyTorch, Zero cuBLAS, Zero Softmax at serve time, Zero floats on integer forward hot path.
// - 3-Plane Signed-Magnitude INT4 bit-sliced activations ({-7..+7}) x 2-bit ternary weights ({-1,0,+1})
//   evaluated strictly with bitwise AND + __popcll + bit-shifts (zero MUL on bit-plane projections!).
// - 4-Tap causal integer shift-conv + multi-scale L=4 Spherical Harmonics (SH_MODES=4, decays 0.50..0.996).
// - Always-On Shared 2-Bit Expert + Top-2 H4 120-Icosian 2-Bit Experts.
// - Exact Full-Vocab (4,096) Readout via bottleneck ro_proj (d -> ro_dim) + vocab_rows + vocab_bias_q8
//   with ZERO cell-routing bottleneck and ZERO atomic contention in backward!
// - Properly 1/sqrt(fan_in)-normalized backward pass (eliminates gradient saturation across all blocks!).
// - Every kernel uses __launch_bounds__ for guaranteed SM_89 register safety.

#include <stdint.h>
#include <math.h>

static constexpr int32_t Q30_ONE = (1 << 30);
static constexpr int32_t Q15_ONE = (1 << 15);
static constexpr int SH_MODES = 8;
static constexpr int SH_L4_COUNT = 25;
static constexpr int ACT_PLANES = 3;
static constexpr int CONV_TAPS = 4;
static constexpr float READOUT_LOGIT_SCALE = 1.0f / 32.0f;

__device__ __constant__ int64_t HEAD_DECAY_Q8_V6[8] = {128, 176, 208, 224, 236, 244, 250, 254};
// V11-D (--mem-mode v11d = 8): per-head decays in Q10 (/1024).
__device__ __constant__ int64_t HEAD_DECAY_Q10_V11D[8] = {512, 704, 832, 928, 976, 1008, 1020, 1023};

__device__ __forceinline__ int32_t clamp_i32(int64_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// V11-A (--mem-mode 5, Studio 15 Dec): hmem at Q18 (1 << 18 = k_f * v_f, 256x the Q10 modes), clamped to
// +-(16384 << 8), decayed with round half away from zero: dm(-x) == -dm(x), dm(0) == 0. Bit-identical to
// uor_r4_core::model::decay_q18. Signed int64 division truncates toward zero.
static constexpr int64_t HMEM_Q18_MAX = 4194304;
__device__ __forceinline__ int64_t decay_q18_dev(int64_t x, int64_t decay_q8) {
    return (x * decay_q8 + (x >= 0 ? 128 : -128)) / 256;
}
// V11-D: the same rule at /1024, bit-identical to uor_r4_core::model::decay_q18_q10. int64 is required:
// HMEM_Q18_MAX * 1023 = 4.29e9 > INT32_MAX.
__device__ __forceinline__ int64_t decay_q18_q10_dev(int64_t x, int64_t decay_q10) {
    return (x * decay_q10 + (x >= 0 ? 512 : -512)) / 1024;
}
// Saved hmem: int16 (modes 0-4, Q10) or int32 (mode 5, Q18), selected by q18.
__device__ __forceinline__ int64_t hm_load(const void* p, size_t idx, bool q18) {
    return q18 ? static_cast<int64_t>(static_cast<const int32_t*>(p)[idx])
               : static_cast<int64_t>(static_cast<const int16_t*>(p)[idx]);
}

__device__ __forceinline__ uint64_t isqrt_u64_dev(uint64_t n) {
    if (n < 2ULL) return n;
    int lz = __clzll(static_cast<long long>(n));
    uint64_t x = 1ULL << ((64 - lz + 1) >> 1);
    while (true) {
        uint64_t next = (x + n / x) >> 1;
        if (next >= x) return x;
        x = next;
    }
}

__device__ __forceinline__ int64_t i64_abs(int64_t v) {
    return v < 0 ? -v : v;
}

/// Bit-exact 3-plane signed-magnitude INT4 ({-7..+7}) x 2-bit ternary ({-1,0,+1}) dot product.
__device__ __forceinline__ int32_t dot_int4_planes(
    const uint64_t* __restrict__ w_pos,
    const uint64_t* __restrict__ w_neg,
    const uint64_t* __restrict__ s_ap,
    const uint64_t* __restrict__ s_an,
    int wpr
) {
    int32_t r0 = 0, r1 = 0, r2 = 0;
    for (int w = 0; w < wpr; ++w) {
        uint64_t wp = w_pos[w];
        uint64_t wn = w_neg[w];
        uint64_t ap0 = s_ap[w], an0 = s_an[w];
        uint64_t ap1 = s_ap[wpr + w], an1 = s_an[wpr + w];
        uint64_t ap2 = s_ap[2 * wpr + w], an2 = s_an[2 * wpr + w];
        r0 += (__popcll(wp & ap0) + __popcll(wn & an0)) - (__popcll(wp & an0) + __popcll(wn & ap0));
        r1 += (__popcll(wp & ap1) + __popcll(wn & an1)) - (__popcll(wp & an1) + __popcll(wn & ap1));
        r2 += (__popcll(wp & ap2) + __popcll(wn & an2)) - (__popcll(wp & an2) + __popcll(wn & ap2));
    }
    return r0 + (r1 << 1) + (r2 << 2);
}

/// Fast non-negative 3-plane UINT4 ({0..7}) x 2-bit ternary dot product (for ReLU hidden states!).
__device__ __forceinline__ int32_t dot_uint4_planes(
    const uint64_t* __restrict__ w_pos,
    const uint64_t* __restrict__ w_neg,
    const uint64_t* __restrict__ s_hp,
    int wpr
) {
    int32_t r0 = 0, r1 = 0, r2 = 0;
    for (int w = 0; w < wpr; ++w) {
        uint64_t wp = w_pos[w];
        uint64_t wn = w_neg[w];
        uint64_t p0 = s_hp[w];
        uint64_t p1 = s_hp[wpr + w];
        uint64_t p2 = s_hp[2 * wpr + w];
        r0 += __popcll(wp & p0) - __popcll(wn & p0);
        r1 += __popcll(wp & p1) - __popcll(wn & p1);
        r2 += __popcll(wp & p2) - __popcll(wn & p2);
    }
    return r0 + (r1 << 1) + (r2 << 2);
}

/// Bit-exact L=4 Real Spherical Harmonics Y_l^m(x,y,z) in Q15 (marked __noinline__ for SM_89 regs).
__device__ __noinline__ void eval_sh_l4_q15(int32_t bx, int32_t by, int32_t bz, int16_t* out) {
    int64_t x = static_cast<int64_t>(bx >> 15);
    int64_t y = static_cast<int64_t>(by >> 15);
    int64_t z = static_cast<int64_t>(bz >> 15);

    int64_t x2 = (x * x) >> 15;
    int64_t y2 = (y * y) >> 15;
    int64_t z2 = (z * z) >> 15;
    int64_t xy = (x * y) >> 15;
    int64_t xz = (x * z) >> 15;
    int64_t yz = (y * z) >> 15;
    int64_t x2_m_y2 = x2 - y2;
    int64_t z3 = (z2 * z) >> 15;
    int64_t x4 = (x2 * x2) >> 15;
    int64_t y4 = (y2 * y2) >> 15;
    int64_t z4 = (z2 * z2) >> 15;
    int64_t q15 = static_cast<int64_t>(Q15_ONE);

    out[0] = 9244;
    out[1] = static_cast<int16_t>(clamp_i64((16010 * y) >> 15, -32767, 32767));
    out[2] = static_cast<int16_t>(clamp_i64((16010 * z) >> 15, -32767, 32767));
    out[3] = static_cast<int16_t>(clamp_i64((16010 * x) >> 15, -32767, 32767));

    out[4] = static_cast<int16_t>(clamp_i64((35800 * xy) >> 15, -32767, 32767));
    out[5] = static_cast<int16_t>(clamp_i64((35800 * yz) >> 15, -32767, 32767));
    out[6] = static_cast<int16_t>(clamp_i64((10334 * (3 * z2 - q15)) >> 15, -32767, 32767));
    out[7] = static_cast<int16_t>(clamp_i64((35800 * xz) >> 15, -32767, 32767));
    out[8] = static_cast<int16_t>(clamp_i64((17900 * x2_m_y2) >> 15, -32767, 32767));

    out[9]  = static_cast<int16_t>(clamp_i64((19335 * (((3 * x2 - y2) * y) >> 15)) >> 15, -32767, 32767));
    out[10] = static_cast<int16_t>(clamp_i64((47362 * ((xy * z) >> 15)) >> 15, -32767, 32767));
    out[11] = static_cast<int16_t>(clamp_i64((14977 * ((y * (5 * z2 - q15)) >> 15)) >> 15, -32767, 32767));
    out[12] = static_cast<int16_t>(clamp_i64((12229 * (5 * z3 - 3 * z)) >> 15, -32767, 32767));
    out[13] = static_cast<int16_t>(clamp_i64((14977 * ((x * (5 * z2 - q15)) >> 15)) >> 15, -32767, 32767));
    out[14] = static_cast<int16_t>(clamp_i64((23681 * ((x2_m_y2 * z) >> 15)) >> 15, -32767, 32767));
    out[15] = static_cast<int16_t>(clamp_i64((19335 * ((x * (x2 - 3 * y2)) >> 15)) >> 15, -32767, 32767));

    out[16] = static_cast<int16_t>(clamp_i64((20509 * ((xy * x2_m_y2) >> 15)) >> 15, -32767, 32767));
    out[17] = static_cast<int16_t>(clamp_i64((58009 * (((3 * x2 - y2) * yz) >> 15)) >> 15, -32767, 32767));
    out[18] = static_cast<int16_t>(clamp_i64((30972 * ((xy * (7 * z2 - q15)) >> 15)) >> 15, -32767, 32767));
    out[19] = static_cast<int16_t>(clamp_i64((21900 * ((yz * (7 * z2 - 3 * q15)) >> 15)) >> 15, -32767, 32767));
    out[20] = static_cast<int16_t>(clamp_i64((3463 * (35 * z4 - 30 * z2 + 3 * q15)) >> 15, -32767, 32767));
    out[21] = static_cast<int16_t>(clamp_i64((21900 * ((xz * (7 * z2 - 3 * q15)) >> 15)) >> 15, -32767, 32767));
    out[22] = static_cast<int16_t>(clamp_i64((15486 * ((x2_m_y2 * (7 * z2 - q15)) >> 15)) >> 15, -32767, 32767));
    out[23] = static_cast<int16_t>(clamp_i64((58009 * (((x2 - 3 * y2) * xz) >> 15)) >> 15, -32767, 32767));
    out[24] = static_cast<int16_t>(clamp_i64((10254 * (x4 - ((6 * x2 * y2) >> 15) + y4)) >> 15, -32767, 32767));
}

/// 1. Embedding lookup: carrier[n, i] = embed_q8[(tokens[n] % vocab) * d_model + i]
extern "C" __global__ __launch_bounds__(256, 2) void embed_lookup_fwd_kernel(
    const uint16_t* __restrict__ tokens,
    const int16_t* __restrict__ embed_q8,
    int32_t* __restrict__ carriers,
    int32_t N,
    int32_t d_model,
    int32_t vocab_size
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = static_cast<int>(tokens[n]) % vocab_size;
    const int16_t* src = embed_q8 + static_cast<size_t>(tid) * d_model;
    int32_t* dst = carriers + static_cast<size_t>(n) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        dst[i] = static_cast<int32_t>(src[i]);
    }
}

/// 1b. Fused 2-Bit Ternary Query & Key Projection Forward (UORL v6 Content-Addressed Associative Memory)
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void qk_proj_fwd_kernel(
    const uint64_t* __restrict__ act_pos,   // [N * 3 * wpr_d]
    const uint64_t* __restrict__ act_neg,   // [N * 3 * wpr_d]
    const uint64_t* __restrict__ wq_pos,    // [qk_dim * wpr_d]
    const uint64_t* __restrict__ wq_neg,    // [qk_dim * wpr_d]
    const int16_t* __restrict__ wq_scale,   // [qk_dim]
    const uint64_t* __restrict__ wk_pos,    // [qk_dim * wpr_d]
    const uint64_t* __restrict__ wk_neg,    // [qk_dim * wpr_d]
    const int16_t* __restrict__ wk_scale,   // [qk_dim]
    int32_t* __restrict__ q_out,            // [N * qk_dim]
    int32_t* __restrict__ k_out,            // [N * qk_dim]
    int32_t N,
    int32_t d_model,
    int32_t qk_dim
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int wpr_d = d_model >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    int total_ap = ACT_PLANES * wpr_d;
    if (threadIdx.x < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    __syncthreads();

    for (int r = threadIdx.x; r < qk_dim; r += blockDim.x) {
        int base = r * wpr_d;
        int32_t rq = dot_int4_planes(wq_pos + base, wq_neg + base, s_ap, s_an, wpr_d);
        int32_t rk = dot_int4_planes(wk_pos + base, wk_neg + base, s_ap, s_an, wpr_d);
        q_out[static_cast<size_t>(n) * qk_dim + r] =
            clamp_i32((static_cast<int64_t>(rq) * static_cast<int64_t>(wq_scale[r])) >> 8, -4096, 4096);
        k_out[static_cast<size_t>(n) * qk_dim + r] =
            clamp_i32((static_cast<int64_t>(rk) * static_cast<int64_t>(wk_scale[r])) >> 8, -4096, 4096);
    }
}

/// 2. O(1) 4-Tap Causal Integer Shift-Conv + Hopf S^3 -> S^2 x S^1 + 8-Slot Content-Addressed Q/K/V Associative Memory
/// Reads pre-normalized `pre_normed` (computed in parallel by `pack_rms_int4_kernel`) and content-addressed `q_in`/`k_in`/`v_in`.
/// Launch: grid=(B, 1, 1), block=(d_model, 1, 1) where d_model <= 512.
extern "C" __global__ __launch_bounds__(512, 2) void hopf_sh_seq_fwd_kernel(
    const int32_t* __restrict__ pre_normed,   // [B * T * d_model] (Centered-RMSNormed input)
    int32_t* __restrict__ carriers,           // [B * T * d_model] (output)
    const int32_t* __restrict__ q_in,         // [B * T * num_heads * 8]
    const int32_t* __restrict__ k_in,         // [B * T * num_heads * 8]
    const int32_t* __restrict__ v_in,         // [B * T * d_model] (UORL v8 learned value projection)
    const int16_t* __restrict__ w_conv,       // [4 * d_model] Q10
    const int16_t* __restrict__ w_rotor,      // [4 * d_model] Q10
    const int16_t* __restrict__ w_sh_k,       // [num_heads * 8 * 25] Q12
    const int16_t* __restrict__ w_sh_q,       // [num_heads * 8 * 25] Q12
    const int16_t* __restrict__ w_sh_out,     // [d_model] Q10
    int16_t* __restrict__ saved_kq_sh,        // [B * T * num_heads * 16] (nullable: 8k + 8q)
    int16_t* __restrict__ saved_sh_basis,     // [B * T * 25] (nullable)
    int16_t* __restrict__ saved_hmem,         // [B * T * d_model * 8] (nullable)
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    int b = blockIdx.x;
    int dim = threadIdx.x;
    if (b >= B || dim >= d_model) return;

    __shared__ int64_t sh_red[512];
    __shared__ int32_t sh_s3[4];
    __shared__ int16_t sh_basis[SH_L4_COUNT];
    __shared__ int64_t sh_k[8 * SH_MODES];
    __shared__ int64_t sh_q[8 * SH_MODES];
    __shared__ int64_t sh_dq[4];

    if (dim == 0) {
        sh_s3[0] = Q30_ONE;
        sh_s3[1] = 0;
        sh_s3[2] = 0;
        sh_s3[3] = 0;
    }
    int32_t hmem[SH_MODES] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t c_h1 = 0, c_h2 = 0, c_h3 = 0;
    int64_t wc0 = w_conv[dim];
    int64_t wc1 = w_conv[d_model + dim];
    int64_t wc2 = w_conv[2 * d_model + dim];
    int64_t wc3 = w_conv[3 * d_model + dim];
    __syncthreads();

    int d_head = d_model / num_heads;
    int head = dim / d_head;
    int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    int64_t decay = HEAD_DECAY_Q8_V6[decay_idx];
    int total_modes = num_heads * SH_MODES;

    for (int t = 0; t < T; ++t) {
        size_t tok_idx = static_cast<size_t>(b) * T + t;
        int32_t x_norm = pre_normed[tok_idx * d_model + dim];
        int32_t* c_ptr = carriers + tok_idx * d_model;

        // S^3 rotor projection
        for (int c = 0; c < 4; ++c) {
            sh_red[dim] = static_cast<int64_t>(x_norm) * static_cast<int64_t>(w_rotor[c * d_model + dim]);
            __syncthreads();
            for (int stride = d_model >> 1; stride > 0; stride >>= 1) {
                if (dim < stride) sh_red[dim] += sh_red[dim + stride];
                __syncthreads();
            }
            if (dim == 0) sh_dq[c] = sh_red[0] >> 10;
            __syncthreads();
        }

        if (dim == 0) {
            int64_t dq0 = sh_dq[0] + 4096;
            int64_t dq1 = sh_dq[1];
            int64_t dq2 = sh_dq[2];
            int64_t dq3 = sh_dq[3];
            uint64_t nsq = static_cast<uint64_t>(dq0 * dq0 + dq1 * dq1 + dq2 * dq2 + dq3 * dq3);
            if (nsq < 1ULL) nsq = 1ULL;
            int64_t nrm = static_cast<int64_t>(isqrt_u64_dev(nsq));
            int64_t a2 = clamp_i64((dq0 << 30) / nrm, -Q30_ONE, Q30_ONE);
            int64_t b2 = clamp_i64((dq1 << 30) / nrm, -Q30_ONE, Q30_ONE);
            int64_t c2 = clamp_i64((dq2 << 30) / nrm, -Q30_ONE, Q30_ONE);
            int64_t d2 = clamp_i64((dq3 << 30) / nrm, -Q30_ONE, Q30_ONE);

            int64_t a1 = sh_s3[0], b1 = sh_s3[1], c1 = sh_s3[2], d1 = sh_s3[3];
            int32_t r0 = clamp_i32((a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30, -Q30_ONE, Q30_ONE);
            int32_t r1 = clamp_i32((a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30, -Q30_ONE, Q30_ONE);
            int32_t r2 = clamp_i32((a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30, -Q30_ONE, Q30_ONE);
            int32_t r3 = clamp_i32((a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30, -Q30_ONE, Q30_ONE);
            sh_s3[0] = r0; sh_s3[1] = r1; sh_s3[2] = r2; sh_s3[3] = r3;

            int64_t ra = r0, rb = r1, rc = r2, rd = r3;
            int32_t bx = clamp_i32((2 * (ra * rc + rb * rd)) >> 30, -Q30_ONE, Q30_ONE);
            int32_t by = clamp_i32((2 * (rb * rc - ra * rd)) >> 30, -Q30_ONE, Q30_ONE);
            int32_t bz = clamp_i32((ra * ra + rb * rb - rc * rc - rd * rd) >> 30, -Q30_ONE, Q30_ONE);

            eval_sh_l4_q15(bx, by, bz, sh_basis);
            if (saved_sh_basis != nullptr) {
                for (int j = 0; j < SH_L4_COUNT; ++j) {
                    saved_sh_basis[tok_idx * SH_L4_COUNT + j] = sh_basis[j];
                }
            }
        }
        __syncthreads();

        if (dim < total_modes) {
            int h = dim / SH_MODES;
            int m = dim % SH_MODES;
            int w_off = dim * SH_L4_COUNT;
            int64_t ks = 0, qs = 0;
            for (int j = 0; j < SH_L4_COUNT; ++j) {
                int64_t shj = sh_basis[j];
                ks += static_cast<int64_t>(w_sh_k[w_off + j]) * shj;
                qs += static_cast<int64_t>(w_sh_q[w_off + j]) * shj;
            }
            // UORL v8: no odd-slot u1_sign flip in hmem so Assistant reads User-written memory cleanly!
            // (Rung 1 U(1) speaker isolation is enforced by ExactCliffordObjectStore.)
            int64_t k_raw = (ks >> 19) + static_cast<int64_t>(k_in[tok_idx * total_modes + dim]);
            int64_t q_raw = (qs >> 19) + static_cast<int64_t>(q_in[tok_idx * total_modes + dim]);
            int64_t kv = clamp_i64(k_raw, -256, 256);
            int64_t qv = clamp_i64(q_raw, -256, 256);
            sh_k[dim] = kv;
            sh_q[dim] = qv;
            if (saved_kq_sh != nullptr) {
                saved_kq_sh[(tok_idx * num_heads + h) * (2 * SH_MODES) + m] = static_cast<int16_t>(kv);
                saved_kq_sh[(tok_idx * num_heads + h) * (2 * SH_MODES) + SH_MODES + m] = static_cast<int16_t>(qv);
            }
        }
        __syncthreads();

        // 4-tap causal integer shift-conv + 8-slot content-addressed Q/K/V associative memory update
        int64_t x0 = x_norm;
        int64_t v0 = clamp_i64(static_cast<int64_t>(v_in[tok_idx * d_model + dim]), -2048, 2048);
        int64_t conv_acc = x0 * wc0 + static_cast<int64_t>(c_h1) * wc1
                         + static_cast<int64_t>(c_h2) * wc2 + static_cast<int64_t>(c_h3) * wc3;
        int32_t conv_out = clamp_i32(conv_acc >> 10, -512, 512);
        c_h3 = c_h2;
        c_h2 = c_h1;
        c_h1 = x_norm;

        int64_t acc = 0;
        for (int m = 0; m < SH_MODES; ++m) {
            int64_t kv = sh_k[head * SH_MODES + m];
            int64_t qv = sh_q[head * SH_MODES + m];
            // UORL v8 Bounded Shift-Only Gated Delta-Rule with learned value v0: bit-identical to Rust model.rs!
            // |wr| <= (256 * 2048) >> 6 = 8192 -> 0% clamp saturation guaranteed!
            int64_t decayed = (static_cast<int64_t>(hmem[m]) * decay) >> 8;
            int64_t beta = (kv < 0) ? -kv : kv;
            int64_t wr = (kv * v0) >> 6;
            int64_t next = clamp_i64(((decayed * (256 - beta)) >> 8) + wr, -16384, 16384);
            hmem[m] = static_cast<int32_t>(next);
            if (saved_hmem != nullptr) {
                saved_hmem[(tok_idx * d_model + dim) * SH_MODES + m] = static_cast<int16_t>(next);
            }
            acc += (qv * next) >> 12;
        }
        int32_t mix_out = clamp_i32((acc * static_cast<int64_t>(w_sh_out[dim])) >> 10, -512, 512);
        // UORL v8 Hyperspherical Residual: add bounded ±512 update to x_norm (RMS=256, mean=0) so carrier_rms NEVER drifts!
        c_ptr[dim] = clamp_i32(static_cast<int64_t>(x_norm) + static_cast<int64_t>(conv_out) + static_cast<int64_t>(mix_out), -32767, 32767);
    }
}

/// 3. Exact Centered Q8 RMSNorm + 3-Plane Signed-Magnitude INT4 ({-7..+7}) Bit-Plane Packing.
/// When `overwrite_vecs != 0`, writes `xn` back into `vecs` in-place (for UORL v5 Hyperspherical Residual).
/// Launch: grid=(N, 1, 1), block=(256, 1, 1) (supports arbitrary power-of-2 or multiple-of-64 dim <= 512).
extern "C" __global__ __launch_bounds__(256, 2) void pack_rms_int4_kernel(
    int32_t* vecs,                       // [N * dim] (in-place overwritten with xn when overwrite_vecs != 0)
    uint64_t* __restrict__ act_pos,      // [N * 3 * (dim/64)]
    uint64_t* __restrict__ act_neg,      // [N * 3 * (dim/64)]
    int8_t* __restrict__ act_i8,         // [N * dim] (nullable: exact {-7..+7} for fast backward!)
    int32_t* __restrict__ normed_out,    // [N * dim] (nullable: saved Centered-RMSNorm vector for tangent backward)
    int32_t overwrite_vecs,              // 1 = project vecs onto RMS=256 sphere in-place before experts
    int32_t N,
    int32_t dim
) {
    int n = blockIdx.x;
    if (n >= N) return;

    __shared__ int64_t sh_red[256];
    __shared__ int8_t sh_q[2048];

    int32_t* v_ptr = vecs + static_cast<size_t>(n) * dim;
    int64_t local_sum = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        local_sum += static_cast<int64_t>(v_ptr[i]);
    }
    sh_red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh_red[threadIdx.x] += sh_red[threadIdx.x + stride];
        __syncthreads();
    }
    int64_t mean_val = sh_red[0] / dim;
    __syncthreads();

    int64_t local_sq = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        int64_t xc = static_cast<int64_t>(v_ptr[i]) - mean_val;
        local_sq += xc * xc;
    }
    sh_red[threadIdx.x] = local_sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh_red[threadIdx.x] += sh_red[threadIdx.x + stride];
        __syncthreads();
    }
    int64_t mean_sq = (sh_red[0] / dim) + 64;
    int64_t rms = static_cast<int64_t>(isqrt_u64_dev(static_cast<uint64_t>(mean_sq)));
    if (rms < 1) rms = 1;
    int64_t inv_rms_q24 = (256LL << 16) / rms;

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        int64_t xc = static_cast<int64_t>(v_ptr[i]) - mean_val;
        int32_t xn = clamp_i32((xc * inv_rms_q24) >> 16, -2048, 2047);
        if (normed_out != nullptr) {
            normed_out[static_cast<size_t>(n) * dim + i] = xn;
        }
        if (overwrite_vecs != 0) {
            v_ptr[i] = xn;
        }
        int32_t abs_v = xn < 0 ? -xn : xn;
        int32_t mag = (abs_v * 3 + 128) >> 8;
        if (mag > 7) mag = 7;
        int8_t q = static_cast<int8_t>(xn >= 0 ? mag : -mag);
        sh_q[i] = q;
        if (act_i8 != nullptr) {
            act_i8[static_cast<size_t>(n) * dim + i] = q;
        }
    }
    __syncthreads();

    int wpr = dim >> 6;
    if (threadIdx.x < wpr) {
        int w = threadIdx.x;
        int base = w << 6;
        uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
        uint64_t n0 = 0ULL, n1 = 0ULL, n2 = 0ULL;
        for (int bit = 0; bit < 64; ++bit) {
            int q = sh_q[base + bit];
            if (q > 0) {
                uint64_t mask = 1ULL << bit;
                if (q & 1) p0 |= mask;
                if (q & 2) p1 |= mask;
                if (q & 4) p2 |= mask;
            } else if (q < 0) {
                int mag = -q;
                uint64_t mask = 1ULL << bit;
                if (mag & 1) n0 |= mask;
                if (mag & 2) n1 |= mask;
                if (mag & 4) n2 |= mask;
            }
        }
        size_t off = static_cast<size_t>(n) * ACT_PLANES * wpr;
        act_pos[off + w] = p0;
        act_pos[off + wpr + w] = p1;
        act_pos[off + 2 * wpr + w] = p2;
        act_neg[off + w] = n0;
        act_neg[off + wpr + w] = n1;
        act_neg[off + 2 * wpr + w] = n2;
    }
}

/// 3b. UORL v8 Learned Content-Addressed 2-Bit Ternary H4 Top-2 Router Forward (bit-identical to Rust `route_h4_learned`!)
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void h4_content_router_fwd_kernel(
    const uint64_t* __restrict__ act_pos,      // [N * 3 * wpr_d]
    const uint64_t* __restrict__ act_neg,      // [N * 3 * wpr_d]
    const uint64_t* __restrict__ wg_pos,       // [num_experts * wpr_d]
    const uint64_t* __restrict__ wg_neg,       // [num_experts * wpr_d]
    const int16_t* __restrict__ wg_scale,      // [num_experts]
    const int16_t* __restrict__ router_bias,   // [num_experts]
    uint32_t* __restrict__ out_expert_ids,     // [N * 2]
    int32_t* __restrict__ out_expert_w_q15,    // [N * 2]
    uint32_t* __restrict__ expert_hits,        // [num_experts] (nullable)
    int32_t N,
    int32_t d_model,
    int32_t num_experts
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int wpr_d = d_model >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_scores[256];

    int total_ap = ACT_PLANES * wpr_d;
    if (threadIdx.x < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    __syncthreads();

    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        int base = e * wpr_d;
        int32_t raw = dot_int4_planes(wg_pos + base, wg_neg + base, s_ap, s_an, wpr_d);
        int32_t sc = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(wg_scale[e])) >> 8)
                   + static_cast<int32_t>(router_bias[e]);
        s_scores[e] = sc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int best0 = 0, best1 = 1;
        int32_t s0 = -2147483647 - 1, s1 = -2147483647 - 1;
        for (int e = 0; e < num_experts; ++e) {
            int32_t sc = s_scores[e];
            if (sc > s0) {
                s1 = s0; best1 = best0;
                s0 = sc; best0 = e;
            } else if (sc > s1) {
                s1 = sc; best1 = e;
            }
        }
        if (best0 == best1) best1 = (best0 + 1) % num_experts;
        int64_t diff = clamp_i64(static_cast<int64_t>(s0) - static_cast<int64_t>(s1), 0LL, 1024LL);
        int32_t w0 = 16384 + static_cast<int32_t>((diff * 14336LL) >> 10);
        out_expert_ids[static_cast<size_t>(n) * 2] = static_cast<uint32_t>(best0);
        out_expert_ids[static_cast<size_t>(n) * 2 + 1] = static_cast<uint32_t>(best1);
        out_expert_w_q15[static_cast<size_t>(n) * 2] = w0;
        out_expert_w_q15[static_cast<size_t>(n) * 2 + 1] = Q15_ONE - w0;
        if (expert_hits != nullptr) {
            atomicAdd(&expert_hits[best0], 1U);
            atomicAdd(&expert_hits[best1], 1U);
        }
    }
}

/// 4. Fused Always-On Shared 2-Bit Expert + Top-2 H4 120-Icosian 2-Bit Sparse Experts (3-Plane INT4!)
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void h4_routed_experts_fwd_kernel(
    const uint64_t* __restrict__ act_pos,         // [N * 3 * wpr_d]
    const uint64_t* __restrict__ act_neg,         // [N * 3 * wpr_d]
    const uint32_t* __restrict__ expert_ids,      // [N * 2]
    const int32_t* __restrict__ expert_w_q15,     // [N * 2]
    const uint64_t* __restrict__ shared_up_pos,   // [s_inter * wpr_d]
    const uint64_t* __restrict__ shared_up_neg,   // [s_inter * wpr_d]
    const int16_t* __restrict__ shared_up_scale,  // [s_inter]
    const uint64_t* __restrict__ shared_dn_pos,   // [d_model * wpr_sh]
    const uint64_t* __restrict__ shared_dn_neg,   // [d_model * wpr_sh]
    const int16_t* __restrict__ shared_dn_scale,  // [d_model]
    const uint64_t* __restrict__ up_pos,          // [num_experts * inter * wpr_d]
    const uint64_t* __restrict__ up_neg,          // [num_experts * inter * wpr_d]
    const int16_t* __restrict__ up_scale,         // [num_experts * inter]
    const uint64_t* __restrict__ down_pos,        // [num_experts * d_model * wpr_h]
    const uint64_t* __restrict__ down_neg,        // [num_experts * d_model * wpr_h]
    const int16_t* __restrict__ down_scale,       // [num_experts * d_model]
    int32_t* __restrict__ carriers,               // [N * d_model] (residual updated in-place)
    int32_t* __restrict__ saved_shared_hidden,    // [N * s_inter] (nullable)
    int32_t* __restrict__ saved_hidden,           // [N * 2 * inter] (nullable)
    int32_t N,
    int32_t d_model,
    int32_t s_inter,
    int32_t inter
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int wpr_sh = s_inter >> 6;
    int wpr_h = inter >> 6;

    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_hid[512];
    __shared__ uint64_t s_hp[24];
    __shared__ int32_t s_exp_out[512];

    int total_ap = ACT_PLANES * wpr_d;
    if (threadIdx.x < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_exp_out[i] = 0;
    }
    __syncthreads();

    // 4a. Always-on Shared 2-Bit Expert
    if (s_inter > 0) {
        for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
            int base = r * wpr_d;
            int32_t raw = dot_int4_planes(shared_up_pos + base, shared_up_neg + base, s_ap, s_an, wpr_d);
            int32_t hv = (raw > 0) ? clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_up_scale[r])) >> 6, 0, 4096) : 0;
            s_hid[r] = hv;
            if (saved_shared_hidden != nullptr) {
                saved_shared_hidden[static_cast<size_t>(n) * s_inter + r] = hv;
            }
        }
        __syncthreads();

        if (threadIdx.x < wpr_sh) {
            int w = threadIdx.x;
            int base = w << 6;
            uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
            for (int bit = 0; bit < 64; ++bit) {
                int32_t hv = s_hid[base + bit];
                if (hv > 0) {
                    int32_t mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                    if (mag > 0) {
                        uint64_t mask = 1ULL << bit;
                        if (mag & 1) p0 |= mask;
                        if (mag & 2) p1 |= mask;
                        if (mag & 4) p2 |= mask;
                    }
                }
            }
            s_hp[w] = p0;
            s_hp[wpr_sh + w] = p1;
            s_hp[2 * wpr_sh + w] = p2;
        }
        __syncthreads();

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            int base = i * wpr_sh;
            int32_t raw = dot_uint4_planes(shared_dn_pos + base, shared_dn_neg + base, s_hp, wpr_sh);
            s_exp_out[i] += static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_dn_scale[i])) >> 8);
        }
        __syncthreads();
    }

    // 4b. Top-2 H4 120-Icosian Sparse 2-Bit Experts
    for (int k = 0; k < 2; ++k) {
        uint32_t eid = expert_ids[static_cast<size_t>(n) * 2 + k];
        int64_t w_q15 = expert_w_q15[static_cast<size_t>(n) * 2 + k];

        const uint64_t* eup_p = up_pos + static_cast<size_t>(eid) * inter * wpr_d;
        const uint64_t* eup_n = up_neg + static_cast<size_t>(eid) * inter * wpr_d;
        const int16_t* eup_s = up_scale + static_cast<size_t>(eid) * inter;

        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            int base = r * wpr_d;
            int32_t raw = dot_int4_planes(eup_p + base, eup_n + base, s_ap, s_an, wpr_d);
            int32_t hv = (raw > 0) ? clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(eup_s[r])) >> 6, 0, 4096) : 0;
            s_hid[r] = hv;
            if (saved_hidden != nullptr) {
                saved_hidden[(static_cast<size_t>(n) * 2 + k) * inter + r] = hv;
            }
        }
        __syncthreads();

        if (threadIdx.x < wpr_h) {
            int w = threadIdx.x;
            int base = w << 6;
            uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
            for (int bit = 0; bit < 64; ++bit) {
                int32_t hv = s_hid[base + bit];
                if (hv > 0) {
                    int32_t mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                    if (mag > 0) {
                        uint64_t mask = 1ULL << bit;
                        if (mag & 1) p0 |= mask;
                        if (mag & 2) p1 |= mask;
                        if (mag & 4) p2 |= mask;
                    }
                }
            }
            s_hp[w] = p0;
            s_hp[wpr_h + w] = p1;
            s_hp[2 * wpr_h + w] = p2;
        }
        __syncthreads();

        const uint64_t* edown_p = down_pos + static_cast<size_t>(eid) * d_model * wpr_h;
        const uint64_t* edown_n = down_neg + static_cast<size_t>(eid) * d_model * wpr_h;
        const int16_t* edown_s = down_scale + static_cast<size_t>(eid) * d_model;

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            int base = i * wpr_h;
            int32_t raw = dot_uint4_planes(edown_p + base, edown_n + base, s_hp, wpr_h);
            int64_t scaled = (static_cast<int64_t>(raw) * static_cast<int64_t>(edown_s[i])) >> 8;
            s_exp_out[i] += static_cast<int32_t>((scaled * w_q15) >> 15);
        }
        __syncthreads();
    }

    int32_t* c_ptr = carriers + static_cast<size_t>(n) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        int32_t exp_clamped = clamp_i32(static_cast<int64_t>(s_exp_out[i]), -512, 512);
        c_ptr[i] = clamp_i32(static_cast<int64_t>(c_ptr[i]) + static_cast<int64_t>(exp_clamped), -32767, 32767);
    }
}

/// 5a. Readout Bottleneck Projection Forward: ro_vec[N, ro_dim] = ro_proj(act[N, d_model])
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void ro_proj_fwd_kernel(
    const uint64_t* __restrict__ act_pos,      // [N * 3 * wpr_d]
    const uint64_t* __restrict__ act_neg,      // [N * 3 * wpr_d]
    const uint64_t* __restrict__ ro_pos,       // [ro_dim * wpr_d]
    const uint64_t* __restrict__ ro_neg,       // [ro_dim * wpr_d]
    const int16_t* __restrict__ ro_scale,      // [ro_dim]
    int32_t* __restrict__ ro_vec_out,          // [N * ro_dim]
    int32_t N,
    int32_t d_model,
    int32_t ro_dim
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int wpr_d = d_model >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    int total_ap = ACT_PLANES * wpr_d;
    if (threadIdx.x < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    __syncthreads();

    for (int r = threadIdx.x; r < ro_dim; r += blockDim.x) {
        int base = r * wpr_d;
        int32_t raw = dot_int4_planes(ro_pos + base, ro_neg + base, s_ap, s_an, wpr_d);
        ro_vec_out[static_cast<size_t>(n) * ro_dim + r] =
            clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(ro_scale[r])) >> 8, -4096, 4096);
    }
}

/// 5b. Exact Full-Vocab (4,096) 3-Plane INT4 Readout Forward + Exact Cross-Entropy + d_ro_act (ZERO atomics on weights!)
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void full_readout_fwd_kernel(
    const uint64_t* __restrict__ ro_act_pos,   // [N * 3 * wpr_ro]
    const uint64_t* __restrict__ ro_act_neg,   // [N * 3 * wpr_ro]
    const uint16_t* __restrict__ targets,      // [N]
    const uint8_t* __restrict__ loss_mask,     // [N]
    const uint64_t* __restrict__ voc_pos,      // [vocab * wpr_ro]
    const uint64_t* __restrict__ voc_neg,      // [vocab * wpr_ro]
    const int16_t* __restrict__ voc_scale,     // [vocab]
    const int16_t* __restrict__ voc_bias_q8,   // [vocab]
    float* __restrict__ d_logits_out,          // [N * vocab] (nullable in eval mode)
    float* __restrict__ d_ro_act_out,          // [N * ro_dim] (nullable in eval mode)
    uint32_t* __restrict__ out_pred_tok,       // [N]
    float* __restrict__ accum_loss,            // [3]: [0]=nll, [1]=count, [2]=top1_hits (nullable)
    float* __restrict__ tok_loss_out,          // [N] per-token NLL (nullable; 0 when masked)
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size
) {
    int n = blockIdx.x;
    int tid = threadIdx.x;
    if (n >= N) return;

    int wpr_ro = ro_dim >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    union SharedLogitBuf {
        int32_t i[4096];
        float f[4096];
    };
    __shared__ SharedLogitBuf s_buf;
    __shared__ int32_t s_max_l[256];
    __shared__ uint32_t s_max_id[256];
    __shared__ float s_sum_e[256];

    int total_ap = ACT_PLANES * wpr_ro;
    if (tid < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + tid;
        s_ap[tid] = ro_act_pos[off];
        s_an[tid] = ro_act_neg[off];
    }
    __syncthreads();

    // Score ALL vocab tokens in parallel (16 rows per thread for vocab=4096!)
    int32_t loc_max = -2147483647 - 1;
    uint32_t loc_id = 0;
    for (int v = tid; v < vocab_size; v += 256) {
        int base = v * wpr_ro;
        int32_t raw = dot_int4_planes(voc_pos + base, voc_neg + base, s_ap, s_an, wpr_ro);
        int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                   + static_cast<int32_t>(voc_bias_q8[v]);
        s_buf.i[v] = lg;
        if (lg > loc_max || (lg == loc_max && static_cast<uint32_t>(v) < loc_id)) {
            loc_max = lg;
            loc_id = static_cast<uint32_t>(v);
        }
    }
    s_max_l[tid] = loc_max;
    s_max_id[tid] = loc_id;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int32_t other_l = s_max_l[tid + stride];
            uint32_t other_id = s_max_id[tid + stride];
            if (other_l > s_max_l[tid] || (other_l == s_max_l[tid] && other_id < s_max_id[tid])) {
                s_max_l[tid] = other_l;
                s_max_id[tid] = other_id;
            }
        }
        __syncthreads();
    }

    int32_t max_lg = s_max_l[0];
    uint32_t best_tok = s_max_id[0];
    if (tid == 0 && out_pred_tok != nullptr) {
        out_pred_tok[n] = best_tok;
    }

    bool active = (loss_mask[n] != 0);
    if (!active) {
        if (tok_loss_out != nullptr && tid == 0) {
            tok_loss_out[n] = 0.0f;
        }
        if (d_logits_out != nullptr) {
            float* dl = d_logits_out + static_cast<size_t>(n) * vocab_size;
            for (int v = tid; v < vocab_size; v += 256) dl[v] = 0.0f;
        }
        if (d_ro_act_out != nullptr) {
            for (int j = tid; j < ro_dim; j += 256) {
                d_ro_act_out[static_cast<size_t>(n) * ro_dim + j] = 0.0f;
            }
        }
        return;
    }

    int target_tok = static_cast<int>(targets[n]) % vocab_size;
    float max_f = static_cast<float>(max_lg) * READOUT_LOGIT_SCALE;

    float loc_sum = 0.0f;
    for (int v = tid; v < vocab_size; v += 256) {
        loc_sum += expf(static_cast<float>(s_buf.i[v]) * READOUT_LOGIT_SCALE - max_f);
    }
    s_sum_e[tid] = loc_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum_e[tid] += s_sum_e[tid + stride];
        __syncthreads();
    }
    float inv_sum = 1.0f / fmaxf(s_sum_e[0], 1e-8f);

    if (tid == 0 && (accum_loss != nullptr || tok_loss_out != nullptr)) {
        float p_tgt = expf(static_cast<float>(s_buf.i[target_tok]) * READOUT_LOGIT_SCALE - max_f) * inv_sum;
        float tok_nll = -logf(fmaxf(p_tgt, 1e-7f));
        if (tok_loss_out != nullptr) {
            tok_loss_out[n] = tok_nll;
        }
        if (accum_loss != nullptr) {
            atomicAdd(&accum_loss[0], tok_nll);
            atomicAdd(&accum_loss[1], 1.0f);
            if (static_cast<int>(best_tok) == target_tok) {
                atomicAdd(&accum_loss[2], 1.0f);
            }
        }
    }
    __syncthreads();

    if (d_logits_out == nullptr) return;

    float* dl = d_logits_out + static_cast<size_t>(n) * vocab_size;
    for (int v = tid; v < vocab_size; v += 256) {
        float p = expf(static_cast<float>(s_buf.i[v]) * READOUT_LOGIT_SCALE - max_f) * inv_sum;
        float g = p - (v == target_tok ? 1.0f : 0.0f);
        dl[v] = g;
        float sc = static_cast<float>(voc_scale[v]) * (1.0f / 256.0f) * READOUT_LOGIT_SCALE * 3.0f;
        s_buf.f[v] = g * sc;
    }
    __syncthreads();

    // Exact ZERO-ATOMIC d_ro_act reduction: loops for ro_dim <= 2048!
    if (d_ro_act_out != nullptr) {
        for (int j = tid; j < ro_dim; j += 256) {
            int w = j >> 6;
            int bit = j & 63;
            float acc = 0.0f;
            for (int v = 0; v < vocab_size; ++v) {
                float gsc = s_buf.f[v];
                int base = v * wpr_ro + w;
                int wt = static_cast<int>((voc_pos[base] >> bit) & 1ULL)
                       - static_cast<int>((voc_neg[base] >> bit) & 1ULL);
                if (wt != 0) acc += gsc * static_cast<float>(wt);
            }
            d_ro_act_out[static_cast<size_t>(n) * ro_dim + j] = fminf(fmaxf(acc, -4.0f), 4.0f);
        }
    }
}

/// 5c. Coalesced ZERO-ATOMIC gradient reduction for `vocab_rows` [vocab * ro_dim] & `vocab_bias_q8` [vocab]!
/// Launch: grid=(vocab, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void full_readout_grad_voc_kernel(
    const float* __restrict__ d_logits,    // [N * vocab]
    const int8_t* __restrict__ ro_act_i8,  // [N * ro_dim] in {-7..+7}
    float* __restrict__ grad_voc,          // [vocab * ro_dim]
    float* __restrict__ grad_voc_bias,     // [vocab]
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size
) {
    int v = blockIdx.x;
    if (v >= vocab_size) return;

    for (int j = threadIdx.x; j < ro_dim; j += blockDim.x) {
        float acc = 0.0f;
        float b_acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            float g = d_logits[static_cast<size_t>(n) * vocab_size + v];
            if (g == 0.0f) continue;
            if (j == 0) b_acc += g;
            acc += g * (static_cast<float>(ro_act_i8[static_cast<size_t>(n) * ro_dim + j]) * (1.0f / 3.0f));
        }
        grad_voc[static_cast<size_t>(v) * ro_dim + j] = acc;
        if (j == 0) {
            grad_voc_bias[v] = b_acc;
        }
    }
}

/// 5d. Readout Bottleneck Backward: d_carrier[N, d_model] from d_ro_act[N, ro_dim] (normalized by 1/sqrt(ro_dim)!)
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void ro_proj_bwd_dcarrier_kernel(
    const float* __restrict__ d_ro_act,    // [N * ro_dim]
    const uint64_t* __restrict__ ro_pos,   // [ro_dim * wpr_d]
    const uint64_t* __restrict__ ro_neg,   // [ro_dim * wpr_d]
    const int16_t* __restrict__ ro_scale,  // [ro_dim]
    float* __restrict__ d_carrier_out,     // [N * d_model]
    int32_t N,
    int32_t d_model,
    int32_t ro_dim
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int wpr_d = d_model >> 6;
    __shared__ float s_dro[2048];
    for (int r = threadIdx.x; r < ro_dim; r += blockDim.x) {
        s_dro[r] = d_ro_act[static_cast<size_t>(n) * ro_dim + r]
                 * (static_cast<float>(ro_scale[r]) * (1.0f / 256.0f));
    }
    __syncthreads();

    float inv_sqrt = rsqrtf(static_cast<float>(ro_dim));
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        float acc = 0.0f;
        for (int r = 0; r < ro_dim; ++r) {
            int base = r * wpr_d + w;
            int wt = static_cast<int>((ro_pos[base] >> bit) & 1ULL)
                   - static_cast<int>((ro_neg[base] >> bit) & 1ULL);
            if (wt != 0) acc += s_dro[r] * static_cast<float>(wt);
        }
        d_carrier_out[static_cast<size_t>(n) * d_model + j] = fminf(fmaxf(acc * inv_sqrt, -4.0f), 4.0f);
    }
}

/// 5e. Coalesced ZERO-ATOMIC gradient for `ro_proj` [ro_dim * d_model]
/// Launch: grid=(ro_dim, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void ro_proj_grad_kernel(
    const float* __restrict__ d_ro_act,      // [N * ro_dim]
    const int8_t* __restrict__ act_i8,       // [N * d_model] in {-7..+7}
    float* __restrict__ grad_ro_proj,        // [ro_dim * d_model]
    int32_t N,
    int32_t d_model,
    int32_t ro_dim
) {
    int r = blockIdx.x;
    if (r >= ro_dim) return;
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            float g = d_ro_act[static_cast<size_t>(n) * ro_dim + r];
            if (g == 0.0f) continue;
            acc += g * (static_cast<float>(act_i8[static_cast<size_t>(n) * d_model + j]) * (1.0f / 3.0f));
        }
        grad_ro_proj[static_cast<size_t>(r) * d_model + j] = acc;
    }
}

/// 5f. Exact Centered-RMSNorm Backward Projection (zero DC gradient, zero radial carrier inflation!)
/// Maps g = dL/d(normed) -> dL/d(vecs) = ((g - mean(g)) - dot(g - mean(g), y)/d * y) * clamp(256/rms, 0.25, 2.0)
/// Launch: grid=(N, 1, 1), block=(256, 1, 1) (supports dim <= 512).
extern "C" __global__ __launch_bounds__(256, 2) void centered_rmsnorm_bwd_kernel(
    const int32_t* __restrict__ vecs,   // [N * dim]
    float* __restrict__ d_vec,          // [N * dim] (in-place)
    int32_t N,
    int32_t dim
) {
    int n = blockIdx.x;
    if (n >= N) return;

    __shared__ float s_red[256];
    __shared__ float s_y[2048];
    __shared__ float s_g[2048];

    const int32_t* v_ptr = vecs + static_cast<size_t>(n) * dim;
    float* g_ptr = d_vec + static_cast<size_t>(n) * dim;
    float inv_d = 1.0f / static_cast<float>(dim);

    float loc_v = 0.0f;
    float loc_g = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        loc_v += static_cast<float>(v_ptr[i]);
        float gi = g_ptr[i];
        s_g[i] = gi;
        loc_g += gi;
    }
    s_red[threadIdx.x] = loc_v;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float mean_v = s_red[0] * inv_d;
    __syncthreads();

    s_red[threadIdx.x] = loc_g;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float mean_g = s_red[0] * inv_d;
    __syncthreads();

    float loc_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float c = static_cast<float>(v_ptr[i]) - mean_v;
        s_y[i] = c;
        loc_sq += c * c;
    }
    s_red[threadIdx.x] = loc_sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float rms = sqrtf(s_red[0] * inv_d + 64.0f);
    float inv_rms = 1.0f / fmaxf(rms, 1.0f);
    __syncthreads();

    float loc_dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float yi = s_y[i] * inv_rms;
        s_y[i] = yi;
        float gc = s_g[i] - mean_g;
        s_g[i] = gc;
        loc_dot += gc * yi;
    }
    s_red[threadIdx.x] = loc_dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float dot_gy = s_red[0] * inv_d;
    float scale = fminf(fmaxf(256.0f * inv_rms, 0.25f), 2.0f);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float proj = (s_g[i] - dot_gy * s_y[i]) * scale;
        g_ptr[i] = fminf(fmaxf(proj, -4.0f), 4.0f);
    }
}

/// 6a. Shared Expert Backward: properly normalized by 1/sqrt(d) & 1/sqrt(s_inter) (ZERO gradient explosion!)
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void shared_expert_bwd_dcarrier_kernel(
    const int32_t* __restrict__ saved_shared_hidden,
    const uint64_t* __restrict__ shared_up_pos,
    const uint64_t* __restrict__ shared_up_neg,
    const int16_t* __restrict__ shared_up_scale,
    const uint64_t* __restrict__ shared_dn_pos,
    const uint64_t* __restrict__ shared_dn_neg,
    const int16_t* __restrict__ shared_dn_scale,
    const float* __restrict__ d_carrier,
    float* __restrict__ d_shared_hidden,
    float* __restrict__ d_shared_din,
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int wpr_sh = s_inter >> 6;
    float inv_sqrt_d = rsqrtf(static_cast<float>(d_model));
    float inv_sqrt_s = rsqrtf(static_cast<float>(s_inter));

    __shared__ float s_dc[2048];
    __shared__ float s_dhid[512];

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_dc[i] = d_carrier[static_cast<size_t>(n) * d_model + i];
    }
    __syncthreads();

    for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
        int32_t hv = saved_shared_hidden[static_cast<size_t>(n) * s_inter + r];
        float dhr = 0.0f;
        if (hv > 0) {
            int w = r >> 6;
            int bit = r & 63;
            for (int i = 0; i < d_model; ++i) {
                int base = i * wpr_sh + w;
                int wt = static_cast<int>((shared_dn_pos[base] >> bit) & 1ULL)
                       - static_cast<int>((shared_dn_neg[base] >> bit) & 1ULL);
                if (wt != 0) {
                    dhr += s_dc[i] * (static_cast<float>(shared_dn_scale[i]) * (1.0f / 256.0f)) * static_cast<float>(wt);
                }
            }
            dhr *= inv_sqrt_d;
        }
        s_dhid[r] = dhr;
        d_shared_hidden[static_cast<size_t>(n) * s_inter + r] = dhr;
    }
    __syncthreads();

    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        float acc = 0.0f;
        for (int r = 0; r < s_inter; ++r) {
            if (s_dhid[r] == 0.0f) continue;
            int base = r * wpr_d + w;
            int wt = static_cast<int>((shared_up_pos[base] >> bit) & 1ULL)
                   - static_cast<int>((shared_up_neg[base] >> bit) & 1ULL);
            if (wt != 0) {
                acc += s_dhid[r] * (static_cast<float>(shared_up_scale[r]) * (1.0f / 256.0f)) * static_cast<float>(wt);
            }
        }
        d_shared_din[static_cast<size_t>(n) * d_model + j] = acc * inv_sqrt_s;
    }
}

/// 6b. Coalesced zero-atomic gradient for `shared_up` [s_inter * d_model]
extern "C" __global__ __launch_bounds__(256, 2) void shared_expert_grad_up_kernel(
    const float* __restrict__ d_shared_hidden,
    const int8_t* __restrict__ act_i8,
    float* __restrict__ grad_shared_up,
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    int r = blockIdx.x;
    if (r >= s_inter) return;
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            float g = d_shared_hidden[static_cast<size_t>(n) * s_inter + r];
            if (g == 0.0f) continue;
            acc += g * (static_cast<float>(act_i8[static_cast<size_t>(n) * d_model + j]) * (1.0f / 3.0f));
        }
        grad_shared_up[static_cast<size_t>(r) * d_model + j] = acc;
    }
}

/// 6c. Coalesced zero-atomic gradient for `shared_down` [d_model * s_inter]
extern "C" __global__ __launch_bounds__(256, 2) void shared_expert_grad_down_kernel(
    const float* __restrict__ d_carrier,
    const int32_t* __restrict__ saved_shared_hidden,
    float* __restrict__ grad_shared_down,
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    int i = blockIdx.x;
    if (i >= d_model) return;
    for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            int32_t hv = saved_shared_hidden[static_cast<size_t>(n) * s_inter + r];
            if (hv > 0) {
                float hq = fminf(static_cast<float>((hv * 3 + 128) >> 8), 7.0f) * (1.0f / 3.0f);
                acc += d_carrier[static_cast<size_t>(n) * d_model + i] * hq;
            }
        }
        grad_shared_down[static_cast<size_t>(i) * s_inter + r] = acc;
    }
}

/// 7. Normalized STE Backward through Top-2 H4 2-Bit Sparse Experts + Exact Top-2 Router Margin Gradient + Merge Shared Expert d_in
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void h4_routed_experts_bwd_kernel(
    const int8_t* __restrict__ act_i8,
    const int32_t* __restrict__ saved_hidden,
    const uint32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ expert_w_q15,
    const uint64_t* __restrict__ up_pos,
    const uint64_t* __restrict__ up_neg,
    const int16_t* __restrict__ up_scale,
    const uint64_t* __restrict__ down_pos,
    const uint64_t* __restrict__ down_neg,
    const int16_t* __restrict__ down_scale,
    const float* __restrict__ d_shared_din,
    float* __restrict__ d_carrier,
    float* __restrict__ grad_up,
    float* __restrict__ grad_down,
    float* __restrict__ d_gate_diff,
    int32_t N,
    int32_t d_model,
    int32_t inter
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int wpr_h = inter >> 6;
    float inv_sqrt_d = rsqrtf(static_cast<float>(d_model));
    float inv_sqrt_h = rsqrtf(static_cast<float>(inter));

    __shared__ float s_act[512];
    __shared__ float s_dc[512];
    __shared__ float s_dhid[256];
    __shared__ float s_hq[256];
    __shared__ float s_din[512];
    __shared__ float s_rdot[256];

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_act[i] = static_cast<float>(act_i8[static_cast<size_t>(n) * d_model + i]) * (1.0f / 3.0f);
        s_dc[i] = d_carrier[static_cast<size_t>(n) * d_model + i];
        s_din[i] = (d_shared_din != nullptr) ? d_shared_din[static_cast<size_t>(n) * d_model + i] : 0.0f;
    }
    __syncthreads();

    float dot_k0 = 0.0f;
    float dot_k1 = 0.0f;

    for (int k = 0; k < 2; ++k) {
        uint32_t eid = expert_ids[static_cast<size_t>(n) * 2 + k];
        float wf = static_cast<float>(expert_w_q15[static_cast<size_t>(n) * 2 + k]) * (1.0f / 32768.0f);

        const uint64_t* eup_p = up_pos + static_cast<size_t>(eid) * inter * wpr_d;
        const uint64_t* eup_n = up_neg + static_cast<size_t>(eid) * inter * wpr_d;
        const int16_t* eup_s = up_scale + static_cast<size_t>(eid) * inter;
        const uint64_t* edown_p = down_pos + static_cast<size_t>(eid) * d_model * wpr_h;
        const uint64_t* edown_n = down_neg + static_cast<size_t>(eid) * d_model * wpr_h;
        const int16_t* edown_s = down_scale + static_cast<size_t>(eid) * d_model;
        float* g_up = grad_up + static_cast<size_t>(eid) * inter * d_model;
        float* g_down = grad_down + static_cast<size_t>(eid) * d_model * inter;

        float local_rdot = 0.0f;
        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            int32_t hv = saved_hidden[(static_cast<size_t>(n) * 2 + k) * inter + r];
            if (hv <= 0) {
                s_hq[r] = 0.0f;
                s_dhid[r] = 0.0f;
            } else {
                float hq = fminf(static_cast<float>((hv * 3 + 128) >> 8), 7.0f) * (1.0f / 3.0f);
                s_hq[r] = hq;
                float acc = 0.0f;
                int w = r >> 6;
                int bit = r & 63;
                for (int i = 0; i < d_model; ++i) {
                    int base = i * wpr_h + w;
                    int wt = static_cast<int>((edown_p[base] >> bit) & 1ULL)
                           - static_cast<int>((edown_n[base] >> bit) & 1ULL);
                    if (wt != 0) {
                        acc += s_dc[i] * (static_cast<float>(edown_s[i]) * (1.0f / 256.0f)) * static_cast<float>(wt);
                    }
                }
                s_dhid[r] = acc * wf * inv_sqrt_d;
                local_rdot += acc * hq;
            }
        }
        s_rdot[threadIdx.x] = local_rdot;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_rdot[threadIdx.x] += s_rdot[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float dk_val = s_rdot[0] * inv_sqrt_d * inv_sqrt_h;
            if (k == 0) dot_k0 = dk_val; else dot_k1 = dk_val;
        }

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            float g = s_dc[i] * wf;
            if (fabsf(g) > 5e-4f) {
                float* row_gd = g_down + static_cast<size_t>(i) * inter;
                for (int r = 0; r < inter; ++r) {
                    if (s_hq[r] > 0.0f) {
                        atomicAdd(&row_gd[r], g * s_hq[r]);
                    }
                }
            }
        }

        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            float g = s_dhid[r];
            if (fabsf(g) > 5e-4f) {
                float* row_gu = g_up + static_cast<size_t>(r) * d_model;
                for (int j = 0; j < d_model; ++j) {
                    if (s_act[j] != 0.0f) {
                        atomicAdd(&row_gu[j], g * s_act[j]);
                    }
                }
            }
        }

        for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
            int w = j >> 6;
            int bit = j & 63;
            float acc = 0.0f;
            for (int r = 0; r < inter; ++r) {
                if (s_dhid[r] == 0.0f) continue;
                int base = r * wpr_d + w;
                int wt = static_cast<int>((eup_p[base] >> bit) & 1ULL)
                       - static_cast<int>((eup_n[base] >> bit) & 1ULL);
                if (wt != 0) {
                    acc += s_dhid[r] * (static_cast<float>(eup_s[r]) * (1.0f / 256.0f)) * static_cast<float>(wt);
                }
            }
            s_din[j] += acc * inv_sqrt_h;
        }
        __syncthreads();
    }

    if (d_gate_diff != nullptr && threadIdx.x == 0) {
        d_gate_diff[n] = fminf(fmaxf((dot_k0 - dot_k1) * 0.5f, -1.0f), 1.0f);
    }

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        d_carrier[static_cast<size_t>(n) * d_model + i] =
            fminf(fmaxf(s_dc[i] + s_din[i] * 0.25f, -4.0f), 4.0f);
    }
}

/// 7b. Zero-Atomic Deterministic Gradient for UORL v8 Learned Content Router `w_gate` [num_experts x d_model].
/// Launch: grid=(num_experts, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void h4_content_router_grad_kernel(
    const int8_t* __restrict__ act_i8,          // [N * d_model]
    const uint32_t* __restrict__ expert_ids,    // [N * 2]
    const float* __restrict__ d_gate_diff,      // [N]
    float* __restrict__ grad_w_gate,            // [num_experts * d_model]
    int32_t N,
    int32_t d_model,
    int32_t num_experts
) {
    int e = blockIdx.x;
    if (e >= num_experts) return;
    uint32_t eu = static_cast<uint32_t>(e);
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            uint32_t e0 = expert_ids[static_cast<size_t>(n) * 2];
            uint32_t e1 = expert_ids[static_cast<size_t>(n) * 2 + 1];
            if (e0 == eu) {
                float x = static_cast<float>(act_i8[static_cast<size_t>(n) * d_model + j]) * (1.0f / 3.0f);
                acc += d_gate_diff[n] * x;
            } else if (e1 == eu) {
                float x = static_cast<float>(act_i8[static_cast<size_t>(n) * d_model + j]) * (1.0f / 3.0f);
                acc -= d_gate_diff[n] * x;
            }
        }
        grad_w_gate[static_cast<size_t>(e) * d_model + j] = acc;
    }
}

/// 8. Exact Full-Head BPTT Backward through 4-Tap Shift-Conv + 8-Slot Content-Addressed Q/K/V Hopf Associative Memory
/// Uses warp-shuffle reduction across all `d_head` channels to produce exact zero-atomic `d_q_out`, `d_k_out`, & `d_v_out`!
/// Launch: grid=(B, 1, 1), block=(d_model, 1, 1) where d_model <= 512.
extern "C" __global__ __launch_bounds__(512, 2) void hopf_sh_seq_bwd_kernel(
    const int32_t* __restrict__ saved_normed,   // [B * T * d_model]
    const int32_t* __restrict__ saved_v_proj,   // [B * T * d_model] (UORL v8 learned value projection)
    const int16_t* __restrict__ saved_kq_sh,    // [B * T * num_heads * 16]
    const int16_t* __restrict__ saved_sh_basis, // [B * T * 25]
    const int16_t* __restrict__ saved_hmem,     // [B * T * d_model * 8]
    const int16_t* __restrict__ w_conv,         // [4 * d_model] Q10
    const int16_t* __restrict__ w_sh_out,       // [d_model] Q10
    float* __restrict__ d_carrier,              // [B * T * d_model] (in/out)
    float* __restrict__ d_q_out,                // [B * T * num_heads * 8]
    float* __restrict__ d_k_out,                // [B * T * num_heads * 8]
    float* __restrict__ d_v_out,                // [B * T * d_model]
    float* __restrict__ grad_w_conv,            // [4 * d_model]
    float* __restrict__ grad_w_sh_out,          // [d_model]
    float* __restrict__ grad_w_sh_q,            // [num_heads * 8 * 25]
    float* __restrict__ grad_w_sh_k,            // [num_heads * 8 * 25]
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    int b = blockIdx.x;
    int dim = threadIdx.x;
    if (b >= B || dim >= d_model) return;

    __shared__ float sh_dq[16 * SH_MODES];
    __shared__ float sh_dk[16 * SH_MODES];

    int d_head = d_model / num_heads;
    int head = dim / d_head;
    int warp_id = dim >> 5;
    int lane = dim & 31;
    int warps_per_head = d_head >> 5;
    int total_modes = num_heads * SH_MODES;
    float inv_sqrt_dh = rsqrtf(static_cast<float>(d_head));

    int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    int64_t decay_q8 = HEAD_DECAY_Q8_V6[decay_idx];
    float decay_f = static_cast<float>(decay_q8) * (1.0f / 256.0f);
    float wout_f = static_cast<float>(w_sh_out[dim]) * (1.0f / 1024.0f);
    float wc0 = static_cast<float>(w_conv[dim]) * (1.0f / 1024.0f);
    float wc1 = static_cast<float>(w_conv[d_model + dim]) * (1.0f / 1024.0f);
    float wc2 = static_cast<float>(w_conv[2 * d_model + dim]) * (1.0f / 1024.0f);
    float wc3 = static_cast<float>(w_conv[3 * d_model + dim]) * (1.0f / 1024.0f);

    float dhmem[SH_MODES] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float gw_c0 = 0.0f, gw_c1 = 0.0f, gw_c2 = 0.0f, gw_c3 = 0.0f;
    float d_lag1 = 0.0f, d_lag2 = 0.0f, d_lag3 = 0.0f;
    float g_wout_acc = 0.0f;

    for (int t = T - 1; t >= 0; --t) {
        size_t tok_idx = static_cast<size_t>(b) * T + t;
        float val = static_cast<float>(saved_normed[tok_idx * d_model + dim]) * (1.0f / 256.0f);
        float val_v = fminf(fmaxf(static_cast<float>(saved_v_proj[tok_idx * d_model + dim]) * (1.0f / 256.0f), -8.0f), 8.0f);
        const int16_t* kq = saved_kq_sh + (tok_idx * num_heads + head) * (2 * SH_MODES);
        const int16_t* shb = saved_sh_basis + tok_idx * SH_L4_COUNT;
        const int16_t* hm_ptr = saved_hmem + (tok_idx * d_model + dim) * SH_MODES;
        float dc = d_carrier[tok_idx * d_model + dim];

        // 4-tap shift-conv weight gradients + exact lagged input gradient
        gw_c0 += dc * val;
        if (t >= 1) gw_c1 += dc * (static_cast<float>(saved_normed[(tok_idx - 1) * d_model + dim]) * (1.0f / 256.0f));
        if (t >= 2) gw_c2 += dc * (static_cast<float>(saved_normed[(tok_idx - 2) * d_model + dim]) * (1.0f / 256.0f));
        if (t >= 3) gw_c3 += dc * (static_cast<float>(saved_normed[(tok_idx - 3) * d_model + dim]) * (1.0f / 256.0f));

        float d_from_conv = dc * wc0 + d_lag1;
        d_lag1 = d_lag2 + dc * wc1;
        d_lag2 = d_lag3 + dc * wc2;
        d_lag3 = dc * wc3;

        float acc_read = 0.0f;
        float d_val_v = 0.0f;
        #pragma unroll 1
        for (int m = 0; m < SH_MODES; ++m) {
            float km = static_cast<float>(kq[m]) * (1.0f / 256.0f);
            float qm = static_cast<float>(kq[SH_MODES + m]) * (1.0f / 256.0f);
            float hm = static_cast<float>(hm_ptr[m]) * (1.0f / 1024.0f);
            acc_read += qm * hm;

            // Exact UORL v8 Gated Delta-Rule backward: mix_out_f = 0.25 * wout_f * sum_m(qm * hm_t)
            // hm_t = (1 - |km|) * (decay_f * hm_{t-1}) + km * val_v (unit scale 1024 = (256*256)>>6)
            float d_acc = dc * wout_f * 0.25f;
            float d_qm = d_acc * hm;
            dhmem[m] = fminf(fmaxf(dhmem[m] + d_acc * qm, -4.0f), 4.0f);

            float hm_prev = (t > 0)
                ? (static_cast<float>(saved_hmem[((tok_idx - 1) * d_model + dim) * SH_MODES + m]) * (1.0f / 1024.0f))
                : 0.0f;
            float dec_f = decay_f * hm_prev;
            float k_sign = (km > 0.0f) ? 1.0f : ((km < 0.0f) ? -1.0f : 0.0f);
            float d_km = dhmem[m] * (val_v - k_sign * dec_f);
            d_val_v += dhmem[m] * km;
            dhmem[m] *= decay_f * (1.0f - fabsf(km));

            // Warp-level sum across 32 channels (zero global atomics!)
            for (int off = 16; off > 0; off >>= 1) {
                d_qm += __shfl_down_sync(0xFFFFFFFFU, d_qm, off);
                d_km += __shfl_down_sync(0xFFFFFFFFU, d_km, off);
            }
            if (lane == 0) {
                sh_dq[warp_id * SH_MODES + m] = d_qm;
                sh_dk[warp_id * SH_MODES + m] = d_km;
            }
        }
        __syncthreads();

        if (dim < total_modes) {
            int h = dim / SH_MODES;
            int m = dim % SH_MODES;
            float sum_dq = 0.0f;
            float sum_dk = 0.0f;
            for (int w = 0; w < warps_per_head; ++w) {
                sum_dq += sh_dq[(h * warps_per_head + w) * SH_MODES + m];
                sum_dk += sh_dk[(h * warps_per_head + w) * SH_MODES + m];
            }
            float dq_h = fminf(fmaxf(sum_dq * inv_sqrt_dh, -4.0f), 4.0f);
            float dk_h = fminf(fmaxf(sum_dk * inv_sqrt_dh, -4.0f), 4.0f);
            d_q_out[tok_idx * total_modes + dim] = dq_h;
            d_k_out[tok_idx * total_modes + dim] = dk_h;

            int w_off = dim * SH_L4_COUNT;
            #pragma unroll 1
            for (int j = 0; j < SH_L4_COUNT; ++j) {
                float sj = static_cast<float>(shb[j]) * (1.0f / 32768.0f);
                atomicAdd(&grad_w_sh_q[w_off + j], dq_h * sj);
                atomicAdd(&grad_w_sh_k[w_off + j], dk_h * sj);
            }
        }
        __syncthreads();

        g_wout_acc += dc * (0.25f * acc_read);
        d_v_out[tok_idx * d_model + dim] = fminf(fmaxf(d_val_v, -4.0f), 4.0f);
        d_carrier[tok_idx * d_model + dim] = fminf(fmaxf(dc + d_from_conv * 0.5f, -4.0f), 4.0f);
    }

    atomicAdd(&grad_w_conv[dim], gw_c0);
    atomicAdd(&grad_w_conv[d_model + dim], gw_c1);
    atomicAdd(&grad_w_conv[2 * d_model + dim], gw_c2);
    atomicAdd(&grad_w_conv[3 * d_model + dim], gw_c3);
    atomicAdd(&grad_w_sh_out[dim], g_wout_acc);
}

/// ---------------------------------------------------------------------------------------------
/// P1 carrier-gradient fix (all OFF by default; v19/P0 runs never launch these kernels).
///
/// Units (checked against hopf_sh_seq_fwd_kernel): carrier and x_norm are Q8 (256 = 1.0), w_conv and
/// w_sh_out are Q10, q/k are Q8 (clamped to +-256 = +-1.0), hmem is Q10 (wr = (kv*v0)>>6 = 1024*k_f*v_f),
/// so (qv*next)>>12 = 64*q_f*hm_f and mix_out/256 = 0.25*wout_f*sum(q_f*hm_f): the 0.25 factor is exact,
/// and conv_out/256 = sum_k wc_k*x_{t-k}: the conv path enters d_carrier with factor 1.0 (v19 used 0.5).
/// ---------------------------------------------------------------------------------------------

/// 7b. P1 (--carrier-exact-bwd): exact backward of hopf_sh_seq_fwd_kernel's carrier update.
/// Same inputs/outputs as hopf_sh_seq_bwd_kernel (which stays the v19 path), except:
///   (1) the conv path enters d_carrier with factor 1.0 instead of 0.5;
///   (2) zero derivative where a forward clamp saturates, recomputed bit-exactly from the saved buffers:
///       conv_out +-512 and mix_out +-512 (both the d_carrier path and the w_conv / w_sh_out gradients),
///       v0 +-2048 (d_v), and k/q +-256 (d_k / d_q; a saved |k| or |q| of 256 counts as saturated);
///   (3) the w_sh_out gradient uses the integer memory read acc = sum((qv*next)>>12) the forward used;
///   (4) the +-4 clamps on dhmem, d_v, d_q/d_k and d_carrier stay as fuses; when fuse_counts != nullptr,
///       counts of values that exceeded +-4 are added to fuse_counts[slot*4 + {0: dhmem, 1: d_v, 2: d_q/d_k,
///       3: d_carrier}].
/// The 1/sqrt(d_head) on d_q/d_k is kept as in v19 (not an exact factor; see carrier-grad.md).
/// Launch: grid=(B, 1, 1), block=(d_model, 1, 1).
extern "C" __global__ __launch_bounds__(512, 2) void hopf_sh_seq_bwd_exact_kernel(
    const int32_t* __restrict__ saved_normed,   // [B * T * d_model]
    const int32_t* __restrict__ saved_v_proj,   // [B * T * d_model] (v_in before the +-2048 clamp)
    const int16_t* __restrict__ saved_kq_sh,    // [B * T * num_heads * 16]
    const int16_t* __restrict__ saved_sh_basis, // [B * T * 25]
    const int16_t* __restrict__ saved_hmem,     // [B * T * d_model * 8]
    const int16_t* __restrict__ w_conv,         // [4 * d_model] Q10
    const int16_t* __restrict__ w_sh_out,       // [d_model] Q10
    float* __restrict__ d_carrier,              // [B * T * d_model] (in/out)
    float* __restrict__ d_q_out,                // [B * T * num_heads * 8]
    float* __restrict__ d_k_out,                // [B * T * num_heads * 8]
    float* __restrict__ d_v_out,                // [B * T * d_model]
    float* __restrict__ grad_w_conv,            // [4 * d_model]
    float* __restrict__ grad_w_sh_out,          // [d_model]
    float* __restrict__ grad_w_sh_q,            // [num_heads * 8 * 25]
    float* __restrict__ grad_w_sh_k,            // [num_heads * 8 * 25]
    uint32_t* __restrict__ fuse_counts,         // [num_slots * 4] (nullable)
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    int b = blockIdx.x;
    int dim = threadIdx.x;
    if (b >= B || dim >= d_model) return;

    __shared__ float sh_dq[16 * SH_MODES];
    __shared__ float sh_dk[16 * SH_MODES];

    int d_head = d_model / num_heads;
    int head = dim / d_head;
    int warp_id = dim >> 5;
    int lane = dim & 31;
    int warps_per_head = d_head >> 5;
    int total_modes = num_heads * SH_MODES;
    float inv_sqrt_dh = rsqrtf(static_cast<float>(d_head));

    int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    int64_t decay_q8 = HEAD_DECAY_Q8_V6[decay_idx];
    float decay_f = static_cast<float>(decay_q8) * (1.0f / 256.0f);
    const int64_t wc0_i = w_conv[dim];
    const int64_t wc1_i = w_conv[d_model + dim];
    const int64_t wc2_i = w_conv[2 * d_model + dim];
    const int64_t wc3_i = w_conv[3 * d_model + dim];
    const int64_t wout_i = w_sh_out[dim];
    float wout_f = static_cast<float>(wout_i) * (1.0f / 1024.0f);
    float wc0 = static_cast<float>(wc0_i) * (1.0f / 1024.0f);
    float wc1 = static_cast<float>(wc1_i) * (1.0f / 1024.0f);
    float wc2 = static_cast<float>(wc2_i) * (1.0f / 1024.0f);
    float wc3 = static_cast<float>(wc3_i) * (1.0f / 1024.0f);

    float dhmem[SH_MODES] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float gw_c0 = 0.0f, gw_c1 = 0.0f, gw_c2 = 0.0f, gw_c3 = 0.0f;
    float d_lag1 = 0.0f, d_lag2 = 0.0f, d_lag3 = 0.0f;
    float g_wout_acc = 0.0f;
    uint32_t n_fuse_hm = 0, n_fuse_v = 0, n_fuse_qk = 0, n_fuse_dc = 0;

    for (int t = T - 1; t >= 0; --t) {
        size_t tok_idx = static_cast<size_t>(b) * T + t;
        const int64_t x0_i = saved_normed[tok_idx * d_model + dim];
        const int64_t x1_i = (t >= 1) ? static_cast<int64_t>(saved_normed[(tok_idx - 1) * d_model + dim]) : 0;
        const int64_t x2_i = (t >= 2) ? static_cast<int64_t>(saved_normed[(tok_idx - 2) * d_model + dim]) : 0;
        const int64_t x3_i = (t >= 3) ? static_cast<int64_t>(saved_normed[(tok_idx - 3) * d_model + dim]) : 0;
        const int32_t v_raw = saved_v_proj[tok_idx * d_model + dim];
        float val_v = fminf(fmaxf(static_cast<float>(v_raw) * (1.0f / 256.0f), -8.0f), 8.0f);
        const int16_t* kq = saved_kq_sh + (tok_idx * num_heads + head) * (2 * SH_MODES);
        const int16_t* hm_ptr = saved_hmem + (tok_idx * d_model + dim) * SH_MODES;
        float dc = d_carrier[tok_idx * d_model + dim];

        // Forward clamps, recomputed with the forward's integer arithmetic.
        const int64_t conv_raw = (x0_i * wc0_i + x1_i * wc1_i + x2_i * wc2_i + x3_i * wc3_i) >> 10;
        const bool conv_live = (conv_raw >= -512) && (conv_raw <= 512);
        int64_t acc_i = 0;
        for (int m = 0; m < SH_MODES; ++m) {
            acc_i += (static_cast<int64_t>(kq[SH_MODES + m]) * static_cast<int64_t>(hm_ptr[m])) >> 12;
        }
        const int64_t mix_raw = (acc_i * wout_i) >> 10;
        const bool mix_live = (mix_raw >= -512) && (mix_raw <= 512);
        const bool v_live = (v_raw >= -2048) && (v_raw <= 2048);
        const float dcc = conv_live ? dc : 0.0f;   // gradient through conv_out
        const float dcm = mix_live ? dc : 0.0f;    // gradient through mix_out

        // 4-tap shift-conv: weight gradients + lagged input gradient, through conv_out only.
        gw_c0 += dcc * (static_cast<float>(x0_i) * (1.0f / 256.0f));
        gw_c1 += dcc * (static_cast<float>(x1_i) * (1.0f / 256.0f));
        gw_c2 += dcc * (static_cast<float>(x2_i) * (1.0f / 256.0f));
        gw_c3 += dcc * (static_cast<float>(x3_i) * (1.0f / 256.0f));
        float d_from_conv = dcc * wc0 + d_lag1;
        d_lag1 = d_lag2 + dcc * wc1;
        d_lag2 = d_lag3 + dcc * wc2;
        d_lag3 = dcc * wc3;

        float d_val_v = 0.0f;
        #pragma unroll 1
        for (int m = 0; m < SH_MODES; ++m) {
            float km = static_cast<float>(kq[m]) * (1.0f / 256.0f);
            float qm = static_cast<float>(kq[SH_MODES + m]) * (1.0f / 256.0f);
            float hm = static_cast<float>(hm_ptr[m]) * (1.0f / 1024.0f);

            float d_acc = dcm * wout_f * 0.25f;
            float d_qm = d_acc * hm;
            float dh = dhmem[m] + d_acc * qm;
            if (fabsf(dh) > 4.0f) ++n_fuse_hm;
            dhmem[m] = fminf(fmaxf(dh, -4.0f), 4.0f);

            float hm_prev = (t > 0)
                ? (static_cast<float>(saved_hmem[((tok_idx - 1) * d_model + dim) * SH_MODES + m]) * (1.0f / 1024.0f))
                : 0.0f;
            float dec_f = decay_f * hm_prev;
            float k_sign = (km > 0.0f) ? 1.0f : ((km < 0.0f) ? -1.0f : 0.0f);
            float d_km = dhmem[m] * (val_v - k_sign * dec_f);
            d_val_v += dhmem[m] * km;
            dhmem[m] *= decay_f * (1.0f - fabsf(km));

            for (int off = 16; off > 0; off >>= 1) {
                d_qm += __shfl_down_sync(0xFFFFFFFFU, d_qm, off);
                d_km += __shfl_down_sync(0xFFFFFFFFU, d_km, off);
            }
            if (lane == 0) {
                sh_dq[warp_id * SH_MODES + m] = d_qm;
                sh_dk[warp_id * SH_MODES + m] = d_km;
            }
        }
        __syncthreads();

        if (dim < total_modes) {
            int h = dim / SH_MODES;
            int m = dim % SH_MODES;
            float sum_dq = 0.0f;
            float sum_dk = 0.0f;
            for (int w = 0; w < warps_per_head; ++w) {
                sum_dq += sh_dq[(h * warps_per_head + w) * SH_MODES + m];
                sum_dk += sh_dk[(h * warps_per_head + w) * SH_MODES + m];
            }
            const int16_t* kq_h = saved_kq_sh + (tok_idx * num_heads + h) * (2 * SH_MODES);
            const int32_t k_sat = kq_h[m] < 0 ? -kq_h[m] : kq_h[m];
            const int32_t q_sat = kq_h[SH_MODES + m] < 0 ? -kq_h[SH_MODES + m] : kq_h[SH_MODES + m];
            float dq_raw = sum_dq * inv_sqrt_dh;
            float dk_raw = sum_dk * inv_sqrt_dh;
            if (fabsf(dq_raw) > 4.0f) ++n_fuse_qk;
            if (fabsf(dk_raw) > 4.0f) ++n_fuse_qk;
            float dq_h = (q_sat < 256) ? fminf(fmaxf(dq_raw, -4.0f), 4.0f) : 0.0f;
            float dk_h = (k_sat < 256) ? fminf(fmaxf(dk_raw, -4.0f), 4.0f) : 0.0f;
            d_q_out[tok_idx * total_modes + dim] = dq_h;
            d_k_out[tok_idx * total_modes + dim] = dk_h;

            const int16_t* shb = saved_sh_basis + tok_idx * SH_L4_COUNT;
            int w_off = dim * SH_L4_COUNT;
            #pragma unroll 1
            for (int j = 0; j < SH_L4_COUNT; ++j) {
                float sj = static_cast<float>(shb[j]) * (1.0f / 32768.0f);
                atomicAdd(&grad_w_sh_q[w_off + j], dq_h * sj);
                atomicAdd(&grad_w_sh_k[w_off + j], dk_h * sj);
            }
        }
        __syncthreads();

        // d mix_f / d wout_f = acc_i / 256 (the integer read the forward used; = 0.25*sum(q_f*hm_f) without floors)
        g_wout_acc += dcm * (static_cast<float>(acc_i) * (1.0f / 256.0f));
        float dv = v_live ? d_val_v : 0.0f;
        if (fabsf(dv) > 4.0f) ++n_fuse_v;
        d_v_out[tok_idx * d_model + dim] = fminf(fmaxf(dv, -4.0f), 4.0f);
        float dcar = dc + d_from_conv;
        if (fabsf(dcar) > 4.0f) ++n_fuse_dc;
        d_carrier[tok_idx * d_model + dim] = fminf(fmaxf(dcar, -4.0f), 4.0f);
    }

    atomicAdd(&grad_w_conv[dim], gw_c0);
    atomicAdd(&grad_w_conv[d_model + dim], gw_c1);
    atomicAdd(&grad_w_conv[2 * d_model + dim], gw_c2);
    atomicAdd(&grad_w_conv[3 * d_model + dim], gw_c3);
    atomicAdd(&grad_w_sh_out[dim], g_wout_acc);
    if (fuse_counts != nullptr) {
        uint32_t* fc = fuse_counts + slot * 4;
        if (n_fuse_hm) atomicAdd(&fc[0], n_fuse_hm);
        if (n_fuse_v) atomicAdd(&fc[1], n_fuse_v);
        if (n_fuse_qk) atomicAdd(&fc[2], n_fuse_qk);
        if (n_fuse_dc) atomicAdd(&fc[3], n_fuse_dc);
    }
}

/// 7c. P1 diag (read-only): how often hopf_sh_seq_fwd_kernel's clamps saturate, recomputed from the saved
/// forward buffers. Adds to counts[slot*HOPF_CLAMP_STATS + i]:
///   0: conv_out outside +-512   1: mix_out outside +-512   2: v_in outside +-2048
///   3: |k| == 256 (saturated)   4: |q| == 256 (saturated)  5: x_norm at the +-2048 pack clamp
/// Elements: 0-2, 5 over B*T*d_model; 3-4 over B*T*num_heads*8.
/// Launch: grid=(B, 1, 1), block=(d_model, 1, 1).
static constexpr int HOPF_CLAMP_STATS = 6;
extern "C" __global__ __launch_bounds__(512, 2) void hopf_clamp_stats_kernel(
    const int32_t* __restrict__ saved_normed,   // [B * T * d_model]
    const int32_t* __restrict__ saved_v_proj,   // [B * T * d_model]
    const int16_t* __restrict__ saved_kq_sh,    // [B * T * num_heads * 16]
    const void* __restrict__ saved_hmem,        // [B * T * d_model * 8] int16 (read_mode 0|1) or int32 (read_mode 2)
    const int16_t* __restrict__ w_conv,         // [4 * d_model] Q10
    const int16_t* __restrict__ w_sh_out,       // [d_model] Q10
    unsigned long long* __restrict__ counts,    // [num_slots * HOPF_CLAMP_STATS]
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    int32_t read_mode                           // 0 = v10 read (per-mode >> 12); 1 = QKN read (sum, then >> 10); 2 = Q18 (sum, then >> 18); 3 = Q18 with d_k 16
) {
    const int MD = (read_mode >= 3) ? 16 : SH_MODES;  // modes per head (V11-B+: 16)
    const bool rq18 = (read_mode >= 2);
    const bool coalesced_hm = (read_mode == 4);
    int b = blockIdx.x;
    int dim = threadIdx.x;
    if (b >= B || dim >= d_model) return;
    int d_head = d_model / num_heads;
    int head = dim / d_head;
    int total_modes = num_heads * MD;
    const int64_t wc0_i = w_conv[dim];
    const int64_t wc1_i = w_conv[d_model + dim];
    const int64_t wc2_i = w_conv[2 * d_model + dim];
    const int64_t wc3_i = w_conv[3 * d_model + dim];
    const int64_t wout_i = w_sh_out[dim];
    unsigned long long c[HOPF_CLAMP_STATS] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    int64_t h1 = 0, h2 = 0, h3 = 0;
    for (int t = 0; t < T; ++t) {
        size_t tok_idx = static_cast<size_t>(b) * T + t;
        int64_t x0 = saved_normed[tok_idx * d_model + dim];
        int64_t conv_raw = (x0 * wc0_i + h1 * wc1_i + h2 * wc2_i + h3 * wc3_i) >> 10;
        h3 = h2;
        h2 = h1;
        h1 = x0;
        if (conv_raw > 512 || conv_raw < -512) ++c[0];
        const int16_t* kq = saved_kq_sh + (tok_idx * num_heads + head) * (2 * MD);
        const size_t hm_base = coalesced_hm ? ((tok_idx * num_heads + head) * MD) * d_head + (dim - head * d_head)
                                            : (tok_idx * d_model + dim) * MD;
        const size_t hm_stride = coalesced_hm ? d_head : 1;
        int64_t acc = 0;
        for (int m = 0; m < MD; ++m) {
            int64_t p = static_cast<int64_t>(kq[MD + m]) * hm_load(saved_hmem, hm_base + m * hm_stride, rq18);
            acc += read_mode ? p : (p >> 12);
        }
        if (read_mode) acc >>= (rq18) ? 18 : 10;
        int64_t mix_raw = (acc * wout_i) >> 10;
        if (mix_raw > 512 || mix_raw < -512) ++c[1];
        int32_t v = saved_v_proj[tok_idx * d_model + dim];
        if (v > 2048 || v < -2048) ++c[2];
        if (x0 >= 2047 || x0 <= -2048) ++c[5];
        if (dim < total_modes) {
            int h = dim / MD;
            int m = dim % MD;
            const int16_t* kq_h = saved_kq_sh + (tok_idx * num_heads + h) * (2 * MD);
            if (kq_h[m] >= 256 || kq_h[m] <= -256) ++c[3];
            if (kq_h[MD + m] >= 256 || kq_h[MD + m] <= -256) ++c[4];
        }
    }
    unsigned long long* out = counts + slot * HOPF_CLAMP_STATS;
    for (int i = 0; i < HOPF_CLAMP_STATS; ++i) {
        if (c[i]) atomicAdd(&out[i], c[i]);
    }
}

/// 3c. P1 (--norm-true-scale, and diag steps): stores, per row, the centered RMS that pack_rms_int4_kernel
/// divides by (same integer math: truncating mean, +64, isqrt), before the pack overwrites the row or the
/// next kernel replaces it. Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void row_rms_q8_kernel(
    const int32_t* __restrict__ vecs,   // [N * dim]
    float* __restrict__ out_rms,        // [N]
    int32_t N,
    int32_t dim
) {
    int n = blockIdx.x;
    if (n >= N) return;
    __shared__ int64_t sh_red[256];
    const int32_t* v_ptr = vecs + static_cast<size_t>(n) * dim;
    int64_t local_sum = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) local_sum += static_cast<int64_t>(v_ptr[i]);
    sh_red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh_red[threadIdx.x] += sh_red[threadIdx.x + stride];
        __syncthreads();
    }
    int64_t mean_val = sh_red[0] / dim;
    __syncthreads();
    int64_t local_sq = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        int64_t xc = static_cast<int64_t>(v_ptr[i]) - mean_val;
        local_sq += xc * xc;
    }
    sh_red[threadIdx.x] = local_sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh_red[threadIdx.x] += sh_red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int64_t mean_sq = (sh_red[0] / dim) + 64;
        int64_t rms = static_cast<int64_t>(isqrt_u64_dev(static_cast<uint64_t>(mean_sq)));
        if (rms < 1) rms = 1;
        out_rms[n] = static_cast<float>(rms);
    }
}

/// 5b. P1 (--norm-true-scale): centered_rmsnorm_bwd_kernel with the exact Jacobian scale 256 / rms(input).
/// v19 passes the normed OUTPUT as `vecs` (the input was overwritten), so its scale 256/rms(vecs) is ~1 for
/// every norm whatever the input RMS. Here the direction still comes from `vecs` (same as the input's), and
/// the scale from in_rms (row_rms_q8_kernel on the input). The scale is fused to [1/16, 16]; the output keeps
/// the v19 +-4 clamp. Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void centered_rmsnorm_bwd_inscale_kernel(
    const int32_t* __restrict__ vecs,   // [N * dim] (normed output or input: only its direction is used)
    const float* __restrict__ in_rms,   // [N] centered RMS of the norm's input (Q8 units)
    float* __restrict__ d_vec,          // [N * dim] (in-place)
    int32_t N,
    int32_t dim
) {
    int n = blockIdx.x;
    if (n >= N) return;

    __shared__ float s_red[256];
    __shared__ float s_y[2048];
    __shared__ float s_g[2048];

    const int32_t* v_ptr = vecs + static_cast<size_t>(n) * dim;
    float* g_ptr = d_vec + static_cast<size_t>(n) * dim;
    float inv_d = 1.0f / static_cast<float>(dim);

    float loc_v = 0.0f;
    float loc_g = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        loc_v += static_cast<float>(v_ptr[i]);
        float gi = g_ptr[i];
        s_g[i] = gi;
        loc_g += gi;
    }
    s_red[threadIdx.x] = loc_v;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float mean_v = s_red[0] * inv_d;
    __syncthreads();

    s_red[threadIdx.x] = loc_g;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float mean_g = s_red[0] * inv_d;
    __syncthreads();

    float loc_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float c = static_cast<float>(v_ptr[i]) - mean_v;
        s_y[i] = c;
        loc_sq += c * c;
    }
    s_red[threadIdx.x] = loc_sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float rms = sqrtf(s_red[0] * inv_d + 64.0f);
    float inv_rms = 1.0f / fmaxf(rms, 1.0f);
    __syncthreads();

    float loc_dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float yi = s_y[i] * inv_rms;
        s_y[i] = yi;
        float gc = s_g[i] - mean_g;
        s_g[i] = gc;
        loc_dot += gc * yi;
    }
    s_red[threadIdx.x] = loc_dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float dot_gy = s_red[0] * inv_d;
    float scale = fminf(fmaxf(256.0f / fmaxf(in_rms[n], 1.0f), 0.0625f), 16.0f);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float proj = (s_g[i] - dot_gy * s_y[i]) * scale;
        g_ptr[i] = fminf(fmaxf(proj, -4.0f), 4.0f);
    }
}

/// 8b. Fused Backward through 2-Bit Ternary W_q & W_k into d_carrier (adds 0.25 * (W_q^T dq + W_k^T dk) / sqrt(qk_dim))
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void qk_proj_bwd_add_dcarrier_kernel(
    const float* __restrict__ d_q,          // [N * qk_dim]
    const float* __restrict__ d_k,          // [N * qk_dim]
    const uint64_t* __restrict__ wq_pos,    // [qk_dim * wpr_d]
    const uint64_t* __restrict__ wq_neg,    // [qk_dim * wpr_d]
    const int16_t* __restrict__ wq_scale,   // [qk_dim]
    const uint64_t* __restrict__ wk_pos,    // [qk_dim * wpr_d]
    const uint64_t* __restrict__ wk_neg,    // [qk_dim * wpr_d]
    const int16_t* __restrict__ wk_scale,   // [qk_dim]
    float* __restrict__ d_carrier,          // [N * d_model] (in/out)
    int32_t N,
    int32_t d_model,
    int32_t qk_dim
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int wpr_d = d_model >> 6;
    __shared__ float s_dq[512];
    __shared__ float s_dk[512];
    for (int r = threadIdx.x; r < qk_dim; r += blockDim.x) {
        s_dq[r] = d_q[static_cast<size_t>(n) * qk_dim + r]
                * (static_cast<float>(wq_scale[r]) * (1.0f / 256.0f));
        s_dk[r] = d_k[static_cast<size_t>(n) * qk_dim + r]
                * (static_cast<float>(wk_scale[r]) * (1.0f / 256.0f));
    }
    __syncthreads();

    float inv_sqrt = rsqrtf(static_cast<float>(qk_dim));
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        float acc = 0.0f;
        for (int r = 0; r < qk_dim; ++r) {
            int base = r * wpr_d + w;
            int wt_q = static_cast<int>((wq_pos[base] >> bit) & 1ULL)
                     - static_cast<int>((wq_neg[base] >> bit) & 1ULL);
            int wt_k = static_cast<int>((wk_pos[base] >> bit) & 1ULL)
                     - static_cast<int>((wk_neg[base] >> bit) & 1ULL);
            if (wt_q != 0) acc += s_dq[r] * static_cast<float>(wt_q);
            if (wt_k != 0) acc += s_dk[r] * static_cast<float>(wt_k);
        }
        size_t idx = static_cast<size_t>(n) * d_model + j;
        d_carrier[idx] = fminf(fmaxf(d_carrier[idx] + acc * inv_sqrt * 0.25f, -4.0f), 4.0f);
    }
}

/// 8c. UORL v8 Backward through 2-Bit Ternary W_v into d_carrier (adds 0.5 * (W_v^T d_v) / sqrt(d_model))
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void v_proj_bwd_add_dcarrier_kernel(
    const float* __restrict__ d_v,          // [N * d_model]
    const uint64_t* __restrict__ wv_pos,    // [d_model * wpr_d]
    const uint64_t* __restrict__ wv_neg,    // [d_model * wpr_d]
    const int16_t* __restrict__ wv_scale,   // [d_model]
    float* __restrict__ d_carrier,          // [N * d_model] (in/out)
    int32_t N,
    int32_t d_model
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int wpr_d = d_model >> 6;
    __shared__ float s_dv[2048];
    for (int r = threadIdx.x; r < d_model; r += blockDim.x) {
        s_dv[r] = d_v[static_cast<size_t>(n) * d_model + r]
                * (static_cast<float>(wv_scale[r]) * (1.0f / 256.0f));
    }
    __syncthreads();

    float inv_sqrt_d = rsqrtf(static_cast<float>(d_model));
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        float acc = 0.0f;
        for (int r = 0; r < d_model; ++r) {
            int base = r * wpr_d + w;
            int wt = static_cast<int>((wv_pos[base] >> bit) & 1ULL)
                   - static_cast<int>((wv_neg[base] >> bit) & 1ULL);
            if (wt != 0) acc += s_dv[r] * static_cast<float>(wt);
        }
        size_t idx = static_cast<size_t>(n) * d_model + j;
        d_carrier[idx] = fminf(fmaxf(d_carrier[idx] + acc * inv_sqrt_d * 0.5f, -4.0f), 4.0f);
    }
}

/// 9. Sparse-Safe AdamW + AbsMean Per-Row 2-Bit (pos, neg) + row_scale_q15 Commit (gamma * 512).
/// Skips unvisited rows (zero gradient) so inactive experts never decay!
extern "C" __global__ __launch_bounds__(256, 2) void adamw_ste_commit_2bit_kernel(
    float* __restrict__ shadow,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grad,
    uint64_t* __restrict__ w_pos,
    uint64_t* __restrict__ w_neg,
    int16_t* __restrict__ row_scale,
    int32_t rows,
    int32_t cols,
    float lr,
    float inv_tokens,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    int32_t max_row_scale
) {
    int r = blockIdx.x;
    if (r >= rows) return;

    __shared__ float s_red[256];
    float* s_row = shadow + static_cast<size_t>(r) * cols;
    float* m_row = m_buf + static_cast<size_t>(r) * cols;
    float* v_row = v_buf + static_cast<size_t>(r) * cols;
    const float* g_row = grad + static_cast<size_t>(r) * cols;

    float local_g = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_g += fabsf(g_row[c]);
    }
    s_red[threadIdx.x] = local_g;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    if (s_red[0] == 0.0f) return;

    float max_w = fminf(4.0f, static_cast<float>(max_row_scale) / 256.0f);
    float local_abs = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float g = fminf(fmaxf(g_row[c] * inv_tokens, -2.0f), 2.0f);
        float m = 0.9f * m_row[c] + 0.1f * g;
        float v = 0.999f * v_row[c] + 0.001f * g * g;
        m_row[c] = m;
        v_row[c] = v;
        float step = (m * bc1_inv) / (sqrtf(v * bc2_inv) + 1e-6f);
        float w = s_row[c] * (1.0f - lr * weight_decay) - lr * step;
        w = fminf(fmaxf(w, -max_w), max_w);
        s_row[c] = w;
        local_abs += fabsf(w);
    }
    s_red[threadIdx.x] = local_abs;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }

    float gamma = fmaxf(s_red[0] / static_cast<float>(cols), 1e-4f);
    float half_g = 0.5f * gamma;

    if (threadIdx.x == 0) {
        int32_t sc_q15 = static_cast<int32_t>(lrintf(gamma * 512.0f));
        row_scale[r] = static_cast<int16_t>(clamp_i32(sc_q15, 16, max_row_scale));
    }

    int wpr = cols >> 6;
    if (threadIdx.x < wpr) {
        uint64_t p = 0ULL;
        uint64_t ng = 0ULL;
        int base = threadIdx.x << 6;
        for (int bit = 0; bit < 64; ++bit) {
            float w = s_row[base + bit];
            if (w >= half_g) p |= (1ULL << bit);
            else if (w <= -half_g) ng |= (1ULL << bit);
        }
        w_pos[static_cast<size_t>(r) * wpr + threadIdx.x] = p;
        w_neg[static_cast<size_t>(r) * wpr + threadIdx.x] = ng;
    }
}

/// 10. Embedding gradient scatter
extern "C" __global__ __launch_bounds__(256, 2) void embed_bwd_scatter_kernel(
    const uint16_t* __restrict__ tokens,
    const float* __restrict__ d_carrier,
    float* __restrict__ grad_embed,
    int32_t N,
    int32_t d_model,
    int32_t vocab_size
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = static_cast<int>(tokens[n]) % vocab_size;
    float* g_dst = grad_embed + static_cast<size_t>(tid) * d_model;
    const float* dc = d_carrier + static_cast<size_t>(n) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        atomicAdd(&g_dst[i], dc[i]);
    }
}

/// 11. Sparse-Safe AdamW + Exact i16 Commit (embeddings, biases, w_conv, w_sh_out, w_sh_q, w_sh_k)
extern "C" __global__ __launch_bounds__(256, 2) void adamw_commit_i16_kernel(
    float* __restrict__ shadow,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grad,
    int16_t* __restrict__ out_i16,
    int32_t len,
    float lr,
    float inv_tokens,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    float scale_to_i16,
    int32_t max_abs_i16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;
    float raw_g = grad[idx];
    if (raw_g == 0.0f) return;
    float g = fminf(fmaxf(raw_g * inv_tokens, -2.0f), 2.0f);
    float m = 0.9f * m_buf[idx] + 0.1f * g;
    float v = 0.999f * v_buf[idx] + 0.001f * g * g;
    m_buf[idx] = m;
    v_buf[idx] = v;
    float step = (m * bc1_inv) / (sqrtf(v * bc2_inv) + 1e-6f);
    float w = shadow[idx] * (1.0f - lr * weight_decay) - lr * step;
    float max_f = static_cast<float>(max_abs_i16) / scale_to_i16;
    w = fminf(fmaxf(w, -max_f), max_f);
    shadow[idx] = w;
    int32_t q = static_cast<int32_t>(lrintf(w * scale_to_i16));
    out_i16[idx] = static_cast<int16_t>(clamp_i32(q, -max_abs_i16, max_abs_i16));
}

// P0: deterministic per-CTA partial sums of (g*scale)^2 for the global gradient-norm clip.
// partial[slot * gridDim.x + blockIdx.x] receives this CTA's sum; the host adds them in order.
extern "C" __global__ __launch_bounds__(256) void grad_sumsq_partial_kernel(
    const float* __restrict__ g,
    int32_t n,
    float scale,
    float* __restrict__ partial,
    int32_t slot
) {
    __shared__ float s_red[256];
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = g[i] * scale;
        acc += v * v;
    }
    s_red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st) s_red[threadIdx.x] += s_red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[static_cast<size_t>(slot) * gridDim.x + blockIdx.x] = s_red[0];
}

/// P0 diagnostics (read-only). Per grid block: max |g*scale| and the count of |g*scale| > thresh.
/// Launch: grid=(NORM_GRID,1,1), block=(256,1,1). Writes pmax/pcnt[slot*gridDim.x + blockIdx.x].
extern "C" __global__ __launch_bounds__(256) void grad_absmax_partial_kernel(
    const float* __restrict__ g,
    int32_t n,
    float scale,
    float thresh,
    float* __restrict__ pmax,
    uint32_t* __restrict__ pcnt,
    int32_t slot
) {
    __shared__ float s_max[256];
    __shared__ uint32_t s_cnt[256];
    float m = 0.0f;
    uint32_t c = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float a = fabsf(g[i] * scale);
        m = fmaxf(m, a);
        if (a > thresh) c++;
    }
    s_max[threadIdx.x] = m;
    s_cnt[threadIdx.x] = c;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + st]);
            s_cnt[threadIdx.x] += s_cnt[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        size_t o = static_cast<size_t>(slot) * gridDim.x + blockIdx.x;
        pmax[o] = s_max[0];
        pcnt[o] = s_cnt[0];
    }
}

/// P0 diagnostics (read-only). Recomputes the router scores of h4_content_router_fwd_kernel
/// (content = (dot * wg_scale) >> 8, score = content + router_bias) and accumulates:
/// stats[0] max |content|, stats[1] max |score|, stats[2] max per-token content range
/// (max_e content - min_e content), stats[3] sum of per-token content ranges,
/// stats[4] tokens whose content range exceeds 1024 (the full +-512 bias swing).
/// Launch: grid=(N,1,1), block=(256,1,1); num_experts <= 256.
extern "C" __global__ __launch_bounds__(256, 2) void router_score_stats_kernel(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const uint64_t* __restrict__ wg_pos,
    const uint64_t* __restrict__ wg_neg,
    const int16_t* __restrict__ wg_scale,
    const int16_t* __restrict__ router_bias,
    int32_t N,
    int32_t d_model,
    int32_t num_experts,
    unsigned long long* __restrict__ stats
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int wpr_d = d_model >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_c[256];
    __shared__ int32_t s_s[256];
    int total_ap = ACT_PLANES * wpr_d;
    if (threadIdx.x < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        int base = e * wpr_d;
        int32_t raw = dot_int4_planes(wg_pos + base, wg_neg + base, s_ap, s_an, wpr_d);
        int32_t c = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(wg_scale[e])) >> 8);
        s_c[e] = c;
        s_s[e] = c + static_cast<int32_t>(router_bias[e]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int64_t cmax = -(1LL << 62), cmin = (1LL << 62), amax = 0, smax = 0;
        for (int e = 0; e < num_experts; ++e) {
            int64_t c = s_c[e];
            int64_t s = s_s[e];
            if (c > cmax) cmax = c;
            if (c < cmin) cmin = c;
            if ((c < 0 ? -c : c) > amax) amax = (c < 0 ? -c : c);
            if ((s < 0 ? -s : s) > smax) smax = (s < 0 ? -s : s);
        }
        unsigned long long range = static_cast<unsigned long long>(cmax - cmin);
        atomicMax(&stats[0], static_cast<unsigned long long>(amax));
        atomicMax(&stats[1], static_cast<unsigned long long>(smax));
        atomicMax(&stats[2], range);
        atomicAdd(&stats[3], range);
        if (range > 1024ULL) atomicAdd(&stats[4], 1ULL);
    }
}

// ============================================================================
// Rule 4 weight-code bake-off (training-only, 13 Dec 2026).
// Routed-expert up/down weights only. These kernels read a dequantized f32 copy of the group-64 STE
// code from `weight_codes_ste.cuh` in place of the ternary bit-planes: code 1 = E8 2-level share-half
// (2.75 bpw), code 2 = Hopf 2I 1-level (3.00 bpw). Every other matrix stays ternary in every arm.
// The ternary kernels above are untouched. Units match the ternary path: a ternary weight is
// w_t * gamma with row_scale = gamma * 512, so up: (raw * scale) >> 6 = floor(8 * sum(a * w)),
// down: (raw * scale) >> 8 = floor(2 * sum(h * w)), and scale / 256 = 2 * gamma in the backward.
// ============================================================================
#include "weight_codes_ste.cuh"

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/// Same parameters as h4_routed_experts_fwd_kernel plus up_deq / down_deq at the end; the routed
/// ternary pointers are ignored. Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void h4_routed_experts_fwd_deq_kernel(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const uint32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ expert_w_q15,
    const uint64_t* __restrict__ shared_up_pos,
    const uint64_t* __restrict__ shared_up_neg,
    const int16_t* __restrict__ shared_up_scale,
    const uint64_t* __restrict__ shared_dn_pos,
    const uint64_t* __restrict__ shared_dn_neg,
    const int16_t* __restrict__ shared_dn_scale,
    const uint64_t* __restrict__ up_pos_unused,
    const uint64_t* __restrict__ up_neg_unused,
    const int16_t* __restrict__ up_scale_unused,
    const uint64_t* __restrict__ down_pos_unused,
    const uint64_t* __restrict__ down_neg_unused,
    const int16_t* __restrict__ down_scale_unused,
    int32_t* __restrict__ carriers,
    int32_t* __restrict__ saved_shared_hidden,
    int32_t* __restrict__ saved_hidden,
    int32_t N,
    int32_t d_model,
    int32_t s_inter,
    int32_t inter,
    const float* __restrict__ up_deq,             // [num_experts * inter * d_model]
    const float* __restrict__ down_deq            // [num_experts * d_model * inter]
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int wpr_sh = s_inter >> 6;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_hid[512];
    __shared__ uint64_t s_hp[24];
    __shared__ int32_t s_exp_out[512];
    __shared__ float s_a[512];
    __shared__ float s_hq[512];

    int total_ap = ACT_PLANES * wpr_d;
    if (threadIdx.x < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_exp_out[i] = 0;
    }
    __syncthreads();

    // Signed INT4 activation a[j] = sum_p 2^p (pos_p[j] - neg_p[j]), the value dot_int4_planes uses.
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        int a = 0;
        for (int p = 0; p < ACT_PLANES; ++p) {
            a += (static_cast<int>((s_ap[p * wpr_d + w] >> bit) & 1ULL)
                - static_cast<int>((s_an[p * wpr_d + w] >> bit) & 1ULL)) << p;
        }
        s_a[j] = static_cast<float>(a);
    }

    // 4a. Always-on shared 2-bit expert: identical to h4_routed_experts_fwd_kernel.
    if (s_inter > 0) {
        for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
            int base = r * wpr_d;
            int32_t raw = dot_int4_planes(shared_up_pos + base, shared_up_neg + base, s_ap, s_an, wpr_d);
            int32_t hv = (raw > 0) ? clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_up_scale[r])) >> 6, 0, 4096) : 0;
            s_hid[r] = hv;
            if (saved_shared_hidden != nullptr) {
                saved_shared_hidden[static_cast<size_t>(n) * s_inter + r] = hv;
            }
        }
        __syncthreads();

        if (threadIdx.x < wpr_sh) {
            int w = threadIdx.x;
            int base = w << 6;
            uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
            for (int bit = 0; bit < 64; ++bit) {
                int32_t hv = s_hid[base + bit];
                if (hv > 0) {
                    int32_t mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                    if (mag > 0) {
                        uint64_t mask = 1ULL << bit;
                        if (mag & 1) p0 |= mask;
                        if (mag & 2) p1 |= mask;
                        if (mag & 4) p2 |= mask;
                    }
                }
            }
            s_hp[w] = p0;
            s_hp[wpr_sh + w] = p1;
            s_hp[2 * wpr_sh + w] = p2;
        }
        __syncthreads();

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            int base = i * wpr_sh;
            int32_t raw = dot_uint4_planes(shared_dn_pos + base, shared_dn_neg + base, s_hp, wpr_sh);
            s_exp_out[i] += static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_dn_scale[i])) >> 8);
        }
    }
    __syncthreads();

    // 4b. Top-2 routed experts with dequantized code weights (one warp per output row, coalesced).
    for (int k = 0; k < 2; ++k) {
        uint32_t eid = expert_ids[static_cast<size_t>(n) * 2 + k];
        int64_t w_q15 = expert_w_q15[static_cast<size_t>(n) * 2 + k];
        const float* eup = up_deq + static_cast<size_t>(eid) * inter * d_model;
        const float* edn = down_deq + static_cast<size_t>(eid) * d_model * inter;

        for (int r = warp; r < inter; r += nwarps) {
            const float* row = eup + static_cast<size_t>(r) * d_model;
            float acc = 0.0f;
            for (int j = lane; j < d_model; j += 32) acc += s_a[j] * row[j];
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                int32_t hv = 0;
                if (acc > 0.0f) {
                    float h = floorf(acc * 8.0f);
                    hv = (h >= 4096.0f) ? 4096 : static_cast<int32_t>(h);
                }
                s_hid[r] = hv;
                if (saved_hidden != nullptr) {
                    saved_hidden[(static_cast<size_t>(n) * 2 + k) * inter + r] = hv;
                }
            }
        }
        __syncthreads();

        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            int32_t hv = s_hid[r];
            int32_t mag = 0;
            if (hv > 0) {
                mag = (hv * 3 + 128) >> 8;
                if (mag > 7) mag = 7;
            }
            s_hq[r] = static_cast<float>(mag);
        }
        __syncthreads();

        for (int i = warp; i < d_model; i += nwarps) {
            const float* row = edn + static_cast<size_t>(i) * inter;
            float acc = 0.0f;
            for (int r = lane; r < inter; r += 32) acc += s_hq[r] * row[r];
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                int64_t scaled = static_cast<int64_t>(floorf(acc * 2.0f));
                s_exp_out[i] += static_cast<int32_t>((scaled * w_q15) >> 15);
            }
        }
        __syncthreads();
    }

    int32_t* c_ptr = carriers + static_cast<size_t>(n) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        int32_t exp_clamped = clamp_i32(static_cast<int64_t>(s_exp_out[i]), -512, 512);
        c_ptr[i] = clamp_i32(static_cast<int64_t>(c_ptr[i]) + static_cast<int64_t>(exp_clamped), -32767, 32767);
    }
}

/// Exact deq weight in v10 units: deq = G*W~ / 2^19 is an integer over 2^19 with |G*W~| < 2^22,
/// so it is exact in f32 and this recovers G*W~ bit for bit.
__device__ __forceinline__ int64_t e8v10_wint(float deq) {
    return static_cast<int64_t>(__float2int_rn(deq * 524288.0f));
}

__device__ __forceinline__ int64_t warp_sum_i64(int64_t v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

/// UORL v10 routed-expert forward (spec 5.3), integer-exact: acc = sum_c x[c]*G*W~[c] in i64,
/// up = acc > 0 ? min(acc >> 16, 4096) : 0, down: out += ((acc >> 18) * w_q15) >> 15.
/// Reads the code weights through up_deq / down_deq (written by adamw_ste_commit_v10_kernel,
/// exact in f32). Same parameters as h4_routed_experts_fwd_deq_kernel.
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void h4_routed_experts_fwd_e8v10_kernel(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const uint32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ expert_w_q15,
    const uint64_t* __restrict__ shared_up_pos,
    const uint64_t* __restrict__ shared_up_neg,
    const int16_t* __restrict__ shared_up_scale,
    const uint64_t* __restrict__ shared_dn_pos,
    const uint64_t* __restrict__ shared_dn_neg,
    const int16_t* __restrict__ shared_dn_scale,
    const uint64_t* __restrict__ up_pos_unused,
    const uint64_t* __restrict__ up_neg_unused,
    const int16_t* __restrict__ up_scale_unused,
    const uint64_t* __restrict__ down_pos_unused,
    const uint64_t* __restrict__ down_neg_unused,
    const int16_t* __restrict__ down_scale_unused,
    int32_t* __restrict__ carriers,
    int32_t* __restrict__ saved_shared_hidden,
    int32_t* __restrict__ saved_hidden,
    int32_t N,
    int32_t d_model,
    int32_t s_inter,
    int32_t inter,
    const float* __restrict__ up_deq,             // [num_experts * inter * d_model]
    const float* __restrict__ down_deq            // [num_experts * d_model * inter]
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int wpr_sh = s_inter >> 6;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_hid[512];
    __shared__ uint64_t s_hp[24];
    __shared__ int32_t s_exp_out[512];
    __shared__ int32_t s_a[512];
    __shared__ int32_t s_hq[512];

    int total_ap = ACT_PLANES * wpr_d;
    if (threadIdx.x < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_exp_out[i] = 0;
    }
    __syncthreads();

    // Signed INT4 activation a[j] = sum_p 2^p (pos_p[j] - neg_p[j]), the value dot_int4_planes uses.
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        int a = 0;
        for (int p = 0; p < ACT_PLANES; ++p) {
            a += (static_cast<int>((s_ap[p * wpr_d + w] >> bit) & 1ULL)
                - static_cast<int>((s_an[p * wpr_d + w] >> bit) & 1ULL)) << p;
        }
        s_a[j] = a;
    }

    // 4a. Always-on shared 2-bit expert: identical to h4_routed_experts_fwd_kernel.
    if (s_inter > 0) {
        for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
            int base = r * wpr_d;
            int32_t raw = dot_int4_planes(shared_up_pos + base, shared_up_neg + base, s_ap, s_an, wpr_d);
            int32_t hv = (raw > 0) ? clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_up_scale[r])) >> 6, 0, 4096) : 0;
            s_hid[r] = hv;
            if (saved_shared_hidden != nullptr) {
                saved_shared_hidden[static_cast<size_t>(n) * s_inter + r] = hv;
            }
        }
        __syncthreads();

        if (threadIdx.x < wpr_sh) {
            int w = threadIdx.x;
            int base = w << 6;
            uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
            for (int bit = 0; bit < 64; ++bit) {
                int32_t hv = s_hid[base + bit];
                if (hv > 0) {
                    int32_t mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                    if (mag > 0) {
                        uint64_t mask = 1ULL << bit;
                        if (mag & 1) p0 |= mask;
                        if (mag & 2) p1 |= mask;
                        if (mag & 4) p2 |= mask;
                    }
                }
            }
            s_hp[w] = p0;
            s_hp[wpr_sh + w] = p1;
            s_hp[2 * wpr_sh + w] = p2;
        }
        __syncthreads();

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            int base = i * wpr_sh;
            int32_t raw = dot_uint4_planes(shared_dn_pos + base, shared_dn_neg + base, s_hp, wpr_sh);
            s_exp_out[i] += static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_dn_scale[i])) >> 8);
        }
    }
    __syncthreads();

    // 4b. Top-2 routed experts, exact integer accumulation (one warp per output row).
    for (int k = 0; k < 2; ++k) {
        uint32_t eid = expert_ids[static_cast<size_t>(n) * 2 + k];
        int64_t w_q15 = expert_w_q15[static_cast<size_t>(n) * 2 + k];
        const float* eup = up_deq + static_cast<size_t>(eid) * inter * d_model;
        const float* edn = down_deq + static_cast<size_t>(eid) * d_model * inter;

        for (int r = warp; r < inter; r += nwarps) {
            const float* row = eup + static_cast<size_t>(r) * d_model;
            int64_t acc = 0;
            for (int j = lane; j < d_model; j += 32) acc += static_cast<int64_t>(s_a[j]) * e8v10_wint(row[j]);
            acc = warp_sum_i64(acc);
            if (lane == 0) {
                int32_t hv = 0;
                if (acc > 0) {
                    int64_t h = acc >> 16;
                    hv = (h >= 4096) ? 4096 : static_cast<int32_t>(h);
                }
                s_hid[r] = hv;
                if (saved_hidden != nullptr) {
                    saved_hidden[(static_cast<size_t>(n) * 2 + k) * inter + r] = hv;
                }
            }
        }
        __syncthreads();

        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            int32_t hv = s_hid[r];
            int32_t mag = 0;
            if (hv > 0) {
                mag = (hv * 3 + 128) >> 8;
                if (mag > 7) mag = 7;
            }
            s_hq[r] = mag;
        }
        __syncthreads();

        for (int i = warp; i < d_model; i += nwarps) {
            const float* row = edn + static_cast<size_t>(i) * inter;
            int64_t acc = 0;
            for (int r = lane; r < inter; r += 32) acc += static_cast<int64_t>(s_hq[r]) * e8v10_wint(row[r]);
            acc = warp_sum_i64(acc);
            if (lane == 0) {
                int64_t scaled = acc >> 18;
                s_exp_out[i] += static_cast<int32_t>((scaled * w_q15) >> 15);
            }
        }
        __syncthreads();
    }

    int32_t* c_ptr = carriers + static_cast<size_t>(n) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        int32_t exp_clamped = clamp_i32(static_cast<int64_t>(s_exp_out[i]), -512, 512);
        c_ptr[i] = clamp_i32(static_cast<int64_t>(c_ptr[i]) + static_cast<int64_t>(exp_clamped), -32767, 32767);
    }
}

/// Same parameters as h4_routed_experts_bwd_kernel plus up_deq / down_deq at the end; the ternary
/// weight pointers are ignored. Only the two weight reads change (2 * w replaces scale/256 * w_t).
extern "C" __global__ __launch_bounds__(256, 2) void h4_routed_experts_bwd_deq_kernel(
    const int8_t* __restrict__ act_i8,
    const int32_t* __restrict__ saved_hidden,
    const uint32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ expert_w_q15,
    const uint64_t* __restrict__ up_pos_unused,
    const uint64_t* __restrict__ up_neg_unused,
    const int16_t* __restrict__ up_scale_unused,
    const uint64_t* __restrict__ down_pos_unused,
    const uint64_t* __restrict__ down_neg_unused,
    const int16_t* __restrict__ down_scale_unused,
    const float* __restrict__ d_shared_din,
    float* __restrict__ d_carrier,
    float* __restrict__ grad_up,
    float* __restrict__ grad_down,
    float* __restrict__ d_gate_diff,
    int32_t N,
    int32_t d_model,
    int32_t inter,
    const float* __restrict__ up_deq,
    const float* __restrict__ down_deq
) {
    int n = blockIdx.x;
    if (n >= N) return;

    float inv_sqrt_d = rsqrtf(static_cast<float>(d_model));
    float inv_sqrt_h = rsqrtf(static_cast<float>(inter));

    __shared__ float s_act[512];
    __shared__ float s_dc[512];
    __shared__ float s_dhid[256];
    __shared__ float s_hq[256];
    __shared__ float s_din[512];
    __shared__ float s_rdot[256];

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_act[i] = static_cast<float>(act_i8[static_cast<size_t>(n) * d_model + i]) * (1.0f / 3.0f);
        s_dc[i] = d_carrier[static_cast<size_t>(n) * d_model + i];
        s_din[i] = (d_shared_din != nullptr) ? d_shared_din[static_cast<size_t>(n) * d_model + i] : 0.0f;
    }
    __syncthreads();

    float dot_k0 = 0.0f;
    float dot_k1 = 0.0f;

    for (int k = 0; k < 2; ++k) {
        uint32_t eid = expert_ids[static_cast<size_t>(n) * 2 + k];
        float wf = static_cast<float>(expert_w_q15[static_cast<size_t>(n) * 2 + k]) * (1.0f / 32768.0f);

        const float* eup = up_deq + static_cast<size_t>(eid) * inter * d_model;
        const float* edn = down_deq + static_cast<size_t>(eid) * d_model * inter;
        float* g_up = grad_up + static_cast<size_t>(eid) * inter * d_model;
        float* g_down = grad_down + static_cast<size_t>(eid) * d_model * inter;

        float local_rdot = 0.0f;
        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            int32_t hv = saved_hidden[(static_cast<size_t>(n) * 2 + k) * inter + r];
            if (hv <= 0) {
                s_hq[r] = 0.0f;
                s_dhid[r] = 0.0f;
            } else {
                float hq = fminf(static_cast<float>((hv * 3 + 128) >> 8), 7.0f) * (1.0f / 3.0f);
                s_hq[r] = hq;
                float acc = 0.0f;
                for (int i = 0; i < d_model; ++i) {
                    acc += s_dc[i] * 2.0f * edn[static_cast<size_t>(i) * inter + r];
                }
                s_dhid[r] = acc * wf * inv_sqrt_d;
                local_rdot += acc * hq;
            }
        }
        s_rdot[threadIdx.x] = local_rdot;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_rdot[threadIdx.x] += s_rdot[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float dk_val = s_rdot[0] * inv_sqrt_d * inv_sqrt_h;
            if (k == 0) dot_k0 = dk_val; else dot_k1 = dk_val;
        }

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            float g = s_dc[i] * wf;
            if (fabsf(g) > 5e-4f) {
                float* row_gd = g_down + static_cast<size_t>(i) * inter;
                for (int r = 0; r < inter; ++r) {
                    if (s_hq[r] > 0.0f) {
                        atomicAdd(&row_gd[r], g * s_hq[r]);
                    }
                }
            }
        }

        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            float g = s_dhid[r];
            if (fabsf(g) > 5e-4f) {
                float* row_gu = g_up + static_cast<size_t>(r) * d_model;
                for (int j = 0; j < d_model; ++j) {
                    if (s_act[j] != 0.0f) {
                        atomicAdd(&row_gu[j], g * s_act[j]);
                    }
                }
            }
        }

        for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
            float acc = 0.0f;
            for (int r = 0; r < inter; ++r) {
                if (s_dhid[r] == 0.0f) continue;
                acc += s_dhid[r] * 2.0f * eup[static_cast<size_t>(r) * d_model + j];
            }
            s_din[j] += acc * inv_sqrt_h;
        }
        __syncthreads();
    }

    if (d_gate_diff != nullptr && threadIdx.x == 0) {
        d_gate_diff[n] = fminf(fmaxf((dot_k0 - dot_k1) * 0.5f, -1.0f), 1.0f);
    }

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        d_carrier[static_cast<size_t>(n) * d_model + i] =
            fminf(fmaxf(s_dc[i] + s_din[i] * 0.25f, -4.0f), 4.0f);
    }
}

/// AdamW update identical to adamw_ste_commit_2bit_kernel, then the row's 64-weight groups are
/// quantized with the weight code into `deq` (code 1: E8 levels=2 share_half; code 2: Hopf 2I levels=1).
/// init_only != 0 skips the update and only quantizes the current shadow. cols must be a multiple of 64.
/// Launch: grid=(rows, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void adamw_ste_commit_code_kernel(
    float* __restrict__ shadow,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grad,
    float* __restrict__ deq,
    int32_t rows,
    int32_t cols,
    float lr,
    float inv_tokens,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    int32_t max_row_scale,
    int32_t code,
    int32_t init_only
) {
    int r = blockIdx.x;
    if (r >= rows) return;

    __shared__ float s_red[256];
    float* s_row = shadow + static_cast<size_t>(r) * cols;

    if (init_only == 0) {
        float* m_row = m_buf + static_cast<size_t>(r) * cols;
        float* v_row = v_buf + static_cast<size_t>(r) * cols;
        const float* g_row = grad + static_cast<size_t>(r) * cols;

        float local_g = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            local_g += fabsf(g_row[c]);
        }
        s_red[threadIdx.x] = local_g;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
            __syncthreads();
        }
        if (s_red[0] == 0.0f) return;

        float max_w = fminf(4.0f, static_cast<float>(max_row_scale) / 256.0f);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float g = fminf(fmaxf(g_row[c] * inv_tokens, -2.0f), 2.0f);
            float m = 0.9f * m_row[c] + 0.1f * g;
            float v = 0.999f * v_row[c] + 0.001f * g * g;
            m_row[c] = m;
            v_row[c] = v;
            float step = (m * bc1_inv) / (sqrtf(v * bc2_inv) + 1e-6f);
            float w = s_row[c] * (1.0f - lr * weight_decay) - lr * step;
            w = fminf(fmaxf(w, -max_w), max_w);
            s_row[c] = w;
        }
        __syncthreads();
    }

    int ngroups = cols >> 6;
    if (threadIdx.x < ngroups) {
        float w64[64];
        float q64[64];
        const float* src = s_row + threadIdx.x * 64;
        for (int c = 0; c < 64; ++c) w64[c] = src[c];
        if (code == 1) {
            e8_ste_quantize_group64(w64, q64, 2, true);
        } else {
            hopf2i_ste_quantize_group64(w64, q64, 1, false);
        }
        float* dst = deq + static_cast<size_t>(r) * cols + threadIdx.x * 64;
        for (int c = 0; c < 64; ++c) dst[c] = q64[c];
    }
}

// .uor-lut v10: same AdamW step as adamw_ste_commit_code_kernel, always E8 v10, and it
// writes the integer code planes. Group g of row r owns idx_plane[(r*gpr+g)*16 ..+16),
// q_plane[(r*gpr+g)*4 ..+4) and g_plane[r*gpr+g], gpr = cols/64. `code` is accepted for
// launch parity and ignored.
extern "C" __global__ __launch_bounds__(256, 2) void adamw_ste_commit_v10_kernel(
    float* __restrict__ shadow,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grad,
    float* __restrict__ deq,
    int32_t rows,
    int32_t cols,
    float lr,
    float inv_tokens,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    int32_t max_row_scale,
    int32_t code,
    int32_t init_only,
    uint8_t* __restrict__ idx_plane,
    uint8_t* __restrict__ q_plane,
    uint16_t* __restrict__ g_plane,
    int* __restrict__ overflow_count
) {
    int r = blockIdx.x;
    if (r >= rows) return;

    __shared__ float s_red[256];
    float* s_row = shadow + static_cast<size_t>(r) * cols;

    if (init_only == 0) {
        float* m_row = m_buf + static_cast<size_t>(r) * cols;
        float* v_row = v_buf + static_cast<size_t>(r) * cols;
        const float* g_row = grad + static_cast<size_t>(r) * cols;

        float local_g = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            local_g += fabsf(g_row[c]);
        }
        s_red[threadIdx.x] = local_g;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
            __syncthreads();
        }
        if (s_red[0] == 0.0f) return;

        float max_w = fminf(4.0f, static_cast<float>(max_row_scale) / 256.0f);
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float g = fminf(fmaxf(g_row[c] * inv_tokens, -2.0f), 2.0f);
            float m = 0.9f * m_row[c] + 0.1f * g;
            float v = 0.999f * v_row[c] + 0.001f * g * g;
            m_row[c] = m;
            v_row[c] = v;
            float step = (m * bc1_inv) / (sqrtf(v * bc2_inv) + 1e-6f);
            float w = s_row[c] * (1.0f - lr * weight_decay) - lr * step;
            w = fminf(fmaxf(w, -max_w), max_w);
            s_row[c] = w;
        }
        __syncthreads();
    }

    int ngroups = cols >> 6;
    if (threadIdx.x < ngroups) {
        float w64[64];
        float q64[64];
        const float* src = s_row + threadIdx.x * 64;
        for (int c = 0; c < 64; ++c) w64[c] = src[c];
        size_t gidx = static_cast<size_t>(r) * ngroups + threadIdx.x;
        int ovf = 0;
        e8_ste_quantize_group64_v10(
            w64, q64, idx_plane + gidx * 16, q_plane + gidx * 4, g_plane + gidx, &ovf);
        if (ovf) atomicAdd(overflow_count, 1);
        float* dst = deq + static_cast<size_t>(r) * cols + threadIdx.x * 64;
        for (int c = 0; c < 64; ++c) dst[c] = q64[c];
    }
}

// v10 self-test: one thread per 64-weight group i, runs the v10 helper on w[i*64 ..+64).
extern "C" __global__ void e8_v10_selftest_kernel(
    const float* w,
    float* q,
    uint8_t* idx,
    uint8_t* qn,
    uint16_t* g,
    int* ovf,
    int ngroups
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ngroups) return;
    float w64[64];
    float q64[64];
    for (int c = 0; c < 64; ++c) w64[c] = w[static_cast<size_t>(i) * 64 + c];
    int o = 0;
    e8_ste_quantize_group64_v10(w64, q64, idx + static_cast<size_t>(i) * 16,
                                qn + static_cast<size_t>(i) * 4, g + i, &o);
    ovf[i] = o;
    for (int c = 0; c < 64; ++c) q[static_cast<size_t>(i) * 64 + c] = q64[c];
}

// ---------------------------------------------------------------------------------------------
// P2 diagnostics (read-only; launched only on --diag-every steps). They recompute, never write
// model state: the mid-norm input x_norm + conv_out + mix_out split into its parts, and the
// expert output against the mid-norm output.
// ---------------------------------------------------------------------------------------------

/// P2a. Exact split of the mid-norm input. x = x_norm (saved_normed), c = conv_out, m = mix_out, each
/// recomputed exactly as h4 hopf_sh forward does (both clamped to +-512). Adds to sums[slot*7 + i]
/// (int64 in two's complement): 0 sum x^2, 1 sum c^2, 2 sum m^2, 3 sum x*c, 4 sum x*m, 5 sum c*m over
/// B*T*d_model, and 6 the count of elements where the forward's carrier != clamp(x + c + m, +-32767)
/// (must be 0: it checks the recomputation against what the forward wrote).
/// Launch right after hopf_sh forward, before the mid pack overwrites the carrier.
/// Launch: grid=(B, 1, 1), block=(d_model, 1, 1), d_model a multiple of 32.
static constexpr int P2_MIX_SUMS = 7;
extern "C" __global__ __launch_bounds__(512, 2) void p2_mix_diag_kernel(
    const int32_t* __restrict__ carriers,       // [B * T * d_model] forward output of hopf_sh
    const int32_t* __restrict__ saved_normed,   // [B * T * d_model]
    const int16_t* __restrict__ saved_kq_sh,    // [B * T * num_heads * 16]
    const void* __restrict__ saved_hmem,        // [B * T * d_model * 8] int16 (read_mode 0|1) or int32 (read_mode 2)
    const int16_t* __restrict__ w_conv,         // [4 * d_model] Q10
    const int16_t* __restrict__ w_sh_out,       // [d_model] Q10
    unsigned long long* __restrict__ sums,      // [num_slots * P2_MIX_SUMS]
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    int32_t read_mode                           // 0 = v10 read (per-mode >> 12); 1 = QKN read (sum, then >> 10); 2 = Q18 (sum, then >> 18); 3 = Q18 with d_k 16
) {
    const int MD = (read_mode >= 3) ? 16 : SH_MODES;  // modes per head (V11-B+: 16)
    const bool rq18 = (read_mode >= 2);
    const bool coalesced_hm = (read_mode == 4);
    int b = blockIdx.x;
    int dim = threadIdx.x;
    int64_t s[P2_MIX_SUMS] = {0, 0, 0, 0, 0, 0, 0};
    if (b < B && dim < d_model) {
        int d_head = d_model / num_heads;
        int head = dim / d_head;
        const int64_t wc0_i = w_conv[dim];
        const int64_t wc1_i = w_conv[d_model + dim];
        const int64_t wc2_i = w_conv[2 * d_model + dim];
        const int64_t wc3_i = w_conv[3 * d_model + dim];
        const int64_t wout_i = w_sh_out[dim];
        int64_t h1 = 0, h2 = 0, h3 = 0;
        for (int t = 0; t < T; ++t) {
            size_t tok_idx = static_cast<size_t>(b) * T + t;
            int64_t x = saved_normed[tok_idx * d_model + dim];
            int64_t c = (x * wc0_i + h1 * wc1_i + h2 * wc2_i + h3 * wc3_i) >> 10;
            c = c > 512 ? 512 : (c < -512 ? -512 : c);
            h3 = h2;
            h2 = h1;
            h1 = x;
            const int16_t* kq = saved_kq_sh + (tok_idx * num_heads + head) * (2 * MD);
            const size_t hm_base = coalesced_hm ? ((tok_idx * num_heads + head) * MD) * d_head + (dim - head * d_head)
                                                : (tok_idx * d_model + dim) * MD;
            const size_t hm_stride = coalesced_hm ? d_head : 1;
            int64_t acc = 0;
            for (int mm = 0; mm < MD; ++mm) {
                int64_t p = static_cast<int64_t>(kq[MD + mm]) * hm_load(saved_hmem, hm_base + mm * hm_stride, rq18);
                acc += read_mode ? p : (p >> 12);
            }
            if (read_mode) acc >>= (rq18) ? 18 : 10;
            int64_t m = (acc * wout_i) >> 10;
            m = m > 512 ? 512 : (m < -512 ? -512 : m);
            s[0] += x * x;
            s[1] += c * c;
            s[2] += m * m;
            s[3] += x * c;
            s[4] += x * m;
            s[5] += c * m;
            int64_t sum = x + c + m;
            sum = sum > 32767 ? 32767 : (sum < -32767 ? -32767 : sum);
            if (static_cast<int64_t>(carriers[tok_idx * d_model + dim]) != sum) ++s[6];
        }
    }
    unsigned long long* out = sums + slot * P2_MIX_SUMS;
    for (int i = 0; i < P2_MIX_SUMS; ++i) {
        int64_t v = warp_sum_i64(s[i]);
        if ((threadIdx.x & 31) == 0 && v != 0) atomicAdd(&out[i], static_cast<unsigned long long>(v));
    }
}

/// P2b. Expert share of the block output. n = mid-norm output (saved_exp_normed), e = carrier after the
/// experts - n (shared + routed, as added). Adds to sums[slot*3 + i]: 0 sum n^2, 1 sum e^2, 2 sum n*e.
/// Launch at the end of the block, after the expert forward. Launch: grid=(N, 1, 1), block=(256, 1, 1).
static constexpr int P2_EXP_SUMS = 3;
extern "C" __global__ __launch_bounds__(256, 2) void p2_expert_diag_kernel(
    const int32_t* __restrict__ carriers,     // [N * dim] block output
    const int32_t* __restrict__ exp_normed,   // [N * dim] mid-norm output
    unsigned long long* __restrict__ sums,    // [num_slots * P2_EXP_SUMS]
    int32_t slot,
    int32_t N,
    int32_t dim
) {
    int n = blockIdx.x;
    int64_t s0 = 0, s1 = 0, s2 = 0;
    if (n < N) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            size_t k = static_cast<size_t>(n) * dim + i;
            int64_t a = exp_normed[k];
            int64_t e = static_cast<int64_t>(carriers[k]) - a;
            s0 += a * a;
            s1 += e * e;
            s2 += a * e;
        }
    }
    s0 = warp_sum_i64(s0);
    s1 = warp_sum_i64(s1);
    s2 = warp_sum_i64(s2);
    if ((threadIdx.x & 31) == 0) {
        unsigned long long* out = sums + slot * P2_EXP_SUMS;
        if (s0) atomicAdd(&out[0], static_cast<unsigned long long>(s0));
        if (s1) atomicAdd(&out[1], static_cast<unsigned long long>(s1));
        if (s2) atomicAdd(&out[2], static_cast<unsigned long long>(s2));
    }
}

/// D97 (training-only, --mid-norm-penalty): one-sided mid-norm penalty gradient.
/// Penalty per row: lambda * max(0, 1 - r/256)^2, r = in_rms[n] = sqrt(var + 64) of the mid-norm input
/// (x_norm + conv + mix, Q8) recorded in the forward. dr/dx_i = (x_i - mean)/r, so in the trainer's float
/// carrier units (v/256) the gradient is -2 lambda (1 - r/256) (x_i - mean) / (r dim). The norm's saved
/// output is normed_i = 256 (x_i - mean) / r (same r, +64 included), so (x_i - mean)/r = normed_i / 256
/// is read directly; it is not re-measured (re-measuring dropped the +64 and overstated the gradient by
/// sqrt((var+64)/var), issue #11). Adds coef * (1 - r/256) * (-(normed_i - mean)/256), coef = 2 lambda /
/// dim, to d_vec (the gradient w.r.t. the mid-norm input, after the norm backward) and keeps its +-4
/// bound. Rows with r >= 256 are left untouched. Launch: grid=(N, 1, 1), block=(256, 1, 1), dim <= 512.
extern "C" __global__ __launch_bounds__(256, 2) void d97_midnorm_penalty_bwd_kernel(
    const int32_t* __restrict__ normed,   // [N * dim] mid-norm output (direction of the input)
    const float* __restrict__ in_rms,     // [N] centered RMS of the mid-norm input (Q8 units)
    float* __restrict__ d_vec,            // [N * dim] (in-place)
    float coef,                           // 2 * lambda / dim
    int32_t N,
    int32_t dim
) {
    int n = blockIdx.x;
    if (n >= N) return;
    float hinge = 1.0f - in_rms[n] * (1.0f / 256.0f);
    if (!(hinge > 0.0f)) return;
    __shared__ float s_red[256];
    const int32_t* v_ptr = normed + static_cast<size_t>(n) * dim;
    float* g_ptr = d_vec + static_cast<size_t>(n) * dim;
    float inv_d = 1.0f / static_cast<float>(dim);
    float loc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) loc += static_cast<float>(v_ptr[i]);
    s_red[threadIdx.x] = loc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    float mean_v = s_red[0] * inv_d;
    float k = coef * hinge * (1.0f / 256.0f);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float yi_scaled = (static_cast<float>(v_ptr[i]) - mean_v) * k;
        g_ptr[i] = fminf(fmaxf(g_ptr[i] - yi_scaled, -4.0f), 4.0f);
    }
}

/// Conv gain bound (training-only, --conv-gain-max G): per channel, the residual temporal mixer is
/// carrier_out = x_t + sum_k wc_k x_{t-k} (k = 0..3, wc in Q10), whose transfer 1 + sum_k wc_k z^-k has
/// |H(w)| <= ||u||_1 at every frequency, u = (1 + wc0, wc1, wc2, wc3). The backward d_x gain is bounded by
/// the same ||u||_1. After the w_conv AdamW commit, a channel with ||u||_1 > G is rescaled u <- u * G/||u||_1
/// on the f32 shadow (wc0 <- s(1 + wc0) - 1, wc1..3 <- s wc1..3) and its four taps are re-committed to i16
/// with the same rounding and +-max_abs_i16 bound as adamw_commit_i16_kernel. AdamW m/v are not touched.
/// Channels with ||u||_1 <= G are left bit-identical. Launch: grid=((d+255)/256, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void conv_l1_project_kernel(
    float* __restrict__ shadow,      // [CONV_TAPS * d] f32 shadow of w_conv (Q10 / 1024)
    int16_t* __restrict__ out_i16,   // [CONV_TAPS * d] committed w_conv
    int32_t d,
    float g_max,
    float scale_to_i16,
    int32_t max_abs_i16
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= d) return;
    float u[CONV_TAPS];
    u[0] = 1.0f + shadow[ch];
    for (int k = 1; k < CONV_TAPS; ++k) u[k] = shadow[k * d + ch];
    float l1 = 0.0f;
    for (int k = 0; k < CONV_TAPS; ++k) l1 += fabsf(u[k]);
    if (!(l1 > g_max)) return;
    float s = g_max / l1;
    float max_f = static_cast<float>(max_abs_i16) / scale_to_i16;
    for (int k = 0; k < CONV_TAPS; ++k) {
        float w = (k == 0) ? (s * u[0] - 1.0f) : (s * u[k]);
        w = fminf(fmaxf(w, -max_f), max_f);
        shadow[k * d + ch] = w;
        int32_t q = static_cast<int32_t>(lrintf(w * scale_to_i16));
        out_i16[k * d + ch] = static_cast<int16_t>(clamp_i32(q, -max_abs_i16, max_abs_i16));
    }
}

// ---------------------------------------------------------------------------------------------
// QKN memory (--mem-mode 1|2, Studio 14 Dec; training/probe only, OFF by default: the v10 kernels above
// are untouched and the default trainer never launches these). Shared by both arms:
//   * pure content keys/queries: no (ks >> 19) / (qs >> 19) S^2 terms;
//   * per-head QK-Norm to the Q8 unit sphere: r = isqrt(sum_m x_m^2), x_hat_m = (x_m * 256) / r (truncating),
//     zero vector -> zero (bit-identical to uor_r4_core::model::qk_norm_head_q8);
//   * accumulate-then-shift read: acc = sum_m q_hat_m * next_m (Q8 x Q10), mix_out = ((acc >> 10) * w_sh_out) >> 10.
// Memory update at write rate 0.5 (128/256), hmem Q10 (1024 = k_f * v_f):
//   D1 (mem_mode 1): next_m = d_m + ((128 * k_m * v0) >> 14),  d_m = (hmem_m * decay) >> 8
//   D2 (mem_mode 2): err = clamp(v0 - ((sum_m k_m * d_m) >> 10), +-2048); next_m = d_m + ((128 * k_m * err) >> 14)
// both clamped to +-16384. Launch: grid=(B, num_heads, 1), block=(d_head, 1, 1), one block per (row, head); see
// qkn_launch_dims. Heads share no channel, mode, hmem or gradient element, with one exception: the write-gate input z
// of head h is q_in / d_q column h, and columns 0..num_heads-1 all lie in head 0's mode range. The forward only reads
// them. In the backward head h's thread c = 0 is the only writer of column h. The leading parameters match
// hopf_sh_seq_fwd_kernel (w_rotor, w_sh_k, w_sh_q and saved_sh_basis are accepted and unused).
// saved_kq_r (nullable): [B * T * num_heads * 2] float, the integer r of k (slot 0) and q (slot 1) per head.
// ---------------------------------------------------------------------------------------------
/// V11-C (mem_mode 7) write gate, bit-identical to the Rust beta_gate_q8: beta(z) = 0.5 * (1 + z / (64 + |z|)) in Q8,
/// round half away from zero. beta(0) = 128, beta(-z) = 256 - beta(z).
__device__ __forceinline__ int64_t beta_gate_q8_dev(int32_t z) {
    int64_t num = static_cast<int64_t>(z) * 128;
    int64_t den = 64 + (z >= 0 ? static_cast<int64_t>(z) : -static_cast<int64_t>(z));
    int64_t delta = (num + (num >= 0 ? den / 2 : -(den / 2))) / den;
    return clamp_i64(128 + delta, 0, 256);
}

/// V11-E (mem_mode 9) write gate, bit-identical to the Rust beta_gate_q8_v11e: the cubic rational tail
/// 0.5 * 128^3 / (128 + |z|)^3 for z < 0 and its mirror for z > 0, in Q8, round half away from zero.
__device__ __forceinline__ int64_t beta_gate_q8_v11e_dev(int32_t z) {
    int64_t az = (z >= 0) ? static_cast<int64_t>(z) : -static_cast<int64_t>(z);
    if (az > 65535) az = 65535;  // d^3 fits int64 for every int32 input
    int64_t d = 128 + az;
    int64_t d3 = d * d * d;
    int64_t t = (268435456LL + d3 / 2) / d3;  // 268435456 = 128^4
    return (z < 0) ? t : (z == 0) ? 128 : (256 - t);
}

// GATE (V11-C): q_in rows 0..num_heads-1 hold the write-gate input z per head, and the write strength is
// beta_gate_q8(z) instead of 128. z is saved in the |q| slot of saved_kq_r (unused by tied keys; exact in float).
// DECAY_Q10 (V11-D, mode 8): the per-head decay is HEAD_DECAY_Q10_V11D / 1024 instead of HEAD_DECAY_Q8_V6 / 256.
// GATE_L3 (V11-E, mode 9): the write strength is beta_gate_q8_v11e(z), the cubic gate, instead of beta_gate_q8(z).
// GATE_BIAS (V11-F, mode 10): the gate input is z_eff = clamp(z + b[head], +-4096) with the learned per-head Q8 bias
// b = w_sh_q[0..num_heads-1] (a tensor modes 1-9 never read), and the saved z slot holds z_eff.
template <int DK, bool GATE = false, bool DECAY_Q10 = false, bool GATE_L3 = false, bool GATE_BIAS = false>
__device__ __forceinline__ void hopf_qkn_seq_fwd_body(
    const int32_t* __restrict__ pre_normed,
    int32_t* __restrict__ carriers,
    const int32_t* __restrict__ q_in,
    const int32_t* __restrict__ k_in,
    const int32_t* __restrict__ v_in,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_rotor,
    const int16_t* __restrict__ w_sh_k,
    const int16_t* __restrict__ w_sh_q,
    const int16_t* __restrict__ w_sh_out,
    int16_t* __restrict__ saved_kq_sh,
    int16_t* __restrict__ saved_sh_basis,
    void* __restrict__ saved_hmem,  // int16 [B * T * d_model * 8] (modes 1-4) or int32 (mode 5, Q18); nullable
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    float* __restrict__ saved_kq_r,
    int32_t mem_mode
) {
    int b = blockIdx.x;
    int head = blockIdx.y;
    int c = threadIdx.x;  // channel within the head; threads c < DK also own content mode c
    int d_head = d_model / num_heads;
    if (b >= B || head >= num_heads || c >= d_head) return;
    int dim = head * d_head + c;
    const bool q18 = (mem_mode >= 5);  // V11-A: S2 with Q18 hmem and symmetric round-half-away decay

    __shared__ int64_t sh_k[DK];
    __shared__ int64_t sh_q[DK];

    int32_t hmem[DK];
    for (int m = 0; m < DK; ++m) hmem[m] = 0;
    int64_t prev_k_hat = 0;  // mem_mode 3|4: k_hat[t-1] of this thread's (head, mode); 0 before token 0
    int32_t c_h1 = 0, c_h2 = 0, c_h3 = 0;
    int64_t wc0 = w_conv[dim];
    int64_t wc1 = w_conv[d_model + dim];
    int64_t wc2 = w_conv[2 * d_model + dim];
    int64_t wc3 = w_conv[3 * d_model + dim];

    int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    int64_t decay = DECAY_Q10 ? HEAD_DECAY_Q10_V11D[decay_idx] : HEAD_DECAY_Q8_V6[decay_idx];
    int total_modes = num_heads * DK;
    int col = head * DK + c;  // this thread's q/k column (c < DK only)
    const int32_t b_gate = GATE_BIAS ? static_cast<int32_t>(w_sh_q[head]) : 0;

    for (int t = 0; t < T; ++t) {
        size_t tok_idx = static_cast<size_t>(b) * T + t;
        int32_t x_norm = pre_normed[tok_idx * d_model + dim];
        int32_t* c_ptr = carriers + tok_idx * d_model;

        if (c < DK) {
            sh_k[c] = k_in[tok_idx * total_modes + col];
            sh_q[c] = q_in[tok_idx * total_modes + col];
        }
        __syncthreads();
        int64_t kv_own = 0, qv_own = 0, rk = 0, rq = 0;
        if (c < DK) {
            uint64_t k2 = 0ULL, q2 = 0ULL;
            for (int mm = 0; mm < DK; ++mm) {
                int64_t kk = sh_k[mm];
                int64_t qq = sh_q[mm];
                k2 += static_cast<uint64_t>(kk * kk);
                q2 += static_cast<uint64_t>(qq * qq);
            }
            rk = static_cast<int64_t>(isqrt_u64_dev(k2));
            rq = static_cast<int64_t>(isqrt_u64_dev(q2));
            kv_own = (rk > 0) ? (sh_k[c] * 256) / rk : 0;
            qv_own = (rq > 0) ? (sh_q[c] * 256) / rq : 0;
        }
        __syncthreads();
        if (c < DK) {
            if (mem_mode >= 4) {  // S2 (and V11-A): tied Q = K, read with k_hat[t]
                qv_own = kv_own;
                rq = rk;
            }
            sh_k[c] = kv_own;
            sh_q[c] = qv_own;
            if (mem_mode >= 3) {  // S1/S2: write with k_hat[t-1]; saved slot 0 keeps k_hat[t] for the backward
                sh_k[c] = prev_k_hat;
                prev_k_hat = kv_own;
            }
            if (saved_kq_sh != nullptr) {
                saved_kq_sh[(tok_idx * num_heads + head) * (2 * DK) + c] = static_cast<int16_t>(kv_own);
                saved_kq_sh[(tok_idx * num_heads + head) * (2 * DK) + DK + c] = static_cast<int16_t>(qv_own);
            }
            if (saved_kq_r != nullptr && c == 0) {
                saved_kq_r[(tok_idx * num_heads + head) * 2] = static_cast<float>(rk);
                saved_kq_r[(tok_idx * num_heads + head) * 2 + 1] =
                    GATE_BIAS ? static_cast<float>(clamp_i32(static_cast<int64_t>(q_in[tok_idx * total_modes + head]) + b_gate, -4096, 4096)) :
                    GATE ? static_cast<float>(q_in[tok_idx * total_modes + head]) : static_cast<float>(rq);
            }
        }
        __syncthreads();

        int64_t x0 = x_norm;
        int64_t v0 = clamp_i64(static_cast<int64_t>(v_in[tok_idx * d_model + dim]), -2048, 2048);
        int64_t conv_acc = x0 * wc0 + static_cast<int64_t>(c_h1) * wc1
                         + static_cast<int64_t>(c_h2) * wc2 + static_cast<int64_t>(c_h3) * wc3;
        int32_t conv_out = clamp_i32(conv_acc >> 10, -512, 512);
        c_h3 = c_h2;
        c_h2 = c_h1;
        c_h1 = x_norm;

        // Q10 (modes 1-4): dm = floor(hmem * d / 256), read-back >> 10, write (128 k err) >> 14, clamp +-16384.
        // Q18 (mode 5): dm = round-half-away(hmem * d / 256), read-back >> 18, write (128 k err) >> 6,
        // clamp +-4194304. All products and sums in int64 (|vold| < 8 * 256 * 4194304).
        const int hm_shift = q18 ? 18 : 10;
        int64_t dm[DK];
        for (int m = 0; m < DK; ++m) {
            dm[m] = DECAY_Q10 ? decay_q18_q10_dev(static_cast<int64_t>(hmem[m]), decay)
                  : q18 ? decay_q18_dev(static_cast<int64_t>(hmem[m]), decay)
                        : (static_cast<int64_t>(hmem[m]) * decay) >> 8;
        }
        int64_t err = v0;
        if (mem_mode >= 2) {
            int64_t vold = 0;
            for (int m = 0; m < DK; ++m) {
                vold += sh_k[m] * dm[m];
            }
            err = clamp_i64(v0 - (vold >> hm_shift), -2048, 2048);
        }
        const int64_t beta_q8 = GATE_BIAS ? beta_gate_q8_v11e_dev(clamp_i32(static_cast<int64_t>(q_in[tok_idx * total_modes + head]) + b_gate, -4096, 4096))
                              : GATE_L3 ? beta_gate_q8_v11e_dev(q_in[tok_idx * total_modes + head])
                              : GATE ? beta_gate_q8_dev(q_in[tok_idx * total_modes + head]) : 128;
        int64_t acc = 0;
        for (int m = 0; m < DK; ++m) {
            int64_t kv = sh_k[m];
            int64_t qv = sh_q[m];
            int64_t next = q18 ? clamp_i64(dm[m] + ((beta_q8 * kv * err) >> 6), -HMEM_Q18_MAX, HMEM_Q18_MAX)
                               : clamp_i64(dm[m] + ((128 * kv * err) >> 14), -16384, 16384);
            hmem[m] = static_cast<int32_t>(next);
            if (saved_hmem != nullptr) {
                size_t si = (tok_idx * d_model + dim) * DK + m;
                if (q18) {
                    static_cast<int32_t*>(saved_hmem)[si] = static_cast<int32_t>(next);
                } else {
                    static_cast<int16_t*>(saved_hmem)[si] = static_cast<int16_t>(next);
                }
            }
            acc += qv * next;
        }
        int32_t mix_out = clamp_i32(((acc >> hm_shift) * static_cast<int64_t>(w_sh_out[dim])) >> 10, -512, 512);
        c_ptr[dim] = clamp_i32(static_cast<int64_t>(x_norm) + static_cast<int64_t>(conv_out) + static_cast<int64_t>(mix_out), -32767, 32767);
        __syncthreads();  // every warp must finish reading sh_k/sh_q for t before any thread writes them for t+1
    }
}

/// QKN backward (--mem-mode 1|2, requires --carrier-exact-bwd): the exact conv path of
/// hopf_sh_seq_bwd_exact_kernel (factor 1.0, clamp masks), plus, in float units k_f = k_hat/256, q_f = q_hat/256,
/// hm_f = hmem/1024, v_f = v0/256, err_f = err/256, mix_f = wout_f * sum_m q_f * hm_f:
///   dh_m = dhmem_m + d_read * q_m            (d_read = dcm * wout_f; no 0.25 factor)
///   D1: d_k_hat_m = 0.5 * v_f * dh_m;  d_v += 0.5 * k_m * dh_m;  dhmem_m = decay * dh_m
///   D2: proj = sum_m k_m dh_m; d_err = err_live ? 0.5 * proj : 0; d_v += d_err;
///       d_k_hat_m = 0.5 * err_f * dh_m - d_err * d_f_m (d_f = decay * hm_prev);  dhmem_m = decay * (dh_m - d_err * k_m)
/// then the QK-Norm tangent projection per head, d_raw = (g - (g.u) u) / sqrt((r/256)^2 + 1e-3) with u = x_hat/256,
/// after the same 1/sqrt(d_head) the v10 path applies to d_q/d_k. The clamps on dhmem (+-16), d_v, d_q/d_k and
/// d_carrier (+-4) stay as fuses (counted in fuse_counts as in the exact kernel). grad_w_sh_q/k are not touched.
/// GATE (V11-C, mode 7): the 0.5 write factor becomes beta_f = beta_gate_q8(z) / 256, and per head
///   d_beta = sum_c err_f * proj;  d_z = d_beta * 256 * 32 / (64 + |z|)^2 / sqrt(d_head), written to d_q row `head`
/// (the other d_q rows stay 0). The 256 is d(beta)/d(z/256): every d_q/d_k here is per Q8 float unit.
/// GATE_L3 (V11-E, mode 9): beta_f = beta_gate_q8_v11e(z) / 256 and the derivative factor is 384 * r^3 / (128 + |z|), r = 128 / (128 + |z|).
/// GATE_BIAS (V11-F, mode 10): the saved z is z_eff; the bias gradient d_z * sqrt(d_head) (undoing 1/sqrt(d_head), so it
/// is per Q8 float unit of b) is summed over the row and added once per (row, head) to grad_w_sh_q[head].
/// Experiment A: the dhmem fuse of the memory backward (it was +-4). d_v, d_q/d_k and d_carrier stay at +-4.
constexpr float QKN_DHMEM_FUSE = 16.0f;
template <int DK, bool GATE = false, bool DECAY_Q10 = false, bool GATE_L3 = false, bool GATE_BIAS = false>
__device__ __forceinline__ void hopf_qkn_seq_bwd_body(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const int16_t* __restrict__ saved_sh_basis,
    const void* __restrict__ saved_hmem,  // int16 (modes 1-4, Q10) or int32 (mode 5, Q18)
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_q_out,
    float* __restrict__ d_k_out,
    float* __restrict__ d_v_out,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    float* __restrict__ grad_w_sh_q,
    float* __restrict__ grad_w_sh_k,
    uint32_t* __restrict__ fuse_counts,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    const float* __restrict__ saved_kq_r,
    int32_t mem_mode,
    uint32_t* __restrict__ dhmem_gt4  // nullable: [slot] += dhmem values past +-4 (the old fuse), not clipped
) {
    int b = blockIdx.x;
    int head = blockIdx.y;
    int c = threadIdx.x;  // channel within the head; threads c < DK also own content mode c
    int d_head = d_model / num_heads;
    if (b >= B || head >= num_heads || c >= d_head) return;
    int dim = head * d_head + c;
    // V11-A (mode 5): hmem Q18, float unit hm_f = hmem / 2^18; the integer re-derivation of err uses the
    // forward's round-half-away decay and >> 18. Modes 1-4: Q10, hm_f = hmem / 1024, floor decay, >> 10.
    const bool q18 = (mem_mode >= 5);
    const int hm_shift = q18 ? 18 : 10;
    const float hm_scale = q18 ? (1.0f / 262144.0f) : (1.0f / 1024.0f);

    __shared__ float sh_dq[2 * DK];  // one row per warp of this head (d_head <= 64, see qkn_launch_dims)
    __shared__ float sh_dk[2 * DK];
    __shared__ float sh_gq[DK];
    __shared__ float sh_gk[DK];
    __shared__ float sh_gt[DK];    // total gradient on k_hat[t] (after 1/sqrt(d_head))
    __shared__ float sh_pend[DK];  // mem_mode 3|4: gradient on k_hat[t] from the write at t+1
    __shared__ float sh_db[GATE ? 2 : 1];  // V11-C: d_beta partial sums, one per warp

    int warp_id = c >> 5;
    int lane = c & 31;
    int warps_per_head = d_head >> 5;
    int total_modes = num_heads * DK;
    int col = head * DK + c;  // this thread's q/k column (c < DK only)
    float inv_sqrt_dh = rsqrtf(static_cast<float>(d_head));

    int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    const int64_t decay_q = DECAY_Q10 ? HEAD_DECAY_Q10_V11D[decay_idx] : HEAD_DECAY_Q8_V6[decay_idx];
    const float decay_f = DECAY_Q10 ? static_cast<float>(decay_q) * (1.0f / 1024.0f) : static_cast<float>(decay_q) * (1.0f / 256.0f);
    const int64_t wc0_i = w_conv[dim];
    const int64_t wc1_i = w_conv[d_model + dim];
    const int64_t wc2_i = w_conv[2 * d_model + dim];
    const int64_t wc3_i = w_conv[3 * d_model + dim];
    const int64_t wout_i = w_sh_out[dim];
    float wout_f = static_cast<float>(wout_i) * (1.0f / 1024.0f);
    float wc0 = static_cast<float>(wc0_i) * (1.0f / 1024.0f);
    float wc1 = static_cast<float>(wc1_i) * (1.0f / 1024.0f);
    float wc2 = static_cast<float>(wc2_i) * (1.0f / 1024.0f);
    float wc3 = static_cast<float>(wc3_i) * (1.0f / 1024.0f);

    float dhmem[DK];
    for (int m = 0; m < DK; ++m) dhmem[m] = 0.0f;
    float gw_c0 = 0.0f, gw_c1 = 0.0f, gw_c2 = 0.0f, gw_c3 = 0.0f;
    float d_lag1 = 0.0f, d_lag2 = 0.0f, d_lag3 = 0.0f;
    float g_wout_acc = 0.0f;
    uint32_t n_gt4 = 0;
    float g_bias_acc = 0.0f;  // V11-F, thread c = 0 only
    uint32_t n_fuse_hm = 0, n_fuse_v = 0, n_fuse_qk = 0, n_fuse_dc = 0;
    if (c < DK) sh_pend[c] = 0.0f;
    __syncthreads();

    for (int t = T - 1; t >= 0; --t) {
        size_t tok_idx = static_cast<size_t>(b) * T + t;
        const int64_t x0_i = saved_normed[tok_idx * d_model + dim];
        const int64_t x1_i = (t >= 1) ? static_cast<int64_t>(saved_normed[(tok_idx - 1) * d_model + dim]) : 0;
        const int64_t x2_i = (t >= 2) ? static_cast<int64_t>(saved_normed[(tok_idx - 2) * d_model + dim]) : 0;
        const int64_t x3_i = (t >= 3) ? static_cast<int64_t>(saved_normed[(tok_idx - 3) * d_model + dim]) : 0;
        const int32_t v_raw = saved_v_proj[tok_idx * d_model + dim];
        const int64_t v0_i = clamp_i64(static_cast<int64_t>(v_raw), -2048, 2048);
        const float val_v = static_cast<float>(v0_i) * (1.0f / 256.0f);
        const int16_t* kq = saved_kq_sh + (tok_idx * num_heads + head) * (2 * DK);
        const size_t hm_base = (tok_idx * d_model + dim) * DK;
        int64_t hm_cur[DK];
        for (int m = 0; m < DK; ++m) hm_cur[m] = hm_load(saved_hmem, hm_base + m, q18);
        float dc = d_carrier[tok_idx * d_model + dim];
        // Write key at t: k_hat[t] (modes 1|2) or k_hat[t-1] (modes 3|4|5, zero at t = 0).
        int64_t kw[DK];
        for (int m = 0; m < DK; ++m) {
            if (mem_mode >= 3) {
                kw[m] = (t > 0) ? static_cast<int64_t>(saved_kq_sh[((tok_idx - 1) * num_heads + head) * (2 * DK) + m]) : 0;
            } else {
                kw[m] = kq[m];
            }
        }

        const int64_t conv_raw = (x0_i * wc0_i + x1_i * wc1_i + x2_i * wc2_i + x3_i * wc3_i) >> 10;
        const bool conv_live = (conv_raw >= -512) && (conv_raw <= 512);
        int64_t acc_i = 0;
        for (int m = 0; m < DK; ++m) {
            acc_i += static_cast<int64_t>(kq[DK + m]) * hm_cur[m];
        }
        const int64_t read_i = acc_i >> hm_shift;
        const int64_t mix_raw = (read_i * wout_i) >> 10;
        const bool mix_live = (mix_raw >= -512) && (mix_raw <= 512);
        const bool v_live = (v_raw >= -2048) && (v_raw <= 2048);
        const float dcc = conv_live ? dc : 0.0f;
        const float dcm = mix_live ? dc : 0.0f;

        gw_c0 += dcc * (static_cast<float>(x0_i) * (1.0f / 256.0f));
        gw_c1 += dcc * (static_cast<float>(x1_i) * (1.0f / 256.0f));
        gw_c2 += dcc * (static_cast<float>(x2_i) * (1.0f / 256.0f));
        gw_c3 += dcc * (static_cast<float>(x3_i) * (1.0f / 256.0f));
        float d_from_conv = dcc * wc0 + d_lag1;
        d_lag1 = d_lag2 + dcc * wc1;
        d_lag2 = d_lag3 + dcc * wc2;
        d_lag3 = dcc * wc3;

        // Previous memory (t-1) and, for D2, the integer err the forward used.
        float dfm[DK];
        int64_t vold_i = 0;
        for (int m = 0; m < DK; ++m) {
            int64_t hp = (t > 0) ? hm_load(saved_hmem, ((tok_idx - 1) * d_model + dim) * DK + m, q18) : 0;
            int64_t dmi = DECAY_Q10 ? decay_q18_q10_dev(hp, decay_q) : q18 ? decay_q18_dev(hp, decay_q) : ((hp * decay_q) >> 8);
            vold_i += kw[m] * dmi;
            dfm[m] = decay_f * static_cast<float>(hp) * hm_scale;
        }
        const int64_t err_raw = v0_i - (vold_i >> hm_shift);
        const bool err_live = (err_raw >= -2048) && (err_raw <= 2048);
        const float err_f = static_cast<float>(clamp_i64(err_raw, -2048, 2048)) * (1.0f / 256.0f);

        const float d_read = dcm * wout_f;
        float dh[DK];
        float d_qm[DK];
        float proj = 0.0f;
        for (int m = 0; m < DK; ++m) {
            float qm = static_cast<float>(kq[DK + m]) * (1.0f / 256.0f);
            float km = static_cast<float>(kw[m]) * (1.0f / 256.0f);
            float hm = static_cast<float>(hm_cur[m]) * hm_scale;
            d_qm[m] = d_read * hm;
            float x = dhmem[m] + d_read * qm;
            if (fabsf(x) > 4.0f) ++n_gt4;
            if (fabsf(x) > QKN_DHMEM_FUSE) ++n_fuse_hm;
            dh[m] = fminf(fmaxf(x, -QKN_DHMEM_FUSE), QKN_DHMEM_FUSE);
            proj += km * dh[m];
        }
        float d_val_v = 0.0f;
        float d_err = 0.0f;
        const float beta_f = GATE_L3
            ? static_cast<float>(beta_gate_q8_v11e_dev(static_cast<int32_t>(saved_kq_r[(tok_idx * num_heads + head) * 2 + 1]))) * (1.0f / 256.0f)
            : GATE
            ? static_cast<float>(beta_gate_q8_dev(static_cast<int32_t>(saved_kq_r[(tok_idx * num_heads + head) * 2 + 1]))) * (1.0f / 256.0f)
            : 0.5f;
        if (mem_mode >= 2) {
            d_err = err_live ? beta_f * proj : 0.0f;
            d_val_v = d_err;
        }
        if (GATE) {
            float db = err_f * proj;
            for (int off = 16; off > 0; off >>= 1) db += __shfl_down_sync(0xFFFFFFFFU, db, off);
            if (lane == 0) sh_db[warp_id] = db;
        }
        #pragma unroll 1
        for (int m = 0; m < DK; ++m) {
            float km = static_cast<float>(kw[m]) * (1.0f / 256.0f);
            float d_km;
            if (mem_mode >= 2) {
                d_km = beta_f * err_f * dh[m] - d_err * dfm[m];
                dhmem[m] = decay_f * (dh[m] - d_err * km);
            } else {
                d_km = 0.5f * val_v * dh[m];
                d_val_v += 0.5f * km * dh[m];
                dhmem[m] = decay_f * dh[m];
            }
            float dq = d_qm[m];
            for (int off = 16; off > 0; off >>= 1) {
                dq += __shfl_down_sync(0xFFFFFFFFU, dq, off);
                d_km += __shfl_down_sync(0xFFFFFFFFU, d_km, off);
            }
            if (lane == 0) {
                sh_dq[warp_id * DK + m] = dq;
                sh_dk[warp_id * DK + m] = d_km;
            }
        }
        __syncthreads();

        if (c < DK) {
            float sum_dq = 0.0f;
            float sum_dk = 0.0f;
            for (int w = 0; w < warps_per_head; ++w) {
                sum_dq += sh_dq[w * DK + c];
                sum_dk += sh_dk[w * DK + c];
            }
            sh_gq[c] = sum_dq * inv_sqrt_dh;
            sh_gk[c] = sum_dk * inv_sqrt_dh;
        }
        __syncthreads();
        if (c < DK) {
            // sh_gk is the gradient on the write key used at t. Modes 1|2: that is k_hat[t]. Modes 3|4: it is
            // k_hat[t-1] (held in sh_pend for the next, earlier, step); k_hat[t] gets the pending gradient from
            // the write at t+1, plus (mode 4, tied Q = K) the read gradient at t.
            if (mem_mode >= 3) {
                sh_gt[c] = sh_pend[c] + ((mem_mode >= 4) ? sh_gq[c] : 0.0f);
                sh_pend[c] = sh_gk[c];
            } else {
                sh_gt[c] = sh_gk[c];
            }
        }
        __syncthreads();
        if (c < DK) {
            const int16_t* kq_h = saved_kq_sh + (tok_idx * num_heads + head) * (2 * DK);
            float dotk = 0.0f, dotq = 0.0f;
            for (int mm = 0; mm < DK; ++mm) {
                dotk += sh_gt[mm] * (static_cast<float>(kq_h[mm]) * (1.0f / 256.0f));
                dotq += sh_gq[mm] * (static_cast<float>(kq_h[DK + mm]) * (1.0f / 256.0f));
            }
            float rk = saved_kq_r[(tok_idx * num_heads + head) * 2] * (1.0f / 256.0f);
            float rq = saved_kq_r[(tok_idx * num_heads + head) * 2 + 1] * (1.0f / 256.0f);
            float uk = static_cast<float>(kq_h[c]) * (1.0f / 256.0f);
            float uq = static_cast<float>(kq_h[DK + c]) * (1.0f / 256.0f);
            float dk_raw = (sh_gt[c] - dotk * uk) * rsqrtf(rk * rk + 1e-3f);
            float dq_raw = (sh_gq[c] - dotq * uq) * rsqrtf(rq * rq + 1e-3f);
            if (mem_mode >= 4) dq_raw = 0.0f;  // tied: W_q is unused, its read gradient went to k_hat[t]
            if (GATE && c == 0) {  // d_z of this head: the only writer of d_q column `head`
                float dz;
                float db = 0.0f;
                for (int w = 0; w < warps_per_head; ++w) db += sh_db[w];
                if (GATE_L3) {
                    float den = 128.0f + fabsf(saved_kq_r[(tok_idx * num_heads + head) * 2 + 1]);
                    float r = 128.0f / den;
                    dz = db * inv_sqrt_dh * (384.0f * r * r * r / den);
                } else {
                    float den = 64.0f + fabsf(saved_kq_r[(tok_idx * num_heads + head) * 2 + 1]);
                    dz = db * inv_sqrt_dh * (256.0f * 32.0f / (den * den));
                }
                if (fabsf(dz) > 4.0f) ++n_fuse_qk;
                d_q_out[tok_idx * total_modes + head] = fminf(fmaxf(dz, -4.0f), 4.0f);
                if (GATE_BIAS) g_bias_acc += sqrtf(static_cast<float>(d_head)) * fminf(fmaxf(dz, -4.0f), 4.0f);
            }
            if (fabsf(dq_raw) > 4.0f) ++n_fuse_qk;
            if (fabsf(dk_raw) > 4.0f) ++n_fuse_qk;
            if (!GATE || col >= num_heads) d_q_out[tok_idx * total_modes + col] = fminf(fmaxf(dq_raw, -4.0f), 4.0f);
            d_k_out[tok_idx * total_modes + col] = fminf(fmaxf(dk_raw, -4.0f), 4.0f);
        }
        __syncthreads();

        g_wout_acc += dcm * (static_cast<float>(read_i) * (1.0f / 256.0f));
        float dv = v_live ? d_val_v : 0.0f;
        if (fabsf(dv) > 4.0f) ++n_fuse_v;
        d_v_out[tok_idx * d_model + dim] = fminf(fmaxf(dv, -4.0f), 4.0f);
        float dcar = dc + d_from_conv;
        if (fabsf(dcar) > 4.0f) ++n_fuse_dc;
        d_carrier[tok_idx * d_model + dim] = fminf(fmaxf(dcar, -4.0f), 4.0f);
    }

    atomicAdd(&grad_w_conv[dim], gw_c0);
    atomicAdd(&grad_w_conv[d_model + dim], gw_c1);
    atomicAdd(&grad_w_conv[2 * d_model + dim], gw_c2);
    atomicAdd(&grad_w_conv[3 * d_model + dim], gw_c3);
    atomicAdd(&grad_w_sh_out[dim], g_wout_acc);
    if (GATE_BIAS && c == 0) atomicAdd(&grad_w_sh_q[head], g_bias_acc);
    if (dhmem_gt4 != nullptr && n_gt4) atomicAdd(&dhmem_gt4[slot], n_gt4);
    if (fuse_counts != nullptr) {
        uint32_t* fc = fuse_counts + slot * 4;
        if (n_fuse_hm) atomicAdd(&fc[0], n_fuse_hm);
        if (n_fuse_v) atomicAdd(&fc[1], n_fuse_v);
        if (n_fuse_qk) atomicAdd(&fc[2], n_fuse_qk);
        if (n_fuse_dc) atomicAdd(&fc[3], n_fuse_dc);
    }
}

// d_k = 8 instantiation (modes 1-5; the original kernel, unchanged results).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_fwd_kernel(
    const int32_t* __restrict__ pre_normed,
    int32_t* __restrict__ carriers,
    const int32_t* __restrict__ q_in,
    const int32_t* __restrict__ k_in,
    const int32_t* __restrict__ v_in,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_rotor,
    const int16_t* __restrict__ w_sh_k,
    const int16_t* __restrict__ w_sh_q,
    const int16_t* __restrict__ w_sh_out,
    int16_t* __restrict__ saved_kq_sh,
    int16_t* __restrict__ saved_sh_basis,
    void* __restrict__ saved_hmem,  // int16 [B * T * d_model * 8] (modes 1-4) or int32 (mode 5, Q18); nullable
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    float* __restrict__ saved_kq_r,
    int32_t mem_mode
) {
    hopf_qkn_seq_fwd_body<8>(pre_normed, carriers, q_in, k_in, v_in, w_conv, w_rotor, w_sh_k, w_sh_q, w_sh_out, saved_kq_sh, saved_sh_basis, saved_hmem, B, T, d_model, num_heads, saved_kq_r, mem_mode);
}

// d_k = 16 instantiation (V11-B, --mem-mode v11b = 6: 16 modes per head, Q18 hmem).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_fwd_dk16_kernel(
    const int32_t* __restrict__ pre_normed,
    int32_t* __restrict__ carriers,
    const int32_t* __restrict__ q_in,
    const int32_t* __restrict__ k_in,
    const int32_t* __restrict__ v_in,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_rotor,
    const int16_t* __restrict__ w_sh_k,
    const int16_t* __restrict__ w_sh_q,
    const int16_t* __restrict__ w_sh_out,
    int16_t* __restrict__ saved_kq_sh,
    int16_t* __restrict__ saved_sh_basis,
    void* __restrict__ saved_hmem,  // int16 [B * T * d_model * 8] (modes 1-4) or int32 (mode 5, Q18); nullable
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    float* __restrict__ saved_kq_r,
    int32_t mem_mode
) {
    hopf_qkn_seq_fwd_body<16>(pre_normed, carriers, q_in, k_in, v_in, w_conv, w_rotor, w_sh_k, w_sh_q, w_sh_out, saved_kq_sh, saved_sh_basis, saved_hmem, B, T, d_model, num_heads, saved_kq_r, mem_mode);
}

// V11-C (--mem-mode v11c = 7): the d_k = 16 path with the learned write gate (GATE).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_fwd_dk16_gate_kernel(
    const int32_t* __restrict__ pre_normed,
    int32_t* __restrict__ carriers,
    const int32_t* __restrict__ q_in,
    const int32_t* __restrict__ k_in,
    const int32_t* __restrict__ v_in,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_rotor,
    const int16_t* __restrict__ w_sh_k,
    const int16_t* __restrict__ w_sh_q,
    const int16_t* __restrict__ w_sh_out,
    int16_t* __restrict__ saved_kq_sh,
    int16_t* __restrict__ saved_sh_basis,
    void* __restrict__ saved_hmem,  // int16 [B * T * d_model * 8] (modes 1-4) or int32 (mode 5, Q18); nullable
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    float* __restrict__ saved_kq_r,
    int32_t mem_mode
) {
    hopf_qkn_seq_fwd_body<16, true>(pre_normed, carriers, q_in, k_in, v_in, w_conv, w_rotor, w_sh_k, w_sh_q, w_sh_out, saved_kq_sh, saved_sh_basis, saved_hmem, B, T, d_model, num_heads, saved_kq_r, mem_mode);
}

// V11-D (--mem-mode v11d = 8): the V11-C path with the Q10 (/1024) per-head decays (DECAY_Q10).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_fwd_dk16_gate_q10_kernel(
    const int32_t* __restrict__ pre_normed,
    int32_t* __restrict__ carriers,
    const int32_t* __restrict__ q_in,
    const int32_t* __restrict__ k_in,
    const int32_t* __restrict__ v_in,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_rotor,
    const int16_t* __restrict__ w_sh_k,
    const int16_t* __restrict__ w_sh_q,
    const int16_t* __restrict__ w_sh_out,
    int16_t* __restrict__ saved_kq_sh,
    int16_t* __restrict__ saved_sh_basis,
    void* __restrict__ saved_hmem,  // int16 [B * T * d_model * 8] (modes 1-4) or int32 (mode 5, Q18); nullable
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    float* __restrict__ saved_kq_r,
    int32_t mem_mode
) {
    hopf_qkn_seq_fwd_body<16, true, true>(pre_normed, carriers, q_in, k_in, v_in, w_conv, w_rotor, w_sh_k, w_sh_q, w_sh_out, saved_kq_sh, saved_sh_basis, saved_hmem, B, T, d_model, num_heads, saved_kq_r, mem_mode);
}

// V11-E (--mem-mode v11e = 9): the V11-D path with the cubic write gate (GATE_L3).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_fwd_dk16_gate_q10_l3_kernel(
    const int32_t* __restrict__ pre_normed,
    int32_t* __restrict__ carriers,
    const int32_t* __restrict__ q_in,
    const int32_t* __restrict__ k_in,
    const int32_t* __restrict__ v_in,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_rotor,
    const int16_t* __restrict__ w_sh_k,
    const int16_t* __restrict__ w_sh_q,
    const int16_t* __restrict__ w_sh_out,
    int16_t* __restrict__ saved_kq_sh,
    int16_t* __restrict__ saved_sh_basis,
    void* __restrict__ saved_hmem,  // int16 [B * T * d_model * 8] (modes 1-4) or int32 (mode 5, Q18); nullable
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    float* __restrict__ saved_kq_r,
    int32_t mem_mode
) {
    hopf_qkn_seq_fwd_body<16, true, true, true>(pre_normed, carriers, q_in, k_in, v_in, w_conv, w_rotor, w_sh_k, w_sh_q, w_sh_out, saved_kq_sh, saved_sh_basis, saved_hmem, B, T, d_model, num_heads, saved_kq_r, mem_mode);
}

// V11-F (--mem-mode v11f = 10): the V11-E path with the per-head gate bias (GATE_BIAS).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_fwd_dk16_gate_q10_l3_bias_kernel(
    const int32_t* __restrict__ pre_normed,
    int32_t* __restrict__ carriers,
    const int32_t* __restrict__ q_in,
    const int32_t* __restrict__ k_in,
    const int32_t* __restrict__ v_in,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_rotor,
    const int16_t* __restrict__ w_sh_k,
    const int16_t* __restrict__ w_sh_q,
    const int16_t* __restrict__ w_sh_out,
    int16_t* __restrict__ saved_kq_sh,
    int16_t* __restrict__ saved_sh_basis,
    void* __restrict__ saved_hmem,  // int16 [B * T * d_model * 8] (modes 1-4) or int32 (mode 5, Q18); nullable
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    float* __restrict__ saved_kq_r,
    int32_t mem_mode
) {
    hopf_qkn_seq_fwd_body<16, true, true, true, true>(pre_normed, carriers, q_in, k_in, v_in, w_conv, w_rotor, w_sh_k, w_sh_q, w_sh_out, saved_kq_sh, saved_sh_basis, saved_hmem, B, T, d_model, num_heads, saved_kq_r, mem_mode);
}

// d_k = 8 instantiation (modes 1-5; the original kernel, unchanged results).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_bwd_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const int16_t* __restrict__ saved_sh_basis,
    const void* __restrict__ saved_hmem,  // int16 (modes 1-4, Q10) or int32 (mode 5, Q18)
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_q_out,
    float* __restrict__ d_k_out,
    float* __restrict__ d_v_out,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    float* __restrict__ grad_w_sh_q,
    float* __restrict__ grad_w_sh_k,
    uint32_t* __restrict__ fuse_counts,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    const float* __restrict__ saved_kq_r,
    int32_t mem_mode,
    uint32_t* __restrict__ dhmem_gt4
) {
    hopf_qkn_seq_bwd_body<8>(saved_normed, saved_v_proj, saved_kq_sh, saved_sh_basis, saved_hmem, w_conv, w_sh_out, d_carrier, d_q_out, d_k_out, d_v_out, grad_w_conv, grad_w_sh_out, grad_w_sh_q, grad_w_sh_k, fuse_counts, slot, B, T, d_model, num_heads, saved_kq_r, mem_mode, dhmem_gt4);
}

// d_k = 16 instantiation (V11-B, --mem-mode v11b = 6: 16 modes per head, Q18 hmem).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_bwd_dk16_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const int16_t* __restrict__ saved_sh_basis,
    const void* __restrict__ saved_hmem,  // int16 (modes 1-4, Q10) or int32 (mode 5, Q18)
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_q_out,
    float* __restrict__ d_k_out,
    float* __restrict__ d_v_out,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    float* __restrict__ grad_w_sh_q,
    float* __restrict__ grad_w_sh_k,
    uint32_t* __restrict__ fuse_counts,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    const float* __restrict__ saved_kq_r,
    int32_t mem_mode,
    uint32_t* __restrict__ dhmem_gt4
) {
    hopf_qkn_seq_bwd_body<16>(saved_normed, saved_v_proj, saved_kq_sh, saved_sh_basis, saved_hmem, w_conv, w_sh_out, d_carrier, d_q_out, d_k_out, d_v_out, grad_w_conv, grad_w_sh_out, grad_w_sh_q, grad_w_sh_k, fuse_counts, slot, B, T, d_model, num_heads, saved_kq_r, mem_mode, dhmem_gt4);
}

// V11-C (--mem-mode v11c = 7): the d_k = 16 path with the learned write gate (GATE).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_bwd_dk16_gate_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const int16_t* __restrict__ saved_sh_basis,
    const void* __restrict__ saved_hmem,  // int16 (modes 1-4, Q10) or int32 (mode 5, Q18)
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_q_out,
    float* __restrict__ d_k_out,
    float* __restrict__ d_v_out,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    float* __restrict__ grad_w_sh_q,
    float* __restrict__ grad_w_sh_k,
    uint32_t* __restrict__ fuse_counts,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    const float* __restrict__ saved_kq_r,
    int32_t mem_mode,
    uint32_t* __restrict__ dhmem_gt4
) {
    hopf_qkn_seq_bwd_body<16, true>(saved_normed, saved_v_proj, saved_kq_sh, saved_sh_basis, saved_hmem, w_conv, w_sh_out, d_carrier, d_q_out, d_k_out, d_v_out, grad_w_conv, grad_w_sh_out, grad_w_sh_q, grad_w_sh_k, fuse_counts, slot, B, T, d_model, num_heads, saved_kq_r, mem_mode, dhmem_gt4);
}

// V11-D (--mem-mode v11d = 8): the V11-C path with the Q10 (/1024) per-head decays (DECAY_Q10).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_bwd_dk16_gate_q10_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const int16_t* __restrict__ saved_sh_basis,
    const void* __restrict__ saved_hmem,  // int16 (modes 1-4, Q10) or int32 (mode 5, Q18)
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_q_out,
    float* __restrict__ d_k_out,
    float* __restrict__ d_v_out,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    float* __restrict__ grad_w_sh_q,
    float* __restrict__ grad_w_sh_k,
    uint32_t* __restrict__ fuse_counts,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    const float* __restrict__ saved_kq_r,
    int32_t mem_mode,
    uint32_t* __restrict__ dhmem_gt4
) {
    hopf_qkn_seq_bwd_body<16, true, true>(saved_normed, saved_v_proj, saved_kq_sh, saved_sh_basis, saved_hmem, w_conv, w_sh_out, d_carrier, d_q_out, d_k_out, d_v_out, grad_w_conv, grad_w_sh_out, grad_w_sh_q, grad_w_sh_k, fuse_counts, slot, B, T, d_model, num_heads, saved_kq_r, mem_mode, dhmem_gt4);
}

// V11-E (--mem-mode v11e = 9): the V11-D path with the cubic write gate (GATE_L3).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_bwd_dk16_gate_q10_l3_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const int16_t* __restrict__ saved_sh_basis,
    const void* __restrict__ saved_hmem,  // int16 (modes 1-4, Q10) or int32 (mode 5, Q18)
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_q_out,
    float* __restrict__ d_k_out,
    float* __restrict__ d_v_out,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    float* __restrict__ grad_w_sh_q,
    float* __restrict__ grad_w_sh_k,
    uint32_t* __restrict__ fuse_counts,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    const float* __restrict__ saved_kq_r,
    int32_t mem_mode,
    uint32_t* __restrict__ dhmem_gt4
) {
    hopf_qkn_seq_bwd_body<16, true, true, true>(saved_normed, saved_v_proj, saved_kq_sh, saved_sh_basis, saved_hmem, w_conv, w_sh_out, d_carrier, d_q_out, d_k_out, d_v_out, grad_w_conv, grad_w_sh_out, grad_w_sh_q, grad_w_sh_k, fuse_counts, slot, B, T, d_model, num_heads, saved_kq_r, mem_mode, dhmem_gt4);
}

// V11-F (--mem-mode v11f = 10): the V11-E path with the per-head gate bias (GATE_BIAS).
extern "C" __global__ __launch_bounds__(64, 2) void hopf_qkn_seq_bwd_dk16_gate_q10_l3_bias_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const int16_t* __restrict__ saved_sh_basis,
    const void* __restrict__ saved_hmem,  // int16 (modes 1-4, Q10) or int32 (mode 5, Q18)
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_q_out,
    float* __restrict__ d_k_out,
    float* __restrict__ d_v_out,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    float* __restrict__ grad_w_sh_q,
    float* __restrict__ grad_w_sh_k,
    uint32_t* __restrict__ fuse_counts,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    const float* __restrict__ saved_kq_r,
    int32_t mem_mode,
    uint32_t* __restrict__ dhmem_gt4
) {
    hopf_qkn_seq_bwd_body<16, true, true, true, true>(saved_normed, saved_v_proj, saved_kq_sh, saved_sh_basis, saved_hmem, w_conv, w_sh_out, d_carrier, d_q_out, d_k_out, d_v_out, grad_w_conv, grad_w_sh_out, grad_w_sh_q, grad_w_sh_k, fuse_counts, slot, B, T, d_model, num_heads, saved_kq_r, mem_mode, dhmem_gt4);
}

/// B1: h4_routed_experts_bwd_deq_kernel with its two atomicAdd weight-gradient loops replaced by per-route rows for the
/// grouped GEMM (expert_grad_gemm_kernel). Route m = 2n + k writes, with the old loops' masks applied element by element:
///   gd_rows[m*d + i]     = g = s_dc[i]*wf when |g| > 5e-4, else 0 (the old grad_down term was g * s_hq[r])
///   gu_rows[m*inter + r] = s_dhid[r] when |s_dhid[r]| > 5e-4, else 0 (the old grad_up term was it * s_act[j])
///   hq_rows[m*inter + r] = s_hq[r]
/// The old loops also skipped s_hq[r] <= 0 and s_act[j] == 0, terms that add 0. Every other line is the old kernel's,
/// so d_carrier and d_gate_diff are bit-identical; grad_up and grad_down are not written here.
extern "C" __global__ __launch_bounds__(256, 2) void h4_routed_experts_bwd_deq_prep_kernel(
    const int8_t* __restrict__ act_i8,
    const int32_t* __restrict__ saved_hidden,
    const uint32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ expert_w_q15,
    const uint64_t* __restrict__ up_pos_unused,
    const uint64_t* __restrict__ up_neg_unused,
    const int16_t* __restrict__ up_scale_unused,
    const uint64_t* __restrict__ down_pos_unused,
    const uint64_t* __restrict__ down_neg_unused,
    const int16_t* __restrict__ down_scale_unused,
    const float* __restrict__ d_shared_din,
    float* __restrict__ d_carrier,
    float* __restrict__ grad_up,
    float* __restrict__ grad_down,
    float* __restrict__ d_gate_diff,
    int32_t N,
    int32_t d_model,
    int32_t inter,
    const float* __restrict__ up_deq,
    const float* __restrict__ down_deq,
    float* __restrict__ gd_rows,
    float* __restrict__ gu_rows,
    float* __restrict__ hq_rows
) {
    int n = blockIdx.x;
    if (n >= N) return;

    float inv_sqrt_d = rsqrtf(static_cast<float>(d_model));
    float inv_sqrt_h = rsqrtf(static_cast<float>(inter));

    __shared__ float s_act[512];
    __shared__ float s_dc[512];
    __shared__ float s_dhid[256];
    __shared__ float s_hq[256];
    __shared__ float s_din[512];
    __shared__ float s_rdot[256];

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_act[i] = static_cast<float>(act_i8[static_cast<size_t>(n) * d_model + i]) * (1.0f / 3.0f);
        s_dc[i] = d_carrier[static_cast<size_t>(n) * d_model + i];
        s_din[i] = (d_shared_din != nullptr) ? d_shared_din[static_cast<size_t>(n) * d_model + i] : 0.0f;
    }
    __syncthreads();

    float dot_k0 = 0.0f;
    float dot_k1 = 0.0f;

    for (int k = 0; k < 2; ++k) {
        uint32_t eid = expert_ids[static_cast<size_t>(n) * 2 + k];
        float wf = static_cast<float>(expert_w_q15[static_cast<size_t>(n) * 2 + k]) * (1.0f / 32768.0f);

        const float* eup = up_deq + static_cast<size_t>(eid) * inter * d_model;
        const float* edn = down_deq + static_cast<size_t>(eid) * d_model * inter;
        const size_t m = static_cast<size_t>(n) * 2 + k;

        float local_rdot = 0.0f;
        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            int32_t hv = saved_hidden[(static_cast<size_t>(n) * 2 + k) * inter + r];
            if (hv <= 0) {
                s_hq[r] = 0.0f;
                s_dhid[r] = 0.0f;
            } else {
                float hq = fminf(static_cast<float>((hv * 3 + 128) >> 8), 7.0f) * (1.0f / 3.0f);
                s_hq[r] = hq;
                float acc = 0.0f;
                for (int i = 0; i < d_model; ++i) {
                    acc += s_dc[i] * 2.0f * edn[static_cast<size_t>(i) * inter + r];
                }
                s_dhid[r] = acc * wf * inv_sqrt_d;
                local_rdot += acc * hq;
            }
        }
        s_rdot[threadIdx.x] = local_rdot;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_rdot[threadIdx.x] += s_rdot[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float dk_val = s_rdot[0] * inv_sqrt_d * inv_sqrt_h;
            if (k == 0) dot_k0 = dk_val; else dot_k1 = dk_val;
        }

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            float g = s_dc[i] * wf;
            gd_rows[m * d_model + i] = (fabsf(g) > 5e-4f) ? g : 0.0f;
        }

        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            float g = s_dhid[r];
            gu_rows[m * inter + r] = (fabsf(g) > 5e-4f) ? g : 0.0f;
            hq_rows[m * inter + r] = s_hq[r];
        }

        for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
            float acc = 0.0f;
            for (int r = 0; r < inter; ++r) {
                if (s_dhid[r] == 0.0f) continue;
                acc += s_dhid[r] * 2.0f * eup[static_cast<size_t>(r) * d_model + j];
            }
            s_din[j] += acc * inv_sqrt_h;
        }
        __syncthreads();
    }

    if (d_gate_diff != nullptr && threadIdx.x == 0) {
        d_gate_diff[n] = fminf(fmaxf((dot_k0 - dot_k1) * 0.5f, -1.0f), 1.0f);
    }

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        d_carrier[static_cast<size_t>(n) * d_model + i] =
            fminf(fmaxf(s_dc[i] + s_din[i] * 0.25f, -4.0f), 4.0f);
    }
}

// ---- B1: routed-expert weight gradients as a grouped GEMM (no atomics) ----
// Routes m = 2n + k are bucketed by expert with a stable counting sort in fixed-size chunks: count -> scan -> scatter.
// The order within each expert is the route order, so the GEMM's sums are deterministic run to run.

/// Thread c counts the experts of routes [c*chunk, (c+1)*chunk) into counts[c*ne .. +ne).
extern "C" __global__ void expert_route_count_kernel(
    const uint32_t* __restrict__ expert_ids, int32_t R, int32_t chunk, int32_t ne, int32_t* __restrict__ counts) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int nchunks = (R + chunk - 1) / chunk;
    if (c >= nchunks) return;
    int32_t* cc = counts + static_cast<size_t>(c) * ne;
    for (int e = 0; e < ne; ++e) cc[e] = 0;
    int end = min(R, (c + 1) * chunk);
    for (int m = c * chunk; m < end; ++m) {
        uint32_t e = expert_ids[m];
        if (e < static_cast<uint32_t>(ne)) cc[e] += 1;
    }
}

/// One block: thread e turns counts[c][e] into the exclusive offsets of chunk c within expert e (in place), and
/// starts[e] = first slot of expert e in perm (starts[ne] = number of routed slots).
extern "C" __global__ void expert_route_scan_kernel(int32_t* __restrict__ counts, int32_t nchunks, int32_t ne, int32_t* __restrict__ starts) {
    __shared__ int32_t tot[256];
    int e = threadIdx.x;
    if (e < ne) {
        int32_t run = 0;
        for (int c = 0; c < nchunks; ++c) {
            int32_t v = counts[static_cast<size_t>(c) * ne + e];
            counts[static_cast<size_t>(c) * ne + e] = run;
            run += v;
        }
        tot[e] = run;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t s = 0;
        for (int i = 0; i < ne; ++i) { starts[i] = s; s += tot[i]; }
        starts[ne] = s;
    }
}

/// Thread c writes its chunk's routes, in order, to perm[starts[e] + offset], advancing its own offsets.
extern "C" __global__ void expert_route_scatter_kernel(
    const uint32_t* __restrict__ expert_ids, int32_t R, int32_t chunk, int32_t ne,
    int32_t* __restrict__ offs, const int32_t* __restrict__ starts, int32_t* __restrict__ perm) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int nchunks = (R + chunk - 1) / chunk;
    if (c >= nchunks) return;
    int32_t* oc = offs + static_cast<size_t>(c) * ne;
    int end = min(R, (c + 1) * chunk);
    for (int m = c * chunk; m < end; ++m) {
        uint32_t e = expert_ids[m];
        if (e < static_cast<uint32_t>(ne)) {
            perm[starts[e] + oc[e]] = m;
            oc[e] += 1;
        }
    }
}

/// out[e][p][q] = sum over the routes m of expert e (in perm order) of X[m][p] * Y(m)[q], for P x Q outputs per expert.
///   y_act == 0: Y(m) = y_f32[m*Q ..]                       (grad_down: X = gd_rows [R][d], Y = hq_rows [R][inter])
///   y_act == 1: Y(m) = y_i8[(m >> 1)*Q ..] * (1/3)        (grad_up:   X = gu_rows [R][inter], Y = the token's act_i8 [N][d])
/// Grid (P/64 * Q/64, ne), 256 threads, a 64 x 64 output tile per block, 4 x 4 per thread, 16 routes per shared-memory stage.
/// P and Q must be multiples of 64. Each output is written once (stored, not added).
extern "C" __global__ __launch_bounds__(256) void expert_grad_gemm_kernel(
    const float* __restrict__ X, const float* __restrict__ y_f32, const int8_t* __restrict__ y_i8, int32_t y_act,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ starts, float* __restrict__ out, int32_t P, int32_t Q) {
    __shared__ float Xs[16][64];
    __shared__ float Ys[16][64];
    const int e = blockIdx.y;
    const int qt = Q / 64;
    const int p0 = (blockIdx.x / qt) * 64;
    const int q0 = (blockIdx.x % qt) * 64;
    const int tx = threadIdx.x & 15;   // q microtile
    const int ty = threadIdx.x >> 4;   // p microtile
    const int s0 = starts[e], s1 = starts[e + 1];
    float acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;
    for (int m0 = s0; m0 < s1; m0 += 16) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int idx = threadIdx.x + l * 256;   // 0..1023
            int kk = idx >> 6, col = idx & 63;
            int mm = m0 + kk;
            float xv = 0.0f, yv = 0.0f;
            if (mm < s1) {
                int m = perm[mm];
                xv = X[static_cast<size_t>(m) * P + p0 + col];
                yv = y_act ? static_cast<float>(y_i8[static_cast<size_t>(m >> 1) * Q + q0 + col]) * (1.0f / 3.0f)
                           : y_f32[static_cast<size_t>(m) * Q + q0 + col];
            }
            Xs[kk][col] = xv;
            Ys[kk][col] = yv;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float xr[4], yr[4];
            #pragma unroll
            for (int a = 0; a < 4; ++a) xr[a] = Xs[kk][ty * 4 + a];
            #pragma unroll
            for (int b = 0; b < 4; ++b) yr[b] = Ys[kk][tx * 4 + b];
            #pragma unroll
            for (int a = 0; a < 4; ++a)
                #pragma unroll
                for (int b = 0; b < 4; ++b) acc[a][b] += xr[a] * yr[b];
        }
        __syncthreads();
    }
    float* o = out + static_cast<size_t>(e) * P * Q;
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b) o[static_cast<size_t>(p0 + ty * 4 + a) * Q + q0 + tx * 4 + b] = acc[a][b];
}

// ---- B2(a): weight-gradient reductions as tiled kernels in the same summation order (bit-identical) ----
// Each replaced kernel (ro_proj_grad, shared_expert_grad_up/_down, full_readout_grad_voc) gives every output one
// accumulator that adds its terms in increasing token order n = 0..N-1. These kernels keep exactly that: one accumulator
// per output, tokens in increasing order, the same skip conditions and the same expressions (so the same FMA contractions),
// but a 64 (p) x 64 (q) output tile per block reads each input once per tile instead of once per output row.
//   MODE 0: out[p][q] = sum_n [A != 0] A * B,   A = a_f32[n*lda + p], B = b_i8[n*ldb + q] * (1/3)        (ro_proj_grad)
//   MODE 1: out[p][q] = sum_n [hv > 0] A * hq,  A = a_f32[n*lda + p], hq from hv = b_i32[n*ldb + q]     (shared down)
//   MODE 2: MODE 0 plus out_bias[p] = sum_n [A != 0] A                                                  (readout + bias)
// 256 threads. BM = 64: 64 x 64 tile, 4 x 4 outputs per thread, 16 tokens per stage; BM = 32: 32 x 32 tile, 2 x 2 per thread,
// 32 tokens per stage (more blocks for small outputs: the token order cannot be split). Rows p < P, columns q < Q (any sizes).
template <int MODE, int BM>
__device__ __forceinline__ void seqred_tile_body(
    const float* __restrict__ a_f32, int32_t lda, const int8_t* __restrict__ b_i8, const int32_t* __restrict__ b_i32,
    int32_t ldb, float* __restrict__ out, float* __restrict__ out_bias, int32_t N, int32_t P, int32_t Q) {
    constexpr int TT = BM / 16;    // outputs per thread per dimension
    constexpr int KS = 1024 / BM;  // tokens per shared-memory stage
    __shared__ float As[KS][BM];
    __shared__ float Bs[KS][BM];
    const int qt = (Q + BM - 1) / BM;
    const int p0 = (blockIdx.x / qt) * BM;
    const int q0 = (blockIdx.x % qt) * BM;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    float acc[TT][TT];
    float bacc[TT];
    #pragma unroll
    for (int a = 0; a < TT; ++a) {
        bacc[a] = 0.0f;
        #pragma unroll
        for (int b = 0; b < TT; ++b) acc[a][b] = 0.0f;
    }
    for (int n0 = 0; n0 < N; n0 += KS) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx = threadIdx.x + l * 256;
            const int kk = idx / BM, col = idx % BM, n = n0 + kk, p = p0 + col, q = q0 + col;
            float av = 0.0f;
            float bv = (MODE == 1) ? -1.0f : 0.0f;
            if (n < N && p < P) av = a_f32[static_cast<size_t>(n) * lda + p];
            if (n < N && q < Q) {
                if (MODE == 1) {
                    int32_t hv = b_i32[static_cast<size_t>(n) * ldb + q];
                    if (hv > 0) bv = fminf(static_cast<float>((hv * 3 + 128) >> 8), 7.0f) * (1.0f / 3.0f);
                } else {
                    bv = static_cast<float>(b_i8[static_cast<size_t>(n) * ldb + q]) * (1.0f / 3.0f);
                }
            }
            As[kk][col] = av;
            Bs[kk][col] = bv;
        }
        __syncthreads();
        const int kmax = min(KS, N - n0);
        for (int kk = 0; kk < kmax; ++kk) {
            float ar[TT], br[TT];
            #pragma unroll
            for (int a = 0; a < TT; ++a) ar[a] = As[kk][ty * TT + a];
            #pragma unroll
            for (int b = 0; b < TT; ++b) br[b] = Bs[kk][tx * TT + b];
            #pragma unroll
            for (int a = 0; a < TT; ++a) {
                #pragma unroll
                for (int b = 0; b < TT; ++b) {
                    if (MODE == 1) {
                        if (br[b] >= 0.0f) acc[a][b] += ar[a] * br[b];
                    } else {
                        if (ar[a] != 0.0f) acc[a][b] += ar[a] * br[b];
                    }
                }
                if (MODE == 2) {
                    if (ar[a] != 0.0f) bacc[a] += ar[a];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int a = 0; a < TT; ++a) {
        const int p = p0 + ty * TT + a;
        if (p >= P) continue;
        #pragma unroll
        for (int b = 0; b < TT; ++b) {
            const int q = q0 + tx * TT + b;
            if (q < Q) out[static_cast<size_t>(p) * Q + q] = acc[a][b];
        }
        if (MODE == 2 && q0 == 0 && tx == 0) out_bias[p] = bacc[a];
    }
}

/// B2(a) for ro_proj_grad_kernel's four uses (ro_proj, W_q, W_k, W_v): grad[p][q] for p < P rows (row stride of d_act is lda),
/// q < Q = d_model. Grid ceil(P/64) * ceil(Q/64), 256 threads.
extern "C" __global__ __launch_bounds__(256) void seqred_proj_grad_kernel(
    const float* __restrict__ d_act, const int8_t* __restrict__ act_i8, float* __restrict__ grad,
    int32_t N, int32_t d_model, int32_t lda, int32_t P) {
    seqred_tile_body<0, 64>(d_act, lda, act_i8, nullptr, d_model, grad, nullptr, N, P, d_model);
}
extern "C" __global__ __launch_bounds__(256) void seqred_proj_grad32_kernel(
    const float* __restrict__ d_act, const int8_t* __restrict__ act_i8, float* __restrict__ grad,
    int32_t N, int32_t d_model, int32_t lda, int32_t P) {
    seqred_tile_body<0, 32>(d_act, lda, act_i8, nullptr, d_model, grad, nullptr, N, P, d_model);
}

/// B2(a) for shared_expert_grad_down_kernel: grad[i][r], i < d_model, r < s_inter. Grid ceil(d/64) * ceil(s_inter/64).
extern "C" __global__ __launch_bounds__(256) void seqred_shared_down_grad_kernel(
    const float* __restrict__ d_carrier, const int32_t* __restrict__ saved_shared_hidden, float* __restrict__ grad,
    int32_t N, int32_t d_model, int32_t s_inter) {
    seqred_tile_body<1, 64>(d_carrier, d_model, nullptr, saved_shared_hidden, s_inter, grad, nullptr, N, d_model, s_inter);
}
extern "C" __global__ __launch_bounds__(256) void seqred_shared_down_grad32_kernel(
    const float* __restrict__ d_carrier, const int32_t* __restrict__ saved_shared_hidden, float* __restrict__ grad,
    int32_t N, int32_t d_model, int32_t s_inter) {
    seqred_tile_body<1, 32>(d_carrier, d_model, nullptr, saved_shared_hidden, s_inter, grad, nullptr, N, d_model, s_inter);
}

/// B2(a) for full_readout_grad_voc_kernel: grad_voc[v][j] and grad_voc_bias[v]. Grid ceil(vocab/64) * ceil(ro_dim/64).
extern "C" __global__ __launch_bounds__(256) void seqred_readout_grad_kernel(
    const float* __restrict__ d_logits, const int8_t* __restrict__ ro_act_i8, float* __restrict__ grad_voc,
    float* __restrict__ grad_voc_bias, int32_t N, int32_t ro_dim, int32_t vocab_size) {
    seqred_tile_body<2, 64>(d_logits, vocab_size, ro_act_i8, nullptr, ro_dim, grad_voc, grad_voc_bias, N, vocab_size, ro_dim);
}

/// B2(a) for h4_content_router_grad_kernel: the same sums over only each expert's own routes, taken from the stable expert
/// buckets (perm in increasing route order m = 2n + k, so tokens in increasing n). The old kernel's per-token rule is kept:
/// slot 0 adds, slot 1 subtracts unless slot 0 already holds the same expert. Grid (num_experts), 256 threads.
extern "C" __global__ __launch_bounds__(256) void h4_router_grad_bucketed_kernel(
    const int8_t* __restrict__ act_i8, const uint32_t* __restrict__ expert_ids, const float* __restrict__ d_gate_diff,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ starts, float* __restrict__ grad_w_gate,
    int32_t d_model, int32_t num_experts) {
    const int e = blockIdx.x;
    if (e >= num_experts) return;
    const uint32_t eu = static_cast<uint32_t>(e);
    const int s0 = starts[e], s1 = starts[e + 1];
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        float acc = 0.0f;
        for (int s = s0; s < s1; ++s) {
            const int m = perm[s];
            const int n = m >> 1;
            float x = static_cast<float>(act_i8[static_cast<size_t>(n) * d_model + j]) * (1.0f / 3.0f);
            if ((m & 1) == 0) {
                acc += d_gate_diff[n] * x;
            } else if (expert_ids[static_cast<size_t>(n) * 2] != eu) {
                acc -= d_gate_diff[n] * x;
            }
        }
        grad_w_gate[static_cast<size_t>(e) * d_model + j] = acc;
    }
}

// ---- B2(c): the v10 AdamW commit split in two (bit-identical) ----
// adamw_ste_commit_v10_kernel runs one block per row; its quantize phase then uses only cols/64 threads of 256 (8 or 3).
// The update phase below is that kernel's code unchanged (same per-row early return when every |g| is 0, same element math),
// recording in row_touched[r] whether the row was updated. The quantize kernel then runs the same
// e8_ste_quantize_group64_v10 on the same shadow values with one thread per 64-weight group across the whole grid,
// skipping rows the update left untouched (row_touched == nullptr: every row, the init_only case).
extern "C" __global__ __launch_bounds__(256, 2) void adamw_v10_update_kernel(
    float* __restrict__ shadow,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grad,
    float* __restrict__ deq_unused,
    int32_t rows,
    int32_t cols,
    float lr,
    float inv_tokens,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    int32_t max_row_scale,
    int32_t code_unused,
    int32_t init_only_unused,
    uint8_t* __restrict__ idx_unused,
    uint8_t* __restrict__ q_unused,
    uint16_t* __restrict__ g_unused,
    int* __restrict__ overflow_unused,
    uint8_t* __restrict__ row_touched
) {
    int r = blockIdx.x;
    if (r >= rows) return;

    __shared__ float s_red[256];
    float* s_row = shadow + static_cast<size_t>(r) * cols;
    float* m_row = m_buf + static_cast<size_t>(r) * cols;
    float* v_row = v_buf + static_cast<size_t>(r) * cols;
    const float* g_row = grad + static_cast<size_t>(r) * cols;

    float local_g = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_g += fabsf(g_row[c]);
    }
    s_red[threadIdx.x] = local_g;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    if (s_red[0] == 0.0f) {
        if (threadIdx.x == 0) row_touched[r] = 0;
        return;
    }

    float max_w = fminf(4.0f, static_cast<float>(max_row_scale) / 256.0f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float g = fminf(fmaxf(g_row[c] * inv_tokens, -2.0f), 2.0f);
        float m = 0.9f * m_row[c] + 0.1f * g;
        float v = 0.999f * v_row[c] + 0.001f * g * g;
        m_row[c] = m;
        v_row[c] = v;
        float step = (m * bc1_inv) / (sqrtf(v * bc2_inv) + 1e-6f);
        float w = s_row[c] * (1.0f - lr * weight_decay) - lr * step;
        w = fminf(fmaxf(w, -max_w), max_w);
        s_row[c] = w;
    }
    if (threadIdx.x == 0) row_touched[r] = 1;
}

/// One thread per 64-weight group (grid ceil(rows * cols/64 / 256), 256 threads): adamw_ste_commit_v10_kernel's quantize phase.
extern "C" __global__ __launch_bounds__(256) void e8v10_quantize_rows_kernel(
    const float* __restrict__ shadow,
    float* __restrict__ deq,
    uint8_t* __restrict__ idx_plane,
    uint8_t* __restrict__ q_plane,
    uint16_t* __restrict__ g_plane,
    int* __restrict__ overflow_count,
    int32_t rows,
    int32_t cols,
    const uint8_t* __restrict__ row_touched
) {
    const int ngroups = cols >> 6;
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= static_cast<long long>(rows) * ngroups) return;
    const int r = static_cast<int>(gid / ngroups);
    const int gi = static_cast<int>(gid % ngroups);
    if (row_touched != nullptr && row_touched[r] == 0) return;
    float w64[64];
    float q64[64];
    const float* src = shadow + static_cast<size_t>(r) * cols + gi * 64;
    for (int c = 0; c < 64; ++c) w64[c] = src[c];
    size_t gidx = static_cast<size_t>(r) * ngroups + gi;
    int ovf = 0;
    e8_ste_quantize_group64_v10(
        w64, q64, idx_plane + gidx * 16, q_plane + gidx * 4, g_plane + gidx, &ovf);
    if (ovf) atomicAdd(overflow_count, 1);
    float* dst = deq + static_cast<size_t>(r) * cols + gi * 64;
    for (int c = 0; c < 64; ++c) dst[c] = q64[c];
}

// ---- B2(b): the v10 routed-expert forward on INT8 tensor cores (exact integers, bit-identical) ----
// h4_routed_experts_fwd_e8v10_kernel computes, per route (token n, slot k, expert e), exact int64 dot products
// acc = sum_c a[c] * W~[c] with W~ = e8v10_wint(deq) = G * q1 * (2 R1 + R2), G the group's u16 scale (weight_codes_ste.cuh:
// q64 = G*q1*v/524288, exact in f32). So W~ = G * w8 with |w8| = |q1 * v| <= 15 * 6 = 90, and
// acc = sum_groups G_g * (sum_{c in g} a[c] * w8[c]): a 64-wide int8 x int8 dot product (|partial| <= 7 * 90 * 64) per group,
// then an exact int64 multiply-add. The routes are taken per expert from the stable buckets, so each expert's weights are read
// once per 64-route tile instead of once per token, and the 16x16x16 s8 products run on tensor cores (wmma).
#include <mma.h>

/// w8[x] = wint / G with wint = rint(deq[x] * 524288) and G = g_plane[x / 64] (one thread per weight). Sets *bad when a
/// weight is not G times an int8 (deq not decoded from its planes), which the trainer refuses.
extern "C" __global__ __launch_bounds__(256) void e8v10_pack_i8_kernel(
    const float* __restrict__ deq, const uint16_t* __restrict__ g_plane, int8_t* __restrict__ w8, long long total,
    int* __restrict__ bad) {
    const long long x = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (x >= total) return;
    const int64_t wint = e8v10_wint(deq[x]);
    const int64_t G = g_plane[x >> 6];
    int64_t q = 0;
    bool ok;
    if (G == 0) {
        ok = (wint == 0);
    } else {
        q = wint / G;
        ok = (q * G == wint) && q >= -127 && q <= 127;
    }
    if (!ok) atomicOr(bad, 1);
    w8[x] = static_cast<int8_t>(q);
}

/// MODE 0 (up):   A[m][c] = act_i8[(route >> 1) * K + c], weights up w8 [e][N = inter][K = d];
///                hv = acc > 0 ? min(acc >> 16, 4096) : 0 -> saved_hidden[route * N + r] (if non-null) and hq8[route * N + r]
///                = the 0..7 magnitude the old kernel feeds the down product.
/// MODE 1 (down): A[m][c] = hq8[route * K + c], weights down w8 [e][N = d][K = inter];
///                contrib[route * N + i] = (int32)(((acc >> 18) * w_q15[route]) >> 15).
/// Grid (num_experts, N / 64), 128 threads (4 warps, each a 32 x 32 quadrant of the 64 x 64 tile). K, N multiples of 64.
template <int MODE>
__device__ __forceinline__ void expert_fwd_i8_body(
    const int8_t* __restrict__ a_src, const int8_t* __restrict__ w8, const uint16_t* __restrict__ g_plane,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ starts, const int32_t* __restrict__ expert_w_q15,
    int32_t* __restrict__ saved_hidden, int8_t* __restrict__ hq8, int32_t* __restrict__ contrib, int32_t N, int32_t K) {
    using namespace nvcuda;
    // One [64][16] slice per 16-wide k step, so every wmma pointer is 32-byte aligned as load_matrix_sync requires.
    __shared__ __align__(32) int8_t As[4][64][16];
    __shared__ __align__(32) int8_t Bs[4][64][16];
    __shared__ __align__(32) int32_t Ps[64][72];
    __shared__ int64_t Gs[64];
    const int e = blockIdx.x;
    const int n0 = blockIdx.y * 64;
    const int s0 = starts[e], s1 = starts[e + 1];
    const int warp = threadIdx.x >> 5;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int ngr = K >> 6;
    const int8_t* we = w8 + static_cast<size_t>(e) * N * K;
    const uint16_t* ge = g_plane + static_cast<size_t>(e) * N * ngr;
    for (int mt = s0; mt < s1; mt += 64) {
        int64_t tot[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) tot[j] = 0;
        for (int kc = 0; kc < ngr; ++kc) {
            // 64 rows x 64 bytes for A and for B: 256 16-byte chunks each, 2 per thread.
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int ch = threadIdx.x + l * 128;
                const int row = ch >> 2, col = (ch & 3) * 16;
                const int s = mt + row;
                int4 av = make_int4(0, 0, 0, 0);
                if (s < s1) {
                    const int route = perm[s];
                    const size_t arow = (MODE == 0) ? static_cast<size_t>(route >> 1) : static_cast<size_t>(route);
                    av = *reinterpret_cast<const int4*>(a_src + arow * K + kc * 64 + col);
                }
                *reinterpret_cast<int4*>(&As[col >> 4][row][0]) = av;
                *reinterpret_cast<int4*>(&Bs[col >> 4][row][0]) =
                    *reinterpret_cast<const int4*>(we + static_cast<size_t>(n0 + row) * K + kc * 64 + col);
            }
            if (threadIdx.x < 64) Gs[threadIdx.x] = ge[static_cast<size_t>(n0 + threadIdx.x) * ngr + kc];
            __syncthreads();
            wmma::fragment<wmma::accumulator, 16, 16, 16, int> c[2][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0);
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fb[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &As[kk >> 4][wm + i * 16][0], 16);
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &Bs[kk >> 4][wn + j * 16][0], 16);
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], fa[i], fb[j], c[i][j]);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::store_matrix_sync(&Ps[wm + i * 16][wn + j * 16], c[i][j], 72, wmma::mem_row_major);
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int x = threadIdx.x + j * 128;
                const int m = x >> 6, nn = x & 63;
                tot[j] += Gs[nn] * static_cast<int64_t>(Ps[m][nn]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int x = threadIdx.x + j * 128;
            const int m = x >> 6, nn = x & 63;
            const int s = mt + m;
            if (s >= s1) continue;
            const int route = perm[s];
            const int64_t acc = tot[j];
            const size_t o = static_cast<size_t>(route) * N + n0 + nn;
            if (MODE == 0) {
                int32_t hv = 0;
                if (acc > 0) {
                    int64_t h = acc >> 16;
                    hv = (h >= 4096) ? 4096 : static_cast<int32_t>(h);
                }
                if (saved_hidden != nullptr) saved_hidden[o] = hv;
                int32_t mag = 0;
                if (hv > 0) {
                    mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                }
                hq8[o] = static_cast<int8_t>(mag);
            } else {
                const int64_t scaled = acc >> 18;
                contrib[o] = static_cast<int32_t>((scaled * static_cast<int64_t>(expert_w_q15[route])) >> 15);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void expert_fwd_up_i8_kernel(
    const int8_t* __restrict__ act_i8, const int8_t* __restrict__ up_w8, const uint16_t* __restrict__ up_g,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ starts, int32_t* __restrict__ saved_hidden,
    int8_t* __restrict__ hq8, int32_t inter, int32_t d_model) {
    expert_fwd_i8_body<0>(act_i8, up_w8, up_g, perm, starts, nullptr, saved_hidden, hq8, nullptr, inter, d_model);
}

extern "C" __global__ __launch_bounds__(128) void expert_fwd_down_i8_kernel(
    const int8_t* __restrict__ hq8, const int8_t* __restrict__ down_w8, const uint16_t* __restrict__ down_g,
    const int32_t* __restrict__ perm, const int32_t* __restrict__ starts, const int32_t* __restrict__ expert_w_q15,
    int32_t* __restrict__ contrib, int32_t d_model, int32_t inter) {
    expert_fwd_i8_body<1>(hq8, down_w8, down_g, perm, starts, expert_w_q15, nullptr, nullptr, contrib, d_model, inter);
}

/// B2(b): h4_routed_experts_fwd_e8v10_kernel with its routed part (4b) taken from contrib, written per route by
/// expert_fwd_down_i8_kernel; the shared expert and the carrier update are that kernel's code. Same parameters plus contrib.
extern "C" __global__ __launch_bounds__(256, 2) void h4_experts_combine_e8v10_kernel(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const uint32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ expert_w_q15,
    const uint64_t* __restrict__ shared_up_pos,
    const uint64_t* __restrict__ shared_up_neg,
    const int16_t* __restrict__ shared_up_scale,
    const uint64_t* __restrict__ shared_dn_pos,
    const uint64_t* __restrict__ shared_dn_neg,
    const int16_t* __restrict__ shared_dn_scale,
    const uint64_t* __restrict__ up_pos_unused,
    const uint64_t* __restrict__ up_neg_unused,
    const int16_t* __restrict__ up_scale_unused,
    const uint64_t* __restrict__ down_pos_unused,
    const uint64_t* __restrict__ down_neg_unused,
    const int16_t* __restrict__ down_scale_unused,
    int32_t* __restrict__ carriers,
    int32_t* __restrict__ saved_shared_hidden,
    int32_t* __restrict__ saved_hidden,
    int32_t N,
    int32_t d_model,
    int32_t s_inter,
    int32_t inter,
    const float* __restrict__ up_deq,             // [num_experts * inter * d_model]
    const float* __restrict__ down_deq,
    const int32_t* __restrict__ contrib           // [N * 2 * d_model]
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int wpr_sh = s_inter >> 6;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_hid[512];
    __shared__ uint64_t s_hp[24];
    __shared__ int32_t s_exp_out[512];
    __shared__ int32_t s_a[512];
    __shared__ int32_t s_hq[512];

    int total_ap = ACT_PLANES * wpr_d;
    if (threadIdx.x < total_ap) {
        size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_exp_out[i] = 0;
    }
    __syncthreads();

    // Signed INT4 activation a[j] = sum_p 2^p (pos_p[j] - neg_p[j]), the value dot_int4_planes uses.
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        int a = 0;
        for (int p = 0; p < ACT_PLANES; ++p) {
            a += (static_cast<int>((s_ap[p * wpr_d + w] >> bit) & 1ULL)
                - static_cast<int>((s_an[p * wpr_d + w] >> bit) & 1ULL)) << p;
        }
        s_a[j] = a;
    }

    // 4a. Always-on shared 2-bit expert: identical to h4_routed_experts_fwd_kernel.
    if (s_inter > 0) {
        for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
            int base = r * wpr_d;
            int32_t raw = dot_int4_planes(shared_up_pos + base, shared_up_neg + base, s_ap, s_an, wpr_d);
            int32_t hv = (raw > 0) ? clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_up_scale[r])) >> 6, 0, 4096) : 0;
            s_hid[r] = hv;
            if (saved_shared_hidden != nullptr) {
                saved_shared_hidden[static_cast<size_t>(n) * s_inter + r] = hv;
            }
        }
        __syncthreads();

        if (threadIdx.x < wpr_sh) {
            int w = threadIdx.x;
            int base = w << 6;
            uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
            for (int bit = 0; bit < 64; ++bit) {
                int32_t hv = s_hid[base + bit];
                if (hv > 0) {
                    int32_t mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                    if (mag > 0) {
                        uint64_t mask = 1ULL << bit;
                        if (mag & 1) p0 |= mask;
                        if (mag & 2) p1 |= mask;
                        if (mag & 4) p2 |= mask;
                    }
                }
            }
            s_hp[w] = p0;
            s_hp[wpr_sh + w] = p1;
            s_hp[2 * wpr_sh + w] = p2;
        }
        __syncthreads();

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            int base = i * wpr_sh;
            int32_t raw = dot_uint4_planes(shared_dn_pos + base, shared_dn_neg + base, s_hp, wpr_sh);
            s_exp_out[i] += static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_dn_scale[i])) >> 8);
        }
    }
    __syncthreads();

    // 4b. Routed experts: the per-route contributions, added in slot order k = 0, 1 as the old kernel does.
    for (int k = 0; k < 2; ++k) {
        const int32_t* cr = contrib + (static_cast<size_t>(n) * 2 + k) * d_model;
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) s_exp_out[i] += cr[i];
    }
    __syncthreads();

    int32_t* c_ptr = carriers + static_cast<size_t>(n) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        int32_t exp_clamped = clamp_i32(static_cast<int64_t>(s_exp_out[i]), -512, 512);
        c_ptr[i] = clamp_i32(static_cast<int64_t>(c_ptr[i]) + static_cast<int64_t>(exp_clamped), -32767, 32767);
    }
}

// ---- B2(d): the ternary input-gradient kernels with TOK tokens per block (bit-identical) ----
// v_proj_bwd_add_dcarrier_kernel and qk_proj_bwd_add_dcarrier_kernel run one block per token
// and decode every ternary weight once per token. These versions run TOK tokens per block: each weight is decoded once and used
// for all TOK tokens, while every (token, output) keeps its own accumulator, the same inner order (i, r ascending), the same
// skip conditions and the same expressions. Grid ceil(N / TOK), 256 threads. d_model <= 512, s_inter <= 512, qk_dim <= 128.
#define B2_TOK 8

extern "C" __global__ __launch_bounds__(256) void v_proj_bwd_add_dcarrier_tok_kernel(
    const float* __restrict__ d_v,
    const uint64_t* __restrict__ wv_pos,
    const uint64_t* __restrict__ wv_neg,
    const int16_t* __restrict__ wv_scale,
    float* __restrict__ d_carrier,
    int32_t N,
    int32_t d_model
) {
    const int n0 = blockIdx.x * B2_TOK;
    if (n0 >= N) return;
    const int nt = min(B2_TOK, N - n0);
    int wpr_d = d_model >> 6;
    __shared__ float s_dv[B2_TOK][512];
    for (int x = threadIdx.x; x < nt * d_model; x += blockDim.x) {
        const int t = x / d_model, r = x % d_model;
        s_dv[t][r] = d_v[static_cast<size_t>(n0 + t) * d_model + r]
                   * (static_cast<float>(wv_scale[r]) * (1.0f / 256.0f));
    }
    __syncthreads();

    float inv_sqrt_d = rsqrtf(static_cast<float>(d_model));
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        float acc[B2_TOK];
        #pragma unroll
        for (int t = 0; t < B2_TOK; ++t) acc[t] = 0.0f;
        for (int r = 0; r < d_model; ++r) {
            int base = r * wpr_d + w;
            int wt = static_cast<int>((wv_pos[base] >> bit) & 1ULL)
                   - static_cast<int>((wv_neg[base] >> bit) & 1ULL);
            if (wt != 0) {
                #pragma unroll
                for (int t = 0; t < B2_TOK; ++t) {
                    if (t < nt) acc[t] += s_dv[t][r] * static_cast<float>(wt);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < B2_TOK; ++t) {
            if (t < nt) {
                size_t idx = static_cast<size_t>(n0 + t) * d_model + j;
                d_carrier[idx] = fminf(fmaxf(d_carrier[idx] + acc[t] * inv_sqrt_d * 0.5f, -4.0f), 4.0f);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void qk_proj_bwd_add_dcarrier_tok_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_k,
    const uint64_t* __restrict__ wq_pos,
    const uint64_t* __restrict__ wq_neg,
    const int16_t* __restrict__ wq_scale,
    const uint64_t* __restrict__ wk_pos,
    const uint64_t* __restrict__ wk_neg,
    const int16_t* __restrict__ wk_scale,
    float* __restrict__ d_carrier,
    int32_t N,
    int32_t d_model,
    int32_t qk_dim
) {
    const int n0 = blockIdx.x * B2_TOK;
    if (n0 >= N) return;
    const int nt = min(B2_TOK, N - n0);
    int wpr_d = d_model >> 6;
    __shared__ float s_dq[B2_TOK][128];
    __shared__ float s_dk[B2_TOK][128];
    for (int x = threadIdx.x; x < nt * qk_dim; x += blockDim.x) {
        const int t = x / qk_dim, r = x % qk_dim;
        s_dq[t][r] = d_q[static_cast<size_t>(n0 + t) * qk_dim + r]
                   * (static_cast<float>(wq_scale[r]) * (1.0f / 256.0f));
        s_dk[t][r] = d_k[static_cast<size_t>(n0 + t) * qk_dim + r]
                   * (static_cast<float>(wk_scale[r]) * (1.0f / 256.0f));
    }
    __syncthreads();

    float inv_sqrt = rsqrtf(static_cast<float>(qk_dim));
    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        float acc[B2_TOK];
        #pragma unroll
        for (int t = 0; t < B2_TOK; ++t) acc[t] = 0.0f;
        for (int r = 0; r < qk_dim; ++r) {
            int base = r * wpr_d + w;
            int wt_q = static_cast<int>((wq_pos[base] >> bit) & 1ULL)
                     - static_cast<int>((wq_neg[base] >> bit) & 1ULL);
            int wt_k = static_cast<int>((wk_pos[base] >> bit) & 1ULL)
                     - static_cast<int>((wk_neg[base] >> bit) & 1ULL);
            #pragma unroll
            for (int t = 0; t < B2_TOK; ++t) {
                if (t < nt) {
                    if (wt_q != 0) acc[t] += s_dq[t][r] * static_cast<float>(wt_q);
                    if (wt_k != 0) acc[t] += s_dk[t][r] * static_cast<float>(wt_k);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < B2_TOK; ++t) {
            if (t < nt) {
                size_t idx = static_cast<size_t>(n0 + t) * d_model + j;
                d_carrier[idx] = fminf(fmaxf(d_carrier[idx] + acc[t] * inv_sqrt * 0.25f, -4.0f), 4.0f);
            }
        }
    }
}

/// Four consecutive floats from shared memory in one vector load (the same values as four scalar loads).
__device__ __forceinline__ void ld_f4(float (&r)[4], const float* p) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
}

// ---- B2(e): h4_routed_experts_bwd_deq_prep_kernel's expert products over the expert buckets (bit-identical) ----
// The prep kernel reads each route's decoded expert matrices once per token. Its two expert-dependent sums are per-output
// sequential chains, so they run here per expert over 64-route x 64-output tiles in the same order and expressions:
//   P1 (MODE 0): acc[m][r] = sum_{i ascending} dc[n][i] * 2 * down[e][i][r]                      (K = d, Q = inter)
//                then, as the old kernel: hv <= 0 -> dhid = 0, hq = 0, rdot term 0; else hq = mag/3, dhid = acc*wf*inv_sqrt_d,
//                rdot term = 0 + acc * hq (each thread of the old block held one r, inter <= 256).
//   P2 (MODE 1): acc[m][j] = sum_{r ascending, dhid != 0} dhid[m][r] * 2 * up[e][r][j]           (K = inter, Q = d)
// h4_experts_bwd_combine_kernel then does the old per-token rest: the 256-wide rdot tree, the slot-ordered s_din adds, the
// gd_rows mask, d_gate_diff and the d_carrier update. Grid (num_experts, Q / 64), 256 threads (4 x 4 outputs each).
template <int MODE>
__device__ __forceinline__ void exbwd_tile_body(
    const float* __restrict__ a_src, const float* __restrict__ w_all, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts, int32_t K, int32_t Q,
    const int32_t* __restrict__ saved_hidden, const int32_t* __restrict__ expert_w_q15,
    float* __restrict__ gu_rows, float* __restrict__ hq_rows, float* __restrict__ dhid_rows, float* __restrict__ rd_rows,
    float* __restrict__ din_rows) {
    __shared__ __align__(16) float As[16][68];
    __shared__ __align__(16) float Bs[16][64];
    __shared__ int s_route[64];
    const int e = blockIdx.x;
    const int q0 = blockIdx.y * 64;
    const int s0 = starts[e], s1 = starts[e + 1];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const float* we = w_all + static_cast<size_t>(e) * K * Q;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(K));
    for (int mt = s0; mt < s1; mt += 64) {
        __syncthreads();
        if (threadIdx.x < 64) s_route[threadIdx.x] = (mt + threadIdx.x < s1) ? perm[mt + threadIdx.x] : -1;
        __syncthreads();
        float acc[4][4];
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 16) {
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = threadIdx.x + l * 256;
                const int kk = idx & 15, col = idx >> 4;
                const int route = s_route[col];
                float av = 0.0f;
                if (route >= 0 && k0 + kk < K) {
                    const size_t row = (MODE == 0) ? static_cast<size_t>(route >> 1) : static_cast<size_t>(route);
                    av = a_src[row * K + k0 + kk];
                }
                As[kk][col] = av;
                const int kb = idx >> 6, qb = idx & 63;
                Bs[kb][qb] = (k0 + kb < K) ? we[static_cast<size_t>(k0 + kb) * Q + q0 + qb] : 0.0f;
            }
            __syncthreads();
            const int kmax = min(16, K - k0);
            for (int kk = 0; kk < kmax; ++kk) {
                float ar[4], br[4];
                ld_f4(ar, &As[kk][ty * 4]);
                ld_f4(br, &Bs[kk][tx * 4]);
                #pragma unroll
                for (int a = 0; a < 4; ++a) {
                    if (MODE == 1 && ar[a] == 0.0f) continue;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) acc[a][b] += ar[a] * 2.0f * br[b];
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int route = s_route[ty * 4 + a];
            if (route < 0) continue;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int q = q0 + tx * 4 + b;
                const size_t o = static_cast<size_t>(route) * Q + q;
                if (MODE == 0) {
                    const int32_t hv = saved_hidden[o];
                    float hq = 0.0f, dh = 0.0f, rd = 0.0f;
                    if (hv > 0) {
                        const float wf = static_cast<float>(expert_w_q15[route]) * (1.0f / 32768.0f);
                        hq = fminf(static_cast<float>((hv * 3 + 128) >> 8), 7.0f) * (1.0f / 3.0f);
                        dh = acc[a][b] * wf * inv_sqrt_d;
                        float local_rdot = 0.0f;
                        local_rdot += acc[a][b] * hq;
                        rd = local_rdot;
                    }
                    hq_rows[o] = hq;
                    gu_rows[o] = (fabsf(dh) > 5e-4f) ? dh : 0.0f;
                    dhid_rows[o] = dh;
                    rd_rows[o] = rd;
                } else {
                    din_rows[o] = acc[a][b];
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void exbwd_p1_kernel(
    const float* __restrict__ d_carrier, const float* __restrict__ down_deq, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ saved_hidden, const int32_t* __restrict__ expert_w_q15,
    float* __restrict__ gu_rows, float* __restrict__ hq_rows, float* __restrict__ dhid_rows, float* __restrict__ rd_rows,
    int32_t d_model, int32_t inter) {
    exbwd_tile_body<0>(d_carrier, down_deq, perm, starts, d_model, inter, saved_hidden, expert_w_q15,
                       gu_rows, hq_rows, dhid_rows, rd_rows, nullptr);
}

extern "C" __global__ __launch_bounds__(256) void exbwd_p2_kernel(
    const float* __restrict__ dhid_rows, const float* __restrict__ up_deq, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts, float* __restrict__ din_rows, int32_t d_model, int32_t inter) {
    exbwd_tile_body<1>(dhid_rows, up_deq, perm, starts, inter, d_model, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                       din_rows);
}

/// The prep kernel's per-token remainder (grid N, 256 threads; inter <= 256 as the prep kernel's shared arrays require).
extern "C" __global__ __launch_bounds__(256) void h4_experts_bwd_combine_kernel(
    const float* __restrict__ d_shared_din,
    float* __restrict__ d_carrier,
    float* __restrict__ d_gate_diff,
    const int32_t* __restrict__ expert_w_q15,
    const float* __restrict__ rd_rows,
    const float* __restrict__ din_rows,
    float* __restrict__ gd_rows,
    int32_t N,
    int32_t d_model,
    int32_t inter
) {
    int n = blockIdx.x;
    if (n >= N) return;
    float inv_sqrt_d = rsqrtf(static_cast<float>(d_model));
    float inv_sqrt_h = rsqrtf(static_cast<float>(inter));
    __shared__ float s_dc[512];
    __shared__ float s_din[512];
    __shared__ float s_rdot[256];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_dc[i] = d_carrier[static_cast<size_t>(n) * d_model + i];
        s_din[i] = (d_shared_din != nullptr) ? d_shared_din[static_cast<size_t>(n) * d_model + i] : 0.0f;
    }
    __syncthreads();
    float dot_k0 = 0.0f;
    float dot_k1 = 0.0f;
    for (int k = 0; k < 2; ++k) {
        float wf = static_cast<float>(expert_w_q15[static_cast<size_t>(n) * 2 + k]) * (1.0f / 32768.0f);
        const size_t m = static_cast<size_t>(n) * 2 + k;
        s_rdot[threadIdx.x] = (static_cast<int>(threadIdx.x) < inter) ? rd_rows[m * inter + threadIdx.x] : 0.0f;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_rdot[threadIdx.x] += s_rdot[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float dk_val = s_rdot[0] * inv_sqrt_d * inv_sqrt_h;
            if (k == 0) dot_k0 = dk_val; else dot_k1 = dk_val;
        }
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            float g = s_dc[i] * wf;
            gd_rows[m * d_model + i] = (fabsf(g) > 5e-4f) ? g : 0.0f;
        }
        for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
            float acc = din_rows[m * d_model + j];
            s_din[j] += acc * inv_sqrt_h;
        }
        __syncthreads();
    }
    if (d_gate_diff != nullptr && threadIdx.x == 0) {
        d_gate_diff[n] = fminf(fmaxf((dot_k0 - dot_k1) * 0.5f, -1.0f), 1.0f);
    }
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        d_carrier[static_cast<size_t>(n) * d_model + i] =
            fminf(fmaxf(s_dc[i] + s_din[i] * 0.25f, -4.0f), 4.0f);
    }
}

// shared_expert_bwd_dcarrier_kernel, 16 tokens per 128-thread block. Bit-identical to the old kernel because:
//  - each term s_dc[i] * (scale_i / 256) * wt is (P = s_dc[i] * (scale_i / 256)) * wt with wt = +-1, so P * wt is exact and
//    the add (fused or not) rounds the same value; P is the same rounded product, computed once into shared memory;
//  - the old kernel skips r with hv <= 0 (output +0): here the first sum is computed for every token and replaced by +0
//    when hv <= 0. The second sum keeps the old skip of s_dhid == 0 terms and the old expression (s_dhid * c) * wt (with
//    flush-to-zero a partial sum can flush to -0, which adding a +0 term would turn into +0).
#define B2_TOK_SH 16
extern "C" __global__ __launch_bounds__(128) void shared_expert_bwd_dcarrier_t16_kernel(
    const int32_t* __restrict__ saved_shared_hidden,
    const uint64_t* __restrict__ shared_up_pos,
    const uint64_t* __restrict__ shared_up_neg,
    const int16_t* __restrict__ shared_up_scale,
    const uint64_t* __restrict__ shared_dn_pos,
    const uint64_t* __restrict__ shared_dn_neg,
    const int16_t* __restrict__ shared_dn_scale,
    const float* __restrict__ d_carrier,
    float* __restrict__ d_shared_hidden,
    float* __restrict__ d_shared_din,
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    const int n0 = blockIdx.x * B2_TOK_SH;
    if (n0 >= N) return;
    const int nt = min(B2_TOK_SH, N - n0);
    int wpr_d = d_model >> 6;
    int wpr_sh = s_inter >> 6;
    float inv_sqrt_d = rsqrtf(static_cast<float>(d_model));
    float inv_sqrt_s = rsqrtf(static_cast<float>(s_inter));
    // P[t][i] in stage 1, then s_dhid[t][r] in stage 2 (same storage).
    __shared__ float sm[B2_TOK_SH][512];

    for (int x = threadIdx.x; x < B2_TOK_SH * d_model; x += blockDim.x) {
        const int t = x / d_model, i = x % d_model;
        const float dc = (t < nt) ? d_carrier[static_cast<size_t>(n0 + t) * d_model + i] : 0.0f;
        sm[t][i] = dc * (static_cast<float>(shared_dn_scale[i]) * (1.0f / 256.0f));
    }
    __syncthreads();

    float dh_keep[3][B2_TOK_SH];
    for (int rp = 0; rp < 3; ++rp) {
        const int r = threadIdx.x + rp * blockDim.x;
        float dhr[B2_TOK_SH];
        #pragma unroll
        for (int t = 0; t < B2_TOK_SH; ++t) dhr[t] = 0.0f;
        if (r < s_inter) {
            int w = r >> 6;
            int bit = r & 63;
            for (int i = 0; i < d_model; ++i) {
                int base = i * wpr_sh + w;
                int wt = static_cast<int>((shared_dn_pos[base] >> bit) & 1ULL)
                       - static_cast<int>((shared_dn_neg[base] >> bit) & 1ULL);
                if (wt != 0) {
                    const float fw = static_cast<float>(wt);
                    #pragma unroll
                    for (int t = 0; t < B2_TOK_SH; ++t) dhr[t] += sm[t][i] * fw;
                }
            }
            #pragma unroll
            for (int t = 0; t < B2_TOK_SH; ++t) {
                float v = 0.0f;
                if (t < nt && saved_shared_hidden[static_cast<size_t>(n0 + t) * s_inter + r] > 0) v = dhr[t] * inv_sqrt_d;
                dhr[t] = v;
                if (t < nt) d_shared_hidden[static_cast<size_t>(n0 + t) * s_inter + r] = v;
            }
        }
        #pragma unroll
        for (int t = 0; t < B2_TOK_SH; ++t) dh_keep[rp][t] = dhr[t];
    }
    __syncthreads();
    for (int rp = 0; rp < 3; ++rp) {
        const int r = threadIdx.x + rp * blockDim.x;
        if (r < s_inter) {
            #pragma unroll
            for (int t = 0; t < B2_TOK_SH; ++t) sm[t][r] = dh_keep[rp][t];
        }
    }
    __syncthreads();

    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        float acc[B2_TOK_SH];
        #pragma unroll
        for (int t = 0; t < B2_TOK_SH; ++t) acc[t] = 0.0f;
        for (int r = 0; r < s_inter; ++r) {
            int base = r * wpr_d + w;
            int wt = static_cast<int>((shared_up_pos[base] >> bit) & 1ULL)
                   - static_cast<int>((shared_up_neg[base] >> bit) & 1ULL);
            if (wt == 0) continue;
            const float c = static_cast<float>(shared_up_scale[r]) * (1.0f / 256.0f);
            #pragma unroll
            for (int t = 0; t < B2_TOK_SH; ++t) {
                if (sm[t][r] != 0.0f) acc[t] += sm[t][r] * c * static_cast<float>(wt);
            }
        }
        #pragma unroll
        for (int t = 0; t < B2_TOK_SH; ++t) {
            if (t < nt) d_shared_din[static_cast<size_t>(n0 + t) * d_model + j] = acc[t] * inv_sqrt_s;
        }
    }
}

// =================================================================================================
// B3(a): Bit-Exact Mode-10 (V11-F) Memory Scan Kernels
// - Tied Q = K, DK = 16, write key k_hat[t-1], Q18 hmem, Q10 decay, cubic gate + head bias.
// - Coalesced saved_hmem_q18 layout: ((tok_idx * num_heads + head) * 16 + m) * d_head + c.
// - Zero __syncthreads() inside forward and backward sequential scans (32 threads/warp per block).
// =================================================================================================

extern "C" __global__ __launch_bounds__(128, 4) void hopf_qkn_m10_prep_kq_kernel(
    const int32_t* __restrict__ q_in,
    const int32_t* __restrict__ k_in,
    const int16_t* __restrict__ w_sh_q,
    int16_t* __restrict__ saved_kq_sh,
    float* __restrict__ saved_kq_r,
    uint16_t* __restrict__ saved_beta_q8,
    int32_t B,
    int32_t T,
    int32_t num_heads
) {
    const size_t ht = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const size_t total_ht = static_cast<size_t>(B) * T * num_heads;
    if (ht >= total_ht) return;

    const int lane16 = threadIdx.x & 15;
    const int base_lane = threadIdx.x & 16;
    const unsigned half_mask = base_lane ? 0xFFFF0000U : 0x0000FFFFU;
    const size_t tok_idx = ht / num_heads;
    const int head = static_cast<int>(ht - tok_idx * num_heads);
    const int total_modes = num_heads * 16;

    const int64_t kk = k_in[tok_idx * total_modes + head * 16 + lane16];
    unsigned long long k2 = static_cast<unsigned long long>(kk * kk);
    k2 += __shfl_xor_sync(half_mask, k2, 8);
    k2 += __shfl_xor_sync(half_mask, k2, 4);
    k2 += __shfl_xor_sync(half_mask, k2, 2);
    k2 += __shfl_xor_sync(half_mask, k2, 1);

    long long rk_ll = 0;
    if (lane16 == 0) rk_ll = static_cast<long long>(isqrt_u64_dev(static_cast<uint64_t>(k2)));
    const int64_t rk = static_cast<int64_t>(__shfl_sync(half_mask, rk_ll, base_lane));
    const int16_t kv_own = static_cast<int16_t>((rk > 0) ? (kk * 256) / rk : 0);

    saved_kq_sh[ht * 32 + lane16] = kv_own;
    saved_kq_sh[ht * 32 + 16 + lane16] = kv_own;

    if (lane16 == 0) {
        const int32_t z_eff = clamp_i32(
            static_cast<int64_t>(q_in[tok_idx * total_modes + head]) + static_cast<int32_t>(w_sh_q[head]),
            -4096,
            4096
        );
        if (saved_kq_r != nullptr) {
            saved_kq_r[ht * 2] = static_cast<float>(rk);
            saved_kq_r[ht * 2 + 1] = static_cast<float>(z_eff);
        }
        saved_beta_q8[ht] = static_cast<uint16_t>(beta_gate_q8_v11e_dev(z_eff));
    }
}

extern "C" __global__ __launch_bounds__(32, 4) void hopf_qkn_m10_seq_fwd_scan_kernel(
    const int32_t* __restrict__ pre_normed,
    int32_t* __restrict__ carriers,
    const int32_t* __restrict__ v_in,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    const int16_t* __restrict__ saved_kq_sh,
    const uint16_t* __restrict__ saved_beta_q8,
    int32_t* __restrict__ saved_hmem_q18,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    const int b = blockIdx.x;
    const int head = blockIdx.y;
    const int d_head = d_model / num_heads;
    const int c = static_cast<int>(blockIdx.z) * 32 + threadIdx.x;
    if (b >= B || head >= num_heads || c >= d_head) return;

    const int dim = head * d_head + c;
    const int64_t wc0 = w_conv[dim];
    const int64_t wc1 = w_conv[d_model + dim];
    const int64_t wc2 = w_conv[2 * d_model + dim];
    const int64_t wc3 = w_conv[3 * d_model + dim];
    const int64_t wout = w_sh_out[dim];
    const int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    const int64_t decay = HEAD_DECAY_Q10_V11D[decay_idx];

    int32_t hmem[16];
    int16_t prev_k[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        hmem[m] = 0;
        prev_k[m] = 0;
    }
    int32_t c_h1 = 0, c_h2 = 0, c_h3 = 0;

    for (int t = 0; t < T; ++t) {
        const size_t tok_idx = static_cast<size_t>(b) * T + t;
        const size_t ht = tok_idx * num_heads + head;
        const int32_t x_norm = pre_normed[tok_idx * d_model + dim];
        const int64_t v0 = clamp_i64(static_cast<int64_t>(v_in[tok_idx * d_model + dim]), -2048, 2048);

        const int64_t conv_acc = static_cast<int64_t>(x_norm) * wc0 + static_cast<int64_t>(c_h1) * wc1
                               + static_cast<int64_t>(c_h2) * wc2 + static_cast<int64_t>(c_h3) * wc3;
        const int32_t conv_out = clamp_i32(conv_acc >> 10, -512, 512);
        c_h3 = c_h2;
        c_h2 = c_h1;
        c_h1 = x_norm;

        int32_t dm[16];
        int64_t vold = 0;
        for (int m = 0; m < 16; ++m) {
            const int32_t dmi = static_cast<int32_t>(decay_q18_q10_dev(static_cast<int64_t>(hmem[m]), decay));
            dm[m] = dmi;
            vold += static_cast<int64_t>(prev_k[m]) * static_cast<int64_t>(dmi);
        }
        const int64_t err = clamp_i64(v0 - (vold >> 18), -2048, 2048);
        const int64_t beta_err = static_cast<int64_t>(saved_beta_q8[ht]) * err;

        const int16_t* kq_ptr = saved_kq_sh + ht * 32;
        const size_t hm_base = (ht * 16) * d_head + c;
        int64_t acc = 0;
        for (int m = 0; m < 16; ++m) {
            const int16_t kcur = kq_ptr[m];
            const int64_t next = clamp_i64(
                static_cast<int64_t>(dm[m]) + ((beta_err * static_cast<int64_t>(prev_k[m])) >> 6),
                -HMEM_Q18_MAX,
                HMEM_Q18_MAX
            );
            const int32_t next32 = static_cast<int32_t>(next);
            hmem[m] = next32;
            if (saved_hmem_q18 != nullptr) {
                saved_hmem_q18[hm_base + m * d_head] = next32;
            }
            acc += static_cast<int64_t>(kcur) * next;
            prev_k[m] = kcur;
        }
        const int32_t mix_out = clamp_i32(((acc >> 18) * wout) >> 10, -512, 512);
        carriers[tok_idx * d_model + dim] = clamp_i32(
            static_cast<int64_t>(x_norm) + static_cast<int64_t>(conv_out) + static_cast<int64_t>(mix_out),
            -32767,
            32767
        );
    }
}

extern "C" __global__ __launch_bounds__(32, 2) void hopf_qkn_m10_seq_bwd_scan_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const uint16_t* __restrict__ saved_beta_q8,
    const int32_t* __restrict__ saved_hmem_q18,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_v_out,
    float* __restrict__ bwd_kq_part,
    float* __restrict__ bwd_db_part,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    uint32_t* __restrict__ fuse_counts,
    uint32_t* __restrict__ dhmem_gt4,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    const int b = blockIdx.x;
    const int head = blockIdx.y;
    const int warp_id = static_cast<int>(blockIdx.z);
    const int lane = threadIdx.x;
    const int d_head = d_model / num_heads;
    const int c = warp_id * 32 + lane;
    if (b >= B || head >= num_heads || c >= d_head || T <= 0) return;

    const int dim = head * d_head + c;
    const int warps_per_head = d_head >> 5;
    const float hm_scale = 1.0f / 262144.0f;

    __shared__ float sm_kq_out[32];
    __shared__ int16_t sm_kq_cur[16];
    __shared__ int16_t sm_kw[16];

    const int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    const int64_t decay_q = HEAD_DECAY_Q10_V11D[decay_idx];
    const float decay_f = static_cast<float>(decay_q) * (1.0f / 1024.0f);
    const int64_t wc0_i = w_conv[dim];
    const int64_t wc1_i = w_conv[d_model + dim];
    const int64_t wc2_i = w_conv[2 * d_model + dim];
    const int64_t wc3_i = w_conv[3 * d_model + dim];
    const int64_t wout_i = w_sh_out[dim];
    const float wout_f = static_cast<float>(wout_i) * (1.0f / 1024.0f);
    const float wc0 = static_cast<float>(wc0_i) * (1.0f / 1024.0f);
    const float wc1 = static_cast<float>(wc1_i) * (1.0f / 1024.0f);
    const float wc2 = static_cast<float>(wc2_i) * (1.0f / 1024.0f);
    const float wc3 = static_cast<float>(wc3_i) * (1.0f / 1024.0f);

    float dhmem[16];
    int32_t hm_cur[16];
    const size_t tok_last = static_cast<size_t>(b) * T + (T - 1);
    const size_t hm_last_base = (tok_last * num_heads + head) * 16 * d_head + c;
    for (int m = 0; m < 16; ++m) {
        dhmem[m] = 0.0f;
        hm_cur[m] = saved_hmem_q18[hm_last_base + m * d_head];
    }

    int32_t x0_i = saved_normed[tok_last * d_model + dim];
    int32_t x1_i = (T >= 2) ? saved_normed[(tok_last - 1) * d_model + dim] : 0;
    int32_t x2_i = (T >= 3) ? saved_normed[(tok_last - 2) * d_model + dim] : 0;
    int32_t x3_i = (T >= 4) ? saved_normed[(tok_last - 3) * d_model + dim] : 0;

    float gw_c0 = 0.0f, gw_c1 = 0.0f, gw_c2 = 0.0f, gw_c3 = 0.0f;
    float d_lag1 = 0.0f, d_lag2 = 0.0f, d_lag3 = 0.0f;
    float g_wout_acc = 0.0f;
    uint32_t n_gt4 = 0, n_fuse_hm = 0, n_fuse_v = 0, n_fuse_dc = 0;

    for (int t = T - 1; t >= 0; --t) {
        const size_t tok_idx = static_cast<size_t>(b) * T + t;
        const size_t ht = tok_idx * num_heads + head;

        if (lane < 16) {
            sm_kq_cur[lane] = saved_kq_sh[ht * 32 + lane];
        } else {
            const int l16 = lane - 16;
            sm_kw[l16] = (t > 0) ? saved_kq_sh[(ht - num_heads) * 32 + l16] : 0;
        }
        __syncwarp();

        int32_t hm_prev[16];
        if (t > 0) {
            const size_t hm_prev_base = ((tok_idx - 1) * num_heads + head) * 16 * d_head + c;
            for (int m = 0; m < 16; ++m) {
                hm_prev[m] = saved_hmem_q18[hm_prev_base + m * d_head];
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 16; ++m) hm_prev[m] = 0;
        }

        const int32_t v_raw = saved_v_proj[tok_idx * d_model + dim];
        const int64_t v0_i = clamp_i64(static_cast<int64_t>(v_raw), -2048, 2048);
        const float dc = d_carrier[tok_idx * d_model + dim];

        const int64_t conv_raw = (static_cast<int64_t>(x0_i) * wc0_i
                                + static_cast<int64_t>(x1_i) * wc1_i
                                + static_cast<int64_t>(x2_i) * wc2_i
                                + static_cast<int64_t>(x3_i) * wc3_i) >> 10;
        const bool conv_live = (conv_raw >= -512) && (conv_raw <= 512);

        int64_t acc_i = 0;
        for (int m = 0; m < 16; ++m) {
            acc_i += static_cast<int64_t>(sm_kq_cur[m]) * static_cast<int64_t>(hm_cur[m]);
        }
        const int64_t read_i = acc_i >> 18;
        const int64_t mix_raw = (read_i * wout_i) >> 10;
        const bool mix_live = (mix_raw >= -512) && (mix_raw <= 512);
        const bool v_live = (v_raw >= -2048) && (v_raw <= 2048);
        const float dcc = conv_live ? dc : 0.0f;
        const float dcm = mix_live ? dc : 0.0f;

        gw_c0 += dcc * (static_cast<float>(x0_i) * (1.0f / 256.0f));
        gw_c1 += dcc * (static_cast<float>(x1_i) * (1.0f / 256.0f));
        gw_c2 += dcc * (static_cast<float>(x2_i) * (1.0f / 256.0f));
        gw_c3 += dcc * (static_cast<float>(x3_i) * (1.0f / 256.0f));
        const float d_from_conv = dcc * wc0 + d_lag1;
        d_lag1 = d_lag2 + dcc * wc1;
        d_lag2 = d_lag3 + dcc * wc2;
        d_lag3 = dcc * wc3;

        int64_t vold_i = 0;
        for (int m = 0; m < 16; ++m) {
            const int64_t hp = static_cast<int64_t>(hm_prev[m]);
            const int64_t dmi = decay_q18_q10_dev(hp, decay_q);
            vold_i += static_cast<int64_t>(sm_kw[m]) * dmi;
        }
        const int64_t err_raw = v0_i - (vold_i >> 18);
        const bool err_live = (err_raw >= -2048) && (err_raw <= 2048);
        const float err_f = static_cast<float>(clamp_i64(err_raw, -2048, 2048)) * (1.0f / 256.0f);

        const float d_read = dcm * wout_f;
        float dh[16];
        float proj = 0.0f;
        for (int m = 0; m < 16; ++m) {
            const float qm = static_cast<float>(sm_kq_cur[m]) * (1.0f / 256.0f);
            const float km = static_cast<float>(sm_kw[m]) * (1.0f / 256.0f);
            const float x = dhmem[m] + d_read * qm;
            if (fabsf(x) > 4.0f) ++n_gt4;
            if (fabsf(x) > QKN_DHMEM_FUSE) ++n_fuse_hm;
            dh[m] = fminf(fmaxf(x, -QKN_DHMEM_FUSE), QKN_DHMEM_FUSE);
            proj += km * dh[m];
        }

        const float beta_f = static_cast<float>(saved_beta_q8[ht]) * (1.0f / 256.0f);
        const float d_err = err_live ? beta_f * proj : 0.0f;
        const float d_val_v = d_err;

        float db = err_f * proj;
        for (int off = 16; off > 0; off >>= 1) db += __shfl_down_sync(0xFFFFFFFFU, db, off);
        if (lane == 0) bwd_db_part[ht * warps_per_head + warp_id] = db;

        #pragma unroll 1
        for (int m = 0; m < 16; ++m) {
            const float hm = static_cast<float>(hm_cur[m]) * hm_scale;
            const float dfm_m = decay_f * static_cast<float>(hm_prev[m]) * hm_scale;
            const float km = static_cast<float>(sm_kw[m]) * (1.0f / 256.0f);
            float dq = d_read * hm;
            float d_km = beta_f * err_f * dh[m] - d_err * dfm_m;
            dhmem[m] = decay_f * (dh[m] - d_err * km);
            for (int off = 16; off > 0; off >>= 1) {
                dq += __shfl_down_sync(0xFFFFFFFFU, dq, off);
                d_km += __shfl_down_sync(0xFFFFFFFFU, d_km, off);
            }
            if (lane == 0) {
                sm_kq_out[m] = dq;
                sm_kq_out[16 + m] = d_km;
            }
        }
        __syncwarp();
        bwd_kq_part[(ht * warps_per_head + warp_id) * 32 + lane] = sm_kq_out[lane];

        g_wout_acc += dcm * (static_cast<float>(read_i) * (1.0f / 256.0f));
        const float dv = v_live ? d_val_v : 0.0f;
        if (fabsf(dv) > 4.0f) ++n_fuse_v;
        d_v_out[tok_idx * d_model + dim] = fminf(fmaxf(dv, -4.0f), 4.0f);
        const float dcar = dc + d_from_conv;
        if (fabsf(dcar) > 4.0f) ++n_fuse_dc;
        d_carrier[tok_idx * d_model + dim] = fminf(fmaxf(dcar, -4.0f), 4.0f);

        if (t > 0) {
            const int32_t x3_next = (t >= 4) ? saved_normed[(tok_idx - 4) * d_model + dim] : 0;
            x0_i = x1_i;
            x1_i = x2_i;
            x2_i = x3_i;
            x3_i = x3_next;
            for (int m = 0; m < 16; ++m) hm_cur[m] = hm_prev[m];
        }
    }

    atomicAdd(&grad_w_conv[dim], gw_c0);
    atomicAdd(&grad_w_conv[d_model + dim], gw_c1);
    atomicAdd(&grad_w_conv[2 * d_model + dim], gw_c2);
    atomicAdd(&grad_w_conv[3 * d_model + dim], gw_c3);
    atomicAdd(&grad_w_sh_out[dim], g_wout_acc);
    if (dhmem_gt4 != nullptr && n_gt4) atomicAdd(&dhmem_gt4[slot], n_gt4);
    if (fuse_counts != nullptr) {
        uint32_t* fc = fuse_counts + slot * 4;
        if (n_fuse_hm) atomicAdd(&fc[0], n_fuse_hm);
        if (n_fuse_v) atomicAdd(&fc[1], n_fuse_v);
        if (n_fuse_dc) atomicAdd(&fc[3], n_fuse_dc);
    }
}

/// Phase 2 / P2-A: Windowed sibling of `hopf_qkn_m10_seq_bwd_scan_kernel`.
/// Reads FULL forward state at exact sequence positions `[t_start..t_start+win_len)` (`t > 0` retains full history!),
/// reads/writes compacted `[K_win * win_len, ...]` backward carrier/value/kq_part/db_part buffers.
/// Grid: (K_win, num_heads, warps_per_head), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 2) void hopf_qkn_m10_seq_bwd_scan_win_kernel(
    const int32_t* __restrict__ saved_normed,      // [B*T, d_model] (full)
    const int32_t* __restrict__ saved_v_proj,      // [B*T, d_model] (full)
    const int16_t* __restrict__ saved_kq_sh,       // [B*T*H, 32] (full)
    const uint16_t* __restrict__ saved_beta_q8,    // [B*T*H] (full)
    const int32_t* __restrict__ saved_hmem_q18,    // [B*T*H, 16, d_head] (full)
    const int16_t* __restrict__ w_conv,            // [4, d_model]
    const int16_t* __restrict__ w_sh_out,          // [d_model]
    float* __restrict__ d_carrier_act,             // [K_win*win_len, d_model] (compacted)
    float* __restrict__ d_v_out_act,               // [K_win*win_len, d_model] (compacted)
    float* __restrict__ bwd_kq_part_act,           // [K_win*win_len*H*wph, 32] (compacted)
    float* __restrict__ bwd_db_part_act,           // [K_win*win_len*H*wph] (compacted)
    float* __restrict__ grad_w_conv,               // [4, d_model]
    float* __restrict__ grad_w_sh_out,             // [d_model]
    uint32_t* __restrict__ fuse_counts,            // [nb, 4] (nullable)
    uint32_t* __restrict__ dhmem_gt4,              // [nb] (nullable)
    int32_t slot,
    const uint32_t* __restrict__ win_ids,          // [K_win]
    int32_t K_win,
    int32_t win_len,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    const int w_idx = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int warp_id = static_cast<int>(blockIdx.z);
    const int lane = threadIdx.x;
    const int d_head = d_model / num_heads;
    const int c = warp_id * 32 + lane;
    if (w_idx >= K_win || head >= num_heads || c >= d_head || T <= 0 || win_len <= 0) return;

    const int win_per_seq = T / win_len;
    const int win_id = static_cast<int>(win_ids[w_idx]);
    const int b = win_id / win_per_seq;
    if (b >= B) return;
    const int t_start = (win_id - b * win_per_seq) * win_len;
    const int t_end = t_start + win_len;
    const int t_last = t_end - 1;

    const int dim = head * d_head + c;
    const int warps_per_head = d_head >> 5;
    const float hm_scale = 1.0f / 262144.0f;

    __shared__ float sm_kq_out[32];
    __shared__ int16_t sm_kq_cur[16];
    __shared__ int16_t sm_kw[16];

    const int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    const int64_t decay_q = HEAD_DECAY_Q10_V11D[decay_idx];
    const float decay_f = static_cast<float>(decay_q) * (1.0f / 1024.0f);
    const int64_t wc0_i = w_conv[dim];
    const int64_t wc1_i = w_conv[d_model + dim];
    const int64_t wc2_i = w_conv[2 * d_model + dim];
    const int64_t wc3_i = w_conv[3 * d_model + dim];
    const int64_t wout_i = w_sh_out[dim];
    const float wout_f = static_cast<float>(wout_i) * (1.0f / 1024.0f);
    const float wc0 = static_cast<float>(wc0_i) * (1.0f / 1024.0f);
    const float wc1 = static_cast<float>(wc1_i) * (1.0f / 1024.0f);
    const float wc2 = static_cast<float>(wc2_i) * (1.0f / 1024.0f);
    const float wc3 = static_cast<float>(wc3_i) * (1.0f / 1024.0f);

    float dhmem[16];
    int32_t hm_cur[16];
    const size_t tok_last = static_cast<size_t>(b) * T + t_last;
    const size_t hm_last_base = (tok_last * num_heads + head) * 16 * d_head + c;
    for (int m = 0; m < 16; ++m) {
        dhmem[m] = 0.0f;
        hm_cur[m] = saved_hmem_q18[hm_last_base + m * d_head];
    }

    int32_t x0_i = saved_normed[tok_last * d_model + dim];
    int32_t x1_i = (t_last >= 1) ? saved_normed[(tok_last - 1) * d_model + dim] : 0;
    int32_t x2_i = (t_last >= 2) ? saved_normed[(tok_last - 2) * d_model + dim] : 0;
    int32_t x3_i = (t_last >= 3) ? saved_normed[(tok_last - 3) * d_model + dim] : 0;

    float gw_c0 = 0.0f, gw_c1 = 0.0f, gw_c2 = 0.0f, gw_c3 = 0.0f;
    float d_lag1 = 0.0f, d_lag2 = 0.0f, d_lag3 = 0.0f;
    float g_wout_acc = 0.0f;
    uint32_t n_gt4 = 0, n_fuse_hm = 0, n_fuse_v = 0, n_fuse_dc = 0;

    for (int t = t_end - 1; t >= t_start; --t) {
        const size_t tok_idx = static_cast<size_t>(b) * T + t;
        const size_t ht = tok_idx * num_heads + head;
        const size_t act_idx = static_cast<size_t>(w_idx) * win_len + (t - t_start);
        const size_t ht_act = act_idx * num_heads + head;

        if (lane < 16) {
            sm_kq_cur[lane] = saved_kq_sh[ht * 32 + lane];
        } else {
            const int l16 = lane - 16;
            sm_kw[l16] = (t > 0) ? saved_kq_sh[(ht - num_heads) * 32 + l16] : 0;
        }
        __syncwarp();

        int32_t hm_prev[16];
        if (t > 0) {
            const size_t hm_prev_base = ((tok_idx - 1) * num_heads + head) * 16 * d_head + c;
            for (int m = 0; m < 16; ++m) {
                hm_prev[m] = saved_hmem_q18[hm_prev_base + m * d_head];
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 16; ++m) hm_prev[m] = 0;
        }

        const int32_t v_raw = saved_v_proj[tok_idx * d_model + dim];
        const int64_t v0_i = clamp_i64(static_cast<int64_t>(v_raw), -2048, 2048);
        const float dc = d_carrier_act[act_idx * d_model + dim];

        const int64_t conv_raw = (static_cast<int64_t>(x0_i) * wc0_i
                                + static_cast<int64_t>(x1_i) * wc1_i
                                + static_cast<int64_t>(x2_i) * wc2_i
                                + static_cast<int64_t>(x3_i) * wc3_i) >> 10;
        const bool conv_live = (conv_raw >= -512) && (conv_raw <= 512);

        int64_t acc_i = 0;
        for (int m = 0; m < 16; ++m) {
            acc_i += static_cast<int64_t>(sm_kq_cur[m]) * static_cast<int64_t>(hm_cur[m]);
        }
        const int64_t read_i = acc_i >> 18;
        const int64_t mix_raw = (read_i * wout_i) >> 10;
        const bool mix_live = (mix_raw >= -512) && (mix_raw <= 512);
        const bool v_live = (v_raw >= -2048) && (v_raw <= 2048);
        const float dcc = conv_live ? dc : 0.0f;
        const float dcm = mix_live ? dc : 0.0f;

        gw_c0 += dcc * (static_cast<float>(x0_i) * (1.0f / 256.0f));
        gw_c1 += dcc * (static_cast<float>(x1_i) * (1.0f / 256.0f));
        gw_c2 += dcc * (static_cast<float>(x2_i) * (1.0f / 256.0f));
        gw_c3 += dcc * (static_cast<float>(x3_i) * (1.0f / 256.0f));
        const float d_from_conv = dcc * wc0 + d_lag1;
        d_lag1 = d_lag2 + dcc * wc1;
        d_lag2 = d_lag3 + dcc * wc2;
        d_lag3 = dcc * wc3;

        int64_t vold_i = 0;
        for (int m = 0; m < 16; ++m) {
            const int64_t hp = static_cast<int64_t>(hm_prev[m]);
            const int64_t dmi = decay_q18_q10_dev(hp, decay_q);
            vold_i += static_cast<int64_t>(sm_kw[m]) * dmi;
        }
        const int64_t err_raw = v0_i - (vold_i >> 18);
        const bool err_live = (err_raw >= -2048) && (err_raw <= 2048);
        const float err_f = static_cast<float>(clamp_i64(err_raw, -2048, 2048)) * (1.0f / 256.0f);

        const float d_read = dcm * wout_f;
        float dh[16];
        float proj = 0.0f;
        for (int m = 0; m < 16; ++m) {
            const float qm = static_cast<float>(sm_kq_cur[m]) * (1.0f / 256.0f);
            const float km = static_cast<float>(sm_kw[m]) * (1.0f / 256.0f);
            const float x = dhmem[m] + d_read * qm;
            if (fabsf(x) > 4.0f) ++n_gt4;
            if (fabsf(x) > QKN_DHMEM_FUSE) ++n_fuse_hm;
            dh[m] = fminf(fmaxf(x, -QKN_DHMEM_FUSE), QKN_DHMEM_FUSE);
            proj += km * dh[m];
        }

        const float beta_f = static_cast<float>(saved_beta_q8[ht]) * (1.0f / 256.0f);
        const float d_err = err_live ? beta_f * proj : 0.0f;
        const float d_val_v = d_err;

        float db = err_f * proj;
        for (int off = 16; off > 0; off >>= 1) db += __shfl_down_sync(0xFFFFFFFFU, db, off);
        if (lane == 0) bwd_db_part_act[ht_act * warps_per_head + warp_id] = db;

        #pragma unroll 1
        for (int m = 0; m < 16; ++m) {
            const float hm = static_cast<float>(hm_cur[m]) * hm_scale;
            const float dfm_m = decay_f * static_cast<float>(hm_prev[m]) * hm_scale;
            const float km = static_cast<float>(sm_kw[m]) * (1.0f / 256.0f);
            float dq = d_read * hm;
            float d_km = beta_f * err_f * dh[m] - d_err * dfm_m;
            dhmem[m] = decay_f * (dh[m] - d_err * km);
            for (int off = 16; off > 0; off >>= 1) {
                dq += __shfl_down_sync(0xFFFFFFFFU, dq, off);
                d_km += __shfl_down_sync(0xFFFFFFFFU, d_km, off);
            }
            if (lane == 0) {
                sm_kq_out[m] = dq;
                sm_kq_out[16 + m] = d_km;
            }
        }
        __syncwarp();
        bwd_kq_part_act[(ht_act * warps_per_head + warp_id) * 32 + lane] = sm_kq_out[lane];

        g_wout_acc += dcm * (static_cast<float>(read_i) * (1.0f / 256.0f));
        const float dv = v_live ? d_val_v : 0.0f;
        if (fabsf(dv) > 4.0f) ++n_fuse_v;
        d_v_out_act[act_idx * d_model + dim] = fminf(fmaxf(dv, -4.0f), 4.0f);
        const float dcar = dc + d_from_conv;
        if (fabsf(dcar) > 4.0f) ++n_fuse_dc;
        d_carrier_act[act_idx * d_model + dim] = fminf(fmaxf(dcar, -4.0f), 4.0f);

        if (t > t_start) {
            const int32_t x3_next = (t >= 4) ? saved_normed[(tok_idx - 4) * d_model + dim] : 0;
            x0_i = x1_i;
            x1_i = x2_i;
            x2_i = x3_i;
            x3_i = x3_next;
            for (int m = 0; m < 16; ++m) hm_cur[m] = hm_prev[m];
        }
    }

    atomicAdd(&grad_w_conv[dim], gw_c0);
    atomicAdd(&grad_w_conv[d_model + dim], gw_c1);
    atomicAdd(&grad_w_conv[2 * d_model + dim], gw_c2);
    atomicAdd(&grad_w_conv[3 * d_model + dim], gw_c3);
    atomicAdd(&grad_w_sh_out[dim], g_wout_acc);
    if (dhmem_gt4 != nullptr && n_gt4) atomicAdd(&dhmem_gt4[slot], n_gt4);
    if (fuse_counts != nullptr) {
        uint32_t* fc = fuse_counts + slot * 4;
        if (n_fuse_hm) atomicAdd(&fc[0], n_fuse_hm);
        if (n_fuse_v) atomicAdd(&fc[1], n_fuse_v);
        if (n_fuse_dc) atomicAdd(&fc[3], n_fuse_dc);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void hopf_qkn_m10_bwd_kq_post_kernel(
    const float* __restrict__ bwd_kq_part,
    const float* __restrict__ bwd_db_part,
    const int16_t* __restrict__ saved_kq_sh,
    const float* __restrict__ saved_kq_r,
    float* __restrict__ d_q_out,
    float* __restrict__ d_k_out,
    uint32_t* __restrict__ fuse_counts,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    const size_t ht = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const size_t total_ht = static_cast<size_t>(B) * T * num_heads;
    const int lane16 = threadIdx.x & 15;
    const int base_lane = threadIdx.x & 16;
    const unsigned half_mask = base_lane ? 0xFFFF0000U : 0x0000FFFFU;

    uint32_t local_fuse_qk = 0;
    if (ht < total_ht) {
        const size_t tok_idx = ht / num_heads;
        const int head = static_cast<int>(ht - tok_idx * num_heads);
        const int t = static_cast<int>(tok_idx % T);
        const int d_head = d_model / num_heads;
        const int warps_per_head = d_head >> 5;
        const int total_modes = num_heads * 16;
        const float inv_sqrt_dh = rsqrtf(static_cast<float>(d_head));

        float sum_dq = 0.0f;
        for (int w = 0; w < warps_per_head; ++w) {
            sum_dq += bwd_kq_part[(ht * warps_per_head + w) * 32 + lane16];
        }
        const float gq_own = __fmul_rn(sum_dq, inv_sqrt_dh);

        float pend_own = 0.0f;
        if (t + 1 < T) {
            float sum_dk_next = 0.0f;
            const size_t ht_next = ht + num_heads;
            for (int w = 0; w < warps_per_head; ++w) {
                sum_dk_next += bwd_kq_part[(ht_next * warps_per_head + w) * 32 + 16 + lane16];
            }
            pend_own = __fmul_rn(sum_dk_next, inv_sqrt_dh);
        }
        const float gt_own = __fadd_rn(pend_own, gq_own);
        const float uk_own = static_cast<float>(saved_kq_sh[ht * 32 + lane16]) * (1.0f / 256.0f);

        float dotk = 0.0f;
        #pragma unroll
        for (int mm = 0; mm < 16; ++mm) {
            const float gt_m = __shfl_sync(half_mask, gt_own, base_lane + mm);
            const float uk_m = __shfl_sync(half_mask, uk_own, base_lane + mm);
            dotk += gt_m * uk_m;
        }
        const float rk = saved_kq_r[ht * 2] * (1.0f / 256.0f);
        const float dk_raw = (gt_own - dotk * uk_own) * rsqrtf(rk * rk + 1e-3f);
        if (fabsf(dk_raw) > 4.0f) ++local_fuse_qk;

        const int col = head * 16 + lane16;
        d_k_out[tok_idx * total_modes + col] = fminf(fmaxf(dk_raw, -4.0f), 4.0f);
        if (col >= num_heads) {
            d_q_out[tok_idx * total_modes + col] = 0.0f;
        }

        if (lane16 == 0) {
            float db = 0.0f;
            for (int w = 0; w < warps_per_head; ++w) {
                db += bwd_db_part[ht * warps_per_head + w];
            }
            const float den = 128.0f + fabsf(saved_kq_r[ht * 2 + 1]);
            const float r = 128.0f / den;
            const float dz = db * inv_sqrt_dh * (384.0f * r * r * r / den);
            if (fabsf(dz) > 4.0f) ++local_fuse_qk;
            d_q_out[tok_idx * total_modes + head] = fminf(fmaxf(dz, -4.0f), 4.0f);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_fuse_qk += __shfl_down_sync(0xFFFFFFFFU, local_fuse_qk, off);
    }
    if (fuse_counts != nullptr && (threadIdx.x & 31) == 0 && local_fuse_qk > 0) {
        atomicAdd(&fuse_counts[slot * 4 + 2], local_fuse_qk);
    }
}

extern "C" __global__ __launch_bounds__(32, 4) void hopf_qkn_m10_bwd_bias_kernel(
    const float* __restrict__ d_q_out,
    float* __restrict__ grad_w_sh_q,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    const int b = blockIdx.x;
    const int head = blockIdx.y;
    if (b >= B || head >= num_heads || threadIdx.x != 0) return;

    const int d_head = d_model / num_heads;
    const float sqrt_dh = sqrtf(static_cast<float>(d_head));
    const int total_modes = num_heads * 16;
    float acc = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        const size_t tok_idx = static_cast<size_t>(b) * T + t;
        acc += sqrt_dh * d_q_out[tok_idx * total_modes + head];
    }
    atomicAdd(&grad_w_sh_q[head], acc);
}

extern "C" __global__ __launch_bounds__(256, 4) void b3_hmem_coalesced_to_strided_kernel(
    const int32_t* __restrict__ coalesced_hmem,
    int32_t* __restrict__ strided_hmem,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(B) * T * d_model * 16;
    if (idx >= total) return;

    const int d_head = d_model / num_heads;
    const size_t rem_tok = idx % (static_cast<size_t>(d_model) * 16);
    const size_t tok_idx = idx / (static_cast<size_t>(d_model) * 16);
    const int dim = static_cast<int>(rem_tok / 16);
    const int m = static_cast<int>(rem_tok - static_cast<size_t>(dim) * 16);
    const int head = dim / d_head;
    const int c = dim - head * d_head;
    const size_t src = ((tok_idx * num_heads + head) * 16 + m) * d_head + c;
    strided_hmem[idx] = coalesced_hmem[src];
}

// =============================================================================================
// Stage 3 (R4-on-R4): Spatial phi-scale adaptive routing (3A) & Temporal Chunk-Rate Upper R4 (3B)
// All Stage 3 flags default OFF; zero changes to existing kernels above.
// =============================================================================================

extern "C" __global__ __launch_bounds__(256, 4) void stage3a_copy_i32_kernel(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    int64_t count
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = src[idx];
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3a_gate_score_kernel(
    const int32_t* __restrict__ carriers,   // [n_tok * d_model]
    const int16_t* __restrict__ w_s3a_q8,   // [d_model]
    int32_t b_s3a_q8,
    int32_t* __restrict__ z_out,            // [n_tok]
    uint8_t* __restrict__ active_out,       // [n_tok]
    uint16_t* __restrict__ gq8_out,         // [n_tok]
    float* __restrict__ rms_out,            // [n_tok]
    int16_t* __restrict__ hnorm_out,        // [n_tok * d_model]
    int32_t n_tok,
    int32_t d_model,
    int32_t random_mode,
    uint32_t seed_lo,
    uint32_t seed_hi,
    int32_t p_target_bps
) {
    const int tok = blockIdx.x;
    if (tok >= n_tok) return;

    if (random_mode != 0) {
        if (threadIdx.x == 0) {
            uint64_t h = ((static_cast<uint64_t>(seed_hi) << 32) | static_cast<uint64_t>(seed_lo))
                       ^ (static_cast<uint64_t>(tok) * 0x9E3779B97F4A7C15ULL);
            h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
            h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
            h ^= (h >> 31);
            const bool active = (h % 10000ULL) < static_cast<uint64_t>(p_target_bps);
            z_out[tok] = active ? 4096 : -4096;
            active_out[tok] = active ? 1 : 0;
            gq8_out[tok] = active ? 256 : 0;
            rms_out[tok] = 256.0f;
        }
        return;
    }

    __shared__ int64_t sh_red[256];
    const int32_t* x_ptr = carriers + static_cast<size_t>(tok) * d_model;

    int64_t loc_sum = 0;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        loc_sum += static_cast<int64_t>(x_ptr[i]);
    }
    sh_red[threadIdx.x] = loc_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh_red[threadIdx.x] += sh_red[threadIdx.x + stride];
        __syncthreads();
    }
    const int64_t mean_val = sh_red[0] / d_model;
    __syncthreads();

    int64_t loc_sq = 0;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const int64_t xc = static_cast<int64_t>(x_ptr[i]) - mean_val;
        loc_sq += xc * xc;
    }
    sh_red[threadIdx.x] = loc_sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh_red[threadIdx.x] += sh_red[threadIdx.x + stride];
        __syncthreads();
    }
    const int64_t mean_sq = (sh_red[0] / d_model) + 64;
    int64_t rms = static_cast<int64_t>(isqrt_u64_dev(static_cast<uint64_t>(mean_sq)));
    if (rms < 1) rms = 1;
    const int64_t inv_rms_q24 = (256LL << 16) / rms;
    __syncthreads();

    int64_t loc_acc = 0;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const int64_t xc = static_cast<int64_t>(x_ptr[i]) - mean_val;
        const int32_t xn = clamp_i32((xc * inv_rms_q24) >> 16, -2048, 2047);
        if (hnorm_out != nullptr) {
            hnorm_out[static_cast<size_t>(tok) * d_model + i] = static_cast<int16_t>(xn);
        }
        loc_acc += static_cast<int64_t>(xn) * static_cast<int64_t>(w_s3a_q8[i]);
    }
    sh_red[threadIdx.x] = loc_acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh_red[threadIdx.x] += sh_red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int32_t z = clamp_i32((sh_red[0] >> 11) + static_cast<int64_t>(b_s3a_q8), -4096, 4096);
        const bool active = z > 0;
        z_out[tok] = z;
        active_out[tok] = active ? 1 : 0;
        gq8_out[tok] = active ? static_cast<uint16_t>(beta_gate_q8_v11e_dev(z)) : 0;
        rms_out[tok] = static_cast<float>(rms);
    }
}

extern "C" __global__ __launch_bounds__(32, 4) void stage3a_compact_index_kernel(
    const uint8_t* __restrict__ active,     // [B * T]
    int32_t* __restrict__ active_idx,       // [B * T]
    int32_t* __restrict__ row_counts,       // [B]
    int32_t B,
    int32_t T
) {
    const int b = blockIdx.x;
    if (b >= B || threadIdx.x != 0) return;
    const uint8_t* row_a = active + static_cast<size_t>(b) * T;
    int32_t* row_idx = active_idx + static_cast<size_t>(b) * T;
    int32_t k = 0;
    for (int32_t t = 0; t < T; ++t) {
        if (row_a[t] != 0) {
            row_idx[k++] = t;
        }
    }
    row_counts[b] = k;
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3a_gather_kernel(
    const int32_t* __restrict__ pre_car,    // [B * T * d_model]
    int32_t* __restrict__ sub_car,          // [B * k_max * d_model]
    const int32_t* __restrict__ active_idx, // [B * T]
    const int32_t* __restrict__ row_counts, // [B]
    int32_t B,
    int32_t T,
    int32_t k_max,
    int32_t d_model
) {
    const int sub_tok = blockIdx.x;
    if (k_max <= 0 || sub_tok >= B * k_max) return;
    const int b = sub_tok / k_max;
    const int m = sub_tok - b * k_max;
    const int32_t cnt = row_counts[b];
    int32_t* dst = sub_car + static_cast<size_t>(sub_tok) * d_model;
    if (m < cnt) {
        const int t = active_idx[static_cast<size_t>(b) * T + m];
        const int32_t* src = pre_car + (static_cast<size_t>(b) * T + t) * d_model;
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            dst[i] = 0;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3a_scatter_blend_fwd_kernel(
    const int32_t* __restrict__ pre_car,    // [B * T * d_model]
    const int32_t* __restrict__ sub_car,    // [B * k_max * d_model]
    int32_t* __restrict__ carriers_out,     // [B * T * d_model] (initialized to pre_car)
    const int32_t* __restrict__ active_idx, // [B * T]
    const int32_t* __restrict__ row_counts, // [B]
    const uint16_t* __restrict__ gq8,       // [B * T]
    int32_t B,
    int32_t T,
    int32_t k_max,
    int32_t d_model
) {
    const int sub_tok = blockIdx.x;
    if (k_max <= 0 || sub_tok >= B * k_max) return;
    const int b = sub_tok / k_max;
    const int m = sub_tok - b * k_max;
    if (m >= row_counts[b]) return;

    const int t = active_idx[static_cast<size_t>(b) * T + m];
    const size_t tok = static_cast<size_t>(b) * T + t;
    const int64_t g = static_cast<int64_t>(gq8[tok]);
    const int32_t* pre_ptr = pre_car + tok * d_model;
    const int32_t* sub_ptr = sub_car + static_cast<size_t>(sub_tok) * d_model;
    int32_t* out_ptr = carriers_out + tok * d_model;

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const int64_t pre = static_cast<int64_t>(pre_ptr[i]);
        const int64_t delta = static_cast<int64_t>(sub_ptr[i]) - pre;
        out_ptr[i] = clamp_i32(pre + ((delta * g + 128) >> 8), -32767, 32767);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3a_scatter_blend_bwd_kernel(
    const int32_t* __restrict__ pre_car,    // [B * T * d_model]
    const int32_t* __restrict__ sub_car,    // [B * k_max * d_model]
    float* __restrict__ d_carrier,          // [B * T * d_model] (in/out)
    float* __restrict__ sub_d_carrier,      // [B * k_max * d_model] (zeroed before launch)
    const int32_t* __restrict__ active_idx, // [B * T]
    const int32_t* __restrict__ row_counts, // [B]
    const int32_t* __restrict__ z_in,       // [B * T]
    const uint16_t* __restrict__ gq8,       // [B * T]
    const float* __restrict__ rms_in,       // [B * T]
    const int16_t* __restrict__ hnorm_in,   // [B * T * d_model]
    const int16_t* __restrict__ w_s3a_q8,   // [d_model]
    float* __restrict__ grad_w_s3a,         // [d_model]
    int32_t B,
    int32_t T,
    int32_t k_max,
    int32_t d_model,
    int32_t random_mode
) {
    const int sub_tok = blockIdx.x;
    if (k_max <= 0 || sub_tok >= B * k_max) return;
    const int b = sub_tok / k_max;
    const int m = sub_tok - b * k_max;
    if (m >= row_counts[b]) return;

    const int t = active_idx[static_cast<size_t>(b) * T + m];
    const size_t tok = static_cast<size_t>(b) * T + t;
    const uint16_t g_tok = gq8[tok];
    const int64_t g_i = static_cast<int64_t>(g_tok);
    const float g_f = static_cast<float>(g_tok) * (1.0f / 256.0f);

    const int32_t* pre_ptr = pre_car + tok * d_model;
    const int32_t* sub_ptr = sub_car + static_cast<size_t>(sub_tok) * d_model;
    float* dc_ptr = d_carrier + tok * d_model;
    float* sub_dc_ptr = sub_d_carrier + static_cast<size_t>(sub_tok) * d_model;

    __shared__ float sh_a[256];
    __shared__ float sh_b[256];
    __shared__ float s_dz;

    float loc_dot_delta = 0.0f;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const int64_t pre = static_cast<int64_t>(pre_ptr[i]);
        const int64_t delta = static_cast<int64_t>(sub_ptr[i]) - pre;
        const int64_t raw = pre + ((delta * g_i + 128) >> 8);
        const float cm = (raw < -32767 || raw > 32767) ? 0.0f : 1.0f;
        const float dc_eff = dc_ptr[i] * cm;
        sub_dc_ptr[i] = dc_eff * g_f;
        loc_dot_delta += dc_eff * (static_cast<float>(delta) * (1.0f / 256.0f));
        if (random_mode != 0 || g_tok == 0) {
            dc_ptr[i] = dc_eff * (1.0f - g_f);
        }
    }
    if (random_mode != 0 || g_tok == 0) return;

    sh_a[threadIdx.x] = loc_dot_delta;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh_a[threadIdx.x] += sh_a[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int32_t z = z_in[tok];
        const float den = 128.0f + static_cast<float>(z < 0 ? -z : z);
        const float r = 128.0f / den;
        const float dbeta_dz = 1.5f * r * r * r / den;
        s_dz = sh_a[0] * dbeta_dz;
    }
    __syncthreads();

    const float dz = s_dz;
    const int16_t* hn_ptr = hnorm_in + tok * d_model;
    float loc_sum_dh = 0.0f;
    float loc_dot_ydh = 0.0f;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const float dh = dz * (static_cast<float>(w_s3a_q8[i]) * 0.125f);
        const float y = static_cast<float>(hn_ptr[i]) * (1.0f / 256.0f);
        loc_sum_dh += dh;
        loc_dot_ydh += dh * y;
        atomicAdd(&grad_w_s3a[i], dz * (static_cast<float>(hn_ptr[i]) * 0.125f));
    }
    sh_a[threadIdx.x] = loc_sum_dh;
    sh_b[threadIdx.x] = loc_dot_ydh;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sh_a[threadIdx.x] += sh_a[threadIdx.x + stride];
            sh_b[threadIdx.x] += sh_b[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv_d = 1.0f / static_cast<float>(d_model);
    const float mean_dh = sh_a[0] * inv_d;
    const float dot_y_dh = sh_b[0] * inv_d;
    const float scale = fminf(fmaxf(256.0f / fmaxf(rms_in[tok], 1.0f), 0.0625f), 16.0f);

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const int64_t pre = static_cast<int64_t>(pre_ptr[i]);
        const int64_t delta = static_cast<int64_t>(sub_ptr[i]) - pre;
        const int64_t raw = pre + ((delta * g_i + 128) >> 8);
        const float cm = (raw < -32767 || raw > 32767) ? 0.0f : 1.0f;
        const float dc_eff = dc_ptr[i] * cm;
        const float dh = dz * (static_cast<float>(w_s3a_q8[i]) * 0.125f);
        const float y = static_cast<float>(hn_ptr[i]) * (1.0f / 256.0f);
        dc_ptr[i] = dc_eff * (1.0f - g_f) + ((dh - mean_dh) - dot_y_dh * y) * scale;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3a_gather_bwd_add_kernel(
    float* __restrict__ d_carrier,          // [B * T * d_model]
    const float* __restrict__ sub_d_carrier,// [B * k_max * d_model]
    const int32_t* __restrict__ active_idx, // [B * T]
    const int32_t* __restrict__ row_counts, // [B]
    int32_t B,
    int32_t T,
    int32_t k_max,
    int32_t d_model
) {
    const int sub_tok = blockIdx.x;
    if (k_max <= 0 || sub_tok >= B * k_max) return;
    const int b = sub_tok / k_max;
    const int m = sub_tok - b * k_max;
    if (m >= row_counts[b]) return;

    const int t = active_idx[static_cast<size_t>(b) * T + m];
    float* dst = d_carrier + (static_cast<size_t>(b) * T + t) * d_model;
    const float* src = sub_d_carrier + static_cast<size_t>(sub_tok) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        dst[i] += src[i];
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3b_chunk_pool_fwd_kernel(
    const int32_t* __restrict__ carriers,   // [B * T * d_model]
    int32_t* __restrict__ lower_car_out,    // [B * T * d_model]
    int32_t* __restrict__ up_car_out,       // [B * (T / stride) * d_model]
    int32_t B,
    int32_t T,
    int32_t stride,
    int32_t d_model
) {
    const int t_up = T / stride;
    const int blk = blockIdx.x;
    if (blk >= B * t_up) return;
    const int b = blk / t_up;
    const int c = blk - b * t_up;
    const int64_t half = stride / 2;
    const int64_t s_i = stride;

    int32_t* up_dst = up_car_out + static_cast<size_t>(blk) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        int64_t sum = 0;
        for (int j = 0; j < stride; ++j) {
            const size_t tok = static_cast<size_t>(b) * T + static_cast<size_t>(c) * stride + j;
            const int32_t val = carriers[tok * d_model + i];
            lower_car_out[tok * d_model + i] = val;
            sum += static_cast<int64_t>(val);
        }
        const int64_t q = (sum >= 0) ? ((sum + half) / s_i) : ((sum - half) / s_i);
        up_dst[i] = clamp_i32(q, -32767, 32767);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3b_chunk_inject_fwd_kernel(
    const int32_t* __restrict__ lower_car,    // [B * T * d_model]
    const int32_t* __restrict__ up_car,       // [B * (T / stride) * d_model]
    const int16_t* __restrict__ w_up_inj_q10, // [d_model]
    int32_t* __restrict__ carriers_out,       // [B * T * d_model]
    int32_t B,
    int32_t T,
    int32_t stride,
    int32_t d_model
) {
    const int tok = blockIdx.x;
    if (tok >= B * T) return;
    const int b = tok / T;
    const int t = tok - b * T;
    const int c = t / stride;
    const int t_up = T / stride;

    const int32_t* low_ptr = lower_car + static_cast<size_t>(tok) * d_model;
    int32_t* out_ptr = carriers_out + static_cast<size_t>(tok) * d_model;
    if (c == 0) {
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            out_ptr[i] = low_ptr[i];
        }
        return;
    }

    const int32_t* up_ptr = up_car + (static_cast<size_t>(b) * t_up + (c - 1)) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const int64_t inj = (static_cast<int64_t>(up_ptr[i]) * static_cast<int64_t>(w_up_inj_q10[i])) >> 10;
        out_ptr[i] = clamp_i32(static_cast<int64_t>(low_ptr[i]) + inj, -32767, 32767);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3b_chunk_inject_bwd_kernel(
    const int32_t* __restrict__ lower_car,    // [B * T * d_model]
    const int32_t* __restrict__ up_car,       // [B * (T / stride) * d_model]
    const int16_t* __restrict__ w_up_inj_q10, // [d_model]
    const float* __restrict__ d_carrier,      // [B * T * d_model]
    float* __restrict__ lower_dc_out,         // [B * T * d_model]
    float* __restrict__ up_dc_out,            // [B * (T / stride) * d_model]
    float* __restrict__ grad_w_up_inj,        // [d_model]
    int32_t B,
    int32_t T,
    int32_t stride,
    int32_t d_model
) {
    const int t_up = T / stride;
    const int blk = blockIdx.x;
    if (blk >= B * t_up) return;
    const int b = blk / t_up;
    const int c_prev = blk - b * t_up;

    if (c_prev == 0) {
        for (int j = 0; j < stride; ++j) {
            const size_t tok = static_cast<size_t>(b) * T + j;
            for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
                lower_dc_out[tok * d_model + i] = d_carrier[tok * d_model + i];
            }
        }
    }

    float* up_dc_ptr = up_dc_out + static_cast<size_t>(blk) * d_model;
    if (c_prev >= t_up - 1) {
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            up_dc_ptr[i] = 0.0f;
        }
        return;
    }

    const int c = c_prev + 1;
    const int32_t* up_ptr = up_car + static_cast<size_t>(blk) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const int64_t u_val = static_cast<int64_t>(up_ptr[i]);
        const int64_t inj = (u_val * static_cast<int64_t>(w_up_inj_q10[i])) >> 10;
        float sum_dc = 0.0f;
        for (int j = 0; j < stride; ++j) {
            const size_t tok = static_cast<size_t>(b) * T + static_cast<size_t>(c) * stride + j;
            const int64_t raw = static_cast<int64_t>(lower_car[tok * d_model + i]) + inj;
            const float cm = (raw < -32767 || raw > 32767) ? 0.0f : 1.0f;
            const float dc_eff = d_carrier[tok * d_model + i] * cm;
            lower_dc_out[tok * d_model + i] = dc_eff;
            sum_dc += dc_eff;
        }
        up_dc_ptr[i] = sum_dc * (static_cast<float>(w_up_inj_q10[i]) * (1.0f / 1024.0f));
        atomicAdd(&grad_w_up_inj[i], sum_dc * (static_cast<float>(u_val) * (1.0f / 256.0f)));
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void stage3b_chunk_pool_bwd_kernel(
    const float* __restrict__ lower_dc,       // [B * T * d_model]
    const float* __restrict__ up_dc,          // [B * (T / stride) * d_model]
    float* __restrict__ d_carrier_out,        // [B * T * d_model]
    int32_t B,
    int32_t T,
    int32_t stride,
    int32_t d_model
) {
    const int tok = blockIdx.x;
    if (tok >= B * T) return;
    const int b = tok / T;
    const int t = tok - b * T;
    const int c = t / stride;
    const int t_up = T / stride;
    const float inv_s = 1.0f / static_cast<float>(stride);

    const float* low_ptr = lower_dc + static_cast<size_t>(tok) * d_model;
    const float* up_ptr = up_dc + (static_cast<size_t>(b) * t_up + c) * d_model;
    float* out_ptr = d_carrier_out + static_cast<size_t>(tok) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        out_ptr[i] = low_ptr[i] + up_ptr[i] * inv_s;
    }
}

// ============================================================================
// STAGE 3B Cl(0,6) 64-FRAME UPPER-R4 GAUGE EQUIVARIANCE KERNELS
// ============================================================================

/// Selects Cl+(0,6) gauge frame f in 0..63 via exact integer argmax (or forced 0 for FixedIdentity null),
/// saves pre-rotation pooled chunk + STE softmax probabilities, and applies forward Cl+(0,6) to up_car.
/// Grid: (B * T_up, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void stage3b_cl06_select_apply_fwd_kernel(
    int32_t* __restrict__ up_car,            // [B * T_up, d_model] (in/out)
    int32_t* __restrict__ up_pre_cl06,       // [B * T_up, d_model] (out: saved pre-rotation)
    const int8_t* __restrict__ w_frame_q8,   // [64, 16]
    const uint8_t* __restrict__ cl06_perm,   // [64, 8]
    const int8_t* __restrict__ cl06_sign,    // [64, 8]
    uint8_t* __restrict__ frames_out,        // [B * T_up]
    float* __restrict__ probs_out,           // [B * T_up, 64]
    float inv_temp,
    int32_t null_mode,                       // 0 = None, 1 = FixedIdentity
    int32_t total_chunks,                    // B * T_up
    int32_t d_model
) {
    __shared__ int64_t s_dots[64];
    __shared__ float s_logits[64];
    __shared__ uint8_t s_best_f;
    __shared__ uint8_t s_perm[8];
    __shared__ int8_t s_sign[8];

    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= total_chunks) return;
    const int tid = static_cast<int>(threadIdx.x);
    int32_t* x_io = up_car + static_cast<size_t>(blk) * d_model;
    int32_t* x_pre = up_pre_cl06 + static_cast<size_t>(blk) * d_model;

    for (int i = tid; i < d_model; i += blockDim.x) {
        x_pre[i] = x_io[i];
    }
    __syncthreads();

    if (null_mode != 0) {
        if (tid < 64) probs_out[static_cast<size_t>(blk) * 64 + tid] = (tid == 0) ? 1.0f : 0.0f;
        if (tid == 0) {
            frames_out[blk] = 0;
            s_best_f = 0;
        }
    } else {
        if (tid < 64) {
            const int8_t* w_row = w_frame_q8 + tid * 16;
            int64_t acc = 0;
            float dot_f = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int64_t xv = static_cast<int64_t>(x_pre[i]);
                const int64_t wv = static_cast<int64_t>(w_row[i]);
                acc += wv * xv;
                dot_f += (static_cast<float>(wv) * (1.0f / 256.0f))
                       * (static_cast<float>(xv) * (1.0f / 256.0f));
            }
            s_dots[tid] = acc;
            s_logits[tid] = inv_temp * dot_f;
        }
        __syncthreads();

        if (tid == 0) {
            int64_t best_dot = s_dots[0];
            uint8_t best_f = 0;
            float max_l = s_logits[0];
            for (int f = 1; f < 64; ++f) {
                if (s_dots[f] > best_dot) {
                    best_dot = s_dots[f];
                    best_f = static_cast<uint8_t>(f);
                }
                if (s_logits[f] > max_l) max_l = s_logits[f];
            }
            float sum_e = 0.0f;
            for (int f = 0; f < 64; ++f) {
                const float e = expf(s_logits[f] - max_l);
                s_logits[f] = e;
                sum_e += e;
            }
            const float inv_s = 1.0f / fmaxf(sum_e, 1e-30f);
            for (int f = 0; f < 64; ++f) {
                probs_out[static_cast<size_t>(blk) * 64 + f] = s_logits[f] * inv_s;
            }
            frames_out[blk] = best_f;
            s_best_f = best_f;
        }
    }
    __syncthreads();

    if (tid < 8) {
        const int f = static_cast<int>(s_best_f);
        s_perm[tid] = cl06_perm[f * 8 + tid];
        s_sign[tid] = cl06_sign[f * 8 + tid];
    }
    __syncthreads();

    for (int i = tid; i < d_model; i += blockDim.x) {
        const int sl = i & ~7;
        const int c = i & 7;
        const int32_t v = x_pre[sl + s_perm[c]];
        x_io[i] = (s_sign[c] >= 0) ? v : -v;
    }
}

/// Applies inverse Cl+(0,6) frame action in-place to Upper-R4 output `up_car` using saved `frames[blk]`.
/// Exact roundtrip matching `stage3.rs::apply_cl06_vec_inv_i32`.
/// Grid: (B * T_up, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void stage3b_cl06_apply_inv_kernel(
    int32_t* __restrict__ up_car,            // [B * T_up, d_model] (in/out)
    const uint8_t* __restrict__ frames,      // [B * T_up]
    const uint8_t* __restrict__ cl06_perm,   // [64, 8]
    const int8_t* __restrict__ cl06_sign,    // [64, 8]
    const uint8_t* __restrict__ cl06_inv,    // [64]
    int32_t total_chunks,
    int32_t d_model
) {
    __shared__ uint8_t s_perm[8];
    __shared__ int8_t s_sign[8];

    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= total_chunks) return;
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < 8) {
        const int inv_f = static_cast<int>(cl06_inv[frames[blk]]);
        s_perm[tid] = cl06_perm[inv_f * 8 + tid];
        s_sign[tid] = cl06_sign[inv_f * 8 + tid];
    }
    __syncthreads();

    int32_t* x_io = up_car + static_cast<size_t>(blk) * d_model;
    const int num_slices = d_model >> 3;
    for (int sl = tid; sl < num_slices; sl += blockDim.x) {
        const int off = sl << 3;
        int32_t tmp[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) tmp[c] = x_io[off + c];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int32_t v = tmp[s_perm[c]];
            x_io[off + c] = (s_sign[c] >= 0) ? v : -v;
        }
    }
}

/// Applies forward Cl+(0,6) frame action in-place to float gradient `up_dc`.
/// Since `(T_f^{-1})^T = T_f`, this is the exact adjoint of `stage3b_cl06_apply_inv_kernel`.
/// Grid: (B * T_up, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void stage3b_cl06_apply_fwd_grad_kernel(
    float* __restrict__ up_dc,               // [B * T_up, d_model] (in/out)
    const uint8_t* __restrict__ frames,      // [B * T_up]
    const uint8_t* __restrict__ cl06_perm,   // [64, 8]
    const int8_t* __restrict__ cl06_sign,    // [64, 8]
    int32_t total_chunks,
    int32_t d_model
) {
    __shared__ uint8_t s_perm[8];
    __shared__ int8_t s_sign[8];

    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= total_chunks) return;
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < 8) {
        const int f = static_cast<int>(frames[blk]);
        s_perm[tid] = cl06_perm[f * 8 + tid];
        s_sign[tid] = cl06_sign[f * 8 + tid];
    }
    __syncthreads();

    float* g_io = up_dc + static_cast<size_t>(blk) * d_model;
    const int num_slices = d_model >> 3;
    for (int sl = tid; sl < num_slices; sl += blockDim.x) {
        const int off = sl << 3;
        float tmp[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) tmp[c] = g_io[off + c];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float v = tmp[s_perm[c]];
            g_io[off + c] = (s_sign[c] >= 0) ? v : -v;
        }
    }
}

/// Backward through `stage3b_cl06_select_apply_fwd_kernel`:
/// - Computes STE softmax gradient on frame logits `grad_w_frame[64, 16]` (when null_mode == 0)
/// - Transforms `up_dc` by `T_f^{-1}` (exact adjoint of `T_f`) and adds router gradient on channels 0..15.
/// Grid: (B * T_up, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void stage3b_cl06_bwd_kernel(
    float* __restrict__ up_dc,               // [B * T_up, d_model] (in/out)
    const int32_t* __restrict__ up_pre_cl06, // [B * T_up, d_model]
    const int8_t* __restrict__ w_frame_q8,   // [64, 16]
    const uint8_t* __restrict__ cl06_perm,   // [64, 8]
    const int8_t* __restrict__ cl06_sign,    // [64, 8]
    const uint8_t* __restrict__ cl06_inv,    // [64]
    const uint8_t* __restrict__ frames,      // [B * T_up]
    const float* __restrict__ probs,         // [B * T_up, 64]
    float* __restrict__ grad_w_frame,        // [64, 16] (in/out, atomicAdd)
    float inv_temp,
    int32_t null_mode,
    int32_t total_chunks,
    int32_t d_model
) {
    __shared__ float s_dp[64];
    __shared__ float s_p[64];
    __shared__ float s_dlogit[64];
    __shared__ uint8_t s_inv_perm[8];
    __shared__ int8_t s_inv_sign[8];

    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= total_chunks) return;
    const int tid = static_cast<int>(threadIdx.x);

    float* g_io = up_dc + static_cast<size_t>(blk) * d_model;
    const int32_t* x_pre = up_pre_cl06 + static_cast<size_t>(blk) * d_model;
    const int f_sel = static_cast<int>(frames[blk]);

    if (tid < 8) {
        const int inv_f = static_cast<int>(cl06_inv[f_sel]);
        s_inv_perm[tid] = cl06_perm[inv_f * 8 + tid];
        s_inv_sign[tid] = cl06_sign[inv_f * 8 + tid];
    }

    if (null_mode == 0) {
        if (tid < 64) {
            const float p_f = probs[static_cast<size_t>(blk) * 64 + tid];
            s_p[tid] = p_f;
            uint8_t p8[8];
            int8_t s8[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                p8[c] = cl06_perm[tid * 8 + c];
                s8[c] = cl06_sign[tid * 8 + c];
            }
            float acc = 0.0f;
            const int num_slices = d_model >> 3;
            for (int sl = 0; sl < num_slices; ++sl) {
                const int off = sl << 3;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float xv = static_cast<float>(x_pre[off + p8[c]]) * (1.0f / 256.0f);
                    const float x_rot = (s8[c] >= 0) ? xv : -xv;
                    acc += g_io[off + c] * x_rot;
                }
            }
            s_dp[tid] = acc;
        }
        __syncthreads();

        if (tid == 0) {
            float dot_pd = 0.0f;
            for (int f = 0; f < 64; ++f) dot_pd += s_p[f] * s_dp[f];
            for (int f = 0; f < 64; ++f) {
                s_dlogit[f] = inv_temp * s_p[f] * (s_dp[f] - dot_pd);
            }
        }
        __syncthreads();

        if (tid < 64) {
            const float dl = s_dlogit[tid];
            if (dl != 0.0f) {
                float* gw_row = grad_w_frame + tid * 16;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float xf = static_cast<float>(x_pre[i]) * (1.0f / 256.0f);
                    atomicAdd(&gw_row[i], dl * xf);
                }
            }
        }
    } else {
        __syncthreads();
    }

    // Apply T_f^{-1}(d_y) in-place (for null_mode != 0, f_sel == 0 so identity).
    const int num_slices = d_model >> 3;
    for (int sl = tid; sl < num_slices; sl += blockDim.x) {
        const int off = sl << 3;
        float tmp[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) tmp[c] = g_io[off + c];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float v = tmp[s_inv_perm[c]];
            g_io[off + c] = (s_inv_sign[c] >= 0) ? v : -v;
        }
    }
    if (null_mode == 0) {
        __syncthreads();
        if (tid < 16) {
            float dx_r = 0.0f;
            for (int f = 0; f < 64; ++f) {
                dx_r += s_dlogit[f] * (static_cast<float>(w_frame_q8[f * 16 + tid]) * (1.0f / 256.0f));
            }
            g_io[tid] += dx_r;
        }
    }
}

/// AdamW + Q8 STE quantizer for Stage 3B Cl(0,6) frame selector (`w_frame_q8[1024]`).
/// When `null_mode != 0` (`FixedIdentity`), keeps weights strictly zero.
/// Grid: (4, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void stage3b_cl06_adamw_ste_kernel(
    float* __restrict__ w_shadow,     // [1024]
    float* __restrict__ w_m,          // [1024]
    float* __restrict__ w_v,          // [1024]
    const float* __restrict__ grad,   // [1024]
    int8_t* __restrict__ w_q8,        // [1024]
    int32_t null_mode,
    float lr,
    float inv_tok,
    float wd,
    float bc1_inv,
    float bc2_inv
) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;
    if (null_mode != 0) {
        w_shadow[idx] = 0.0f;
        w_m[idx] = 0.0f;
        w_v[idx] = 0.0f;
        w_q8[idx] = 0;
        return;
    }
    const float g = grad[idx] * inv_tok;
    const float m_new = 0.9f * w_m[idx] + 0.1f * g;
    const float v_new = 0.999f * w_v[idx] + 0.001f * g * g;
    w_m[idx] = m_new;
    w_v[idx] = v_new;
    const float m_hat = m_new * bc1_inv;
    const float v_hat = v_new * bc2_inv;
    const float upd = (m_hat / (sqrtf(v_hat) + 1e-8f)) + wd * w_shadow[idx];
    const float sh = fminf(fmaxf(w_shadow[idx] - lr * upd, -0.496f), 0.496f);
    w_shadow[idx] = sh;
    long long q = llroundf(sh * 256.0f);
    if (q < -127LL) q = -127LL;
    if (q > 127LL) q = 127LL;
    w_q8[idx] = static_cast<int8_t>(q);
}

/// Phase 2 / P2-C: Chunk transition matrix `M_c[16][16]` for 2-pass exact V11-F backward scan.
/// Grid: (B * C, num_heads, 1), Block: (16, 16, 1).
extern "C" __global__ __launch_bounds__(256, 2) void hopf_qkn_m10_chunk_bwd_mat_kernel(
    const int16_t* __restrict__ saved_kq_sh,
    const uint16_t* __restrict__ saved_beta_q8,
    float* __restrict__ chunk_M,
    int32_t B,
    int32_t T,
    int32_t W,
    int32_t num_heads
) {
    const int bc = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int C = T / W;
    if (bc >= B * C || head >= num_heads) return;

    const int b = bc / C;
    const int c_chunk = bc - b * C;
    const int t_start = c_chunk * W;
    const int t_end = t_start + W;

    const int i = static_cast<int>(threadIdx.y);
    const int j = static_cast<int>(threadIdx.x);
    const int tid = i * 16 + j;

    const int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    const float decay_f = static_cast<float>(HEAD_DECAY_Q10_V11D[decay_idx]) * (1.0f / 1024.0f);

    float m_ij = (i == j) ? 1.0f : 0.0f;

    __shared__ float s_k[32][16];
    __shared__ float s_beta[32];

    for (int t_blk = t_start; t_blk < t_end; t_blk += 32) {
        const int n_tile = (t_end - t_blk < 32) ? (t_end - t_blk) : 32;
        for (int idx = tid; idx < n_tile * 16; idx += 256) {
            const int s = idx >> 4;
            const int l = idx & 15;
            const int t = t_blk + s;
            const size_t tok_idx = static_cast<size_t>(b) * T + t;
            const size_t ht = tok_idx * num_heads + head;
            const int16_t k_q8 = (t > 0) ? saved_kq_sh[(ht - num_heads) * 32 + l] : 0;
            s_k[s][l] = static_cast<float>(k_q8) * (1.0f / 256.0f);
        }
        if (tid < n_tile) {
            const int t = t_blk + tid;
            const size_t ht = (static_cast<size_t>(b) * T + t) * num_heads + head;
            s_beta[tid] = static_cast<float>(saved_beta_q8[ht]) * (1.0f / 256.0f);
        }
        __syncthreads();

        for (int s = 0; s < n_tile; ++s) {
            const float kj = s_k[s][j];
            const float bf = s_beta[s];
            float dot_i = m_ij * kj;
            dot_i += __shfl_xor_sync(0xFFFFFFFFU, dot_i, 1);
            dot_i += __shfl_xor_sync(0xFFFFFFFFU, dot_i, 2);
            dot_i += __shfl_xor_sync(0xFFFFFFFFU, dot_i, 4);
            dot_i += __shfl_xor_sync(0xFFFFFFFFU, dot_i, 8);
            m_ij = decay_f * (m_ij - bf * dot_i * kj);
        }
        __syncthreads();
    }

    chunk_M[(static_cast<size_t>(bc) * num_heads + head) * 256 + tid] = m_ij;
}

/// Phase 2 / P2-C: Pass 1A per-chunk local `dhmem` & 3-tap conv tail.
/// Grid: (B * C, num_heads, warps_per_head), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 4) void hopf_qkn_m10_chunk_bwd_pass1_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const uint16_t* __restrict__ saved_beta_q8,
    const int32_t* __restrict__ saved_hmem_q18,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    const float* __restrict__ d_carrier,
    float* __restrict__ chunk_dhmem_local,
    float* __restrict__ chunk_conv_tail,
    int32_t B,
    int32_t T,
    int32_t W,
    int32_t d_model,
    int32_t num_heads
) {
    const int bc = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int warp_id = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int C = T / W;
    const int d_head = d_model / num_heads;
    const int c = warp_id * 32 + lane;
    if (bc >= B * C || head >= num_heads || c >= d_head || W <= 0) return;

    const int b = bc / C;
    const int c_chunk = bc - b * C;
    const int t_start = c_chunk * W;
    const int t_end = t_start + W;
    const int dim = head * d_head + c;

    // Exact 3-tap conv tail exiting t_start for chunk (c_chunk - 1).
    if (c_chunk > 0) {
        const int64_t wc0_i = w_conv[dim];
        const int64_t wc1_i = w_conv[d_model + dim];
        const int64_t wc2_i = w_conv[2 * d_model + dim];
        const int64_t wc3_i = w_conv[3 * d_model + dim];
        const float wc1 = static_cast<float>(wc1_i) * (1.0f / 1024.0f);
        const float wc2 = static_cast<float>(wc2_i) * (1.0f / 1024.0f);
        const float wc3 = static_cast<float>(wc3_i) * (1.0f / 1024.0f);
        float d_lag1 = 0.0f, d_lag2 = 0.0f, d_lag3 = 0.0f;
        const int t_top = (t_start + 2 < t_end) ? (t_start + 2) : (t_end - 1);
        for (int t = t_top; t >= t_start; --t) {
            const size_t tok_idx = static_cast<size_t>(b) * T + t;
            const int32_t x0_i = saved_normed[tok_idx * d_model + dim];
            const int32_t x1_i = (t >= 1) ? saved_normed[(tok_idx - 1) * d_model + dim] : 0;
            const int32_t x2_i = (t >= 2) ? saved_normed[(tok_idx - 2) * d_model + dim] : 0;
            const int32_t x3_i = (t >= 3) ? saved_normed[(tok_idx - 3) * d_model + dim] : 0;
            const int64_t conv_raw = (static_cast<int64_t>(x0_i) * wc0_i
                                    + static_cast<int64_t>(x1_i) * wc1_i
                                    + static_cast<int64_t>(x2_i) * wc2_i
                                    + static_cast<int64_t>(x3_i) * wc3_i) >> 10;
            const bool conv_live = (conv_raw >= -512) && (conv_raw <= 512);
            const float dcc = conv_live ? d_carrier[tok_idx * d_model + dim] : 0.0f;
            d_lag1 = d_lag2 + dcc * wc1;
            d_lag2 = d_lag3 + dcc * wc2;
            d_lag3 = dcc * wc3;
        }
        const size_t out_off = (static_cast<size_t>(bc) * d_model + dim) * 3;
        chunk_conv_tail[out_off] = d_lag1;
        chunk_conv_tail[out_off + 1] = d_lag2;
        chunk_conv_tail[out_off + 2] = d_lag3;
    }

    // Only chunks c_chunk > 0 feed carry into c_chunk - 1; skip dhmem scan on c_chunk == 0!
    if (c_chunk == 0) return;

    __shared__ int16_t sm_kq_cur[16];
    __shared__ int16_t sm_kw[16];

    const int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    const int64_t decay_q = HEAD_DECAY_Q10_V11D[decay_idx];
    const float decay_f = static_cast<float>(decay_q) * (1.0f / 1024.0f);
    const int64_t wout_i = w_sh_out[dim];
    const float wout_f = static_cast<float>(wout_i) * (1.0f / 1024.0f);

    float dhmem[16];
    int32_t hm_cur[16];
    const size_t tok_last = static_cast<size_t>(b) * T + (t_end - 1);
    const size_t hm_last_base = (tok_last * num_heads + head) * 16 * d_head + c;
    for (int m = 0; m < 16; ++m) {
        dhmem[m] = 0.0f;
        hm_cur[m] = saved_hmem_q18[hm_last_base + m * d_head];
    }

    for (int t = t_end - 1; t >= t_start; --t) {
        const size_t tok_idx = static_cast<size_t>(b) * T + t;
        const size_t ht = tok_idx * num_heads + head;

        if (lane < 16) {
            sm_kq_cur[lane] = saved_kq_sh[ht * 32 + lane];
        } else {
            const int l16 = lane - 16;
            sm_kw[l16] = (t > 0) ? saved_kq_sh[(ht - num_heads) * 32 + l16] : 0;
        }
        __syncwarp();

        int32_t hm_prev[16];
        if (t > 0) {
            const size_t hm_prev_base = ((tok_idx - 1) * num_heads + head) * 16 * d_head + c;
            for (int m = 0; m < 16; ++m) {
                hm_prev[m] = saved_hmem_q18[hm_prev_base + m * d_head];
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 16; ++m) hm_prev[m] = 0;
        }

        const int64_t v0_i = clamp_i64(static_cast<int64_t>(saved_v_proj[tok_idx * d_model + dim]), -2048, 2048);
        const float dc = d_carrier[tok_idx * d_model + dim];

        int64_t acc_i = 0;
        for (int m = 0; m < 16; ++m) {
            acc_i += static_cast<int64_t>(sm_kq_cur[m]) * static_cast<int64_t>(hm_cur[m]);
        }
        const int64_t mix_raw = ((acc_i >> 18) * wout_i) >> 10;
        const float dcm = ((mix_raw >= -512) && (mix_raw <= 512)) ? dc : 0.0f;

        int64_t vold_i = 0;
        for (int m = 0; m < 16; ++m) {
            vold_i += static_cast<int64_t>(sm_kw[m]) * decay_q18_q10_dev(static_cast<int64_t>(hm_prev[m]), decay_q);
        }
        const int64_t err_raw = v0_i - (vold_i >> 18);
        const bool err_live = (err_raw >= -2048) && (err_raw <= 2048);

        const float d_read = dcm * wout_f;
        float dh[16];
        float proj = 0.0f;
        for (int m = 0; m < 16; ++m) {
            const float qm = static_cast<float>(sm_kq_cur[m]) * (1.0f / 256.0f);
            const float km = static_cast<float>(sm_kw[m]) * (1.0f / 256.0f);
            const float x = dhmem[m] + d_read * qm;
            dh[m] = fminf(fmaxf(x, -QKN_DHMEM_FUSE), QKN_DHMEM_FUSE);
            proj += km * dh[m];
        }
        const float beta_f = static_cast<float>(saved_beta_q8[ht]) * (1.0f / 256.0f);
        const float d_err = err_live ? beta_f * proj : 0.0f;
        for (int m = 0; m < 16; ++m) {
            const float km = static_cast<float>(sm_kw[m]) * (1.0f / 256.0f);
            dhmem[m] = decay_f * (dh[m] - d_err * km);
            hm_cur[m] = hm_prev[m];
        }
    }

    const size_t loc_base = (static_cast<size_t>(bc) * num_heads + head) * 16 * d_head + c;
    for (int m = 0; m < 16; ++m) {
        chunk_dhmem_local[loc_base + m * d_head] = dhmem[m];
    }
}

/// Phase 2 / P2-C: Sequential C-step chunk prefix propagation `carry[c-1] = M[c] @ carry[c] + local[c]`.
/// Grid: (B, num_heads, warps_per_head), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 4) void hopf_qkn_m10_chunk_bwd_prefix_kernel(
    const float* __restrict__ chunk_M,
    const float* __restrict__ chunk_dhmem_local,
    float* __restrict__ chunk_dhmem_init,
    int32_t B,
    int32_t C,
    int32_t d_model,
    int32_t num_heads
) {
    const int b = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int warp_id = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int d_head = d_model / num_heads;
    const int c = warp_id * 32 + lane;
    if (b >= B || head >= num_heads || c >= d_head || C <= 0) return;

    __shared__ float s_M[16][16];

    float carry[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) carry[m] = 0.0f;

    const size_t last_bc = static_cast<size_t>(b) * C + (C - 1);
    const size_t last_base = (last_bc * num_heads + head) * 16 * d_head + c;
    for (int m = 0; m < 16; ++m) {
        chunk_dhmem_init[last_base + m * d_head] = 0.0f;
    }

    for (int cc = C - 1; cc >= 1; --cc) {
        const size_t bc = static_cast<size_t>(b) * C + cc;
        const float* M_ptr = chunk_M + (bc * num_heads + head) * 256;
        for (int idx = lane; idx < 256; idx += 32) {
            s_M[0][idx] = M_ptr[idx];
        }
        __syncwarp();

        const size_t loc_base = (bc * num_heads + head) * 16 * d_head + c;
        float next[16];
        for (int i = 0; i < 16; ++i) {
            float acc = chunk_dhmem_local[loc_base + i * d_head];
            for (int j = 0; j < 16; ++j) {
                acc += s_M[i][j] * carry[j];
            }
            next[i] = acc;
        }
        const size_t prev_base = ((bc - 1) * num_heads + head) * 16 * d_head + c;
        for (int i = 0; i < 16; ++i) {
            carry[i] = next[i];
            chunk_dhmem_init[prev_base + i * d_head] = next[i];
        }
        __syncwarp();
    }
}

/// Phase 2 / P2-C: Pass 2 independent per-chunk V11-F backward scan (reproduces `hopf_qkn_m10_seq_bwd_scan_kernel`).
/// Grid: (B * C, num_heads, warps_per_head), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 2) void hopf_qkn_m10_chunk_bwd_pass2_kernel(
    const int32_t* __restrict__ saved_normed,
    const int32_t* __restrict__ saved_v_proj,
    const int16_t* __restrict__ saved_kq_sh,
    const uint16_t* __restrict__ saved_beta_q8,
    const int32_t* __restrict__ saved_hmem_q18,
    const int16_t* __restrict__ w_conv,
    const int16_t* __restrict__ w_sh_out,
    float* __restrict__ d_carrier,
    float* __restrict__ d_v_out,
    float* __restrict__ bwd_kq_part,
    float* __restrict__ bwd_db_part,
    float* __restrict__ grad_w_conv,
    float* __restrict__ grad_w_sh_out,
    uint32_t* __restrict__ fuse_counts,
    uint32_t* __restrict__ dhmem_gt4,
    const float* __restrict__ chunk_dhmem_init,
    const float* __restrict__ chunk_conv_tail,
    int32_t slot,
    int32_t B,
    int32_t T,
    int32_t W,
    int32_t d_model,
    int32_t num_heads
) {
    const int bc = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int warp_id = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int C = T / W;
    const int d_head = d_model / num_heads;
    const int c = warp_id * 32 + lane;
    if (bc >= B * C || head >= num_heads || c >= d_head || W <= 0) return;

    const int b = bc / C;
    const int c_chunk = bc - b * C;
    const int t_start = c_chunk * W;
    const int t_end = t_start + W;
    const int dim = head * d_head + c;
    const int warps_per_head = d_head >> 5;
    const float hm_scale = 1.0f / 262144.0f;

    __shared__ float sm_kq_out[32];
    __shared__ int16_t sm_kq_cur[16];
    __shared__ int16_t sm_kw[16];

    const int decay_idx = (num_heads <= 4) ? ((head * 2 + 1) & 7) : (head & 7);
    const int64_t decay_q = HEAD_DECAY_Q10_V11D[decay_idx];
    const float decay_f = static_cast<float>(decay_q) * (1.0f / 1024.0f);
    const int64_t wc0_i = w_conv[dim];
    const int64_t wc1_i = w_conv[d_model + dim];
    const int64_t wc2_i = w_conv[2 * d_model + dim];
    const int64_t wc3_i = w_conv[3 * d_model + dim];
    const int64_t wout_i = w_sh_out[dim];
    const float wout_f = static_cast<float>(wout_i) * (1.0f / 1024.0f);
    const float wc0 = static_cast<float>(wc0_i) * (1.0f / 1024.0f);
    const float wc1 = static_cast<float>(wc1_i) * (1.0f / 1024.0f);
    const float wc2 = static_cast<float>(wc2_i) * (1.0f / 1024.0f);
    const float wc3 = static_cast<float>(wc3_i) * (1.0f / 1024.0f);

    float dhmem[16];
    int32_t hm_cur[16];
    const int t_last = t_end - 1;
    const size_t tok_last = static_cast<size_t>(b) * T + t_last;
    const size_t hm_last_base = (tok_last * num_heads + head) * 16 * d_head + c;
    const size_t init_base = (static_cast<size_t>(bc) * num_heads + head) * 16 * d_head + c;
    for (int m = 0; m < 16; ++m) {
        dhmem[m] = chunk_dhmem_init[init_base + m * d_head];
        hm_cur[m] = saved_hmem_q18[hm_last_base + m * d_head];
    }

    int32_t x0_i = saved_normed[tok_last * d_model + dim];
    int32_t x1_i = (t_last >= 1) ? saved_normed[(tok_last - 1) * d_model + dim] : 0;
    int32_t x2_i = (t_last >= 2) ? saved_normed[(tok_last - 2) * d_model + dim] : 0;
    int32_t x3_i = (t_last >= 3) ? saved_normed[(tok_last - 3) * d_model + dim] : 0;

    float gw_c0 = 0.0f, gw_c1 = 0.0f, gw_c2 = 0.0f, gw_c3 = 0.0f;
    float d_lag1 = 0.0f, d_lag2 = 0.0f, d_lag3 = 0.0f;
    if (c_chunk + 1 < C) {
        const size_t tail_off = (static_cast<size_t>(bc + 1) * d_model + dim) * 3;
        d_lag1 = chunk_conv_tail[tail_off];
        d_lag2 = chunk_conv_tail[tail_off + 1];
        d_lag3 = chunk_conv_tail[tail_off + 2];
    }
    float g_wout_acc = 0.0f;
    uint32_t n_gt4 = 0, n_fuse_hm = 0, n_fuse_v = 0, n_fuse_dc = 0;

    for (int t = t_last; t >= t_start; --t) {
        const size_t tok_idx = static_cast<size_t>(b) * T + t;
        const size_t ht = tok_idx * num_heads + head;

        if (lane < 16) {
            sm_kq_cur[lane] = saved_kq_sh[ht * 32 + lane];
        } else {
            const int l16 = lane - 16;
            sm_kw[l16] = (t > 0) ? saved_kq_sh[(ht - num_heads) * 32 + l16] : 0;
        }
        __syncwarp();

        int32_t hm_prev[16];
        if (t > 0) {
            const size_t hm_prev_base = ((tok_idx - 1) * num_heads + head) * 16 * d_head + c;
            for (int m = 0; m < 16; ++m) {
                hm_prev[m] = saved_hmem_q18[hm_prev_base + m * d_head];
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 16; ++m) hm_prev[m] = 0;
        }

        const int32_t v_raw = saved_v_proj[tok_idx * d_model + dim];
        const int64_t v0_i = clamp_i64(static_cast<int64_t>(v_raw), -2048, 2048);
        const float dc = d_carrier[tok_idx * d_model + dim];

        const int64_t conv_raw = (static_cast<int64_t>(x0_i) * wc0_i
                                + static_cast<int64_t>(x1_i) * wc1_i
                                + static_cast<int64_t>(x2_i) * wc2_i
                                + static_cast<int64_t>(x3_i) * wc3_i) >> 10;
        const bool conv_live = (conv_raw >= -512) && (conv_raw <= 512);

        int64_t acc_i = 0;
        for (int m = 0; m < 16; ++m) {
            acc_i += static_cast<int64_t>(sm_kq_cur[m]) * static_cast<int64_t>(hm_cur[m]);
        }
        const int64_t read_i = acc_i >> 18;
        const int64_t mix_raw = (read_i * wout_i) >> 10;
        const bool mix_live = (mix_raw >= -512) && (mix_raw <= 512);
        const bool v_live = (v_raw >= -2048) && (v_raw <= 2048);
        const float dcc = conv_live ? dc : 0.0f;
        const float dcm = mix_live ? dc : 0.0f;

        gw_c0 += dcc * (static_cast<float>(x0_i) * (1.0f / 256.0f));
        gw_c1 += dcc * (static_cast<float>(x1_i) * (1.0f / 256.0f));
        gw_c2 += dcc * (static_cast<float>(x2_i) * (1.0f / 256.0f));
        gw_c3 += dcc * (static_cast<float>(x3_i) * (1.0f / 256.0f));
        const float d_from_conv = dcc * wc0 + d_lag1;
        d_lag1 = d_lag2 + dcc * wc1;
        d_lag2 = d_lag3 + dcc * wc2;
        d_lag3 = dcc * wc3;

        int64_t vold_i = 0;
        for (int m = 0; m < 16; ++m) {
            const int64_t hp = static_cast<int64_t>(hm_prev[m]);
            const int64_t dmi = decay_q18_q10_dev(hp, decay_q);
            vold_i += static_cast<int64_t>(sm_kw[m]) * dmi;
        }
        const int64_t err_raw = v0_i - (vold_i >> 18);
        const bool err_live = (err_raw >= -2048) && (err_raw <= 2048);
        const float err_f = static_cast<float>(clamp_i64(err_raw, -2048, 2048)) * (1.0f / 256.0f);

        const float d_read = dcm * wout_f;
        float dh[16];
        float proj = 0.0f;
        for (int m = 0; m < 16; ++m) {
            const float qm = static_cast<float>(sm_kq_cur[m]) * (1.0f / 256.0f);
            const float km = static_cast<float>(sm_kw[m]) * (1.0f / 256.0f);
            const float x = dhmem[m] + d_read * qm;
            if (fabsf(x) > 4.0f) ++n_gt4;
            if (fabsf(x) > QKN_DHMEM_FUSE) ++n_fuse_hm;
            dh[m] = fminf(fmaxf(x, -QKN_DHMEM_FUSE), QKN_DHMEM_FUSE);
            proj += km * dh[m];
        }

        const float beta_f = static_cast<float>(saved_beta_q8[ht]) * (1.0f / 256.0f);
        const float d_err = err_live ? beta_f * proj : 0.0f;
        const float d_val_v = d_err;

        float db = err_f * proj;
        for (int off = 16; off > 0; off >>= 1) db += __shfl_down_sync(0xFFFFFFFFU, db, off);
        if (lane == 0) bwd_db_part[ht * warps_per_head + warp_id] = db;

        #pragma unroll 1
        for (int m = 0; m < 16; ++m) {
            const float hm = static_cast<float>(hm_cur[m]) * hm_scale;
            const float dfm_m = decay_f * static_cast<float>(hm_prev[m]) * hm_scale;
            const float km = static_cast<float>(sm_kw[m]) * (1.0f / 256.0f);
            float dq = d_read * hm;
            float d_km = beta_f * err_f * dh[m] - d_err * dfm_m;
            dhmem[m] = decay_f * (dh[m] - d_err * km);
            for (int off = 16; off > 0; off >>= 1) {
                dq += __shfl_down_sync(0xFFFFFFFFU, dq, off);
                d_km += __shfl_down_sync(0xFFFFFFFFU, d_km, off);
            }
            if (lane == 0) {
                sm_kq_out[m] = dq;
                sm_kq_out[16 + m] = d_km;
            }
        }
        __syncwarp();
        bwd_kq_part[(ht * warps_per_head + warp_id) * 32 + lane] = sm_kq_out[lane];

        g_wout_acc += dcm * (static_cast<float>(read_i) * (1.0f / 256.0f));
        const float dv = v_live ? d_val_v : 0.0f;
        if (fabsf(dv) > 4.0f) ++n_fuse_v;
        d_v_out[tok_idx * d_model + dim] = fminf(fmaxf(dv, -4.0f), 4.0f);
        const float dcar = dc + d_from_conv;
        if (fabsf(dcar) > 4.0f) ++n_fuse_dc;
        d_carrier[tok_idx * d_model + dim] = fminf(fmaxf(dcar, -4.0f), 4.0f);

        if (t > t_start) {
            const int32_t x3_next = (t >= 4) ? saved_normed[(tok_idx - 4) * d_model + dim] : 0;
            x0_i = x1_i;
            x1_i = x2_i;
            x2_i = x3_i;
            x3_i = x3_next;
            for (int m = 0; m < 16; ++m) hm_cur[m] = hm_prev[m];
        }
    }

    atomicAdd(&grad_w_conv[dim], gw_c0);
    atomicAdd(&grad_w_conv[d_model + dim], gw_c1);
    atomicAdd(&grad_w_conv[2 * d_model + dim], gw_c2);
    atomicAdd(&grad_w_conv[3 * d_model + dim], gw_c3);
    atomicAdd(&grad_w_sh_out[dim], g_wout_acc);
    if (dhmem_gt4 != nullptr && n_gt4) atomicAdd(&dhmem_gt4[slot], n_gt4);
    if (fuse_counts != nullptr) {
        uint32_t* fc = fuse_counts + slot * 4;
        if (n_fuse_hm) atomicAdd(&fc[0], n_fuse_hm);
        if (n_fuse_v) atomicAdd(&fc[1], n_fuse_v);
        if (n_fuse_dc) atomicAdd(&fc[3], n_fuse_dc);
    }
}
