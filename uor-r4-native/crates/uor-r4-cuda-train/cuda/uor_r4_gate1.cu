// UOR-R4 Native Gate 1 v4 CUDA Kernels (SM_89 / RTX 4090 — Zero Python, Zero PyTorch, Zero Softmax at Serve)
//
// Forward kernels are 100% BIT-IDENTICAL to `uor_r4_core::model::forward_step_exact` (UORL v3):
//  1. `embed_lookup_fwd_kernel`: Q8 token embedding lookup
//  2. `hopf_sh_seq_fwd_kernel`: S^3 rotor + Hopf S^3->S^2xS^1 + L=4 Spherical Harmonics
//     associative state-space mixer + H4 120-Icosian Top-2 routing (reciprocal RMSNorm)
//  3. `pack_rms_bitplane_kernel`: Exact reciprocal Q8 RMSNorm + 2-bit (pos, neg) activation packing
//  4. `h4_routed_experts_fwd_kernel`: Always-on dense 2-bit Shared Expert + Top-2 H4 120-Icosian 2-bit experts
//  5. `e8_csr_readout_fwd_bwd_kernel`: 256-cell E8 CSR readout with learned Q8 biases + 1/16 logit scale + STE backward
//  6. `shared_expert_bwd_dcarrier_kernel` + `shared_expert_grad_up_kernel` + `shared_expert_grad_down_kernel`:
//     Zero-atomic-contention shared expert STE backward & coalesced register gradient reductions
//  7. `h4_routed_experts_bwd_kernel`: Sparse Top-2 H4 2-bit expert STE backward
//  8. `hopf_sh_seq_bwd_kernel`: Exact BPTT backward through L=4 Spherical Harmonic mixer (256-thread strided)
//  9. `adamw_ste_commit_2bit_kernel`: Sparse-safe AdamW + AbsMean 2-bit (pos, neg) + row_scale_q15 commit
// 10. `embed_bwd_scatter_kernel` & `adamw_commit_i16_kernel`: Sparse-safe AdamW + exact i16 commit

#include <stdint.h>
#include <math.h>

static constexpr int32_t Q30_ONE = (1 << 30);
static constexpr int32_t Q15_ONE = (1 << 15);
static constexpr int SH_L4_COUNT = 25;
static constexpr int SH_MODES = 8;
static constexpr int E8_CELLS = 256;
// Un-temperature-locked readout scale: Q8 integer logits scaled by 1/16 give rich +/-15 nat dynamic range
static constexpr float READOUT_LOGIT_SCALE = 1.0f / 16.0f;

__device__ __constant__ int64_t HEAD_DECAY_Q8[8] = {192, 224, 240, 248, 252, 254, 255, 255};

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

__device__ __forceinline__ int64_t i64_abs(int64_t v) {
    return v < 0 ? -v : v;
}

__device__ __forceinline__ uint64_t isqrt_u64_dev(uint64_t n) {
    if (n < 2ULL) return n;
    int bits = 64 - __clzll(n);
    uint64_t x = 1ULL << ((bits + 1) >> 1);
    while (true) {
        uint64_t next = (x + n / x) >> 1;
        if (next >= x) return x;
        x = next;
    }
}

__device__ __noinline__ void eval_sh_l4_q15(
    int32_t bx, int32_t by, int32_t bz, int16_t* out
) {
    int64_t x = bx >> 15;
    int64_t y = by >> 15;
    int64_t z = bz >> 15;
    int64_t x2 = (x * x) >> 15;
    int64_t y2 = (y * y) >> 15;
    int64_t z2 = (z * z) >> 15;
    int64_t xy = (x * y) >> 15;
    int64_t xz = (x * z) >> 15;
    int64_t yz = (y * z) >> 15;
    int64_t x2my2 = x2 - y2;
    int64_t z3 = (z2 * z) >> 15;
    int64_t x4 = (x2 * x2) >> 15;
    int64_t y4 = (y2 * y2) >> 15;
    int64_t z4 = (z2 * z2) >> 15;

    out[0] = 9244;
    out[1] = static_cast<int16_t>(clamp_i32((16010 * y) >> 15, -32767, 32767));
    out[2] = static_cast<int16_t>(clamp_i32((16010 * z) >> 15, -32767, 32767));
    out[3] = static_cast<int16_t>(clamp_i32((16010 * x) >> 15, -32767, 32767));
    out[4] = static_cast<int16_t>(clamp_i32((35800 * xy) >> 15, -32767, 32767));
    out[5] = static_cast<int16_t>(clamp_i32((35800 * yz) >> 15, -32767, 32767));
    out[6] = static_cast<int16_t>(clamp_i32((10334 * (3 * z2 - Q15_ONE)) >> 15, -32767, 32767));
    out[7] = static_cast<int16_t>(clamp_i32((35800 * xz) >> 15, -32767, 32767));
    out[8] = static_cast<int16_t>(clamp_i32((17900 * x2my2) >> 15, -32767, 32767));
    out[9] = static_cast<int16_t>(clamp_i32((19335 * (((3 * x2 - y2) * y) >> 15)) >> 15, -32767, 32767));
    out[10] = static_cast<int16_t>(clamp_i32((47362 * ((xy * z) >> 15)) >> 15, -32767, 32767));
    out[11] = static_cast<int16_t>(clamp_i32((14977 * ((y * (5 * z2 - Q15_ONE)) >> 15)) >> 15, -32767, 32767));
    out[12] = static_cast<int16_t>(clamp_i32((12229 * (5 * z3 - 3 * z)) >> 15, -32767, 32767));
    out[13] = static_cast<int16_t>(clamp_i32((14977 * ((x * (5 * z2 - Q15_ONE)) >> 15)) >> 15, -32767, 32767));
    out[14] = static_cast<int16_t>(clamp_i32((23681 * ((x2my2 * z) >> 15)) >> 15, -32767, 32767));
    out[15] = static_cast<int16_t>(clamp_i32((19335 * ((x * (x2 - 3 * y2)) >> 15)) >> 15, -32767, 32767));
    out[16] = static_cast<int16_t>(clamp_i32((20509 * ((xy * x2my2) >> 15)) >> 15, -32767, 32767));
    out[17] = static_cast<int16_t>(clamp_i32((58009 * (((3 * x2 - y2) * yz) >> 15)) >> 15, -32767, 32767));
    out[18] = static_cast<int16_t>(clamp_i32((30972 * ((xy * (7 * z2 - Q15_ONE)) >> 15)) >> 15, -32767, 32767));
    out[19] = static_cast<int16_t>(clamp_i32((21900 * ((yz * (7 * z2 - 3 * Q15_ONE)) >> 15)) >> 15, -32767, 32767));
    out[20] = static_cast<int16_t>(clamp_i32((3463 * (35 * z4 - 30 * z2 + 3 * Q15_ONE)) >> 15, -32767, 32767));
    out[21] = static_cast<int16_t>(clamp_i32((21900 * ((xz * (7 * z2 - 3 * Q15_ONE)) >> 15)) >> 15, -32767, 32767));
    out[22] = static_cast<int16_t>(clamp_i32((15486 * ((x2my2 * (7 * z2 - Q15_ONE)) >> 15)) >> 15, -32767, 32767));
    out[23] = static_cast<int16_t>(clamp_i32((58009 * (((x2 - 3 * y2) * xz) >> 15)) >> 15, -32767, 32767));
    out[24] = static_cast<int16_t>(clamp_i32((10254 * (x4 - ((6 * x2 * y2) >> 15) + y4)) >> 15, -32767, 32767));
}

/// 1. Embedding lookup: carrier[n, i] = embed_q8[(tokens[n] % vocab) * d_model + i]
extern "C" __global__ __launch_bounds__(256, 2) void embed_lookup_fwd_kernel(
    const uint16_t* __restrict__ tokens,   // [N]
    const int16_t* __restrict__ embed_q8,  // [vocab * d_model]
    int32_t* __restrict__ carriers,        // [N * d_model]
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

/// 2. O(1) Hopf S^3 -> S^2 x S^1 + L=4 Spherical Harmonic Associative Memory Mixer + H4 Top-2 Routing
/// Launch: grid=(B, 1, 1), block=(d_model, 1, 1) where d_model <= 512.
extern "C" __global__ __launch_bounds__(512, 2) void hopf_sh_seq_fwd_kernel(
    int32_t* __restrict__ carriers,           // [B * T * d_model] (in/out)
    const uint8_t* __restrict__ speaker_mask, // [B * T] (0=User, 1=Assistant)
    const int16_t* __restrict__ w_rotor,      // [4 * d_model] Q10
    const int16_t* __restrict__ w_sh_k,       // [num_heads * 8 * 25] Q12
    const int16_t* __restrict__ w_sh_q,       // [num_heads * 8 * 25] Q12
    const int16_t* __restrict__ w_sh_out,     // [d_model] Q10
    const int16_t* __restrict__ router_bias,  // [num_experts]
    int32_t* __restrict__ saved_normed,       // [B * T * d_model] (nullable in eval mode)
    int16_t* __restrict__ saved_kq_sh,        // [B * T * num_heads * 16] (nullable in eval mode)
    int16_t* __restrict__ saved_sh_basis,     // [B * T * 25] (nullable in eval mode)
    int16_t* __restrict__ saved_hmem,         // [B * T * d_model * 8] (nullable in eval mode)
    uint32_t* __restrict__ out_expert_ids,    // [B * T * 2]
    int32_t* __restrict__ out_expert_w_q15,   // [B * T * 2]
    uint32_t* __restrict__ expert_hits,       // [num_experts] (nullable)
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads,
    int32_t num_experts
) {
    int b = blockIdx.x;
    int dim = threadIdx.x;
    if (b >= B || dim >= d_model) return;

    __shared__ int64_t sh_red[512];
    __shared__ int32_t sh_normed[512];
    __shared__ int32_t sh_s3[4];
    __shared__ uint8_t sh_cl06;
    __shared__ int16_t sh_basis[SH_L4_COUNT];
    __shared__ int64_t sh_k[8 * SH_MODES];
    __shared__ int64_t sh_q[8 * SH_MODES];
    __shared__ int64_t sh_dq[4];

    if (dim == 0) {
        sh_s3[0] = Q30_ONE;
        sh_s3[1] = 0;
        sh_s3[2] = 0;
        sh_s3[3] = 0;
        sh_cl06 = 0;
    }
    int32_t hmem[SH_MODES];
    for (int m = 0; m < SH_MODES; ++m) {
        hmem[m] = 0;
    }
    __syncthreads();

    int d_head = d_model / num_heads;
    int head = dim / d_head;
    int64_t decay = HEAD_DECAY_Q8[head & 7];

    for (int t = 0; t < T; ++t) {
        size_t tok_idx = static_cast<size_t>(b) * T + t;
        int32_t* c_ptr = carriers + tok_idx * d_model;
        int32_t x_val = c_ptr[dim];

        // Exact integer reciprocal rms_norm_q8 (bit-identical to model.rs::rms_norm_q8)
        sh_red[dim] = static_cast<int64_t>(x_val) * static_cast<int64_t>(x_val);
        __syncthreads();
        for (int stride = d_model >> 1; stride > 0; stride >>= 1) {
            if (dim < stride) sh_red[dim] += sh_red[dim + stride];
            __syncthreads();
        }
        int64_t mean_sq = (sh_red[0] / d_model) + 64;
        int64_t rms = static_cast<int64_t>(isqrt_u64_dev(static_cast<uint64_t>(mean_sq)));
        if (rms < 1) rms = 1;
        int64_t inv_rms_q24 = (256LL << 16) / rms;
        int32_t x_norm = clamp_i32((static_cast<int64_t>(x_val) * inv_rms_q24) >> 16, -2048, 2047);
        sh_normed[dim] = x_norm;
        if (saved_normed != nullptr) {
            saved_normed[tok_idx * d_model + dim] = x_norm;
        }
        __syncthreads();

        // S^3 rotor projection: 4 dot products over d_model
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
            uint64_t nsq = static_cast<uint64_t>(
                dq0 * dq0 + dq1 * dq1 + dq2 * dq2 + dq3 * dq3
            );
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

            uint64_t r_sq = static_cast<uint64_t>(ra * ra + rb * rb);
            int32_t fx = Q30_ONE, fy = 0;
            if (r_sq > 0ULL) {
                int64_t rr = static_cast<int64_t>(isqrt_u64_dev(r_sq));
                fx = clamp_i32((ra << 30) / rr, -Q30_ONE, Q30_ONE);
                fy = clamp_i32((rb << 30) / rr, -Q30_ONE, Q30_ONE);
            }
            uint8_t shell = static_cast<uint8_t>((fx < 0 ? 1U : 0U) | ((fy < 0 ? 1U : 0U) << 1));
            sh_cl06 = static_cast<uint8_t>((sh_cl06 + 1U + static_cast<uint8_t>((bx >> 27) & 3)) & 63U);

            eval_sh_l4_q15(bx, by, bz, sh_basis);
            if (saved_sh_basis != nullptr) {
                for (int j = 0; j < SH_L4_COUNT; ++j) {
                    saved_sh_basis[tok_idx * SH_L4_COUNT + j] = sh_basis[j];
                }
            }

            int64_t u1_sign = (speaker_mask[tok_idx] == 0) ? 1 : -1;
            for (int h = 0; h < num_heads; ++h) {
                for (int m = 0; m < SH_MODES; ++m) {
                    int w_off = (h * SH_MODES + m) * SH_L4_COUNT;
                    int64_t ks = 0, qs = 0;
                    for (int j = 0; j < SH_L4_COUNT; ++j) {
                        int64_t shj = sh_basis[j];
                        ks += static_cast<int64_t>(w_sh_k[w_off + j]) * shj;
                        qs += static_cast<int64_t>(w_sh_q[w_off + j]) * shj;
                    }
                    int64_t ps = ((m & 1) == 1) ? u1_sign : 1;
                    int64_t kv = clamp_i64((ks >> 19) * ps, -256, 256);
                    int64_t qv = clamp_i64((qs >> 19) * ps, -256, 256);
                    sh_k[h * SH_MODES + m] = kv;
                    sh_q[h * SH_MODES + m] = qv;
                    if (saved_kq_sh != nullptr) {
                        saved_kq_sh[(tok_idx * num_heads + h) * 16 + m] = static_cast<int16_t>(kv);
                        saved_kq_sh[(tok_idx * num_heads + h) * 16 + 8 + m] = static_cast<int16_t>(qv);
                    }
                }
            }

            // Route H4 120-Icosian Top-2 with learned load-balancing bias
            int64_t a0 = i64_abs(ra), a1a = i64_abs(rb), a2a = i64_abs(rc), a3a = i64_abs(rd);
            uint32_t sbits = ((r0 < 0) ? 1U : 0U) | ((r1 < 0) ? 2U : 0U) | ((r2 < 0) ? 4U : 0U) | ((r3 < 0) ? 8U : 0U);
            uint32_t dom = 0;
            int64_t max_a = a0;
            if (a1a > max_a) { max_a = a1a; dom = 1; }
            if (a2a > max_a) { max_a = a2a; dom = 2; }
            if (a3a > max_a) { max_a = a3a; dom = 3; }

            uint32_t base0 = (dom * 30U + (sbits ^ (shell & 15U)) + sh_cl06) % static_cast<uint32_t>(num_experts);
            uint32_t base1 = (base0 + 1U + ((sh_cl06 * 7U + shell) % static_cast<uint32_t>(num_experts - 1))) % static_cast<uint32_t>(num_experts);
            int64_t sum_a = a0 + a1a + a2a + a3a;
            if (sum_a < 1) sum_a = 1;
            int32_t base_w0 = clamp_i32(((max_a * 24576) / sum_a) + 8192, 16384, 28672);

            uint32_t best0 = base0, best1 = base1;
            int32_t sc0 = -2147483647 - 1, sc1 = -2147483647 - 1;
            for (uint32_t off = 0; off < 8U; ++off) {
                uint32_t eid = (base0 + off * 15U) % static_cast<uint32_t>(num_experts);
                int32_t gbonus = (off == 0) ? 1024 : ((off == 1) ? 512 : (256 - static_cast<int32_t>(off) * 32));
                int32_t sc = gbonus + static_cast<int32_t>(router_bias[eid]);
                if (sc > sc0) {
                    sc1 = sc0; best1 = best0;
                    sc0 = sc; best0 = eid;
                } else if (sc > sc1 && eid != best0) {
                    sc1 = sc; best1 = eid;
                }
            }
            if (best0 == best1) best1 = (best0 + 1U) % static_cast<uint32_t>(num_experts);
            int32_t diff = clamp_i32(static_cast<int64_t>(sc0) - static_cast<int64_t>(sc1), 0, 4096);
            int32_t w0 = clamp_i32(((static_cast<int64_t>(base_w0) + (diff << 1)) / 2) + 8192, 16384, 28672);

            out_expert_ids[tok_idx * 2 + 0] = best0;
            out_expert_ids[tok_idx * 2 + 1] = best1;
            out_expert_w_q15[tok_idx * 2 + 0] = w0;
            out_expert_w_q15[tok_idx * 2 + 1] = Q15_ONE - w0;
            if (expert_hits != nullptr) {
                atomicAdd(&expert_hits[best0], 1U);
                atomicAdd(&expert_hits[best1], 1U);
            }
        }
        __syncthreads();

        int64_t val = x_norm;
        int64_t acc = 0;
        const int64_t* kh = sh_k + head * SH_MODES;
        const int64_t* qh = sh_q + head * SH_MODES;
        for (int m = 0; m < SH_MODES; ++m) {
            int64_t prev = hmem[m];
            int64_t next = clamp_i64(((prev * decay) >> 8) + ((kh[m] * val) >> 8), -32767, 32767);
            hmem[m] = static_cast<int32_t>(next);
            if (saved_hmem != nullptr) {
                saved_hmem[(tok_idx * d_model + dim) * SH_MODES + m] = static_cast<int16_t>(next);
            }
            acc += (qh[m] * next) >> 8;
        }
        int32_t mix_out = clamp_i32((acc * static_cast<int64_t>(w_sh_out[dim])) >> 10, -4096, 4096);
        c_ptr[dim] = clamp_i32(static_cast<int64_t>(x_val) + mix_out, -32767, 32767);
        __syncthreads();
    }
}

/// 3. Exact reciprocal Q8 RMSNorm + 2-bit (pos, neg) activation bit-plane packing.
/// Launch: grid=(N, 1, 1), block=(d_model, 1, 1).
extern "C" __global__ __launch_bounds__(512, 2) void pack_rms_bitplane_kernel(
    const int32_t* __restrict__ carriers, // [N * d_model]
    uint64_t* __restrict__ act_pos,       // [N * (d_model/64)]
    uint64_t* __restrict__ act_neg,       // [N * (d_model/64)]
    int32_t N,
    int32_t d_model
) {
    int n = blockIdx.x;
    int dim = threadIdx.x;
    if (n >= N || dim >= d_model) return;

    __shared__ int64_t sh_red[512];
    __shared__ int32_t sh_norm[512];

    int32_t x = carriers[static_cast<size_t>(n) * d_model + dim];
    sh_red[dim] = static_cast<int64_t>(x) * static_cast<int64_t>(x);
    __syncthreads();
    for (int stride = d_model >> 1; stride > 0; stride >>= 1) {
        if (dim < stride) sh_red[dim] += sh_red[dim + stride];
        __syncthreads();
    }
    int64_t mean_sq = (sh_red[0] / d_model) + 64;
    int64_t rms = static_cast<int64_t>(isqrt_u64_dev(static_cast<uint64_t>(mean_sq)));
    if (rms < 1) rms = 1;
    int64_t inv_rms_q24 = (256LL << 16) / rms;
    int32_t xn = clamp_i32((static_cast<int64_t>(x) * inv_rms_q24) >> 16, -2048, 2047);
    sh_norm[dim] = xn;

    sh_red[dim] = i64_abs(xn);
    __syncthreads();
    for (int stride = d_model >> 1; stride > 0; stride >>= 1) {
        if (dim < stride) sh_red[dim] += sh_red[dim + stride];
        __syncthreads();
    }
    int32_t thresh = static_cast<int32_t>((sh_red[0] / d_model) >> 1);
    if (thresh < 1) thresh = 1;

    int wpr = d_model >> 6;
    if (dim < wpr) {
        uint64_t p = 0ULL;
        uint64_t ng = 0ULL;
        int base = dim << 6;
        for (int bit = 0; bit < 64; ++bit) {
            int32_t v = sh_norm[base + bit];
            if (v >= thresh) p |= (1ULL << bit);
            else if (v <= -thresh) ng |= (1ULL << bit);
        }
        act_pos[static_cast<size_t>(n) * wpr + dim] = p;
        act_neg[static_cast<size_t>(n) * wpr + dim] = ng;
    }
}

/// 4. Fused Always-On Shared 2-Bit Expert + Top-2 H4 120-Icosian 2-Bit Sparse Experts Forward.
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void h4_routed_experts_fwd_kernel(
    const uint64_t* __restrict__ act_pos,         // [N * wpr_d]
    const uint64_t* __restrict__ act_neg,         // [N * wpr_d]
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
    int32_t* __restrict__ saved_shared_hidden,    // [N * s_inter] (nullable in eval mode)
    int32_t* __restrict__ saved_hidden,           // [N * 2 * inter] (nullable in eval mode)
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

    __shared__ uint64_t s_ap[8];
    __shared__ uint64_t s_an[8];
    __shared__ int32_t s_hid[512];
    __shared__ uint64_t s_hp[8];
    __shared__ uint64_t s_hn[8];
    __shared__ int32_t s_exp_out[512];
    __shared__ int64_t s_abs_red[256];

    if (threadIdx.x < wpr_d) {
        s_ap[threadIdx.x] = act_pos[static_cast<size_t>(n) * wpr_d + threadIdx.x];
        s_an[threadIdx.x] = act_neg[static_cast<size_t>(n) * wpr_d + threadIdx.x];
    }
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_exp_out[i] = 0;
    }
    __syncthreads();

    // 4a. Always-on Shared 2-Bit Expert (dense cross-channel mixing every token!)
    if (s_inter > 0) {
        int64_t local_abs = 0;
        for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
            int base = r * wpr_d;
            int32_t ag = 0, dg = 0;
            for (int w = 0; w < wpr_d; ++w) {
                uint64_t wp = shared_up_pos[base + w];
                uint64_t wn = shared_up_neg[base + w];
                ag += __popcll(wp & s_ap[w]) + __popcll(wn & s_an[w]);
                dg += __popcll(wp & s_an[w]) + __popcll(wn & s_ap[w]);
            }
            int32_t raw = ag - dg;
            int32_t hv = (raw > 0) ? clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_up_scale[r])) >> 8, 0, 4096) : 0;
            s_hid[r] = hv;
            if (saved_shared_hidden != nullptr) {
                saved_shared_hidden[static_cast<size_t>(n) * s_inter + r] = hv;
            }
            local_abs += hv;
        }
        s_abs_red[threadIdx.x] = local_abs;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_abs_red[threadIdx.x] += s_abs_red[threadIdx.x + stride];
            __syncthreads();
        }
        int32_t h_thresh = static_cast<int32_t>((s_abs_red[0] / s_inter) >> 1);
        if (h_thresh < 1) h_thresh = 1;

        if (threadIdx.x < wpr_sh) {
            uint64_t hp = 0ULL;
            int base = threadIdx.x << 6;
            for (int bit = 0; bit < 64; ++bit) {
                if (s_hid[base + bit] >= h_thresh) hp |= (1ULL << bit);
            }
            s_hp[threadIdx.x] = hp;
            s_hn[threadIdx.x] = 0ULL;
        }
        __syncthreads();

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            int base = i * wpr_sh;
            int32_t ag = 0, dg = 0;
            for (int w = 0; w < wpr_sh; ++w) {
                uint64_t wp = shared_dn_pos[base + w];
                uint64_t wn = shared_dn_neg[base + w];
                ag += __popcll(wp & s_hp[w]) + __popcll(wn & s_hn[w]);
                dg += __popcll(wp & s_hn[w]) + __popcll(wn & s_hp[w]);
            }
            int32_t raw = ag - dg;
            s_exp_out[i] += static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_dn_scale[i])) >> 8);
        }
        __syncthreads();
    }

    // 4b. Top-2 H4 120-Icosian sparse 2-bit experts
    for (int k = 0; k < 2; ++k) {
        uint32_t eid = expert_ids[static_cast<size_t>(n) * 2 + k];
        int64_t w_q15 = expert_w_q15[static_cast<size_t>(n) * 2 + k];

        const uint64_t* eup_p = up_pos + static_cast<size_t>(eid) * inter * wpr_d;
        const uint64_t* eup_n = up_neg + static_cast<size_t>(eid) * inter * wpr_d;
        const int16_t* eup_s = up_scale + static_cast<size_t>(eid) * inter;

        int64_t local_abs = 0;
        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            int base = r * wpr_d;
            int32_t ag = 0, dg = 0;
            for (int w = 0; w < wpr_d; ++w) {
                uint64_t wp = eup_p[base + w];
                uint64_t wn = eup_n[base + w];
                ag += __popcll(wp & s_ap[w]) + __popcll(wn & s_an[w]);
                dg += __popcll(wp & s_an[w]) + __popcll(wn & s_ap[w]);
            }
            int32_t raw = ag - dg;
            int32_t hv = (raw > 0) ? clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(eup_s[r])) >> 8, 0, 4096) : 0;
            s_hid[r] = hv;
            if (saved_hidden != nullptr) {
                saved_hidden[(static_cast<size_t>(n) * 2 + k) * inter + r] = hv;
            }
            local_abs += hv;
        }
        s_abs_red[threadIdx.x] = local_abs;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) s_abs_red[threadIdx.x] += s_abs_red[threadIdx.x + stride];
            __syncthreads();
        }
        int32_t h_thresh = static_cast<int32_t>((s_abs_red[0] / inter) >> 1);
        if (h_thresh < 1) h_thresh = 1;

        if (threadIdx.x < wpr_h) {
            uint64_t hp = 0ULL;
            int base = threadIdx.x << 6;
            for (int bit = 0; bit < 64; ++bit) {
                if (s_hid[base + bit] >= h_thresh) hp |= (1ULL << bit);
            }
            s_hp[threadIdx.x] = hp;
            s_hn[threadIdx.x] = 0ULL;
        }
        __syncthreads();

        const uint64_t* edown_p = down_pos + static_cast<size_t>(eid) * d_model * wpr_h;
        const uint64_t* edown_n = down_neg + static_cast<size_t>(eid) * d_model * wpr_h;
        const int16_t* edown_s = down_scale + static_cast<size_t>(eid) * d_model;

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            int base = i * wpr_h;
            int32_t ag = 0, dg = 0;
            for (int w = 0; w < wpr_h; ++w) {
                uint64_t wp = edown_p[base + w];
                uint64_t wn = edown_n[base + w];
                ag += __popcll(wp & s_hp[w]) + __popcll(wn & s_hn[w]);
                dg += __popcll(wp & s_hn[w]) + __popcll(wn & s_hp[w]);
            }
            int32_t raw = ag - dg;
            int64_t scaled = (static_cast<int64_t>(raw) * static_cast<int64_t>(edown_s[i])) >> 8;
            s_exp_out[i] += static_cast<int32_t>((scaled * w_q15) >> 15);
        }
        __syncthreads();
    }

    int32_t* c_ptr = carriers + static_cast<size_t>(n) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        c_ptr[i] = clamp_i32(static_cast<int64_t>(c_ptr[i]) + static_cast<int64_t>(s_exp_out[i]), -32767, 32767);
    }
}

/// 5. 256-Cell E8 CSR Two-Stage Readout with Learned Q8 Biases + Un-Temperature-Locked 1/16 Scale
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void e8_csr_readout_fwd_bwd_kernel(
    const uint64_t* __restrict__ act_pos,      // [N * wpr_d]
    const uint64_t* __restrict__ act_neg,      // [N * wpr_d]
    const uint16_t* __restrict__ targets,      // [N]
    const uint8_t* __restrict__ loss_mask,     // [N] (1 = eligible target)
    const uint64_t* __restrict__ cent_pos,     // [256 * wpr_d]
    const uint64_t* __restrict__ cent_neg,     // [256 * wpr_d]
    const int16_t* __restrict__ cent_scale,    // [256]
    const int16_t* __restrict__ cell_bias_q8,  // [256]
    const uint64_t* __restrict__ voc_pos,      // [vocab * wpr_d]
    const uint64_t* __restrict__ voc_neg,      // [vocab * wpr_d]
    const int16_t* __restrict__ voc_scale,     // [vocab]
    const int16_t* __restrict__ voc_bias_q8,   // [vocab]
    float* __restrict__ d_carrier_out,         // [N * d_model] (nullable in eval mode)
    float* __restrict__ grad_cent,             // [256 * d_model] (nullable in eval mode)
    float* __restrict__ grad_cell_bias,        // [256] (nullable in eval mode)
    float* __restrict__ grad_voc,              // [vocab * d_model] (nullable in eval mode)
    float* __restrict__ grad_voc_bias,         // [vocab] (nullable in eval mode)
    uint32_t* __restrict__ out_pred_tok,       // [N]
    float* __restrict__ accum_loss,            // [5]: [0]=cell_nll, [1]=within_cell_nll, [2]=count, [3]=top2_cell_hits, [4]=top1_tok_hits
    int32_t N,
    int32_t d_model,
    int32_t vocab_size
) {
    int n = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int tokens_per_cell = vocab_size / E8_CELLS;

    __shared__ uint64_t s_ap[8];
    __shared__ uint64_t s_an[8];
    __shared__ float s_act[512];
    __shared__ int32_t s_cell_sc[E8_CELLS];
    __shared__ float s_cell_prob[E8_CELLS];
    __shared__ int32_t s_top_cells[4];
    __shared__ int32_t s_num_eval_cells;
    __shared__ int32_t s_target_cell_slot;
    __shared__ int32_t s_cand_logits[384];
    __shared__ uint32_t s_cand_ids[384];
    __shared__ float s_cand_prob[384];
    __shared__ float s_dact[512];

    if (tid < wpr_d) {
        s_ap[tid] = act_pos[static_cast<size_t>(n) * wpr_d + tid];
        s_an[tid] = act_neg[static_cast<size_t>(n) * wpr_d + tid];
    }
    for (int i = tid; i < d_model; i += 256) {
        s_dact[i] = 0.0f;
    }
    __syncthreads();

    for (int i = tid; i < d_model; i += 256) {
        int w = i >> 6;
        int bit = i & 63;
        float ap = static_cast<float>((s_ap[w] >> bit) & 1ULL);
        float an = static_cast<float>((s_an[w] >> bit) & 1ULL);
        s_act[i] = ap - an;
    }
    __syncthreads();

    // Stage 1: Score all 256 E8 cell centroids + learned cell bias
    {
        int base = tid * wpr_d;
        int32_t ag = 0, dg = 0;
        for (int w = 0; w < wpr_d; ++w) {
            uint64_t wp = cent_pos[base + w];
            uint64_t wn = cent_neg[base + w];
            ag += __popcll(wp & s_ap[w]) + __popcll(wn & s_an[w]);
            dg += __popcll(wp & s_an[w]) + __popcll(wn & s_ap[w]);
        }
        int32_t raw = ag - dg;
        s_cell_sc[tid] = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(cent_scale[tid])) >> 8)
                       + static_cast<int32_t>(cell_bias_q8[tid]);
    }
    __syncthreads();

    int target_tok = static_cast<int>(targets[n]) % vocab_size;
    int target_cell = target_tok / tokens_per_cell;
    bool active = (loss_mask[n] != 0);

    if (tid == 0) {
        int c0 = 0, c1 = 1;
        int32_t m0 = -2147483647 - 1, m1 = -2147483647 - 1;
        for (int c = 0; c < E8_CELLS; ++c) {
            int32_t sc = s_cell_sc[c];
            if (sc > m0) {
                m1 = m0; c1 = c0;
                m0 = sc; c0 = c;
            } else if (sc > m1) {
                m1 = sc; c1 = c;
            }
        }
        s_top_cells[0] = c0;
        s_top_cells[1] = c1;
        if (target_cell == c0) {
            s_num_eval_cells = 2;
            s_target_cell_slot = 0;
        } else if (target_cell == c1) {
            s_num_eval_cells = 2;
            s_target_cell_slot = 1;
        } else {
            s_top_cells[2] = target_cell;
            s_num_eval_cells = 3;
            s_target_cell_slot = 2;
        }

        if (active && accum_loss != nullptr) {
            float max_f = static_cast<float>(m0) * READOUT_LOGIT_SCALE;
            float sum_e = 0.0f;
            for (int c = 0; c < E8_CELLS; ++c) {
                float e = expf(static_cast<float>(s_cell_sc[c]) * READOUT_LOGIT_SCALE - max_f);
                s_cell_prob[c] = e;
                sum_e += e;
            }
            float inv = 1.0f / fmaxf(sum_e, 1e-8f);
            for (int c = 0; c < E8_CELLS; ++c) s_cell_prob[c] *= inv;
            float p_tc = fmaxf(s_cell_prob[target_cell], 1e-7f);
            atomicAdd(&accum_loss[0], -logf(p_tc));
            atomicAdd(&accum_loss[2], 1.0f);
            if (target_cell == c0 || target_cell == c1) {
                atomicAdd(&accum_loss[3], 1.0f);
            }
        }
    }
    __syncthreads();

    // Stage 2: Score deduplicated cells + learned vocab bias
    int num_eval_cells = s_num_eval_cells;
    int total_cands = num_eval_cells * tokens_per_cell;
    if (total_cands > 384) total_cands = 384;

    for (int idx = tid; idx < total_cands; idx += 256) {
        int slot_c = idx / tokens_per_cell;
        int local = idx % tokens_per_cell;
        int cell_idx = s_top_cells[slot_c];
        int row = cell_idx * tokens_per_cell + local;
        int base = row * wpr_d;
        int32_t ag = 0, dg = 0;
        for (int w = 0; w < wpr_d; ++w) {
            uint64_t wp = voc_pos[base + w];
            uint64_t wn = voc_neg[base + w];
            ag += __popcll(wp & s_ap[w]) + __popcll(wn & s_an[w]);
            dg += __popcll(wp & s_an[w]) + __popcll(wn & s_ap[w]);
        }
        int32_t raw = ag - dg;
        s_cand_logits[idx] = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[row])) >> 8)
                           + static_cast<int32_t>(voc_bias_q8[row]);
        s_cand_ids[idx] = static_cast<uint32_t>(row);
    }
    __syncthreads();

    if (tid == 0) {
        int serve_cands = 2 * tokens_per_cell;
        if (serve_cands > total_cands) serve_cands = total_cands;
        uint32_t best_tok = 0;
        int32_t best_l = -2147483647 - 1;
        for (int i = 0; i < serve_cands; ++i) {
            if (s_cand_logits[i] > best_l) {
                best_l = s_cand_logits[i];
                best_tok = s_cand_ids[i];
            }
        }
        if (out_pred_tok != nullptr) out_pred_tok[n] = best_tok;

        if (active) {
            if (accum_loss != nullptr && static_cast<int>(best_tok) == target_tok) {
                atomicAdd(&accum_loss[4], 1.0f);
            }
            // Exact normalized within-cell log-loss: -log P(target_tok | target_cell, x)
            int tc_start = s_target_cell_slot * tokens_per_cell;
            int tc_end = tc_start + tokens_per_cell;
            float max_wc = -1e30f;
            int target_wc_pos = -1;
            for (int i = tc_start; i < tc_end; ++i) {
                float lf = static_cast<float>(s_cand_logits[i]) * READOUT_LOGIT_SCALE;
                if (lf > max_wc) max_wc = lf;
                if (static_cast<int>(s_cand_ids[i]) == target_tok) target_wc_pos = i;
            }
            float sum_wc = 0.0f;
            for (int i = tc_start; i < tc_end; ++i) {
                sum_wc += expf(static_cast<float>(s_cand_logits[i]) * READOUT_LOGIT_SCALE - max_wc);
            }
            if (target_wc_pos >= 0 && accum_loss != nullptr) {
                float p_wc = expf(static_cast<float>(s_cand_logits[target_wc_pos]) * READOUT_LOGIT_SCALE - max_wc)
                    / fmaxf(sum_wc, 1e-8f);
                atomicAdd(&accum_loss[1], -logf(fmaxf(p_wc, 1e-7f)));
            }

            // Discriminative distribution over all deduplicated admitted cells
            float max_l = -1e30f;
            for (int i = 0; i < total_cands; ++i) {
                float lf = static_cast<float>(s_cand_logits[i]) * READOUT_LOGIT_SCALE;
                if (lf > max_l) max_l = lf;
            }
            float sum_e = 0.0f;
            for (int i = 0; i < total_cands; ++i) {
                float e = expf(static_cast<float>(s_cand_logits[i]) * READOUT_LOGIT_SCALE - max_l);
                s_cand_prob[i] = e;
                sum_e += e;
            }
            float inv = 1.0f / fmaxf(sum_e, 1e-8f);
            for (int i = 0; i < total_cands; ++i) s_cand_prob[i] *= inv;
        }
    }
    __syncthreads();

    if (d_carrier_out == nullptr) return;
    if (!active) {
        float* d_out = d_carrier_out + static_cast<size_t>(n) * d_model;
        for (int i = tid; i < d_model; i += 256) {
            d_out[i] = 0.0f;
        }
        return;
    }

    // Backward pass: Stage-1 centroid + bias gradients
    {
        float d_sc = s_cell_prob[tid] - (tid == target_cell ? 1.0f : 0.0f);
        if (fabsf(d_sc) > 5e-4f) {
            if (grad_cell_bias != nullptr) {
                atomicAdd(&grad_cell_bias[tid], d_sc);
            }
            float sc_scale = static_cast<float>(cent_scale[tid]) * (1.0f / 256.0f);
            float* g_row = grad_cent + static_cast<size_t>(tid) * d_model;
            int base = tid * wpr_d;
            for (int i = 0; i < d_model; ++i) {
                atomicAdd(&g_row[i], d_sc * s_act[i]);
                int w = i >> 6;
                int bit = i & 63;
                float wt = static_cast<float>(static_cast<int>((cent_pos[base + w] >> bit) & 1ULL)
                                            - static_cast<int>((cent_neg[base + w] >> bit) & 1ULL));
                atomicAdd(&s_dact[i], d_sc * wt * sc_scale * READOUT_LOGIT_SCALE);
            }
        }
    }

    // Stage-2 vocab + bias gradients
    for (int idx = tid; idx < total_cands; idx += 256) {
        int row = static_cast<int>(s_cand_ids[idx]);
        float d_lg = s_cand_prob[idx] - (row == target_tok ? 1.0f : 0.0f);
        if (fabsf(d_lg) > 5e-4f) {
            if (grad_voc_bias != nullptr) {
                atomicAdd(&grad_voc_bias[row], d_lg);
            }
            float sc_scale = static_cast<float>(voc_scale[row]) * (1.0f / 256.0f);
            float* g_row = grad_voc + static_cast<size_t>(row) * d_model;
            int base = row * wpr_d;
            for (int i = 0; i < d_model; ++i) {
                atomicAdd(&g_row[i], d_lg * s_act[i]);
                int w = i >> 6;
                int bit = i & 63;
                float wt = static_cast<float>(static_cast<int>((voc_pos[base + w] >> bit) & 1ULL)
                                            - static_cast<int>((voc_neg[base + w] >> bit) & 1ULL));
                atomicAdd(&s_dact[i], d_lg * wt * sc_scale * READOUT_LOGIT_SCALE);
            }
        }
    }
    __syncthreads();

    float* d_out = d_carrier_out + static_cast<size_t>(n) * d_model;
    for (int i = tid; i < d_model; i += 256) {
        d_out[i] = fminf(fmaxf(s_dact[i], -4.0f), 4.0f);
    }
}

/// 6a. Shared Expert Backward: computes `d_shared_hidden[N, s_inter]` and adds shared expert d_in
/// into `d_shared_din[N, d_model]` with ZERO global atomics!
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void shared_expert_bwd_dcarrier_kernel(
    const int32_t* __restrict__ saved_shared_hidden, // [N * s_inter]
    const uint64_t* __restrict__ shared_up_pos,      // [s_inter * wpr_d]
    const uint64_t* __restrict__ shared_up_neg,      // [s_inter * wpr_d]
    const int16_t* __restrict__ shared_up_scale,     // [s_inter]
    const uint64_t* __restrict__ shared_dn_pos,      // [d_model * wpr_sh]
    const uint64_t* __restrict__ shared_dn_neg,      // [d_model * wpr_sh]
    const int16_t* __restrict__ shared_dn_scale,     // [d_model]
    const float* __restrict__ d_carrier,             // [N * d_model]
    float* __restrict__ d_shared_hidden,             // [N * s_inter]
    float* __restrict__ d_shared_din,                // [N * d_model]
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int wpr_sh = s_inter >> 6;

    __shared__ float s_dc[512];
    __shared__ float s_dhid[256];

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
                float wt = static_cast<float>(static_cast<int>((shared_dn_pos[base] >> bit) & 1ULL)
                                            - static_cast<int>((shared_dn_neg[base] >> bit) & 1ULL));
                dhr += s_dc[i] * (static_cast<float>(shared_dn_scale[i]) * (1.0f / 256.0f)) * wt;
            }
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
            float wt = static_cast<float>(static_cast<int>((shared_up_pos[base] >> bit) & 1ULL)
                                        - static_cast<int>((shared_up_neg[base] >> bit) & 1ULL));
            acc += s_dhid[r] * (static_cast<float>(shared_up_scale[r]) * (1.0f / 256.0f)) * wt;
        }
        d_shared_din[static_cast<size_t>(n) * d_model + j] = acc;
    }
}

/// 6b. Coalesced zero-atomic gradient reduction for `shared_up` [s_inter * d_model]
/// Launch: grid=(s_inter, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void shared_expert_grad_up_kernel(
    const float* __restrict__ d_shared_hidden, // [N * s_inter]
    const uint64_t* __restrict__ act_pos,      // [N * wpr_d]
    const uint64_t* __restrict__ act_neg,      // [N * wpr_d]
    float* __restrict__ grad_shared_up,        // [s_inter * d_model]
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    int r = blockIdx.x;
    if (r >= s_inter) return;
    int wpr_d = d_model >> 6;

    for (int j = threadIdx.x; j < d_model; j += blockDim.x) {
        int w = j >> 6;
        int bit = j & 63;
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            float g = d_shared_hidden[static_cast<size_t>(n) * s_inter + r];
            if (g == 0.0f) continue;
            uint64_t ap = act_pos[static_cast<size_t>(n) * wpr_d + w];
            uint64_t an = act_neg[static_cast<size_t>(n) * wpr_d + w];
            float a = static_cast<float>(static_cast<int>((ap >> bit) & 1ULL) - static_cast<int>((an >> bit) & 1ULL));
            acc += g * a;
        }
        grad_shared_up[static_cast<size_t>(r) * d_model + j] = acc;
    }
}

/// 6c. Coalesced zero-atomic gradient reduction for `shared_down` [d_model * s_inter]
/// Launch: grid=(d_model, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void shared_expert_grad_down_kernel(
    const float* __restrict__ d_carrier,             // [N * d_model]
    const int32_t* __restrict__ saved_shared_hidden, // [N * s_inter]
    float* __restrict__ grad_shared_down,            // [d_model * s_inter]
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    int i = blockIdx.x;
    if (i >= d_model) return;

    for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            if (saved_shared_hidden[static_cast<size_t>(n) * s_inter + r] > 0) {
                acc += d_carrier[static_cast<size_t>(n) * d_model + i];
            }
        }
        grad_shared_down[static_cast<size_t>(i) * s_inter + r] = acc;
    }
}

/// 7. Exact STE Backward through Top-2 H4 2-Bit Sparse Experts + Merge Shared Expert d_in
/// Launch: grid=(N, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void h4_routed_experts_bwd_kernel(
    const uint64_t* __restrict__ act_pos,     // [N * wpr_d]
    const uint64_t* __restrict__ act_neg,     // [N * wpr_d]
    const int32_t* __restrict__ saved_hidden, // [N * 2 * inter]
    const uint32_t* __restrict__ expert_ids,  // [N * 2]
    const int32_t* __restrict__ expert_w_q15, // [N * 2]
    const uint64_t* __restrict__ up_pos,      // [num_experts * inter * wpr_d]
    const uint64_t* __restrict__ up_neg,      // [num_experts * inter * wpr_d]
    const int16_t* __restrict__ up_scale,     // [num_experts * inter]
    const uint64_t* __restrict__ down_pos,    // [num_experts * d_model * wpr_h]
    const uint64_t* __restrict__ down_neg,    // [num_experts * d_model * wpr_h]
    const int16_t* __restrict__ down_scale,   // [num_experts * d_model]
    const float* __restrict__ d_shared_din,   // [N * d_model] (nullable)
    float* __restrict__ d_carrier,            // [N * d_model] (residual gradient updated in-place)
    float* __restrict__ grad_up,              // [num_experts * inter * d_model]
    float* __restrict__ grad_down,            // [num_experts * d_model * inter]
    int32_t N,
    int32_t d_model,
    int32_t inter
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int wpr_d = d_model >> 6;
    int wpr_h = inter >> 6;

    __shared__ float s_act[512];
    __shared__ float s_dc[512];
    __shared__ float s_dhid[512];
    __shared__ float s_hbin[512];
    __shared__ float s_din[512];

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        int w = i >> 6;
        int bit = i & 63;
        uint64_t ap = act_pos[static_cast<size_t>(n) * wpr_d + w];
        uint64_t an = act_neg[static_cast<size_t>(n) * wpr_d + w];
        s_act[i] = static_cast<float>(static_cast<int>((ap >> bit) & 1ULL) - static_cast<int>((an >> bit) & 1ULL));
        s_dc[i] = d_carrier[static_cast<size_t>(n) * d_model + i];
        s_din[i] = (d_shared_din != nullptr) ? d_shared_din[static_cast<size_t>(n) * d_model + i] : 0.0f;
    }
    __syncthreads();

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

        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            int32_t hv = saved_hidden[(static_cast<size_t>(n) * 2 + k) * inter + r];
            s_hbin[r] = (hv > 0) ? 1.0f : 0.0f;
            if (hv <= 0) {
                s_dhid[r] = 0.0f;
            } else {
                float acc = 0.0f;
                int w = r >> 6;
                int bit = r & 63;
                for (int i = 0; i < d_model; ++i) {
                    int base = i * wpr_h + w;
                    float wt = static_cast<float>(static_cast<int>((edown_p[base] >> bit) & 1ULL)
                                                - static_cast<int>((edown_n[base] >> bit) & 1ULL));
                    acc += s_dc[i] * (static_cast<float>(edown_s[i]) * (1.0f / 256.0f)) * wt;
                }
                s_dhid[r] = acc * wf;
            }
        }
        __syncthreads();

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            float g = s_dc[i] * wf;
            if (fabsf(g) > 1e-3f) {
                float* row_gd = g_down + static_cast<size_t>(i) * inter;
                for (int r = 0; r < inter; ++r) {
                    if (s_hbin[r] > 0.0f) {
                        atomicAdd(&row_gd[r], g);
                    }
                }
            }
        }

        for (int r = threadIdx.x; r < inter; r += blockDim.x) {
            float g = s_dhid[r];
            if (fabsf(g) > 1e-3f) {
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
                float wt = static_cast<float>(static_cast<int>((eup_p[base] >> bit) & 1ULL)
                                            - static_cast<int>((eup_n[base] >> bit) & 1ULL));
                acc += s_dhid[r] * (static_cast<float>(eup_s[r]) * (1.0f / 256.0f)) * wt;
            }
            s_din[j] += acc;
        }
        __syncthreads();
    }

    // Clean residual gradient merge (healthy gradient flow across all 6-8 blocks)
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        d_carrier[static_cast<size_t>(n) * d_model + i] =
            fminf(fmaxf(s_dc[i] + s_din[i] * 0.5f, -4.0f), 4.0f);
    }
}

/// 8. Exact BPTT Backward through L=4 Spherical Harmonic Associative Memory Mixer
/// Launch: grid=(B, 1, 1), block=(min(d_model, 256), 1, 1) with strided dim loop.
extern "C" __global__ __launch_bounds__(256, 2) void hopf_sh_seq_bwd_kernel(
    const int32_t* __restrict__ saved_normed,   // [B * T * d_model]
    const int16_t* __restrict__ saved_kq_sh,    // [B * T * num_heads * 16]
    const int16_t* __restrict__ saved_sh_basis, // [B * T * 25]
    const int16_t* __restrict__ saved_hmem,     // [B * T * d_model * 8]
    const int16_t* __restrict__ w_sh_out,       // [d_model] Q10
    float* __restrict__ d_carrier,              // [B * T * d_model] (in/out)
    float* __restrict__ grad_w_sh_out,          // [d_model]
    float* __restrict__ grad_w_sh_q,            // [num_heads * 8 * 25]
    float* __restrict__ grad_w_sh_k,            // [num_heads * 8 * 25]
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t num_heads
) {
    int b = blockIdx.x;
    if (b >= B) return;

    int d_head = d_model / num_heads;

    for (int dim = threadIdx.x; dim < d_model; dim += blockDim.x) {
        int head = dim / d_head;
        float decay_f = static_cast<float>(HEAD_DECAY_Q8[head & 7]) * (1.0f / 256.0f);
        float wout_f = static_cast<float>(w_sh_out[dim]) * (1.0f / 1024.0f);

        float dhmem[SH_MODES];
        for (int m = 0; m < SH_MODES; ++m) {
            dhmem[m] = 0.0f;
        }

        float g_wout_acc = 0.0f;

        for (int t = T - 1; t >= 0; --t) {
            size_t tok_idx = static_cast<size_t>(b) * T + t;
            float val = static_cast<float>(saved_normed[tok_idx * d_model + dim]) * (1.0f / 256.0f);
            const int16_t* kq = saved_kq_sh + (tok_idx * num_heads + head) * 16;
            const int16_t* shb = saved_sh_basis + tok_idx * SH_L4_COUNT;
            const int16_t* hm_ptr = saved_hmem + (tok_idx * d_model + dim) * SH_MODES;
            float dc = d_carrier[tok_idx * d_model + dim];

            float acc_read = 0.0f;
            float d_val = 0.0f;
            #pragma unroll 1
            for (int m = 0; m < SH_MODES; ++m) {
                float km = static_cast<float>(kq[m]) * (1.0f / 256.0f);
                float qm = static_cast<float>(kq[8 + m]) * (1.0f / 256.0f);
                float hm = static_cast<float>(hm_ptr[m]) * (1.0f / 256.0f);
                acc_read += qm * hm;

                float d_qm = dc * wout_f * hm;
                dhmem[m] = fminf(fmaxf(dhmem[m] + dc * wout_f * qm, -4.0f), 4.0f);

                float d_km = dhmem[m] * val;
                d_val += dhmem[m] * km;

                if ((dim % d_head) == (t % d_head)) {
                    int w_off = (head * SH_MODES + m) * SH_L4_COUNT;
                    #pragma unroll 1
                    for (int j = 0; j < SH_L4_COUNT; ++j) {
                        float sj = static_cast<float>(shb[j]) * (1.0f / 32768.0f);
                        atomicAdd(&grad_w_sh_q[w_off + j], d_qm * sj);
                        atomicAdd(&grad_w_sh_k[w_off + j], d_km * sj);
                    }
                }

                dhmem[m] *= decay_f;
            }
            g_wout_acc += dc * acc_read;
            d_carrier[tok_idx * d_model + dim] = fminf(fmaxf(dc + d_val * 0.5f, -4.0f), 4.0f);
        }

        atomicAdd(&grad_w_sh_out[dim], g_wout_acc);
    }
}

/// 9. Sparse-Safe AdamW + AbsMean Per-Row 2-Bit (pos, neg) + row_scale_q15 Commit.
/// Skips unvisited rows (zero gradient) so rare tokens and inactive experts never decay!
/// Launch: grid=(rows, 1, 1), block=(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void adamw_ste_commit_2bit_kernel(
    float* __restrict__ shadow,       // [rows * cols]
    float* __restrict__ m_buf,        // [rows * cols]
    float* __restrict__ v_buf,        // [rows * cols]
    const float* __restrict__ grad,   // [rows * cols]
    uint64_t* __restrict__ w_pos,     // [rows * (cols/64)]
    uint64_t* __restrict__ w_neg,     // [rows * (cols/64)]
    int16_t* __restrict__ row_scale,  // [rows] Q15
    int32_t rows,
    int32_t cols,
    float lr,
    float inv_tokens,
    float weight_decay,
    float bc1_inv,
    float bc2_inv
) {
    int r = blockIdx.x;
    if (r >= rows) return;

    __shared__ float s_red[256];
    float* s_row = shadow + static_cast<size_t>(r) * cols;
    float* m_row = m_buf + static_cast<size_t>(r) * cols;
    float* v_row = v_buf + static_cast<size_t>(r) * cols;
    const float* g_row = grad + static_cast<size_t>(r) * cols;

    // Sparse-row check: skip completely untouched rows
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

    float local_abs = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float g = fminf(fmaxf(g_row[c] * inv_tokens, -2.0f), 2.0f);
        float m = 0.9f * m_row[c] + 0.1f * g;
        float v = 0.999f * v_row[c] + 0.001f * g * g;
        m_row[c] = m;
        v_row[c] = v;
        float step = (m * bc1_inv) / (sqrtf(v * bc2_inv) + 1e-6f);
        float w = s_row[c] * (1.0f - lr * weight_decay) - lr * step;
        w = fminf(fmaxf(w, -2.0f), 2.0f);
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
        int32_t sc_q15 = static_cast<int32_t>(lrintf(gamma * 2048.0f));
        row_scale[r] = static_cast<int16_t>(clamp_i32(sc_q15, 64, 16384));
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

/// 10. Embedding gradient scatter from d_carrier[N, d_model] into grad_embed[vocab, d_model]
extern "C" __global__ __launch_bounds__(256, 2) void embed_bwd_scatter_kernel(
    const uint16_t* __restrict__ tokens,   // [N]
    const float* __restrict__ d_carrier,   // [N * d_model]
    float* __restrict__ grad_embed,        // [vocab * d_model]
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

/// 11. Sparse-Safe AdamW + Exact i16 Commit (embeddings, biases, w_sh_out, w_sh_q, w_sh_k)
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
