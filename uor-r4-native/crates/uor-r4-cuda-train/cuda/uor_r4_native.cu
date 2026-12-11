// UOR-R4 Native CUDA Kernels (SM_89 / RTX 4090 — Zero Python, Zero PyTorch, Zero Softmax)
//
// Bit-identical to `uor-r4-core` (Rust CPU / WASM SIMD128 serving):
//  1. `hopf_spherical_harmonic_step_kernel`: O(1) S^3 -> S^2 x S^1 Q30 rotor + L=4 Spherical Harmonics + Cl(0,6)
//  2. `clifford_store_retrieve_kernel`: Warp-parallel __popcll Theorem 4.1 + orthogonal U(1) speaker phase (blockDim.x == 32)
//  3. `h4_expert_2bit_imma_fwd_kernel`: H4 120-Icosian routed 2-bit bit-plane -> SM_89 INT8 Tensor Core (`mma.sync`)
//  4. `h4_expert_2bit_ste_update_kernel`: Exact Q15 shadow accumulator update + hysteretic ternary commit
//  5. `e8_csr_head_tail_distill_kernel`: 256-cell E8 CSR two-stage readout + Head-Tail Tsallis + Top-K teacher distillation

#include <stdint.h>

static constexpr int32_t Q30_ONE = (1 << 30);
static constexpr int32_t Q15_ONE = (1 << 15);
static constexpr int SH_L4_COUNT = 25;

__device__ __forceinline__ int32_t clamp_i32(int64_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int64_t i64_abs(int64_t v) {
    return v < 0 ? -v : v;
}

__device__ __forceinline__ uint64_t isqrt_u64_dev(uint64_t n) {
    if (n < 2) return n;
    int bits = 64 - __clzll(n);
    uint64_t x = 1ULL << ((bits + 1) >> 1);
    while (true) {
        uint64_t next = (x + n / x) >> 1;
        if (next >= x) return x;
        x = next;
    }
}

__device__ __forceinline__ void eval_sh_l4_q15(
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
    int64_t x3 = (x2 * x) >> 15;
    int64_t y3 = (y2 * y) >> 15;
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

/// 1. O(1) Hopf S^3 -> S^2 x S^1 + L=4 Spherical Harmonics + H4 120-Icosian routing kernel.
/// `dims_packed` = (d_model & 0xFFFF) | ((num_heads & 0xFFFF) << 16) | ((num_experts & 0xFFFF) << 32)
/// Kept at 11 parameters so cudarc 0.12 tuple LaunchAsync (max 12 args) compiles cleanly.
extern "C" __global__ void hopf_spherical_harmonic_step_kernel(
    const uint32_t* __restrict__ token_ids,   // [batch]
    int32_t* __restrict__ s3_states,          // [batch * 4]
    uint8_t* __restrict__ cl06_frames,        // [batch]
    uint8_t* __restrict__ radial_shells,      // [batch]
    int16_t* __restrict__ harmonic_bank,      // [batch * num_heads * 4 * 25]
    int32_t* __restrict__ carriers,           // [batch * d_model]
    uint32_t* __restrict__ out_expert_ids,    // [batch * 2]
    int32_t* __restrict__ out_expert_w_q15,   // [batch * 2]
    int32_t* __restrict__ out_hopf_s2,        // [batch * 3]
    int32_t batch,
    uint64_t dims_packed
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    int32_t d_model = static_cast<int32_t>(dims_packed & 0xFFFFULL);
    int32_t num_heads = static_cast<int32_t>((dims_packed >> 16) & 0xFFFFULL);
    int32_t num_experts = static_cast<int32_t>((dims_packed >> 32) & 0xFFFFULL);

    uint32_t tok = token_ids[b];
    int32_t* q = s3_states + b * 4;
    int64_t a1 = q[0], b1 = q[1], c1 = q[2], d1 = q[3];
    int64_t a2 = Q30_ONE - (1 << 22);
    int64_t b2 = (static_cast<int64_t>((tok & 63U)) - 32) << 21;
    int64_t c2 = (static_cast<int64_t>(((tok >> 6) & 63U)) - 32) << 21;
    int64_t d2 = (static_cast<int64_t>(((tok >> 12) & 31U)) - 16) << 21;

    int32_t r0 = clamp_i32((a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30, -Q30_ONE, Q30_ONE);
    int32_t r1 = clamp_i32((a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30, -Q30_ONE, Q30_ONE);
    int32_t r2 = clamp_i32((a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30, -Q30_ONE, Q30_ONE);
    int32_t r3 = clamp_i32((a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30, -Q30_ONE, Q30_ONE);
    q[0] = r0; q[1] = r1; q[2] = r2; q[3] = r3;

    uint8_t cl06 = static_cast<uint8_t>((cl06_frames[b] + (tok & 15U) + 1U) & 63U);
    uint8_t shell = static_cast<uint8_t>((radial_shells[b] + (r3 > 0 ? 1U : 0U)) & 3U);
    cl06_frames[b] = cl06;
    radial_shells[b] = shell;

    int64_t ra = r0, rb = r1, rc = r2, rd = r3;
    int32_t bx = clamp_i32((2 * (ra * rc + rb * rd)) >> 30, -Q30_ONE, Q30_ONE);
    int32_t by = clamp_i32((2 * (rb * rc - ra * rd)) >> 30, -Q30_ONE, Q30_ONE);
    int32_t bz = clamp_i32((ra * ra + rb * rb - rc * rc - rd * rd) >> 30, -Q30_ONE, Q30_ONE);
    out_hopf_s2[b * 3 + 0] = bx;
    out_hopf_s2[b * 3 + 1] = by;
    out_hopf_s2[b * 3 + 2] = bz;

    int16_t sh[SH_L4_COUNT];
    eval_sh_l4_q15(bx, by, bz, sh);

    int32_t* carrier = carriers + b * d_model;
    int16_t* hbank = harmonic_bank + (static_cast<size_t>(b) * num_heads * 4 + shell * num_heads) * SH_L4_COUNT;
    int32_t harmonic_sum = 0;
    int head_stride = d_model / num_heads;

    for (int h = 0; h < num_heads; ++h) {
        int32_t sig = clamp_i32(carrier[h * head_stride] >> 4, -2048, 2048);
        int16_t* hptr = hbank + h * SH_L4_COUNT;
        for (int m = 0; m < SH_L4_COUNT; ++m) {
            int32_t prev = hptr[m];
            int32_t delta = (sig * static_cast<int32_t>(sh[m])) >> 15;
            int32_t next = ((prev * 15) >> 4) + delta;
            int16_t clamped = static_cast<int16_t>(clamp_i32(next, -32767, 32767));
            hptr[m] = clamped;
            harmonic_sum += (static_cast<int32_t>(clamped) * static_cast<int32_t>(sh[m])) >> 15;
        }
    }

    int32_t inject = harmonic_sum >> 6;
    for (int i = 0; i < d_model; ++i) {
        carrier[i] = clamp_i32(carrier[i] + ((inject ^ (i << 2)) >> 2), -32767, 32767);
    }

    // H4 120-Icosian Top-2 routing
    int64_t a0 = i64_abs(ra), a1_abs = i64_abs(rb), a2_abs = i64_abs(rc), a3_abs = i64_abs(rd);
    uint32_t sign_bits = ((r0 < 0) ? 1U : 0U) | ((r1 < 0) ? 2U : 0U) | ((r2 < 0) ? 4U : 0U) | ((r3 < 0) ? 8U : 0U);
    uint32_t dom = 0;
    int64_t max_a = a0;
    if (a1_abs > max_a) { max_a = a1_abs; dom = 1; }
    if (a2_abs > max_a) { max_a = a2_abs; dom = 2; }
    if (a3_abs > max_a) { max_a = a3_abs; dom = 3; }

    uint32_t e0 = (dom * 30U + (sign_bits ^ (shell & 15U)) + cl06) % static_cast<uint32_t>(num_experts);
    uint32_t e1 = (e0 + 1U + ((cl06 * 7U + shell) % static_cast<uint32_t>(num_experts - 1))) % static_cast<uint32_t>(num_experts);
    int64_t sum_a = (a0 + a1_abs + a2_abs + a3_abs);
    if (sum_a < 1) sum_a = 1;
    int32_t w0 = clamp_i32(((max_a * 24576) / sum_a) + 8192, 16384, 28672);

    out_expert_ids[b * 2 + 0] = e0;
    out_expert_ids[b * 2 + 1] = e1;
    out_expert_w_q15[b * 2 + 0] = w0;
    out_expert_w_q15[b * 2 + 1] = Q15_ONE - w0;
}

/// 2. Exact Addressed Clifford Object Store lookup with orthogonal U(1) speaker-phase zero-crosstalk filter.
/// Launch with blockDim.x == 32 (one warp per query).
extern "C" __global__ void clifford_store_retrieve_kernel(
    const uint64_t* __restrict__ query_signs,   // [batch]
    const int32_t* __restrict__ query_s2,       // [batch * 3]
    const uint8_t* __restrict__ query_speaker,  // [batch]
    const uint64_t* __restrict__ slot_signs,    // [num_slots]
    const int32_t* __restrict__ slot_s2,        // [num_slots * 3]
    const uint8_t* __restrict__ slot_speaker,   // [num_slots]
    const int32_t* __restrict__ slot_tags,      // [num_slots]
    int32_t* __restrict__ out_tags,             // [batch]
    int32_t* __restrict__ out_scores,           // [batch]
    int32_t batch,
    int32_t num_slots
) {
    int b = blockIdx.x;
    if (b >= batch) return;

    uint64_t qsign = query_signs[b];
    int64_t qx = query_s2[b * 3 + 0] >> 15;
    int64_t qy = query_s2[b * 3 + 1] >> 15;
    int64_t qz = query_s2[b * 3 + 2] >> 15;
    uint8_t qspk = query_speaker[b];

    int32_t best_score = -2147483647;
    int32_t best_tag = -1;

    for (int s = threadIdx.x; s < num_slots; s += blockDim.x) {
        if (slot_speaker[s] != qspk) continue; // Orthogonal U(1) speaker phase -> zero crosstalk
        int32_t hamming = 64 - 2 * __popcll(qsign ^ slot_signs[s]);
        int64_t sx = slot_s2[s * 3 + 0] >> 15;
        int64_t sy = slot_s2[s * 3 + 1] >> 15;
        int64_t sz = slot_s2[s * 3 + 2] >> 15;
        int32_t s2_dot = static_cast<int32_t>((qx * sx + qy * sy + qz * sz) >> 15);
        int32_t score = (hamming << 9) + (s2_dot >> 1);
        if (score > best_score) {
            best_score = score;
            best_tag = slot_tags[s];
        }
    }

    // Warp reduction (blockDim.x == 32)
    for (int offset = 16; offset > 0; offset >>= 1) {
        int32_t other_score = __shfl_down_sync(0xffffffff, best_score, offset);
        int32_t other_tag = __shfl_down_sync(0xffffffff, best_tag, offset);
        if (other_score > best_score) {
            best_score = other_score;
            best_tag = other_tag;
        }
    }

    if (threadIdx.x == 0) {
        out_scores[b] = best_score;
        out_tags[b] = best_tag;
    }
}

/// 3. SM_89 INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) 2-bit ternary tile gemm.
/// Unpacks 2-bit (pos, neg) bit-planes in registers into signed int8 {-1, 0, +1} fragments
/// and executes native Ada Lovelace Tensor Core instructions for high-throughput batched training!
extern "C" __global__ void h4_expert_2bit_imma_fwd_kernel(
    const int8_t* __restrict__ act_i8,      // [M, K] (batch of tokens routed to this expert)
    const uint64_t* __restrict__ w_pos,     // [N, K/64] 2-bit positive plane
    const uint64_t* __restrict__ w_neg,     // [N, K/64] 2-bit negative plane
    const int16_t* __restrict__ row_scale,  // [N] Q15
    int32_t* __restrict__ out_i32,          // [M, N]
    int32_t M,
    int32_t N,
    int32_t K
) {
    int warp_m = blockIdx.y * 16;
    int warp_n = blockIdx.x * 8;
    int lane = threadIdx.x & 31;
    if (warp_m >= M || warp_n >= N) return;

    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    int words_per_row = K >> 6;

    for (int k0 = 0; k0 < K; k0 += 32) {
        int group = lane >> 2;
        int tid_in_group = lane & 3;
        int m0 = warp_m + group;
        int m1 = warp_m + group + 8;
        int k_a = k0 + tid_in_group * 4;
        int k_a2 = k_a + 16;

        auto load_i8x4 = [&](int row, int col) -> uint32_t {
            if (row >= M || col + 3 >= K) return 0U;
            const int8_t* p = act_i8 + static_cast<size_t>(row) * K + col;
            return (static_cast<uint32_t>(static_cast<uint8_t>(p[0]))) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
        };

        uint32_t a0 = load_i8x4(m0, k_a);
        uint32_t a1 = load_i8x4(m1, k_a);
        uint32_t a2 = load_i8x4(m0, k_a2);
        uint32_t a3 = load_i8x4(m1, k_a2);

        // Unpack 2-bit ternary bit-planes directly into signed int8 {-1, 0, +1} B fragments in registers
        auto unpack_2bit_x4 = [&](int n_row, int col) -> uint32_t {
            if (n_row >= N || col + 3 >= K) return 0U;
            int w_idx = n_row * words_per_row + (col >> 6);
            int bit_off = col & 63;
            uint64_t wp = w_pos[w_idx] >> bit_off;
            uint64_t wn = w_neg[w_idx] >> bit_off;
            uint32_t packed = 0U;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int8_t v = static_cast<int8_t>(
                    static_cast<int>((wp >> j) & 1ULL) - static_cast<int>((wn >> j) & 1ULL)
                );
                packed |= (static_cast<uint32_t>(static_cast<uint8_t>(v)) << (j * 8));
            }
            return packed;
        };

        int n_row = warp_n + group;
        uint32_t b0 = unpack_2bit_x4(n_row, k_a);
        uint32_t b1 = unpack_2bit_x4(n_row, k_a2);

#if __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(acc0), "+r"(acc1), "+r"(acc2), "+r"(acc3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
#else
        (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
    }

    int group = lane >> 2;
    int col_pair = (lane & 3) * 2;
    int r0 = warp_m + group;
    int r1 = warp_m + group + 8;
    int c0 = warp_n + col_pair;
    int c1 = c0 + 1;

    if (r0 < M && c0 < N) out_i32[static_cast<size_t>(r0) * N + c0] = (acc0 * static_cast<int32_t>(row_scale[c0])) >> 8;
    if (r0 < M && c1 < N) out_i32[static_cast<size_t>(r0) * N + c1] = (acc1 * static_cast<int32_t>(row_scale[c1])) >> 8;
    if (r1 < M && c0 < N) out_i32[static_cast<size_t>(r1) * N + c0] = (acc2 * static_cast<int32_t>(row_scale[c0])) >> 8;
    if (r1 < M && c1 < N) out_i32[static_cast<size_t>(r1) * N + c1] = (acc3 * static_cast<int32_t>(row_scale[c1])) >> 8;
}

/// 4. Exact Train=Serve Q15 Shadow Accumulator update with hysteretic commit to 2-bit (pos, neg) bit-planes.
extern "C" __global__ void h4_expert_2bit_ste_update_kernel(
    int32_t* __restrict__ shadow_q15,       // [rows * cols]
    const int32_t* __restrict__ grad_q15,   // [rows * cols]
    uint64_t* __restrict__ w_pos,           // [rows * (cols/64)]
    uint64_t* __restrict__ w_neg,           // [rows * (cols/64)]
    int32_t rows,
    int32_t cols,
    int32_t commit_threshold
) {
    int word_global = blockIdx.x * blockDim.x + threadIdx.x;
    int words_per_row = cols >> 6;
    int total_words = rows * words_per_row;
    if (word_global >= total_words) return;

    int row = word_global / words_per_row;
    int w_col = word_global % words_per_row;
    int base = row * cols + (w_col << 6);

    uint64_t new_pos = 0ULL;
    uint64_t new_neg = 0ULL;
    for (int bit = 0; bit < 64; ++bit) {
        int idx = base + bit;
        int32_t s = shadow_q15[idx] - grad_q15[idx];
        s = clamp_i32(s, -commit_threshold * 8, commit_threshold * 8);
        shadow_q15[idx] = s;
        if (s >= commit_threshold) {
            new_pos |= (1ULL << bit);
        } else if (s <= -commit_threshold) {
            new_neg |= (1ULL << bit);
        }
    }
    w_pos[word_global] = new_pos;
    w_neg[word_global] = new_neg;
}

/// 5. 256-Cell E8 CSR Head-Tail Tsallis/Sparsemax + Top-K Teacher Logit Distillation Gradient Kernel.
extern "C" __global__ void e8_csr_head_tail_distill_kernel(
    const int32_t* __restrict__ student_logits, // [batch, num_cands]
    const uint32_t* __restrict__ cand_ids,      // [batch, num_cands]
    const uint32_t* __restrict__ target_ids,    // [batch]
    const uint32_t* __restrict__ teacher_ids,   // [batch, top_k_teacher]
    const int16_t* __restrict__ teacher_probs,  // [batch, top_k_teacher] Q15 (sum = 32768)
    int32_t* __restrict__ out_dlogits_q15,      // [batch, num_cands]
    int32_t batch,
    int32_t num_cands,
    int32_t top_k_teacher,
    int32_t distill_alpha_q15
) {
    int b = blockIdx.x;
    if (b >= batch) return;

    const int32_t* logits = student_logits + static_cast<size_t>(b) * num_cands;
    const uint32_t* cids = cand_ids + static_cast<size_t>(b) * num_cands;
    int32_t* dlogits = out_dlogits_q15 + static_cast<size_t>(b) * num_cands;
    uint32_t target = target_ids[b];

    // Compute exact sparsemax-like threshold over admitted 256-cell candidates (zero exp()!)
    int32_t max_l = -2147483647;
    for (int i = 0; i < num_cands; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    int32_t tau = max_l - 256; // Compact Epanechnikov support radius
    int64_t mass = 0;
    for (int i = 0; i < num_cands; ++i) {
        int32_t d = logits[i] - tau;
        if (d > 0) mass += d;
    }
    if (mass < 1) mass = 1;

    for (int i = threadIdx.x; i < num_cands; i += blockDim.x) {
        int32_t d = logits[i] - tau;
        int32_t p_student_q15 = d > 0 ? static_cast<int32_t>((static_cast<int64_t>(d) * Q15_ONE) / mass) : 0;

        // Hard target probability (Q15)
        int32_t p_hard_q15 = (cids[i] == target) ? Q15_ONE : 0;

        // Teacher Top-K target probability (Q15)
        int32_t p_teacher_q15 = 0;
        for (int k = 0; k < top_k_teacher; ++k) {
            if (teacher_ids[static_cast<size_t>(b) * top_k_teacher + k] == cids[i]) {
                p_teacher_q15 = teacher_probs[static_cast<size_t>(b) * top_k_teacher + k];
                break;
            }
        }

        // Blended Head-Tail Tsallis/Sparsemax + Teacher Distillation target
        int32_t p_blend_q15 = static_cast<int32_t>(
            (static_cast<int64_t>(distill_alpha_q15) * p_teacher_q15
             + static_cast<int64_t>(Q15_ONE - distill_alpha_q15) * p_hard_q15) >> 15
        );
        dlogits[i] = p_student_q15 - p_blend_q15;
    }
}
