// UOR-R4 Pillars 1 & 3 Native SM 8.9 (RTX 4090) CUDA Kernels
//
// Zero edits to legacy kernels. Zero register spills / zero stack bytes.
//
// Group 1 (Pillar 1):
//   - z256_bmma_ternary_and_fwd_kernel: mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc
//   - z256_bmma_ternary_xor_fwd_kernel: mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc
//   - z256_scalar_popcnt_fwd_kernel: scalar __popcll baseline for microbench comparison
//   - z256_int8_bwd_kernel: block-scaled (G=64) 2-plane INT8 Tensor Core m16n8k32 for W^T@dy & dy^T@X
//   - --tc-trunk Tensor Core backward accelerators:
//     tc_seqred_proj_grad_i8_kernel, tc_seqred_shared_down_grad_i8_kernel,
//     tc_shared_bwd_dhid_i8_kernel, tc_shared_bwd_din_i8_kernel,
//     tc_v_bwd_add_dcarrier_i8_kernel, tc_qk_bwd_add_dcarrier_i8_kernel
//
// Group 2 (Pillar 3 S^3 ~= SU(2) 2I 9-Class Spherical Harmonics):
//   - s3_harmonic_9class_fwd_kernel: 14.4 KB SMEM 120x120 rel_class_lut, exact int64 scorer
//   - s3_harmonic_9class_bwd_kernel: analytical grad_q, grad_k, grad_r_q, grad_r_k, grad_c, grad_g
//   - s3_native_attn_fwd_kernel & s3_native_attn_bwd_kernel: causal S^3 harmonic window mixer
//
// Group 3 (Pillar 3 Trainable isqrt-Renormalized SU(2) Lie Rotor + S^1 Kuramoto Clock):
//   - s3_lie_rotor_kuramoto_fwd_kernel: pure-integer Q30 Cayley + isqrt_norm + 2-bit quadrant + coupling
//   - s3_lie_rotor_kuramoto_diff_fwd_kernel & s3_lie_rotor_kuramoto_bwd_kernel: tangent-projected BPTT
//   - s3_rotor_omega_proj_fwd_kernel & s3_rotor_omega_proj_bwd_kernel: carrier -> rotor omega projection

#include <stdint.h>
#include <math.h>

static constexpr int32_t P13_Q30_ONE = (1 << 30);
static constexpr int32_t P13_Q15_ONE = (1 << 15);

// ============================================================================
// DEVICE HELPERS
// ============================================================================

__device__ __forceinline__ int32_t p13_clamp_i32(int64_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ uint64_t p13_isqrt_u64(uint64_t n) {
    if (n < 2ULL) return n;
    const int bits = 64 - __clzll(n);
    uint64_t x = 1ULL << ((bits + 1) >> 1);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const uint64_t y = (x + n / x) >> 1;
        if (y >= x) break;
        x = y;
    }
    while (x < 0xFFFFFFFFULL && (x + 1ULL) * (x + 1ULL) <= n) ++x;
    while (x * x > n) --x;
    return x;
}

__device__ __forceinline__ void p13_mma_m8n8k128_and(int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0)
    );
#else
    (void)d0; (void)d1; (void)a0; (void)b0;
#endif
}

__device__ __forceinline__ void p13_mma_m8n8k128_xor(int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0) {
#if __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0)
    );
#else
    (void)d0; (void)d1; (void)a0; (void)b0;
#endif
}

__device__ __forceinline__ void p13_mma_m16n8k32_s8(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t p13_load_u32_from_bitplane(
    const uint64_t* __restrict__ ptr,
    int32_t row,
    int32_t max_rows,
    int32_t k_bit,
    int32_t K,
    int32_t wpr
) {
    if (row >= max_rows || k_bit >= K) return 0U;
    uint64_t w64 = ptr[static_cast<size_t>(row) * wpr + (k_bit >> 6)];
    uint32_t w32 = (k_bit & 32) ? static_cast<uint32_t>(w64 >> 32) : static_cast<uint32_t>(w64 & 0xFFFFFFFFULL);
    int32_t rem = K - k_bit;
    if (rem < 32) {
        uint32_t mask = (rem <= 0) ? 0U : ((1U << rem) - 1U);
        w32 &= mask;
    }
    return w32;
}

__device__ __forceinline__ uint32_t p13_pack_s8x4(const int8_t* p) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(p[0]))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
}

// ============================================================================
// GROUP 1: PILLAR 1 Z/256Z BIT-PLANE SM 8.9 BMMA + BLOCK-SCALED INT8 BWD
// ============================================================================

template <bool USE_XOR>
__device__ __forceinline__ void z256_bmma_ternary_fwd_body(
    const uint64_t* __restrict__ act_planes, // [8, M, wpr]
    const uint64_t* __restrict__ w_a,        // pos_bits or bipolar_ge0 [N, wpr]
    const uint64_t* __restrict__ w_b,        // neg_bits or bipolar_gt0 [N, wpr]
    const int64_t* __restrict__ row_sum_w,   // nullptr for AND, [N] for XOR
    int64_t* __restrict__ out,               // [M, N]
    int32_t M,
    int32_t N,
    int32_t K
) {
    // 32x32 output tile, 4 warps (2x2 warps of 16x16), 2x2 m8n8k128 per warp.
    __shared__ uint32_t s_Wa[32][4];
    __shared__ uint32_t s_Wb[32][4];
    __shared__ uint32_t s_X[8][32][4];

    const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 32;
    const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 32;
    if (m0 >= M || n0 >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 16;
    const int32_t wpr = (K + 63) >> 6;
    const size_t plane_stride = static_cast<size_t>(M) * wpr;

    int64_t acc[2][2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int jn = 0; jn < 2; ++jn)
            #pragma unroll
            for (int cp = 0; cp < 2; ++cp)
                acc[im][jn][cp] = 0;

    const int load_row = threadIdx.x >> 2; // 0..31
    const int load_k32 = threadIdx.x & 3;  // 0..3

    const int lane_grp = lane >> 2; // 0..7
    const int lane_k32 = lane & 3;  // 0..3

    for (int32_t k0 = 0; k0 < K; k0 += 128) {
        const int32_t k_bit = k0 + load_k32 * 32;
        s_Wa[load_row][load_k32] = p13_load_u32_from_bitplane(w_a, n0 + load_row, N, k_bit, K, wpr);
        s_Wb[load_row][load_k32] = p13_load_u32_from_bitplane(w_b, n0 + load_row, N, k_bit, K, wpr);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            s_X[p][load_row][load_k32] = p13_load_u32_from_bitplane(
                act_planes + static_cast<size_t>(p) * plane_stride,
                m0 + load_row, M, k_bit, K, wpr
            );
        }
        __syncthreads();

        const uint32_t ba0 = s_Wa[wn + lane_grp][lane_k32];
        const uint32_t ba1 = s_Wa[wn + 8 + lane_grp][lane_k32];
        const uint32_t bb0 = s_Wb[wn + lane_grp][lane_k32];
        const uint32_t bb1 = s_Wb[wn + 8 + lane_grp][lane_k32];

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t a0 = s_X[p][wm + lane_grp][lane_k32];
            const uint32_t a1 = s_X[p][wm + 8 + lane_grp][lane_k32];
            const uint32_t a_arr[2] = {a0, a1};
            const uint32_t ba_arr[2] = {ba0, ba1};
            const uint32_t bb_arr[2] = {bb0, bb1};

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int jn = 0; jn < 2; ++jn) {
                    int32_t da0 = 0, da1 = 0;
                    int32_t db0 = 0, db1 = 0;
                    if (USE_XOR) {
                        p13_mma_m8n8k128_xor(da0, da1, a_arr[im], ba_arr[jn]);
                        p13_mma_m8n8k128_xor(db0, db1, a_arr[im], bb_arr[jn]);
                        const int64_t x0 = static_cast<int64_t>(da0) + static_cast<int64_t>(db0);
                        const int64_t x1 = static_cast<int64_t>(da1) + static_cast<int64_t>(db1);
                        if (p < 7) {
                            acc[im][jn][0] -= (x0 << p);
                            acc[im][jn][1] -= (x1 << p);
                        } else {
                            acc[im][jn][0] += (x0 << 7);
                            acc[im][jn][1] += (x1 << 7);
                        }
                    } else {
                        p13_mma_m8n8k128_and(da0, da1, a_arr[im], ba_arr[jn]);
                        p13_mma_m8n8k128_and(db0, db1, a_arr[im], bb_arr[jn]);
                        const int64_t d0 = static_cast<int64_t>(da0) - static_cast<int64_t>(db0);
                        const int64_t d1 = static_cast<int64_t>(da1) - static_cast<int64_t>(db1);
                        if (p < 7) {
                            acc[im][jn][0] += (d0 << p);
                            acc[im][jn][1] += (d1 << p);
                        } else {
                            acc[im][jn][0] -= (d0 << 7);
                            acc[im][jn][1] -= (d1 << 7);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int32_t r = m0 + wm + im * 8 + lane_grp;
        if (r >= M) continue;
        #pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int32_t c_base = n0 + wn + jn * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
                const int32_t c = c_base + cp;
                if (c < N) {
                    int64_t val = acc[im][jn][cp];
                    if (USE_XOR) {
                        val = (-row_sum_w[c] - static_cast<int64_t>(K) + val) >> 1;
                    }
                    out[static_cast<size_t>(r) * N + c] = val;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void z256_bmma_ternary_and_fwd_kernel(
    const uint64_t* __restrict__ act_planes,
    const uint64_t* __restrict__ pos_bits,
    const uint64_t* __restrict__ neg_bits,
    int64_t* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K
) {
    z256_bmma_ternary_fwd_body<false>(act_planes, pos_bits, neg_bits, nullptr, out, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void z256_bmma_ternary_xor_fwd_kernel(
    const uint64_t* __restrict__ act_planes,
    const uint64_t* __restrict__ bipolar_ge0,
    const uint64_t* __restrict__ bipolar_gt0,
    const int64_t* __restrict__ row_sum_w,
    int64_t* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K
) {
    z256_bmma_ternary_fwd_body<true>(act_planes, bipolar_ge0, bipolar_gt0, row_sum_w, out, M, N, K);
}

/// Scalar __popcll baseline for SM 8.9 microbenchmark comparison (ms & TOPS).
extern "C" __global__ __launch_bounds__(256, 4) void z256_scalar_popcnt_fwd_kernel(
    const uint64_t* __restrict__ act_planes,
    const uint64_t* __restrict__ pos_bits,
    const uint64_t* __restrict__ neg_bits,
    int64_t* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t total = M * N;
    if (idx >= total) return;
    const int32_t r = idx / N;
    const int32_t c = idx - r * N;
    const int32_t wpr = (K + 63) >> 6;
    const size_t plane_stride = static_cast<size_t>(M) * wpr;
    const uint64_t* wp = pos_bits + static_cast<size_t>(c) * wpr;
    const uint64_t* wn = neg_bits + static_cast<size_t>(c) * wpr;

    int64_t acc = 0;
    for (int p = 0; p < 8; ++p) {
        const uint64_t* xp = act_planes + static_cast<size_t>(p) * plane_stride + static_cast<size_t>(r) * wpr;
        int64_t p_acc = 0;
        for (int w = 0; w < wpr; ++w) {
            const uint64_t xw = xp[w];
            p_acc += static_cast<int64_t>(__popcll(wp[w] & xw)) - static_cast<int64_t>(__popcll(wn[w] & xw));
        }
        acc += (p < 7) ? (p_acc << p) : -(p_acc << 7);
    }
    out[idx] = acc;
}

/// Group-64 block-scaled 2-plane INT8 Tensor Core GEMM (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32).
///   mode == 0 (W^T @ dy): out[M, N] = A[M, K] @ B[K, N]
///   mode == 1 (dy^T @ X): out[M, N] = A^T[M, K] @ B[K, N]  (A is [K, M], B is [K, N])
/// Achieves rel_l2 < 1e-4, cos > 0.9999 via 14-bit 2-plane residual INT8 (q_hi + q_lo/128) on INT8 Tensor Cores.
extern "C" __global__ __launch_bounds__(128, 3) void z256_int8_bwd_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t mode
) {
    // 32x64 output tile, 4 warps (2x2 warps: warp m in {0,16}, warp n in {0,32}; each warp 1x4 m16n8k32).
    __shared__ __align__(16) float s_stage[32][65];
    __shared__ __align__(16) int8_t s_A_hi[32][64];
    __shared__ __align__(16) int8_t s_A_lo[32][64];
    __shared__ __align__(16) int8_t s_B_hi[64][64];
    __shared__ __align__(16) int8_t s_B_lo[64][64];
    __shared__ float s_scale_a[32];
    __shared__ float s_scale_b[64];

    const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 32;
    const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 64;
    if (m0 >= M || n0 >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 32;

    float out_f[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            out_f[j][r] = 0.0f;

    const int q_row = threadIdx.x >> 2;  // 0..31
    const int q_seg = threadIdx.x & 3;   // 0..3 (16 elements per thread)

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        // 1. Load A [32_m, 64_k] into s_stage[m][k] and quantize to A_hi, A_lo
        for (int idx = threadIdx.x; idx < 32 * 64; idx += 128) {
            const int mr = idx >> 6;
            const int kk = idx & 63;
            const int32_t gm = m0 + mr;
            const int32_t gk = k0 + kk;
            float val = 0.0f;
            if (gm < M && gk < K) {
                val = (mode == 0) ? A[static_cast<size_t>(gm) * K + gk]
                                  : A[static_cast<size_t>(gk) * M + gm];
            }
            s_stage[mr][kk] = val;
        }
        __syncthreads();

        {
            float amax = 0.0f;
            const int base_k = q_seg * 16;
            #pragma unroll
            for (int t = 0; t < 16; ++t) amax = fmaxf(amax, fabsf(s_stage[q_row][base_k + t]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
            const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (q_seg == 0) s_scale_a[q_row] = scale;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const float v = s_stage[q_row][base_k + t];
                const float qh = fminf(fmaxf(rintf(v * inv_s), -127.0f), 127.0f);
                const float ql = fminf(fmaxf(rintf((v - qh * scale) * inv_s * 128.0f), -127.0f), 127.0f);
                s_A_hi[q_row][base_k + t] = static_cast<int8_t>(qh);
                s_A_lo[q_row][base_k + t] = static_cast<int8_t>(ql);
            }
        }
        __syncthreads();

        // 2. Load & quantize B [64_n, 64_k] in two 32-row halves using s_stage
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int n_off = half * 32;
            for (int idx = threadIdx.x; idx < 32 * 64; idx += 128) {
                const int nr = idx >> 6;
                const int kk = idx & 63;
                const int32_t gn = n0 + n_off + nr;
                const int32_t gk = k0 + kk;
                float val = 0.0f;
                if (gn < N && gk < K) {
                    val = B[static_cast<size_t>(gk) * N + gn];
                }
                s_stage[nr][kk] = val;
            }
            __syncthreads();

            float amax = 0.0f;
            const int base_k = q_seg * 16;
            #pragma unroll
            for (int t = 0; t < 16; ++t) amax = fmaxf(amax, fabsf(s_stage[q_row][base_k + t]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
            const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (q_seg == 0) s_scale_b[n_off + q_row] = scale;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const float v = s_stage[q_row][base_k + t];
                const float qh = fminf(fmaxf(rintf(v * inv_s), -127.0f), 127.0f);
                const float ql = fminf(fmaxf(rintf((v - qh * scale) * inv_s * 128.0f), -127.0f), 127.0f);
                s_B_hi[n_off + q_row][base_k + t] = static_cast<int8_t>(qh);
                s_B_lo[n_off + q_row][base_k + t] = static_cast<int8_t>(ql);
            }
            __syncthreads();
        }

        // 3. Execute m16n8k32 INT8 Tensor Cores (k=0..32 and k=32..64)
        const int grp = lane >> 2;
        const int tid = lane & 3;
        const int k_a0 = tid * 4;
        const int k_a1 = k_a0 + 16;

        int32_t acc_hh[4][4];
        int32_t acc_hl_lh[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_hh[j][r] = 0;
                acc_hl_lh[j][r] = 0;
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            const uint32_t ah0 = p13_pack_s8x4(&s_A_hi[wm + grp][ks + k_a0]);
            const uint32_t ah1 = p13_pack_s8x4(&s_A_hi[wm + grp + 8][ks + k_a0]);
            const uint32_t ah2 = p13_pack_s8x4(&s_A_hi[wm + grp][ks + k_a1]);
            const uint32_t ah3 = p13_pack_s8x4(&s_A_hi[wm + grp + 8][ks + k_a1]);

            const uint32_t al0 = p13_pack_s8x4(&s_A_lo[wm + grp][ks + k_a0]);
            const uint32_t al1 = p13_pack_s8x4(&s_A_lo[wm + grp + 8][ks + k_a0]);
            const uint32_t al2 = p13_pack_s8x4(&s_A_lo[wm + grp][ks + k_a1]);
            const uint32_t al3 = p13_pack_s8x4(&s_A_lo[wm + grp + 8][ks + k_a1]);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nb = wn + j * 8 + grp;
                const uint32_t bh0 = p13_pack_s8x4(&s_B_hi[nb][ks + k_a0]);
                const uint32_t bh1 = p13_pack_s8x4(&s_B_hi[nb][ks + k_a1]);
                const uint32_t bl0 = p13_pack_s8x4(&s_B_lo[nb][ks + k_a0]);
                const uint32_t bl1 = p13_pack_s8x4(&s_B_lo[nb][ks + k_a1]);

                p13_mma_m16n8k32_s8(acc_hh[j][0], acc_hh[j][1], acc_hh[j][2], acc_hh[j][3],
                                    ah0, ah1, ah2, ah3, bh0, bh1);
                p13_mma_m16n8k32_s8(acc_hl_lh[j][0], acc_hl_lh[j][1], acc_hl_lh[j][2], acc_hl_lh[j][3],
                                    ah0, ah1, ah2, ah3, bl0, bl1);
                p13_mma_m16n8k32_s8(acc_hl_lh[j][0], acc_hl_lh[j][1], acc_hl_lh[j][2], acc_hl_lh[j][3],
                                    al0, al1, al2, al3, bh0, bh1);
            }
        }

        const float sa0 = s_scale_a[wm + grp];
        const float sa1 = s_scale_a[wm + grp + 8];
        const int c_col0 = wn + tid * 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sb0 = s_scale_b[c_col0 + j * 8];
            const float sb1 = s_scale_b[c_col0 + j * 8 + 1];
            out_f[j][0] += (sa0 * sb0) * (static_cast<float>(acc_hh[j][0]) + static_cast<float>(acc_hl_lh[j][0]) * (1.0f / 128.0f));
            out_f[j][1] += (sa0 * sb1) * (static_cast<float>(acc_hh[j][1]) + static_cast<float>(acc_hl_lh[j][1]) * (1.0f / 128.0f));
            out_f[j][2] += (sa1 * sb0) * (static_cast<float>(acc_hh[j][2]) + static_cast<float>(acc_hl_lh[j][2]) * (1.0f / 128.0f));
            out_f[j][3] += (sa1 * sb1) * (static_cast<float>(acc_hh[j][3]) + static_cast<float>(acc_hl_lh[j][3]) * (1.0f / 128.0f));
        }
        __syncthreads();
    }

    const int grp = lane >> 2;
    const int tid = lane & 3;
    const int32_t r0 = m0 + wm + grp;
    const int32_t r1 = r0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t c0 = n0 + wn + j * 8 + tid * 2;
        const int32_t c1 = c0 + 1;
        if (r0 < M && c0 < N) out[static_cast<size_t>(r0) * N + c0] = out_f[j][0];
        if (r0 < M && c1 < N) out[static_cast<size_t>(r0) * N + c1] = out_f[j][1];
        if (r1 < M && c0 < N) out[static_cast<size_t>(r1) * N + c0] = out_f[j][2];
        if (r1 < M && c1 < N) out[static_cast<size_t>(r1) * N + c1] = out_f[j][3];
    }
}

// ============================================================================
// GROUP 1B: --tc-trunk TENSOR CORE ACCELERATORS FOR B3 BACKWARD HOTSPOTS
// ============================================================================

/// Shared-memory 2-plane INT8 Tensor Core replacement for seqred_proj_grad / seqred_shared_down_grad.
/// MODE == 0: B is int8_t[N, Q] * (1/3); MODE == 1: B is int32_t saved_shared_hidden[N, Q] converted to {0..7}*(1/3).
/// Grid: (ceil(P/32), ceil(Q/64), split_k), Block: (128, 1, 1). `grad` must be zeroed before launch.
template <int MODE>
__device__ __forceinline__ void tc_seqred_grad_body(
    const float* __restrict__ a_f32,
    int32_t lda,
    const int8_t* __restrict__ b_i8,
    const int32_t* __restrict__ b_i32,
    int32_t ldb,
    float* __restrict__ grad,
    int32_t N,
    int32_t P,
    int32_t Q
) {
    __shared__ __align__(16) float s_A[32][65];
    __shared__ __align__(16) int8_t s_A_hi[32][64];
    __shared__ __align__(16) int8_t s_A_lo[32][64];
    __shared__ __align__(16) int8_t s_B_i8[64][64];
    __shared__ float s_scale[32];

    const int32_t p0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t q0 = static_cast<int32_t>(blockIdx.y) * 64;
    if (p0 >= P || q0 >= Q) return;

    const int32_t split_k = static_cast<int32_t>(gridDim.z);
    const int32_t sz = static_cast<int32_t>(blockIdx.z);
    const int32_t num_chunks = (N + 63) >> 6;
    const int32_t chunk_lo = (sz * num_chunks) / split_k;
    const int32_t chunk_hi = ((sz + 1) * num_chunks) / split_k;
    if (chunk_lo >= chunk_hi) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 32;

    float out_f[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            out_f[j][r] = 0.0f;

    const int q_row = threadIdx.x >> 2;
    const int q_seg = threadIdx.x & 3;

    for (int32_t ch = chunk_lo; ch < chunk_hi; ++ch) {
        const int32_t n0 = ch * 64;

        // Load A[n, p] -> s_A[p][n] (transposed)
        for (int idx = threadIdx.x; idx < 64 * 32; idx += 128) {
            const int kk = idx >> 5; // 0..63 token
            const int pr = idx & 31; // 0..31 p
            const int32_t gn = n0 + kk;
            const int32_t gp = p0 + pr;
            float av = 0.0f;
            if (gn < N && gp < P) av = a_f32[static_cast<size_t>(gn) * lda + gp];
            s_A[pr][kk] = av;
        }
        // Load B[n, q] -> s_B_i8[q][n] (transposed)
        for (int idx = threadIdx.x; idx < 64 * 64; idx += 128) {
            const int kk = idx >> 6; // 0..63 token
            const int qr = idx & 63; // 0..63 q
            const int32_t gn = n0 + kk;
            const int32_t gq = q0 + qr;
            int8_t bv = 0;
            if (gn < N && gq < Q) {
                if (MODE == 0) {
                    bv = b_i8[static_cast<size_t>(gn) * ldb + gq];
                } else {
                    int32_t hv = b_i32[static_cast<size_t>(gn) * ldb + gq];
                    if (hv > 0) {
                        int32_t m = (hv * 3 + 128) >> 8;
                        bv = static_cast<int8_t>(m > 7 ? 7 : m);
                    }
                }
            }
            s_B_i8[qr][kk] = bv;
        }
        __syncthreads();

        {
            float amax = 0.0f;
            const int base_k = q_seg * 16;
            #pragma unroll
            for (int t = 0; t < 16; ++t) amax = fmaxf(amax, fabsf(s_A[q_row][base_k + t]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
            const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (q_seg == 0) s_scale[q_row] = scale * (1.0f / 3.0f);
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const float v = s_A[q_row][base_k + t];
                const float qh = fminf(fmaxf(rintf(v * inv_s), -127.0f), 127.0f);
                const float ql = fminf(fmaxf(rintf((v - qh * scale) * inv_s * 128.0f), -127.0f), 127.0f);
                s_A_hi[q_row][base_k + t] = static_cast<int8_t>(qh);
                s_A_lo[q_row][base_k + t] = static_cast<int8_t>(ql);
            }
        }
        __syncthreads();

        const int grp = lane >> 2;
        const int tid = lane & 3;
        const int k_a0 = tid * 4;
        const int k_a1 = k_a0 + 16;

        int32_t acc_hi[4][4];
        int32_t acc_lo[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_hi[j][r] = 0;
                acc_lo[j][r] = 0;
            }

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            const uint32_t ah0 = p13_pack_s8x4(&s_A_hi[wm + grp][ks + k_a0]);
            const uint32_t ah1 = p13_pack_s8x4(&s_A_hi[wm + grp + 8][ks + k_a0]);
            const uint32_t ah2 = p13_pack_s8x4(&s_A_hi[wm + grp][ks + k_a1]);
            const uint32_t ah3 = p13_pack_s8x4(&s_A_hi[wm + grp + 8][ks + k_a1]);

            const uint32_t al0 = p13_pack_s8x4(&s_A_lo[wm + grp][ks + k_a0]);
            const uint32_t al1 = p13_pack_s8x4(&s_A_lo[wm + grp + 8][ks + k_a0]);
            const uint32_t al2 = p13_pack_s8x4(&s_A_lo[wm + grp][ks + k_a1]);
            const uint32_t al3 = p13_pack_s8x4(&s_A_lo[wm + grp + 8][ks + k_a1]);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nb = wn + j * 8 + grp;
                const uint32_t b0 = p13_pack_s8x4(&s_B_i8[nb][ks + k_a0]);
                const uint32_t b1 = p13_pack_s8x4(&s_B_i8[nb][ks + k_a1]);
                p13_mma_m16n8k32_s8(acc_hi[j][0], acc_hi[j][1], acc_hi[j][2], acc_hi[j][3],
                                    ah0, ah1, ah2, ah3, b0, b1);
                p13_mma_m16n8k32_s8(acc_lo[j][0], acc_lo[j][1], acc_lo[j][2], acc_lo[j][3],
                                    al0, al1, al2, al3, b0, b1);
            }
        }

        const float sc0 = s_scale[wm + grp];
        const float sc1 = s_scale[wm + grp + 8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_f[j][0] += sc0 * (static_cast<float>(acc_hi[j][0]) + static_cast<float>(acc_lo[j][0]) * (1.0f / 128.0f));
            out_f[j][1] += sc0 * (static_cast<float>(acc_hi[j][1]) + static_cast<float>(acc_lo[j][1]) * (1.0f / 128.0f));
            out_f[j][2] += sc1 * (static_cast<float>(acc_hi[j][2]) + static_cast<float>(acc_lo[j][2]) * (1.0f / 128.0f));
            out_f[j][3] += sc1 * (static_cast<float>(acc_hi[j][3]) + static_cast<float>(acc_lo[j][3]) * (1.0f / 128.0f));
        }
        __syncthreads();
    }

    const int grp = lane >> 2;
    const int tid = lane & 3;
    const int32_t r0 = p0 + wm + grp;
    const int32_t r1 = r0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t c0 = q0 + wn + j * 8 + tid * 2;
        const int32_t c1 = c0 + 1;
        if (r0 < P && c0 < Q) atomicAdd(&grad[static_cast<size_t>(r0) * Q + c0], out_f[j][0]);
        if (r0 < P && c1 < Q) atomicAdd(&grad[static_cast<size_t>(r0) * Q + c1], out_f[j][1]);
        if (r1 < P && c0 < Q) atomicAdd(&grad[static_cast<size_t>(r1) * Q + c0], out_f[j][2]);
        if (r1 < P && c1 < Q) atomicAdd(&grad[static_cast<size_t>(r1) * Q + c1], out_f[j][3]);
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void tc_seqred_proj_grad_i8_kernel(
    const float* __restrict__ d_act,
    const int8_t* __restrict__ act_i8,
    float* __restrict__ grad,
    int32_t N,
    int32_t d_model,
    int32_t lda,
    int32_t P
) {
    tc_seqred_grad_body<0>(d_act, lda, act_i8, nullptr, d_model, grad, N, P, d_model);
}

extern "C" __global__ __launch_bounds__(128, 3) void tc_seqred_shared_down_grad_i8_kernel(
    const float* __restrict__ d_carrier,
    const int32_t* __restrict__ saved_shared_hidden,
    float* __restrict__ grad,
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    tc_seqred_grad_body<1>(d_carrier, d_model, nullptr, saved_shared_hidden, s_inter, grad, N, d_model, s_inter);
}

/// Helper: computes float[M, N] = sum_{k} (act[m, k] * (row_scale[k]/256)) * W_ternary[k, n]
/// using 2-plane INT8 Tensor Cores (m16n8k32). W is stored row-major as (w_pos, w_neg) [K, N/64].
/// Unpacks bit-planes directly into s_B_i8[64_n][64_k].
template <int OUTPUT_MODE>
__device__ __forceinline__ void tc_act_ternary_t_bwd_body(
    const float* __restrict__ act,         // [N_tok, K]
    const int16_t* __restrict__ row_scale, // [K] Q15
    const uint64_t* __restrict__ w_pos,    // [K, N_dim/64]
    const uint64_t* __restrict__ w_neg,    // [K, N_dim/64]
    const int32_t* __restrict__ mask_i32,  // [N_tok, N_dim] (OUTPUT_MODE==0: saved_shared_hidden > 0)
    float* __restrict__ out,               // [N_tok, N_dim]
    float post_scale,
    int32_t N_tok,
    int32_t N_dim,
    int32_t K_dim
) {
    __shared__ __align__(16) float s_A[32][65];
    __shared__ __align__(16) int8_t s_A_hi[32][64];
    __shared__ __align__(16) int8_t s_A_lo[32][64];
    __shared__ __align__(16) int8_t s_B_i8[64][64];
    __shared__ float s_scale[32];

    const int32_t m0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t n0 = static_cast<int32_t>(blockIdx.y) * 64;
    if (m0 >= N_tok || n0 >= N_dim) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 32;
    const int32_t wpr_n = (N_dim + 63) >> 6;

    float out_f[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            out_f[j][r] = 0.0f;

    const int q_row = threadIdx.x >> 2;
    const int q_seg = threadIdx.x & 3;

    for (int32_t k0 = 0; k0 < K_dim; k0 += 64) {
        for (int idx = threadIdx.x; idx < 32 * 64; idx += 128) {
            const int mr = idx >> 6;
            const int kk = idx & 63;
            const int32_t gm = m0 + mr;
            const int32_t gk = k0 + kk;
            float val = 0.0f;
            if (gm < N_tok && gk < K_dim) {
                val = act[static_cast<size_t>(gm) * K_dim + gk] * (static_cast<float>(row_scale[gk]) * (1.0f / 256.0f));
            }
            s_A[mr][kk] = val;
        }
        // Unpack W[k0..k0+64, n0..n0+64] -> s_B_i8[nr][kk].
        // Note: N_dim is multiple of 64, so (n0 >> 6) is exact word index!
        for (int idx = threadIdx.x; idx < 64 * 64; idx += 128) {
            const int kk = idx >> 6; // 0..63 in K
            const int nr = idx & 63; // 0..63 in N
            const int32_t gk = k0 + kk;
            const int32_t gn = n0 + nr;
            int8_t wt = 0;
            if (gk < K_dim && gn < N_dim) {
                const size_t w_idx = static_cast<size_t>(gk) * wpr_n + (gn >> 6);
                const int bit = gn & 63;
                wt = static_cast<int8_t>(
                    static_cast<int>((w_pos[w_idx] >> bit) & 1ULL) -
                    static_cast<int>((w_neg[w_idx] >> bit) & 1ULL)
                );
            }
            s_B_i8[nr][kk] = wt;
        }
        __syncthreads();

        {
            float amax = 0.0f;
            const int base_k = q_seg * 16;
            #pragma unroll
            for (int t = 0; t < 16; ++t) amax = fmaxf(amax, fabsf(s_A[q_row][base_k + t]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
            const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (q_seg == 0) s_scale[q_row] = scale;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const float v = s_A[q_row][base_k + t];
                const float qh = fminf(fmaxf(rintf(v * inv_s), -127.0f), 127.0f);
                const float ql = fminf(fmaxf(rintf((v - qh * scale) * inv_s * 128.0f), -127.0f), 127.0f);
                s_A_hi[q_row][base_k + t] = static_cast<int8_t>(qh);
                s_A_lo[q_row][base_k + t] = static_cast<int8_t>(ql);
            }
        }
        __syncthreads();

        const int grp = lane >> 2;
        const int tid = lane & 3;
        const int k_a0 = tid * 4;
        const int k_a1 = k_a0 + 16;

        int32_t acc_hi[4][4];
        int32_t acc_lo[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_hi[j][r] = 0;
                acc_lo[j][r] = 0;
            }

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            const uint32_t ah0 = p13_pack_s8x4(&s_A_hi[wm + grp][ks + k_a0]);
            const uint32_t ah1 = p13_pack_s8x4(&s_A_hi[wm + grp + 8][ks + k_a0]);
            const uint32_t ah2 = p13_pack_s8x4(&s_A_hi[wm + grp][ks + k_a1]);
            const uint32_t ah3 = p13_pack_s8x4(&s_A_hi[wm + grp + 8][ks + k_a1]);

            const uint32_t al0 = p13_pack_s8x4(&s_A_lo[wm + grp][ks + k_a0]);
            const uint32_t al1 = p13_pack_s8x4(&s_A_lo[wm + grp + 8][ks + k_a0]);
            const uint32_t al2 = p13_pack_s8x4(&s_A_lo[wm + grp][ks + k_a1]);
            const uint32_t al3 = p13_pack_s8x4(&s_A_lo[wm + grp + 8][ks + k_a1]);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nb = wn + j * 8 + grp;
                const uint32_t b0 = p13_pack_s8x4(&s_B_i8[nb][ks + k_a0]);
                const uint32_t b1 = p13_pack_s8x4(&s_B_i8[nb][ks + k_a1]);
                p13_mma_m16n8k32_s8(acc_hi[j][0], acc_hi[j][1], acc_hi[j][2], acc_hi[j][3],
                                    ah0, ah1, ah2, ah3, b0, b1);
                p13_mma_m16n8k32_s8(acc_lo[j][0], acc_lo[j][1], acc_lo[j][2], acc_lo[j][3],
                                    al0, al1, al2, al3, b0, b1);
            }
        }

        const float sc0 = s_scale[wm + grp];
        const float sc1 = s_scale[wm + grp + 8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_f[j][0] += sc0 * (static_cast<float>(acc_hi[j][0]) + static_cast<float>(acc_lo[j][0]) * (1.0f / 128.0f));
            out_f[j][1] += sc0 * (static_cast<float>(acc_hi[j][1]) + static_cast<float>(acc_lo[j][1]) * (1.0f / 128.0f));
            out_f[j][2] += sc1 * (static_cast<float>(acc_hi[j][2]) + static_cast<float>(acc_lo[j][2]) * (1.0f / 128.0f));
            out_f[j][3] += sc1 * (static_cast<float>(acc_hi[j][3]) + static_cast<float>(acc_lo[j][3]) * (1.0f / 128.0f));
        }
        __syncthreads();
    }

    const int grp = lane >> 2;
    const int tid = lane & 3;
    const int32_t r0 = m0 + wm + grp;
    const int32_t r1 = r0 + 8;

    auto write_elem = [&](int32_t r, int32_t c, float v) {
        if (r >= N_tok || c >= N_dim) return;
        const size_t idx = static_cast<size_t>(r) * N_dim + c;
        float val = v * post_scale;
        if (OUTPUT_MODE == 0) {
            out[idx] = (mask_i32[idx] > 0) ? val : 0.0f;
        } else if (OUTPUT_MODE == 1) {
            out[idx] = val;
        } else {
            out[idx] = fminf(fmaxf(out[idx] + val, -4.0f), 4.0f);
        }
    };

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t c0 = n0 + wn + j * 8 + tid * 2;
        const int32_t c1 = c0 + 1;
        write_elem(r0, c0, out_f[j][0]);
        write_elem(r0, c1, out_f[j][1]);
        write_elem(r1, c0, out_f[j][2]);
        write_elem(r1, c1, out_f[j][3]);
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void tc_shared_bwd_dhid_i8_kernel(
    const float* __restrict__ d_carrier,
    const int16_t* __restrict__ shared_dn_scale,
    const uint64_t* __restrict__ shared_dn_pos,
    const uint64_t* __restrict__ shared_dn_neg,
    const int32_t* __restrict__ saved_shared_hidden,
    float* __restrict__ d_shared_hidden,
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    tc_act_ternary_t_bwd_body<0>(
        d_carrier, shared_dn_scale, shared_dn_pos, shared_dn_neg,
        saved_shared_hidden, d_shared_hidden, rsqrtf(static_cast<float>(d_model)),
        N, s_inter, d_model
    );
}

extern "C" __global__ __launch_bounds__(128, 3) void tc_shared_bwd_din_i8_kernel(
    const float* __restrict__ d_shared_hidden,
    const int16_t* __restrict__ shared_up_scale,
    const uint64_t* __restrict__ shared_up_pos,
    const uint64_t* __restrict__ shared_up_neg,
    float* __restrict__ d_shared_din,
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    tc_act_ternary_t_bwd_body<1>(
        d_shared_hidden, shared_up_scale, shared_up_pos, shared_up_neg,
        nullptr, d_shared_din, rsqrtf(static_cast<float>(s_inter)),
        N, d_model, s_inter
    );
}

extern "C" __global__ __launch_bounds__(128, 3) void tc_v_bwd_add_dcarrier_i8_kernel(
    const float* __restrict__ d_v,
    const uint64_t* __restrict__ wv_pos,
    const uint64_t* __restrict__ wv_neg,
    const int16_t* __restrict__ wv_scale,
    float* __restrict__ d_carrier,
    int32_t N,
    int32_t d_model
) {
    tc_act_ternary_t_bwd_body<2>(
        d_v, wv_scale, wv_pos, wv_neg,
        nullptr, d_carrier, rsqrtf(static_cast<float>(d_model)) * 0.5f,
        N, d_model, d_model
    );
}

extern "C" __global__ __launch_bounds__(128, 3) void tc_qk_bwd_add_dcarrier_i8_kernel(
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
    __shared__ __align__(16) float s_A[32][65];
    __shared__ __align__(16) int8_t s_A_hi[32][64];
    __shared__ __align__(16) int8_t s_A_lo[32][64];
    __shared__ __align__(16) int8_t s_B_i8[64][64];
    __shared__ float s_scale[32];

    const int32_t m0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t n0 = static_cast<int32_t>(blockIdx.y) * 64;
    if (m0 >= N || n0 >= d_model) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 32;
    const int32_t wpr_d = (d_model + 63) >> 6;

    float out_f[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            out_f[j][r] = 0.0f;

    const int q_row = threadIdx.x >> 2;
    const int q_seg = threadIdx.x & 3;

    // Pass 0 = Q, Pass 1 = K
    for (int pass = 0; pass < 2; ++pass) {
        const float* act = (pass == 0) ? d_q : d_k;
        const uint64_t* wp = (pass == 0) ? wq_pos : wk_pos;
        const uint64_t* wn_ptr = (pass == 0) ? wq_neg : wk_neg;
        const int16_t* sc = (pass == 0) ? wq_scale : wk_scale;

        for (int32_t k0 = 0; k0 < qk_dim; k0 += 64) {
            for (int idx = threadIdx.x; idx < 32 * 64; idx += 128) {
                const int mr = idx >> 6;
                const int kk = idx & 63;
                const int32_t gm = m0 + mr;
                const int32_t gk = k0 + kk;
                float val = 0.0f;
                if (gm < N && gk < qk_dim) {
                    val = act[static_cast<size_t>(gm) * qk_dim + gk] * (static_cast<float>(sc[gk]) * (1.0f / 256.0f));
                }
                s_A[mr][kk] = val;
            }
            for (int idx = threadIdx.x; idx < 64 * 64; idx += 128) {
                const int kk = idx >> 6;
                const int nr = idx & 63;
                const int32_t gk = k0 + kk;
                const int32_t gn = n0 + nr;
                int8_t wt = 0;
                if (gk < qk_dim && gn < d_model) {
                    const size_t w_idx = static_cast<size_t>(gk) * wpr_d + (gn >> 6);
                    const int bit = gn & 63;
                    wt = static_cast<int8_t>(
                        static_cast<int>((wp[w_idx] >> bit) & 1ULL) -
                        static_cast<int>((wn_ptr[w_idx] >> bit) & 1ULL)
                    );
                }
                s_B_i8[nr][kk] = wt;
            }
            __syncthreads();

            {
                float amax = 0.0f;
                const int base_k = q_seg * 16;
                #pragma unroll
                for (int t = 0; t < 16; ++t) amax = fmaxf(amax, fabsf(s_A[q_row][base_k + t]));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
                const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                if (q_seg == 0) s_scale[q_row] = scale;
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    const float v = s_A[q_row][base_k + t];
                    const float qh = fminf(fmaxf(rintf(v * inv_s), -127.0f), 127.0f);
                    const float ql = fminf(fmaxf(rintf((v - qh * scale) * inv_s * 128.0f), -127.0f), 127.0f);
                    s_A_hi[q_row][base_k + t] = static_cast<int8_t>(qh);
                    s_A_lo[q_row][base_k + t] = static_cast<int8_t>(ql);
                }
            }
            __syncthreads();

            const int grp = lane >> 2;
            const int tid = lane & 3;
            const int k_a0 = tid * 4;
            const int k_a1 = k_a0 + 16;

            int32_t acc_hi[4][4];
            int32_t acc_lo[4][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc_hi[j][r] = 0;
                    acc_lo[j][r] = 0;
                }

            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                const uint32_t ah0 = p13_pack_s8x4(&s_A_hi[wm + grp][ks + k_a0]);
                const uint32_t ah1 = p13_pack_s8x4(&s_A_hi[wm + grp + 8][ks + k_a0]);
                const uint32_t ah2 = p13_pack_s8x4(&s_A_hi[wm + grp][ks + k_a1]);
                const uint32_t ah3 = p13_pack_s8x4(&s_A_hi[wm + grp + 8][ks + k_a1]);

                const uint32_t al0 = p13_pack_s8x4(&s_A_lo[wm + grp][ks + k_a0]);
                const uint32_t al1 = p13_pack_s8x4(&s_A_lo[wm + grp + 8][ks + k_a0]);
                const uint32_t al2 = p13_pack_s8x4(&s_A_lo[wm + grp][ks + k_a1]);
                const uint32_t al3 = p13_pack_s8x4(&s_A_lo[wm + grp + 8][ks + k_a1]);

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nb = wn + j * 8 + grp;
                    const uint32_t b0 = p13_pack_s8x4(&s_B_i8[nb][ks + k_a0]);
                    const uint32_t b1 = p13_pack_s8x4(&s_B_i8[nb][ks + k_a1]);
                    p13_mma_m16n8k32_s8(acc_hi[j][0], acc_hi[j][1], acc_hi[j][2], acc_hi[j][3],
                                        ah0, ah1, ah2, ah3, b0, b1);
                    p13_mma_m16n8k32_s8(acc_lo[j][0], acc_lo[j][1], acc_lo[j][2], acc_lo[j][3],
                                        al0, al1, al2, al3, b0, b1);
                }
            }

            const float sc0 = s_scale[wm + grp];
            const float sc1 = s_scale[wm + grp + 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out_f[j][0] += sc0 * (static_cast<float>(acc_hi[j][0]) + static_cast<float>(acc_lo[j][0]) * (1.0f / 128.0f));
                out_f[j][1] += sc0 * (static_cast<float>(acc_hi[j][1]) + static_cast<float>(acc_lo[j][1]) * (1.0f / 128.0f));
                out_f[j][2] += sc1 * (static_cast<float>(acc_hi[j][2]) + static_cast<float>(acc_lo[j][2]) * (1.0f / 128.0f));
                out_f[j][3] += sc1 * (static_cast<float>(acc_hi[j][3]) + static_cast<float>(acc_lo[j][3]) * (1.0f / 128.0f));
            }
            __syncthreads();
        }
    }

    const float post = rsqrtf(static_cast<float>(d_model)) * 0.5f;
    const int grp = lane >> 2;
    const int tid = lane & 3;
    const int32_t r0 = m0 + wm + grp;
    const int32_t r1 = r0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t c0 = n0 + wn + j * 8 + tid * 2;
        const int32_t c1 = c0 + 1;
        if (r0 < N && c0 < d_model) {
            size_t idx = static_cast<size_t>(r0) * d_model + c0;
            d_carrier[idx] = fminf(fmaxf(d_carrier[idx] + out_f[j][0] * post, -4.0f), 4.0f);
        }
        if (r0 < N && c1 < d_model) {
            size_t idx = static_cast<size_t>(r0) * d_model + c1;
            d_carrier[idx] = fminf(fmaxf(d_carrier[idx] + out_f[j][1] * post, -4.0f), 4.0f);
        }
        if (r1 < N && c0 < d_model) {
            size_t idx = static_cast<size_t>(r1) * d_model + c0;
            d_carrier[idx] = fminf(fmaxf(d_carrier[idx] + out_f[j][2] * post, -4.0f), 4.0f);
        }
        if (r1 < N && c1 < d_model) {
            size_t idx = static_cast<size_t>(r1) * d_model + c1;
            d_carrier[idx] = fminf(fmaxf(d_carrier[idx] + out_f[j][3] * post, -4.0f), 4.0f);
        }
    }
}

// ============================================================================
// GROUP 2: PILLAR 3 S^3 ~= SU(2) 2I 9-CLASS SPHERICAL HARMONIC FILTER
// ============================================================================

/// Pure-integer exact 2I 9-class spherical harmonic block scorer:
///   s(q, k) = sum_b r_{q,b} * r_{k,b} * c[s_rel_lut[iq][ik]]
/// Resident 14.4 KB __shared__ s_rel_lut[120][120]. Zero shape multiplies!
/// Supports NullControlLut: null_mode 0=None, 1=PermutedClass (9 bytes), 2=Shuffled2I (120 bytes).
extern "C" __global__ __launch_bounds__(256, 2) void s3_harmonic_9class_fwd_kernel(
    const uint32_t* __restrict__ q_gain,
    const uint8_t* __restrict__ q_idx,
    const uint32_t* __restrict__ k_gain,
    const uint8_t* __restrict__ k_idx,
    const uint8_t* __restrict__ rel_class_lut, // [120 * 120]
    const int32_t* __restrict__ class_table_q15, // [9]
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,
    int64_t* __restrict__ scores_out,
    int32_t N_pairs,
    int32_t B_blocks
) {
    __shared__ uint8_t s_rel_lut[120][120];
    __shared__ int32_t s_c[9];
    __shared__ uint8_t s_perm[120];

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) {
        s_rel_lut[0][i] = rel_class_lut[i];
    }
    if (threadIdx.x < 9) {
        s_c[threadIdx.x] = class_table_q15[threadIdx.x];
    }
    if (null_mode == 1 && threadIdx.x < 9) {
        s_perm[threadIdx.x] = null_perm[threadIdx.x];
    } else if (null_mode == 2 && threadIdx.x < 120) {
        s_perm[threadIdx.x] = null_perm[threadIdx.x];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t pair = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
    if (pair >= N_pairs) return;

    const size_t base = static_cast<size_t>(pair) * B_blocks;
    int64_t acc = 0;
    for (int32_t b = lane; b < B_blocks; b += 32) {
        uint8_t iq = q_idx[base + b];
        uint8_t ik = k_idx[base + b];
        if (null_mode == 2) {
            iq = s_perm[iq];
            ik = s_perm[ik];
        }
        uint8_t cls = s_rel_lut[iq][ik];
        if (null_mode == 1) {
            cls = s_perm[cls];
        }
        const int64_t gp = static_cast<int64_t>(q_gain[base + b]) * static_cast<int64_t>(k_gain[base + b]);
        acc += gp * static_cast<int64_t>(s_c[cls]);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, off);
    }
    if (lane == 0) {
        scores_out[pair] = acc;
    }
}

__device__ __noinline__ uint8_t p13_quantize_nearest_2i_smem(
    float w0,
    float w1,
    float w2,
    float w3,
    const float s_quats[120][4],
    const uint8_t s_coset[30][4]
) {
    uint8_t best_idx = 0;
    float best_dot = -1.0f;
    #pragma unroll 1
    for (int b = 0; b < 30; ++b) {
        #pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            const uint8_t id = s_coset[b][ph];
            const float d = w0 * s_quats[id][0] + w1 * s_quats[id][1]
                          + w2 * s_quats[id][2] + w3 * s_quats[id][3];
            const float ad = fabsf(d);
            if (ad > best_dot) {
                best_dot = ad;
                best_idx = (d >= 0.0f) ? id : s_coset[b][ph + 2];
            }
        }
    }
    return best_idx;
}

/// Differentiable S^3 9-class spherical harmonic forward + warp-reduced analytical backward.
/// `grad_class` [9] and `grad_gains` [9] must be zeroed before launch.
extern "C" __global__ __launch_bounds__(256, 2) void s3_harmonic_9class_bwd_kernel(
    const float* __restrict__ q_f32,         // [N_pairs, 4*B_blocks]
    const float* __restrict__ k_f32,         // [N_pairs, 4*B_blocks]
    const float* __restrict__ quats_f32,     // [120, 4]
    const uint8_t* __restrict__ coset_table, // [30, 4]
    const uint8_t* __restrict__ rel_class_lut, // [120, 120]
    const float* __restrict__ chi_f32,       // [9, 9]
    const float* __restrict__ gains,         // [9]
    int32_t l_max,
    const float* __restrict__ ds,            // [N_pairs]
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,
    float* __restrict__ scores_out,          // [N_pairs]
    float* __restrict__ grad_q,              // [N_pairs, 4*B_blocks]
    float* __restrict__ grad_k,              // [N_pairs, 4*B_blocks]
    float* __restrict__ grad_r_q,            // [N_pairs, B_blocks]
    float* __restrict__ grad_r_k,            // [N_pairs, B_blocks]
    float* __restrict__ grad_class,          // [9]
    float* __restrict__ grad_gains,          // [9]
    int32_t N_pairs,
    int32_t B_blocks
) {
    __shared__ uint8_t s_rel_lut[120][120];
    __shared__ float s_quats[120][4];
    __shared__ uint8_t s_coset[30][4];
    __shared__ uint8_t s_perm[120];
    __shared__ float s_c[9];
    __shared__ float s_gc[9];

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) {
        s_rel_lut[0][i] = rel_class_lut[i];
    }
    for (int i = threadIdx.x; i < 480; i += blockDim.x) {
        s_quats[0][i] = quats_f32[i];
    }
    if (threadIdx.x < 120) {
        s_coset[0][threadIdx.x] = coset_table[threadIdx.x];
        if (null_mode == 2) s_perm[threadIdx.x] = null_perm[threadIdx.x];
    }
    if (null_mode == 1 && threadIdx.x < 9) {
        s_perm[threadIdx.x] = null_perm[threadIdx.x];
    }
    const int limit = (l_max < 8) ? l_max : 8;
    if (threadIdx.x < 9) {
        float acc = 0.0f;
        for (int ell = 0; ell <= limit; ++ell) {
            acc += gains[ell] * chi_f32[ell * 9 + threadIdx.x];
        }
        s_c[threadIdx.x] = acc;
        s_gc[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t pair = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;

    if (pair < N_pairs) {
        const float ds_p = ds[pair];
        float score_acc = 0.0f;
        const size_t blk_base = static_cast<size_t>(pair) * B_blocks;
        for (int32_t b = lane; b < B_blocks; b += 32) {
            const size_t off = (blk_base + b) * 4;
            const float qb0 = q_f32[off], qb1 = q_f32[off + 1], qb2 = q_f32[off + 2], qb3 = q_f32[off + 3];
            const float kb0 = k_f32[off], kb1 = k_f32[off + 1], kb2 = k_f32[off + 2], kb3 = k_f32[off + 3];
            const float rq = sqrtf(qb0*qb0 + qb1*qb1 + qb2*qb2 + qb3*qb3 + 1e-12f);
            const float rk = sqrtf(kb0*kb0 + kb1*kb1 + kb2*kb2 + kb3*kb3 + 1e-12f);
            const float inv_rq = 1.0f / rq;
            const float inv_rk = 1.0f / rk;
            const float uq0 = qb0 * inv_rq, uq1 = qb1 * inv_rq, uq2 = qb2 * inv_rq, uq3 = qb3 * inv_rq;
            const float uk0 = kb0 * inv_rk, uk1 = kb1 * inv_rk, uk2 = kb2 * inv_rk, uk3 = kb3 * inv_rk;

            uint8_t iq = p13_quantize_nearest_2i_smem(uq0, uq1, uq2, uq3, s_quats, s_coset);
            uint8_t ik = p13_quantize_nearest_2i_smem(uk0, uk1, uk2, uk3, s_quats, s_coset);
            if (null_mode == 2) {
                iq = s_perm[iq];
                ik = s_perm[ik];
            }
            uint8_t cls = s_rel_lut[iq][ik];
            if (null_mode == 1) {
                cls = s_perm[cls];
            }
            const float c_val = s_c[cls];
            score_acc += rq * rk * c_val;

            const float drq = ds_p * rk * c_val;
            const float drk = ds_p * rq * c_val;
            grad_r_q[blk_base + b] = drq;
            grad_r_k[blk_base + b] = drk;
            atomicAdd(&s_gc[cls], ds_p * rq * rk);

            grad_q[off] = drq * uq0;
            grad_q[off + 1] = drq * uq1;
            grad_q[off + 2] = drq * uq2;
            grad_q[off + 3] = drq * uq3;
            grad_k[off] = drk * uk0;
            grad_k[off + 1] = drk * uk1;
            grad_k[off + 2] = drk * uk2;
            grad_k[off + 3] = drk * uk3;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            score_acc += __shfl_down_sync(0xFFFFFFFFU, score_acc, off);
        }
        if (lane == 0) {
            scores_out[pair] = score_acc;
        }
    }
    __syncthreads();

    if (threadIdx.x < 9) {
        const float gc_m = s_gc[threadIdx.x];
        if (gc_m != 0.0f) {
            atomicAdd(&grad_class[threadIdx.x], gc_m);
        }
        float gg = 0.0f;
        if (static_cast<int>(threadIdx.x) <= limit) {
            for (int m = 0; m < 9; ++m) {
                gg += chi_f32[threadIdx.x * 9 + m] * s_gc[m];
            }
            if (gg != 0.0f) {
                atomicAdd(&grad_gains[threadIdx.x], gg);
            }
        }
    }
}

// ============================================================================
// GROUP 3: PILLAR 3 TRAINABLE isqrt-RENORMALIZED SU(2) LIE ROTOR + S^1 KURAMOTO
// ============================================================================

__device__ __forceinline__ void p13_cayley_s3_q30(const int32_t v_q15[3], int32_t out_q30[4]) {
    const int64_t v1 = static_cast<int64_t>(p13_clamp_i32(v_q15[0], -32768, 32768));
    const int64_t v2 = static_cast<int64_t>(p13_clamp_i32(v_q15[1], -32768, 32768));
    const int64_t v3 = static_cast<int64_t>(p13_clamp_i32(v_q15[2], -32768, 32768));
    const int64_t one_sq = static_cast<int64_t>(P13_Q15_ONE) * static_cast<int64_t>(P13_Q15_ONE); // 2^30
    const int64_t v_sq = v1 * v1 + v2 * v2 + v3 * v3;
    const int64_t denom = one_sq + v_sq;
    const int64_t q30 = P13_Q30_ONE;
    const int64_t q15 = P13_Q15_ONE;
    out_q30[0] = static_cast<int32_t>(((one_sq - v_sq) * q30) / denom);
    out_q30[1] = static_cast<int32_t>((2LL * v1 * q15 * q30) / denom);
    out_q30[2] = static_cast<int32_t>((2LL * v2 * q15 * q30) / denom);
    out_q30[3] = static_cast<int32_t>((2LL * v3 * q15 * q30) / denom);
}

__device__ __forceinline__ void p13_isqrt_norm_s3_q30(const int64_t p[4], int32_t out_q30[4]) {
    const uint64_t norm_sq = static_cast<uint64_t>(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]);
    if (norm_sq == 0ULL) {
        out_q30[0] = P13_Q30_ONE;
        out_q30[1] = 0;
        out_q30[2] = 0;
        out_q30[3] = 0;
        return;
    }
    const int64_t n = static_cast<int64_t>(p13_isqrt_u64(norm_sq));
    if (n == 0) {
        out_q30[0] = P13_Q30_ONE;
        out_q30[1] = 0;
        out_q30[2] = 0;
        out_q30[3] = 0;
        return;
    }
    const int64_t q30 = P13_Q30_ONE;
    out_q30[0] = p13_clamp_i32((p[0] * q30) / n, -P13_Q30_ONE, P13_Q30_ONE);
    out_q30[1] = p13_clamp_i32((p[1] * q30) / n, -P13_Q30_ONE, P13_Q30_ONE);
    out_q30[2] = p13_clamp_i32((p[2] * q30) / n, -P13_Q30_ONE, P13_Q30_ONE);
    out_q30[3] = p13_clamp_i32((p[3] * q30) / n, -P13_Q30_ONE, P13_Q30_ONE);
}

__device__ __forceinline__ void p13_hopf_fiber_u1_q30(const int32_t q[4], int32_t& fx, int32_t& fy) {
    // Same Hopf projection as hopf_project_q30 in uor-r4-core:
    // z1 = q0 + i*q1, z2 = q2 + i*q3 -> fiber_u1 = normalize(q0*q0 - q1*q1 + ..., 2*...)
    // Wait: let's match hopf_project_q30 exact formula!
    // In uor-r4-core/src/lib.rs: fiber_u1 is (q0*q0 - q1*q1 + q2*q2 - q3*q3, 2*(q0*q1 + q2*q3)) or z1/z2?
    // Let's check: wait — in s3_harmonics.rs:
    // extract_kuramoto_quadrant_2bit([Q30_ONE, 0, 0, 0]) == 0
    // extract_kuramoto_quadrant_2bit([0, Q30_ONE, 0, 0]) == 1
    // extract_kuramoto_quadrant_2bit([-Q30_ONE, 0, 0, 0]) == 2
    // extract_kuramoto_quadrant_2bit([0, -Q30_ONE, 0, 0]) == 3
    // That means for q = [q0, q1, 0, 0]: fiber_u1 = [q0, q1] (or normalized z1 = (q0, q1))!
    // Let's check exact hopf_project_q30: r2 = q0^2 + q1^2; if r2 > 0: [q0*Q30/isqrt(r2), q1*Q30/isqrt(r2)] else [Q30, 0].
    const uint64_t r2 = static_cast<uint64_t>(static_cast<int64_t>(q[0]) * q[0] + static_cast<int64_t>(q[1]) * q[1]);
    if (r2 == 0ULL) {
        fx = P13_Q30_ONE;
        fy = 0;
        return;
    }
    const int64_t r = static_cast<int64_t>(p13_isqrt_u64(r2));
    if (r == 0) {
        fx = P13_Q30_ONE;
        fy = 0;
        return;
    }
    fx = p13_clamp_i32((static_cast<int64_t>(q[0]) * P13_Q30_ONE) / r, -P13_Q30_ONE, P13_Q30_ONE);
    fy = p13_clamp_i32((static_cast<int64_t>(q[1]) * P13_Q30_ONE) / r, -P13_Q30_ONE, P13_Q30_ONE);
}

__device__ __forceinline__ uint8_t p13_kuramoto_quadrant_2bit(int32_t fx, int32_t fy) {
    const int64_t ax = fx < 0 ? -static_cast<int64_t>(fx) : static_cast<int64_t>(fx);
    const int64_t ay = fy < 0 ? -static_cast<int64_t>(fy) : static_cast<int64_t>(fy);
    if (ax >= ay) {
        return (fx >= 0) ? 0 : 2;
    }
    return (fy >= 0) ? 1 : 3;
}

/// Pure-integer warp-parallel SU(2) Lie Rotor + S^1 Kuramoto Clock forward kernel.
/// Grid: (B, 1, 1), Block: (32, 1, 1) — lane h handles head h (supports H <= 32).
/// Bit-identical to lie_rotor_step_q30, extract_kuramoto_quadrant_2bit, and kuramoto_phase_coupling_q15!
extern "C" __global__ __launch_bounds__(32, 4) void s3_lie_rotor_kuramoto_fwd_kernel(
    const int32_t* __restrict__ q0_q30,        // [B, H, 4]
    const int32_t* __restrict__ omegas_q15,    // [B, T, H, 3]
    const int32_t* __restrict__ omega_head_q15,// [H]
    const int32_t* __restrict__ j0_q15,        // [3]
    int32_t coupling_k_q15,
    int32_t* __restrict__ q_out_q30,           // [B, T, H, 4]
    uint8_t* __restrict__ quad_out,            // [B, T, H]
    int32_t* __restrict__ coup_out_q15,        // [B, T, H] (nullable)
    int32_t B,
    int32_t T,
    int32_t H
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int h = threadIdx.x;
    if (b >= B) return;

    const bool active = (h < H);
    const int32_t j0[3] = {j0_q15[0], j0_q15[1], j0_q15[2]};
    const int32_t oh_base = active ? omega_head_q15[h] : 0;

    int32_t q_curr[4] = {P13_Q30_ONE, 0, 0, 0};
    if (active) {
        const size_t q0_off = (static_cast<size_t>(b) * H + h) * 4;
        q_curr[0] = q0_q30[q0_off];
        q_curr[1] = q0_q30[q0_off + 1];
        q_curr[2] = q0_q30[q0_off + 2];
        q_curr[3] = q0_q30[q0_off + 3];
    }

    for (int32_t t = 0; t < T; ++t) {
        int32_t coup_h = 0;
        if (coupling_k_q15 != 0) {
            int32_t fx_h = P13_Q30_ONE, fy_h = 0;
            if (active) p13_hopf_fiber_u1_q30(q_curr, fx_h, fy_h);
            int64_t sin_sum_q30 = 0;
            for (int hp = 0; hp < H; ++hp) {
                const int32_t fx_p = __shfl_sync(0xFFFFFFFFU, fx_h, hp);
                const int32_t fy_p = __shfl_sync(0xFFFFFFFFU, fy_h, hp);
                sin_sum_q30 += (static_cast<int64_t>(fx_h) * fy_p - static_cast<int64_t>(fy_h) * fx_p) >> 30;
            }
            if (active) {
                const int64_t mean_q15 = (sin_sum_q30 / static_cast<int64_t>(H)) >> 15;
                coup_h = static_cast<int32_t>((mean_q15 * static_cast<int64_t>(coupling_k_q15)) >> 15);
            }
        }

        if (active) {
            const size_t ht = (static_cast<size_t>(b) * T + t) * H + h;
            if (coup_out_q15 != nullptr) {
                coup_out_q15[ht] = coup_h;
            }
            const int32_t oh_eff = oh_base + coup_h;
            const int32_t* om = omegas_q15 + ht * 3;
            const int32_t v[3] = {
                om[0] + static_cast<int32_t>((static_cast<int64_t>(oh_eff) * j0[0]) >> 15),
                om[1] + static_cast<int32_t>((static_cast<int64_t>(oh_eff) * j0[1]) >> 15),
                om[2] + static_cast<int32_t>((static_cast<int64_t>(oh_eff) * j0[2]) >> 15)
            };
            int32_t dq[4];
            p13_cayley_s3_q30(v, dq);
            const int64_t a1 = q_curr[0], b1 = q_curr[1], c1 = q_curr[2], d1 = q_curr[3];
            const int64_t a2 = dq[0], b2 = dq[1], c2 = dq[2], d2 = dq[3];
            const int64_t prod[4] = {
                (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30,
                (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30,
                (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30,
                (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30
            };
            p13_isqrt_norm_s3_q30(prod, q_curr);

            const size_t qoff = ht * 4;
            q_out_q30[qoff] = q_curr[0];
            q_out_q30[qoff + 1] = q_curr[1];
            q_out_q30[qoff + 2] = q_curr[2];
            q_out_q30[qoff + 3] = q_curr[3];

            int32_t fx = P13_Q30_ONE, fy = 0;
            p13_hopf_fiber_u1_q30(q_curr, fx, fy);
            quad_out[ht] = p13_kuramoto_quadrant_2bit(fx, fy);
        }
    }
}

/// Differentiable forward for SU(2) Lie Rotor sequence (stores q_states for exact BPTT).
/// Grid: (B, 1, 1), Block: (32, 1, 1) — lane h handles head h.
extern "C" __global__ __launch_bounds__(32, 4) void s3_lie_rotor_kuramoto_diff_fwd_kernel(
    const float* __restrict__ q0,         // [B, H, 4]
    const float* __restrict__ omegas,     // [B, T, H, 3]
    const float* __restrict__ omega_head, // [H]
    const float* __restrict__ j0,         // [3]
    float* __restrict__ q_states,         // [B, T, H, 4]
    int32_t B,
    int32_t T,
    int32_t H
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int h = threadIdx.x;
    if (b >= B || h >= H) return;

    const double jx = j0[0], jy = j0[1], jz = j0[2];
    const double oh = omega_head[h];
    const size_t q0_off = (static_cast<size_t>(b) * H + h) * 4;
    double qc0 = q0[q0_off], qc1 = q0[q0_off + 1], qc2 = q0[q0_off + 2], qc3 = q0[q0_off + 3];

    for (int32_t t = 0; t < T; ++t) {
        const size_t ht = (static_cast<size_t>(b) * T + t) * H + h;
        const double v0 = omegas[ht * 3] + oh * jx;
        const double v1 = omegas[ht * 3 + 1] + oh * jy;
        const double v2 = omegas[ht * 3 + 2] + oh * jz;
        const double s = 1.0 + v0 * v0 + v1 * v1 + v2 * v2;
        const double dq0 = (2.0 - s) / s;
        const double dq1 = (2.0 * v0) / s;
        const double dq2 = (2.0 * v1) / s;
        const double dq3 = (2.0 * v2) / s;

        const double p0 = qc0 * dq0 - qc1 * dq1 - qc2 * dq2 - qc3 * dq3;
        const double p1 = qc0 * dq1 + qc1 * dq0 + qc2 * dq3 - qc3 * dq2;
        const double p2 = qc0 * dq2 - qc1 * dq3 + qc2 * dq0 + qc3 * dq1;
        const double p3 = qc0 * dq3 + qc1 * dq2 - qc2 * dq1 + qc3 * dq0;
        const double inv_r = rsqrt(p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3 + 1e-30);
        qc0 = p0 * inv_r;
        qc1 = p1 * inv_r;
        qc2 = p2 * inv_r;
        qc3 = p3 * inv_r;

        const size_t out_off = ht * 4;
        q_states[out_off] = static_cast<float>(qc0);
        q_states[out_off + 1] = static_cast<float>(qc1);
        q_states[out_off + 2] = static_cast<float>(qc2);
        q_states[out_off + 3] = static_cast<float>(qc3);
    }
}

/// Exact tangent-projected BPTT for SU(2) Lie Rotor sequence matching rotor_sequence_forward_backward_f64.
/// Grid: (B, 1, 1), Block: (32, 1, 1) — lane h handles head h. `grad_omega_head` must be zeroed before launch.
extern "C" __global__ __launch_bounds__(32, 4) void s3_lie_rotor_kuramoto_bwd_kernel(
    const float* __restrict__ q0,             // [B, H, 4]
    const float* __restrict__ omegas,         // [B, T, H, 3]
    const float* __restrict__ omega_head,     // [H]
    const float* __restrict__ j0,             // [3]
    const float* __restrict__ q_states,       // [B, T, H, 4]
    const float* __restrict__ grad_q_targets, // [B, T, H, 4]
    float* __restrict__ grad_q0,              // [B, H, 4]
    float* __restrict__ grad_omegas,          // [B, T, H, 3]
    float* __restrict__ grad_omega_head,      // [H]
    int32_t B,
    int32_t T,
    int32_t H
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int h = threadIdx.x;
    if (b >= B || h >= H) return;

    const double jx = j0[0], jy = j0[1], jz = j0[2];
    const double oh = omega_head[h];

    double gc0 = 0.0, gc1 = 0.0, gc2 = 0.0, gc3 = 0.0;
    double g_oh = 0.0;

    for (int32_t t = T - 1; t >= 0; --t) {
        const size_t ht = (static_cast<size_t>(b) * T + t) * H + h;
        const size_t q_off = ht * 4;

        const double gq0 = static_cast<double>(grad_q_targets[q_off]) + gc0;
        const double gq1 = static_cast<double>(grad_q_targets[q_off + 1]) + gc1;
        const double gq2 = static_cast<double>(grad_q_targets[q_off + 2]) + gc2;
        const double gq3 = static_cast<double>(grad_q_targets[q_off + 3]) + gc3;

        double qp0, qp1, qp2, qp3;
        if (t > 0) {
            const size_t prev_off = (ht - H) * 4;
            qp0 = q_states[prev_off];
            qp1 = q_states[prev_off + 1];
            qp2 = q_states[prev_off + 2];
            qp3 = q_states[prev_off + 3];
        } else {
            const size_t q0_off = (static_cast<size_t>(b) * H + h) * 4;
            qp0 = q0[q0_off];
            qp1 = q0[q0_off + 1];
            qp2 = q0[q0_off + 2];
            qp3 = q0[q0_off + 3];
        }

        const double v0 = static_cast<double>(omegas[ht * 3]) + oh * jx;
        const double v1 = static_cast<double>(omegas[ht * 3 + 1]) + oh * jy;
        const double v2 = static_cast<double>(omegas[ht * 3 + 2]) + oh * jz;
        const double s = 1.0 + v0 * v0 + v1 * v1 + v2 * v2;
        const double dq0 = (2.0 - s) / s;
        const double dq1 = (2.0 * v0) / s;
        const double dq2 = (2.0 * v1) / s;
        const double dq3 = (2.0 * v2) / s;

        const double p0 = qp0 * dq0 - qp1 * dq1 - qp2 * dq2 - qp3 * dq3;
        const double p1 = qp0 * dq1 + qp1 * dq0 + qp2 * dq3 - qp3 * dq2;
        const double p2 = qp0 * dq2 - qp1 * dq3 + qp2 * dq0 + qp3 * dq1;
        const double p3 = qp0 * dq3 + qp1 * dq2 - qp2 * dq1 + qp3 * dq0;
        const double r = sqrt(p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3 + 1e-30);
        const double qt0 = p0 / r, qt1 = p1 / r, qt2 = p2 / r, qt3 = p3 / r;

        const double dot_gq_qt = gq0 * qt0 + gq1 * qt1 + gq2 * qt2 + gq3 * qt3;
        const double gp0 = (gq0 - dot_gq_qt * qt0) / r;
        const double gp1 = (gq1 - dot_gq_qt * qt1) / r;
        const double gp2 = (gq2 - dot_gq_qt * qt2) / r;
        const double gp3 = (gq3 - dot_gq_qt * qt3) / r;

        // g_q_carry = g_p * conj(dq)
        gc0 = gp0 * dq0 + gp1 * dq1 + gp2 * dq2 + gp3 * dq3;
        gc1 = -gp0 * dq1 + gp1 * dq0 - gp2 * dq3 + gp3 * dq2;
        gc2 = -gp0 * dq2 + gp1 * dq3 + gp2 * dq0 - gp3 * dq1;
        gc3 = -gp0 * dq3 - gp1 * dq2 + gp2 * dq1 + gp3 * dq0;

        // g_dq = conj(q_prev) * g_p
        const double gdq0 = qp0 * gp0 + qp1 * gp1 + qp2 * gp2 + qp3 * gp3;
        const double gdq1 = qp0 * gp1 - qp1 * gp0 - qp2 * gp3 + qp3 * gp2;
        const double gdq2 = qp0 * gp2 + qp1 * gp3 - qp2 * gp0 - qp3 * gp1;
        const double gdq3 = qp0 * gp3 - qp1 * gp2 + qp2 * gp1 - qp3 * gp0;

        const double inner = gdq0 + gdq1 * v0 + gdq2 * v1 + gdq3 * v2;
        const double inv_s = 1.0 / s;
        const double four_inner_s2 = 4.0 * inner * inv_s * inv_s;
        const double gv0 = 2.0 * gdq1 * inv_s - v0 * four_inner_s2;
        const double gv1 = 2.0 * gdq2 * inv_s - v1 * four_inner_s2;
        const double gv2 = 2.0 * gdq3 * inv_s - v2 * four_inner_s2;

        grad_omegas[ht * 3] = static_cast<float>(gv0);
        grad_omegas[ht * 3 + 1] = static_cast<float>(gv1);
        grad_omegas[ht * 3 + 2] = static_cast<float>(gv2);
        g_oh += gv0 * jx + gv1 * jy + gv2 * jz;
    }

    const size_t q0_off = (static_cast<size_t>(b) * H + h) * 4;
    grad_q0[q0_off] = static_cast<float>(gc0);
    grad_q0[q0_off + 1] = static_cast<float>(gc1);
    grad_q0[q0_off + 2] = static_cast<float>(gc2);
    grad_q0[q0_off + 3] = static_cast<float>(gc3);
    atomicAdd(&grad_omega_head[h], static_cast<float>(g_oh));
}

// ============================================================================
// PILLAR 3 TRAINING INTEGRATION KERNELS (--s3-harmonics-native)
// ============================================================================

/// Projects saved_normed [B*T, H, d_head] (first 16 dims/head) via w_rotor_p13 [H, 3, 16]
/// into both float omegas [B*T*H*3] and Q15 omegas_q15 [B*T*H*3].
/// Grid: (B*T, 1, 1), Block: (H*3, 1, 1) (24 threads for H=8, or 1 warp = 32 threads).
extern "C" __global__ __launch_bounds__(32, 4) void s3_rotor_omega_proj_fwd_kernel(
    const int32_t* __restrict__ saved_normed, // [N_tok, d_model]
    const float* __restrict__ w_rotor_p13,    // [H, 3, 16]
    float* __restrict__ omegas_f32,           // [N_tok, H, 3]
    int32_t* __restrict__ omegas_q15,         // [N_tok, H, 3]
    int32_t N_tok,
    int32_t d_model,
    int32_t H
) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int tid = threadIdx.x;
    if (tok >= N_tok || tid >= H * 3) return;

    const int h = tid / 3;
    const int c = tid - h * 3;
    const int32_t d_head = d_model / H;
    const int32_t* x_ptr = saved_normed + static_cast<size_t>(tok) * d_model + h * d_head;
    const float* w_ptr = w_rotor_p13 + (h * 3 + c) * 16;

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc += (static_cast<float>(x_ptr[i]) * (1.0f / 256.0f)) * w_ptr[i];
    }
    // Bound tangent velocity cleanly into [-0.25, 0.25] for smooth Cayley steps
    const float clamped = fminf(fmaxf(acc, -0.25f), 0.25f);
    const size_t out_idx = static_cast<size_t>(tok) * (H * 3) + tid;
    omegas_f32[out_idx] = clamped;
    omegas_q15[out_idx] = static_cast<int32_t>(rintf(clamped * 32768.0f));
}

/// Backward for s3_rotor_omega_proj: accumulates grad_w_rotor_p13 [H, 3, 16] and adds into d_carrier [N_tok, d_model].
/// Grid: (H * 3, 1, 1), Block: (128, 1, 1) for grad_w_rotor_p13; or per-token for d_carrier.
/// Here Grid: (N_tok, 1, 1), Block: (128, 1, 1) updates d_carrier and accumulates w_grad via SMEM?
/// Even cleaner: one block per token (`N_tok`) for d_carrier? No, `w_grad` across `12288` tokens is much faster with 256 blocks!
/// Split into: (A) `s3_rotor_omega_proj_bwd_dcarrier_kernel` (Grid: ceil(N_tok*H/128), Block: 128) and
/// (B) `s3_rotor_omega_proj_bwd_w_kernel` (Grid: (H*3, 1, 1), Block: 256). Zero atomicAdd contention!
extern "C" __global__ __launch_bounds__(128, 4) void s3_rotor_omega_proj_bwd_dcarrier_kernel(
    const float* __restrict__ grad_omegas,  // [N_tok, H, 3]
    const float* __restrict__ omegas_f32,   // [N_tok, H, 3]
    const float* __restrict__ w_rotor_p13,  // [H, 3, 16]
    float* __restrict__ d_carrier,          // [N_tok, d_model] (in/out)
    float scale,
    int32_t N_tok,
    int32_t d_model,
    int32_t H
) {
    // 16 threads per (tok, h) -> 8 (tok, h) per 128-thread block
    const int32_t th = static_cast<int32_t>(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const int i = threadIdx.x & 15;
    if (th >= N_tok * H) return;

    const int32_t tok = th / H;
    const int32_t h = th - tok * H;
    const int32_t d_head = d_model / H;

    float dc_add = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const size_t oidx = (static_cast<size_t>(tok) * H + h) * 3 + c;
        const float om = omegas_f32[oidx];
        if (om > -0.25f && om < 0.25f) {
            dc_add += grad_omegas[oidx] * w_rotor_p13[(h * 3 + c) * 16 + i];
        }
    }
    dc_add *= scale;
    const size_t cidx = static_cast<size_t>(tok) * d_model + h * d_head + i;
    d_carrier[cidx] = fminf(fmaxf(d_carrier[cidx] + dc_add, -4.0f), 4.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void s3_rotor_omega_proj_bwd_w_kernel(
    const int32_t* __restrict__ saved_normed, // [N_tok, d_model]
    const float* __restrict__ grad_omegas,    // [N_tok, H, 3]
    const float* __restrict__ omegas_f32,     // [N_tok, H, 3]
    float* __restrict__ grad_w_rotor_p13,     // [H, 3, 16]
    int32_t N_tok,
    int32_t d_model,
    int32_t H
) {
    const int hc = static_cast<int>(blockIdx.x);
    if (hc >= H * 3) return;
    const int h = hc / 3;
    const int32_t d_head = d_model / H;

    __shared__ float sm[16][16];
    float local_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) local_acc[i] = 0.0f;

    for (int32_t tok = threadIdx.x; tok < N_tok; tok += blockDim.x) {
        const size_t oidx = static_cast<size_t>(tok) * (H * 3) + hc;
        const float om = omegas_f32[oidx];
        if (om > -0.25f && om < 0.25f) {
            const float go = grad_omegas[oidx];
            const int32_t* x_ptr = saved_normed + static_cast<size_t>(tok) * d_model + h * d_head;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                local_acc[i] += go * (static_cast<float>(x_ptr[i]) * (1.0f / 256.0f));
            }
        }
    }

    // Reduce across 256 threads via 16 warps? Actually 8 warps!
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = local_acc[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFU, v, off);
        }
        if (lane == 0) sm[warp_id][i] = v;
    }
    __syncthreads();

    if (threadIdx.x < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w][threadIdx.x];
        grad_w_rotor_p13[hc * 16 + threadIdx.x] = tot;
    }
}

/// Converts pure-integer Q30 rotor states to float for S^3 rotation & exact BPTT.
extern "C" __global__ __launch_bounds__(256, 4) void s3_q30_to_f32_kernel(
    const int32_t* __restrict__ q_q30,
    float* __restrict__ q_f32,
    int64_t count
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        q_f32[idx] = static_cast<float>(q_q30[idx]) * (1.0f / static_cast<float>(P13_Q30_ONE));
    }
}

// ============================================================================
// CHUNK-PARALLEL SU(2) ROTOR + DECOUPLED 2I QUANTIZER (HIGH-THROUGHPUT SM 8.9)
// ============================================================================

static constexpr int S3_ROT_CHUNK = 64;

/// Chunk-parallel SU(2) Lie Rotor Fwd Pass 1:
/// Computes local Q30 prefix products q_local[b, t, h] within each 64-step chunk (starting at identity)
/// and writes chunk_prod[b, c, h] = q_local[b, t_end - 1, h].
/// Grid: (B, ceil(T / 64), 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 4) void s3_rotor_chunk_fwd_p1_kernel(
    const int32_t* __restrict__ omegas_q15,     // [B, T, H, 3]
    const int32_t* __restrict__ omega_head_q15, // [H]
    const int32_t* __restrict__ j0_q15,         // [3]
    int32_t* __restrict__ q_local_q30,          // [B, T, H, 4]
    int32_t* __restrict__ chunk_prod_q30,       // [B, C, H, 4]
    int32_t B,
    int32_t T,
    int32_t H
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y);
    const int h = threadIdx.x;
    if (b >= B || h >= H) return;

    const int32_t num_chunks = (T + S3_ROT_CHUNK - 1) / S3_ROT_CHUNK;
    if (c >= num_chunks) return;

    const int32_t t0 = c * S3_ROT_CHUNK;
    const int32_t t1 = (t0 + S3_ROT_CHUNK < T) ? (t0 + S3_ROT_CHUNK) : T;
    const int32_t oh = omega_head_q15[h];
    const int32_t jx = j0_q15[0], jy = j0_q15[1], jz = j0_q15[2];

    int32_t q_curr[4] = {P13_Q30_ONE, 0, 0, 0};
    for (int32_t t = t0; t < t1; ++t) {
        const size_t ht = (static_cast<size_t>(b) * T + t) * H + h;
        const int32_t* om = omegas_q15 + ht * 3;
        const int32_t v[3] = {
            om[0] + static_cast<int32_t>((static_cast<int64_t>(oh) * jx) >> 15),
            om[1] + static_cast<int32_t>((static_cast<int64_t>(oh) * jy) >> 15),
            om[2] + static_cast<int32_t>((static_cast<int64_t>(oh) * jz) >> 15)
        };
        int32_t dq[4];
        p13_cayley_s3_q30(v, dq);
        const int64_t a1 = q_curr[0], b1 = q_curr[1], c1 = q_curr[2], d1 = q_curr[3];
        const int64_t a2 = dq[0], b2 = dq[1], c2 = dq[2], d2 = dq[3];
        const int64_t prod[4] = {
            (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30,
            (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30,
            (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30,
            (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30
        };
        p13_isqrt_norm_s3_q30(prod, q_curr);
        q_local_q30[ht * 4] = q_curr[0];
        q_local_q30[ht * 4 + 1] = q_curr[1];
        q_local_q30[ht * 4 + 2] = q_curr[2];
        q_local_q30[ht * 4 + 3] = q_curr[3];
    }
    const size_t cp_off = (static_cast<size_t>(b) * num_chunks + c) * H + h;
    chunk_prod_q30[cp_off * 4] = q_curr[0];
    chunk_prod_q30[cp_off * 4 + 1] = q_curr[1];
    chunk_prod_q30[cp_off * 4 + 2] = q_curr[2];
    chunk_prod_q30[cp_off * 4 + 3] = q_curr[3];
}

/// Chunk-parallel SU(2) Lie Rotor Fwd Pass 2: scans chunk boundaries (only C <= 32 steps!).
/// Also applies active S^1 Kuramoto inter-head coupling at chunk boundaries if coupling_k_q15 != 0.
/// Grid: (B, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 4) void s3_rotor_chunk_fwd_p2_kernel(
    const int32_t* __restrict__ q0_q30,            // [B, H, 4]
    const int32_t* __restrict__ chunk_prod_q30,    // [B, C, H, 4]
    const int32_t* __restrict__ j0_q15,            // [3]
    int32_t coupling_k_q15,
    int32_t* __restrict__ chunk_uncoupled_q30,     // [B, C, H, 4] (pre-coupling q_carry for exact BPTT)
    int32_t* __restrict__ chunk_prefix_q30,        // [B, C, H, 4] (post-coupling chunk entry state)
    int32_t B,
    int32_t num_chunks,
    int32_t H
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int h = threadIdx.x;
    if (b >= B) return;

    const bool active = (h < H);
    const int32_t j0[3] = {j0_q15[0], j0_q15[1], j0_q15[2]};
    int32_t q_carry[4] = {P13_Q30_ONE, 0, 0, 0};
    if (active) {
        const size_t q0_off = (static_cast<size_t>(b) * H + h) * 4;
        q_carry[0] = q0_q30[q0_off];
        q_carry[1] = q0_q30[q0_off + 1];
        q_carry[2] = q0_q30[q0_off + 2];
        q_carry[3] = q0_q30[q0_off + 3];
    }

    for (int32_t c = 0; c < num_chunks; ++c) {
        const size_t cp_off = ((static_cast<size_t>(b) * num_chunks + c) * H + h) * 4;
        if (active) {
            chunk_uncoupled_q30[cp_off] = q_carry[0];
            chunk_uncoupled_q30[cp_off + 1] = q_carry[1];
            chunk_uncoupled_q30[cp_off + 2] = q_carry[2];
            chunk_uncoupled_q30[cp_off + 3] = q_carry[3];
        }

        int32_t q_coupled[4] = {q_carry[0], q_carry[1], q_carry[2], q_carry[3]};
        if (coupling_k_q15 != 0) {
            int32_t fx_h = P13_Q30_ONE, fy_h = 0;
            if (active) p13_hopf_fiber_u1_q30(q_carry, fx_h, fy_h);
            int64_t sin_sum_q30 = 0;
            for (int hp = 0; hp < H; ++hp) {
                const int32_t fx_p = __shfl_sync(0xFFFFFFFFU, fx_h, hp);
                const int32_t fy_p = __shfl_sync(0xFFFFFFFFU, fy_h, hp);
                sin_sum_q30 += (static_cast<int64_t>(fx_h) * fy_p - static_cast<int64_t>(fy_h) * fx_p) >> 30;
            }
            if (active) {
                const int64_t mean_q15 = (sin_sum_q30 / static_cast<int64_t>(H)) >> 15;
                const int32_t coup_h = static_cast<int32_t>((mean_q15 * static_cast<int64_t>(coupling_k_q15)) >> 15);
                const int32_t vk[3] = {
                    static_cast<int32_t>((static_cast<int64_t>(coup_h) * j0[0]) >> 15),
                    static_cast<int32_t>((static_cast<int64_t>(coup_h) * j0[1]) >> 15),
                    static_cast<int32_t>((static_cast<int64_t>(coup_h) * j0[2]) >> 15)
                };
                int32_t dqk[4];
                p13_cayley_s3_q30(vk, dqk);
                const int64_t a1 = q_carry[0], b1 = q_carry[1], c1 = q_carry[2], d1 = q_carry[3];
                const int64_t a2 = dqk[0], b2 = dqk[1], c2 = dqk[2], d2 = dqk[3];
                const int64_t pk[4] = {
                    (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30,
                    (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30,
                    (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30,
                    (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30
                };
                p13_isqrt_norm_s3_q30(pk, q_coupled);
            }
        }

        if (active) {
            chunk_prefix_q30[cp_off] = q_coupled[0];
            chunk_prefix_q30[cp_off + 1] = q_coupled[1];
            chunk_prefix_q30[cp_off + 2] = q_coupled[2];
            chunk_prefix_q30[cp_off + 3] = q_coupled[3];

            const int64_t a1 = q_coupled[0], b1 = q_coupled[1], c1 = q_coupled[2], d1 = q_coupled[3];
            const int64_t a2 = chunk_prod_q30[cp_off], b2 = chunk_prod_q30[cp_off + 1];
            const int64_t c2 = chunk_prod_q30[cp_off + 2], d2 = chunk_prod_q30[cp_off + 3];
            const int64_t prod[4] = {
                (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30,
                (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30,
                (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30,
                (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30
            };
            p13_isqrt_norm_s3_q30(prod, q_carry);
        }
    }
}

/// Chunk-parallel SU(2) Lie Rotor Fwd Pass 3: combines chunk_prefix * q_local -> q_out_q30 & q_out_f32 & quad_out.
/// Grid: (B * num_chunks, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void s3_rotor_chunk_fwd_p3_kernel(
    const int32_t* __restrict__ chunk_prefix_q30, // [B, C, H, 4]
    const int32_t* __restrict__ q_local_q30,      // [B, T, H, 4]
    int32_t* __restrict__ q_out_q30,              // [B, T, H, 4]
    float* __restrict__ q_out_f32,                // [B, T, H, 4]
    uint8_t* __restrict__ quad_out,               // [B, T, H]
    int32_t B,
    int32_t T,
    int32_t H
) {
    const int32_t num_chunks = (T + S3_ROT_CHUNK - 1) / S3_ROT_CHUNK;
    const int32_t bc = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bc / num_chunks;
    const int32_t c = bc - b * num_chunks;
    if (b >= B) return;

    const int32_t t0 = c * S3_ROT_CHUNK;
    const int32_t t1 = (t0 + S3_ROT_CHUNK < T) ? (t0 + S3_ROT_CHUNK) : T;
    const int32_t len = (t1 - t0) * H;
    for (int32_t idx = threadIdx.x; idx < len; idx += blockDim.x) {
        const int32_t dt = idx / H;
        const int32_t h = idx - dt * H;
        const int32_t t = t0 + dt;
        const size_t cp_off = ((static_cast<size_t>(b) * num_chunks + c) * H + h) * 4;
        const size_t ht = (static_cast<size_t>(b) * T + t) * H + h;
        const size_t qoff = ht * 4;

        const int64_t a1 = chunk_prefix_q30[cp_off], b1 = chunk_prefix_q30[cp_off + 1];
        const int64_t c1 = chunk_prefix_q30[cp_off + 2], d1 = chunk_prefix_q30[cp_off + 3];
        const int64_t a2 = q_local_q30[qoff], b2 = q_local_q30[qoff + 1];
        const int64_t c2 = q_local_q30[qoff + 2], d2 = q_local_q30[qoff + 3];
        const int64_t prod[4] = {
            (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30,
            (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30,
            (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30,
            (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30
        };
        int32_t q_out[4];
        p13_isqrt_norm_s3_q30(prod, q_out);

        q_out_q30[qoff] = q_out[0];
        q_out_q30[qoff + 1] = q_out[1];
        q_out_q30[qoff + 2] = q_out[2];
        q_out_q30[qoff + 3] = q_out[3];
        const float inv = 1.0f / static_cast<float>(P13_Q30_ONE);
        q_out_f32[qoff] = static_cast<float>(q_out[0]) * inv;
        q_out_f32[qoff + 1] = static_cast<float>(q_out[1]) * inv;
        q_out_f32[qoff + 2] = static_cast<float>(q_out[2]) * inv;
        q_out_f32[qoff + 3] = static_cast<float>(q_out[3]) * inv;

        int32_t fx = P13_Q30_ONE, fy = 0;
        p13_hopf_fiber_u1_q30(q_out, fx, fy);
        quad_out[ht] = p13_kuramoto_quadrant_2bit(fx, fy);
    }
}

/// Chunk-parallel SU(2) Lie Rotor BPTT Pass 1: computes local chunk boundary carry gradients
/// gc_local[b, c, h, 4] from grad_q_targets within each chunk (starting with gc=0 at t_end).
/// Grid: (B, num_chunks, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 4) void s3_rotor_chunk_bwd_p1_kernel(
    const float* __restrict__ omegas,         // [B, T, H, 3]
    const float* __restrict__ omega_head,     // [H]
    const float* __restrict__ j0,             // [3]
    const float* __restrict__ q_states,       // [B, T, H, 4]
    const float* __restrict__ grad_q_targets, // [B, T, H, 4]
    float* __restrict__ gc_local,             // [B, C, H, 4]
    int32_t B,
    int32_t T,
    int32_t H
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y);
    const int h = threadIdx.x;
    if (b >= B || h >= H) return;

    const int32_t num_chunks = (T + S3_ROT_CHUNK - 1) / S3_ROT_CHUNK;
    if (c >= num_chunks) return;

    const int32_t t0 = c * S3_ROT_CHUNK;
    const int32_t t1 = (t0 + S3_ROT_CHUNK < T) ? (t0 + S3_ROT_CHUNK) : T;
    const double jx = j0[0], jy = j0[1], jz = j0[2];
    const double oh = omega_head[h];

    double gc0 = 0.0, gc1 = 0.0, gc2 = 0.0, gc3 = 0.0;
    for (int32_t t = t1 - 1; t >= t0; --t) {
        const size_t ht = (static_cast<size_t>(b) * T + t) * H + h;
        const size_t q_off = ht * 4;
        const double gq0 = static_cast<double>(grad_q_targets[q_off]) + gc0;
        const double gq1 = static_cast<double>(grad_q_targets[q_off + 1]) + gc1;
        const double gq2 = static_cast<double>(grad_q_targets[q_off + 2]) + gc2;
        const double gq3 = static_cast<double>(grad_q_targets[q_off + 3]) + gc3;

        const double qt0 = q_states[q_off], qt1 = q_states[q_off + 1], qt2 = q_states[q_off + 2], qt3 = q_states[q_off + 3];
        const double v0 = static_cast<double>(omegas[ht * 3]) + oh * jx;
        const double v1 = static_cast<double>(omegas[ht * 3 + 1]) + oh * jy;
        const double v2 = static_cast<double>(omegas[ht * 3 + 2]) + oh * jz;
        const double s = 1.0 + v0 * v0 + v1 * v1 + v2 * v2;
        const double dq0 = (2.0 - s) / s;
        const double dq1 = (2.0 * v0) / s;
        const double dq2 = (2.0 * v1) / s;
        const double dq3 = (2.0 * v2) / s;

        const double dot_gq_qt = gq0 * qt0 + gq1 * qt1 + gq2 * qt2 + gq3 * qt3;
        const double gp0 = gq0 - dot_gq_qt * qt0;
        const double gp1 = gq1 - dot_gq_qt * qt1;
        const double gp2 = gq2 - dot_gq_qt * qt2;
        const double gp3 = gq3 - dot_gq_qt * qt3;

        gc0 = gp0 * dq0 + gp1 * dq1 + gp2 * dq2 + gp3 * dq3;
        gc1 = -gp0 * dq1 + gp1 * dq0 - gp2 * dq3 + gp3 * dq2;
        gc2 = -gp0 * dq2 + gp1 * dq3 + gp2 * dq0 - gp3 * dq1;
        gc3 = -gp0 * dq3 - gp1 * dq2 + gp2 * dq1 + gp3 * dq0;
    }

    const size_t gl_off = ((static_cast<size_t>(b) * num_chunks + c) * H + h) * 4;
    gc_local[gl_off] = static_cast<float>(gc0);
    gc_local[gl_off + 1] = static_cast<float>(gc1);
    gc_local[gl_off + 2] = static_cast<float>(gc2);
    gc_local[gl_off + 3] = static_cast<float>(gc3);
}

/// Chunk-parallel SU(2) Lie Rotor BPTT Pass 2: reverse-scans chunk boundary carries (C <= 32 steps)
/// including exact adjoint through active S^1 Kuramoto inter-head phase coupling when coupling_k != 0.
/// Grid: (B, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 4) void s3_rotor_chunk_bwd_p2_kernel(
    const int32_t* __restrict__ chunk_uncoupled_q30, // [B, C, H, 4]
    const int32_t* __restrict__ chunk_prefix_q30,    // [B, C, H, 4]
    const int32_t* __restrict__ chunk_prod_q30,      // [B, C, H, 4]
    const float* __restrict__ j0_f32,                // [3]
    float coupling_k,
    const float* __restrict__ gc_local,              // [B, C, H, 4]
    float* __restrict__ chunk_g_in,                  // [B, C, H, 4] (incoming carry at t1 of chunk c)
    float* __restrict__ grad_q0,                     // [B, H, 4] (nullable)
    int32_t B,
    int32_t num_chunks,
    int32_t H
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int h = threadIdx.x;
    if (b >= B) return;

    const bool active = (h < H);
    const double inv_q30 = 1.0 / static_cast<double>(P13_Q30_ONE);
    const double ck = static_cast<double>(coupling_k);
    const double jx = j0_f32[0], jy = j0_f32[1], jz = j0_f32[2];
    double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;

    for (int32_t c = num_chunks - 1; c >= 0; --c) {
        const size_t off = ((static_cast<size_t>(b) * num_chunks + c) * H + h) * 4;
        double gt0 = 0.0, gt1 = 0.0, gt2 = 0.0, gt3 = 0.0;
        if (active) {
            chunk_g_in[off] = static_cast<float>(g0);
            chunk_g_in[off + 1] = static_cast<float>(g1);
            chunk_g_in[off + 2] = static_cast<float>(g2);
            chunk_g_in[off + 3] = static_cast<float>(g3);

            const double p0 = static_cast<double>(chunk_prod_q30[off]) * inv_q30;
            const double p1 = static_cast<double>(chunk_prod_q30[off + 1]) * inv_q30;
            const double p2 = static_cast<double>(chunk_prod_q30[off + 2]) * inv_q30;
            const double p3 = static_cast<double>(chunk_prod_q30[off + 3]) * inv_q30;

            const double r0 = g0 * p0 + g1 * p1 + g2 * p2 + g3 * p3;
            const double r1 = -g0 * p1 + g1 * p0 - g2 * p3 + g3 * p2;
            const double r2 = -g0 * p2 + g1 * p3 + g2 * p0 - g3 * p1;
            const double r3 = -g0 * p3 - g1 * p2 + g2 * p1 + g3 * p0;

            const double qs0 = static_cast<double>(chunk_prefix_q30[off]) * inv_q30;
            const double qs1 = static_cast<double>(chunk_prefix_q30[off + 1]) * inv_q30;
            const double qs2 = static_cast<double>(chunk_prefix_q30[off + 2]) * inv_q30;
            const double qs3 = static_cast<double>(chunk_prefix_q30[off + 3]) * inv_q30;
            const double dot_rq = r0 * qs0 + r1 * qs1 + r2 * qs2 + r3 * qs3;

            gt0 = static_cast<double>(gc_local[off]) + (r0 - dot_rq * qs0);
            gt1 = static_cast<double>(gc_local[off + 1]) + (r1 - dot_rq * qs1);
            gt2 = static_cast<double>(gc_local[off + 2]) + (r2 - dot_rq * qs2);
            gt3 = static_cast<double>(gc_local[off + 3]) + (r3 - dot_rq * qs3);
        }

        if (ck != 0.0) {
            double qc0 = 1.0, qc1 = 0.0, qc2 = 0.0, qc3 = 0.0;
            double r_f2 = 0.0, fx = 1.0, fy = 0.0;
            if (active) {
                qc0 = static_cast<double>(chunk_uncoupled_q30[off]) * inv_q30;
                qc1 = static_cast<double>(chunk_uncoupled_q30[off + 1]) * inv_q30;
                qc2 = static_cast<double>(chunk_uncoupled_q30[off + 2]) * inv_q30;
                qc3 = static_cast<double>(chunk_uncoupled_q30[off + 3]) * inv_q30;
                r_f2 = sqrt(qc0 * qc0 + qc1 * qc1);
                if (r_f2 > 1e-7) {
                    fx = qc0 / r_f2;
                    fy = qc1 / r_f2;
                }
            }
            double sum_fx = 0.0, sum_fy = 0.0, sin_sum = 0.0;
            for (int hp = 0; hp < H; ++hp) {
                const double fxp = __shfl_sync(0xFFFFFFFFU, fx, hp);
                const double fyp = __shfl_sync(0xFFFFFFFFU, fy, hp);
                sum_fx += fxp;
                sum_fy += fyp;
                sin_sum += fx * fyp - fy * fxp;
            }
            double g_coup = 0.0;
            double gd0 = 0.0, gd1 = 0.0, gd2 = 0.0, gd3 = 0.0;
            if (active) {
                const double sc = ck / static_cast<double>(H);
                const double coup_h = sc * sin_sum;
                const double v0 = coup_h * jx, v1 = coup_h * jy, v2 = coup_h * jz;
                const double s = 1.0 + v0 * v0 + v1 * v1 + v2 * v2;
                const double dqk0 = (2.0 - s) / s;
                const double dqk1 = (2.0 * v0) / s;
                const double dqk2 = (2.0 * v1) / s;
                const double dqk3 = (2.0 * v2) / s;

                gd0 = gt0 * dqk0 + gt1 * dqk1 + gt2 * dqk2 + gt3 * dqk3;
                gd1 = -gt0 * dqk1 + gt1 * dqk0 - gt2 * dqk3 + gt3 * dqk2;
                gd2 = -gt0 * dqk2 + gt1 * dqk3 + gt2 * dqk0 - gt3 * dqk1;
                gd3 = -gt0 * dqk3 - gt1 * dqk2 + gt2 * dqk1 + gt3 * dqk0;

                const double gdq0 = qc0 * gt0 + qc1 * gt1 + qc2 * gt2 + qc3 * gt3;
                const double gdq1 = qc0 * gt1 - qc1 * gt0 - qc2 * gt3 + qc3 * gt2;
                const double gdq2 = qc0 * gt2 + qc1 * gt3 - qc2 * gt0 - qc3 * gt1;
                const double gdq3 = qc0 * gt3 - qc1 * gt2 + qc2 * gt1 - qc3 * gt0;

                const double inner = gdq0 + gdq1 * v0 + gdq2 * v1 + gdq3 * v2;
                const double inv_s = 1.0 / s;
                const double four_inner_s2 = 4.0 * inner * inv_s * inv_s;
                const double gv0 = 2.0 * gdq1 * inv_s - v0 * four_inner_s2;
                const double gv1 = 2.0 * gdq2 * inv_s - v1 * four_inner_s2;
                const double gv2 = 2.0 * gdq3 * inv_s - v2 * four_inner_s2;
                g_coup = gv0 * jx + gv1 * jy + gv2 * jz;
            }
            double sum_gc_fx = 0.0, sum_gc_fy = 0.0;
            for (int hp = 0; hp < H; ++hp) {
                const double gcp = __shfl_sync(0xFFFFFFFFU, g_coup, hp);
                const double fxp = __shfl_sync(0xFFFFFFFFU, fx, hp);
                const double fyp = __shfl_sync(0xFFFFFFFFU, fy, hp);
                sum_gc_fx += gcp * fxp;
                sum_gc_fy += gcp * fyp;
            }
            if (active) {
                const double sc = ck / static_cast<double>(H);
                const double gfx = sc * (g_coup * sum_fy - sum_gc_fy);
                const double gfy = sc * (-g_coup * sum_fx + sum_gc_fx);
                if (r_f2 > 1e-7) {
                    const double dot_f = gfx * fx + gfy * fy;
                    gd0 += (gfx - dot_f * fx) / r_f2;
                    gd1 += (gfy - dot_f * fy) / r_f2;
                }
                const double dot_tot = gd0 * qc0 + gd1 * qc1 + gd2 * qc2 + gd3 * qc3;
                g0 = gd0 - dot_tot * qc0;
                g1 = gd1 - dot_tot * qc1;
                g2 = gd2 - dot_tot * qc2;
                g3 = gd3 - dot_tot * qc3;
            }
        } else if (active) {
            g0 = gt0;
            g1 = gt1;
            g2 = gt2;
            g3 = gt3;
        }
    }

    if (active && grad_q0 != nullptr) {
        const size_t q0_off = (static_cast<size_t>(b) * H + h) * 4;
        grad_q0[q0_off] = static_cast<float>(g0);
        grad_q0[q0_off + 1] = static_cast<float>(g1);
        grad_q0[q0_off + 2] = static_cast<float>(g2);
        grad_q0[q0_off + 3] = static_cast<float>(g3);
    }
}

/// Chunk-parallel SU(2) Lie Rotor BPTT Pass 3: computes grad_omegas & grad_omega_head across all chunks in parallel.
/// Grid: (B, num_chunks, 1), Block: (32, 1, 1). `grad_omega_head` must be zeroed before launch.
extern "C" __global__ __launch_bounds__(32, 4) void s3_rotor_chunk_bwd_p3_kernel(
    const int32_t* __restrict__ chunk_prefix_q30, // [B, C, H, 4]
    const float* __restrict__ omegas,              // [B, T, H, 3]
    const float* __restrict__ omega_head,          // [H]
    const float* __restrict__ j0,                  // [3]
    const float* __restrict__ q_states,            // [B, T, H, 4]
    const float* __restrict__ grad_q_targets,      // [B, T, H, 4]
    const float* __restrict__ chunk_g_in,          // [B, C, H, 4]
    float* __restrict__ grad_omegas,               // [B, T, H, 3]
    float* __restrict__ grad_omega_head,           // [H]
    int32_t B,
    int32_t T,
    int32_t H
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y);
    const int h = threadIdx.x;
    if (b >= B || h >= H) return;

    const int32_t num_chunks = (T + S3_ROT_CHUNK - 1) / S3_ROT_CHUNK;
    if (c >= num_chunks) return;

    const int32_t t0 = c * S3_ROT_CHUNK;
    const int32_t t1 = (t0 + S3_ROT_CHUNK < T) ? (t0 + S3_ROT_CHUNK) : T;
    const double jx = j0[0], jy = j0[1], jz = j0[2];
    const double oh = omega_head[h];
    const double inv_q30 = 1.0 / static_cast<double>(P13_Q30_ONE);

    const size_t gi_off = ((static_cast<size_t>(b) * num_chunks + c) * H + h) * 4;
    double gc0 = chunk_g_in[gi_off], gc1 = chunk_g_in[gi_off + 1];
    double gc2 = chunk_g_in[gi_off + 2], gc3 = chunk_g_in[gi_off + 3];
    double g_oh = 0.0;

    for (int32_t t = t1 - 1; t >= t0; --t) {
        const size_t ht = (static_cast<size_t>(b) * T + t) * H + h;
        const size_t q_off = ht * 4;
        const double gq0 = static_cast<double>(grad_q_targets[q_off]) + gc0;
        const double gq1 = static_cast<double>(grad_q_targets[q_off + 1]) + gc1;
        const double gq2 = static_cast<double>(grad_q_targets[q_off + 2]) + gc2;
        const double gq3 = static_cast<double>(grad_q_targets[q_off + 3]) + gc3;

        double qp0, qp1, qp2, qp3;
        if (t > t0) {
            const size_t prev_off = (ht - H) * 4;
            qp0 = q_states[prev_off]; qp1 = q_states[prev_off + 1];
            qp2 = q_states[prev_off + 2]; qp3 = q_states[prev_off + 3];
        } else {
            qp0 = static_cast<double>(chunk_prefix_q30[gi_off]) * inv_q30;
            qp1 = static_cast<double>(chunk_prefix_q30[gi_off + 1]) * inv_q30;
            qp2 = static_cast<double>(chunk_prefix_q30[gi_off + 2]) * inv_q30;
            qp3 = static_cast<double>(chunk_prefix_q30[gi_off + 3]) * inv_q30;
        }

        const double v0 = static_cast<double>(omegas[ht * 3]) + oh * jx;
        const double v1 = static_cast<double>(omegas[ht * 3 + 1]) + oh * jy;
        const double v2 = static_cast<double>(omegas[ht * 3 + 2]) + oh * jz;
        const double s = 1.0 + v0 * v0 + v1 * v1 + v2 * v2;
        const double dq0 = (2.0 - s) / s;
        const double dq1 = (2.0 * v0) / s;
        const double dq2 = (2.0 * v1) / s;
        const double dq3 = (2.0 * v2) / s;

        const double qt0 = q_states[q_off], qt1 = q_states[q_off + 1], qt2 = q_states[q_off + 2], qt3 = q_states[q_off + 3];
        const double dot_gq_qt = gq0 * qt0 + gq1 * qt1 + gq2 * qt2 + gq3 * qt3;
        const double gp0 = gq0 - dot_gq_qt * qt0;
        const double gp1 = gq1 - dot_gq_qt * qt1;
        const double gp2 = gq2 - dot_gq_qt * qt2;
        const double gp3 = gq3 - dot_gq_qt * qt3;

        gc0 = gp0 * dq0 + gp1 * dq1 + gp2 * dq2 + gp3 * dq3;
        gc1 = -gp0 * dq1 + gp1 * dq0 - gp2 * dq3 + gp3 * dq2;
        gc2 = -gp0 * dq2 + gp1 * dq3 + gp2 * dq0 - gp3 * dq1;
        gc3 = -gp0 * dq3 - gp1 * dq2 + gp2 * dq1 + gp3 * dq0;

        const double gdq0 = qp0 * gp0 + qp1 * gp1 + qp2 * gp2 + qp3 * gp3;
        const double gdq1 = qp0 * gp1 - qp1 * gp0 - qp2 * gp3 + qp3 * gp2;
        const double gdq2 = qp0 * gp2 + qp1 * gp3 - qp2 * gp0 - qp3 * gp1;
        const double gdq3 = qp0 * gp3 - qp1 * gp2 + qp2 * gp1 - qp3 * gp0;

        const double inner = gdq0 + gdq1 * v0 + gdq2 * v1 + gdq3 * v2;
        const double inv_s = 1.0 / s;
        const double four_inner_s2 = 4.0 * inner * inv_s * inv_s;
        const double gv0 = 2.0 * gdq1 * inv_s - v0 * four_inner_s2;
        const double gv1 = 2.0 * gdq2 * inv_s - v1 * four_inner_s2;
        const double gv2 = 2.0 * gdq3 * inv_s - v2 * four_inner_s2;

        grad_omegas[ht * 3] = static_cast<float>(gv0);
        grad_omegas[ht * 3 + 1] = static_cast<float>(gv1);
        grad_omegas[ht * 3 + 2] = static_cast<float>(gv2);
        g_oh += gv0 * jx + gv1 * jy + gv2 * jz;
    }

    atomicAdd(&grad_omega_head[h], static_cast<float>(g_oh));
}

/// Decoupled 2I quantizer: computes saved_q_idx, saved_q_gain, saved_k_idx, saved_k_gain ONCE per token.
/// Grid: (ceil(N_tok / 8), 1, 1), Block: (256, 1, 1) — 32 threads per token (each thread handles 1 blk of 4 for H=8!).
extern "C" __global__ __launch_bounds__(256, 4) void s3_quantize_qk_2i_kernel(
    const int32_t* __restrict__ saved_normed, // [N_tok, d_model]
    const int32_t* __restrict__ k_proj,       // [N_tok, H*16]
    const float* __restrict__ q_rotor_f32,    // [N_tok*H, 4]
    const float* __restrict__ quats_f32,      // [120, 4]
    const uint8_t* __restrict__ coset_table,  // [30, 4]
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,
    uint8_t* __restrict__ saved_q_idx,        // [N_tok*H, 4]
    uint8_t* __restrict__ saved_k_idx,        // [N_tok*H, 4]
    float* __restrict__ saved_q_gain,         // [N_tok*H, 4]
    float* __restrict__ saved_k_gain,         // [N_tok*H, 4]
    int32_t N_tok,
    int32_t d_model,
    int32_t H
) {
    __shared__ float s_quats[120][4];
    __shared__ uint8_t s_coset[30][4];
    __shared__ uint8_t s_perm[120];

    for (int i = threadIdx.x; i < 480; i += blockDim.x) s_quats[0][i] = quats_f32[i];
    if (threadIdx.x < 120) {
        if (threadIdx.x < 120) s_coset[0][threadIdx.x] = coset_table[threadIdx.x];
        if (null_mode == 2) s_perm[threadIdx.x] = null_perm[threadIdx.x];
    }
    __syncthreads();

    const int32_t total_blks = N_tok * H * 4;
    const int32_t gid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_blks) return;

    const int32_t ht = gid >> 2;
    const int32_t blk = gid & 3;
    const int32_t tok = ht / H;
    const int32_t h = ht - tok * H;
    const int32_t d_head = d_model / H;

    const float rot_q[4] = {
        q_rotor_f32[ht * 4], q_rotor_f32[ht * 4 + 1],
        q_rotor_f32[ht * 4 + 2], q_rotor_f32[ht * 4 + 3]
    };

    const int32_t* q_src = saved_normed + static_cast<size_t>(tok) * d_model + h * d_head + blk * 4;
    const float q_raw[4] = {
        static_cast<float>(q_src[0]) * (1.0f / 256.0f),
        static_cast<float>(q_src[1]) * (1.0f / 256.0f),
        static_cast<float>(q_src[2]) * (1.0f / 256.0f),
        static_cast<float>(q_src[3]) * (1.0f / 256.0f)
    };
    const float qr0 = rot_q[0]*q_raw[0] - rot_q[1]*q_raw[1] - rot_q[2]*q_raw[2] - rot_q[3]*q_raw[3];
    const float qr1 = rot_q[0]*q_raw[1] + rot_q[1]*q_raw[0] + rot_q[2]*q_raw[3] - rot_q[3]*q_raw[2];
    const float qr2 = rot_q[0]*q_raw[2] - rot_q[1]*q_raw[3] + rot_q[2]*q_raw[0] + rot_q[3]*q_raw[1];
    const float qr3 = rot_q[0]*q_raw[3] + rot_q[1]*q_raw[2] - rot_q[2]*q_raw[1] + rot_q[3]*q_raw[0];
    const float rq = sqrtf(qr0*qr0 + qr1*qr1 + qr2*qr2 + qr3*qr3 + 1e-8f);
    const float inv_rq = 1.0f / rq;
    uint8_t iq = p13_quantize_nearest_2i_smem(qr0*inv_rq, qr1*inv_rq, qr2*inv_rq, qr3*inv_rq, s_quats, s_coset);
    if (null_mode == 2) iq = s_perm[iq];
    saved_q_idx[gid] = iq;
    saved_q_gain[gid] = rq;

    const int32_t* k_src = k_proj + static_cast<size_t>(tok) * (H * 16) + h * 16 + blk * 4;
    const float k_raw[4] = {
        static_cast<float>(k_src[0]) * (1.0f / 256.0f),
        static_cast<float>(k_src[1]) * (1.0f / 256.0f),
        static_cast<float>(k_src[2]) * (1.0f / 256.0f),
        static_cast<float>(k_src[3]) * (1.0f / 256.0f)
    };
    const float kr0 = rot_q[0]*k_raw[0] - rot_q[1]*k_raw[1] - rot_q[2]*k_raw[2] - rot_q[3]*k_raw[3];
    const float kr1 = rot_q[0]*k_raw[1] + rot_q[1]*k_raw[0] + rot_q[2]*k_raw[3] - rot_q[3]*k_raw[2];
    const float kr2 = rot_q[0]*k_raw[2] - rot_q[1]*k_raw[3] + rot_q[2]*k_raw[0] + rot_q[3]*k_raw[1];
    const float kr3 = rot_q[0]*k_raw[3] + rot_q[1]*k_raw[2] - rot_q[2]*k_raw[1] + rot_q[3]*k_raw[0];
    const float rk = sqrtf(kr0*kr0 + kr1*kr1 + kr2*kr2 + kr3*kr3 + 1e-8f);
    const float inv_rk = 1.0f / rk;
    uint8_t ik = p13_quantize_nearest_2i_smem(kr0*inv_rk, kr1*inv_rk, kr2*inv_rk, kr3*inv_rk, s_quats, s_coset);
    if (null_mode == 2) ik = s_perm[ik];
    saved_k_idx[gid] = ik;
    saved_k_gain[gid] = rk;
}

__device__ __forceinline__ void p13_qmul_f32(const float r[4], const float x[4], float out[4]) {
    out[0] = r[0] * x[0] - r[1] * x[1] - r[2] * x[2] - r[3] * x[3];
    out[1] = r[0] * x[1] + r[1] * x[0] + r[2] * x[3] - r[3] * x[2];
    out[2] = r[0] * x[2] - r[1] * x[3] + r[2] * x[0] + r[3] * x[1];
    out[3] = r[0] * x[3] + r[1] * x[2] - r[2] * x[1] + r[3] * x[0];
}

/// High-throughput Pillar 3 S^3 9-class spherical harmonic causal window (W=8) forward kernel.
/// Reads pre-quantized 2I (saved_q_idx, saved_k_idx, saved_q_gain, saved_k_gain) from s3_quantize_qk_2i_kernel
/// — ZERO 2I quantizations inside the window loop, 32 tokens/block (8 warps x 4 tokens/warp), 14.4 KB SMEM LUT!
/// Grid: (B * H, ceil(T / 32), 1), Block: (256, 1, 1).
static constexpr int S3_WIN = 8;

extern "C" __global__ __launch_bounds__(256, 2) void s3_native_attn_fwd_kernel(
    const int32_t* __restrict__ v_proj,       // [B*T, d_model]
    const uint8_t* __restrict__ rel_class_lut,// [120, 120]
    const float* __restrict__ chi_f32,        // [9, 9]
    const float* __restrict__ gains,          // [H, 9]
    const float* __restrict__ gate_s3,        // [H]
    int32_t l_max,
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,
    const uint8_t* __restrict__ saved_q_idx,  // [B*T*H, 4]
    const uint8_t* __restrict__ saved_k_idx,  // [B*T*H, 4]
    const float* __restrict__ saved_q_gain,   // [B*T*H, 4]
    const float* __restrict__ saved_k_gain,   // [B*T*H, 4]
    int32_t* __restrict__ carriers,           // [B*T, d_model] (in/out)
    float* __restrict__ saved_attn_meta,      // [B*T*H, S3_WIN + 1]
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t H
) {
    __shared__ uint8_t s_rel_lut[120][120];
    __shared__ float s_c[9];
    __shared__ uint8_t s_perm[9];
    __shared__ float s_w[8][S3_WIN];

    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bh / H;
    const int32_t h = bh - b * H;
    if (b >= B || h >= H) return;

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) s_rel_lut[0][i] = rel_class_lut[i];
    if ((null_mode == 1 || null_mode == 3) && threadIdx.x < 9) s_perm[threadIdx.x] = null_perm[threadIdx.x];
    const int limit = (l_max < 8) ? l_max : 8;
    if (threadIdx.x < 9) {
        float acc = 0.0f;
        for (int ell = 0; ell <= limit; ++ell) {
            acc += gains[h * 9 + ell] * chi_f32[ell * 9 + threadIdx.x];
        }
        s_c[threadIdx.x] = acc;
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t d_head = d_model / H;
    const float g_h = gate_s3[h];
    const int32_t t_base = static_cast<int32_t>(blockIdx.y) * 32 + warp_id * 4;

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
        const int32_t t = t_base + sub;
        if (t >= T) break;

        const size_t tok_q = static_cast<size_t>(b) * T + t;
        const size_t ht_q = tok_q * H + h;

        float s_dt = 0.0f;
        const int dt = lane;
        if (dt < S3_WIN && t - dt >= 0) {
            const size_t ht_k = (tok_q - dt) * H + h;
            float sc = 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint8_t iq = saved_q_idx[ht_q * 4 + blk];
                const uint8_t ik = saved_k_idx[ht_k * 4 + blk];
                uint8_t cls = s_rel_lut[iq][ik];
                if (null_mode == 1 || null_mode == 3) cls = s_perm[cls];
                sc += saved_q_gain[ht_q * 4 + blk] * saved_k_gain[ht_k * 4 + blk] * s_c[cls];
            }
            s_dt = sc;
        }

        float denom = fabsf(s_dt);
        denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 1);
        denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 2);
        denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 4);
        denom = __shfl_sync(0xFFFFFFFFU, denom, 0) + 1.0f;

        if (lane < S3_WIN) {
            saved_attn_meta[ht_q * (S3_WIN + 1) + lane] = s_dt;
            s_w[warp_id][lane] = s_dt / denom;
        } else if (lane == S3_WIN) {
            saved_attn_meta[ht_q * (S3_WIN + 1) + S3_WIN] = denom;
        }
        __syncwarp();

        const int win_lim = (t + 1 < S3_WIN) ? (t + 1) : S3_WIN;
        for (int c = lane; c < d_head; c += 32) {
            float vacc = 0.0f;
            for (int d_off = 0; d_off < win_lim; ++d_off) {
                const size_t tok_k = tok_q - d_off;
                const int32_t v_raw = v_proj[tok_k * d_model + h * d_head + c];
                const float vf = static_cast<float>(p13_clamp_i32(v_raw, -2048, 2048));
                vacc += s_w[warp_id][d_off] * vf;
            }
            const int32_t delta = p13_clamp_i32(static_cast<int64_t>(rintf(vacc * g_h)), -512, 512);
            const size_t cidx = tok_q * d_model + h * d_head + c;
            carriers[cidx] = p13_clamp_i32(static_cast<int64_t>(carriers[cidx]) + delta, -32767, 32767);
        }
    }
}

/// Backward for s3_native_attn_fwd_kernel (32 tokens/block, 8 warps x 4 tokens/warp).
/// Grid: (B * H, ceil(T / 32), 1), Block: (256, 1, 1).
/// Chebyshev U_ell'(x) weighted sum df/dx = sum_{ell=1}^{L_max} g_ell U_ell'(x),
/// zero trig, zero 1/sin(theta) singularity, zero stack/spill bytes.
__device__ __forceinline__ float p13_cheb_u_deriv_sum(float x, const float* s_g, int limit) {
    if (limit <= 0) return 0.0f;
    const float xc = fminf(fmaxf(x, -1.0f), 1.0f);
    float u0 = 1.0f;
    float u1 = 2.0f * xc;
    float du0 = 0.0f;
    float du1 = 2.0f;
    float acc = s_g[1] * du1;
    for (int ell = 2; ell <= limit; ++ell) {
        const float u2 = 2.0f * xc * u1 - u0;
        const float du2 = 2.0f * u1 + 2.0f * xc * du1 - du0;
        acc += s_g[ell] * du2;
        u0 = u1;
        u1 = u2;
        du0 = du1;
        du1 = du2;
    }
    return acc;
}

extern "C" __global__ __launch_bounds__(256, 2) void s3_native_attn_bwd_kernel(
    const int32_t* __restrict__ saved_normed, // [B*T, d_model]
    const int32_t* __restrict__ k_proj,       // [B*T, H*16]
    const int32_t* __restrict__ v_proj,       // [B*T, d_model]
    const float* __restrict__ q_rotor_f32,    // [B*T*H, 4]
    const uint8_t* __restrict__ rel_class_lut,// [120, 120]
    const float* __restrict__ chi_f32,        // [9, 9]
    const float* __restrict__ gains,          // [H, 9]
    const float* __restrict__ gate_s3,        // [H]
    const uint8_t* __restrict__ saved_q_idx,  // [B*T*H, 4]
    const uint8_t* __restrict__ saved_k_idx,  // [B*T*H, 4]
    const float* __restrict__ saved_q_gain,   // [B*T*H, 4]
    const float* __restrict__ saved_k_gain,   // [B*T*H, 4]
    const float* __restrict__ saved_attn_meta,// [B*T*H, S3_WIN + 1]
    const float* __restrict__ d_carrier_in,   // [B*T, d_model]
    float* __restrict__ d_carrier_out,        // [B*T, d_model]
    float* __restrict__ d_k_proj,             // [B*T, H*16]
    float* __restrict__ d_v_proj,             // [B*T, d_model]
    float* __restrict__ grad_q_rotor,         // [B*T*H, 4]
    float* __restrict__ grad_class,           // [H, 9]
    float* __restrict__ grad_gains,           // [H, 9]
    float* __restrict__ grad_gate_s3,         // [H]
    int32_t l_max,
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,
    int32_t grad_route,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t H
) {
    __shared__ uint8_t s_rel_lut[120][120];
    __shared__ float s_c[9];
    __shared__ float s_g[9];
    __shared__ uint8_t s_perm[9];
    __shared__ float s_gc[9];
    __shared__ float s_ggate;
    __shared__ float s_dw[8][S3_WIN];
    __shared__ float s_w[8][S3_WIN];
    __shared__ float s_qraw[8][16];
    __shared__ float s_uq[8][16];
    __shared__ float s_gq_tan[8][16];

    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bh / H;
    const int32_t h = bh - b * H;
    if (b >= B || h >= H) return;

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) s_rel_lut[0][i] = rel_class_lut[i];
    if ((null_mode == 1 || null_mode == 3) && threadIdx.x < 9) s_perm[threadIdx.x] = null_perm[threadIdx.x];
    const int limit = (l_max < 8) ? l_max : 8;
    const float trunk_scale = (grad_route == 1) ? 0.0f : ((grad_route == 2) ? 0.1f : 1.0f);
    if (threadIdx.x < 9) {
        s_g[threadIdx.x] = gains[h * 9 + threadIdx.x];
        float acc = 0.0f;
        for (int ell = 0; ell <= limit; ++ell) {
            acc += gains[h * 9 + ell] * chi_f32[ell * 9 + threadIdx.x];
        }
        s_c[threadIdx.x] = acc;
        s_gc[threadIdx.x] = 0.0f;
    }
    if (threadIdx.x == 0) s_ggate = 0.0f;
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t d_head = d_model / H;
    const float g_h = gate_s3[h];
    const int32_t t_base = static_cast<int32_t>(blockIdx.y) * 32 + warp_id * 4;

    float loc_ggate = 0.0f;

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
        const int32_t t = t_base + sub;
        if (t >= T) break;

        const size_t tok_q = static_cast<size_t>(b) * T + t;
        const size_t ht_q = tok_q * H + h;
        const int win_lim = (t + 1 < S3_WIN) ? (t + 1) : S3_WIN;

        const float rot_q[4] = {
            q_rotor_f32[ht_q * 4], q_rotor_f32[ht_q * 4 + 1],
            q_rotor_f32[ht_q * 4 + 2], q_rotor_f32[ht_q * 4 + 3]
        };
        if (lane < S3_WIN) s_dw[warp_id][lane] = 0.0f;
        if (lane < 16) s_gq_tan[warp_id][lane] = 0.0f;
        if (lane < 4) {
            const int32_t* q_src = saved_normed + tok_q * d_model + h * d_head + lane * 4;
            const float q_in[4] = {
                static_cast<float>(q_src[0]) * (1.0f / 256.0f),
                static_cast<float>(q_src[1]) * (1.0f / 256.0f),
                static_cast<float>(q_src[2]) * (1.0f / 256.0f),
                static_cast<float>(q_src[3]) * (1.0f / 256.0f)
            };
            float qr_rot[4];
            p13_qmul_f32(rot_q, q_in, qr_rot);
            const float inv_rq = 1.0f / saved_q_gain[ht_q * 4 + lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_qraw[warp_id][lane * 4 + j] = q_in[j];
                s_uq[warp_id][lane * 4 + j] = qr_rot[j] * inv_rq;
            }
        }
        __syncwarp();

        const float denom = saved_attn_meta[ht_q * (S3_WIN + 1) + S3_WIN];
        const float inv_den = 1.0f / denom;

        const float s_dt = (lane < win_lim) ? saved_attn_meta[ht_q * (S3_WIN + 1) + lane] : 0.0f;
        const float w_dt = s_dt * inv_den;
        if (lane < win_lim) s_w[warp_id][lane] = w_dt;
        __syncwarp();

        for (int c = lane; c < d_head; c += 32) {
            const float dc_q = d_carrier_in[tok_q * d_model + h * d_head + c];
            const float dc_g = dc_q * g_h;
            for (int d_off = 0; d_off < win_lim; ++d_off) {
                const size_t tok_k = tok_q - d_off;
                const size_t vidx = tok_k * d_model + h * d_head + c;
                const int32_t v_raw = v_proj[vidx];
                const float vf = static_cast<float>(p13_clamp_i32(v_raw, -2048, 2048)) * (1.0f / 256.0f);
                const float w_d = s_w[warp_id][d_off];
                atomicAdd(&s_dw[warp_id][d_off], dc_g * vf);
                loc_ggate += dc_q * w_d * vf;
                if (v_raw >= -2048 && v_raw <= 2048) {
                    atomicAdd(&d_v_proj[vidx], dc_g * w_d);
                }
            }
        }
        __syncwarp();

        const float dw_lane = (lane < win_lim) ? s_dw[warp_id][lane] : 0.0f;
        float dot_dw_w = (lane < win_lim) ? (dw_lane * w_dt) : 0.0f;
        dot_dw_w += __shfl_xor_sync(0xFFFFFFFFU, dot_dw_w, 1);
        dot_dw_w += __shfl_xor_sync(0xFFFFFFFFU, dot_dw_w, 2);
        dot_dw_w += __shfl_xor_sync(0xFFFFFFFFU, dot_dw_w, 4);
        dot_dw_w = __shfl_sync(0xFFFFFFFFU, dot_dw_w, 0);

        const float sgn = (s_dt > 0.0f) ? 1.0f : ((s_dt < 0.0f) ? -1.0f : 0.0f);
        const float ds_lane = (lane < win_lim) ? ((dw_lane - dot_dw_w * sgn) * inv_den) : 0.0f;

        float dr_q0 = 0.0f, dr_q1 = 0.0f, dr_q2 = 0.0f, dr_q3 = 0.0f;
        const int dt = lane;
        if (dt < win_lim) {
            const size_t tok_k = tok_q - dt;
            const size_t ht_k = tok_k * H + h;
            const float rot_k[4] = {
                q_rotor_f32[ht_k * 4], q_rotor_f32[ht_k * 4 + 1],
                q_rotor_f32[ht_k * 4 + 2], q_rotor_f32[ht_k * 4 + 3]
            };
            const int32_t* k_src = k_proj + tok_k * (H * 16) + h * 16;

            float grk0 = 0.0f, grk1 = 0.0f, grk2 = 0.0f, grk3 = 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint8_t iq = saved_q_idx[ht_q * 4 + blk];
                const uint8_t ik = saved_k_idx[ht_k * 4 + blk];
                uint8_t cls = s_rel_lut[iq][ik];
                if (null_mode == 1 || null_mode == 3) cls = s_perm[cls];
                const float rq = saved_q_gain[ht_q * 4 + blk];
                const float rk = saved_k_gain[ht_k * 4 + blk];
                const float c_val = s_c[cls];

                atomicAdd(&s_gc[cls], ds_lane * rq * rk);
                const float drq_term = ds_lane * rk * c_val;
                if (blk == 0) dr_q0 += drq_term;
                else if (blk == 1) dr_q1 += drq_term;
                else if (blk == 2) dr_q2 += drq_term;
                else dr_q3 += drq_term;
                const float drk = ds_lane * rq * c_val;

                const float k_raw[4] = {
                    static_cast<float>(k_src[blk * 4]) * (1.0f / 256.0f),
                    static_cast<float>(k_src[blk * 4 + 1]) * (1.0f / 256.0f),
                    static_cast<float>(k_src[blk * 4 + 2]) * (1.0f / 256.0f),
                    static_cast<float>(k_src[blk * 4 + 3]) * (1.0f / 256.0f)
                };
                float kr[4];
                p13_qmul_f32(rot_k, k_raw, kr);
                const float inv_rk = 1.0f / rk;
                const float uk[4] = {kr[0] * inv_rk, kr[1] * inv_rk, kr[2] * inv_rk, kr[3] * inv_rk};
                const float uq0 = s_uq[warp_id][blk * 4 + 0];
                const float uq1 = s_uq[warp_id][blk * 4 + 1];
                const float uq2 = s_uq[warp_id][blk * 4 + 2];
                const float uq3 = s_uq[warp_id][blk * 4 + 3];
                const float x = uq0 * uk[0] + uq1 * uk[1] + uq2 * uk[2] + uq3 * uk[3];
                const float df_dx = (null_mode != 1) ? p13_cheb_u_deriv_sum(x, s_g, limit) : 0.0f;

                const float sk_tan = ds_lane * rq * df_dx;
                const float gkr[4] = {
                    drk * uk[0] + sk_tan * (uq0 - x * uk[0]),
                    drk * uk[1] + sk_tan * (uq1 - x * uk[1]),
                    drk * uk[2] + sk_tan * (uq2 - x * uk[2]),
                    drk * uk[3] + sk_tan * (uq3 - x * uk[3])
                };
                if (trunk_scale != 0.0f) {
                    const float conj_rk[4] = {rot_k[0], -rot_k[1], -rot_k[2], -rot_k[3]};
                    float gk_raw[4];
                    p13_qmul_f32(conj_rk, gkr, gk_raw);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        atomicAdd(&d_k_proj[tok_k * (H * 16) + h * 16 + blk * 4 + j], gk_raw[j] * trunk_scale);
                    }
                }
                const float conj_k[4] = {k_raw[0], -k_raw[1], -k_raw[2], -k_raw[3]};
                float grk[4];
                p13_qmul_f32(gkr, conj_k, grk);
                grk0 += grk[0]; grk1 += grk[1]; grk2 += grk[2]; grk3 += grk[3];

                if (df_dx != 0.0f) {
                    const float sq_tan = ds_lane * rk * df_dx;
                    atomicAdd(&s_gq_tan[warp_id][blk * 4 + 0], sq_tan * (uk[0] - x * uq0));
                    atomicAdd(&s_gq_tan[warp_id][blk * 4 + 1], sq_tan * (uk[1] - x * uq1));
                    atomicAdd(&s_gq_tan[warp_id][blk * 4 + 2], sq_tan * (uk[2] - x * uq2));
                    atomicAdd(&s_gq_tan[warp_id][blk * 4 + 3], sq_tan * (uk[3] - x * uq3));
                }
            }
            atomicAdd(&grad_q_rotor[ht_k * 4], grk0);
            atomicAdd(&grad_q_rotor[ht_k * 4 + 1], grk1);
            atomicAdd(&grad_q_rotor[ht_k * 4 + 2], grk2);
            atomicAdd(&grad_q_rotor[ht_k * 4 + 3], grk3);
        }
        __syncwarp();

        const float dr_q_arr[4] = {dr_q0, dr_q1, dr_q2, dr_q3};
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            float drq = dr_q_arr[blk];
            drq += __shfl_xor_sync(0xFFFFFFFFU, drq, 1);
            drq += __shfl_xor_sync(0xFFFFFFFFU, drq, 2);
            drq += __shfl_xor_sync(0xFFFFFFFFU, drq, 4);
            if (lane == 0) {
                const float gqr[4] = {
                    drq * s_uq[warp_id][blk * 4 + 0] + s_gq_tan[warp_id][blk * 4 + 0],
                    drq * s_uq[warp_id][blk * 4 + 1] + s_gq_tan[warp_id][blk * 4 + 1],
                    drq * s_uq[warp_id][blk * 4 + 2] + s_gq_tan[warp_id][blk * 4 + 2],
                    drq * s_uq[warp_id][blk * 4 + 3] + s_gq_tan[warp_id][blk * 4 + 3]
                };
                if (gqr[0] != 0.0f || gqr[1] != 0.0f || gqr[2] != 0.0f || gqr[3] != 0.0f) {
                    if (trunk_scale != 0.0f) {
                        const float conj_rq[4] = {rot_q[0], -rot_q[1], -rot_q[2], -rot_q[3]};
                        float gq_raw[4];
                        p13_qmul_f32(conj_rq, gqr, gq_raw);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            atomicAdd(&d_carrier_out[tok_q * d_model + h * d_head + blk * 4 + j], gq_raw[j] * trunk_scale);
                        }
                    }
                    const float conj_q[4] = {
                        s_qraw[warp_id][blk * 4 + 0], -s_qraw[warp_id][blk * 4 + 1],
                        -s_qraw[warp_id][blk * 4 + 2], -s_qraw[warp_id][blk * 4 + 3]
                    };
                    float grq[4];
                    p13_qmul_f32(gqr, conj_q, grq);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        atomicAdd(&grad_q_rotor[ht_q * 4 + j], grq[j]);
                    }
                }
            }
        }
    }

    {
        float v = loc_ggate;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFU, v, off);
        if (lane == 0 && v != 0.0f) atomicAdd(&s_ggate, v);
    }
    __syncthreads();

    if (threadIdx.x < 9) {
        const float gc_m = s_gc[threadIdx.x];
        if (gc_m != 0.0f) atomicAdd(&grad_class[h * 9 + threadIdx.x], gc_m);
        if (static_cast<int>(threadIdx.x) <= limit) {
            float gg = 0.0f;
            for (int m = 0; m < 9; ++m) gg += chi_f32[threadIdx.x * 9 + m] * s_gc[m];
            if (gg != 0.0f) atomicAdd(&grad_gains[h * 9 + threadIdx.x], gg);
        }
    }
    if (threadIdx.x == 0 && s_ggate != 0.0f) {
        atomicAdd(&grad_gate_s3[h], s_ggate);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void p13_add_f32_clamped_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t count
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = fminf(fmaxf(dst[idx] + src[idx], -4.0f), 4.0f);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void p13_adamw_f32_kernel(
    float* __restrict__ w,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ grad,
    int32_t count,
    float lr,
    float inv_tok,
    float wd,
    float bc1_inv,
    float bc2_inv,
    float clamp_abs
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float g = grad[idx] * inv_tok;
    const float m_new = 0.9f * m[idx] + 0.1f * g;
    const float v_new = 0.999f * v[idx] + 0.001f * g * g;
    m[idx] = m_new;
    v[idx] = v_new;
    const float m_hat = m_new * bc1_inv;
    const float v_hat = v_new * bc2_inv;
    const float upd = (m_hat / (sqrtf(v_hat) + 1e-8f)) + wd * w[idx];
    w[idx] = fminf(fmaxf(w[idx] - lr * upd, -clamp_abs), clamp_abs);
}

// ============================================================================
// Group 4: Pillar 3 Primary Operator (W=64, 0 HBM meta, dedicated Q_s3/K_s3)
// ============================================================================
static constexpr int S3_PRI_WIN = 64;
static constexpr float S3_PRI_Q_SCALE = 4.0f;

/// Quantizes dedicated Q_s3 = q_proj[8 + h*4 .. +4] and K_s3 = q_proj[40 + h*4 .. +4]
/// (rotated by SU(2) x S^1 Lie rotor) onto nearest 2I element + positive radial gain.
/// Grid: (ceil(N_tok * H / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void s3_primary_quantize_qk_2i_kernel(
    const int32_t* __restrict__ q_proj,      // [N_tok, qk_dim]
    const float* __restrict__ q_rotor_f32,   // [N_tok * H, 4]
    const float* __restrict__ quats_2i,      // [120, 4]
    const uint8_t* __restrict__ coset_table, // [30, 4]
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,   // [120]
    uint8_t* __restrict__ saved_q_idx,       // [N_tok * H]
    uint8_t* __restrict__ saved_k_idx,       // [N_tok * H]
    float* __restrict__ saved_q_gain,        // [N_tok * H]
    float* __restrict__ saved_k_gain,        // [N_tok * H]
    int32_t N_tok,
    int32_t qk_dim,
    int32_t H
) {
    __shared__ float s_quats[120][4];
    __shared__ uint8_t s_coset[30][4];
    __shared__ uint8_t s_perm[120];

    for (int i = threadIdx.x; i < 480; i += blockDim.x) s_quats[0][i] = quats_2i[i];
    for (int i = threadIdx.x; i < 120; i += blockDim.x) {
        s_coset[0][i] = coset_table[i];
        if (null_mode == 2) s_perm[i] = null_perm[i];
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N_tok) * H;
    if (gid >= total) return;

    const size_t tok = gid / H;
    const int32_t h = static_cast<int32_t>(gid - tok * H);
    const float rot_q[4] = {
        q_rotor_f32[gid * 4], q_rotor_f32[gid * 4 + 1],
        q_rotor_f32[gid * 4 + 2], q_rotor_f32[gid * 4 + 3]
    };

    const int32_t* q_src = q_proj + tok * static_cast<size_t>(qk_dim) + 8 + h * 4;
    const float q_raw[4] = {
        static_cast<float>(q_src[0]) * (S3_PRI_Q_SCALE / 256.0f),
        static_cast<float>(q_src[1]) * (S3_PRI_Q_SCALE / 256.0f),
        static_cast<float>(q_src[2]) * (S3_PRI_Q_SCALE / 256.0f),
        static_cast<float>(q_src[3]) * (S3_PRI_Q_SCALE / 256.0f)
    };
    float qr[4];
    p13_qmul_f32(rot_q, q_raw, qr);
    const float rq = sqrtf(qr[0] * qr[0] + qr[1] * qr[1] + qr[2] * qr[2] + qr[3] * qr[3] + 1e-8f);
    const float inv_rq = 1.0f / rq;
    uint8_t iq = p13_quantize_nearest_2i_smem(qr[0] * inv_rq, qr[1] * inv_rq, qr[2] * inv_rq, qr[3] * inv_rq, s_quats, s_coset);
    if (null_mode == 2) iq = s_perm[iq];
    saved_q_idx[gid] = iq;
    saved_q_gain[gid] = rq;

    const int32_t* k_src = q_proj + tok * static_cast<size_t>(qk_dim) + (8 + 4 * H) + h * 4;
    const float k_raw[4] = {
        static_cast<float>(k_src[0]) * (S3_PRI_Q_SCALE / 256.0f),
        static_cast<float>(k_src[1]) * (S3_PRI_Q_SCALE / 256.0f),
        static_cast<float>(k_src[2]) * (S3_PRI_Q_SCALE / 256.0f),
        static_cast<float>(k_src[3]) * (S3_PRI_Q_SCALE / 256.0f)
    };
    float kr[4];
    p13_qmul_f32(rot_q, k_raw, kr);
    const float rk = sqrtf(kr[0] * kr[0] + kr[1] * kr[1] + kr[2] * kr[2] + kr[3] * kr[3] + 1e-8f);
    const float inv_rk = 1.0f / rk;
    uint8_t ik = p13_quantize_nearest_2i_smem(kr[0] * inv_rk, kr[1] * inv_rk, kr[2] * inv_rk, kr[3] * inv_rk, s_quats, s_coset);
    if (null_mode == 2) ik = s_perm[ik];
    saved_k_idx[gid] = ik;
    saved_k_gain[gid] = rk;
}

/// Primary Pillar 3 S^3 9-class spherical harmonic causal W=64 forward kernel.
/// Strictly causal dt = 1..64, cubic rational p^3 / (sum p^3 + 0.25), ZERO saved_attn_meta HBM traffic.
/// Grid: (B * H, ceil(T / 8), 1), Block: (256, 1, 1) (8 warps, 1 token per warp).
extern "C" __global__ __launch_bounds__(256, 2) void s3_primary_attn_fwd_kernel(
    const int32_t* __restrict__ v_proj,       // [B*T, d_model]
    const uint8_t* __restrict__ rel_class_lut,// [120, 120]
    const float* __restrict__ chi_f32,        // [9, 9]
    const float* __restrict__ gains,          // [H, 9]
    const float* __restrict__ gate_s3,        // [H]
    int32_t l_max,
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,
    const uint8_t* __restrict__ saved_q_idx,  // [B*T*H]
    const uint8_t* __restrict__ saved_k_idx,  // [B*T*H]
    const float* __restrict__ saved_q_gain,   // [B*T*H]
    const float* __restrict__ saved_k_gain,   // [B*T*H]
    int32_t* __restrict__ carriers,           // [B*T, d_model] (in/out)
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t H
) {
    __shared__ uint8_t s_rel_lut[120][120];
    __shared__ float s_c[9];
    __shared__ uint8_t s_perm[9];
    __shared__ float s_w[8][S3_PRI_WIN];

    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bh / H;
    const int32_t h = bh - b * H;
    if (b >= B || h >= H) return;

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) s_rel_lut[0][i] = rel_class_lut[i];
    if ((null_mode == 1 || null_mode == 3) && threadIdx.x < 9) s_perm[threadIdx.x] = null_perm[threadIdx.x];
    const int limit = (l_max < 8) ? l_max : 8;
    if (threadIdx.x < 9) {
        float acc = 0.0f;
        for (int ell = 0; ell <= limit; ++ell) {
            acc += gains[h * 9 + ell] * chi_f32[ell * 9 + threadIdx.x];
        }
        s_c[threadIdx.x] = acc;
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.y) * 8 + warp_id;
    if (t >= T || t <= 0) return;

    const int32_t d_head = d_model / H;
    const float g_h = gate_s3[h];
    const size_t tok_q = static_cast<size_t>(b) * T + t;
    const size_t ht_q = tok_q * H + h;
    const uint8_t iq = saved_q_idx[ht_q];
    const float rq = saved_q_gain[ht_q];

    const int dt0 = lane + 1;
    float a0 = 0.0f;
    if (dt0 <= t) {
        const size_t ht_k = (tok_q - dt0) * H + h;
        uint8_t cls = s_rel_lut[iq][saved_k_idx[ht_k]];
        if (null_mode == 1 || null_mode == 3) cls = s_perm[cls];
        const float s = rq * saved_k_gain[ht_k] * s_c[cls];
        const float p = fminf(fmaxf(s, 0.0f), 4.0f);
        a0 = p * p * p;
    }

    const int dt1 = lane + 33;
    float a1 = 0.0f;
    if (dt1 <= t) {
        const size_t ht_k = (tok_q - dt1) * H + h;
        uint8_t cls = s_rel_lut[iq][saved_k_idx[ht_k]];
        if (null_mode == 1 || null_mode == 3) cls = s_perm[cls];
        const float s = rq * saved_k_gain[ht_k] * s_c[cls];
        const float p = fminf(fmaxf(s, 0.0f), 4.0f);
        a1 = p * p * p;
    }

    float denom = a0 + a1;
    denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 16);
    denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 8);
    denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 4);
    denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 2);
    denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 1);
    const float inv_den = 1.0f / (denom + 0.25f);

    s_w[warp_id][lane] = a0 * inv_den;
    s_w[warp_id][lane + 32] = a1 * inv_den;
    __syncwarp();

    const int win_lim = (t < S3_PRI_WIN) ? t : S3_PRI_WIN;
    for (int c = lane; c < d_head; c += 32) {
        float vacc = 0.0f;
        for (int d_off = 0; d_off < win_lim; ++d_off) {
            const size_t tok_k = tok_q - (d_off + 1);
            const int32_t v_raw = v_proj[tok_k * d_model + h * d_head + c];
            const float vf = static_cast<float>(p13_clamp_i32(v_raw, -2048, 2048));
            vacc += s_w[warp_id][d_off] * vf;
        }
        const int32_t delta = p13_clamp_i32(static_cast<int64_t>(rintf(vacc * g_h)), -512, 512);
        const size_t cidx = tok_q * d_model + h * d_head + c;
        carriers[cidx] = p13_clamp_i32(static_cast<int64_t>(carriers[cidx]) + delta, -32767, 32767);
    }
}

/// Primary Pillar 3 W=64 backward kernel (recomputes w on the fly, zero saved_attn_meta,
/// writes dedicated d_q_proj[8..71], d_v_proj, grad_q_rotor, grad_class, grad_gains, grad_gate_s3).
/// Grid: (B * H, ceil(T / 8), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void s3_primary_attn_bwd_kernel(
    const int32_t* __restrict__ q_proj,       // [B*T, qk_dim]
    const int32_t* __restrict__ v_proj,       // [B*T, d_model]
    const float* __restrict__ q_rotor_f32,    // [B*T*H, 4]
    const uint8_t* __restrict__ rel_class_lut,// [120, 120]
    const float* __restrict__ chi_f32,        // [9, 9]
    const float* __restrict__ gains,          // [H, 9]
    const float* __restrict__ gate_s3,        // [H]
    const uint8_t* __restrict__ saved_q_idx,  // [B*T*H]
    const uint8_t* __restrict__ saved_k_idx,  // [B*T*H]
    const float* __restrict__ saved_q_gain,   // [B*T*H]
    const float* __restrict__ saved_k_gain,   // [B*T*H]
    const float* __restrict__ d_carrier_in,   // [B*T, d_model]
    float* __restrict__ d_q_proj,             // [B*T, qk_dim] (in/out)
    float* __restrict__ d_v_proj,             // [B*T, d_model] (in/out)
    float* __restrict__ grad_q_rotor,         // [B*T*H, 4] (in/out)
    float* __restrict__ grad_class,           // [H, 9] (in/out)
    float* __restrict__ grad_gains,           // [H, 9] (in/out)
    float* __restrict__ grad_gate_s3,         // [H] (in/out)
    int32_t l_max,
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t qk_dim,
    int32_t H
) {
    __shared__ uint8_t s_rel_lut[120][120];
    __shared__ float s_c[9];
    __shared__ float s_g[9];
    __shared__ uint8_t s_perm[9];
    __shared__ float s_gc[9];
    __shared__ float s_ggate;
    __shared__ float s_w[8][S3_PRI_WIN];
    __shared__ float s_dw[8][S3_PRI_WIN];

    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bh / H;
    const int32_t h = bh - b * H;
    if (b >= B || h >= H) return;

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) s_rel_lut[0][i] = rel_class_lut[i];
    if ((null_mode == 1 || null_mode == 3) && threadIdx.x < 9) s_perm[threadIdx.x] = null_perm[threadIdx.x];
    const int limit = (l_max < 8) ? l_max : 8;
    if (threadIdx.x < 9) {
        s_g[threadIdx.x] = gains[h * 9 + threadIdx.x];
        float acc = 0.0f;
        for (int ell = 0; ell <= limit; ++ell) {
            acc += gains[h * 9 + ell] * chi_f32[ell * 9 + threadIdx.x];
        }
        s_c[threadIdx.x] = acc;
        s_gc[threadIdx.x] = 0.0f;
    }
    if (threadIdx.x == 0) s_ggate = 0.0f;
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t d_head = d_model / H;
    const float g_h = gate_s3[h];
    const int32_t t = static_cast<int32_t>(blockIdx.y) * 8 + warp_id;

    float loc_ggate = 0.0f;

    if (t > 0 && t < T) {
        const size_t tok_q = static_cast<size_t>(b) * T + t;
        const size_t ht_q = tok_q * H + h;
        const int win_lim = (t < S3_PRI_WIN) ? t : S3_PRI_WIN;

        const uint8_t iq = saved_q_idx[ht_q];
        const float rq = saved_q_gain[ht_q];
        const float rot_q[4] = {
            q_rotor_f32[ht_q * 4], q_rotor_f32[ht_q * 4 + 1],
            q_rotor_f32[ht_q * 4 + 2], q_rotor_f32[ht_q * 4 + 3]
        };
        const int32_t* q_src = q_proj + tok_q * static_cast<size_t>(qk_dim) + 8 + h * 4;
        const float q_raw[4] = {
            static_cast<float>(q_src[0]) * (S3_PRI_Q_SCALE / 256.0f),
            static_cast<float>(q_src[1]) * (S3_PRI_Q_SCALE / 256.0f),
            static_cast<float>(q_src[2]) * (S3_PRI_Q_SCALE / 256.0f),
            static_cast<float>(q_src[3]) * (S3_PRI_Q_SCALE / 256.0f)
        };
        float qr[4];
        p13_qmul_f32(rot_q, q_raw, qr);
        const float inv_rq = 1.0f / rq;
        const float uq[4] = {qr[0] * inv_rq, qr[1] * inv_rq, qr[2] * inv_rq, qr[3] * inv_rq};

        float s0 = 0.0f, p0 = 0.0f, a0 = 0.0f;
        uint8_t cls0 = 0;
        const int dt0 = lane + 1;
        if (dt0 <= t) {
            const size_t ht_k = (tok_q - dt0) * H + h;
            cls0 = s_rel_lut[iq][saved_k_idx[ht_k]];
            if (null_mode == 1 || null_mode == 3) cls0 = s_perm[cls0];
            s0 = rq * saved_k_gain[ht_k] * s_c[cls0];
            p0 = fminf(fmaxf(s0, 0.0f), 4.0f);
            a0 = p0 * p0 * p0;
        }

        float s1 = 0.0f, p1 = 0.0f, a1 = 0.0f;
        uint8_t cls1 = 0;
        const int dt1 = lane + 33;
        if (dt1 <= t) {
            const size_t ht_k = (tok_q - dt1) * H + h;
            cls1 = s_rel_lut[iq][saved_k_idx[ht_k]];
            if (null_mode == 1 || null_mode == 3) cls1 = s_perm[cls1];
            s1 = rq * saved_k_gain[ht_k] * s_c[cls1];
            p1 = fminf(fmaxf(s1, 0.0f), 4.0f);
            a1 = p1 * p1 * p1;
        }

        float denom = a0 + a1;
        denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 16);
        denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 8);
        denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 4);
        denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 2);
        denom += __shfl_xor_sync(0xFFFFFFFFU, denom, 1);
        const float inv_den = 1.0f / (denom + 0.25f);
        const float w0 = a0 * inv_den;
        const float w1 = a1 * inv_den;
        s_w[warp_id][lane] = w0;
        s_w[warp_id][lane + 32] = w1;
        __syncwarp();

        for (int c_base = 0; c_base < d_head; c_base += 32) {
            const int c = c_base + lane;
            const bool c_valid = (c < d_head);
            const float dc_q = c_valid ? d_carrier_in[tok_q * d_model + h * d_head + c] : 0.0f;
            const float dc_g = dc_q * g_h;
            for (int d_off = 0; d_off < win_lim; ++d_off) {
                const float w_d = s_w[warp_id][d_off];
                const size_t vidx = (tok_q - (d_off + 1)) * d_model + h * d_head + c;
                const int32_t v_raw = c_valid ? v_proj[vidx] : 0;
                const float vf = c_valid
                    ? (static_cast<float>(p13_clamp_i32(v_raw, -2048, 2048)) * (1.0f / 256.0f))
                    : 0.0f;
                float prod = dc_g * vf;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    prod += __shfl_down_sync(0xFFFFFFFFU, prod, off);
                }
                if (lane == 0) {
                    s_dw[warp_id][d_off] = (c_base == 0) ? prod : (s_dw[warp_id][d_off] + prod);
                }
                if (c_valid) {
                    loc_ggate += w_d * dc_q * vf;
                    if (v_raw >= -2048 && v_raw <= 2048) {
                        atomicAdd(&d_v_proj[vidx], dc_g * w_d);
                    }
                }
            }
        }
        __syncwarp();

        const float dw0 = (dt0 <= t) ? s_dw[warp_id][lane] : 0.0f;
        const float dw1 = (dt1 <= t) ? s_dw[warp_id][lane + 32] : 0.0f;
        float dot_dw_w = dw0 * w0 + dw1 * w1;
        dot_dw_w += __shfl_xor_sync(0xFFFFFFFFU, dot_dw_w, 16);
        dot_dw_w += __shfl_xor_sync(0xFFFFFFFFU, dot_dw_w, 8);
        dot_dw_w += __shfl_xor_sync(0xFFFFFFFFU, dot_dw_w, 4);
        dot_dw_w += __shfl_xor_sync(0xFFFFFFFFU, dot_dw_w, 2);
        dot_dw_w += __shfl_xor_sync(0xFFFFFFFFU, dot_dw_w, 1);

        float drq_acc = 0.0f;
        float gq_tan0 = 0.0f, gq_tan1 = 0.0f, gq_tan2 = 0.0f, gq_tan3 = 0.0f;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int dt = (pass == 0) ? dt0 : dt1;
            const float s = (pass == 0) ? s0 : s1;
            const float p = (pass == 0) ? p0 : p1;
            const float dw = (pass == 0) ? dw0 : dw1;
            const uint8_t cls = (pass == 0) ? cls0 : cls1;
            if (dt <= t && s > 0.0f && s < 4.0f) {
                const float ds = (dw - dot_dw_w) * inv_den * (3.0f * p * p);
                if (ds != 0.0f) {
                    const size_t tok_k = tok_q - dt;
                    const size_t ht_k = tok_k * H + h;
                    const float rk = saved_k_gain[ht_k];
                    const float c_val = s_c[cls];

                    atomicAdd(&s_gc[cls], ds * rq * rk);
                    drq_acc += ds * rk * c_val;
                    const float drk = ds * rq * c_val;

                    const float rot_k[4] = {
                        q_rotor_f32[ht_k * 4], q_rotor_f32[ht_k * 4 + 1],
                        q_rotor_f32[ht_k * 4 + 2], q_rotor_f32[ht_k * 4 + 3]
                    };
                    const int32_t* k_src = q_proj + tok_k * static_cast<size_t>(qk_dim) + (8 + 4 * H) + h * 4;
                    const float k_raw[4] = {
                        static_cast<float>(k_src[0]) * (S3_PRI_Q_SCALE / 256.0f),
                        static_cast<float>(k_src[1]) * (S3_PRI_Q_SCALE / 256.0f),
                        static_cast<float>(k_src[2]) * (S3_PRI_Q_SCALE / 256.0f),
                        static_cast<float>(k_src[3]) * (S3_PRI_Q_SCALE / 256.0f)
                    };
                    float kr[4];
                    p13_qmul_f32(rot_k, k_raw, kr);
                    const float inv_rk = 1.0f / rk;
                    const float uk[4] = {kr[0] * inv_rk, kr[1] * inv_rk, kr[2] * inv_rk, kr[3] * inv_rk};
                    const float x = uq[0] * uk[0] + uq[1] * uk[1] + uq[2] * uk[2] + uq[3] * uk[3];
                    const float df_dx = (null_mode != 1) ? p13_cheb_u_deriv_sum(x, s_g, limit) : 0.0f;

                    const float sk_tan = ds * rq * df_dx;
                    const float gkr[4] = {
                        drk * uk[0] + sk_tan * (uq[0] - x * uk[0]),
                        drk * uk[1] + sk_tan * (uq[1] - x * uk[1]),
                        drk * uk[2] + sk_tan * (uq[2] - x * uk[2]),
                        drk * uk[3] + sk_tan * (uq[3] - x * uk[3])
                    };
                    const float conj_rk[4] = {rot_k[0], -rot_k[1], -rot_k[2], -rot_k[3]};
                    float gk_raw[4];
                    p13_qmul_f32(conj_rk, gkr, gk_raw);
                    float* dk_dst = d_q_proj + tok_k * static_cast<size_t>(qk_dim) + (8 + 4 * H) + h * 4;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        atomicAdd(&dk_dst[j], gk_raw[j] * S3_PRI_Q_SCALE);
                    }
                    const float conj_k[4] = {k_raw[0], -k_raw[1], -k_raw[2], -k_raw[3]};
                    float grk[4];
                    p13_qmul_f32(gkr, conj_k, grk);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        atomicAdd(&grad_q_rotor[ht_k * 4 + j], grk[j]);
                    }

                    if (df_dx != 0.0f) {
                        const float sq_tan = ds * rk * df_dx;
                        gq_tan0 += sq_tan * (uk[0] - x * uq[0]);
                        gq_tan1 += sq_tan * (uk[1] - x * uq[1]);
                        gq_tan2 += sq_tan * (uk[2] - x * uq[2]);
                        gq_tan3 += sq_tan * (uk[3] - x * uq[3]);
                    }
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            drq_acc += __shfl_down_sync(0xFFFFFFFFU, drq_acc, off);
            gq_tan0 += __shfl_down_sync(0xFFFFFFFFU, gq_tan0, off);
            gq_tan1 += __shfl_down_sync(0xFFFFFFFFU, gq_tan1, off);
            gq_tan2 += __shfl_down_sync(0xFFFFFFFFU, gq_tan2, off);
            gq_tan3 += __shfl_down_sync(0xFFFFFFFFU, gq_tan3, off);
        }
        if (lane == 0) {
            const float gqr[4] = {
                drq_acc * uq[0] + gq_tan0,
                drq_acc * uq[1] + gq_tan1,
                drq_acc * uq[2] + gq_tan2,
                drq_acc * uq[3] + gq_tan3
            };
            if (gqr[0] != 0.0f || gqr[1] != 0.0f || gqr[2] != 0.0f || gqr[3] != 0.0f) {
                const float conj_rq[4] = {rot_q[0], -rot_q[1], -rot_q[2], -rot_q[3]};
                float gq_raw[4];
                p13_qmul_f32(conj_rq, gqr, gq_raw);
                float* dq_dst = d_q_proj + tok_q * static_cast<size_t>(qk_dim) + 8 + h * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    atomicAdd(&dq_dst[j], gq_raw[j] * S3_PRI_Q_SCALE);
                }
                const float conj_q[4] = {q_raw[0], -q_raw[1], -q_raw[2], -q_raw[3]};
                float grq[4];
                p13_qmul_f32(gqr, conj_q, grq);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    atomicAdd(&grad_q_rotor[ht_q * 4 + j], grq[j]);
                }
            }
        }
    }

    {
        float v = loc_ggate;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFU, v, off);
        if (lane == 0 && v != 0.0f) atomicAdd(&s_ggate, v);
    }
    __syncthreads();

    if (threadIdx.x < 9) {
        const float gc_m = s_gc[threadIdx.x];
        if (gc_m != 0.0f) atomicAdd(&grad_class[h * 9 + threadIdx.x], gc_m);
        if (static_cast<int>(threadIdx.x) <= limit) {
            float gg = 0.0f;
            for (int m = 0; m < 9; ++m) gg += chi_f32[threadIdx.x * 9 + m] * s_gc[m];
            if (gg != 0.0f) atomicAdd(&grad_gains[h * 9 + threadIdx.x], gg);
        }
    }
    if (threadIdx.x == 0 && s_ggate != 0.0f) {
        atomicAdd(&grad_gate_s3[h], s_ggate);
    }
}

// ============================================================================
// PURE-INTEGER `--s3-primary` SERVING / EXPORT PARITY KERNELS + STE QUANTIZER
// ============================================================================

/// STE quantizer for `--s3-primary` trainable parameters (1 block per S3 block, 256 threads).
/// Reads continuous shadows (`w_rotor_shadow`, `omega_head_shadow`, `gate_s3_shadow`, `gains`),
/// writes quantized integer parameters (`w_rotor_q15`, `omega_head_q15`, `gate_s3_q10`, `class_table_q10`)
/// AND writes dequantized STE floats (`w_rotor_p13`, `omega_head`, `gate_s3`) for forward/backward.
extern "C" __global__ __launch_bounds__(256, 4) void s3_ste_quantize_s3_primary_kernel(
    const float* __restrict__ w_rotor_shadow,   // [H * 48]
    const float* __restrict__ omega_head_shadow,// [H]
    const float* __restrict__ gate_s3_shadow,   // [H]
    const float* __restrict__ gains,            // [H, 9]
    const float* __restrict__ chi_f32,          // [9, 9]
    int16_t* __restrict__ w_rotor_q15,          // [H * 48]
    int32_t* __restrict__ omega_head_q15,       // [H]
    int16_t* __restrict__ gate_s3_q10,          // [H]
    int16_t* __restrict__ class_table_q10,      // [H * 9]
    float* __restrict__ w_rotor_p13,            // [H * 48]
    float* __restrict__ omega_head,             // [H]
    float* __restrict__ gate_s3,                // [H]
    int32_t H,
    int32_t l_max
) {
    const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int n_w = H * 48;
    if (tid < n_w) {
        long long q = llroundf(w_rotor_shadow[tid] * 32768.0f);
        if (q < -32767LL) q = -32767LL;
        if (q > 32767LL) q = 32767LL;
        w_rotor_q15[tid] = static_cast<int16_t>(q);
        w_rotor_p13[tid] = static_cast<float>(q) * (1.0f / 32768.0f);
    } else if (tid < n_w + H) {
        const int h = tid - n_w;
        long long q_oh = llroundf(omega_head_shadow[h] * 32768.0f);
        if (q_oh < -32767LL) q_oh = -32767LL;
        if (q_oh > 32767LL) q_oh = 32767LL;
        omega_head_q15[h] = static_cast<int32_t>(q_oh);
        omega_head[h] = static_cast<float>(q_oh) * (1.0f / 32768.0f);

        long long q_g = llroundf(gate_s3_shadow[h] * 1024.0f);
        if (q_g < -1024LL) q_g = -1024LL;
        if (q_g > 1024LL) q_g = 1024LL;
        gate_s3_q10[h] = static_cast<int16_t>(q_g);
        gate_s3[h] = static_cast<float>(q_g) * (1.0f / 1024.0f);
    } else if (tid < n_w + H + H * 9) {
        const int idx = tid - (n_w + H);
        const int h = idx / 9;
        const int cls = idx - h * 9;
        const int limit = (l_max < 8) ? l_max : 8;
        double acc = 0.0;
        for (int ell = 0; ell <= limit; ++ell) {
            acc += static_cast<double>(gains[h * 9 + ell]) * static_cast<double>(chi_f32[ell * 9 + cls]);
        }
        long long q_c = llround(acc * 1024.0);
        if (q_c < -32767LL) q_c = -32767LL;
        if (q_c > 32767LL) q_c = 32767LL;
        class_table_q10[idx] = static_cast<int16_t>(q_c);
    }
}

/// Pure-integer Q15 omega projection matching `s3_harmonics::s3_primary_step_exact`.
/// Grid: (N_tok, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 4) void s3_rotor_omega_proj_fwd_q15_kernel(
    const int32_t* __restrict__ saved_normed, // [N_tok, d_model]
    const int16_t* __restrict__ w_rotor_q15,  // [H, 3, 16]
    int32_t* __restrict__ omegas_q15,         // [N_tok, H, 3]
    int32_t N_tok,
    int32_t d_model,
    int32_t H
) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int tid = threadIdx.x;
    if (tok >= N_tok || tid >= H * 3) return;

    const int h = tid / 3;
    const int c = tid - h * 3;
    const int32_t d_head = d_model / H;
    const int32_t* x_ptr = saved_normed + static_cast<size_t>(tok) * d_model + h * d_head;
    const int16_t* w_ptr = w_rotor_q15 + (h * 3 + c) * 16;

    int64_t acc = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc += static_cast<int64_t>(x_ptr[i]) * static_cast<int64_t>(w_ptr[i]);
    }
    omegas_q15[static_cast<size_t>(tok) * (H * 3) + tid] = p13_clamp_i32(acc >> 8, -8192, 8192);
}

/// Pure-integer chunk-parallel SU(2) Lie Rotor Fwd Pass 3 (zero float).
/// Combines chunk_prefix_q30 * q_local_q30 -> q_out_q30.
/// Grid: (B * num_chunks, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void s3_rotor_chunk_fwd_p3_q30_kernel(
    const int32_t* __restrict__ chunk_prefix_q30, // [B, C, H, 4]
    const int32_t* __restrict__ q_local_q30,      // [B, T, H, 4]
    int32_t* __restrict__ q_out_q30,              // [B, T, H, 4]
    int32_t B,
    int32_t T,
    int32_t H
) {
    const int32_t num_chunks = (T + S3_ROT_CHUNK - 1) / S3_ROT_CHUNK;
    const int32_t bc = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bc / num_chunks;
    const int32_t c = bc - b * num_chunks;
    if (b >= B) return;

    const int32_t t0 = c * S3_ROT_CHUNK;
    const int32_t t1 = (t0 + S3_ROT_CHUNK < T) ? (t0 + S3_ROT_CHUNK) : T;
    const int32_t len = (t1 - t0) * H;
    for (int32_t idx = threadIdx.x; idx < len; idx += blockDim.x) {
        const int32_t dt = idx / H;
        const int32_t h = idx - dt * H;
        const int32_t t = t0 + dt;
        const size_t cp_off = ((static_cast<size_t>(b) * num_chunks + c) * H + h) * 4;
        const size_t ht = (static_cast<size_t>(b) * T + t) * H + h;
        const size_t qoff = ht * 4;

        const int64_t a1 = chunk_prefix_q30[cp_off], b1 = chunk_prefix_q30[cp_off + 1];
        const int64_t c1 = chunk_prefix_q30[cp_off + 2], d1 = chunk_prefix_q30[cp_off + 3];
        const int64_t a2 = q_local_q30[qoff], b2 = q_local_q30[qoff + 1];
        const int64_t c2 = q_local_q30[qoff + 2], d2 = q_local_q30[qoff + 3];
        const int64_t prod[4] = {
            (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) >> 30,
            (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) >> 30,
            (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) >> 30,
            (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) >> 30
        };
        int32_t q_out[4];
        p13_isqrt_norm_s3_q30(prod, q_out);

        q_out_q30[qoff] = q_out[0];
        q_out_q30[qoff + 1] = q_out[1];
        q_out_q30[qoff + 2] = q_out[2];
        q_out_q30[qoff + 3] = q_out[3];
    }
}

__device__ __forceinline__ uint8_t p13_quantize_2i_q15_argmax_smem(
    const int32_t v[4],
    const int32_t s_quats_q15[120][4]
) {
    const int64_t v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
    int32_t best_idx = 0;
    int64_t best_dot = INT64_MIN;
    for (int i = 0; i < 120; ++i) {
        const int64_t dot = v0 * s_quats_q15[i][0]
            + v1 * s_quats_q15[i][1]
            + v2 * s_quats_q15[i][2]
            + v3 * s_quats_q15[i][3];
        if (dot > best_dot) {
            best_dot = dot;
            best_idx = i;
        }
    }
    return static_cast<uint8_t>(best_idx);
}

/// Pure-integer `--s3-primary` Q/K rotation + nearest-2I quantization (zero float).
/// Matches `s3_harmonics::s3_primary_step_exact` bit-for-bit.
/// Grid: (ceil(N_tok * H / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void s3_primary_quantize_qk_2i_i32_kernel(
    const int32_t* __restrict__ q_proj,      // [N_tok, qk_dim]
    const int32_t* __restrict__ q_rotor_q30, // [N_tok * H, 4]
    const int32_t* __restrict__ quats_q15,   // [120, 4]
    uint8_t* __restrict__ saved_q_idx,       // [N_tok * H]
    uint8_t* __restrict__ saved_k_idx,       // [N_tok * H]
    int32_t* __restrict__ saved_q_gain_i32,  // [N_tok * H]
    int32_t* __restrict__ saved_k_gain_i32,  // [N_tok * H]
    int32_t N_tok,
    int32_t qk_dim,
    int32_t H
) {
    __shared__ int32_t s_quats_q15[120][4];
    for (int i = threadIdx.x; i < 480; i += blockDim.x) {
        s_quats_q15[0][i] = quats_q15[i];
    }
    __syncthreads();

    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N_tok) * H;
    if (gid >= total) return;

    const size_t tok = gid / H;
    const int32_t h = static_cast<int32_t>(gid - tok * H);
    const int64_t r0 = q_rotor_q30[gid * 4];
    const int64_t r1 = q_rotor_q30[gid * 4 + 1];
    const int64_t r2 = q_rotor_q30[gid * 4 + 2];
    const int64_t r3 = q_rotor_q30[gid * 4 + 3];

    const int32_t* q_src = q_proj + tok * static_cast<size_t>(qk_dim) + 8 + h * 4;
    const int64_t qx0 = q_src[0], qx1 = q_src[1], qx2 = q_src[2], qx3 = q_src[3];
    const int32_t qr[4] = {
        p13_clamp_i32((r0 * qx0 - r1 * qx1 - r2 * qx2 - r3 * qx3) >> 28, -32767, 32767),
        p13_clamp_i32((r0 * qx1 + r1 * qx0 + r2 * qx3 - r3 * qx2) >> 28, -32767, 32767),
        p13_clamp_i32((r0 * qx2 - r1 * qx3 + r2 * qx0 + r3 * qx1) >> 28, -32767, 32767),
        p13_clamp_i32((r0 * qx3 + r1 * qx2 - r2 * qx1 + r3 * qx0) >> 28, -32767, 32767)
    };
    const uint64_t qr_sq = static_cast<uint64_t>(
        static_cast<int64_t>(qr[0]) * qr[0] + static_cast<int64_t>(qr[1]) * qr[1]
        + static_cast<int64_t>(qr[2]) * qr[2] + static_cast<int64_t>(qr[3]) * qr[3]
    );
    saved_q_gain_i32[gid] = p13_clamp_i32(static_cast<int64_t>(p13_isqrt_u64(qr_sq)), 0, 1024);
    saved_q_idx[gid] = p13_quantize_2i_q15_argmax_smem(qr, s_quats_q15);

    const int32_t* k_src = q_proj + tok * static_cast<size_t>(qk_dim) + (8 + 4 * H) + h * 4;
    const int64_t kx0 = k_src[0], kx1 = k_src[1], kx2 = k_src[2], kx3 = k_src[3];
    const int32_t kr[4] = {
        p13_clamp_i32((r0 * kx0 - r1 * kx1 - r2 * kx2 - r3 * kx3) >> 28, -32767, 32767),
        p13_clamp_i32((r0 * kx1 + r1 * kx0 + r2 * kx3 - r3 * kx2) >> 28, -32767, 32767),
        p13_clamp_i32((r0 * kx2 - r1 * kx3 + r2 * kx0 + r3 * kx1) >> 28, -32767, 32767),
        p13_clamp_i32((r0 * kx3 + r1 * kx2 - r2 * kx1 + r3 * kx0) >> 28, -32767, 32767)
    };
    const uint64_t kr_sq = static_cast<uint64_t>(
        static_cast<int64_t>(kr[0]) * kr[0] + static_cast<int64_t>(kr[1]) * kr[1]
        + static_cast<int64_t>(kr[2]) * kr[2] + static_cast<int64_t>(kr[3]) * kr[3]
    );
    saved_k_gain_i32[gid] = p13_clamp_i32(static_cast<int64_t>(p13_isqrt_u64(kr_sq)), 0, 1024);
    saved_k_idx[gid] = p13_quantize_2i_q15_argmax_smem(kr, s_quats_q15);
}

/// Pure-integer `--s3-primary` W=64 causal cubic rational S^3 9-class forward kernel (zero float).
/// Matches `s3_harmonics::s3_primary_step_exact` bit-for-bit.
/// Grid: (B * H, ceil(T / 8), 1), Block: (256, 1, 1) (8 warps, 1 token per warp).
extern "C" __global__ __launch_bounds__(256, 2) void s3_primary_attn_fwd_i32_kernel(
    const int32_t* __restrict__ v_proj,         // [B*T, d_model]
    const uint8_t* __restrict__ rel_class_lut,  // [120, 120]
    const int16_t* __restrict__ class_table_q10,// [H, 9]
    const int16_t* __restrict__ gate_s3_q10,    // [H]
    const uint8_t* __restrict__ saved_q_idx,    // [B*T*H]
    const uint8_t* __restrict__ saved_k_idx,    // [B*T*H]
    const int32_t* __restrict__ saved_q_gain_i32,// [B*T*H]
    const int32_t* __restrict__ saved_k_gain_i32,// [B*T*H]
    int32_t* __restrict__ carriers,             // [B*T, d_model] (in/out)
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t H
) {
    __shared__ uint8_t s_rel_lut[120][120];
    __shared__ int16_t s_c_q10[9];
    __shared__ int32_t s_w_q14[8][S3_PRI_WIN];

    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bh / H;
    const int32_t h = bh - b * H;
    if (b >= B || h >= H) return;

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) s_rel_lut[0][i] = rel_class_lut[i];
    if (threadIdx.x < 9) s_c_q10[threadIdx.x] = class_table_q10[h * 9 + threadIdx.x];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.y) * 8 + warp_id;
    if (t >= T || t <= 0) return;

    const int32_t d_head = d_model / H;
    const int64_t gate_q10 = static_cast<int64_t>(gate_s3_q10[h]);
    const size_t tok_q = static_cast<size_t>(b) * T + t;
    const size_t ht_q = tok_q * H + h;
    const uint8_t iq = saved_q_idx[ht_q];
    const int64_t rq_q8 = static_cast<int64_t>(saved_q_gain_i32[ht_q]);

    const int dt0 = lane + 1;
    uint64_t a0 = 0ULL;
    if (dt0 <= t) {
        const size_t ht_k = (tok_q - dt0) * H + h;
        const uint8_t cls = s_rel_lut[iq][saved_k_idx[ht_k]];
        const int64_t c_q10 = static_cast<int64_t>(s_c_q10[cls]);
        const int32_t s_q8 = static_cast<int32_t>((rq_q8 * static_cast<int64_t>(saved_k_gain_i32[ht_k]) * c_q10) >> 18);
        const uint64_t p_q8 = static_cast<uint64_t>(p13_clamp_i32(s_q8, 0, 1024));
        a0 = p_q8 * p_q8 * p_q8;
    }

    const int dt1 = lane + 33;
    uint64_t a1 = 0ULL;
    if (dt1 <= t) {
        const size_t ht_k = (tok_q - dt1) * H + h;
        const uint8_t cls = s_rel_lut[iq][saved_k_idx[ht_k]];
        const int64_t c_q10 = static_cast<int64_t>(s_c_q10[cls]);
        const int32_t s_q8 = static_cast<int32_t>((rq_q8 * static_cast<int64_t>(saved_k_gain_i32[ht_k]) * c_q10) >> 18);
        const uint64_t p_q8 = static_cast<uint64_t>(p13_clamp_i32(s_q8, 0, 1024));
        a1 = p_q8 * p_q8 * p_q8;
    }

    unsigned long long denom_ull = static_cast<unsigned long long>(a0 + a1);
    denom_ull += __shfl_xor_sync(0xFFFFFFFFU, denom_ull, 16);
    denom_ull += __shfl_xor_sync(0xFFFFFFFFU, denom_ull, 8);
    denom_ull += __shfl_xor_sync(0xFFFFFFFFU, denom_ull, 4);
    denom_ull += __shfl_xor_sync(0xFFFFFFFFU, denom_ull, 2);
    denom_ull += __shfl_xor_sync(0xFFFFFFFFU, denom_ull, 1);
    const uint64_t denom_u64 = static_cast<uint64_t>(denom_ull) + (1ULL << 22);

    s_w_q14[warp_id][lane] = (dt0 <= t) ? static_cast<int32_t>((a0 << 14) / denom_u64) : 0;
    s_w_q14[warp_id][lane + 32] = (dt1 <= t) ? static_cast<int32_t>((a1 << 14) / denom_u64) : 0;
    __syncwarp();

    const int win_lim = (t < S3_PRI_WIN) ? t : S3_PRI_WIN;
    for (int c = lane; c < d_head; c += 32) {
        int64_t vacc = 0;
        for (int d_off = 0; d_off < win_lim; ++d_off) {
            const size_t tok_k = tok_q - (d_off + 1);
            const int32_t v_raw = v_proj[tok_k * d_model + h * d_head + c];
            const int64_t v_q8 = static_cast<int64_t>(p13_clamp_i32(v_raw, -2048, 2048));
            vacc += static_cast<int64_t>(s_w_q14[warp_id][d_off]) * v_q8;
        }
        const int32_t delta = p13_clamp_i32((vacc * gate_q10) >> 24, -512, 512);
        const size_t cidx = tok_q * d_model + h * d_head + c;
        carriers[cidx] = p13_clamp_i32(static_cast<int64_t>(carriers[cidx]) + delta, -32767, 32767);
    }
}
