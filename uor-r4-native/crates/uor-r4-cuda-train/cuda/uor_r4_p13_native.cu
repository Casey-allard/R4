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
#include <mma.h>
#include <cuda_fp16.h>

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

__device__ __forceinline__ void p13_mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t p13_pack_h2(__half lo, __half hi) {
    uint32_t r;
    const __half2 h2 = __halves2half2(lo, hi);
    r = *reinterpret_cast<const uint32_t*>(&h2);
    return r;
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
/// Grid: (B*T, 1, 1), Block: ((H*3).next_multiple_of(32).min(256), 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void s3_rotor_omega_proj_fwd_kernel(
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

/// Phase 2 / P2-B: Function-preserving S^3 harmonic gain AdamW commit with optional Sobolev damping.
/// Keeps `gains[h, ell] = gains_m = gains_v = 0.0f` strictly for inactive `ell > l_max`.
extern "C" __global__ __launch_bounds__(256, 4) void s3_gains_adamw_sobolev_kernel(
    float* __restrict__ w,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ grad,
    int32_t num_heads,
    int32_t l_max,
    int32_t sobolev,
    float lr,
    float inv_tok,
    float wd,
    float bc1_inv,
    float bc2_inv,
    float clamp_abs
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_heads * 9) return;
    const int32_t ell = idx % 9;
    if (ell > l_max) {
        w[idx] = 0.0f;
        m[idx] = 0.0f;
        v[idx] = 0.0f;
        return;
    }
    const float damp = (sobolev != 0) ? (1.0f / (1.0f + static_cast<float>(ell * ell))) : 1.0f;
    const float eff_lr = lr * damp;
    const float eff_clamp = clamp_abs * damp;
    const float g = grad[idx] * inv_tok;
    const float m_new = 0.9f * m[idx] + 0.1f * g;
    const float v_new = 0.999f * v[idx] + 0.001f * g * g;
    m[idx] = m_new;
    v[idx] = v_new;
    const float m_hat = m_new * bc1_inv;
    const float v_hat = v_new * bc2_inv;
    const float upd = (m_hat / (sqrtf(v_hat) + 1e-8f)) + wd * w[idx];
    w[idx] = fminf(fmaxf(w[idx] - eff_lr * upd, -eff_clamp), eff_clamp);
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

/// Phase 2 / P2-A: Windowed sibling of `s3_primary_attn_bwd_kernel`.
/// Grid: (K_win * H, ceil(win_len / 8), 1), Block: (256, 1, 1).
/// Reads full forward context up to 64 past tokens; reads `d_carrier_in_act` compacted (`[K_win * win_len, d_model]`);
/// writes compacted `d_q_proj_act` / `d_v_proj_act` (for keys inside `[t_start, t_end)`) and full `grad_q_rotor`.
extern "C" __global__ __launch_bounds__(256, 2) void s3_primary_attn_bwd_win_kernel(
    const int32_t* __restrict__ q_proj,       // [B*T, qk_dim] (full)
    const int32_t* __restrict__ v_proj,       // [B*T, d_model] (full)
    const float* __restrict__ q_rotor_f32,    // [B*T*H, 4] (full)
    const uint8_t* __restrict__ rel_class_lut,// [120, 120]
    const float* __restrict__ chi_f32,        // [9, 9]
    const float* __restrict__ gains,          // [H, 9]
    const float* __restrict__ gate_s3,        // [H]
    const uint8_t* __restrict__ saved_q_idx,  // [B*T*H] (full)
    const uint8_t* __restrict__ saved_k_idx,  // [B*T*H] (full)
    const float* __restrict__ saved_q_gain,   // [B*T*H] (full)
    const float* __restrict__ saved_k_gain,   // [B*T*H] (full)
    const float* __restrict__ d_carrier_in_act,// [K_win*win_len, d_model] (compacted)
    float* __restrict__ d_q_proj_act,         // [K_win*win_len, qk_dim] (compacted)
    float* __restrict__ d_v_proj_act,         // [K_win*win_len, d_model] (compacted)
    float* __restrict__ grad_q_rotor,         // [B*T*H, 4] (full)
    float* __restrict__ grad_class,           // [H, 9]
    float* __restrict__ grad_gains,           // [H, 9]
    float* __restrict__ grad_gate_s3,         // [H]
    int32_t l_max,
    int32_t null_mode,
    const uint8_t* __restrict__ null_perm,
    const uint32_t* __restrict__ win_ids,     // [K_win]
    int32_t K_win,
    int32_t win_len,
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

    const int32_t wh = static_cast<int32_t>(blockIdx.x);
    const int32_t w_idx = wh / H;
    const int32_t h = wh - w_idx * H;
    if (w_idx >= K_win || h >= H || win_len <= 0 || T <= 0) return;

    const int32_t win_per_seq = T / win_len;
    const int32_t win_id = static_cast<int32_t>(win_ids[w_idx]);
    const int32_t b = win_id / win_per_seq;
    if (b >= B) return;
    const int32_t t_start = (win_id - b * win_per_seq) * win_len;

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
    const int32_t t_loc = static_cast<int32_t>(blockIdx.y) * 8 + warp_id;
    const int32_t t = t_start + t_loc;

    float loc_ggate = 0.0f;

    if (t_loc < win_len && t > 0 && t < T) {
        const size_t tok_q = static_cast<size_t>(b) * T + t;
        const size_t act_q = static_cast<size_t>(w_idx) * win_len + t_loc;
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
            const float dc_q = c_valid ? d_carrier_in_act[act_q * d_model + h * d_head + c] : 0.0f;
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
                    const int32_t t_v_loc = t_loc - (d_off + 1);
                    if (t_v_loc >= 0 && v_raw >= -2048 && v_raw <= 2048) {
                        const size_t vidx_act = (act_q - (d_off + 1)) * d_model + h * d_head + c;
                        atomicAdd(&d_v_proj_act[vidx_act], dc_g * w_d);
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
                    if (t_loc - dt >= 0) {
                        const float conj_rk[4] = {rot_k[0], -rot_k[1], -rot_k[2], -rot_k[3]};
                        float gk_raw[4];
                        p13_qmul_f32(conj_rk, gkr, gk_raw);
                        float* dk_dst = d_q_proj_act + (act_q - dt) * static_cast<size_t>(qk_dim) + (8 + 4 * H) + h * 4;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            atomicAdd(&dk_dst[j], gk_raw[j] * S3_PRI_Q_SCALE);
                        }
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
                float* dq_dst = d_q_proj_act + act_q * static_cast<size_t>(qk_dim) + 8 + h * 4;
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
/// Grid: (N_tok, 1, 1), Block: ((H*3).next_multiple_of(32).min(256), 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void s3_rotor_omega_proj_fwd_q15_kernel(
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

// ============================================================================
// PILLAR 3 NON-ABELIAN WIGNER-D (D^1 + D^2 on 2I) SIBLING KERNELS
// ============================================================================

/// Symmetric round-to-nearest right shift matching `wigner_d.rs::round_shift_sym_i64`.
__device__ __forceinline__ int64_t wd_round_shift_sym_i64(int64_t val, int shift) {
    const int64_t half = 1LL << (shift - 1);
    return (val >= 0) ? ((val + half) >> shift) : -((-val + half) >> shift);
}

/// Pre-contracts scalar character gains/class_table_q10 + Spin-1 W^1 (3x3) + Spin-2 W^2 (5x5)
/// into the single 120-entry per-head group lookup table T_h[0..120] (both f32 and exact Q10).
/// Exact 0-bit-diff match with `wigner_d.rs::contract_head_table_from_class_q10`.
/// Grid: (H, 1, 1), Block: (128, 1, 1) (threads 0..119 compute g = threadIdx.x).
extern "C" __global__ __launch_bounds__(128, 4) void s3_wigner_contract_tables_kernel(
    const float* __restrict__ gains,            // [H, 9]
    const float* __restrict__ chi_f32,          // [9, 9]
    const uint8_t* __restrict__ class_of,       // [120]
    const int16_t* __restrict__ class_table_q10,// [H, 9]
    const float* __restrict__ w1_f32,           // [H, 9]  (dequantized W^1_q12 / 4096)
    const float* __restrict__ w2_f32,           // [H, 25] (dequantized W^2_q12 / 4096)
    const int16_t* __restrict__ w1_q12,         // [H, 9]
    const int16_t* __restrict__ w2_q12,         // [H, 25]
    const float* __restrict__ d1_f32,           // [120, 9]
    const float* __restrict__ d2_f32,           // [120, 25]
    const int32_t* __restrict__ d1_q15,         // [120, 9]
    const int32_t* __restrict__ d2_q15,         // [120, 25]
    const uint8_t* __restrict__ null_perm,      // [120]
    int32_t null_mode,                          // 0 = None, 1 = PermutedGroup
    int32_t l_max,
    int32_t H,
    float* __restrict__ t_f32_out,              // [H, 120]
    int16_t* __restrict__ t_q10_out             // [H, 120]
) {
    const int h = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(threadIdx.x);
    if (h >= H || g >= 120) return;

    const int cls = static_cast<int>(class_of[g]);
    const int g_eff = (null_mode != 0) ? static_cast<int>(null_perm[g]) : g;
    const int limit = (l_max < 8) ? l_max : 8;

    float base_f32 = 0.0f;
    for (int ell = 0; ell <= limit; ++ell) {
        base_f32 += gains[h * 9 + ell] * chi_f32[ell * 9 + cls];
    }
    const float* w1_h = w1_f32 + h * 9;
    const float* w2_h = w2_f32 + h * 25;
    const float* d1_g = d1_f32 + g_eff * 9;
    const float* d2_g = d2_f32 + g_eff * 25;
    float delta_f32 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) delta_f32 += w1_h[k] * d1_g[k];
    for (int k = 0; k < 25; ++k) delta_f32 += w2_h[k] * d2_g[k];
    t_f32_out[h * 120 + g] = base_f32 + delta_f32;

    const int64_t base_q10 = static_cast<int64_t>(class_table_q10[h * 9 + cls]);
    const int16_t* w1q_h = w1_q12 + h * 9;
    const int16_t* w2q_h = w2_q12 + h * 25;
    const int32_t* d1q_g = d1_q15 + g_eff * 9;
    const int32_t* d2q_g = d2_q15 + g_eff * 25;
    int64_t delta_q27 = 0;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        delta_q27 += static_cast<int64_t>(w1q_h[k]) * static_cast<int64_t>(d1q_g[k]);
    }
    for (int k = 0; k < 25; ++k) {
        delta_q27 += static_cast<int64_t>(w2q_h[k]) * static_cast<int64_t>(d2q_g[k]);
    }
    const int64_t delta_q10 = wd_round_shift_sym_i64(delta_q27, 17);
    int64_t tot = base_q10 + delta_q10;
    if (tot < -32767LL) tot = -32767LL;
    if (tot > 32767LL) tot = 32767LL;
    t_q10_out[h * 120 + g] = static_cast<int16_t>(tot);
}

/// Wigner-D sibling of `s3_primary_attn_fwd_kernel`.
/// Uses pre-contracted `t_f32[H, 120]` via `__shared__ float s_t[120]` and `rel_idx_lut[120][120]`.
/// Grid: (B * H, ceil(T / 8), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void s3_primary_wigner_attn_fwd_kernel(
    const int32_t* __restrict__ v_proj,       // [B*T, d_model]
    const uint8_t* __restrict__ rel_idx_lut,  // [120, 120]
    const float* __restrict__ t_f32,          // [H, 120]
    const float* __restrict__ gate_s3,        // [H]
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
    __shared__ float s_t[120];
    __shared__ float s_w[8][S3_PRI_WIN];

    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bh / H;
    const int32_t h = bh - b * H;
    if (b >= B || h >= H) return;

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) s_rel_lut[0][i] = rel_idx_lut[i];
    if (threadIdx.x < 120) s_t[threadIdx.x] = t_f32[h * 120 + threadIdx.x];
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
        const uint8_t g = s_rel_lut[iq][saved_k_idx[ht_k]];
        const float s = rq * saved_k_gain[ht_k] * s_t[g];
        const float p = fminf(fmaxf(s, 0.0f), 4.0f);
        a0 = p * p * p;
    }

    const int dt1 = lane + 33;
    float a1 = 0.0f;
    if (dt1 <= t) {
        const size_t ht_k = (tok_q - dt1) * H + h;
        const uint8_t g = s_rel_lut[iq][saved_k_idx[ht_k]];
        const float s = rq * saved_k_gain[ht_k] * s_t[g];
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

/// Wigner-D sibling of `s3_primary_attn_fwd_i32_kernel` (pure integer, zero float).
/// Uses `__shared__ int16_t s_c_q10[120]` and `rel_idx_lut[120][120]`.
/// Bit-for-bit match with `s3_harmonics::s3_primary_step_exact_with_wigner`.
/// Grid: (B * H, ceil(T / 8), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void s3_primary_wigner_attn_fwd_i32_kernel(
    const int32_t* __restrict__ v_proj,         // [B*T, d_model]
    const uint8_t* __restrict__ rel_idx_lut,    // [120, 120]
    const int16_t* __restrict__ t_q10,          // [H, 120]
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
    __shared__ int16_t s_c_q10[120];
    __shared__ int32_t s_w_q14[8][S3_PRI_WIN];

    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bh / H;
    const int32_t h = bh - b * H;
    if (b >= B || h >= H) return;

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) s_rel_lut[0][i] = rel_idx_lut[i];
    if (threadIdx.x < 120) s_c_q10[threadIdx.x] = t_q10[h * 120 + threadIdx.x];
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
        const uint8_t g = s_rel_lut[iq][saved_k_idx[ht_k]];
        const int64_t c_q10 = static_cast<int64_t>(s_c_q10[g]);
        const int32_t s_q8 = static_cast<int32_t>((rq_q8 * static_cast<int64_t>(saved_k_gain_i32[ht_k]) * c_q10) >> 18);
        const uint64_t p_q8 = static_cast<uint64_t>(p13_clamp_i32(s_q8, 0, 1024));
        a0 = p_q8 * p_q8 * p_q8;
    }

    const int dt1 = lane + 33;
    uint64_t a1 = 0ULL;
    if (dt1 <= t) {
        const size_t ht_k = (tok_q - dt1) * H + h;
        const uint8_t g = s_rel_lut[iq][saved_k_idx[ht_k]];
        const int64_t c_q10 = static_cast<int64_t>(s_c_q10[g]);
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

/// Wigner-D sibling of `s3_primary_attn_bwd_kernel`.
/// Accumulates `grad_t[H, 120]` via `__shared__ float s_gt[120]`, leaving legacy kernel untouched.
/// Grid: (B * H, ceil(T / 8), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void s3_primary_wigner_attn_bwd_kernel(
    const int32_t* __restrict__ q_proj,       // [B*T, qk_dim]
    const int32_t* __restrict__ v_proj,       // [B*T, d_model]
    const float* __restrict__ q_rotor_f32,    // [B*T*H, 4]
    const uint8_t* __restrict__ rel_idx_lut,  // [120, 120]
    const float* __restrict__ t_f32,          // [H, 120]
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
    float* __restrict__ grad_t,               // [H, 120] (in/out)
    float* __restrict__ grad_gate_s3,         // [H] (in/out)
    int32_t l_max,
    int32_t B,
    int32_t T,
    int32_t d_model,
    int32_t qk_dim,
    int32_t H
) {
    __shared__ uint8_t s_rel_lut[120][120];
    __shared__ float s_t[120];
    __shared__ float s_gt[120];
    __shared__ float s_g[9];
    __shared__ float s_ggate;
    __shared__ float s_w[8][S3_PRI_WIN];
    __shared__ float s_dw[8][S3_PRI_WIN];

    const int32_t bh = static_cast<int32_t>(blockIdx.x);
    const int32_t b = bh / H;
    const int32_t h = bh - b * H;
    if (b >= B || h >= H) return;

    for (int i = threadIdx.x; i < 14400; i += blockDim.x) s_rel_lut[0][i] = rel_idx_lut[i];
    if (threadIdx.x < 120) {
        s_t[threadIdx.x] = t_f32[h * 120 + threadIdx.x];
        s_gt[threadIdx.x] = 0.0f;
    }
    const int limit = (l_max < 8) ? l_max : 8;
    if (threadIdx.x < 9) {
        s_g[threadIdx.x] = gains[h * 9 + threadIdx.x];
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
        uint8_t g0 = 0;
        const int dt0 = lane + 1;
        if (dt0 <= t) {
            const size_t ht_k = (tok_q - dt0) * H + h;
            g0 = s_rel_lut[iq][saved_k_idx[ht_k]];
            s0 = rq * saved_k_gain[ht_k] * s_t[g0];
            p0 = fminf(fmaxf(s0, 0.0f), 4.0f);
            a0 = p0 * p0 * p0;
        }

        float s1 = 0.0f, p1 = 0.0f, a1 = 0.0f;
        uint8_t g1 = 0;
        const int dt1 = lane + 33;
        if (dt1 <= t) {
            const size_t ht_k = (tok_q - dt1) * H + h;
            g1 = s_rel_lut[iq][saved_k_idx[ht_k]];
            s1 = rq * saved_k_gain[ht_k] * s_t[g1];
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
            const uint8_t g_idx = (pass == 0) ? g0 : g1;
            if (dt <= t && s > 0.0f && s < 4.0f) {
                const float ds = (dw - dot_dw_w) * inv_den * (3.0f * p * p);
                if (ds != 0.0f) {
                    const size_t tok_k = tok_q - dt;
                    const size_t ht_k = tok_k * H + h;
                    const float rk = saved_k_gain[ht_k];
                    const float t_val = s_t[g_idx];

                    atomicAdd(&s_gt[g_idx], ds * rq * rk);
                    drq_acc += ds * rk * t_val;
                    const float drk = ds * rq * t_val;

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
                    const float df_dx = p13_cheb_u_deriv_sum(x, s_g, limit);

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

    if (threadIdx.x < 120) {
        const float gt_m = s_gt[threadIdx.x];
        if (gt_m != 0.0f) atomicAdd(&grad_t[h * 120 + threadIdx.x], gt_m);
    }
    if (threadIdx.x == 0 && s_ggate != 0.0f) {
        atomicAdd(&grad_gate_s3[h], s_ggate);
    }
}

/// Exact analytical backward contraction of `grad_t[H, 120]` into:
/// - `grad_class[H, 9]`
/// - `grad_gains[H, 9]`
/// - `grad_w1[H, 9]`  (Spin-1 D^1 contraction)
/// - `grad_w2[H, 25]` (Spin-2 D^2 contraction)
/// Grid: (H, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void s3_wigner_table_bwd_kernel(
    const float* __restrict__ grad_t,     // [H, 120]
    const uint8_t* __restrict__ class_of, // [120]
    const float* __restrict__ chi_f32,    // [9, 9]
    const float* __restrict__ d1_f32,     // [120, 9]
    const float* __restrict__ d2_f32,     // [120, 25]
    const uint8_t* __restrict__ null_perm,// [120]
    int32_t null_mode,
    int32_t l_max,
    int32_t H,
    float* __restrict__ grad_class,       // [H, 9] (out, overwritten)
    float* __restrict__ grad_gains,       // [H, 9] (out, overwritten)
    float* __restrict__ grad_w1,          // [H, 9] (out, overwritten)
    float* __restrict__ grad_w2           // [H, 25] (out, overwritten)
) {
    __shared__ float s_gt[120];
    __shared__ float s_gc[9];

    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (h >= H) return;

    if (tid < 120) s_gt[tid] = grad_t[h * 120 + tid];
    if (tid < 9) s_gc[tid] = 0.0f;
    __syncthreads();

    if (tid < 120) {
        const float dt = s_gt[tid];
        if (dt != 0.0f) {
            atomicAdd(&s_gc[class_of[tid]], dt);
        }
    }
    __syncthreads();

    const int limit = (l_max < 8) ? l_max : 8;
    if (tid < 9) {
        grad_class[h * 9 + tid] = s_gc[tid];
        float gg = 0.0f;
        if (tid <= limit) {
            for (int c = 0; c < 9; ++c) gg += s_gc[c] * chi_f32[tid * 9 + c];
        }
        grad_gains[h * 9 + tid] = gg;
    }
    // Threads 0..8 -> grad_w1[h, tid]; threads 32..56 -> grad_w2[h, tid - 32]
    if (tid < 9) {
        float acc = 0.0f;
        for (int g = 0; g < 120; ++g) {
            const int g_eff = (null_mode != 0) ? static_cast<int>(null_perm[g]) : g;
            acc += s_gt[g] * d1_f32[g_eff * 9 + tid];
        }
        grad_w1[h * 9 + tid] = acc;
    } else if (tid >= 32 && tid < 57) {
        const int k = tid - 32;
        float acc = 0.0f;
        for (int g = 0; g < 120; ++g) {
            const int g_eff = (null_mode != 0) ? static_cast<int>(null_perm[g]) : g;
            acc += s_gt[g] * d2_f32[g_eff * 25 + k];
        }
        grad_w2[h * 25 + k] = acc;
    }
}

/// Sobolev-damped AdamW + Q12 STE quantizer for Wigner-D parameters (`W^1` damp 1/5, `W^2` damp 1/17).
/// Grid: (ceil(H * 34 / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void s3_wigner_adamw_sobolev_kernel(
    float* __restrict__ w1_shadow,   // [H * 9]
    float* __restrict__ w1_m,
    float* __restrict__ w1_v,
    const float* __restrict__ grad_w1,
    int16_t* __restrict__ w1_q12,
    float* __restrict__ w1_f32,
    float* __restrict__ w2_shadow,   // [H * 25]
    float* __restrict__ w2_m,
    float* __restrict__ w2_v,
    const float* __restrict__ grad_w2,
    int16_t* __restrict__ w2_q12,
    float* __restrict__ w2_f32,
    int32_t H,
    int32_t sobolev,
    float lr,
    float inv_tok,
    float wd,
    float bc1_inv,
    float bc2_inv,
    float clamp_abs
) {
    const int n1 = H * 9;
    const int n2 = H * 25;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n1) {
        const float damp = (sobolev != 0) ? (1.0f / 5.0f) : 1.0f;
        const float eff_lr = lr * damp;
        const float eff_clamp = clamp_abs * damp;
        const float g = grad_w1[idx] * inv_tok;
        const float m_new = 0.9f * w1_m[idx] + 0.1f * g;
        const float v_new = 0.999f * w1_v[idx] + 0.001f * g * g;
        w1_m[idx] = m_new;
        w1_v[idx] = v_new;
        const float m_hat = m_new * bc1_inv;
        const float v_hat = v_new * bc2_inv;
        const float upd = (m_hat / (sqrtf(v_hat) + 1e-8f)) + wd * w1_shadow[idx];
        const float sh = fminf(fmaxf(w1_shadow[idx] - eff_lr * upd, -eff_clamp), eff_clamp);
        w1_shadow[idx] = sh;
        long long q = llroundf(sh * 4096.0f);
        if (q < -32767LL) q = -32767LL;
        if (q > 32767LL) q = 32767LL;
        w1_q12[idx] = static_cast<int16_t>(q);
        w1_f32[idx] = static_cast<float>(q) * (1.0f / 4096.0f);
    } else if (idx < n1 + n2) {
        const int i = idx - n1;
        const float damp = (sobolev != 0) ? (1.0f / 17.0f) : 1.0f;
        const float eff_lr = lr * damp;
        const float eff_clamp = clamp_abs * damp;
        const float g = grad_w2[i] * inv_tok;
        const float m_new = 0.9f * w2_m[i] + 0.1f * g;
        const float v_new = 0.999f * w2_v[i] + 0.001f * g * g;
        w2_m[i] = m_new;
        w2_v[i] = v_new;
        const float m_hat = m_new * bc1_inv;
        const float v_hat = v_new * bc2_inv;
        const float upd = (m_hat / (sqrtf(v_hat) + 1e-8f)) + wd * w2_shadow[i];
        const float sh = fminf(fmaxf(w2_shadow[i] - eff_lr * upd, -eff_clamp), eff_clamp);
        w2_shadow[i] = sh;
        long long q = llroundf(sh * 4096.0f);
        if (q < -32767LL) q = -32767LL;
        if (q > 32767LL) q = 32767LL;
        w2_q12[i] = static_cast<int16_t>(q);
        w2_f32[i] = static_cast<float>(q) * (1.0f / 4096.0f);
    }
}

// ============================================================================
// STAGE 2B NATIVE: ORTHOGONAL HAMILTON-BLOCK 2I (Z[phi]) + INT8 WMMA FORWARD
// ============================================================================

/// Projects dense [N, K] float weights into compact Hamilton quaternion shadow blocks:
/// q_shadow[((rg * (K/4) + bg) * r + m) * 4 + a], with scale 0.25 * sqrt(4.0 / r).
/// Grid: (ceil((N/4)*(K/4) / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void hopf2i_ham_init_q_shadow_kernel(
    const float* __restrict__ mat_sh, // [N, K]
    float* __restrict__ q_shadow,     // [(N/4)*(K/4)*r*4]
    int32_t N,
    int32_t K,
    int32_t r
) {
    const int32_t g_cols_4 = K >> 2;
    const size_t total_blks = static_cast<size_t>(N >> 2) * g_cols_4;
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const size_t rg = blk / g_cols_4;
    const size_t bg = blk - rg * g_cols_4;
    const size_t r0 = rg << 2;
    const size_t c0 = bg << 2;

    const float* row0 = mat_sh + r0 * K + c0;
    const float* row1 = row0 + K;
    const float* row2 = row1 + K;
    const float* row3 = row2 + K;

    const float m00 = row0[0], m01 = row0[1], m02 = row0[2], m03 = row0[3];
    const float m10 = row1[0], m11 = row1[1], m12 = row1[2], m13 = row1[3];
    const float m20 = row2[0], m21 = row2[1], m22 = row2[2], m23 = row2[3];
    const float m30 = row3[0], m31 = row3[1], m32 = row3[2], m33 = row3[3];

    const float scale = 0.25f * sqrtf(4.0f / static_cast<float>(r));
    float* dst = q_shadow + blk * static_cast<size_t>(r) * 4;

    // m = 0: D_0 = [+1, +1, +1, +1]
    dst[0] = ( m00 + m11 + m22 + m33) * scale;
    dst[1] = (-m01 + m10 - m23 + m32) * scale;
    dst[2] = (-m02 + m13 + m20 - m31) * scale;
    dst[3] = (-m03 - m12 + m21 + m30) * scale;

    if (r == 2) {
        // m = 1: D_1 = [+1, +1, -1, -1] (negates cols 2 and 3)
        dst[4] = ( m00 + m11 - m22 - m33) * scale;
        dst[5] = (-m01 + m10 + m23 - m32) * scale;
        dst[6] = ( m02 - m13 + m20 - m31) * scale;
        dst[7] = ( m03 + m12 + m21 + m30) * scale;
    }
}

/// Pure backward dL/dW -> dL/dq projection matching `hopf2i_ham_bwd_dq` for verification & FD gradcheck.
/// Grid: (ceil((N/4)*(K/4) / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void hopf2i_ham_bwd_dq_kernel(
    const float* __restrict__ dw,     // [N, K]
    float* __restrict__ dq_out,       // [(N/4)*(K/4)*r*4]
    int32_t N,
    int32_t K,
    int32_t r
) {
    const int32_t g_cols_4 = K >> 2;
    const size_t total_blks = static_cast<size_t>(N >> 2) * g_cols_4;
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= total_blks) return;

    const size_t rg = blk / g_cols_4;
    const size_t bg = blk - rg * g_cols_4;
    const size_t r0 = rg << 2;
    const size_t c0 = bg << 2;

    const float* row0 = dw + r0 * K + c0;
    const float* row1 = row0 + K;
    const float* row2 = row1 + K;
    const float* row3 = row2 + K;

    const float m00 = row0[0], m01 = row0[1], m02 = row0[2], m03 = row0[3];
    const float m10 = row1[0], m11 = row1[1], m12 = row1[2], m13 = row1[3];
    const float m20 = row2[0], m21 = row2[1], m22 = row2[2], m23 = row2[3];
    const float m30 = row3[0], m31 = row3[1], m32 = row3[2], m33 = row3[3];

    float* dst = dq_out + blk * static_cast<size_t>(r) * 4;
    dst[0] =  m00 + m11 + m22 + m33;
    dst[1] = -m01 + m10 - m23 + m32;
    dst[2] = -m02 + m13 + m20 - m31;
    dst[3] = -m03 - m12 + m21 + m30;

    if (r == 2) {
        dst[4] =  m00 + m11 - m22 - m33;
        dst[5] = -m01 + m10 + m23 - m32;
        dst[6] =  m02 - m13 + m20 - m31;
        dst[7] =  m03 + m12 + m21 + m30;
    }
}

/// Compact AdamW update directly on Hamilton quaternion shadows (1 CTA per 4-row group `rg`).
/// Skips AdamW completely when all `4 * K` gradients in `rg` are zero (matching `adamw_v10_update`).
/// Grid: (N / 4, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void hopf2i_ham_adamw_update_kernel(
    float* __restrict__ q_shadow,
    float* __restrict__ q_m,
    float* __restrict__ q_v,
    const float* __restrict__ grad, // [N, K]
    uint8_t* __restrict__ rg_touched, // [N/4]
    int32_t N,
    int32_t K,
    int32_t r,
    float lr,
    float inv_tokens,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    float max_q
) {
    const int32_t rg = static_cast<int32_t>(blockIdx.x);
    if (rg >= (N >> 2)) return;

    __shared__ float s_red[256];
    const size_t r0 = static_cast<size_t>(rg) << 2;
    const float* g_base = grad + r0 * K;
    const int32_t total_g = 4 * K;

    float local_g = 0.0f;
    for (int32_t idx = threadIdx.x; idx < total_g; idx += blockDim.x) {
        local_g += fabsf(g_base[idx]);
    }
    s_red[threadIdx.x] = local_g;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    if (s_red[0] == 0.0f) {
        if (threadIdx.x == 0) rg_touched[rg] = 0;
        return;
    }
    if (threadIdx.x == 0) rg_touched[rg] = 1;

    const int32_t g_cols_4 = K >> 2;
    const float decay_mul = 1.0f - lr * weight_decay;

    for (int32_t bg = threadIdx.x; bg < g_cols_4; bg += blockDim.x) {
        const size_t c0 = static_cast<size_t>(bg) << 2;
        const float* row0 = g_base + c0;
        const float* row1 = row0 + K;
        const float* row2 = row1 + K;
        const float* row3 = row2 + K;

        const float m00 = row0[0], m01 = row0[1], m02 = row0[2], m03 = row0[3];
        const float m10 = row1[0], m11 = row1[1], m12 = row1[2], m13 = row1[3];
        const float m20 = row2[0], m21 = row2[1], m22 = row2[2], m23 = row2[3];
        const float m30 = row3[0], m31 = row3[1], m32 = row3[2], m33 = row3[3];

        const float dq0[4] = {
             m00 + m11 + m22 + m33,
            -m01 + m10 - m23 + m32,
            -m02 + m13 + m20 - m31,
            -m03 - m12 + m21 + m30
        };
        const size_t blk = static_cast<size_t>(rg) * g_cols_4 + bg;
        const size_t base = blk * static_cast<size_t>(r) * 4;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = fminf(fmaxf(dq0[j] * inv_tokens, -2.0f), 2.0f);
            const float mm = 0.9f * q_m[base + j] + 0.1f * g;
            const float vv = 0.999f * q_v[base + j] + 0.001f * g * g;
            q_m[base + j] = mm;
            q_v[base + j] = vv;
            const float step = (mm * bc1_inv) / (sqrtf(vv * bc2_inv) + 1e-6f);
            const float qn = q_shadow[base + j] * decay_mul - lr * step;
            q_shadow[base + j] = fminf(fmaxf(qn, -max_q), max_q);
        }

        if (r == 2) {
            const float dq1[4] = {
                 m00 + m11 - m22 - m33,
                -m01 + m10 + m23 - m32,
                 m02 - m13 + m20 - m31,
                 m03 + m12 + m21 + m30
            };
            const size_t base1 = base + 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = fminf(fmaxf(dq1[j] * inv_tokens, -2.0f), 2.0f);
                const float mm = 0.9f * q_m[base1 + j] + 0.1f * g;
                const float vv = 0.999f * q_v[base1 + j] + 0.001f * g * g;
                q_m[base1 + j] = mm;
                q_v[base1 + j] = vv;
                const float step = (mm * bc1_inv) / (sqrtf(vv * bc2_inv) + 1e-6f);
                const float qn = q_shadow[base1 + j] * decay_mul - lr * step;
                q_shadow[base1 + j] = fminf(fmaxf(qn, -max_q), max_q);
            }
        }
    }
}

__device__ __forceinline__ void hopf2i_quantize_nearest_smem(
    const float w[4],
    const float s_quats[120][4],
    const uint8_t s_coset[30][4],
    int32_t fibre_mode,
    uint8_t& out_idx,
    float& out_dot
) {
    uint8_t best_idx = 0;
    float best_dot = -1.0f;
    const int ph_lim = (fibre_mode == 1) ? 1 : 2;
    for (int b = 0; b < 30; ++b) {
        for (int ph = 0; ph < ph_lim; ++ph) {
            const uint8_t id = s_coset[b][ph];
            const float* q = s_quats[id];
            const float d = w[0] * q[0] + w[1] * q[1] + w[2] * q[2] + w[3] * q[3];
            const float ad = fabsf(d);
            if (ad > best_dot) {
                best_dot = ad;
                best_idx = (d >= 0.0f) ? id : s_coset[b][ph + 2];
            }
        }
    }
    out_idx = best_idx;
    out_dot = best_dot;
}

/// Quantizes `4x64` Hamilton groups (`16` threads per group, `16` groups per 256-thread block)
/// and expands exact `Z[phi]` `w8_a` (`|.| <= 118`), `w8_b` (`|.| <= 59`), `g_plane`, and `deq`.
/// Supports `fibre_mode`: `0=full`, `1=base-only`, `2=permuted` (`deq` only, twisted codebook).
/// Grid: (ceil(num_groups / 16), 1, 1), Block: (256, 1, 1).
template <typename T>
__device__ __forceinline__ float p13_load_shadow(const T* p, size_t idx);

template <>
__device__ __forceinline__ float p13_load_shadow<float>(const float* p, size_t idx) {
    return p[idx];
}

template <>
__device__ __forceinline__ float p13_load_shadow<int16_t>(const int16_t* p, size_t idx) {
    return static_cast<float>(p[idx]) * (1.0f / 32768.0f);
}

template <typename ShadowT>
__device__ __forceinline__ void hopf2i_ham_quantize_expand_body(
    const ShadowT* __restrict__ q_shadow,  // [(N/4)*(K/4)*r*4]
    const float* __restrict__ quats_f32,   // [120, 4] (pre-twisted if fibre_mode==2)
    const uint8_t* __restrict__ coset_table, // [30, 4]
    const int8_t* __restrict__ z_phi_a,    // [120, 4]
    const int8_t* __restrict__ z_phi_b,    // [120, 4]
    float* __restrict__ deq,               // [N, K]
    int8_t* __restrict__ w8_a,             // [N, K] (ignored when fibre_mode==2)
    int8_t* __restrict__ w8_b,             // [N, K] (ignored when fibre_mode==2)
    uint16_t* __restrict__ g_plane,        // [(N/4)*(K/64)]
    uint8_t* __restrict__ idx_plane,       // [(N/4)*(K/64)*48] optional (nullptr allowed)
    uint8_t* __restrict__ q_plane,         // [(N/4)*(K/64)*16] optional (nullptr allowed)
    int32_t* __restrict__ overflow_count,  // [1]
    int32_t* __restrict__ bad_bound,       // [1]
    float* __restrict__ recon_accum,       // [2] optional (nullptr allowed)
    const uint8_t* __restrict__ rg_touched,// [N/4] optional (nullptr allowed)
    int32_t N,
    int32_t K,
    int32_t r,
    int32_t fibre_mode
) {
    __shared__ float s_quats[120][4];
    __shared__ uint8_t s_coset[30][4];
    __shared__ int8_t s_za[120][4];
    __shared__ int8_t s_zb[120][4];

    for (int i = threadIdx.x; i < 480; i += blockDim.x) {
        s_quats[0][i] = quats_f32[i];
        s_za[0][i] = z_phi_a[i];
        s_zb[0][i] = z_phi_b[i];
    }
    if (threadIdx.x < 120) {
        s_coset[0][threadIdx.x] = coset_table[threadIdx.x];
    }
    __syncthreads();

    const int32_t gidx = static_cast<int32_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    const int b = threadIdx.x & 15;
    const int32_t g_cols = K >> 6;
    const int32_t num_groups = (N >> 2) * g_cols;

    bool active = (gidx < num_groups);
    const int32_t rg = active ? (gidx / g_cols) : 0;
    const int32_t cg = active ? (gidx - rg * g_cols) : 0;
    if (active && rg_touched != nullptr && rg_touched[rg] == 0) {
        active = false;
    }

    float q0_sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1_sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t raw_i0 = 240;
    float raw_g0 = 0.0f;
    uint8_t raw_i1 = 240;
    float raw_g1 = 0.0f;

    if (active) {
        const size_t blk = static_cast<size_t>(gidx) * 16 + b;
        const size_t qoff = blk * static_cast<size_t>(r) * 4;
        q0_sh[0] = p13_load_shadow(q_shadow, qoff);
        q0_sh[1] = p13_load_shadow(q_shadow, qoff + 1);
        q0_sh[2] = p13_load_shadow(q_shadow, qoff + 2);
        q0_sh[3] = p13_load_shadow(q_shadow, qoff + 3);
        hopf2i_quantize_nearest_smem(q0_sh, s_quats, s_coset, fibre_mode, raw_i0, raw_g0);
        if (r == 2) {
            q1_sh[0] = p13_load_shadow(q_shadow, qoff + 4);
            q1_sh[1] = p13_load_shadow(q_shadow, qoff + 5);
            q1_sh[2] = p13_load_shadow(q_shadow, qoff + 6);
            q1_sh[3] = p13_load_shadow(q_shadow, qoff + 7);
            hopf2i_quantize_nearest_smem(q1_sh, s_quats, s_coset, fibre_mode, raw_i1, raw_g1);
        }
    }

    float mg = raw_g0;
    if (r == 2) {
        const float scaled = raw_g1 * (15.0f / 7.0f);
        if (scaled > mg) mg = scaled;
    }
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, mg, off);
        if (other > mg) mg = other;
    }

    const float g_scale = (mg > 1e-12f) ? (mg / 15.0f) : 0.0f;
    const int64_t g_raw = static_cast<int64_t>(rintf(g_scale * 131072.0f));
    if (active && g_raw > 32767LL && b == 0) {
        atomicAdd(overflow_count, 1);
    }
    uint16_t g_u16 = static_cast<uint16_t>((g_raw < 0) ? 0 : ((g_raw > 32767) ? 32767 : g_raw));
    const float gs = static_cast<float>(g_u16) / 131072.0f;

    int32_t q0_val = 0;
    uint8_t i0_1 = 240, i0_2 = 240;
    int32_t q1_val = 0;
    uint8_t i1_1 = 240;
    int has_nz = 0;

    if (active && g_u16 != 0) {
        q0_val = p13_clamp_i32(static_cast<int64_t>(rintf(raw_g0 / gs)), 0, 15);
        if (q0_val != 0 && raw_i0 < 120) {
            i0_1 = raw_i0;
            has_nz = 1;
            const float g1 = static_cast<float>(q0_val) * gs;
            const float* qb = s_quats[raw_i0];
            const float res[4] = {
                q0_sh[0] - g1 * qb[0],
                q0_sh[1] - g1 * qb[1],
                q0_sh[2] - g1 * qb[2],
                q0_sh[3] - g1 * qb[3]
            };
            uint8_t i2 = 240;
            float dot2 = 0.0f;
            hopf2i_quantize_nearest_smem(res, s_quats, s_coset, fibre_mode, i2, dot2);
            const float g2 = 0.5f * g1;
            if (i2 < 120 && (2.0f * dot2 * g2 - g2 * g2) > 0.0f) {
                i0_2 = i2;
            }
        }
        if (r == 2) {
            q1_val = p13_clamp_i32(static_cast<int64_t>(rintf(raw_g1 / gs)), 0, 7);
            if (q1_val != 0 && raw_i1 < 120) {
                i1_1 = raw_i1;
                has_nz = 1;
            }
        }
    }

    int any_nz = has_nz;
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        any_nz |= __shfl_xor_sync(0xFFFFFFFFU, any_nz, off);
    }
    if (any_nz == 0) g_u16 = 0;

    if (!active) return;

    if (b == 0) {
        g_plane[gidx] = g_u16;
    }
    if (g_u16 == 0 || q0_val == 0 || i0_1 >= 120) {
        q0_val = 0;
        i0_1 = 240;
        i0_2 = 240;
    }
    if (g_u16 == 0 || r != 2 || q1_val == 0 || i1_1 >= 120) {
        q1_val = 0;
        i1_1 = 240;
    }
    if (idx_plane != nullptr && q_plane != nullptr) {
        const size_t ig = static_cast<size_t>(gidx) * 48;
        idx_plane[ig + b] = i0_1;
        idx_plane[ig + 16 + b] = i0_2;
        idx_plane[ig + 32 + b] = i1_1;
        q_plane[static_cast<size_t>(gidx) * 16 + b] =
            static_cast<uint8_t>((q0_val & 0x0F) | ((q1_val & 0x07) << 4));
    }

    const size_t r0 = static_cast<size_t>(rg) << 2;
    const size_t c0 = (static_cast<size_t>(cg) << 6) + (b << 2);

    if (g_u16 == 0) {
        for (int rr = 0; rr < 4; ++rr) {
            const size_t off = (r0 + rr) * K + c0;
            *reinterpret_cast<float4*>(deq + off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (fibre_mode != 2 && w8_a != nullptr && w8_b != nullptr) {
                *reinterpret_cast<int32_t*>(w8_a + off) = 0;
                *reinterpret_cast<int32_t*>(w8_b + off) = 0;
            }
        }
    } else if (fibre_mode == 2) {
        float q0_rec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (q0_val != 0 && i0_1 < 120) {
            const float g2 = 0.5f * static_cast<float>(q0_val) * gs;
            for (int k = 0; k < 4; ++k) {
                q0_rec[k] = g2 * (2.0f * s_quats[i0_1][k] + ((i0_2 < 120) ? s_quats[i0_2][k] : 0.0f));
            }
        }
        float q1_rec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (r == 2 && q1_val != 0 && i1_1 < 120) {
            const float g1s = static_cast<float>(q1_val) * gs;
            for (int k = 0; k < 4; ++k) {
                q1_rec[k] = g1s * s_quats[i1_1][k];
            }
        }
        const float l0[4][4] = {
            {q0_rec[0], -q0_rec[1], -q0_rec[2], -q0_rec[3]},
            {q0_rec[1],  q0_rec[0], -q0_rec[3],  q0_rec[2]},
            {q0_rec[2],  q0_rec[3],  q0_rec[0], -q0_rec[1]},
            {q0_rec[3], -q0_rec[2],  q0_rec[1],  q0_rec[0]}
        };
        const float l1[4][4] = {
            {q1_rec[0], -q1_rec[1], -q1_rec[2], -q1_rec[3]},
            {q1_rec[1],  q1_rec[0], -q1_rec[3],  q1_rec[2]},
            {q1_rec[2],  q1_rec[3],  q1_rec[0], -q1_rec[1]},
            {q1_rec[3], -q1_rec[2],  q1_rec[1],  q1_rec[0]}
        };
        for (int rr = 0; rr < 4; ++rr) {
            const size_t off = (r0 + rr) * K + c0;
            deq[off]     = l0[rr][0] + l1[rr][0];
            deq[off + 1] = l0[rr][1] + l1[rr][1];
            deq[off + 2] = l0[rr][2] - l1[rr][2];
            deq[off + 3] = l0[rr][3] - l1[rr][3];
        }
    } else {
        int32_t qa0[4] = {0, 0, 0, 0}, qb0[4] = {0, 0, 0, 0};
        if (q0_val != 0 && i0_1 < 120) {
            const int8_t* a1 = s_za[i0_1];
            const int8_t* b1 = s_zb[i0_1];
            const int8_t* a2 = (i0_2 < 120) ? s_za[i0_2] : nullptr;
            const int8_t* b2 = (i0_2 < 120) ? s_zb[i0_2] : nullptr;
            for (int k = 0; k < 4; ++k) {
                qa0[k] = q0_val * (2 * static_cast<int32_t>(a1[k]) + (a2 ? static_cast<int32_t>(a2[k]) : 0));
                qb0[k] = q0_val * (2 * static_cast<int32_t>(b1[k]) + (b2 ? static_cast<int32_t>(b2[k]) : 0));
            }
        }
        int32_t qa1[4] = {0, 0, 0, 0}, qb1[4] = {0, 0, 0, 0};
        if (r == 2 && q1_val != 0 && i1_1 < 120) {
            const int8_t* a1 = s_za[i1_1];
            const int8_t* b1 = s_zb[i1_1];
            for (int k = 0; k < 4; ++k) {
                qa1[k] = q1_val * (2 * static_cast<int32_t>(a1[k]));
                qb1[k] = q1_val * (2 * static_cast<int32_t>(b1[k]));
            }
        }
        const int32_t la0[4][4] = {
            {qa0[0], -qa0[1], -qa0[2], -qa0[3]},
            {qa0[1],  qa0[0], -qa0[3],  qa0[2]},
            {qa0[2],  qa0[3],  qa0[0], -qa0[1]},
            {qa0[3], -qa0[2],  qa0[1],  qa0[0]}
        };
        const int32_t lb0[4][4] = {
            {qb0[0], -qb0[1], -qb0[2], -qb0[3]},
            {qb0[1],  qb0[0], -qb0[3],  qb0[2]},
            {qb0[2],  qb0[3],  qb0[0], -qb0[1]},
            {qb0[3], -qb0[2],  qb0[1],  qb0[0]}
        };
        const int32_t la1[4][4] = {
            {qa1[0], -qa1[1], -qa1[2], -qa1[3]},
            {qa1[1],  qa1[0], -qa1[3],  qa1[2]},
            {qa1[2],  qa1[3],  qa1[0], -qa1[1]},
            {qa1[3], -qa1[2],  qa1[1],  qa1[0]}
        };
        const int32_t lb1[4][4] = {
            {qb1[0], -qb1[1], -qb1[2], -qb1[3]},
            {qb1[1],  qb1[0], -qb1[3],  qb1[2]},
            {qb1[2],  qb1[3],  qb1[0], -qb1[1]},
            {qb1[3], -qb1[2],  qb1[1],  qb1[0]}
        };

        const float g_f32 = static_cast<float>(g_u16);
        const float phi_approx = 53020.0f / 32768.0f;
        const float inv_524k = 1.0f / 524288.0f;
        int over_b = 0;

        for (int rr = 0; rr < 4; ++rr) {
            const int32_t va0 = la0[rr][0] + la1[rr][0];
            const int32_t va1 = la0[rr][1] + la1[rr][1];
            const int32_t va2 = la0[rr][2] - la1[rr][2];
            const int32_t va3 = la0[rr][3] - la1[rr][3];
            const int32_t vb0 = lb0[rr][0] + lb1[rr][0];
            const int32_t vb1 = lb0[rr][1] + lb1[rr][1];
            const int32_t vb2 = lb0[rr][2] - lb1[rr][2];
            const int32_t vb3 = lb0[rr][3] - lb1[rr][3];

            if (abs(va0) > 118 || abs(va1) > 118 || abs(va2) > 118 || abs(va3) > 118
                || abs(vb0) > 59 || abs(vb1) > 59 || abs(vb2) > 59 || abs(vb3) > 59) {
                over_b = 1;
            }

            const size_t off = (r0 + rr) * K + c0;
            if (w8_a != nullptr && w8_b != nullptr) {
                const uint32_t pack_a = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(va0))))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(va1))) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(va2))) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(va3))) << 24);
                const uint32_t pack_b = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vb0))))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vb1))) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vb2))) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vb3))) << 24);
                *reinterpret_cast<uint32_t*>(w8_a + off) = pack_a;
                *reinterpret_cast<uint32_t*>(w8_b + off) = pack_b;
            }
            deq[off]     = g_f32 * (static_cast<float>(va0) + phi_approx * static_cast<float>(vb0)) * inv_524k;
            deq[off + 1] = g_f32 * (static_cast<float>(va1) + phi_approx * static_cast<float>(vb1)) * inv_524k;
            deq[off + 2] = g_f32 * (static_cast<float>(va2) + phi_approx * static_cast<float>(vb2)) * inv_524k;
            deq[off + 3] = g_f32 * (static_cast<float>(va3) + phi_approx * static_cast<float>(vb3)) * inv_524k;
        }
        if (over_b && bad_bound != nullptr) {
            atomicOr(bad_bound, 1);
        }
    }

    if (recon_accum != nullptr) {
        float err_sq = 0.0f;
        float ref_sq = 0.0f;
        float q0_rec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (g_u16 != 0 && q0_val != 0 && i0_1 < 120) {
            const float g2 = 0.5f * static_cast<float>(q0_val) * gs;
            for (int k = 0; k < 4; ++k) {
                q0_rec[k] = g2 * (2.0f * s_quats[i0_1][k] + ((i0_2 < 120) ? s_quats[i0_2][k] : 0.0f));
            }
        }
        for (int k = 0; k < 4; ++k) {
            const float d0 = q0_rec[k] - q0_sh[k];
            err_sq += d0 * d0;
            ref_sq += q0_sh[k] * q0_sh[k];
        }
        if (r == 2) {
            float q1_rec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (g_u16 != 0 && q1_val != 0 && i1_1 < 120) {
                const float g1s = static_cast<float>(q1_val) * gs;
                for (int k = 0; k < 4; ++k) q1_rec[k] = g1s * s_quats[i1_1][k];
            }
            for (int k = 0; k < 4; ++k) {
                const float d1 = q1_rec[k] - q1_sh[k];
                err_sq += d1 * d1;
                ref_sq += q1_sh[k] * q1_sh[k];
            }
        }
        atomicAdd(&recon_accum[0], err_sq);
        atomicAdd(&recon_accum[1], ref_sq);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void hopf2i_ham_quantize_expand_kernel(
    const float* __restrict__ q_shadow,
    const float* __restrict__ quats_f32,
    const uint8_t* __restrict__ coset_table,
    const int8_t* __restrict__ z_phi_a,
    const int8_t* __restrict__ z_phi_b,
    float* __restrict__ deq,
    int8_t* __restrict__ w8_a,
    int8_t* __restrict__ w8_b,
    uint16_t* __restrict__ g_plane,
    uint8_t* __restrict__ idx_plane,
    uint8_t* __restrict__ q_plane,
    int32_t* __restrict__ overflow_count,
    int32_t* __restrict__ bad_bound,
    float* __restrict__ recon_accum,
    const uint8_t* __restrict__ rg_touched,
    int32_t N,
    int32_t K,
    int32_t r,
    int32_t fibre_mode
) {
    hopf2i_ham_quantize_expand_body<float>(
        q_shadow, quats_f32, coset_table, z_phi_a, z_phi_b,
        deq, w8_a, w8_b, g_plane, idx_plane, q_plane,
        overflow_count, bad_bound, recon_accum, rg_touched, N, K, r, fibre_mode
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void hopf2i_ham_quantize_expand_q15_kernel(
    const int16_t* __restrict__ q_w_q15,
    const float* __restrict__ quats_f32,
    const uint8_t* __restrict__ coset_table,
    const int8_t* __restrict__ z_phi_a,
    const int8_t* __restrict__ z_phi_b,
    float* __restrict__ deq,
    int8_t* __restrict__ w8_a,
    int8_t* __restrict__ w8_b,
    uint16_t* __restrict__ g_plane,
    uint8_t* __restrict__ idx_plane,
    uint8_t* __restrict__ q_plane,
    int32_t* __restrict__ overflow_count,
    int32_t* __restrict__ bad_bound,
    float* __restrict__ recon_accum,
    const uint8_t* __restrict__ rg_touched,
    int32_t N,
    int32_t K,
    int32_t r,
    int32_t fibre_mode
) {
    hopf2i_ham_quantize_expand_body<int16_t>(
        q_w_q15, quats_f32, coset_table, z_phi_a, z_phi_b,
        deq, w8_a, w8_b, g_plane, idx_plane, q_plane,
        overflow_count, bad_bound, recon_accum, rg_touched, N, K, r, fibre_mode
    );
}

/// Pure-integer INT8 WMMA Stage 2B forward kernel body (0 FP ops in PTX, 0 spills):
/// MODE 0 (up):   saved_hidden & hq8 epilogue matching expert_fwd_i8_body<0>.
/// MODE 1 (down): contrib epilogue matching expert_fwd_i8_body<1>.
/// MODE 2 (raw):  writes raw int64 dot products to `out_i64` for `--verify-stage2b-ham` and `--moe-2i2i`.
template <int MODE, int TOK_DIV>
__device__ __forceinline__ void hopf2i_ham_fwd_i8_body(
    const int8_t* __restrict__ a_src,
    const int8_t* __restrict__ w8_a,
    const int8_t* __restrict__ w8_b,
    const uint16_t* __restrict__ g_plane,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ expert_w_q15,
    int32_t* __restrict__ saved_hidden,
    int8_t* __restrict__ hq8,
    int32_t* __restrict__ contrib,
    int64_t* __restrict__ out_i64,
    int32_t N,
    int32_t K
) {
    using namespace nvcuda;
    __shared__ __align__(32) int8_t As[4][64][16];
    __shared__ __align__(32) int8_t Bs[4][64][16];
    __shared__ __align__(32) int32_t Ps_a[64][72];
    __shared__ __align__(32) int32_t Ps_b[64][72];
    __shared__ int64_t Gs[16];

    const int e = static_cast<int>(blockIdx.x);
    const int n0 = static_cast<int>(blockIdx.y) * 64;
    const int s0 = starts[e], s1 = starts[e + 1];
    const int warp = threadIdx.x >> 5;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int ngr = K >> 6;

    const int8_t* we_a = w8_a + static_cast<size_t>(e) * N * K;
    const int8_t* we_b = w8_b + static_cast<size_t>(e) * N * K;
    const uint16_t* ge = g_plane + static_cast<size_t>(e) * (N >> 2) * ngr;

    for (int mt = s0; mt < s1; mt += 64) {
        int64_t tot[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) tot[j] = 0;

        for (int kc = 0; kc < ngr; ++kc) {
            // Load activation A tile (once per kc) and weight w8_a tile into Bs
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int ch = threadIdx.x + l * 128;
                const int row = ch >> 2, col = (ch & 3) * 16;
                const int s = mt + row;
                int4 av = make_int4(0, 0, 0, 0);
                if (s < s1) {
                    const int route = perm[s];
                    const size_t arow = (MODE == 1 || TOK_DIV == 1)
                        ? static_cast<size_t>(route)
                        : ((TOK_DIV == 2) ? static_cast<size_t>(route >> 1) : static_cast<size_t>(route / TOK_DIV));
                    av = *reinterpret_cast<const int4*>(a_src + arow * K + kc * 64 + col);
                }
                *reinterpret_cast<int4*>(&As[col >> 4][row][0]) = av;
                *reinterpret_cast<int4*>(&Bs[col >> 4][row][0]) =
                    *reinterpret_cast<const int4*>(we_a + static_cast<size_t>(n0 + row) * K + kc * 64 + col);
            }
            if (threadIdx.x < 16) {
                Gs[threadIdx.x] = static_cast<int64_t>(ge[static_cast<size_t>((n0 >> 2) + threadIdx.x) * ngr + kc]);
            }
            __syncthreads();

            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, int> ca[2][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::fill_fragment(ca[i][j], 0);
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
                        for (int j = 0; j < 2; ++j) wmma::mma_sync(ca[i][j], fa[i], fb[j], ca[i][j]);
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j)
                        wmma::store_matrix_sync(&Ps_a[wm + i * 16][wn + j * 16], ca[i][j], 72, wmma::mem_row_major);
            }
            __syncthreads();

            // Load weight w8_b tile into Bs (As stays unchanged in SMEM!)
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int ch = threadIdx.x + l * 128;
                const int row = ch >> 2, col = (ch & 3) * 16;
                *reinterpret_cast<int4*>(&Bs[col >> 4][row][0]) =
                    *reinterpret_cast<const int4*>(we_b + static_cast<size_t>(n0 + row) * K + kc * 64 + col);
            }
            __syncthreads();

            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, int> cb[2][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::fill_fragment(cb[i][j], 0);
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
                        for (int j = 0; j < 2; ++j) wmma::mma_sync(cb[i][j], fa[i], fb[j], cb[i][j]);
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j)
                        wmma::store_matrix_sync(&Ps_b[wm + i * 16][wn + j * 16], cb[i][j], 72, wmma::mem_row_major);
            }
            __syncthreads();

            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int x = threadIdx.x + j * 128;
                const int m = x >> 6, nn = x & 63;
                const int64_t sum_a = static_cast<int64_t>(Ps_a[m][nn]);
                const int64_t sum_b = static_cast<int64_t>(Ps_b[m][nn]);
                const int64_t group_zphi_q15 = (sum_a << 15) + sum_b * 53020LL;
                tot[j] += (group_zphi_q15 * Gs[nn >> 2]) >> 15;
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
                    const int64_t h = acc >> 16;
                    hv = (h >= 4096) ? 4096 : static_cast<int32_t>(h);
                }
                if (saved_hidden != nullptr) saved_hidden[o] = hv;
                int32_t mag = 0;
                if (hv > 0) {
                    mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                }
                hq8[o] = static_cast<int8_t>(mag);
            } else if (MODE == 1) {
                const int64_t scaled = acc >> 18;
                contrib[o] = static_cast<int32_t>((scaled * static_cast<int64_t>(expert_w_q15[route])) >> 15);
            } else {
                out_i64[o] = acc;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void hopf2i_ham_fwd_i8_up_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ up_w8_a,
    const int8_t* __restrict__ up_w8_b,
    const uint16_t* __restrict__ up_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int32_t* __restrict__ saved_hidden,
    int8_t* __restrict__ hq8,
    int32_t inter,
    int32_t d_model
) {
    hopf2i_ham_fwd_i8_body<0, 2>(act_i8, up_w8_a, up_w8_b, up_g, perm, starts, nullptr, saved_hidden, hq8, nullptr, nullptr, inter, d_model);
}

extern "C" __global__ __launch_bounds__(128) void hopf2i_ham_fwd_i8_down_kernel(
    const int8_t* __restrict__ hq8,
    const int8_t* __restrict__ down_w8_a,
    const int8_t* __restrict__ down_w8_b,
    const uint16_t* __restrict__ down_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ expert_w_q15,
    int32_t* __restrict__ contrib,
    int32_t d_model,
    int32_t inter
) {
    hopf2i_ham_fwd_i8_body<1, 1>(hq8, down_w8_a, down_w8_b, down_g, perm, starts, expert_w_q15, nullptr, nullptr, contrib, nullptr, d_model, inter);
}

extern "C" __global__ __launch_bounds__(128) void hopf2i_ham_fwd_i8_raw_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ w8_a,
    const int8_t* __restrict__ w8_b,
    const uint16_t* __restrict__ g_plane,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int64_t* __restrict__ out_i64,
    int32_t N,
    int32_t K
) {
    hopf2i_ham_fwd_i8_body<2, 1>(act_i8, w8_a, w8_b, g_plane, perm, starts, nullptr, nullptr, nullptr, nullptr, out_i64, N, K);
}

extern "C" __global__ __launch_bounds__(128) void moe_2i2i_ham2_up_raw_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ up_w8_a,
    const int8_t* __restrict__ up_w8_b,
    const uint16_t* __restrict__ up_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int64_t* __restrict__ out_i64,
    int32_t inter,
    int32_t d_model
) {
    hopf2i_ham_fwd_i8_body<2, 12>(act_i8, up_w8_a, up_w8_b, up_g, perm, starts, nullptr, nullptr, nullptr, nullptr, out_i64, inter, d_model);
}

/// Reconstructs `q_shadow` (`r = 2`), exact `Z[phi]` `w8_a`/`w8_b`, and `deq` directly from uploaded
/// canonical `idx_plane` (`48 B/group`), `q_plane` (`16 B/group`), and `g_plane` (`2 B/group`) for UORL v10 Ham2 `--resume`.
/// Grid: (ceil(num_groups / 16), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void hopf2i_ham_resume_expand_kernel(
    const uint8_t* __restrict__ idx_plane, // [(N/4)*(K/64)*48]
    const uint8_t* __restrict__ q_plane,   // [(N/4)*(K/64)*16]
    const uint16_t* __restrict__ g_plane,  // [(N/4)*(K/64)]
    const float* __restrict__ quats_f32,   // [120, 4]
    const int8_t* __restrict__ z_phi_a,    // [120, 4]
    const int8_t* __restrict__ z_phi_b,    // [120, 4]
    float* __restrict__ q_shadow,          // [(N/4)*(K/4)*2*4]
    float* __restrict__ deq,               // [N, K]
    int8_t* __restrict__ w8_a,             // [N, K]
    int8_t* __restrict__ w8_b,             // [N, K]
    int32_t* __restrict__ bad_bound,       // [1]
    int32_t N,
    int32_t K
) {
    __shared__ float s_quats[120][4];
    __shared__ int8_t s_za[120][4];
    __shared__ int8_t s_zb[120][4];

    for (int i = threadIdx.x; i < 480; i += blockDim.x) {
        s_quats[0][i] = quats_f32[i];
        s_za[0][i] = z_phi_a[i];
        s_zb[0][i] = z_phi_b[i];
    }
    __syncthreads();

    const int32_t gidx = static_cast<int32_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    const int b = threadIdx.x & 15;
    const int32_t g_cols = K >> 6;
    const int32_t num_groups = (N >> 2) * g_cols;
    if (gidx >= num_groups) return;

    const int32_t rg = gidx / g_cols;
    const int32_t cg = gidx - rg * g_cols;

    const uint16_t g_u16 = g_plane[gidx];
    const uint8_t q_byte = q_plane[static_cast<size_t>(gidx) * 16 + b];
    const size_t ig = static_cast<size_t>(gidx) * 48;
    const uint8_t i0_1 = idx_plane[ig + b];
    const uint8_t i0_2 = idx_plane[ig + 16 + b];
    const uint8_t i1_1 = idx_plane[ig + 32 + b];
    const int32_t q0_val = static_cast<int32_t>(q_byte & 0x0F);
    const int32_t q1_val = static_cast<int32_t>((q_byte >> 4) & 0x07);

    const float gs = static_cast<float>(g_u16) / 131072.0f;
    float q0_rec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (g_u16 != 0 && q0_val != 0 && i0_1 < 120) {
        const float g2 = 0.5f * static_cast<float>(q0_val) * gs;
        for (int k = 0; k < 4; ++k) {
            q0_rec[k] = g2 * (2.0f * s_quats[i0_1][k] + ((i0_2 < 120) ? s_quats[i0_2][k] : 0.0f));
        }
    }
    float q1_rec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (g_u16 != 0 && q1_val != 0 && i1_1 < 120) {
        const float g1s = static_cast<float>(q1_val) * gs;
        for (int k = 0; k < 4; ++k) {
            q1_rec[k] = g1s * s_quats[i1_1][k];
        }
    }

    const size_t blk = static_cast<size_t>(gidx) * 16 + b;
    const size_t qoff = blk * 8;
    for (int k = 0; k < 4; ++k) {
        q_shadow[qoff + k] = q0_rec[k];
        q_shadow[qoff + 4 + k] = q1_rec[k];
    }

    const size_t r0 = static_cast<size_t>(rg) << 2;
    const size_t c0 = (static_cast<size_t>(cg) << 6) + (b << 2);
    if (g_u16 == 0) {
        for (int rr = 0; rr < 4; ++rr) {
            const size_t off = (r0 + rr) * K + c0;
            *reinterpret_cast<float4*>(deq + off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<int32_t*>(w8_a + off) = 0;
            *reinterpret_cast<int32_t*>(w8_b + off) = 0;
        }
        return;
    }

    int32_t qa0[4] = {0, 0, 0, 0}, qb0[4] = {0, 0, 0, 0};
    if (q0_val != 0 && i0_1 < 120) {
        const int8_t* a1 = s_za[i0_1];
        const int8_t* b1 = s_zb[i0_1];
        const int8_t* a2 = (i0_2 < 120) ? s_za[i0_2] : nullptr;
        const int8_t* b2 = (i0_2 < 120) ? s_zb[i0_2] : nullptr;
        for (int k = 0; k < 4; ++k) {
            qa0[k] = q0_val * (2 * static_cast<int32_t>(a1[k]) + (a2 ? static_cast<int32_t>(a2[k]) : 0));
            qb0[k] = q0_val * (2 * static_cast<int32_t>(b1[k]) + (b2 ? static_cast<int32_t>(b2[k]) : 0));
        }
    }
    int32_t qa1[4] = {0, 0, 0, 0}, qb1[4] = {0, 0, 0, 0};
    if (q1_val != 0 && i1_1 < 120) {
        const int8_t* a1 = s_za[i1_1];
        const int8_t* b1 = s_zb[i1_1];
        for (int k = 0; k < 4; ++k) {
            qa1[k] = q1_val * (2 * static_cast<int32_t>(a1[k]));
            qb1[k] = q1_val * (2 * static_cast<int32_t>(b1[k]));
        }
    }

    const int32_t la0[4][4] = {
        {qa0[0], -qa0[1], -qa0[2], -qa0[3]},
        {qa0[1],  qa0[0], -qa0[3],  qa0[2]},
        {qa0[2],  qa0[3],  qa0[0], -qa0[1]},
        {qa0[3], -qa0[2],  qa0[1],  qa0[0]}
    };
    const int32_t lb0[4][4] = {
        {qb0[0], -qb0[1], -qb0[2], -qb0[3]},
        {qb0[1],  qb0[0], -qb0[3],  qb0[2]},
        {qb0[2],  qb0[3],  qb0[0], -qb0[1]},
        {qb0[3], -qb0[2],  qb0[1],  qb0[0]}
    };
    const int32_t la1[4][4] = {
        {qa1[0], -qa1[1], -qa1[2], -qa1[3]},
        {qa1[1],  qa1[0], -qa1[3],  qa1[2]},
        {qa1[2],  qa1[3],  qa1[0], -qa1[1]},
        {qa1[3], -qa1[2],  qa1[1],  qa1[0]}
    };
    const int32_t lb1[4][4] = {
        {qb1[0], -qb1[1], -qb1[2], -qb1[3]},
        {qb1[1],  qb1[0], -qb1[3],  qb1[2]},
        {qb1[2],  qb1[3],  qb1[0], -qb1[1]},
        {qb1[3], -qb1[2],  qb1[1],  qb1[0]}
    };

    const float g_f32 = static_cast<float>(g_u16);
    const float phi_approx = 53020.0f / 32768.0f;
    const float inv_524k = 1.0f / 524288.0f;
    int over_b = 0;

    for (int rr = 0; rr < 4; ++rr) {
        const int32_t va0 = la0[rr][0] + la1[rr][0];
        const int32_t va1 = la0[rr][1] + la1[rr][1];
        const int32_t va2 = la0[rr][2] - la1[rr][2];
        const int32_t va3 = la0[rr][3] - la1[rr][3];
        const int32_t vb0 = lb0[rr][0] + lb1[rr][0];
        const int32_t vb1 = lb0[rr][1] + lb1[rr][1];
        const int32_t vb2 = lb0[rr][2] - lb1[rr][2];
        const int32_t vb3 = lb0[rr][3] - lb1[rr][3];

        if (abs(va0) > 118 || abs(va1) > 118 || abs(va2) > 118 || abs(va3) > 118
            || abs(vb0) > 59 || abs(vb1) > 59 || abs(vb2) > 59 || abs(vb3) > 59) {
            over_b = 1;
        }

        const size_t off = (r0 + rr) * K + c0;
        const uint32_t pack_a = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(va0))))
            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(va1))) << 8)
            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(va2))) << 16)
            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(va3))) << 24);
        const uint32_t pack_b = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vb0))))
            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vb1))) << 8)
            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vb2))) << 16)
            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(vb3))) << 24);
        *reinterpret_cast<uint32_t*>(w8_a + off) = pack_a;
        *reinterpret_cast<uint32_t*>(w8_b + off) = pack_b;
        deq[off]     = g_f32 * (static_cast<float>(va0) + phi_approx * static_cast<float>(vb0)) * inv_524k;
        deq[off + 1] = g_f32 * (static_cast<float>(va1) + phi_approx * static_cast<float>(vb1)) * inv_524k;
        deq[off + 2] = g_f32 * (static_cast<float>(va2) + phi_approx * static_cast<float>(vb2)) * inv_524k;
        deq[off + 3] = g_f32 * (static_cast<float>(va3) + phi_approx * static_cast<float>(vb3)) * inv_524k;
    }
    if (over_b && bad_bound != nullptr) {
        atomicOr(bad_bound, 1);
    }
}

// ============================================================================
// Stage 3C: UOR-ADDR 0.41 bpw Cl(0,6) Tile Codebook QAT & 2I x 2I MoE Kernels
// ============================================================================

/// Initializes `cb_f32[K_tiles, 64]`, `cb_i8[K_tiles, 64]`, `cb_inv_norm[K_tiles]` from initial dense matrix weights
/// by striding representative `8x8` tiles, scaling to `[-127, 127]`, and canonicalizing under `Cl(0,6)` (`64` syms).
/// Grid: (K_tiles, 1, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void uor_addr_init_codebook_kernel(
    const float* __restrict__ w_shadow,     // [N, K]
    const uint8_t* __restrict__ cl_perm,    // [64, 8]
    const int8_t* __restrict__ cl_sign,     // [64, 8]
    float* __restrict__ cb_f32,             // [K_tiles, 64]
    int8_t* __restrict__ cb_i8,             // [K_tiles, 64]
    float* __restrict__ cb_inv_norm,        // [K_tiles]
    int32_t N,
    int32_t K,
    int32_t K_tiles
) {
    __shared__ uint8_t s_perm[64][8];
    __shared__ int8_t s_sign[64][8];
    __shared__ float s_w[64];
    __shared__ int8_t s_tile[64];
    __shared__ float s_sq[64];
    __shared__ uint32_t s_bsym;

    const int tid = static_cast<int>(blockIdx.x);
    if (tid >= K_tiles) return;
    const int k = threadIdx.x;
    const int lr = k >> 3;
    const int lc = k & 7;

    for (int i = 0; i < 8; ++i) {
        s_perm[k][i] = cl_perm[k * 8 + i];
        s_sign[k][i] = cl_sign[k * 8 + i];
    }

    const size_t tiles_y = static_cast<size_t>(N >> 3);
    const size_t tiles_x = static_cast<size_t>(K >> 3);
    const size_t total_slots = tiles_y * tiles_x;
    const size_t slot = (static_cast<size_t>(tid) * total_slots) / static_cast<size_t>(K_tiles);
    const size_t ty = slot / tiles_x;
    const size_t tx = slot - ty * tiles_x;
    const float fv = w_shadow[(ty * 8 + lr) * K + tx * 8 + lc];
    s_w[k] = fabsf(fv);
    __syncthreads();

    for (int stride = 32; stride > 0; stride >>= 1) {
        if (k < stride) {
            if (s_w[k + stride] > s_w[k]) s_w[k] = s_w[k + stride];
        }
        __syncthreads();
    }
    const float max_abs = s_w[0];
    if (max_abs <= 1e-12f) {
        const int32_t v = (((lr * 7 - lc * 3 + ((tid + lr + lc) % 11)) % 15) - 7) * 16;
        s_tile[k] = static_cast<int8_t>(v == 0 ? 16 : v);
    } else {
        const int32_t q = p13_clamp_i32(static_cast<int64_t>(rintf(fv * (127.0f / max_abs))), -127, 127);
        s_tile[k] = static_cast<int8_t>(q);
    }
    __syncthreads();

    if (k == 0) {
        uint8_t best_sym = 0;
        for (int sym = 1; sym < 64; ++sym) {
            bool is_less = false;
            for (int r = 0; r < 8; ++r) {
                bool decided = false;
                for (int c = 0; c < 8; ++c) {
                    const int8_t vc = static_cast<int8_t>(static_cast<int32_t>(s_sign[sym][c]) * static_cast<int32_t>(s_tile[r * 8 + s_perm[sym][c]]));
                    const int8_t vb = static_cast<int8_t>(static_cast<int32_t>(s_sign[best_sym][c]) * static_cast<int32_t>(s_tile[r * 8 + s_perm[best_sym][c]]));
                    if (vc != vb) {
                        is_less = (vc < vb);
                        decided = true;
                        break;
                    }
                }
                if (decided) break;
            }
            if (is_less) best_sym = static_cast<uint8_t>(sym);
        }
        s_bsym = static_cast<uint32_t>(best_sym);
    }
    __syncthreads();
    const uint8_t bsym = static_cast<uint8_t>(s_bsym);
    const int8_t cval = static_cast<int8_t>(static_cast<int32_t>(s_sign[bsym][lc]) * static_cast<int32_t>(s_tile[lr * 8 + s_perm[bsym][lc]]));
    cb_f32[static_cast<size_t>(tid) * 64 + k] = static_cast<float>(cval);
    cb_i8[static_cast<size_t>(tid) * 64 + k] = cval;
    s_sq[k] = static_cast<float>(static_cast<int32_t>(cval) * static_cast<int32_t>(cval));
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (k < stride) s_sq[k] += s_sq[k + stride];
        __syncthreads();
    }
    if (k == 0) {
        cb_inv_norm[tid] = (s_sq[0] > 0.0f) ? rsqrtf(s_sq[0]) : 0.0f;
    }
}

/// Quantizes `[N, K]` `w_shadow` into `0.41 bpw` raw `UOR-ADDR` tile slots (`tile_id: u16`, `sym: u8`, `q_tile: u8`,
/// shared `g_u16` per 64-tile group) via `Cl(0,6)` 64-sym canonicalization + `__dp4a` codebook search, and expands `w8` & `deq`.
/// Grid: (ceil(num_slots / 256), 1, 1), Block: (256, 1, 1). Zero stack frame, zero register spills.
extern "C" __global__ __launch_bounds__(256, 2) void uor_addr_quantize_expand_kernel(
    const float* __restrict__ w_shadow,     // [N, K]
    const int8_t* __restrict__ cb_i8,       // [K_tiles, 64]
    const float* __restrict__ cb_inv_norm,  // [K_tiles]
    const uint8_t* __restrict__ cl_perm,    // [64, 8]
    const int8_t* __restrict__ cl_sign,     // [64, 8]
    const uint8_t* __restrict__ cl_inv,     // [64]
    float* __restrict__ deq,                // [N, K] (nullable)
    int8_t* __restrict__ w8_out,            // [N, K]
    uint16_t* __restrict__ tile_ids,        // [num_slots]
    uint8_t* __restrict__ syms,             // [num_slots]
    uint8_t* __restrict__ q_tiles,          // [num_slots]
    uint16_t* __restrict__ g_plane,         // [num_slots / 64]
    int32_t* __restrict__ overflow_count,   // [1] (nullable)
    float* __restrict__ recon_accum,        // [2] (nullable)
    int32_t N,
    int32_t K,
    int32_t K_tiles
) {
    // Union SMEM (16 KB): int8_t[256][64] during canonicalize, then int32_t[256][16] during dp4a codebook loop.
    __shared__ __align__(16) int32_t s_buf[4096];
    __shared__ float s_cb_inv[256];
    __shared__ uint8_t s_cl_perm[64][8];
    __shared__ int8_t s_cl_sign[64][8];
    __shared__ uint8_t s_cl_inv[64];
    __shared__ float s_grp_max[4][2];
    __shared__ int32_t s_grp_nz[4][2];

    if (threadIdx.x < 64) {
        const int s = threadIdx.x;
        s_cl_inv[s] = cl_inv[s];
        for (int c = 0; c < 8; ++c) {
            s_cl_perm[s][c] = cl_perm[s * 8 + c];
            s_cl_sign[s][c] = cl_sign[s * 8 + c];
        }
    }
    __syncthreads();

    const size_t tiles_x = static_cast<size_t>(K >> 3);
    const size_t num_slots = static_cast<size_t>(N >> 3) * tiles_x;
    const size_t slot = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const bool active = (slot < num_slots);
    const size_t ty = active ? (slot / tiles_x) : 0;
    const size_t tx = active ? (slot - ty * tiles_x) : 0;
    const size_t r0 = ty << 3;
    const size_t c0 = tx << 3;

    float t_max = 0.0f;
    if (active) {
        for (int lr = 0; lr < 8; ++lr) {
            const float* row = w_shadow + (r0 + lr) * K + c0;
            for (int lc = 0; lc < 8; ++lc) {
                const float a = fabsf(row[lc]);
                if (a > t_max) t_max = a;
            }
        }
    }

    int8_t* my_raw = reinterpret_cast<int8_t*>(s_buf) + threadIdx.x * 64;
    if (active && t_max > 1e-12f) {
        const float inv_t = 127.0f / t_max;
        for (int lr = 0; lr < 8; ++lr) {
            const float* row = w_shadow + (r0 + lr) * K + c0;
            for (int lc = 0; lc < 8; ++lc) {
                const int32_t q = p13_clamp_i32(static_cast<int64_t>(rintf(row[lc] * inv_t)), -127, 127);
                my_raw[lr * 8 + lc] = static_cast<int8_t>(q);
            }
        }
    } else {
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            reinterpret_cast<int32_t*>(my_raw)[w] = 0;
        }
    }

    uint8_t best_sym = 0;
    if (active && t_max > 1e-12f) {
        for (int sym = 1; sym < 64; ++sym) {
            const uint8_t* p_cur = s_cl_perm[sym];
            const int8_t* s_cur = s_cl_sign[sym];
            const uint8_t* p_best = s_cl_perm[best_sym];
            const int8_t* s_best = s_cl_sign[best_sym];
            bool is_less = false;
            for (int lr = 0; lr < 8; ++lr) {
                const int8_t* rptr = my_raw + lr * 8;
                bool decided = false;
                for (int lc = 0; lc < 8; ++lc) {
                    const int8_t vc = static_cast<int8_t>(static_cast<int32_t>(s_cur[lc]) * static_cast<int32_t>(rptr[p_cur[lc]]));
                    const int8_t vb = static_cast<int8_t>(static_cast<int32_t>(s_best[lc]) * static_cast<int32_t>(rptr[p_best[lc]]));
                    if (vc != vb) {
                        is_less = (vc < vb);
                        decided = true;
                        break;
                    }
                }
                if (decided) break;
            }
            if (is_less) best_sym = static_cast<uint8_t>(sym);
        }
    }

    int32_t t_pack[16];
    {
        const uint8_t* p_b = s_cl_perm[best_sym];
        const int8_t* s_b = s_cl_sign[best_sym];
        #pragma unroll
        for (int lr = 0; lr < 8; ++lr) {
            const int8_t* rptr = my_raw + lr * 8;
            const int8_t v0 = static_cast<int8_t>(static_cast<int32_t>(s_b[0]) * rptr[p_b[0]]);
            const int8_t v1 = static_cast<int8_t>(static_cast<int32_t>(s_b[1]) * rptr[p_b[1]]);
            const int8_t v2 = static_cast<int8_t>(static_cast<int32_t>(s_b[2]) * rptr[p_b[2]]);
            const int8_t v3 = static_cast<int8_t>(static_cast<int32_t>(s_b[3]) * rptr[p_b[3]]);
            const int8_t v4 = static_cast<int8_t>(static_cast<int32_t>(s_b[4]) * rptr[p_b[4]]);
            const int8_t v5 = static_cast<int8_t>(static_cast<int32_t>(s_b[5]) * rptr[p_b[5]]);
            const int8_t v6 = static_cast<int8_t>(static_cast<int32_t>(s_b[6]) * rptr[p_b[6]]);
            const int8_t v7 = static_cast<int8_t>(static_cast<int32_t>(s_b[7]) * rptr[p_b[7]]);
            t_pack[lr * 2] = static_cast<int32_t>(
                static_cast<uint32_t>(static_cast<uint8_t>(v0))
                | (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8)
                | (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16)
                | (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24));
            t_pack[lr * 2 + 1] = static_cast<int32_t>(
                static_cast<uint32_t>(static_cast<uint8_t>(v4))
                | (static_cast<uint32_t>(static_cast<uint8_t>(v5)) << 8)
                | (static_cast<uint32_t>(static_cast<uint8_t>(v6)) << 16)
                | (static_cast<uint32_t>(static_cast<uint8_t>(v7)) << 24));
        }
    }
    __syncthreads();

    uint16_t best_tid = 0;
    float best_sc = -1e30f;
    const int32_t* cb_i32 = reinterpret_cast<const int32_t*>(cb_i8);
    for (int chunk = 0; chunk < K_tiles; chunk += 256) {
        const int clen = min(256, K_tiles - chunk);
        for (int idx = threadIdx.x; idx < clen * 16; idx += 256) {
            const int k_loc = idx >> 4;
            const int w = idx & 15;
            s_buf[k_loc * 16 + w] = cb_i32[(chunk + k_loc) * 16 + w];
        }
        if (threadIdx.x < clen) {
            s_cb_inv[threadIdx.x] = cb_inv_norm[chunk + threadIdx.x];
        }
        __syncthreads();

        if (active && t_max > 1e-12f) {
            for (int k = 0; k < clen; ++k) {
                const int32_t* cw = &s_buf[k * 16];
                int32_t dot = 0;
                #pragma unroll
                for (int w = 0; w < 16; ++w) {
                    dot = __dp4a(t_pack[w], cw[w], dot);
                }
                const float sc = static_cast<float>(dot) * s_cb_inv[k];
                if (sc > best_sc) {
                    best_sc = sc;
                    best_tid = static_cast<uint16_t>(chunk + k);
                }
            }
        }
        __syncthreads();
    }

    float alpha_opt = 0.0f;
    if (active && t_max > 1e-12f && best_sc > 0.0f) {
        const uint8_t inv_sym = s_cl_inv[best_sym];
        const uint8_t* p_inv = s_cl_perm[inv_sym];
        const int8_t* s_inv = s_cl_sign[inv_sym];
        const int8_t* c_ptr = cb_i8 + static_cast<size_t>(best_tid) * 64;
        float dot_wf = 0.0f;
        float norm2_c = 0.0f;
        for (int lr = 0; lr < 8; ++lr) {
            const float* wrow = w_shadow + (r0 + lr) * K + c0;
            const int8_t* crow = c_ptr + lr * 8;
            for (int lc = 0; lc < 8; ++lc) {
                const int32_t cv = static_cast<int32_t>(s_inv[lc]) * static_cast<int32_t>(crow[p_inv[lc]]);
                const float cf = static_cast<float>(cv);
                dot_wf += wrow[lc] * cf;
                norm2_c += cf * cf;
            }
        }
        if (norm2_c > 0.0f && dot_wf > 0.0f) {
            alpha_opt = dot_wf / norm2_c;
        }
    }

    // 64-tile group max reduction across 2 contiguous warps (64 threads per group)
    float wmax = alpha_opt;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFU, wmax, off);
        if (o > wmax) wmax = o;
    }
    const int grp = (threadIdx.x >> 6) & 3;
    const int half_w = (threadIdx.x >> 5) & 1;
    if ((threadIdx.x & 31) == 0) {
        s_grp_max[grp][half_w] = wmax;
    }
    __syncthreads();

    const float mg = fmaxf(s_grp_max[grp][0], s_grp_max[grp][1]);
    const int64_t g_raw = static_cast<int64_t>(rintf(mg * (16.0f / 15.0f) * 524288.0f));
    if (active && overflow_count != nullptr && g_raw > 32767LL && (threadIdx.x & 63) == 0) {
        atomicAdd(overflow_count, 1);
    }
    uint16_t g_u16 = static_cast<uint16_t>((g_raw < 0) ? 0 : ((g_raw > 32767) ? 32767 : g_raw));
    const float gs = static_cast<float>(g_u16) / 524288.0f;
    int32_t q_tile = (active && g_u16 != 0 && gs > 0.0f)
        ? p13_clamp_i32(static_cast<int64_t>(rintf(alpha_opt * 16.0f / gs)), 0, 15)
        : 0;
    if (q_tile == 0) {
        best_tid = 0;
        best_sym = 0;
    }

    int nz = (q_tile > 0) ? 1 : 0;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        nz |= __shfl_xor_sync(0xFFFFFFFFU, nz, off);
    }
    if ((threadIdx.x & 31) == 0) {
        s_grp_nz[grp][half_w] = nz;
    }
    __syncthreads();
    if ((s_grp_nz[grp][0] | s_grp_nz[grp][1]) == 0) {
        g_u16 = 0;
        q_tile = 0;
        best_tid = 0;
        best_sym = 0;
    }

    if (!active) return;

    tile_ids[slot] = best_tid;
    syms[slot] = best_sym;
    q_tiles[slot] = static_cast<uint8_t>(q_tile);
    if ((threadIdx.x & 63) == 0) {
        g_plane[slot >> 6] = g_u16;
    }

    const float g_f32 = static_cast<float>(g_u16) * (1.0f / 524288.0f);
    const uint8_t inv_sym = s_cl_inv[best_sym];
    const uint8_t* p_inv = s_cl_perm[inv_sym];
    const int8_t* s_inv = s_cl_sign[inv_sym];
    const int8_t* c_ptr = cb_i8 + static_cast<size_t>(best_tid) * 64;

    float err_sq = 0.0f;
    float ref_sq = 0.0f;
    for (int lr = 0; lr < 8; ++lr) {
        const size_t row_off = (r0 + lr) * K + c0;
        const float* wrow = w_shadow + row_off;
        const int8_t* crow = c_ptr + lr * 8;
        int8_t* wdst = w8_out + row_off;
        float* ddst = (deq != nullptr) ? (deq + row_off) : nullptr;
        for (int lc = 0; lc < 8; ++lc) {
            int8_t w8v = 0;
            float dv = 0.0f;
            if (g_u16 != 0 && q_tile != 0) {
                const int32_t dec = static_cast<int32_t>(s_inv[lc]) * static_cast<int32_t>(crow[p_inv[lc]]);
                w8v = static_cast<int8_t>((q_tile * dec) / 16);
                dv = g_f32 * static_cast<float>(w8v);
            }
            wdst[lc] = w8v;
            if (ddst != nullptr) ddst[lc] = dv;
            if (recon_accum != nullptr) {
                const float worig = wrow[lc];
                const float diff = dv - worig;
                err_sq += diff * diff;
                ref_sq += worig * worig;
            }
        }
    }
    if (recon_accum != nullptr) {
        atomicAdd(&recon_accum[0], err_sq);
        atomicAdd(&recon_accum[1], ref_sq);
    }
}

/// AdamW update over dense float shadows for UOR-ADDR (`[-0.75, 0.75]`), matching `adamw_ste_commit_v10_kernel`.
/// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void uor_addr_adamw_update_kernel(
    float* __restrict__ w_shadow,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grad,
    int32_t rows,
    int32_t cols,
    float lr,
    float inv_tokens,
    float wd,
    float bc1_inv,
    float bc2_inv
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const size_t roff = static_cast<size_t>(row) * cols;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-6f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const size_t idx = roff + c;
        float g = grad[idx] * inv_tokens;
        if (g == 0.0f) continue;
        g = fminf(fmaxf(g, -2.0f), 2.0f);
        float m = beta1 * m_buf[idx] + (1.0f - beta1) * g;
        float v = beta2 * v_buf[idx] + (1.0f - beta2) * g * g;
        m_buf[idx] = m;
        v_buf[idx] = v;
        const float mh = m * bc1_inv;
        const float vh = v * bc2_inv;
        float w = w_shadow[idx];
        w = w * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
        w_shadow[idx] = fminf(fmaxf(w, -0.75f), 0.75f);
    }
}

/// Accumulates analytical gradient into canonical codebook `dC[tile_id] += apply_cl06_forward(dW_tile * (q_tile / 16) * g_scale, sym)`.
/// Exact GPU match to `uor_r4_core::tilebank::UorAddrCodebookQat::uor_addr_codebook_bwd_accum`.
/// Grid: (ceil(num_slots / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void uor_addr_codebook_bwd_accum_kernel(
    const float* __restrict__ dw,           // [N, K]
    const uint16_t* __restrict__ tile_ids,  // [num_slots]
    const uint8_t* __restrict__ syms,       // [num_slots]
    const uint8_t* __restrict__ q_tiles,    // [num_slots]
    const uint16_t* __restrict__ g_plane,   // [num_slots / 64]
    const uint8_t* __restrict__ cl_perm,    // [64, 8]
    const int8_t* __restrict__ cl_sign,     // [64, 8]
    float* __restrict__ d_codebook,         // [K_tiles, 64]
    float g_scale_unit,
    int32_t N,
    int32_t K
) {
    __shared__ uint8_t s_perm[64][8];
    __shared__ int8_t s_sign[64][8];
    if (threadIdx.x < 64) {
        const int s = threadIdx.x;
        for (int c = 0; c < 8; ++c) {
            s_perm[s][c] = cl_perm[s * 8 + c];
            s_sign[s][c] = cl_sign[s * 8 + c];
        }
    }
    __syncthreads();

    const size_t tiles_x = static_cast<size_t>(K >> 3);
    const size_t num_slots = static_cast<size_t>(N >> 3) * tiles_x;
    const size_t slot = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (slot >= num_slots) return;

    const uint8_t qt = q_tiles[slot];
    const uint16_t gu = g_plane[slot >> 6];
    const float eff_scale = (static_cast<float>(gu) * g_scale_unit) * (static_cast<float>(qt) * (1.0f / 16.0f));
    if (eff_scale == 0.0f) return;

    const size_t tid = static_cast<size_t>(tile_ids[slot]);
    const uint8_t sym = syms[slot];
    const uint8_t* p = s_perm[sym];
    const int8_t* sg = s_sign[sym];
    const size_t ty = slot / tiles_x;
    const size_t tx = slot - ty * tiles_x;
    const size_t r0 = ty << 3;
    const size_t c0 = tx << 3;

    float* d_dst = d_codebook + tid * 64;
    for (int lr = 0; lr < 8; ++lr) {
        const float* dw_row = dw + (r0 + lr) * K + c0;
        float* c_row = d_dst + lr * 8;
        for (int lc = 0; lc < 8; ++lc) {
            const float v = static_cast<float>(sg[lc]) * dw_row[p[lc]] * eff_scale;
            atomicAdd(&c_row[lc], v);
        }
    }
}

/// Commits AdamW update on canonical codebook `cb_f32` (`[-127, 127]`), re-quantizes `cb_i8`, and recomputes `cb_inv_norm`.
/// Grid: (K_tiles, 1, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void uor_addr_codebook_adamw_commit_kernel(
    float* __restrict__ cb_f32,
    float* __restrict__ cb_m,
    float* __restrict__ cb_v,
    const float* __restrict__ d_cb,
    int8_t* __restrict__ cb_i8,
    float* __restrict__ cb_inv_norm,
    float lr,
    float inv_tokens,
    float bc1_inv,
    float bc2_inv,
    int32_t K_tiles
) {
    __shared__ float s_sq[64];
    const int tid = static_cast<int>(blockIdx.x);
    if (tid >= K_tiles) return;
    const int k = threadIdx.x;
    const size_t idx = static_cast<size_t>(tid) * 64 + k;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-6f;
    const float cb_lr = lr * 128.0f;
    float g = d_cb[idx] * inv_tokens;
    float c = cb_f32[idx];
    if (g != 0.0f) {
        g = fminf(fmaxf(g, -2.0f), 2.0f);
        float m = beta1 * cb_m[idx] + (1.0f - beta1) * g;
        float v = beta2 * cb_v[idx] + (1.0f - beta2) * g * g;
        cb_m[idx] = m;
        cb_v[idx] = v;
        const float mh = m * bc1_inv;
        const float vh = v * bc2_inv;
        c = c - cb_lr * mh / (sqrtf(vh) + eps);
        c = fminf(fmaxf(c, -127.0f), 127.0f);
        cb_f32[idx] = c;
    }
    const int8_t ci = static_cast<int8_t>(p13_clamp_i32(static_cast<int64_t>(rintf(c)), -127, 127));
    cb_i8[idx] = ci;
    s_sq[k] = static_cast<float>(static_cast<int32_t>(ci) * static_cast<int32_t>(ci));
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (k < stride) s_sq[k] += s_sq[k + stride];
        __syncthreads();
    }
    if (k == 0) {
        cb_inv_norm[tid] = (s_sq[0] > 0.0f) ? rsqrtf(s_sq[0]) : 0.0f;
    }
}

/// Pure-integer INT8 WMMA UOR-ADDR 0.41 bpw forward kernel body (0 FP ops in PTX, 0 spills):
/// MODE 0 (up):   saved_hidden & hq8 epilogue.
/// MODE 1 (down): contrib epilogue.
/// MODE 2 (raw):  writes raw int64 dot products to `out_i64` matching `matvec_uor_addr_exact`.
template <int MODE, int TOK_DIV>
__device__ __forceinline__ void uor_addr_fwd_i8_body(
    const int8_t* __restrict__ a_src,
    const int8_t* __restrict__ w8,
    const uint16_t* __restrict__ g_plane,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ expert_w_q15,
    int32_t* __restrict__ saved_hidden,
    int8_t* __restrict__ hq8,
    int32_t* __restrict__ contrib,
    int64_t* __restrict__ out_i64,
    int32_t N,
    int32_t K
) {
    using namespace nvcuda;
    __shared__ __align__(32) int8_t As[4][64][16];
    __shared__ __align__(32) int8_t Bs[4][64][16];
    __shared__ __align__(32) int32_t Ps[64][72];
    __shared__ int64_t Gs[8];

    const int e = static_cast<int>(blockIdx.x);
    const int n0 = static_cast<int>(blockIdx.y) * 64;
    const int s0 = starts[e], s1 = starts[e + 1];
    const int warp = threadIdx.x >> 5;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int ngr = K >> 6;
    const size_t gpe = (static_cast<size_t>(N >> 3) * static_cast<size_t>(ngr)) >> 3;

    const int8_t* we = w8 + static_cast<size_t>(e) * N * K;
    const uint16_t* ge = g_plane + static_cast<size_t>(e) * gpe;

    for (int mt = s0; mt < s1; mt += 64) {
        int64_t tot[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) tot[j] = 0;

        for (int kc = 0; kc < ngr; ++kc) {
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int ch = threadIdx.x + l * 128;
                const int row = ch >> 2, col = (ch & 3) * 16;
                const int s = mt + row;
                int4 av = make_int4(0, 0, 0, 0);
                if (s < s1) {
                    const int route = perm[s];
                    const size_t arow = (MODE == 1 || TOK_DIV == 1)
                        ? static_cast<size_t>(route)
                        : ((TOK_DIV == 2) ? static_cast<size_t>(route >> 1) : static_cast<size_t>(route / TOK_DIV));
                    av = *reinterpret_cast<const int4*>(a_src + arow * K + kc * 64 + col);
                }
                *reinterpret_cast<int4*>(&As[col >> 4][row][0]) = av;
                *reinterpret_cast<int4*>(&Bs[col >> 4][row][0]) =
                    *reinterpret_cast<const int4*>(we + static_cast<size_t>(n0 + row) * K + kc * 64 + col);
            }
            if (threadIdx.x < 8) {
                const int rt = (n0 >> 3) + threadIdx.x;
                const size_t g_idx = (static_cast<size_t>(rt) * ngr + kc) >> 3;
                Gs[threadIdx.x] = static_cast<int64_t>(ge[g_idx]);
            }
            __syncthreads();

            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[2][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0);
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
                        for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j)
                        wmma::store_matrix_sync(&Ps[wm + i * 16][wn + j * 16], acc[i][j], 72, wmma::mem_row_major);
            }
            __syncthreads();

            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int x = threadIdx.x + j * 128;
                const int m = x >> 6, nn = x & 63;
                tot[j] += static_cast<int64_t>(Ps[m][nn]) * Gs[nn >> 3];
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
                    const int64_t h = acc >> 16;
                    hv = (h >= 4096) ? 4096 : static_cast<int32_t>(h);
                }
                if (saved_hidden != nullptr) saved_hidden[o] = hv;
                int32_t mag = 0;
                if (hv > 0) {
                    mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                }
                hq8[o] = static_cast<int8_t>(mag);
            } else if (MODE == 1) {
                const int64_t scaled = acc >> 18;
                contrib[o] = static_cast<int32_t>((scaled * static_cast<int64_t>(expert_w_q15[route])) >> 15);
            } else {
                out_i64[o] = acc;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void uor_addr_fwd_i8_up_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ up_w8,
    const uint16_t* __restrict__ up_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int32_t* __restrict__ saved_hidden,
    int8_t* __restrict__ hq8,
    int32_t inter,
    int32_t d_model
) {
    uor_addr_fwd_i8_body<0, 2>(act_i8, up_w8, up_g, perm, starts, nullptr, saved_hidden, hq8, nullptr, nullptr, inter, d_model);
}

extern "C" __global__ __launch_bounds__(128) void uor_addr_fwd_i8_down_kernel(
    const int8_t* __restrict__ hq8,
    const int8_t* __restrict__ down_w8,
    const uint16_t* __restrict__ down_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ expert_w_q15,
    int32_t* __restrict__ contrib,
    int32_t d_model,
    int32_t inter
) {
    uor_addr_fwd_i8_body<1, 1>(hq8, down_w8, down_g, perm, starts, expert_w_q15, nullptr, nullptr, contrib, nullptr, d_model, inter);
}

extern "C" __global__ __launch_bounds__(128) void uor_addr_fwd_i8_raw_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ w8,
    const uint16_t* __restrict__ g_plane,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int64_t* __restrict__ out_i64,
    int32_t N,
    int32_t K
) {
    uor_addr_fwd_i8_body<2, 1>(act_i8, w8, g_plane, perm, starts, nullptr, nullptr, nullptr, nullptr, out_i64, N, K);
}

extern "C" __global__ __launch_bounds__(128) void moe_2i2i_uor_addr_up_raw_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ up_w8,
    const uint16_t* __restrict__ up_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int64_t* __restrict__ out_i64,
    int32_t inter,
    int32_t d_model
) {
    uor_addr_fwd_i8_body<2, 12>(act_i8, up_w8, up_g, perm, starts, nullptr, nullptr, nullptr, nullptr, out_i64, inter, d_model);
}

/// Product-key `2I x 2I` router (`2 x 120` -> top-`4 x 4` -> top-`6` of `14,400`) matching `stage3c.rs::ProductKey2I2IRouter` bit-for-bit.
/// Batch-tiled (`ROUTE_TK=16` tokens/CTA): loads each `w_r1`/`w_r2` element once per `16` tokens (`16x` HBM reduction)
/// with 100% identical dot-product order, tie-breaking, and pure-rational zero-`exp` gating weights.
/// Grid: (ceil(N / 16), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_route_kernel(
    const float* __restrict__ h_f32,          // [N, ro_dim] (nullable; reads h_i8 * (1/3) when null)
    const int8_t* __restrict__ h_i8,          // [N, ro_dim] (nullable)
    const float* __restrict__ w_r1,           // [120, half]
    const float* __restrict__ w_r2,           // [120, half]
    const float* __restrict__ b1,             // [120]
    const float* __restrict__ b2,             // [120]
    uint32_t* __restrict__ out_pairs_i1,      // [N * 6]
    uint32_t* __restrict__ out_pairs_i2,      // [N * 6]
    float* __restrict__ out_aff_f32,          // [N * 6] (nullable; unbiased raw_s1 + raw_s2)
    float* __restrict__ out_w_f32,            // [N * 6]
    int32_t* __restrict__ out_w_q15,          // [N * 6]
    uint32_t* __restrict__ out_expert_ids240, // [N * 12] (nullable)
    int32_t* __restrict__ out_w_q15_240,      // [N * 12] (nullable)
    uint32_t* __restrict__ counts_1,          // [120] (nullable)
    uint32_t* __restrict__ counts_2,          // [120] (nullable)
    int32_t N,
    int32_t ro_dim
) {
    static constexpr int ROUTE_TK = 16;
    const int n_base = static_cast<int>(blockIdx.x) * ROUTE_TK;
    if (n_base >= N) return;
    const int n_cnt = (N - n_base < ROUTE_TK) ? (N - n_base) : ROUTE_TK;
    const int half = ro_dim >> 1;
    const float inv_sqrt_half = rsqrtf(static_cast<float>(half));

    __shared__ union {
        float h[ROUTE_TK][512];
        struct {
            float raw1[ROUTE_TK][120];
            float raw2[ROUTE_TK][120];
            float s1[ROUTE_TK][120];
            float s2[ROUTE_TK][120];
        } sc;
    } s_u;
    __shared__ int32_t s_top1_i[ROUTE_TK][4];
    __shared__ float s_top1_s[ROUTE_TK][4];
    __shared__ int32_t s_top2_i[ROUTE_TK][4];
    __shared__ float s_top2_s[ROUTE_TK][4];
    __shared__ int32_t s_best_i1[ROUTE_TK][6];
    __shared__ int32_t s_best_i2[ROUTE_TK][6];
    __shared__ float s_best_s[ROUTE_TK][6];
    __shared__ float s_uk[ROUTE_TK][6];
    __shared__ int64_t s_uk_q16[ROUTE_TK][6];

    const int chunk_max = 256;
    float acc[ROUTE_TK];
    #pragma unroll
    for (int t = 0; t < ROUTE_TK; ++t) acc[t] = 0.0f;

    if (half <= chunk_max) {
        const int total_h = n_cnt * ro_dim;
        for (int idx = threadIdx.x; idx < total_h; idx += blockDim.x) {
            const int t = idx / ro_dim;
            const int j = idx - t * ro_dim;
            const size_t gidx = static_cast<size_t>(n_base + t) * ro_dim + j;
            s_u.h[t][j] = (h_f32 != nullptr) ? h_f32[gidx] : (static_cast<float>(h_i8[gidx]) * (1.0f / 3.0f));
        }
        __syncthreads();

        if (threadIdx.x < 240) {
            const int side = (threadIdx.x < 120) ? 0 : 1;
            const int i = side ? (threadIdx.x - 120) : threadIdx.x;
            const float* w_row = (side ? w_r2 : w_r1) + static_cast<size_t>(i) * half;
            const int h_off = side ? half : 0;
            for (int j = 0; j < half; ++j) {
                const float wv = w_row[j];
                if (n_cnt == ROUTE_TK) {
                    #pragma unroll
                    for (int t = 0; t < ROUTE_TK; ++t) acc[t] += wv * s_u.h[t][h_off + j];
                } else {
                    for (int t = 0; t < n_cnt; ++t) acc[t] += wv * s_u.h[t][h_off + j];
                }
            }
        }
        __syncthreads();
    } else {
        for (int j0 = 0; j0 < half; j0 += chunk_max) {
            const int jc = (half - j0 < chunk_max) ? (half - j0) : chunk_max;
            const int total_c = n_cnt * jc * 2;
            for (int idx = threadIdx.x; idx < total_c; idx += blockDim.x) {
                const int per_tok = jc * 2;
                const int t = idx / per_tok;
                const int rem = idx - t * per_tok;
                const int side = (rem < jc) ? 0 : 1;
                const int jj = side ? (rem - jc) : rem;
                const size_t gidx = static_cast<size_t>(n_base + t) * ro_dim + (side ? (half + j0 + jj) : (j0 + jj));
                s_u.h[t][side * chunk_max + jj] = (h_f32 != nullptr) ? h_f32[gidx] : (static_cast<float>(h_i8[gidx]) * (1.0f / 3.0f));
            }
            __syncthreads();

            if (threadIdx.x < 240) {
                const int side = (threadIdx.x < 120) ? 0 : 1;
                const int i = side ? (threadIdx.x - 120) : threadIdx.x;
                const float* w_row = (side ? w_r2 : w_r1) + static_cast<size_t>(i) * half + j0;
                const int h_off = side * chunk_max;
                for (int jj = 0; jj < jc; ++jj) {
                    const float wv = w_row[jj];
                    if (n_cnt == ROUTE_TK) {
                        #pragma unroll
                        for (int t = 0; t < ROUTE_TK; ++t) acc[t] += wv * s_u.h[t][h_off + jj];
                    } else {
                        for (int t = 0; t < n_cnt; ++t) acc[t] += wv * s_u.h[t][h_off + jj];
                    }
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x < 120) {
        const int i = threadIdx.x;
        const float bi = b1[i];
        for (int t = 0; t < n_cnt; ++t) {
            const float raw = acc[t] * inv_sqrt_half;
            s_u.sc.raw1[t][i] = raw;
            s_u.sc.s1[t][i] = raw + bi;
        }
    } else if (threadIdx.x < 240) {
        const int i = threadIdx.x - 120;
        const float bi = b2[i];
        for (int t = 0; t < n_cnt; ++t) {
            const float raw = acc[t] * inv_sqrt_half;
            s_u.sc.raw2[t][i] = raw;
            s_u.sc.s2[t][i] = raw + bi;
        }
    }
    __syncthreads();

    if (threadIdx.x < static_cast<uint32_t>(n_cnt)) {
        const int t = static_cast<int>(threadIdx.x);
        const int n = n_base + t;
        for (int s = 0; s < 4; ++s) {
            s_top1_i[t][s] = 0x7FFFFFFF; s_top1_s[t][s] = -1e38f;
            s_top2_i[t][s] = 0x7FFFFFFF; s_top2_s[t][s] = -1e38f;
        }
        for (int idx = 0; idx < 120; ++idx) {
            const float sc1 = s_u.sc.s1[t][idx];
            for (int slot = 0; slot < 4; ++slot) {
                if (sc1 > s_top1_s[t][slot] || (sc1 == s_top1_s[t][slot] && idx < s_top1_i[t][slot])) {
                    for (int j = 3; j > slot; --j) { s_top1_s[t][j] = s_top1_s[t][j - 1]; s_top1_i[t][j] = s_top1_i[t][j - 1]; }
                    s_top1_s[t][slot] = sc1; s_top1_i[t][slot] = idx;
                    break;
                }
            }
            const float sc2 = s_u.sc.s2[t][idx];
            for (int slot = 0; slot < 4; ++slot) {
                if (sc2 > s_top2_s[t][slot] || (sc2 == s_top2_s[t][slot] && idx < s_top2_i[t][slot])) {
                    for (int j = 3; j > slot; --j) { s_top2_s[t][j] = s_top2_s[t][j - 1]; s_top2_i[t][j] = s_top2_i[t][j - 1]; }
                    s_top2_s[t][slot] = sc2; s_top2_i[t][slot] = idx;
                    break;
                }
            }
        }
        for (int k = 0; k < 6; ++k) {
            s_best_i1[t][k] = 0x7FFFFFFF; s_best_i2[t][k] = 0x7FFFFFFF; s_best_s[t][k] = -1e38f;
        }
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                const int i1 = s_top1_i[t][a], i2 = s_top2_i[t][b];
                const float sc = s_top1_s[t][a] + s_top2_s[t][b];
                for (int slot = 0; slot < 6; ++slot) {
                    const bool tie_less = (sc == s_best_s[t][slot]) && (i1 < s_best_i1[t][slot] || (i1 == s_best_i1[t][slot] && i2 < s_best_i2[t][slot]));
                    if (sc > s_best_s[t][slot] || tie_less) {
                        for (int j = 5; j > slot; --j) {
                            s_best_s[t][j] = s_best_s[t][j - 1];
                            s_best_i1[t][j] = s_best_i1[t][j - 1];
                            s_best_i2[t][j] = s_best_i2[t][j - 1];
                        }
                        s_best_s[t][slot] = sc; s_best_i1[t][slot] = i1; s_best_i2[t][slot] = i2;
                        break;
                    }
                }
            }
        }

        float mean = 0.0f;
        for (int k = 0; k < 6; ++k) {
            const float a = s_u.sc.raw1[t][s_best_i1[t][k]] + s_u.sc.raw2[t][s_best_i2[t][k]];
            s_best_s[t][k] = a;
            mean += a;
        }
        mean *= (1.0f / 6.0f);

        float sum_u = 0.0f;
        int64_t sum_q = 0;
        for (int k = 0; k < 6; ++k) {
            const float d = s_best_s[t][k] - mean;
            const float z = fminf(fmaxf(d, -2.0f), 2.0f);
            const float uk = 4.0f + 2.0f * z + 0.5f * z * z;
            s_uk[t][k] = uk;
            sum_u += uk;

            int64_t z_q8 = llrintf(d * 256.0f);
            if (z_q8 < -512) z_q8 = -512;
            if (z_q8 > 512) z_q8 = 512;
            const int64_t uk_q16 = (4LL << 16) + (z_q8 << 9) + ((z_q8 * z_q8) >> 1);
            s_uk_q16[t][k] = uk_q16;
            sum_q += uk_q16;
        }
        const float inv_sum = 1.0f / sum_u;

        for (int k = 0; k < 6; ++k) {
            const size_t o = static_cast<size_t>(n) * 6 + k;
            const uint32_t i1 = static_cast<uint32_t>(s_best_i1[t][k]);
            const uint32_t i2 = static_cast<uint32_t>(s_best_i2[t][k]);
            const int32_t wq = static_cast<int32_t>((s_uk_q16[t][k] * 32768LL) / sum_q);
            out_pairs_i1[o] = i1;
            out_pairs_i2[o] = i2;
            if (out_aff_f32 != nullptr) out_aff_f32[o] = s_best_s[t][k];
            out_w_f32[o] = s_uk[t][k] * inv_sum;
            out_w_q15[o] = wq;
            if (out_expert_ids240 != nullptr) {
                out_expert_ids240[o * 2] = i1;
                out_expert_ids240[o * 2 + 1] = 120U + i2;
            }
            if (out_w_q15_240 != nullptr) {
                out_w_q15_240[o * 2] = wq;
                out_w_q15_240[o * 2 + 1] = wq;
            }
            if (counts_1 != nullptr) atomicAdd(&counts_1[i1], 1U);
            if (counts_2 != nullptr) atomicAdd(&counts_2[i2], 1U);
        }
    }
}

/// Pure-integer Q15 `2I` Hamilton composition on the `6 * N` active micro-expert hidden activations:
/// `hid = ReLU(u_base + (L(q[i2]) * u_delta) >> 15)`, `d_rot = (L(q_inv[i2]) * hid) >> 15`.
/// Writes `saved_hidden[N*6, 64]` and `hq8[N*12, 64]` (`2*m+0` = hid, `2*m+1` = d_rot).
/// Grid: (ceil(N * 6 / 16), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_rot_up_kernel(
    const int64_t* __restrict__ u_raw_i64,  // [N * 12, 64]
    const uint32_t* __restrict__ pair_i2,   // [N * 6]
    const int32_t* __restrict__ quats_q15,  // [120, 4]
    int32_t* __restrict__ saved_hidden,     // [N * 6, 64]
    int8_t* __restrict__ hq8,               // [N * 12, 64]
    int32_t N_slots,
    int32_t c_base_q15,
    int32_t c_delta_q15
) {
    const int slot = static_cast<int>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    if (slot >= N_slots) return;
    const int b = threadIdx.x & 15;
    const uint32_t i2 = pair_i2[slot];
    const int64_t q0 = static_cast<int64_t>(quats_q15[i2 * 4]);
    const int64_t q1 = static_cast<int64_t>(quats_q15[i2 * 4 + 1]);
    const int64_t q2 = static_cast<int64_t>(quats_q15[i2 * 4 + 2]);
    const int64_t q3 = static_cast<int64_t>(quats_q15[i2 * 4 + 3]);

    const size_t base_off = static_cast<size_t>(slot * 2) * 64 + b * 4;
    const size_t delt_off = static_cast<size_t>(slot * 2 + 1) * 64 + b * 4;

    int64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    if (c_delta_q15 != 0) {
        const int64_t u0 = u_raw_i64[delt_off];
        const int64_t u1 = u_raw_i64[delt_off + 1];
        const int64_t u2 = u_raw_i64[delt_off + 2];
        const int64_t u3 = u_raw_i64[delt_off + 3];

        r0 = (q0 * u0 - q1 * u1 - q2 * u2 - q3 * u3) >> 15;
        r1 = (q1 * u0 + q0 * u1 - q3 * u2 + q2 * u3) >> 15;
        r2 = (q2 * u0 + q3 * u1 + q0 * u2 - q1 * u3) >> 15;
        r3 = (q3 * u0 - q2 * u1 + q1 * u2 + q0 * u3) >> 15;
    }

    const int64_t cb = static_cast<int64_t>(c_base_q15);
    const int64_t cd = static_cast<int64_t>(c_delta_q15);
    const int64_t p0 = (u_raw_i64[base_off] * cb + r0 * cd) >> 31;
    const int64_t p1 = (u_raw_i64[base_off + 1] * cb + r1 * cd) >> 31;
    const int64_t p2 = (u_raw_i64[base_off + 2] * cb + r2 * cd) >> 31;
    const int64_t p3 = (u_raw_i64[base_off + 3] * cb + r3 * cd) >> 31;

    const int32_t h0 = (p0 > 0) ? static_cast<int32_t>(p0 >= 4096 ? 4096 : p0) : 0;
    const int32_t h1 = (p1 > 0) ? static_cast<int32_t>(p1 >= 4096 ? 4096 : p1) : 0;
    const int32_t h2 = (p2 > 0) ? static_cast<int32_t>(p2 >= 4096 ? 4096 : p2) : 0;
    const int32_t h3 = (p3 > 0) ? static_cast<int32_t>(p3 >= 4096 ? 4096 : p3) : 0;

    const size_t hoff = static_cast<size_t>(slot) * 64 + b * 4;
    saved_hidden[hoff] = h0;
    saved_hidden[hoff + 1] = h1;
    saved_hidden[hoff + 2] = h2;
    saved_hidden[hoff + 3] = h3;

    auto q_pos = [](int32_t hv) -> int8_t {
        if (hv <= 0) return 0;
        int32_t m = (hv * 3 + 128) >> 8;
        return static_cast<int8_t>(m > 7 ? 7 : m);
    };
    auto q_sgn = [](int64_t v) -> int8_t {
        const int64_t av = (v < 0) ? -v : v;
        int32_t m = static_cast<int32_t>((av * 3 + 128) >> 8);
        if (m > 7) m = 7;
        return static_cast<int8_t>((v < 0) ? -m : m);
    };

    hq8[base_off] = q_pos(h0);
    hq8[base_off + 1] = q_pos(h1);
    hq8[base_off + 2] = q_pos(h2);
    hq8[base_off + 3] = q_pos(h3);

    // Inverse rotation L(conj(q[i2])) * h
    const int64_t d0 = (q0 * h0 + q1 * h1 + q2 * h2 + q3 * h3) >> 15;
    const int64_t d1 = (-q1 * h0 + q0 * h1 + q3 * h2 - q2 * h3) >> 15;
    const int64_t d2 = (-q2 * h0 - q3 * h1 + q0 * h2 + q1 * h3) >> 15;
    const int64_t d3 = (-q3 * h0 + q2 * h1 - q1 * h2 + q0 * h3) >> 15;

    hq8[delt_off] = q_sgn(d0);
    hq8[delt_off + 1] = q_sgn(d1);
    hq8[delt_off + 2] = q_sgn(d2);
    hq8[delt_off + 3] = q_sgn(d3);
}

/// Pure-integer Stage 3C MoE 2I x 2I forward combine: always-on 2-bit shared expert + sum of 12 routed contributions -> carriers.
/// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void moe_2i2i_combine_fwd_kernel(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const uint64_t* __restrict__ shared_up_pos,
    const uint64_t* __restrict__ shared_up_neg,
    const int16_t* __restrict__ shared_up_scale,
    const uint64_t* __restrict__ shared_dn_pos,
    const uint64_t* __restrict__ shared_dn_neg,
    const int16_t* __restrict__ shared_dn_scale,
    const int32_t* __restrict__ contrib, // [N * 12, d_model]
    int32_t* __restrict__ carriers,
    int32_t* __restrict__ saved_shared_hidden,
    int32_t N,
    int32_t d_model,
    int32_t s_inter,
    int32_t c_base_q15,
    int32_t c_delta_q15
) {
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) return;
    const int wpr_d = d_model >> 6;
    const int wpr_sh = s_inter >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_hid[4096];
    __shared__ uint64_t s_hp[192];
    __shared__ int32_t s_exp_out[2048];

    const int total_ap = 3 * wpr_d;
    if (threadIdx.x < total_ap) {
        const size_t off = static_cast<size_t>(n) * total_ap + threadIdx.x;
        s_ap[threadIdx.x] = act_pos[off];
        s_an[threadIdx.x] = act_neg[off];
    }
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) s_exp_out[i] = 0;
    __syncthreads();

    if (s_inter > 0) {
        for (int r = threadIdx.x; r < s_inter; r += blockDim.x) {
            const int base = r * wpr_d;
            int32_t raw = 0;
            for (int w = 0; w < wpr_d; ++w) {
                const uint64_t wp = shared_up_pos[base + w], wn = shared_up_neg[base + w];
                for (int p = 0; p < 3; ++p) {
                    const uint64_t ap = s_ap[p * wpr_d + w], an = s_an[p * wpr_d + w];
                    const int32_t pdot = __popcll((ap & wp) | (an & wn)) - __popcll((ap & wn) | (an & wp));
                    raw += pdot << p;
                }
            }
            const int32_t hv = (raw > 0)
                ? p13_clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_up_scale[r])) >> 6, 0, 4096)
                : 0;
            s_hid[r] = hv;
            if (saved_shared_hidden != nullptr) {
                saved_shared_hidden[static_cast<size_t>(n) * s_inter + r] = hv;
            }
        }
        __syncthreads();

        if (threadIdx.x < wpr_sh) {
            const int w = threadIdx.x;
            const int base = w << 6;
            uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
            for (int bit = 0; bit < 64; ++bit) {
                const int32_t hv = s_hid[base + bit];
                if (hv > 0) {
                    int32_t mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                    if (mag > 0) {
                        const uint64_t mask = 1ULL << bit;
                        if (mag & 1) p0 |= mask;
                        if (mag & 2) p1 |= mask;
                        if (mag & 4) p2 |= mask;
                    }
                }
            }
            s_hp[w] = p0; s_hp[wpr_sh + w] = p1; s_hp[2 * wpr_sh + w] = p2;
        }
        __syncthreads();

        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            const int base = i * wpr_sh;
            int32_t raw = 0;
            for (int w = 0; w < wpr_sh; ++w) {
                const uint64_t wp = shared_dn_pos[base + w], wn = shared_dn_neg[base + w];
                for (int p = 0; p < 3; ++p) {
                    const uint64_t ap = s_hp[p * wpr_sh + w];
                    raw += (__popcll(ap & wp) - __popcll(ap & wn)) << p;
                }
            }
            s_exp_out[i] += static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(shared_dn_scale[i])) >> 8);
        }
    }
    __syncthreads();

    int32_t* c_ptr = carriers + static_cast<size_t>(n) * d_model;
    const int64_t cb = static_cast<int64_t>(c_base_q15);
    const int64_t cd = static_cast<int64_t>(c_delta_q15);
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        int64_t r_base = 0;
        int64_t r_delta = 0;
        for (int k = 0; k < 6; ++k) {
            r_base += static_cast<int64_t>(contrib[(static_cast<size_t>(n) * 12 + k * 2) * d_model + i]);
            if (cd != 0) {
                r_delta += static_cast<int64_t>(contrib[(static_cast<size_t>(n) * 12 + k * 2 + 1) * d_model + i]);
            }
        }
        const int32_t total_exp = s_exp_out[i] + static_cast<int32_t>((r_base * cb + r_delta * cd) >> 15);
        const int32_t exp_clamped = p13_clamp_i32(static_cast<int64_t>(total_exp), -512, 512);
        c_ptr[i] = p13_clamp_i32(static_cast<int64_t>(c_ptr[i]) + static_cast<int64_t>(exp_clamped), -32767, 32767);
    }
}

/// Exact float-space MoE 2I x 2I forward matching `stage3c.rs::MoE2I2IExact::forward_selected` (for `[G3C-2I2I-FD]`).
/// Grid: (N, 1, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void moe_2i2i_fwd_f32_kernel(
    const float* __restrict__ x,            // [N, d_model]
    const float* __restrict__ up_deq,       // [240, 64, d_model]
    const float* __restrict__ down_deq,     // [240, d_model, 64]
    const uint32_t* __restrict__ pair_i1,   // [N * 6]
    const uint32_t* __restrict__ pair_i2,   // [N * 6]
    const float* __restrict__ w_f32,        // [N * 6]
    const float* __restrict__ quats_f32,    // [120, 4]
    float* __restrict__ y_out,              // [N, d_model]
    float* __restrict__ u_pre_out,          // [N * 6, 64]
    float* __restrict__ hq_rows_out,        // [N * 12, 64]
    int32_t N,
    int32_t d_model,
    float c_base,
    float c_delta
) {
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) return;
    const int r = threadIdx.x;
    __shared__ float s_x[2048];
    __shared__ float s_ub[64];
    __shared__ float s_ud[64];
    __shared__ float s_hid[64];
    __shared__ float s_drot[64];
    __shared__ float s_y[2048];

    for (int j = r; j < d_model; j += 64) {
        s_x[j] = x[static_cast<size_t>(n) * d_model + j];
        s_y[j] = 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < 6; ++k) {
        const size_t slot = static_cast<size_t>(n) * 6 + k;
        const uint32_t i1 = pair_i1[slot];
        const uint32_t i2 = pair_i2[slot];
        const float wf = w_f32[slot];
        const float* wbu = up_deq + static_cast<size_t>(i1) * 64 * d_model + static_cast<size_t>(r) * d_model;
        const float* wdu = up_deq + static_cast<size_t>(120 + i2) * 64 * d_model + static_cast<size_t>(r) * d_model;
        float sb = 0.0f, sd = 0.0f;
        for (int j = 0; j < d_model; ++j) {
            sb += wbu[j] * s_x[j];
            sd += wdu[j] * s_x[j];
        }
        s_ub[r] = sb;
        s_ud[r] = sd;
        __syncthreads();

        const int b = r >> 2, sub = r & 3;
        const float q0 = quats_f32[i2 * 4], q1 = quats_f32[i2 * 4 + 1], q2 = quats_f32[i2 * 4 + 2], q3 = quats_f32[i2 * 4 + 3];
        const float v0 = s_ud[b * 4], v1 = s_ud[b * 4 + 1], v2 = s_ud[b * 4 + 2], v3 = s_ud[b * 4 + 3];
        float r_rot = 0.0f;
        if (sub == 0) r_rot = q0 * v0 - q1 * v1 - q2 * v2 - q3 * v3;
        else if (sub == 1) r_rot = q1 * v0 + q0 * v1 - q3 * v2 + q2 * v3;
        else if (sub == 2) r_rot = q2 * v0 + q3 * v1 + q0 * v2 - q1 * v3;
        else r_rot = q3 * v0 - q2 * v1 + q1 * v2 + q0 * v3;

        const float pre = c_base * s_ub[r] + c_delta * r_rot;
        const float hv = (pre > 0.0f) ? pre : 0.0f;
        u_pre_out[slot * 64 + r] = pre;
        s_hid[r] = hv;
        hq_rows_out[(slot * 2) * 64 + r] = hv;
        __syncthreads();

        const float hv0 = s_hid[b * 4], hv1 = s_hid[b * 4 + 1], hv2 = s_hid[b * 4 + 2], hv3 = s_hid[b * 4 + 3];
        float dr = 0.0f;
        if (sub == 0) dr = q0 * hv0 + q1 * hv1 + q2 * hv2 + q3 * hv3;
        else if (sub == 1) dr = -q1 * hv0 + q0 * hv1 + q3 * hv2 - q2 * hv3;
        else if (sub == 2) dr = -q2 * hv0 - q3 * hv1 + q0 * hv2 + q1 * hv3;
        else dr = -q3 * hv0 + q2 * hv1 - q1 * hv2 + q0 * hv3;
        s_drot[r] = dr;
        hq_rows_out[(slot * 2 + 1) * 64 + r] = dr;
        __syncthreads();

        const float* wbd = down_deq + static_cast<size_t>(i1) * d_model * 64;
        const float* wdd = down_deq + static_cast<size_t>(120 + i2) * d_model * 64;
        for (int i = r; i < d_model; i += 64) {
            float zb = 0.0f, zd = 0.0f;
            const float* rb = wbd + static_cast<size_t>(i) * 64;
            const float* rd = wdd + static_cast<size_t>(i) * 64;
            for (int c = 0; c < 64; ++c) {
                zb += rb[c] * s_hid[c];
                zd += rd[c] * s_drot[c];
            }
            s_y[i] += wf * (c_base * zb + c_delta * zd);
        }
        __syncthreads();
    }

    for (int i = r; i < d_model; i += 64) {
        y_out[static_cast<size_t>(n) * d_model + i] = s_y[i];
    }
}

/// MoE 2I x 2I backward P1 (`64 x 64` tiled GEMM over bucketed `240` experts): `dhid_rows = wf * (dc @ W_dn[e]) * dc_scale` & `rd_rows`.
/// Grid: (240, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_bwd_p1_kernel(
    const float* __restrict__ d_carrier,
    const float* __restrict__ down_deq,     // [240, d_model, 64]
    const int32_t* __restrict__ perm,       // [N * 12]
    const int32_t* __restrict__ starts,     // [241]
    const int8_t* __restrict__ saved_hq8,   // [N * 12, 64] (nullable in exact_f32_mode)
    const float* __restrict__ w_f32,        // [N * 6]
    float* __restrict__ hq_rows,            // [N * 12, 64]
    float* __restrict__ dhid_rows,          // [N * 12, 64]
    float* __restrict__ rd_rows,            // [N * 12, 64]
    float w_scale,                          // 2.0f in live training, 1.0f in exact_f32_mode
    float dc_scale,                         // rsqrt(d_model) in live training, 1.0f in exact_f32_mode
    float c_base,                           // SO(2) base scale
    float c_delta,                          // SO(2) delta scale
    int32_t d_model,
    int32_t exact_f32_mode
) {
    __shared__ __align__(16) float As[16][68];
    __shared__ __align__(16) float Bs[16][64];
    __shared__ int s_route[64];

    const int e = static_cast<int>(blockIdx.x);
    const int s0 = starts[e], s1 = starts[e + 1];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const float* we = down_deq + static_cast<size_t>(e) * d_model * 64;

    for (int mt = s0; mt < s1; mt += 64) {
        __syncthreads();
        if (threadIdx.x < 64) s_route[threadIdx.x] = (mt + threadIdx.x < s1) ? perm[mt + threadIdx.x] : -1;
        __syncthreads();

        float acc[4][4];
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            #pragma unroll
            for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;

        for (int k0 = 0; k0 < d_model; k0 += 16) {
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = threadIdx.x + l * 256;
                const int kk = idx & 15, col = idx >> 4;
                const int route = s_route[col];
                float av = 0.0f;
                if (route >= 0 && k0 + kk < d_model) {
                    const size_t tok = static_cast<size_t>(route / 12);
                    av = d_carrier[tok * d_model + k0 + kk];
                }
                As[kk][col] = av;
                const int kb = idx >> 6, qb = idx & 63;
                Bs[kb][qb] = (k0 + kb < d_model) ? we[static_cast<size_t>(k0 + kb) * 64 + qb] : 0.0f;
            }
            __syncthreads();
            const int kmax = min(16, d_model - k0);
            for (int kk = 0; kk < kmax; ++kk) {
                float ar[4], br[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ar[i] = As[kk][ty * 4 + i];
                    br[i] = Bs[kk][tx * 4 + i];
                }
                #pragma unroll
                for (int a = 0; a < 4; ++a)
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) acc[a][b] += ar[a] * (w_scale * br[b]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int route = s_route[ty * 4 + a];
            if (route < 0) continue;
            const float wf = w_f32[route >> 1];
            const float cm = ((route & 1) == 0) ? c_base : c_delta;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int q = tx * 4 + b;
                const size_t o = static_cast<size_t>(route) * 64 + q;
                const float hq = exact_f32_mode
                    ? hq_rows[o]
                    : (static_cast<float>(saved_hq8[o]) * (1.0f / 3.0f));
                if (!exact_f32_mode) hq_rows[o] = hq;
                dhid_rows[o] = acc[a][b] * wf * dc_scale * cm;
                rd_rows[o] = acc[a][b] * hq * cm;
            }
        }
    }
}

/// MoE 2I x 2I backward quaternion adjoint + ReLU masking + `d_weights` reduction across each 64-dim slot.
/// Grid: (ceil(N_slots / 16), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_bwd_rot_kernel(
    float* __restrict__ dhid_rows,          // [N * 12, 64]
    float* __restrict__ gu_rows,            // [N * 12, 64]
    const float* __restrict__ rd_rows,      // [N * 12, 64]
    const uint32_t* __restrict__ pair_i2,   // [N * 6]
    const float* __restrict__ quats_f32,    // [120, 4]
    const int32_t* __restrict__ saved_hidden, // [N * 6, 64] (nullable)
    const float* __restrict__ u_pre_f32,    // [N * 6, 64] (nullable)
    float* __restrict__ d_weights,          // [N * 6]
    float c_base,                           // SO(2) base scale
    float c_delta,                          // SO(2) delta scale
    float r_scale,                          // inv_sqrt_d * inv_sqrt_h in training, 1.0f in exact_f32_mode
    float thresh,                           // 5e-4f in training, 0.0f in exact_f32_mode
    int32_t N_slots
) {
    const int slot = static_cast<int>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    if (slot >= N_slots) return;
    const int b = threadIdx.x & 15;
    const uint32_t i2 = pair_i2[slot];
    const float q0 = quats_f32[i2 * 4], q1 = quats_f32[i2 * 4 + 1], q2 = quats_f32[i2 * 4 + 2], q3 = quats_f32[i2 * 4 + 3];

    const size_t base_off = static_cast<size_t>(slot * 2) * 64 + b * 4;
    const size_t delt_off = static_cast<size_t>(slot * 2 + 1) * 64 + b * 4;

    const float db0 = dhid_rows[base_off], db1 = dhid_rows[base_off + 1], db2 = dhid_rows[base_off + 2], db3 = dhid_rows[base_off + 3];
    float dh0 = db0, dh1 = db1, dh2 = db2, dh3 = db3;
    if (c_delta != 0.0f) {
        const float dd0 = dhid_rows[delt_off], dd1 = dhid_rows[delt_off + 1], dd2 = dhid_rows[delt_off + 2], dd3 = dhid_rows[delt_off + 3];
        // Adjoint of L(conj(q[i2])) is L(q[i2])
        dh0 += (q0 * dd0 - q1 * dd1 - q2 * dd2 - q3 * dd3);
        dh1 += (q1 * dd0 + q0 * dd1 - q3 * dd2 + q2 * dd3);
        dh2 += (q2 * dd0 + q3 * dd1 + q0 * dd2 - q1 * dd3);
        dh3 += (q3 * dd0 - q2 * dd1 + q1 * dd2 + q0 * dd3);
    }

    const size_t hoff = static_cast<size_t>(slot) * 64 + b * 4;
    const bool a0 = (saved_hidden != nullptr) ? (saved_hidden[hoff] > 0) : (u_pre_f32[hoff] > 0.0f);
    const bool a1 = (saved_hidden != nullptr) ? (saved_hidden[hoff + 1] > 0) : (u_pre_f32[hoff + 1] > 0.0f);
    const bool a2 = (saved_hidden != nullptr) ? (saved_hidden[hoff + 2] > 0) : (u_pre_f32[hoff + 2] > 0.0f);
    const bool a3 = (saved_hidden != nullptr) ? (saved_hidden[hoff + 3] > 0) : (u_pre_f32[hoff + 3] > 0.0f);

    const float g0 = a0 ? dh0 : 0.0f;
    const float g1 = a1 ? dh1 : 0.0f;
    const float g2 = a2 ? dh2 : 0.0f;
    const float g3 = a3 ? dh3 : 0.0f;

    const float p0 = g0 * c_base;
    const float p1 = g1 * c_base;
    const float p2 = g2 * c_base;
    const float p3 = g3 * c_base;

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if (c_delta != 0.0f) {
        // Adjoint of L(q[i2]) is L(conj(q[i2]))
        u0 = c_delta * ( q0 * g0 + q1 * g1 + q2 * g2 + q3 * g3);
        u1 = c_delta * (-q1 * g0 + q0 * g1 + q3 * g2 - q2 * g3);
        u2 = c_delta * (-q2 * g0 - q3 * g1 + q0 * g2 + q1 * g3);
        u3 = c_delta * (-q3 * g0 + q2 * g1 - q1 * g2 + q0 * g3);
    }

    dhid_rows[base_off] = p0; dhid_rows[base_off + 1] = p1; dhid_rows[base_off + 2] = p2; dhid_rows[base_off + 3] = p3;
    dhid_rows[delt_off] = u0; dhid_rows[delt_off + 1] = u1; dhid_rows[delt_off + 2] = u2; dhid_rows[delt_off + 3] = u3;

    auto th = [thresh](float v) -> float { return (thresh <= 0.0f || fabsf(v) > thresh) ? v : 0.0f; };
    gu_rows[base_off] = th(p0); gu_rows[base_off + 1] = th(p1); gu_rows[base_off + 2] = th(p2); gu_rows[base_off + 3] = th(p3);
    gu_rows[delt_off] = th(u0); gu_rows[delt_off + 1] = th(u1); gu_rows[delt_off + 2] = th(u2); gu_rows[delt_off + 3] = th(u3);

    float rd = rd_rows[base_off] + rd_rows[base_off + 1] + rd_rows[base_off + 2] + rd_rows[base_off + 3];
    if (c_delta != 0.0f) {
        rd += rd_rows[delt_off] + rd_rows[delt_off + 1] + rd_rows[delt_off + 2] + rd_rows[delt_off + 3];
    }
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        rd += __shfl_xor_sync(0xFFFFFFFFU, rd, off);
    }
    if (b == 0) {
        d_weights[slot] = rd * r_scale;
    }
}

/// MoE 2I x 2I backward combine: sums `12` `din_rows` + `d_shared_din`, computes `gd_rows` and exact rational top-6 `dw_scores`.
/// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_bwd_combine_kernel(
    const float* __restrict__ d_shared_din, // [N, d_model] (nullable)
    float* __restrict__ d_carrier,          // [N, d_model]
    const float* __restrict__ din_rows,     // [N * 12, d_model]
    const float* __restrict__ aff_f32,      // [N * 6] (nullable if dw_scores == nullptr)
    const float* __restrict__ w_f32,        // [N * 6]
    const float* __restrict__ d_weights,    // [N * 6]
    float* __restrict__ gd_rows,            // [N * 12, d_model]
    float* __restrict__ dw_scores,          // [N * 6]
    float c_base,                           // SO(2) base scale
    float c_delta,                          // SO(2) delta scale
    float din_scale,                        // rsqrt(64) in training, 0.5f in exact_f32_mode (cancels exbwd_p2's 2x)
    float router_inv_sqrt_half,             // rsqrt(ro_dim/2) in training, 1.0f when comparing raw d_aff
    float thresh,                           // 5e-4f in training, 0.0f in exact_f32_mode
    int32_t N,
    int32_t d_model,
    int32_t exact_clear_dc
) {
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) return;
    __shared__ float s_dc[2048];
    __shared__ float s_din[2048];

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        s_dc[i] = d_carrier[static_cast<size_t>(n) * d_model + i];
        s_din[i] = (d_shared_din != nullptr) ? d_shared_din[static_cast<size_t>(n) * d_model + i] : 0.0f;
    }
    __syncthreads();

    for (int m = 0; m < 12; ++m) {
        const size_t route = static_cast<size_t>(n) * 12 + m;
        const bool is_delta = (m & 1) != 0;
        if (c_delta == 0.0f && is_delta) {
            for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
                gd_rows[route * d_model + i] = 0.0f;
            }
            continue;
        }
        const float cm = is_delta ? c_delta : c_base;
        const float wf = w_f32[route >> 1] * cm;
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            const float g = s_dc[i] * wf;
            gd_rows[route * d_model + i] = (thresh <= 0.0f || fabsf(g) > thresh) ? g : 0.0f;
            s_din[i] += din_rows[route * d_model + i] * din_scale;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0 && dw_scores != nullptr) {
        float mean = 0.0f;
        for (int k = 0; k < 6; ++k) mean += aff_f32[static_cast<size_t>(n) * 6 + k];
        mean *= (1.0f / 6.0f);

        float z[6], sum_u = 0.0f, dot = 0.0f;
        for (int k = 0; k < 6; ++k) {
            const size_t o = static_cast<size_t>(n) * 6 + k;
            const float zk = fminf(fmaxf(aff_f32[o] - mean, -2.0f), 2.0f);
            z[k] = zk;
            sum_u += 4.0f + 2.0f * zk + 0.5f * zk * zk;
            dot += w_f32[o] * d_weights[o];
        }
        float g_buf[6], sum_g = 0.0f;
        for (int k = 0; k < 6; ++k) {
            const size_t o = static_cast<size_t>(n) * 6 + k;
            float gk = 0.0f;
            if (fabsf(aff_f32[o] - mean) < 2.0f) {
                gk = (2.0f + z[k]) * (d_weights[o] - dot) / sum_u;
            }
            g_buf[k] = gk;
            sum_g += gk;
        }
        const float mean_g = sum_g * (1.0f / 6.0f);
        for (int k = 0; k < 6; ++k) {
            const size_t o = static_cast<size_t>(n) * 6 + k;
            dw_scores[o] = (g_buf[k] - mean_g) * router_inv_sqrt_half;
        }
    }

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        d_carrier[static_cast<size_t>(n) * d_model + i] = exact_clear_dc
            ? s_din[i]
            : fminf(fmaxf(s_dc[i] + s_din[i] * 0.25f, -4.0f), 4.0f);
    }
}

/// MoE 2I x 2I grouped GEMM for `grad_up[e][64][d_model]` (`route / 12` activation indexing; supports `act_i8` or `act_f32`).
/// Grid: (d_model / 64, 240, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_grad_up_gemm_kernel(
    const float* __restrict__ gu_rows,      // [N * 12, 64]
    const int8_t* __restrict__ act_i8,      // [N, d_model] (nullable; uses act_f32 when null)
    const float* __restrict__ act_f32,      // [N, d_model] (nullable)
    const int32_t* __restrict__ perm,       // [N * 12]
    const int32_t* __restrict__ starts,     // [241]
    float* __restrict__ grad_up,            // [240, 64, d_model]
    int32_t d_model
) {
    __shared__ float Xs[16][64];
    __shared__ float Ys[16][64];
    const int e = static_cast<int>(blockIdx.y);
    const int q0 = static_cast<int>(blockIdx.x) * 64;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int s0 = starts[e], s1 = starts[e + 1];

    float acc[4][4];
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;

    for (int m0 = s0; m0 < s1; m0 += 16) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int idx = threadIdx.x + l * 256;
            const int kk = idx >> 6, col = idx & 63;
            const int mm = m0 + kk;
            float xv = 0.0f, yv = 0.0f;
            if (mm < s1) {
                const int m = perm[mm];
                xv = gu_rows[static_cast<size_t>(m) * 64 + col];
                const size_t tok = static_cast<size_t>(m / 12);
                yv = (act_i8 != nullptr)
                    ? (static_cast<float>(act_i8[tok * d_model + q0 + col]) * (1.0f / 3.0f))
                    : act_f32[tok * d_model + q0 + col];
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

    float* o = grad_up + static_cast<size_t>(e) * 64 * d_model;
    #pragma unroll
    for (int a = 0; a < 4; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b)
            o[static_cast<size_t>(ty * 4 + a) * d_model + q0 + tx * 4 + b] = acc[a][b];
}

/// MoE 2I x 2I router gradient accumulation: `dw_r1[i1] += dw_score * h_a`, `dw_r2[i2] += dw_score * h_b`.
/// Grid: (120, 2, 1), Block: (256, 1, 1). Zero atomics.
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_router_grad_kernel(
    const int8_t* __restrict__ h_i8,        // [N, ro_dim]
    const uint32_t* __restrict__ pair_i1,   // [N * 6]
    const uint32_t* __restrict__ pair_i2,   // [N * 6]
    const float* __restrict__ dw_scores,    // [N * 6]
    float* __restrict__ grad_w_r1,          // [120, half]
    float* __restrict__ grad_w_r2,          // [120, half]
    int32_t N,
    int32_t ro_dim
) {
    __shared__ uint32_t s_id[256];
    __shared__ float s_sc[256];

    const int e = static_cast<int>(blockIdx.x);
    const int side = static_cast<int>(blockIdx.y);
    const int half = ro_dim >> 1;
    const uint32_t* pairs = (side == 0) ? pair_i1 : pair_i2;
    const int tid = threadIdx.x;
    const int total_slots = N * 6;
    const int n_cols_t = (half + 255) >> 8;

    float acc[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) acc[c] = 0.0f;
    for (int base = 0; base < total_slots; base += 256) {
        const int idx = base + tid;
        if (idx < total_slots) {
            s_id[tid] = pairs[idx];
            s_sc[tid] = dw_scores[idx];
        } else {
            s_id[tid] = 0xFFFFFFFFU;
            s_sc[tid] = 0.0f;
        }
        __syncthreads();
        const int lim = min(256, total_slots - base);
        for (int c = 0; c < n_cols_t; ++c) {
            const int j = tid + (c << 8);
            if (j < half) {
                const int h_col = side * half + j;
                float a_loc = acc[c];
                for (int k = 0; k < lim; ++k) {
                    if (s_id[k] == static_cast<uint32_t>(e)) {
                        const int tok = (base + k) / 6;
                        const float h = static_cast<float>(h_i8[static_cast<size_t>(tok) * ro_dim + h_col]) * (1.0f / 3.0f);
                        a_loc += s_sc[k] * h;
                    }
                }
                acc[c] = a_loc;
            }
        }
        __syncthreads();
    }

    float* dst = (side == 0) ? grad_w_r1 : grad_w_r2;
    for (int c = 0; c < n_cols_t; ++c) {
        const int j = tid + (c << 8);
        if (j < half) {
            dst[static_cast<size_t>(e) * half + j] = acc[c];
        }
    }
}

// ============================================================================
// Stage 3C Tightening: 4x4 B_4 (384-sym, 1.125 bpw) UOR-ADDR Tile Codebook QAT
// ============================================================================

__device__ __forceinline__ int32_t p13_pick4_i32(int32_t v0, int32_t v1, int32_t v2, int32_t v3, int idx) {
    return (idx == 0) ? v0 : ((idx == 1) ? v1 : ((idx == 2) ? v2 : v3));
}

__device__ __forceinline__ uint32_t p13_pack4_i8(int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(a0))))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(a1))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(a2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(a3))) << 24);
}

/// Initializes `K_tiles` (32) 4x4 canonical tiles from strided slices of `w_shadow` (`rows % 4 == 0, cols % 64 == 0`).
/// Grid: (K_tiles, 1, 1), Block: (16, 1, 1).
extern "C" __global__ __launch_bounds__(16) void uor_addr4_init_codebook_kernel(
    const float* __restrict__ w_shadow,     // [N, K]
    float* __restrict__ cb_f32,             // [K_tiles, 16]
    int8_t* __restrict__ cb_i8,             // [K_tiles, 16]
    int32_t* __restrict__ cb_col_i32,       // [K_tiles, 4]
    float* __restrict__ cb_inv_norm,        // [K_tiles]
    int32_t N,
    int32_t K,
    int32_t K_tiles
) {
    __shared__ float s_val[16];
    __shared__ int32_t s_ci[16];
    __shared__ float s_sq[16];
    const int tid = static_cast<int>(blockIdx.x);
    if (tid >= K_tiles) return;
    const int k = threadIdx.x;
    const int tiles_x = K >> 2;
    const int total_slots = (N >> 2) * tiles_x;
    const int src_slot = static_cast<int>(((static_cast<uint64_t>(tid) * 0x9E3779B9ULL + 0x517cc1b7ULL) % static_cast<uint64_t>(total_slots)));
    const int ty = src_slot / tiles_x;
    const int tx = src_slot - ty * tiles_x;
    const int r0 = ty * 4 + (k >> 2);
    const int c0 = tx * 4 + (k & 3);
    s_val[k] = w_shadow[static_cast<size_t>(r0) * K + c0];
    s_sq[k] = fabsf(s_val[k]);
    __syncthreads();

    for (int stride = 8; stride > 0; stride >>= 1) {
        if (k < stride) s_sq[k] = fmaxf(s_sq[k], s_sq[k + stride]);
        __syncthreads();
    }
    const float mx = s_sq[0];
    float sc = (mx > 1e-12f) ? (120.0f / mx) : 0.0f;
    float cf = (mx > 1e-12f) ? (s_val[k] * sc) : ((k == 0) ? 120.0f : 0.0f);
    cf = fminf(fmaxf(cf, -127.0f), 127.0f);
    const int8_t ci = static_cast<int8_t>(p13_clamp_i32(static_cast<int64_t>(rintf(cf)), -127, 127));
    cb_f32[static_cast<size_t>(tid) * 16 + k] = cf;
    cb_i8[static_cast<size_t>(tid) * 16 + k] = ci;
    s_ci[k] = static_cast<int32_t>(ci);
    s_sq[k] = static_cast<float>(static_cast<int32_t>(ci) * static_cast<int32_t>(ci));
    __syncthreads();

    if (k < 4) {
        cb_col_i32[static_cast<size_t>(tid) * 4 + k] =
            static_cast<int32_t>(p13_pack4_i8(s_ci[k], s_ci[4 + k], s_ci[8 + k], s_ci[12 + k]));
    }
    for (int stride = 8; stride > 0; stride >>= 1) {
        if (k < stride) s_sq[k] += s_sq[k + stride];
        __syncthreads();
    }
    if (k == 0) {
        cb_inv_norm[tid] = (s_sq[0] > 0.0f) ? rsqrtf(s_sq[0]) : 0.0f;
    }
}

/// Fast `__dp4a`-accelerated 4x4 B_4 (`384`-sym, `1.125 bpw`) quantize + expand kernel (`0` stack spills).
/// Half-warp (`16` threads) handles one `4x64` (`g_plane`) group via `__shfl_xor_sync(0xFFFFFFFFU, ...)`.
/// Grid: (ceil(num_slots / 256), 1, 1), Block: (256, 1, 1).
template <typename ShadowT, bool L2_SCALE = false>
__device__ __forceinline__ void uor_addr4_quantize_expand_body(
    const ShadowT* __restrict__ w_shadow,   // [N, K]
    const int8_t* __restrict__ cb_i8,       // [K_tiles, 16]
    const int32_t* __restrict__ cb_col_i32, // [K_tiles, 4]
    const float* __restrict__ cb_inv_norm,  // [K_tiles]
    const uint8_t* __restrict__ b4_perm,    // [24, 4]
    float* __restrict__ deq,                // [N, K]
    int8_t* __restrict__ w8_out,            // [N, K]
    uint32_t* __restrict__ packed_slots,    // [num_slots]
    uint16_t* __restrict__ g_plane,         // [num_slots / 16]
    int32_t* __restrict__ bad_bound,        // [1]
    float* __restrict__ recon_accum,        // [2] (nullable)
    int32_t N,
    int32_t K,
    int32_t K_tiles,
    const uint32_t* __restrict__ cb_changed,
    const uint8_t* __restrict__ dirty_exp,
    int32_t slots_per_exp
) {
    if (cb_changed != nullptr && dirty_exp != nullptr && slots_per_exp > 0 && ((slots_per_exp & 255) == 0)) {
        const int cta_e = (static_cast<int>(blockIdx.x) * 256) / slots_per_exp;
        if (*cb_changed == 0U && dirty_exp[cta_e] == 0U) return;
    }

    __shared__ int32_t s_cb_col[32][4];
    __shared__ float s_cb_inv[32];
    __shared__ uint8_t s_perm[24][4];

    if (threadIdx.x < static_cast<uint32_t>(K_tiles * 4)) {
        const int tk = threadIdx.x >> 2;
        const int c = threadIdx.x & 3;
        s_cb_col[tk][c] = cb_col_i32[tk * 4 + c];
    }
    if (threadIdx.x < static_cast<uint32_t>(K_tiles)) {
        s_cb_inv[threadIdx.x] = cb_inv_norm[threadIdx.x];
    }
    if (threadIdx.x < 96) {
        const int p = threadIdx.x >> 2;
        const int c = threadIdx.x & 3;
        s_perm[p][c] = b4_perm[p * 4 + c];
    }
    __syncthreads();

    const int tiles_x = K >> 2;
    const int total_slots = (N >> 2) * tiles_x;
    const int slot = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const bool active = (slot < total_slots);

    int32_t t_col0 = 0, t_col1 = 0, t_col2 = 0, t_col3 = 0;
    if (active) {
        const int ty = slot / tiles_x;
        const int tx = slot - ty * tiles_x;
        const int r0 = ty * 4;
        const int c0 = tx * 4;

        float max_abs = 0.0f;
        for (int r = 0; r < 4; ++r) {
            const size_t ro = static_cast<size_t>(r0 + r) * K + c0;
            for (int c = 0; c < 4; ++c) {
                max_abs = fmaxf(max_abs, fabsf(p13_load_shadow(w_shadow, ro + c)));
            }
        }
        const float sc = (max_abs > 1e-12f) ? (127.0f / max_abs) : 0.0f;
        auto q_val = [sc](float v) -> int32_t {
            return p13_clamp_i32(static_cast<int64_t>(rintf(v * sc)), -127, 127);
        };
        const size_t r0o = static_cast<size_t>(r0) * K + c0;
        const size_t r1o = r0o + K;
        const size_t r2o = r1o + K;
        const size_t r3o = r2o + K;
        t_col0 = static_cast<int32_t>(p13_pack4_i8(
            q_val(p13_load_shadow(w_shadow, r0o)), q_val(p13_load_shadow(w_shadow, r1o)),
            q_val(p13_load_shadow(w_shadow, r2o)), q_val(p13_load_shadow(w_shadow, r3o))));
        t_col1 = static_cast<int32_t>(p13_pack4_i8(
            q_val(p13_load_shadow(w_shadow, r0o + 1)), q_val(p13_load_shadow(w_shadow, r1o + 1)),
            q_val(p13_load_shadow(w_shadow, r2o + 1)), q_val(p13_load_shadow(w_shadow, r3o + 1))));
        t_col2 = static_cast<int32_t>(p13_pack4_i8(
            q_val(p13_load_shadow(w_shadow, r0o + 2)), q_val(p13_load_shadow(w_shadow, r1o + 2)),
            q_val(p13_load_shadow(w_shadow, r2o + 2)), q_val(p13_load_shadow(w_shadow, r3o + 2))));
        t_col3 = static_cast<int32_t>(p13_pack4_i8(
            q_val(p13_load_shadow(w_shadow, r0o + 3)), q_val(p13_load_shadow(w_shadow, r1o + 3)),
            q_val(p13_load_shadow(w_shadow, r2o + 3)), q_val(p13_load_shadow(w_shadow, r3o + 3))));
    }

    int b_k = 0, b_pi = 0;
    float b_sc = -1.0f;
    if (active) {
        #pragma unroll 1
        for (int k = 0; k < K_tiles; ++k) {
            const float invn = s_cb_inv[k];
            if (invn == 0.0f) continue;
            const int32_t c0i = s_cb_col[k][0], c1i = s_cb_col[k][1], c2i = s_cb_col[k][2], c3i = s_cb_col[k][3];
            const int32_t a00 = abs(__dp4a(t_col0, c0i, 0)), a01 = abs(__dp4a(t_col0, c1i, 0)), a02 = abs(__dp4a(t_col0, c2i, 0)), a03 = abs(__dp4a(t_col0, c3i, 0));
            const int32_t a10 = abs(__dp4a(t_col1, c0i, 0)), a11 = abs(__dp4a(t_col1, c1i, 0)), a12 = abs(__dp4a(t_col1, c2i, 0)), a13 = abs(__dp4a(t_col1, c3i, 0));
            const int32_t a20 = abs(__dp4a(t_col2, c0i, 0)), a21 = abs(__dp4a(t_col2, c1i, 0)), a22 = abs(__dp4a(t_col2, c2i, 0)), a23 = abs(__dp4a(t_col2, c3i, 0));
            const int32_t a30 = abs(__dp4a(t_col3, c0i, 0)), a31 = abs(__dp4a(t_col3, c1i, 0)), a32 = abs(__dp4a(t_col3, c2i, 0)), a33 = abs(__dp4a(t_col3, c3i, 0));

            int32_t best_sum = -1;
            int best_pi = 0;
            // Exact algebraic 6-split S_4 solver matching lexicographic B4_PERM tie-breaking.
            #define P13_TEST_SPLIT(T0, T1, B0, B1, PI_00, PI_01, PI_10, PI_11) do { \
                const int32_t tpq = a0##T0 + a1##T1; \
                const int32_t tqp = a0##T1 + a1##T0; \
                const bool tsw = (tqp > tpq); \
                const int32_t buv = a2##B0 + a3##B1; \
                const int32_t bvu = a2##B1 + a3##B0; \
                const bool bsw = (bvu > buv); \
                const int32_t sum_s = (tsw ? tqp : tpq) + (bsw ? bvu : buv); \
                const int pi_s = tsw ? (bsw ? (PI_11) : (PI_10)) : (bsw ? (PI_01) : (PI_00)); \
                if (sum_s > best_sum || (sum_s == best_sum && pi_s < best_pi)) { \
                    best_sum = sum_s; \
                    best_pi = pi_s; \
                } \
            } while (0)
            P13_TEST_SPLIT(0, 1, 2, 3,  0,  1,  6,  7);
            P13_TEST_SPLIT(0, 2, 1, 3,  2,  3, 12, 13);
            P13_TEST_SPLIT(0, 3, 1, 2,  4,  5, 18, 19);
            P13_TEST_SPLIT(1, 2, 0, 3,  8,  9, 14, 15);
            P13_TEST_SPLIT(1, 3, 0, 2, 10, 11, 20, 21);
            P13_TEST_SPLIT(2, 3, 0, 1, 16, 17, 22, 23);
            #undef P13_TEST_SPLIT
            const float sc = static_cast<float>(best_sum) * invn;
            if (sc > b_sc) {
                b_sc = sc;
                b_k = k;
                b_pi = best_pi;
            }
        }
    }

    const int ty = active ? (slot / tiles_x) : 0;
    const int tx = active ? (slot - ty * tiles_x) : 0;
    const int r0 = ty * 4;
    const int c0 = tx * 4;

    int b_sgn = 0;
    float alpha = 0.0f;
    float b_norm2 = 0.0f;
    if (active) {
        const int p0 = s_perm[b_pi][0], p1 = s_perm[b_pi][1], p2 = s_perm[b_pi][2], p3 = s_perm[b_pi][3];
        const int8_t* cb = cb_i8 + static_cast<size_t>(b_k) * 16;
        float df0 = 0.0f, df1 = 0.0f, df2 = 0.0f, df3 = 0.0f;
        float norm2 = 0.0f;
        for (int r = 0; r < 4; ++r) {
            const size_t woff = static_cast<size_t>(r0 + r) * K + c0;
            const int8_t* cr = cb + r * 4;
            const float c0v = static_cast<float>(cr[p0]), c1v = static_cast<float>(cr[p1]);
            const float c2v = static_cast<float>(cr[p2]), c3v = static_cast<float>(cr[p3]);
            df0 += p13_load_shadow(w_shadow, woff) * c0v;
            df1 += p13_load_shadow(w_shadow, woff + 1) * c1v;
            df2 += p13_load_shadow(w_shadow, woff + 2) * c2v;
            df3 += p13_load_shadow(w_shadow, woff + 3) * c3v;
            norm2 += c0v * c0v + c1v * c1v + c2v * c2v + c3v * c3v;
        }
        if (df0 < 0.0f) b_sgn |= 1;
        if (df1 < 0.0f) b_sgn |= 2;
        if (df2 < 0.0f) b_sgn |= 4;
        if (df3 < 0.0f) b_sgn |= 8;
        const float b_tot = fabsf(df0) + fabsf(df1) + fabsf(df2) + fabsf(df3);
        b_norm2 = norm2;
        alpha = (norm2 > 0.0f) ? (b_tot / norm2) : 0.0f;
    }

    float mg = alpha;
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
        mg = fmaxf(mg, __shfl_xor_sync(0xFFFFFFFFU, mg, d));
    }
    const float base_g_f = mg * (8.0f / 7.0f) * 524288.0f;
    uint16_t g_u16 = static_cast<uint16_t>(p13_clamp_i32(llrintf(base_g_f), 0, 32767));
    if (L2_SCALE) {
        const float mults[6] = {0.60f, 0.70f, 0.80f, 0.88f, 0.94f, 1.00f};
        float best_err = 3.4e38f;
        uint16_t best_g = g_u16;
        #pragma unroll
        for (int mi = 0; mi < 6; ++mi) {
            const uint16_t gc = static_cast<uint16_t>(p13_clamp_i32(llrintf(mults[mi] * base_g_f), 0, 32767));
            const float gsc = static_cast<float>(gc) * (1.0f / 524288.0f);
            float e_lane = 0.0f;
            if (active) {
                const float q_t = (gsc > 0.0f) ? static_cast<float>(p13_clamp_i32(llrintf((alpha * 8.0f) / gsc), 0, 7)) : 0.0f;
                const float diff = alpha - (q_t * gsc) * 0.125f;
                e_lane = b_norm2 * diff * diff;
            }
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                e_lane += __shfl_xor_sync(0xFFFFFFFFU, e_lane, d);
            }
            if (e_lane <= best_err) {
                best_err = e_lane;
                best_g = gc;
            }
        }
        g_u16 = best_g;
    }
    const float gs = static_cast<float>(g_u16) * (1.0f / 524288.0f);
    const int q_tile = (active && gs > 0.0f) ? p13_clamp_i32(llrintf((alpha * 8.0f) / gs), 0, 7) : 0;

    int any_nz = (q_tile > 0) ? 1 : 0;
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
        any_nz |= __shfl_xor_sync(0xFFFFFFFFU, any_nz, d);
    }

    if (active) {
        if ((tx & 15) == 0) {
            const int ngr = K >> 6;
            g_plane[static_cast<size_t>(ty) * ngr + (tx >> 4)] = any_nz ? g_u16 : 0;
        }
        packed_slots[slot] = (q_tile > 0)
            ? ((static_cast<uint32_t>(b_k) & 0x1FU)
             | ((static_cast<uint32_t>(b_pi) & 0x1FU) << 5)
             | ((static_cast<uint32_t>(b_sgn) & 0x0FU) << 10)
             | ((static_cast<uint32_t>(q_tile) & 0x07U) << 14))
            : 0U;

        const int p0 = s_perm[b_pi][0], p1 = s_perm[b_pi][1], p2 = s_perm[b_pi][2], p3 = s_perm[b_pi][3];
        const int8_t* cb = cb_i8 + static_cast<size_t>(b_k) * 16;
        const int s0 = (b_sgn & 1) ? -1 : 1, s1 = (b_sgn & 2) ? -1 : 1;
        const int s2 = (b_sgn & 4) ? -1 : 1, s3 = (b_sgn & 8) ? -1 : 1;
        float err_sq = 0.0f;
        float ref_sq = 0.0f;
        for (int r = 0; r < 4; ++r) {
            const size_t ro = static_cast<size_t>(r0 + r) * K + c0;
            const int8_t* cr = cb + r * 4;
            int32_t wv0 = 0, wv1 = 0, wv2 = 0, wv3 = 0;
            if (q_tile > 0) {
                wv0 = (q_tile * s0 * static_cast<int32_t>(cr[p0])) / 8;
                wv1 = (q_tile * s1 * static_cast<int32_t>(cr[p1])) / 8;
                wv2 = (q_tile * s2 * static_cast<int32_t>(cr[p2])) / 8;
                wv3 = (q_tile * s3 * static_cast<int32_t>(cr[p3])) / 8;
                if (abs(wv0) > 111 || abs(wv1) > 111 || abs(wv2) > 111 || abs(wv3) > 111) {
                    atomicAdd(bad_bound, 1);
                }
            }
            w8_out[ro] = static_cast<int8_t>(wv0);
            w8_out[ro + 1] = static_cast<int8_t>(wv1);
            w8_out[ro + 2] = static_cast<int8_t>(wv2);
            w8_out[ro + 3] = static_cast<int8_t>(wv3);
            const float d0 = static_cast<float>(wv0) * gs, d1 = static_cast<float>(wv1) * gs;
            const float d2 = static_cast<float>(wv2) * gs, d3 = static_cast<float>(wv3) * gs;
            deq[ro] = d0; deq[ro + 1] = d1; deq[ro + 2] = d2; deq[ro + 3] = d3;
            if (recon_accum != nullptr) {
                const float w0 = p13_load_shadow(w_shadow, ro), w1 = p13_load_shadow(w_shadow, ro + 1);
                const float w2 = p13_load_shadow(w_shadow, ro + 2), w3 = p13_load_shadow(w_shadow, ro + 3);
                const float e0 = d0 - w0, e1 = d1 - w1, e2 = d2 - w2, e3 = d3 - w3;
                err_sq += e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
                ref_sq += w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3;
            }
        }
        if (recon_accum != nullptr) {
            atomicAdd(&recon_accum[0], err_sq);
            atomicAdd(&recon_accum[1], ref_sq);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void uor_addr4_quantize_expand_kernel(
    const float* __restrict__ w_shadow,
    const int8_t* __restrict__ cb_i8,
    const int32_t* __restrict__ cb_col_i32,
    const float* __restrict__ cb_inv_norm,
    const uint8_t* __restrict__ b4_perm,
    float* __restrict__ deq,
    int8_t* __restrict__ w8_out,
    uint32_t* __restrict__ packed_slots,
    uint16_t* __restrict__ g_plane,
    int32_t* __restrict__ bad_bound,
    float* __restrict__ recon_accum,
    int32_t N,
    int32_t K,
    int32_t K_tiles,
    const uint32_t* __restrict__ cb_changed,
    const uint8_t* __restrict__ dirty_exp,
    int32_t slots_per_exp
) {
    uor_addr4_quantize_expand_body<float>(
        w_shadow, cb_i8, cb_col_i32, cb_inv_norm, b4_perm,
        deq, w8_out, packed_slots, g_plane, bad_bound, recon_accum,
        N, K, K_tiles, cb_changed, dirty_exp, slots_per_exp
    );
}

extern "C" __global__ __launch_bounds__(256) void uor_addr4_quantize_expand_q15_kernel(
    const int16_t* __restrict__ w_q15,
    const int8_t* __restrict__ cb_i8,
    const int32_t* __restrict__ cb_col_i32,
    const float* __restrict__ cb_inv_norm,
    const uint8_t* __restrict__ b4_perm,
    float* __restrict__ deq,
    int8_t* __restrict__ w8_out,
    uint32_t* __restrict__ packed_slots,
    uint16_t* __restrict__ g_plane,
    int32_t* __restrict__ bad_bound,
    float* __restrict__ recon_accum,
    int32_t N,
    int32_t K,
    int32_t K_tiles,
    const uint32_t* __restrict__ cb_changed,
    const uint8_t* __restrict__ dirty_exp,
    int32_t slots_per_exp
) {
    uor_addr4_quantize_expand_body<int16_t, false>(
        w_q15, cb_i8, cb_col_i32, cb_inv_norm, b4_perm,
        deq, w8_out, packed_slots, g_plane, bad_bound, recon_accum,
        N, K, K_tiles, cb_changed, dirty_exp, slots_per_exp
    );
}

extern "C" __global__ __launch_bounds__(256) void uor_addr4_quantize_expand_l2_kernel(
    const float* __restrict__ w_shadow,
    const int8_t* __restrict__ cb_i8,
    const int32_t* __restrict__ cb_col_i32,
    const float* __restrict__ cb_inv_norm,
    const uint8_t* __restrict__ b4_perm,
    float* __restrict__ deq,
    int8_t* __restrict__ w8_out,
    uint32_t* __restrict__ packed_slots,
    uint16_t* __restrict__ g_plane,
    int32_t* __restrict__ bad_bound,
    float* __restrict__ recon_accum,
    int32_t N,
    int32_t K,
    int32_t K_tiles,
    const uint32_t* __restrict__ cb_changed,
    const uint8_t* __restrict__ dirty_exp,
    int32_t slots_per_exp
) {
    uor_addr4_quantize_expand_body<float, true>(
        w_shadow, cb_i8, cb_col_i32, cb_inv_norm, b4_perm,
        deq, w8_out, packed_slots, g_plane, bad_bound, recon_accum,
        N, K, K_tiles, cb_changed, dirty_exp, slots_per_exp
    );
}

extern "C" __global__ __launch_bounds__(256) void uor_addr4_quantize_expand_q15_l2_kernel(
    const int16_t* __restrict__ w_q15,
    const int8_t* __restrict__ cb_i8,
    const int32_t* __restrict__ cb_col_i32,
    const float* __restrict__ cb_inv_norm,
    const uint8_t* __restrict__ b4_perm,
    float* __restrict__ deq,
    int8_t* __restrict__ w8_out,
    uint32_t* __restrict__ packed_slots,
    uint16_t* __restrict__ g_plane,
    int32_t* __restrict__ bad_bound,
    float* __restrict__ recon_accum,
    int32_t N,
    int32_t K,
    int32_t K_tiles,
    const uint32_t* __restrict__ cb_changed,
    const uint8_t* __restrict__ dirty_exp,
    int32_t slots_per_exp
) {
    uor_addr4_quantize_expand_body<int16_t, true>(
        w_q15, cb_i8, cb_col_i32, cb_inv_norm, b4_perm,
        deq, w8_out, packed_slots, g_plane, bad_bound, recon_accum,
        N, K, K_tiles, cb_changed, dirty_exp, slots_per_exp
    );
}

/// Exact analytical gradient into `4x4 B_4` canonical codebook matching `UorAddrTile4Matrix::uor_addr4_codebook_bwd_accum`.
/// Accumulates in SMEM (`s_dcb[32][16] = 2 KB`) and flushes non-zero deltas once per CTA (~200x global atomic reduction).
/// Grid: (ceil(num_slots / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void uor_addr4_codebook_bwd_accum_kernel(
    const float* __restrict__ dw,           // [N, K]
    const uint32_t* __restrict__ packed_slots, // [num_slots]
    const uint16_t* __restrict__ g_plane,   // [num_slots / 16]
    const uint8_t* __restrict__ b4_perm,    // [24, 4]
    float* __restrict__ d_codebook,         // [K_tiles, 16]
    int32_t N,
    int32_t K
) {
    __shared__ uint8_t s_perm[24][4];
    __shared__ float s_dcb[32 * 16];
    if (threadIdx.x < 96) {
        const int p = threadIdx.x >> 2;
        const int c = threadIdx.x & 3;
        s_perm[p][c] = b4_perm[p * 4 + c];
    }
    s_dcb[threadIdx.x] = 0.0f;
    s_dcb[threadIdx.x + 256] = 0.0f;
    __syncthreads();

    const int tiles_x = K >> 2;
    const int ngr = K >> 6;
    const int total_slots = (N >> 2) * tiles_x;
    const int slot = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (slot < total_slots) {
        const uint32_t pk = packed_slots[slot];
        const uint32_t qt = (pk >> 14) & 0x07U;
        if (qt != 0U) {
            const int ty = slot / tiles_x;
            const int tx = slot - ty * tiles_x;
            const uint16_t g_u16 = g_plane[static_cast<size_t>(ty) * ngr + (tx >> 4)];
            if (g_u16 != 0) {
                const float eff_scale = (static_cast<float>(g_u16) * (1.0f / 524288.0f)) * (static_cast<float>(qt) * 0.125f);
                const int tid = static_cast<int>(pk & 0x1FU);
                const int pi = static_cast<int>((pk >> 5) & 0x1FU);
                const int sm = static_cast<int>((pk >> 10) & 0x0FU);
                const int r0 = ty * 4, c0 = tx * 4;
                const int p0 = s_perm[pi][0], p1 = s_perm[pi][1], p2 = s_perm[pi][2], p3 = s_perm[pi][3];
                const float s0 = (sm & 1) ? -eff_scale : eff_scale;
                const float s1 = (sm & 2) ? -eff_scale : eff_scale;
                const float s2 = (sm & 4) ? -eff_scale : eff_scale;
                const float s3 = (sm & 8) ? -eff_scale : eff_scale;
                float* dst = s_dcb + tid * 16;
                for (int r = 0; r < 4; ++r) {
                    const float* dwr = dw + static_cast<size_t>(r0 + r) * K + c0;
                    float* dr = dst + r * 4;
                    atomicAdd(&dr[p0], s0 * dwr[0]);
                    atomicAdd(&dr[p1], s1 * dwr[1]);
                    atomicAdd(&dr[p2], s2 * dwr[2]);
                    atomicAdd(&dr[p3], s3 * dwr[3]);
                }
            }
        }
    }
    __syncthreads();

    const float v0 = s_dcb[threadIdx.x];
    if (v0 != 0.0f) atomicAdd(&d_codebook[threadIdx.x], v0);
    const float v1 = s_dcb[threadIdx.x + 256];
    if (v1 != 0.0f) atomicAdd(&d_codebook[threadIdx.x + 256], v1);
}

/// AdamW commit on `4x4 B_4` canonical codebook (`cb_lr = lr * 128.0f`, `[-127, 127]`), updating `cb_i8`, `cb_col_i32`, and `cb_inv_norm`.
/// Grid: (K_tiles, 1, 1), Block: (16, 1, 1).
extern "C" __global__ __launch_bounds__(16) void uor_addr4_codebook_adamw_commit_kernel(
    float* __restrict__ cb_f32,
    float* __restrict__ cb_m,
    float* __restrict__ cb_v,
    const float* __restrict__ d_cb,
    int8_t* __restrict__ cb_i8,
    int32_t* __restrict__ cb_col_i32,
    float* __restrict__ cb_inv_norm,
    float lr,
    float inv_tokens,
    float bc1_inv,
    float bc2_inv,
    float cb_lr_mult,
    float cb_wd,
    int32_t K_tiles,
    uint32_t* __restrict__ cb_changed
) {
    __shared__ int32_t s_ci[16];
    __shared__ float s_sq[16];
    const int tid = static_cast<int>(blockIdx.x);
    if (tid >= K_tiles) return;
    const int k = threadIdx.x;
    const size_t idx = static_cast<size_t>(tid) * 16 + k;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-6f;
    const float cb_lr = lr * cb_lr_mult;
    float g = d_cb[idx] * inv_tokens;
    float c = cb_f32[idx];
    if (g != 0.0f) {
        g = fminf(fmaxf(g, -2.0f), 2.0f);
        float m = beta1 * cb_m[idx] + (1.0f - beta1) * g;
        float v = beta2 * cb_v[idx] + (1.0f - beta2) * g * g;
        cb_m[idx] = m;
        cb_v[idx] = v;
        const float mh = m * bc1_inv;
        const float vh = v * bc2_inv;
        c = fminf(fmaxf(c * (1.0f - lr * cb_wd) - cb_lr * mh / (sqrtf(vh) + eps), -127.0f), 127.0f);
        cb_f32[idx] = c;
    }
    const int8_t old_ci = cb_i8[idx];
    const int8_t ci = static_cast<int8_t>(p13_clamp_i32(static_cast<int64_t>(rintf(c)), -127, 127));
    cb_i8[idx] = ci;
    if (cb_changed != nullptr && ci != old_ci) {
        *cb_changed = 1U;
    }
    s_ci[k] = static_cast<int32_t>(ci);
    s_sq[k] = static_cast<float>(static_cast<int32_t>(ci) * static_cast<int32_t>(ci));
    __syncthreads();

    if (k < 4) {
        cb_col_i32[static_cast<size_t>(tid) * 4 + k] =
            static_cast<int32_t>(p13_pack4_i8(s_ci[k], s_ci[4 + k], s_ci[8 + k], s_ci[12 + k]));
    }
    for (int stride = 8; stride > 0; stride >>= 1) {
        if (k < stride) s_sq[k] += s_sq[k + stride];
        __syncthreads();
    }
    if (k == 0) {
        cb_inv_norm[tid] = (s_sq[0] > 0.0f) ? rsqrtf(s_sq[0]) : 0.0f;
    }
}

/// Pure-integer INT8 WMMA 4x4 B_4 UOR-ADDR forward kernel body (`0` FP ops in PTX, `0` spills):
/// Uses per-`4`-row `Gs[16]` (`rt4 = (n0 >> 2) + threadIdx.x`).
template <int MODE, int TOK_DIV>
__device__ __forceinline__ void uor_addr4_fwd_i8_body(
    const int8_t* __restrict__ a_src,
    const int8_t* __restrict__ w8,
    const uint16_t* __restrict__ g_plane,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ expert_w_q15,
    int32_t* __restrict__ saved_hidden,
    int8_t* __restrict__ hq8,
    int32_t* __restrict__ contrib,
    int64_t* __restrict__ out_i64,
    int32_t N,
    int32_t K
) {
    using namespace nvcuda;
    __shared__ __align__(32) int8_t As[4][64][16];
    __shared__ __align__(32) int8_t Bs[4][64][16];
    __shared__ __align__(32) int32_t Ps[64][72];
    __shared__ int64_t Gs[16];

    const int e = static_cast<int>(blockIdx.x);
    const int n0 = static_cast<int>(blockIdx.y) * 64;
    const int s0 = starts[e], s1 = starts[e + 1];
    const int warp = threadIdx.x >> 5;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int ngr = K >> 6;
    const size_t gpe = static_cast<size_t>(N >> 2) * static_cast<size_t>(ngr);

    const int8_t* we = w8 + static_cast<size_t>(e) * N * K;
    const uint16_t* ge = g_plane + static_cast<size_t>(e) * gpe;

    for (int mt = s0; mt < s1; mt += 64) {
        int64_t tot[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) tot[j] = 0;

        for (int kc = 0; kc < ngr; ++kc) {
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int ch = threadIdx.x + l * 128;
                const int row = ch >> 2, col = (ch & 3) * 16;
                const int s = mt + row;
                int4 av = make_int4(0, 0, 0, 0);
                if (s < s1) {
                    const int route = perm[s];
                    const size_t arow = (MODE == 1 || TOK_DIV == 1)
                        ? static_cast<size_t>(route)
                        : ((TOK_DIV == 2) ? static_cast<size_t>(route >> 1) : static_cast<size_t>(route / TOK_DIV));
                    av = *reinterpret_cast<const int4*>(a_src + arow * K + kc * 64 + col);
                }
                *reinterpret_cast<int4*>(&As[col >> 4][row][0]) = av;
                *reinterpret_cast<int4*>(&Bs[col >> 4][row][0]) =
                    *reinterpret_cast<const int4*>(we + static_cast<size_t>(n0 + row) * K + kc * 64 + col);
            }
            if (threadIdx.x < 16) {
                const int rt4 = (n0 >> 2) + threadIdx.x;
                Gs[threadIdx.x] = static_cast<int64_t>(ge[static_cast<size_t>(rt4) * ngr + kc]);
            }
            __syncthreads();

            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[2][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0);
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
                        for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j)
                        wmma::store_matrix_sync(&Ps[wm + i * 16][wn + j * 16], acc[i][j], 72, wmma::mem_row_major);
            }
            __syncthreads();

            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int x = threadIdx.x + j * 128;
                const int m = x >> 6, nn = x & 63;
                tot[j] += static_cast<int64_t>(Ps[m][nn]) * Gs[nn >> 2];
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
                    const int64_t h = acc >> 16;
                    hv = (h >= 4096) ? 4096 : static_cast<int32_t>(h);
                }
                if (saved_hidden != nullptr) saved_hidden[o] = hv;
                int32_t mag = 0;
                if (hv > 0) {
                    mag = (hv * 3 + 128) >> 8;
                    if (mag > 7) mag = 7;
                }
                hq8[o] = static_cast<int8_t>(mag);
            } else if (MODE == 1) {
                const int64_t scaled = acc >> 18;
                contrib[o] = static_cast<int32_t>((scaled * static_cast<int64_t>(expert_w_q15[route])) >> 15);
            } else {
                out_i64[o] = acc;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void uor_addr4_fwd_i8_up_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ up_w8,
    const uint16_t* __restrict__ up_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int32_t* __restrict__ saved_hidden,
    int8_t* __restrict__ hq8,
    int32_t inter,
    int32_t d_model
) {
    uor_addr4_fwd_i8_body<0, 2>(act_i8, up_w8, up_g, perm, starts, nullptr, saved_hidden, hq8, nullptr, nullptr, inter, d_model);
}

extern "C" __global__ __launch_bounds__(128) void uor_addr4_fwd_i8_down_kernel(
    const int8_t* __restrict__ hq8,
    const int8_t* __restrict__ down_w8,
    const uint16_t* __restrict__ down_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ expert_w_q15,
    int32_t* __restrict__ contrib,
    int32_t d_model,
    int32_t inter
) {
    uor_addr4_fwd_i8_body<1, 1>(hq8, down_w8, down_g, perm, starts, expert_w_q15, nullptr, nullptr, contrib, nullptr, d_model, inter);
}

extern "C" __global__ __launch_bounds__(128) void uor_addr4_fwd_i8_raw_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ w8,
    const uint16_t* __restrict__ g_plane,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int64_t* __restrict__ out_i64,
    int32_t N,
    int32_t K
) {
    uor_addr4_fwd_i8_body<2, 1>(act_i8, w8, g_plane, perm, starts, nullptr, nullptr, nullptr, nullptr, out_i64, N, K);
}

extern "C" __global__ __launch_bounds__(128) void moe_2i2i_uor_addr4_up_raw_kernel(
    const int8_t* __restrict__ act_i8,
    const int8_t* __restrict__ up_w8,
    const uint16_t* __restrict__ up_g,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ starts,
    int64_t* __restrict__ out_i64,
    int32_t inter,
    int32_t d_model
) {
    uor_addr4_fwd_i8_body<2, 12>(act_i8, up_w8, up_g, perm, starts, nullptr, nullptr, nullptr, nullptr, out_i64, inter, d_model);
}

// ============================================================================
// Phase 2 / P2-A: Surprise-Gated Window Compaction Kernels
// ============================================================================
template <typename T>
__device__ __forceinline__ void compact_win_body(
    const T* __restrict__ src,
    T* __restrict__ dst,
    const uint32_t* __restrict__ win_ids,
    int32_t K_win,
    int32_t win_len,
    int32_t cols
) {
    const size_t total = static_cast<size_t>(K_win) * win_len * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const size_t act_tok = idx / static_cast<size_t>(cols);
    const size_t col = idx - act_tok * static_cast<size_t>(cols);
    const int32_t w_idx = static_cast<int32_t>(act_tok / static_cast<size_t>(win_len));
    const int32_t t_loc = static_cast<int32_t>(act_tok - static_cast<size_t>(w_idx) * win_len);
    const size_t src_tok = static_cast<size_t>(win_ids[w_idx]) * win_len + t_loc;
    dst[idx] = src[src_tok * static_cast<size_t>(cols) + col];
}

extern "C" __global__ __launch_bounds__(256) void compact_win_f32_kernel(
    const float* __restrict__ src, float* __restrict__ dst, const uint32_t* __restrict__ win_ids,
    int32_t K_win, int32_t win_len, int32_t cols
) { compact_win_body<float>(src, dst, win_ids, K_win, win_len, cols); }

extern "C" __global__ __launch_bounds__(256) void scatter_win_f32_kernel(
    const float* __restrict__ compact_in, float* __restrict__ full_out, const uint32_t* __restrict__ win_ids,
    int32_t K_win, int32_t win_len, int32_t cols
) {
    const size_t total = static_cast<size_t>(K_win) * win_len * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const size_t act_tok = idx / static_cast<size_t>(cols);
    const size_t col = idx - act_tok * static_cast<size_t>(cols);
    const int32_t w_idx = static_cast<int32_t>(act_tok / static_cast<size_t>(win_len));
    const int32_t t_loc = static_cast<int32_t>(act_tok - static_cast<size_t>(w_idx) * win_len);
    const size_t dst_tok = static_cast<size_t>(win_ids[w_idx]) * win_len + t_loc;
    full_out[dst_tok * static_cast<size_t>(cols) + col] = compact_in[idx];
}

extern "C" __global__ __launch_bounds__(256) void compact_win_i32_kernel(
    const int32_t* __restrict__ src, int32_t* __restrict__ dst, const uint32_t* __restrict__ win_ids,
    int32_t K_win, int32_t win_len, int32_t cols
) { compact_win_body<int32_t>(src, dst, win_ids, K_win, win_len, cols); }

extern "C" __global__ __launch_bounds__(256) void compact_win_i8_kernel(
    const int8_t* __restrict__ src, int8_t* __restrict__ dst, const uint32_t* __restrict__ win_ids,
    int32_t K_win, int32_t win_len, int32_t cols
) { compact_win_body<int8_t>(src, dst, win_ids, K_win, win_len, cols); }

extern "C" __global__ __launch_bounds__(256) void compact_win_u16_kernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, const uint32_t* __restrict__ win_ids,
    int32_t K_win, int32_t win_len, int32_t cols
) { compact_win_body<uint16_t>(src, dst, win_ids, K_win, win_len, cols); }

extern "C" __global__ __launch_bounds__(256) void compact_win_i16_kernel(
    const int16_t* __restrict__ src, int16_t* __restrict__ dst, const uint32_t* __restrict__ win_ids,
    int32_t K_win, int32_t win_len, int32_t cols
) { compact_win_body<int16_t>(src, dst, win_ids, K_win, win_len, cols); }

extern "C" __global__ __launch_bounds__(256) void compact_win_u32_kernel(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const uint32_t* __restrict__ win_ids,
    int32_t K_win, int32_t win_len, int32_t cols
) { compact_win_body<uint32_t>(src, dst, win_ids, K_win, win_len, cols); }

/// Phase 2 / P2-C: Converts FP32 shadow weights to Q15 int16 (`roundf(w * 32768)` clamped to `[-32767, 32767]`).
/// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void f32_to_q15_kernel(
    const float* __restrict__ src,
    int16_t* __restrict__ dst,
    int64_t n
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = static_cast<int16_t>(p13_clamp_i32(static_cast<int64_t>(roundf(src[idx] * 32768.0f)), -32767, 32767));
}

/// Phase 2 / P2-C: Exact row-wise `4.77x` Low-State (`Q15 + Packed INT4 Momentum + Row-RMS`) AdamW update.
/// Matches `uor_r4_core::p2c_opt_scan::lowstate_opt_step_row` (`beta1=0.9, beta2=0.999, eps=1e-6`).
/// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void lowstate_adamw_row_update_kernel(
    int16_t* __restrict__ w_q15,
    uint8_t* __restrict__ m_i4_packed,
    float* __restrict__ m_scale,
    float* __restrict__ v_row,
    const float* __restrict__ grad,
    int32_t rows,
    int32_t cols,
    float lr,
    float inv_tokens,
    float wd,
    float bc1_inv,
    float bc2_inv,
    float max_w,
    uint8_t* __restrict__ dirty_exp,
    int32_t rows_per_exp
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) return;

    __shared__ float s_red[256];
    __shared__ float s_m[2048];

    const size_t base = static_cast<size_t>(row) * cols;
    const size_t pbase = static_cast<size_t>(row) * (cols >> 1);
    const float* g_row = grad + base;
    int16_t* w_row = w_q15 + base;
    uint8_t* m_row = m_i4_packed + pbase;

    float local_max_g = 0.0f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) {
        local_max_g = fmaxf(local_max_g, fabsf(g_row[c]));
    }
    s_red[threadIdx.x] = local_max_g;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_red[threadIdx.x] = fmaxf(s_red[threadIdx.x], s_red[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (s_red[0] == 0.0f) return;
    if (threadIdx.x == 0 && dirty_exp != nullptr && rows_per_exp > 0) {
        dirty_exp[row / rows_per_exp] = 1U;
    }

    for (int32_t c = threadIdx.x; c < cols; c += 256) {
        const float gc = fminf(fmaxf(__fmul_rn(g_row[c], inv_tokens), -2.0f), 2.0f);
        s_m[c] = __fmul_rn(gc, gc);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int32_t c = 0; c < cols; ++c) {
            sum = __fadd_rn(sum, s_m[c]);
        }
        s_red[0] = sum;
    }
    __syncthreads();
    const float v_new = __fadd_rn(
        __fmul_rn(0.999f, v_row[row]),
        __fmul_rn(0.001f, __fdiv_rn(s_red[0], static_cast<float>(cols)))
    );
    if (threadIdx.x == 0) v_row[row] = v_new;
    const float rms_inv = __fdiv_rn(1.0f, __fadd_rn(__fsqrt_rn(__fmul_rn(v_new, bc2_inv)), 1e-6f));

    const float old_scale = __fmul_rn(m_scale[row], 1.0f / 7.0f);
    const int32_t half_cols = cols >> 1;
    float local_m_max = 0.0f;
    for (int32_t p = threadIdx.x; p < half_cols; p += 256) {
        const uint8_t b = m_row[p];
        const int32_t mq0 = min(static_cast<int32_t>(b & 0x0FU), 14) - 7;
        const int32_t mq1 = min(static_cast<int32_t>((b >> 4) & 0x0FU), 14) - 7;
        const int32_t c0 = p << 1;
        const int32_t c1 = c0 + 1;
        const float g0 = fminf(fmaxf(__fmul_rn(g_row[c0], inv_tokens), -2.0f), 2.0f);
        const float g1 = fminf(fmaxf(__fmul_rn(g_row[c1], inv_tokens), -2.0f), 2.0f);
        const float mn0 = __fadd_rn(__fmul_rn(0.9f, __fmul_rn(static_cast<float>(mq0), old_scale)), __fmul_rn(0.1f, g0));
        const float mn1 = __fadd_rn(__fmul_rn(0.9f, __fmul_rn(static_cast<float>(mq1), old_scale)), __fmul_rn(0.1f, g1));
        s_m[c0] = mn0;
        s_m[c1] = mn1;
        local_m_max = fmaxf(local_m_max, fmaxf(fabsf(mn0), fabsf(mn1)));
    }
    s_red[threadIdx.x] = local_m_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_red[threadIdx.x] = fmaxf(s_red[threadIdx.x], s_red[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float m_max = s_red[0];
    if (threadIdx.x == 0) m_scale[row] = m_max;

    const float inv_m_max_7 = (m_max > 0.0f) ? __fdiv_rn(7.0f, m_max) : 0.0f;
    const float decay_mul = __fsub_rn(1.0f, __fmul_rn(lr, wd));
    for (int32_t p = threadIdx.x; p < half_cols; p += 256) {
        const int32_t c0 = p << 1;
        const int32_t c1 = c0 + 1;
        const int32_t nq0 = (m_max > 0.0f) ? p13_clamp_i32(static_cast<int64_t>(roundf(__fmul_rn(s_m[c0], inv_m_max_7))), -7, 7) : 0;
        const int32_t nq1 = (m_max > 0.0f) ? p13_clamp_i32(static_cast<int64_t>(roundf(__fmul_rn(s_m[c1], inv_m_max_7))), -7, 7) : 0;
        m_row[p] = static_cast<uint8_t>(((nq0 + 7) & 0x0F) | (((nq1 + 7) & 0x0F) << 4));

        const float w0_old = __fmul_rn(static_cast<float>(w_row[c0]), 1.0f / 32768.0f);
        const float w0_new = fminf(fmaxf(__fsub_rn(__fmul_rn(w0_old, decay_mul), __fmul_rn(__fmul_rn(lr, __fmul_rn(s_m[c0], bc1_inv)), rms_inv)), -max_w), max_w);
        w_row[c0] = static_cast<int16_t>(p13_clamp_i32(static_cast<int64_t>(roundf(__fmul_rn(w0_new, 32768.0f))), -32767, 32767));

        const float w1_old = __fmul_rn(static_cast<float>(w_row[c1]), 1.0f / 32768.0f);
        const float w1_new = fminf(fmaxf(__fsub_rn(__fmul_rn(w1_old, decay_mul), __fmul_rn(__fmul_rn(lr, __fmul_rn(s_m[c1], bc1_inv)), rms_inv)), -max_w), max_w);
        w_row[c1] = static_cast<int16_t>(p13_clamp_i32(static_cast<int64_t>(roundf(__fmul_rn(w1_new, 32768.0f))), -32767, 32767));
    }
}

/// Phase 2 / P2-C: Fused Hamilton 4x4 `dq` projection + `4.77x` Low-State (`Q15 + INT4 m + Row-RMS`) AdamW update.
/// Grid: (N / 4, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void hopf2i_ham_lowstate_adamw_update_kernel(
    int16_t* __restrict__ q_w_q15,
    uint8_t* __restrict__ q_m_i4,
    float* __restrict__ q_m_scale,
    float* __restrict__ q_v_row,
    const float* __restrict__ grad, // [N, K]
    uint8_t* __restrict__ rg_touched, // [N/4]
    int32_t N,
    int32_t K,
    int32_t r,
    float lr,
    float inv_tokens,
    float weight_decay,
    float bc1_inv,
    float bc2_inv,
    float max_q
) {
    const int32_t rg = static_cast<int32_t>(blockIdx.x);
    if (rg >= (N >> 2) || K * r > 4096) return;

    __shared__ float s_red[256];
    __shared__ float s_dq[4096];
    __shared__ float s_m[4096];

    const size_t r0 = static_cast<size_t>(rg) << 2;
    const float* g_base = grad + r0 * K;
    const int32_t total_g = 4 * K;

    float local_g = 0.0f;
    for (int32_t idx = threadIdx.x; idx < total_g; idx += blockDim.x) {
        local_g += fabsf(g_base[idx]);
    }
    s_red[threadIdx.x] = local_g;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        __syncthreads();
    }
    if (s_red[0] == 0.0f) {
        if (threadIdx.x == 0) rg_touched[rg] = 0;
        return;
    }
    if (threadIdx.x == 0) rg_touched[rg] = 1;

    const int32_t g_cols_4 = K >> 2;
    const int32_t cols = K * r;
    const int32_t half_cols = cols >> 1;

    for (int32_t bg = threadIdx.x; bg < g_cols_4; bg += blockDim.x) {
        const size_t c0 = static_cast<size_t>(bg) << 2;
        const float* row0 = g_base + c0;
        const float* row1 = row0 + K;
        const float* row2 = row1 + K;
        const float* row3 = row2 + K;

        const float m00 = row0[0], m01 = row0[1], m02 = row0[2], m03 = row0[3];
        const float m10 = row1[0], m11 = row1[1], m12 = row1[2], m13 = row1[3];
        const float m20 = row2[0], m21 = row2[1], m22 = row2[2], m23 = row2[3];
        const float m30 = row3[0], m31 = row3[1], m32 = row3[2], m33 = row3[3];

        const int32_t off = bg * r * 4;
        s_dq[off]     = __fadd_rn(__fadd_rn(m00, m11), __fadd_rn(m22, m33));
        s_dq[off + 1] = __fadd_rn(__fsub_rn(m10, m01), __fsub_rn(m32, m23));
        s_dq[off + 2] = __fadd_rn(__fsub_rn(m13, m02), __fsub_rn(m20, m31));
        s_dq[off + 3] = __fadd_rn(__fsub_rn(-m03, m12), __fadd_rn(m21, m30));
        if (r == 2) {
            s_dq[off + 4] = __fsub_rn(__fadd_rn(m00, m11), __fadd_rn(m22, m33));
            s_dq[off + 5] = __fadd_rn(__fsub_rn(m10, m01), __fsub_rn(m23, m32));
            s_dq[off + 6] = __fadd_rn(__fsub_rn(m02, m13), __fsub_rn(m20, m31));
            s_dq[off + 7] = __fadd_rn(__fadd_rn(m03, m12), __fadd_rn(m21, m30));
        }
    }
    __syncthreads();

    float local_max_dq = 0.0f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) {
        const float dqv = s_dq[c];
        local_max_dq = fmaxf(local_max_dq, fabsf(dqv));
        const float gc = fminf(fmaxf(__fmul_rn(dqv, inv_tokens), -2.0f), 2.0f);
        s_m[c] = __fmul_rn(gc, gc);
    }
    s_red[threadIdx.x] = local_max_dq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] = fmaxf(s_red[threadIdx.x], s_red[threadIdx.x + stride]);
        __syncthreads();
    }
    if (s_red[0] == 0.0f) return;

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int32_t c = 0; c < cols; ++c) {
            sum = __fadd_rn(sum, s_m[c]);
        }
        s_red[0] = sum;
    }
    __syncthreads();
    const float v_new = __fadd_rn(
        __fmul_rn(0.999f, q_v_row[rg]),
        __fmul_rn(0.001f, __fdiv_rn(s_red[0], static_cast<float>(cols)))
    );
    if (threadIdx.x == 0) q_v_row[rg] = v_new;
    const float rms_inv = __fdiv_rn(1.0f, __fadd_rn(__fsqrt_rn(__fmul_rn(v_new, bc2_inv)), 1e-6f));

    const size_t qbase = static_cast<size_t>(rg) * cols;
    const size_t pbase = static_cast<size_t>(rg) * half_cols;
    int16_t* w_row = q_w_q15 + qbase;
    uint8_t* m_row = q_m_i4 + pbase;

    const float old_scale = __fmul_rn(q_m_scale[rg], 1.0f / 7.0f);
    float local_m_max = 0.0f;
    for (int32_t p = threadIdx.x; p < half_cols; p += 256) {
        const uint8_t b = m_row[p];
        const int32_t mq0 = min(static_cast<int32_t>(b & 0x0FU), 14) - 7;
        const int32_t mq1 = min(static_cast<int32_t>((b >> 4) & 0x0FU), 14) - 7;
        const int32_t c0 = p << 1;
        const int32_t c1 = c0 + 1;
        const float g0 = fminf(fmaxf(__fmul_rn(s_dq[c0], inv_tokens), -2.0f), 2.0f);
        const float g1 = fminf(fmaxf(__fmul_rn(s_dq[c1], inv_tokens), -2.0f), 2.0f);
        const float mn0 = __fadd_rn(__fmul_rn(0.9f, __fmul_rn(static_cast<float>(mq0), old_scale)), __fmul_rn(0.1f, g0));
        const float mn1 = __fadd_rn(__fmul_rn(0.9f, __fmul_rn(static_cast<float>(mq1), old_scale)), __fmul_rn(0.1f, g1));
        s_m[c0] = mn0;
        s_m[c1] = mn1;
        local_m_max = fmaxf(local_m_max, fmaxf(fabsf(mn0), fabsf(mn1)));
    }
    s_red[threadIdx.x] = local_m_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s_red[threadIdx.x] = fmaxf(s_red[threadIdx.x], s_red[threadIdx.x + stride]);
        __syncthreads();
    }
    const float m_max = s_red[0];
    if (threadIdx.x == 0) q_m_scale[rg] = m_max;

    const float inv_m_max_7 = (m_max > 0.0f) ? __fdiv_rn(7.0f, m_max) : 0.0f;
    const float decay_mul = __fsub_rn(1.0f, __fmul_rn(lr, weight_decay));
    for (int32_t p = threadIdx.x; p < half_cols; p += 256) {
        const int32_t c0 = p << 1;
        const int32_t c1 = c0 + 1;
        const int32_t nq0 = (m_max > 0.0f) ? p13_clamp_i32(static_cast<int64_t>(roundf(__fmul_rn(s_m[c0], inv_m_max_7))), -7, 7) : 0;
        const int32_t nq1 = (m_max > 0.0f) ? p13_clamp_i32(static_cast<int64_t>(roundf(__fmul_rn(s_m[c1], inv_m_max_7))), -7, 7) : 0;
        m_row[p] = static_cast<uint8_t>(((nq0 + 7) & 0x0F) | (((nq1 + 7) & 0x0F) << 4));

        const float w0_old = __fmul_rn(static_cast<float>(w_row[c0]), 1.0f / 32768.0f);
        const float w0_new = fminf(fmaxf(__fsub_rn(__fmul_rn(w0_old, decay_mul), __fmul_rn(__fmul_rn(lr, __fmul_rn(s_m[c0], bc1_inv)), rms_inv)), -max_q), max_q);
        w_row[c0] = static_cast<int16_t>(p13_clamp_i32(static_cast<int64_t>(roundf(__fmul_rn(w0_new, 32768.0f))), -32767, 32767));

        const float w1_old = __fmul_rn(static_cast<float>(w_row[c1]), 1.0f / 32768.0f);
        const float w1_new = fminf(fmaxf(__fsub_rn(__fmul_rn(w1_old, decay_mul), __fmul_rn(__fmul_rn(lr, __fmul_rn(s_m[c1], bc1_inv)), rms_inv)), -max_q), max_q);
        w_row[c1] = static_cast<int16_t>(p13_clamp_i32(static_cast<int64_t>(roundf(__fmul_rn(w1_new, 32768.0f))), -32767, 32767));
    }
}

/// Phase 2 / P2-D: Pure-integer 64-bit integer square root (`floor(sqrt(n))`, ZERO floats).
__device__ __forceinline__ uint64_t p13_isqrt64(uint64_t n) {
    uint64_t res = 0ULL;
    uint64_t bit = 1ULL << 62;
    while (bit > n) bit >>= 2;
    while (bit != 0ULL) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

/// Phase 2 / P2-D: Pure-integer Product-Key `2I x 2I` router matching `uor_r4_core::stage3c::moe_2i2i_route_q12`
/// bit-for-bit (`0` floating-point instructions in PTX, `0` stack spills).
/// Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_route_q12_kernel(
    const int8_t* __restrict__ h_i8,          // [N, ro_dim]
    const int16_t* __restrict__ w_r1_q12,     // [120, half]
    const int16_t* __restrict__ w_r2_q12,     // [120, half]
    const int32_t* __restrict__ b1_q12,       // [120]
    const int32_t* __restrict__ b2_q12,       // [120]
    uint32_t* __restrict__ out_pairs_i1,      // [N * 6]
    uint32_t* __restrict__ out_pairs_i2,      // [N * 6]
    int32_t* __restrict__ out_w_q15,          // [N * 6]
    uint32_t* __restrict__ out_expert_ids240, // [N * 12] (nullable)
    int32_t* __restrict__ out_w_q15_240,      // [N * 12] (nullable)
    int32_t N,
    int32_t ro_dim
) {
    static constexpr int ROUTE_Q12_TK = 8;
    static constexpr int64_t Q12_MIN = (-9223372036854775807LL - 1LL);
    const int n_base = static_cast<int>(blockIdx.x) * ROUTE_Q12_TK;
    if (n_base >= N) return;
    const int n_cnt = (N - n_base < ROUTE_Q12_TK) ? (N - n_base) : ROUTE_Q12_TK;
    const int half = ro_dim >> 1;
    const int64_t sqrt_half_q8 = static_cast<int64_t>(p13_isqrt64(static_cast<uint64_t>(half) << 16));
    const int64_t denom = 3LL * ((sqrt_half_q8 > 1LL) ? sqrt_half_q8 : 1LL);

    __shared__ union {
        int8_t h[ROUTE_Q12_TK][2048];
        struct {
            int64_t raw1[ROUTE_Q12_TK][120];
            int64_t raw2[ROUTE_Q12_TK][120];
            int64_t s1[ROUTE_Q12_TK][120];
            int64_t s2[ROUTE_Q12_TK][120];
        } sc;
    } s_u;
    __shared__ int32_t s_top1_i[ROUTE_Q12_TK][4];
    __shared__ int64_t s_top1_s[ROUTE_Q12_TK][4];
    __shared__ int32_t s_top2_i[ROUTE_Q12_TK][4];
    __shared__ int64_t s_top2_s[ROUTE_Q12_TK][4];
    __shared__ int32_t s_best_i1[ROUTE_Q12_TK][6];
    __shared__ int32_t s_best_i2[ROUTE_Q12_TK][6];
    __shared__ int64_t s_best_s[ROUTE_Q12_TK][6];
    __shared__ int64_t s_uk_q16[ROUTE_Q12_TK][6];

    const int total_h = n_cnt * ro_dim;
    for (int idx = threadIdx.x; idx < total_h; idx += blockDim.x) {
        const int t = idx / ro_dim;
        const int j = idx - t * ro_dim;
        s_u.h[t][j] = h_i8[static_cast<size_t>(n_base + t) * ro_dim + j];
    }
    __syncthreads();

    int64_t acc[ROUTE_Q12_TK];
    #pragma unroll
    for (int t = 0; t < ROUTE_Q12_TK; ++t) acc[t] = 0LL;

    if (threadIdx.x < 240) {
        const int side = (threadIdx.x < 120) ? 0 : 1;
        const int i = side ? (threadIdx.x - 120) : threadIdx.x;
        const int16_t* w_row = (side ? w_r2_q12 : w_r1_q12) + static_cast<size_t>(i) * half;
        const int h_off = side ? half : 0;
        for (int j = 0; j < half; ++j) {
            const int64_t wv = static_cast<int64_t>(w_row[j]);
            if (n_cnt == ROUTE_Q12_TK) {
                #pragma unroll
                for (int t = 0; t < ROUTE_Q12_TK; ++t) {
                    acc[t] += wv * static_cast<int64_t>(s_u.h[t][h_off + j]);
                }
            } else {
                for (int t = 0; t < n_cnt; ++t) {
                    acc[t] += wv * static_cast<int64_t>(s_u.h[t][h_off + j]);
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 120) {
        const int i = threadIdx.x;
        const int64_t bi = static_cast<int64_t>(b1_q12[i]);
        for (int t = 0; t < n_cnt; ++t) {
            const int64_t raw = (acc[t] << 8) / denom;
            s_u.sc.raw1[t][i] = raw;
            s_u.sc.s1[t][i] = raw + bi;
        }
    } else if (threadIdx.x < 240) {
        const int i = threadIdx.x - 120;
        const int64_t bi = static_cast<int64_t>(b2_q12[i]);
        for (int t = 0; t < n_cnt; ++t) {
            const int64_t raw = (acc[t] << 8) / denom;
            s_u.sc.raw2[t][i] = raw;
            s_u.sc.s2[t][i] = raw + bi;
        }
    }
    __syncthreads();

    if (threadIdx.x < static_cast<uint32_t>(n_cnt)) {
        const int t = static_cast<int>(threadIdx.x);
        const int n = n_base + t;
        for (int s = 0; s < 4; ++s) {
            s_top1_i[t][s] = 0x7FFFFFFF; s_top1_s[t][s] = Q12_MIN;
            s_top2_i[t][s] = 0x7FFFFFFF; s_top2_s[t][s] = Q12_MIN;
        }
        for (int idx = 0; idx < 120; ++idx) {
            const int64_t sc1 = s_u.sc.s1[t][idx];
            for (int slot = 0; slot < 4; ++slot) {
                if (sc1 > s_top1_s[t][slot] || (sc1 == s_top1_s[t][slot] && idx < s_top1_i[t][slot])) {
                    for (int j = 3; j > slot; --j) {
                        s_top1_s[t][j] = s_top1_s[t][j - 1];
                        s_top1_i[t][j] = s_top1_i[t][j - 1];
                    }
                    s_top1_s[t][slot] = sc1; s_top1_i[t][slot] = idx;
                    break;
                }
            }
            const int64_t sc2 = s_u.sc.s2[t][idx];
            for (int slot = 0; slot < 4; ++slot) {
                if (sc2 > s_top2_s[t][slot] || (sc2 == s_top2_s[t][slot] && idx < s_top2_i[t][slot])) {
                    for (int j = 3; j > slot; --j) {
                        s_top2_s[t][j] = s_top2_s[t][j - 1];
                        s_top2_i[t][j] = s_top2_i[t][j - 1];
                    }
                    s_top2_s[t][slot] = sc2; s_top2_i[t][slot] = idx;
                    break;
                }
            }
        }
        for (int k = 0; k < 6; ++k) {
            s_best_i1[t][k] = 0x7FFFFFFF; s_best_i2[t][k] = 0x7FFFFFFF; s_best_s[t][k] = Q12_MIN;
        }
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                const int i1 = s_top1_i[t][a], i2 = s_top2_i[t][b];
                const int64_t sc = s_top1_s[t][a] + s_top2_s[t][b];
                for (int slot = 0; slot < 6; ++slot) {
                    const bool tie_less = (sc == s_best_s[t][slot]) && (i1 < s_best_i1[t][slot] || (i1 == s_best_i1[t][slot] && i2 < s_best_i2[t][slot]));
                    if (sc > s_best_s[t][slot] || tie_less) {
                        for (int j = 5; j > slot; --j) {
                            s_best_s[t][j] = s_best_s[t][j - 1];
                            s_best_i1[t][j] = s_best_i1[t][j - 1];
                            s_best_i2[t][j] = s_best_i2[t][j - 1];
                        }
                        s_best_s[t][slot] = sc; s_best_i1[t][slot] = i1; s_best_i2[t][slot] = i2;
                        break;
                    }
                }
            }
        }

        int64_t aff_sum = 0LL;
        for (int k = 0; k < 6; ++k) {
            const int64_t a = s_u.sc.raw1[t][s_best_i1[t][k]] + s_u.sc.raw2[t][s_best_i2[t][k]];
            s_best_s[t][k] = a;
            aff_sum += a;
        }
        const int64_t mean_q12 = aff_sum / 6LL;

        int64_t sum_q = 0LL;
        for (int k = 0; k < 6; ++k) {
            int64_t z_q8 = (s_best_s[t][k] - mean_q12) >> 4;
            if (z_q8 < -512LL) z_q8 = -512LL;
            if (z_q8 > 512LL) z_q8 = 512LL;
            const int64_t uk_q16 = (4LL << 16) + (z_q8 << 9) + ((z_q8 * z_q8) >> 1);
            s_uk_q16[t][k] = uk_q16;
            sum_q += uk_q16;
        }

        for (int k = 0; k < 6; ++k) {
            const size_t o = static_cast<size_t>(n) * 6 + k;
            const uint32_t i1 = static_cast<uint32_t>(s_best_i1[t][k]);
            const uint32_t i2 = static_cast<uint32_t>(s_best_i2[t][k]);
            const int32_t wq = static_cast<int32_t>((s_uk_q16[t][k] * 32768LL) / sum_q);
            out_pairs_i1[o] = i1;
            out_pairs_i2[o] = i2;
            out_w_q15[o] = wq;
            if (out_expert_ids240 != nullptr) {
                out_expert_ids240[o * 2] = i1;
                out_expert_ids240[o * 2 + 1] = 120U + i2;
            }
            if (out_w_q15_240 != nullptr) {
                out_w_q15_240[o * 2] = wq;
                out_w_q15_240[o * 2 + 1] = wq;
            }
        }
    }
}

/// Phase 2 / P2-D: Expands canonical `4x4 B_4` tile4 planes (`packed_slots`, `g_plane`, `cb_i8`)
/// directly to `w8_out`, `deq`, and optional `w_q15_opt` / `w_sh_opt` for zero-step `--resume`.
/// Grid: (ceil(num_slots / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void uor_addr4_expand_planes_kernel(
    const uint32_t* __restrict__ packed_slots, // [num_slots]
    const uint16_t* __restrict__ g_plane,      // [num_slots / 16]
    const int8_t* __restrict__ cb_i8,          // [K_tiles, 16]
    const uint8_t* __restrict__ b4_perm,       // [24, 4]
    float* __restrict__ deq,                   // [N, K]
    int8_t* __restrict__ w8_out,               // [N, K]
    int16_t* __restrict__ w_q15_opt,           // [N, K] (nullable)
    float* __restrict__ w_sh_opt,              // [N, K] (nullable)
    int32_t* __restrict__ bad_bound,           // [1]
    int32_t N,
    int32_t K,
    int32_t K_tiles
) {
    __shared__ uint8_t s_perm[24][4];
    if (threadIdx.x < 96) {
        const int p = threadIdx.x >> 2;
        const int c = threadIdx.x & 3;
        s_perm[p][c] = b4_perm[p * 4 + c];
    }
    __syncthreads();

    const int tiles_x = K >> 2;
    const int total_slots = (N >> 2) * tiles_x;
    const int slot = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (slot >= total_slots) return;

    const int ty = slot / tiles_x;
    const int tx = slot - ty * tiles_x;
    const int r0 = ty * 4;
    const int c0 = tx * 4;
    const int ngr = K >> 6;
    const uint16_t g_u16 = g_plane[static_cast<size_t>(ty) * ngr + (tx >> 4)];
    const float gs = static_cast<float>(g_u16) * (1.0f / 524288.0f);

    const uint32_t ps = packed_slots[slot];
    const uint32_t tid = ps & 0x1FU;
    const uint32_t pi = (ps >> 5) & 0x1FU;
    const uint32_t sgn = (ps >> 10) & 0x0FU;
    const uint32_t qt = (ps >> 14) & 0x07U;

    if (tid >= static_cast<uint32_t>(K_tiles) || pi >= 24U || g_u16 > 32767U || (qt == 0U && ps != 0U)) {
        atomicAdd(bad_bound, 1);
        return;
    }

    const int p0 = s_perm[pi][0], p1 = s_perm[pi][1], p2 = s_perm[pi][2], p3 = s_perm[pi][3];
    const int8_t* cb = cb_i8 + static_cast<size_t>(tid) * 16;
    const int s0 = (sgn & 1U) ? -1 : 1, s1 = (sgn & 2U) ? -1 : 1;
    const int s2 = (sgn & 4U) ? -1 : 1, s3 = (sgn & 8U) ? -1 : 1;

    for (int r = 0; r < 4; ++r) {
        const size_t ro = static_cast<size_t>(r0 + r) * K + c0;
        const int8_t* cr = cb + r * 4;
        int32_t wv0 = 0, wv1 = 0, wv2 = 0, wv3 = 0;
        if (qt > 0U && g_u16 > 0U) {
            const int32_t qti = static_cast<int32_t>(qt);
            wv0 = (qti * s0 * static_cast<int32_t>(cr[p0])) / 8;
            wv1 = (qti * s1 * static_cast<int32_t>(cr[p1])) / 8;
            wv2 = (qti * s2 * static_cast<int32_t>(cr[p2])) / 8;
            wv3 = (qti * s3 * static_cast<int32_t>(cr[p3])) / 8;
            if (abs(wv0) > 111 || abs(wv1) > 111 || abs(wv2) > 111 || abs(wv3) > 111) {
                atomicAdd(bad_bound, 1);
            }
        }
        w8_out[ro] = static_cast<int8_t>(wv0);
        w8_out[ro + 1] = static_cast<int8_t>(wv1);
        w8_out[ro + 2] = static_cast<int8_t>(wv2);
        w8_out[ro + 3] = static_cast<int8_t>(wv3);
        const float d0 = static_cast<float>(wv0) * gs, d1 = static_cast<float>(wv1) * gs;
        const float d2 = static_cast<float>(wv2) * gs, d3 = static_cast<float>(wv3) * gs;
        deq[ro] = d0; deq[ro + 1] = d1; deq[ro + 2] = d2; deq[ro + 3] = d3;
        if (w_sh_opt != nullptr) {
            w_sh_opt[ro] = d0; w_sh_opt[ro + 1] = d1; w_sh_opt[ro + 2] = d2; w_sh_opt[ro + 3] = d3;
        }
        if (w_q15_opt != nullptr) {
            w_q15_opt[ro]     = static_cast<int16_t>(p13_clamp_i32(llrintf(d0 * 32768.0f), -24576, 24576));
            w_q15_opt[ro + 1] = static_cast<int16_t>(p13_clamp_i32(llrintf(d1 * 32768.0f), -24576, 24576));
            w_q15_opt[ro + 2] = static_cast<int16_t>(p13_clamp_i32(llrintf(d2 * 32768.0f), -24576, 24576));
            w_q15_opt[ro + 3] = static_cast<int16_t>(p13_clamp_i32(llrintf(d3 * 32768.0f), -24576, 24576));
        }
    }
}

// ============================================================================
// Phase 3 / P3-B: Pure-Integer 256-Cell CSR Readout & Arbitrary-Vocab Sparse
//                 Top-K UORD Distillation Kernels
// ============================================================================

__device__ __forceinline__ int32_t p13_dot_int4_planes(
    const uint64_t* __restrict__ w_pos,
    const uint64_t* __restrict__ w_neg,
    const uint64_t* __restrict__ s_ap,
    const uint64_t* __restrict__ s_an,
    int wpr
) {
    int32_t r0 = 0, r1 = 0, r2 = 0;
    for (int w = 0; w < wpr; ++w) {
        const uint64_t wp = w_pos[w];
        const uint64_t wn = w_neg[w];
        const uint64_t ap0 = s_ap[w], an0 = s_an[w];
        const uint64_t ap1 = s_ap[wpr + w], an1 = s_an[wpr + w];
        const uint64_t ap2 = s_ap[2 * wpr + w], an2 = s_an[2 * wpr + w];
        r0 += (__popcll(wp & ap0) + __popcll(wn & an0)) - (__popcll(wp & an0) + __popcll(wn & ap0));
        r1 += (__popcll(wp & ap1) + __popcll(wn & an1)) - (__popcll(wp & an1) + __popcll(wn & ap1));
        r2 += (__popcll(wp & ap2) + __popcll(wn & an2)) - (__popcll(wp & an2) + __popcll(wn & ap2));
    }
    return r0 + (r1 << 1) + (r2 << 2);
}

/// Pure-integer two-stage 256-cell CSR readout argmax (0 FP ops in PTX, 0 spills).
/// Bit-identical to `uor_r4_core::p3_csr_distill::csr_argmax_vocab_rows_int4`.
/// Launch: grid=(N, 1, 1), block=(256, 1, 1), ro_dim <= 2048, top_k_cells in 1..=16.
extern "C" __global__ __launch_bounds__(256, 2) void csr_readout_fwd_kernel(
    const uint64_t* __restrict__ ro_act_pos,   // [N * 3 * wpr_ro]
    const uint64_t* __restrict__ ro_act_neg,   // [N * 3 * wpr_ro]
    const uint64_t* __restrict__ c_pos,        // [256 * wpr_ro]
    const uint64_t* __restrict__ c_neg,        // [256 * wpr_ro]
    const int16_t* __restrict__ c_scale,       // [256]
    const int16_t* __restrict__ cell_bias_q8,  // [256]
    const uint32_t* __restrict__ cell_offsets, // [257]
    const uint32_t* __restrict__ cell_tokens,  // [vocab_size]
    const uint64_t* __restrict__ voc_pos,      // [vocab_size * wpr_ro]
    const uint64_t* __restrict__ voc_neg,      // [vocab_size * wpr_ro]
    const int16_t* __restrict__ voc_scale,     // [vocab_size]
    const int16_t* __restrict__ voc_bias_q8,   // [vocab_size]
    uint32_t* __restrict__ out_pred_tok,       // [N]
    int32_t* __restrict__ out_best_logit,      // nullable [N]
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size,
    int32_t top_k_cells
) {
    const int n = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (n >= N) return;

    const int wpr_ro = ro_dim >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_cell_sc[256];
    __shared__ uint8_t s_used[256];
    __shared__ uint32_t s_topk[16];
    __shared__ int32_t s_wsc[8];
    __shared__ uint32_t s_wid[8];
    __shared__ uint8_t s_wavail[8];
    __shared__ int32_t s_max_l[256];
    __shared__ uint32_t s_max_id[256];
    __shared__ uint8_t s_found[256];

    const int total_ap = 3 * wpr_ro;
    if (tid < total_ap) {
        const size_t off = static_cast<size_t>(n) * total_ap + tid;
        s_ap[tid] = ro_act_pos[off];
        s_an[tid] = ro_act_neg[off];
    }
    __syncthreads();

    // Stage 1: Score all 256 centroids (1 cell per thread).
    {
        const size_t c_base = static_cast<size_t>(tid) * wpr_ro;
        const int32_t raw = p13_dot_int4_planes(c_pos + c_base, c_neg + c_base, s_ap, s_an, wpr_ro);
        const int32_t sc = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(c_scale[tid])) >> 8)
                         + static_cast<int32_t>(cell_bias_q8[tid]);
        s_cell_sc[tid] = sc;
        s_used[tid] = 0;
    }
    __syncthreads();

    const int k_cells = (top_k_cells < 1) ? 1 : ((top_k_cells > 16) ? 16 : top_k_cells);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int sel = 0; sel < k_cells; ++sel) {
        int32_t my_sc = s_cell_sc[tid];
        uint32_t my_id = static_cast<uint32_t>(tid);
        uint32_t my_av = (s_used[tid] == 0) ? 1U : 0U;
        for (int off = 16; off > 0; off >>= 1) {
            const int32_t osc = __shfl_down_sync(0xFFFFFFFFU, my_sc, off);
            const uint32_t oid = __shfl_down_sync(0xFFFFFFFFU, my_id, off);
            const uint32_t oav = __shfl_down_sync(0xFFFFFFFFU, my_av, off);
            if (oav != 0U && (my_av == 0U || osc > my_sc || (osc == my_sc && oid < my_id))) {
                my_sc = osc;
                my_id = oid;
                my_av = 1U;
            }
        }
        if (lane == 0) {
            s_wsc[warp_id] = my_sc;
            s_wid[warp_id] = my_id;
            s_wavail[warp_id] = static_cast<uint8_t>(my_av);
        }
        __syncthreads();
        if (tid == 0) {
            int32_t b_sc = s_wsc[0];
            uint32_t b_id = s_wid[0];
            uint8_t b_av = s_wavail[0];
            for (int w = 1; w < 8; ++w) {
                const uint8_t oav = s_wavail[w];
                const int32_t osc = s_wsc[w];
                const uint32_t oid = s_wid[w];
                if (oav != 0U && (b_av == 0U || osc > b_sc || (osc == b_sc && oid < b_id))) {
                    b_sc = osc;
                    b_id = oid;
                    b_av = 1U;
                }
            }
            s_used[b_id] = 1;
            s_topk[sel] = b_id;
        }
        __syncthreads();
    }

    // Stage 2: Score tokens in top_k_cells cells in parallel.
    uint8_t loc_found = 0;
    int32_t loc_max = 0;
    uint32_t loc_id = 0;
    for (int sel = 0; sel < k_cells; ++sel) {
        const uint32_t cell = s_topk[sel];
        const uint32_t start = cell_offsets[cell];
        const uint32_t end = cell_offsets[cell + 1];
        for (uint32_t pos = start + static_cast<uint32_t>(tid); pos < end; pos += 256U) {
            const uint32_t tok = cell_tokens[pos];
            const size_t v_base = static_cast<size_t>(tok) * wpr_ro;
            const int32_t raw = p13_dot_int4_planes(voc_pos + v_base, voc_neg + v_base, s_ap, s_an, wpr_ro);
            const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[tok])) >> 8)
                             + static_cast<int32_t>(voc_bias_q8[tok]);
            if (loc_found == 0 || lg > loc_max || (lg == loc_max && tok < loc_id)) {
                loc_found = 1;
                loc_max = lg;
                loc_id = tok;
            }
        }
    }
    s_found[tid] = loc_found;
    s_max_l[tid] = loc_max;
    s_max_id[tid] = loc_id;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const uint8_t ofnd = s_found[tid + stride];
            if (ofnd != 0) {
                const int32_t ol = s_max_l[tid + stride];
                const uint32_t oid = s_max_id[tid + stride];
                if (s_found[tid] == 0 || ol > s_max_l[tid] || (ol == s_max_l[tid] && oid < s_max_id[tid])) {
                    s_found[tid] = 1;
                    s_max_l[tid] = ol;
                    s_max_id[tid] = oid;
                }
            }
        }
        __syncthreads();
    }

    // Fallback scan if all k selected cells happened to be empty (matches CPU !found fallback).
    if (s_found[0] == 0 && vocab_size > 0) {
        loc_found = 0;
        loc_max = 0;
        loc_id = 0;
        for (int v = tid; v < vocab_size; v += 256) {
            const size_t v_base = static_cast<size_t>(v) * wpr_ro;
            const int32_t raw = p13_dot_int4_planes(voc_pos + v_base, voc_neg + v_base, s_ap, s_an, wpr_ro);
            const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                             + static_cast<int32_t>(voc_bias_q8[v]);
            const uint32_t tok = static_cast<uint32_t>(v);
            if (loc_found == 0 || lg > loc_max || (lg == loc_max && tok < loc_id)) {
                loc_found = 1;
                loc_max = lg;
                loc_id = tok;
            }
        }
        s_found[tid] = loc_found;
        s_max_l[tid] = loc_max;
        s_max_id[tid] = loc_id;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && s_found[tid + stride] != 0) {
                const int32_t ol = s_max_l[tid + stride];
                const uint32_t oid = s_max_id[tid + stride];
                if (s_found[tid] == 0 || ol > s_max_l[tid] || (ol == s_max_l[tid] && oid < s_max_id[tid])) {
                    s_found[tid] = 1;
                    s_max_l[tid] = ol;
                    s_max_id[tid] = oid;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        if (out_pred_tok != nullptr) out_pred_tok[n] = s_max_id[0];
        if (out_best_logit != nullptr) out_best_logit[n] = s_max_l[0];
    }
}

/// Arbitrary-vocab (4096..65536+) streaming 2-pass readout + blended CE & sparse top-K UORD KL distillation.
/// Zero large static SMEM buffer! Exact match to `uor_r4_core::p3_csr_distill::distill_sparse_topk_kl_grad`.
/// Launch: grid=(N, 1, 1), block=(256, 1, 1), ro_dim <= 2048, top_k_distill <= 256.
extern "C" __global__ __launch_bounds__(256, 2) void readout_fwd_distill_kernel(
    const uint64_t* __restrict__ ro_act_pos,   // [N * 3 * wpr_ro]
    const uint64_t* __restrict__ ro_act_neg,   // [N * 3 * wpr_ro]
    const uint16_t* __restrict__ targets,      // [N]
    const uint8_t* __restrict__ loss_mask,     // [N]
    const uint64_t* __restrict__ voc_pos,      // [vocab_size * wpr_ro]
    const uint64_t* __restrict__ voc_neg,      // [vocab_size * wpr_ro]
    const int16_t* __restrict__ voc_scale,     // [vocab_size]
    const int16_t* __restrict__ voc_bias_q8,   // [vocab_size]
    const uint32_t* __restrict__ cand_ids,     // nullable [N * top_k_distill]
    const int16_t* __restrict__ cand_q88,      // nullable [N * top_k_distill]
    float* __restrict__ d_logits_out,          // nullable [N * vocab_size]
    float* __restrict__ d_ro_act_out,          // nullable [N * ro_dim]
    uint32_t* __restrict__ out_pred_tok,       // nullable [N]
    float* __restrict__ accum_loss,            // nullable [3]: [ce_sum, count, top1_hits]
    float* __restrict__ tok_loss_out,          // nullable [N]: blended loss (or CE when alpha==0)
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size,
    int32_t top_k_distill,
    float distill_alpha,
    float distill_temp
) {
    const int n = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (n >= N) return;

    const int wpr_ro = ro_dim >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_max_l[256];
    __shared__ uint32_t s_max_id[256];
    __shared__ float s_sum1[256];
    __shared__ float s_sumt[256];
    __shared__ uint32_t s_cids[256];
    __shared__ float s_cpt[256];
    __shared__ float s_gsc[256];
    __shared__ float s_tgt_x;

    const int total_ap = 3 * wpr_ro;
    if (tid < total_ap) {
        const size_t off = static_cast<size_t>(n) * total_ap + tid;
        s_ap[tid] = ro_act_pos[off];
        s_an[tid] = ro_act_neg[off];
    }
    if (tid == 0) s_tgt_x = 0.0f;
    __syncthreads();

    const bool active = (loss_mask[n] != 0);
    const int target_tok = static_cast<int>(targets[n]) % vocab_size;
    float* dl = (d_logits_out != nullptr) ? (d_logits_out + static_cast<size_t>(n) * vocab_size) : nullptr;

    // Pass 1: score all vocab_size rows; find max_lg & best_tok; cache lg_f into dl[v] if active && dl!=nullptr.
    int32_t loc_max = -2147483647 - 1;
    uint32_t loc_id = 0;
    for (int v = tid; v < vocab_size; v += 256) {
        const size_t base = static_cast<size_t>(v) * wpr_ro;
        const int32_t raw = p13_dot_int4_planes(voc_pos + base, voc_neg + base, s_ap, s_an, wpr_ro);
        const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                         + static_cast<int32_t>(voc_bias_q8[v]);
        const float lg_f = static_cast<float>(lg) * (1.0f / 32.0f);
        if (dl != nullptr) {
            dl[v] = active ? lg_f : 0.0f;
        }
        if (v == target_tok) {
            s_tgt_x = lg_f;
        }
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
            const int32_t ol = s_max_l[tid + stride];
            const uint32_t oid = s_max_id[tid + stride];
            if (ol > s_max_l[tid] || (ol == s_max_l[tid] && oid < s_max_id[tid])) {
                s_max_l[tid] = ol;
                s_max_id[tid] = oid;
            }
        }
        __syncthreads();
    }

    const int32_t max_lg = s_max_l[0];
    const uint32_t best_tok = s_max_id[0];
    if (tid == 0 && out_pred_tok != nullptr) {
        out_pred_tok[n] = best_tok;
    }

    if (!active) {
        if (tok_loss_out != nullptr && tid == 0) {
            tok_loss_out[n] = 0.0f;
        }
        if (d_ro_act_out != nullptr) {
            for (int j = tid; j < ro_dim; j += 256) {
                d_ro_act_out[static_cast<size_t>(n) * ro_dim + j] = 0.0f;
            }
        }
        return;
    }

    const float alpha = fminf(fmaxf(distill_alpha, 0.0f), 1.0f);
    const bool use_distill = (alpha > 0.0f && top_k_distill > 0 && cand_ids != nullptr && cand_q88 != nullptr);
    const float temp = fmaxf(distill_temp, 1e-4f);
    const float inv_temp = 1.0f / temp;
    const float max_f = static_cast<float>(max_lg) * (1.0f / 32.0f);
    const float m_t = max_f * inv_temp;

    // Pass 1B: compute partition functions z1 (T=1) and z_t (T=temp).
    float loc_s1 = 0.0f;
    float loc_st = 0.0f;
    if (dl != nullptr) {
        for (int v = tid; v < vocab_size; v += 256) {
            const float x = dl[v];
            loc_s1 += expf(x - max_f);
            if (use_distill) loc_st += expf(x * inv_temp - m_t);
        }
    } else {
        for (int v = tid; v < vocab_size; v += 256) {
            const size_t base = static_cast<size_t>(v) * wpr_ro;
            const int32_t raw = p13_dot_int4_planes(voc_pos + base, voc_neg + base, s_ap, s_an, wpr_ro);
            const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                             + static_cast<int32_t>(voc_bias_q8[v]);
            const float x = static_cast<float>(lg) * (1.0f / 32.0f);
            loc_s1 += expf(x - max_f);
            if (use_distill) loc_st += expf(x * inv_temp - m_t);
        }
    }
    s_sum1[tid] = loc_s1;
    s_sumt[tid] = loc_st;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum1[tid] += s_sum1[tid + stride];
            if (use_distill) s_sumt[tid] += s_sumt[tid + stride];
        }
        __syncthreads();
    }
    const float z1 = fmaxf(s_sum1[0], 1e-8f);
    const float inv_sum1 = 1.0f / z1;
    const float zt = fmaxf(s_sumt[0], 1e-8f);
    const float inv_sumt = 1.0f / zt;

    // Sparse top-K teacher distribution p_T & optional KL diagnostic.
    int k_eff = 0;
    float kl_loss = 0.0f;
    if (use_distill) {
        k_eff = (top_k_distill > 256) ? 256 : top_k_distill;
        float t_scaled = 0.0f;
        float mt_loc = -1e30f;
        if (tid < k_eff) {
            const size_t c_off = static_cast<size_t>(n) * top_k_distill + tid;
            s_cids[tid] = cand_ids[c_off];
            t_scaled = static_cast<float>(cand_q88[c_off]) * (1.0f / 256.0f) * inv_temp;
            s_cpt[tid] = t_scaled;
            mt_loc = t_scaled;
        }
        s_gsc[tid] = mt_loc;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_gsc[tid] = fmaxf(s_gsc[tid], s_gsc[tid + stride]);
            __syncthreads();
        }
        const float mt = s_gsc[0];
        float te_loc = 0.0f;
        if (tid < k_eff) {
            te_loc = expf(t_scaled - mt);
            s_cpt[tid] = te_loc;
        }
        s_gsc[tid] = te_loc;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_gsc[tid] += s_gsc[tid + stride];
            __syncthreads();
        }
        const float z_teacher = fmaxf(s_gsc[0], 1e-8f);
        float kl_loc = 0.0f;
        if (tid < k_eff) {
            const float pt = s_cpt[tid] / z_teacher;
            s_cpt[tid] = pt;
            if (tok_loss_out != nullptr) {
                const uint32_t cid = s_cids[tid];
                float x_cid = 0.0f;
                if (dl != nullptr) {
                    x_cid = dl[cid];
                } else {
                    const size_t cbase = static_cast<size_t>(cid) * wpr_ro;
                    const int32_t raw_c = p13_dot_int4_planes(voc_pos + cbase, voc_neg + cbase, s_ap, s_an, wpr_ro);
                    const int32_t lg_c = static_cast<int32_t>((static_cast<int64_t>(raw_c) * static_cast<int64_t>(voc_scale[cid])) >> 8)
                                       + static_cast<int32_t>(voc_bias_q8[cid]);
                    x_cid = static_cast<float>(lg_c) * (1.0f / 32.0f);
                }
                const float log_pt = t_scaled - mt - logf(z_teacher);
                const float log_pst = x_cid * inv_temp - m_t - logf(zt);
                kl_loc = pt * (log_pt - log_pst);
            }
        }
        if (tok_loss_out != nullptr) {
            s_gsc[tid] = kl_loc;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) s_gsc[tid] += s_gsc[tid + stride];
                __syncthreads();
            }
            kl_loss = s_gsc[0];
        } else {
            __syncthreads();
        }
    }

    if (tid == 0 && (accum_loss != nullptr || tok_loss_out != nullptr)) {
        const float ce_loss = -(s_tgt_x - max_f - logf(z1));
        if (tok_loss_out != nullptr) {
            tok_loss_out[n] = (1.0f - alpha) * ce_loss + alpha * temp * temp * kl_loss;
        }
        if (accum_loss != nullptr) {
            atomicAdd(&accum_loss[0], ce_loss);
            atomicAdd(&accum_loss[1], 1.0f);
            if (static_cast<int>(best_tok) == target_tok) {
                atomicAdd(&accum_loss[2], 1.0f);
            }
        }
    }
    __syncthreads();

    if (dl == nullptr) return;

    // Pass 2: tiled write of d_logits_out & ZERO-ATOMIC accumulation into d_ro_act_out (ro_dim <= 2048).
    float acc_ro[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) acc_ro[c] = 0.0f;
    const bool has_ro = (d_ro_act_out != nullptr);
    const int n_cols_t = (ro_dim + 255) >> 8;

    for (int v0 = 0; v0 < vocab_size; v0 += 256) {
        const int v = v0 + tid;
        float gsc = 0.0f;
        if (v < vocab_size) {
            const float x = dl[v];
            const float p_s = expf(x - max_f) * inv_sum1;
            const float y_s = (v == target_tok) ? 1.0f : 0.0f;
            float g = (1.0f - alpha) * (p_s - y_s);
            if (use_distill) {
                const float p_st = expf(x * inv_temp - m_t) * inv_sumt;
                float pt_v = 0.0f;
                for (int j = 0; j < k_eff; ++j) {
                    if (s_cids[j] == static_cast<uint32_t>(v)) {
                        pt_v += s_cpt[j];
                    }
                }
                g += alpha * temp * (p_st - pt_v);
            }
            dl[v] = g;
            const float sc = static_cast<float>(voc_scale[v]) * (1.0f / 256.0f) * (1.0f / 32.0f) * 3.0f;
            gsc = g * sc;
        }
        s_gsc[tid] = gsc;
        __syncthreads();

        if (has_ro) {
            const int chunk_len = min(256, vocab_size - v0);
            for (int c = 0; c < n_cols_t; ++c) {
                const int j = tid + (c << 8);
                if (j < ro_dim) {
                    const int w = j >> 6, bit = j & 63;
                    float acc = acc_ro[c];
                    for (int dv = 0; dv < chunk_len; ++dv) {
                        const size_t base = static_cast<size_t>(v0 + dv) * wpr_ro + w;
                        const int wt = static_cast<int>((voc_pos[base] >> bit) & 1ULL)
                                     - static_cast<int>((voc_neg[base] >> bit) & 1ULL);
                        if (wt != 0) acc += s_gsc[dv] * static_cast<float>(wt);
                    }
                    acc_ro[c] = acc;
                }
            }
        }
        __syncthreads();
    }
    if (has_ro) {
        for (int c = 0; c < n_cols_t; ++c) {
            const int j = tid + (c << 8);
            if (j < ro_dim) d_ro_act_out[static_cast<size_t>(n) * ro_dim + j] = fminf(fmaxf(acc_ro[c], -4.0f), 4.0f);
        }
    }
}
/// Fast GPU teacher top-K log-probability exporter for UORD v1 shards.
/// Uses SMEM cache when vocab_size <= 4096 (0 extra HBM traffic) and falls back to scratch_logits otherwise.
/// Launch: grid=(N, 1, 1), block=(256, 1, 1), top_k in 1..=64.
extern "C" __global__ __launch_bounds__(256, 2) void teacher_logprob_topk_kernel(
    const uint64_t* __restrict__ ro_act_pos,   // [N * 3 * wpr_ro]
    const uint64_t* __restrict__ ro_act_neg,   // [N * 3 * wpr_ro]
    const uint64_t* __restrict__ voc_pos,      // [vocab_size * wpr_ro]
    const uint64_t* __restrict__ voc_neg,      // [vocab_size * wpr_ro]
    const int16_t* __restrict__ voc_scale,     // [vocab_size]
    const int16_t* __restrict__ voc_bias_q8,   // [vocab_size]
    int32_t* __restrict__ scratch_lg,          // nullable when vocab_size <= 4096; else [N * vocab_size]
    uint32_t* __restrict__ out_cand_ids,       // [N * top_k]
    int16_t* __restrict__ out_cand_q88,        // [N * top_k]
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size,
    int32_t top_k
) {
    const int n = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (n >= N) return;

    const int wpr_ro = ro_dim >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_lg[4096];
    __shared__ int32_t s_wsc[8];
    __shared__ uint32_t s_wid[8];
    __shared__ float s_sum[256];

    const int total_ap = 3 * wpr_ro;
    if (tid < total_ap) {
        const size_t off = static_cast<size_t>(n) * total_ap + tid;
        s_ap[tid] = ro_act_pos[off];
        s_an[tid] = ro_act_neg[off];
    }
    __syncthreads();

    const bool use_smem = (vocab_size <= 4096);
    int32_t* lg_buf = use_smem ? s_lg : (scratch_lg + static_cast<size_t>(n) * vocab_size);

    int32_t loc_max = -2147483647 - 1;
    uint32_t loc_id = 0;
    for (int v = tid; v < vocab_size; v += 256) {
        const size_t base = static_cast<size_t>(v) * wpr_ro;
        const int32_t raw = p13_dot_int4_planes(voc_pos + base, voc_neg + base, s_ap, s_an, wpr_ro);
        const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                         + static_cast<int32_t>(voc_bias_q8[v]);
        lg_buf[v] = lg;
        if (lg > loc_max || (lg == loc_max && static_cast<uint32_t>(v) < loc_id)) {
            loc_max = lg;
            loc_id = static_cast<uint32_t>(v);
        }
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) {
        const int32_t ol = __shfl_down_sync(0xFFFFFFFFU, loc_max, off);
        const uint32_t oid = __shfl_down_sync(0xFFFFFFFFU, loc_id, off);
        if (ol > loc_max || (ol == loc_max && oid < loc_id)) {
            loc_max = ol;
            loc_id = oid;
        }
    }
    if (lane == 0) {
        s_wsc[warp_id] = loc_max;
        s_wid[warp_id] = loc_id;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t m = s_wsc[0];
        for (int w = 1; w < 8; ++w) {
            if (s_wsc[w] > m) m = s_wsc[w];
        }
        s_wsc[0] = m;
    }
    __syncthreads();
    const float max_f = static_cast<float>(s_wsc[0]) * (1.0f / 32.0f);

    float loc_sum = 0.0f;
    for (int v = tid; v < vocab_size; v += 256) {
        loc_sum += expf(static_cast<float>(lg_buf[v]) * (1.0f / 32.0f) - max_f);
    }
    s_sum[tid] = loc_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    const float log_z = logf(fmaxf(s_sum[0], 1e-8f));

    const int k_eff = (top_k < 1) ? 1 : ((top_k > 64) ? 64 : top_k);
    for (int sel = 0; sel < k_eff; ++sel) {
        int32_t l_max = -2147483647 - 1;
        uint32_t l_id = 0xFFFFFFFFU;
        for (int v = tid; v < vocab_size; v += 256) {
            const int32_t val = lg_buf[v];
            if (val != (-2147483647 - 1)) {
                if (l_id == 0xFFFFFFFFU || val > l_max || (val == l_max && static_cast<uint32_t>(v) < l_id)) {
                    l_max = val;
                    l_id = static_cast<uint32_t>(v);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const int32_t ol = __shfl_down_sync(0xFFFFFFFFU, l_max, off);
            const uint32_t oid = __shfl_down_sync(0xFFFFFFFFU, l_id, off);
            if (oid != 0xFFFFFFFFU && (l_id == 0xFFFFFFFFU || ol > l_max || (ol == l_max && oid < l_id))) {
                l_max = ol;
                l_id = oid;
            }
        }
        if (lane == 0) {
            s_wsc[warp_id] = l_max;
            s_wid[warp_id] = l_id;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t b_l = s_wsc[0];
            uint32_t b_id = s_wid[0];
            for (int w = 1; w < 8; ++w) {
                const uint32_t oid = s_wid[w];
                const int32_t ol = s_wsc[w];
                if (oid != 0xFFFFFFFFU && (b_id == 0xFFFFFFFFU || ol > b_l || (ol == b_l && oid < b_id))) {
                    b_l = ol;
                    b_id = oid;
                }
            }
            const size_t out_off = static_cast<size_t>(n) * k_eff + sel;
            if (b_id < static_cast<uint32_t>(vocab_size)) {
                out_cand_ids[out_off] = b_id;
                const float lp = static_cast<float>(b_l) * (1.0f / 32.0f) - max_f - log_z;
                out_cand_q88[out_off] = static_cast<int16_t>(p13_clamp_i32(llrintf(lp * 256.0f), -32767, 32767));
                lg_buf[b_id] = (-2147483647 - 1);
            } else {
                out_cand_ids[out_off] = 0U;
                out_cand_q88[out_off] = -32767;
            }
        }
        __syncthreads();
    }
}

/// Pure-integer P3-C Multi-Token Prediction (MTP) draft kernel (ZERO floats, ZERO softmax, 0 spills).
/// Bit-identical to `uor_r4_core::p3c_mtp_rlvr::mtp_draft_tokens_exact`.
/// Supports BOTH full readout (`c_pos == nullptr || top_k_cells <= 0`) and 256-cell CSR readout.
/// Launch: grid=(N, num_heads, 1), block=(256, 1, 1), d_model <= 512, ro_dim <= 512.
extern "C" __global__ __launch_bounds__(256, 2) void mtp_draft_fwd_kernel(
    const uint64_t* __restrict__ final_act_pos, // [N * 3 * wpr_d]
    const uint64_t* __restrict__ final_act_neg, // [N * 3 * wpr_d]
    const uint64_t* __restrict__ mtp_pos,       // [num_heads * ro_dim * wpr_d]
    const uint64_t* __restrict__ mtp_neg,       // [num_heads * ro_dim * wpr_d]
    const int16_t* __restrict__ mtp_scale,      // [num_heads * ro_dim]
    const uint64_t* __restrict__ c_pos,         // nullable [256 * wpr_ro]
    const uint64_t* __restrict__ c_neg,         // nullable [256 * wpr_ro]
    const int16_t* __restrict__ c_scale,        // nullable [256]
    const int16_t* __restrict__ cell_bias_q8,   // nullable [256]
    const uint32_t* __restrict__ cell_offsets,  // nullable [257]
    const uint32_t* __restrict__ cell_tokens,   // nullable [vocab_size]
    const uint64_t* __restrict__ voc_pos,       // [vocab_size * wpr_ro]
    const uint64_t* __restrict__ voc_neg,       // [vocab_size * wpr_ro]
    const int16_t* __restrict__ voc_scale,      // [vocab_size]
    const int16_t* __restrict__ voc_bias_q8,    // [vocab_size]
    uint32_t* __restrict__ out_draft_toks,      // [N * num_heads]
    int32_t N,
    int32_t num_heads,
    int32_t d_model,
    int32_t ro_dim,
    int32_t vocab_size,
    int32_t top_k_cells
) {
    const int n = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (n >= N || k >= num_heads) return;

    const int wpr_d = d_model >> 6;
    const int wpr_ro = ro_dim >> 6;
    __shared__ uint64_t s_fp[96];
    __shared__ uint64_t s_fn[96];
    __shared__ int32_t s_ro_vec[2048];
    __shared__ int64_t s_sum[256];
    __shared__ int64_t s_sq[256];
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ int32_t s_cell_sc[256];
    __shared__ uint8_t s_used[256];
    __shared__ uint32_t s_topk[16];
    __shared__ int32_t s_wsc[8];
    __shared__ uint32_t s_wid[8];
    __shared__ uint8_t s_wavail[8];
    __shared__ int32_t s_max_l[256];
    __shared__ uint32_t s_max_id[256];
    __shared__ uint8_t s_found[256];

    const int total_fp = 3 * wpr_d;
    if (tid < total_fp) {
        const size_t off = static_cast<size_t>(n) * total_fp + tid;
        s_fp[tid] = final_act_pos[off];
        s_fn[tid] = final_act_neg[off];
    }
    __syncthreads();

    // 1. Project final_act -> tmp_ro_vec via mtp.proj[k]
    const size_t proj_row_off = static_cast<size_t>(k) * ro_dim;
    for (int r = tid; r < ro_dim; r += 256) {
        const size_t row_base = (proj_row_off + r) * wpr_d;
        const int32_t raw = p13_dot_int4_planes(mtp_pos + row_base, mtp_neg + row_base, s_fp, s_fn, wpr_d);
        const int64_t sc = static_cast<int64_t>(mtp_scale[proj_row_off + r]);
        s_ro_vec[r] = p13_clamp_i32((static_cast<int64_t>(raw) * sc) >> 8, -4096, 4096);
    }
    __syncthreads();

    // 2. Centered integer rms_norm_q8 matching uor_r4_core::model::rms_norm_q8
    int64_t loc_sum = 0;
    int64_t loc_x2 = 0;
    for (int i = tid; i < ro_dim; i += 256) {
        const int64_t vi = static_cast<int64_t>(s_ro_vec[i]);
        loc_sum += vi;
        loc_x2 += vi * vi;
    }
    s_sum[tid] = loc_sum;
    s_sq[tid] = loc_x2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sq[tid] += s_sq[tid + stride];
        }
        __syncthreads();
    }
    const int64_t denom = (ro_dim > 0) ? static_cast<int64_t>(ro_dim) : 1;
    const int64_t sum_all = s_sum[0];
    const int64_t mean = sum_all / denom;
    const int64_t sum_sq = s_sq[0] - 2LL * mean * sum_all + denom * mean * mean;
    const int64_t mean_sq = (sum_sq / denom) + 64LL;
    int64_t rms = static_cast<int64_t>(p13_isqrt_u64(static_cast<uint64_t>(mean_sq)));
    if (rms < 1) rms = 1;
    const int64_t inv_rms_q24 = (256LL << 16) / rms;

    for (int i = tid; i < ro_dim; i += 256) {
        const int64_t c = static_cast<int64_t>(s_ro_vec[i]) - mean;
        s_ro_vec[i] = p13_clamp_i32((c * inv_rms_q24) >> 16, -2048, 2047);
    }
    __syncthreads();

    // 3. encode_int4_bitplane
    if (tid < wpr_ro) {
        const int base = tid << 6;
        const int end = (base + 64 < ro_dim) ? (base + 64) : ro_dim;
        uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
        uint64_t n0 = 0ULL, n1 = 0ULL, n2 = 0ULL;
        for (int idx = base; idx < end; ++idx) {
            const int bit_idx = idx - base;
            const int32_t v = s_ro_vec[idx];
            const int32_t abs_v = (v < 0) ? -v : v;
            int32_t mag_i = (abs_v * 3 + 128) >> 8;
            if (mag_i > 7) mag_i = 7;
            const uint64_t mag = static_cast<uint64_t>(mag_i);
            const uint64_t mask = 1ULL << bit_idx;
            if (v > 0) {
                if (mag & 1ULL) p0 |= mask;
                if (mag & 2ULL) p1 |= mask;
                if (mag & 4ULL) p2 |= mask;
            } else if (v < 0) {
                if (mag & 1ULL) n0 |= mask;
                if (mag & 2ULL) n1 |= mask;
                if (mag & 4ULL) n2 |= mask;
            }
        }
        s_ap[tid] = p0;
        s_ap[wpr_ro + tid] = p1;
        s_ap[2 * wpr_ro + tid] = p2;
        s_an[tid] = n0;
        s_an[wpr_ro + tid] = n1;
        s_an[2 * wpr_ro + tid] = n2;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t out_idx = static_cast<size_t>(n) * num_heads + k;

    // 4. Argmax via 256-cell CSR or Full Vocab
    if (c_pos != nullptr && top_k_cells > 0) {
        {
            const size_t c_base = static_cast<size_t>(tid) * wpr_ro;
            const int32_t raw = p13_dot_int4_planes(c_pos + c_base, c_neg + c_base, s_ap, s_an, wpr_ro);
            const int32_t sc = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(c_scale[tid])) >> 8)
                             + static_cast<int32_t>(cell_bias_q8[tid]);
            s_cell_sc[tid] = sc;
            s_used[tid] = 0;
        }
        __syncthreads();

        const int k_cells = (top_k_cells < 1) ? 1 : ((top_k_cells > 16) ? 16 : top_k_cells);
        for (int sel = 0; sel < k_cells; ++sel) {
            int32_t my_sc = s_cell_sc[tid];
            uint32_t my_id = static_cast<uint32_t>(tid);
            uint32_t my_av = (s_used[tid] == 0) ? 1U : 0U;
            for (int off = 16; off > 0; off >>= 1) {
                const int32_t osc = __shfl_down_sync(0xFFFFFFFFU, my_sc, off);
                const uint32_t oid = __shfl_down_sync(0xFFFFFFFFU, my_id, off);
                const uint32_t oav = __shfl_down_sync(0xFFFFFFFFU, my_av, off);
                if (oav != 0U && (my_av == 0U || osc > my_sc || (osc == my_sc && oid < my_id))) {
                    my_sc = osc;
                    my_id = oid;
                    my_av = 1U;
                }
            }
            if (lane == 0) {
                s_wsc[warp_id] = my_sc;
                s_wid[warp_id] = my_id;
                s_wavail[warp_id] = static_cast<uint8_t>(my_av);
            }
            __syncthreads();
            if (tid == 0) {
                int32_t b_sc = s_wsc[0];
                uint32_t b_id = s_wid[0];
                uint8_t b_av = s_wavail[0];
                for (int w = 1; w < 8; ++w) {
                    const uint8_t oav = s_wavail[w];
                    const int32_t osc = s_wsc[w];
                    const uint32_t oid = s_wid[w];
                    if (oav != 0U && (b_av == 0U || osc > b_sc || (osc == b_sc && oid < b_id))) {
                        b_sc = osc;
                        b_id = oid;
                        b_av = 1U;
                    }
                }
                s_used[b_id] = 1;
                s_topk[sel] = b_id;
            }
            __syncthreads();
        }

        int32_t loc_max = -2147483647 - 1;
        uint32_t loc_id = 0;
        uint8_t loc_found = 0;
        for (int sel = 0; sel < k_cells; ++sel) {
            const uint32_t cid = s_topk[sel];
            const uint32_t start = cell_offsets[cid];
            const uint32_t end = cell_offsets[cid + 1];
            for (uint32_t idx = start + static_cast<uint32_t>(tid); idx < end; idx += 256U) {
                const uint32_t tok = cell_tokens[idx];
                const size_t v_base = static_cast<size_t>(tok) * wpr_ro;
                const int32_t raw = p13_dot_int4_planes(voc_pos + v_base, voc_neg + v_base, s_ap, s_an, wpr_ro);
                const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[tok])) >> 8)
                                 + static_cast<int32_t>(voc_bias_q8[tok]);
                if (loc_found == 0 || lg > loc_max || (lg == loc_max && tok < loc_id)) {
                    loc_max = lg;
                    loc_id = tok;
                    loc_found = 1;
                }
            }
        }
        s_max_l[tid] = loc_max;
        s_max_id[tid] = loc_id;
        s_found[tid] = loc_found;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const uint8_t of = s_found[tid + stride];
                const int32_t ol = s_max_l[tid + stride];
                const uint32_t oid = s_max_id[tid + stride];
                if (of != 0 && (s_found[tid] == 0 || ol > s_max_l[tid] || (ol == s_max_l[tid] && oid < s_max_id[tid]))) {
                    s_max_l[tid] = ol;
                    s_max_id[tid] = oid;
                    s_found[tid] = 1;
                }
            }
            __syncthreads();
        }
        if (s_found[0] != 0) {
            if (tid == 0) out_draft_toks[out_idx] = s_max_id[0];
            return;
        }
    }

    // Fallback or full-vocab exact argmax
    int32_t loc_max = -2147483647 - 1;
    uint32_t loc_id = 0;
    for (int v = tid; v < vocab_size; v += 256) {
        const size_t v_base = static_cast<size_t>(v) * wpr_ro;
        const int32_t raw = p13_dot_int4_planes(voc_pos + v_base, voc_neg + v_base, s_ap, s_an, wpr_ro);
        const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                         + static_cast<int32_t>(voc_bias_q8[v]);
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
            const int32_t ol = s_max_l[tid + stride];
            const uint32_t oid = s_max_id[tid + stride];
            if (ol > s_max_l[tid] || (ol == s_max_l[tid] && oid < s_max_id[tid])) {
                s_max_l[tid] = ol;
                s_max_id[tid] = oid;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_draft_toks[out_idx] = s_max_id[0];
    }
}

/// P3-D RLVR readout forward + GRPO advantage/KL gradient kernel (arbitrary vocab, 0 spills).
/// Bit-exact mathematical mirror of `uor_r4_core::p3c_mtp_rlvr::rlvr_advantage_logit_grad_f64`.
/// Launch: grid=(N, 1, 1), block=(256, 1, 1), ro_dim <= 2048.
extern "C" __global__ __launch_bounds__(256, 2) void rlvr_adv_readout_bwd_kernel(
    const uint64_t* __restrict__ ro_act_pos,   // [N * 3 * wpr_ro]
    const uint64_t* __restrict__ ro_act_neg,   // [N * 3 * wpr_ro]
    const uint16_t* __restrict__ targets,      // [N]
    const uint8_t* __restrict__ loss_mask,     // [N]
    const float* __restrict__ advantages,      // [N] (GRPO advantage per token)
    const uint64_t* __restrict__ voc_pos,      // [vocab_size * wpr_ro]
    const uint64_t* __restrict__ voc_neg,      // [vocab_size * wpr_ro]
    const int16_t* __restrict__ voc_scale,     // [vocab_size]
    const int16_t* __restrict__ voc_bias_q8,   // [vocab_size]
    const float* __restrict__ ref_logits,      // nullable [N * vocab_size]
    float* __restrict__ d_logits_out,          // nullable [N * vocab_size] (also used as lg cache / save_logits_only output)
    float* __restrict__ d_ro_act_out,          // nullable [N * ro_dim]
    float* __restrict__ tok_ce_out,            // nullable [N] (unweighted CE NLL)
    float* __restrict__ tok_rlvr_loss_out,     // nullable [N] (advantage * CE + kl_beta * KL)
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size,
    float kl_beta,
    int32_t save_logits_only
) {
    const int n = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (n >= N) return;

    const int wpr_ro = ro_dim >> 6;
    __shared__ uint64_t s_ap[96];
    __shared__ uint64_t s_an[96];
    __shared__ float s_red1[256];
    __shared__ float s_red2[256];
    __shared__ float s_gsc[256];
    __shared__ float s_tgt_x;

    const int total_ap = 3 * wpr_ro;
    if (tid < total_ap) {
        const size_t off = static_cast<size_t>(n) * total_ap + tid;
        s_ap[tid] = ro_act_pos[off];
        s_an[tid] = ro_act_neg[off];
    }
    if (tid == 0) s_tgt_x = 0.0f;
    __syncthreads();

    const bool active = (loss_mask[n] != 0);
    const int target_tok = static_cast<int>(targets[n]) % vocab_size;
    float* dl = (d_logits_out != nullptr) ? (d_logits_out + static_cast<size_t>(n) * vocab_size) : nullptr;
    const float* rl = (ref_logits != nullptr) ? (ref_logits + static_cast<size_t>(n) * vocab_size) : nullptr;
    const bool use_kl = (kl_beta > 0.0f && rl != nullptr);

    // Pass 1A: score all vocab_size rows; find max_s (and max_r if use_kl).
    float loc_max_s = -1e30f;
    float loc_max_r = -1e30f;
    for (int v = tid; v < vocab_size; v += 256) {
        const size_t base = static_cast<size_t>(v) * wpr_ro;
        const int32_t raw = p13_dot_int4_planes(voc_pos + base, voc_neg + base, s_ap, s_an, wpr_ro);
        const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                         + static_cast<int32_t>(voc_bias_q8[v]);
        const float lg_f = static_cast<float>(lg) * (1.0f / 32.0f);
        if (dl != nullptr) {
            dl[v] = (save_logits_only != 0 || active) ? lg_f : 0.0f;
        }
        if (v == target_tok) s_tgt_x = lg_f;
        if (lg_f > loc_max_s) loc_max_s = lg_f;
        if (use_kl) {
            const float r_f = rl[v];
            if (r_f > loc_max_r) loc_max_r = r_f;
        }
    }
    if (save_logits_only != 0) {
        return;
    }

    if (!active) {
        if (tid == 0) {
            if (tok_ce_out != nullptr) tok_ce_out[n] = 0.0f;
            if (tok_rlvr_loss_out != nullptr) tok_rlvr_loss_out[n] = 0.0f;
        }
        if (d_ro_act_out != nullptr) {
            for (int j = tid; j < ro_dim; j += 256) {
                d_ro_act_out[static_cast<size_t>(n) * ro_dim + j] = 0.0f;
            }
        }
        return;
    }

    s_red1[tid] = loc_max_s;
    s_red2[tid] = loc_max_r;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red1[tid] = fmaxf(s_red1[tid], s_red1[tid + stride]);
            if (use_kl) s_red2[tid] = fmaxf(s_red2[tid], s_red2[tid + stride]);
        }
        __syncthreads();
    }
    const float max_s = s_red1[0];
    const float max_r = s_red2[0];

    // Pass 1B: compute Z_s (and Z_r if use_kl)
    float loc_zs = 0.0f;
    float loc_zr = 0.0f;
    if (dl != nullptr) {
        for (int v = tid; v < vocab_size; v += 256) {
            loc_zs += expf(dl[v] - max_s);
            if (use_kl) loc_zr += expf(rl[v] - max_r);
        }
    } else {
        for (int v = tid; v < vocab_size; v += 256) {
            const size_t base = static_cast<size_t>(v) * wpr_ro;
            const int32_t raw = p13_dot_int4_planes(voc_pos + base, voc_neg + base, s_ap, s_an, wpr_ro);
            const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                             + static_cast<int32_t>(voc_bias_q8[v]);
            loc_zs += expf(static_cast<float>(lg) * (1.0f / 32.0f) - max_s);
            if (use_kl) loc_zr += expf(rl[v] - max_r);
        }
    }
    s_red1[tid] = loc_zs;
    s_red2[tid] = loc_zr;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red1[tid] += s_red1[tid + stride];
            if (use_kl) s_red2[tid] += s_red2[tid + stride];
        }
        __syncthreads();
    }
    const float z_s = fmaxf(s_red1[0], 1e-8f);
    const float z_r = fmaxf(s_red2[0], 1e-8f);
    const float inv_zs = 1.0f / z_s;
    const float inv_zr = 1.0f / z_r;
    const float log_zs = logf(z_s);
    const float log_zr = use_kl ? logf(z_r) : 0.0f;
    const float adv = advantages[n];

    // Optional KL sum for tok_rlvr_loss_out
    float kl_sum = 0.0f;
    if (use_kl && tok_rlvr_loss_out != nullptr) {
        float loc_kl = 0.0f;
        for (int v = tid; v < vocab_size; v += 256) {
            float x_s = 0.0f;
            if (dl != nullptr) {
                x_s = dl[v];
            } else {
                const size_t base = static_cast<size_t>(v) * wpr_ro;
                const int32_t raw = p13_dot_int4_planes(voc_pos + base, voc_neg + base, s_ap, s_an, wpr_ro);
                const int32_t lg = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(voc_scale[v])) >> 8)
                                 + static_cast<int32_t>(voc_bias_q8[v]);
                x_s = static_cast<float>(lg) * (1.0f / 32.0f);
            }
            const float r_f = rl[v];
            const float p_r = expf(r_f - max_r) * inv_zr;
            const float log_pr = (r_f - max_r) - log_zr;
            const float log_ps = (x_s - max_s) - log_zs;
            loc_kl += p_r * (log_pr - log_ps);
        }
        s_red1[tid] = loc_kl;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_red1[tid] += s_red1[tid + stride];
            __syncthreads();
        }
        kl_sum = s_red1[0];
    }

    if (tid == 0) {
        const float ce_loss = -(s_tgt_x - max_s - log_zs);
        if (tok_ce_out != nullptr) tok_ce_out[n] = ce_loss;
        if (tok_rlvr_loss_out != nullptr) tok_rlvr_loss_out[n] = adv * ce_loss + kl_beta * kl_sum;
    }
    __syncthreads();

    if (dl == nullptr) return;

    // Pass 2: tiled write of d_logits_out & ZERO-ATOMIC accumulation into d_ro_act_out (ro_dim <= 2048).
    float acc_ro[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) acc_ro[c] = 0.0f;
    const bool has_ro = (d_ro_act_out != nullptr);
    const int n_cols_t = (ro_dim + 255) >> 8;

    for (int v0 = 0; v0 < vocab_size; v0 += 256) {
        const int v = v0 + tid;
        float gsc = 0.0f;
        if (v < vocab_size) {
            const float x_s = dl[v];
            const float p_s = expf(x_s - max_s) * inv_zs;
            const float y_s = (v == target_tok) ? 1.0f : 0.0f;
            float g = adv * (p_s - y_s);
            if (use_kl) {
                const float p_r = expf(rl[v] - max_r) * inv_zr;
                g += kl_beta * (p_s - p_r);
            }
            dl[v] = g;
            const float sc = static_cast<float>(voc_scale[v]) * (1.0f / 256.0f) * (1.0f / 32.0f) * 3.0f;
            gsc = g * sc;
        }
        s_gsc[tid] = gsc;
        __syncthreads();

        if (has_ro) {
            const int chunk_len = min(256, vocab_size - v0);
            for (int c = 0; c < n_cols_t; ++c) {
                const int j = tid + (c << 8);
                if (j < ro_dim) {
                    const int w = j >> 6, bit = j & 63;
                    float acc = acc_ro[c];
                    for (int dv = 0; dv < chunk_len; ++dv) {
                        const size_t base = static_cast<size_t>(v0 + dv) * wpr_ro + w;
                        const int wt = static_cast<int>((voc_pos[base] >> bit) & 1ULL)
                                     - static_cast<int>((voc_neg[base] >> bit) & 1ULL);
                        if (wt != 0) acc += s_gsc[dv] * static_cast<float>(wt);
                    }
                    acc_ro[c] = acc;
                }
            }
        }
        __syncthreads();
    }
    if (has_ro) {
        for (int c = 0; c < n_cols_t; ++c) {
            const int j = tid + (c << 8);
            if (j < ro_dim) d_ro_act_out[static_cast<size_t>(n) * ro_dim + j] = fminf(fmaxf(acc_ro[c], -4.0f), 4.0f);
        }
    }
}

// ============================================================================
// Phase 5A Fast 32K Training Kernels (Training-Only — ZERO Serving Changes)
// ============================================================================

/// Unpacks ternary bit-plane readout weights [V * wpr_ro] into int8 [V * ro_dim] in {-1, 0, +1}.
/// Grid: (ceil(V / 4), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void unpack_voc_ternary_i8_kernel(
    const uint64_t* __restrict__ voc_pos,
    const uint64_t* __restrict__ voc_neg,
    int8_t* __restrict__ voc_i8,
    int32_t vocab_size,
    int32_t ro_dim
) {
    const int wpr = ro_dim >> 6;
    const int tid = static_cast<int>(threadIdx.x);
    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int row_sub = tid >> 6;      // 0..3
    const int j_in_64 = tid & 63;      // 0..63
    const int v = row_base + row_sub;
    if (v >= vocab_size) return;
    const size_t plane_base = static_cast<size_t>(v) * wpr;
    int8_t* dst = voc_i8 + static_cast<size_t>(v) * ro_dim;
    for (int w = 0; w < wpr; ++w) {
        const uint64_t wp = voc_pos[plane_base + w];
        const uint64_t wn = voc_neg[plane_base + w];
        const int p = static_cast<int>((wp >> j_in_64) & 1ULL);
        const int m = static_cast<int>((wn >> j_in_64) & 1ULL);
        dst[(w << 6) + j_in_64] = static_cast<int8_t>(p - m);
    }
}

/// Precomputes normalized top-K teacher probabilities p_T and (mt, log_z) per token for UORD distillation.
/// Grid: (N, 1, 1), Block: (64, 1, 1). Supports top_k in 1..=64.
extern "C" __global__ __launch_bounds__(64) void prepare_uord_teacher_pt_kernel(
    const int16_t* __restrict__ cand_q88,
    const uint8_t* __restrict__ mask,
    float* __restrict__ out_pt,
    float* __restrict__ out_mt,
    float* __restrict__ out_log_z,
    int32_t N,
    int32_t top_k,
    float distill_temp
) {
    const int n = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (n >= N) return;
    const int k_eff = (top_k > 64) ? 64 : top_k;
    if (mask[n] == 0) {
        if (tid < k_eff) out_pt[static_cast<size_t>(n) * top_k + tid] = 0.0f;
        if (tid == 0) {
            out_mt[n] = 0.0f;
            out_log_z[n] = 0.0f;
        }
        return;
    }
    __shared__ float s_buf[64];
    const float inv_temp = 1.0f / fmaxf(distill_temp, 1e-4f);
    float t_sc = -1e30f;
    if (tid < k_eff) {
        t_sc = static_cast<float>(cand_q88[static_cast<size_t>(n) * top_k + tid]) * (1.0f / 256.0f) * inv_temp;
    }
    s_buf[tid] = t_sc;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + stride]);
        __syncthreads();
    }
    const float mt = s_buf[0];
    float te = (tid < k_eff) ? expf(t_sc - mt) : 0.0f;
    s_buf[tid] = te;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) s_buf[tid] += s_buf[tid + stride];
        __syncthreads();
    }
    const float zt = fmaxf(s_buf[0], 1e-8f);
    if (tid < k_eff) {
        out_pt[static_cast<size_t>(n) * top_k + tid] = te / zt;
    }
    if (tid == 0) {
        out_mt[n] = mt;
        out_log_z[n] = logf(zt);
    }
}

/// SM 8.9 Tensor-Core batched readout forward + CE/UORD loss + backward d_logits & d_ro_dact.
/// Training-only replacement for readout_fwd_distill_kernel (64 tokens/CTA, INT8 TC Pass 1 & 2,
/// FP16->FP32 TC Pass 2 d_ro_dact, O(top_k) sparse teacher subtraction instead of O(V * top_k),
/// and optional d_logits_out == nullptr for zero-HBM MTP heads).
/// Precondition: ro_dim <= 256 && (ro_dim % 32 == 0).
/// Grid: (ceil(N / 64), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tc_readout_fwd_distill_kernel(
    const int8_t* __restrict__ ro_act_i8,      // [N * ro_dim]
    const uint16_t* __restrict__ targets,      // [N]
    const uint8_t* __restrict__ mask,          // [N]
    const int8_t* __restrict__ voc_i8,         // [vocab_size * ro_dim]
    const int16_t* __restrict__ voc_scale,     // [vocab_size]
    const int16_t* __restrict__ voc_bias_q8,   // [vocab_size]
    const uint32_t* __restrict__ cand_ids,     // nullable [N * top_k]
    const int16_t* __restrict__ cand_q88,      // nullable [N * top_k]
    const float* __restrict__ teacher_pt,      // nullable [N * top_k]
    const float* __restrict__ teacher_mt,      // nullable [N]
    const float* __restrict__ teacher_logz,    // nullable [N]
    float* __restrict__ d_logits_out,          // nullable [N * vocab_size] (null for MTP!)
    float* __restrict__ d_ro_act_out,          // nullable [N * ro_dim]
    uint32_t* __restrict__ out_pred_tok,       // nullable [N]
    float* __restrict__ accum_loss,            // nullable [3]
    float* __restrict__ tok_loss_out,          // nullable [N]
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size,
    int32_t top_k_distill,
    float distill_alpha,
    float distill_temp
) {
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    if (n0 >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31
    const int w_tok = warp_id >> 1; // 0..3 (16 tokens each)
    const int w_half = warp_id & 1; // 0..1 (32 vocab cols in P1 / ro_dim/2 in P2)
    const int grp = lane >> 2;      // 0..7
    const int t4 = lane & 3;        // 0..3
    const int wm = w_tok * 16;
    const int r0 = wm + grp;
    const int r1 = r0 + 8;

    const float alpha = fminf(fmaxf(distill_alpha, 0.0f), 1.0f);
    const bool use_distill = (alpha > 0.0f && top_k_distill > 0 && cand_ids != nullptr &&
                              cand_q88 != nullptr && teacher_pt != nullptr &&
                              teacher_mt != nullptr && teacher_logz != nullptr);
    const float temp = fmaxf(distill_temp, 1e-4f);
    const float inv_temp = 1.0f / temp;
    const int ro_chunks_i4 = ro_dim >> 4; // 16 bytes per int4

    __shared__ __align__(16) int8_t s_act_i8[64][256];
    __shared__ __align__(16) int8_t s_voc_i8[64][256];
    __shared__ __align__(16) __half s_gsc_f16[64][64];
    __shared__ int16_t s_vsc[64];
    __shared__ int16_t s_vbias[64];
    __shared__ int32_t s_tgt[64];
    __shared__ uint8_t s_act_msk[64];
    __shared__ int32_t s_max_lg[64];
    __shared__ uint32_t s_best_tok[64];
    __shared__ float s_tgt_x[64];
    __shared__ float s_z1[64];
    __shared__ float s_zt[64];
    __shared__ int32_t s_h_max[64][2];
    __shared__ uint32_t s_h_id[64][2];
    __shared__ float s_h_z1[64][2];
    __shared__ float s_h_zt[64][2];
    __shared__ float s_h_tgt[64][2];

    // Load 64 tokens of ro_act_i8 via coalesced int4 loads.
    const int total_act_i4 = 64 * ro_chunks_i4;
    const int4 zero4 = make_int4(0, 0, 0, 0);
    for (int idx = tid; idx < total_act_i4; idx += 256) {
        const int row = idx / ro_chunks_i4;
        const int c4 = idx % ro_chunks_i4;
        const int gn = n0 + row;
        int4 val = zero4;
        if (gn < N) {
            val = *reinterpret_cast<const int4*>(ro_act_i8 + static_cast<size_t>(gn) * ro_dim + (c4 << 4));
        }
        *reinterpret_cast<int4*>(&s_act_i8[row][c4 << 4]) = val;
    }
    if (tid < 64) {
        const int gn = n0 + tid;
        if (gn < N) {
            s_tgt[tid] = static_cast<int32_t>(targets[gn]);
            s_act_msk[tid] = mask[gn];
        } else {
            s_tgt[tid] = -1;
            s_act_msk[tid] = 0;
        }
    }
    __syncthreads();

    const int tgt0 = s_tgt[r0];
    const int tgt1 = s_tgt[r1];
    const bool act0 = (s_act_msk[r0] != 0);
    const bool act1 = (s_act_msk[r1] != 0);

    // Per-half online-max stats for this warp's 2 rows (r0, r1).
    int32_t mx0 = -2147483647 - 1, mx1 = -2147483647 - 1;
    uint32_t id0 = 0xFFFFFFFFU, id1 = 0xFFFFFFFFU;
    float z1_0 = 0.0f, z1_1 = 0.0f;
    float zt_0 = 0.0f, zt_1 = 0.0f;
    float tgtx_0 = 0.0f, tgtx_1 = 0.0f;

    const int k_a0 = t4 * 4;
    const int k_a1 = k_a0 + 16;

    // ===================== PASS 1: online max, argmax, z1, zt, tgt_x =====================
    for (int v0 = 0; v0 < vocab_size; v0 += 64) {
        for (int idx = tid; idx < total_act_i4; idx += 256) {
            const int vl = idx / ro_chunks_i4;
            const int c4 = idx % ro_chunks_i4;
            const int gv = v0 + vl;
            int4 val = zero4;
            if (gv < vocab_size) {
                val = *reinterpret_cast<const int4*>(voc_i8 + static_cast<size_t>(gv) * ro_dim + (c4 << 4));
            }
            *reinterpret_cast<int4*>(&s_voc_i8[vl][c4 << 4]) = val;
        }
        if (tid < 64) {
            const int gv = v0 + tid;
            if (gv < vocab_size) {
                s_vsc[tid] = voc_scale[gv];
                s_vbias[tid] = voc_bias_q8[gv];
            } else {
                s_vsc[tid] = 0;
                s_vbias[tid] = 0;
            }
        }
        __syncthreads();

        int32_t acc[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j][0] = 0; acc[j][1] = 0; acc[j][2] = 0; acc[j][3] = 0;
        }
        const int vn_base = w_half * 32;
        for (int ks = 0; ks < ro_dim; ks += 32) {
            const uint32_t a0 = p13_pack_s8x4(&s_act_i8[r0][ks + k_a0]);
            const uint32_t a1 = p13_pack_s8x4(&s_act_i8[r1][ks + k_a0]);
            const uint32_t a2 = p13_pack_s8x4(&s_act_i8[r0][ks + k_a1]);
            const uint32_t a3 = p13_pack_s8x4(&s_act_i8[r1][ks + k_a1]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nb = vn_base + j * 8 + grp;
                const uint32_t b0 = p13_pack_s8x4(&s_voc_i8[nb][ks + k_a0]);
                const uint32_t b1 = p13_pack_s8x4(&s_voc_i8[nb][ks + k_a1]);
                p13_mma_m16n8k32_s8(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                    a0, a1, a2, a3, b0, b1);
            }
        }

        // Convert to int32 lg & update online max / argmax / z1 / zt.
        int32_t lg0[8], lg1[8];
        int32_t tmx0 = mx0, tmx1 = mx1;
        uint32_t tid0 = id0, tid1 = id1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int vl = vn_base + j * 8 + t4 * 2 + c;
                const int gv = v0 + vl;
                const int idx8 = j * 2 + c;
                if (gv < vocab_size) {
                    const int64_t sc_v = static_cast<int64_t>(s_vsc[vl]);
                    const int32_t b_v = static_cast<int32_t>(s_vbias[vl]);
                    const int32_t l0 = static_cast<int32_t>((static_cast<int64_t>(acc[j][c]) * sc_v) >> 8) + b_v;
                    const int32_t l1 = static_cast<int32_t>((static_cast<int64_t>(acc[j][c + 2]) * sc_v) >> 8) + b_v;
                    lg0[idx8] = l0;
                    lg1[idx8] = l1;
                    if (gv == tgt0) tgtx_0 = static_cast<float>(l0) * (1.0f / 32.0f);
                    if (gv == tgt1) tgtx_1 = static_cast<float>(l1) * (1.0f / 32.0f);
                    if (tid0 == 0xFFFFFFFFU || l0 > tmx0 || (l0 == tmx0 && static_cast<uint32_t>(gv) < tid0)) {
                        tmx0 = l0; tid0 = static_cast<uint32_t>(gv);
                    }
                    if (tid1 == 0xFFFFFFFFU || l1 > tmx1 || (l1 == tmx1 && static_cast<uint32_t>(gv) < tid1)) {
                        tmx1 = l1; tid1 = static_cast<uint32_t>(gv);
                    }
                } else {
                    lg0[idx8] = -2147483647 - 1;
                    lg1[idx8] = -2147483647 - 1;
                }
            }
        }
        if (act0 && tmx0 > mx0 && id0 != 0xFFFFFFFFU) {
            const float d_f = static_cast<float>(mx0 - tmx0) * (1.0f / 32.0f);
            z1_0 *= expf(d_f);
            if (use_distill) zt_0 *= expf(d_f * inv_temp);
        }
        if (act1 && tmx1 > mx1 && id1 != 0xFFFFFFFFU) {
            const float d_f = static_cast<float>(mx1 - tmx1) * (1.0f / 32.0f);
            z1_1 *= expf(d_f);
            if (use_distill) zt_1 *= expf(d_f * inv_temp);
        }
        mx0 = tmx0; id0 = tid0;
        mx1 = tmx1; id1 = tid1;
        if (act0 || act1) {
            const float m0_f = static_cast<float>(mx0) * (1.0f / 32.0f);
            const float m1_f = static_cast<float>(mx1) * (1.0f / 32.0f);
            const float mt0_f = m0_f * inv_temp;
            const float mt1_f = m1_f * inv_temp;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int vl = vn_base + j * 8 + t4 * 2 + c;
                    if (v0 + vl < vocab_size) {
                        const int idx8 = j * 2 + c;
                        if (act0) {
                            const float x0 = static_cast<float>(lg0[idx8]) * (1.0f / 32.0f);
                            z1_0 += expf(x0 - m0_f);
                            if (use_distill) zt_0 += expf(x0 * inv_temp - mt0_f);
                        }
                        if (act1) {
                            const float x1 = static_cast<float>(lg1[idx8]) * (1.0f / 32.0f);
                            z1_1 += expf(x1 - m1_f);
                            if (use_distill) zt_1 += expf(x1 * inv_temp - mt1_f);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Reduce per-row stats across the 4 lanes in the same row group (t4 = 0..3).
    #pragma unroll
    for (int mask_x = 1; mask_x <= 2; mask_x <<= 1) {
        const int32_t om0 = __shfl_xor_sync(0xFFFFFFFFU, mx0, mask_x);
        const uint32_t oi0 = __shfl_xor_sync(0xFFFFFFFFU, id0, mask_x);
        const float oz1_0 = __shfl_xor_sync(0xFFFFFFFFU, z1_0, mask_x);
        const float ozt_0 = __shfl_xor_sync(0xFFFFFFFFU, zt_0, mask_x);
        tgtx_0 += __shfl_xor_sync(0xFFFFFFFFU, tgtx_0, mask_x);
        const int32_t nm0 = (om0 > mx0) ? om0 : mx0;
        const uint32_t ni0 = (oi0 != 0xFFFFFFFFU && (id0 == 0xFFFFFFFFU || om0 > mx0 || (om0 == mx0 && oi0 < id0))) ? oi0 : id0;
        if (act0) {
            const float s_a = (mx0 < nm0 && id0 != 0xFFFFFFFFU) ? expf(static_cast<float>(mx0 - nm0) * (1.0f / 32.0f)) : 1.0f;
            const float s_b = (om0 < nm0 && oi0 != 0xFFFFFFFFU) ? expf(static_cast<float>(om0 - nm0) * (1.0f / 32.0f)) : 1.0f;
            const float st_a = (use_distill && mx0 < nm0 && id0 != 0xFFFFFFFFU) ? expf(static_cast<float>(mx0 - nm0) * (1.0f / 32.0f) * inv_temp) : 1.0f;
            const float st_b = (use_distill && om0 < nm0 && oi0 != 0xFFFFFFFFU) ? expf(static_cast<float>(om0 - nm0) * (1.0f / 32.0f) * inv_temp) : 1.0f;
            z1_0 = z1_0 * s_a + oz1_0 * s_b;
            if (use_distill) zt_0 = zt_0 * st_a + ozt_0 * st_b;
        }
        mx0 = nm0; id0 = ni0;

        const int32_t om1 = __shfl_xor_sync(0xFFFFFFFFU, mx1, mask_x);
        const uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFU, id1, mask_x);
        const float oz1_1 = __shfl_xor_sync(0xFFFFFFFFU, z1_1, mask_x);
        const float ozt_1 = __shfl_xor_sync(0xFFFFFFFFU, zt_1, mask_x);
        tgtx_1 += __shfl_xor_sync(0xFFFFFFFFU, tgtx_1, mask_x);
        const int32_t nm1 = (om1 > mx1) ? om1 : mx1;
        const uint32_t ni1 = (oi1 != 0xFFFFFFFFU && (id1 == 0xFFFFFFFFU || om1 > mx1 || (om1 == mx1 && oi1 < id1))) ? oi1 : id1;
        if (act1) {
            const float s_a = (mx1 < nm1 && id1 != 0xFFFFFFFFU) ? expf(static_cast<float>(mx1 - nm1) * (1.0f / 32.0f)) : 1.0f;
            const float s_b = (om1 < nm1 && oi1 != 0xFFFFFFFFU) ? expf(static_cast<float>(om1 - nm1) * (1.0f / 32.0f)) : 1.0f;
            const float st_a = (use_distill && mx1 < nm1 && id1 != 0xFFFFFFFFU) ? expf(static_cast<float>(mx1 - nm1) * (1.0f / 32.0f) * inv_temp) : 1.0f;
            const float st_b = (use_distill && om1 < nm1 && oi1 != 0xFFFFFFFFU) ? expf(static_cast<float>(om1 - nm1) * (1.0f / 32.0f) * inv_temp) : 1.0f;
            z1_1 = z1_1 * s_a + oz1_1 * s_b;
            if (use_distill) zt_1 = zt_1 * st_a + ozt_1 * st_b;
        }
        mx1 = nm1; id1 = ni1;
    }

    if (t4 == 0) {
        s_h_max[r0][w_half] = mx0; s_h_id[r0][w_half] = id0; s_h_z1[r0][w_half] = z1_0; s_h_zt[r0][w_half] = zt_0; s_h_tgt[r0][w_half] = tgtx_0;
        s_h_max[r1][w_half] = mx1; s_h_id[r1][w_half] = id1; s_h_z1[r1][w_half] = z1_1; s_h_zt[r1][w_half] = zt_1; s_h_tgt[r1][w_half] = tgtx_1;
    }
    __syncthreads();

    // Merge w_half = 0 and 1, write pred_tok & accum_loss.
    if (tid < 64) {
        const int gn = n0 + tid;
        if (gn < N) {
            const int32_t m_a = s_h_max[tid][0], m_b = s_h_max[tid][1];
            const uint32_t i_a = s_h_id[tid][0], i_b = s_h_id[tid][1];
            const int32_t mg = (m_b > m_a) ? m_b : m_a;
            const uint32_t ig = (i_b != 0xFFFFFFFFU && (i_a == 0xFFFFFFFFU || m_b > m_a || (m_b == m_a && i_b < i_a))) ? i_b : i_a;
            s_max_lg[tid] = mg;
            s_best_tok[tid] = ig;
            if (out_pred_tok != nullptr) out_pred_tok[gn] = ig;
            const float tx = s_h_tgt[tid][0] + s_h_tgt[tid][1];
            s_tgt_x[tid] = tx;
            if (s_act_msk[tid] != 0) {
                const float d_a = static_cast<float>(m_a - mg) * (1.0f / 32.0f);
                const float d_b = static_cast<float>(m_b - mg) * (1.0f / 32.0f);
                const float z1_g = fmaxf(s_h_z1[tid][0] * expf(d_a) + s_h_z1[tid][1] * expf(d_b), 1e-8f);
                const float zt_g = use_distill
                    ? fmaxf(s_h_zt[tid][0] * expf(d_a * inv_temp) + s_h_zt[tid][1] * expf(d_b * inv_temp), 1e-8f)
                    : 1.0f;
                s_z1[tid] = z1_g;
                s_zt[tid] = zt_g;
                const float max_f = static_cast<float>(mg) * (1.0f / 32.0f);
                const float ce_loss = -(tx - max_f - logf(z1_g));
                if (tok_loss_out != nullptr && !use_distill) {
                    tok_loss_out[gn] = (1.0f - alpha) * ce_loss;
                }
                if (accum_loss != nullptr) {
                    atomicAdd(&accum_loss[0], ce_loss);
                    atomicAdd(&accum_loss[1], 1.0f);
                    if (static_cast<int>(ig) == s_tgt[tid]) {
                        atomicAdd(&accum_loss[2], 1.0f);
                    }
                }
            } else {
                s_z1[tid] = 1.0f;
                s_zt[tid] = 1.0f;
                if (tok_loss_out != nullptr) tok_loss_out[gn] = 0.0f;
            }
        }
    }
    __syncthreads();

    // If per-token loss is requested with UORD distillation, compute exact KL over top_k candidates.
    if (use_distill && tok_loss_out != nullptr) {
        const int k_eff = (top_k_distill > 64) ? 64 : top_k_distill;
        for (int tl = warp_id; tl < 64; tl += 8) {
            const int gn = n0 + tl;
            if (gn >= N || s_act_msk[tl] == 0) continue;
            const float m_t = static_cast<float>(s_max_lg[tl]) * (1.0f / 32.0f) * inv_temp;
            const float log_zst = logf(s_zt[tl]);
            const float t_mt = teacher_mt[gn];
            const float t_lz = teacher_logz[gn];
            float kl_loc = 0.0f;
            for (int k = lane; k < k_eff; k += 32) {
                const size_t c_off = static_cast<size_t>(gn) * top_k_distill + k;
                const uint32_t cid = cand_ids[c_off];
                const float pt = teacher_pt[c_off];
                const float t_sc = static_cast<float>(cand_q88[c_off]) * (1.0f / 256.0f) * inv_temp;
                int32_t raw_c = 0;
                const int8_t* vrow = voc_i8 + static_cast<size_t>(cid) * ro_dim;
                for (int j = 0; j < ro_dim; ++j) {
                    raw_c += static_cast<int32_t>(vrow[j]) * static_cast<int32_t>(s_act_i8[tl][j]);
                }
                const int32_t lg_c = static_cast<int32_t>((static_cast<int64_t>(raw_c) * static_cast<int64_t>(voc_scale[cid])) >> 8)
                                   + static_cast<int32_t>(voc_bias_q8[cid]);
                const float x_cid = static_cast<float>(lg_c) * (1.0f / 32.0f);
                const float log_pt = t_sc - t_mt - t_lz;
                const float log_pst = x_cid * inv_temp - m_t - log_zst;
                kl_loc += pt * (log_pt - log_pst);
            }
            for (int off = 16; off > 0; off >>= 1) kl_loc += __shfl_down_sync(0xFFFFFFFFU, kl_loc, off);
            if (lane == 0) {
                const float max_f = static_cast<float>(s_max_lg[tl]) * (1.0f / 32.0f);
                const float ce_loss = -(s_tgt_x[tl] - max_f - logf(s_z1[tl]));
                tok_loss_out[gn] = (1.0f - alpha) * ce_loss + alpha * temp * temp * kl_loc;
            }
        }
    }

    if (d_logits_out == nullptr && d_ro_act_out == nullptr) return;

    // ===================== PASS 2: dense gradient + FP16->FP32 TC d_ro_dact =====================
    // w_half splits ro_dim cols into [0..ro_dim/2) and [ro_dim/2..ro_dim) (max 16 n-tiles of 8 = 64 float regs).
    const int ro_half = ro_dim >> 1;
    const int n_tiles = ro_half >> 3; // 16 when ro_dim == 256, 8 when ro_dim == 128
    float acc_ro[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        acc_ro[nt][0] = 0.0f; acc_ro[nt][1] = 0.0f; acc_ro[nt][2] = 0.0f; acc_ro[nt][3] = 0.0f;
    }

    const float max0_f = static_cast<float>(s_max_lg[r0]) * (1.0f / 32.0f);
    const float max1_f = static_cast<float>(s_max_lg[r1]) * (1.0f / 32.0f);
    const float mt0_f = max0_f * inv_temp;
    const float mt1_f = max1_f * inv_temp;
    const float inv_z1_0 = 1.0f / s_z1[r0];
    const float inv_z1_1 = 1.0f / s_z1[r1];
    const float inv_zt_0 = 1.0f / s_zt[r0];
    const float inv_zt_1 = 1.0f / s_zt[r1];
    const int gn0 = n0 + r0;
    const int gn1 = n0 + r1;
    const int ro_col_base = w_half * ro_half;
    const bool has_ro = (d_ro_act_out != nullptr);
    const bool has_dl = (d_logits_out != nullptr);
    const float ro_scale_const = (1.0f / 256.0f) * (1.0f / 32.0f) * 3.0f;

    for (int v0 = 0; v0 < vocab_size; v0 += 64) {
        for (int idx = tid; idx < total_act_i4; idx += 256) {
            const int vl = idx / ro_chunks_i4;
            const int c4 = idx % ro_chunks_i4;
            const int gv = v0 + vl;
            int4 val = zero4;
            if (gv < vocab_size) {
                val = *reinterpret_cast<const int4*>(voc_i8 + static_cast<size_t>(gv) * ro_dim + (c4 << 4));
            }
            *reinterpret_cast<int4*>(&s_voc_i8[vl][c4 << 4]) = val;
        }
        if (tid < 64) {
            const int gv = v0 + tid;
            if (gv < vocab_size) {
                s_vsc[tid] = voc_scale[gv];
                s_vbias[tid] = voc_bias_q8[gv];
            } else {
                s_vsc[tid] = 0;
                s_vbias[tid] = 0;
            }
        }
        __syncthreads();

        int32_t acc[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j][0] = 0; acc[j][1] = 0; acc[j][2] = 0; acc[j][3] = 0;
        }
        const int vn_base = w_half * 32;
        for (int ks = 0; ks < ro_dim; ks += 32) {
            const uint32_t a0 = p13_pack_s8x4(&s_act_i8[r0][ks + k_a0]);
            const uint32_t a1 = p13_pack_s8x4(&s_act_i8[r1][ks + k_a0]);
            const uint32_t a2 = p13_pack_s8x4(&s_act_i8[r0][ks + k_a1]);
            const uint32_t a3 = p13_pack_s8x4(&s_act_i8[r1][ks + k_a1]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nb = vn_base + j * 8 + grp;
                const uint32_t b0 = p13_pack_s8x4(&s_voc_i8[nb][ks + k_a0]);
                const uint32_t b1 = p13_pack_s8x4(&s_voc_i8[nb][ks + k_a1]);
                p13_mma_m16n8k32_s8(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                    a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int vl = vn_base + j * 8 + t4 * 2 + c;
                const int gv = v0 + vl;
                if (gv < vocab_size) {
                    const int64_t sc_v = static_cast<int64_t>(s_vsc[vl]);
                    const int32_t b_v = static_cast<int32_t>(s_vbias[vl]);
                    const float sc_f = static_cast<float>(s_vsc[vl]) * ro_scale_const;

                    float g0 = 0.0f;
                    if (act0) {
                        const int32_t l0 = static_cast<int32_t>((static_cast<int64_t>(acc[j][c]) * sc_v) >> 8) + b_v;
                        const float x0 = static_cast<float>(l0) * (1.0f / 32.0f);
                        const float p0 = expf(x0 - max0_f) * inv_z1_0;
                        g0 = (1.0f - alpha) * (p0 - ((gv == tgt0) ? 1.0f : 0.0f));
                        if (use_distill) g0 += alpha * temp * expf(x0 * inv_temp - mt0_f) * inv_zt_0;
                    }
                    if (has_dl && gn0 < N) {
                        d_logits_out[static_cast<size_t>(gn0) * vocab_size + gv] = g0;
                    }
                    if (has_ro) s_gsc_f16[r0][vl] = __float2half(g0 * sc_f);

                    float g1 = 0.0f;
                    if (act1) {
                        const int32_t l1 = static_cast<int32_t>((static_cast<int64_t>(acc[j][c + 2]) * sc_v) >> 8) + b_v;
                        const float x1 = static_cast<float>(l1) * (1.0f / 32.0f);
                        const float p1 = expf(x1 - max1_f) * inv_z1_1;
                        g1 = (1.0f - alpha) * (p1 - ((gv == tgt1) ? 1.0f : 0.0f));
                        if (use_distill) g1 += alpha * temp * expf(x1 * inv_temp - mt1_f) * inv_zt_1;
                    }
                    if (has_dl && gn1 < N) {
                        d_logits_out[static_cast<size_t>(gn1) * vocab_size + gv] = g1;
                    }
                    if (has_ro) s_gsc_f16[r1][vl] = __float2half(g1 * sc_f);
                } else if (has_ro) {
                    s_gsc_f16[r0][vl] = __float2half(0.0f);
                    s_gsc_f16[r1][vl] = __float2half(0.0f);
                }
            }
        }
        if (has_ro) {
            __syncthreads();
            #pragma unroll
            for (int vk = 0; vk < 64; vk += 16) {
                const int k0 = vk + t4 * 2;
                const int k1 = k0 + 8;
                const uint32_t a0 = p13_pack_h2(s_gsc_f16[r0][k0], s_gsc_f16[r0][k0 + 1]);
                const uint32_t a1 = p13_pack_h2(s_gsc_f16[r1][k0], s_gsc_f16[r1][k0 + 1]);
                const uint32_t a2 = p13_pack_h2(s_gsc_f16[r0][k1], s_gsc_f16[r0][k1 + 1]);
                const uint32_t a3 = p13_pack_h2(s_gsc_f16[r1][k1], s_gsc_f16[r1][k1 + 1]);
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    if (nt < n_tiles) {
                        const int col = ro_col_base + nt * 8 + grp;
                        const uint32_t b0 = p13_pack_h2(__int2half_rn(s_voc_i8[k0][col]), __int2half_rn(s_voc_i8[k0 + 1][col]));
                        const uint32_t b1 = p13_pack_h2(__int2half_rn(s_voc_i8[k1][col]), __int2half_rn(s_voc_i8[k1 + 1][col]));
                        p13_mma_m16n8k16_f16(acc_ro[nt][0], acc_ro[nt][1], acc_ro[nt][2], acc_ro[nt][3],
                                             a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (has_ro) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            if (nt < n_tiles) {
                const int c0 = ro_col_base + nt * 8 + t4 * 2;
                if (gn0 < N) {
                    float v0 = act0 ? acc_ro[nt][0] : 0.0f;
                    float v1 = act0 ? acc_ro[nt][1] : 0.0f;
                    if (!use_distill) {
                        v0 = fminf(fmaxf(v0, -4.0f), 4.0f);
                        v1 = fminf(fmaxf(v1, -4.0f), 4.0f);
                    }
                    d_ro_act_out[static_cast<size_t>(gn0) * ro_dim + c0] = v0;
                    d_ro_act_out[static_cast<size_t>(gn0) * ro_dim + c0 + 1] = v1;
                }
                if (gn1 < N) {
                    float v0 = act1 ? acc_ro[nt][2] : 0.0f;
                    float v1 = act1 ? acc_ro[nt][3] : 0.0f;
                    if (!use_distill) {
                        v0 = fminf(fmaxf(v0, -4.0f), 4.0f);
                        v1 = fminf(fmaxf(v1, -4.0f), 4.0f);
                    }
                    d_ro_act_out[static_cast<size_t>(gn1) * ro_dim + c0] = v0;
                    d_ro_act_out[static_cast<size_t>(gn1) * ro_dim + c0 + 1] = v1;
                }
            }
        }
    }

    // Sparse O(top_k) teacher subtraction + final clamp (instead of O(vocab_size * top_k)!).
    if (use_distill) {
        __syncthreads();
        const int k_eff = (top_k_distill > 64) ? 64 : top_k_distill;
        for (int tl = warp_id; tl < 64; tl += 8) {
            const int gn = n0 + tl;
            if (gn >= N || s_act_msk[tl] == 0) continue;
            if (has_dl && lane == 0) {
                for (int k = 0; k < k_eff; ++k) {
                    const size_t c_off = static_cast<size_t>(gn) * top_k_distill + k;
                    const uint32_t cid = cand_ids[c_off];
                    const float dg = -alpha * temp * teacher_pt[c_off];
                    d_logits_out[static_cast<size_t>(gn) * vocab_size + cid] += dg;
                }
            }
            if (has_ro) {
                for (int j = lane; j < ro_dim; j += 32) {
                    float d_acc = d_ro_act_out[static_cast<size_t>(gn) * ro_dim + j];
                    for (int k = 0; k < k_eff; ++k) {
                        const size_t c_off = static_cast<size_t>(gn) * top_k_distill + k;
                        const uint32_t cid = cand_ids[c_off];
                        const float dg = -alpha * temp * teacher_pt[c_off];
                        const float sc_c = static_cast<float>(voc_scale[cid]) * ro_scale_const;
                        const int8_t wt = voc_i8[static_cast<size_t>(cid) * ro_dim + j];
                        d_acc += dg * sc_c * static_cast<float>(wt);
                    }
                    d_ro_act_out[static_cast<size_t>(gn) * ro_dim + j] = fminf(fmaxf(d_acc, -4.0f), 4.0f);
                }
            }
        }
    }
}

/// SM 8.9 Tensor-Core readout weight gradient: grad_voc[v, j] = sum_n d_logits[n, v] * (ro_act_i8[n, j] / 3.0),
/// and grad_voc_bias[v] = sum_n d_logits[n, v].
/// Grid: (ceil(vocab_size / 64), ceil(ro_dim / 64), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tc_readout_grad_voc_kernel(
    const float* __restrict__ d_logits,    // [N, vocab_size]
    const int8_t* __restrict__ ro_act_i8,  // [N, ro_dim]
    float* __restrict__ grad_voc,          // [vocab_size, ro_dim]
    float* __restrict__ grad_voc_bias,     // [vocab_size]
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size
) {
    const int v0 = static_cast<int>(blockIdx.x) * 64;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int w_m = warp_id >> 1; // 0..3 (16 vocab rows)
    const int w_n = warp_id & 1;  // 0..1 (32 ro_dim cols)
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int rm = w_m * 16 + grp;
    const int cn = w_n * 32;

    __shared__ __half s_dl_t[64][68];
    __shared__ __half s_act_t[64][68];
    __shared__ float s_bacc[64];

    const bool do_bias = (blockIdx.y == 0 && grad_voc_bias != nullptr);
    if (do_bias && tid < 64) s_bacc[tid] = 0.0f;

    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int n0 = 0; n0 < N; n0 += 64) {
        const int lim_n = min(64, N - n0);
        // Load d_logits[n0 + k, v0 + mv] -> s_dl_t[mv][k]
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int idx = tid + s * 256;
            const int k = idx >> 6;
            const int mv = idx & 63;
            float dv = 0.0f;
            if (k < lim_n && (v0 + mv) < vocab_size) {
                dv = d_logits[static_cast<size_t>(n0 + k) * vocab_size + (v0 + mv)];
            }
            s_dl_t[mv][k] = __float2half(dv);
        }
        // Bias reduction in float32 (exact, no fp16 rounding).
        if (do_bias && tid < 64) {
            const int gv = v0 + tid;
            if (gv < vocab_size) {
                float bs = s_bacc[tid];
                for (int k = 0; k < lim_n; ++k) {
                    bs += d_logits[static_cast<size_t>(n0 + k) * vocab_size + gv];
                }
                s_bacc[tid] = bs;
            }
        }
        // Load exact integer ro_act_i8[n0 + k, j0 + cj] -> s_act_t[cj][k] (multiply by 1/3 once at end).
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int idx = tid + s * 256;
            const int k = idx >> 6;
            const int cj = idx & 63;
            int8_t av = 0;
            if (k < lim_n && (j0 + cj) < ro_dim) {
                av = ro_act_i8[static_cast<size_t>(n0 + k) * ro_dim + (j0 + cj)];
            }
            s_act_t[cj][k] = __int2half_rn(av);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int k0 = ks + t4 * 2;
            const int k1 = k0 + 8;
            const uint32_t a0 = p13_pack_h2(s_dl_t[rm][k0], s_dl_t[rm][k0 + 1]);
            const uint32_t a1 = p13_pack_h2(s_dl_t[rm + 8][k0], s_dl_t[rm + 8][k0 + 1]);
            const uint32_t a2 = p13_pack_h2(s_dl_t[rm][k1], s_dl_t[rm][k1 + 1]);
            const uint32_t a3 = p13_pack_h2(s_dl_t[rm + 8][k1], s_dl_t[rm + 8][k1 + 1]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = cn + j * 8 + grp;
                const uint32_t b0 = p13_pack_h2(s_act_t[col][k0], s_act_t[col][k0 + 1]);
                const uint32_t b1 = p13_pack_h2(s_act_t[col][k1], s_act_t[col][k1 + 1]);
                p13_mma_m16n8k16_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv3 = 1.0f / 3.0f;
    const int gr0 = v0 + rm;
    const int gr1 = gr0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gc = j0 + cn + j * 8 + t4 * 2;
        if (gr0 < vocab_size) {
            if (gc < ro_dim) grad_voc[static_cast<size_t>(gr0) * ro_dim + gc] = acc[j][0] * inv3;
            if (gc + 1 < ro_dim) grad_voc[static_cast<size_t>(gr0) * ro_dim + gc + 1] = acc[j][1] * inv3;
        }
        if (gr1 < vocab_size) {
            if (gc < ro_dim) grad_voc[static_cast<size_t>(gr1) * ro_dim + gc] = acc[j][2] * inv3;
            if (gc + 1 < ro_dim) grad_voc[static_cast<size_t>(gr1) * ro_dim + gc + 1] = acc[j][3] * inv3;
        }
    }
    if (do_bias && tid < 64 && (v0 + tid) < vocab_size) {
        grad_voc_bias[v0 + tid] = s_bacc[tid];
    }
}

/// Bucketed 2I x 2I router gradient using existing `perm`/`starts` over `expert_ids240`.
/// Replaces scanning all `6 * N` slots per expert (120x less work, ~29 ms/step saved!).
/// Grid: (120, 2, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_2i2i_router_grad_bucketed_kernel(
    const int8_t* __restrict__ h_i8,        // [N, ro_dim]
    const int32_t* __restrict__ perm,       // [N * 12]
    const int32_t* __restrict__ starts,     // [241]
    const float* __restrict__ dw_scores,    // [N * 6]
    float* __restrict__ grad_w_r1,          // [120, half]
    float* __restrict__ grad_w_r2,          // [120, half]
    int32_t ro_dim
) {
    const int e = static_cast<int>(blockIdx.x);
    const int side = static_cast<int>(blockIdx.y);
    const int half = ro_dim >> 1;
    const int b_id = side * 120 + e;
    const int s0 = starts[b_id];
    const int s1 = starts[b_id + 1];
    const float inv3 = 1.0f / 3.0f;
    float* dst = (side == 0) ? grad_w_r1 : grad_w_r2;
    for (int j = static_cast<int>(threadIdx.x); j < half; j += 256) {
        const int h_col = side * half + j;
        float acc = 0.0f;
        for (int s = s0; s < s1; ++s) {
            const int slot = perm[s] >> 1;
            const int tok = slot / 6;
            const float h = static_cast<float>(h_i8[static_cast<size_t>(tok) * ro_dim + h_col]) * inv3;
            acc += dw_scores[slot] * h;
        }
        dst[static_cast<size_t>(e) * half + j] = acc;
    }
}

// ============================================================================
// Phase 6B-1 Wide Tensor-Core Readout (ro_dim up to 2048, ro_dim % 64 == 0)
// ============================================================================

/// SM 8.9 Tensor-Core wide readout forward + CE + sparse top-K UORD KL + d_logits_out.
/// Tiles ro_dim in 256-wide chunks in shared memory (zero spills).
/// Does NOT accumulate d_ro_act_out inline; pair with `tc_readout_bwd_dro_kernel`.
/// Grid: (ceil(N / 64), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tc_readout_fwd_distill_wide_kernel(
    const int8_t* __restrict__ ro_act_i8,      // [N, ro_dim]
    const int16_t* __restrict__ targets,       // [N]
    const uint8_t* __restrict__ mask,          // [N]
    const int8_t* __restrict__ voc_i8,         // [vocab_size, ro_dim]
    const int16_t* __restrict__ voc_scale,     // [vocab_size]
    const int16_t* __restrict__ voc_bias_q8,   // [vocab_size]
    const uint32_t* __restrict__ cand_ids,     // nullable [N * top_k_distill]
    const int16_t* __restrict__ cand_q88,      // nullable [N * top_k_distill]
    const float* __restrict__ teacher_pt,      // nullable [N * top_k_distill]
    const float* __restrict__ teacher_mt,      // nullable [N]
    const float* __restrict__ teacher_logz,    // nullable [N]
    float* __restrict__ d_logits_out,          // nullable [N * vocab_size]
    uint32_t* __restrict__ out_pred_tok,       // nullable [N]
    float* __restrict__ accum_loss,            // nullable [3]
    float* __restrict__ tok_loss_out,          // nullable [N]
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size,
    int32_t top_k_distill,
    float distill_alpha,
    float distill_temp
) {
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    if (n0 >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int w_tok = warp_id >> 1;
    const int w_half = warp_id & 1;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm = w_tok * 16;
    const int r0 = wm + grp;
    const int r1 = r0 + 8;

    const float alpha = fminf(fmaxf(distill_alpha, 0.0f), 1.0f);
    const bool use_distill = (alpha > 0.0f && top_k_distill > 0 && cand_ids != nullptr &&
                              cand_q88 != nullptr && teacher_pt != nullptr &&
                              teacher_mt != nullptr && teacher_logz != nullptr);
    const float temp = fmaxf(distill_temp, 1e-4f);
    const float inv_temp = 1.0f / temp;
    const int4 zero4 = make_int4(0, 0, 0, 0);

    __shared__ __align__(16) int8_t s_act_i8[64][256];
    __shared__ __align__(16) int8_t s_voc_i8[64][256];
    __shared__ int16_t s_vsc[64];
    __shared__ int16_t s_vbias[64];
    __shared__ int32_t s_tgt[64];
    __shared__ uint8_t s_act_msk[64];
    __shared__ int32_t s_max_lg[64];
    __shared__ float s_tgt_x[64];
    __shared__ float s_z1[64];
    __shared__ float s_zt[64];
    __shared__ int32_t s_h_max[64][2];
    __shared__ uint32_t s_h_id[64][2];
    __shared__ float s_h_z1[64][2];
    __shared__ float s_h_zt[64][2];
    __shared__ float s_h_tgt[64][2];

    if (tid < 64) {
        const int gn = n0 + tid;
        if (gn < N) {
            s_tgt[tid] = static_cast<int32_t>(targets[gn]);
            s_act_msk[tid] = mask[gn];
        } else {
            s_tgt[tid] = -1;
            s_act_msk[tid] = 0;
        }
    }
    __syncthreads();

    const int tgt0 = s_tgt[r0];
    const int tgt1 = s_tgt[r1];
    const int gn0 = n0 + r0;
    const int gn1 = n0 + r1;
    const bool act0 = (s_act_msk[r0] != 0);
    const bool act1 = (s_act_msk[r1] != 0);
    const int k_a0 = t4 * 4;
    const int k_a1 = k_a0 + 16;

    int32_t mx0 = -2147483647 - 1, mx1 = -2147483647 - 1;
    uint32_t id0 = 0xFFFFFFFFU, id1 = 0xFFFFFFFFU;
    float z1_0 = 0.0f, z1_1 = 0.0f;
    float zt_0 = 0.0f, zt_1 = 0.0f;
    float tgtx_0 = 0.0f, tgtx_1 = 0.0f;

    // ===================== PASS 1: online max, argmax, z1, zt, tgt_x =====================
    for (int v0 = 0; v0 < vocab_size; v0 += 64) {
        if (tid < 64) {
            const int gv = v0 + tid;
            if (gv < vocab_size) {
                s_vsc[tid] = voc_scale[gv];
                s_vbias[tid] = voc_bias_q8[gv];
            } else {
                s_vsc[tid] = 0;
                s_vbias[tid] = 0;
            }
        }
        int32_t acc[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j][0] = 0; acc[j][1] = 0; acc[j][2] = 0; acc[j][3] = 0;
        }
        const int vn_base = w_half * 32;
        for (int k0 = 0; k0 < ro_dim; k0 += 256) {
            const int k_lim = min(256, ro_dim - k0);
            const int k_c4 = k_lim >> 4;
            const int total_i4 = 64 * k_c4;
            for (int idx = tid; idx < total_i4; idx += 256) {
                const int row = idx / k_c4;
                const int c4 = idx % k_c4;
                const int gn = n0 + row;
                const int gv = v0 + row;
                int4 va = zero4;
                if (gn < N) {
                    va = *reinterpret_cast<const int4*>(ro_act_i8 + static_cast<size_t>(gn) * ro_dim + k0 + (c4 << 4));
                }
                *reinterpret_cast<int4*>(&s_act_i8[row][c4 << 4]) = va;
                int4 vv = zero4;
                if (gv < vocab_size) {
                    vv = *reinterpret_cast<const int4*>(voc_i8 + static_cast<size_t>(gv) * ro_dim + k0 + (c4 << 4));
                }
                *reinterpret_cast<int4*>(&s_voc_i8[row][c4 << 4]) = vv;
            }
            __syncthreads();
            for (int ks = 0; ks < k_lim; ks += 32) {
                const uint32_t a0 = p13_pack_s8x4(&s_act_i8[r0][ks + k_a0]);
                const uint32_t a1 = p13_pack_s8x4(&s_act_i8[r1][ks + k_a0]);
                const uint32_t a2 = p13_pack_s8x4(&s_act_i8[r0][ks + k_a1]);
                const uint32_t a3 = p13_pack_s8x4(&s_act_i8[r1][ks + k_a1]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nb = vn_base + j * 8 + grp;
                    const uint32_t b0 = p13_pack_s8x4(&s_voc_i8[nb][ks + k_a0]);
                    const uint32_t b1 = p13_pack_s8x4(&s_voc_i8[nb][ks + k_a1]);
                    p13_mma_m16n8k32_s8(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                        a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        int32_t lg0[8], lg1[8];
        int32_t tmx0 = mx0, tmx1 = mx1;
        uint32_t tid0 = id0, tid1 = id1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int vl = vn_base + j * 8 + t4 * 2 + c;
                const int gv = v0 + vl;
                const int idx8 = j * 2 + c;
                if (gv < vocab_size) {
                    const int64_t sc_v = static_cast<int64_t>(s_vsc[vl]);
                    const int32_t b_v = static_cast<int32_t>(s_vbias[vl]);
                    const int32_t l0 = static_cast<int32_t>((static_cast<int64_t>(acc[j][c]) * sc_v) >> 8) + b_v;
                    const int32_t l1 = static_cast<int32_t>((static_cast<int64_t>(acc[j][c + 2]) * sc_v) >> 8) + b_v;
                    lg0[idx8] = l0;
                    lg1[idx8] = l1;
                    const float x0_raw = static_cast<float>(l0) * (1.0f / 32.0f);
                    const float x1_raw = static_cast<float>(l1) * (1.0f / 32.0f);
                    if (d_logits_out != nullptr) {
                        if (gn0 < N) d_logits_out[static_cast<size_t>(gn0) * vocab_size + gv] = x0_raw;
                        if (gn1 < N) d_logits_out[static_cast<size_t>(gn1) * vocab_size + gv] = x1_raw;
                    }
                    if (gv == tgt0) tgtx_0 = x0_raw;
                    if (gv == tgt1) tgtx_1 = x1_raw;
                    if (tid0 == 0xFFFFFFFFU || l0 > tmx0 || (l0 == tmx0 && static_cast<uint32_t>(gv) < tid0)) {
                        tmx0 = l0; tid0 = static_cast<uint32_t>(gv);
                    }
                    if (tid1 == 0xFFFFFFFFU || l1 > tmx1 || (l1 == tmx1 && static_cast<uint32_t>(gv) < tid1)) {
                        tmx1 = l1; tid1 = static_cast<uint32_t>(gv);
                    }
                } else {
                    lg0[idx8] = -2147483647 - 1;
                    lg1[idx8] = -2147483647 - 1;
                }
            }
        }
        if (act0 && tmx0 > mx0 && id0 != 0xFFFFFFFFU) {
            const float d_f = static_cast<float>(mx0 - tmx0) * (1.0f / 32.0f);
            z1_0 *= expf(d_f);
            if (use_distill) zt_0 *= expf(d_f * inv_temp);
        }
        if (act1 && tmx1 > mx1 && id1 != 0xFFFFFFFFU) {
            const float d_f = static_cast<float>(mx1 - tmx1) * (1.0f / 32.0f);
            z1_1 *= expf(d_f);
            if (use_distill) zt_1 *= expf(d_f * inv_temp);
        }
        mx0 = tmx0; id0 = tid0;
        mx1 = tmx1; id1 = tid1;
        if (act0 || act1) {
            const float m0_f = static_cast<float>(mx0) * (1.0f / 32.0f);
            const float m1_f = static_cast<float>(mx1) * (1.0f / 32.0f);
            const float mt0_f = m0_f * inv_temp;
            const float mt1_f = m1_f * inv_temp;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int vl = vn_base + j * 8 + t4 * 2 + c;
                    if (v0 + vl < vocab_size) {
                        const int idx8 = j * 2 + c;
                        if (act0) {
                            const float x0 = static_cast<float>(lg0[idx8]) * (1.0f / 32.0f);
                            z1_0 += expf(x0 - m0_f);
                            if (use_distill) zt_0 += expf(x0 * inv_temp - mt0_f);
                        }
                        if (act1) {
                            const float x1 = static_cast<float>(lg1[idx8]) * (1.0f / 32.0f);
                            z1_1 += expf(x1 - m1_f);
                            if (use_distill) zt_1 += expf(x1 * inv_temp - mt1_f);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mask_x = 1; mask_x <= 2; mask_x <<= 1) {
        const int32_t om0 = __shfl_xor_sync(0xFFFFFFFFU, mx0, mask_x);
        const uint32_t oi0 = __shfl_xor_sync(0xFFFFFFFFU, id0, mask_x);
        const float oz1_0 = __shfl_xor_sync(0xFFFFFFFFU, z1_0, mask_x);
        const float ozt_0 = __shfl_xor_sync(0xFFFFFFFFU, zt_0, mask_x);
        tgtx_0 += __shfl_xor_sync(0xFFFFFFFFU, tgtx_0, mask_x);
        const int32_t nm0 = (om0 > mx0) ? om0 : mx0;
        const uint32_t ni0 = (oi0 != 0xFFFFFFFFU && (id0 == 0xFFFFFFFFU || om0 > mx0 || (om0 == mx0 && oi0 < id0))) ? oi0 : id0;
        if (act0) {
            const float s_a = (mx0 < nm0 && id0 != 0xFFFFFFFFU) ? expf(static_cast<float>(mx0 - nm0) * (1.0f / 32.0f)) : 1.0f;
            const float s_b = (om0 < nm0 && oi0 != 0xFFFFFFFFU) ? expf(static_cast<float>(om0 - nm0) * (1.0f / 32.0f)) : 1.0f;
            const float st_a = (use_distill && mx0 < nm0 && id0 != 0xFFFFFFFFU) ? expf(static_cast<float>(mx0 - nm0) * (1.0f / 32.0f) * inv_temp) : 1.0f;
            const float st_b = (use_distill && om0 < nm0 && oi0 != 0xFFFFFFFFU) ? expf(static_cast<float>(om0 - nm0) * (1.0f / 32.0f) * inv_temp) : 1.0f;
            z1_0 = z1_0 * s_a + oz1_0 * s_b;
            if (use_distill) zt_0 = zt_0 * st_a + ozt_0 * st_b;
        }
        mx0 = nm0; id0 = ni0;

        const int32_t om1 = __shfl_xor_sync(0xFFFFFFFFU, mx1, mask_x);
        const uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFU, id1, mask_x);
        const float oz1_1 = __shfl_xor_sync(0xFFFFFFFFU, z1_1, mask_x);
        const float ozt_1 = __shfl_xor_sync(0xFFFFFFFFU, zt_1, mask_x);
        tgtx_1 += __shfl_xor_sync(0xFFFFFFFFU, tgtx_1, mask_x);
        const int32_t nm1 = (om1 > mx1) ? om1 : mx1;
        const uint32_t ni1 = (oi1 != 0xFFFFFFFFU && (id1 == 0xFFFFFFFFU || om1 > mx1 || (om1 == mx1 && oi1 < id1))) ? oi1 : id1;
        if (act1) {
            const float s_a = (mx1 < nm1 && id1 != 0xFFFFFFFFU) ? expf(static_cast<float>(mx1 - nm1) * (1.0f / 32.0f)) : 1.0f;
            const float s_b = (om1 < nm1 && oi1 != 0xFFFFFFFFU) ? expf(static_cast<float>(om1 - nm1) * (1.0f / 32.0f)) : 1.0f;
            const float st_a = (use_distill && mx1 < nm1 && id1 != 0xFFFFFFFFU) ? expf(static_cast<float>(mx1 - nm1) * (1.0f / 32.0f) * inv_temp) : 1.0f;
            const float st_b = (use_distill && om1 < nm1 && oi1 != 0xFFFFFFFFU) ? expf(static_cast<float>(om1 - nm1) * (1.0f / 32.0f) * inv_temp) : 1.0f;
            z1_1 = z1_1 * s_a + oz1_1 * s_b;
            if (use_distill) zt_1 = zt_1 * st_a + ozt_1 * st_b;
        }
        mx1 = nm1; id1 = ni1;
    }

    if (t4 == 0) {
        s_h_max[r0][w_half] = mx0; s_h_id[r0][w_half] = id0; s_h_z1[r0][w_half] = z1_0; s_h_zt[r0][w_half] = zt_0; s_h_tgt[r0][w_half] = tgtx_0;
        s_h_max[r1][w_half] = mx1; s_h_id[r1][w_half] = id1; s_h_z1[r1][w_half] = z1_1; s_h_zt[r1][w_half] = zt_1; s_h_tgt[r1][w_half] = tgtx_1;
    }
    __syncthreads();

    if (tid < 64) {
        const int gn = n0 + tid;
        if (gn < N) {
            const int32_t m_a = s_h_max[tid][0], m_b = s_h_max[tid][1];
            const uint32_t i_a = s_h_id[tid][0], i_b = s_h_id[tid][1];
            const int32_t mg = (m_b > m_a) ? m_b : m_a;
            const uint32_t ig = (i_b != 0xFFFFFFFFU && (i_a == 0xFFFFFFFFU || m_b > m_a || (m_b == m_a && i_b < i_a))) ? i_b : i_a;
            s_max_lg[tid] = mg;
            if (out_pred_tok != nullptr) out_pred_tok[gn] = ig;
            const float tx = s_h_tgt[tid][0] + s_h_tgt[tid][1];
            s_tgt_x[tid] = tx;
            if (s_act_msk[tid] != 0) {
                const float d_a = static_cast<float>(m_a - mg) * (1.0f / 32.0f);
                const float d_b = static_cast<float>(m_b - mg) * (1.0f / 32.0f);
                const float z1_g = fmaxf(s_h_z1[tid][0] * expf(d_a) + s_h_z1[tid][1] * expf(d_b), 1e-8f);
                const float zt_g = use_distill
                    ? fmaxf(s_h_zt[tid][0] * expf(d_a * inv_temp) + s_h_zt[tid][1] * expf(d_b * inv_temp), 1e-8f)
                    : 1.0f;
                s_z1[tid] = z1_g;
                s_zt[tid] = zt_g;
                const float max_f = static_cast<float>(mg) * (1.0f / 32.0f);
                const float ce_loss = -(tx - max_f - logf(z1_g));
                if (tok_loss_out != nullptr && !use_distill) {
                    tok_loss_out[gn] = (1.0f - alpha) * ce_loss;
                }
                if (accum_loss != nullptr) {
                    atomicAdd(&accum_loss[0], ce_loss);
                    atomicAdd(&accum_loss[1], 1.0f);
                    if (static_cast<int>(ig) == s_tgt[tid]) {
                        atomicAdd(&accum_loss[2], 1.0f);
                    }
                }
            } else {
                s_z1[tid] = 1.0f;
                s_zt[tid] = 1.0f;
                if (tok_loss_out != nullptr) tok_loss_out[gn] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Optional KL diagnostic reads full ro_act_i8 from global memory (NOT 256-wide s_act_i8!).
    if (use_distill && tok_loss_out != nullptr) {
        const int k_eff = (top_k_distill > 64) ? 64 : top_k_distill;
        for (int tl = warp_id; tl < 64; tl += 8) {
            const int gn = n0 + tl;
            if (gn >= N || s_act_msk[tl] == 0) continue;
            const float m_t = static_cast<float>(s_max_lg[tl]) * (1.0f / 32.0f) * inv_temp;
            const float log_zst = logf(s_zt[tl]);
            const float t_mt = teacher_mt[gn];
            const float t_lz = teacher_logz[gn];
            const int8_t* arow = ro_act_i8 + static_cast<size_t>(gn) * ro_dim;
            float kl_loc = 0.0f;
            for (int k = lane; k < k_eff; k += 32) {
                const size_t c_off = static_cast<size_t>(gn) * top_k_distill + k;
                const uint32_t cid = cand_ids[c_off];
                const float pt = teacher_pt[c_off];
                const float t_sc = static_cast<float>(cand_q88[c_off]) * (1.0f / 256.0f) * inv_temp;
                float x_cid;
                if (d_logits_out != nullptr) {
                    x_cid = d_logits_out[static_cast<size_t>(gn) * vocab_size + cid];
                } else {
                    int32_t raw_c = 0;
                    const int8_t* vrow = voc_i8 + static_cast<size_t>(cid) * ro_dim;
                    for (int j = 0; j < ro_dim; ++j) {
                        raw_c += static_cast<int32_t>(vrow[j]) * static_cast<int32_t>(arow[j]);
                    }
                    const int32_t lg_c = static_cast<int32_t>((static_cast<int64_t>(raw_c) * static_cast<int64_t>(voc_scale[cid])) >> 8)
                                       + static_cast<int32_t>(voc_bias_q8[cid]);
                    x_cid = static_cast<float>(lg_c) * (1.0f / 32.0f);
                }
                const float log_pt = t_sc - t_mt - t_lz;
                const float log_pst = x_cid * inv_temp - m_t - log_zst;
                kl_loc += pt * (log_pt - log_pst);
            }
            for (int off = 16; off > 0; off >>= 1) kl_loc += __shfl_down_sync(0xFFFFFFFFU, kl_loc, off);
            if (lane == 0) {
                const float max_f = static_cast<float>(s_max_lg[tl]) * (1.0f / 32.0f);
                const float ce_loss = -(s_tgt_x[tl] - max_f - logf(s_z1[tl]));
                tok_loss_out[gn] = (1.0f - alpha) * ce_loss + alpha * temp * temp * kl_loc;
            }
        }
    }

    if (d_logits_out == nullptr) return;

    // ===================== PASS 2 (SINGLE-GEMM): coalesced transform in-place =====================
    for (int tl = warp_id; tl < 64; tl += 8) {
        const int gn = n0 + tl;
        if (gn >= N) continue;
        float* grow = d_logits_out + static_cast<size_t>(gn) * vocab_size;
        if (s_act_msk[tl] == 0) {
            for (int gv = lane; gv < vocab_size; gv += 32) {
                grow[gv] = 0.0f;
            }
            continue;
        }
        const float max_f = static_cast<float>(s_max_lg[tl]) * (1.0f / 32.0f);
        const float mt_f = max_f * inv_temp;
        const float inv_z1 = 1.0f / s_z1[tl];
        const float inv_zt = 1.0f / s_zt[tl];
        const int tgt_tl = s_tgt[tl];
        for (int gv = lane; gv < vocab_size; gv += 32) {
            const float x = grow[gv];
            const float p = expf(x - max_f) * inv_z1;
            float g = (1.0f - alpha) * (p - ((gv == tgt_tl) ? 1.0f : 0.0f));
            if (use_distill) g += alpha * temp * expf(x * inv_temp - mt_f) * inv_zt;
            grow[gv] = g;
        }
    }
    __syncthreads();

    if (use_distill && lane == 0) {
        const int k_eff = (top_k_distill > 64) ? 64 : top_k_distill;
        for (int tl = warp_id; tl < 64; tl += 8) {
            const int gn = n0 + tl;
            if (gn >= N || s_act_msk[tl] == 0) continue;
            for (int k = 0; k < k_eff; ++k) {
                const size_t c_off = static_cast<size_t>(gn) * top_k_distill + k;
                const uint32_t cid = cand_ids[c_off];
                d_logits_out[static_cast<size_t>(gn) * vocab_size + cid] += -alpha * temp * teacher_pt[c_off];
            }
        }
    }
}

/// SM 8.9 Tensor-Core wide readout backward:
/// d_ro_act_out[n, j] = clamp(sum_v (d_logits[n, v] * voc_scale[v] * ro_scale_const) * voc_i8[v, j], -4, 4).
/// When `use_distill`, `d_logits` already contains sparse teacher subtraction from `tc_readout_fwd_distill_wide_kernel`.
/// Grid: (ceil(N / 64), ceil(ro_dim / 64), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void tc_readout_bwd_dro_kernel(
    const float* __restrict__ d_logits,    // [N, vocab_size]
    const int8_t* __restrict__ voc_i8,     // [vocab_size, ro_dim]
    const int16_t* __restrict__ voc_scale, // [vocab_size]
    const uint8_t* __restrict__ mask,      // [N]
    float* __restrict__ d_ro_act_out,      // [N, ro_dim]
    int32_t N,
    int32_t ro_dim,
    int32_t vocab_size
) {
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    if (n0 >= N || j0 >= ro_dim) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int w_m = warp_id >> 1; // 0..3 (16 tokens each)
    const int w_n = warp_id & 1;  // 0..1 (32 ro_dim cols each)
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int rm = w_m * 16 + grp;
    const int cn = w_n * 32;
    const float ro_scale_const = (1.0f / 256.0f) * (1.0f / 32.0f) * 3.0f;

    __shared__ __half s_gsc[64][68];
    __shared__ __half s_voc_t[64][68];
    __shared__ float s_vsc_f[64];
    __shared__ uint8_t s_msk[64];

    if (tid < 64) {
        const int gn = n0 + tid;
        s_msk[tid] = (gn < N) ? mask[gn] : 0;
    }

    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int v0 = 0; v0 < vocab_size; v0 += 64) {
        if (tid < 64) {
            const int gv = v0 + tid;
            s_vsc_f[tid] = (gv < vocab_size) ? (static_cast<float>(voc_scale[gv]) * ro_scale_const) : 0.0f;
        }
        __syncthreads();
        const int lim_v = min(64, vocab_size - v0);
        // Load d_logits[n0 + mr, v0 + kv] * vsc[kv] -> s_gsc[mr][kv]
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int idx = tid + s * 256;
            const int mr = idx >> 6;
            const int kv = idx & 63;
            const int gn = n0 + mr;
            float g = 0.0f;
            if (gn < N && kv < lim_v && s_msk[mr] != 0) {
                g = d_logits[static_cast<size_t>(gn) * vocab_size + (v0 + kv)] * s_vsc_f[kv];
            }
            s_gsc[mr][kv] = __float2half(g);
        }
        // Load voc_i8[v0 + kv, j0 + cj] -> s_voc_t[cj][kv]
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int idx = tid + s * 256;
            const int kv = idx >> 6;
            const int cj = idx & 63;
            int8_t w = 0;
            if (kv < lim_v && (j0 + cj) < ro_dim) {
                w = voc_i8[static_cast<size_t>(v0 + kv) * ro_dim + (j0 + cj)];
            }
            s_voc_t[cj][kv] = __int2half_rn(w);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int k0 = ks + t4 * 2;
            const int k1 = k0 + 8;
            const uint32_t a0 = p13_pack_h2(s_gsc[rm][k0], s_gsc[rm][k0 + 1]);
            const uint32_t a1 = p13_pack_h2(s_gsc[rm + 8][k0], s_gsc[rm + 8][k0 + 1]);
            const uint32_t a2 = p13_pack_h2(s_gsc[rm][k1], s_gsc[rm][k1 + 1]);
            const uint32_t a3 = p13_pack_h2(s_gsc[rm + 8][k1], s_gsc[rm + 8][k1 + 1]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = cn + j * 8 + grp;
                const uint32_t b0 = p13_pack_h2(s_voc_t[col][k0], s_voc_t[col][k0 + 1]);
                const uint32_t b1 = p13_pack_h2(s_voc_t[col][k1], s_voc_t[col][k1 + 1]);
                p13_mma_m16n8k16_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int gr0 = n0 + rm;
    const int gr1 = gr0 + 8;
    const bool m0 = (gr0 < N) && (s_msk[rm] != 0);
    const bool m1 = (gr1 < N) && (s_msk[rm + 8] != 0);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gc = j0 + cn + j * 8 + t4 * 2;
        if (gr0 < N) {
            if (gc < ro_dim) d_ro_act_out[static_cast<size_t>(gr0) * ro_dim + gc] = m0 ? fminf(fmaxf(acc[j][0], -4.0f), 4.0f) : 0.0f;
            if (gc + 1 < ro_dim) d_ro_act_out[static_cast<size_t>(gr0) * ro_dim + gc + 1] = m0 ? fminf(fmaxf(acc[j][1], -4.0f), 4.0f) : 0.0f;
        }
        if (gr1 < N) {
            if (gc < ro_dim) d_ro_act_out[static_cast<size_t>(gr1) * ro_dim + gc] = m1 ? fminf(fmaxf(acc[j][2], -4.0f), 4.0f) : 0.0f;
            if (gc + 1 < ro_dim) d_ro_act_out[static_cast<size_t>(gr1) * ro_dim + gc + 1] = m1 ? fminf(fmaxf(acc[j][3], -4.0f), 4.0f) : 0.0f;
        }
    }
}

// ============================================================================
// GROUP P6-B2e: PURE-INTEGER SM 8.9 BMMA FORWARD KERNELS (0 FP OPS, 0 SPILLS)
//             + VECTORIZED FLOAT4 FUSED GRAD_SUMSQ
// ============================================================================

__device__ __forceinline__ uint32_t p6b2e_load_act_u32(
    const uint64_t* __restrict__ ptr, // [N, 3, wpr]
    int32_t row,
    int32_t max_rows,
    int32_t plane,
    int32_t k_bit,
    int32_t K,
    int32_t wpr
) {
    if (row >= max_rows || k_bit >= K) return 0U;
    const uint64_t w64 = ptr[(static_cast<size_t>(row) * 3 + plane) * wpr + (k_bit >> 6)];
    uint32_t w32 = (k_bit & 32) ? static_cast<uint32_t>(w64 >> 32) : static_cast<uint32_t>(w64 & 0xFFFFFFFFULL);
    const int32_t rem = K - k_bit;
    if (rem < 32) {
        w32 &= (rem <= 0) ? 0U : ((1U << rem) - 1U);
    }
    return w32;
}

/// Pure-integer SM 8.9 BMMA projection forward (bit-exact match to `ro_proj_fwd_kernel` & `qk_proj_fwd_kernel`).
/// Mode 0: shift 8, clamp [-4096, 4096]. Mode 1 (`shared_up`): ReLU, shift 6, clamp [0, 4096].
template <int MODE>
__device__ __forceinline__ void bmma_int4_proj_fwd_body(
    const uint64_t* __restrict__ act_pos, // [N, 3, wpr_d]
    const uint64_t* __restrict__ act_neg, // [N, 3, wpr_d]
    const uint64_t* __restrict__ w_pos,   // [out_dim, wpr_d]
    const uint64_t* __restrict__ w_neg,   // [out_dim, wpr_d]
    const int16_t* __restrict__ w_scale,  // [out_dim]
    int32_t* __restrict__ out,            // [N, out_dim]
    int32_t N,
    int32_t d_model,
    int32_t out_dim
) {
    __shared__ uint32_t s_Wp[32][4];
    __shared__ uint32_t s_Wn[32][4];
    __shared__ uint32_t s_Ap[3][32][4];
    __shared__ uint32_t s_An[3][32][4];

    const int32_t n0 = static_cast<int32_t>(blockIdx.y) * 32;
    const int32_t o0 = static_cast<int32_t>(blockIdx.x) * 32;
    if (n0 >= N || o0 >= out_dim) return;

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 16;
    const int32_t wpr = (d_model + 63) >> 6;

    int32_t acc[2][2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int jn = 0; jn < 2; ++jn)
            #pragma unroll
            for (int cp = 0; cp < 2; ++cp)
                acc[im][jn][cp] = 0;

    const int load_row = static_cast<int>(threadIdx.x >> 2);
    const int load_k32 = static_cast<int>(threadIdx.x & 3);
    const int lane_grp = lane >> 2;
    const int lane_k32 = lane & 3;

    for (int32_t k0 = 0; k0 < d_model; k0 += 128) {
        const int32_t k_bit = k0 + load_k32 * 32;
        s_Wp[load_row][load_k32] = p13_load_u32_from_bitplane(w_pos, o0 + load_row, out_dim, k_bit, d_model, wpr);
        s_Wn[load_row][load_k32] = p13_load_u32_from_bitplane(w_neg, o0 + load_row, out_dim, k_bit, d_model, wpr);
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            s_Ap[p][load_row][load_k32] = p6b2e_load_act_u32(act_pos, n0 + load_row, N, p, k_bit, d_model, wpr);
            s_An[p][load_row][load_k32] = p6b2e_load_act_u32(act_neg, n0 + load_row, N, p, k_bit, d_model, wpr);
        }
        __syncthreads();

        const uint32_t bp0 = s_Wp[wn + lane_grp][lane_k32];
        const uint32_t bp1 = s_Wp[wn + 8 + lane_grp][lane_k32];
        const uint32_t bn0 = s_Wn[wn + lane_grp][lane_k32];
        const uint32_t bn1 = s_Wn[wn + 8 + lane_grp][lane_k32];
        const uint32_t bp_arr[2] = {bp0, bp1};
        const uint32_t bn_arr[2] = {bn0, bn1};

        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const uint32_t ap0 = s_Ap[p][wm + lane_grp][lane_k32];
            const uint32_t ap1 = s_Ap[p][wm + 8 + lane_grp][lane_k32];
            const uint32_t an0 = s_An[p][wm + lane_grp][lane_k32];
            const uint32_t an1 = s_An[p][wm + 8 + lane_grp][lane_k32];
            const uint32_t ap_arr[2] = {ap0, ap1};
            const uint32_t an_arr[2] = {an0, an1};

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int jn = 0; jn < 2; ++jn) {
                    int32_t pp0 = 0, pp1 = 0, nn0 = 0, nn1 = 0;
                    int32_t pn0 = 0, pn1 = 0, np0 = 0, np1 = 0;
                    p13_mma_m8n8k128_and(pp0, pp1, ap_arr[im], bp_arr[jn]);
                    p13_mma_m8n8k128_and(nn0, nn1, an_arr[im], bn_arr[jn]);
                    p13_mma_m8n8k128_and(pn0, pn1, ap_arr[im], bn_arr[jn]);
                    p13_mma_m8n8k128_and(np0, np1, an_arr[im], bp_arr[jn]);
                    acc[im][jn][0] += ((pp0 + nn0) - (pn0 + np0)) << p;
                    acc[im][jn][1] += ((pp1 + nn1) - (pn1 + np1)) << p;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int32_t r = n0 + wm + im * 8 + lane_grp;
        if (r >= N) continue;
        #pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int32_t c_base = o0 + wn + jn * 8 + lane_k32 * 2;
            #pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
                const int32_t c = c_base + cp;
                if (c < out_dim) {
                    const int32_t raw = acc[im][jn][cp];
                    if (MODE == 0) {
                        out[static_cast<size_t>(r) * out_dim + c] =
                            p13_clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(w_scale[c])) >> 8, -4096, 4096);
                    } else {
                        out[static_cast<size_t>(r) * out_dim + c] = (raw > 0)
                            ? p13_clamp_i32((static_cast<int64_t>(raw) * static_cast<int64_t>(w_scale[c])) >> 6, 0, 4096)
                            : 0;
                    }
                }
            }
        }
    }
}

/// Grid: (ceil(out_dim / 32), ceil(N / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void bmma_int4_proj_fwd_kernel(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const uint64_t* __restrict__ w_pos,
    const uint64_t* __restrict__ w_neg,
    const int16_t* __restrict__ w_scale,
    int32_t* __restrict__ out,
    int32_t N,
    int32_t d_model,
    int32_t out_dim
) {
    bmma_int4_proj_fwd_body<0>(act_pos, act_neg, w_pos, w_neg, w_scale, out, N, d_model, out_dim);
}

/// Grid: (ceil(s_inter / 32), ceil(N / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void bmma_shared_up_fwd_kernel(
    const uint64_t* __restrict__ act_pos,
    const uint64_t* __restrict__ act_neg,
    const uint64_t* __restrict__ shared_up_pos,
    const uint64_t* __restrict__ shared_up_neg,
    const int16_t* __restrict__ shared_up_scale,
    int32_t* __restrict__ saved_shared_hidden,
    int32_t N,
    int32_t d_model,
    int32_t s_inter
) {
    bmma_int4_proj_fwd_body<1>(act_pos, act_neg, shared_up_pos, shared_up_neg, shared_up_scale, saved_shared_hidden, N, d_model, s_inter);
}

/// Packs non-negative ReLU `saved_shared_hidden[N, s_inter]` into 3-plane uint4 `[N, 3, wpr_sh]` (`0` FP ops).
/// Exact match to `moe_2i2i_combine_fwd_kernel:6154-6166`.
/// Grid: (N, 1, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64, 4) void pack_uint4_hidden_kernel(
    const int32_t* __restrict__ saved_shared_hidden,
    uint64_t* __restrict__ sh_hp,
    int32_t N,
    int32_t s_inter
) {
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    const int32_t wpr_sh = s_inter >> 6;
    const int32_t w = static_cast<int32_t>(threadIdx.x);
    if (n >= N || w >= wpr_sh) return;
    const int32_t* src = saved_shared_hidden + static_cast<size_t>(n) * s_inter + (w << 6);
    uint64_t p0 = 0ULL, p1 = 0ULL, p2 = 0ULL;
    for (int bit = 0; bit < 64; ++bit) {
        const int32_t hv = src[bit];
        if (hv > 0) {
            int32_t mag = (hv * 3 + 128) >> 8;
            if (mag > 7) mag = 7;
            if (mag > 0) {
                const uint64_t mask = 1ULL << bit;
                if (mag & 1) p0 |= mask;
                if (mag & 2) p1 |= mask;
                if (mag & 4) p2 |= mask;
            }
        }
    }
    const size_t dst = static_cast<size_t>(n) * 3 * wpr_sh + w;
    sh_hp[dst] = p0;
    sh_hp[dst + wpr_sh] = p1;
    sh_hp[dst + 2 * wpr_sh] = p2;
}

/// Pure-integer SM 8.9 BMMA `shared_dn` + 2I x 2I expert combine forward (`0` FP ops, `0` spills).
/// Bit-exact match to `moe_2i2i_combine_fwd_kernel:6170-6200`.
/// Grid: (ceil(d_model / 32), ceil(N / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void bmma_shared_dn_combine_fwd_kernel(
    const uint64_t* __restrict__ sh_hp,           // [N, 3, wpr_sh]
    const uint64_t* __restrict__ shared_dn_pos,   // [d_model, wpr_sh]
    const uint64_t* __restrict__ shared_dn_neg,   // [d_model, wpr_sh]
    const int16_t* __restrict__ shared_dn_scale,  // [d_model]
    const int32_t* __restrict__ contrib,          // [N * 12, d_model]
    int32_t* __restrict__ carriers,               // [N, d_model]
    int32_t N,
    int32_t d_model,
    int32_t s_inter,
    int32_t c_base_q15,
    int32_t c_delta_q15
) {
    __shared__ uint32_t s_Wp[32][4];
    __shared__ uint32_t s_Wn[32][4];
    __shared__ uint32_t s_Hp[3][32][4];

    const int32_t n0 = static_cast<int32_t>(blockIdx.y) * 32;
    const int32_t d0 = static_cast<int32_t>(blockIdx.x) * 32;
    if (n0 >= N || d0 >= d_model) return;

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 16;
    const int32_t wpr_sh = (s_inter + 63) >> 6;

    int32_t acc[2][2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int jn = 0; jn < 2; ++jn)
            #pragma unroll
            for (int cp = 0; cp < 2; ++cp)
                acc[im][jn][cp] = 0;

    const int load_row = static_cast<int>(threadIdx.x >> 2);
    const int load_k32 = static_cast<int>(threadIdx.x & 3);
    const int lane_grp = lane >> 2;
    const int lane_k32 = lane & 3;

    if (s_inter > 0) {
        for (int32_t k0 = 0; k0 < s_inter; k0 += 128) {
            const int32_t k_bit = k0 + load_k32 * 32;
            s_Wp[load_row][load_k32] = p13_load_u32_from_bitplane(shared_dn_pos, d0 + load_row, d_model, k_bit, s_inter, wpr_sh);
            s_Wn[load_row][load_k32] = p13_load_u32_from_bitplane(shared_dn_neg, d0 + load_row, d_model, k_bit, s_inter, wpr_sh);
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                s_Hp[p][load_row][load_k32] = p6b2e_load_act_u32(sh_hp, n0 + load_row, N, p, k_bit, s_inter, wpr_sh);
            }
            __syncthreads();

            const uint32_t bp0 = s_Wp[wn + lane_grp][lane_k32];
            const uint32_t bp1 = s_Wp[wn + 8 + lane_grp][lane_k32];
            const uint32_t bn0 = s_Wn[wn + lane_grp][lane_k32];
            const uint32_t bn1 = s_Wn[wn + 8 + lane_grp][lane_k32];
            const uint32_t bp_arr[2] = {bp0, bp1};
            const uint32_t bn_arr[2] = {bn0, bn1};

            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                const uint32_t h0 = s_Hp[p][wm + lane_grp][lane_k32];
                const uint32_t h1 = s_Hp[p][wm + 8 + lane_grp][lane_k32];
                const uint32_t h_arr[2] = {h0, h1};
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    #pragma unroll
                    for (int jn = 0; jn < 2; ++jn) {
                        int32_t pp0 = 0, pp1 = 0, pn0 = 0, pn1 = 0;
                        p13_mma_m8n8k128_and(pp0, pp1, h_arr[im], bp_arr[jn]);
                        p13_mma_m8n8k128_and(pn0, pn1, h_arr[im], bn_arr[jn]);
                        acc[im][jn][0] += (pp0 - pn0) << p;
                        acc[im][jn][1] += (pp1 - pn1) << p;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int64_t cb = static_cast<int64_t>(c_base_q15);
    const int64_t cd = static_cast<int64_t>(c_delta_q15);
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int32_t r = n0 + wm + im * 8 + lane_grp;
        if (r >= N) continue;
        int32_t* c_ptr = carriers + static_cast<size_t>(r) * d_model;
        #pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int32_t c_base = d0 + wn + jn * 8 + lane_k32 * 2;
            #pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
                const int32_t c = c_base + cp;
                if (c < d_model) {
                    const int32_t s_exp = (s_inter > 0)
                        ? static_cast<int32_t>((static_cast<int64_t>(acc[im][jn][cp]) * static_cast<int64_t>(shared_dn_scale[c])) >> 8)
                        : 0;
                    int64_t r_base = 0;
                    int64_t r_delta = 0;
                    #pragma unroll
                    for (int k = 0; k < 6; ++k) {
                        r_base += static_cast<int64_t>(contrib[(static_cast<size_t>(r) * 12 + k * 2) * d_model + c]);
                        if (cd != 0) {
                            r_delta += static_cast<int64_t>(contrib[(static_cast<size_t>(r) * 12 + k * 2 + 1) * d_model + c]);
                        }
                    }
                    const int32_t total_exp = s_exp + static_cast<int32_t>((r_base * cb + r_delta * cd) >> 15);
                    const int32_t exp_clamped = p13_clamp_i32(static_cast<int64_t>(total_exp), -512, 512);
                    c_ptr[c] = p13_clamp_i32(static_cast<int64_t>(c_ptr[c]) + static_cast<int64_t>(exp_clamped), -32767, 32767);
                }
            }
        }
    }
}

/// Vectorized float4 multi-tensor fused grad sum-of-squares (`double` deterministic per-CTA partials).
/// Grid: (512, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void grad_sumsq_fused_kernel(
    const uint64_t* __restrict__ ptrs,
    const int32_t* __restrict__ lens,
    const float* __restrict__ scales,
    int32_t num_bufs,
    double* __restrict__ partial_out
) {
    __shared__ double s_red[256];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 256 + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;
    double acc = 0.0;
    for (int b = 0; b < num_bufs; ++b) {
        const int32_t n = lens[b];
        if (n <= 0) continue;
        const float* g = reinterpret_cast<const float*>(ptrs[b]);
        const float sc = scales[b];
        const size_t n4 = static_cast<size_t>(n) >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(g);
        if ((reinterpret_cast<uintptr_t>(g) & 15ULL) == 0ULL) {
            for (size_t i = gid; i < n4; i += stride) {
                const float4 v = g4[i];
                const double x = static_cast<double>(v.x * sc);
                const double y = static_cast<double>(v.y * sc);
                const double z = static_cast<double>(v.z * sc);
                const double w = static_cast<double>(v.w * sc);
                acc += x * x + y * y + z * z + w * w;
            }
            const size_t tail_start = n4 << 2;
            for (size_t i = tail_start + gid; i < static_cast<size_t>(n); i += stride) {
                const double x = static_cast<double>(g[i] * sc);
                acc += x * x;
            }
        } else {
            for (size_t i = gid; i < static_cast<size_t>(n); i += stride) {
                const double x = static_cast<double>(g[i] * sc);
                acc += x * x;
            }
        }
    }
    s_red[tid] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    if (tid == 0) partial_out[blockIdx.x] = s_red[0];
}

// ============================================================================
// MECHANISM 11 / TIER-A ENGRAM (V10_FLAG_ENGRAM = 1 << 17)
// - Pure-integer, zero-FP serving kernels:
//     * engram_gather_gate_fwd_kernel
//     * engram_val_inject_fwd_kernel
// - Training backward & sparse AdamW table commit kernels (zero-atomic except sparse d_table/bias):
//     * engram_bwd_val_tok_kernel
//     * engram_bwd_dwv_kernel
//     * engram_bwd_gate_table_kernel
//     * engram_bwd_dwk_kernel
//     * engram_bwd_dcarrier_kernel
//     * engram_table_adamw_commit_kernel
// ============================================================================

__device__ __constant__ uint64_t ENGRAM_PRIMES_MUL_DEV[4][3] = {
    {1000000007ULL, 1000000009ULL, 0ULL},
    {1000000021ULL, 1000000033ULL, 0ULL},
    {1000000087ULL, 1000000093ULL, 1000000097ULL},
    {1000000103ULL, 1000000123ULL, 1000000181ULL},
};

__device__ __constant__ uint64_t ENGRAM_SALTS_DEV[4] = {
    0x517CC1B727220A95ULL,
    0x9E3779B97F4A7C15ULL,
    0xBF58476D1CE4E5B9ULL,
    0x94D049BB133111EBULL,
};

/// Pure-integer, zero-FP Tier-A Engram gather + rational gate forward kernel.
/// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void engram_gather_gate_fwd_kernel(
    const uint16_t* __restrict__ tokens,      // [N]
    const int8_t* __restrict__ tables_i8,     // [total_rows * 64]
    const int32_t* __restrict__ q_eng,        // [N * 256] (from w_k INT4 projection)
    const uint32_t* __restrict__ primes,      // [4]
    int32_t seq_len,
    int32_t N,
    int32_t vocab_size,
    int32_t gate_bias_q8,
    uint64_t null_salt,
    int8_t* __restrict__ e_out,               // [N * 256]
    int32_t* __restrict__ rows_out,           // [N * 4] (global row idx, or -1 if unavailable)
    int32_t* __restrict__ gate_q10_out,       // [N]
    int32_t* __restrict__ z_unclamped_out     // [N] (optional nullable, training backward)
) {
    __shared__ int64_t s_dot[256];
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= N) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t h = tid >> 6;
    const int32_t d64 = tid & 63;

    const int32_t pos = (seq_len > 0) ? (n % seq_len) : n;
    const uint32_t raw_t0 = static_cast<uint32_t>(tokens[n]);
    const uint32_t t0 = (vocab_size > 0) ? (raw_t0 % static_cast<uint32_t>(vocab_size)) : raw_t0;
    const uint32_t raw_t1 = (pos >= 1) ? static_cast<uint32_t>(tokens[n - 1]) : 0xFFFFFFFFU;
    const uint32_t t1 = (pos >= 1 && vocab_size > 0) ? (raw_t1 % static_cast<uint32_t>(vocab_size)) : raw_t1;
    const uint32_t raw_t2 = (pos >= 2) ? static_cast<uint32_t>(tokens[n - 2]) : 0xFFFFFFFFU;
    const uint32_t t2 = (pos >= 2 && vocab_size > 0) ? (raw_t2 % static_cast<uint32_t>(vocab_size)) : raw_t2;

    uint32_t row_base = 0U;
    for (int i = 0; i < h; ++i) row_base += primes[i];
    const uint32_t pm = primes[h];

    int32_t global_row = -1;
    int8_t ev = 0;
    if (pm > 0U) {
        bool valid = (h < 2) ? (t1 != 0xFFFFFFFFU) : (t2 != 0xFFFFFFFFU && t1 != 0xFFFFFFFFU);
        if (valid) {
            uint64_t x;
            if (h < 2) {
                x = (static_cast<uint64_t>(t1) + 1ULL) * ENGRAM_PRIMES_MUL_DEV[h][0]
                  ^ (static_cast<uint64_t>(t0) + 1ULL) * ENGRAM_PRIMES_MUL_DEV[h][1]
                  ^ ENGRAM_SALTS_DEV[h]
                  ^ null_salt;
            } else {
                x = (static_cast<uint64_t>(t2) + 1ULL) * ENGRAM_PRIMES_MUL_DEV[h][0]
                  ^ (static_cast<uint64_t>(t1) + 1ULL) * ENGRAM_PRIMES_MUL_DEV[h][1]
                  ^ (static_cast<uint64_t>(t0) + 1ULL) * ENGRAM_PRIMES_MUL_DEV[h][2]
                  ^ ENGRAM_SALTS_DEV[h]
                  ^ null_salt;
            }
            x ^= x >> 33;
            x *= 0xFF51AFD7ED558CCDULL;
            x ^= x >> 33;
            const uint32_t r = static_cast<uint32_t>(x % static_cast<uint64_t>(pm));
            global_row = static_cast<int32_t>(row_base + r);
            ev = tables_i8[static_cast<size_t>(global_row) * 64ULL + static_cast<size_t>(d64)];
        }
    }
    e_out[static_cast<size_t>(n) * 256ULL + static_cast<size_t>(tid)] = ev;
    if (d64 == 0) {
        rows_out[static_cast<size_t>(n) * 4ULL + static_cast<size_t>(h)] = global_row;
    }

    const int64_t qv = static_cast<int64_t>(q_eng[static_cast<size_t>(n) * 256ULL + static_cast<size_t>(tid)]);
    s_dot[tid] = qv * static_cast<int64_t>(ev);
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_dot[tid] += s_dot[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        const int64_t z_raw = (s_dot[0] >> 13) + static_cast<int64_t>(gate_bias_q8);
        int64_t z_q8 = z_raw;
        if (z_q8 < -2048LL) z_q8 = -2048LL;
        if (z_q8 > 2048LL) z_q8 = 2048LL;
        const int64_t abs_z = (z_q8 < 0LL) ? -z_q8 : z_q8;
        int64_t gate_q10 = 512LL + (512LL * z_q8) / (256LL + abs_z);
        if (gate_q10 < 0LL) gate_q10 = 0LL;
        if (gate_q10 > 1024LL) gate_q10 = 1024LL;
        gate_q10_out[n] = static_cast<int32_t>(gate_q10);
        if (z_unclamped_out != nullptr) {
            int64_t zr_cl = z_raw;
            if (zr_cl < -1000000000LL) zr_cl = -1000000000LL;
            if (zr_cl > 1000000000LL) zr_cl = 1000000000LL;
            z_unclamped_out[n] = static_cast<int32_t>(zr_cl);
        }
    }
}

/// Pure-integer, zero-FP Tier-A Engram value projection via exact Z/256Z 8-plane AND+POPCNT+shift
/// & gated residual carrier injection.
/// Grid: (N, ceil(d_model / 256), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void engram_val_inject_fwd_kernel(
    const int8_t* __restrict__ e_in,          // [N * 256]
    const uint64_t* __restrict__ wv_pos,      // [d_model * 4]
    const uint64_t* __restrict__ wv_neg,      // [d_model * 4]
    const int16_t* __restrict__ wv_scale_q15, // [d_model]
    const int32_t* __restrict__ gate_q10,     // [N]
    int32_t* __restrict__ carrier,            // [N * d_model]
    int32_t* __restrict__ v_raw_saved,        // [N * d_model] (nullable)
    int32_t N,
    int32_t d_model
) {
    __shared__ uint64_t s_ep[8][4];
    __shared__ uint64_t s_en[8][4];
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= N) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    // Encode e_in[n, 0..256] into 8 sign-magnitude bit-planes using warp ballots (zero FP, exact for -128).
    const int32_t ev = static_cast<int32_t>(e_in[static_cast<size_t>(n) * 256ULL + static_cast<size_t>(tid)]);
    const uint32_t mag = static_cast<uint32_t>((ev < 0) ? -ev : ev);
    const bool is_pos = (ev > 0);
    const bool is_neg = (ev < 0);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t word_idx = warp_id >> 1;
    const bool hi_half = (warp_id & 1) != 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const bool bit = ((mag >> p) & 1U) != 0U;
        const uint32_t bp = __ballot_sync(0xFFFFFFFFU, is_pos && bit);
        const uint32_t bn = __ballot_sync(0xFFFFFFFFU, is_neg && bit);
        if (lane == 0) {
            if (!hi_half) {
                reinterpret_cast<uint32_t*>(s_ep[p])[word_idx * 2] = bp;
                reinterpret_cast<uint32_t*>(s_en[p])[word_idx * 2] = bn;
            } else {
                reinterpret_cast<uint32_t*>(s_ep[p])[word_idx * 2 + 1] = bp;
                reinterpret_cast<uint32_t*>(s_en[p])[word_idx * 2 + 1] = bn;
            }
        }
    }
    __syncthreads();

    const int32_t c = static_cast<int32_t>(blockIdx.y) * 256 + tid;
    if (c >= d_model) return;
    const size_t woff = static_cast<size_t>(c) * 4ULL;
    const uint64_t wp0 = wv_pos[woff], wp1 = wv_pos[woff + 1], wp2 = wv_pos[woff + 2], wp3 = wv_pos[woff + 3];
    const uint64_t wn0 = wv_neg[woff], wn1 = wv_neg[woff + 1], wn2 = wv_neg[woff + 2], wn3 = wv_neg[woff + 3];
    int32_t raw_v = 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int32_t rp = (__popcll(wp0 & s_ep[p][0]) + __popcll(wn0 & s_en[p][0])
                    + __popcll(wp1 & s_ep[p][1]) + __popcll(wn1 & s_en[p][1])
                    + __popcll(wp2 & s_ep[p][2]) + __popcll(wn2 & s_en[p][2])
                    + __popcll(wp3 & s_ep[p][3]) + __popcll(wn3 & s_en[p][3]))
                   - (__popcll(wp0 & s_en[p][0]) + __popcll(wn0 & s_ep[p][0])
                    + __popcll(wp1 & s_en[p][1]) + __popcll(wn1 & s_ep[p][1])
                    + __popcll(wp2 & s_en[p][2]) + __popcll(wn2 & s_ep[p][2])
                    + __popcll(wp3 & s_en[p][3]) + __popcll(wn3 & s_ep[p][3]));
        raw_v += (rp << p);
    }
    const size_t ci = static_cast<size_t>(n) * static_cast<size_t>(d_model) + static_cast<size_t>(c);
    if (v_raw_saved != nullptr) {
        v_raw_saved[ci] = raw_v;
    }
    const int64_t v_q8 = (static_cast<int64_t>(raw_v) * static_cast<int64_t>(wv_scale_q15[c])) >> 13;
    const int64_t inj = (v_q8 * static_cast<int64_t>(gate_q10[n])) >> 10;
    carrier[ci] = p13_clamp_i32(static_cast<int64_t>(carrier[ci]) + inj, -32767, 32767);
}

/// Engram backward (1/5): d_carrier -> d_gate_q10[N] and d_e_val[N, 256] (ZERO atomicAdd).
/// Matches adamw_ste_commit_2bit_kernel (`row_scale = gamma * 512`):
///   v_q8 = (raw_v * row_scale) >> 13  =>  wv_shadow surrogate scale = 512 / 8192 = 1/16.
/// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void engram_bwd_val_tok_kernel(
    const float* __restrict__ d_carrier,      // [N * d_model]
    const int32_t* __restrict__ v_raw_saved,  // [N * d_model]
    const int32_t* __restrict__ gate_q10,     // [N]
    const float* __restrict__ wv_shadow,      // [d_model * 256]
    const int16_t* __restrict__ wv_scale_q15, // [d_model]
    float* __restrict__ d_gate_q10,           // [N]
    float* __restrict__ d_e_out,              // [N * 256]
    int32_t N,
    int32_t d_model
) {
    __shared__ float s_red[256];
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= N) return;
    const int32_t j = static_cast<int32_t>(threadIdx.x);
    const float gate_f = static_cast<float>(gate_q10[n]) * (1.0f / 1024.0f);
    const float* dc_row = d_carrier + static_cast<size_t>(n) * static_cast<size_t>(d_model);
    const int32_t* vr_row = v_raw_saved + static_cast<size_t>(n) * static_cast<size_t>(d_model);

    float dg_local = 0.0f;
    for (int32_t c = j; c < d_model; c += 256) {
        const float v_q8 = static_cast<float>(vr_row[c]) * static_cast<float>(wv_scale_q15[c]) * (1.0f / 8192.0f);
        dg_local += dc_row[c] * (v_q8 * (1.0f / 1024.0f));
    }
    s_red[j] = dg_local;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (j < st) s_red[j] += s_red[j + st];
        __syncthreads();
    }
    if (j == 0) {
        d_gate_q10[n] = s_red[0];
    }

    const float g_sc = gate_f * (1.0f / 16.0f);
    float de_acc = 0.0f;
    for (int32_t c = 0; c < d_model; ++c) {
        const float dy = dc_row[c] * g_sc;
        de_acc += dy * wv_shadow[static_cast<size_t>(c) * 256ULL + static_cast<size_t>(j)];
    }
    d_e_out[static_cast<size_t>(n) * 256ULL + static_cast<size_t>(j)] = de_acc;
}

/// Engram backward (2/5): d_wv[d_model, 256] (ZERO atomicAdd, registers across N).
/// Grid: (d_model, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void engram_bwd_dwv_kernel(
    const float* __restrict__ d_carrier,      // [N * d_model]
    const int32_t* __restrict__ gate_q10,     // [N]
    const int8_t* __restrict__ e_in,          // [N * 256]
    float* __restrict__ d_wv,                 // [d_model * 256]
    int32_t N,
    int32_t d_model
) {
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    if (c >= d_model) return;
    const int32_t j = static_cast<int32_t>(threadIdx.x);
    float acc = 0.0f;
    for (int32_t n = 0; n < N; ++n) {
        const float dy = d_carrier[static_cast<size_t>(n) * static_cast<size_t>(d_model) + static_cast<size_t>(c)]
            * (static_cast<float>(gate_q10[n]) * (1.0f / 1024.0f) * (1.0f / 16.0f));
        const float ev = static_cast<float>(e_in[static_cast<size_t>(n) * 256ULL + static_cast<size_t>(j)]);
        acc += dy * ev;
    }
    d_wv[static_cast<size_t>(c) * 256ULL + static_cast<size_t>(j)] += acc;
}

/// Engram backward (3/5): gate_q10 -> d_gate_bias_q8, d_q_eng[N, 256], and sparse d_table scatter.
/// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void engram_bwd_gate_table_kernel(
    const float* __restrict__ d_gate_q10,       // [N]
    const int32_t* __restrict__ z_unclamped,    // [N]
    const int32_t* __restrict__ q_eng,          // [N * 256]
    const int8_t* __restrict__ e_in,            // [N * 256]
    const int32_t* __restrict__ rows_in,        // [N * 4]
    float* __restrict__ d_e_inout,              // [N * 256] (in: d_e_val; out: total d_e)
    float* __restrict__ d_q_eng_out,            // [N * 256]
    float* __restrict__ d_gate_bias_q8,         // [1] (atomicAdd)
    float* __restrict__ d_table,                // [total_rows * 64] (sparse atomicAdd)
    int32_t N
) {
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= N) return;
    const int32_t j = static_cast<int32_t>(threadIdx.x);
    const int32_t h = j >> 6;
    const int32_t d64 = j & 63;

    const int32_t z_raw = z_unclamped[n];
    float dz = 0.0f;
    if (z_raw > -2048 && z_raw < 2048) {
        const float denom = 256.0f + fabsf(static_cast<float>(z_raw));
        const float dg_dz = (512.0f * 256.0f) / (denom * denom);
        dz = d_gate_q10[n] * dg_dz;
    }
    if (j == 0 && dz != 0.0f) {
        atomicAdd(d_gate_bias_q8, dz);
    }

    const float ddot = dz * (1.0f / 8192.0f);
    const size_t idx = static_cast<size_t>(n) * 256ULL + static_cast<size_t>(j);
    const int32_t qi = q_eng[idx];
    const float ev = static_cast<float>(e_in[idx]);
    const float de_total = d_e_inout[idx] + ddot * static_cast<float>(qi);
    d_e_inout[idx] = de_total;

    const int32_t g_row = rows_in[static_cast<size_t>(n) * 4ULL + static_cast<size_t>(h)];
    if (g_row >= 0 && de_total != 0.0f) {
        atomicAdd(&d_table[static_cast<size_t>(g_row) * 64ULL + static_cast<size_t>(d64)], de_total);
    }

    const float dq = (qi > -4096 && qi < 4096) ? (ddot * ev) : 0.0f;
    d_q_eng_out[idx] = dq;
}

/// Engram backward (4/5): d_wk[256, d_model] (ZERO atomicAdd, registers across N).
/// Forward q_eng = (dot_int4 * row_scale) >> 8 with row_scale = gamma * 512, act_q4 = normed / 32
/// => surrogate scale = (512 / 256) / 32 = 1/16.
/// Grid: (d_model, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void engram_bwd_dwk_kernel(
    const float* __restrict__ d_q_eng,          // [N * 256]
    const int32_t* __restrict__ normed_in,      // [N * d_model]
    float* __restrict__ d_wk,                   // [256 * d_model]
    int32_t N,
    int32_t d_model
) {
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    if (c >= d_model) return;
    const int32_t j = static_cast<int32_t>(threadIdx.x);
    float acc = 0.0f;
    for (int32_t n = 0; n < N; ++n) {
        const float dq = d_q_eng[static_cast<size_t>(n) * 256ULL + static_cast<size_t>(j)];
        const float x_q = static_cast<float>(normed_in[static_cast<size_t>(n) * static_cast<size_t>(d_model) + static_cast<size_t>(c)]) * (1.0f / 16.0f);
        acc += dq * x_q;
    }
    d_wk[static_cast<size_t>(j) * static_cast<size_t>(d_model) + static_cast<size_t>(c)] += acc;
}

/// Engram backward (5/5): d_carrier_norm[N, d_model] += (d_q_eng @ wk_shadow) * (1/16) (ZERO atomicAdd).
/// Grid: (N, ceil(d_model / 256), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void engram_bwd_dcarrier_kernel(
    const float* __restrict__ d_q_eng,          // [N * 256]
    const float* __restrict__ wk_shadow,        // [256 * d_model]
    float* __restrict__ d_carrier_norm,         // [N * d_model]
    int32_t N,
    int32_t d_model
) {
    __shared__ float s_dq[256];
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= N) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    s_dq[tid] = d_q_eng[static_cast<size_t>(n) * 256ULL + static_cast<size_t>(tid)];
    __syncthreads();

    const int32_t c = static_cast<int32_t>(blockIdx.y) * 256 + tid;
    if (c >= d_model) return;
    float acc = 0.0f;
    for (int32_t j = 0; j < 256; ++j) {
        acc += s_dq[j] * wk_shadow[static_cast<size_t>(j) * static_cast<size_t>(d_model) + static_cast<size_t>(c)];
    }
    d_carrier_norm[static_cast<size_t>(n) * static_cast<size_t>(d_model) + static_cast<size_t>(c)] += acc * (1.0f / 16.0f);
}

/// Sparse AdamW commit over Tier-A Engram tables (`total_rows x 64`). Skips untouched rows.
/// Grid: (total_rows, 1, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void engram_table_adamw_commit_kernel(
    float* __restrict__ table_f32,
    float* __restrict__ table_m,
    float* __restrict__ table_v,
    float* __restrict__ d_table,
    int8_t* __restrict__ table_i8,
    int32_t total_rows,
    float lr,
    float inv_tokens,
    float bc1_inv,
    float bc2_inv,
    float weight_decay,
    float lr_mult
) {
    __shared__ float s_abs[64];
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= total_rows) return;
    const int32_t k = static_cast<int32_t>(threadIdx.x);
    const size_t idx = static_cast<size_t>(r) * 64ULL + static_cast<size_t>(k);
    const float g_raw = d_table[idx];
    s_abs[k] = fabsf(g_raw);
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (k < st) s_abs[k] += s_abs[k + st];
        __syncthreads();
    }
    if (s_abs[0] == 0.0f) return;

    float g = fminf(fmaxf(g_raw * inv_tokens, -2.0f), 2.0f);
    float m = 0.9f * table_m[idx] + 0.1f * g;
    float v = 0.999f * table_v[idx] + 0.001f * g * g;
    table_m[idx] = m;
    table_v[idx] = v;
    const float mh = m * bc1_inv;
    const float vh = v * bc2_inv;
    float w = table_f32[idx] * (1.0f - lr * weight_decay) - (lr * lr_mult * 128.0f) * mh / (sqrtf(vh) + 1e-10f);
    w = fminf(fmaxf(w, -127.0f), 127.0f);
    table_f32[idx] = w;
    table_i8[idx] = static_cast<int8_t>(p13_clamp_i32(static_cast<int64_t>(rintf(w)), -127, 127));
    d_table[idx] = 0.0f;
}



