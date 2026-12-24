// T5: Native .uorlh2 v2 — Pure Multi-Tiered S^3 Spherical Harmonics + Folded Verbatim
// TG0-B2 v2 (6.44B) Qwen4 Experts + Compact Lower 2I x 2I (r_e=4, k=1) + MTP-4 + INT4 STE QAT
//
// Law 0 (docs/ARCHITECTURE_LOCK.md, Engram OFF):
//   - Frozen TG0-B2 v2 bank (672.00 MiB, 8 full-rank r=512 BW16/E8 layers = 2,048 exp, 6.44B params)
//     0 AdamW states, 0 dW on the bank!
//   - Frozen TG0-A3 PQ B=128 K=16 M=128 + 2P readout (33,024 B/tok = 32.25 KiB/tok)
//   - Frozen V32 2P embeddings (1,026 B/tok = 1.00 KiB/tok)
//   - Compact trainable core:
//       * 5 physical 1P d=2048 --uorlh-canonical S^3 blocks (bot, up0, up1, top0, top1)
//       * 4 dynamic Cl+(0,6) 64-frame routers
//       * 4 Upper-R4 (Stage 3B, S=16, causal c-1 shift) bank routers (Pr 128x2048, Wr 512x128, 1P)
//         + ln_moe (D) + alpha_up (D, init 0.5 in v2 RMS-matched residual; 0.25 in v1) + b_rtr (512)
//       * 1 compact Lower-R4 token-rate 2I x 2I (14,400 experts, r_e=4, k=1, 1P)
//       * MTP-4 (3 lookahead heads t+2, t+3, t+4, rank 64, 1P)
//   - Exact worst-case DRAM/tok:
//       UpperR4_Bank_S16 (405504+307200+307200+405504)/16 = 89,088 B (87.00 KiB)
//       + Lower_2I2I(r_e=4, k=1) (2*4*514 + 4 + 2)       =  4,118 B ( 4.02 KiB)
//       + PQ_M128                                        = 33,024 B (32.25 KiB)
//       + Emb_2P                                         =  1,026 B ( 1.00 KiB)
//       = 127,256 B/tok (124.27 KiB/tok <= 128.00 KiB/tok!)
//
// Zero Python (Law 8). Does NOT modify frozen UORQ40, TG0-A3, TG0-B2, or TG1-A/B files.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_t5_uorlh_v2_bank.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/t5-uorlh-v2-bank/uor_t5_uorlh_v2_bank

#define TG1_AS_LIB
#include "uor_tg1_uorlh_v2.cu"
#undef TG1_AS_LIB

#include <cusolverDn.h>

namespace t5 {

using namespace tg1;

static constexpr uint32_t MAGIC_T5 = 0x54355632u; // "T5V2"
static constexpr uint32_t VER_T5   = 2u;

static constexpr int N_BANK_L = 8;
static constexpr int BANK_LAYERS[N_BANK_L] = {3, 8, 13, 18, 23, 28, 33, 38};
static constexpr int NE_L = 256;          // per Qwen4 layer
static constexpr int NE_M = 512;          // per Upper-R4 macro-block (2 layers)
static constexpr int R_RT = 128;          // low-rank bank router dim
static constexpr int FF_Q = 512;          // Qwen4 expert intermediate dim
static constexpr int LO_RE = 4;           // Lower-R4 2I x 2I expert rank (top_k=1)

// Fixed-point constants matching TG1-B pure-integer serving
static constexpr int64_t Q12_MAX_SP = 524288LL;     // +/-128.0 in Q12
static constexpr int64_t INV_SQRT512_Q15 = 1448LL;  // round(32768 / sqrt(512))
static constexpr int64_t INV_SQRT2048_Q15 = 724LL;  // round(32768 / sqrt(2048))

// -----------------------------------------------------------------------------
// Exact Pure-Integer Helpers (Zero FP Opcodes!)
// -----------------------------------------------------------------------------
__host__ __device__ static inline int64_t i64_clamp(int64_t v, int64_t lo, int64_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
__host__ __device__ static inline int64_t f16_scale_apply_i64(int64_t acc, uint16_t bits) {
    int exp = (bits >> 10) & 0x1F;
    int64_t mant = int64_t(bits & 0x03FF);
    if (exp == 0 && mant == 0) return 0LL;
    int64_t m;
    int rsh;
    if (exp == 0) {
        m = mant;
        rsh = 24;
    } else if (exp == 31) {
        return acc * 65504LL;
    } else {
        m = 1024LL + mant;
        rsh = 25 - exp; // in [-5, 24]
    }
    int64_t prod = acc * m;
    if (rsh > 0) return prod >> rsh;
    int lsh = -rsh;
    if (lsh > 15) lsh = 15;
    return prod << lsh;
}
__host__ __device__ static inline int16_t sig_lut_q12_hd(const int16_t* lut, int32_t x_q12) {
    int32_t idx = (x_q12 + 32768) >> 8;
    if (idx < 0) idx = 0;
    if (idx > 255) idx = 255;
    return lut[idx];
}
static std::vector<int16_t> build_sig_lut_q12() {
    std::vector<int16_t> lut(256);
    for (int i = 0; i < 256; ++i) {
        double x = (double(i * 256 + 128) - 32768.0) / 4096.0;
        double s = 1.0 / (1.0 + std::exp(-x));
        lut[i] = int16_t(std::llround(s * 4096.0));
    }
    return lut;
}
static std::vector<int8_t> build_rad_i8(int n, uint64_t seed) {
    std::vector<int8_t> s(n);
    uint64_t st = seed;
    for (int i = 0; i < n; ++i) s[i] = (splitmix64(st) & 1ULL) ? int8_t(1) : int8_t(-1);
    return s;
}

// Host exact pure-integer E8/BW16 row dot (for GPU==CPU parity check)
static int64_t cpu_int_dot_e8_row(const uint8_t* rp, const int32_t* sx, int K, const int8_t e8[256][8]) {
    int ng = K >> 9;
    int64_t total = 0;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16 = uint16_t(gp[64]) | (uint16_t(gp[65]) << 8);
        const int32_t* xg = sx + (g << 9);
        int64_t acc = 0;
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = e8[gp[b]];
            const int32_t* xb = xg + (b << 3);
            for (int t = 0; t < 8; ++t) acc += int64_t(xb[t]) * int64_t(cv[t]);
        }
        total += f16_scale_apply_i64(acc, f16);
    }
    return total;
}
static int64_t cpu_int_dot_bw16_row(const uint8_t* rp, const int32_t* sx, int K,
                                    const uint8_t rm8[30][8], const int8_t t1[256][4]) {
    int ng = K >> 9;
    int64_t total = 0;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50;
        uint16_t f16 = uint16_t(gp[48]) | (uint16_t(gp[49]) << 8);
        const int32_t* xg = sx + (g << 9);
        int64_t acc = 0;
        for (int p = 0; p < 16; ++p) {
            const uint8_t* bp = gp + p * 3;
            int c0 = int(bp[0]) | (int(bp[1] & 0x0F) << 8);
            int c1 = (int(bp[1] >> 4) & 0x0F) | (int(bp[2]) << 4);
            const int32_t* x0 = xg + (p << 5);
            const int32_t* x1 = x0 + 16;
            if (c0 < 3840) {
                const uint8_t* pos = rm8[c0 >> 7];
                uint32_t m7 = uint32_t(c0 & 127);
                uint32_t m8 = m7 | ((uint32_t(__builtin_popcount(m7)) & 1u) << 7);
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -int64_t(x0[pos[t]]) : int64_t(x0[pos[t]]);
            } else {
                const int8_t* q = t1[c0 - 3840];
                acc += int64_t(x0[q[0]]) * int64_t(q[2]) + int64_t(x0[q[1]]) * int64_t(q[3]);
            }
            if (c1 < 3840) {
                const uint8_t* pos = rm8[c1 >> 7];
                uint32_t m7 = uint32_t(c1 & 127);
                uint32_t m8 = m7 | ((uint32_t(__builtin_popcount(m7)) & 1u) << 7);
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -int64_t(x1[pos[t]]) : int64_t(x1[pos[t]]);
            } else {
                const int8_t* q = t1[c1 - 3840];
                acc += int64_t(x1[q[0]]) * int64_t(q[2]) + int64_t(x1[q[1]]) * int64_t(q[3]);
            }
        }
        total += f16_scale_apply_i64(acc, f16);
    }
    return total;
}
static void cpu_int_fwht(int32_t* x, const int8_t* s, int K, int64_t inv_q15) {
    std::vector<int64_t> buf(K);
    for (int i = 0; i < K; ++i) buf[i] = int64_t(x[i]) * int64_t(s[i]);
    for (int len = 1; len < K; len <<= 1) {
        for (int i = 0; i < K; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                int64_t a = buf[i + j], b = buf[i + j + len];
                buf[i + j] = a + b;
                buf[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < K; ++i) x[i] = int32_t(i64_clamp((buf[i] * inv_q15) >> 15, -134217728LL, 134217727LL));
}
static void cpu_int_native_moe_one(
    const uint8_t* layer_blob, int kind, uint64_t exp_stride, uint64_t gate_stride,
    int eid, const int32_t* x_q12,
    const int8_t e8[256][8], const uint8_t rm8[30][8], const int8_t t1[256][4],
    const int16_t sig_lut[256], const int8_t* s512, const int8_t* s2048,
    int32_t* y_q12
) {
    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    size_t row_d = size_t(D / 512) * gb;
    size_t row_ff = gb;
    const uint8_t* ep = layer_blob + size_t(eid) * exp_stride;
    const uint8_t* g_base = ep;
    const uint8_t* u_base = ep + gate_stride;
    const uint8_t* d_base = ep + 2 * gate_stride;
    int32_t h[FF_Q];
    for (int j = 0; j < FF_Q; ++j) {
        int64_t gv = (kind == KIND_E8_240_G512)
                   ? cpu_int_dot_e8_row(g_base + size_t(j) * row_d, x_q12, D, e8)
                   : cpu_int_dot_bw16_row(g_base + size_t(j) * row_d, x_q12, D, rm8, t1);
        int64_t uv = (kind == KIND_E8_240_G512)
                   ? cpu_int_dot_e8_row(u_base + size_t(j) * row_d, x_q12, D, e8)
                   : cpu_int_dot_bw16_row(u_base + size_t(j) * row_d, x_q12, D, rm8, t1);
        int32_t gc = int32_t(i64_clamp(gv, -32768LL, 32767LL));
        int64_t sig = int64_t(sig_lut_q12_hd(sig_lut, gc));
        int64_t silu_g = (gv * sig) >> 12;
        h[j] = int32_t(i64_clamp((silu_g * uv) >> 12, -Q12_MAX_SP, Q12_MAX_SP));
    }
    cpu_int_fwht(h, s512, FF_Q, INV_SQRT512_Q15);
    for (int r = 0; r < D; ++r) {
        int64_t yv = (kind == KIND_E8_240_G512)
                   ? cpu_int_dot_e8_row(d_base + size_t(r) * row_ff, h, FF_Q, e8)
                   : cpu_int_dot_bw16_row(d_base + size_t(r) * row_ff, h, FF_Q, rm8, t1);
        y_q12[r] = int32_t(i64_clamp(yv, -Q12_MAX_SP, Q12_MAX_SP));
    }
    cpu_int_fwht(y_q12, s2048, D, INV_SQRT2048_Q15);
}

// Device pure-integer helpers (zero FP opcodes!)
__device__ __forceinline__ int64_t d_int_dot_e8_row(const uint8_t* rp, const int32_t* sx, int K) {
    int ng = K >> 9;
    int64_t total = 0;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16 = uint16_t(gp[64]) | (uint16_t(gp[65]) << 8);
        const int32_t* xg = sx + (g << 9);
        int64_t acc = 0;
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]];
            const int32_t* xb = xg + (b << 3);
            acc += int64_t(xb[0]) * int64_t(cv[0]) + int64_t(xb[1]) * int64_t(cv[1])
                 + int64_t(xb[2]) * int64_t(cv[2]) + int64_t(xb[3]) * int64_t(cv[3])
                 + int64_t(xb[4]) * int64_t(cv[4]) + int64_t(xb[5]) * int64_t(cv[5])
                 + int64_t(xb[6]) * int64_t(cv[6]) + int64_t(xb[7]) * int64_t(cv[7]);
        }
        total += f16_scale_apply_i64(acc, f16);
    }
    return total;
}
__device__ __forceinline__ int64_t d_int_dot_bw16_row(const uint8_t* rp, const int32_t* sx, int K) {
    int ng = K >> 9;
    int64_t total = 0;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50;
        uint16_t f16 = uint16_t(gp[48]) | (uint16_t(gp[49]) << 8);
        const int32_t* xg = sx + (g << 9);
        int64_t acc = 0;
        for (int p = 0; p < 16; ++p) {
            const uint8_t* bp = gp + p * 3;
            int c0 = int(bp[0]) | (int(bp[1] & 0x0F) << 8);
            int c1 = (int(bp[1] >> 4) & 0x0F) | (int(bp[2]) << 4);
            const int32_t* x0 = xg + (p << 5);
            const int32_t* x1 = x0 + 16;
            if (c0 < 3840) {
                const uint8_t* pos = c_rm8[c0 >> 7];
                uint32_t m7 = uint32_t(c0 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -int64_t(x0[pos[t]]) : int64_t(x0[pos[t]]);
            } else {
                const int8_t* q = c_t1[c0 - 3840];
                acc += int64_t(x0[q[0]]) * int64_t(q[2]) + int64_t(x0[q[1]]) * int64_t(q[3]);
            }
            if (c1 < 3840) {
                const uint8_t* pos = c_rm8[c1 >> 7];
                uint32_t m7 = uint32_t(c1 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -int64_t(x1[pos[t]]) : int64_t(x1[pos[t]]);
            } else {
                const int8_t* q = c_t1[c1 - 3840];
                acc += int64_t(x1[q[0]]) * int64_t(q[2]) + int64_t(x1[q[1]]) * int64_t(q[3]);
            }
        }
        total += f16_scale_apply_i64(acc, f16);
    }
    return total;
}
__device__ __forceinline__ void d_int_smem_fwht(int64_t* buf, const int8_t* signs, int K, int64_t inv_q15, int tid) {
    int half = K >> 1;
    for (int len = 1; len < K; len <<= 1) {
        for (int idx = tid; idx < half; idx += 256) {
            int blk = idx / len;
            int off = idx - blk * len;
            int i0 = blk * (len << 1) + off;
            int i1 = i0 + len;
            int64_t a = buf[i0], b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        __syncthreads();
    }
    for (int i = tid; i < K; i += 256) {
        buf[i] = i64_clamp((buf[i] * inv_q15) >> 15, -134217728LL, 134217727LL);
    }
    __syncthreads();
}

// Pure-integer single-expert check kernel (smem: 2048*4 + 2048*8 = 24,576 B)
__global__ void k_int_native_moe_fwd_check(
    const uint8_t* layer_blob, int kind, uint64_t exp_stride, uint64_t gate_stride,
    const int32_t* x_q12, int eid,
    const int16_t* sig_lut, const int8_t* s512, const int8_t* s2048,
    int32_t* y_q12
) {
    int tid = threadIdx.x;
    __shared__ int32_t sx[D];
    __shared__ int64_t sbuf[D];
    for (int i = tid; i < D; i += 256) sx[i] = x_q12[i];
    __syncthreads();

    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    size_t row_d = size_t(D / 512) * gb;
    size_t row_ff = gb;
    const uint8_t* ep = layer_blob + size_t(eid) * exp_stride;
    const uint8_t* g_base = ep;
    const uint8_t* u_base = ep + gate_stride;
    const uint8_t* d_base = ep + 2 * gate_stride;

    for (int pass = 0; pass < 2; ++pass) {
        int j = tid + pass * 256;
        int64_t gv = (kind == KIND_E8_240_G512)
                   ? d_int_dot_e8_row(g_base + size_t(j) * row_d, sx, D)
                   : d_int_dot_bw16_row(g_base + size_t(j) * row_d, sx, D);
        int64_t uv = (kind == KIND_E8_240_G512)
                   ? d_int_dot_e8_row(u_base + size_t(j) * row_d, sx, D)
                   : d_int_dot_bw16_row(u_base + size_t(j) * row_d, sx, D);
        int32_t gc = int32_t(i64_clamp(gv, -32768LL, 32767LL));
        int64_t sig = int64_t(sig_lut_q12_hd(sig_lut, gc));
        int64_t silu_g = (gv * sig) >> 12;
        int64_t hj = i64_clamp((silu_g * uv) >> 12, -Q12_MAX_SP, Q12_MAX_SP);
        sbuf[j] = hj * int64_t(s512[j]);
    }
    __syncthreads();
    d_int_smem_fwht(sbuf, s512, FF_Q, INV_SQRT512_Q15, tid);
    for (int i = tid; i < FF_Q; i += 256) sx[i] = int32_t(sbuf[i]);
    __syncthreads();

    for (int pass = 0; pass < 8; ++pass) {
        int r = tid + pass * 256;
        int64_t yv = (kind == KIND_E8_240_G512)
                   ? d_int_dot_e8_row(d_base + size_t(r) * row_ff, sx, FF_Q)
                   : d_int_dot_bw16_row(d_base + size_t(r) * row_ff, sx, FF_Q);
        sbuf[r] = i64_clamp(yv, -Q12_MAX_SP, Q12_MAX_SP) * int64_t(s2048[r]);
    }
    __syncthreads();
    d_int_smem_fwht(sbuf, s2048, D, INV_SQRT2048_Q15, tid);
    for (int i = tid; i < D; i += 256) y_q12[i] = int32_t(sbuf[i]);
}

// -----------------------------------------------------------------------------
// FP32 Native E8/BW16 Fused Forward & Backward Kernels (with 0 AdamW on bank!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void d_smem_fwht_f32(float* sm, const float* signs, int K, int fwd, int tid) {
    if (fwd) {
        for (int i = tid; i < K; i += 256) sm[i] *= signs[i];
        __syncthreads();
    }
    int half = K >> 1;
    for (int len = 1; len < K; len <<= 1) {
        for (int idx = tid; idx < half; idx += 256) {
            int blk = idx / len;
            int off = idx - blk * len;
            int i0 = blk * (len << 1) + off;
            int i1 = i0 + len;
            float a = sm[i0], b = sm[i1];
            sm[i0] = a + b;
            sm[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf(float(K));
    if (fwd) {
        for (int i = tid; i < K; i += 256) sm[i] *= inv;
    } else {
        for (int i = tid; i < K; i += 256) sm[i] *= inv * signs[i];
    }
    __syncthreads();
}
__device__ __forceinline__ float d_f32_dot_e8(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9; float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16; memcpy(&f16, gp + 64, 2);
        float sc = d_decode_f16_pos(f16);
        const float* xg = sx + (g << 9);
        float acc = 0.0f;
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]];
            const float* xb = xg + (b << 3);
            acc += xb[0]*cv[0] + xb[1]*cv[1] + xb[2]*cv[2] + xb[3]*cv[3]
                 + xb[4]*cv[4] + xb[5]*cv[5] + xb[6]*cv[6] + xb[7]*cv[7];
        }
        total += sc * acc;
    }
    return total;
}
__device__ __forceinline__ float d_f32_dot_bw16(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9; float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50;
        uint16_t f16; memcpy(&f16, gp + 48, 2);
        float sc = d_decode_f16_pos(f16);
        const float* xg = sx + (g << 9);
        float acc = 0.0f;
        for (int p = 0; p < 16; ++p) {
            const uint8_t* bp = gp + p * 3;
            int c0 = bp[0] | ((bp[1] & 0x0F) << 8);
            int c1 = ((bp[1] >> 4) & 0x0F) | (bp[2] << 4);
            const float* x0 = xg + (p << 5);
            const float* x1 = x0 + 16;
            if (c0 < 3840) {
                const uint8_t* pos = c_rm8[c0 >> 7];
                uint32_t m7 = uint32_t(c0 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -x0[pos[t]] : x0[pos[t]];
            } else {
                const int8_t* q = c_t1[c0 - 3840];
                acc += x0[q[0]] * float(q[2]) + x0[q[1]] * float(q[3]);
            }
            if (c1 < 3840) {
                const uint8_t* pos = c_rm8[c1 >> 7];
                uint32_t m7 = uint32_t(c1 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -x1[pos[t]] : x1[pos[t]];
            } else {
                const int8_t* q = c_t1[c1 - 3840];
                acc += x1[q[0]] * float(q[2]) + x1[q[1]] * float(q[3]);
            }
        }
        total += sc * acc;
    }
    return total;
}
__device__ __forceinline__ void d_f32_axpy_e8(const uint8_t* rp, float dr, float* dst, int K) {
    int ng = K >> 9;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16; memcpy(&f16, gp + 64, 2);
        float sc = dr * d_decode_f16_pos(f16);
        float* dg = dst + (g << 9);
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]];
            float* db = dg + (b << 3);
            #pragma unroll
            for (int t = 0; t < 8; ++t) atomicAdd(&db[t], sc * float(cv[t]));
        }
    }
}
__device__ __forceinline__ void d_f32_axpy_bw16(const uint8_t* rp, float dr, float* dst, int K) {
    int ng = K >> 9;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50;
        uint16_t f16; memcpy(&f16, gp + 48, 2);
        float sc = dr * d_decode_f16_pos(f16);
        float* dg = dst + (g << 9);
        for (int p = 0; p < 16; ++p) {
            const uint8_t* bp = gp + p * 3;
            int c0 = bp[0] | ((bp[1] & 0x0F) << 8);
            int c1 = ((bp[1] >> 4) & 0x0F) | (bp[2] << 4);
            float* d0 = dg + (p << 5);
            float* d1 = d0 + 16;
            if (c0 < 3840) {
                const uint8_t* pos = c_rm8[c0 >> 7];
                uint32_t m7 = uint32_t(c0 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) atomicAdd(&d0[pos[t]], ((m8 >> t) & 1u) ? -sc : sc);
            } else {
                const int8_t* q = c_t1[c0 - 3840];
                atomicAdd(&d0[q[0]], sc * float(q[2]));
                atomicAdd(&d0[q[1]], sc * float(q[3]));
            }
            if (c1 < 3840) {
                const uint8_t* pos = c_rm8[c1 >> 7];
                uint32_t m7 = uint32_t(c1 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) atomicAdd(&d1[pos[t]], ((m8 >> t) & 1u) ? -sc : sc);
            } else {
                const int8_t* q = c_t1[c1 - 3840];
                atomicAdd(&d1[q[0]], sc * float(q[2]));
                atomicAdd(&d1[q[1]], sc * float(q[3]));
            }
        }
    }
}

__global__ void k_t5_native_moe_fwd(
    const uint8_t* blob_a, int kind_a, uint64_t estr_a, uint64_t gstr_a,
    const uint8_t* blob_b, int kind_b, uint64_t estr_b, uint64_t gstr_b,
    const float* X_fwht, const int* slot_eid, const float* slot_w,
    const float* s512, const float* s2048,
    float* saved_g, float* saved_u, float* saved_hf, float* Y_fwht, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    int tid = threadIdx.x;
    int eg = slot_eid[t];
    float sw = slot_w[t];
    int is_b = (eg >= NE_L);
    int eid = is_b ? (eg - NE_L) : eg;
    int kind = is_b ? kind_b : kind_a;
    uint64_t estr = is_b ? estr_b : estr_a;
    uint64_t gstr = is_b ? gstr_b : gstr_a;
    const uint8_t* blob = is_b ? blob_b : blob_a;

    __shared__ float sx[D];
    __shared__ float sh[FF_Q];
    const float* xr = X_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) sx[i] = xr[i];
    __syncthreads();

    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    size_t row_d = size_t(D / 512) * gb;
    size_t row_ff = gb;
    const uint8_t* ep = blob + size_t(eid) * estr;
    const uint8_t* g_base = ep;
    const uint8_t* u_base = ep + gstr;
    const uint8_t* d_base = ep + 2 * gstr;

    for (int pass = 0; pass < 2; ++pass) {
        int j = tid + pass * 256;
        float gv = (kind == KIND_E8_240_G512) ? d_f32_dot_e8(g_base + size_t(j)*row_d, sx, D) : d_f32_dot_bw16(g_base + size_t(j)*row_d, sx, D);
        float uv = (kind == KIND_E8_240_G512) ? d_f32_dot_e8(u_base + size_t(j)*row_d, sx, D) : d_f32_dot_bw16(u_base + size_t(j)*row_d, sx, D);
        if (saved_g) saved_g[size_t(t) * FF_Q + j] = gv;
        if (saved_u) saved_u[size_t(t) * FF_Q + j] = uv;
        float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
        sh[j] = gv * sig * uv;
    }
    __syncthreads();
    d_smem_fwht_f32(sh, s512, FF_Q, 1, tid);
    if (saved_hf) for (int i = tid; i < FF_Q; i += 256) saved_hf[size_t(t)*FF_Q + i] = sh[i];
    for (int pass = 0; pass < 8; ++pass) {
        int r = tid + pass * 256;
        sx[r] = (kind == KIND_E8_240_G512) ? d_f32_dot_e8(d_base + size_t(r)*row_ff, sh, FF_Q) : d_f32_dot_bw16(d_base + size_t(r)*row_ff, sh, FF_Q);
    }
    __syncthreads();
    d_smem_fwht_f32(sx, s2048, D, 1, tid);
    float* yr = Y_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) yr[i] = sx[i] * sw;
}

__global__ void k_t5_native_moe_bwd(
    const uint8_t* blob_a, int kind_a, uint64_t estr_a, uint64_t gstr_a,
    const uint8_t* blob_b, int kind_b, uint64_t estr_b, uint64_t gstr_b,
    const float* dY_fwht, const int* slot_eid, const float* slot_w,
    const float* s512, const float* s2048,
    const float* saved_g, const float* saved_u, const float* saved_hf,
    float* dX, float* d_slot_w, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    int tid = threadIdx.x;
    int eg = slot_eid[t];
    float sw = slot_w[t];
    int is_b = (eg >= NE_L);
    int eid = is_b ? (eg - NE_L) : eg;
    int kind = is_b ? kind_b : kind_a;
    uint64_t estr = is_b ? estr_b : estr_a;
    uint64_t gstr = is_b ? gstr_b : gstr_a;
    const uint8_t* blob = is_b ? blob_b : blob_a;

    __shared__ float sdy[D];
    __shared__ float sdhf[FF_Q];
    __shared__ float sred[256];
    const float* dyr = dY_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) sdy[i] = dyr[i];
    for (int i = tid; i < FF_Q; i += 256) sdhf[i] = 0.0f;
    __syncthreads();
    d_smem_fwht_f32(sdy, s2048, D, 0, tid);

    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    size_t row_d = size_t(D / 512) * gb;
    size_t row_ff = gb;
    const uint8_t* ep = blob + size_t(eid) * estr;
    const uint8_t* g_base = ep;
    const uint8_t* u_base = ep + gstr;
    const uint8_t* d_base = ep + 2 * gstr;

    for (int pass = 0; pass < 8; ++pass) {
        int r = tid + pass * 256;
        float dr = sdy[r];
        if (kind == KIND_E8_240_G512) d_f32_axpy_e8(d_base + size_t(r)*row_ff, dr, sdhf, FF_Q);
        else d_f32_axpy_bw16(d_base + size_t(r)*row_ff, dr, sdhf, FF_Q);
    }
    __syncthreads();

    float dsw_loc = 0.0f;
    for (int i = tid; i < FF_Q; i += 256) dsw_loc += sdhf[i] * saved_hf[size_t(t)*FF_Q + i];
    sred[tid] = dsw_loc; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) sred[tid] += sred[tid + st]; __syncthreads(); }
    if (tid == 0) d_slot_w[t] = sred[0];
    __syncthreads();

    for (int i = tid; i < FF_Q; i += 256) sdhf[i] *= sw;
    __syncthreads();
    d_smem_fwht_f32(sdhf, s512, FF_Q, 0, tid);

    for (int i = tid; i < D; i += 256) sdy[i] = 0.0f;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        int j = tid + pass * 256;
        float dh = sdhf[j];
        float gv = saved_g[size_t(t)*FF_Q + j];
        float uv = saved_u[size_t(t)*FF_Q + j];
        float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
        float dg = dh * uv * sig * (1.0f + gv * (1.0f - sig));
        float du = dh * (gv * sig);
        if (kind == KIND_E8_240_G512) {
            d_f32_axpy_e8(g_base + size_t(j)*row_d, dg, sdy, D);
            d_f32_axpy_e8(u_base + size_t(j)*row_d, du, sdy, D);
        } else {
            d_f32_axpy_bw16(g_base + size_t(j)*row_d, dg, sdy, D);
            d_f32_axpy_bw16(u_base + size_t(j)*row_d, du, sdy, D);
        }
    }
    __syncthreads();
    float* dxr = dX + size_t(t) * D;
    for (int i = tid; i < D; i += 256) dxr[i] += sdy[i];
}

// -----------------------------------------------------------------------------
// T5 Support Kernels: Chunk Pooling, Bank Router, Gate Add, Lower 2I2I (r_e=4,k=1), INT4 STE
// -----------------------------------------------------------------------------
__global__ void k_t5_quant_act_deq(const float* X, float* Xq, int rows, int cols, int max_q, float rms_mult) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float* xqr = Xq + size_t(r) * cols;
    __shared__ float sm[256];
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 256) { float v = xr[c]; s2 += v * v; }
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(cols) + 1e-12f);
    float inv_step = rms_mult / rms;
    float step = rms / rms_mult;
    float mq = float(max_q);
    for (int c = threadIdx.x; c < cols; c += 256) {
        xqr[c] = fmaxf(-mq, fminf(mq, nearbyintf(xr[c] * inv_step))) * step;
    }
}
__global__ void k_t5_quant_act_split_pk(const float* Z, float* Zq, int N, int max_q, float rms_mult) {
    int row = blockIdx.x, hid = blockIdx.y; if (row >= N || hid >= 2) return;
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
    float inv_step = rms_mult / rms;
    float step = rms / rms_mult;
    float mq = float(max_q);
    if (tid < R_PK2) xqr[tid] = fmaxf(-mq, fminf(mq, nearbyintf(v * inv_step))) * step;
}
__global__ void k_t5_chunk_pool_last_fwd(const float* X, float* X_up, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up) * dim) return;
    int c = int(i / dim), d = int(i % dim);
    X_up[i] = X[size_t(c * CHUNK_S + (CHUNK_S - 1)) * dim + d];
}
__global__ void k_t5_chunk_pool_last_bwd(const float* dX_up, float* dX, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up) * dim) return;
    int c = int(i / dim), d = int(i % dim);
    dX[size_t(c * CHUNK_S + (CHUNK_S - 1)) * dim + d] += dX_up[i];
}
__global__ void k_t5_add_bias_rows(float* Y, const float* b, int rows, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * cols) return;
    Y[i] += b[int(i % cols)];
}
__global__ void k_t5_add_bias_bwd(const float* dY, float* db, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += dY[size_t(r) * cols + c];
    db[c] += s;
}
__global__ void k_t5_bank_router_top1_fwd(
    const float* logits, const float* aux_bias, int* slot_eid, float* slot_w,
    int* hits, int T, int NE, int freeze_eid, int shuf_eid
) {
    int t = blockIdx.x; if (t >= T) return;
    const float* lr = logits + size_t(t) * NE;
    int be = 0;
    if (freeze_eid) {
        be = slot_eid[t];
    } else {
        float bs = -1e30f;
        for (int e = 0; e < NE; ++e) {
            float sc = lr[e] + (aux_bias ? aux_bias[e] : 0.0f);
            if (sc > bs) { bs = sc; be = e; }
        }
        if (shuf_eid) {
            // Deterministic derangement across experts for null control
            be = (be + 137 + t * 29) % NE;
        }
        slot_eid[t] = be;
    }
    float z = fmaxf(-20.0f, fminf(20.0f, lr[be]));
    slot_w[t] = 1.0f / (1.0f + expf(-z));
    if (hits) atomicAdd(&hits[be], 1);
}
__global__ void k_t5_bank_router_top1_bwd(
    const float* d_slot_w, const float* slot_w, const int* slot_eid, float* d_logits, int T, int NE
) {
    int t = blockIdx.x; if (t >= T) return;
    int be = slot_eid[t];
    float w = slot_w[t];
    d_logits[size_t(t) * NE + be] += d_slot_w[t] * w * (1.0f - w);
}
__global__ void k_t5_gate_add_fwd(const float* x, const float* m, const float* alpha, float* out, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int d = int(i % dim);
    out[i] = x[i] + alpha[d] * m[i];
}
__global__ void k_t5_gate_add_bwd(const float* d_out, const float* m, const float* alpha, float* d_x, float* d_m, float* d_alpha, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int d = int(i % dim);
    float dy = d_out[i];
    d_x[i] += dy;
    d_m[i] = dy * alpha[d];
    atomicAdd(&d_alpha[d], dy * m[i]);
}
// Scale-invariant RMS-matched residual add for frozen TG0-B2 v2 experts:
//   out[c,d] = x[c,d] + alpha[d] * rms_x[c] * m[c,d], where rms_x[c] = 1.0f / ir_moe[c]
__global__ void k_t5_rms_gate_add_fwd(
    const float* x, const float* m, const float* alpha, const float* ir_moe,
    float* out, int T, int dim
) {
    int c = blockIdx.x; if (c >= T) return;
    float rms_x = 1.0f / fmaxf(1e-8f, ir_moe[c]);
    const float* xr = x + size_t(c) * dim;
    const float* mr = m + size_t(c) * dim;
    float* orow = out + size_t(c) * dim;
    for (int d = threadIdx.x; d < dim; d += 256) {
        orow[d] = xr[d] + alpha[d] * rms_x * mr[d];
    }
}
__global__ void k_t5_rms_gate_add_bwd(
    const float* d_out, const float* x, const float* m, const float* alpha, const float* ir_moe,
    float* d_x, float* d_m, float* d_alpha, int T, int dim
) {
    int c = blockIdx.x; if (c >= T) return;
    int tid = threadIdx.x;
    float ir = ir_moe[c];
    float rms_x = 1.0f / fmaxf(1e-8f, ir);
    const float* dyr = d_out + size_t(c) * dim;
    const float* xr = x + size_t(c) * dim;
    const float* mr = m + size_t(c) * dim;
    float* dmr = d_m + size_t(c) * dim;
    float* dxr = d_x + size_t(c) * dim;
    __shared__ float sred[256];
    float s = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        float dy = dyr[d];
        float al = alpha[d];
        float mv = mr[d];
        dmr[d] = dy * al * rms_x;
        atomicAdd(&d_alpha[d], dy * rms_x * mv);
        s += dy * al * mv;
    }
    sred[tid] = s; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) sred[tid] += sred[tid + st]; __syncthreads(); }
    float coeff = sred[0] * ir / float(dim);
    for (int d = tid; d < dim; d += 256) {
        dxr[d] += dyr[d] + coeff * xr[d];
    }
}
__global__ void k_t5_update_aux_bias(float* bias, const int* hits, int n, float rate, int tot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || tot <= 0) return;
    float target = float(tot) / float(n);
    float err = target - float(hits[i]);
    float sgn = (err > 0.0f) ? 1.0f : ((err < 0.0f) ? -1.0f : 0.0f);
    bias[i] = fmaxf(-2.0f, fminf(2.0f, bias[i] + rate * sgn));
}

// Compact Lower-R4 2I x 2I (r_e=4, k=1, 14,400 virtual experts)
__global__ void k_t5_lo_route_fwd(
    const float* s1, const float* s2, const float* b1, const float* b2,
    int* out_i, int* out_j, float* out_w, int* h1, int* h2, int N, int freeze_id
) {
    int t = blockIdx.x; if (t >= N) return;
    int bi = 0, bj = 0;
    const float* r1 = s1 + size_t(t) * N_2I;
    const float* r2 = s2 + size_t(t) * N_2I;
    if (freeze_id) {
        bi = out_i[t]; bj = out_j[t];
    } else {
        float best1 = -1e30f, best2 = -1e30f;
        for (int i = 0; i < N_2I; ++i) {
            float v = r1[i] + (b1 ? b1[i] : 0.0f);
            if (v > best1) { best1 = v; bi = i; }
        }
        for (int j = 0; j < N_2I; ++j) {
            float v = r2[j] + (b2 ? b2[j] : 0.0f);
            if (v > best2) { best2 = v; bj = j; }
        }
        out_i[t] = bi; out_j[t] = bj;
    }
    float z = fmaxf(-20.0f, fminf(20.0f, r1[bi] + r2[bj]));
    out_w[t] = 1.0f / (1.0f + expf(-z));
    if (h1) atomicAdd(&h1[bi], 1);
    if (h2) atomicAdd(&h2[bj], 1);
}
__global__ void k_t5_lo_route_bwd(
    const float* d_sw, const float* sw, const int* idx_i, const int* idx_j,
    float* ds1, float* ds2, int N
) {
    int t = blockIdx.x; if (t >= N) return;
    float w = sw[t];
    float g = d_sw[t] * w * (1.0f - w);
    ds1[size_t(t) * N_2I + idx_i[t]] += g;
    ds2[size_t(t) * N_2I + idx_j[t]] += g;
}
__global__ void k_t5_lo_moe_fwd(
    const float* X_n, const float* U, const float* V, const float* alpha,
    const int* idx_i, const int* idx_j, const float* slot_w,
    float* saved_hpre, float* saved_hact, float* Y_slot, int N
) {
    int t = blockIdx.x; if (t >= N) return;
    int tid = threadIdx.x;
    int ci = idx_i[t], cj = idx_j[t];
    int eid = ci * N_2I + cj;
    float sw = slot_w[t];
    const float* xr = X_n + size_t(t) * D;
    const float* al = alpha + size_t(eid) * LO_RE;
    __shared__ float sh[LO_RE];
    if (tid < LO_RE) {
        int r = tid;
        const float* ui = U + size_t(ci * LO_RE + r) * D;
        const float* uj = U + size_t(cj * LO_RE + r) * D;
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += xr[d] * (ui[d] + uj[d]);
        float hp = acc * 0.5f;
        saved_hpre[size_t(t) * LO_RE + r] = hp;
        float a = (hp > 0.0f) ? (hp * hp) : 0.0f;
        float ha = al[r] * a;
        saved_hact[size_t(t) * LO_RE + r] = ha;
        sh[r] = ha * sw;
    }
    __syncthreads();
    float* yr = Y_slot + size_t(t) * D;
    for (int d = tid; d < D; d += 256) {
        float y = 0.0f;
        for (int r = 0; r < LO_RE; ++r) {
            y += sh[r] * 0.5f * (V[size_t(ci * LO_RE + r) * D + d] + V[size_t(cj * LO_RE + r) * D + d]);
        }
        yr[d] = y;
    }
}
__global__ void k_t5_lo_moe_bwd(
    const float* dY, const float* X_n, const float* U, const float* V, const float* alpha,
    const int* idx_i, const int* idx_j, const float* slot_w,
    const float* saved_hpre, const float* saved_hact,
    float* dX_n, float* dU, float* dV, float* d_alpha, float* d_sw, int N
) {
    int t = blockIdx.x; if (t >= N) return;
    int tid = threadIdx.x;
    int ci = idx_i[t], cj = idx_j[t];
    int eid = ci * N_2I + cj;
    float sw = slot_w[t];
    const float* dyr = dY + size_t(t) * D;
    const float* xr = X_n + size_t(t) * D;
    const float* al = alpha + size_t(eid) * LO_RE;
    __shared__ float sdhp[LO_RE];
    __shared__ float sred[LO_RE][256];

    for (int r = 0; r < LO_RE; ++r) {
        float s = 0.0f;
        for (int d = tid; d < D; d += 256) {
            s += dyr[d] * 0.5f * (V[size_t(ci * LO_RE + r) * D + d] + V[size_t(cj * LO_RE + r) * D + d]);
        }
        sred[r][tid] = s;
    }
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) for (int r = 0; r < LO_RE; ++r) sred[r][tid] += sred[r][tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        float dsw = 0.0f;
        for (int r = 0; r < LO_RE; ++r) {
            float g_sh = sred[r][0];
            float ha = saved_hact[size_t(t) * LO_RE + r];
            float hp = saved_hpre[size_t(t) * LO_RE + r];
            dsw += g_sh * ha;
            float dha = g_sh * sw;
            float a = (hp > 0.0f) ? (hp * hp) : 0.0f;
            atomicAdd(&d_alpha[size_t(eid) * LO_RE + r], dha * a);
            sdhp[r] = (hp > 0.0f) ? (dha * al[r] * 2.0f * hp * 0.5f) : 0.0f;
        }
        d_sw[t] = dsw;
    }
    __syncthreads();
    for (int d = tid; d < D; d += 256) {
        float dy = dyr[d];
        float dx = 0.0f;
        for (int r = 0; r < LO_RE; ++r) {
            float gv = dy * saved_hact[size_t(t) * LO_RE + r] * sw * 0.5f;
            atomicAdd(&dV[size_t(ci * LO_RE + r) * D + d], gv);
            atomicAdd(&dV[size_t(cj * LO_RE + r) * D + d], gv);
            float gp = sdhp[r];
            atomicAdd(&dU[size_t(ci * LO_RE + r) * D + d], gp * xr[d]);
            atomicAdd(&dU[size_t(cj * LO_RE + r) * D + d], gp * xr[d]);
            dx += gp * (U[size_t(ci * LO_RE + r) * D + d] + U[size_t(cj * LO_RE + r) * D + d]);
        }
        dX_n[size_t(t) * D + d] += dx;
    }
}

// -----------------------------------------------------------------------------
// T5 Frozen Assets (adds 672 MiB TG0-B2 v2 verbatim bank + FP16 routers + signs)
// -----------------------------------------------------------------------------
struct T5Assets {
    FrozenAssets fa;
    HeaderTG2N bh{};
    uint8_t* d_layer[N_BANK_L] = {};
    float* d_s512 = nullptr;
    float* d_s2048 = nullptr;
    int8_t* d_s512_i8 = nullptr;
    int8_t* d_s2048_i8 = nullptr;
    int16_t* d_sig_lut = nullptr;
    std::vector<int8_t> h_s512_i8, h_s2048_i8;
    std::vector<int16_t> h_sig_lut;
    std::vector<uint8_t> h_layer_host[N_BANK_L];
    std::vector<__half> h_routers_f16; // [8, 256, 2048]
    int8_t h_e8[256][8];
    uint8_t h_rm8[30][8];
    int8_t h_t1[256][4];

    void load(const std::string& bank_path, const std::string& ro_path, bool keep_host_bank = false) {
        fa.load(bank_path, ro_path);
        build_e8_i8(h_e8);
        build_bw16_tables(h_rm8, h_t1);
        CK(cudaMemcpyToSymbol(c_e8, h_e8, sizeof(h_e8)));
        CK(cudaMemcpyToSymbol(c_rm8, h_rm8, sizeof(h_rm8)));
        CK(cudaMemcpyToSymbol(c_t1, h_t1, sizeof(h_t1)));

        auto hs512 = make_rademacher(FF_Q, FWHT_SEED);
        auto hs2048 = make_rademacher(D, FWHT_SEED);
        CK(cudaMalloc(&d_s512, FF_Q * 4)); CK(cudaMemcpy(d_s512, hs512.data(), FF_Q * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_s2048, D * 4));   CK(cudaMemcpy(d_s2048, hs2048.data(), D * 4, cudaMemcpyHostToDevice));

        h_s512_i8 = build_rad_i8(FF_Q, FWHT_SEED);
        h_s2048_i8 = build_rad_i8(D, FWHT_SEED);
        h_sig_lut = build_sig_lut_q12();
        CK(cudaMalloc(&d_s512_i8, FF_Q)); CK(cudaMemcpy(d_s512_i8, h_s512_i8.data(), FF_Q, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_s2048_i8, D));   CK(cudaMemcpy(d_s2048_i8, h_s2048_i8.data(), D, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_sig_lut, 256 * 2)); CK(cudaMemcpy(d_sig_lut, h_sig_lut.data(), 256 * 2, cudaMemcpyHostToDevice));

        std::ifstream bfs(bank_path, std::ios::binary);
        if (!bfs) throw std::runtime_error("cannot open bank: " + bank_path);
        bfs.read(reinterpret_cast<char*>(&bh), sizeof(bh));
        if (bh.magic != MAGIC_TG2N || bh.version != VER_TG2N)
            throw std::runtime_error("unexpected TG2N bank header");
        for (int si = 0; si < N_BANK_L; ++si) {
            uint64_t lb = uint64_t(bh.n_exp) * bh.exp_strides[si];
            std::vector<uint8_t> buf(lb);
            bfs.seekg(int64_t(sizeof(HeaderTG2N) + bh.byte_offsets[si]));
            bfs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(lb));
            CK(cudaMalloc(&d_layer[si], lb));
            CK(cudaMemcpy(d_layer[si], buf.data(), lb, cudaMemcpyHostToDevice));
            if (keep_host_bank) h_layer_host[si] = std::move(buf);
        }
        h_routers_f16.resize(size_t(N_BANK_L) * NE_L * D);
        bfs.seekg(int64_t(bh.routers_offset));
        bfs.read(reinterpret_cast<char*>(h_routers_f16.data()), std::streamsize(h_routers_f16.size() * 2));
        printf("[T5] loaded frozen TG0-B2 v2 bank: %llu B (%.2f MiB, 8 layers, 2,048 exp, 0 AdamW states)\n",
               (unsigned long long)bh.total_bank_bytes, double(bh.total_bank_bytes) / 1048576.0);
    }
};

// -----------------------------------------------------------------------------
// T5 Model Struct
// -----------------------------------------------------------------------------
struct BankMoeParams {
    ParamT *ln_moe, *Pr, *Wr, *b_rtr, *alpha_up;
    float* d_bias = nullptr;
    int* d_hits = nullptr;
};
struct LowerMoeParams {
    ParamT *ln, *P, *K1, *K2, *U, *V, *alpha, *gate_sc;
    float *d_b1 = nullptr, *d_b2 = nullptr;
    int *d_h1 = nullptr, *d_h2 = nullptr;
};

struct T5Model {
    cublasHandle_t cub = nullptr;
    std::vector<ParamT> all_p;
    BlockParams blk[N_PHYS_BLK];
    Cl06Router clr[N_UP_M];
    BankMoeParams bm[N_UP_M];
    LowerMoeParams lo;
    MtpHead mtp[N_MTP];
    ParamT *w_up_inj = nullptr, *ln_out = nullptr, *sc_out = nullptr, *b_out = nullptr;
    int static_frames[N_UP_M] = {0, 7, 15, 31};
    int static_inv[N_UP_M] = {};
    int chunk_mode = 0; // 0 = mean, 1 = last

    ParamT* make_p(const std::string& nm, const std::vector<float>& init_v, int rows, int cols, bool is_mat, bool is_q) {
        ParamT p; p.nm = nm; p.n = init_v.size(); p.rows = rows; p.cols = cols; p.is_mat = is_mat; p.is_q = is_q;
        CK(cudaMalloc(&p.w, p.n * 4)); CK(cudaMemcpy(p.w, init_v.data(), p.n * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.m, p.n * 4)); CK(cudaMemset(p.m, 0, p.n * 4));
        CK(cudaMalloc(&p.v, p.n * 4)); CK(cudaMemset(p.v, 0, p.n * 4));
        CK(cudaMalloc(&p.g, p.n * 4)); CK(cudaMemset(p.g, 0, p.n * 4));
        if (is_q) CK(cudaMalloc(&p.wq, p.n * 4));
        all_p.push_back(p);
        return &all_p.back();
    }
    const float* get_w(const ParamT* p, bool ste_1p) const {
        if (!ste_1p || !p->is_q) return p->w;
        k_quant_1p_rows_deq<<<p->rows, 256>>>(p->w, p->wq, p->rows, p->cols);
        return p->wq;
    }
    void zero_grads() const {
        for (const auto& p : all_p) CK(cudaMemset(p.g, 0, p.n * 4));
    }
    void init(uint64_t seed = 0x54355632ULL) {
        if (!cub) CB(cublasCreate(&cub));
        CB(cublasSetMathMode(cub, CUBLAS_TF32_TENSOR_OP_MATH));
        { auto cl = build_cl06(); for (int m = 0; m < N_UP_M; ++m) static_inv[m] = cl.inv[static_frames[m]]; }
        all_p.clear(); all_p.reserve(256);
        uint64_t rng = seed;
        auto rn = [&](float sd) {
            float u1 = std::max(1e-7f, float((splitmix64(rng) & 0xFFFFFFu) + 1) / float(0x1000001u));
            float u2 = float(splitmix64(rng) & 0xFFFFFFu) / float(0x1000000u);
            return sd * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
        };
        auto rm = [&](int r, int c, float sd) {
            std::vector<float> v(size_t(r) * c);
            for (auto& x : v) x = rn(sd);
            return v;
        };
        std::vector<float> gs3_init(H_S3 * 9, 0.0f);
        for (int h = 0; h < H_S3; ++h) gs3_init[h * 9 + 1] = 0.125f;
        std::vector<float> kura_init(H_S3, 0.05f), g_init(H_S3, 0.5f);
        std::vector<float> ones_d(D, 1.0f), zeros_d(D, 0.0f);

        for (int b = 0; b < N_PHYS_BLK; ++b) {
            std::string pf = "b" + std::to_string(b) + ".";
            blk[b].ln1    = make_p(pf + "ln1",    ones_d, D, 1, false, false);
            blk[b].wq     = make_p(pf + "wq",     rm(R_ATTN, D, 1.0f/std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wk     = make_p(pf + "wk",     rm(R_ATTN, D, 1.0f/std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wv     = make_p(pf + "wv",     rm(R_ATTN, D, 1.0f/std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wo     = make_p(pf + "wo",     rm(D, R_ATTN, 0.5f/std::sqrt(float(R_ATTN))), D, R_ATTN, true, true);
            blk[b].g_s3   = make_p(pf + "g_s3",   gs3_init, H_S3, 9, false, false);
            blk[b].omega  = make_p(pf + "omega",  rm(H_S3, 3, 0.05f), H_S3, 3, false, false);
            blk[b].kura_k = make_p(pf + "kura_k", kura_init, H_S3, 1, false, false);
            blk[b].g_v11f = make_p(pf + "g_v11f", g_init, H_S3, 1, false, false);
            blk[b].ln2    = make_p(pf + "ln2",    ones_d, D, 1, false, false);
            blk[b].wg     = make_p(pf + "wg",     rm(S_INTER, D, 1.0f/std::sqrt(float(D))), S_INTER, D, true, true);
            blk[b].wu     = make_p(pf + "wu",     rm(S_INTER, D, 1.0f/std::sqrt(float(D))), S_INTER, D, true, true);
            blk[b].wd     = make_p(pf + "wd",     rm(D, S_INTER, 0.5f/std::sqrt(float(S_INTER))), D, S_INTER, true, true);
        }
        for (int m = 0; m < N_UP_M; ++m) {
            clr[m].W_cl = make_p("cl" + std::to_string(m) + ".W", rm(N_CL, D, 1.0f/std::sqrt(float(D))), N_CL, D, true, true);
            CK(cudaMalloc(&clr[m].d_bias, N_CL * 4)); CK(cudaMemset(clr[m].d_bias, 0, N_CL * 4));
            CK(cudaMalloc(&clr[m].d_hits, N_CL * 4)); CK(cudaMemset(clr[m].d_hits, 0, N_CL * 4));
        }
        for (int m = 0; m < N_UP_M; ++m) {
            std::string pf = "bm" + std::to_string(m) + ".";
            bm[m].ln_moe   = make_p(pf + "ln_moe",   ones_d, D, 1, false, false);
            bm[m].Pr       = make_p(pf + "Pr",       rm(R_RT, D, 1.0f/std::sqrt(float(D))), R_RT, D, true, true);
            bm[m].Wr       = make_p(pf + "Wr",       rm(NE_M, R_RT, 1.0f/std::sqrt(float(R_RT))), NE_M, R_RT, true, true);
            bm[m].b_rtr    = make_p(pf + "b_rtr",    std::vector<float>(NE_M, 0.0f), NE_M, 1, false, false);
            bm[m].alpha_up = make_p(pf + "alpha_up", std::vector<float>(D, 0.5f), D, 1, false, false);
            CK(cudaMalloc(&bm[m].d_bias, NE_M * 4)); CK(cudaMemset(bm[m].d_bias, 0, NE_M * 4));
            CK(cudaMalloc(&bm[m].d_hits, NE_M * 4)); CK(cudaMemset(bm[m].d_hits, 0, NE_M * 4));
        }
        // Compact Lower-R4 2I x 2I (r_e=4, k=1)
        lo.ln = make_p("lo.ln", ones_d, D, 1, false, false);
        lo.P  = make_p("lo.P",  rm(R_PK, D, 1.0f/std::sqrt(float(D))), R_PK, D, true, true);
        lo.K1 = make_p("lo.K1", rm(N_2I, R_PK2, 1.0f/std::sqrt(float(R_PK2))), N_2I, R_PK2, true, true);
        lo.K2 = make_p("lo.K2", rm(N_2I, R_PK2, 1.0f/std::sqrt(float(R_PK2))), N_2I, R_PK2, true, true);
        lo.U  = make_p("lo.U",  rm(N_2I * LO_RE, D, 1.0f/std::sqrt(float(D))), N_2I * LO_RE, D, true, true);
        lo.V  = make_p("lo.V",  rm(N_2I * LO_RE, D, 0.5f/std::sqrt(float(LO_RE))), N_2I * LO_RE, D, true, true);
        std::vector<float> al(size_t(NE_2I2I) * LO_RE);
        for (auto& x : al) x = 0.25f + rn(0.02f);
        lo.alpha   = make_p("lo.alpha", al, NE_2I2I, LO_RE, false, false);
        lo.gate_sc = make_p("lo.gate_sc", std::vector<float>(D, 0.1f), D, 1, false, false);
        CK(cudaMalloc(&lo.d_b1, N_2I * 4)); CK(cudaMemset(lo.d_b1, 0, N_2I * 4));
        CK(cudaMalloc(&lo.d_b2, N_2I * 4)); CK(cudaMemset(lo.d_b2, 0, N_2I * 4));
        CK(cudaMalloc(&lo.d_h1, N_2I * 4)); CK(cudaMemset(lo.d_h1, 0, N_2I * 4));
        CK(cudaMalloc(&lo.d_h2, N_2I * 4)); CK(cudaMemset(lo.d_h2, 0, N_2I * 4));

        for (int k = 0; k < N_MTP; ++k) {
            std::string pf = "mtp" + std::to_string(k) + ".";
            mtp[k].A  = make_p(pf + "A",  rm(MTP_R, D, 1.0f/std::sqrt(float(D))), MTP_R, D, true, true);
            mtp[k].B  = make_p(pf + "B",  rm(D, MTP_R, 0.5f/std::sqrt(float(MTP_R))), D, MTP_R, true, true);
            mtp[k].sc = make_p(pf + "sc", std::vector<float>(D, 0.25f), D, 1, false, false);
        }
        w_up_inj = make_p("w_up_inj", std::vector<float>(D, 0.5f), D, 1, false, false);
        ln_out   = make_p("ln_out",   ones_d, D, 1, false, false);
        sc_out   = make_p("sc_out",   ones_d, D, 1, false, false);
        b_out    = make_p("b_out",    zeros_d, D, 1, false, false);
    }

    size_t count_active_params() const {
        size_t s = 0; for (const auto& p : all_p) s += p.n; return s;
    }
    void save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        uint32_t hdr[4] = {MAGIC_T5, VER_T5, uint32_t(all_p.size()), uint32_t(chunk_mode)};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (const auto& p : all_p) {
            std::vector<float> hv(p.n);
            CK(cudaMemcpy(hv.data(), p.w, p.n * 4, cudaMemcpyDeviceToHost));
            uint64_t sz = p.n;
            ofs.write(reinterpret_cast<const char*>(&sz), 8);
            ofs.write(reinterpret_cast<const char*>(hv.data()), std::streamsize(sz * 4));
        }
        for (int m = 0; m < N_UP_M; ++m) {
            std::vector<float> hb(N_CL);
            CK(cudaMemcpy(hb.data(), clr[m].d_bias, N_CL * 4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(hb.data()), N_CL * 4);
        }
        for (int m = 0; m < N_UP_M; ++m) {
            std::vector<float> hb(NE_M);
            CK(cudaMemcpy(hb.data(), bm[m].d_bias, NE_M * 4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(hb.data()), NE_M * 4);
        }
        std::vector<float> hb1(N_2I), hb2(N_2I);
        CK(cudaMemcpy(hb1.data(), lo.d_b1, N_2I * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb2.data(), lo.d_b2, N_2I * 4, cudaMemcpyDeviceToHost));
        ofs.write(reinterpret_cast<const char*>(hb1.data()), N_2I * 4);
        ofs.write(reinterpret_cast<const char*>(hb2.data()), N_2I * 4);
    }
    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open t5 ckpt: " + path);
        uint32_t hdr[4]; ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != MAGIC_T5 || hdr[2] != all_p.size())
            throw std::runtime_error("t5 ckpt header mismatch");
        chunk_mode = int(hdr[3]);
        for (auto& p : all_p) {
            uint64_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), 8);
            if (sz != p.n) throw std::runtime_error("t5 ckpt size mismatch for " + p.nm);
            std::vector<float> hv(sz);
            ifs.read(reinterpret_cast<char*>(hv.data()), std::streamsize(sz * 4));
            CK(cudaMemcpy(p.w, hv.data(), sz * 4, cudaMemcpyHostToDevice));
        }
        for (int m = 0; m < N_UP_M; ++m) {
            std::vector<float> hb(N_CL); ifs.read(reinterpret_cast<char*>(hb.data()), N_CL * 4);
            CK(cudaMemcpy(clr[m].d_bias, hb.data(), N_CL * 4, cudaMemcpyHostToDevice));
        }
        for (int m = 0; m < N_UP_M; ++m) {
            std::vector<float> hb(NE_M); ifs.read(reinterpret_cast<char*>(hb.data()), NE_M * 4);
            CK(cudaMemcpy(bm[m].d_bias, hb.data(), NE_M * 4, cudaMemcpyHostToDevice));
        }
        std::vector<float> hb1(N_2I), hb2(N_2I);
        ifs.read(reinterpret_cast<char*>(hb1.data()), N_2I * 4);
        ifs.read(reinterpret_cast<char*>(hb2.data()), N_2I * 4);
        CK(cudaMemcpy(lo.d_b1, hb1.data(), N_2I * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(lo.d_b2, hb2.data(), N_2I * 4, cudaMemcpyHostToDevice));
    }
};

static void print_t5_budget() {
    uint64_t bank_B   = 3ULL * 256ULL * 405504ULL + 5ULL * 256ULL * 307200ULL;
    uint64_t emb_2p_B = uint64_t(V32) * (uint64_t(D) / 2ULL + 2ULL);
    uint64_t ro_B     = uint64_t(RO_DIM) * (uint64_t(D)/2ULL + 2ULL) + uint64_t(V32) * (uint64_t(RO_DIM)/2ULL + 2ULL)
                      + uint64_t(V32) * 64ULL + uint64_t(PQ_B)*PQ_K*PQ_SUB + PQ_B*2ULL + (uint64_t(D)+uint64_t(V32))*2ULL;
    uint64_t blk_B    = 5ULL * (3ULL*R_ATTN*(D/4+2) + D*(R_ATTN/4+2) + 2ULL*S_INTER*(D/4+2) + D*(S_INTER/4+2) + (2ULL*D + H_S3*9 + H_S3*4 + 2*H_S3)*2);
    uint64_t cl_B     = 4ULL * (uint64_t(N_CL)*(D/4+2) + N_CL*2ULL);
    uint64_t bmrtr_B  = 4ULL * (uint64_t(R_RT)*(D/4+2) + uint64_t(NE_M)*(R_RT/4+2) + (2ULL*D + NE_M)*2ULL);
    uint64_t lo_B     = uint64_t(R_PK)*(D/4+2) + 2ULL*N_2I*(R_PK2/4+2) + 2ULL*N_2I*LO_RE*(D/4+2) + uint64_t(NE_2I2I)*(LO_RE+2) + (2ULL*D + 2ULL*N_2I)*2ULL;
    uint64_t mtp_B    = uint64_t(N_MTP) * (uint64_t(MTP_R)*(D/4+2) + uint64_t(D)*(MTP_R/4+2) + D*2ULL);
    uint64_t misc_B   = 4ULL * D * 2ULL;
    uint64_t dram_up  = (405504ULL + 307200ULL + 307200ULL + 405504ULL) / 16ULL;
    uint64_t dram_lo  = 2ULL * LO_RE * (D/4 + 2) + LO_RE + 2ULL;
    uint64_t dram_ro  = 128ULL * 258ULL;
    uint64_t dram_emb = 1026ULL;
    uint64_t dram_tot = dram_up + dram_lo + dram_ro + dram_emb;
    uint64_t pkg_tot  = bank_B + emb_2p_B + ro_B + blk_B + cl_B + bmrtr_B + lo_B + mtp_B + misc_B;
    printf("--- EXACT .uorlh2 v2 SERVE BUDGET (LAW 0, ENGRAM OFF) ---\n");
    printf("  Bank (6.44B Qwen4): %llu B (%.2f MiB) | Emb 2P: %.2f MiB | Readout PQ+2P: %.2f MiB\n",
           (unsigned long long)bank_B, bank_B/1048576.0, emb_2p_B/1048576.0, ro_B/1048576.0);
    printf("  5 S3 blk: %.2f MiB | 4 Cl06: %.2f MiB | 4 BankRtr: %.2f MiB | Lo 2I2I(r4,k1): %.2f MiB | MTP-4: %.2f MiB\n",
           blk_B/1048576.0, cl_B/1048576.0, bmrtr_B/1048576.0, lo_B/1048576.0, mtp_B/1048576.0);
    printf("  Package total (excl header/tables): %llu B (%.2f MiB, %.3f GiB < 1.000 GiB)\n",
           (unsigned long long)pkg_tot, pkg_tot/1048576.0, pkg_tot/1073741824.0);
    printf("  DRAM/tok (worst-case): UpS16=%llu + Lo=%llu + PQ=%llu + Emb=%llu = %llu B (%.2f KiB/tok <= 128.00 KiB)\n",
           (unsigned long long)dram_up, (unsigned long long)dram_lo, (unsigned long long)dram_ro,
           (unsigned long long)dram_emb, (unsigned long long)dram_tot, dram_tot/1024.0);
}

// -----------------------------------------------------------------------------
// T5 Workspace + Forward / Backward
// -----------------------------------------------------------------------------
struct BankActs {
    float *x_blk_out = nullptr, *x_moe_in = nullptr, *ir_moe = nullptr, *x_moe_q = nullptr;
    float *rz = nullptr, *rl = nullptr, *sg = nullptr, *su = nullptr, *shf = nullptr, *mout = nullptr;
    int* se = nullptr; float* sw = nullptr;
};
struct LoActs {
    float *xn = nullptr, *ir = nullptr, *xnq = nullptr, *z = nullptr, *zq = nullptr;
    float *s1 = nullptr, *s2 = nullptr, *slot_w = nullptr, *hpre = nullptr, *hact = nullptr;
    float *yslot = nullptr, *out = nullptr;
    int *idx_i = nullptr, *idx_j = nullptr;
};

struct T5Workspace {
    int max_T = 0, max_Tup = 0;
    float *emb = nullptr, *h_up_pool = nullptr, *h_up_cur[N_UP_M + 1] = {}, *h_inj = nullptr;
    float *h_norm = nullptr, *ir_out = nullptr, *h_final = nullptr, *hc = nullptr, *Z = nullptr, *logits = nullptr;
    float *act_q = nullptr; // temp buffer for INT4 STE
    BlockActs ba_bot, ba_up[N_UP_M], ba_top[2];
    BankActs bma[N_UP_M];
    LoActs loa;
    MtpActs mtpa[N_MTP];
    float *d_buf0 = nullptr, *d_buf1 = nullptr, *d_buf_up = nullptr, *d_buf_cl = nullptr, *d_buf_m = nullptr;
    float *d_ao = nullptr, *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_R_hist = nullptr, *d_c_eff = nullptr;
    float *d_fh = nullptr, *d_fg = nullptr, *d_fu = nullptr;
    float *d_cl_g = nullptr, *d_cl_logits = nullptr;
    float *d_rz = nullptr, *d_rl = nullptr, *d_sw = nullptr;
    float *d_z = nullptr, *d_s1 = nullptr, *d_s2 = nullptr, *d_Z = nullptr, *d_H = nullptr, *d_Xup = nullptr;
    float *d_mtp_pre = nullptr, *d_mtp_h = nullptr, *d_mtp_b = nullptr;
    double *d_loss = nullptr, *d_ce = nullptr, *d_gnorm = nullptr, *d_mtp_loss = nullptr;

    void alloc_ba(BlockActs& b, int T) {
        CK(cudaMalloc(&b.xn, size_t(T)*D*4)); CK(cudaMalloc(&b.ir1, T*4));
        CK(cudaMalloc(&b.Q, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.K, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.V, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&b.R_hist, size_t(T)*H_S3*4*4)); CK(cudaMalloc(&b.inv_n_hist, size_t(T)*H_S3*4));
        CK(cudaMalloc(&b.Qr, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.Kr, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&b.c_eff, H_S3*9*4));
        CK(cudaMalloc(&b.qi, size_t(T)*H_S3*NB_H)); CK(cudaMalloc(&b.ki, size_t(T)*H_S3*NB_H));
        CK(cudaMalloc(&b.qg, size_t(T)*H_S3*NB_H*4)); CK(cudaMalloc(&b.kg, size_t(T)*H_S3*NB_H*4));
        CK(cudaMalloc(&b.save_s, size_t(T)*H_S3*S3_WIN*4)); CK(cudaMalloc(&b.save_w, size_t(T)*H_S3*S3_WIN*4));
        CK(cudaMalloc(&b.save_sum, size_t(T)*H_S3*4));
        CK(cudaMalloc(&b.s_hist, size_t(T)*H_S3*HD*HD*2));
        CK(cudaMalloc(&b.s3_o, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.v11_o, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&b.comb_o, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.ao, size_t(T)*D*4));
        CK(cudaMalloc(&b.x_mid, size_t(T)*D*4)); CK(cudaMalloc(&b.xn2, size_t(T)*D*4)); CK(cudaMalloc(&b.ir2, T*4));
        CK(cudaMalloc(&b.fg, size_t(T)*S_INTER*4)); CK(cudaMalloc(&b.fu, size_t(T)*S_INTER*4));
        CK(cudaMalloc(&b.fh, size_t(T)*S_INTER*4)); CK(cudaMalloc(&b.fd, size_t(T)*D*4));
        CK(cudaMalloc(&b.out, size_t(T)*D*4)); CK(cudaMalloc(&b.x_in_cl, size_t(T)*D*4));
        CK(cudaMalloc(&b.cl_logits, size_t(T)*N_CL*4)); CK(cudaMalloc(&b.cl_g, T*4));
        CK(cudaMalloc(&b.cl_f, T*4)); CK(cudaMalloc(&b.y_blk_unrot, size_t(T)*D*4));
    }
    void alloc(int T) {
        max_T = T; max_Tup = T / CHUNK_S;
        CK(cudaMalloc(&emb, size_t(T)*D*4)); CK(cudaMalloc(&h_up_pool, size_t(max_Tup)*D*4));
        for (int m = 0; m <= N_UP_M; ++m) CK(cudaMalloc(&h_up_cur[m], size_t(max_Tup)*D*4));
        CK(cudaMalloc(&h_inj, size_t(T)*D*4)); CK(cudaMalloc(&h_norm, size_t(T)*D*4));
        CK(cudaMalloc(&ir_out, T*4)); CK(cudaMalloc(&h_final, size_t(T)*D*4));
        CK(cudaMalloc(&hc, size_t(T)*D*4)); CK(cudaMalloc(&Z, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&logits, size_t(T)*V32*4));
        CK(cudaMalloc(&act_q, size_t(T)*D*4));
        alloc_ba(ba_bot, T);
        for (int m = 0; m < N_UP_M; ++m) {
            alloc_ba(ba_up[m], max_Tup);
            auto& b = bma[m];
            CK(cudaMalloc(&b.x_blk_out, size_t(max_Tup)*D*4));
            CK(cudaMalloc(&b.x_moe_in, size_t(max_Tup)*D*4));
            CK(cudaMalloc(&b.x_moe_q, size_t(max_Tup)*D*4));
            CK(cudaMalloc(&b.ir_moe, max_Tup*4));
            CK(cudaMalloc(&b.rz, size_t(max_Tup)*R_RT*4));
            CK(cudaMalloc(&b.rl, size_t(max_Tup)*NE_M*4));
            CK(cudaMalloc(&b.sg, size_t(max_Tup)*FF_Q*4));
            CK(cudaMalloc(&b.su, size_t(max_Tup)*FF_Q*4));
            CK(cudaMalloc(&b.shf, size_t(max_Tup)*FF_Q*4));
            CK(cudaMalloc(&b.mout, size_t(max_Tup)*D*4));
            CK(cudaMalloc(&b.se, max_Tup*4)); CK(cudaMalloc(&b.sw, max_Tup*4));
        }
        CK(cudaMalloc(&loa.xn, size_t(T)*D*4)); CK(cudaMalloc(&loa.ir, T*4)); CK(cudaMalloc(&loa.xnq, size_t(T)*D*4));
        CK(cudaMalloc(&loa.z, size_t(T)*R_PK*4)); CK(cudaMalloc(&loa.zq, size_t(T)*R_PK*4));
        CK(cudaMalloc(&loa.s1, size_t(T)*N_2I*4)); CK(cudaMalloc(&loa.s2, size_t(T)*N_2I*4));
        CK(cudaMalloc(&loa.slot_w, T*4)); CK(cudaMalloc(&loa.idx_i, T*4)); CK(cudaMalloc(&loa.idx_j, T*4));
        CK(cudaMalloc(&loa.hpre, size_t(T)*LO_RE*4)); CK(cudaMalloc(&loa.hact, size_t(T)*LO_RE*4));
        CK(cudaMalloc(&loa.yslot, size_t(T)*D*4)); CK(cudaMalloc(&loa.out, size_t(T)*D*4));
        for (int k = 0; k < 2; ++k) alloc_ba(ba_top[k], T);
        for (int k = 0; k < N_MTP; ++k) {
            CK(cudaMalloc(&mtpa[k].pre, size_t(T)*MTP_R*4));
            CK(cudaMalloc(&mtpa[k].h, size_t(T)*MTP_R*4));
            CK(cudaMalloc(&mtpa[k].bout, size_t(T)*D*4));
            CK(cudaMalloc(&mtpa[k].h_mtp, size_t(T)*D*4));
            CK(cudaMalloc(&mtpa[k].Z, size_t(T)*RO_DIM*4));
            CK(cudaMalloc(&mtpa[k].logits, size_t(T)*V32*4));
        }
        CK(cudaMalloc(&d_buf0, size_t(T)*D*4)); CK(cudaMalloc(&d_buf1, size_t(T)*D*4));
        CK(cudaMalloc(&d_buf_up, size_t(max_Tup)*D*4)); CK(cudaMalloc(&d_buf_cl, size_t(max_Tup)*D*4));
        CK(cudaMalloc(&d_buf_m, size_t(T)*D*4));
        CK(cudaMalloc(&d_ao, size_t(T)*D*4)); CK(cudaMalloc(&d_Q, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&d_K, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&d_V, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&d_R_hist, size_t(T)*H_S3*4*4)); CK(cudaMalloc(&d_c_eff, H_S3*9*4));
        CK(cudaMalloc(&d_fh, size_t(T)*S_INTER*4)); CK(cudaMalloc(&d_fg, size_t(T)*S_INTER*4)); CK(cudaMalloc(&d_fu, size_t(T)*S_INTER*4));
        CK(cudaMalloc(&d_cl_g, max_Tup*4)); CK(cudaMalloc(&d_cl_logits, size_t(max_Tup)*N_CL*4));
        CK(cudaMalloc(&d_rz, size_t(max_Tup)*R_RT*4)); CK(cudaMalloc(&d_rl, size_t(max_Tup)*NE_M*4));
        CK(cudaMalloc(&d_sw, size_t(T)*4));
        CK(cudaMalloc(&d_z, size_t(T)*R_PK*4)); CK(cudaMalloc(&d_s1, size_t(T)*N_2I*4)); CK(cudaMalloc(&d_s2, size_t(T)*N_2I*4));
        CK(cudaMalloc(&d_Z, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&d_H, size_t(T)*D*4)); CK(cudaMalloc(&d_Xup, size_t(max_Tup)*D*4));
        CK(cudaMalloc(&d_mtp_pre, size_t(T)*MTP_R*4)); CK(cudaMalloc(&d_mtp_h, size_t(T)*MTP_R*4)); CK(cudaMalloc(&d_mtp_b, size_t(T)*D*4));
        CK(cudaMalloc(&d_loss, 8)); CK(cudaMalloc(&d_ce, 8)); CK(cudaMalloc(&d_gnorm, 8)); CK(cudaMalloc(&d_mtp_loss, 8));
    }
};

static inline const float* maybe_qact_t5(const float* X, float* Xq, int rows, int cols, int act_qat) {
    if (act_qat == 4) { k_t5_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 7, 3.0f); return Xq; }
    if (act_qat == 5) { k_t5_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 15, 5.0f); return Xq; }
    return X;
}
static inline const float* maybe_qact_pk_t5(const float* Z, float* Zq, int N, int act_qat) {
    if (act_qat == 4) { k_t5_quant_act_split_pk<<<dim3(N, 2), 64>>>(Z, Zq, N, 7, 3.0f); return Zq; }
    if (act_qat == 5) { k_t5_quant_act_split_pk<<<dim3(N, 2), 64>>>(Z, Zq, N, 15, 5.0f); return Zq; }
    return Z;
}

static void t5_block_fwd(
    const T5Model& M, const BlockParams& bp, BlockActs& ba, float* act_q,
    const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    bool ste_1p, int l_max, int act_qat, bool freeze_discrete
) {
    k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, ba.xn, ba.ir1, T, D, RMS_EPS);
    const float* xnq = maybe_qact_t5(ba.xn, act_q, T, D, act_qat);
    gemm_f32(M.cub, xnq, M.get_w(bp.wq, ste_1p), ba.Q, T, R_ATTN, D);
    gemm_f32(M.cub, xnq, M.get_w(bp.wk, ste_1p), ba.K, T, R_ATTN, D);
    gemm_f32(M.cub, xnq, M.get_w(bp.wv, ste_1p), ba.V, T, R_ATTN, D);
    k_rotor_kuramoto_fwd<<<n_seqs, H_S3>>>(bp.omega->w, bp.kura_k->w, d_soff, d_slen, ba.R_hist, ba.inv_n_hist, n_seqs);
    size_t nb_all = size_t(T) * H_S3 * NB_H;
    k_rotor_apply_fwd<<<(nb_all + 255) / 256, 256>>>(ba.Q, ba.R_hist, ba.Qr, T);
    k_rotor_apply_fwd<<<(nb_all + 255) / 256, 256>>>(ba.K, ba.R_hist, ba.Kr, T);
    k_s3_gains_to_class<<<H_S3, 9>>>(bp.g_s3->w, ba.c_eff, l_max);
    k_encode_2i<<<(nb_all + 255) / 256, 256>>>(ba.Qr, ba.qi, ba.qg, T, R_ATTN, freeze_discrete ? 1 : 0);
    k_encode_2i<<<(nb_all + 255) / 256, 256>>>(ba.Kr, ba.ki, ba.kg, T, R_ATTN, freeze_discrete ? 1 : 0);
    k_s3_fwd<<<dim3(T, H_S3), 64>>>(ba.qi, ba.qg, ba.ki, ba.kg, ba.V, ba.c_eff, d_sid, ba.s3_o, ba.save_s, ba.save_w, ba.save_sum, T);
    k_v11f_fwd<<<dim3(n_seqs, H_S3), HD>>>(ba.Qr, ba.Kr, ba.V, bp.g_v11f->w, d_soff, d_slen, ba.v11_o, ba.s_hist, n_seqs);
    k_add<<<(size_t(T)*R_ATTN + 255)/256, 256>>>(ba.s3_o, ba.v11_o, ba.comb_o, size_t(T)*R_ATTN);
    const float* coq = maybe_qact_t5(ba.comb_o, act_q, T, R_ATTN, act_qat);
    gemm_f32(M.cub, coq, M.get_w(bp.wo, ste_1p), ba.ao, T, D, R_ATTN);
    k_add<<<(size_t(T)*D + 255)/256, 256>>>(d_in, ba.ao, ba.x_mid, size_t(T)*D);
    k_rmsnorm_fwd<<<T, 256>>>(ba.x_mid, bp.ln2->w, ba.xn2, ba.ir2, T, D, RMS_EPS);
    const float* xn2q = maybe_qact_t5(ba.xn2, act_q, T, D, act_qat);
    gemm_f32(M.cub, xn2q, M.get_w(bp.wg, ste_1p), ba.fg, T, S_INTER, D);
    gemm_f32(M.cub, xn2q, M.get_w(bp.wu, ste_1p), ba.fu, T, S_INTER, D);
    k_relu2_gate_fwd<<<(size_t(T)*S_INTER + 255)/256, 256>>>(ba.fg, ba.fu, ba.fh, size_t(T)*S_INTER);
    const float* fhq = maybe_qact_t5(ba.fh, act_q, T, S_INTER, act_qat);
    gemm_f32(M.cub, fhq, M.get_w(bp.wd, ste_1p), ba.fd, T, D, S_INTER);
    k_add<<<(size_t(T)*D + 255)/256, 256>>>(ba.x_mid, ba.fd, ba.out, size_t(T)*D);
}

static void t5_block_bwd(
    const T5Model& M, const BlockParams& bp, const BlockActs& ba, T5Workspace& W,
    const float* d_in_act, const float* d_out_g, float* d_in_g,
    int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    bool ste_1p, int l_max, float s3_sob
) {
    // STE: pass straight through act_q
    gemm_at_b_add(M.cub, d_out_g, ba.fh, bp.wd->g, T, D, S_INTER, 1.0f);
    gemm_a_b_add(M.cub, d_out_g, M.get_w(bp.wd, ste_1p), W.d_fh, T, S_INTER, D, 0.0f);
    k_relu2_gate_bwd<<<(size_t(T)*S_INTER + 255)/256, 256>>>(W.d_fh, ba.fg, ba.fu, W.d_fg, W.d_fu, size_t(T)*S_INTER);
    gemm_at_b_add(M.cub, W.d_fg, ba.xn2, bp.wg->g, T, S_INTER, D, 1.0f);
    gemm_at_b_add(M.cub, W.d_fu, ba.xn2, bp.wu->g, T, S_INTER, D, 1.0f);
    gemm_a_b_add(M.cub, W.d_fg, M.get_w(bp.wg, ste_1p), W.d_ao, T, D, S_INTER, 0.0f);
    gemm_a_b_add(M.cub, W.d_fu, M.get_w(bp.wu, ste_1p), W.d_ao, T, D, S_INTER, 1.0f);
    CK(cudaMemcpy(W.d_buf1, d_out_g, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, ba.x_mid, bp.ln2->w, ba.ir2, W.d_buf1, bp.ln2->g, T, D);

    CK(cudaMemcpy(d_in_g, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    gemm_at_b_add(M.cub, W.d_buf1, ba.comb_o, bp.wo->g, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(M.cub, W.d_buf1, M.get_w(bp.wo, ste_1p), W.d_Q, T, R_ATTN, D, 0.0f);
    CK(cudaMemcpy(W.d_ao, W.d_Q, size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(W.d_Q, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_K, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_V, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_c_eff, 0, H_S3*9*4));
    k_s3_bwd<<<dim3(T, H_S3), 64>>>(W.d_ao, ba.Qr, ba.Kr, ba.V, ba.qi, ba.qg, ba.ki, ba.kg,
                                    ba.c_eff, ba.save_s, ba.save_w, ba.save_sum, d_sid,
                                    W.d_Q, W.d_K, W.d_V, W.d_c_eff, T);
    k_s3_class_to_gains_bwd<<<H_S3, 9>>>(W.d_c_eff, bp.g_s3->w, bp.g_s3->g, l_max, s3_sob);
    k_v11f_bwd<<<dim3(n_seqs, H_S3), HD>>>(W.d_ao, ba.Qr, ba.Kr, ba.V, bp.g_v11f->w, ba.s_hist,
                                           d_soff, d_slen, W.d_Q, W.d_K, W.d_V, bp.g_v11f->g, n_seqs);
    CK(cudaMemset(W.d_R_hist, 0, size_t(T)*H_S3*4*4));
    CK(cudaMemset(W.d_fg, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_fu, 0, size_t(T)*R_ATTN*4));
    size_t nb_all = size_t(T) * H_S3 * NB_H;
    k_rotor_apply_bwd<<<(nb_all + 255) / 256, 256>>>(W.d_Q, ba.Q, ba.R_hist, W.d_fg, W.d_R_hist, T);
    k_rotor_apply_bwd<<<(nb_all + 255) / 256, 256>>>(W.d_K, ba.K, ba.R_hist, W.d_fu, W.d_R_hist, T);
    k_rotor_kuramoto_bwd<<<n_seqs, H_S3>>>(W.d_R_hist, ba.R_hist, ba.inv_n_hist, bp.omega->w, bp.kura_k->w,
                                           d_soff, d_slen, bp.omega->g, bp.kura_k->g, n_seqs);
    gemm_at_b_add(M.cub, W.d_fg, ba.xn, bp.wq->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(M.cub, W.d_fu, ba.xn, bp.wk->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(M.cub, W.d_V,  ba.xn, bp.wv->g, T, R_ATTN, D, 1.0f);
    gemm_a_b_add(M.cub, W.d_fg, M.get_w(bp.wq, ste_1p), W.d_ao, T, D, R_ATTN, 0.0f);
    gemm_a_b_add(M.cub, W.d_fu, M.get_w(bp.wk, ste_1p), W.d_ao, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(M.cub, W.d_V,  M.get_w(bp.wv, ste_1p), W.d_ao, T, D, R_ATTN, 1.0f);
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, d_in_act, bp.ln1->w, ba.ir1, d_in_g, bp.ln1->g, T, D);
}

static void t5_full_fwd(
    const T5Model& M, const T5Assets& A, T5Workspace& W, const SeqMeta& sm,
    const int* d_toks, int l_max, int act_qat, bool ste_1p,
    bool use_bank, bool use_lo, bool rec_hits, bool run_mtp,
    bool freeze_discrete = false, bool shuf_bank_eid = false
) {
    int T = sm.T, T_up = sm.T_up;
    k_embed_gather_f32<<<(size_t(T)*D + 255)/256, 256>>>(A.fa.d_emb_2p, d_toks, W.emb, T, D);
    t5_block_fwd(M, M.blk[0], W.ba_bot, W.act_q, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
                 ste_1p, l_max, act_qat, freeze_discrete);

    if (M.chunk_mode == 1) k_t5_chunk_pool_last_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_pool, T_up, D);
    else                   k_chunk_pool_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_pool, T_up, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));

    for (int m = 0; m < N_UP_M; ++m) {
        const float* hu_q = maybe_qact_t5(W.h_up_cur[m], W.act_q, T_up, D, act_qat);
        gemm_f32(M.cub, hu_q, M.get_w(M.clr[m].W_cl, ste_1p), W.ba_up[m].cl_logits, T_up, N_CL, D);
        if (rec_hits) CK(cudaMemset(M.clr[m].d_hits, 0, N_CL * 4));
        k_cl06_route_fwd<<<T_up, 1>>>(W.ba_up[m].cl_logits, M.clr[m].d_bias, W.ba_up[m].cl_f, W.ba_up[m].cl_g,
                                      rec_hits ? M.clr[m].d_hits : nullptr, T_up, freeze_discrete ? 1 : 0);
        k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].cl_f, W.ba_up[m].x_in_cl, T_up, D, 0);
        t5_block_fwd(M, M.blk[1 + (m & 1)], W.ba_up[m], W.act_q, W.ba_up[m].x_in_cl, T_up,
                     sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, act_qat, freeze_discrete);
        k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_up[m].out, W.ba_up[m].cl_f, W.ba_up[m].y_blk_unrot, T_up, D, 1);
        k_cl06_blend_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.bma[m].x_blk_out, T_up, D);

        if (use_bank) {
            int la = 2 * m, lb = 2 * m + 1;
            auto& b = W.bma[m];
            k_rmsnorm_fwd<<<T_up, 256>>>(b.x_blk_out, M.bm[m].ln_moe->w, b.x_moe_in, b.ir_moe, T_up, D, RMS_EPS);
            const float* xmq = maybe_qact_t5(b.x_moe_in, b.x_moe_q, T_up, D, act_qat);
            gemm_f32(M.cub, xmq, M.get_w(M.bm[m].Pr, ste_1p), b.rz, T_up, R_RT, D);
            gemm_f32(M.cub, b.rz, M.get_w(M.bm[m].Wr, ste_1p), b.rl, T_up, NE_M, R_RT);
            k_t5_add_bias_rows<<<(size_t(T_up)*NE_M + 255)/256, 256>>>(b.rl, M.bm[m].b_rtr->w, T_up, NE_M);
            if (rec_hits) CK(cudaMemset(M.bm[m].d_hits, 0, NE_M * 4));
            k_t5_bank_router_top1_fwd<<<T_up, 1>>>(b.rl, M.bm[m].d_bias, b.se, b.sw,
                                                   rec_hits ? M.bm[m].d_hits : nullptr, T_up, NE_M,
                                                   freeze_discrete ? 1 : 0, shuf_bank_eid ? 1 : 0);
            k_t5_native_moe_fwd<<<T_up, 256>>>(
                A.d_layer[la], int(A.bh.kinds[la]), A.bh.exp_strides[la], A.bh.gate_strides[la],
                A.d_layer[lb], int(A.bh.kinds[lb]), A.bh.exp_strides[lb], A.bh.gate_strides[lb],
                b.x_moe_in, b.se, b.sw, A.d_s512, A.d_s2048,
                b.sg, b.su, b.shf, b.mout, T_up);
            k_t5_rms_gate_add_fwd<<<T_up, 256>>>(b.x_blk_out, b.mout, M.bm[m].alpha_up->w, b.ir_moe, W.h_up_cur[m + 1], T_up, D);
        } else {
            CK(cudaMemcpy(W.h_up_cur[m + 1], W.bma[m].x_blk_out, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
    }

    k_causal_inject_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    t5_block_fwd(M, M.blk[3], W.ba_top[0], W.act_q, W.h_inj, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
                 ste_1p, l_max, act_qat, freeze_discrete);

    const float* top1_in = W.ba_top[0].out;
    if (use_lo) {
        k_rmsnorm_fwd<<<T, 256>>>(W.ba_top[0].out, M.lo.ln->w, W.loa.xn, W.loa.ir, T, D, RMS_EPS);
        const float* lxq = maybe_qact_t5(W.loa.xn, W.loa.xnq, T, D, act_qat);
        gemm_f32(M.cub, lxq, M.get_w(M.lo.P, ste_1p), W.loa.z, T, R_PK, D);
        const float* lzq = maybe_qact_pk_t5(W.loa.z, W.loa.zq, T, act_qat);
        gemm_strided_split_pk(M.cub, lzq, M.get_w(M.lo.K1, ste_1p), M.get_w(M.lo.K2, ste_1p), W.loa.s1, W.loa.s2, T);
        if (rec_hits) { CK(cudaMemset(M.lo.d_h1, 0, N_2I*4)); CK(cudaMemset(M.lo.d_h2, 0, N_2I*4)); }
        k_t5_lo_route_fwd<<<T, 1>>>(W.loa.s1, W.loa.s2, M.lo.d_b1, M.lo.d_b2, W.loa.idx_i, W.loa.idx_j, W.loa.slot_w,
                                    rec_hits ? M.lo.d_h1 : nullptr, rec_hits ? M.lo.d_h2 : nullptr, T, freeze_discrete ? 1 : 0);
        k_t5_lo_moe_fwd<<<T, 256>>>(W.loa.xn, M.get_w(M.lo.U, ste_1p), M.get_w(M.lo.V, ste_1p), M.lo.alpha->w,
                                    W.loa.idx_i, W.loa.idx_j, W.loa.slot_w, W.loa.hpre, W.loa.hact, W.loa.yslot, T);
        k_t5_gate_add_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.ba_top[0].out, W.loa.yslot, M.lo.gate_sc->w, W.loa.out, T, D);
        top1_in = W.loa.out;
    }

    t5_block_fwd(M, M.blk[4], W.ba_top[1], W.act_q, top1_in, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
                 ste_1p, l_max, act_qat, freeze_discrete);
    k_rmsnorm_fwd<<<T, 256>>>(W.ba_top[1].out, M.ln_out->w, W.h_norm, W.ir_out, T, D, RMS_EPS);
    k_affine_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, T, D);

    // Locked frozen TG0-A3 readout
    k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.h_final, A.fa.d_hbar, W.hc, T, D);
    const float* hcq = maybe_qact_t5(W.hc, W.act_q, T, D, act_qat);
    gemm_f32(M.cub, hcq, A.fa.d_P_ro_2p, W.Z, T, RO_DIM, D);
    const float* zq = maybe_qact_t5(W.Z, W.act_q, T, RO_DIM, act_qat);
    gemm_f32(M.cub, zq, A.fa.d_W_ro_2p, W.logits, T, V32, RO_DIM);
    k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.logits, A.fa.d_bvocab, T, V32);

    if (run_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            gemm_f32(M.cub, W.h_norm, M.get_w(M.mtp[k].A, ste_1p), W.mtpa[k].pre, T, MTP_R, D);
            k_relu2_fwd<<<(size_t(T)*MTP_R + 255)/256, 256>>>(W.mtpa[k].pre, W.mtpa[k].h, size_t(T)*MTP_R);
            gemm_f32(M.cub, W.mtpa[k].h, M.get_w(M.mtp[k].B, ste_1p), W.mtpa[k].bout, T, D, MTP_R);
            k_mtp_res_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.h_final, W.mtpa[k].bout, M.mtp[k].sc->w, W.mtpa[k].h_mtp, T, D);
            k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.mtpa[k].h_mtp, A.fa.d_hbar, W.hc, T, D);
            gemm_f32(M.cub, W.hc, A.fa.d_P_ro_2p, W.mtpa[k].Z, T, RO_DIM, D);
            gemm_f32(M.cub, W.mtpa[k].Z, A.fa.d_W_ro_2p, W.mtpa[k].logits, T, V32, RO_DIM);
            k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.mtpa[k].logits, A.fa.d_bvocab, T, V32);
        }
    }
}

static void t5_full_bwd(
    const T5Model& M, const T5Assets& A, T5Workspace& W, const SeqMeta& sm,
    int l_max, float s3_sob, bool ste_1p, bool use_bank, bool use_lo, bool run_mtp
) {
    int T = sm.T, T_up = sm.T_up;
    gemm_a_b_add(M.cub, W.logits, A.fa.d_W_ro_2p, W.d_Z, T, RO_DIM, V32, 0.0f);
    gemm_a_b_add(M.cub, W.d_Z,    A.fa.d_P_ro_2p, W.d_H, T, D, RO_DIM, 0.0f);
    CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
    if (run_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            gemm_a_b_add(M.cub, W.mtpa[k].logits, A.fa.d_W_ro_2p, W.d_Z, T, RO_DIM, V32, 0.0f);
            gemm_a_b_add(M.cub, W.d_Z, A.fa.d_P_ro_2p, W.d_buf1, T, D, RO_DIM, 0.0f);
            k_mtp_res_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_buf1, W.mtpa[k].bout, M.mtp[k].sc->w, W.d_H, W.d_mtp_b, M.mtp[k].sc->g, T, D);
            gemm_at_b_add(M.cub, W.d_mtp_b, W.mtpa[k].h, M.mtp[k].B->g, T, D, MTP_R, 1.0f);
            gemm_a_b_add(M.cub, W.d_mtp_b, M.get_w(M.mtp[k].B, ste_1p), W.d_mtp_h, T, MTP_R, D, 0.0f);
            k_relu2_bwd<<<(size_t(T)*MTP_R + 255)/256, 256>>>(W.d_mtp_h, W.mtpa[k].pre, W.d_mtp_pre, size_t(T)*MTP_R);
            gemm_at_b_add(M.cub, W.d_mtp_pre, W.h_norm, M.mtp[k].A->g, T, MTP_R, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_mtp_pre, M.get_w(M.mtp[k].A, ste_1p), W.d_buf0, T, D, MTP_R, 1.0f);
        }
    }
    k_affine_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, W.h_norm, M.sc_out->w, W.d_buf1, M.sc_out->g, M.b_out->g, T, D);
    tg1::k_add_inplace<<<(size_t(T)*D + 255)/256, 256>>>(W.d_buf0, W.d_buf1, size_t(T)*D);
    CK(cudaMemset(W.d_buf1, 0, size_t(T)*D*4));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_buf0, W.ba_top[1].out, M.ln_out->w, W.ir_out, W.d_buf1, M.ln_out->g, T, D);
    CK(cudaMemcpy(W.d_H, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));

    const float* top1_in = use_lo ? W.loa.out : W.ba_top[0].out;
    t5_block_bwd(M, M.blk[4], W.ba_top[1], W, top1_in, W.d_H, W.d_buf0,
                 T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, s3_sob);

    float* d_top0_out = W.d_buf0;
    if (use_lo) {
        CK(cudaMemset(W.d_buf1, 0, size_t(T)*D*4));
        k_t5_gate_add_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_buf0, W.loa.yslot, M.lo.gate_sc->w, W.d_buf1, W.d_buf_m, M.lo.gate_sc->g, T, D);
        // Reuse d_buf0 as dX_n accumulator (zeroed first!)
        CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
        k_t5_lo_moe_bwd<<<T, 256>>>(W.d_buf_m, W.loa.xn, M.get_w(M.lo.U, ste_1p), M.get_w(M.lo.V, ste_1p), M.lo.alpha->w,
                                    W.loa.idx_i, W.loa.idx_j, W.loa.slot_w, W.loa.hpre, W.loa.hact,
                                    W.d_buf0, M.lo.U->g, M.lo.V->g, M.lo.alpha->g, W.d_sw, T);
        CK(cudaMemset(W.d_s1, 0, size_t(T)*N_2I*4));
        CK(cudaMemset(W.d_s2, 0, size_t(T)*N_2I*4));
        k_t5_lo_route_bwd<<<T, 1>>>(W.d_sw, W.loa.slot_w, W.loa.idx_i, W.loa.idx_j, W.d_s1, W.d_s2, T);
        gemm_pk_bwd_k(M.cub, W.d_s1, W.d_s2, W.loa.z, M.lo.K1->g, M.lo.K2->g, T);
        gemm_pk_bwd_z(M.cub, W.d_s1, W.d_s2, M.get_w(M.lo.K1, ste_1p), M.get_w(M.lo.K2, ste_1p), W.d_z, T);
        gemm_at_b_add(M.cub, W.d_z, W.loa.xn, M.lo.P->g, T, R_PK, D, 1.0f);
        gemm_a_b_add(M.cub, W.d_z, M.get_w(M.lo.P, ste_1p), W.d_buf0, T, D, R_PK, 1.0f);
        k_rmsnorm_bwd<<<T, 256>>>(W.d_buf0, W.ba_top[0].out, M.lo.ln->w, W.loa.ir, W.d_buf1, M.lo.ln->g, T, D);
        d_top0_out = W.d_buf1;
    }

    CK(cudaMemcpy(W.d_H, d_top0_out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    t5_block_bwd(M, M.blk[3], W.ba_top[0], W, W.h_inj, W.d_H, W.d_buf0,
                 T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, s3_sob);

    CK(cudaMemset(W.d_Xup, 0, size_t(T_up)*D*4));
    CK(cudaMemset(W.d_buf_m, 0, size_t(T)*D*4));
    k_causal_inject_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_buf0, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.d_buf_m, W.d_Xup, M.w_up_inj->g, T, D);

    for (int m = N_UP_M - 1; m >= 0; --m) {
        if (use_bank) {
            int la = 2 * m, lb = 2 * m + 1;
            auto& b = W.bma[m];
            CK(cudaMemset(W.d_buf_up, 0, size_t(T_up)*D*4));
            k_t5_rms_gate_add_bwd<<<T_up, 256>>>(W.d_Xup, b.x_blk_out, b.mout, M.bm[m].alpha_up->w, b.ir_moe, W.d_buf_up, W.d_ao, M.bm[m].alpha_up->g, T_up, D);
            CK(cudaMemset(W.d_buf_cl, 0, size_t(T_up)*D*4));
            k_t5_native_moe_bwd<<<T_up, 256>>>(
                A.d_layer[la], int(A.bh.kinds[la]), A.bh.exp_strides[la], A.bh.gate_strides[la],
                A.d_layer[lb], int(A.bh.kinds[lb]), A.bh.exp_strides[lb], A.bh.gate_strides[lb],
                W.d_ao, b.se, b.sw, A.d_s512, A.d_s2048,
                b.sg, b.su, b.shf, W.d_buf_cl, W.d_sw, T_up);
            CK(cudaMemset(W.d_rl, 0, size_t(T_up)*NE_M*4));
            k_t5_bank_router_top1_bwd<<<T_up, 1>>>(W.d_sw, b.sw, b.se, W.d_rl, T_up, NE_M);
            k_t5_add_bias_bwd<<<(NE_M + 255)/256, 256>>>(W.d_rl, M.bm[m].b_rtr->g, T_up, NE_M);
            gemm_at_b_add(M.cub, W.d_rl, b.rz, M.bm[m].Wr->g, T_up, NE_M, R_RT, 1.0f);
            gemm_a_b_add(M.cub, W.d_rl, M.get_w(M.bm[m].Wr, ste_1p), W.d_rz, T_up, R_RT, NE_M, 0.0f);
            gemm_at_b_add(M.cub, W.d_rz, b.x_moe_in, M.bm[m].Pr->g, T_up, R_RT, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_rz, M.get_w(M.bm[m].Pr, ste_1p), W.d_buf_cl, T_up, D, R_RT, 1.0f);
            k_rmsnorm_bwd<<<T_up, 256>>>(W.d_buf_cl, b.x_blk_out, M.bm[m].ln_moe->w, b.ir_moe, W.d_buf_up, M.bm[m].ln_moe->g, T_up, D);
        } else {
            CK(cudaMemcpy(W.d_buf_up, W.d_Xup, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
        k_cl06_blend_bwd<<<T_up, 256>>>(W.d_buf_up, W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g,
                                        W.d_Xup, W.d_buf_cl, W.d_cl_g, T_up, D);
        CK(cudaMemset(W.d_cl_logits, 0, size_t(T_up)*N_CL*4));
        k_cl06_route_bwd<<<T_up, 1>>>(W.d_cl_g, W.ba_up[m].cl_g, W.ba_up[m].cl_f, W.d_cl_logits, T_up);
        gemm_at_b_add(M.cub, W.d_cl_logits, W.h_up_cur[m], M.clr[m].W_cl->g, T_up, N_CL, D, 1.0f);
        gemm_a_b_add(M.cub, W.d_cl_logits, M.get_w(M.clr[m].W_cl, ste_1p), W.d_Xup, T_up, D, N_CL, 1.0f);
        k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 0);
        t5_block_bwd(M, M.blk[1 + (m & 1)], W.ba_up[m], W, W.ba_up[m].x_in_cl, W.d_buf_up, W.d_buf_cl,
                     T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, s3_sob);
        k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 1);
        tg1::k_add_inplace<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_Xup, W.d_buf_up, size_t(T_up)*D);
    }

    if (M.chunk_mode == 1) k_t5_chunk_pool_last_bwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_Xup, W.d_buf_m, T_up, D);
    else                   k_chunk_pool_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_Xup, W.d_buf_m, T_up, D);
    t5_block_bwd(M, M.blk[0], W.ba_bot, W, W.emb, W.d_buf_m, W.d_buf0,
                 T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, s3_sob);
}

// -----------------------------------------------------------------------------
// Clean Stage 1 Mode 1: --mode chunk-oracle
// -----------------------------------------------------------------------------
static int run_chunk_oracle(const std::string& model_dir, const std::string& data_path,
                            const std::string& bank_path, const std::string& ro_path) {
    printf("=== T5 STAGE 1: CHUNK-ORACLE (S=16 mean vs last vs token) + PURE-INT MOE SELF-CHECK ===\n");
    T5Assets A; A.load(bank_path, ro_path, true);

    // 1. Exact pure-integer k_int_native_moe_fwd check: GPU int == CPU int (0 diffs!) & cos vs FP32 > 0.995
    for (int si : {0, 1}) {
        int kind = int(A.bh.kinds[si]);
        uint64_t estr = A.bh.exp_strides[si], gstr = A.bh.gate_strides[si];
        uint64_t rng = 0x75A1B2C3ULL + uint64_t(si);
        std::vector<int32_t> x_q12(D);
        std::vector<float> x_f32(D);
        for (int i = 0; i < D; ++i) {
            int32_t v = int32_t(int64_t(splitmix64(rng) & 0x3FFFu) - 8192); // ~[-2, 2] in Q12
            x_q12[i] = v;
            x_f32[i] = float(v) / 4096.0f;
        }
        std::vector<int32_t> y_cpu(D), y_gpu(D);
        cpu_int_native_moe_one(A.h_layer_host[si].data(), kind, estr, gstr, 0, x_q12.data(),
                               A.h_e8, A.h_rm8, A.h_t1, A.h_sig_lut.data(),
                               A.h_s512_i8.data(), A.h_s2048_i8.data(), y_cpu.data());
        int32_t *d_xq, *d_yq; float *d_xf, *d_yf, *d_sw; int* d_se;
        CK(cudaMalloc(&d_xq, D*4)); CK(cudaMemcpy(d_xq, x_q12.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_yq, D*4));
        k_int_native_moe_fwd_check<<<1, 256>>>(A.d_layer[si], kind, estr, gstr, d_xq, 0,
                                               A.d_sig_lut, A.d_s512_i8, A.d_s2048_i8, d_yq);
        CK(cudaMemcpy(y_gpu.data(), d_yq, D*4, cudaMemcpyDeviceToHost));
        int bit_mism = 0;
        for (int i = 0; i < D; ++i) if (y_cpu[i] != y_gpu[i]) bit_mism++;

        CK(cudaMalloc(&d_xf, D*4)); CK(cudaMemcpy(d_xf, x_f32.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_yf, D*4));
        CK(cudaMalloc(&d_se, 4)); CK(cudaMemset(d_se, 0, 4));
        float one = 1.0f; CK(cudaMalloc(&d_sw, 4)); CK(cudaMemcpy(d_sw, &one, 4, cudaMemcpyHostToDevice));
        k_t5_native_moe_fwd<<<1, 256>>>(A.d_layer[si], kind, estr, gstr, A.d_layer[si], kind, estr, gstr,
                                        d_xf, d_se, d_sw, A.d_s512, A.d_s2048, nullptr, nullptr, nullptr, d_yf, 1);
        std::vector<float> y_fp(D);
        CK(cudaMemcpy(y_fp.data(), d_yf, D*4, cudaMemcpyDeviceToHost));
        double dot = 0, n1 = 0, n2 = 0;
        for (int i = 0; i < D; ++i) {
            double a = double(y_gpu[i]) / 4096.0, b = double(y_fp[i]);
            dot += a * b; n1 += a * a; n2 += b * b;
        }
        double cos = dot / std::max(1e-30, std::sqrt(n1 * n2));
        printf("[INT-CHECK] L%02d E0 (%s): GPU_int==CPU_int mismatches=%d/2048 | cos(int,fp32)=%.6f | norm_int=%.4f norm_fp=%.4f\n",
               BANK_LAYERS[si], kind == KIND_E8_240_G512 ? "E8  " : "BW16", bit_mism, cos, std::sqrt(n1), std::sqrt(n2));
        cudaFree(d_xq); cudaFree(d_yq); cudaFree(d_xf); cudaFree(d_yf); cudaFree(d_se); cudaFree(d_sw);
        if (bit_mism != 0 || cos < 0.995) {
            fprintf(stderr, "FATAL: pure-integer native MoE self-check FAILED on L%02d!\n", BANK_LAYERS[si]);
            return 2;
        }
    }

    // 2. Capture val_seqs post-hc_ffn_norm X and Y_moe across all 8 TG0-B2 v2 layers
    auto val_seqs = load_val_seqs(data_path);
    printf("[capture val] seqs=%zu\n", val_seqs.size());
    QatModel QM; QM.load(model_dir);
    struct Cap { std::vector<std::vector<float>> X, Y; }; // [seq][t*D]
    std::vector<Cap> caps(N_BANK_L);
    for (int si = 0; si < N_BANK_L; ++si) { caps[si].X.resize(val_seqs.size()); caps[si].Y.resize(val_seqs.size()); }

    constexpr int MS = 512;
    int* d_toks; float *d_res,*d_xn,*d_ir,*d_li,*d_lo,*d_inj,*d_gate,*d_cur,*d_cur_h;
    float *d_qkvz,*d_ba,*d_ps,*d_qkvs,*d_qn,*d_kn,*d_l2ir,*d_ao,*d_ri,*d_bo;
    float *d_qfull,*d_kcur,*d_vcur,*d_qu,*d_qw; uint8_t *d_qi,*d_ki; float *d_qg,*d_kg;
    float *d_rl,*d_sw,*d_eg,*d_eu,*d_eh,*d_eh_f,*d_ed,*d_moe,*d_moe_h;
    float *d_sg,*d_su,*d_sh,*d_sd,*d_sdot,*d_ssig;
    float *d_ple_emb,*d_ple_k,*d_ple_v,*d_ple_kn,*d_ple_qn,*d_ple_g,*d_ple_ng,*d_ple_sd,*d_ple_sg,*d_ple_ps;
    int *d_st,*d_se,*d_perm,*d_active_exp; __half *d_wg,*d_wu,*d_wd,*d_xp,*d_x16; float* d_yp;
    CK(cudaMalloc(&d_toks, MS*4)); CK(cudaMalloc(&d_res, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_xn, size_t(MS)*HC_DIM*4));
    CK(cudaMalloc(&d_ir, size_t(MS)*HC_MULT*4)); CK(cudaMalloc(&d_li, size_t(MS)*(HC_LR+HC_MULT)*4));
    CK(cudaMalloc(&d_lo, size_t(MS)*HC_LR*4)); CK(cudaMalloc(&d_inj, size_t(MS)*HC_MULT*4));
    CK(cudaMalloc(&d_gate, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_cur, size_t(MS)*D*4));
    CK(cudaMalloc(&d_cur_h, size_t(MS)*D*4)); CK(cudaMalloc(&d_x16, size_t(MS)*16384*2));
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
    std::vector<int> h_se, h_perm; int h_off[257] = {}, h_active[256] = {};

    for (size_t qi = 0; qi < val_seqs.size(); ++qi) {
        int S = int(val_seqs[qi].size()), T = S, np = S - 1;
        if (np <= 0) continue;
        CK(cudaMemcpy(d_toks, val_seqs[qi].data(), size_t(T)*4, cudaMemcpyHostToDevice));
        k_decode_emb_tokens<<<T, 256>>>(QM.d_emb_bytes, QM.emb_hot_rows, d_toks, T, D, d_cur);
        k_replicate_hc<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_cur, d_res, T, D, HC_MULT);
        std::vector<float> ple_h; QM.decode_ple_batch(val_seqs[qi].data(), S, ple_h);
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
            for (int si = 0; si < N_BANK_L; ++si) if (il == BANK_LAYERS[si]) {
                k_fwht_batch<<<np, 256, D*4>>>(d_moe, QM.d_s2048, d_moe_h, np, D, 1);
                caps[si].X[qi].resize(size_t(np)*D); caps[si].Y[qi].resize(size_t(np)*D);
                CK(cudaMemcpy(caps[si].X[qi].data(), d_cur_h, size_t(np)*D*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(caps[si].Y[qi].data(), d_moe_h, size_t(np)*D*4, cudaMemcpyDeviceToHost));
            }
            gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_shexp.weight").w, d_sg, T, FF_SHEXP, D);
            gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_up_shexp.weight").w, d_su, T, FF_SHEXP, D);
            k_swiglu_fwd<<<(T*FF_SHEXP+255)/256, 256>>>(d_sg, d_su, d_sh, T*FF_SHEXP);
            gemm_f32(QM.cub, d_sh, QM.P(p+"ffn_down_shexp.weight").w, d_sd, T, D, FF_SHEXP);
            gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_inp_shexp.weight").w, d_sdot, T, 1, D);
            k_shexp_gate_add_fwd<<<(T*D+255)/256, 256>>>(d_sd, d_sdot, d_moe, d_ssig, T, D);
            k_hc_combine_fwd<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_moe, d_inj, T, D, HC_MULT);
        }
    }

    // 3. Score TG0-B2 v2 top-1 (with opt_a) on token-rate vs S=16 mean vs S=16 last!
    __half* d_r16; float *d_rf, *d_xc, *d_yc, *d_lgt, *d_sw1; int* d_se1;
    CK(cudaMalloc(&d_r16, size_t(NE_L)*D*2));
    CK(cudaMalloc(&d_rf, size_t(NE_L)*D*4));
    CK(cudaMalloc(&d_xc, size_t(512)*D*4));
    CK(cudaMalloc(&d_yc, size_t(512)*D*4));
    CK(cudaMalloc(&d_lgt, size_t(512)*NE_L*4));
    CK(cudaMalloc(&d_se1, 512*4)); CK(cudaMalloc(&d_sw1, 512*4));

    auto eval_mode = [&](int si, int mode, double& out_cos, double& out_r2a, double& out_opta) {
        CK(cudaMemcpy(d_r16, A.h_routers_f16.data() + size_t(si)*NE_L*D, size_t(NE_L)*D*2, cudaMemcpyHostToDevice));
        tg1::k_f16_to_f32<<<(size_t(NE_L)*D+255)/256, 256>>>(d_r16, d_rf, size_t(NE_L)*D);
        double dot = 0, pp = 0, yy = 0, ysum = 0; int ntot = 0;
        for (size_t qi = 0; qi < val_seqs.size(); ++qi) {
            int T = int(caps[si].X[qi].size()) / D;
            if (T < CHUNK_S) continue;
            const auto& Xs = caps[si].X[qi];
            const auto& Ys = caps[si].Y[qi];
            int N = (mode == 0) ? T : (T / CHUNK_S);
            std::vector<float> Xm(size_t(N)*D, 0.0f), Ym(size_t(N)*D, 0.0f);
            if (mode == 0) { Xm = Xs; Ym = Ys; }
            else if (mode == 1) { // mean
                for (int c = 0; c < N; ++c)
                    for (int s = 0; s < CHUNK_S; ++s)
                        for (int d = 0; d < D; ++d) {
                            Xm[size_t(c)*D+d] += Xs[size_t(c*CHUNK_S+s)*D+d] * (1.0f/CHUNK_S);
                            Ym[size_t(c)*D+d] += Ys[size_t(c*CHUNK_S+s)*D+d] * (1.0f/CHUNK_S);
                        }
            } else { // last
                for (int c = 0; c < N; ++c)
                    for (int d = 0; d < D; ++d) {
                        Xm[size_t(c)*D+d] = Xs[size_t(c*CHUNK_S+(CHUNK_S-1))*D+d];
                        Ym[size_t(c)*D+d] = Ys[size_t(c*CHUNK_S+(CHUNK_S-1))*D+d];
                    }
            }
            CK(cudaMemcpy(d_xc, Xm.data(), size_t(N)*D*4, cudaMemcpyHostToDevice));
            gemm_f32(QM.cub, d_xc, d_rf, d_lgt, N, NE_L, D);
            std::vector<float> hl(size_t(N)*NE_L);
            CK(cudaMemcpy(hl.data(), d_lgt, size_t(N)*NE_L*4, cudaMemcpyDeviceToHost));
            std::vector<int> hse(N); std::vector<float> hsw(N, 1.0f);
            for (int r = 0; r < N; ++r) {
                int be = 0; float bs = -1e30f;
                for (int e = 0; e < NE_L; ++e) if (hl[size_t(r)*NE_L+e] > bs) { bs = hl[size_t(r)*NE_L+e]; be = e; }
                hse[r] = be;
            }
            CK(cudaMemcpy(d_se1, hse.data(), N*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_sw1, hsw.data(), N*4, cudaMemcpyHostToDevice));
            int kind = int(A.bh.kinds[si]);
            k_t5_native_moe_fwd<<<N, 256>>>(A.d_layer[si], kind, A.bh.exp_strides[si], A.bh.gate_strides[si],
                                            A.d_layer[si], kind, A.bh.exp_strides[si], A.bh.gate_strides[si],
                                            d_xc, d_se1, d_sw1, A.d_s512, A.d_s2048, nullptr, nullptr, nullptr, d_yc, N);
            std::vector<float> hy(size_t(N)*D);
            CK(cudaMemcpy(hy.data(), d_yc, size_t(N)*D*4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hy.size(); ++i) {
                double p = hy[i], y = Ym[i];
                dot += p * y; pp += p * p; yy += y * y; ysum += y;
            }
            ntot += N * D;
        }
        double ym = ysum / std::max(1, ntot);
        double var_y = std::max(1e-30, yy - ntot * ym * ym);
        out_cos = dot / std::max(1e-30, std::sqrt(pp * yy));
        out_opta = dot / std::max(1e-30, pp);
        double mse_a = (yy - 2.0 * out_opta * dot + out_opta * out_opta * pp) / std::max(1, ntot);
        out_r2a = 1.0 - (mse_a * ntot) / var_y;
    };

    printf("\nLayer Fmt  | Tok top-1 (cos/R2a/a)     | S=16 MEAN (cos/R2a/a)     | S=16 LAST (cos/R2a/a)\n");
    printf("-------------------------------------------------------------------------------------------------\n");
    double avg_mean = 0, avg_last = 0, avg_tok = 0;
    for (int si = 0; si < N_BANK_L; ++si) {
        double ct, rt, at, cm, rm, am, cl, rl, al;
        eval_mode(si, 0, ct, rt, at);
        eval_mode(si, 1, cm, rm, am);
        eval_mode(si, 2, cl, rl, al);
        avg_tok += rt / N_BANK_L; avg_mean += rm / N_BANK_L; avg_last += rl / N_BANK_L;
        printf("L%02d   %s | %+.4f / %+.4f / %.3f | %+.4f / %+.4f / %.3f | %+.4f / %+.4f / %.3f\n",
               BANK_LAYERS[si], A.bh.kinds[si] == KIND_E8_240_G512 ? "E8  " : "BW16",
               ct, rt, at, cm, rm, am, cl, rl, al);
    }
    printf("AVG R2a    | %+.4f                    | %+.4f                    | %+.4f\n", avg_tok, avg_mean, avg_last);
    printf("WINNER_CHUNK_MODE=%s\n", (avg_last >= avg_mean) ? "last" : "mean");
    printf("=== T5_CHUNK_ORACLE_DONE ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Stage 1 Mode 2: --mode gradcheck (Central-FD across ALL T5 components)
// -----------------------------------------------------------------------------
static int run_gradcheck(const std::string& bank_path, const std::string& ro_path, int act_qat, int chunk_mode = 0) {
    printf("=== T5 CENTRAL-FD GRADCHECK (act_qat=%d, chunk_mode=%s, freeze_discrete=true) ===\n",
           act_qat, chunk_mode == 1 ? "last" : "mean");
    T5Assets A; A.load(bank_path, ro_path, false);
    T5Model M; M.init(); M.chunk_mode = chunk_mode;
    CB(cublasSetMathMode(M.cub, CUBLAS_DEFAULT_MATH));
    const int T = 32; // 2 chunks of 16 -> exercises causal c-1 injection & Stage 3B!
    T5Workspace W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, 1); sm.upload({0}, {T}, T);

    std::vector<int> h_toks(T), h_tgt(T), h_val(T, 1);
    uint64_t rng = 0xCAFE5511ULL;
    for (int i = 0; i < T; ++i) { h_toks[i] = int(splitmix64(rng) % 1000); h_tgt[i] = int(splitmix64(rng) % 1000); }
    h_val[T - 1] = 0;
    int *d_toks, *d_tgt, *d_val;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMemcpy(d_toks, h_toks.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tgt, T*4));  CK(cudaMemcpy(d_tgt, h_tgt.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_val, T*4));  CK(cudaMemcpy(d_val, h_val.data(), T*4, cudaMemcpyHostToDevice));
    float inv_nv = 1.0f / float(T - 1);

    auto eval_loss = [&](bool do_bwd, bool freeze_disc) -> double {
        t5_full_fwd(M, A, W, sm, d_toks, 8, act_qat, false, true, true, false, true, freeze_disc, false);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_ce_only_bwd<<<T, 256>>>(W.logits, d_tgt, d_val, inv_nv, W.d_loss, T);
        for (int k = 0; k < N_MTP; ++k) {
            k_ce_only_bwd<<<T, 256>>>(W.mtpa[k].logits, d_tgt, d_val, 0.05f * inv_nv, W.d_loss, T);
        }
        double loss = 0.0; CK(cudaMemcpy(&loss, W.d_loss, 8, cudaMemcpyDeviceToHost));
        if (do_bwd) {
            M.zero_grads();
            t5_full_bwd(M, A, W, sm, 8, 0.0f, false, true, true, true);
        }
        return loss;
    };

    // Warm pass locks discrete routes/2I/Cl06 choices
    (void)eval_loss(false, false);
    double base_l = eval_loss(true, true);
    printf("[base] loss=%.6f\n", base_l);

    std::vector<const ParamT*> checks = {
        M.blk[0].ln1, M.blk[0].wq, M.blk[0].wk, M.blk[0].wv, M.blk[0].wo,
        M.blk[0].g_s3, M.blk[0].omega, M.blk[0].kura_k, M.blk[0].g_v11f,
        M.blk[0].ln2, M.blk[0].wg, M.blk[0].wu, M.blk[0].wd,
        M.clr[0].W_cl,
        M.bm[0].ln_moe, M.bm[0].Pr, M.bm[0].Wr, M.bm[0].b_rtr, M.bm[0].alpha_up,
        M.bm[3].ln_moe, M.bm[3].alpha_up,
        M.lo.ln, M.lo.P, M.lo.K1, M.lo.K2, M.lo.U, M.lo.V, M.lo.alpha, M.lo.gate_sc,
        M.mtp[0].A, M.mtp[0].B, M.mtp[0].sc,
        M.w_up_inj, M.ln_out, M.sc_out, M.b_out
    };
    int n_pass = 0, n_tot = 0;
    const float eps = 5e-3f;
    for (const ParamT* p : checks) {
        size_t idx = splitmix64(rng) % p->n;
        float g_ana = 0.0f, w0 = 0.0f;
        CK(cudaMemcpy(&g_ana, p->g + idx, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&w0, p->w + idx, 4, cudaMemcpyDeviceToHost));
        // Try up to 4 indices if grad happens to be zero (e.g., ReLU2 or unselected expert row)
        if (std::fabs(g_ana) < 1e-9f) {
            std::vector<float> hg(p->n); CK(cudaMemcpy(hg.data(), p->g, p->n * 4, cudaMemcpyDeviceToHost));
            double best = 0;
            for (size_t i = 0; i < p->n; ++i) if (std::fabs(hg[i]) > best) { best = std::fabs(hg[i]); idx = i; }
            g_ana = hg[idx];
            CK(cudaMemcpy(&w0, p->w + idx, 4, cudaMemcpyDeviceToHost));
        }
        float wp = w0 + eps, wm = w0 - eps;
        CK(cudaMemcpy(p->w + idx, &wp, 4, cudaMemcpyHostToDevice));
        double lp = eval_loss(false, true);
        CK(cudaMemcpy(p->w + idx, &wm, 4, cudaMemcpyHostToDevice));
        double lm = eval_loss(false, true);
        CK(cudaMemcpy(p->w + idx, &w0, 4, cudaMemcpyHostToDevice));
        double g_fd = (lp - lm) / (2.0 * eps);
        double denom = std::max(1e-6, std::max(std::fabs(double(g_ana)), std::fabs(g_fd)));
        double rel = std::fabs(double(g_ana) - g_fd) / denom;
        bool ok = (rel < 5e-2) || (std::fabs(double(g_ana) - g_fd) < 2e-4);
        n_tot++; if (ok) n_pass++;
        printf("  [%s] %-14s idx=%-6zu ana=%+.6e fd=%+.6e rel=%.3e\n",
               ok ? "PASS" : "FAIL", p->nm.c_str(), idx, double(g_ana), g_fd, rel);
    }
    printf("=== T5_GRADCHECK %d/%d %s ===\n", n_pass, n_tot, (n_pass == n_tot) ? "PASS" : "FAIL");
    return (n_pass == n_tot) ? 0 : 2;
}

// -----------------------------------------------------------------------------
// Stage 2: --mode warmstart (SVD-128 Qwen4 routers + T4-v2 S^3 core + alpha=0.25)
// -----------------------------------------------------------------------------
static void svd128_router_init(cusolverDnHandle_t cusol, cublasHandle_t cub,
                               const __half* ra_f16, const __half* rb_f16,
                               float* d_Pr, float* d_Wr, const char* lbl) {
    // R = [ra; rb] shape [512, 2048] row-major -> compute G = R R^T [512, 512]
    std::vector<float> hR(size_t(NE_M) * D);
    for (int i = 0; i < NE_L * D; ++i) hR[i] = __half2float(ra_f16[i]);
    for (int i = 0; i < NE_L * D; ++i) hR[size_t(NE_L) * D + i] = __half2float(rb_f16[i]);
    float *d_R = nullptr, *d_G = nullptr, *d_W = nullptr, *d_work = nullptr; int* d_info = nullptr;
    CK(cudaMalloc(&d_R, hR.size() * 4)); CK(cudaMemcpy(d_R, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_G, size_t(NE_M) * NE_M * 4));
    CK(cudaMalloc(&d_W, NE_M * 4));
    CK(cudaMalloc(&d_info, 4));
    float one = 1.0f, zero = 0.0f;
    // R is row-major [512, 2048] == col-major [2048, 512] R^T. So G = (R^T)^T * (R^T) = R R^T
    CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, NE_M, NE_M, D, &one, d_R, D, d_R, D, &zero, d_G, NE_M));
    int lwork = 0;
    cusolverDnSsyevd_bufferSize(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, NE_M, d_G, NE_M, d_W, &lwork);
    CK(cudaMalloc(&d_work, size_t(lwork) * 4));
    cusolverDnSsyevd(cusol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, NE_M, d_G, NE_M, d_W, d_work, lwork, d_info);
    int info = 0; CK(cudaMemcpy(&info, d_info, 4, cudaMemcpyDeviceToHost));
    std::vector<float> hW(NE_M), hU(size_t(NE_M) * NE_M);
    CK(cudaMemcpy(hW.data(), d_W, NE_M * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hU.data(), d_G, hU.size() * 4, cudaMemcpyDeviceToHost));
    double e_tot = 0, e_top = 0;
    for (int i = 0; i < NE_M; ++i) e_tot += std::max(0.0, double(hW[i]));
    // Top-128 eigenvalues are at the END (ascending order)
    std::vector<float> hWr(size_t(NE_M) * R_RT), hPr(size_t(R_RT) * D);
    for (int r = 0; r < R_RT; ++r) {
        int col = NE_M - 1 - r;
        double ev = std::max(0.0, double(hW[col]));
        e_top += ev;
        double s = std::sqrt(ev);
        double inv_s = (s > 1e-8) ? (1.0 / s) : 0.0;
        for (int e = 0; e < NE_M; ++e) hWr[size_t(e) * R_RT + r] = float(double(hU[size_t(col) * NE_M + e]) * s);
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int e = 0; e < NE_M; ++e) acc += double(hU[size_t(col) * NE_M + e]) * double(hR[size_t(e) * D + d]);
            hPr[size_t(r) * D + d] = float(acc * inv_s);
        }
    }
    CK(cudaMemcpy(d_Wr, hWr.data(), hWr.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Pr, hPr.data(), hPr.size() * 4, cudaMemcpyHostToDevice));
    printf("  [SVD-128 %s] info=%d energy_retained=%.2f%% (512->128)\n", lbl, info, 100.0 * e_top / std::max(1e-12, e_tot));
    cudaFree(d_R); cudaFree(d_G); cudaFree(d_W); cudaFree(d_work); cudaFree(d_info);
}

static int run_warmstart(const std::string& bank_path, const std::string& ro_path,
                         const std::string& s3_ckpt_path, const std::string& out_ckpt, int chunk_mode) {
    printf("=== T5 WARMSTART (chunk_mode=%s, s3_ckpt=%s) ===\n",
           chunk_mode == 1 ? "last" : "mean", s3_ckpt_path.c_str());
    T5Assets A; A.load(bank_path, ro_path, false);
    T5Model M; M.init(); M.chunk_mode = chunk_mode;

    // Copy S^3 5 blocks + 4 Cl06 routers + w_up_inj + ln_out/sc_out/b_out from TG1Model checkpoint (e.g. t4v2_logit_s3_int4.bin)
    if (!s3_ckpt_path.empty()) {
        TG1Model src; src.init(); src.load_ckpt(s3_ckpt_path);
        auto copy_p = [&](ParamT* dst, const ParamT* sp) {
            if (dst->n != sp->n) throw std::runtime_error("warmstart copy size mismatch: " + dst->nm);
            CK(cudaMemcpy(dst->w, sp->w, sp->n * 4, cudaMemcpyDeviceToDevice));
        };
        for (int b = 0; b < N_PHYS_BLK; ++b) {
            copy_p(M.blk[b].ln1, src.blk[b].ln1); copy_p(M.blk[b].wq, src.blk[b].wq);
            copy_p(M.blk[b].wk, src.blk[b].wk);   copy_p(M.blk[b].wv, src.blk[b].wv);
            copy_p(M.blk[b].wo, src.blk[b].wo);   copy_p(M.blk[b].g_s3, src.blk[b].g_s3);
            copy_p(M.blk[b].omega, src.blk[b].omega); copy_p(M.blk[b].kura_k, src.blk[b].kura_k);
            copy_p(M.blk[b].g_v11f, src.blk[b].g_v11f); copy_p(M.blk[b].ln2, src.blk[b].ln2);
            copy_p(M.blk[b].wg, src.blk[b].wg);   copy_p(M.blk[b].wu, src.blk[b].wu);
            copy_p(M.blk[b].wd, src.blk[b].wd);
        }
        for (int m = 0; m < N_UP_M; ++m) {
            copy_p(M.clr[m].W_cl, src.clr[m].W_cl);
            CK(cudaMemcpy(M.clr[m].d_bias, src.clr[m].d_bias, N_CL * 4, cudaMemcpyDeviceToDevice));
        }
        copy_p(M.w_up_inj, src.w_up_inj); copy_p(M.ln_out, src.ln_out);
        copy_p(M.sc_out, src.sc_out);     copy_p(M.b_out, src.b_out);
        printf("[warmstart] copied 5 S^3 blocks + 4 Cl+(0,6) routers + output adapter from %s\n", s3_ckpt_path.c_str());
    }

    cusolverDnHandle_t cusol; cusolverDnCreate(&cusol);
    for (int m = 0; m < N_UP_M; ++m) {
        char lbl[32]; snprintf(lbl, sizeof(lbl), "M%d={L%02d,L%02d}", m, BANK_LAYERS[2*m], BANK_LAYERS[2*m+1]);
        svd128_router_init(cusol, M.cub,
                           A.h_routers_f16.data() + size_t(2*m) * NE_L * D,
                           A.h_routers_f16.data() + size_t(2*m+1) * NE_L * D,
                           M.bm[m].Pr->w, M.bm[m].Wr->w, lbl);
    }
    cusolverDnDestroy(cusol);
    M.save_ckpt(out_ckpt);
    printf("[SAVED] %s (active_params=%zu, chunk_mode=%d)\n", out_ckpt.c_str(), M.count_active_params(), M.chunk_mode);
    return 0;
}

// -----------------------------------------------------------------------------
// Validation Helper (with optional SHUF-BANK-EID null control!)
// -----------------------------------------------------------------------------
struct ValMetrics {
    double dense_2p = 0, pq_hyb = 0, top1 = 0, top5 = 0;
    double bank_exp_pct[N_UP_M] = {};
    int bank_uniq[N_UP_M] = {};
    int cl_uniq[N_UP_M] = {};
    double mtp_top1[N_MTP] = {};
};
static ValMetrics eval_val(
    const T5Model& M, const T5Assets& A, T5Workspace& W, SeqMeta& sm,
    const std::vector<std::vector<int>>& val_seqs, int* d_toks,
    int l_max, int act_qat, bool use_bank, bool use_lo, bool shuf_bank_eid
) {
    ValMetrics vm{};
    int total_nv = 0, top1_ok = 0, top5_ok = 0, mtp_ok[N_MTP] = {}, mtp_nv[N_MTP] = {};
    double sum_nll = 0.0, sum_pq = 0.0;
    std::vector<std::vector<int>> bank_seen(N_UP_M, std::vector<int>(NE_M, 0));
    std::vector<std::vector<int>> cl_seen(N_UP_M, std::vector<int>(N_CL, 0));

    float *d_Tf, *d_zb, *d_tb, *d_lsc, *d_s1; int8_t* d_Ti8;
    CK(cudaMalloc(&d_Tf, size_t(PQ_B)*PQ_K*4)); CK(cudaMalloc(&d_zb, PQ_SUB*4));
    CK(cudaMalloc(&d_tb, PQ_K*4)); CK(cudaMalloc(&d_Ti8, PQ_B*PQ_K));
    CK(cudaMalloc(&d_lsc, 4)); CK(cudaMalloc(&d_s1, size_t(V32)*4));
    std::vector<float> h_lg(V32), h_s1(V32);
    std::vector<int> idx(V32);

    for (const auto& seq : val_seqs) {
        int L = int(seq.size()) - 1;
        if (L <= 0) continue;
        int T_pad = ((L + CHUNK_S - 1) / CHUNK_S) * CHUNK_S;
        if (T_pad > W.max_T) continue;
        std::vector<int> tk(T_pad, 0);
        for (int i = 0; i < L; ++i) tk[i] = seq[i];
        CK(cudaMemcpy(d_toks, tk.data(), T_pad * 4, cudaMemcpyHostToDevice));
        sm.upload({0}, {T_pad}, T_pad);
        t5_full_fwd(M, A, W, sm, d_toks, l_max, act_qat, true, use_bank, use_lo, false, true, false, shuf_bank_eid);
        int T_up = T_pad / CHUNK_S;
        for (int m = 0; m < N_UP_M; ++m) {
            std::vector<int> hcl(T_up); CK(cudaMemcpy(hcl.data(), W.ba_up[m].cl_f, T_up*4, cudaMemcpyDeviceToHost));
            for (int f : hcl) if (f >= 0 && f < N_CL) cl_seen[m][f]++;
            if (use_bank) {
                std::vector<int> hse(T_up); CK(cudaMemcpy(hse.data(), W.bma[m].se, T_up*4, cudaMemcpyDeviceToHost));
                for (int e : hse) if (e >= 0 && e < NE_M) bank_seen[m][e]++;
            }
        }
        std::vector<float> all_lg(size_t(L) * V32);
        CK(cudaMemcpy(all_lg.data(), W.logits, size_t(L) * V32 * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < L; ++t) {
            int tgt = seq[t + 1];
            const float* lr = all_lg.data() + size_t(t) * V32;
            float mx = -1e30f; int best = 0;
            for (int v = 0; v < V32; ++v) if (lr[v] > mx) { mx = lr[v]; best = v; }
            double se = 0.0; int gt = 0;
            for (int v = 0; v < V32; ++v) { se += std::exp(double(lr[v] - mx)); if (lr[v] > lr[tgt]) gt++; }
            double nll = double(mx) + std::log(se) - double(lr[tgt]);
            sum_nll += nll;
            if (best == tgt) top1_ok++;
            if (gt < 5) top5_ok++;
            // PQ hybrid eval every token (top-128 exact + uniform mass fallback or exact PQ re-rank log-prob)
            if (t % 8 == 0) {
                for (int b = 0; b < PQ_B; ++b) {
                    k_extract_sub<<<1, PQ_SUB>>>(W.Z + size_t(t)*RO_DIM, d_zb, 1, RO_DIM, b*PQ_SUB, PQ_SUB);
                    gemm_f32(M.cub, d_zb, A.fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, 1, PQ_K, PQ_SUB);
                    CK(cudaMemcpy(d_Tf + b*PQ_K, d_tb, size_t(PQ_K)*4, cudaMemcpyDeviceToDevice));
                }
                k_quant_lut_i8<<<1, 256>>>(d_Tf, d_Ti8, d_lsc, 1, PQ_B * PQ_K);
                k_pq_score_all<<<V32/256, 256>>>(d_Ti8, d_lsc, A.fa.d_codes, A.fa.d_bvocab, d_s1, 1, V32, PQ_B, PQ_K);
                CK(cudaMemcpy(h_s1.data(), d_s1, size_t(V32)*4, cudaMemcpyDeviceToHost));
                std::iota(idx.begin(), idx.end(), 0);
                std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b){ return h_s1[a] > h_s1[b]; });
                bool in_m = false; double pmx = -1e30;
                for (int i = 0; i < PQ_M; ++i) { if (idx[i] == tgt) in_m = true; pmx = std::max(pmx, double(lr[idx[i]])); }
                if (in_m) {
                    double pse = 0.0;
                    for (int i = 0; i < PQ_M; ++i) pse += std::exp(double(lr[idx[i]]) - pmx);
                    sum_pq += pmx + std::log(pse) - double(lr[tgt]);
                } else {
                    sum_pq += nll + 2.0; // penalty matching TG1 miss convention
                }
            }
            total_nv++;
        }
        // MTP-4 top1
        for (int k = 0; k < N_MTP; ++k) {
            int L_m = L - (1 + k);
            if (L_m <= 0) continue;
            std::vector<float> ml(size_t(L_m) * V32);
            CK(cudaMemcpy(ml.data(), W.mtpa[k].logits, size_t(L_m)*V32*4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < L_m; ++t) {
                const float* lr = ml.data() + size_t(t)*V32;
                int best = 0; float mx = -1e30f;
                for (int v = 0; v < V32; ++v) if (lr[v] > mx) { mx = lr[v]; best = v; }
                if (best == seq[t + 2 + k]) mtp_ok[k]++;
                mtp_nv[k]++;
            }
        }
    }
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1);
    vm.dense_2p = sum_nll / std::max(1, total_nv);
    int n_pq = 0; for (const auto& s : val_seqs) { int L = int(s.size()) - 1; if (L > 0) n_pq += (L + 7) / 8; }
    vm.pq_hyb = sum_pq / std::max(1, n_pq);
    vm.top1 = 100.0 * double(top1_ok) / std::max(1, total_nv);
    vm.top5 = 100.0 * double(top5_ok) / std::max(1, total_nv);
    for (int m = 0; m < N_UP_M; ++m) {
        int u = 0, cu = 0;
        for (int c : bank_seen[m]) if (c > 0) u++;
        for (int c : cl_seen[m]) if (c > 0) cu++;
        vm.bank_uniq[m] = u; vm.cl_uniq[m] = cu;
        vm.bank_exp_pct[m] = 100.0 * double(u) / double(NE_M);
    }
    for (int k = 0; k < N_MTP; ++k) vm.mtp_top1[k] = 100.0 * double(mtp_ok[k]) / std::max(1, mtp_nv[k]);
    return vm;
}

// -----------------------------------------------------------------------------
// Stage 2 & 3: --mode train (Compact Active-Core Healing w/ INT4 STE QAT)
// -----------------------------------------------------------------------------
static int run_train(
    const std::string& bank_path, const std::string& ro_path,
    const std::string& uord_dir, const std::string& data_path,
    const std::string& init_ckpt, const std::string& out_ckpt,
    int max_steps, int eval_every, int act_qat, int use_bank, int use_lo,
    int chunk_mode, int s3_g0, int s3_g1, int s3_g2, float lr_peak, bool eval_shuf_bank,
    int act_qat_start = 0
) {
    printf("=== T5 TRAIN (use_bank=%d, use_lo=%d, act_qat=INT%d, act_qat_start=%d, steps=%d, s3_grow=%d,%d,%d, lr=%.2e) ===\n",
           use_bank, use_lo, act_qat, act_qat_start, max_steps, s3_g0, s3_g1, s3_g2, lr_peak);
    print_t5_budget();
    T5Assets A; A.load(bank_path, ro_path, false);
    T5Model M; M.init();
    if (!init_ckpt.empty()) {
        M.load_ckpt(init_ckpt);
        printf("[init] loaded %s (chunk_mode=%d)\n", init_ckpt.c_str(), M.chunk_mode);
    } else {
        M.chunk_mode = chunk_mode;
    }
    printf("[model] trainable_active_params=%zu (0 AdamW states on 6.44B frozen bank!)\n", M.count_active_params());

    constexpr int B = 4, S = 512, T = B * S;
    T5Workspace W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, B);
    auto val_seqs = load_val_seqs(data_path);
    UordStream us; us.dir = uord_dir; us.open_shard(0);
    UordBatch ub;

    int *d_toks, *d_tgt, *d_valid, *d_tm[N_MTP], *d_vm[N_MTP];
    uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMalloc(&d_valid, T*4));
    CK(cudaMalloc(&d_cids, size_t(T)*16*4)); CK(cudaMalloc(&d_q88, size_t(T)*16*2));
    for (int k = 0; k < N_MTP; ++k) { CK(cudaMalloc(&d_tm[k], T*4)); CK(cudaMalloc(&d_vm[k], T*4)); }

    auto cur_lmax = [&](int st) {
        if (st < s3_g0) return 1;
        if (st < s3_g1) return 2;
        if (st < s3_g2) return 4;
        return 8;
    };
    auto get_lr = [&](int st) {
        if (st < 50) return lr_peak * float(st + 1) / 50.0f;
        float prog = float(st - 50) / float(std::max(1, max_steps - 50));
        return lr_peak * (0.1f + 0.45f * (1.0f + std::cos(3.14159265f * std::min(1.0f, prog))));
    };
    auto log_val = [&](int st, int lm, int aq) {
        auto vm = eval_val(M, A, W, sm, val_seqs, d_toks, lm, aq, use_bank != 0, use_lo != 0, false);
        printf("[VAL step=%d L=%d] dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% | mtp=%.1f/%.1f/%.1f%% | cl=%d,%d,%d,%d | bk=%d,%d,%d,%d\n",
               st, lm, vm.dense_2p, vm.pq_hyb, vm.top1, vm.top5,
               vm.mtp_top1[0], vm.mtp_top1[1], vm.mtp_top1[2],
               vm.cl_uniq[0], vm.cl_uniq[1], vm.cl_uniq[2], vm.cl_uniq[3],
               vm.bank_uniq[0], vm.bank_uniq[1], vm.bank_uniq[2], vm.bank_uniq[3]);
        if (use_bank && eval_shuf_bank) {
            auto vs = eval_val(M, A, W, sm, val_seqs, d_toks, lm, aq, true, use_lo != 0, true);
            printf("[NULL SHUF-BANK-EID step=%d] dense_2P=%.4f (%+.4f) pq_hyb=%.4f (%+.4f) top1=%.2f%% (%+.2f pp)\n",
                   st, vs.dense_2p, vs.dense_2p - vm.dense_2p, vs.pq_hyb, vs.pq_hyb - vm.pq_hyb,
                   vs.top1, vs.top1 - vm.top1);
        }
        fflush(stdout);
        return vm;
    };

    (void)log_val(0, cur_lmax(0), (0 >= act_qat_start) ? act_qat : 0);
    auto t0 = std::chrono::steady_clock::now();
    size_t tok_seen = 0; double best_val = 1e9;
    double sum_kl = 0, sum_ce = 0; int n_log = 0;

    for (int step = 1; step <= max_steps; ++step) {
        us.next_batch(B, S, ub);
        int nv = 0; for (int v : ub.valid) nv += v;
        tok_seen += size_t(nv);
        CK(cudaMemcpy(d_toks, ub.toks.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, ub.tgt.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_valid, ub.valid.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cids, ub.cids.data(), size_t(T)*16*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_q88, ub.q88.data(), size_t(T)*16*2, cudaMemcpyHostToDevice));
        for (int k = 0; k < N_MTP; ++k) {
            CK(cudaMemcpy(d_tm[k], ub.tgt_mtp[k].data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vm[k], ub.val_mtp[k].data(), T*4, cudaMemcpyHostToDevice));
        }

        int lm = cur_lmax(step - 1);
        int cur_aq = (step - 1 >= act_qat_start) ? act_qat : 0;
        sm.upload(ub.soff, ub.slen, T);
        t5_full_fwd(M, A, W, sm, d_toks, lm, cur_aq, true, use_bank != 0, use_lo != 0, true, true, false, false);
        float inv_nv = 1.0f / float(std::max(1, nv));
        CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_mtp_loss, 0, 8));
        k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, W.d_ce, T);
        for (int k = 0; k < N_MTP; ++k) {
            int nvk = 0; for (int x : ub.val_mtp[k]) nvk += x;
            float wi = 0.05f / float(std::max(1, nvk));
            k_ce_only_bwd<<<T, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], wi, W.d_mtp_loss, T);
        }
        double hl = 0, hc = 0;
        CK(cudaMemcpy(&hl, W.d_loss, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hc, W.d_ce, 8, cudaMemcpyDeviceToHost));
        sum_kl += hl; sum_ce += hc; n_log++;

        M.zero_grads();
        t5_full_bwd(M, A, W, sm, lm, 1e-4f, true, use_bank != 0, use_lo != 0, true);

        // Global grad norm clip + AdamW
        CK(cudaMemset(W.d_gnorm, 0, 8));
        for (const auto& p : M.all_p) k_sum_sq_d<<<std::min<size_t>(64, (p.n + 255)/256), 256>>>(p.g, p.n, W.d_gnorm);
        double gn2 = 0; CK(cudaMemcpy(&gn2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
        float gnorm = float(std::sqrt(gn2));
        float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f / gnorm) : (std::isfinite(gnorm) ? 1.0f : 0.0f);
        float lr = get_lr(step - 1);
        float bc1 = 1.0f - std::pow(0.9f, float(step));
        float bc2 = 1.0f - std::pow(0.999f, float(step));
        for (auto& p : M.all_p) {
            float wd = p.is_mat ? 0.01f : 0.0f;
            k_adamw_vec<<<(p.n + 255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, lr, wd, bc1, bc2, gscale);
        }
        // Aux-loss-free load balancing
        int T_up = T / CHUNK_S;
        for (int m = 0; m < N_UP_M; ++m) {
            k_t5_update_aux_bias<<<1, N_CL>>>(M.clr[m].d_bias, M.clr[m].d_hits, N_CL, 5e-3f, T_up);
            if (use_bank) k_t5_update_aux_bias<<<(NE_M+255)/256, 256>>>(M.bm[m].d_bias, M.bm[m].d_hits, NE_M, 5e-3f, T_up);
        }
        if (use_lo) {
            k_t5_update_aux_bias<<<1, N_2I>>>(M.lo.d_b1, M.lo.d_h1, N_2I, 1e-3f, T);
            k_t5_update_aux_bias<<<1, N_2I>>>(M.lo.d_b2, M.lo.d_h2, N_2I, 1e-3f, T);
        }

        if (step % 100 == 0 || step == max_steps) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[step %4d/%d] L=%d lr=%.2e loss=%.4f ce=%.4f gnorm=%.2f tok=%zu (%.1f tok/s)\n",
                   step, max_steps, lm, lr, sum_kl/n_log, sum_ce/n_log, gnorm, tok_seen, double(tok_seen)/std::max(1e-3, sec));
            sum_kl = 0; sum_ce = 0; n_log = 0; fflush(stdout);
        }
        if (step % eval_every == 0 || step == max_steps) {
            auto vm = log_val(step, lm, cur_aq);
            if (vm.dense_2p < best_val) { best_val = vm.dense_2p; M.save_ckpt(out_ckpt); printf("  [SAVED BEST] %s (dense_2P=%.4f)\n", out_ckpt.c_str(), best_val); }
            if (use_bank) {
                for (int m = 0; m < N_UP_M; ++m) {
                    std::vector<float> ha(D); CK(cudaMemcpy(ha.data(), M.bm[m].alpha_up->w, D*4, cudaMemcpyDeviceToHost));
                    double s2 = 0; for (float x : ha) s2 += double(x)*x;
                    printf("  [alpha_up M%d] rms=%.4f\n", m, std::sqrt(s2 / D));
                }
                // Live bank_ratio = rms(alpha * rms_x * mout) / rms(x_blk_out) on first val seq
                if (!val_seqs.empty()) {
                    int Lv = int(val_seqs[0].size()) - 1;
                    int Tp = ((Lv + CHUNK_S - 1) / CHUNK_S) * CHUNK_S;
                    if (Tp > 0 && Tp <= T) {
                        std::vector<int> tk(Tp, 0); for (int i = 0; i < Lv; ++i) tk[i] = val_seqs[0][i];
                        CK(cudaMemcpy(d_toks, tk.data(), Tp*4, cudaMemcpyHostToDevice));
                        sm.upload({0}, {Tp}, Tp);
                        t5_full_fwd(M, A, W, sm, d_toks, lm, cur_aq, true, true, use_lo != 0, false, false, false, false);
                        int Tup = Tp / CHUNK_S;
                        printf("  [bank_ratio]");
                        for (int m = 0; m < N_UP_M; ++m) {
                            std::vector<float> hx(size_t(Tup)*D), hm(size_t(Tup)*D), hir(Tup), ha(D);
                            CK(cudaMemcpy(hx.data(), W.bma[m].x_blk_out, size_t(Tup)*D*4, cudaMemcpyDeviceToHost));
                            CK(cudaMemcpy(hm.data(), W.bma[m].mout, size_t(Tup)*D*4, cudaMemcpyDeviceToHost));
                            CK(cudaMemcpy(hir.data(), W.bma[m].ir_moe, Tup*4, cudaMemcpyDeviceToHost));
                            CK(cudaMemcpy(ha.data(), M.bm[m].alpha_up->w, D*4, cudaMemcpyDeviceToHost));
                            double sn = 0, sd = 0;
                            for (int c = 0; c < Tup; ++c) {
                                double rx = 1.0 / std::max(1e-8, double(hir[c]));
                                for (int d = 0; d < D; ++d) {
                                    double xv = hx[size_t(c)*D+d], bv = ha[d] * rx * hm[size_t(c)*D+d];
                                    sn += bv*bv; sd += xv*xv;
                                }
                            }
                            printf(" M%d=%.2f%%", m, 100.0 * std::sqrt(sn / std::max(1e-30, sd)));
                        }
                        printf("\n");
                    }
                }
            }
        }
    }
    printf("=== T5_TRAIN_DONE best_val=%.4f ===\n", best_val);
    return 0;
}

// -----------------------------------------------------------------------------
// Live Serving (--mode eval-stdio) for eval_tg0c_pass1.mjs
// -----------------------------------------------------------------------------
static int run_eval_stdio(const std::string& bank_path, const std::string& ro_path,
                          const std::string& ckpt_path, int act_qat, int use_bank, int use_lo) {
    T5Assets A; A.load(bank_path, ro_path, false);
    T5Model M; M.init(); M.load_ckpt(ckpt_path);
    const int MAX_T = 256;
    T5Workspace W; W.alloc(MAX_T);
    SeqMeta sm; sm.alloc_max(MAX_T, 1);
    int* d_toks; CK(cudaMalloc(&d_toks, MAX_T * 4));
    float *d_Tf, *d_zb, *d_tb, *d_lsc, *d_s1; int8_t* d_Ti8;
    CK(cudaMalloc(&d_Tf, size_t(PQ_B)*PQ_K*4)); CK(cudaMalloc(&d_zb, PQ_SUB*4));
    CK(cudaMalloc(&d_tb, PQ_K*4)); CK(cudaMalloc(&d_Ti8, PQ_B*PQ_K));
    CK(cudaMalloc(&d_lsc, 4)); CK(cudaMalloc(&d_s1, size_t(V32)*4));
    std::vector<int> idx(V32); std::vector<float> h_lg(V32), h_s1(V32);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string id = json_get_str(line, "id");
        int max_new = json_get_int(line, "max_tokens", 64);
        std::vector<int> seq = json_get_int_arr(line, "prompt_ids");
        if (seq.empty()) seq.push_back(32764);
        std::vector<int> gen;
        auto t0 = std::chrono::steady_clock::now();
        for (int step = 0; step < max_new && int(seq.size()) < MAX_T; ++step) {
            int cur_len = int(seq.size());
            int T_pad = ((cur_len + CHUNK_S - 1) / CHUNK_S) * CHUNK_S;
            if (T_pad > MAX_T) break;
            std::vector<int> tk(T_pad, 0);
            for (int i = 0; i < cur_len; ++i) tk[i] = seq[i];
            CK(cudaMemcpy(d_toks, tk.data(), T_pad * 4, cudaMemcpyHostToDevice));
            sm.upload({0}, {T_pad}, T_pad);
            t5_full_fwd(M, A, W, sm, d_toks, 8, act_qat, true, use_bank != 0, use_lo != 0, false, false, false, false);
            int last = cur_len - 1;
            for (int b = 0; b < PQ_B; ++b) {
                k_extract_sub<<<1, PQ_SUB>>>(W.Z + size_t(last)*RO_DIM, d_zb, 1, RO_DIM, b*PQ_SUB, PQ_SUB);
                gemm_f32(M.cub, d_zb, A.fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, 1, PQ_K, PQ_SUB);
                CK(cudaMemcpy(d_Tf + b*PQ_K, d_tb, size_t(PQ_K)*4, cudaMemcpyDeviceToDevice));
            }
            k_quant_lut_i8<<<1, 256>>>(d_Tf, d_Ti8, d_lsc, 1, PQ_B * PQ_K);
            k_pq_score_all<<<V32/256, 256>>>(d_Ti8, d_lsc, A.fa.d_codes, A.fa.d_bvocab, d_s1, 1, V32, PQ_B, PQ_K);
            CK(cudaMemcpy(h_s1.data(), d_s1, size_t(V32)*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_lg.data(), W.logits + size_t(last)*V32, size_t(V32)*4, cudaMemcpyDeviceToHost));
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b) { return h_s1[a] > h_s1[b]; });
            int best_v = idx[0]; float best_s = h_lg[best_v];
            for (int i = 1; i < PQ_M; ++i) if (h_lg[idx[i]] > best_s) { best_s = h_lg[idx[i]]; best_v = idx[i]; }
            gen.push_back(best_v); seq.push_back(best_v);
            if (best_v == 32765) break;
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("{\"id\":\"%s\",\"gen_ids\":[", id.c_str());
        for (size_t i = 0; i < gen.size(); ++i) printf("%s%d", i ? "," : "", gen[i]);
        printf("],\"tps\":%.2f}\n", double(gen.size()) / std::max(1e-4, s));
        fflush(stdout);
    }
    return 0;
}

// -----------------------------------------------------------------------------
// Decisive Bank Diagnostic (--mode bank-diag):
//   Check A: cos(bm[m].x_moe_in, X_q40[2m|2m+1]) at S=16 LAST anchors (val)
//   Check B: RMS attenuation chain (bot -> mout -> mout*alpha_up -> h_up_cur[4]*w_up_inj)
//   Check C: Oracle ceiling (S=16 c-1 vs S=4 c-1 vs S=1 t; L33+L38, L38, all 8) + SHUF
//            Ridge probe fitted strictly on guard_seqs (traj_guard.bin), evaluated on val_seqs
// -----------------------------------------------------------------------------
static int run_bank_diag(
    const std::string& model_dir, const std::string& bank_path, const std::string& ro_path,
    const std::string& ckpt_path, const std::string& traj_dir, int act_qat
) {
    printf("=== T5 BANK-DIAG (ckpt=%s, act_qat=INT%d) ===\n", ckpt_path.c_str(), act_qat);
    T5Assets A; A.load(bank_path, ro_path, false);
    T5Model M; M.init(); M.load_ckpt(ckpt_path);
    printf("[diag] loaded ckpt chunk_mode=%d (%s)\n", M.chunk_mode, M.chunk_mode == 1 ? "last" : "mean");

    struct DiagTraj {
        uint32_t magic, ver, n_seqs, total_T, n_valid, n_bound, d_model, layers[6];
        std::vector<int32_t> seq_off, seq_len, toks, tgts, valid;
        std::vector<__half> H40_f16;
        void load(const std::string& path) {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) throw std::runtime_error("cannot open traj: " + path);
            uint32_t h[13]; ifs.read(reinterpret_cast<char*>(h), sizeof(h));
            magic=h[0]; ver=h[1]; n_seqs=h[2]; total_T=h[3]; n_valid=h[4]; n_bound=h[5]; d_model=h[6];
            for (int i=0;i<6;++i) layers[i]=h[7+i];
            if (magic != 0x54345452u || d_model != uint32_t(D) || n_bound != 6u)
                throw std::runtime_error("bad traj header: " + path);
            seq_off.resize(n_seqs); seq_len.resize(n_seqs);
            toks.resize(total_T); tgts.resize(total_T); valid.resize(total_T);
            ifs.read(reinterpret_cast<char*>(seq_off.data()), std::streamsize(seq_off.size()*4));
            ifs.read(reinterpret_cast<char*>(seq_len.data()), std::streamsize(seq_len.size()*4));
            ifs.read(reinterpret_cast<char*>(toks.data()),    std::streamsize(toks.size()*4));
            ifs.read(reinterpret_cast<char*>(tgts.data()),    std::streamsize(tgts.size()*4));
            ifs.read(reinterpret_cast<char*>(valid.data()),   std::streamsize(valid.size()*4));
            // Skip boundaries 0..4, read boundary 5 (H^(40))
            size_t b_bytes = size_t(total_T) * D * 2;
            ifs.seekg(int64_t(5ULL * b_bytes), std::ios::cur);
            H40_f16.resize(size_t(total_T) * D);
            ifs.read(reinterpret_cast<char*>(H40_f16.data()), std::streamsize(b_bytes));
            printf("[traj] %s: n_seqs=%u total_T=%u n_valid=%u\n", path.c_str(), n_seqs, total_T, n_valid);
        }
    };
    DiagTraj tr_g, tr_v;
    tr_g.load(traj_dir + "/traj_guard.bin");
    tr_v.load(traj_dir + "/traj_val.bin");

    // 1. Run T5 forward on guard & val (collect Z_t5, Check A x_moe_in on val, Check B RMS on val)
    const int MS = 512;
    T5Workspace W; W.alloc(MS);
    SeqMeta sm; sm.alloc_max(MS, 1);
    int* d_toks; CK(cudaMalloc(&d_toks, MS * 4));
    std::vector<float> h_w_inj(D); CK(cudaMemcpy(h_w_inj.data(), M.w_up_inj->w, D*4, cudaMemcpyDeviceToHost));
    std::vector<float> h_alpha[N_UP_M];
    for (int m = 0; m < N_UP_M; ++m) {
        h_alpha[m].resize(D);
        CK(cudaMemcpy(h_alpha[m].data(), M.bm[m].alpha_up->w, D*4, cudaMemcpyDeviceToHost));
    }

    auto run_t5_on_traj = [&](const DiagTraj& tr, std::vector<float>& Z_t5_out,
                              std::vector<std::vector<float>>* val_x_moe, bool do_rms) {
        Z_t5_out.assign(size_t(tr.total_T) * RO_DIM, 0.0f);
        if (val_x_moe) val_x_moe->assign(N_UP_M, std::vector<float>(size_t(tr.total_T / CHUNK_S + 32) * D, 0.0f));
        double bot_s2=0, mout_s2[N_UP_M]={}, ma_s2[N_UP_M]={}, hup_s2=0, hinj_s2=0;
        size_t n_tok=0, n_chk=0;
        size_t chk_cur = 0;
        for (uint32_t q = 0; q < tr.n_seqs; ++q) {
            int off = tr.seq_off[q], T = tr.seq_len[q];
            if (T <= 0 || T > MS) continue;
            CK(cudaMemcpy(d_toks, tr.toks.data() + off, size_t(T)*4, cudaMemcpyHostToDevice));
            sm.upload({0}, {T}, T);
            t5_full_fwd(M, A, W, sm, d_toks, 8, act_qat, true, true, true, false, false, false, false);
            CK(cudaMemcpy(Z_t5_out.data() + size_t(off)*RO_DIM, W.Z, size_t(T)*RO_DIM*4, cudaMemcpyDeviceToHost));
            int Tup = T / CHUNK_S;
            if (val_x_moe) {
                for (int m = 0; m < N_UP_M; ++m) {
                    CK(cudaMemcpy((*val_x_moe)[m].data() + chk_cur*D, W.bma[m].x_moe_in, size_t(Tup)*D*4, cudaMemcpyDeviceToHost));
                }
            }
            if (do_rms) {
                std::vector<float> hb(size_t(T)*D), hup(size_t(Tup)*D), hm(size_t(Tup)*D);
                CK(cudaMemcpy(hb.data(), W.ba_bot.out, size_t(T)*D*4, cudaMemcpyDeviceToHost));
                for (float v : hb) bot_s2 += double(v)*v;
                n_tok += size_t(T)*D;
                for (int m = 0; m < N_UP_M; ++m) {
                    CK(cudaMemcpy(hm.data(), W.bma[m].mout, size_t(Tup)*D*4, cudaMemcpyDeviceToHost));
                    for (int c = 0; c < Tup; ++c)
                        for (int d = 0; d < D; ++d) {
                            double v = hm[size_t(c)*D+d];
                            double va = v * h_alpha[m][d];
                            mout_s2[m] += v*v;
                            ma_s2[m] += va*va;
                        }
                }
                CK(cudaMemcpy(hup.data(), W.h_up_cur[N_UP_M], size_t(Tup)*D*4, cudaMemcpyDeviceToHost));
                for (int c = 0; c < Tup; ++c)
                    for (int d = 0; d < D; ++d) {
                        double v = hup[size_t(c)*D+d];
                        double vi = v * h_w_inj[d];
                        hup_s2 += v*v;
                        hinj_s2 += vi*vi;
                    }
                n_chk += size_t(Tup)*D;
            }
            chk_cur += size_t(Tup);
        }
        if (do_rms) {
            double r_bot = std::sqrt(bot_s2 / std::max<size_t>(1, n_tok));
            double r_hup = std::sqrt(hup_s2 / std::max<size_t>(1, n_chk));
            double r_inj = std::sqrt(hinj_s2 / std::max<size_t>(1, n_chk));
            printf("\n--- CHECK B: SIGNAL ATTENUATION (val) ---\n");
            printf("  rms(ba_bot.out) = %.5f\n", r_bot);
            for (int m = 0; m < N_UP_M; ++m) {
                double rm = std::sqrt(mout_s2[m] / std::max<size_t>(1, n_chk));
                double rma = std::sqrt(ma_s2[m] / std::max<size_t>(1, n_chk));
                printf("  M%d: rms(mout)=%.5f | rms(mout*alpha_up)=%.5f\n", m, rm, rma);
            }
            printf("  rms(h_up_cur[4])=%.5f | rms(h_up_cur[4]*w_up_inj)=%.5f | ratio(inj/bot)=%.5f (%.2f%%)\n",
                   r_hup, r_inj, r_inj / std::max(1e-12, r_bot), 100.0 * r_inj / std::max(1e-12, r_bot));
        }
    };

    std::vector<float> Z_t5_g, Z_t5_v;
    std::vector<std::vector<float>> val_x_moe;
    run_t5_on_traj(tr_g, Z_t5_g, nullptr, false);
    run_t5_on_traj(tr_v, Z_t5_v, &val_x_moe, true);

    // 2. Compute Z_q40 from traj H40_f16 (exact TG0-A3 projection)
    auto compute_zq40 = [&](const DiagTraj& tr, std::vector<float>& Z_q40) {
        Z_q40.assign(size_t(tr.total_T) * RO_DIM, 0.0f);
        __half* d_h16; float *d_hf, *d_hc, *d_z;
        CK(cudaMalloc(&d_h16, size_t(MS)*D*2)); CK(cudaMalloc(&d_hf, size_t(MS)*D*4));
        CK(cudaMalloc(&d_hc, size_t(MS)*D*4));  CK(cudaMalloc(&d_z, size_t(MS)*RO_DIM*4));
        for (uint32_t off = 0; off < tr.total_T; off += MS) {
            int nr = int(std::min<uint32_t>(MS, tr.total_T - off));
            CK(cudaMemcpy(d_h16, tr.H40_f16.data() + size_t(off)*D, size_t(nr)*D*2, cudaMemcpyHostToDevice));
            tg1::k_f16_to_f32<<<(size_t(nr)*D+255)/256, 256>>>(d_h16, d_hf, size_t(nr)*D);
            k_sub_vec_rows<<<(size_t(nr)*D+255)/256, 256>>>(d_hf, A.fa.d_hbar, d_hc, nr, D);
            gemm_f32(M.cub, d_hc, A.fa.d_P_ro_2p, d_z, nr, RO_DIM, D);
            CK(cudaMemcpy(Z_q40.data() + size_t(off)*RO_DIM, d_z, size_t(nr)*RO_DIM*4, cudaMemcpyDeviceToHost));
        }
        cudaFree(d_h16); cudaFree(d_hf); cudaFree(d_hc); cudaFree(d_z);
    };
    std::vector<float> Z_q40_g, Z_q40_v;
    compute_zq40(tr_g, Z_q40_g);
    compute_zq40(tr_v, Z_q40_v);

    // 3. Run QatModel on guard & val to capture true X_q40[si] & TG0-B2 v2 top-1 Y_b1[si] / Y_b1_shuf[si]
    // Store in __half on host (compact: 8 layers * 8192 * 2048 * 2B = 256 MiB for guard, 144 MiB for val)
    QatModel QM; QM.load(model_dir);
    struct QCap {
        std::vector<__half> X[N_BANK_L];    // only populated for val (Check A)
        std::vector<__half> Y_L67_s1, Y_L67_s1_sh;
        std::vector<__half> Y_L7_s1,  Y_L7_s1_sh;
        std::vector<__half> Y_all_s1, Y_all_s1_sh;
    };
    __half* d_r16[N_BANK_L]; float* d_rf[N_BANK_L];
    for (int si = 0; si < N_BANK_L; ++si) {
        CK(cudaMalloc(&d_r16[si], size_t(NE_L)*D*2));
        CK(cudaMalloc(&d_rf[si], size_t(NE_L)*D*4));
        CK(cudaMemcpy(d_r16[si], A.h_routers_f16.data() + size_t(si)*NE_L*D, size_t(NE_L)*D*2, cudaMemcpyHostToDevice));
        tg1::k_f16_to_f32<<<(size_t(NE_L)*D+255)/256, 256>>>(d_r16[si], d_rf[si], size_t(NE_L)*D);
    }

    auto capture_qcap = [&](const DiagTraj& tr, bool keep_X, const char* lbl) -> QCap {
        QCap cap;
        size_t sz = size_t(tr.total_T) * D;
        if (keep_X) for (int si = 0; si < N_BANK_L; ++si) cap.X[si].resize(sz);
        cap.Y_L67_s1.assign(sz, __float2half(0.0f)); cap.Y_L67_s1_sh.assign(sz, __float2half(0.0f));
        cap.Y_L7_s1.assign(sz, __float2half(0.0f));  cap.Y_L7_s1_sh.assign(sz, __float2half(0.0f));
        cap.Y_all_s1.assign(sz, __float2half(0.0f)); cap.Y_all_s1_sh.assign(sz, __float2half(0.0f));

        std::vector<float> acc67(size_t(MS)*D), acc67s(size_t(MS)*D), accA(size_t(MS)*D), accAs(size_t(MS)*D);
        float *d_res,*d_xn,*d_ir,*d_li,*d_lo,*d_inj,*d_gate,*d_cur,*d_cur_h;
        float *d_qkvz,*d_ba,*d_ps,*d_qkvs,*d_qn,*d_kn,*d_l2ir,*d_ao,*d_ri,*d_bo;
        float *d_qfull,*d_kcur,*d_vcur,*d_qu,*d_qw; uint8_t *d_qi,*d_ki; float *d_qg,*d_kg;
        float *d_rl,*d_sw,*d_eg,*d_eu,*d_eh,*d_eh_f,*d_ed,*d_moe,*d_yb,*d_ybs,*d_blgt,*d_bsw;
        float *d_sg,*d_su,*d_sh,*d_sd,*d_sdot,*d_ssig;
        float *d_ple_emb,*d_ple_k,*d_ple_v,*d_ple_kn,*d_ple_qn,*d_ple_g,*d_ple_ng,*d_ple_sd,*d_ple_sg,*d_ple_ps;
        int *d_st,*d_se,*d_perm,*d_active_exp,*d_bse,*d_bses; __half *d_wg,*d_wu,*d_wd,*d_xp,*d_x16,*d_h16; float* d_yp;
        CK(cudaMalloc(&d_res, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_xn, size_t(MS)*HC_DIM*4));
        CK(cudaMalloc(&d_ir, size_t(MS)*HC_MULT*4)); CK(cudaMalloc(&d_li, size_t(MS)*(HC_LR+HC_MULT)*4));
        CK(cudaMalloc(&d_lo, size_t(MS)*HC_LR*4)); CK(cudaMalloc(&d_inj, size_t(MS)*HC_MULT*4));
        CK(cudaMalloc(&d_gate, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_cur, size_t(MS)*D*4));
        CK(cudaMalloc(&d_cur_h, size_t(MS)*D*4)); CK(cudaMalloc(&d_x16, size_t(MS)*16384*2));
        CK(cudaMalloc(&d_h16, size_t(MS)*D*2));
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
        CK(cudaMalloc(&d_ed, size_t(MS)*TOP_K*D*4)); CK(cudaMalloc(&d_moe, size_t(MS)*D*4));
        CK(cudaMalloc(&d_yb, size_t(MS)*D*4)); CK(cudaMalloc(&d_ybs, size_t(MS)*D*4));
        CK(cudaMalloc(&d_blgt, size_t(MS)*NE_L*4)); CK(cudaMalloc(&d_bsw, MS*4));
        CK(cudaMalloc(&d_bse, MS*4)); CK(cudaMalloc(&d_bses, MS*4));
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
        std::vector<int> h_se, h_perm; int h_off[257]={}, h_active[256]={};
        auto t0 = std::chrono::steady_clock::now();

        for (uint32_t q = 0; q < tr.n_seqs; ++q) {
            int off = tr.seq_off[q], T = tr.seq_len[q], S = T;
            if (T <= 0 || T > MS) continue;
            CK(cudaMemcpy(d_toks, tr.toks.data() + off, size_t(T)*4, cudaMemcpyHostToDevice));
            k_decode_emb_tokens<<<T, 256>>>(QM.d_emb_bytes, QM.emb_hot_rows, d_toks, T, D, d_cur);
            k_replicate_hc<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_cur, d_res, T, D, HC_MULT);
            std::vector<float> ple_h; QM.decode_ple_batch(tr.toks.data() + off, S, ple_h);
            CK(cudaMemcpy(d_ple_emb, ple_h.data(), ple_h.size()*4, cudaMemcpyHostToDevice));
            std::fill(acc67.begin(), acc67.begin() + size_t(T)*D, 0.0f);
            std::fill(acc67s.begin(), acc67s.begin() + size_t(T)*D, 0.0f);
            std::fill(accA.begin(), accA.begin() + size_t(T)*D, 0.0f);
            std::fill(accAs.begin(), accAs.begin() + size_t(T)*D, 0.0f);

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

                for (int si = 0; si < N_BANK_L; ++si) if (il == BANK_LAYERS[si]) {
                    if (keep_X) {
                        k_f32_to_f16<<<(size_t(T)*D+255)/256, 256>>>(d_cur_h, d_h16, size_t(T)*D);
                        CK(cudaMemcpy(cap.X[si].data() + size_t(off)*D, d_h16, size_t(T)*D*2, cudaMemcpyDeviceToHost));
                    }
                    gemm_f32(QM.cub, d_cur_h, d_rf[si], d_blgt, T, NE_L, D);
                    std::vector<float> hl(size_t(T)*NE_L), hsw(T, 1.0f);
                    std::vector<int> hbe(T), hbes(T);
                    CK(cudaMemcpy(hl.data(), d_blgt, size_t(T)*NE_L*4, cudaMemcpyDeviceToHost));
                    for (int t = 0; t < T; ++t) {
                        int be = 0; float bs = -1e30f;
                        for (int e = 0; e < NE_L; ++e) if (hl[size_t(t)*NE_L+e] > bs) { bs = hl[size_t(t)*NE_L+e]; be = e; }
                        hbe[t] = be;
                        hbes[t] = (be + 137 + t * 29) % NE_L;
                    }
                    CK(cudaMemcpy(d_bse, hbe.data(), T*4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_bses, hbes.data(), T*4, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_bsw, hsw.data(), T*4, cudaMemcpyHostToDevice));
                    int kind = int(A.bh.kinds[si]);
                    k_t5_native_moe_fwd<<<T, 256>>>(A.d_layer[si], kind, A.bh.exp_strides[si], A.bh.gate_strides[si],
                                                    A.d_layer[si], kind, A.bh.exp_strides[si], A.bh.gate_strides[si],
                                                    d_cur_h, d_bse, d_bsw, A.d_s512, A.d_s2048, nullptr, nullptr, nullptr, d_yb, T);
                    k_t5_native_moe_fwd<<<T, 256>>>(A.d_layer[si], kind, A.bh.exp_strides[si], A.bh.gate_strides[si],
                                                    A.d_layer[si], kind, A.bh.exp_strides[si], A.bh.gate_strides[si],
                                                    d_cur_h, d_bses, d_bsw, A.d_s512, A.d_s2048, nullptr, nullptr, nullptr, d_ybs, T);
                    std::vector<float> hy(size_t(T)*D), hys(size_t(T)*D);
                    CK(cudaMemcpy(hy.data(), d_yb, size_t(T)*D*4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hys.data(), d_ybs, size_t(T)*D*4, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < size_t(T)*D; ++i) { accA[i] += hy[i]; accAs[i] += hys[i]; }
                    if (si == 6 || si == 7) {
                        for (size_t i = 0; i < size_t(T)*D; ++i) { acc67[i] += hy[i]; acc67s[i] += hys[i]; }
                    }
                    if (si == 7) {
                        for (size_t i = 0; i < size_t(T)*D; ++i) {
                            cap.Y_L7_s1[size_t(off)*D+i] = __float2half(hy[i]);
                            cap.Y_L7_s1_sh[size_t(off)*D+i] = __float2half(hys[i]);
                        }
                    }
                }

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
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_shexp.weight").w, d_sg, T, FF_SHEXP, D);
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_up_shexp.weight").w, d_su, T, FF_SHEXP, D);
                k_swiglu_fwd<<<(T*FF_SHEXP+255)/256, 256>>>(d_sg, d_su, d_sh, T*FF_SHEXP);
                gemm_f32(QM.cub, d_sh, QM.P(p+"ffn_down_shexp.weight").w, d_sd, T, D, FF_SHEXP);
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_inp_shexp.weight").w, d_sdot, T, 1, D);
                k_shexp_gate_add_fwd<<<(T*D+255)/256, 256>>>(d_sd, d_sdot, d_moe, d_ssig, T, D);
                k_hc_combine_fwd<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_moe, d_inj, T, D, HC_MULT);
            }
            for (size_t i = 0; i < size_t(T)*D; ++i) {
                cap.Y_L67_s1[size_t(off)*D+i] = __float2half(acc67[i]);
                cap.Y_L67_s1_sh[size_t(off)*D+i] = __float2half(acc67s[i]);
                cap.Y_all_s1[size_t(off)*D+i] = __float2half(accA[i]);
                cap.Y_all_s1_sh[size_t(off)*D+i] = __float2half(accAs[i]);
            }
        }
        printf("  [capture %s] %u total_T in %.1fs\n", lbl, tr.total_T,
               std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
        cudaFree(d_res);cudaFree(d_xn);cudaFree(d_ir);cudaFree(d_li);cudaFree(d_lo);cudaFree(d_inj);cudaFree(d_gate);
        cudaFree(d_cur);cudaFree(d_cur_h);cudaFree(d_x16);cudaFree(d_h16);cudaFree(d_qkvz);cudaFree(d_ba);cudaFree(d_ps);
        cudaFree(d_qkvs);cudaFree(d_qn);cudaFree(d_kn);cudaFree(d_l2ir);cudaFree(d_ao);cudaFree(d_ri);cudaFree(d_bo);
        cudaFree(d_qfull);cudaFree(d_kcur);cudaFree(d_vcur);cudaFree(d_qu);cudaFree(d_qw);cudaFree(d_qi);cudaFree(d_ki);
        cudaFree(d_qg);cudaFree(d_kg);cudaFree(d_rl);cudaFree(d_st);cudaFree(d_se);cudaFree(d_sw);cudaFree(d_perm);
        cudaFree(d_active_exp);cudaFree(d_eg);cudaFree(d_eu);cudaFree(d_eh);cudaFree(d_eh_f);cudaFree(d_ed);cudaFree(d_moe);
        cudaFree(d_yb);cudaFree(d_ybs);cudaFree(d_blgt);cudaFree(d_bsw);cudaFree(d_bse);cudaFree(d_bses);
        cudaFree(d_wg);cudaFree(d_wu);cudaFree(d_wd);cudaFree(d_xp);cudaFree(d_yp);cudaFree(d_sg);cudaFree(d_su);
        cudaFree(d_sh);cudaFree(d_sd);cudaFree(d_sdot);cudaFree(d_ssig);cudaFree(d_ple_emb);cudaFree(d_ple_k);
        cudaFree(d_ple_v);cudaFree(d_ple_kn);cudaFree(d_ple_qn);cudaFree(d_ple_g);cudaFree(d_ple_ng);cudaFree(d_ple_sd);
        cudaFree(d_ple_sg);cudaFree(d_ple_ps);
        return cap;
    };

    QCap cap_g = capture_qcap(tr_g, false, "guard");
    QCap cap_v = capture_qcap(tr_v, true,  "val");
    for (int si = 0; si < N_BANK_L; ++si) { cudaFree(d_r16[si]); cudaFree(d_rf[si]); }

    // CHECK A: Coordinate alignment cos(bm[m].x_moe_in, X_q40[2m|2m+1]) at S=16 LAST anchors on val
    printf("\n--- CHECK A: COORDINATE ALIGNMENT (val S=16 LAST anchors) ---\n");
    size_t chk_cur = 0;
    double cdot[N_UP_M][2]={}, cx2[N_UP_M]={}, cq2[N_UP_M][2]={};
    for (uint32_t q = 0; q < tr_v.n_seqs; ++q) {
        int off = tr_v.seq_off[q], T = tr_v.seq_len[q], Tup = T / CHUNK_S;
        for (int c = 0; c < Tup; ++c) {
            int pos = off + c * CHUNK_S + (CHUNK_S - 1);
            for (int m = 0; m < N_UP_M; ++m) {
                const float* xm = val_x_moe[m].data() + (chk_cur + c) * D;
                double sxx = 0; for (int d = 0; d < D; ++d) sxx += double(xm[d])*xm[d];
                cx2[m] += sxx;
                for (int s = 0; s < 2; ++s) {
                    const __half* xq = cap_v.X[2*m+s].data() + size_t(pos)*D;
                    double sd=0, sq=0;
                    for (int d = 0; d < D; ++d) { double vq=__half2float(xq[d]); sd += double(xm[d])*vq; sq += vq*vq; }
                    cdot[m][s] += sd; cq2[m][s] += sq;
                }
            }
        }
        chk_cur += size_t(Tup);
    }
    for (int m = 0; m < N_UP_M; ++m) {
        double c0 = cdot[m][0] / std::max(1e-30, std::sqrt(cx2[m]*cq2[m][0]));
        double c1 = cdot[m][1] / std::max(1e-30, std::sqrt(cx2[m]*cq2[m][1]));
        printf("  M%d: cos(x_moe_in, X_q40[L%02d])=%+.4f | cos(x_moe_in, X_q40[L%02d])=%+.4f\n",
               m, BANK_LAYERS[2*m], c0, BANK_LAYERS[2*m+1], c1);
    }

    // CHECK C: Ridge residual probe Z_hat = Z_t5 + Y_feat @ W_probe -> evaluate dense_2P & top1 on val
    printf("\n--- CHECK C: ORACLE CEILING (ridge probe fitted on guard=%u, eval on val=%u) ---\n", tr_g.n_valid, tr_v.n_valid);
    cusolverDnHandle_t cusol; cusolverDnCreate(&cusol);
    float *d_G, *d_B, *d_X, *d_Y, *d_R, *d_Z, *d_lg; int* d_info;
    CK(cudaMalloc(&d_G, size_t(D)*D*4)); CK(cudaMalloc(&d_B, size_t(D)*RO_DIM*4));
    CK(cudaMalloc(&d_X, size_t(D)*RO_DIM*4));
    CK(cudaMalloc(&d_Y, size_t(MS)*D*4)); CK(cudaMalloc(&d_R, size_t(MS)*RO_DIM*4));
    CK(cudaMalloc(&d_Z, size_t(MS)*RO_DIM*4)); CK(cudaMalloc(&d_lg, size_t(MS)*V32*4));
    CK(cudaMalloc(&d_info, 4));
    int lwork = 0;
    cusolverDnSpotrf_bufferSize(cusol, CUBLAS_FILL_MODE_UPPER, D, d_G, D, &lwork);
    float* d_work; CK(cudaMalloc(&d_work, size_t(lwork)*4));

    auto eval_z_nll = [&](const std::vector<float>& Z_all, double& out_nll, double& out_t1) {
        double snll = 0; int ok1 = 0, nv = 0;
        std::vector<float> hlg(size_t(MS)*V32);
        for (uint32_t q = 0; q < tr_v.n_seqs; ++q) {
            int off = tr_v.seq_off[q], T = tr_v.seq_len[q];
            if (T <= 0 || T > MS) continue;
            CK(cudaMemcpy(d_Z, Z_all.data() + size_t(off)*RO_DIM, size_t(T)*RO_DIM*4, cudaMemcpyHostToDevice));
            const float* zq = maybe_qact_t5(d_Z, W.act_q, T, RO_DIM, act_qat);
            gemm_f32(M.cub, zq, A.fa.d_W_ro_2p, d_lg, T, V32, RO_DIM);
            k_add_vec_rows<<<(size_t(T)*V32+255)/256, 256>>>(d_lg, A.fa.d_bvocab, T, V32);
            CK(cudaMemcpy(hlg.data(), d_lg, size_t(T)*V32*4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                if (!tr_v.valid[off + t]) continue;
                int tgt = tr_v.tgts[off + t];
                const float* lr = hlg.data() + size_t(t)*V32;
                float mx = -1e30f; int best = 0;
                for (int v = 0; v < V32; ++v) if (lr[v] > mx) { mx = lr[v]; best = v; }
                double se = 0; for (int v = 0; v < V32; ++v) se += std::exp(double(lr[v] - mx));
                snll += double(mx) + std::log(se) - double(lr[tgt]);
                if (best == tgt) ok1++;
                nv++;
            }
        }
        out_nll = snll / std::max(1, nv);
        out_t1 = 100.0 * double(ok1) / std::max(1, nv);
    };

    double base_nll = 0, base_t1 = 0;
    eval_z_nll(Z_t5_v, base_nll, base_t1);
    printf("  [BASELINE Z_t5 alone]        dense_2P=%.4f top1=%.2f%%\n", base_nll, base_t1);

    auto build_shifted = [&](const DiagTraj& tr, const std::vector<__half>& Y_s1, int stride, bool causal_prev,
                             std::vector<float>& Y_out) {
        Y_out.assign(size_t(tr.total_T) * D, 0.0f);
        for (uint32_t q = 0; q < tr.n_seqs; ++q) {
            int off = tr.seq_off[q], T = tr.seq_len[q];
            for (int t = 0; t < T; ++t) {
                int src_t = t;
                if (causal_prev) {
                    int cp = (t / stride) - 1;
                    if (cp < 0) continue;
                    src_t = cp * stride + (stride - 1);
                }
                const __half* sp = Y_s1.data() + size_t(off + src_t)*D;
                float* dp = Y_out.data() + size_t(off + t)*D;
                for (int d = 0; d < D; ++d) dp[d] = __half2float(sp[d]);
            }
        }
    };

    auto run_probe = [&](const char* lbl, const std::vector<__half>& Yg_s1, const std::vector<__half>& Yv_s1,
                         int stride, bool causal_prev) {
        std::vector<float> Yg, Yv;
        build_shifted(tr_g, Yg_s1, stride, causal_prev, Yg);
        build_shifted(tr_v, Yv_s1, stride, causal_prev, Yv);
        CK(cudaMemset(d_G, 0, size_t(D)*D*4));
        CK(cudaMemset(d_B, 0, size_t(D)*RO_DIM*4));
        float one = 1.0f;
        for (uint32_t q = 0; q < tr_g.n_seqs; ++q) {
            int off = tr_g.seq_off[q], T = tr_g.seq_len[q];
            if (T <= 0 || T > MS) continue;
            // Residual target R = Z_q40 - Z_t5 (masked to valid tokens)
            std::vector<float> R_h(size_t(T)*RO_DIM, 0.0f);
            for (int t = 0; t < T; ++t) {
                if (!tr_g.valid[off + t]) continue;
                for (int k = 0; k < RO_DIM; ++k)
                    R_h[size_t(t)*RO_DIM + k] = Z_q40_g[size_t(off+t)*RO_DIM+k] - Z_t5_g[size_t(off+t)*RO_DIM+k];
            }
            CK(cudaMemcpy(d_Y, Yg.data() + size_t(off)*D, size_t(T)*D*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_R, R_h.data(), size_t(T)*RO_DIM*4, cudaMemcpyHostToDevice));
            // G += Y^T Y (col-major: Y row-major [T,D] == col-major [D,T], so Y * Y^T = (Y_row)^T Y_row)
            CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, D, T, &one, d_Y, D, d_Y, D, &one, d_G, D));
            // B += Y^T R (row-major [D,RO_DIM] == col-major [RO_DIM,D], store col-major [RO_DIM,D] -> solve transposed? use host pack or B col-major [D,RO_DIM]!)
            // Wait: Spotrs solves A X = B with A [D,D] col-major and B [D,RO_DIM] col-major!
            // So compute B_col[d, k] = sum_t Y[t,d]*R[t,k] -> Y_col [D,T] * (R_col [RO_DIM,T])^T!
            CB(cublasSgemm(M.cub, CUBLAS_OP_N, CUBLAS_OP_T, D, RO_DIM, T, &one, d_Y, D, d_R, RO_DIM, &one, d_B, D));
        }
        std::vector<float> hG(size_t(D)*D); CK(cudaMemcpy(hG.data(), d_G, hG.size()*4, cudaMemcpyDeviceToHost));
        double tr_g_sum = 0; for (int d = 0; d < D; ++d) tr_g_sum += double(hG[size_t(d)*D + d]);
        float lam = float(std::max(1e-3, 0.01 * tr_g_sum / D));
        for (int d = 0; d < D; ++d) hG[size_t(d)*D + d] += lam;
        CK(cudaMemcpy(d_G, hG.data(), hG.size()*4, cudaMemcpyHostToDevice));
        cusolverDnSpotrf(cusol, CUBLAS_FILL_MODE_UPPER, D, d_G, D, d_work, lwork, d_info);
        int info = 0; CK(cudaMemcpy(&info, d_info, 4, cudaMemcpyDeviceToHost));
        cusolverDnSpotrs(cusol, CUBLAS_FILL_MODE_UPPER, D, RO_DIM, d_G, D, d_B, D, d_info);
        // Now d_B is W_col [D, RO_DIM] == W_row^T [RO_DIM, D] -> dZ_row [T, RO_DIM] = Y_row [T, D] * W_col^T?
        // In col-major: dZ_col [RO_DIM, T] = (W_col [D, RO_DIM])^T * Y_col [D, T]
        std::vector<float> Z_hat = Z_t5_v;
        double rss = 0, tss = 0;
        std::vector<float> hdz(size_t(MS)*RO_DIM);
        for (uint32_t q = 0; q < tr_v.n_seqs; ++q) {
            int off = tr_v.seq_off[q], T = tr_v.seq_len[q];
            if (T <= 0 || T > MS) continue;
            CK(cudaMemcpy(d_Y, Yv.data() + size_t(off)*D, size_t(T)*D*4, cudaMemcpyHostToDevice));
            float zero = 0.0f;
            CB(cublasSgemm(M.cub, CUBLAS_OP_T, CUBLAS_OP_N, RO_DIM, T, D, &one, d_B, D, d_Y, D, &zero, d_Z, RO_DIM));
            CK(cudaMemcpy(hdz.data(), d_Z, size_t(T)*RO_DIM*4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < RO_DIM; ++k) {
                    float pred_z = Z_t5_v[size_t(off+t)*RO_DIM + k] + hdz[size_t(t)*RO_DIM + k];
                    Z_hat[size_t(off+t)*RO_DIM + k] = pred_z;
                    if (tr_v.valid[off+t]) {
                        double r0 = double(Z_q40_v[size_t(off+t)*RO_DIM+k]) - double(Z_t5_v[size_t(off+t)*RO_DIM+k]);
                        double r1 = double(Z_q40_v[size_t(off+t)*RO_DIM+k]) - double(pred_z);
                        tss += r0*r0; rss += r1*r1;
                    }
                }
            }
        }
        double r2 = 1.0 - rss / std::max(1e-30, tss);
        double nll = 0, t1 = 0;
        eval_z_nll(Z_hat, nll, t1);
        printf("  [%-24s] info=%d R2_dZ=%+.4f | dense_2P=%.4f (%+.4f vs base) | top1=%.2f%% (%+.2f pp)\n",
               lbl, info, r2, nll, nll - base_nll, t1, t1 - base_t1);
        fflush(stdout);
    };

    run_probe("S=16 LAST(c-1) L33+L38",  cap_g.Y_L67_s1,    cap_v.Y_L67_s1,    16, true);
    run_probe("S=16 LAST(c-1) SHUF",     cap_g.Y_L67_s1_sh, cap_v.Y_L67_s1_sh, 16, true);
    run_probe("S=4  LAST(c-1) L33+L38",  cap_g.Y_L67_s1,    cap_v.Y_L67_s1,     4, true);
    run_probe("S=4  LAST(c-1) SHUF",     cap_g.Y_L67_s1_sh, cap_v.Y_L67_s1_sh,  4, true);
    run_probe("S=1  (t)       L33+L38",  cap_g.Y_L67_s1,    cap_v.Y_L67_s1,     1, false);
    run_probe("S=1  (t)       SHUF",     cap_g.Y_L67_s1_sh, cap_v.Y_L67_s1_sh,  1, false);
    run_probe("S=1  (t)       L38 only", cap_g.Y_L7_s1,     cap_v.Y_L7_s1,      1, false);
    run_probe("S=1  (t)       L38 SHUF", cap_g.Y_L7_s1_sh,  cap_v.Y_L7_s1_sh,   1, false);
    run_probe("S=1  (t)       ALL 8 L",  cap_g.Y_all_s1,    cap_v.Y_all_s1,     1, false);
    run_probe("S=1  (t)       ALL8 SHUF",cap_g.Y_all_s1_sh, cap_v.Y_all_s1_sh,  1, false);

    cusolverDnDestroy(cusol);
    cudaFree(d_G);cudaFree(d_B);cudaFree(d_X);cudaFree(d_Y);cudaFree(d_R);cudaFree(d_Z);cudaFree(d_lg);cudaFree(d_info);cudaFree(d_work);
    printf("=== T5_BANK_DIAG_DONE ===\n");
    return 0;
}

} // namespace t5

#ifndef T5_AS_LIB
int main(int argc, char** argv) {
    using namespace t5;
    std::string mode = "chunk-oracle";
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string readout = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string uord_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/uord_250m";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string s3_ckpt = "/mnt/nvme2tb/claude/uor-native/runs/t4v2-logit-s3/t4v2_logit_s3_int4.bin";
    std::string init_ckpt = "";
    std::string out_ckpt = "t5_ckpt.bin";
    std::string traj_dir = "/mnt/nvme2tb/claude/uor-native/runs/t4-qwen-s3-proj";
    int steps = 1000, eval_every = 250, act_qat = 4, act_qat_start = 0, use_bank = 1, use_lo = 1, chunk_mode = 0;
    int s3_g0 = 200, s3_g1 = 450, s3_g2 = 700;
    float lr_peak = 1e-3f;
    bool eval_shuf_bank = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--eval-stdio") mode = "eval-stdio";
        else if (a == "--model-dir" && i+1<argc) model_dir = argv[++i];
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) readout = argv[++i];
        else if (a == "--uord" && i+1<argc) uord_dir = argv[++i];
        else if (a == "--data" && i+1<argc) data_path = argv[++i];
        else if (a == "--traj-dir" && i+1<argc) traj_dir = argv[++i];
        else if (a == "--warmstart-s3-ckpt" && i+1<argc) s3_ckpt = argv[++i];
        else if (a == "--init-ckpt" && i+1<argc) init_ckpt = argv[++i];
        else if (a == "--out-ckpt" && i+1<argc) out_ckpt = argv[++i];
        else if (a == "--ckpt" && i+1<argc) init_ckpt = argv[++i];
        else if (a == "--steps" && i+1<argc) steps = std::atoi(argv[++i]);
        else if (a == "--eval-every" && i+1<argc) eval_every = std::atoi(argv[++i]);
        else if (a == "--act-qat" && i+1<argc) act_qat = std::atoi(argv[++i]);
        else if (a == "--act-qat-start" && i+1<argc) act_qat_start = std::atoi(argv[++i]);
        else if (a == "--use-bank" && i+1<argc) use_bank = std::atoi(argv[++i]);
        else if (a == "--use-lo" && i+1<argc) use_lo = std::atoi(argv[++i]);
        else if (a == "--chunk-mode" && i+1<argc) chunk_mode = (std::string(argv[++i]) == "last") ? 1 : 0;
        else if (a == "--lr" && i+1<argc) lr_peak = float(std::atof(argv[++i]));
        else if (a == "--eval-shuf-bank") eval_shuf_bank = true;
        else if (a == "--s3-grow" && i+1<argc) {
            sscanf(argv[++i], "%d,%d,%d", &s3_g0, &s3_g1, &s3_g2);
        }
    }
    if (mode == "chunk-oracle") return run_chunk_oracle(model_dir, data_path, bank, readout);
    if (mode == "gradcheck")    return run_gradcheck(bank, readout, act_qat, chunk_mode);
    if (mode == "warmstart")    return run_warmstart(bank, readout, s3_ckpt, out_ckpt, chunk_mode);
    if (mode == "train")        return run_train(bank, readout, uord_dir, data_path, init_ckpt, out_ckpt,
                                                 steps, eval_every, act_qat, use_bank, use_lo,
                                                 chunk_mode, s3_g0, s3_g1, s3_g2, lr_peak, eval_shuf_bank,
                                                 act_qat_start);
    if (mode == "eval-stdio")   return run_eval_stdio(bank, readout, init_ckpt, act_qat, use_bank, use_lo);
    if (mode == "bank-diag")    return run_bank_diag(model_dir, bank, readout, init_ckpt, traj_dir, act_qat);
    fprintf(stderr, "unknown --mode %s\n", mode.c_str());
    return 1;
}
#endif
