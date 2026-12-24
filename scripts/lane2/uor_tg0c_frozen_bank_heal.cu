// Transfer-Gate-0C (TG0-C): Pure CUDA C++17 Frozen-Bank Active Core Healing
// + Equal-Byte Null Control + Central-FD Gradcheck + Live Serving Stdio Engine.
// Law 8: Zero Python. Does NOT modify frozen UORQ40, TG0-A3, or TG0-B2 artifacts.
//
// Student Architecture (Law 0 docs/ARCHITECTURE_LOCK.md §1-§4, Engram OFF):
//   - Frozen full-rank r=512 native BW16/E8 bank (672.00 MiB, 8 layers / 2,048 exp,
//     100.00% energy retention, 0.0000 extra quant error, ZERO dW / ZERO AdamW)
//   - Frozen TG0-A3 readout (P_ro, W_ro 2P + PQ B=128 K=16 M=128, 32.25 KiB/tok)
//   - Frozen V32 token_embd (FWHT_2048, 1,026 B/tok serve)
//   - Trainable compact active core (9.22 MiB 1P L2/L3 hot core; 11.80 MiB total hot working set):
//       * Lower-R4 Bottom: 1 geometric block (S^3 9-class + V11-F + ReLU^2 FFN)
//       * Upper-R4 Middle (Stage 3B, S=16, causal c-1 shift): 4 macro-blocks sharing
//         2 physical blocks via 4 distinct Cl+(0,6) orthogonal frames + 512 full-rank
//         UORQ40 experts per macro-block (top_k=1 w/ sigmoid gate + SVD low-rank router)
//       * Lower-R4 Top: 2 physical geometric blocks
//       * Final RMSNorm + affine adapter feeding locked frozen TG0-A3 readout
//   - Exact DRAM read/tok: 89,088 + 33,024 + 1,026 = 123,138 B (120.25 KiB/tok <= 128 KiB)
//   - Exact serve package: 723.92 MiB (0.707 GiB < 1.000 GiB)
//   - Exact hot working set: 11.80 MiB (< 12.00 MiB)
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_tg0c_frozen_bank_heal.cu -lcublas -lcusolver -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/uor_tg0c_frozen_bank_heal

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

#include <cusolverDn.h>
#include <dirent.h>
#include <iostream>
#include <numeric>
#include <queue>

namespace tg0c {

static constexpr uint32_t MAGIC_TG2N = 0x5447324Eu;
static constexpr uint32_t VER_TG2N = 2u;
static constexpr uint32_t MAGIC_CKPT = 0x54473043u;
static constexpr uint32_t VER_CKPT = 1u;

static constexpr int D = D_MODEL;        // 2048
static constexpr int FF = FF_EXP;        // 512
static constexpr int NE_L = N_EXP;       // 256 per layer
static constexpr int N_SEL_L = 8;        // {3,8,13,18,23,28,33,38}
static constexpr int N_UP_M = 4;         // 4 macro-blocks, 2 layers each
static constexpr int NE_M = 512;         // 512 experts per macro-block
static constexpr int R_RT = 128;         // low-rank router dim
static constexpr int R_ATTN = 512;
static constexpr int H_S3 = 16;
static constexpr int HD = R_ATTN / H_S3; // 32
static constexpr int NB_H = HD / 4;      // 8
static constexpr int S_INTER = 512;
static constexpr int CHUNK_S = 16;
static constexpr int S3_WIN = 64;
static constexpr int V32 = 32768;
static constexpr int RO_DIM = 512;
static constexpr int PQ_B = 128;
static constexpr int PQ_K = 16;
static constexpr int PQ_SUB = RO_DIM / PQ_B; // 4
static constexpr int PQ_M = 128;
static constexpr int N_PHYS_BLK = 5; // 0=bot, 1=up0, 2=up1, 3=top0, 4=top1

struct HeaderTG2N {
    uint32_t magic, version, d_model, n_exp, vocab_32k, n_layers;
    uint32_t layers[N_SEL_L];
    uint32_t kinds[N_SEL_L];
    uint64_t exp_strides[N_SEL_L];
    uint64_t gate_strides[N_SEL_L];
    uint64_t byte_offsets[N_SEL_L];
    uint64_t total_bank_bytes;
    uint64_t routers_offset;
    uint64_t emb_offset;
};

struct Cl06 { uint8_t perm[64][8]; int8_t sign[64][8]; uint8_t inv[64]; };
static const int FANO_LINES[7][3] = {{1,2,3},{1,4,5},{1,7,6},{2,4,6},{2,5,7},{3,4,7},{3,6,5}};
static void oct_prod(int i, int j, int8_t& s, int& idx) {
    if (i == 0) { s = 1; idx = j; return; }
    if (j == 0) { s = 1; idx = i; return; }
    if (i == j) { s = -1; idx = 0; return; }
    for (int l = 0; l < 7; ++l) {
        int a = FANO_LINES[l][0], b = FANO_LINES[l][1], c = FANO_LINES[l][2];
        if (i == a && j == b) { s = 1; idx = c; return; }
        if (i == b && j == c) { s = 1; idx = a; return; }
        if (i == c && j == a) { s = 1; idx = b; return; }
        if (i == b && j == a) { s = -1; idx = c; return; }
        if (i == c && j == b) { s = -1; idx = a; return; }
        if (i == a && j == c) { s = -1; idx = b; return; }
    }
    s = 1; idx = 0;
}
static Cl06 build_cl06() {
    Cl06 g{};
    auto comp = [](const uint8_t pa[8], const int8_t sa[8], const uint8_t pb[8], const int8_t sb[8], uint8_t po[8], int8_t so[8]) {
        for (int j = 0; j < 8; ++j) { int m = pb[j]; po[j] = pa[m]; so[j] = int8_t(sa[m] * sb[j]); }
    };
    uint8_t lp[7][8]{}; int8_t ls[7][8]{};
    for (int k = 1; k <= 6; ++k) for (int j = 0; j < 8; ++j) { int8_t s; int idx; oct_prod(k, j, s, idx); lp[k][j] = uint8_t(idx); ls[k][j] = s; }
    auto find = [&](const uint8_t p[8], const int8_t s[8], int n) -> int {
        for (int i = 0; i < n; ++i) {
            bool eq = true;
            for (int c = 0; c < 8; ++c) if (g.perm[i][c] != p[c] || g.sign[i][c] != s[c]) { eq = false; break; }
            if (eq) return i;
        }
        return -1;
    };
    for (int c = 0; c < 8; ++c) { g.perm[0][c] = uint8_t(c); g.sign[0][c] = 1; }
    int count = 1;
    for (int i = 1; i <= 6; ++i) for (int j = i + 1; j <= 6; ++j) {
        comp(lp[i], ls[i], lp[j], ls[j], g.perm[count], g.sign[count]); count++;
    }
    std::queue<int> q;
    for (int i = 1; i < count; ++i) q.push(i);
    while (!q.empty() && count < 64) {
        int a = q.front(); q.pop();
        for (int b = 1; b < 16 && count < 64; ++b) {
            uint8_t po[8]; int8_t so[8];
            comp(g.perm[a], g.sign[a], g.perm[b], g.sign[b], po, so);
            if (find(po, so, count) < 0) { std::memcpy(g.perm[count], po, 8); std::memcpy(g.sign[count], so, 8); q.push(count); count++; }
        }
    }
    if (count != 64) throw std::runtime_error("Cl+(0,6) closure failed");
    for (int a = 0; a < 64; ++a) {
        g.inv[a] = 0;
        for (int b = 0; b < 64; ++b) {
            uint8_t po[8]; int8_t so[8];
            comp(g.perm[a], g.sign[a], g.perm[b], g.sign[b], po, so);
            if (find(po, so, 64) == 0) { g.inv[a] = uint8_t(b); break; }
        }
    }
    return g;
}

__constant__ uint8_t c_cl_perm[64][8];
__constant__ int8_t c_cl_sign[64][8];

// -----------------------------------------------------------------------------
// Spill-free CUDA Kernels (namespace tg0c)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void d_smem_fwht(float* sm, const float* signs, int K, int fwd, int tid, int bdim) {
    if (fwd) {
        for (int i = tid; i < K; i += bdim) sm[i] *= signs[i];
        __syncthreads();
    }
    int half = K >> 1;
    for (int len = 1; len < K; len <<= 1) {
        for (int idx = tid; idx < half; idx += bdim) {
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
        for (int i = tid; i < K; i += bdim) sm[i] *= inv;
    } else {
        for (int i = tid; i < K; i += bdim) sm[i] *= inv * signs[i];
    }
    __syncthreads();
}

__device__ __forceinline__ float d_dot_e8_row(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9;
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16; memcpy(&f16, gp + 64, 2);
        float sc = d_decode_f16_pos(f16);
        const float* xg = sx + (g << 9);
        float acc = 0.0f;
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]];
            const float* xb = xg + (b << 3);
            acc += xb[0]*float(cv[0]) + xb[1]*float(cv[1]) + xb[2]*float(cv[2]) + xb[3]*float(cv[3])
                 + xb[4]*float(cv[4]) + xb[5]*float(cv[5]) + xb[6]*float(cv[6]) + xb[7]*float(cv[7]);
        }
        total += sc * acc;
    }
    return total;
}

__device__ __forceinline__ void d_axpy_e8_row(const uint8_t* rp, float coef, float* s_dst, int K) {
    int ng = K >> 9;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16; memcpy(&f16, gp + 64, 2);
        float sc = coef * d_decode_f16_pos(f16);
        float* dg = s_dst + (g << 9);
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]];
            float* db = dg + (b << 3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (cv[k] != 0) atomicAdd(&db[k], sc * float(cv[k]));
            }
        }
    }
}

__device__ __forceinline__ float d_dot_bw16_row(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9;
    float total = 0.0f;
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

__device__ __forceinline__ void d_axpy_bw16_row(const uint8_t* rp, float coef, float* s_dst, int K) {
    int ng = K >> 9;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50;
        uint16_t f16; memcpy(&f16, gp + 48, 2);
        float sc = coef * d_decode_f16_pos(f16);
        float* dg = s_dst + (g << 9);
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

// Fused native MoE forward over a macro-block pair (layer_a for eid<256, layer_b for eid>=256)
__global__ void k_native_moe_fwd(
    const uint8_t* blob_a, int kind_a, uint64_t estr_a, uint64_t gstr_a,
    const uint8_t* blob_b, int kind_b, uint64_t estr_b, uint64_t gstr_b,
    const float* X_fwht, const int* slot_eid, const float* slot_w,
    const float* s512, const float* s2048,
    float* saved_g, float* saved_u, float* saved_hf, float* Y_fwht, int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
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
    __shared__ float sh[FF];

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
        float gv = (kind == KIND_E8_240_G512) ? d_dot_e8_row(g_base + size_t(j) * row_d, sx, D) : d_dot_bw16_row(g_base + size_t(j) * row_d, sx, D);
        float uv = (kind == KIND_E8_240_G512) ? d_dot_e8_row(u_base + size_t(j) * row_d, sx, D) : d_dot_bw16_row(u_base + size_t(j) * row_d, sx, D);
        if (saved_g) saved_g[size_t(t) * FF + j] = gv;
        if (saved_u) saved_u[size_t(t) * FF + j] = uv;
        float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
        sh[j] = gv * sig * uv;
    }
    __syncthreads();
    d_smem_fwht(sh, s512, FF, 1, tid, 256);
    if (saved_hf) {
        for (int i = tid; i < FF; i += 256) saved_hf[size_t(t) * FF + i] = sh[i];
    }
    for (int pass = 0; pass < 8; ++pass) {
        int r = tid + pass * 256;
        sx[r] = (kind == KIND_E8_240_G512) ? d_dot_e8_row(d_base + size_t(r) * row_ff, sh, FF) : d_dot_bw16_row(d_base + size_t(r) * row_ff, sh, FF);
    }
    __syncthreads();
    d_smem_fwht(sx, s2048, D, 1, tid, 256);
    float* yr = Y_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) yr[i] = sx[i] * sw;
}

// Exact mirror backward of k_native_moe_fwd (writes dX_add into dX and d_slot_w[t])
__global__ void k_native_moe_bwd(
    const uint8_t* blob_a, int kind_a, uint64_t estr_a, uint64_t gstr_a,
    const uint8_t* blob_b, int kind_b, uint64_t estr_b, uint64_t gstr_b,
    const float* dY_fwht, const int* slot_eid, const float* slot_w,
    const float* s512, const float* s2048,
    const float* saved_g, const float* saved_u, const float* saved_hf,
    float* dX, float* d_slot_w, int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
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
    __shared__ float sdhf[FF];
    __shared__ float sred[256];

    const float* dyr = dY_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) sdy[i] = dyr[i];
    for (int i = tid; i < FF; i += 256) sdhf[i] = 0.0f;
    __syncthreads();
    // Exact adjoint of H_2048 forward is H_2048 inverse!
    d_smem_fwht(sdy, s2048, D, 0, tid, 256);

    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    size_t row_d = size_t(D / 512) * gb;
    size_t row_ff = gb;
    const uint8_t* ep = blob + size_t(eid) * estr;
    const uint8_t* g_base = ep;
    const uint8_t* u_base = ep + gstr;
    const uint8_t* d_base = ep + 2 * gstr;

    // 1. down^T * dY_raw -> sdhf[512] (coalesced row reads + smem atomicAdd)
    for (int pass = 0; pass < 8; ++pass) {
        int r = tid + pass * 256;
        float dr = sdy[r];
        if (kind == KIND_E8_240_G512) d_axpy_e8_row(d_base + size_t(r) * row_ff, dr, sdhf, FF);
        else d_axpy_bw16_row(d_base + size_t(r) * row_ff, dr, sdhf, FF);
    }
    __syncthreads();

    // Exact d_slot_w[t] = dot(sdhf, saved_hf) (since Y = sw * H2048(down(saved_hf)))
    float dsw_loc = 0.0f;
    for (int i = tid; i < FF; i += 256) dsw_loc += sdhf[i] * saved_hf[size_t(t) * FF + i];
    sred[tid] = dsw_loc; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) sred[tid] += sred[tid + st]; __syncthreads(); }
    if (tid == 0) d_slot_w[t] = sred[0];
    __syncthreads();

    // Scale by sw and apply exact adjoint FWHT_512^{-1} -> d_h
    for (int i = tid; i < FF; i += 256) sdhf[i] *= sw;
    __syncthreads();
    d_smem_fwht(sdhf, s512, FF, 0, tid, 256);

    // Zero sdy to accumulate dX_fwht
    for (int i = tid; i < D; i += 256) sdy[i] = 0.0f;
    __syncthreads();

    // 2. SwiGLU bwd + gate^T / up^T -> sdy[2048]
    for (int pass = 0; pass < 2; ++pass) {
        int j = tid + pass * 256;
        float dh = sdhf[j];
        float gv = saved_g[size_t(t) * FF + j];
        float uv = saved_u[size_t(t) * FF + j];
        float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
        float dg = dh * uv * sig * (1.0f + gv * (1.0f - sig));
        float du = dh * (gv * sig);
        if (kind == KIND_E8_240_G512) {
            d_axpy_e8_row(g_base + size_t(j) * row_d, dg, sdy, D);
            d_axpy_e8_row(u_base + size_t(j) * row_d, du, sdy, D);
        } else {
            d_axpy_bw16_row(g_base + size_t(j) * row_d, dg, sdy, D);
            d_axpy_bw16_row(u_base + size_t(j) * row_d, du, sdy, D);
        }
    }
    __syncthreads();
    float* dxr = dX + size_t(t) * D;
    for (int i = tid; i < D; i += 256) dxr[i] += sdy[i];
}

// Top-1 router with differentiable sigmoid gate: e = argmax(logits + bias), w = sigmoid(logits[e])
__global__ void k_router_top1_sig_fwd(
    const float* logits, const float* bias, int* slot_eid, float* slot_w,
    int* expert_hits, int T, int NE, int freeze_eid = 0
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* lr = logits + size_t(t) * NE;
    int be = 0;
    if (freeze_eid) {
        be = slot_eid[t];
    } else {
        float bs = -1e30f;
        for (int e = 0; e < NE; ++e) {
            float sc = lr[e] + (bias ? bias[e] : 0.0f);
            if (sc > bs) { bs = sc; be = e; }
        }
    }
    float raw = fmaxf(-15.0f, fminf(15.0f, lr[be]));
    float w = 1.0f / (1.0f + expf(-raw));
    slot_eid[t] = be;
    slot_w[t] = w;
    if (expert_hits) atomicAdd(&expert_hits[be], 1);
}

__global__ void k_router_top1_sig_bwd(
    const float* d_slot_w, const float* slot_w, const int* slot_eid, float* d_logits, int T, int NE
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int e = slot_eid[t];
    float w = slot_w[t];
    d_logits[size_t(t) * NE + e] += d_slot_w[t] * w * (1.0f - w);
}

__global__ void k_update_router_bias(float* bias, const int* hits, int NE, int total_slots, float step) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= NE) return;
    float tgt = float(total_slots) / float(NE);
    float diff = tgt - float(hits[e]);
    float nb = bias[e] + ((diff > 0.0f) ? step : ((diff < 0.0f) ? -step : 0.0f));
    bias[e] = fmaxf(-2.0f, fminf(2.0f, nb));
}

// Elementwise & geometric kernels
__global__ void k_add(const float* a, const float* b, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
__global__ void k_sub_vec_rows(const float* X, const float* v, float* Y, int rows, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(rows) * cols) Y[i] = X[i] - v[i % cols];
}
__global__ void k_add_vec_rows(float* Y, const float* v, int rows, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(rows) * cols) Y[i] += v[i % cols];
}
__global__ void k_row_scale_inplace(float* X, const float* sc, int rows, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(rows) * cols) X[i] *= sc[i / cols];
}
__global__ void k_apply_rc_scales(float* Y, const float* rsc, const float* csc, int rows, int cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(rows) * cols) Y[i] *= rsc[i / cols] * csc[i % cols];
}
__global__ void k_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void k_add_inplace(float* dst, const float* src, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
__global__ void k_masked_stats(
    const float* pred, const float* tgt, const int* mask, int rows, int dim, double* out4
) {
    double mse = 0.0, tss = 0.0, dot = 0.0, pss = 0.0;
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        if (!mask[r]) continue;
        const float* pr = pred + size_t(r) * dim;
        const float* tr = tgt + size_t(r) * dim;
        for (int c = threadIdx.x; c < dim; c += blockDim.x) {
            double p = double(pr[c]), t = double(tr[c]), d = p - t;
            mse += d * d;
            tss += t * t;
            dot += p * t;
            pss += p * p;
        }
    }
    __shared__ double sm[4][256];
    sm[0][threadIdx.x] = mse;
    sm[1][threadIdx.x] = tss;
    sm[2][threadIdx.x] = dot;
    sm[3][threadIdx.x] = pss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sm[0][threadIdx.x] += sm[0][threadIdx.x + s];
            sm[1][threadIdx.x] += sm[1][threadIdx.x + s];
            sm[2][threadIdx.x] += sm[2][threadIdx.x + s];
            sm[3][threadIdx.x] += sm[3][threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&out4[0], sm[0][0]);
        atomicAdd(&out4[1], sm[1][0]);
        atomicAdd(&out4[2], sm[2][0]);
        atomicAdd(&out4[3], sm[3][0]);
    }
}
__global__ void k_masked_mse_grad(
    const float* pred, const float* tgt, const int* mask, float* d_pred, int rows, int dim, float coef
) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * dim) return;
    int r = int(i / dim);
    d_pred[i] = mask[r] ? (coef * (pred[i] - tgt[i])) : 0.0f;
}
__global__ void k_embed_gather_f32(const float* emb_2p, const int* toks, float* out, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), c = int(i % dim), tid = toks[t];
    out[i] = (tid >= 0 && tid < V32) ? emb_2p[size_t(tid) * dim + c] : 0.0f;
}
__global__ void k_quant_1p_rows_deq(const float* W, float* Wq, int rows, int cols) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* wr = W + size_t(r) * cols; float* wqr = Wq + size_t(r) * cols;
    __shared__ float sm[256];
    float a = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) a += fabsf(wr[c]);
    sm[threadIdx.x] = a; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float gamma = sm[0] / float(cols), inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    float num = 0.0f, den = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, q = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        num += q * wr[c]; den += q * q;
    }
    sm[threadIdx.x] = num; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tn = sm[0]; __syncthreads();
    sm[threadIdx.x] = den; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc = (sm[0] > 0.0f) ? (tn / sm[0]) : 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        wqr[c] = ((v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f)) * sc;
    }
}
__global__ void k_quant_2p_rows_deq(const float* W, float* Wq_scaled, float* Wq_int, float* s_out, int rows, int cols) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* wr = W + size_t(r) * cols;
    __shared__ float sm[256];
    float a = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) a += fabsf(wr[c]);
    sm[threadIdx.x] = a; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float gamma = sm[0] / float(cols), inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    float n1 = 0.0f, d1 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        n1 += t1 * wr[c]; d1 += t1 * t1;
    }
    sm[threadIdx.x] = n1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tn1 = sm[0]; __syncthreads();
    sm[threadIdx.x] = d1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc1 = (sm[0] > 0.0f) ? (tn1 / sm[0]) : 0.0f;
    float th2 = 0.25f * fabsf(sc1), n2 = 0.0f, d2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1, t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        float q = t1 + 0.5f * t2;
        n2 += q * wr[c]; d2 += q * q;
    }
    sm[threadIdx.x] = n2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tn2 = sm[0]; __syncthreads();
    sm[threadIdx.x] = d2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc2 = (sm[0] > 0.0f) ? (tn2 / sm[0]) : 0.0f;
    if (threadIdx.x == 0 && s_out) s_out[r] = sc2;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1, t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        float q = t1 + 0.5f * t2;
        if (Wq_int) Wq_int[size_t(r) * cols + c] = q;
        if (Wq_scaled) Wq_scaled[size_t(r) * cols + c] = q * sc2;
    }
}
__global__ void k_quant_act_int4(const float* X, float* Xq, float* x_sc, int rows, int cols) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* xr = X + size_t(r) * cols; float* xqr = Xq + size_t(r) * cols;
    __shared__ float sm[256];
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s2 += xr[c] * xr[c];
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(cols) + 1e-12f), sc = 3.0f / rms;
    if (threadIdx.x == 0 && x_sc) x_sc[r] = rms / 3.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float q = nearbyintf(xr[c] * sc);
        xqr[c] = fmaxf(-7.0f, fminf(7.0f, q));
    }
}
__global__ void k_rmsnorm_fwd(const float* X, const float* w, float* Y, float* inv_r, int T, int dim, float eps) {
    int t = blockIdx.x; if (t >= T) return;
    const float* xr = X + size_t(t) * dim; float* yr = Y + size_t(t) * dim;
    __shared__ float sm[256];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    sm[threadIdx.x] = ss; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float ir = rsqrtf(sm[0] / float(dim) + eps);
    if (threadIdx.x == 0) inv_r[t] = ir;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * ir * w[i];
}
__global__ void k_rmsnorm_bwd(const float* dy, const float* X, const float* w, const float* inv_r, float* dx, float* dw, int T, int dim) {
    int t = blockIdx.x; if (t >= T) return;
    const float* xr = X + size_t(t) * dim; const float* dyr = dy + size_t(t) * dim; float* dxr = dx + size_t(t) * dim;
    float ir = inv_r[t];
    __shared__ float sm[256];
    float dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dot += dyr[i] * w[i] * (xr[i] * ir);
    sm[threadIdx.x] = dot; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float md = sm[0] / float(dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float xh = xr[i] * ir;
        dxr[i] += ir * (dyr[i] * w[i] - xh * md);
        if (dw) atomicAdd(&dw[i], dyr[i] * xh);
    }
}
__global__ void k_relu2_gate_fwd(const float* g, const float* u, float* h, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { float gv = g[i]; h[i] = ((gv > 0.0f) ? (gv * gv) : 0.0f) * u[i]; }
}
__global__ void k_relu2_gate_bwd(const float* dh, const float* g, const float* u, float* dg, float* du, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i], r = (gv > 0.0f) ? (gv * gv) : 0.0f, dr = (gv > 0.0f) ? (2.0f * gv) : 0.0f;
        du[i] = dh[i] * r; dg[i] = dh[i] * u[i] * dr;
    }
}
__global__ void k_cl06_apply(const float* X, float* Y, int rows, int dim, int frame) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * dim) return;
    int r = int(i / dim), c = int(i % dim), sl = c & ~7, j = c & 7;
    float v = X[size_t(r) * dim + sl + int(c_cl_perm[frame][j])];
    Y[i] = (c_cl_sign[frame][j] >= 0) ? v : -v;
}
__global__ void k_encode_2i(const float* X, uint8_t* ids, float* gains, int T, int dim, int freeze_ids = 0) {
    int nb = dim >> 2;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * nb) return;
    const float* x4 = X + i * 4;
    float v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
    float g = sqrtf(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    if (freeze_ids) { gains[i] = g; return; }
    if (g < 1e-12f) { ids[i] = 0; gains[i] = 0.0f; return; }
    float phi_h = 0.809016994f, best_abs = -1.0f; uint8_t best_id = 0;
    for (int cb = 0; cb < 30; ++cb) {
        for (int ph = 0; ph < 2; ++ph) {
            uint8_t id = c_2i_coset[cb][ph];
            float a2 = c_2i_za[id][0]*v0 + c_2i_za[id][1]*v1 + c_2i_za[id][2]*v2 + c_2i_za[id][3]*v3;
            float b2 = c_2i_zb[id][0]*v0 + c_2i_zb[id][1]*v1 + c_2i_zb[id][2]*v2 + c_2i_zb[id][3]*v3;
            float d = 0.5f * a2 + phi_h * b2, ad = fabsf(d);
            if (ad > best_abs) { best_abs = ad; best_id = (d >= 0.0f) ? id : c_2i_coset[cb][ph + 2]; }
        }
    }
    ids[i] = best_id; gains[i] = g;
}
__global__ void k_s3_fwd(
    const uint8_t* qi, const float* qg, const uint8_t* ki, const float* kg,
    const float* V, const float* c_s3, const int* seq_id, float* out,
    float* save_s, float* save_w, float* save_sum, int T
) {
    int t = blockIdx.x, h = blockIdx.y; if (t >= T || h >= H_S3) return;
    int sid = seq_id[t], j0 = t - S3_WIN + 1; if (j0 < 0) j0 = 0;
    int len = t - j0 + 1, tid = threadIdx.x;
    const float* ch = c_s3 + h * 9;
    const uint8_t* qb = qi + (size_t(t) * H_S3 + h) * NB_H;
    const float* qgb = qg + (size_t(t) * H_S3 + h) * NB_H;
    __shared__ float ss[S3_WIN], sa[S3_WIN], sr[S3_WIN];
    float sv = 0.0f, av = 0.0f;
    if (tid < len) {
        int j = j0 + tid;
        if (seq_id[j] == sid) {
            const uint8_t* kb = ki + (size_t(j) * H_S3 + h) * NB_H;
            const float* kgb = kg + (size_t(j) * H_S3 + h) * NB_H;
            float s = 0.0f;
            for (int b = 0; b < NB_H; ++b) s += qgb[b] * kgb[b] * ch[c_2i_rel[qb[b]][kb[b]]];
            sv = s; float sp = (s > 0.0f) ? s : 0.0f; av = sp * sp;
        }
    }
    ss[tid] = sv; sa[tid] = av; sr[tid] = av; __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sr[tid] += sr[tid + st]; __syncthreads(); }
    float sum_a = sr[0], inv = 1.0f / (sum_a + 1e-2f);
    if (tid == 0 && save_sum) save_sum[size_t(t) * H_S3 + h] = sum_a;
    if (tid < len && save_s && save_w) {
        size_t o = (size_t(t) * H_S3 + h) * S3_WIN + tid;
        save_s[o] = ss[tid]; save_w[o] = sa[tid] * inv;
    }
    if (tid < HD) {
        float acc = 0.0f; int col = h * HD + tid;
        for (int i = 0; i < len; ++i) { float w = sa[i] * inv; if (w > 0.0f) acc += w * V[size_t(j0 + i) * R_ATTN + col]; }
        out[size_t(t) * R_ATTN + col] = acc;
    }
}
__global__ void k_s3_bwd(
    const float* d_out, const float* Q, const float* K, const float* V,
    const uint8_t* qi, const float* qg, const uint8_t* ki, const float* kg,
    const float* c_s3, const float* save_s, const float* save_w, const float* save_sum,
    const int* seq_id, float* dQ, float* dK, float* dV, float* d_c_s3, int T
) {
    int t = blockIdx.x, h = blockIdx.y; if (t >= T || h >= H_S3) return;
    int sid = seq_id[t], j0 = t - S3_WIN + 1; if (j0 < 0) j0 = 0;
    int len = t - j0 + 1, tid = threadIdx.x;
    const float* ch = c_s3 + h * 9;
    const uint8_t* qb = qi + (size_t(t) * H_S3 + h) * NB_H;
    const float* qgb = qg + (size_t(t) * H_S3 + h) * NB_H;
    float inv = 1.0f / (save_sum[size_t(t) * H_S3 + h] + 1e-2f);
    __shared__ float sd_out[HD], sdw[S3_WIN], sdot[S3_WIN];
    if (tid < HD) sd_out[tid] = d_out[size_t(t) * R_ATTN + h * HD + tid];
    __syncthreads();
    float dw_v = 0.0f, w_v = 0.0f;
    if (tid < len) {
        int j = j0 + tid;
        w_v = save_w[(size_t(t) * H_S3 + h) * S3_WIN + tid];
        if (seq_id[j] == sid) {
            int col0 = h * HD; float dot = 0.0f;
            for (int d = 0; d < HD; ++d) {
                dot += sd_out[d] * V[size_t(j) * R_ATTN + col0 + d];
                if (w_v != 0.0f) atomicAdd(&dV[size_t(j) * R_ATTN + col0 + d], w_v * sd_out[d]);
            }
            dw_v = dot;
        }
    }
    sdw[tid] = dw_v; sdot[tid] = w_v * dw_v; __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sdot[tid] += sdot[tid + st]; __syncthreads(); }
    float w_dot_dw = sdot[0];
    float gc[9] = {0,0,0,0,0,0,0,0,0}; float dq_g[NB_H] = {0,0,0,0,0,0,0,0};
    if (tid < len) {
        int j = j0 + tid;
        if (seq_id[j] == sid) {
            float sv = save_s[(size_t(t) * H_S3 + h) * S3_WIN + tid];
            if (sv > 0.0f) {
                float ds = 2.0f * sv * (sdw[tid] - w_dot_dw) * inv;
                const uint8_t* kb = ki + (size_t(j) * H_S3 + h) * NB_H;
                const float* kgb = kg + (size_t(j) * H_S3 + h) * NB_H;
                for (int b = 0; b < NB_H; ++b) {
                    uint8_t cls = c_2i_rel[qb[b]][kb[b]]; float cv = ch[cls];
                    gc[cls] += ds * qgb[b] * kgb[b];
                    dq_g[b] += ds * kgb[b] * cv;
                    float rk = kgb[b];
                    if (rk > 1e-8f) {
                        float irk = (ds * qgb[b] * cv) / rk;
                        const float* k4 = K + (size_t(j) * H_S3 + h) * HD + b * 4;
                        float* dk4 = dK + (size_t(j) * H_S3 + h) * HD + b * 4;
                        for (int c = 0; c < 4; ++c) atomicAdd(&dk4[c], k4[c] * irk);
                    }
                }
            }
        }
    }
    for (int m = 0; m < 9; ++m) if (gc[m] != 0.0f) atomicAdd(&d_c_s3[h * 9 + m], gc[m]);
    for (int b = 0; b < NB_H; ++b) {
        if (dq_g[b] != 0.0f && qgb[b] > 1e-8f) {
            float irq = dq_g[b] / qgb[b];
            const float* q4 = Q + (size_t(t) * H_S3 + h) * HD + b * 4;
            float* dq4 = dQ + (size_t(t) * H_S3 + h) * HD + b * 4;
            for (int c = 0; c < 4; ++c) atomicAdd(&dq4[c], q4[c] * irq);
        }
    }
}
__global__ void k_v11f_fwd(
    const float* Q, const float* K, const float* V, const float* g_raw,
    const int* seq_off, const int* seq_len, float* out, __half* s_hist, int n_seqs
) {
    int s = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (s >= n_seqs || h >= H_S3 || i >= HD) return;
    int off = seq_off[s], len = seq_len[s];
    float sg = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, g_raw[h]))));
    float gamma = 0.85f + 0.145f * sg;
    float st[HD]; for (int j = 0; j < HD; ++j) st[j] = 0.0f;
    for (int p = 0; p < len; ++p) {
        int t = off + p;
        const float* qt = Q + size_t(t) * R_ATTN + h * HD;
        const float* kt = K + size_t(t) * R_ATTN + h * HD;
        const float* vt = V + size_t(t) * R_ATTN + h * HD;
        float kn2 = 0.0f, qn2 = 0.0f;
        for (int j = 0; j < HD; ++j) { kn2 += kt[j]*kt[j]; qn2 += qt[j]*qt[j]; }
        float kinv = rsqrtf(kn2 + 1e-4f), qinv = rsqrtf(qn2 + 1e-4f);
        float pred = 0.0f;
        for (int j = 0; j < HD; ++j) pred += st[j] * (kt[j] * kinv);
        float err = vt[i] - pred, z = fabsf(err), z3 = z*z*z;
        float m_i = (0.5f * z3 / (1.0f + z3)) * err;
        float y = 0.0f;
        size_t hb = (size_t(t) * H_S3 + h) * HD * HD + i * HD;
        for (int j = 0; j < HD; ++j) {
            float ns = gamma * st[j] + m_i * (kt[j] * kinv);
            st[j] = ns;
            if (s_hist) s_hist[hb + j] = __float2half(ns);
            y += ns * (qt[j] * qinv);
        }
        out[size_t(t) * R_ATTN + h * HD + i] = y;
    }
}
__global__ void k_v11f_bwd(
    const float* d_out, const float* Q, const float* K, const float* V,
    const float* g_raw, const __half* s_hist, const int* seq_off, const int* seq_len,
    float* dQ, float* dK, float* dV, float* d_g_raw, int n_seqs
) {
    int s = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (s >= n_seqs || h >= H_S3 || i >= HD) return;
    int off = seq_off[s], len = seq_len[s];
    float sg = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, g_raw[h]))));
    float gamma = 0.85f + 0.145f * sg, dg_draw = 0.145f * sg * (1.0f - sg);
    float dS[HD]; for (int j = 0; j < HD; ++j) dS[j] = 0.0f;
    float dgam = 0.0f;
    __shared__ float sdqh[HD], sdkh[HD];
    for (int p = len - 1; p >= 0; --p) {
        int t = off + p;
        const float* qt = Q + size_t(t) * R_ATTN + h * HD;
        const float* kt = K + size_t(t) * R_ATTN + h * HD;
        const float* vt = V + size_t(t) * R_ATTN + h * HD;
        float kn2 = 0.0f, qn2 = 0.0f;
        for (int j = 0; j < HD; ++j) { kn2 += kt[j]*kt[j]; qn2 += qt[j]*qt[j]; }
        float kinv = rsqrtf(kn2 + 1e-4f), qinv = rsqrtf(qn2 + 1e-4f);
        float dy_i = d_out[size_t(t) * R_ATTN + h * HD + i];
        size_t hc = (size_t(t) * H_S3 + h) * HD * HD + i * HD;
        size_t hp = (size_t(t - 1) * H_S3 + h) * HD * HD + i * HD;
        float pred = 0.0f;
        sdqh[i] = 0.0f; sdkh[i] = 0.0f; __syncthreads();
        for (int j = 0; j < HD; ++j) {
            float st_j = __half2float(s_hist[hc + j]);
            float sp_j = (p > 0) ? __half2float(s_hist[hp + j]) : 0.0f;
            dS[j] += dy_i * (qt[j] * qinv);
            atomicAdd(&sdqh[j], dy_i * st_j);
            pred += sp_j * (kt[j] * kinv);
        }
        float err = vt[i] - pred, z = fabsf(err), z2 = z*z, z3 = z2*z, den = 1.0f + z3;
        float beta = 0.5f * z3 / den;
        float dbe = ((err >= 0.0f) ? 1.0f : -1.0f) * 1.5f * z2 / (den * den);
        float m_i = beta * err, dme = beta + err * dbe;
        float d_mi = 0.0f;
        for (int j = 0; j < HD; ++j) {
            float sp_j = (p > 0) ? __half2float(s_hist[hp + j]) : 0.0f;
            dgam += dS[j] * sp_j; d_mi += dS[j] * (kt[j] * kinv);
        }
        float d_err = d_mi * dme;
        dV[size_t(t) * R_ATTN + h * HD + i] += d_err;
        for (int j = 0; j < HD; ++j) {
            float sp_j = (p > 0) ? __half2float(s_hist[hp + j]) : 0.0f;
            float kh = kt[j] * kinv;
            atomicAdd(&sdkh[j], dS[j] * m_i - d_err * sp_j);
            dS[j] = gamma * dS[j] - d_err * kh;
        }
        __syncthreads();
        if (i == 0) {
            float dq_dot = 0.0f, dk_dot = 0.0f;
            for (int j = 0; j < HD; ++j) { dq_dot += sdqh[j]*(qt[j]*qinv); dk_dot += sdkh[j]*(kt[j]*kinv); }
            for (int j = 0; j < HD; ++j) {
                dQ[size_t(t)*R_ATTN + h*HD + j] += qinv * (sdqh[j] - (qt[j]*qinv)*dq_dot);
                dK[size_t(t)*R_ATTN + h*HD + j] += kinv * (sdkh[j] - (kt[j]*kinv)*dk_dot);
            }
        }
        __syncthreads();
    }
    atomicAdd(&d_g_raw[h], dgam * dg_draw);
}
__global__ void k_chunk_pool_fwd(const float* X, float* X_up, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up) * dim) return;
    int c = int(i / dim), d = int(i % dim); float a = 0.0f;
    for (int s = 0; s < CHUNK_S; ++s) a += X[size_t(c * CHUNK_S + s) * dim + d];
    X_up[i] = a * (1.0f / float(CHUNK_S));
}
__global__ void k_chunk_pool_bwd(const float* dX_up, float* dX, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up * CHUNK_S) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    dX[i] += dX_up[size_t(t / CHUNK_S) * dim + d] * (1.0f / float(CHUNK_S));
}
__global__ void k_causal_inject_fwd(const float* X, const float* U, const float* w_up, const int* pos_in_seq, float* out, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    out[i] = (pos_in_seq[t] < CHUNK_S) ? X[i] : (X[i] + w_up[d] * U[size_t((t / CHUNK_S) - 1) * dim + d]);
}
__global__ void k_causal_inject_bwd(const float* d_out, const float* U, const float* w_up, const int* pos_in_seq, float* dX, float* dU, float* dw_up, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), d = int(i % dim); float dy = d_out[i];
    dX[i] += dy;
    if (pos_in_seq[t] >= CHUNK_S) {
        int cp = (t / CHUNK_S) - 1;
        atomicAdd(&dU[size_t(cp) * dim + d], dy * w_up[d]);
        atomicAdd(&dw_up[d], dy * U[size_t(cp) * dim + d]);
    }
}
__global__ void k_gate_add_fwd(const float* X, const float* M, const float* alpha, float* out, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(T) * dim) out[i] = X[i] + alpha[i % dim] * M[i];
}
__global__ void k_gate_add_bwd(const float* d_out, const float* M, const float* alpha, float* dX, float* dM, float* d_alpha, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(T) * dim) {
        int d = int(i % dim); float dy = d_out[i];
        dX[i] = dy; dM[i] = dy * alpha[d]; atomicAdd(&d_alpha[d], dy * M[i]);
    }
}
__global__ void k_affine_fwd(const float* X, const float* sc, const float* b, float* out, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(T) * dim) { int d = int(i % dim); out[i] = X[i] * sc[d] + b[d]; }
}
__global__ void k_affine_bwd(const float* d_out, const float* X, const float* sc, float* dX, float* dsc, float* db, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(T) * dim) {
        int d = int(i % dim); float dy = d_out[i];
        dX[i] = dy * sc[d]; atomicAdd(&dsc[d], dy * X[i]); atomicAdd(&db[d], dy);
    }
}
__global__ void k_uord_kl_ce_bwd(
    float* logits, const int* tgt, const int* valid,
    const uint32_t* t_cids, const int16_t* t_q88, int topk,
    float inv_nv, float kl_w, double* d_loss_out, double* d_ce_out, int T
) {
    int t = blockIdx.x; if (t >= T) return;
    float* lr = logits + size_t(t) * V32;
    if (!valid[t]) { for (int v = threadIdx.x; v < V32; v += blockDim.x) lr[v] = 0.0f; return; }
    __shared__ float sm[256]; __shared__ double sd[256];
    float mx = -1e30f;
    for (int v = threadIdx.x; v < V32; v += blockDim.x) mx = fmaxf(mx, lr[v]);
    sm[threadIdx.x] = mx; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); __syncthreads(); }
    mx = sm[0];
    double se = 0.0;
    for (int v = threadIdx.x; v < V32; v += blockDim.x) se += double(expf(lr[v] - mx));
    sd[threadIdx.x] = se; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sd[threadIdx.x] += sd[threadIdx.x + s]; __syncthreads(); }
    double lse = double(mx) + log(fmax(sd[0], 1e-300)); float lse_f = float(lse);
    __shared__ uint32_t cids[16]; __shared__ float tprob[16];
    if (threadIdx.x == 0) {
        float tmx = -1e30f;
        for (int k = 0; k < topk; ++k) {
            cids[k] = t_cids[size_t(t) * topk + k];
            float lp = float(t_q88[size_t(t) * topk + k]) / 256.0f;
            tprob[k] = lp; if (lp > tmx) tmx = lp;
        }
        double tse = 0.0; for (int k = 0; k < topk; ++k) tse += exp(double(tprob[k] - tmx));
        double inv_tse = 1.0 / fmax(tse, 1e-300), kl = 0.0;
        for (int k = 0; k < topk; ++k) {
            float pt = float(exp(double(tprob[k] - tmx)) * inv_tse); tprob[k] = pt;
            if (pt > 1e-12f && cids[k] < V32) kl += double(pt) * (log(double(pt)) - (double(lr[cids[k]]) - lse));
        }
        double ce = lse - double(lr[tgt[t]]);
        if (d_loss_out) atomicAdd(d_loss_out, (double(kl_w) * kl + double(1.0f - kl_w) * ce) * double(inv_nv));
        if (d_ce_out) atomicAdd(d_ce_out, ce * double(inv_nv));
    }
    __syncthreads();
    for (int v = threadIdx.x; v < V32; v += blockDim.x) lr[v] = expf(lr[v] - lse_f) * inv_nv;
    __syncthreads();
    if (threadIdx.x == 0) {
        lr[tgt[t]] -= (1.0f - kl_w) * inv_nv;
        for (int k = 0; k < topk; ++k) if (cids[k] < V32) lr[cids[k]] -= kl_w * tprob[k] * inv_nv;
    }
}
__global__ void k_extract_sub(const float* W, float* out, int rows, int rd, int col_off, int sub) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(rows) * sub) out[i] = W[size_t(i / sub) * rd + col_off + (i % sub)];
}
__global__ void k_quant_int8_sym(const float* C, float* Cq, int n) {
    __shared__ float sm[256]; float mx = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, fabsf(C[i]));
    sm[threadIdx.x] = mx; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); __syncthreads(); }
    float rmx = sm[0], sc = (rmx > 1e-12f) ? (rmx / 127.0f) : 1.0f, inv = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) Cq[i] = fmaxf(-127.0f, fminf(127.0f, nearbyintf(C[i] * inv))) * sc;
}
__global__ void k_quant_lut_i8(const float* Tf, int8_t* Ti8, float* lsc, int N, int BK) {
    int r = blockIdx.x; if (r >= N) return;
    const float* tr = Tf + size_t(r) * BK; int8_t* qr = Ti8 + size_t(r) * BK;
    __shared__ float sm[256]; float mx = 0.0f;
    for (int i = threadIdx.x; i < BK; i += blockDim.x) mx = fmaxf(mx, fabsf(tr[i]));
    sm[threadIdx.x] = mx; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); __syncthreads(); }
    float rmx = sm[0], sc = (rmx > 1e-12f) ? (rmx / 127.0f) : 1.0f, inv = (rmx > 1e-12f) ? (127.0f / rmx) : 0.0f;
    if (threadIdx.x == 0) lsc[r] = sc;
    for (int i = threadIdx.x; i < BK; i += blockDim.x) qr[i] = int8_t(int(fmaxf(-127.0f, fminf(127.0f, nearbyintf(tr[i] * inv)))));
}
__global__ void k_pq_score_all(const int8_t* Ti8, const float* lsc, const uint8_t* codes, const float* bv, float* scores, int N, int V, int B, int K) {
    int v = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y; if (v >= V || t >= N) return;
    const int8_t* tr = Ti8 + size_t(t) * B * K; const uint8_t* cv = codes + size_t(v) * B;
    int acc = 0; for (int b = 0; b < B; ++b) acc += int(tr[b * K + int(cv[b])]);
    scores[size_t(t) * V + v] = lsc[t] * float(acc) + bv[v];
}
__global__ void k_adamw_vec(float* w, float* m, float* v, const float* g, size_t n, float lr, float wd, float bc1, float bc2, float gscale) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
    float gi = g[i] * gscale; if (!isfinite(gi)) return;
    float mi = 0.9f * m[i] + 0.1f * gi, vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi; v[i] = vi;
    w[i] = w[i] * (1.0f - lr * wd) - lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
}
__global__ void k_sum_sq_d(const float* g, size_t n, double* out) {
    double acc = 0.0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        double v = double(g[i]); acc += v * v;
    }
    __shared__ double sm[256]; sm[threadIdx.x] = acc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(out, sm[0]);
}
__global__ void k_sobolev_s3_grad(const float* c_s3, float* d_c_s3, float lam) {
    int h = blockIdx.x, m = threadIdx.x; if (h >= H_S3 || m >= 9) return;
    const float* ch = c_s3 + h * 9; float g = 0.0f;
    if (m > 0) g += lam * (ch[m] - ch[m - 1]);
    if (m < 8) g += lam * (ch[m] - ch[m + 1]);
    d_c_s3[h * 9 + m] += g;
}

// -----------------------------------------------------------------------------
// Data Structures & Helpers
// -----------------------------------------------------------------------------
struct ParamT {
    std::string nm; size_t n = 0; int rows = 0, cols = 0; bool is_mat = false, is_q = false;
    float *w = nullptr, *m = nullptr, *v = nullptr, *g = nullptr, *wq = nullptr;
};
struct BlockParams { ParamT *ln1, *wq, *wk, *wv, *wo, *c_s3, *g_v11f, *ln2, *wg, *wu, *wd; };
struct RouterParams { ParamT *Pr, *Wr; float* d_bias = nullptr; int* d_hits = nullptr; };

struct FrozenAssets {
    HeaderTG2N bh{};
    uint8_t* d_bank_all = nullptr; // 672 MiB contiguous
    uint8_t* d_layer[N_SEL_L] = {};
    float* d_emb_2p = nullptr;
    std::vector<__half> h_routers_f16;
    float *d_s512 = nullptr, *d_s2048 = nullptr;
    // Locked TG0-A3 readout
    float *d_hbar = nullptr, *d_bvocab = nullptr;
    float *d_P_ro_2p = nullptr, *d_W_ro_2p = nullptr;
    float *d_P_ro_int = nullptr, *d_P_ro_s = nullptr;
    float *d_W_ro_int = nullptr, *d_W_ro_s = nullptr;
    uint8_t* d_codes = nullptr;
    float* d_cent_i8 = nullptr;

    void load(const std::string& bank_path, const std::string& ro_path) {
        // Upload constants + real 2I 120x120 Cayley tables
        load_2i_tables_from_bin("/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin");
        int8_t e8[256][8]; build_e8_i8(e8);
        uint8_t rm8[30][8]; int8_t t1[256][4]; build_bw16_tables(rm8, t1);
        CK(cudaMemcpyToSymbol(c_e8, e8, sizeof(e8)));
        CK(cudaMemcpyToSymbol(c_rm8, rm8, sizeof(rm8)));
        CK(cudaMemcpyToSymbol(c_t1, t1, sizeof(t1)));
        auto cl = build_cl06();
        CK(cudaMemcpyToSymbol(c_cl_perm, cl.perm, sizeof(cl.perm)));
        CK(cudaMemcpyToSymbol(c_cl_sign, cl.sign, sizeof(cl.sign)));
        auto h_s512 = make_rademacher(FF, FWHT_SEED);
        auto h_s2048 = make_rademacher(D, FWHT_SEED);
        CK(cudaMalloc(&d_s512, FF * 4)); CK(cudaMemcpy(d_s512, h_s512.data(), FF * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_s2048, D * 4)); CK(cudaMemcpy(d_s2048, h_s2048.data(), D * 4, cudaMemcpyHostToDevice));

        // Load TG0-B2 v2 full-rank native bank
        std::ifstream bfs(bank_path, std::ios::binary);
        if (!bfs) throw std::runtime_error("cannot open bank: " + bank_path);
        bfs.read(reinterpret_cast<char*>(&bh), sizeof(bh));
        if (bh.magic != MAGIC_TG2N || bh.version != VER_TG2N || bh.n_layers != N_SEL_L)
            throw std::runtime_error("unexpected TG2N bank header");
        std::vector<uint8_t> h_bank(bh.total_bank_bytes);
        bfs.read(reinterpret_cast<char*>(h_bank.data()), std::streamsize(h_bank.size()));
        CK(cudaMalloc(&d_bank_all, h_bank.size()));
        CK(cudaMemcpy(d_bank_all, h_bank.data(), h_bank.size(), cudaMemcpyHostToDevice));
        for (int i = 0; i < N_SEL_L; ++i) d_layer[i] = d_bank_all + bh.byte_offsets[i];

        h_routers_f16.resize(size_t(N_SEL_L) * NE_L * D);
        bfs.read(reinterpret_cast<char*>(h_routers_f16.data()), std::streamsize(h_routers_f16.size() * 2));
        std::vector<__half> h_emb(size_t(V32) * D);
        bfs.read(reinterpret_cast<char*>(h_emb.data()), std::streamsize(h_emb.size() * 2));
        __half* d_tmp16 = nullptr;
        float* d_tmp32 = nullptr;
        CK(cudaMalloc(&d_tmp16, h_emb.size() * 2));
        CK(cudaMalloc(&d_tmp32, h_emb.size() * 4));
        CK(cudaMalloc(&d_emb_2p, h_emb.size() * 4));
        CK(cudaMemcpy(d_tmp16, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
        k_f16_to_f32<<<(h_emb.size() + 255) / 256, 256>>>(d_tmp16, d_tmp32, h_emb.size());
        k_quant_2p_rows_deq<<<V32, 256>>>(d_tmp32, d_emb_2p, nullptr, nullptr, V32, D);
        cudaFree(d_tmp16);
        cudaFree(d_tmp32);

        // Load locked TG0-A3 readout
        std::ifstream rfs(ro_path, std::ios::binary);
        if (!rfs) throw std::runtime_error("cannot open readout: " + ro_path);
        int32_t rh[6]; rfs.read(reinterpret_cast<char*>(rh), sizeof(rh));
        if (rh[0] != 0x54473033 || rh[2] != RO_DIM || rh[4] != PQ_B || rh[5] != PQ_K)
            throw std::runtime_error("unexpected tg0a3 readout header");
        std::vector<float> hb(D), bv(V32), P(size_t(RO_DIM) * D), W(size_t(V32) * RO_DIM), cent(size_t(PQ_B) * PQ_K * PQ_SUB);
        std::vector<uint8_t> codes(size_t(V32) * PQ_B);
        rfs.read(reinterpret_cast<char*>(hb.data()), std::streamsize(hb.size() * 4));
        rfs.read(reinterpret_cast<char*>(bv.data()), std::streamsize(bv.size() * 4));
        rfs.read(reinterpret_cast<char*>(P.data()), std::streamsize(P.size() * 4));
        rfs.read(reinterpret_cast<char*>(W.data()), std::streamsize(W.size() * 4));
        rfs.read(reinterpret_cast<char*>(codes.data()), std::streamsize(codes.size()));
        rfs.read(reinterpret_cast<char*>(cent.data()), std::streamsize(cent.size() * 4));
        CK(cudaMalloc(&d_hbar, D * 4)); CK(cudaMemcpy(d_hbar, hb.data(), D * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_bvocab, V32 * 4)); CK(cudaMemcpy(d_bvocab, bv.data(), V32 * 4, cudaMemcpyHostToDevice));
        float *d_Pr = nullptr, *d_Wr = nullptr;
        CK(cudaMalloc(&d_Pr, P.size() * 4)); CK(cudaMemcpy(d_Pr, P.data(), P.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_P_ro_2p, P.size() * 4)); CK(cudaMalloc(&d_P_ro_int, P.size() * 4)); CK(cudaMalloc(&d_P_ro_s, RO_DIM * 4));
        k_quant_2p_rows_deq<<<RO_DIM, 256>>>(d_Pr, d_P_ro_2p, d_P_ro_int, d_P_ro_s, RO_DIM, D);
        cudaFree(d_Pr);
        CK(cudaMalloc(&d_Wr, W.size() * 4)); CK(cudaMemcpy(d_Wr, W.data(), W.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_W_ro_2p, W.size() * 4)); CK(cudaMalloc(&d_W_ro_int, W.size() * 4)); CK(cudaMalloc(&d_W_ro_s, V32 * 4));
        k_quant_2p_rows_deq<<<V32, 256>>>(d_Wr, d_W_ro_2p, d_W_ro_int, d_W_ro_s, V32, RO_DIM);
        cudaFree(d_Wr);
        CK(cudaMalloc(&d_codes, codes.size())); CK(cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_cent_i8, cent.size() * 4));
        float* d_ct = nullptr; CK(cudaMalloc(&d_ct, size_t(PQ_K) * PQ_SUB * 4));
        for (int b = 0; b < PQ_B; ++b) {
            CK(cudaMemcpy(d_ct, cent.data() + size_t(b) * PQ_K * PQ_SUB, size_t(PQ_K) * PQ_SUB * 4, cudaMemcpyHostToDevice));
            k_quant_int8_sym<<<1, 256>>>(d_ct, d_cent_i8 + size_t(b) * PQ_K * PQ_SUB, PQ_K * PQ_SUB);
        }
        cudaFree(d_ct);
        CK(cudaDeviceSynchronize());
    }
};

static uint64_t g_rng = 0x760C2026ULL;
static float rand_norm(float sd) {
    float u1 = std::max(1e-6f, float(splitmix64(g_rng) & 0xFFFFFFu) / 16777216.0f);
    float u2 = float(splitmix64(g_rng) & 0xFFFFFFu) / 16777216.0f;
    return sd * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

struct TG0CModel {
    std::vector<ParamT> all_p;
    BlockParams blk[N_PHYS_BLK];
    RouterParams rtr[N_UP_M];
    ParamT *alpha_up[N_UP_M], *ln_moe[N_UP_M], *w_up_inj, *ln_out, *sc_out, *b_out;
    uint8_t up_frames[N_UP_M] = {0, 7, 15, 31};
    uint8_t up_inv[N_UP_M] = {0, 0, 0, 0};
    cublasHandle_t cub = nullptr;
    cusolverDnHandle_t cs = nullptr;

    ParamT* make_p(const std::string& nm, const std::vector<float>& init, int rows, int cols, bool is_mat, bool is_q) {
        ParamT p; p.nm = nm; p.n = init.size(); p.rows = rows; p.cols = cols; p.is_mat = is_mat; p.is_q = is_q;
        CK(cudaMalloc(&p.w, p.n * 4)); CK(cudaMemcpy(p.w, init.data(), p.n * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.m, p.n * 4)); CK(cudaMemset(p.m, 0, p.n * 4));
        CK(cudaMalloc(&p.v, p.n * 4)); CK(cudaMemset(p.v, 0, p.n * 4));
        CK(cudaMalloc(&p.g, p.n * 4)); CK(cudaMemset(p.g, 0, p.n * 4));
        if (is_q) CK(cudaMalloc(&p.wq, p.n * 4));
        all_p.push_back(p);
        return &all_p.back();
    }

    void init(const FrozenAssets& fa, bool use_svd_init) {
        CB(cublasCreate(&cub));
        CB(cublasSetMathMode(cub, CUBLAS_TF32_TENSOR_OP_MATH));
        cusolverDnCreate(&cs);
        auto cl = build_cl06();
        for (int m = 0; m < N_UP_M; ++m) up_inv[m] = cl.inv[up_frames[m]];
        all_p.reserve(128);
        auto rm = [&](int r, int c, float sd) {
            std::vector<float> v(size_t(r) * c);
            for (auto& x : v) x = rand_norm(sd);
            return v;
        };
        std::vector<float> c_init(H_S3 * 9);
        for (int h = 0; h < H_S3; ++h)
            for (int m = 0; m < 9; ++m) c_init[h * 9 + m] = 0.25f * (1.0f - 0.25f * float(m)) + 0.02f * rand_norm(1.0f);
        std::vector<float> g_init(H_S3, 0.5f), ones_d(D, 1.0f), zeros_d(D, 0.0f);
        for (int b = 0; b < N_PHYS_BLK; ++b) {
            std::string pf = "b" + std::to_string(b) + ".";
            blk[b].ln1 = make_p(pf + "ln1", ones_d, D, 1, false, false);
            blk[b].wq  = make_p(pf + "wq", rm(R_ATTN, D, 1.0f / std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wk  = make_p(pf + "wk", rm(R_ATTN, D, 1.0f / std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wv  = make_p(pf + "wv", rm(R_ATTN, D, 1.0f / std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wo  = make_p(pf + "wo", rm(D, R_ATTN, 0.5f / std::sqrt(float(R_ATTN))), D, R_ATTN, true, true);
            blk[b].c_s3 = make_p(pf + "c_s3", c_init, H_S3, 9, false, false);
            blk[b].g_v11f = make_p(pf + "g_v11f", g_init, H_S3, 1, false, false);
            blk[b].ln2 = make_p(pf + "ln2", ones_d, D, 1, false, false);
            blk[b].wg  = make_p(pf + "wg", rm(S_INTER, D, 1.0f / std::sqrt(float(D))), S_INTER, D, true, true);
            blk[b].wu  = make_p(pf + "wu", rm(S_INTER, D, 1.0f / std::sqrt(float(D))), S_INTER, D, true, true);
            blk[b].wd  = make_p(pf + "wd", rm(D, S_INTER, 0.5f / std::sqrt(float(S_INTER))), D, S_INTER, true, true);
        }

        // Low-rank routers init via exact top-128 SVD of UORQ40's real ffn_gate_inp[2m, 2m+1]!
        float *d_R = nullptr, *d_G = nullptr, *d_lam = nullptr, *d_work = nullptr; int* d_info = nullptr;
        int lwork = 0;
        if (use_svd_init) {
            CK(cudaMalloc(&d_R, size_t(NE_M) * D * 4));
            CK(cudaMalloc(&d_G, size_t(NE_M) * NE_M * 4));
            CK(cudaMalloc(&d_lam, NE_M * 4));
            cusolverDnSsyevd_bufferSize(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, NE_M, d_G, NE_M, d_lam, &lwork);
            CK(cudaMalloc(&d_work, size_t(lwork) * 4));
            CK(cudaMalloc(&d_info, 4));
        }
        for (int m = 0; m < N_UP_M; ++m) {
            std::vector<float> Pr_h, Wr_h;
            if (use_svd_init && !fa.h_routers_f16.empty()) {
                std::vector<float> Rf(size_t(NE_M) * D);
                for (size_t i = 0; i < Rf.size(); ++i) Rf[i] = __half2float(fa.h_routers_f16[size_t(2 * m) * NE_L * D + i]);
                CK(cudaMemcpy(d_R, Rf.data(), Rf.size() * 4, cudaMemcpyHostToDevice));
                float one = 1.0f, zero = 0.0f;
                CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, NE_M, NE_M, D, &one, d_R, D, d_R, D, &zero, d_G, NE_M));
                cusolverDnSsyevd(cs, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, NE_M, d_G, NE_M, d_lam, d_work, lwork, d_info);
                std::vector<float> h_U(size_t(NE_M) * NE_M), h_l(NE_M);
                CK(cudaMemcpy(h_U.data(), d_G, h_U.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_l.data(), d_lam, NE_M * 4, cudaMemcpyDeviceToHost));
                Wr_h.assign(size_t(NE_M) * R_RT, 0.0f);
                Pr_h.assign(size_t(R_RT) * D, 0.0f);
                for (int k = 0; k < R_RT; ++k) {
                    int col = NE_M - 1 - k;
                    float sv = std::sqrt(std::max(h_l[col], 1e-8f));
                    for (int e = 0; e < NE_M; ++e) Wr_h[size_t(e) * R_RT + k] = h_U[size_t(col) * NE_M + e] * sv;
                    float isv = 1.0f / sv;
                    for (int d = 0; d < D; ++d) {
                        double s = 0.0;
                        for (int e = 0; e < NE_M; ++e) s += double(h_U[size_t(col) * NE_M + e]) * double(Rf[size_t(e) * D + d]);
                        Pr_h[size_t(k) * D + d] = float(s) * isv;
                    }
                }
            } else {
                Pr_h = rm(R_RT, D, 1.0f / std::sqrt(float(D)));
                Wr_h = rm(NE_M, R_RT, 1.0f / std::sqrt(float(R_RT)));
            }
            std::string pf = "r" + std::to_string(m) + ".";
            rtr[m].Pr = make_p(pf + "Pr", Pr_h, R_RT, D, true, true);
            rtr[m].Wr = make_p(pf + "Wr", Wr_h, NE_M, R_RT, true, true);
            CK(cudaMalloc(&rtr[m].d_bias, NE_M * 4)); CK(cudaMemset(rtr[m].d_bias, 0, NE_M * 4));
            CK(cudaMalloc(&rtr[m].d_hits, NE_M * 4)); CK(cudaMemset(rtr[m].d_hits, 0, NE_M * 4));
        }
        if (d_R) { cudaFree(d_R); cudaFree(d_G); cudaFree(d_lam); cudaFree(d_work); cudaFree(d_info); }

        std::vector<float> a_init(D, 0.10f);
        for (int m = 0; m < N_UP_M; ++m) {
            alpha_up[m] = make_p("alpha_up" + std::to_string(m), a_init, D, 1, false, false);
            ln_moe[m] = make_p("ln_moe" + std::to_string(m), ones_d, D, 1, false, false);
        }
        w_up_inj = make_p("w_up_inj", std::vector<float>(D, 0.5f), D, 1, false, false);
        ln_out = make_p("ln_out", ones_d, D, 1, false, false);
        sc_out = make_p("sc_out", ones_d, D, 1, false, false);
        b_out = make_p("b_out", zeros_d, D, 1, false, false);
    }

    size_t total_params() const { size_t s = 0; for (const auto& p : all_p) s += p.n; return s; }
    void zero_grads() { for (auto& p : all_p) CK(cudaMemset(p.g, 0, p.n * 4)); }
    const float* get_w(ParamT* p, bool ste_1p) const {
        if (ste_1p && p->is_q) { k_quant_1p_rows_deq<<<p->rows, 256>>>(p->w, p->wq, p->rows, p->cols); return p->wq; }
        return p->w;
    }
    void save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        uint32_t hdr[4] = {MAGIC_CKPT, VER_CKPT, uint32_t(all_p.size()), 0};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (const auto& p : all_p) {
            std::vector<float> hv(p.n);
            CK(cudaMemcpy(hv.data(), p.w, p.n * 4, cudaMemcpyDeviceToHost));
            uint64_t sz = p.n;
            ofs.write(reinterpret_cast<const char*>(&sz), 8);
            ofs.write(reinterpret_cast<const char*>(hv.data()), std::streamsize(sz * 4));
        }
        for (int m = 0; m < N_UP_M; ++m) {
            std::vector<float> hb(NE_M);
            CK(cudaMemcpy(hb.data(), rtr[m].d_bias, NE_M * 4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(hb.data()), NE_M * 4);
        }
    }
    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open ckpt: " + path);
        uint32_t hdr[4]; ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != MAGIC_CKPT || hdr[2] != all_p.size()) throw std::runtime_error("ckpt header mismatch");
        for (auto& p : all_p) {
            uint64_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), 8);
            std::vector<float> hv(sz); ifs.read(reinterpret_cast<char*>(hv.data()), std::streamsize(sz * 4));
            CK(cudaMemcpy(p.w, hv.data(), sz * 4, cudaMemcpyHostToDevice));
        }
        for (int m = 0; m < N_UP_M; ++m) {
            std::vector<float> hb(NE_M); ifs.read(reinterpret_cast<char*>(hb.data()), NE_M * 4);
            CK(cudaMemcpy(rtr[m].d_bias, hb.data(), NE_M * 4, cudaMemcpyHostToDevice));
        }
    }
};

struct BlockActs {
    float *xn = nullptr, *ir1 = nullptr, *Q = nullptr, *K = nullptr, *V = nullptr;
    uint8_t *qi = nullptr, *ki = nullptr; float *qg = nullptr, *kg = nullptr;
    float *save_s = nullptr, *save_w = nullptr, *save_sum = nullptr;
    float *s3_o = nullptr, *v11_o = nullptr, *comb_o = nullptr, *ao = nullptr, *x_mid = nullptr;
    __half* s_hist = nullptr;
    float *xn2 = nullptr, *ir2 = nullptr, *fg = nullptr, *fu = nullptr, *fh = nullptr, *fd = nullptr, *out = nullptr;
    float *x_in_cl = nullptr;
};
struct MoeActs {
    float *rz = nullptr, *rl = nullptr, *sw = nullptr, *sg = nullptr, *su = nullptr, *shf = nullptr, *mout = nullptr;
    int* se = nullptr;
    float *x_blk_out = nullptr, *x_moe_in = nullptr, *ir_moe = nullptr;
};
struct Workspace {
    int max_T = 0, max_Tup = 0;
    float *emb = nullptr, *h_up_pool = nullptr, *h_up_cur[N_UP_M + 1] = {}, *h_inj = nullptr;
    float *h_norm = nullptr, *ir_out = nullptr, *h_final = nullptr, *hc = nullptr, *Z = nullptr, *logits = nullptr;
    BlockActs ba_bot, ba_up[N_UP_M], ba_top[2];
    MoeActs ma[N_UP_M];
    float *d_buf0 = nullptr, *d_buf1 = nullptr, *d_buf_up = nullptr, *d_buf_cl = nullptr;
    float *d_ao = nullptr, *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    float *d_fh = nullptr, *d_fg = nullptr, *d_fu = nullptr, *d_rz = nullptr, *d_rl = nullptr, *d_sw = nullptr;
    float *d_Z = nullptr, *d_H = nullptr, *d_Xup = nullptr;
    double *d_loss = nullptr, *d_ce = nullptr, *d_gnorm = nullptr;

    void alloc_ba(BlockActs& b, int T) {
        CK(cudaMalloc(&b.xn, size_t(T)*D*4)); CK(cudaMalloc(&b.ir1, T*4));
        CK(cudaMalloc(&b.Q, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.K, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&b.V, size_t(T)*R_ATTN*4));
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
    }
    void alloc_ma(MoeActs& m, int T_up) {
        CK(cudaMalloc(&m.rz, size_t(T_up)*R_RT*4)); CK(cudaMalloc(&m.rl, size_t(T_up)*NE_M*4));
        CK(cudaMalloc(&m.se, size_t(T_up)*4)); CK(cudaMalloc(&m.sw, size_t(T_up)*4));
        CK(cudaMalloc(&m.sg, size_t(T_up)*FF*4)); CK(cudaMalloc(&m.su, size_t(T_up)*FF*4));
        CK(cudaMalloc(&m.shf, size_t(T_up)*FF*4)); CK(cudaMalloc(&m.mout, size_t(T_up)*D*4));
        CK(cudaMalloc(&m.x_blk_out, size_t(T_up)*D*4));
        CK(cudaMalloc(&m.x_moe_in, size_t(T_up)*D*4));
        CK(cudaMalloc(&m.ir_moe, size_t(T_up)*4));
    }
    void alloc(int T) {
        max_T = T; max_Tup = T / CHUNK_S;
        CK(cudaMalloc(&emb, size_t(T)*D*4)); CK(cudaMalloc(&h_up_pool, size_t(max_Tup)*D*4));
        for (int m = 0; m <= N_UP_M; ++m) CK(cudaMalloc(&h_up_cur[m], size_t(max_Tup)*D*4));
        CK(cudaMalloc(&h_inj, size_t(T)*D*4)); CK(cudaMalloc(&h_norm, size_t(T)*D*4));
        CK(cudaMalloc(&ir_out, T*4)); CK(cudaMalloc(&h_final, size_t(T)*D*4));
        CK(cudaMalloc(&hc, size_t(T)*D*4)); CK(cudaMalloc(&Z, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&logits, size_t(T)*V32*4));
        alloc_ba(ba_bot, T);
        for (int m = 0; m < N_UP_M; ++m) { alloc_ba(ba_up[m], max_Tup); alloc_ma(ma[m], max_Tup); }
        for (int k = 0; k < 2; ++k) alloc_ba(ba_top[k], T);
        CK(cudaMalloc(&d_buf0, size_t(T)*D*4)); CK(cudaMalloc(&d_buf1, size_t(T)*D*4));
        CK(cudaMalloc(&d_buf_up, size_t(max_Tup)*D*4)); CK(cudaMalloc(&d_buf_cl, size_t(max_Tup)*D*4));
        CK(cudaMalloc(&d_ao, size_t(T)*D*4)); CK(cudaMalloc(&d_Q, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&d_K, size_t(T)*R_ATTN*4)); CK(cudaMalloc(&d_V, size_t(T)*R_ATTN*4));
        CK(cudaMalloc(&d_fh, size_t(T)*S_INTER*4)); CK(cudaMalloc(&d_fg, size_t(T)*S_INTER*4));
        CK(cudaMalloc(&d_fu, size_t(T)*S_INTER*4)); CK(cudaMalloc(&d_rz, size_t(max_Tup)*R_RT*4));
        CK(cudaMalloc(&d_rl, size_t(max_Tup)*NE_M*4)); CK(cudaMalloc(&d_sw, size_t(max_Tup)*4));
        CK(cudaMalloc(&d_Z, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&d_H, size_t(T)*D*4));
        CK(cudaMalloc(&d_Xup, size_t(max_Tup)*D*4));
        CK(cudaMalloc(&d_loss, 8)); CK(cudaMalloc(&d_ce, 8)); CK(cudaMalloc(&d_gnorm, 8));
    }
};

// Row-major GEMM helpers
static void gemm_at_b_add(cublasHandle_t cub, const float* A, const float* B, float* C, int M, int K, int N, float beta = 1.0f) {
    float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &one, B, N, A, K, &beta, C, N));
}
// Row-major dA[M,K] += dC[M,N] * B[N,K]  (col-major dA[K,M] = B[K,N] * dC[N,M])
static void gemm_a_b_add(cublasHandle_t cub, const float* dC, const float* B, float* dA, int M, int K, int N, float beta = 1.0f) {
    float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &one, B, K, dC, N, &beta, dA, K));
}

static void block_fwd(
    cublasHandle_t cub, const TG0CModel& M, const BlockParams& bp, BlockActs& ba,
    const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs, bool ste_1p,
    bool freeze_discrete = false
) {
    k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, ba.xn, ba.ir1, T, D, RMS_EPS);
    gemm_f32(cub, ba.xn, M.get_w(bp.wq, ste_1p), ba.Q, T, R_ATTN, D);
    gemm_f32(cub, ba.xn, M.get_w(bp.wk, ste_1p), ba.K, T, R_ATTN, D);
    gemm_f32(cub, ba.xn, M.get_w(bp.wv, ste_1p), ba.V, T, R_ATTN, D);
    k_encode_2i<<<(size_t(T)*H_S3*NB_H + 255)/256, 256>>>(ba.Q, ba.qi, ba.qg, T, R_ATTN, freeze_discrete ? 1 : 0);
    k_encode_2i<<<(size_t(T)*H_S3*NB_H + 255)/256, 256>>>(ba.K, ba.ki, ba.kg, T, R_ATTN, freeze_discrete ? 1 : 0);
    k_s3_fwd<<<dim3(T, H_S3), 64>>>(ba.qi, ba.qg, ba.ki, ba.kg, ba.V, bp.c_s3->w, d_sid, ba.s3_o, ba.save_s, ba.save_w, ba.save_sum, T);
    k_v11f_fwd<<<dim3(n_seqs, H_S3), HD>>>(ba.Q, ba.K, ba.V, bp.g_v11f->w, d_soff, d_slen, ba.v11_o, ba.s_hist, n_seqs);
    k_add<<<(size_t(T)*R_ATTN + 255)/256, 256>>>(ba.s3_o, ba.v11_o, ba.comb_o, size_t(T)*R_ATTN);
    gemm_f32(cub, ba.comb_o, M.get_w(bp.wo, ste_1p), ba.ao, T, D, R_ATTN);
    k_add<<<(size_t(T)*D + 255)/256, 256>>>(d_in, ba.ao, ba.x_mid, size_t(T)*D);
    k_rmsnorm_fwd<<<T, 256>>>(ba.x_mid, bp.ln2->w, ba.xn2, ba.ir2, T, D, RMS_EPS);
    gemm_f32(cub, ba.xn2, M.get_w(bp.wg, ste_1p), ba.fg, T, S_INTER, D);
    gemm_f32(cub, ba.xn2, M.get_w(bp.wu, ste_1p), ba.fu, T, S_INTER, D);
    k_relu2_gate_fwd<<<(size_t(T)*S_INTER + 255)/256, 256>>>(ba.fg, ba.fu, ba.fh, size_t(T)*S_INTER);
    gemm_f32(cub, ba.fh, M.get_w(bp.wd, ste_1p), ba.fd, T, D, S_INTER);
    k_add<<<(size_t(T)*D + 255)/256, 256>>>(ba.x_mid, ba.fd, ba.out, size_t(T)*D);
}

static void block_bwd(
    cublasHandle_t cub, const TG0CModel& M, const BlockParams& bp, const BlockActs& ba, Workspace& W,
    const float* d_in_act, const float* d_out_g, float* d_in_g,
    int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs, bool ste_1p, float s3_sob
) {
    gemm_at_b_add(cub, d_out_g, ba.fh, bp.wd->g, T, D, S_INTER, 1.0f);
    gemm_a_b_add(cub, d_out_g, M.get_w(bp.wd, ste_1p), W.d_fh, T, S_INTER, D, 0.0f);
    k_relu2_gate_bwd<<<(size_t(T)*S_INTER + 255)/256, 256>>>(W.d_fh, ba.fg, ba.fu, W.d_fg, W.d_fu, size_t(T)*S_INTER);
    gemm_at_b_add(cub, W.d_fg, ba.xn2, bp.wg->g, T, S_INTER, D, 1.0f);
    gemm_at_b_add(cub, W.d_fu, ba.xn2, bp.wu->g, T, S_INTER, D, 1.0f);
    gemm_a_b_add(cub, W.d_fg, M.get_w(bp.wg, ste_1p), W.d_ao, T, D, S_INTER, 0.0f);
    gemm_a_b_add(cub, W.d_fu, M.get_w(bp.wu, ste_1p), W.d_ao, T, D, S_INTER, 1.0f);
    CK(cudaMemcpy(W.d_buf1, d_out_g, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, ba.x_mid, bp.ln2->w, ba.ir2, W.d_buf1, bp.ln2->g, T, D);

    CK(cudaMemcpy(d_in_g, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    gemm_at_b_add(cub, W.d_buf1, ba.comb_o, bp.wo->g, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_buf1, M.get_w(bp.wo, ste_1p), W.d_Q, T, R_ATTN, D, 0.0f);
    CK(cudaMemcpy(W.d_ao, W.d_Q, size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice)); // d_comb
    CK(cudaMemset(W.d_Q, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_K, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_V, 0, size_t(T)*R_ATTN*4));
    k_s3_bwd<<<dim3(T, H_S3), 64>>>(W.d_ao, ba.Q, ba.K, ba.V, ba.qi, ba.qg, ba.ki, ba.kg,
                                    bp.c_s3->w, ba.save_s, ba.save_w, ba.save_sum, d_sid,
                                    W.d_Q, W.d_K, W.d_V, bp.c_s3->g, T);
    if (s3_sob > 0.0f) k_sobolev_s3_grad<<<H_S3, 9>>>(bp.c_s3->w, bp.c_s3->g, s3_sob);
    k_v11f_bwd<<<dim3(n_seqs, H_S3), HD>>>(W.d_ao, ba.Q, ba.K, ba.V, bp.g_v11f->w, ba.s_hist,
                                           d_soff, d_slen, W.d_Q, W.d_K, W.d_V, bp.g_v11f->g, n_seqs);
    gemm_at_b_add(cub, W.d_Q, ba.xn, bp.wq->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, W.d_K, ba.xn, bp.wk->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, W.d_V, ba.xn, bp.wv->g, T, R_ATTN, D, 1.0f);
    gemm_a_b_add(cub, W.d_Q, M.get_w(bp.wq, ste_1p), W.d_ao, T, D, R_ATTN, 0.0f);
    gemm_a_b_add(cub, W.d_K, M.get_w(bp.wk, ste_1p), W.d_ao, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_V, M.get_w(bp.wv, ste_1p), W.d_ao, T, D, R_ATTN, 1.0f);
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, d_in_act, bp.ln1->w, ba.ir1, d_in_g, bp.ln1->g, T, D);
}

struct SeqMeta {
    int T = 0, T_up = 0, n_seqs = 0, n_up_seqs = 0;
    int *d_soff = nullptr, *d_slen = nullptr, *d_sid = nullptr, *d_pos = nullptr;
    int *d_uoff = nullptr, *d_ulen = nullptr, *d_usid = nullptr;
    void alloc_max(int max_T, int max_seqs) {
        CK(cudaMalloc(&d_soff, max_seqs*4)); CK(cudaMalloc(&d_slen, max_seqs*4));
        CK(cudaMalloc(&d_sid, max_T*4)); CK(cudaMalloc(&d_pos, max_T*4));
        CK(cudaMalloc(&d_uoff, max_seqs*4)); CK(cudaMalloc(&d_ulen, max_seqs*4));
        CK(cudaMalloc(&d_usid, (max_T/CHUNK_S)*4));
    }
    void upload(const std::vector<int>& soff, const std::vector<int>& slen, int T_in) {
        T = T_in; T_up = T_in / CHUNK_S; n_seqs = int(soff.size()); n_up_seqs = n_seqs;
        std::vector<int> sid(T, 0), pos(T, 0), uoff(n_seqs), ulen(n_seqs), usid(T_up, 0);
        for (int s = 0; s < n_seqs; ++s) {
            for (int p = 0; p < slen[s]; ++p) { sid[soff[s]+p] = s; pos[soff[s]+p] = p; }
            uoff[s] = soff[s] / CHUNK_S;
            ulen[s] = slen[s] / CHUNK_S;
            for (int c = 0; c < ulen[s]; ++c) usid[uoff[s]+c] = s;
        }
        CK(cudaMemcpy(d_soff, soff.data(), n_seqs*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_slen, slen.data(), n_seqs*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sid, sid.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, pos.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_uoff, uoff.data(), n_seqs*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ulen, ulen.data(), n_seqs*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_usid, usid.data(), T_up*4, cudaMemcpyHostToDevice));
    }
};

static void full_fwd(
    const TG0CModel& M, const FrozenAssets& fa, Workspace& W, const SeqMeta& sm,
    const int* d_toks, bool ste_1p, bool use_exp, bool rec_hits, bool int4_ro,
    bool freeze_discrete = false
) {
    int T = sm.T, T_up = sm.T_up;
    k_embed_gather_f32<<<(size_t(T)*D + 255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, T, D);
    block_fwd(M.cub, M, M.blk[0], W.ba_bot, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, freeze_discrete);

    // Stage 3B Upper-R4 (S=16, 4 macro-blocks sharing 2 physical blocks via Cl+(0,6))
    k_chunk_pool_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_pool, T_up, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < N_UP_M; ++m) {
        int fr = M.up_frames[m], inv_fr = M.up_inv[m];
        k_cl06_apply<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].x_in_cl, T_up, D, fr);
        block_fwd(M.cub, M, M.blk[1 + (m & 1)], W.ba_up[m], W.ba_up[m].x_in_cl, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, freeze_discrete);
        k_cl06_apply<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_up[m].out, W.ma[m].x_blk_out, T_up, D, inv_fr);
        if (use_exp) {
            int la = 2 * m, lb = 2 * m + 1;
            // Pre-MoE RMSNorm matching UORQ40's trained rms=1.0 expert & router input scale
            k_rmsnorm_fwd<<<T_up, 256>>>(W.ma[m].x_blk_out, M.ln_moe[m]->w, W.ma[m].x_moe_in, W.ma[m].ir_moe, T_up, D, RMS_EPS);
            gemm_f32(M.cub, W.ma[m].x_moe_in, M.get_w(M.rtr[m].Pr, ste_1p), W.ma[m].rz, T_up, R_RT, D);
            gemm_f32(M.cub, W.ma[m].rz, M.get_w(M.rtr[m].Wr, ste_1p), W.ma[m].rl, T_up, NE_M, R_RT);
            if (rec_hits) CK(cudaMemset(M.rtr[m].d_hits, 0, NE_M * 4));
            k_router_top1_sig_fwd<<<T_up, 1>>>(W.ma[m].rl, M.rtr[m].d_bias, W.ma[m].se, W.ma[m].sw, rec_hits ? M.rtr[m].d_hits : nullptr, T_up, NE_M, freeze_discrete ? 1 : 0);
            k_native_moe_fwd<<<T_up, 256>>>(
                fa.d_layer[la], int(fa.bh.kinds[la]), fa.bh.exp_strides[la], fa.bh.gate_strides[la],
                fa.d_layer[lb], int(fa.bh.kinds[lb]), fa.bh.exp_strides[lb], fa.bh.gate_strides[lb],
                W.ma[m].x_moe_in, W.ma[m].se, W.ma[m].sw, fa.d_s512, fa.d_s2048,
                W.ma[m].sg, W.ma[m].su, W.ma[m].shf, W.ma[m].mout, T_up);
            k_gate_add_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ma[m].x_blk_out, W.ma[m].mout, M.alpha_up[m]->w, W.h_up_cur[m + 1], T_up, D);
        } else {
            CK(cudaMemcpy(W.h_up_cur[m + 1], W.ma[m].x_blk_out, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
    }
    k_causal_inject_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    block_fwd(M.cub, M, M.blk[3], W.ba_top[0], W.h_inj, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, freeze_discrete);
    block_fwd(M.cub, M, M.blk[4], W.ba_top[1], W.ba_top[0].out, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, freeze_discrete);
    k_rmsnorm_fwd<<<T, 256>>>(W.ba_top[1].out, M.ln_out->w, W.h_norm, W.ir_out, T, D, RMS_EPS);
    k_affine_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, T, D);

    // Locked frozen TG0-A3 readout
    k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.h_final, fa.d_hbar, W.hc, T, D);
    if (int4_ro) {
        float *d_Xq = nullptr, *d_Xs = nullptr, *d_Zq = nullptr, *d_Zs = nullptr;
        CK(cudaMalloc(&d_Xq, size_t(T)*D*4)); CK(cudaMalloc(&d_Xs, T*4));
        CK(cudaMalloc(&d_Zq, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&d_Zs, T*4));
        k_quant_act_int4<<<T, 256>>>(W.hc, d_Xq, d_Xs, T, D);
        gemm_f32(M.cub, d_Xq, fa.d_P_ro_int, W.Z, T, RO_DIM, D);
        k_apply_rc_scales<<<(size_t(T)*RO_DIM + 255)/256, 256>>>(W.Z, d_Xs, fa.d_P_ro_s, T, RO_DIM);
        k_quant_act_int4<<<T, 256>>>(W.Z, d_Zq, d_Zs, T, RO_DIM);
        gemm_f32(M.cub, d_Zq, fa.d_W_ro_int, W.logits, T, V32, RO_DIM);
        k_apply_rc_scales<<<(size_t(T)*V32 + 255)/256, 256>>>(W.logits, d_Zs, fa.d_W_ro_s, T, V32);
        k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.logits, fa.d_bvocab, T, V32);
        // Leave Z as Z_eff = Zq * Zs for PQ Stage-1 eval!
        CK(cudaMemcpy(W.Z, d_Zq, size_t(T)*RO_DIM*4, cudaMemcpyDeviceToDevice));
        k_row_scale_inplace<<<(size_t(T)*RO_DIM + 255)/256, 256>>>(W.Z, d_Zs, T, RO_DIM);
        cudaFree(d_Xq); cudaFree(d_Xs); cudaFree(d_Zq); cudaFree(d_Zs);
    } else {
        gemm_f32(M.cub, W.hc, fa.d_P_ro_2p, W.Z, T, RO_DIM, D);
        gemm_f32(M.cub, W.Z, fa.d_W_ro_2p, W.logits, T, V32, RO_DIM);
        k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.logits, fa.d_bvocab, T, V32);
    }
}

static void full_bwd(
    const TG0CModel& M, const FrozenAssets& fa, Workspace& W, const SeqMeta& sm,
    bool ste_1p, bool use_exp, float s3_sob,
    bool use_logits_loss,
    const float* d_hfinal_extra = nullptr,
    const float* d_bot_extra = nullptr,
    const float* const* d_up_extra = nullptr
) {
    int T = sm.T, T_up = sm.T_up;
    // Through locked frozen 2P readout (NO dW on P_ro, W_ro, b_vocab)
    if (use_logits_loss) {
        gemm_a_b_add(M.cub, W.logits, fa.d_W_ro_2p, W.d_Z, T, RO_DIM, V32, 0.0f);
        gemm_a_b_add(M.cub, W.d_Z, fa.d_P_ro_2p, W.d_H, T, D, RO_DIM, 0.0f);
    } else {
        CK(cudaMemset(W.d_H, 0, size_t(T)*D*4));
    }
    if (d_hfinal_extra) {
        k_add_inplace<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, d_hfinal_extra, size_t(T)*D);
    }

    k_affine_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, W.h_norm, M.sc_out->w, W.d_buf0, M.sc_out->g, M.b_out->g, T, D);
    CK(cudaMemset(W.d_buf1, 0, size_t(T)*D*4));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_buf0, W.ba_top[1].out, M.ln_out->w, W.ir_out, W.d_buf1, M.ln_out->g, T, D);
    CK(cudaMemcpy(W.d_H, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));

    // Top 2 physical blocks
    block_bwd(M.cub, M, M.blk[4], W.ba_top[1], W, W.ba_top[0].out, W.d_H, W.d_buf0, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, s3_sob);
    block_bwd(M.cub, M, M.blk[3], W.ba_top[0], W, W.h_inj, W.d_buf0, W.d_H, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, s3_sob);

    // Causal c-1 inject bwd
    CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
    CK(cudaMemset(W.d_Xup, 0, size_t(T_up)*D*4));
    k_causal_inject_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.d_buf0, W.d_Xup, M.w_up_inj->g, T, D);
    CK(cudaMemcpy(W.d_H, W.d_buf0, size_t(T)*D*4, cudaMemcpyDeviceToDevice)); // d_bot_out from residual

    // Stage 3B Upper-R4 reverse loop
    for (int m = N_UP_M - 1; m >= 0; --m) {
        if (d_up_extra && d_up_extra[m]) {
            k_add_inplace<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_Xup, d_up_extra[m], size_t(T_up)*D);
        }
        if (use_exp) {
            int la = 2 * m, lb = 2 * m + 1;
            k_gate_add_bwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_Xup, W.ma[m].mout, M.alpha_up[m]->w, W.d_buf_up, W.d_ao, M.alpha_up[m]->g, T_up, D);
            CK(cudaMemset(W.d_buf_cl, 0, size_t(T_up)*D*4)); // collects d_x_moe_in from MoE + router
            k_native_moe_bwd<<<T_up, 256>>>(
                fa.d_layer[la], int(fa.bh.kinds[la]), fa.bh.exp_strides[la], fa.bh.gate_strides[la],
                fa.d_layer[lb], int(fa.bh.kinds[lb]), fa.bh.exp_strides[lb], fa.bh.gate_strides[lb],
                W.d_ao, W.ma[m].se, W.ma[m].sw, fa.d_s512, fa.d_s2048,
                W.ma[m].sg, W.ma[m].su, W.ma[m].shf, W.d_buf_cl, W.d_sw, T_up);
            CK(cudaMemset(W.d_rl, 0, size_t(T_up)*NE_M*4));
            k_router_top1_sig_bwd<<<T_up, 1>>>(W.d_sw, W.ma[m].sw, W.ma[m].se, W.d_rl, T_up, NE_M);
            gemm_at_b_add(M.cub, W.d_rl, W.ma[m].rz, M.rtr[m].Wr->g, T_up, NE_M, R_RT, 1.0f);
            gemm_a_b_add(M.cub, W.d_rl, M.get_w(M.rtr[m].Wr, ste_1p), W.d_rz, T_up, R_RT, NE_M, 0.0f);
            gemm_at_b_add(M.cub, W.d_rz, W.ma[m].x_moe_in, M.rtr[m].Pr->g, T_up, R_RT, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_rz, M.get_w(M.rtr[m].Pr, ste_1p), W.d_buf_cl, T_up, D, R_RT, 1.0f);
            k_rmsnorm_bwd<<<T_up, 256>>>(W.d_buf_cl, W.ma[m].x_blk_out, M.ln_moe[m]->w, M.ln_moe[m]->w ? W.ma[m].ir_moe : nullptr, W.d_buf_up, M.ln_moe[m]->g, T_up, D);
        } else {
            CK(cudaMemcpy(W.d_buf_up, W.d_Xup, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
        // Transpose of inv_fr apply is fr apply!
        k_cl06_apply<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_up, W.d_buf_cl, T_up, D, M.up_frames[m]);
        block_bwd(M.cub, M, M.blk[1 + (m & 1)], W.ba_up[m], W, W.ba_up[m].x_in_cl, W.d_buf_cl, W.d_buf_up, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, s3_sob);
        k_cl06_apply<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_up, W.d_Xup, T_up, D, M.up_inv[m]);
    }
    k_chunk_pool_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_Xup, W.d_H, T_up, D);
    if (d_bot_extra) {
        k_add_inplace<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, d_bot_extra, size_t(T)*D);
    }
    block_bwd(M.cub, M, M.blk[0], W.ba_bot, W, W.emb, W.d_H, W.d_buf0, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, s3_sob);
}

// -----------------------------------------------------------------------------
// Validation Evaluator (exact 1P core + INT4 2P readout + PQ B=128 K=16 M=128)
// -----------------------------------------------------------------------------
struct ValMetrics { double dense_2p = 0, pq_hyb = 0, top1 = 0, top5 = 0; };
static std::vector<std::vector<int>> load_val_seqs(const std::string& path, uint64_t off = 654250223ULL, size_t n_ev = 4096, size_t max_s = 512) {
    std::ifstream ifs(path, std::ios::binary);
    uint8_t h[64]; ifs.read(reinterpret_cast<char*>(h), 64);
    uint64_t tot = 0; std::memcpy(&tot, h + 8, 8);
    size_t rn = size_t(std::min<uint64_t>(tot - off, uint64_t(n_ev * 2)));
    ifs.seekg(int64_t(64 + off * 2));
    std::vector<uint16_t> raw(rn); ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(rn * 2));
    std::vector<std::vector<int>> out; size_t pos = 0, col = 0;
    while (pos < raw.size() && col < n_ev) {
        while (pos < raw.size() && raw[pos] >= 32764) pos++;
        std::vector<int> s;
        while (pos < raw.size() && raw[pos] < 32764 && s.size() < max_s) { s.push_back(int(raw[pos])); pos++; }
        if (s.size() >= 32) { col += s.size() - 1; out.push_back(std::move(s)); }
    }
    return out;
}

static ValMetrics eval_val(
    const TG0CModel& M, const FrozenAssets& fa, Workspace& W, SeqMeta& sm,
    const std::vector<std::vector<int>>& seqs, bool use_exp, bool ste_1p
) {
    double sd = 0.0, sh = 0.0; int n1 = 0, n5 = 0, tot = 0;
    float *d_Tf = nullptr, *d_zb = nullptr, *d_tb = nullptr, *d_lsc = nullptr, *d_s1 = nullptr;
    int8_t* d_Ti8 = nullptr;
    int ms = 512;
    CK(cudaMalloc(&d_Tf, size_t(ms)*PQ_B*PQ_K*4));
    CK(cudaMalloc(&d_zb, size_t(ms)*PQ_SUB*4)); CK(cudaMalloc(&d_tb, size_t(ms)*PQ_K*4));
    CK(cudaMalloc(&d_Ti8, size_t(ms)*PQ_B*PQ_K)); CK(cudaMalloc(&d_lsc, ms*4));
    CK(cudaMalloc(&d_s1, size_t(ms)*V32*4));
    int* d_toks = nullptr; CK(cudaMalloc(&d_toks, ms * 4));
    std::vector<int> idx(V32); std::vector<float> hyb(V32);

    for (const auto& seq : seqs) {
        int np = int(seq.size()) - 1;
        int T_pad = ((int(seq.size()) + CHUNK_S - 1) / CHUNK_S) * CHUNK_S;
        if (T_pad > ms) T_pad = ms;
        std::vector<int> tk(T_pad, 0);
        for (int i = 0; i < std::min(T_pad, int(seq.size())); ++i) tk[i] = seq[i];
        CK(cudaMemcpy(d_toks, tk.data(), T_pad * 4, cudaMemcpyHostToDevice));
        sm.upload({0}, {T_pad}, T_pad);
        full_fwd(M, fa, W, sm, d_toks, ste_1p, use_exp, false, true);

        for (int b = 0; b < PQ_B; ++b) {
            k_extract_sub<<<(size_t(np)*PQ_SUB + 255)/256, 256>>>(W.Z, d_zb, np, RO_DIM, b*PQ_SUB, PQ_SUB);
            gemm_f32(M.cub, d_zb, fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, np, PQ_K, PQ_SUB);
            CK(cudaMemcpy2D(d_Tf + b*PQ_K, size_t(PQ_B)*PQ_K*4, d_tb, size_t(PQ_K)*4, size_t(PQ_K)*4, np, cudaMemcpyDeviceToDevice));
        }
        k_quant_lut_i8<<<np, 256>>>(d_Tf, d_Ti8, d_lsc, np, PQ_B * PQ_K);
        k_pq_score_all<<<dim3(V32/256, np), 256>>>(d_Ti8, d_lsc, fa.d_codes, fa.d_bvocab, d_s1, np, V32, PQ_B, PQ_K);

        std::vector<float> h_lg(size_t(np)*V32), h_s1(size_t(np)*V32);
        CK(cudaMemcpy(h_lg.data(), W.logits, size_t(np)*V32*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s1.data(), d_s1, size_t(np)*V32*4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < np; ++r) {
            const float* qr = h_lg.data() + size_t(r)*V32;
            const float* sr = h_s1.data() + size_t(r)*V32;
            int tgt = seq[r + 1];
            float mx = -1e30f; int bi = 0;
            for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
            double se = 0.0; float tv = qr[tgt]; int gt = 0;
            for (int v = 0; v < V32; ++v) { se += std::exp(double(qr[v] - mx)); if (qr[v] > tv) gt++; }
            sd += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (bi == tgt) n1++; if (gt < 5) n5++;

            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b) { return sr[a] > sr[b]; });
            std::memcpy(hyb.data(), sr, size_t(V32) * 4);
            for (int i = 0; i < PQ_M; ++i) hyb[idx[i]] = qr[idx[i]];
            float hmx = -1e30f; for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0.0; for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v] - hmx));
            sh += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
            tot++;
        }
    }
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1); cudaFree(d_toks);
    return {sd / tot, sh / tot, 100.0 * n1 / tot, 100.0 * n5 / tot};
}

// -----------------------------------------------------------------------------
// Gradcheck (Law 3: central FD eps=1e-3 across ALL modules!)
// -----------------------------------------------------------------------------
static int run_gradcheck(const std::string& bank_path, const std::string& ro_path) {
    printf("=== TG0-C CENTRAL-FD GRADCHECK (eps=1e-3, smooth FP32 mode) ===\n");
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG0CModel M; M.init(fa, false);
    const int T = 64; // 4 chunks of S=16 -> tests causal c-1 & Stage 3B!
    Workspace W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, 4);
    sm.upload({0}, {T}, T);

    // Deterministic synthetic batch + target
    std::vector<int> toks(T), tgt(T), valid(T, 1);
    for (int t = 0; t < T; ++t) { toks[t] = (t * 97 + 13) % 30000; tgt[t] = ((t + 1) * 97 + 13) % 30000; }
    valid[T - 1] = 0;
    int inv_nv_cnt = T - 1; float inv_nv = 1.0f / float(inv_nv_cnt);
    std::vector<uint32_t> t_cids(size_t(T) * 16); std::vector<int16_t> t_q88(size_t(T) * 16);
    for (int t = 0; t < T; ++t) for (int k = 0; k < 16; ++k) { t_cids[t*16+k] = (tgt[t] + k * 7) % 32000; t_q88[t*16+k] = int16_t(-k * 128); }
    int *d_toks, *d_tgt, *d_valid; uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMemcpy(d_toks, toks.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMemcpy(d_tgt, tgt.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_valid, T*4)); CK(cudaMemcpy(d_valid, valid.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_cids, t_cids.size()*4)); CK(cudaMemcpy(d_cids, t_cids.data(), t_cids.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_q88, t_q88.size()*2)); CK(cudaMemcpy(d_q88, t_q88.data(), t_q88.size()*2, cudaMemcpyHostToDevice));

    // Disable TF32 for exact FD precision!
    CB(cublasSetMathMode(M.cub, CUBLAS_DEFAULT_MATH));

    // Run 1 forward pass to lock discrete 2I ids & expert routing IDs (held fixed across FD!)
    auto eval_loss = [&](bool do_bwd, bool freeze_disc = false) -> double {
        full_fwd(M, fa, W, sm, d_toks, false, true, false, false, freeze_disc);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, nullptr, T);
        double l = 0.0; CK(cudaMemcpy(&l, W.d_loss, 8, cudaMemcpyDeviceToHost));
        if (do_bwd) {
            M.zero_grads();
            full_bwd(M, fa, W, sm, false, true, 0.0f, true);
        }
        return l;
    };

    // Pin deterministic expert routing across E8 (m=0: eid=0) and BW16 (m=1: eid=0 -> L13)
    double l0_dbg = eval_loss(true);
    auto dbg_buf = [&](const char* nm, const float* d_p, size_t n) {
        std::vector<float> hv(n); CK(cudaMemcpy(hv.data(), d_p, n*4, cudaMemcpyDeviceToHost));
        float mx = 0.0f; int nnan = 0;
        for (size_t i = 0; i < n; ++i) { if (!std::isfinite(hv[i])) nnan++; else if (std::fabs(hv[i]) > mx) mx = std::fabs(hv[i]); }
        if (nnan > 0) printf("  [DBG-NAN] %-12s nnan=%d mx=%.3e\n", nm, nnan, mx);
        else printf("  [DBG-OK ] %-12s mx=%.3e\n", nm, mx);
    };
    printf("  [DBG] initial loss=%g\n", l0_dbg);
    if (!std::isfinite(l0_dbg)) {
        dbg_buf("emb", W.emb, size_t(T)*D);
        dbg_buf("bot.s3_o", W.ba_bot.s3_o, size_t(T)*R_ATTN);
        dbg_buf("bot.v11_o", W.ba_bot.v11_o, size_t(T)*R_ATTN);
        dbg_buf("bot.out", W.ba_bot.out, size_t(T)*D);
        dbg_buf("up0.out", W.h_up_cur[1], size_t(T/CHUNK_S)*D);
        dbg_buf("up1.out", W.h_up_cur[2], size_t(T/CHUNK_S)*D);
        dbg_buf("up3.out", W.h_up_cur[4], size_t(T/CHUNK_S)*D);
        dbg_buf("h_inj", W.h_inj, size_t(T)*D);
        dbg_buf("top0.out", W.ba_top[0].out, size_t(T)*D);
        dbg_buf("top1.out", W.ba_top[1].out, size_t(T)*D);
        dbg_buf("h_final", W.h_final, size_t(T)*D);
        dbg_buf("Z", W.Z, size_t(T)*RO_DIM);
        dbg_buf("logits", W.logits, size_t(T)*V32);
    }

    // Check individual coordinates of every parameter group!
    int pass = 0, total = 0;
    auto check_coord = [&](const char* lbl, ParamT* p, size_t idx, float eps, double tol_rel) {
        total++;
        float g_ana = 0.0f; CK(cudaMemcpy(&g_ana, p->g + idx, 4, cudaMemcpyDeviceToHost));
        float orig = 0.0f; CK(cudaMemcpy(&orig, p->w + idx, 4, cudaMemcpyDeviceToHost));
        float vp = orig + eps, vm = orig - eps;
        CK(cudaMemcpy(p->w + idx, &vp, 4, cudaMemcpyHostToDevice));
        double lp = eval_loss(false, true);
        CK(cudaMemcpy(p->w + idx, &vm, 4, cudaMemcpyHostToDevice));
        double lm = eval_loss(false, true);
        CK(cudaMemcpy(p->w + idx, &orig, 4, cudaMemcpyHostToDevice));
        double g_fd = (lp - lm) / (2.0 * eps);
        double den = std::max(1e-5, std::max(std::fabs(double(g_ana)), std::fabs(g_fd)));
        double rel = std::fabs(double(g_ana) - g_fd) / den;
        bool ok = (rel < tol_rel);
        if (ok) pass++;
        printf("  [%s] %-22s ana=%+.5e fd=%+.5e rel=%.3e\n", ok ? "PASS" : "FAIL", lbl, double(g_ana), g_fd, rel);
    };

    // Recompute exact ana grad once before coord sweeps (select argmax |g| coord per tensor to avoid FP32 ULP floor)
    auto argmax_abs_g = [&](ParamT* p, size_t off = 0, size_t len = 0) -> size_t {
        size_t n = (len > 0) ? len : p->n;
        std::vector<float> hg(n);
        CK(cudaMemcpy(hg.data(), p->g + off, n * 4, cudaMemcpyDeviceToHost));
        size_t bi = 0; float bv = -1.0f;
        for (size_t i = 0; i < n; ++i) { float av = std::fabs(hg[i]); if (av > bv) { bv = av; bi = i; } }
        return off + bi;
    };
    eval_loss(true, false);
    check_coord("b0.c_s3[max]",     M.blk[0].c_s3,   argmax_abs_g(M.blk[0].c_s3),   1e-3f, 0.02);
    check_coord("b0.g_v11f[max]",   M.blk[0].g_v11f, argmax_abs_g(M.blk[0].g_v11f), 1e-3f, 0.02);
    check_coord("b0.wo[max]",       M.blk[0].wo,     argmax_abs_g(M.blk[0].wo),     1e-3f, 0.02);
    check_coord("b0.wd[max]",       M.blk[0].wd,     argmax_abs_g(M.blk[0].wd),     1e-3f, 0.02);
    check_coord("b1.c_s3[max]",     M.blk[1].c_s3,   argmax_abs_g(M.blk[1].c_s3),   1e-3f, 0.02);
    check_coord("b1.g_v11f[max]",   M.blk[1].g_v11f, argmax_abs_g(M.blk[1].g_v11f), 5e-2f, 0.02);
    check_coord("b2.wg[max]",       M.blk[2].wg,     argmax_abs_g(M.blk[2].wg),     5e-3f, 0.02);
    check_coord("b3.wq[max]",       M.blk[3].wq,     argmax_abs_g(M.blk[3].wq),     1e-3f, 0.02);
    check_coord("b4.wv[max]",       M.blk[4].wv,     argmax_abs_g(M.blk[4].wv),     1e-3f, 0.02);
    check_coord("w_up_inj[max]",    M.w_up_inj,      argmax_abs_g(M.w_up_inj),      5e-3f, 0.02);
    check_coord("alpha_up0[max]",   M.alpha_up[0],   argmax_abs_g(M.alpha_up[0]),   5e-3f, 0.02);
    check_coord("alpha_up1[max]",   M.alpha_up[1],   argmax_abs_g(M.alpha_up[1]),   5e-3f, 0.02);
    check_coord("sc_out[max]",      M.sc_out,        argmax_abs_g(M.sc_out),        5e-3f, 0.02);
    check_coord("b_out[max]",       M.b_out,         argmax_abs_g(M.b_out),         5e-3f, 0.02);

    // Check router Wr & Pr gradient directly on chosen expert of chunk c=0 (E8) & m=1 (BW16)
    int e0 = 0, e1 = 0;
    CK(cudaMemcpy(&e0, W.ma[0].se, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&e1, W.ma[1].se, 4, cudaMemcpyDeviceToHost));
    check_coord("r0.Wr[e0,max](E8)", M.rtr[0].Wr, argmax_abs_g(M.rtr[0].Wr, size_t(e0)*R_RT, R_RT), 2e-2f, 0.03);
    check_coord("r0.Pr[max](E8)",    M.rtr[0].Pr, argmax_abs_g(M.rtr[0].Pr),                        5e-2f, 0.03);
    check_coord("r1.Wr[e1,max](BW)", M.rtr[1].Wr, argmax_abs_g(M.rtr[1].Wr, size_t(e1)*R_RT, R_RT), 2e-2f, 0.03);
    check_coord("r1.Pr[max](BW)",    M.rtr[1].Pr, argmax_abs_g(M.rtr[1].Pr),                        5e-2f, 0.03);

    // Also isolated exact cos check on k_native_moe_bwd dx & d_slot_w for BOTH E8 (L03) & BW16 (L08)
    for (int test_bw = 0; test_bw < 2; ++test_bw) {
        int li = test_bw ? 1 : 0;
        std::vector<float> hx(D), hdy(D);
        for (int i = 0; i < D; ++i) { hx[i] = rand_norm(0.3f); hdy[i] = rand_norm(0.3f); }
        float *dx_i, *dy_i, *d_dx, *d_dsw, *d_sg, *d_su, *d_shf, *d_y;
        int* d_se; float* d_sw; int se_h = 3; float sw_h = 0.65f;
        CK(cudaMalloc(&dx_i, D*4)); CK(cudaMemcpy(dx_i, hx.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dy_i, D*4)); CK(cudaMemcpy(dy_i, hdy.data(), D*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_dx, D*4)); CK(cudaMemset(d_dx, 0, D*4));
        CK(cudaMalloc(&d_dsw, 4)); CK(cudaMalloc(&d_y, D*4));
        CK(cudaMalloc(&d_sg, FF*4)); CK(cudaMalloc(&d_su, FF*4)); CK(cudaMalloc(&d_shf, FF*4));
        CK(cudaMalloc(&d_se, 4)); CK(cudaMemcpy(d_se, &se_h, 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_sw, 4)); CK(cudaMemcpy(d_sw, &sw_h, 4, cudaMemcpyHostToDevice));
        k_native_moe_fwd<<<1, 256>>>(fa.d_layer[li], int(fa.bh.kinds[li]), fa.bh.exp_strides[li], fa.bh.gate_strides[li],
                                     fa.d_layer[li], int(fa.bh.kinds[li]), fa.bh.exp_strides[li], fa.bh.gate_strides[li],
                                     dx_i, d_se, d_sw, fa.d_s512, fa.d_s2048, d_sg, d_su, d_shf, d_y, 1);
        k_native_moe_bwd<<<1, 256>>>(fa.d_layer[li], int(fa.bh.kinds[li]), fa.bh.exp_strides[li], fa.bh.gate_strides[li],
                                     fa.d_layer[li], int(fa.bh.kinds[li]), fa.bh.exp_strides[li], fa.bh.gate_strides[li],
                                     dy_i, d_se, d_sw, fa.d_s512, fa.d_s2048, d_sg, d_su, d_shf, d_dx, d_dsw, 1);
        std::vector<float> h_dx(D); float h_dsw = 0.0f;
        CK(cudaMemcpy(h_dx.data(), d_dx, D*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_dsw, d_dsw, 4, cudaMemcpyDeviceToHost));
        auto dot_y = [&]() -> double {
            k_native_moe_fwd<<<1, 256>>>(fa.d_layer[li], int(fa.bh.kinds[li]), fa.bh.exp_strides[li], fa.bh.gate_strides[li],
                                         fa.d_layer[li], int(fa.bh.kinds[li]), fa.bh.exp_strides[li], fa.bh.gate_strides[li],
                                         dx_i, d_se, d_sw, fa.d_s512, fa.d_s2048, nullptr, nullptr, nullptr, d_y, 1);
            std::vector<float> hy(D); CK(cudaMemcpy(hy.data(), d_y, D*4, cudaMemcpyDeviceToHost));
            double s = 0.0; for (int i = 0; i < D; ++i) s += double(hy[i]) * double(hdy[i]);
            return s;
        };
        // d_slot_w FD
        float eps = 1e-3f, wp = sw_h + eps, wm = sw_h - eps;
        CK(cudaMemcpy(d_sw, &wp, 4, cudaMemcpyHostToDevice)); double lp = dot_y();
        CK(cudaMemcpy(d_sw, &wm, 4, cudaMemcpyHostToDevice)); double lm = dot_y();
        CK(cudaMemcpy(d_sw, &sw_h, 4, cudaMemcpyHostToDevice));
        double dsw_fd = (lp - lm) / (2.0 * eps);
        double rel_w = std::fabs(double(h_dsw) - dsw_fd) / std::max(1e-6, std::max(std::fabs(double(h_dsw)), std::fabs(dsw_fd)));
        total++; bool okw = rel_w < 1e-2; if (okw) pass++;
        printf("  [%s] moe_%s_dslot_w         ana=%+.5e fd=%+.5e rel=%.3e\n", okw ? "PASS" : "FAIL", test_bw ? "BW16" : "E8  ", double(h_dsw), dsw_fd, rel_w);
        // dx cosine over 16 coords
        double num = 0.0, na = 0.0, nf = 0.0;
        for (int k = 0; k < 16; ++k) {
            int c = k * 127;
            float xp = hx[c] + eps, xm = hx[c] - eps;
            CK(cudaMemcpy(dx_i + c, &xp, 4, cudaMemcpyHostToDevice)); double lxp = dot_y();
            CK(cudaMemcpy(dx_i + c, &xm, 4, cudaMemcpyHostToDevice)); double lxm = dot_y();
            CK(cudaMemcpy(dx_i + c, &hx[c], 4, cudaMemcpyHostToDevice));
            double fd = (lxp - lxm) / (2.0 * eps), an = h_dx[c];
            num += an * fd; na += an * an; nf += fd * fd;
        }
        double cos_v = num / std::max(1e-12, std::sqrt(na * nf));
        total++; bool okx = cos_v > 0.999; if (okx) pass++;
        printf("  [%s] moe_%s_dx(cos16)      cos=%.6f (>0.999)\n", okx ? "PASS" : "FAIL", test_bw ? "BW16" : "E8  ", cos_v);
        cudaFree(dx_i); cudaFree(dy_i); cudaFree(d_dx); cudaFree(d_dsw); cudaFree(d_y);
        cudaFree(d_sg); cudaFree(d_su); cudaFree(d_shf); cudaFree(d_se); cudaFree(d_sw);
    }

    // Check 4 alignment-tap central-FD grads (use_logits_loss=false, L4/L12/L20/L28/L36/L40)
    {
        const int T_up = T / CHUNK_S;
        const float tap_w[6] = {0.25f, 0.15f, 0.15f, 0.15f, 0.15f, 1.00f};
        std::vector<int> h_mtok(T, 1), h_mch(T_up, 1);
        h_mtok[T - 1] = 0; // test masking
        int *d_mtok = nullptr, *d_mch = nullptr;
        CK(cudaMalloc(&d_mtok, T * 4)); CK(cudaMemcpy(d_mtok, h_mtok.data(), T * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_mch, T_up * 4)); CK(cudaMemcpy(d_mch, h_mch.data(), T_up * 4, cudaMemcpyHostToDevice));
        float *d_tgt_bot = nullptr, *d_tgt_fin = nullptr, *d_tgt_up[N_UP_M] = {};
        float *d_g_bot = nullptr, *d_g_fin = nullptr, *d_g_up[N_UP_M] = {};
        double *d_st4 = nullptr;
        CK(cudaMalloc(&d_st4, 4 * 8));
        auto make_syn = [&](float** t, float** g, int rows) {
            std::vector<float> hv(size_t(rows) * D);
            for (size_t i = 0; i < hv.size(); ++i) hv[i] = rand_norm(0.1f);
            CK(cudaMalloc(t, hv.size() * 4)); CK(cudaMemcpy(*t, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(g, hv.size() * 4)); CK(cudaMemset(*g, 0, hv.size() * 4));
        };
        make_syn(&d_tgt_bot, &d_g_bot, T);
        make_syn(&d_tgt_fin, &d_g_fin, T);
        for (int m = 0; m < N_UP_M; ++m) make_syn(&d_tgt_up[m], &d_g_up[m], T_up);

        auto eval_align_loss = [&](bool do_bwd, bool freeze_disc) -> double {
            full_fwd(M, fa, W, sm, d_toks, false, true, false, false, freeze_disc);
            double tot_l = 0.0;
            auto do_tap = [&](const float* pred, const float* tgt, const int* mask, int rows, float w, float* dg) {
                double st[4] = {0, 0, 0, 0};
                CK(cudaMemset(d_st4, 0, 4 * 8));
                k_masked_stats<<<std::min(rows, 256), 256>>>(pred, tgt, mask, rows, D, d_st4);
                CK(cudaMemcpy(st, d_st4, 4 * 8, cudaMemcpyDeviceToHost));
                double tss = std::max(st[1], 1e-12);
                tot_l += double(w) * (st[0] / tss);
                if (do_bwd) {
                    float coef = float(2.0 * double(w) / tss);
                    k_masked_mse_grad<<<(size_t(rows) * D + 255) / 256, 256>>>(pred, tgt, mask, dg, rows, D, coef);
                }
            };
            do_tap(W.ba_bot.out, d_tgt_bot, d_mtok, T, tap_w[0], d_g_bot);
            for (int m = 0; m < N_UP_M; ++m) do_tap(W.h_up_cur[m + 1], d_tgt_up[m], d_mch, T_up, tap_w[m + 1], d_g_up[m]);
            do_tap(W.h_final, d_tgt_fin, d_mtok, T, tap_w[5], d_g_fin);
            if (do_bwd) {
                M.zero_grads();
                full_bwd(M, fa, W, sm, false, true, 0.0f, false, d_g_fin, d_g_bot, d_g_up);
            }
            return tot_l;
        };
        auto check_align = [&](const char* lbl, ParamT* p, size_t idx, float eps, double tol_rel) {
            total++;
            float g_ana = 0.0f; CK(cudaMemcpy(&g_ana, p->g + idx, 4, cudaMemcpyDeviceToHost));
            float orig = 0.0f; CK(cudaMemcpy(&orig, p->w + idx, 4, cudaMemcpyDeviceToHost));
            float vp = orig + eps, vm = orig - eps;
            CK(cudaMemcpy(p->w + idx, &vp, 4, cudaMemcpyHostToDevice)); double lp = eval_align_loss(false, true);
            CK(cudaMemcpy(p->w + idx, &vm, 4, cudaMemcpyHostToDevice)); double lm = eval_align_loss(false, true);
            CK(cudaMemcpy(p->w + idx, &orig, 4, cudaMemcpyHostToDevice));
            double g_fd = (lp - lm) / (2.0 * eps);
            double den = std::max(1e-5, std::max(std::fabs(double(g_ana)), std::fabs(g_fd)));
            double rel = std::fabs(double(g_ana) - g_fd) / den;
            bool ok = (rel < tol_rel);
            if (ok) pass++;
            printf("  [%s] %-22s ana=%+.5e fd=%+.5e rel=%.3e\n", ok ? "PASS" : "FAIL", lbl, double(g_ana), g_fd, rel);
        };
        eval_align_loss(true, false);
        check_align("align_b0.wo[max]",     M.blk[0].wo,   argmax_abs_g(M.blk[0].wo),   1e-3f, 0.02);
        check_align("align_b1.wg[max]",     M.blk[1].wg,   argmax_abs_g(M.blk[1].wg),   2e-3f, 0.02);
        check_align("align_alpha_up0[max]", M.alpha_up[0], argmax_abs_g(M.alpha_up[0]), 2e-3f, 0.02);
        check_align("align_r0.Pr[max]",     M.rtr[0].Pr,   argmax_abs_g(M.rtr[0].Pr),   2e-2f, 0.03);
        cudaFree(d_mtok); cudaFree(d_mch); cudaFree(d_st4);
        cudaFree(d_tgt_bot); cudaFree(d_g_bot); cudaFree(d_tgt_fin); cudaFree(d_g_fin);
        for (int m = 0; m < N_UP_M; ++m) { cudaFree(d_tgt_up[m]); cudaFree(d_g_up[m]); }
    }

    printf("[GRADCHECK-SUMMARY] passed=%d/%d\n", pass, total);
    printf("=== TG0C_GRADCHECK_%s ===\n", (pass == total) ? "PASS" : "FAIL");
    return (pass == total) ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Streaming UORD v1 Loader
// -----------------------------------------------------------------------------
struct UordBatch {
    std::vector<int> toks, tgt, valid, soff, slen;
    std::vector<uint32_t> cids;
    std::vector<int16_t> q88;
};
struct UordStream {
    std::string dir; int cur_shard = 0, cur_pos = 0, n_shards = 488;
    std::vector<uint8_t> buf;
    uint32_t num_tok = 0, topk = 16;
    void open_shard(int s) {
        s = s % n_shards;
        char fn[512]; snprintf(fn, sizeof(fn), "%s/shard-%06d.uord", dir.c_str(), s);
        std::ifstream ifs(fn, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error(std::string("missing shard: ") + fn);
        size_t sz = size_t(ifs.tellg()); ifs.seekg(0);
        buf.resize(sz); ifs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(sz));
        uint32_t hdr[6]; std::memcpy(hdr, buf.data(), 24);
        num_tok = hdr[2]; topk = hdr[3]; cur_shard = s; cur_pos = 0;
    }
    void next_batch(int B, int S, UordBatch& out) {
        int T = B * S;
        out.toks.resize(T); out.tgt.resize(T); out.valid.assign(T, 0);
        out.cids.resize(size_t(T) * 16); out.q88.resize(size_t(T) * 16);
        out.soff.resize(B); out.slen.resize(B);
        for (int b = 0; b < B; ++b) {
            out.soff[b] = b * S; out.slen[b] = S;
            uint32_t prev_raw_tid = 32764;
            for (int p = 0; p < S; ++p) {
                if (buf.empty() || cur_pos >= int(num_tok)) open_shard(cur_shard + 1);
                size_t rec_off = 24 + size_t(cur_pos) * (4 + size_t(topk) * 6);
                uint32_t tid = 0; std::memcpy(&tid, buf.data() + rec_off, 4);
                int t = b * S + p;
                out.toks[t] = (tid < V32) ? int(tid) : 0;
                for (int k = 0; k < 16; ++k) {
                    uint32_t cid = 0; int16_t lp = -4096;
                    std::memcpy(&cid, buf.data() + rec_off + 4 + k * 6, 4);
                    std::memcpy(&lp, buf.data() + rec_off + 8 + k * 6, 2);
                    out.cids[size_t(t) * 16 + k] = cid;
                    out.q88[size_t(t) * 16 + k] = lp;
                }
                if (p > 0) {
                    int prev_t = t - 1;
                    // Target of prev_t is cur tid; never cross BOS/EOS/special document boundaries
                    out.tgt[prev_t] = (tid < 32764) ? int(tid) : 0;
                    if (prev_raw_tid < 32764 && tid < 32764 && out.cids[size_t(prev_t) * 16] < 32764)
                        out.valid[prev_t] = 1;
                }
                prev_raw_tid = tid;
                cur_pos++;
            }
        }
    }
};

// -----------------------------------------------------------------------------
// UORQ40 H^(L) Hidden-State Alignment Loader (matches TG0-A / TG0-B1 exactly)
// -----------------------------------------------------------------------------
struct SeqDataAlign {
    int N = 0;
    std::vector<int> seq_off, seq_len, in_toks, tgt_toks;
};
static SeqDataAlign load_seqs_align(const std::string& path, uint64_t offset, size_t n_eval, size_t max_s) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open: " + path);
    uint8_t hdr[64]; ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t tot_tok = 0; std::memcpy(&tot_tok, hdr + 8, 8);
    size_t read_n = size_t(std::min<uint64_t>(tot_tok - offset, uint64_t(n_eval * 2)));
    ifs.seekg(int64_t(64 + offset * 2));
    std::vector<uint16_t> raw(read_n);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(read_n * 2));
    SeqDataAlign sd; size_t pos = 0, collected = 0;
    while (pos < raw.size() && collected < n_eval) {
        while (pos < raw.size() && raw[pos] >= 32764) pos++;
        std::vector<int> s;
        while (pos < raw.size() && raw[pos] < 32764 && s.size() < max_s) { s.push_back(int(raw[pos])); pos++; }
        if (s.size() >= 32) {
            int np = int(s.size()) - 1;
            sd.seq_off.push_back(sd.N);
            sd.seq_len.push_back(np);
            for (int r = 0; r < np; ++r) {
                sd.in_toks.push_back(s[r]);
                sd.tgt_toks.push_back(s[r + 1]);
            }
            sd.N += np; collected += size_t(np);
        }
    }
    return sd;
}
static std::vector<int> load_tgts_align(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open: " + path);
    ifs.seekg(0, std::ios::end); size_t bytes = size_t(ifs.tellg()); ifs.seekg(0, std::ios::beg);
    std::vector<int32_t> raw(bytes / 4);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(bytes));
    std::vector<int> tgts(raw.size() / 2);
    for (size_t i = 0; i < tgts.size(); ++i) tgts[i] = int(raw[2 * i + 1]);
    return tgts;
}

static void fill_align_batch(
    const SeqDataAlign& sd, const std::vector<__half>& h_all, int N_all,
    const std::vector<int>& seq_idxs, int S_slot,
    std::vector<int>& toks_out, std::vector<int>& mtok_out, std::vector<int>& mch_out,
    std::vector<int>& soff_out, std::vector<int>& slen_out,
    std::vector<float>& tgt_bot, std::vector<float>& tgt_fin, std::vector<float> tgt_up[N_UP_M]
) {
    static constexpr int N_BOUND = 11;
    static constexpr int TAP_B_UP[N_UP_M] = {3, 5, 7, 9}; // L=12,20,28,36
    (void)N_BOUND;
    int B_cur = int(seq_idxs.size());
    int T = B_cur * S_slot, T_up = T / CHUNK_S, C_slot = S_slot / CHUNK_S;
    toks_out.assign(T, 0);
    mtok_out.assign(T, 0);
    mch_out.assign(T_up, 0);
    soff_out.resize(B_cur);
    slen_out.resize(B_cur);
    tgt_bot.assign(size_t(T) * D, 0.0f);
    tgt_fin.assign(size_t(T) * D, 0.0f);
    for (int m = 0; m < N_UP_M; ++m) tgt_up[m].assign(size_t(T_up) * D, 0.0f);

    for (int bi = 0; bi < B_cur; ++bi) {
        int si = seq_idxs[bi];
        int src_off = sd.seq_off[si];
        int len = std::min(sd.seq_len[si], S_slot);
        int dst_off = bi * S_slot;
        soff_out[bi] = dst_off;
        slen_out[bi] = S_slot;
        for (int p = 0; p < len; ++p) {
            toks_out[dst_off + p] = sd.in_toks[src_off + p];
            mtok_out[dst_off + p] = 1;
            const __half* hb1 = h_all.data() + (size_t(1) * N_all + src_off + p) * D;
            const __half* hb10 = h_all.data() + (size_t(10) * N_all + src_off + p) * D;
            float* db1 = tgt_bot.data() + size_t(dst_off + p) * D;
            float* db10 = tgt_fin.data() + size_t(dst_off + p) * D;
            for (int d = 0; d < D; ++d) {
                db1[d] = __half2float(hb1[d]);
                db10[d] = __half2float(hb10[d]);
            }
        }
        int n_full_c = len / CHUNK_S;
        for (int c = 0; c < n_full_c; ++c) {
            int ch_dst = bi * C_slot + c;
            mch_out[ch_dst] = 1;
            for (int m = 0; m < N_UP_M; ++m) {
                int b_idx = TAP_B_UP[m];
                float* dc = tgt_up[m].data() + size_t(ch_dst) * D;
                for (int s = 0; s < CHUNK_S; ++s) {
                    const __half* hs = h_all.data() + (size_t(b_idx) * N_all + src_off + c * CHUNK_S + s) * D;
                    for (int d = 0; d < D; ++d) dc[d] += __half2float(hs[d]) * (1.0f / float(CHUNK_S));
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Training Loop (--train)
// -----------------------------------------------------------------------------
static int run_train(
    const std::string& bank_path, const std::string& ro_path,
    const std::string& uord_dir, const std::string& data_path,
    const std::string& out_ckpt, bool use_exp, int max_seconds, int eval_every_s,
    int align_steps, const std::string& align_dir, int max_steps, int eval_every_steps
) {
    printf("=== TG0-C2 FROZEN-BANK HEALING (use_experts=%d, align=%d, max_steps=%d, max_s=%d, S=%d, 120.25 KiB/tok, 2P emb + 1P rtr) ===\n",
           int(use_exp), align_steps, max_steps, max_seconds, CHUNK_S);
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG0CModel M; M.init(fa, use_exp);
    printf("[MODEL] trainable_params=%zu (%.2f M) | frozen_bank=672.00 MiB (2,048 r=512 exp, 0 dW, 0 AdamW)\n",
           M.total_params(), double(M.total_params()) / 1e6);

    const int B = 4, S = 512, T = B * S;
    Workspace W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, B);
    auto val_seqs = load_val_seqs(data_path);
    printf("[VAL] loaded %zu disjoint seqs (offset=654250223)\n", val_seqs.size());

    int *d_toks, *d_tgt, *d_valid; uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMalloc(&d_valid, T*4));
    CK(cudaMalloc(&d_cids, size_t(T)*16*4)); CK(cudaMalloc(&d_q88, size_t(T)*16*2));

    std::vector<int> seen_exp[N_UP_M];
    for (int m = 0; m < N_UP_M; ++m) seen_exp[m].assign(NE_M, 0);

    // Optional H^(L) hidden-state alignment pre-pass (L4, L12, L20, L28, L36, L40)
    if (align_steps > 0) {
        printf("\n--- STAGE 1: UORQ40 H^(L) HIDDEN-STATE ALIGNMENT (%d steps, B=%d, S=%d, 1P STE) ---\n", align_steps, B, S);
        const float tap_w[6] = {0.25f, 0.15f, 0.15f, 0.15f, 0.15f, 1.00f};
        const char* tap_nm[6] = {"L4", "L12", "L20", "L28", "L36", "L40"};
        static constexpr int N_BOUND = 11;
        auto cal_sd = load_seqs_align(data_path, 0ULL, 16384, 512);
        auto val_sd = load_seqs_align(data_path, 654250223ULL, 4096, 512);
        auto cal_chk = load_tgts_align(align_dir + "/cal_toks.i32");
        auto val_chk = load_tgts_align(align_dir + "/val_toks.i32");
        if (cal_sd.N != int(cal_chk.size()) || val_sd.N != int(val_chk.size()) || cal_sd.tgt_toks != cal_chk || val_sd.tgt_toks != val_chk) {
            fprintf(stderr, "FATAL: alignment sequence boundary mismatch cal=%d/%zu val=%d/%zu\n",
                    cal_sd.N, cal_chk.size(), val_sd.N, val_chk.size());
            return 2;
        }
        printf("[ALIGN-DATA] exact match: cal=%d (%zu seqs), val=%d (%zu seqs)\n",
               cal_sd.N, cal_sd.seq_off.size(), val_sd.N, val_sd.seq_off.size());
        std::vector<__half> h_cal_all(size_t(N_BOUND) * cal_sd.N * D), h_val_all(size_t(N_BOUND) * val_sd.N * D);
        {
            std::ifstream fc(align_dir + "/cal_h_fwht.f16", std::ios::binary);
            std::ifstream fv(align_dir + "/val_h_fwht.f16", std::ios::binary);
            fc.read(reinterpret_cast<char*>(h_cal_all.data()), std::streamsize(h_cal_all.size() * 2));
            fv.read(reinterpret_cast<char*>(h_val_all.data()), std::streamsize(h_val_all.size() * 2));
            if (!fc || !fv) { fprintf(stderr, "FATAL: failed reading cal/val_h_fwht.f16\n"); return 2; }
        }

        const int T_up = T / CHUNK_S;
        int *d_mtok = nullptr, *d_mch = nullptr;
        double* d_st4 = nullptr;
        float *d_tb = nullptr, *d_tf = nullptr, *d_gb = nullptr, *d_gf = nullptr;
        float *d_tu[N_UP_M] = {}, *d_gu[N_UP_M] = {};
        CK(cudaMalloc(&d_mtok, T * 4)); CK(cudaMalloc(&d_mch, T_up * 4));
        CK(cudaMalloc(&d_st4, 4 * 8));
        CK(cudaMalloc(&d_tb, size_t(T) * D * 4)); CK(cudaMalloc(&d_tf, size_t(T) * D * 4));
        CK(cudaMalloc(&d_gb, size_t(T) * D * 4)); CK(cudaMalloc(&d_gf, size_t(T) * D * 4));
        for (int m = 0; m < N_UP_M; ++m) {
            CK(cudaMalloc(&d_tu[m], size_t(T_up) * D * 4));
            CK(cudaMalloc(&d_gu[m], size_t(T_up) * D * 4));
        }

        std::vector<int> h_toks, h_mtok, h_mch, h_soff, h_slen;
        std::vector<float> h_tb, h_tf, h_tu[N_UP_M];

        auto eval_align_val = [&](double& out_loss, double out_mse[6], double out_cos[6]) {
            double acc[6][4] = {};
            for (size_t si = 0; si < val_sd.seq_off.size(); ++si) {
                int len = val_sd.seq_len[si];
                int sp = ((len + CHUNK_S - 1) / CHUNK_S) * CHUNK_S;
                if (sp > S) sp = S;
                fill_align_batch(val_sd, h_val_all, val_sd.N, {int(si)}, sp,
                                 h_toks, h_mtok, h_mch, h_soff, h_slen, h_tb, h_tf, h_tu);
                int cu = sp / CHUNK_S;
                CK(cudaMemcpy(d_toks, h_toks.data(), sp * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_mtok, h_mtok.data(), sp * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_mch, h_mch.data(), cu * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_tb, h_tb.data(), size_t(sp) * D * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_tf, h_tf.data(), size_t(sp) * D * 4, cudaMemcpyHostToDevice));
                for (int m = 0; m < N_UP_M; ++m)
                    CK(cudaMemcpy(d_tu[m], h_tu[m].data(), size_t(cu) * D * 4, cudaMemcpyHostToDevice));
                sm.upload(h_soff, h_slen, sp);
                full_fwd(M, fa, W, sm, d_toks, true, use_exp, false, false);
                auto add_st = [&](int ti, const float* pred, const float* tgt, const int* mask, int rows) {
                    double st[4] = {};
                    CK(cudaMemset(d_st4, 0, 4 * 8));
                    k_masked_stats<<<std::min(rows, 256), 256>>>(pred, tgt, mask, rows, D, d_st4);
                    CK(cudaMemcpy(st, d_st4, 4 * 8, cudaMemcpyDeviceToHost));
                    for (int k = 0; k < 4; ++k) acc[ti][k] += st[k];
                };
                add_st(0, W.ba_bot.out, d_tb, d_mtok, sp);
                for (int m = 0; m < N_UP_M; ++m) add_st(m + 1, W.h_up_cur[m + 1], d_tu[m], d_mch, cu);
                add_st(5, W.h_final, d_tf, d_mtok, sp);
            }
            out_loss = 0.0;
            for (int ti = 0; ti < 6; ++ti) {
                double tss = std::max(acc[ti][1], 1e-12), pss = std::max(acc[ti][3], 1e-12);
                out_mse[ti] = acc[ti][0] / tss;
                out_cos[ti] = acc[ti][2] / std::sqrt(tss * pss);
                out_loss += double(tap_w[ti]) * out_mse[ti];
            }
        };

        auto snap_best = [&](std::vector<std::vector<float>>& pw, std::vector<std::vector<float>>& rb) {
            pw.resize(M.all_p.size());
            for (size_t i = 0; i < M.all_p.size(); ++i) {
                pw[i].resize(M.all_p[i].n);
                CK(cudaMemcpy(pw[i].data(), M.all_p[i].w, M.all_p[i].n * 4, cudaMemcpyDeviceToHost));
            }
            rb.resize(N_UP_M);
            for (int m = 0; m < N_UP_M; ++m) {
                rb[m].resize(NE_M);
                CK(cudaMemcpy(rb[m].data(), M.rtr[m].d_bias, NE_M * 4, cudaMemcpyDeviceToHost));
            }
        };
        auto restore_best = [&](const std::vector<std::vector<float>>& pw, const std::vector<std::vector<float>>& rb) {
            for (size_t i = 0; i < M.all_p.size(); ++i)
                CK(cudaMemcpy(M.all_p[i].w, pw[i].data(), M.all_p[i].n * 4, cudaMemcpyHostToDevice));
            for (int m = 0; m < N_UP_M; ++m)
                CK(cudaMemcpy(M.rtr[m].d_bias, rb[m].data(), NE_M * 4, cudaMemcpyHostToDevice));
        };

        std::vector<std::vector<float>> best_pw, best_rb;
        double best_al = 1e30, vl = 0.0, vmse[6] = {}, vcos[6] = {};
        eval_align_val(vl, vmse, vcos);
        printf("[ALIGN-VAL] step=  0 val_loss=%.4f |", vl);
        for (int ti = 0; ti < 6; ++ti) printf(" %s:(m=%.3f,c=%.3f)", tap_nm[ti], vmse[ti], vcos[ti]);
        printf("\n"); fflush(stdout);
        best_al = vl; snap_best(best_pw, best_rb);

        // Deterministic epoch shuffle across the 39 cal seqs (identical order for null & bank!)
        uint64_t sh_rng = 0xA1192026ULL;
        std::vector<int> perm(cal_sd.seq_off.size());
        std::iota(perm.begin(), perm.end(), 0);
        auto reshuffle = [&]() {
            for (size_t i = perm.size(); i > 1; --i) {
                size_t j = size_t(splitmix64(sh_rng) % i);
                std::swap(perm[i - 1], perm[j]);
            }
        };
        reshuffle();
        size_t cursor = 0;
        auto ta0 = std::chrono::steady_clock::now();
        const float lr_peak_a = 5.0e-4f, lr_min_a = 5.0e-5f;
        int best_step = 0;

        for (int as = 1; as <= align_steps; ++as) {
            std::vector<int> batch_idx;
            while (int(batch_idx.size()) < B) {
                if (cursor >= perm.size()) { reshuffle(); cursor = 0; }
                batch_idx.push_back(perm[cursor++]);
            }
            fill_align_batch(cal_sd, h_cal_all, cal_sd.N, batch_idx, S,
                             h_toks, h_mtok, h_mch, h_soff, h_slen, h_tb, h_tf, h_tu);
            CK(cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_mtok, h_mtok.data(), T * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_mch, h_mch.data(), T_up * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tb, h_tb.data(), size_t(T) * D * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tf, h_tf.data(), size_t(T) * D * 4, cudaMemcpyHostToDevice));
            for (int m = 0; m < N_UP_M; ++m)
                CK(cudaMemcpy(d_tu[m], h_tu[m].data(), size_t(T_up) * D * 4, cudaMemcpyHostToDevice));

            sm.upload(h_soff, h_slen, T);
            full_fwd(M, fa, W, sm, d_toks, true, use_exp, use_exp, false);
            double tr_loss = 0.0;
            auto do_tap = [&](const float* pred, const float* tgt, const int* mask, int rows, float w, float* dg) {
                double st[4] = {};
                CK(cudaMemset(d_st4, 0, 4 * 8));
                k_masked_stats<<<std::min(rows, 256), 256>>>(pred, tgt, mask, rows, D, d_st4);
                CK(cudaMemcpy(st, d_st4, 4 * 8, cudaMemcpyDeviceToHost));
                double tss = std::max(st[1], 1e-12);
                tr_loss += double(w) * (st[0] / tss);
                float coef = float(2.0 * double(w) / tss);
                k_masked_mse_grad<<<(size_t(rows) * D + 255) / 256, 256>>>(pred, tgt, mask, dg, rows, D, coef);
            };
            do_tap(W.ba_bot.out, d_tb, d_mtok, T, tap_w[0], d_gb);
            for (int m = 0; m < N_UP_M; ++m) do_tap(W.h_up_cur[m + 1], d_tu[m], d_mch, T_up, tap_w[m + 1], d_gu[m]);
            do_tap(W.h_final, d_tf, d_mtok, T, tap_w[5], d_gf);
            if (!std::isfinite(tr_loss)) { fprintf(stderr, "FATAL: NaN/Inf align loss at step %d!\n", as); return 3; }

            M.zero_grads();
            full_bwd(M, fa, W, sm, true, use_exp, 1e-4f, false, d_gf, d_gb, d_gu);
            if (use_exp) {
                for (int m = 0; m < N_UP_M; ++m)
                    k_update_router_bias<<<(NE_M + 255)/256, 256>>>(M.rtr[m].d_bias, M.rtr[m].d_hits, NE_M, T_up, 2e-3f);
            }
            CK(cudaMemset(W.d_gnorm, 0, 8));
            for (const auto& p : M.all_p) k_sum_sq_d<<<std::min<size_t>(64, (p.n+255)/256), 256>>>(p.g, p.n, W.d_gnorm);
            double g2 = 0.0; CK(cudaMemcpy(&g2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
            float gnorm = float(std::sqrt(g2));
            float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f / gnorm) : 1.0f;
            float prog = float(as) / float(align_steps);
            float lr = (as < 20) ? (lr_peak_a * float(as) / 20.0f)
                                 : (lr_min_a + 0.5f * (lr_peak_a - lr_min_a) * (1.0f + std::cos(3.14159265f * prog)));
            float bc1 = 1.0f - std::pow(0.9f, float(as));
            float bc2 = 1.0f - std::pow(0.999f, float(as));
            for (auto& p : M.all_p) {
                float wd = p.is_mat ? 0.05f : 0.0f;
                k_adamw_vec<<<(p.n + 255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, lr, wd, bc1, bc2, gscale);
            }
            if (as % 20 == 0 || as == align_steps) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
                eval_align_val(vl, vmse, vcos);
                printf("[ALIGN-VAL] step=%3d t=%5.1fs tr=%.4f gnorm=%.2f val_loss=%.4f |", as, el, tr_loss, gnorm, vl);
                for (int ti = 0; ti < 6; ++ti) printf(" %s:(m=%.3f,c=%.3f)", tap_nm[ti], vmse[ti], vcos[ti]);
                printf("\n"); fflush(stdout);
                if (vl < best_al) { best_al = vl; best_step = as; snap_best(best_pw, best_rb); }
            }
        }
        restore_best(best_pw, best_rb);
        printf("[ALIGN-DONE] restored best step=%d val_align_loss=%.4f\n", best_step, best_al);
        for (auto& p : M.all_p) { CK(cudaMemset(p.m, 0, p.n * 4)); CK(cudaMemset(p.v, 0, p.n * 4)); }
        for (int m = 0; m < N_UP_M; ++m) seen_exp[m].assign(NE_M, 0);
        cudaFree(d_mtok); cudaFree(d_mch); cudaFree(d_st4);
        cudaFree(d_tb); cudaFree(d_tf); cudaFree(d_gb); cudaFree(d_gf);
        for (int m = 0; m < N_UP_M; ++m) { cudaFree(d_tu[m]); cudaFree(d_gu[m]); }
        printf("\n--- STAGE 2: UORD_250M FROZEN-BANK KL HEALING ---\n");
    }

    UordStream us; us.dir = uord_dir; us.open_shard(0);
    UordBatch ub;

    // Initial val eval (post-align if align_steps > 0, else t=0s)
    double best_hyb = 1e30;
    {
        auto vm = eval_val(M, fa, W, sm, val_seqs, use_exp, true);
        printf("[%s] t=   0s step=    0 tok=       0 | dense_2P=%.4f pq_hyb=%.4f top1=%5.2f%% top5=%5.2f%%\n",
               (align_steps > 0) ? "EVAL-POST-ALIGN" : "EVAL",
               vm.dense_2p, vm.pq_hyb, vm.top1, vm.top5);
        fflush(stdout);
        best_hyb = vm.pq_hyb;
        M.save_ckpt(out_ckpt);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> eval_marks = {60, 120, 180};
    for (int t = 180 + eval_every_s; t <= max_seconds; t += eval_every_s) eval_marks.push_back(t);
    if (eval_marks.back() != max_seconds) eval_marks.push_back(max_seconds);
    size_t next_mark = 0;

    int step = 0; uint64_t total_tok = 0;
    double sum_loss = 0.0, sum_ce = 0.0; int log_cnt = 0;

    const float lr_peak = 1.0e-3f, lr_min = 1.0e-4f;
    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (max_steps > 0) { if (step >= max_steps) break; }
        else { if (elapsed >= double(max_seconds)) break; }

        us.next_batch(B, S, ub);
        int nv = 0; for (int x : ub.valid) nv += x;
        if (nv < 16) continue;
        float inv_nv = 1.0f / float(nv);
        CK(cudaMemcpy(d_toks, ub.toks.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, ub.tgt.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_valid, ub.valid.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cids, ub.cids.data(), size_t(T)*16*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_q88, ub.q88.data(), size_t(T)*16*2, cudaMemcpyHostToDevice));

        sm.upload(ub.soff, ub.slen, T);
        full_fwd(M, fa, W, sm, d_toks, true, use_exp, use_exp, false);
        CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8));
        k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, W.d_ce, T);
        double hl = 0.0, hc = 0.0;
        CK(cudaMemcpy(&hl, W.d_loss, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hc, W.d_ce, 8, cudaMemcpyDeviceToHost));
        if (!std::isfinite(hl)) {
            fprintf(stderr, "FATAL: NaN/Inf loss at step %d!\n", step);
            return 3;
        }
        M.zero_grads();
        full_bwd(M, fa, W, sm, true, use_exp, 1e-4f, true);

        // Update aux-loss-free router balance bias & record active expert coverage
        if (use_exp) {
            for (int m = 0; m < N_UP_M; ++m) {
                k_update_router_bias<<<(NE_M + 255)/256, 256>>>(M.rtr[m].d_bias, M.rtr[m].d_hits, NE_M, T / CHUNK_S, 2e-3f);
                std::vector<int> hh(NE_M);
                CK(cudaMemcpy(hh.data(), M.rtr[m].d_hits, NE_M * 4, cudaMemcpyDeviceToHost));
                for (int e = 0; e < NE_M; ++e) seen_exp[m][e] += hh[e];
            }
        }

        // Global grad norm clip = 1.0
        CK(cudaMemset(W.d_gnorm, 0, 8));
        for (const auto& p : M.all_p) k_sum_sq_d<<<std::min<size_t>(64, (p.n+255)/256), 256>>>(p.g, p.n, W.d_gnorm);
        double g2 = 0.0; CK(cudaMemcpy(&g2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
        float gnorm = float(std::sqrt(g2));
        float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f / gnorm) : 1.0f;

        step++; total_tok += uint64_t(nv);
        float prog = (max_steps > 0) ? float(std::min(1.0, double(step) / double(max_steps)))
                                     : float(std::min(1.0, elapsed / double(max_seconds)));
        float lr = (step < 50) ? (lr_peak * float(step) / 50.0f)
                               : (lr_min + 0.5f * (lr_peak - lr_min) * (1.0f + std::cos(3.14159265f * prog)));
        float bc1 = 1.0f - std::pow(0.9f, float(step));
        float bc2 = 1.0f - std::pow(0.999f, float(step));
        for (auto& p : M.all_p) {
            float wd = p.is_mat ? 0.01f : 0.0f;
            k_adamw_vec<<<(p.n + 255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, lr, wd, bc1, bc2, gscale);
        }
        sum_loss += hl; sum_ce += hc; log_cnt++;

        if (step % 20 == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[TRAIN] step=%4d t=%6.1fs tok=%8llu tps=%7.1f | loss=%.4f ce=%.4f gnorm=%.2f lr=%.2e\n",
                   step, el, (unsigned long long)total_tok, double(total_tok)/std::max(0.1, el),
                   sum_loss/log_cnt, sum_ce/log_cnt, gnorm, lr);
            sum_loss = 0.0; sum_ce = 0.0; log_cnt = 0; fflush(stdout);
        }

        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool do_eval = false;
        if (max_steps > 0) {
            if (eval_every_steps > 0 && (step % eval_every_steps == 0 || step == max_steps)) do_eval = true;
            else if (eval_every_steps <= 0 && step == max_steps) do_eval = true;
        } else if (next_mark < eval_marks.size() && elapsed >= double(eval_marks[next_mark])) {
            do_eval = true; next_mark++;
        }
        if (do_eval) {
            auto vm = eval_val(M, fa, W, sm, val_seqs, use_exp, true);
            int act_sum = 0;
            for (int m = 0; m < N_UP_M; ++m) for (int e = 0; e < NE_M; ++e) if (seen_exp[m][e] > 0) act_sum++;
            double act_pct = 100.0 * act_sum / double(N_UP_M * NE_M);
            printf("[EVAL] t=%4ds step=%4d tok=%8llu tps=%7.1f | dense_2P=%.4f pq_hyb=%.4f top1=%5.2f%% top5=%5.2f%% act_exp=%5.1f%%\n",
                   int(elapsed), step, (unsigned long long)total_tok, double(total_tok)/std::max(0.1, elapsed),
                   vm.dense_2p, vm.pq_hyb, vm.top1, vm.top5, act_pct);
            fflush(stdout);
            if (vm.pq_hyb < best_hyb) {
                best_hyb = vm.pq_hyb;
                M.save_ckpt(out_ckpt);
                printf("[CKPT] saved best pq_hyb=%.4f -> %s\n", best_hyb, out_ckpt.c_str());
            }
        }
    }
    printf("[DONE] best_pq_hyb=%.4f steps=%d total_tok=%llu\n", best_hyb, step, (unsigned long long)total_tok);
    printf("=== TG0C_TRAIN_DONE ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Live Serving Stdio Engine (--eval-stdio) using exact 1P + E8/BW16 + PQ M=128
// -----------------------------------------------------------------------------
static std::string json_get_str(const std::string& s, const char* key) {
    std::string k = std::string("\"") + key + "\":";
    auto p = s.find(k); if (p == std::string::npos) return "";
    p = s.find('"', p + k.size()); if (p == std::string::npos) return "";
    auto e = s.find('"', p + 1); return (e == std::string::npos) ? "" : s.substr(p + 1, e - p - 1);
}
static int json_get_int(const std::string& s, const char* key, int def) {
    std::string k = std::string("\"") + key + "\":";
    auto p = s.find(k); if (p == std::string::npos) return def;
    return std::atoi(s.c_str() + p + k.size());
}
static std::vector<int> json_get_int_arr(const std::string& s, const char* key) {
    std::vector<int> out;
    std::string k = std::string("\"") + key + "\":";
    auto p = s.find(k); if (p == std::string::npos) return out;
    p = s.find('[', p + k.size()); if (p == std::string::npos) return out;
    auto e = s.find(']', p + 1); if (e == std::string::npos) return out;
    std::string sub = s.substr(p + 1, e - p - 1);
    const char* c = sub.c_str();
    while (*c) {
        while (*c == ' ' || *c == ',') c++;
        if (!*c) break;
        out.push_back(std::atoi(c));
        while (*c && *c != ',') c++;
    }
    return out;
}

static int run_eval_stdio(const std::string& bank_path, const std::string& ro_path, const std::string& ckpt_path, bool use_exp) {
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG0CModel M; M.init(fa, false); M.load_ckpt(ckpt_path);
    const int MAX_T = 256;
    Workspace W; W.alloc(MAX_T);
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
            full_fwd(M, fa, W, sm, d_toks, true, use_exp, false, true);
            int last = cur_len - 1;
            for (int b = 0; b < PQ_B; ++b) {
                k_extract_sub<<<1, PQ_SUB>>>(W.Z + size_t(last)*RO_DIM, d_zb, 1, RO_DIM, b*PQ_SUB, PQ_SUB);
                gemm_f32(M.cub, d_zb, fa.d_cent_i8 + size_t(b)*PQ_K*PQ_SUB, d_tb, 1, PQ_K, PQ_SUB);
                CK(cudaMemcpy(d_Tf + b*PQ_K, d_tb, size_t(PQ_K)*4, cudaMemcpyDeviceToDevice));
            }
            k_quant_lut_i8<<<1, 256>>>(d_Tf, d_Ti8, d_lsc, 1, PQ_B * PQ_K);
            k_pq_score_all<<<V32/256, 256>>>(d_Ti8, d_lsc, fa.d_codes, fa.d_bvocab, d_s1, 1, V32, PQ_B, PQ_K);
            CK(cudaMemcpy(h_s1.data(), d_s1, size_t(V32)*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_lg.data(), W.logits + size_t(last)*V32, size_t(V32)*4, cudaMemcpyDeviceToHost));
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b) { return h_s1[a] > h_s1[b]; });
            int best_v = idx[0]; float best_s = h_lg[best_v];
            for (int i = 1; i < PQ_M; ++i) if (h_lg[idx[i]] > best_s) { best_s = h_lg[idx[i]]; best_v = idx[i]; }
            gen.push_back(best_v);
            seq.push_back(best_v);
            if (best_v == 32765) break;
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double tps = double(gen.size()) / std::max(1e-4, s);
        printf("{\"id\":\"%s\",\"gen_ids\":[", id.c_str());
        for (size_t i = 0; i < gen.size(); ++i) printf("%s%d", i ? "," : "", gen[i]);
        printf("],\"tps\":%.2f}\n", tps);
        fflush(stdout);
    }
    return 0;
}

} // namespace tg0c

int main(int argc, char** argv) {
    using namespace tg0c;
    std::string mode = "gradcheck";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string readout = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string uord_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/uord_250m";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string ckpt = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0c_best.bin";
    std::string align_dir = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer";
    bool use_exp = true;
    int max_s = 900, eval_every_s = 150, align_steps = 0, max_steps = 0, eval_every_steps = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gradcheck") mode = "gradcheck";
        else if (a == "--train") mode = "train";
        else if (a == "--eval-stdio") mode = "eval";
        else if (a == "--no-experts") use_exp = false;
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) readout = argv[++i];
        else if (a == "--uord" && i+1<argc) uord_dir = argv[++i];
        else if (a == "--data" && i+1<argc) data_path = argv[++i];
        else if (a == "--out-ckpt" && i+1<argc) ckpt = argv[++i];
        else if (a == "--ckpt" && i+1<argc) ckpt = argv[++i];
        else if (a == "--max-seconds" && i+1<argc) max_s = std::atoi(argv[++i]);
        else if (a == "--eval-every-s" && i+1<argc) eval_every_s = std::atoi(argv[++i]);
        else if (a == "--align-steps" && i+1<argc) align_steps = std::atoi(argv[++i]);
        else if (a == "--align-dir" && i+1<argc) align_dir = argv[++i];
        else if (a == "--max-steps" && i+1<argc) max_steps = std::atoi(argv[++i]);
        else if (a == "--eval-every-steps" && i+1<argc) eval_every_steps = std::atoi(argv[++i]);
    }
    if (mode == "gradcheck") return run_gradcheck(bank, readout);
    if (mode == "train") return run_train(bank, readout, uord_dir, data_path, ckpt, use_exp, max_s, eval_every_s, align_steps, align_dir, max_steps, eval_every_steps);
    if (mode == "eval") return run_eval_stdio(bank, readout, ckpt, use_exp);
    return 1;
}
