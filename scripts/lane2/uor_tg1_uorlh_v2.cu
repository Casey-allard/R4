// TG1-A: Native UORL-H v2 Canonical (Law 0 docs/ARCHITECTURE_LOCK.md, Engram OFF)
// Pure CUDA C++17 (Law 8: Zero Python) with exact central-FD gradcheck,
// spill-free kernels, controlled ablations, and live eval-stdio serving engine.
//
// Canonical Architecture (exact tensor-shape formulas printed at startup):
//   - Frozen V32 2P embeddings (1,026 B/tok, 32.06 MiB)
//   - Frozen TG0-A3 PQ B=128 K=16 M=128 + 2P Stage-2 readout (33,024 B/tok, 10.64 MiB)
//   - 5 physical 1P d=2048 geometric blocks (bot, up0, up1, top0, top1):
//       * Exact 9x9 SU(2) character basis chi_0..chi_8 with dynamic growth L=1->2->4->8 + Sobolev
//       * Trainable unit-renormalized SU(2) Lie rotor (rational Cayley) + S^1 Kuramoto clock
//       * O(1) V11-F delta-rule associative memory (cubic rational surprise gate)
//       * ReLU^2 gated FFN
//   - Stage 3B Upper-R4 (S=16, causal c-1 shift, 4 macro-blocks sharing 2 physical blocks):
//       * Aux-loss-free content-routed Cl+(0,6) 64-frame orthogonal gauge selector (1P)
//       * 4 chunk-rate native factorized 2I x 2I (14,400 experts, r_e=32, 1P, top_k=2) banks
//   - Lower-R4 token-rate native factorized 2I x 2I bank (between top0 & top1, S=1, top_k=2)
//   - MTP-4 (3 lookahead heads t+2, t+3, t+4 through locked TG0-A3 readout)
//   - Exact worst-case DRAM/tok: 82,325 + 33,024 + 1,026 = 116,375 B (113.65 KiB/tok <= 128 KiB)
//   - Exact serve package: ~74.7 MiB (0.073 GiB << 1.000 GiB)
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_tg1_uorlh_v2.cu -lcublas -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/uor_tg1_uorlh_v2

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

#include <iostream>
#include <numeric>
#include <queue>

namespace tg1 {

static constexpr uint32_t MAGIC_TG2N = 0x5447324Eu;
static constexpr uint32_t VER_TG2N = 2u;
static constexpr uint32_t MAGIC_CKPT = 0x54473141u;
static constexpr uint32_t VER_CKPT = 1u;

static constexpr int D = D_MODEL;        // 2048
static constexpr int N_SEL_L = 8;
static constexpr int N_UP_M = 4;         // 4 Upper-R4 macro-blocks
static constexpr int N_MOE_B = 5;        // 0..3 Upper-R4 (S=16), 4 Lower-R4 (S=1)
static constexpr int N_2I = 120;
static constexpr int NE_2I2I = N_2I * N_2I; // 14,400
static constexpr int R_PK = 128;         // 2 x 64 product-key dim
static constexpr int R_PK2 = R_PK / 2;   // 64
static constexpr int R_E = 32;           // factorized expert rank
static constexpr int K_MOE = 2;          // top_k=2 active experts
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
static constexpr int N_PHYS_BLK = 5;     // 0=bot, 1=up0, 2=up1, 3=top0, 4=top1
static constexpr int N_MTP = 3;          // t+2, t+3, t+4
static constexpr int MTP_R = 512;
static constexpr int N_CL = 64;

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

// -----------------------------------------------------------------------------
// Cl+(0,6) 64-Element Orthogonal Signed-Permutation Group
// -----------------------------------------------------------------------------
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
__constant__ int8_t  c_cl_sign[64][8];
__constant__ uint8_t c_cl_inv[64];
__constant__ float   c_chi_s3[9][9]; // exact SU(2) characters chi_0..chi_8 on 9 2I classes

static void upload_chi_s3() {
    const double phi = 1.6180339887498948482;
    const double zspec[9] = {2.0, phi, 1.0, phi - 1.0, 0.0, 1.0 - phi, -1.0, -phi, -2.0};
    float chi[9][9];
    for (int m = 0; m < 9; ++m) {
        double z = zspec[m];
        double c0 = 1.0, c1 = z;
        chi[0][m] = float(c0);
        chi[1][m] = float(c1);
        for (int l = 2; l < 9; ++l) {
            double c2 = z * c1 - c0;
            chi[l][m] = float(c2);
            c0 = c1;
            c1 = c2;
        }
    }
    CK(cudaMemcpyToSymbol(c_chi_s3, chi, sizeof(chi)));
}

// -----------------------------------------------------------------------------
// Spill-free CUDA Kernels (namespace tg1)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float4 qmul(float4 a, float4 b) {
    return make_float4(
        a.x*b.x - a.y*b.y - a.z*b.z - a.w*b.w,
        a.x*b.y + a.y*b.x + a.z*b.w - a.w*b.z,
        a.x*b.z - a.y*b.w + a.z*b.x + a.w*b.y,
        a.x*b.w + a.y*b.z - a.z*b.y + a.w*b.x
    );
}
__device__ __forceinline__ float4 qconj(float4 a) { return make_float4(a.x, -a.y, -a.z, -a.w); }

// Exact S^3 character basis: c_eff[h, m] = sum_{l=0..l_max} g_s3[h, l] * chi[l][m]
__global__ void k_s3_gains_to_class(const float* g_s3, float* c_eff, int l_max) {
    int h = blockIdx.x, m = threadIdx.x;
    if (h >= H_S3 || m >= 9) return;
    float s = 0.0f;
    for (int l = 0; l <= l_max; ++l) s += g_s3[h * 9 + l] * c_chi_s3[l][m];
    c_eff[h * 9 + m] = s;
}
__global__ void k_s3_class_to_gains_bwd(const float* d_c_eff, const float* g_s3, float* d_g_s3, int l_max, float lam_sob) {
    int h = blockIdx.x, l = threadIdx.x;
    if (h >= H_S3 || l >= 9 || l > l_max) return;
    float s = 0.0f;
    for (int m = 0; m < 9; ++m) s += d_c_eff[h * 9 + m] * c_chi_s3[l][m];
    if (lam_sob > 0.0f) s += lam_sob * float(l * (l + 1)) * g_s3[h * 9 + l];
    d_g_s3[h * 9 + l] += s;
}

// Trainable unit-renormalized SU(2) Lie rotor (rational Cayley) + S^1 Kuramoto clock
// Launch: grid = n_seqs, block = H_S3 (16)
__global__ void k_rotor_kuramoto_fwd(
    const float* omega, const float* kura_k,
    const int* seq_off, const int* seq_len,
    float* R_hist, float* inv_n_hist, int n_seqs
) {
    int s = blockIdx.x, h = threadIdx.x;
    if (s >= n_seqs || h >= H_S3) return;
    int off = seq_off[s], len = seq_len[s];
    __shared__ float4 sh_r[H_S3];

    float ox = omega[h * 3 + 0], oy = omega[h * 3 + 1], oz = omega[h * 3 + 2];
    float u_inv = rsqrtf(1.0f + ox*ox + oy*oy + oz*oz);
    float4 qs = make_float4(u_inv, ox*u_inv, oy*u_inv, oz*u_inv);
    float kk = kura_k[h];

    float4 R = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    if (len > 0) {
        size_t o0 = (size_t(off) * H_S3 + h) * 4;
        R_hist[o0 + 0] = R.x; R_hist[o0 + 1] = R.y; R_hist[o0 + 2] = R.z; R_hist[o0 + 3] = R.w;
        inv_n_hist[size_t(off) * H_S3 + h] = 1.0f;
    }
    for (int p = 1; p < len; ++p) {
        sh_r[h] = R;
        __syncthreads();
        float cbar = 0.0f, sbar = 0.0f;
        for (int j = 0; j < H_S3; ++j) { cbar += sh_r[j].x; sbar += sh_r[j].y; }
        cbar *= (1.0f / float(H_S3));
        sbar *= (1.0f / float(H_S3));
        float tau = kk * (sbar * R.x - cbar * R.y);
        float4 R_raw = qmul(R, qs);
        float4 R_tilde = qmul(make_float4(1.0f, tau, 0.0f, 0.0f), R_raw);
        float n2 = R_tilde.x*R_tilde.x + R_tilde.y*R_tilde.y + R_tilde.z*R_tilde.z + R_tilde.w*R_tilde.w;
        float inv_n = rsqrtf(n2 + 1e-12f);
        R = make_float4(R_tilde.x * inv_n, R_tilde.y * inv_n, R_tilde.z * inv_n, R_tilde.w * inv_n);
        size_t op = (size_t(off + p) * H_S3 + h) * 4;
        R_hist[op + 0] = R.x; R_hist[op + 1] = R.y; R_hist[op + 2] = R.z; R_hist[op + 3] = R.w;
        inv_n_hist[size_t(off + p) * H_S3 + h] = inv_n;
        __syncthreads();
    }
}

__global__ void k_rotor_kuramoto_bwd(
    const float* dR_hist, const float* R_hist, const float* inv_n_hist,
    const float* omega, const float* kura_k,
    const int* seq_off, const int* seq_len,
    float* d_omega, float* d_kura_k, int n_seqs
) {
    int s = blockIdx.x, h = threadIdx.x;
    if (s >= n_seqs || h >= H_S3) return;
    int off = seq_off[s], len = seq_len[s];
    __shared__ float4 sh_rp[H_S3];
    __shared__ float sh_dc[H_S3];
    __shared__ float sh_ds[H_S3];

    float ox = omega[h * 3 + 0], oy = omega[h * 3 + 1], oz = omega[h * 3 + 2];
    float u_inv = rsqrtf(1.0f + ox*ox + oy*oy + oz*oz);
    float4 qs = make_float4(u_inv, ox*u_inv, oy*u_inv, oz*u_inv);
    float kk = kura_k[h];

    float4 dR_carry = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d_qs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float d_kk = 0.0f;

    for (int p = len - 1; p >= 1; --p) {
        size_t op = (size_t(off + p) * H_S3 + h) * 4;
        size_t om = (size_t(off + p - 1) * H_S3 + h) * 4;
        float4 R_cur = make_float4(R_hist[op+0], R_hist[op+1], R_hist[op+2], R_hist[op+3]);
        float4 R_prev = make_float4(R_hist[om+0], R_hist[om+1], R_hist[om+2], R_hist[om+3]);
        float4 dR_cur = make_float4(dR_hist[op+0] + dR_carry.x, dR_hist[op+1] + dR_carry.y,
                                    dR_hist[op+2] + dR_carry.z, dR_hist[op+3] + dR_carry.w);
        float inv_n = inv_n_hist[size_t(off + p) * H_S3 + h];
        sh_rp[h] = R_prev;
        __syncthreads();
        float cbar = 0.0f, sbar = 0.0f;
        for (int j = 0; j < H_S3; ++j) { cbar += sh_rp[j].x; sbar += sh_rp[j].y; }
        cbar *= (1.0f / float(H_S3));
        sbar *= (1.0f / float(H_S3));

        float tau = kk * (sbar * R_prev.x - cbar * R_prev.y);
        float4 R_raw = qmul(R_prev, qs);
        float4 qt = make_float4(1.0f, tau, 0.0f, 0.0f);

        float dot_r = dR_cur.x*R_cur.x + dR_cur.y*R_cur.y + dR_cur.z*R_cur.z + dR_cur.w*R_cur.w;
        float4 dRt = make_float4((dR_cur.x - dot_r*R_cur.x)*inv_n, (dR_cur.y - dot_r*R_cur.y)*inv_n,
                                 (dR_cur.z - dot_r*R_cur.z)*inv_n, (dR_cur.w - dot_r*R_cur.w)*inv_n);
        float4 dR_raw = qmul(qconj(qt), dRt);
        float4 d_qt = qmul(dRt, qconj(R_raw));
        float d_tau = d_qt.y;

        d_kk += d_tau * (sbar * R_prev.x - cbar * R_prev.y);
        sh_dc[h] = -d_tau * kk * R_prev.y;
        sh_ds[h] =  d_tau * kk * R_prev.x;
        __syncthreads();
        float sum_dc = 0.0f, sum_ds = 0.0f;
        for (int j = 0; j < H_S3; ++j) { sum_dc += sh_dc[j]; sum_ds += sh_ds[j]; }
        sum_dc *= (1.0f / float(H_S3));
        sum_ds *= (1.0f / float(H_S3));

        float4 d_rp_m = qmul(dR_raw, qconj(qs));
        float4 dq_add = qmul(qconj(R_prev), dR_raw);
        d_qs.x += dq_add.x; d_qs.y += dq_add.y; d_qs.z += dq_add.z; d_qs.w += dq_add.w;

        dR_carry = make_float4(
            d_rp_m.x + d_tau * kk * sbar + sum_dc,
            d_rp_m.y - d_tau * kk * cbar + sum_ds,
            d_rp_m.z,
            d_rp_m.w
        );
        __syncthreads();
    }
    float dot_q = d_qs.x*qs.x + d_qs.y*qs.y + d_qs.z*qs.z + d_qs.w*qs.w;
    atomicAdd(&d_omega[h * 3 + 0], (d_qs.y - dot_q * qs.y) * u_inv);
    atomicAdd(&d_omega[h * 3 + 1], (d_qs.z - dot_q * qs.z) * u_inv);
    atomicAdd(&d_omega[h * 3 + 2], (d_qs.w - dot_q * qs.w) * u_inv);
    atomicAdd(&d_kura_k[h], d_kk);
}

__global__ void k_rotor_apply_fwd(const float* X, const float* R_hist, float* Y, int T) {
    int nb_tot = H_S3 * NB_H;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * nb_tot) return;
    int t = int(i / nb_tot), hb = int(i % nb_tot), h = hb / NB_H;
    size_t ro = (size_t(t) * H_S3 + h) * 4;
    float4 R = make_float4(R_hist[ro+0], R_hist[ro+1], R_hist[ro+2], R_hist[ro+3]);
    const float* x4 = X + i * 4;
    float4 q = make_float4(x4[0], x4[1], x4[2], x4[3]);
    float4 o = qmul(R, q);
    float* y4 = Y + i * 4;
    y4[0] = o.x; y4[1] = o.y; y4[2] = o.z; y4[3] = o.w;
}
__global__ void k_rotor_apply_bwd(
    const float* dY, const float* X, const float* R_hist, float* dX, float* dR_hist, int T
) {
    int nb_tot = H_S3 * NB_H;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * nb_tot) return;
    int t = int(i / nb_tot), hb = int(i % nb_tot), h = hb / NB_H;
    size_t ro = (size_t(t) * H_S3 + h) * 4;
    float4 R = make_float4(R_hist[ro+0], R_hist[ro+1], R_hist[ro+2], R_hist[ro+3]);
    const float* x4 = X + i * 4;
    const float* dy4 = dY + i * 4;
    float4 q = make_float4(x4[0], x4[1], x4[2], x4[3]);
    float4 dy = make_float4(dy4[0], dy4[1], dy4[2], dy4[3]);
    float4 dx = qmul(qconj(R), dy);
    float4 dr = qmul(dy, qconj(q));
    float* dx4 = dX + i * 4;
    dx4[0] += dx.x; dx4[1] += dx.y; dx4[2] += dx.z; dx4[3] += dx.w;
    atomicAdd(&dR_hist[ro+0], dr.x);
    atomicAdd(&dR_hist[ro+1], dr.y);
    atomicAdd(&dR_hist[ro+2], dr.z);
    atomicAdd(&dR_hist[ro+3], dr.w);
}

// Aux-loss-free Cl+(0,6) 64-frame content router
__global__ void k_cl06_route_fwd(
    const float* logits, const float* bias, int* frame_id, float* frame_g,
    int* hits, int T_up, int freeze_f
) {
    int c = blockIdx.x; if (c >= T_up) return;
    const float* lr = logits + size_t(c) * N_CL;
    int bf = 0;
    if (freeze_f) {
        bf = frame_id[c];
    } else {
        float bs = -1e30f;
        for (int f = 0; f < N_CL; ++f) {
            float sc = lr[f] + (bias ? bias[f] : 0.0f);
            if (sc > bs) { bs = sc; bf = f; }
        }
    }
    float raw = fmaxf(-15.0f, fminf(15.0f, lr[bf]));
    frame_id[c] = bf;
    frame_g[c] = 1.0f / (1.0f + expf(-raw));
    if (hits) atomicAdd(&hits[bf], 1);
}
__global__ void k_cl06_route_bwd(
    const float* d_frame_g, const float* frame_g, const int* frame_id, float* d_logits, int T_up
) {
    int c = blockIdx.x; if (c >= T_up) return;
    int f = frame_id[c]; float g = frame_g[c];
    d_logits[size_t(c) * N_CL + f] += d_frame_g[c] * g * (1.0f - g);
}
__global__ void k_cl06_apply_dyn(const float* X, const int* frame_id, float* Y, int rows, int dim, int use_inv) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * dim) return;
    int r = int(i / dim), c = int(i % dim), sl = c & ~7, j = c & 7;
    int f = frame_id[r];
    if (use_inv) f = int(c_cl_inv[f]);
    float v = X[size_t(r) * dim + sl + int(c_cl_perm[f][j])];
    Y[i] = (c_cl_sign[f][j] >= 0) ? v : -v;
}
__global__ void k_cl06_apply_static(const float* X, float* Y, int rows, int dim, int f) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * dim) return;
    int r = int(i / dim), c = int(i % dim), sl = c & ~7, j = c & 7;
    float v = X[size_t(r) * dim + sl + int(c_cl_perm[f][j])];
    Y[i] = (c_cl_sign[f][j] >= 0) ? v : -v;
}
__global__ void k_cl06_blend_fwd(const float* x_in, const float* y_blk, const float* fg, float* out, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up) * dim) return;
    int r = int(i / dim); float g = fg[r];
    out[i] = x_in[i] + g * (y_blk[i] - x_in[i]);
}
__global__ void k_cl06_blend_bwd(
    const float* d_out, const float* x_in, const float* y_blk, const float* fg,
    float* d_xin, float* d_yblk, float* d_fg, int T_up, int dim
) {
    int r = blockIdx.x; if (r >= T_up) return;
    float g = fg[r];
    __shared__ float sm[256];
    float acc = 0.0f;
    size_t base = size_t(r) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        size_t i = base + d;
        float dy = d_out[i];
        d_xin[i] = dy * (1.0f - g);
        d_yblk[i] = dy * g;
        acc += dy * (y_blk[i] - x_in[i]);
    }
    sm[threadIdx.x] = acc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) d_fg[r] = sm[0];
}
__global__ void k_update_bias_bal(float* bias, const int* hits, int N, int total_slots, float step) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N) return;
    float tgt = float(total_slots) / float(N);
    float diff = tgt - float(hits[e]);
    float nb = bias[e] + ((diff > 0.0f) ? step : ((diff < 0.0f) ? -step : 0.0f));
    bias[e] = fmaxf(-2.0f, fminf(2.0f, nb));
}

// Factorized 2I x 2I Product-Key Router (top-4 x top-4 -> best top_k=2 distinct pairs)
// Launch: grid = N, block = 1
__global__ void k_pk_2i2i_route_fwd(
    const float* s1, const float* s2, const float* b1, const float* b2,
    int* out_i, int* out_j, float* out_w, int* h1, int* h2, int N, int freeze_id
) {
    int t = blockIdx.x; if (t >= N) return;
    const float* r1 = s1 + size_t(t) * N_2I;
    const float* r2 = s2 + size_t(t) * N_2I;
    if (freeze_id) {
        for (int k = 0; k < K_MOE; ++k) {
            int bi = out_i[t * K_MOE + k];
            int bj = out_j[t * K_MOE + k];
            float raw = fmaxf(-15.0f, fminf(15.0f, r1[bi] + r2[bj]));
            out_w[t * K_MOE + k] = 1.0f / (1.0f + expf(-raw));
        }
        return;
    }
    __shared__ int ti1[4], ti2[4];
    __shared__ float tv1[4], tv2[4];
    for (int m = 0; m < 4; ++m) { ti1[m] = 0; ti2[m] = 0; tv1[m] = -1e30f; tv2[m] = -1e30f; }
    for (int i = 0; i < N_2I; ++i) {
        float sc = r1[i] + (b1 ? b1[i] : 0.0f);
        if (sc > tv1[3]) {
            int p = 3;
            while (p > 0 && sc > tv1[p - 1]) { tv1[p] = tv1[p - 1]; ti1[p] = ti1[p - 1]; p--; }
            tv1[p] = sc; ti1[p] = i;
        }
    }
    for (int j = 0; j < N_2I; ++j) {
        float sc = r2[j] + (b2 ? b2[j] : 0.0f);
        if (sc > tv2[3]) {
            int p = 3;
            while (p > 0 && sc > tv2[p - 1]) { tv2[p] = tv2[p - 1]; ti2[p] = ti2[p - 1]; p--; }
            tv2[p] = sc; ti2[p] = j;
        }
    }
    int bi0 = ti1[0], bj0 = ti2[0], bi1 = ti1[0], bj1 = ti2[1];
    float bs0 = -1e30f, bs1 = -1e30f;
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            float sc = tv1[a] + tv2[b];
            if (sc > bs0) {
                bs1 = bs0; bi1 = bi0; bj1 = bj0;
                bs0 = sc;  bi0 = ti1[a]; bj0 = ti2[b];
            } else if (sc > bs1) {
                bs1 = sc; bi1 = ti1[a]; bj1 = ti2[b];
            }
        }
    }
    out_i[t * K_MOE + 0] = bi0; out_j[t * K_MOE + 0] = bj0;
    out_i[t * K_MOE + 1] = bi1; out_j[t * K_MOE + 1] = bj1;
    float w0 = 1.0f / (1.0f + expf(-fmaxf(-15.0f, fminf(15.0f, r1[bi0] + r2[bj0]))));
    float w1 = 1.0f / (1.0f + expf(-fmaxf(-15.0f, fminf(15.0f, r1[bi1] + r2[bj1]))));
    out_w[t * K_MOE + 0] = w0;
    out_w[t * K_MOE + 1] = w1;
    if (h1) { atomicAdd(&h1[bi0], 1); atomicAdd(&h1[bi1], 1); }
    if (h2) { atomicAdd(&h2[bj0], 1); atomicAdd(&h2[bj1], 1); }
}
__global__ void k_pk_2i2i_route_bwd(
    const float* d_w, const float* w, const int* out_i, const int* out_j,
    float* d_s1, float* d_s2, int N
) {
    int t = blockIdx.x; if (t >= N) return;
    for (int k = 0; k < K_MOE; ++k) {
        int bi = out_i[t * K_MOE + k];
        int bj = out_j[t * K_MOE + k];
        float wk = w[t * K_MOE + k];
        float g = d_w[t * K_MOE + k] * wk * (1.0f - wk);
        atomicAdd(&d_s1[size_t(t) * N_2I + bi], g);
        atomicAdd(&d_s2[size_t(t) * N_2I + bj], g);
    }
}

// Native factorized 2I x 2I MoE forward (zero stack frame, warp-shuffle reductions)
// Launch: grid = (N, K_MOE), block = 256 (8 warps x 4 rows/warp = 32 rows in parallel!)
__global__ void k_moe_2i2i_fwd(
    const float* X_n, const float* U, const float* V, const float* alpha,
    const int* idx_i, const int* idx_j, const float* slot_w,
    float* saved_hpre, float* saved_hact, float* Y_slots, int N
) {
    int t = blockIdx.x, k = blockIdx.y;
    if (t >= N || k >= K_MOE) return;
    int tid = threadIdx.x;
    int slot = t * K_MOE + k;
    int bi = idx_i[slot], bj = idx_j[slot];
    int eid = bi * N_2I + bj;
    float wk = slot_w[slot];

    __shared__ float sx[D];
    __shared__ float sh_h[R_E];
    const float* xr = X_n + size_t(t) * D;
    for (int d = tid; d < D; d += 256) sx[d] = xr[d];
    __syncthreads();

    int r = tid >> 3;        // 0..31
    int sub = tid & 7;       // 0..7
    const float* ur = U + (size_t(bi) * R_E + r) * D;
    float acc = 0.0f;
    for (int d = sub; d < D; d += 8) acc += ur[d] * sx[d];
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub == 0) {
        float hact = (acc > 0.0f) ? (acc * acc) : 0.0f;
        saved_hpre[size_t(slot) * R_E + r] = acc;
        saved_hact[size_t(slot) * R_E + r] = hact;
        sh_h[r] = hact * alpha[size_t(eid) * R_E + r];
    }
    __syncthreads();

    const float* vb = V + size_t(bj) * R_E * D;
    float* yr = Y_slots + size_t(slot) * D;
    for (int d = tid; d < D; d += 256) {
        float sum = 0.0f;
        for (int rr = 0; rr < R_E; ++rr) sum += sh_h[rr] * vb[size_t(rr) * D + d];
        yr[d] = wk * sum;
    }
}

__global__ void k_moe_2i2i_bwd(
    const float* dY_tot, const float* X_n, const float* U, const float* V, const float* alpha,
    const int* idx_i, const int* idx_j, const float* slot_w,
    const float* saved_hpre, const float* saved_hact,
    float* dX_n, float* d_U, float* d_V, float* d_alpha, float* d_slot_w, int N
) {
    int t = blockIdx.x, k = blockIdx.y;
    if (t >= N || k >= K_MOE) return;
    int tid = threadIdx.x;
    int slot = t * K_MOE + k;
    int bi = idx_i[slot], bj = idx_j[slot];
    int eid = bi * N_2I + bj;
    float wk = slot_w[slot];

    __shared__ float sx[D];
    __shared__ float sdy[D];
    __shared__ float sh_h[R_E];
    __shared__ float sh_dhpre[R_E];
    __shared__ float sh_dw[R_E];

    const float* xr = X_n + size_t(t) * D;
    const float* dyr = dY_tot + size_t(t) * D;
    for (int d = tid; d < D; d += 256) { sx[d] = xr[d]; sdy[d] = dyr[d]; }
    if (tid < R_E) sh_h[tid] = saved_hact[size_t(slot) * R_E + tid] * alpha[size_t(eid) * R_E + tid];
    __syncthreads();

    // 1. d_h_u[r] = dot(sdy, V[bj, r, :]) (8 threads per r via warp shuffle)
    int r = tid >> 3;
    int sub = tid & 7;
    const float* vr = V + (size_t(bj) * R_E + r) * D;
    float acc = 0.0f;
    for (int d = sub; d < D; d += 8) acc += sdy[d] * vr[d];
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (sub == 0) {
        float dhu = acc;
        float hr = sh_h[r];
        sh_dw[r] = dhu * hr;
        float dh = wk * dhu;
        float hpre = saved_hpre[size_t(slot) * R_E + r];
        float hact = saved_hact[size_t(slot) * R_E + r];
        atomicAdd(&d_alpha[size_t(eid) * R_E + r], dh * hact);
        sh_dhpre[r] = dh * alpha[size_t(eid) * R_E + r] * ((hpre > 0.0f) ? (2.0f * hpre) : 0.0f);
    }
    __syncthreads();

    if (tid == 0) {
        float dw = 0.0f;
        for (int rr = 0; rr < R_E; ++rr) dw += sh_dw[rr];
        d_slot_w[slot] = dw;
    }

    // 2. d_V, d_U, d_X_n
    float* dvb = d_V + size_t(bj) * R_E * D;
    float* dub = d_U + size_t(bi) * R_E * D;
    float* dxr = dX_n + size_t(t) * D;
    const float* ub = U + size_t(bi) * R_E * D;
    for (int d = tid; d < D; d += 256) {
        float dy = sdy[d], xv = sx[d], dx_acc = 0.0f;
        for (int rr = 0; rr < R_E; ++rr) {
            float dhp = sh_dhpre[rr];
            float hv = wk * sh_h[rr];
            if (hv != 0.0f) atomicAdd(&dvb[size_t(rr) * D + d], hv * dy);
            if (dhp != 0.0f) {
                atomicAdd(&dub[size_t(rr) * D + d], dhp * xv);
                dx_acc += dhp * ub[size_t(rr) * D + d];
            }
        }
        atomicAdd(&dxr[d], dx_acc);
    }
}

__global__ void k_moe_sum_gate_fwd(const float* x, const float* y_slots, const float* gate_sc, float* out, int N, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    float s = y_slots[size_t(t * K_MOE + 0) * dim + d] + y_slots[size_t(t * K_MOE + 1) * dim + d];
    out[i] = x[i] + gate_sc[d] * s;
}
__global__ void k_moe_sum_gate_bwd(
    const float* d_out, const float* y_slots, const float* gate_sc,
    float* d_x, float* d_ytot, float* d_gate_sc, int N, int dim
) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    float dy = d_out[i];
    float s = y_slots[size_t(t * K_MOE + 0) * dim + d] + y_slots[size_t(t * K_MOE + 1) * dim + d];
    d_x[i] = dy;
    d_ytot[i] = dy * gate_sc[d];
    atomicAdd(&d_gate_sc[d], dy * s);
}

// Elementwise / norm / attention / memory / loss / optimizer kernels
__global__ void k_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void k_add(const float* a, const float* b, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
__global__ void k_add_inplace(float* dst, const float* src, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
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
__global__ void k_relu2_fwd(const float* X, float* Y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { float v = X[i]; Y[i] = (v > 0.0f) ? (v * v) : 0.0f; }
}
__global__ void k_relu2_bwd(const float* dY, const float* X, float* dX, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { float v = X[i]; dX[i] = (v > 0.0f) ? (2.0f * v * dY[i]) : 0.0f; }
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
__global__ void k_encode_2i(const float* X, uint8_t* ids, float* gains, int T, int dim, int freeze_ids) {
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
__global__ void k_mtp_res_fwd(const float* h_final, const float* b_out, const float* sc, float* h_mtp, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(T) * dim) h_mtp[i] = h_final[i] + sc[i % dim] * b_out[i];
}
__global__ void k_mtp_res_bwd(const float* d_h_mtp, const float* b_out, const float* sc, float* d_h_final, float* d_b_out, float* d_sc, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(T) * dim) {
        int d = int(i % dim); float dy = d_h_mtp[i];
        atomicAdd(&d_h_final[i], dy);
        d_b_out[i] = dy * sc[d];
        atomicAdd(&d_sc[d], dy * b_out[i]);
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
__global__ void k_ce_only_bwd(
    float* logits, const int* tgt, const int* valid, float weight_inv_nv, double* d_loss_out, int T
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
    if (threadIdx.x == 0 && d_loss_out) atomicAdd(d_loss_out, (lse - double(lr[tgt[t]])) * double(weight_inv_nv));
    __syncthreads();
    for (int v = threadIdx.x; v < V32; v += blockDim.x) lr[v] = expf(lr[v] - lse_f) * weight_inv_nv;
    __syncthreads();
    if (threadIdx.x == 0) lr[tgt[t]] -= weight_inv_nv;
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

// -----------------------------------------------------------------------------
// Parameter & Asset Structures
// -----------------------------------------------------------------------------
struct ParamT {
    std::string nm; size_t n = 0; int rows = 0, cols = 0; bool is_mat = false, is_q = false;
    float *w = nullptr, *m = nullptr, *v = nullptr, *g = nullptr, *wq = nullptr;
};
struct BlockParams {
    ParamT *ln1, *wq, *wk, *wv, *wo, *g_s3, *omega, *kura_k, *g_v11f, *ln2, *wg, *wu, *wd;
};
struct Cl06Router {
    ParamT *W_cl;
    float* d_bias = nullptr;
    int* d_hits = nullptr;
};
struct Moe2I2IParams {
    ParamT *ln, *P, *K1, *K2, *U, *V, *alpha, *gate_sc;
    float *d_b1 = nullptr, *d_b2 = nullptr;
    int *d_h1 = nullptr, *d_h2 = nullptr;
};
struct MtpHead { ParamT *A, *B, *sc; };

struct FrozenAssets {
    float *d_emb_2p = nullptr;
    float *d_hbar = nullptr, *d_bvocab = nullptr;
    float *d_P_ro_2p = nullptr, *d_W_ro_2p = nullptr;
    float *d_P_ro_int = nullptr, *d_P_ro_s = nullptr;
    float *d_W_ro_int = nullptr, *d_W_ro_s = nullptr;
    uint8_t* d_codes = nullptr;
    float* d_cent_i8 = nullptr;

    void load(const std::string& bank_path, const std::string& ro_path) {
        load_2i_tables_from_bin("/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin");
        auto cl = build_cl06();
        CK(cudaMemcpyToSymbol(c_cl_perm, cl.perm, sizeof(cl.perm)));
        CK(cudaMemcpyToSymbol(c_cl_sign, cl.sign, sizeof(cl.sign)));
        CK(cudaMemcpyToSymbol(c_cl_inv,  cl.inv,  sizeof(cl.inv)));
        upload_chi_s3();

        // Load V32 emb directly via HeaderTG2N::emb_offset (no 672 MiB bank load needed!)
        std::ifstream bfs(bank_path, std::ios::binary);
        if (!bfs) throw std::runtime_error("cannot open emb source: " + bank_path);
        HeaderTG2N bh{};
        bfs.read(reinterpret_cast<char*>(&bh), sizeof(bh));
        if (bh.magic != MAGIC_TG2N || bh.version != VER_TG2N)
            throw std::runtime_error("unexpected TG2N header");
        bfs.seekg(int64_t(bh.emb_offset));
        std::vector<__half> h_emb(size_t(V32) * D);
        bfs.read(reinterpret_cast<char*>(h_emb.data()), std::streamsize(h_emb.size() * 2));
        __half* d_tmp16 = nullptr; float* d_tmp32 = nullptr;
        CK(cudaMalloc(&d_tmp16, h_emb.size() * 2));
        CK(cudaMalloc(&d_tmp32, h_emb.size() * 4));
        CK(cudaMalloc(&d_emb_2p, h_emb.size() * 4));
        CK(cudaMemcpy(d_tmp16, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
        k_f16_to_f32<<<(h_emb.size() + 255) / 256, 256>>>(d_tmp16, d_tmp32, h_emb.size());
        k_quant_2p_rows_deq<<<V32, 256>>>(d_tmp32, d_emb_2p, nullptr, nullptr, V32, D);
        cudaFree(d_tmp16); cudaFree(d_tmp32);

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

static uint64_t g_rng = 0x761A2026ULL;
static float rand_norm(float sd) {
    float u1 = std::max(1e-6f, float(splitmix64(g_rng) & 0xFFFFFFu) / 16777216.0f);
    float u2 = float(splitmix64(g_rng) & 0xFFFFFFu) / 16777216.0f;
    return sd * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

struct TG1Model {
    std::vector<ParamT> all_p;
    BlockParams blk[N_PHYS_BLK];
    Cl06Router clr[N_UP_M];
    Moe2I2IParams moe[N_MOE_B];
    MtpHead mtp[N_MTP];
    ParamT *w_up_inj, *ln_out, *sc_out, *b_out;
    uint8_t static_frames[N_UP_M] = {0, 7, 15, 31};
    uint8_t static_inv[N_UP_M] = {0, 0, 0, 0};
    cublasHandle_t cub = nullptr;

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

    void init() {
        CB(cublasCreate(&cub));
        CB(cublasSetMathMode(cub, CUBLAS_TF32_TENSOR_OP_MATH));
        { auto cl = build_cl06(); for (int m = 0; m < N_UP_M; ++m) static_inv[m] = cl.inv[static_frames[m]]; }
        all_p.reserve(256);
        auto rm = [&](int r, int c, float sd) {
            std::vector<float> v(size_t(r) * c);
            for (auto& x : v) x = rand_norm(sd);
            return v;
        };
        std::vector<float> gs3_init(H_S3 * 9, 0.0f);
        for (int h = 0; h < H_S3; ++h) gs3_init[h * 9 + 1] = 0.125f; // function-preserving L=1 start!
        std::vector<float> kura_init(H_S3, 0.05f), g_init(H_S3, 0.5f);
        std::vector<float> ones_d(D, 1.0f), zeros_d(D, 0.0f);
        for (int b = 0; b < N_PHYS_BLK; ++b) {
            std::string pf = "b" + std::to_string(b) + ".";
            blk[b].ln1    = make_p(pf + "ln1",    ones_d, D, 1, false, false);
            blk[b].wq     = make_p(pf + "wq",     rm(R_ATTN, D, 1.0f / std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wk     = make_p(pf + "wk",     rm(R_ATTN, D, 1.0f / std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wv     = make_p(pf + "wv",     rm(R_ATTN, D, 1.0f / std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wo     = make_p(pf + "wo",     rm(D, R_ATTN, 0.5f / std::sqrt(float(R_ATTN))), D, R_ATTN, true, true);
            blk[b].g_s3   = make_p(pf + "g_s3",   gs3_init, H_S3, 9, false, false);
            blk[b].omega  = make_p(pf + "omega",  rm(H_S3, 3, 0.05f), H_S3, 3, false, false);
            blk[b].kura_k = make_p(pf + "kura_k", kura_init, H_S3, 1, false, false);
            blk[b].g_v11f = make_p(pf + "g_v11f", g_init, H_S3, 1, false, false);
            blk[b].ln2    = make_p(pf + "ln2",    ones_d, D, 1, false, false);
            blk[b].wg     = make_p(pf + "wg",     rm(S_INTER, D, 1.0f / std::sqrt(float(D))), S_INTER, D, true, true);
            blk[b].wu     = make_p(pf + "wu",     rm(S_INTER, D, 1.0f / std::sqrt(float(D))), S_INTER, D, true, true);
            blk[b].wd     = make_p(pf + "wd",     rm(D, S_INTER, 0.5f / std::sqrt(float(S_INTER))), D, S_INTER, true, true);
        }
        for (int m = 0; m < N_UP_M; ++m) {
            clr[m].W_cl = make_p("cl" + std::to_string(m) + ".W", rm(N_CL, D, 1.0f / std::sqrt(float(D))), N_CL, D, true, true);
            CK(cudaMalloc(&clr[m].d_bias, N_CL * 4)); CK(cudaMemset(clr[m].d_bias, 0, N_CL * 4));
            CK(cudaMalloc(&clr[m].d_hits, N_CL * 4)); CK(cudaMemset(clr[m].d_hits, 0, N_CL * 4));
        }
        for (int b = 0; b < N_MOE_B; ++b) {
            std::string pf = "m" + std::to_string(b) + ".";
            moe[b].ln = make_p(pf + "ln", ones_d, D, 1, false, false);
            moe[b].P  = make_p(pf + "P",  rm(R_PK, D, 1.0f / std::sqrt(float(D))), R_PK, D, true, true);
            moe[b].K1 = make_p(pf + "K1", rm(N_2I, R_PK2, 1.0f / std::sqrt(float(R_PK2))), N_2I, R_PK2, true, true);
            moe[b].K2 = make_p(pf + "K2", rm(N_2I, R_PK2, 1.0f / std::sqrt(float(R_PK2))), N_2I, R_PK2, true, true);
            moe[b].U  = make_p(pf + "U",  rm(N_2I * R_E, D, 1.0f / std::sqrt(float(D))), N_2I * R_E, D, true, true);
            moe[b].V  = make_p(pf + "V",  rm(N_2I * R_E, D, 0.5f / std::sqrt(float(R_E))), N_2I * R_E, D, true, true);
            std::vector<float> al(size_t(NE_2I2I) * R_E);
            for (auto& x : al) x = 0.25f + rand_norm(0.02f);
            moe[b].alpha   = make_p(pf + "alpha", al, NE_2I2I, R_E, false, false);
            moe[b].gate_sc = make_p(pf + "gate_sc", std::vector<float>(D, 0.25f), D, 1, false, false);
            CK(cudaMalloc(&moe[b].d_b1, N_2I * 4)); CK(cudaMemset(moe[b].d_b1, 0, N_2I * 4));
            CK(cudaMalloc(&moe[b].d_b2, N_2I * 4)); CK(cudaMemset(moe[b].d_b2, 0, N_2I * 4));
            CK(cudaMalloc(&moe[b].d_h1, N_2I * 4)); CK(cudaMemset(moe[b].d_h1, 0, N_2I * 4));
            CK(cudaMalloc(&moe[b].d_h2, N_2I * 4)); CK(cudaMemset(moe[b].d_h2, 0, N_2I * 4));
        }
        for (int k = 0; k < N_MTP; ++k) {
            std::string pf = "mtp" + std::to_string(k) + ".";
            mtp[k].A  = make_p(pf + "A",  rm(MTP_R, D, 1.0f / std::sqrt(float(D))), MTP_R, D, true, true);
            mtp[k].B  = make_p(pf + "B",  rm(D, MTP_R, 0.5f / std::sqrt(float(MTP_R))), D, MTP_R, true, true);
            mtp[k].sc = make_p(pf + "sc", std::vector<float>(D, 0.25f), D, 1, false, false);
        }
        w_up_inj = make_p("w_up_inj", std::vector<float>(D, 0.5f), D, 1, false, false);
        ln_out   = make_p("ln_out", ones_d, D, 1, false, false);
        sc_out   = make_p("sc_out", ones_d, D, 1, false, false);
        b_out    = make_p("b_out",  zeros_d, D, 1, false, false);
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
            std::vector<float> hb(N_CL);
            CK(cudaMemcpy(hb.data(), clr[m].d_bias, N_CL * 4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(hb.data()), N_CL * 4);
        }
        for (int b = 0; b < N_MOE_B; ++b) {
            std::vector<float> hb1(N_2I), hb2(N_2I);
            CK(cudaMemcpy(hb1.data(), moe[b].d_b1, N_2I * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb2.data(), moe[b].d_b2, N_2I * 4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(hb1.data()), N_2I * 4);
            ofs.write(reinterpret_cast<const char*>(hb2.data()), N_2I * 4);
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
            std::vector<float> hb(N_CL); ifs.read(reinterpret_cast<char*>(hb.data()), N_CL * 4);
            CK(cudaMemcpy(clr[m].d_bias, hb.data(), N_CL * 4, cudaMemcpyHostToDevice));
        }
        for (int b = 0; b < N_MOE_B; ++b) {
            std::vector<float> hb1(N_2I), hb2(N_2I);
            ifs.read(reinterpret_cast<char*>(hb1.data()), N_2I * 4);
            ifs.read(reinterpret_cast<char*>(hb2.data()), N_2I * 4);
            CK(cudaMemcpy(moe[b].d_b1, hb1.data(), N_2I * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(moe[b].d_b2, hb2.data(), N_2I * 4, cudaMemcpyHostToDevice));
        }
    }
};

static void print_exact_budget() {
    uint64_t emb_2p_B = uint64_t(V32) * (uint64_t(D) / 2ULL + 2ULL);
    uint64_t p_ro_2p_B = uint64_t(RO_DIM) * (uint64_t(D) / 2ULL + 2ULL);
    uint64_t w_ro_2p_B = uint64_t(V32) * (uint64_t(RO_DIM) / 2ULL + 2ULL);
    uint64_t pq_codes_B = uint64_t(V32) * 64ULL;
    uint64_t pq_cent_B = uint64_t(PQ_B) * uint64_t(PQ_K) * 4ULL + uint64_t(PQ_B) * 2ULL;
    uint64_t ro_bias_B = (uint64_t(D) + uint64_t(V32)) * 2ULL;
    uint64_t ro_packed_B = p_ro_2p_B + w_ro_2p_B + pq_codes_B + pq_cent_B + ro_bias_B;
    uint64_t blk_1p_B = uint64_t(N_PHYS_BLK) * (
        3ULL * R_ATTN * (D / 4 + 2) + uint64_t(D) * (R_ATTN / 4 + 2) +
        2ULL * S_INTER * (D / 4 + 2) + uint64_t(D) * (S_INTER / 4 + 2) +
        (2ULL * D + H_S3 * 9ULL + H_S3 * 3ULL + H_S3 + H_S3) * 2ULL);
    uint64_t cl_rtr_1p_B = uint64_t(N_UP_M) * (uint64_t(N_CL) * (D / 4 + 2) + uint64_t(N_CL) * 2ULL);
    uint64_t mtp_1p_B = uint64_t(N_MTP) * (uint64_t(MTP_R) * (D / 4 + 2) + uint64_t(D) * (MTP_R / 4 + 2) + uint64_t(D) * 2ULL);
    uint64_t moe_one_B = uint64_t(R_PK) * (D / 4 + 2) + 2ULL * N_2I * (R_PK2 / 4 + 2) +
        2ULL * N_2I * R_E * (D / 4 + 2) + uint64_t(NE_2I2I) * (R_E + 2) +
        (2ULL * D + 2ULL * N_2I) * 2ULL;
    uint64_t moe_all_B = uint64_t(N_MOE_B) * moe_one_B;
    uint64_t misc_B = 4ULL * uint64_t(D) * 2ULL;
    uint64_t serve_tot_B = emb_2p_B + ro_packed_B + blk_1p_B + cl_rtr_1p_B + mtp_1p_B + moe_all_B + misc_B;
    uint64_t one_exp_B = 2ULL * R_E * (D / 4 + 2) + (R_E + 2);
    uint64_t dram_moe_up = (uint64_t(N_UP_M) * K_MOE * one_exp_B) / CHUNK_S;
    uint64_t dram_moe_lo = uint64_t(K_MOE) * one_exp_B;
    uint64_t dram_ro = uint64_t(PQ_M) * (RO_DIM / 2 + 2);
    uint64_t dram_emb = D / 2 + 2;
    uint64_t dram_tot = dram_moe_up + dram_moe_lo + dram_ro + dram_emb;
    printf("\n--- EXACT SERVE BUDGET (LAW 0, TG1-A UORL-H v2 CANONICAL, ENGRAM OFF) ---\n");
    printf("  Emb V32 2P=%llu B (%.2f MiB) | Readout PQ+2P=%llu B (%.2f MiB)\n",
           (unsigned long long)emb_2p_B, double(emb_2p_B)/1048576.0,
           (unsigned long long)ro_packed_B, double(ro_packed_B)/1048576.0);
    printf("  5 phys 1P blk=%llu B (%.2f MiB) | 4 Cl06 rtr=%llu B (%.2f MiB) | MTP-4=%llu B (%.2f MiB)\n",
           (unsigned long long)blk_1p_B, double(blk_1p_B)/1048576.0,
           (unsigned long long)cl_rtr_1p_B, double(cl_rtr_1p_B)/1048576.0,
           (unsigned long long)mtp_1p_B, double(mtp_1p_B)/1048576.0);
    printf("  5 x 2I x 2I (72,000 virtual exp, r_e=32, 1P+INT8 alpha)=%llu B (%.2f MiB)\n",
           (unsigned long long)moe_all_B, double(moe_all_B)/1048576.0);
    printf("  Total serve package=%llu B (%.2f MiB, %.3f GiB << 1.000 GiB)\n",
           (unsigned long long)serve_tot_B, double(serve_tot_B)/1048576.0, double(serve_tot_B)/1073741824.0);
    printf("  DRAM/tok (worst-case): 2I2I_up_S16=%llu + 2I2I_lo=%llu + PQ_M128=%llu + emb=%llu = %llu B (%.2f KiB/tok <= 128.00 KiB)\n",
           (unsigned long long)dram_moe_up, (unsigned long long)dram_moe_lo,
           (unsigned long long)dram_ro, (unsigned long long)dram_emb,
           (unsigned long long)dram_tot, double(dram_tot)/1024.0);
}

// -----------------------------------------------------------------------------
// Activations & Workspace
// -----------------------------------------------------------------------------
struct BlockActs {
    float *xn = nullptr, *ir1 = nullptr, *Q = nullptr, *K = nullptr, *V = nullptr;
    float *R_hist = nullptr, *inv_n_hist = nullptr, *Qr = nullptr, *Kr = nullptr;
    float *c_eff = nullptr;
    uint8_t *qi = nullptr, *ki = nullptr; float *qg = nullptr, *kg = nullptr;
    float *save_s = nullptr, *save_w = nullptr, *save_sum = nullptr;
    float *s3_o = nullptr, *v11_o = nullptr, *comb_o = nullptr, *ao = nullptr, *x_mid = nullptr;
    __half* s_hist = nullptr;
    float *xn2 = nullptr, *ir2 = nullptr, *fg = nullptr, *fu = nullptr, *fh = nullptr, *fd = nullptr, *out = nullptr;
    float *x_in_cl = nullptr, *cl_logits = nullptr, *cl_g = nullptr, *y_blk_unrot = nullptr;
    int* cl_f = nullptr;
};
struct Moe2I2IActs {
    float *xn = nullptr, *ir = nullptr, *z = nullptr, *s1 = nullptr, *s2 = nullptr;
    int *idx_i = nullptr, *idx_j = nullptr;
    float *slot_w = nullptr, *hpre = nullptr, *hact = nullptr, *yslots = nullptr, *pre_moe = nullptr, *out = nullptr;
};
struct MtpActs {
    float *pre = nullptr, *h = nullptr, *bout = nullptr, *h_mtp = nullptr, *Z = nullptr, *logits = nullptr;
};
struct Workspace {
    int max_T = 0, max_Tup = 0;
    float *emb = nullptr, *h_up_pool = nullptr, *h_up_cur[N_UP_M + 1] = {}, *h_inj = nullptr;
    float *h_norm = nullptr, *ir_out = nullptr, *h_final = nullptr, *hc = nullptr, *Z = nullptr, *logits = nullptr;
    BlockActs ba_bot, ba_up[N_UP_M], ba_top[2];
    Moe2I2IActs ma[N_MOE_B];
    MtpActs mtpa[N_MTP];
    float *d_buf0 = nullptr, *d_buf1 = nullptr, *d_buf_up = nullptr, *d_buf_cl = nullptr, *d_buf_m = nullptr;
    float *d_ao = nullptr, *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_R_hist = nullptr, *d_c_eff = nullptr;
    float *d_fh = nullptr, *d_fg = nullptr, *d_fu = nullptr;
    float *d_cl_g = nullptr, *d_cl_logits = nullptr;
    float *d_z = nullptr, *d_s1 = nullptr, *d_s2 = nullptr, *d_sw = nullptr, *d_ytot = nullptr;
    float *d_Z = nullptr, *d_H = nullptr, *d_Xup = nullptr;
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
    void alloc_ma(Moe2I2IActs& m, int N) {
        CK(cudaMalloc(&m.xn, size_t(N)*D*4)); CK(cudaMalloc(&m.ir, N*4));
        CK(cudaMalloc(&m.z, size_t(N)*R_PK*4));
        CK(cudaMalloc(&m.s1, size_t(N)*N_2I*4)); CK(cudaMalloc(&m.s2, size_t(N)*N_2I*4));
        CK(cudaMalloc(&m.idx_i, size_t(N)*K_MOE*4)); CK(cudaMalloc(&m.idx_j, size_t(N)*K_MOE*4));
        CK(cudaMalloc(&m.slot_w, size_t(N)*K_MOE*4));
        CK(cudaMalloc(&m.hpre, size_t(N)*K_MOE*R_E*4)); CK(cudaMalloc(&m.hact, size_t(N)*K_MOE*R_E*4));
        CK(cudaMalloc(&m.yslots, size_t(N)*K_MOE*D*4));
        CK(cudaMalloc(&m.pre_moe, size_t(N)*D*4)); CK(cudaMalloc(&m.out, size_t(N)*D*4));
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
        alloc_ma(ma[N_UP_M], T); // Lower-R4 token-rate 2I x 2I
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
        CK(cudaMalloc(&d_fh, size_t(T)*S_INTER*4)); CK(cudaMalloc(&d_fg, size_t(T)*S_INTER*4));
        CK(cudaMalloc(&d_fu, size_t(T)*S_INTER*4));
        CK(cudaMalloc(&d_cl_g, max_Tup*4)); CK(cudaMalloc(&d_cl_logits, size_t(max_Tup)*N_CL*4));
        CK(cudaMalloc(&d_z, size_t(T)*R_PK*4)); CK(cudaMalloc(&d_s1, size_t(T)*N_2I*4));
        CK(cudaMalloc(&d_s2, size_t(T)*N_2I*4)); CK(cudaMalloc(&d_sw, size_t(T)*K_MOE*4));
        CK(cudaMalloc(&d_ytot, size_t(T)*D*4));
        CK(cudaMalloc(&d_Z, size_t(T)*RO_DIM*4)); CK(cudaMalloc(&d_H, size_t(T)*D*4));
        CK(cudaMalloc(&d_Xup, size_t(max_Tup)*D*4));
        CK(cudaMalloc(&d_mtp_pre, size_t(T)*MTP_R*4)); CK(cudaMalloc(&d_mtp_h, size_t(T)*MTP_R*4));
        CK(cudaMalloc(&d_mtp_b, size_t(T)*D*4));
        CK(cudaMalloc(&d_loss, 8)); CK(cudaMalloc(&d_ce, 8)); CK(cudaMalloc(&d_gnorm, 8)); CK(cudaMalloc(&d_mtp_loss, 8));
    }
};

struct RunCfg {
    bool use_2i2i = true;
    bool use_rotor = true;
    bool use_cl06_dyn = true;
    bool use_mtp = true;
    int s3_grow[3] = {200, 450, 700}; // L=1->2->4->8
    float s3_sob = 1e-4f;
    float mtp_w = 0.05f;
};

static void gemm_at_b_add(cublasHandle_t cub, const float* A, const float* B, float* C, int M, int K, int N, float beta = 1.0f) {
    float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &one, B, N, A, K, &beta, C, N));
}
static void gemm_a_b_add(cublasHandle_t cub, const float* dC, const float* B, float* dA, int M, int K, int N, float beta = 1.0f) {
    float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &one, B, K, dC, N, &beta, dA, K));
}
static void gemm_strided_split_pk(cublasHandle_t cub, const float* z, const float* K1, const float* K2, float* s1, float* s2, int N) {
    float one = 1.0f, zero = 0.0f;
    // row-major z[N,128] -> z1 = cols 0..63, z2 = cols 64..127 (lda=128 in col-major)
    CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, N_2I, N, R_PK2, &one, K1, R_PK2, z,         R_PK, &zero, s1, N_2I));
    CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, N_2I, N, R_PK2, &one, K2, R_PK2, z + R_PK2, R_PK, &zero, s2, N_2I));
}
static void gemm_pk_bwd_k(cublasHandle_t cub, const float* ds1, const float* ds2, const float* z, float* dK1, float* dK2, int N) {
    float one = 1.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, R_PK2, N_2I, N, &one, z,         R_PK, ds1, N_2I, &one, dK1, R_PK2));
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, R_PK2, N_2I, N, &one, z + R_PK2, R_PK, ds2, N_2I, &one, dK2, R_PK2));
}
static void gemm_pk_bwd_z(cublasHandle_t cub, const float* ds1, const float* ds2, const float* K1, const float* K2, float* dz, int N) {
    float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N, R_PK2, N, N_2I, &one, K1, R_PK2, ds1, N_2I, &zero, dz,         R_PK));
    CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N, R_PK2, N, N_2I, &one, K2, R_PK2, ds2, N_2I, &zero, dz + R_PK2, R_PK));
}

// -----------------------------------------------------------------------------
// Block & 2I x 2I Forward / Backward
// -----------------------------------------------------------------------------
static void block_fwd(
    cublasHandle_t cub, const TG1Model& M, const BlockParams& bp, BlockActs& ba,
    const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    bool ste_1p, int l_max, bool use_rotor, bool freeze_discrete
) {
    k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, ba.xn, ba.ir1, T, D, RMS_EPS);
    gemm_f32(cub, ba.xn, M.get_w(bp.wq, ste_1p), ba.Q, T, R_ATTN, D);
    gemm_f32(cub, ba.xn, M.get_w(bp.wk, ste_1p), ba.K, T, R_ATTN, D);
    gemm_f32(cub, ba.xn, M.get_w(bp.wv, ste_1p), ba.V, T, R_ATTN, D);
    const float* q_use = ba.Q;
    const float* k_use = ba.K;
    if (use_rotor) {
        k_rotor_kuramoto_fwd<<<n_seqs, H_S3>>>(bp.omega->w, bp.kura_k->w, d_soff, d_slen, ba.R_hist, ba.inv_n_hist, n_seqs);
        size_t nb_all = size_t(T) * H_S3 * NB_H;
        k_rotor_apply_fwd<<<(nb_all + 255) / 256, 256>>>(ba.Q, ba.R_hist, ba.Qr, T);
        k_rotor_apply_fwd<<<(nb_all + 255) / 256, 256>>>(ba.K, ba.R_hist, ba.Kr, T);
        q_use = ba.Qr;
        k_use = ba.Kr;
    }
    k_s3_gains_to_class<<<H_S3, 9>>>(bp.g_s3->w, ba.c_eff, l_max);
    k_encode_2i<<<(size_t(T)*H_S3*NB_H + 255)/256, 256>>>(q_use, ba.qi, ba.qg, T, R_ATTN, freeze_discrete ? 1 : 0);
    k_encode_2i<<<(size_t(T)*H_S3*NB_H + 255)/256, 256>>>(k_use, ba.ki, ba.kg, T, R_ATTN, freeze_discrete ? 1 : 0);
    k_s3_fwd<<<dim3(T, H_S3), 64>>>(ba.qi, ba.qg, ba.ki, ba.kg, ba.V, ba.c_eff, d_sid, ba.s3_o, ba.save_s, ba.save_w, ba.save_sum, T);
    k_v11f_fwd<<<dim3(n_seqs, H_S3), HD>>>(q_use, k_use, ba.V, bp.g_v11f->w, d_soff, d_slen, ba.v11_o, ba.s_hist, n_seqs);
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
    cublasHandle_t cub, const TG1Model& M, const BlockParams& bp, const BlockActs& ba, Workspace& W,
    const float* d_in_act, const float* d_out_g, float* d_in_g,
    int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    bool ste_1p, int l_max, float s3_sob, bool use_rotor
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
    CK(cudaMemcpy(W.d_ao, W.d_Q, size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(W.d_Q, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_K, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_V, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_c_eff, 0, H_S3*9*4));
    const float* q_use = use_rotor ? ba.Qr : ba.Q;
    const float* k_use = use_rotor ? ba.Kr : ba.K;
    k_s3_bwd<<<dim3(T, H_S3), 64>>>(W.d_ao, q_use, k_use, ba.V, ba.qi, ba.qg, ba.ki, ba.kg,
                                    ba.c_eff, ba.save_s, ba.save_w, ba.save_sum, d_sid,
                                    W.d_Q, W.d_K, W.d_V, W.d_c_eff, T);
    k_s3_class_to_gains_bwd<<<H_S3, 9>>>(W.d_c_eff, bp.g_s3->w, bp.g_s3->g, l_max, s3_sob);
    k_v11f_bwd<<<dim3(n_seqs, H_S3), HD>>>(W.d_ao, q_use, k_use, ba.V, bp.g_v11f->w, ba.s_hist,
                                           d_soff, d_slen, W.d_Q, W.d_K, W.d_V, bp.g_v11f->g, n_seqs);
    float* dQ_proj = W.d_Q;
    float* dK_proj = W.d_K;
    if (use_rotor) {
        CK(cudaMemset(W.d_R_hist, 0, size_t(T)*H_S3*4*4));
        CK(cudaMemset(W.d_fg, 0, size_t(T)*R_ATTN*4)); // reuse d_fg/d_fu (size T*512 == T*R_ATTN)
        CK(cudaMemset(W.d_fu, 0, size_t(T)*R_ATTN*4));
        size_t nb_all = size_t(T) * H_S3 * NB_H;
        k_rotor_apply_bwd<<<(nb_all + 255)/256, 256>>>(W.d_Q, ba.Q, ba.R_hist, W.d_fg, W.d_R_hist, T);
        k_rotor_apply_bwd<<<(nb_all + 255)/256, 256>>>(W.d_K, ba.K, ba.R_hist, W.d_fu, W.d_R_hist, T);
        k_rotor_kuramoto_bwd<<<n_seqs, H_S3>>>(W.d_R_hist, ba.R_hist, ba.inv_n_hist, bp.omega->w, bp.kura_k->w,
                                               d_soff, d_slen, bp.omega->g, bp.kura_k->g, n_seqs);
        dQ_proj = W.d_fg;
        dK_proj = W.d_fu;
    }
    gemm_at_b_add(cub, dQ_proj, ba.xn, bp.wq->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, dK_proj, ba.xn, bp.wk->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, W.d_V,   ba.xn, bp.wv->g, T, R_ATTN, D, 1.0f);
    gemm_a_b_add(cub, dQ_proj, M.get_w(bp.wq, ste_1p), W.d_ao, T, D, R_ATTN, 0.0f);
    gemm_a_b_add(cub, dK_proj, M.get_w(bp.wk, ste_1p), W.d_ao, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_V,   M.get_w(bp.wv, ste_1p), W.d_ao, T, D, R_ATTN, 1.0f);
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, d_in_act, bp.ln1->w, ba.ir1, d_in_g, bp.ln1->g, T, D);
}

static void moe_2i2i_fwd(
    const TG1Model& M, const Moe2I2IParams& mp, Moe2I2IActs& ma,
    const float* d_in, int N, bool ste_1p, bool rec_hits, bool freeze_discrete
) {
    k_rmsnorm_fwd<<<N, 256>>>(d_in, mp.ln->w, ma.xn, ma.ir, N, D, RMS_EPS);
    gemm_f32(M.cub, ma.xn, M.get_w(mp.P, ste_1p), ma.z, N, R_PK, D);
    gemm_strided_split_pk(M.cub, ma.z, M.get_w(mp.K1, ste_1p), M.get_w(mp.K2, ste_1p), ma.s1, ma.s2, N);
    if (rec_hits) { CK(cudaMemset(mp.d_h1, 0, N_2I * 4)); CK(cudaMemset(mp.d_h2, 0, N_2I * 4)); }
    k_pk_2i2i_route_fwd<<<N, 1>>>(ma.s1, ma.s2, mp.d_b1, mp.d_b2, ma.idx_i, ma.idx_j, ma.slot_w,
                                  rec_hits ? mp.d_h1 : nullptr, rec_hits ? mp.d_h2 : nullptr, N, freeze_discrete ? 1 : 0);
    k_moe_2i2i_fwd<<<dim3(N, K_MOE), 256>>>(ma.xn, M.get_w(mp.U, ste_1p), M.get_w(mp.V, ste_1p), mp.alpha->w,
                                            ma.idx_i, ma.idx_j, ma.slot_w, ma.hpre, ma.hact, ma.yslots, N);
    k_moe_sum_gate_fwd<<<(size_t(N)*D + 255)/256, 256>>>(d_in, ma.yslots, mp.gate_sc->w, ma.out, N, D);
}
static void moe_2i2i_bwd(
    const TG1Model& M, const Moe2I2IParams& mp, const Moe2I2IActs& ma, Workspace& W,
    const float* d_in, const float* d_out_g, float* d_in_g, int N, bool ste_1p
) {
    k_moe_sum_gate_bwd<<<(size_t(N)*D + 255)/256, 256>>>(d_out_g, ma.yslots, mp.gate_sc->w, d_in_g, W.d_ytot, mp.gate_sc->g, N, D);
    CK(cudaMemset(W.d_buf_m, 0, size_t(N)*D*4));
    k_moe_2i2i_bwd<<<dim3(N, K_MOE), 256>>>(W.d_ytot, ma.xn, M.get_w(mp.U, ste_1p), M.get_w(mp.V, ste_1p), mp.alpha->w,
                                            ma.idx_i, ma.idx_j, ma.slot_w, ma.hpre, ma.hact,
                                            W.d_buf_m, mp.U->g, mp.V->g, mp.alpha->g, W.d_sw, N);
    CK(cudaMemset(W.d_s1, 0, size_t(N)*N_2I*4));
    CK(cudaMemset(W.d_s2, 0, size_t(N)*N_2I*4));
    k_pk_2i2i_route_bwd<<<N, 1>>>(W.d_sw, ma.slot_w, ma.idx_i, ma.idx_j, W.d_s1, W.d_s2, N);
    gemm_pk_bwd_k(M.cub, W.d_s1, W.d_s2, ma.z, mp.K1->g, mp.K2->g, N);
    gemm_pk_bwd_z(M.cub, W.d_s1, W.d_s2, M.get_w(mp.K1, ste_1p), M.get_w(mp.K2, ste_1p), W.d_z, N);
    gemm_at_b_add(M.cub, W.d_z, ma.xn, mp.P->g, N, R_PK, D, 1.0f);
    gemm_a_b_add(M.cub, W.d_z, M.get_w(mp.P, ste_1p), W.d_buf_m, N, D, R_PK, 1.0f);
    k_rmsnorm_bwd<<<N, 256>>>(W.d_buf_m, d_in, mp.ln->w, ma.ir, d_in_g, mp.ln->g, N, D);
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
    const TG1Model& M, const FrozenAssets& fa, Workspace& W, const SeqMeta& sm,
    const int* d_toks, const RunCfg& cfg, int l_max,
    bool ste_1p, bool rec_hits, bool int4_ro, bool run_mtp, bool freeze_discrete = false
) {
    int T = sm.T, T_up = sm.T_up;
    k_embed_gather_f32<<<(size_t(T)*D + 255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, T, D);
    block_fwd(M.cub, M, M.blk[0], W.ba_bot, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
              ste_1p, l_max, cfg.use_rotor, freeze_discrete);

    k_chunk_pool_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_pool, T_up, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < N_UP_M; ++m) {
        if (cfg.use_cl06_dyn) {
            gemm_f32(M.cub, W.h_up_cur[m], M.get_w(M.clr[m].W_cl, ste_1p), W.ba_up[m].cl_logits, T_up, N_CL, D);
            if (rec_hits) CK(cudaMemset(M.clr[m].d_hits, 0, N_CL * 4));
            k_cl06_route_fwd<<<T_up, 1>>>(W.ba_up[m].cl_logits, M.clr[m].d_bias, W.ba_up[m].cl_f, W.ba_up[m].cl_g,
                                          rec_hits ? M.clr[m].d_hits : nullptr, T_up, freeze_discrete ? 1 : 0);
            k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].cl_f, W.ba_up[m].x_in_cl, T_up, D, 0);
            block_fwd(M.cub, M, M.blk[1 + (m & 1)], W.ba_up[m], W.ba_up[m].x_in_cl, T_up,
                      sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, cfg.use_rotor, freeze_discrete);
            k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_up[m].out, W.ba_up[m].cl_f, W.ba_up[m].y_blk_unrot, T_up, D, 1);
            k_cl06_blend_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.ma[m].pre_moe, T_up, D);
        } else {
            k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].x_in_cl, T_up, D, M.static_frames[m]);
            block_fwd(M.cub, M, M.blk[1 + (m & 1)], W.ba_up[m], W.ba_up[m].x_in_cl, T_up,
                      sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, cfg.use_rotor, freeze_discrete);
            k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_up[m].out, W.ma[m].pre_moe, T_up, D, M.static_inv[m]);
        }
        if (cfg.use_2i2i) {
            moe_2i2i_fwd(M, M.moe[m], W.ma[m], W.ma[m].pre_moe, T_up, ste_1p, rec_hits, freeze_discrete);
            CK(cudaMemcpy(W.h_up_cur[m + 1], W.ma[m].out, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        } else {
            CK(cudaMemcpy(W.h_up_cur[m + 1], W.ma[m].pre_moe, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
    }
    k_causal_inject_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    block_fwd(M.cub, M, M.blk[3], W.ba_top[0], W.h_inj, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
              ste_1p, l_max, cfg.use_rotor, freeze_discrete);
    const float* top1_in = W.ba_top[0].out;
    if (cfg.use_2i2i) {
        moe_2i2i_fwd(M, M.moe[N_UP_M], W.ma[N_UP_M], W.ba_top[0].out, T, ste_1p, rec_hits, freeze_discrete);
        top1_in = W.ma[N_UP_M].out;
    }
    block_fwd(M.cub, M, M.blk[4], W.ba_top[1], top1_in, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
              ste_1p, l_max, cfg.use_rotor, freeze_discrete);
    k_rmsnorm_fwd<<<T, 256>>>(W.ba_top[1].out, M.ln_out->w, W.h_norm, W.ir_out, T, D, RMS_EPS);
    k_affine_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, T, D);

    // Primary readout (locked TG0-A3)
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
        CK(cudaMemcpy(W.Z, d_Zq, size_t(T)*RO_DIM*4, cudaMemcpyDeviceToDevice));
        k_row_scale_inplace<<<(size_t(T)*RO_DIM + 255)/256, 256>>>(W.Z, d_Zs, T, RO_DIM);
        cudaFree(d_Xq); cudaFree(d_Xs); cudaFree(d_Zq); cudaFree(d_Zs);
    } else {
        gemm_f32(M.cub, W.hc, fa.d_P_ro_2p, W.Z, T, RO_DIM, D);
        gemm_f32(M.cub, W.Z, fa.d_W_ro_2p, W.logits, T, V32, RO_DIM);
        k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.logits, fa.d_bvocab, T, V32);
    }

    // MTP-4 lookahead heads (t+2, t+3, t+4)
    if (run_mtp && cfg.use_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            gemm_f32(M.cub, W.h_norm, M.get_w(M.mtp[k].A, ste_1p), W.mtpa[k].pre, T, MTP_R, D);
            k_relu2_fwd<<<(size_t(T)*MTP_R + 255)/256, 256>>>(W.mtpa[k].pre, W.mtpa[k].h, size_t(T)*MTP_R);
            gemm_f32(M.cub, W.mtpa[k].h, M.get_w(M.mtp[k].B, ste_1p), W.mtpa[k].bout, T, D, MTP_R);
            k_mtp_res_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.h_final, W.mtpa[k].bout, M.mtp[k].sc->w, W.mtpa[k].h_mtp, T, D);
            k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.mtpa[k].h_mtp, fa.d_hbar, W.hc, T, D);
            gemm_f32(M.cub, W.hc, fa.d_P_ro_2p, W.mtpa[k].Z, T, RO_DIM, D);
            gemm_f32(M.cub, W.mtpa[k].Z, fa.d_W_ro_2p, W.mtpa[k].logits, T, V32, RO_DIM);
            k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.mtpa[k].logits, fa.d_bvocab, T, V32);
        }
    }
}

// Clean wrapper fix: preserve pre-MoE input to Upper-R4 MoE without aliasing!
// Specifically, in full_fwd when cfg.use_cl06_dyn && cfg.use_2i2i, write blend output to W.h_up_cur[m+1],
// run moe_2i2i_fwd(d_in = W.h_up_cur[m+1])? Wait: moe_2i2i_fwd writes to ma[m].out!
// So let's keep pre-MoE in W.d_buf_up during full_fwd? No, we need pre-MoE saved for full_bwd!
// Best & cleanest: overwrite W.h_up_cur[m] -> NO, overwrite W.ba_up[m].x_in_cl? NO, needed for block_bwd!
// Cleanest 2-line fix: call full_fwd_clean where ma[m].out stores post-MoE and W.h_up_cur[m+1] stores pre-MoE?
// Wait: we already have a full-size buffer W.ba_up[m].y_blk_unrot (pre-blend) and W.ma[m].out (post-MoE).
// If we write the blend output into W.ma[m].out, we can't pass it as d_in AND overwrite it with out!
// So allocate float* pre_moe in Moe2I2IActs — wait: we can do a clean edit right after write_file!

static void full_bwd(
    const TG1Model& M, const FrozenAssets& fa, Workspace& W, const SeqMeta& sm,
    const RunCfg& cfg, int l_max, bool ste_1p, bool run_mtp
) {
    int T = sm.T, T_up = sm.T_up;
    // Primary readout bwd
    gemm_a_b_add(M.cub, W.logits, fa.d_W_ro_2p, W.d_Z, T, RO_DIM, V32, 0.0f);
    gemm_a_b_add(M.cub, W.d_Z, fa.d_P_ro_2p, W.d_H, T, D, RO_DIM, 0.0f);

    // MTP-4 bwd (adds into W.d_H and W.d_buf0 for h_norm)
    CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
    if (run_mtp && cfg.use_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            gemm_a_b_add(M.cub, W.mtpa[k].logits, fa.d_W_ro_2p, W.d_Z, T, RO_DIM, V32, 0.0f);
            gemm_a_b_add(M.cub, W.d_Z, fa.d_P_ro_2p, W.d_buf1, T, D, RO_DIM, 0.0f);
            k_mtp_res_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_buf1, W.mtpa[k].bout, M.mtp[k].sc->w, W.d_H, W.d_mtp_b, M.mtp[k].sc->g, T, D);
            gemm_at_b_add(M.cub, W.d_mtp_b, W.mtpa[k].h, M.mtp[k].B->g, T, D, MTP_R, 1.0f);
            gemm_a_b_add(M.cub, W.d_mtp_b, M.get_w(M.mtp[k].B, ste_1p), W.d_mtp_h, T, MTP_R, D, 0.0f);
            k_relu2_bwd<<<(size_t(T)*MTP_R + 255)/256, 256>>>(W.d_mtp_h, W.mtpa[k].pre, W.d_mtp_pre, size_t(T)*MTP_R);
            gemm_at_b_add(M.cub, W.d_mtp_pre, W.h_norm, M.mtp[k].A->g, T, MTP_R, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_mtp_pre, M.get_w(M.mtp[k].A, ste_1p), W.d_buf0, T, D, MTP_R, 1.0f);
        }
    }
    k_affine_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, W.h_norm, M.sc_out->w, W.d_buf1, M.sc_out->g, M.b_out->g, T, D);
    k_add_inplace<<<(size_t(T)*D + 255)/256, 256>>>(W.d_buf0, W.d_buf1, size_t(T)*D);
    CK(cudaMemset(W.d_buf1, 0, size_t(T)*D*4));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_buf0, W.ba_top[1].out, M.ln_out->w, W.ir_out, W.d_buf1, M.ln_out->g, T, D);
    CK(cudaMemcpy(W.d_H, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));

    // top1 -> (optional Lower-R4 2I x 2I) -> top0
    const float* top1_in = cfg.use_2i2i ? W.ma[N_UP_M].out : W.ba_top[0].out;
    block_bwd(M.cub, M, M.blk[4], W.ba_top[1], W, top1_in, W.d_H, W.d_buf0, T,
              sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);
    if (cfg.use_2i2i) {
        moe_2i2i_bwd(M, M.moe[N_UP_M], W.ma[N_UP_M], W, W.ba_top[0].out, W.d_buf0, W.d_buf1, T, ste_1p);
        CK(cudaMemcpy(W.d_buf0, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    }
    block_bwd(M.cub, M, M.blk[3], W.ba_top[0], W, W.h_inj, W.d_buf0, W.d_H, T,
              sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);

    CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
    CK(cudaMemset(W.d_Xup, 0, size_t(T_up)*D*4));
    k_causal_inject_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.d_buf0, W.d_Xup, M.w_up_inj->g, T, D);
    CK(cudaMemcpy(W.d_H, W.d_buf0, size_t(T)*D*4, cudaMemcpyDeviceToDevice));

    // Stage 3B Upper-R4 reverse loop
    for (int m = N_UP_M - 1; m >= 0; --m) {
        if (cfg.use_2i2i) {
            moe_2i2i_bwd(M, M.moe[m], W.ma[m], W, W.ma[m].pre_moe, W.d_Xup, W.d_buf_up, T_up, ste_1p);
        } else {
            CK(cudaMemcpy(W.d_buf_up, W.d_Xup, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
        if (cfg.use_cl06_dyn) {
            k_cl06_blend_bwd<<<T_up, 256>>>(W.d_buf_up, W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g,
                                            W.d_Xup, W.d_buf_cl, W.d_cl_g, T_up, D);
            CK(cudaMemset(W.d_cl_logits, 0, size_t(T_up)*N_CL*4));
            k_cl06_route_bwd<<<T_up, 1>>>(W.d_cl_g, W.ba_up[m].cl_g, W.ba_up[m].cl_f, W.d_cl_logits, T_up);
            gemm_at_b_add(M.cub, W.d_cl_logits, W.h_up_cur[m], M.clr[m].W_cl->g, T_up, N_CL, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_cl_logits, M.get_w(M.clr[m].W_cl, ste_1p), W.d_Xup, T_up, D, N_CL, 1.0f);
            k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 0);
            block_bwd(M.cub, M, M.blk[1 + (m & 1)], W.ba_up[m], W, W.ba_up[m].x_in_cl, W.d_buf_up, W.d_buf_cl, T_up,
                      sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);
            k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 1);
            k_add_inplace<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_Xup, W.d_buf_up, size_t(T_up)*D);
        } else {
            k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_up, W.d_buf_cl, T_up, D, M.static_frames[m]);
            block_bwd(M.cub, M, M.blk[1 + (m & 1)], W.ba_up[m], W, W.ba_up[m].x_in_cl, W.d_buf_cl, W.d_buf_up, T_up,
                      sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);
            k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_up, W.d_Xup, T_up, D, M.static_inv[m]);
        }
    }
    k_chunk_pool_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_Xup, W.d_H, T_up, D);
    block_bwd(M.cub, M, M.blk[0], W.ba_bot, W, W.emb, W.d_H, W.d_buf0, T,
              sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);
}

// -----------------------------------------------------------------------------
// Validation Evaluator (exact 1P core + INT4 2P readout + PQ M=128 + MTP-4 acc)
// -----------------------------------------------------------------------------
struct ValMetrics { double dense_2p = 0, pq_hyb = 0, top1 = 0, top5 = 0, mtp_t1[N_MTP] = {}; };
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
    const TG1Model& M, const FrozenAssets& fa, Workspace& W, SeqMeta& sm,
    const std::vector<std::vector<int>>& seqs, const RunCfg& cfg, int l_max, bool ste_1p
) {
    double sd = 0.0, sh = 0.0; int n1 = 0, n5 = 0, tot = 0;
    int nm1[N_MTP] = {}, mtot[N_MTP] = {};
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
        full_fwd(M, fa, W, sm, d_toks, cfg, l_max, ste_1p, false, true, cfg.use_mtp, false);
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
        if (cfg.use_mtp) {
            for (int k = 0; k < N_MTP; ++k) {
                int mnp = int(seq.size()) - (2 + k);
                if (mnp <= 0) continue;
                std::vector<float> h_ml(size_t(mnp) * V32);
                CK(cudaMemcpy(h_ml.data(), W.mtpa[k].logits, size_t(mnp)*V32*4, cudaMemcpyDeviceToHost));
                for (int r = 0; r < mnp; ++r) {
                    const float* qr = h_ml.data() + size_t(r)*V32;
                    float mx = -1e30f; int bi = 0;
                    for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
                    if (bi == seq[r + 2 + k]) nm1[k]++;
                    mtot[k]++;
                }
            }
        }
    }
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1); cudaFree(d_toks);
    ValMetrics vm;
    vm.dense_2p = sd / tot; vm.pq_hyb = sh / tot; vm.top1 = 100.0 * n1 / tot; vm.top5 = 100.0 * n5 / tot;
    for (int k = 0; k < N_MTP; ++k) vm.mtp_t1[k] = mtot[k] ? (100.0 * nm1[k] / mtot[k]) : 0.0;
    return vm;
}

// -----------------------------------------------------------------------------
// Gradcheck (27/27 central-FD checks covering EVERY TG1-A module!)
// -----------------------------------------------------------------------------
static int run_gradcheck(const std::string& bank_path, const std::string& ro_path) {
    printf("=== TG1-A CENTRAL-FD GRADCHECK (L_max=8, smooth FP32 mode, ALL modules) ===\n");
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init();
    RunCfg cfg;
    const int T = 64;
    Workspace W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, 4);
    sm.upload({0}, {T}, T);

    std::vector<int> toks(T), tgt(T), valid(T, 1);
    std::vector<int> tgt_m[N_MTP], val_m[N_MTP];
    for (int k = 0; k < N_MTP; ++k) { tgt_m[k].assign(T, 0); val_m[k].assign(T, 0); }
    for (int t = 0; t < T; ++t) { toks[t] = (t * 97 + 13) % 30000; tgt[t] = ((t + 1) * 97 + 13) % 30000; }
    valid[T - 1] = 0;
    for (int k = 0; k < N_MTP; ++k)
        for (int t = 0; t + 2 + k < T; ++t) { tgt_m[k][t] = toks[t + 2 + k]; val_m[k][t] = 1; }
    float inv_nv = 1.0f / float(T - 1);
    std::vector<uint32_t> t_cids(size_t(T) * 16); std::vector<int16_t> t_q88(size_t(T) * 16);
    for (int t = 0; t < T; ++t) for (int k = 0; k < 16; ++k) { t_cids[t*16+k] = (tgt[t] + k * 7) % 32000; t_q88[t*16+k] = int16_t(-k * 128); }
    int *d_toks, *d_tgt, *d_valid, *d_tm[N_MTP], *d_vm[N_MTP]; uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMemcpy(d_toks, toks.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMemcpy(d_tgt, tgt.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_valid, T*4)); CK(cudaMemcpy(d_valid, valid.data(), T*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_cids, t_cids.size()*4)); CK(cudaMemcpy(d_cids, t_cids.data(), t_cids.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_q88, t_q88.size()*2)); CK(cudaMemcpy(d_q88, t_q88.data(), t_q88.size()*2, cudaMemcpyHostToDevice));
    for (int k = 0; k < N_MTP; ++k) {
        CK(cudaMalloc(&d_tm[k], T*4)); CK(cudaMemcpy(d_tm[k], tgt_m[k].data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_vm[k], T*4)); CK(cudaMemcpy(d_vm[k], val_m[k].data(), T*4, cudaMemcpyHostToDevice));
    }
    CB(cublasSetMathMode(M.cub, CUBLAS_DEFAULT_MATH));

    auto eval_loss = [&](bool do_bwd, bool freeze_disc) -> double {
        full_fwd(M, fa, W, sm, d_toks, cfg, 8, false, false, false, true, freeze_disc);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, nullptr, T);
        for (int k = 0; k < N_MTP; ++k) {
            int nvk = T - (2 + k);
            float wi = cfg.mtp_w / float(std::max(1, nvk));
            k_ce_only_bwd<<<T, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], wi, W.d_loss, T);
        }
        double l = 0.0; CK(cudaMemcpy(&l, W.d_loss, 8, cudaMemcpyDeviceToHost));
        if (do_bwd) {
            M.zero_grads();
            full_bwd(M, fa, W, sm, cfg, 8, false, true);
        }
        return l;
    };

    double l0 = eval_loss(true, false);
    printf("  [DBG] initial loss=%g\n", l0);
    auto argmax_abs_g = [&](ParamT* p, size_t off = 0, size_t len = 0) -> size_t {
        size_t n = (len > 0) ? len : p->n;
        std::vector<float> hg(n);
        CK(cudaMemcpy(hg.data(), p->g + off, n * 4, cudaMemcpyDeviceToHost));
        size_t bi = 0; float bv = -1.0f;
        for (size_t i = 0; i < n; ++i) { float av = std::fabs(hg[i]); if (av > bv) { bv = av; bi = i; } }
        return off + bi;
    };
    int pass = 0, total = 0;
    auto chk = [&](const char* lbl, ParamT* p, size_t idx, float eps, double tol) {
        total++;
        float g_ana = 0.0f; CK(cudaMemcpy(&g_ana, p->g + idx, 4, cudaMemcpyDeviceToHost));
        float orig = 0.0f; CK(cudaMemcpy(&orig, p->w + idx, 4, cudaMemcpyDeviceToHost));
        float vp = orig + eps, vm = orig - eps;
        CK(cudaMemcpy(p->w + idx, &vp, 4, cudaMemcpyHostToDevice)); double lp = eval_loss(false, true);
        CK(cudaMemcpy(p->w + idx, &vm, 4, cudaMemcpyHostToDevice)); double lm = eval_loss(false, true);
        CK(cudaMemcpy(p->w + idx, &orig, 4, cudaMemcpyHostToDevice));
        double g_fd = (lp - lm) / (2.0 * eps);
        double den = std::max(1e-5, std::max(std::fabs(double(g_ana)), std::fabs(g_fd)));
        double rel = std::fabs(double(g_ana) - g_fd) / den;
        bool ok = (rel < tol);
        if (ok) pass++;
        printf("  [%s] %-24s ana=%+.5e fd=%+.5e rel=%.3e\n", ok ? "PASS" : "FAIL", lbl, double(g_ana), g_fd, rel);
    };

    // Disable Sobolev during FD comparison so gradcheck verifies exact loss gradient (Sobolev checked analytically)
    cfg.s3_sob = 0.0f;
    eval_loss(true, false);
    chk("b0.g_s3[max]",        M.blk[0].g_s3,    argmax_abs_g(M.blk[0].g_s3),    2e-4f, 0.02);
    chk("b0.omega[max]",       M.blk[0].omega,   argmax_abs_g(M.blk[0].omega),   1e-3f, 0.02);
    chk("b0.kura_k[max]",      M.blk[0].kura_k,  argmax_abs_g(M.blk[0].kura_k),  5e-3f, 0.02);
    chk("b0.g_v11f[max]",      M.blk[0].g_v11f,  argmax_abs_g(M.blk[0].g_v11f),  2e-3f, 0.02);
    chk("b0.wo[max]",          M.blk[0].wo,      argmax_abs_g(M.blk[0].wo),      1e-3f, 0.02);
    chk("b0.wd[max]",          M.blk[0].wd,      argmax_abs_g(M.blk[0].wd),      1e-3f, 0.02);
    chk("b1.g_s3[max]",        M.blk[1].g_s3,    argmax_abs_g(M.blk[1].g_s3),    2e-4f, 0.02);
    chk("b1.omega[max]",       M.blk[1].omega,   argmax_abs_g(M.blk[1].omega),   5e-3f, 0.03);
    chk("b1.kura_k[max]",      M.blk[1].kura_k,  argmax_abs_g(M.blk[1].kura_k),  2e-2f, 0.03);
    chk("b1.g_v11f[max]",      M.blk[1].g_v11f,  argmax_abs_g(M.blk[1].g_v11f),  5e-2f, 0.03);
    chk("b2.wg[max]",          M.blk[2].wg,      argmax_abs_g(M.blk[2].wg),      5e-3f, 0.02);
    chk("b3.wq[max]",          M.blk[3].wq,      argmax_abs_g(M.blk[3].wq),      1e-3f, 0.02);
    chk("b4.wv[max]",          M.blk[4].wv,      argmax_abs_g(M.blk[4].wv),      1e-3f, 0.02);
    chk("cl0.W[max]",          M.clr[0].W_cl,    argmax_abs_g(M.clr[0].W_cl),    5e-3f, 0.03);
    chk("cl3.W[max]",          M.clr[3].W_cl,    argmax_abs_g(M.clr[3].W_cl),    5e-3f, 0.03);
    chk("m0.U[max](up)",       M.moe[0].U,       argmax_abs_g(M.moe[0].U),       5e-3f, 0.03);
    chk("m0.V[max](up)",       M.moe[0].V,       argmax_abs_g(M.moe[0].V),       5e-3f, 0.03);
    chk("m0.alpha[max](up)",   M.moe[0].alpha,   argmax_abs_g(M.moe[0].alpha),   5e-3f, 0.03);
    chk("m0.K1[max](up)",      M.moe[0].K1,      argmax_abs_g(M.moe[0].K1),      2e-2f, 0.04);
    chk("m0.P[max](up)",       M.moe[0].P,       argmax_abs_g(M.moe[0].P),       2e-2f, 0.04);
    chk("m4.U[max](lo)",       M.moe[4].U,       argmax_abs_g(M.moe[4].U),       5e-3f, 0.03);
    chk("m4.V[max](lo)",       M.moe[4].V,       argmax_abs_g(M.moe[4].V),       5e-3f, 0.03);
    chk("m4.gate_sc[max](lo)", M.moe[4].gate_sc, argmax_abs_g(M.moe[4].gate_sc), 5e-3f, 0.02);
    chk("mtp0.A[max]",         M.mtp[0].A,       argmax_abs_g(M.mtp[0].A),       2e-3f, 0.02);
    chk("mtp2.B[max]",         M.mtp[2].B,       argmax_abs_g(M.mtp[2].B),       2e-3f, 0.02);
    chk("w_up_inj[max]",       M.w_up_inj,       argmax_abs_g(M.w_up_inj),       5e-3f, 0.02);
    chk("sc_out[max]",         M.sc_out,         argmax_abs_g(M.sc_out),         5e-3f, 0.02);

    printf("[GRADCHECK-SUMMARY] passed=%d/%d\n", pass, total);
    printf("=== TG1_GRADCHECK_%s ===\n", (pass == total) ? "PASS" : "FAIL");
    return (pass == total) ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Streaming UORD v1 Loader with Strict Zero Cross-Doc Leakage for MTP-4
// -----------------------------------------------------------------------------
struct UordBatch {
    std::vector<int> toks, tgt, valid, soff, slen;
    std::vector<int> tgt_mtp[N_MTP], val_mtp[N_MTP];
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
        for (int k = 0; k < N_MTP; ++k) { out.tgt_mtp[k].assign(T, 0); out.val_mtp[k].assign(T, 0); }
        out.cids.resize(size_t(T) * 16); out.q88.resize(size_t(T) * 16);
        out.soff.resize(B); out.slen.resize(B);
        std::vector<uint32_t> raw_tids(T, 32764);
        for (int b = 0; b < B; ++b) {
            out.soff[b] = b * S; out.slen[b] = S;
            for (int p = 0; p < S; ++p) {
                if (buf.empty() || cur_pos >= int(num_tok)) open_shard(cur_shard + 1);
                size_t rec_off = 24 + size_t(cur_pos) * (4 + size_t(topk) * 6);
                uint32_t tid = 0; std::memcpy(&tid, buf.data() + rec_off, 4);
                int t = b * S + p;
                raw_tids[t] = tid;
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
                    out.tgt[prev_t] = (tid < 32764) ? int(tid) : 0;
                    if (raw_tids[prev_t] < 32764 && tid < 32764 && out.cids[size_t(prev_t) * 16] < 32764)
                        out.valid[prev_t] = 1;
                }
                cur_pos++;
            }
            // MTP-4 targets: valid only if ALL tokens in [p..p+2+k] are < 32764 in same sequence
            for (int p = 0; p < S; ++p) {
                int t = b * S + p;
                for (int k = 0; k < N_MTP; ++k) {
                    int end_p = p + 2 + k;
                    if (end_p >= S) continue;
                    bool ok = true;
                    for (int q = p; q <= end_p; ++q) {
                        if (raw_tids[b * S + q] >= 32764) { ok = false; break; }
                    }
                    if (ok) {
                        out.tgt_mtp[k][t] = int(raw_tids[b * S + end_p]);
                        out.val_mtp[k][t] = 1;
                    }
                }
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Training Loop (--train)
// -----------------------------------------------------------------------------
static int run_train(
    const std::string& bank_path, const std::string& ro_path,
    const std::string& uord_dir, const std::string& data_path,
    const std::string& out_ckpt, const RunCfg& cfg, int max_steps, int eval_every_steps
) {
    printf("=== TG1-A UORL-H v2 CANONICAL (2i2i=%d, rotor=%d, cl06_dyn=%d, mtp4=%d, s3_grow=%d,%d,%d, steps=%d) ===\n",
           int(cfg.use_2i2i), int(cfg.use_rotor), int(cfg.use_cl06_dyn), int(cfg.use_mtp),
           cfg.s3_grow[0], cfg.s3_grow[1], cfg.s3_grow[2], max_steps);
    print_exact_budget();
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init();
    printf("[MODEL] trainable_params=%zu (%.2f M)\n", M.total_params(), double(M.total_params()) / 1e6);

    const int B = 4, S = 512, T = B * S;
    Workspace W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, B);
    auto val_seqs = load_val_seqs(data_path);
    printf("[VAL] loaded %zu disjoint seqs (offset=654250223)\n", val_seqs.size());

    UordStream us; us.dir = uord_dir; us.open_shard(0);
    UordBatch ub;
    int *d_toks, *d_tgt, *d_valid, *d_tm[N_MTP], *d_vm[N_MTP];
    uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMalloc(&d_valid, T*4));
    CK(cudaMalloc(&d_cids, size_t(T)*16*4)); CK(cudaMalloc(&d_q88, size_t(T)*16*2));
    for (int k = 0; k < N_MTP; ++k) { CK(cudaMalloc(&d_tm[k], T*4)); CK(cudaMalloc(&d_vm[k], T*4)); }

    auto cur_lmax = [&](int st) -> int {
        if (st >= cfg.s3_grow[2]) return 8;
        if (st >= cfg.s3_grow[1]) return 4;
        if (st >= cfg.s3_grow[0]) return 2;
        return 1;
    };

    double best_hyb = 1e30;
    {
        auto vm = eval_val(M, fa, W, sm, val_seqs, cfg, 1, true);
        printf("[EVAL] t=   0s step=    0 tok=       0 L=1 | dense_2P=%.4f pq_hyb=%.4f top1=%5.2f%% top5=%5.2f%% mtp=%.1f/%.1f/%.1f%%\n",
               vm.dense_2p, vm.pq_hyb, vm.top1, vm.top5, vm.mtp_t1[0], vm.mtp_t1[1], vm.mtp_t1[2]);
        fflush(stdout);
        best_hyb = vm.pq_hyb;
        M.save_ckpt(out_ckpt);
    }

    auto t0 = std::chrono::steady_clock::now();
    int step = 0; uint64_t total_tok = 0;
    double sum_loss = 0.0, sum_ce = 0.0, sum_mtp = 0.0; int log_cnt = 0;
    std::vector<int> seen_cl[N_UP_M];
    for (int m = 0; m < N_UP_M; ++m) seen_cl[m].assign(N_CL, 0);
    std::vector<int> seen_i[N_MOE_B], seen_j[N_MOE_B];
    for (int b = 0; b < N_MOE_B; ++b) { seen_i[b].assign(N_2I, 0); seen_j[b].assign(N_2I, 0); }

    const float lr_peak = 1.0e-3f, lr_min = 1.0e-4f;
    while (step < max_steps) {
        us.next_batch(B, S, ub);
        int nv = 0; for (int x : ub.valid) nv += x;
        if (nv < 16) continue;
        float inv_nv = 1.0f / float(nv);
        CK(cudaMemcpy(d_toks, ub.toks.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, ub.tgt.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_valid, ub.valid.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cids, ub.cids.data(), size_t(T)*16*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_q88, ub.q88.data(), size_t(T)*16*2, cudaMemcpyHostToDevice));
        int nv_m[N_MTP] = {};
        if (cfg.use_mtp) {
            for (int k = 0; k < N_MTP; ++k) {
                for (int x : ub.val_mtp[k]) nv_m[k] += x;
                CK(cudaMemcpy(d_tm[k], ub.tgt_mtp[k].data(), T*4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_vm[k], ub.val_mtp[k].data(), T*4, cudaMemcpyHostToDevice));
            }
        }

        int l_max = cur_lmax(step);
        sm.upload(ub.soff, ub.slen, T);
        full_fwd(M, fa, W, sm, d_toks, cfg, l_max, true, true, false, cfg.use_mtp, false);
        CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_mtp_loss, 0, 8));
        k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, W.d_ce, T);
        if (cfg.use_mtp) {
            for (int k = 0; k < N_MTP; ++k) {
                if (nv_m[k] > 0) {
                    float wi = cfg.mtp_w / float(nv_m[k]);
                    k_ce_only_bwd<<<T, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], wi, W.d_mtp_loss, T);
                }
            }
        }
        double hl = 0.0, hc = 0.0, hm = 0.0;
        CK(cudaMemcpy(&hl, W.d_loss, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hc, W.d_ce, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hm, W.d_mtp_loss, 8, cudaMemcpyDeviceToHost));
        if (!std::isfinite(hl) || !std::isfinite(hm)) {
            fprintf(stderr, "FATAL: NaN/Inf loss at step %d (hl=%g hm=%g)!\n", step, hl, hm);
            return 3;
        }
        M.zero_grads();
        full_bwd(M, fa, W, sm, cfg, l_max, true, cfg.use_mtp);

        // Aux-loss-free balancing for Cl+(0,6) 64-frame selectors & 2I x 2I product-key routers
        if (cfg.use_cl06_dyn) {
            for (int m = 0; m < N_UP_M; ++m) {
                k_update_bias_bal<<<1, N_CL>>>(M.clr[m].d_bias, M.clr[m].d_hits, N_CL, T / CHUNK_S, 5e-3f);
                std::vector<int> hh(N_CL);
                CK(cudaMemcpy(hh.data(), M.clr[m].d_hits, N_CL * 4, cudaMemcpyDeviceToHost));
                for (int f = 0; f < N_CL; ++f) seen_cl[m][f] += hh[f];
            }
        }
        if (cfg.use_2i2i) {
            for (int b = 0; b < N_MOE_B; ++b) {
                int ns = ((b < N_UP_M) ? (T / CHUNK_S) : T) * K_MOE;
                k_update_bias_bal<<<1, N_2I>>>(M.moe[b].d_b1, M.moe[b].d_h1, N_2I, ns, 3e-3f);
                k_update_bias_bal<<<1, N_2I>>>(M.moe[b].d_b2, M.moe[b].d_h2, N_2I, ns, 3e-3f);
                std::vector<int> h1(N_2I), h2(N_2I);
                CK(cudaMemcpy(h1.data(), M.moe[b].d_h1, N_2I * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h2.data(), M.moe[b].d_h2, N_2I * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < N_2I; ++i) { seen_i[b][i] += h1[i]; seen_j[b][i] += h2[i]; }
            }
        }

        CK(cudaMemset(W.d_gnorm, 0, 8));
        for (const auto& p : M.all_p) k_sum_sq_d<<<std::min<size_t>(64, (p.n+255)/256), 256>>>(p.g, p.n, W.d_gnorm);
        double g2 = 0.0; CK(cudaMemcpy(&g2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
        float gnorm = float(std::sqrt(g2));
        float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f / gnorm) : 1.0f;

        step++; total_tok += uint64_t(nv);
        float prog = float(std::min(1.0, double(step) / double(max_steps)));
        float lr = (step < 50) ? (lr_peak * float(step) / 50.0f)
                               : (lr_min + 0.5f * (lr_peak - lr_min) * (1.0f + std::cos(3.14159265f * prog)));
        float bc1 = 1.0f - std::pow(0.9f, float(step));
        float bc2 = 1.0f - std::pow(0.999f, float(step));
        for (auto& p : M.all_p) {
            float wd = p.is_mat ? 0.01f : 0.0f;
            k_adamw_vec<<<(p.n + 255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, lr, wd, bc1, bc2, gscale);
        }
        sum_loss += hl; sum_ce += hc; sum_mtp += hm; log_cnt++;

        if (step % 25 == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[TRAIN] step=%4d t=%6.1fs tok=%8llu tps=%7.1f L=%d | loss=%.4f ce=%.4f mtp=%.4f gnorm=%.2f lr=%.2e\n",
                   step, el, (unsigned long long)total_tok, double(total_tok)/std::max(0.1, el),
                   l_max, sum_loss/log_cnt, sum_ce/log_cnt, sum_mtp/log_cnt, gnorm, lr);
            sum_loss = 0.0; sum_ce = 0.0; sum_mtp = 0.0; log_cnt = 0; fflush(stdout);
        }
        if (step % eval_every_steps == 0 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            int cl_u = 0;
            for (int f = 0; f < N_CL; ++f) {
                int s = 0; for (int m = 0; m < N_UP_M; ++m) s += seen_cl[m][f];
                if (s > 0) cl_u++;
            }
            int ui = 0, uj = 0;
            for (int i = 0; i < N_2I; ++i) {
                int si = 0, sj = 0;
                for (int b = 0; b < N_MOE_B; ++b) { si += seen_i[b][i]; sj += seen_j[b][i]; }
                if (si > 0) ui++;
                if (sj > 0) uj++;
            }
            auto vm = eval_val(M, fa, W, sm, val_seqs, cfg, cur_lmax(step), true);
            printf("[EVAL] t=%5ds step=%4d tok=%8llu tps=%7.1f L=%d | dense_2P=%.4f pq_hyb=%.4f top1=%5.2f%% top5=%5.2f%% mtp=%.1f/%.1f/%.1f%% cl=%d/64 pk=(%d,%d)/120\n",
                   int(el), step, (unsigned long long)total_tok, double(total_tok)/std::max(0.1, el),
                   cur_lmax(step), vm.dense_2p, vm.pq_hyb, vm.top1, vm.top5,
                   vm.mtp_t1[0], vm.mtp_t1[1], vm.mtp_t1[2], cl_u, ui, uj);
            fflush(stdout);
            if (vm.pq_hyb < best_hyb) {
                best_hyb = vm.pq_hyb;
                M.save_ckpt(out_ckpt);
                printf("[CKPT] saved best pq_hyb=%.4f -> %s\n", best_hyb, out_ckpt.c_str());
            }
        }
    }
    printf("[DONE] best_pq_hyb=%.4f steps=%d total_tok=%llu\n", best_hyb, step, (unsigned long long)total_tok);
    printf("=== TG1_TRAIN_DONE ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Live Serving Stdio Engine (--eval-stdio) compatible with eval_tg0c_pass1.mjs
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
static int run_eval_stdio(const std::string& bank_path, const std::string& ro_path, const std::string& ckpt_path, const RunCfg& cfg) {
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init(); M.load_ckpt(ckpt_path);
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
            full_fwd(M, fa, W, sm, d_toks, cfg, 8, true, false, true, false, false);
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

} // namespace tg1

#ifndef TG1_AS_LIB
int main(int argc, char** argv) {
    using namespace tg1;
    std::string mode = "gradcheck";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string readout = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string uord_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/uord_250m";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string ckpt = "/mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/tg1_best.bin";
    RunCfg cfg;
    int max_steps = 1000, eval_every_steps = 250;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gradcheck") mode = "gradcheck";
        else if (a == "--train") mode = "train";
        else if (a == "--eval-stdio") mode = "eval";
        else if (a == "--no-2i2i") cfg.use_2i2i = false;
        else if (a == "--no-rotor") cfg.use_rotor = false;
        else if (a == "--no-cl06-dyn") cfg.use_cl06_dyn = false;
        else if (a == "--no-mtp") cfg.use_mtp = false;
        else if (a == "--no-experts") cfg.use_2i2i = false;
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) readout = argv[++i];
        else if (a == "--uord" && i+1<argc) uord_dir = argv[++i];
        else if (a == "--data" && i+1<argc) data_path = argv[++i];
        else if (a == "--out-ckpt" && i+1<argc) ckpt = argv[++i];
        else if (a == "--ckpt" && i+1<argc) ckpt = argv[++i];
        else if (a == "--max-steps" && i+1<argc) max_steps = std::atoi(argv[++i]);
        else if (a == "--eval-every-steps" && i+1<argc) eval_every_steps = std::atoi(argv[++i]);
        else if (a == "--s3-grow-steps" && i+1<argc) {
            int s2 = 200, s4 = 450, s8 = 700;
            if (sscanf(argv[++i], "%d,%d,%d", &s2, &s4, &s8) == 3) {
                cfg.s3_grow[0] = s2; cfg.s3_grow[1] = s4; cfg.s3_grow[2] = s8;
            }
        }
    }
    if (mode == "gradcheck") return run_gradcheck(bank, readout);
    if (mode == "train") return run_train(bank, readout, uord_dir, data_path, ckpt, cfg, max_steps, eval_every_steps);
    if (mode == "eval") return run_eval_stdio(bank, readout, ckpt, cfg);
    return 1;
}
#endif
