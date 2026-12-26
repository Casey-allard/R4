// =============================================================================
// UOR-R4 R4-v2B Stage 2B: Pure Native Multi-Tiered Spherical Harmonic Model
//   - Law 0 Canonical (docs/ARCHITECTURE_LOCK.md), Engram OFF, ZERO FP/softmax at serve
//   - R_ATTN=1024, H_S3=16, HD=64 (16 quaternion 4-blocks/head, 4x V11-F state)
//   - S3_WIN=128 zero-atomic attention + real non-Abelian Wigner-D (D^1 + D^2 on 2I)
//   - Exact match to uor-r4-core/src/wigner_d.rs + equal-byte --wigner-null control
//   - Primary-FFN shift: 8 phys 1P blocks (512, 0x6, 512) L3-hot shared base
//   - Nested 2I(120) direct 3-matrix ReGLU UOR-ADDR Cl+(0,6) 8x8 MoE + SubLN (0.5f)
//     (4x up r=112 @ CHUNK_S=8, 4x lo r=16 @ S=1, K_MOE=2, 4 B/tile = 0.500 bpw)
//   - Shared K=65,536 INT8 canonical 8x8 codebook (4.00 MiB, VRAM-optimal no-shadow)
//   - Zero-mean [-8,+8] aux-loss-free router balancer (bstep_up=5e-3, bstep_lo=2e-3)
//   - Function-preserving 2T(24) -> 2I(120) coset warm-start (--warm-from-v2a)
//   - Bucketed cuBLAS Tensor-Core MoE fwd/bwd (zero global atomics on dXn/dW)
//   - VRAM-saving per-stage s_hist recomputation (18x smaller V11-F activation VRAM)
//   - Pure CUDA C++17 (Law 8: Zero Python tooling). Zero edits to frozen files.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_r4v2b_2i120.cu -lcublas -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/r4v2-stage2b/uor_r4v2b_2i120
// =============================================================================

#define TG1_AS_LIB
#include "uor_tg1_uorlh_v2.cu"
#undef TG1_AS_LIB

#include <cmath>
#include <iomanip>
#include <numeric>
#include <random>

namespace r4v2b {

using namespace tg1;

// -----------------------------------------------------------------------------
// Architecture Constants (Law 0, Engram OFF)
// -----------------------------------------------------------------------------
static constexpr int R4_R_ATTN    = 1024;
static constexpr int R4_H_S3      = 16;
static constexpr int R4_HD        = 64;             // 4x V11-F state vs T7/T8 HD=32
static constexpr int R4_NB_H      = R4_HD / 4;      // 16 quaternion 4-blocks/head
static constexpr int R4_S3_WIN    = 128;            // 2x local S^3 window vs T7/T8
static constexpr int R4_CHUNK_S   = 8;
static constexpr int R4_N_BLK     = 8;              // 0=bot(512), 1..2=up(0), 3..6=mid(0), 7=top(512)
static constexpr int R4_N_UP_M    = 8;              // 8 Upper-R4 Cl+(0,6) stages @ CHUNK_S=8
static constexpr int R4_N_MID_M   = 8;              // 8 token-rate Cl+(0,6) stages reusing blk[3..6]
static constexpr int R4_N_MOE_UP  = 4;              // placed after up stages 1,3,5,7
static constexpr int R4_N_MOE_LO  = 4;              // placed after mid stages 1,3,5,7 (sole interior FFN!)
static constexpr int R4_RE_UP     = 112;            // 14 * 8 (exact 8x8 tile multiple, 224 active/bank)
static constexpr int R4_RE_LO     = 16;             // 2 * 8  (exact 8x8 tile multiple, 32 active/bank x 4 = 128)
static constexpr int R4_K_MOE     = 2;              // top_k=2 distinct 2I(120) experts
static constexpr int R4_K_CB      = 65536;          // shared canonical 8x8 INT8 codebook (4.00 MiB)
static constexpr int R4_TILE_D    = 64;             // 8x8 tile
static constexpr int R4_WD_W1     = 9;              // 3x3 Spin-1 D^1
static constexpr int R4_WD_W2     = 25;             // 5x5 Spin-2 D^2
static constexpr int R4_N_2I      = 120;            // full binary icosahedral group 2I subset S^3
static constexpr float R4_RTR_SCALE = 0.125f;       // exact integer >> 3 at serve (prevents ±15..30 logit saturation)
static constexpr int R4_N_2T_LEG  = 24;             // Stage-2A 2T subgroup for warm-start
static constexpr int R4_K_CB_LEG  = 16384;          // Stage-2A codebook size for warm-start
static constexpr uint32_t MAGIC_R4V2B = 0x52343242u; // "R42B"
static constexpr uint32_t VER_R4V2B   = 1u;
static constexpr uint32_t MAGIC_R4V2_LEG = 0x52345632u; // "R4V2"

static inline int blk_s_inter(int b) { return (b == 0 || b == 7) ? 512 : 0; }
static inline const float* get_w_cached(const ParamT* p, bool ste) { return (ste && p->is_q) ? p->wq : p->w; }

// Exact Law 0 Serve Budget Printout (formula-verified, zero hand-waving)
static void print_r4v2b_budget() {
    auto r1p = [](int c) { return size_t(2) + size_t((c + 7) / 8) * 2; };
    auto m1p = [&](int r, int c) { return size_t(r) * r1p(c); };
    size_t b_blk = 0;
    for (int b = 0; b < R4_N_BLK; ++b) {
        int si = blk_s_inter(b);
        b_blk += 3 * m1p(R4_R_ATTN, D) + m1p(D, R4_R_ATTN)
               + (si > 0 ? (2 * m1p(si, D) + m1p(D, si) + 2 * D * 2) : 0)
               + D * 2                                             // ln1 (FP16/Q16)
               + size_t(R4_H_S3) * (9 + R4_WD_W1 + R4_WD_W2) * 2   // g_s3, W1, W2 (i16)
               + size_t(R4_H_S3) * 8                               // omega(3), kura_k(1)
               + size_t(R4_H_S3) * 4;                              // g_v11f
    }
    size_t b_cl = size_t(R4_N_UP_M + R4_N_MID_M) * (m1p(N_CL, D) + N_CL * 2);
    size_t b_cb = size_t(R4_K_CB) * R4_TILE_D * 1;                 // 8x8 INT8 canonical tiles
    // Byte-aligned 4 B / 8x8 tile: uint16_t tile_id + uint8_t tile_g + int8_t tile_s (0.500 bpw)
    auto uort_bytes = [&](int rows, int cols) -> size_t {
        return size_t(rows / 8) * size_t(cols / 8) * 4;
    };
    auto moe_bytes = [&](int re) -> size_t {
        return D * 2 + m1p(R4_N_2I, D)
             + 3 * uort_bytes(R4_N_2I * re, D)
             + D * 2 + size_t(R4_N_2I) * 2;
    };
    size_t b_mup = size_t(R4_N_MOE_UP) * moe_bytes(R4_RE_UP);
    size_t b_mlo = size_t(R4_N_MOE_LO) * moe_bytes(R4_RE_LO);
    size_t b_emb = 33619968ULL, b_ro = 11154688ULL, b_mtp = 1600512ULL, b_misc = 16384ULL;
    size_t tot = b_emb + b_ro + b_blk + b_cl + b_cb + b_mup + b_mlo + b_mtp + b_misc;

    // Worst-case non-cache DRAM read/token:
    // Each active 2I(120) expert reads Wg + Wu + Wd (3 * re x D) in 4B/8x8 tiles = 384 * re B
    auto exp_dram = [&](int re) -> size_t {
        return 3 * uort_bytes(re, D);
    };
    size_t dram_up = (size_t(R4_N_MOE_UP) * R4_K_MOE * exp_dram(R4_RE_UP)) / R4_CHUNK_S;
    size_t dram_lo = size_t(R4_N_MOE_LO) * R4_K_MOE * exp_dram(R4_RE_LO);
    size_t dram_pq = 33024ULL, dram_emb = 1026ULL;
    size_t dram_tot = dram_up + dram_lo + dram_pq + dram_emb;

    printf("\n--- EXACT SERVE BUDGET (LAW 0, R4-V2B STAGE-2B 2I(120) PRIMARY-FFN, ENGRAM OFF) ---\n");
    printf("  Emb 2P=%zu B (%.2f MiB) | Readout PQ+2P=%zu B (%.2f MiB)\n",
           b_emb, double(b_emb)/1048576.0, b_ro, double(b_ro)/1048576.0);
    printf("  8 phys 1P blk (R_ATTN=1024 HD=64 S_INTER=512,0x6,512 + Wigner-D)=%zu B (%.2f MiB)\n",
           b_blk, double(b_blk)/1048576.0);
    printf("  16 Cl+(0,6) rtr=%zu B | Shared K=%d INT8 Codebook=%zu B (%.2f MiB)\n",
           b_cl, R4_K_CB, b_cb, double(b_cb)/1048576.0);
    printf("  4x up 2I(120) UOR-ADDR MoE(r=%d,K=%d,0.50bpw)=%zu B (%.2f MiB) | %dx lo 2I(120) UOR-ADDR MoE(r=%d,K=%d)=%zu B (%.2f MiB)\n",
           R4_RE_UP, R4_K_MOE, b_mup, double(b_mup)/1048576.0, R4_N_MOE_LO, R4_RE_LO, R4_K_MOE, b_mlo, double(b_mlo)/1048576.0);
    printf("  MTP-4=%zu B | misc=%zu B\n", b_mtp, b_misc);
    printf("  Total serve package=%zu B (%.2f MiB, %.3f GiB << 1.000 GiB)\n",
           tot, double(tot)/1048576.0, double(tot)/1073741824.0);
    printf("  DRAM/tok (UOR-ADDR 4B/tile, worst-case): up_S8=%zu + lo=%zu + PQ=%zu + emb=%zu = %zu B (%.2f KiB/tok <= 128.00 KiB)\n",
           dram_up, dram_lo, dram_pq, dram_emb, dram_tot, double(dram_tot)/1024.0);
}

// -----------------------------------------------------------------------------
// Constant Memory: 2I Relative Index, Class, Wigner-D D^1 & D^2 (FP32 + Q15)
// -----------------------------------------------------------------------------
__constant__ uint8_t c_2i_rel_idx[120][120];
__constant__ uint8_t c_2i_class[120];
__constant__ uint8_t c_wd_perm[120];
__constant__ float   c_wd_d1[120][9];
__constant__ float   c_wd_d2[120][25];
static int32_t* d_wd_d1_q15 = nullptr;
static int32_t* d_wd_d2_q15 = nullptr;

static uint8_t h_2i_rel_idx[120][120];
static uint8_t h_2i_class[120];
static uint8_t h_wd_perm[120];
static int32_t h_wd_d1_q15[120][9];
static int32_t h_wd_d2_q15[120][25];

// Exact 120-element 2I quaternion algebra + Wigner-D D^1/D^2 matching wigner_d.rs
static void quat_mul_d(const double a[4], const double b[4], double out[4]) {
    out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

static void init_wigner_d_tables(const std::string& bin_path, bool wigner_null) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open s3_2i_tables.bin: " + bin_path);
    int8_t za[120][4], zb[120][4];
    uint8_t coset[30][4], rel_cls[120][120];
    ifs.read(reinterpret_cast<char*>(za), sizeof(za));
    ifs.read(reinterpret_cast<char*>(zb), sizeof(zb));
    ifs.read(reinterpret_cast<char*>(coset), sizeof(coset));
    ifs.read(reinterpret_cast<char*>(rel_cls), sizeof(rel_cls));

    const double phi = 0.5 * (1.0 + std::sqrt(5.0));
    double q[120][4];
    for (int g = 0; g < 120; ++g) {
        for (int c = 0; c < 4; ++c) q[g][c] = 0.5 * (double(za[g][c]) + double(zb[g][c]) * phi);
        double n2 = q[g][0]*q[g][0] + q[g][1]*q[g][1] + q[g][2]*q[g][2] + q[g][3]*q[g][3];
        if (std::fabs(n2 - 1.0) > 1e-6) throw std::runtime_error("2I vertex not unit norm");
    }
    // Find identity index
    int id_idx = -1;
    for (int g = 0; g < 120; ++g) {
        if (std::fabs(q[g][0] - 1.0) < 1e-6 && std::fabs(q[g][1]) < 1e-6 &&
            std::fabs(q[g][2]) < 1e-6 && std::fabs(q[g][3]) < 1e-6) id_idx = g;
    }
    if (id_idx < 0) throw std::runtime_error("2I identity not found");

    // Exact rel_idx_lut[iq][ik] = idx(q^-1 * k)
    for (int iq = 0; iq < 120; ++iq) {
        double qi[4] = {q[iq][0], -q[iq][1], -q[iq][2], -q[iq][3]};
        for (int ik = 0; ik < 120; ++ik) {
            double p[4]; quat_mul_d(qi, q[ik], p);
            int best = 0; double bd = 1e30;
            for (int g = 0; g < 120; ++g) {
                double d2 = 0.0;
                for (int c = 0; c < 4; ++c) { double e = p[c] - q[g][c]; d2 += e*e; }
                if (d2 < bd) { bd = d2; best = g; }
            }
            if (bd > 1e-8) throw std::runtime_error("2I group closure error");
            h_2i_rel_idx[iq][ik] = uint8_t(best);
        }
    }
    // Class of each group element = rel_cls[id_idx][g]
    for (int g = 0; g < 120; ++g) h_2i_class[g] = rel_cls[id_idx][g];

    // Strict alignment check: 14,400 / 14,400 pairs!
    int align_bad = 0;
    for (int iq = 0; iq < 120; ++iq) {
        for (int ik = 0; ik < 120; ++ik) {
            if (h_2i_class[h_2i_rel_idx[iq][ik]] != rel_cls[iq][ik]) align_bad++;
        }
    }
    if (align_bad != 0) throw std::runtime_error("rel_idx_lut vs rel_class alignment failed");
    printf("[WIGNER-D] rel_idx_lut vs c_2i_rel alignment: %d/14400 exact (id=%d, null=%d)\n",
           14400 - align_bad, id_idx, int(wigner_null));

    // Exact orthonormal basis Sym_0^2(R^3) matching uor-r4-core/src/wigner_d.rs verbatim
    const double s2 = 1.0 / std::sqrt(2.0);
    const double s6 = 1.0 / std::sqrt(6.0);
    const double E[5][3][3] = {
        {{0, s2, 0}, {s2, 0, 0}, {0, 0, 0}},
        {{0, 0, 0}, {0, 0, s2}, {0, s2, 0}},
        {{-s6, 0, 0}, {0, -s6, 0}, {0, 0, 2.0*s6}},
        {{0, 0, s2}, {0, 0, 0}, {s2, 0, 0}},
        {{s2, 0, 0}, {0, -s2, 0}, {0, 0, 0}}
    };
    float d1_f[120][9], d2_f[120][25];
    for (int g = 0; g < 120; ++g) {
        double w = q[g][0], x = q[g][1], y = q[g][2], z = q[g][3];
        double R[3][3] = {
            {1.0 - 2.0*(y*y + z*z), 2.0*(x*y - w*z),       2.0*(x*z + w*y)},
            {2.0*(x*y + w*z),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z - w*x)},
            {2.0*(x*z - w*y),       2.0*(y*z + w*x),       1.0 - 2.0*(x*x + y*y)}
        };
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
            d1_f[g][a*3 + b] = float(R[a][b]);
            long long qv = std::llround(R[a][b] * 32768.0);
            if (qv > 32768) qv = 32768; if (qv < -32768) qv = -32768;
            h_wd_d1_q15[g][a*3 + b] = int32_t(qv);
        }
        for (int b = 0; b < 5; ++b) {
            double tmp[3][3] = {}, conj[3][3] = {};
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k) tmp[i][j] += R[i][k] * E[b][k][j];
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k) conj[i][j] += tmp[i][k] * R[j][k];
            for (int a = 0; a < 5; ++a) {
                double tr = 0.0;
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) tr += E[a][i][j] * conj[i][j];
                d2_f[g][a*5 + b] = float(tr);
                long long qv = std::llround(tr * 32768.0);
                if (qv > 32768) qv = 32768; if (qv < -32768) qv = -32768;
                h_wd_d2_q15[g][a*5 + b] = int32_t(qv);
            }
        }
    }
    // Equal-byte null mode permutation (PermutedGroup matching wigner_d.rs)
    for (int g = 0; g < 120; ++g) h_wd_perm[g] = uint8_t(g);
    if (wigner_null) {
        uint64_t seed = 0x5749474E45524431ULL;
        for (int i = 119; i >= 1; --i) {
            seed = splitmix64(seed);
            int j = int(seed % uint64_t(i + 1));
            std::swap(h_wd_perm[i], h_wd_perm[j]);
        }
    }
    CK(cudaMemcpyToSymbol(c_2i_rel_idx, h_2i_rel_idx, sizeof(h_2i_rel_idx)));
    CK(cudaMemcpyToSymbol(c_2i_class,   h_2i_class,   sizeof(h_2i_class)));
    CK(cudaMemcpyToSymbol(c_wd_perm,    h_wd_perm,    sizeof(h_wd_perm)));
    CK(cudaMemcpyToSymbol(c_wd_d1,      d1_f,         sizeof(d1_f)));
    CK(cudaMemcpyToSymbol(c_wd_d2,      d2_f,         sizeof(d2_f)));
    if (!d_wd_d1_q15) CK(cudaMalloc(&d_wd_d1_q15, sizeof(h_wd_d1_q15)));
    if (!d_wd_d2_q15) CK(cudaMalloc(&d_wd_d2_q15, sizeof(h_wd_d2_q15)));
    CK(cudaMemcpy(d_wd_d1_q15, h_wd_d1_q15, sizeof(h_wd_d1_q15), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wd_d2_q15, h_wd_d2_q15, sizeof(h_wd_d2_q15), cudaMemcpyHostToDevice));
}

// -----------------------------------------------------------------------------
// Wigner-D Contraction Kernels (FP32 training + pure-INT Q10 serve parity)
// -----------------------------------------------------------------------------
__global__ void k_r4v1_wigner_contract_fwd(
    const float* g_s3, const float* w1, const float* w2,
    float* T_s3, int l_max, int zero_wigner
) {
    int h = blockIdx.x, g = threadIdx.x;
    if (h >= R4_H_S3 || g >= 120) return;
    int cls = int(c_2i_class[g]);
    float s = 0.0f;
    for (int l = 0; l <= l_max; ++l) s += g_s3[h * 9 + l] * c_chi_s3[l][cls];
    if (!zero_wigner) {
        int ge = int(c_wd_perm[g]);
        float d1 = 0.0f, d2 = 0.0f;
        const float* hw1 = w1 + h * R4_WD_W1;
        const float* hw2 = w2 + h * R4_WD_W2;
        #pragma unroll
        for (int k = 0; k < R4_WD_W1; ++k) d1 += hw1[k] * c_wd_d1[ge][k];
        #pragma unroll
        for (int k = 0; k < R4_WD_W2; ++k) d2 += hw2[k] * c_wd_d2[ge][k];
        s += (1.0f / 5.0f) * d1 + (1.0f / 17.0f) * d2;
    }
    T_s3[h * 120 + g] = s;
}

__global__ void k_r4v1_wigner_contract_bwd(
    const float* d_T_s3, const float* g_s3, const float* w1, const float* w2,
    float* d_g_s3, float* d_w1, float* d_w2, int l_max, float lam_sob, int zero_wigner
) {
    // grid = R4_H_S3, block = 64 (zero atomics!)
    int h = blockIdx.x, tid = threadIdx.x;
    if (h >= R4_H_S3) return;
    const float* dT = d_T_s3 + h * 120;
    __shared__ float s_dcls[9];
    if (tid < 9) {
        float acc = 0.0f;
        for (int g = 0; g < 120; ++g) if (int(c_2i_class[g]) == tid) acc += dT[g];
        s_dcls[tid] = acc;
    }
    __syncthreads();
    if (tid < 9 && tid <= l_max) {
        float s = 0.0f;
        for (int m = 0; m < 9; ++m) s += s_dcls[m] * c_chi_s3[tid][m];
        if (lam_sob > 0.0f) s += lam_sob * float(tid * (tid + 1)) * g_s3[h * 9 + tid];
        d_g_s3[h * 9 + tid] += s;
    } else if (!zero_wigner && tid >= 16 && tid < 16 + R4_WD_W1) {
        int k = tid - 16;
        float s = 0.0f;
        for (int g = 0; g < 120; ++g) s += dT[g] * c_wd_d1[c_wd_perm[g]][k];
        s *= (1.0f / 5.0f);
        if (lam_sob > 0.0f) s += lam_sob * 2.0f * w1[h * R4_WD_W1 + k];
        d_w1[h * R4_WD_W1 + k] += s;
    } else if (!zero_wigner && tid >= 32 && tid < 32 + R4_WD_W2) {
        int k = tid - 32;
        float s = 0.0f;
        for (int g = 0; g < 120; ++g) s += dT[g] * c_wd_d2[c_wd_perm[g]][k];
        s *= (1.0f / 17.0f);
        if (lam_sob > 0.0f) s += lam_sob * 6.0f * w2[h * R4_WD_W2 + k];
        d_w2[h * R4_WD_W2 + k] += s;
    }
}

// Pure-integer (0 FP) Wigner-D Q10 contraction matching wigner_d.rs verbatim
__device__ __forceinline__ int64_t r4_round_shift_sym_i64(int64_t val, int shift) {
    int64_t half = int64_t(1) << (shift - 1);
    return (val >= 0) ? ((val + half) >> shift) : (-((-val + half) >> shift));
}
__global__ void k_r4v1_wigner_contract_q10_int(
    const int16_t* class_q10, const int16_t* w1_q12, const int16_t* w2_q12,
    const int32_t* d1_q15, const int32_t* d2_q15, int16_t* out_q10
) {
    int h = blockIdx.x, g = threadIdx.x;
    if (h >= R4_H_S3 || g >= 120) return;
    int64_t base = int64_t(class_q10[h * 9 + int(c_2i_class[g])]);
    int ge = int(c_wd_perm[g]);
    int64_t delta_q27 = 0;
    const int16_t* hw1 = w1_q12 + h * R4_WD_W1;
    const int16_t* hw2 = w2_q12 + h * R4_WD_W2;
    #pragma unroll
    for (int k = 0; k < R4_WD_W1; ++k) delta_q27 += int64_t(hw1[k]) * int64_t(d1_q15[ge * 9 + k]);
    #pragma unroll
    for (int k = 0; k < R4_WD_W2; ++k) delta_q27 += int64_t(hw2[k]) * int64_t(d2_q15[ge * 25 + k]);
    int64_t dq10 = r4_round_shift_sym_i64(delta_q27, 17);
    int64_t tot = base + dq10;
    if (tot > 32767) tot = 32767; if (tot < -32767) tot = -32767;
    out_q10[h * 120 + g] = int16_t(tot);
}

// -----------------------------------------------------------------------------
// Spill-Free R_ATTN=1024, HD=64, NB_H=16, S3_WIN=128 Kernels
// -----------------------------------------------------------------------------
__global__ void k_r4v1_rotor_apply_fwd(const float* X, const float* R_hist, float* Y, int T) {
    constexpr int nb_tot = R4_H_S3 * R4_NB_H;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * nb_tot) return;
    int t = int(i / nb_tot), hb = int(i % nb_tot), h = hb / R4_NB_H;
    size_t ro = (size_t(t) * R4_H_S3 + h) * 4;
    float4 R = make_float4(R_hist[ro+0], R_hist[ro+1], R_hist[ro+2], R_hist[ro+3]);
    const float* x4 = X + i * 4;
    float4 o = qmul(R, make_float4(x4[0], x4[1], x4[2], x4[3]));
    float* y4 = Y + i * 4;
    y4[0] = o.x; y4[1] = o.y; y4[2] = o.z; y4[3] = o.w;
}
__global__ void k_r4v1_rotor_apply_bwd(
    const float* dY, const float* X, const float* R_hist, float* dX, float* dR_hist, int T
) {
    constexpr int nb_tot = R4_H_S3 * R4_NB_H;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * nb_tot) return;
    int t = int(i / nb_tot), hb = int(i % nb_tot), h = hb / R4_NB_H;
    size_t ro = (size_t(t) * R4_H_S3 + h) * 4;
    float4 R = make_float4(R_hist[ro+0], R_hist[ro+1], R_hist[ro+2], R_hist[ro+3]);
    const float* x4 = X + i * 4;
    const float* dy4 = dY + i * 4;
    float4 dy = make_float4(dy4[0], dy4[1], dy4[2], dy4[3]);
    float4 x  = make_float4(x4[0], x4[1], x4[2], x4[3]);
    float4 dx = qmul(qconj(R), dy);
    float4 dr = qmul(dy, qconj(x));
    float* dx4 = dX + i * 4;
    dx4[0] += dx.x; dx4[1] += dx.y; dx4[2] += dx.z; dx4[3] += dx.w;
    atomicAdd(&dR_hist[ro+0], dr.x);
    atomicAdd(&dR_hist[ro+1], dr.y);
    atomicAdd(&dR_hist[ro+2], dr.z);
    atomicAdd(&dR_hist[ro+3], dr.w);
}

// S^3 120-entry Wigner-D Attention Forward (grid=(T, H_S3), block=128)
__global__ void k_r4v1_s3_fwd(
    const uint8_t* qi, const float* qg, const uint8_t* ki, const float* kg,
    const float* V, const float* T_s3, const int* seq_id, float* out,
    float* save_s, float* save_w, float* save_sum, int T
) {
    int t = blockIdx.x, h = blockIdx.y;
    if (t >= T || h >= R4_H_S3) return;
    int sid = seq_id[t];
    int j0 = (t >= R4_S3_WIN - 1) ? (t - R4_S3_WIN + 1) : 0;
    int len = t - j0 + 1;
    int tid = threadIdx.x;
    const float* Th = T_s3 + h * 120;
    const uint8_t* qb = qi + (size_t(t) * R4_H_S3 + h) * R4_NB_H;
    const float* qgb  = qg + (size_t(t) * R4_H_S3 + h) * R4_NB_H;

    __shared__ float ss[R4_S3_WIN];
    __shared__ float sa[R4_S3_WIN];
    __shared__ float sr[R4_S3_WIN];
    float sv = 0.0f, av = 0.0f;
    if (tid < len) {
        int j = j0 + tid;
        if (seq_id[j] == sid) {
            const uint8_t* kb = ki + (size_t(j) * R4_H_S3 + h) * R4_NB_H;
            const float* kgb  = kg + (size_t(j) * R4_H_S3 + h) * R4_NB_H;
            float s = 0.0f;
            for (int b = 0; b < R4_NB_H; ++b)
                s += qgb[b] * kgb[b] * Th[c_2i_rel_idx[qb[b]][kb[b]]];
            sv = s;
            float sp = (s > 0.0f) ? s : 0.0f;
            av = sp * sp;
        }
    }
    ss[tid] = sv; sa[tid] = av; sr[tid] = av;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) sr[tid] += sr[tid + st];
        __syncthreads();
    }
    float sum_a = sr[0], inv = 1.0f / (sum_a + 1e-2f);
    if (tid == 0 && save_sum) save_sum[size_t(t) * R4_H_S3 + h] = sum_a;
    if (tid < len && save_s && save_w) {
        size_t o = (size_t(t) * R4_H_S3 + h) * R4_S3_WIN + tid;
        save_s[o] = ss[tid];
        save_w[o] = sa[tid] * inv;
    }
    if (tid < R4_HD) {
        float acc = 0.0f;
        int col = h * R4_HD + tid;
        for (int i = 0; i < len; ++i) {
            float w = sa[i] * inv;
            if (w > 0.0f) acc += w * V[size_t(j0 + i) * R4_R_ATTN + col];
        }
        out[size_t(t) * R4_R_ATTN + col] = acc;
    }
}

// S^3 120-entry Wigner-D Attention Backward Q & d_T_s3 (grid=(T, H_S3), block=128)
__global__ void k_r4v1_s3_bwd_q(
    const float* d_out, const float* Q, const float* V,
    const uint8_t* qi, const float* qg, const uint8_t* ki, const float* kg,
    const float* T_s3, const float* save_s, const float* save_w, const float* save_sum,
    const int* seq_id, float* dQ, float* d_T_s3, float* d_s3_ds, int T
) {
    int t = blockIdx.x, h = blockIdx.y;
    if (t >= T || h >= R4_H_S3) return;
    int sid = seq_id[t];
    int j0 = (t >= R4_S3_WIN - 1) ? (t - R4_S3_WIN + 1) : 0;
    int len = t - j0 + 1;
    int tid = threadIdx.x;
    const float* Th = T_s3 + h * 120;
    const uint8_t* qb = qi + (size_t(t) * R4_H_S3 + h) * R4_NB_H;
    const float* qgb  = qg + (size_t(t) * R4_H_S3 + h) * R4_NB_H;
    float inv = 1.0f / (save_sum[size_t(t) * R4_H_S3 + h] + 1e-2f);

    __shared__ float sd_out[R4_HD];
    __shared__ float sdw[R4_S3_WIN];
    __shared__ float sdot[R4_S3_WIN];
    __shared__ float s_dT[120];
    __shared__ float s_dqg[R4_NB_H];

    if (tid < R4_HD) sd_out[tid] = d_out[size_t(t) * R4_R_ATTN + h * R4_HD + tid];
    if (tid < 120) s_dT[tid] = 0.0f;
    if (tid < R4_NB_H) s_dqg[tid] = 0.0f;
    __syncthreads();

    float dw_v = 0.0f, w_v = 0.0f;
    if (tid < len) {
        int j = j0 + tid;
        w_v = save_w[(size_t(t) * R4_H_S3 + h) * R4_S3_WIN + tid];
        if (seq_id[j] == sid) {
            int col0 = h * R4_HD;
            float dot = 0.0f;
            for (int d = 0; d < R4_HD; ++d) dot += sd_out[d] * V[size_t(j) * R4_R_ATTN + col0 + d];
            dw_v = dot;
        }
    }
    sdw[tid] = dw_v; sdot[tid] = w_v * dw_v;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) sdot[tid] += sdot[tid + st];
        __syncthreads();
    }
    float w_dot_dw = sdot[0];
    float ds = 0.0f;
    if (tid < len) {
        int j = j0 + tid;
        if (seq_id[j] == sid) {
            float sv = save_s[(size_t(t) * R4_H_S3 + h) * R4_S3_WIN + tid];
            if (sv > 0.0f) {
                ds = 2.0f * sv * (sdw[tid] - w_dot_dw) * inv;
                const uint8_t* kb = ki + (size_t(j) * R4_H_S3 + h) * R4_NB_H;
                const float* kgb  = kg + (size_t(j) * R4_H_S3 + h) * R4_NB_H;
                for (int b = 0; b < R4_NB_H; ++b) {
                    uint8_t rel = c_2i_rel_idx[qb[b]][kb[b]];
                    atomicAdd(&s_dT[rel], ds * qgb[b] * kgb[b]);
                    atomicAdd(&s_dqg[b],  ds * kgb[b] * Th[rel]);
                }
            }
        }
    }
    if (tid < R4_S3_WIN) d_s3_ds[(size_t(t) * R4_H_S3 + h) * R4_S3_WIN + tid] = ds;
    __syncthreads();
    if (tid < 120) {
        float v = s_dT[tid];
        if (v != 0.0f) atomicAdd(&d_T_s3[h * 120 + tid], v);
    }
    if (tid < R4_NB_H) {
        float r = qgb[tid];
        if (s_dqg[tid] != 0.0f && r > 1e-8f) {
            float irq = s_dqg[tid] / r;
            const float* q4 = Q + (size_t(t) * R4_H_S3 + h) * R4_HD + tid * 4;
            float* dq4 = dQ + (size_t(t) * R4_H_S3 + h) * R4_HD + tid * 4;
            for (int c = 0; c < 4; ++c) dq4[c] += q4[c] * irq;
        }
    }
}

// S^3 120-entry Wigner-D Attention Backward K & V (ZERO global atomics, grid=(T, H_S3), block=64)
__global__ void k_r4v1_s3_bwd_kv(
    const float* d_out, const float* K, const uint8_t* qi, const float* qg,
    const uint8_t* ki, const float* kg, const float* T_s3,
    const float* save_w, const float* d_s3_ds, const int* seq_id,
    float* dK, float* dV, int T
) {
    int j = blockIdx.x, h = blockIdx.y;
    if (j >= T || h >= R4_H_S3) return;
    int tid = threadIdx.x; // 0..63 (exact HD=64)
    int sid = seq_id[j];
    int t_end = j + R4_S3_WIN;
    if (t_end > T) t_end = T;
    const float* Th = T_s3 + h * 120;
    const uint8_t* kb = ki + (size_t(j) * R4_H_S3 + h) * R4_NB_H;
    const float* kgb  = kg + (size_t(j) * R4_H_S3 + h) * R4_NB_H;

    __shared__ float s_dkg[R4_NB_H];
    if (tid < R4_NB_H) s_dkg[tid] = 0.0f;
    __syncthreads();

    float dv_acc = 0.0f;
    int col = h * R4_HD + tid;
    for (int t = j; t < t_end; ++t) {
        if (seq_id[t] != sid) continue;
        int j0 = (t >= R4_S3_WIN - 1) ? (t - R4_S3_WIN + 1) : 0;
        int off = j - j0;
        size_t wo = (size_t(t) * R4_H_S3 + h) * R4_S3_WIN + off;
        float w = save_w[wo];
        if (w != 0.0f) dv_acc += w * d_out[size_t(t) * R4_R_ATTN + col];
    }
    dV[size_t(j) * R4_R_ATTN + col] += dv_acc;

    // Parallelize dK over tid -> future queries t (stride 64 = 2 iters)
    for (int dq = tid; dq < (t_end - j); dq += 64) {
        int t = j + dq;
        if (seq_id[t] != sid) continue;
        int j0 = (t >= R4_S3_WIN - 1) ? (t - R4_S3_WIN + 1) : 0;
        int off = j - j0;
        float ds = d_s3_ds[(size_t(t) * R4_H_S3 + h) * R4_S3_WIN + off];
        if (ds == 0.0f) continue;
        const uint8_t* qb = qi + (size_t(t) * R4_H_S3 + h) * R4_NB_H;
        const float* qgb  = qg + (size_t(t) * R4_H_S3 + h) * R4_NB_H;
        for (int b = 0; b < R4_NB_H; ++b)
            atomicAdd(&s_dkg[b], ds * qgb[b] * Th[c_2i_rel_idx[qb[b]][kb[b]]]);
    }
    __syncthreads();
    if (tid < R4_NB_H) {
        float r = kgb[tid];
        if (s_dkg[tid] != 0.0f && r > 1e-8f) {
            float irk = s_dkg[tid] / r;
            const float* k4 = K + (size_t(j) * R4_H_S3 + h) * R4_HD + tid * 4;
            float* dk4 = dK + (size_t(j) * R4_H_S3 + h) * R4_HD + tid * 4;
            for (int c = 0; c < 4; ++c) dk4[c] += k4[c] * irk;
        }
    }
}

// -----------------------------------------------------------------------------
// Shared-Memory V11-F 64x64 Delta-Rule Associative Memory (0 spills, 0 atomics!)
// -----------------------------------------------------------------------------
__global__ void k_r4v1_v11f_fwd(
    const float* Q, const float* K, const float* V, const float* g_raw,
    const int* seq_off, const int* seq_len, float* out, __half* s_hist, int n_seqs
) {
    int s = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (s >= n_seqs || h >= R4_H_S3 || i >= R4_HD) return;
    int off = seq_off[s], len = seq_len[s];
    float sg = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, g_raw[h]))));
    float gamma = 0.85f + 0.145f * sg;

    __shared__ float st[R4_HD][R4_HD + 1];
    __shared__ float s_k[R4_HD], s_q[R4_HD], s_kn[R4_HD], s_qn[R4_HD];
    for (int j = 0; j < R4_HD; ++j) st[i][j] = 0.0f;
    __syncthreads();

    for (int p = 0; p < len; ++p) {
        int t = off + p;
        float ki = K[size_t(t) * R4_R_ATTN + h * R4_HD + i];
        float qi = Q[size_t(t) * R4_R_ATTN + h * R4_HD + i];
        float vi = V[size_t(t) * R4_R_ATTN + h * R4_HD + i];
        s_kn[i] = ki * ki; s_qn[i] = qi * qi;
        __syncthreads();
        for (int r = 32; r > 0; r >>= 1) {
            if (i < r) { s_kn[i] += s_kn[i + r]; s_qn[i] += s_qn[i + r]; }
            __syncthreads();
        }
        float kinv = rsqrtf(s_kn[0] + 1e-4f), qinv = rsqrtf(s_qn[0] + 1e-4f);
        s_k[i] = ki * kinv; s_q[i] = qi * qinv;
        __syncthreads();
        float pred = 0.0f;
        for (int j = 0; j < R4_HD; ++j) pred += st[i][j] * s_k[j];
        float err = vi - pred, z = fabsf(err), z3 = z * z * z;
        float m_i = (0.5f * z3 / (1.0f + z3)) * err;
        float y = 0.0f;
        for (int j = 0; j < R4_HD; ++j) {
            float ns = gamma * st[i][j] + m_i * s_k[j];
            st[i][j] = ns;
            y += ns * s_q[j];
        }
        if (out) out[size_t(t) * R4_R_ATTN + h * R4_HD + i] = y;
        if (s_hist) {
            __syncthreads();
            size_t base_t = (size_t(t) * R4_H_S3 + h) * (R4_HD * R4_HD);
            for (int r = 0; r < R4_HD; ++r)
                s_hist[base_t + r * R4_HD + i] = __float2half(st[r][i]);
        }
        __syncthreads();
    }
}

__global__ void k_r4v1_v11f_bwd(
    const float* d_out, const float* Q, const float* K, const float* V,
    const float* g_raw, const __half* s_hist, const int* seq_off, const int* seq_len,
    float* dQ, float* dK, float* dV, float* d_g_raw, int n_seqs
) {
    int s = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (s >= n_seqs || h >= R4_H_S3 || i >= R4_HD) return;
    int off = seq_off[s], len = seq_len[s];
    float sg = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, g_raw[h]))));
    float gamma = 0.85f + 0.145f * sg, dg_draw = 0.145f * sg * (1.0f - sg);

    __shared__ float dS[R4_HD][R4_HD + 1];
    __shared__ __half s_st_h[R4_HD][R4_HD + 2];
    __shared__ __half s_sp_h[R4_HD][R4_HD + 2];
    __shared__ float s_k[R4_HD], s_q[R4_HD], s_kn[R4_HD], s_qn[R4_HD];
    __shared__ float s_dy[R4_HD], s_mi[R4_HD], s_derr[R4_HD];
    __shared__ float sdqh[R4_HD], sdkh[R4_HD], s_dgam[R4_HD];
    for (int j = 0; j < R4_HD; ++j) dS[i][j] = 0.0f;
    float dgam = 0.0f;
    __syncthreads();

    for (int p = len - 1; p >= 0; --p) {
        int t = off + p;
        size_t base_t = (size_t(t) * R4_H_S3 + h) * (R4_HD * R4_HD);
        size_t base_p = (size_t(t - 1) * R4_H_S3 + h) * (R4_HD * R4_HD);
        // 100% coalesced load of s_hist[t] and s_hist[t-1]
        for (int r = 0; r < R4_HD; ++r) {
            s_st_h[r][i] = s_hist[base_t + r * R4_HD + i];
            s_sp_h[r][i] = (p > 0) ? s_hist[base_p + r * R4_HD + i] : __float2half(0.0f);
        }
        float ki = K[size_t(t) * R4_R_ATTN + h * R4_HD + i];
        float qi = Q[size_t(t) * R4_R_ATTN + h * R4_HD + i];
        float vi = V[size_t(t) * R4_R_ATTN + h * R4_HD + i];
        float dy_i = d_out[size_t(t) * R4_R_ATTN + h * R4_HD + i];
        s_kn[i] = ki * ki; s_qn[i] = qi * qi;
        __syncthreads();
        for (int r = 32; r > 0; r >>= 1) {
            if (i < r) { s_kn[i] += s_kn[i + r]; s_qn[i] += s_qn[i + r]; }
            __syncthreads();
        }
        float kinv = rsqrtf(s_kn[0] + 1e-4f), qinv = rsqrtf(s_qn[0] + 1e-4f);
        s_k[i] = ki * kinv; s_q[i] = qi * qinv;
        __syncthreads();

        // Row i pass (ZERO atomics!)
        float pred = 0.0f;
        for (int j = 0; j < R4_HD; ++j) {
            dS[i][j] += dy_i * s_q[j];
            pred += __half2float(s_sp_h[i][j]) * s_k[j];
        }
        float err = vi - pred, z = fabsf(err), z2 = z * z, z3 = z2 * z, den = 1.0f + z3;
        float beta = 0.5f * z3 / den;
        float dbe = ((err >= 0.0f) ? 1.0f : -1.0f) * 1.5f * z2 / (den * den);
        float m_i = beta * err, dme = beta + err * dbe;
        float d_mi = 0.0f;
        for (int j = 0; j < R4_HD; ++j) {
            dgam += dS[i][j] * __half2float(s_sp_h[i][j]);
            d_mi += dS[i][j] * s_k[j];
        }
        float d_err = d_mi * dme;
        dV[size_t(t) * R4_R_ATTN + h * R4_HD + i] += d_err;
        s_dy[i] = dy_i; s_mi[i] = m_i; s_derr[i] = d_err;
        __syncthreads();

        // Column i pass (ZERO atomics!)
        float dqh = 0.0f, dkh = 0.0f;
        for (int r = 0; r < R4_HD; ++r) {
            dqh += s_dy[r] * __half2float(s_st_h[r][i]);
            dkh += dS[r][i] * s_mi[r] - s_derr[r] * __half2float(s_sp_h[r][i]);
        }
        sdqh[i] = dqh; sdkh[i] = dkh;
        __syncthreads();

        // Update dS after column pass finishes reading it
        for (int j = 0; j < R4_HD; ++j)
            dS[i][j] = gamma * dS[i][j] - d_err * s_k[j];

        // Parallel q/k projection across all 64 threads
        s_kn[i] = sdqh[i] * s_q[i];
        s_qn[i] = sdkh[i] * s_k[i];
        __syncthreads();
        for (int r = 32; r > 0; r >>= 1) {
            if (i < r) { s_kn[i] += s_kn[i + r]; s_qn[i] += s_qn[i + r]; }
            __syncthreads();
        }
        float dq_dot = s_kn[0], dk_dot = s_qn[0];
        dQ[size_t(t) * R4_R_ATTN + h * R4_HD + i] += qinv * (sdqh[i] - s_q[i] * dq_dot);
        dK[size_t(t) * R4_R_ATTN + h * R4_HD + i] += kinv * (sdkh[i] - s_k[i] * dk_dot);
        __syncthreads();
    }
    s_dgam[i] = dgam;
    __syncthreads();
    for (int r = 32; r > 0; r >>= 1) {
        if (i < r) s_dgam[i] += s_dgam[i + r];
        __syncthreads();
    }
    if (i == 0) atomicAdd(&d_g_raw[h], s_dgam[0] * dg_draw);
}

// -----------------------------------------------------------------------------
// Codebook-Native UOR-ADDR Cl+(0,6) 8x8 Tile Kernels
// -----------------------------------------------------------------------------
__device__ __forceinline__ float d_r4_orient_score(const float rsum[8], int g) {
    const float w[8] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    float acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc += w[r] * float(c_cl_sign[g][r]) * rsum[c_cl_perm[g][r]];
    return acc;
}

// Quantize shared codebook C [K_CB, 64] -> INT8 C_i8 + per-tile scale + deq C_q + unit-norm FP16 C_norm_h
__global__ void k_r4v1_quant_codebook(
    const float* C, float* C_q, int8_t* C_i8, float* C_sc, __half* C_norm_h, int k_cb, int use_int8
) {
    int k = blockIdx.x, j = threadIdx.x;
    if (k >= k_cb || j >= 64) return;
    const float* src = C + size_t(k) * 64;
    float v = src[j];
    __shared__ float sm[64], sn[64];
    sm[j] = fabsf(v);
    __syncthreads();
    for (int r = 32; r > 0; r >>= 1) {
        if (j < r && sm[j + r] > sm[j]) sm[j] = sm[j + r];
        __syncthreads();
    }
    float amax = sm[0];
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int qi = int(nearbyintf(v * inv_sc));
    if (qi > 127) qi = 127; if (qi < -127) qi = -127;
    if (j == 0 && C_sc) C_sc[k] = sc;
    if (C_i8) C_i8[size_t(k) * 64 + j] = int8_t(qi);
    float qv = use_int8 ? (float(qi) * sc) : v;
    if (C_q) C_q[size_t(k) * 64 + j] = qv;
    sn[j] = qv * qv;
    __syncthreads();
    for (int r = 32; r > 0; r >>= 1) {
        if (j < r) sn[j] += sn[j + r];
        __syncthreads();
    }
    float inv_n = rsqrtf(sn[0] + 1e-12f);
    if (C_norm_h) C_norm_h[size_t(k) * 64 + j] = __float2half(qv * inv_n);
}

// Extract oriented, unit-normalized canonical 8x8 tiles from a chunk of W [rows, cols]
__global__ void k_r4v1_tile_orient_norm(
    const float* W, int cols, int nt_c, int tile_off, int n_chunk,
    __half* canon_h, uint8_t* tile_g, float* tile_norm
) {
    int li = blockIdx.x, j = threadIdx.x;
    if (li >= n_chunk || j >= 64) return;
    int t = tile_off + li;
    int tr = t / nt_c, tc = t % nt_c;
    int r = j >> 3, c = j & 7;
    float val = W[size_t(tr * 8 + r) * cols + tc * 8 + c];
    __shared__ float tile[8][8];
    __shared__ float rsum[8];
    __shared__ float s_norm[64];
    __shared__ int best_inv;
    tile[r][c] = val;
    s_norm[j] = val * val;
    __syncthreads();
    if (c == 0) {
        float rs = 0.0f;
        for (int cc = 0; cc < 8; ++cc) rs += tile[r][cc];
        rsum[r] = rs;
    }
    for (int st = 32; st > 0; st >>= 1) {
        if (j < st) s_norm[j] += s_norm[j + st];
        __syncthreads();
    }
    if (j == 0) {
        int bg = 0; float bs = -1e30f;
        for (int g = 0; g < 64; ++g) {
            float sc = d_r4_orient_score(rsum, g);
            if (sc > bs) { bs = sc; bg = g; }
        }
        best_inv = bg;
        tile_g[t] = c_cl_inv[bg];
        tile_norm[li] = sqrtf(s_norm[0]);
    }
    __syncthreads();
    int ig = best_inv;
    float cv = float(c_cl_sign[ig][r]) * tile[c_cl_perm[ig][r]][c];
    float inv_n = (s_norm[0] > 1e-12f) ? rsqrtf(s_norm[0]) : 0.0f;
    canon_h[size_t(li) * 64 + j] = __float2half(cv * inv_n);
}

// Argmax |dot(canon, C_norm)| -> tile_id[t], signed tile_s[t] (on init or switch)
__global__ void k_r4v1_argmax_tile_id(
    const __half* dots, const float* tile_norm, const float* C_sc, const int8_t* C_i8,
    int tile_off, int n_chunk, int k_cb,
    uint16_t* tile_id, float* tile_s, int force_init_s
) {
    int li = blockIdx.x, tid = threadIdx.x;
    if (li >= n_chunk) return;
    const __half* dr = dots + size_t(li) * k_cb;
    float best_a = -1.0f, best_v = 0.0f;
    int best_k = 0;
    for (int k = tid; k < k_cb; k += blockDim.x) {
        float v = __half2float(dr[k]);
        float a = fabsf(v);
        if (a > best_a) { best_a = a; best_v = v; best_k = k; }
    }
    __shared__ float sa[256], sv[256];
    __shared__ int sk[256];
    sa[tid] = best_a; sv[tid] = best_v; sk[tid] = best_k;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && sa[tid + st] > sa[tid]) {
            sa[tid] = sa[tid + st]; sv[tid] = sv[tid + st]; sk[tid] = sk[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        int t = tile_off + li;
        int bk = sk[0];
        uint16_t old_id = tile_id[t];
        tile_id[t] = uint16_t(bk);
        if (force_init_s || old_id != uint16_t(bk)) {
            float cn2 = 0.0f;
            float cs = C_sc[bk];
            for (int j = 0; j < 64; ++j) {
                float cv = float(C_i8[size_t(bk) * 64 + j]) * cs;
                cn2 += cv * cv;
            }
            float cn = sqrtf(cn2);
            tile_s[t] = (cn > 1e-12f) ? (sv[0] * tile_norm[li] / cn) : 0.0f;
        }
    }
}

// Zero-atomic bucket helpers & 1P row STE quantizer (self-contained in r4v1)
__global__ void k_r4v1_quant_1p_rows_deq(const float* W, float* Wq, int rows, int cols) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* wr = W + size_t(r) * cols;
    float* wqr = Wq + size_t(r) * cols;
    __shared__ float sm[256];
    float a = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) a += fabsf(wr[c]);
    sm[threadIdx.x] = a; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float gamma = sm[0] / float(cols), inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    __syncthreads();
    float num = 0.0f, den = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        num += t * wr[c]; den += t * t;
    }
    sm[threadIdx.x] = num; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tnum = sm[0]; __syncthreads();
    sm[threadIdx.x] = den; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc = (sm[0] > 0.0f) ? (tnum / sm[0]) : 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        wqr[c] = t * sc;
    }
}
__global__ void k_r4v1_bucket_count(const int* keys, int* cnt, int n_slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_slots) atomicAdd(&cnt[keys[i]], 1);
}
__global__ void k_r4v1_bucket_prefix(const int* cnt, int* off, int* cur, int n_bins) {
    if (threadIdx.x != 0) return;
    int s = 0;
    for (int i = 0; i < n_bins; ++i) { off[i] = s; cur[i] = s; s += cnt[i]; }
    off[n_bins] = s;
}
__global__ void k_r4v1_bucket_scatter(const int* keys, int* cur, int* slots, int n_slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_slots) { int pos = atomicAdd(&cur[keys[i]], 1); slots[pos] = i; }
}

// Reconstruct W_hat from canonical codebook + Cl+(0,6) symmetry + signed tile scale
__global__ void k_r4v1_reconstruct_uort(
    const float* C_q, const uint16_t* tile_id, const uint8_t* tile_g, const float* tile_s,
    float* W_hat, int rows, int cols, int nt_c, int shuf_seed
) {
    int n_tiles = (rows / 8) * nt_c;
    int t = blockIdx.x, j = threadIdx.x;
    if (t >= n_tiles || j >= 64) return;
    int tr = t / nt_c, tc = t % nt_c;
    int r = j >> 3, c = j & 7;
    int id_t = (shuf_seed == 0) ? t : int((uint64_t(t) + uint64_t(shuf_seed) * 1009ULL) % uint64_t(n_tiles));
    int id = int(tile_id[id_t]);
    int g  = int(tile_g[t]);
    float s = tile_s[t];
    float cv = C_q[(size_t(id) * 8 + int(c_cl_perm[g][r])) * 8 + c];
    W_hat[size_t(tr * 8 + r) * cols + tc * 8 + c] = s * float(c_cl_sign[g][r]) * cv;
}

// Pure Codebook-Native Backward through UOR-ADDR Reconstruction (zero shadow W!)
__global__ void k_r4v2b_bwd_uort(
    const float* dW_hat, const float* C_q,
    const uint16_t* tile_id, const uint8_t* tile_g, const float* tile_s,
    float* d_tile_s, float* dC,
    int rows, int cols, int nt_c
) {
    int n_tiles = (rows / 8) * nt_c;
    int t = blockIdx.x, j = threadIdx.x;
    if (t >= n_tiles || j >= 64) return;
    int tr = t / nt_c, tc = t % nt_c;
    int r = j >> 3, c = j & 7;
    size_t idx_w = size_t(tr * 8 + r) * cols + tc * 8 + c;
    int id = int(tile_id[t]);
    int g  = int(tile_g[t]);
    int pr = int(c_cl_perm[g][r]);
    float sg = float(c_cl_sign[g][r]);
    float s  = tile_s[t];
    size_t idx_c = (size_t(id) * 8 + pr) * 8 + c;
    float cv = C_q[idx_c];
    float dy = dW_hat[idx_w];

    atomicAdd(&dC[idx_c], dy * s * sg);

    __shared__ float sm[64];
    sm[j] = dy * sg * cv;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (j < st) sm[j] += sm[j + st];
        __syncthreads();
    }
    if (j == 0) d_tile_s[t] += sm[0];
}

// Zero-mean [-8,+8] Aux-Loss-Free Router Bias Balancer (prevents rail saturation!)
__global__ void k_r4v2b_update_bias_bal(float* bias, const int* hits, int N, int total_slots, float step) {
    int e = threadIdx.x;
    __shared__ float sm[128];
    __shared__ float nb_s[128];
    float nb = 0.0f;
    if (e < N) {
        float tgt = float(total_slots) / float(N);
        float diff = tgt - float(hits[e]);
        nb = bias[e] + ((diff > 0.0f) ? step : ((diff < 0.0f) ? -step : 0.0f));
        nb_s[e] = nb;
        sm[e] = nb;
    } else {
        sm[e] = 0.0f;
    }
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (e < s) sm[e] += sm[e + s];
        __syncthreads();
    }
    if (e < N) {
        float mean = sm[0] / float(N);
        bias[e] = fmaxf(-8.0f, fminf(8.0f, nb_s[e] - mean));
    }
}

__global__ void k_r4v1_vq_loss_sum(const float* W, const float* W_hat, size_t n, double* out) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    double acc = 0.0;
    for (; i < n; i += size_t(gridDim.x) * blockDim.x) {
        double d = double(W[i]) - double(W_hat[i]);
        acc += d * d;
    }
    __shared__ double sm[256];
    sm[threadIdx.x] = acc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(out, sm[0]);
}

// Pure-integer (0 FP) UOR-ADDR Cl+(0,6) 8x8 MatVec (GPU_int == CPU_int parity test)
__global__ void k_r4v1_uort_matvec_int(
    const int8_t* C_i8, const float* C_sc, const uint16_t* tile_id, const uint8_t* tile_g,
    const int8_t* tile_s_i8, const int8_t* x_i8, int64_t* y_i64, int rows, int cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int tr = r >> 3, rr = r & 7, nt_c = cols >> 3;
    int64_t acc = 0;
    for (int tc = 0; tc < nt_c; ++tc) {
        int t = tr * nt_c + tc;
        int id = int(tile_id[t]);
        int g  = int(tile_g[t]);
        int pr = int(c_cl_perm[g][rr]);
        int64_t sg = int64_t(c_cl_sign[g][rr]);
        int64_t ts = int64_t(tile_s_i8[t]);
        const int8_t* cr = C_i8 + (size_t(id) * 8 + pr) * 8;
        const int8_t* xr = x_i8 + tc * 8;
        int32_t dot = 0;
        #pragma unroll
        for (int c = 0; c < 8; ++c) dot += int32_t(cr[c]) * int32_t(xr[c]);
        acc += ts * sg * int64_t(dot);
    }
    y_i64[r] = acc;
}

// -----------------------------------------------------------------------------
// Chunking, Readout & Parameterized MoE Helpers (zero atomics!)
// -----------------------------------------------------------------------------
__global__ void k_r4v1_quant_2p_rows_deq_out(const float* W, float* Wq_scaled, float* Wq_int, float* s_out, int rows, int cols) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* wr = W + size_t(r) * cols;
    __shared__ float sm[256];
    float a = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) a += fabsf(wr[c]);
    sm[threadIdx.x] = a; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float gamma = sm[0] / float(cols), inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    __syncthreads();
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
    __syncthreads();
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
__global__ void k_r4v1_sum_rows_add(const float* G, float* db, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += G[size_t(r) * cols + c];
    db[c] += s;
}
__global__ void k_r4v1_chunk_pool_fwd(const float* X, float* X_up, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up) * dim) return;
    int c = int(i / dim), d = int(i % dim);
    float a = 0.0f;
    for (int s = 0; s < R4_CHUNK_S; ++s) a += X[size_t(c * R4_CHUNK_S + s) * dim + d];
    X_up[i] = a * (1.0f / float(R4_CHUNK_S));
}
__global__ void k_r4v1_chunk_pool_bwd(const float* dX_up, float* dX, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up * R4_CHUNK_S) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    dX[i] += dX_up[size_t(t / R4_CHUNK_S) * dim + d] * (1.0f / float(R4_CHUNK_S));
}
__global__ void k_r4v1_causal_inject_fwd(const float* X, const float* U, const float* w_up, const int* pos_in_seq, float* out, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    out[i] = (pos_in_seq[t] < R4_CHUNK_S) ? X[i] : (X[i] + w_up[d] * U[size_t((t / R4_CHUNK_S) - 1) * dim + d]);
}
__global__ void k_r4v1_causal_inject_bwd(const float* d_out, const float* U, const float* w_up, const int* pos_in_seq, float* dX, float* dU, float* dw_up, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    float dy = d_out[i];
    dX[i] += dy;
    if (pos_in_seq[t] >= R4_CHUNK_S) {
        int cp = (t / R4_CHUNK_S) - 1;
        atomicAdd(&dU[size_t(cp) * dim + d], dy * w_up[d]);
        atomicAdd(&dw_up[d], dy * U[size_t(cp) * dim + d]);
    }
}

// Nested 2T(24) Distinct Top-2 Sigmoid Router & Bucketed Gather/Scatter Kernels
__global__ void k_r4v2_bucket_scatter_inv(const int* keys, int* cur, int* slots, int* inv_pos, int n_slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_slots) {
        int pos = atomicAdd(&cur[keys[i]], 1);
        slots[pos] = i;
        inv_pos[i] = pos;
    }
}

__global__ void k_r4v2b_2i_route_fwd(
    const float* scores, const float* bias,
    int* out_idx, float* out_w, int* hits, int N, int freeze_id, int shuf_exp
) {
    int n = blockIdx.x; if (n >= N) return;
    const float* sr = scores + size_t(n) * R4_N_2I;
    int e0 = 0, e1 = 1;
    if (freeze_id) {
        e0 = out_idx[n * R4_K_MOE + 0];
        e1 = out_idx[n * R4_K_MOE + 1];
    } else {
        float b0 = -1e30f, b1 = -1e30f;
        for (int e = 0; e < R4_N_2I; ++e) {
            float sc = sr[e] * R4_RTR_SCALE + (bias ? bias[e] : 0.0f);
            if (sc > b0) { b1 = b0; e1 = e0; b0 = sc; e0 = e; }
            else if (sc > b1) { b1 = sc; e1 = e; }
        }
        if (shuf_exp) {
            // gcd(53,120)=1 and 53%24=5!=0 so never maps to another coset of the same 2T expert
            e0 = (e0 + 53) % R4_N_2I;
            e1 = (e1 + 53) % R4_N_2I;
        }
        out_idx[n * R4_K_MOE + 0] = e0;
        out_idx[n * R4_K_MOE + 1] = e1;
    }
    float r0 = fmaxf(-15.0f, fminf(15.0f, sr[e0] * R4_RTR_SCALE));
    float r1 = fmaxf(-15.0f, fminf(15.0f, sr[e1] * R4_RTR_SCALE));
    out_w[n * R4_K_MOE + 0] = 1.0f / (1.0f + expf(-r0));
    out_w[n * R4_K_MOE + 1] = 1.0f / (1.0f + expf(-r1));
    if (hits && !freeze_id) {
        atomicAdd(&hits[e0], 1);
        atomicAdd(&hits[e1], 1);
    }
}

__global__ void k_r4v2b_2i_route_bwd(
    const float* d_sw, const float* sw, const int* out_idx, float* d_scores, int N
) {
    int n = blockIdx.x; if (n >= N) return;
    for (int k = 0; k < R4_K_MOE; ++k) {
        int e = out_idx[n * R4_K_MOE + k];
        float w = sw[n * R4_K_MOE + k];
        d_scores[size_t(n) * R4_N_2I + e] += d_sw[n * R4_K_MOE + k] * w * (1.0f - w) * R4_RTR_SCALE;
    }
}

__global__ void k_r4v2_gather_x(const float* xn, const int* slots, float* X_buck, int n_slots, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(n_slots) * dim) return;
    int p = int(i / dim), d = int(i % dim);
    int n = slots[p] / R4_K_MOE;
    X_buck[i] = xn[size_t(n) * dim + d];
}

__global__ void k_r4v2_reglu_fwd(const float* g, const float* u, float* h, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { float gv = g[i]; h[i] = ((gv > 0.0f) ? gv : 0.0f) * u[i]; }
}
__global__ void k_r4v2_reglu_bwd(const float* dh, const float* g, const float* u, float* dg, float* du, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i], r = (gv > 0.0f) ? gv : 0.0f;
        du[i] = dh[i] * r;
        dg[i] = (gv > 0.0f) ? (dh[i] * u[i]) : 0.0f;
    }
}

__global__ void k_r4v2_moe_unbucket_sum_fwd(
    const float* Y_buck, const int* inv_pos, const float* slot_w, float* y_raw, int N, int dim
) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * dim) return;
    int n = int(i / dim), d = int(i % dim);
    int p0 = inv_pos[n * R4_K_MOE + 0], p1 = inv_pos[n * R4_K_MOE + 1];
    y_raw[i] = slot_w[n * R4_K_MOE + 0] * Y_buck[size_t(p0) * dim + d]
             + slot_w[n * R4_K_MOE + 1] * Y_buck[size_t(p1) * dim + d];
}

// 1 block per token n: zero atomics on dY_buck and d_sw!
__global__ void k_r4v2_moe_unbucket_bwd_raw(
    const float* d_y_raw, const float* Y_buck, const int* inv_pos, const float* slot_w,
    float* dY_buck, float* d_sw, int N, int dim
) {
    int n = blockIdx.x; if (n >= N) return;
    int p0 = inv_pos[n * R4_K_MOE + 0], p1 = inv_pos[n * R4_K_MOE + 1];
    float sw0 = slot_w[n * R4_K_MOE + 0], sw1 = slot_w[n * R4_K_MOE + 1];
    float acc0 = 0.0f, acc1 = 0.0f;
    size_t base = size_t(n) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float dr = d_y_raw[base + d];
        float y0 = Y_buck[size_t(p0) * dim + d];
        float y1 = Y_buck[size_t(p1) * dim + d];
        dY_buck[size_t(p0) * dim + d] = sw0 * dr;
        dY_buck[size_t(p1) * dim + d] = sw1 * dr;
        acc0 += dr * y0;
        acc1 += dr * y1;
    }
    __shared__ float s0[256], s1[256];
    s0[threadIdx.x] = acc0; s1[threadIdx.x] = acc1;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            s0[threadIdx.x] += s0[threadIdx.x + st];
            s1[threadIdx.x] += s1[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_sw[n * R4_K_MOE + 0] = s0[0];
        d_sw[n * R4_K_MOE + 1] = s1[0];
    }
}

__global__ void k_r4v2_scale_vec(float* x, size_t n, float s) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void k_r4v2_moe_dx_unbucket(
    const float* dX_buck, const int* inv_pos, float* d_xn, int N, int dim
) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * dim) return;
    int n = int(i / dim), d = int(i % dim);
    int p0 = inv_pos[n * R4_K_MOE + 0], p1 = inv_pos[n * R4_K_MOE + 1];
    d_xn[i] = dX_buck[size_t(p0) * dim + d] + dX_buck[size_t(p1) * dim + d];
}

// -----------------------------------------------------------------------------
// Shared Canonical Codebook + UOR-ADDR Matrix Wrapper
// -----------------------------------------------------------------------------
struct R4Codebook {
    ParamT C;               // [R4_K_CB, 64] FP32 master
    float* C_q = nullptr;   // [R4_K_CB, 64] dequantized INT8 (or FP32 in FD mode)
    int8_t* C_i8 = nullptr; // [R4_K_CB, 64] INT8
    float* C_sc = nullptr;  // [R4_K_CB] per-tile scale
    __half* C_norm_h = nullptr; // [R4_K_CB, 64] unit-norm FP16 for cuBLAS assign
    // Pure codebook-native: no 512 MiB reassign scratch needed!
    void alloc(std::vector<ParamT>& all_p) {
        std::vector<float> init(size_t(R4_K_CB) * R4_TILE_D);
        for (int k = 0; k < R4_K_CB; ++k) {
            float ss = 0.0f;
            for (int j = 0; j < R4_TILE_D; ++j) {
                float x = rand_norm(1.0f);
                init[size_t(k) * R4_TILE_D + j] = x;
                ss += x * x;
            }
            float inv = 1.0f / std::sqrt(ss + 1e-12f);
            for (int j = 0; j < R4_TILE_D; ++j) init[size_t(k) * R4_TILE_D + j] *= inv * 1.0f;
        }
        C.nm = "cb.C"; C.n = init.size(); C.rows = R4_K_CB; C.cols = R4_TILE_D;
        C.is_mat = true; C.is_q = false;
        CK(cudaMalloc(&C.w, C.n * 4)); CK(cudaMemcpy(C.w, init.data(), C.n * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&C.m, C.n * 4)); CK(cudaMemset(C.m, 0, C.n * 4));
        CK(cudaMalloc(&C.v, C.n * 4)); CK(cudaMemset(C.v, 0, C.n * 4));
        CK(cudaMalloc(&C.g, C.n * 4)); CK(cudaMemset(C.g, 0, C.n * 4));
        all_p.push_back(C);
        CK(cudaMalloc(&C_q, C.n * 4));
        CK(cudaMalloc(&C_i8, C.n));
        CK(cudaMalloc(&C_sc, R4_K_CB * 4));
        CK(cudaMalloc(&C_norm_h, C.n * 2));
        quantize(true);
    }
    void quantize(bool use_int8) const {
        k_r4v1_quant_codebook<<<R4_K_CB, 64>>>(C.w, C_q, C_i8, C_sc, C_norm_h, R4_K_CB, use_int8 ? 1 : 0);
    }
};

// VRAM-Optimal Pure Codebook-Native UOR-ADDR Matrix (NO shadow W, NO persistent W_hat/dW_hat!)
struct R4UortMat {
    int rows = 0, cols = 0, nt_c = 0, n_tiles = 0;
    size_t n_elem = 0;
    ParamT tile_s;
    uint16_t* tile_id = nullptr;
    uint8_t*  tile_g  = nullptr;

    void reconstruct(const R4Codebook& cb, float* dst_W_hat, int shuf_seed = 0) const {
        k_r4v1_reconstruct_uort<<<n_tiles, 64>>>(cb.C_q, tile_id, tile_g, tile_s.w, dst_W_hat, rows, cols, nt_c, shuf_seed);
    }
    void backward(const R4Codebook& cb, const float* dW_hat) const {
        k_r4v2b_bwd_uort<<<n_tiles, 64>>>(dW_hat, cb.C_q, tile_id, tile_g, tile_s.w,
                                          tile_s.g, cb.C.g, rows, cols, nt_c);
    }
    void measure_health(double& s_sq_sum, std::vector<int>& used_hist) const {
        std::vector<float> hs(n_tiles);
        std::vector<uint16_t> hid(n_tiles);
        CK(cudaMemcpy(hs.data(), tile_s.w, size_t(n_tiles) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hid.data(), tile_id, size_t(n_tiles) * 2, cudaMemcpyDeviceToHost));
        for (int t = 0; t < n_tiles; ++t) {
            s_sq_sum += double(hs[t]) * double(hs[t]);
            used_hist[hid[t]]++;
        }
    }
};

// -----------------------------------------------------------------------------
// Model Structs (R4BlockParams, R4MoeParams, R4Readout, R4Model)
// -----------------------------------------------------------------------------
struct R4BlockParams {
    int s_inter = 256;
    ParamT *ln1, *wq, *wk, *wv, *wo, *g_s3, *w1_wd, *w2_wd, *omega, *kura_k, *g_v11f, *ln2, *ln2_out, *wg, *wu, *wd;
};
struct R4Moe2IParams {
    int r_e = 112;
    ParamT *ln, *R, *gate_sc;
    R4UortMat Wgm, Wum, Wdm;
    float* d_b = nullptr;
    int*   d_h = nullptr;
};
struct R4Readout {
    int32_t hdr[6] = {0x54473033, V32, RO_DIM, D, PQ_B, PQ_K};
    std::vector<float> hbar, cent_orig;
    std::vector<uint8_t> codes_orig;
    ParamT P_ro, W_ro, b_vocab;
    static void ap(ParamT& p, const std::string& nm, const std::vector<float>& init, int r, int c, bool im, bool iq) {
        p.nm = nm; p.n = init.size(); p.rows = r; p.cols = c; p.is_mat = im; p.is_q = iq;
        CK(cudaMalloc(&p.w, p.n*4)); CK(cudaMemcpy(p.w, init.data(), p.n*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.m, p.n*4)); CK(cudaMemset(p.m, 0, p.n*4));
        CK(cudaMalloc(&p.v, p.n*4)); CK(cudaMemset(p.v, 0, p.n*4));
        CK(cudaMalloc(&p.g, p.n*4)); CK(cudaMemset(p.g, 0, p.n*4));
        if (iq) CK(cudaMalloc(&p.wq, p.n*4));
    }
    void load(const std::string& path) {
        std::ifstream rfs(path, std::ios::binary);
        if (!rfs) throw std::runtime_error("cannot open readout: " + path);
        rfs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        hbar.resize(D);
        std::vector<float> bv(V32), P(size_t(RO_DIM)*D), W(size_t(V32)*RO_DIM);
        codes_orig.resize(size_t(V32)*PQ_B); cent_orig.resize(size_t(PQ_B)*PQ_K*PQ_SUB);
        rfs.read(reinterpret_cast<char*>(hbar.data()), D*4);
        rfs.read(reinterpret_cast<char*>(bv.data()), V32*4);
        rfs.read(reinterpret_cast<char*>(P.data()), std::streamsize(P.size()*4));
        rfs.read(reinterpret_cast<char*>(W.data()), std::streamsize(W.size()*4));
        rfs.read(reinterpret_cast<char*>(codes_orig.data()), std::streamsize(codes_orig.size()));
        rfs.read(reinterpret_cast<char*>(cent_orig.data()), std::streamsize(cent_orig.size()*4));
        ap(P_ro, "ro.P_ro", P, RO_DIM, D, true, true);
        ap(W_ro, "ro.W_ro", W, V32, RO_DIM, true, true);
        ap(b_vocab, "ro.b_vocab", bv, 1, V32, false, false);
        cache_2p();
    }
    void cache_2p() const {
        k_r4v1_quant_2p_rows_deq_out<<<RO_DIM, 256>>>(P_ro.w, P_ro.wq, nullptr, nullptr, RO_DIM, D);
        k_r4v1_quant_2p_rows_deq_out<<<V32, 256>>>(W_ro.w, W_ro.wq, nullptr, nullptr, V32, RO_DIM);
    }
    void zero_grads() const {
        CK(cudaMemset(P_ro.g, 0, P_ro.n*4)); CK(cudaMemset(W_ro.g, 0, W_ro.n*4)); CK(cudaMemset(b_vocab.g, 0, b_vocab.n*4));
    }
    void sync_into_fa(FrozenAssets& fa) const {
        k_r4v1_quant_2p_rows_deq_out<<<RO_DIM, 256>>>(P_ro.w, fa.d_P_ro_2p, fa.d_P_ro_int, fa.d_P_ro_s, RO_DIM, D);
        k_r4v1_quant_2p_rows_deq_out<<<V32, 256>>>(W_ro.w, fa.d_W_ro_2p, fa.d_W_ro_int, fa.d_W_ro_s, V32, RO_DIM);
        CK(cudaMemcpy(P_ro.wq, fa.d_P_ro_2p, P_ro.n*4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(W_ro.wq, fa.d_W_ro_2p, W_ro.n*4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(fa.d_bvocab, b_vocab.w, b_vocab.n*4, cudaMemcpyDeviceToDevice));
    }
    void save_pq_bin(const std::string& out_path, FrozenAssets& fa) {
        std::vector<float> h_P(P_ro.n), h_W(W_ro.n), h_b(b_vocab.n), h_Wq(W_ro.n);
        cache_2p();
        CK(cudaMemcpy(h_P.data(), P_ro.w, P_ro.n*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_W.data(), W_ro.w, W_ro.n*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_b.data(), b_vocab.w, b_vocab.n*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_Wq.data(), W_ro.wq, W_ro.n*4, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> codes(size_t(V32)*PQ_B);
        std::vector<float> cent(size_t(PQ_B)*PQ_K*PQ_SUB);
        for (int b = 0; b < PQ_B; ++b) {
            int c0 = b * PQ_SUB; float* cb = cent.data() + size_t(b)*PQ_K*PQ_SUB;
            for (int k = 0; k < PQ_K; ++k) {
                int vi = (k * (V32 / PQ_K) + b * 37) % V32;
                for (int s = 0; s < PQ_SUB; ++s) cb[k*PQ_SUB+s] = h_Wq[size_t(vi)*RO_DIM + c0 + s];
            }
            std::vector<float> sum(PQ_K*PQ_SUB, 0.0f); std::vector<int> cnt(PQ_K, 0);
            for (int it = 0; it < 12; ++it) {
                std::fill(sum.begin(), sum.end(), 0.0f); std::fill(cnt.begin(), cnt.end(), 0);
                for (int v = 0; v < V32; ++v) {
                    const float* x = h_Wq.data() + size_t(v)*RO_DIM + c0;
                    int best = 0; float bd = 1e30f;
                    for (int k = 0; k < PQ_K; ++k) {
                        const float* c = cb + k*PQ_SUB;
                        float d0=x[0]-c[0], d1=x[1]-c[1], d2=x[2]-c[2], d3=x[3]-c[3];
                        float dist = d0*d0+d1*d1+d2*d2+d3*d3;
                        if (dist < bd) { bd = dist; best = k; }
                    }
                    codes[size_t(v)*PQ_B+b] = uint8_t(best); cnt[best]++;
                    for (int s = 0; s < PQ_SUB; ++s) sum[best*PQ_SUB+s] += x[s];
                }
                for (int k = 0; k < PQ_K; ++k) if (cnt[k] > 0) {
                    float inv = 1.0f / float(cnt[k]);
                    for (int s = 0; s < PQ_SUB; ++s) cb[k*PQ_SUB+s] = sum[k*PQ_SUB+s]*inv;
                }
            }
        }
        CK(cudaMemcpy(fa.d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
        float* d_ct = nullptr; CK(cudaMalloc(&d_ct, size_t(PQ_K)*PQ_SUB*4));
        for (int b = 0; b < PQ_B; ++b) {
            CK(cudaMemcpy(d_ct, cent.data()+size_t(b)*PQ_K*PQ_SUB, size_t(PQ_K)*PQ_SUB*4, cudaMemcpyHostToDevice));
            k_quant_int8_sym<<<1, 256>>>(d_ct, fa.d_cent_i8+size_t(b)*PQ_K*PQ_SUB, PQ_K*PQ_SUB);
        }
        cudaFree(d_ct);
        std::ofstream ofs(out_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(hbar.data()), D*4);
        ofs.write(reinterpret_cast<const char*>(h_b.data()), V32*4);
        ofs.write(reinterpret_cast<const char*>(h_P.data()), std::streamsize(h_P.size()*4));
        ofs.write(reinterpret_cast<const char*>(h_W.data()), std::streamsize(h_W.size()*4));
        ofs.write(reinterpret_cast<const char*>(codes.data()), std::streamsize(codes.size()));
        ofs.write(reinterpret_cast<const char*>(cent.data()), std::streamsize(cent.size()*4));
    }
};

struct R4Model {
    std::vector<ParamT> all_p;
    R4Codebook cb;
    R4BlockParams blk[R4_N_BLK];
    Cl06Router clr_up[R4_N_UP_M];
    Cl06Router clr_mid[R4_N_MID_M];
    R4Moe2IParams moe_up[R4_N_MOE_UP];
    R4Moe2IParams moe_lo[R4_N_MOE_LO];
    MtpHead mtp[N_MTP];
    ParamT *w_up_inj, *ln_out, *sc_out, *b_out;
    cublasHandle_t cub = nullptr;

    ParamT* make_p(const std::string& nm, const std::vector<float>& init, int r, int c, bool im, bool iq) {
        ParamT p; p.nm = nm; p.n = init.size(); p.rows = r; p.cols = c; p.is_mat = im; p.is_q = iq;
        CK(cudaMalloc(&p.w, p.n*4)); CK(cudaMemcpy(p.w, init.data(), p.n*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.m, p.n*4)); CK(cudaMemset(p.m, 0, p.n*4));
        CK(cudaMalloc(&p.v, p.n*4)); CK(cudaMemset(p.v, 0, p.n*4));
        CK(cudaMalloc(&p.g, p.n*4)); CK(cudaMemset(p.g, 0, p.n*4));
        if (iq) CK(cudaMalloc(&p.wq, p.n*4));
        all_p.push_back(p); return &all_p.back();
    }
    void init_uort(R4UortMat& um, const std::string& nm, int rows, int cols, uint64_t salt) {
        um.rows = rows; um.cols = cols; um.nt_c = cols / 8; um.n_tiles = (rows / 8) * um.nt_c;
        um.n_elem = size_t(rows) * size_t(cols);
        std::vector<uint16_t> hid(um.n_tiles);
        std::vector<uint8_t>  hg(um.n_tiles);
        std::vector<float>    initS(um.n_tiles);
        // Stratified permutation covering all 65,536 codebook entries evenly (40503 is odd -> coprime to 2^16)
        for (int t = 0; t < um.n_tiles; ++t) {
            hid[t] = uint16_t(((uint64_t(t) + salt) * 40503ULL + 12345ULL) & 65535ULL);
            hg[t]  = uint8_t((uint64_t(t) * 37ULL + salt) & 63ULL);
            initS[t] = 0.3536f * rand_norm(1.0f);
        }
        um.tile_s.nm = nm + ".ts"; um.tile_s.n = initS.size(); um.tile_s.rows = um.n_tiles; um.tile_s.cols = 1;
        um.tile_s.is_mat = false; um.tile_s.is_q = false;
        CK(cudaMalloc(&um.tile_s.w, um.tile_s.n*4)); CK(cudaMemcpy(um.tile_s.w, initS.data(), um.tile_s.n*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&um.tile_s.m, um.tile_s.n*4)); CK(cudaMemset(um.tile_s.m, 0, um.tile_s.n*4));
        CK(cudaMalloc(&um.tile_s.v, um.tile_s.n*4)); CK(cudaMemset(um.tile_s.v, 0, um.tile_s.n*4));
        CK(cudaMalloc(&um.tile_s.g, um.tile_s.n*4)); CK(cudaMemset(um.tile_s.g, 0, um.tile_s.n*4));
        all_p.push_back(um.tile_s);
        CK(cudaMalloc(&um.tile_id, size_t(um.n_tiles) * 2));
        CK(cudaMemcpy(um.tile_id, hid.data(), size_t(um.n_tiles) * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&um.tile_g,  size_t(um.n_tiles)));
        CK(cudaMemcpy(um.tile_g,  hg.data(),  size_t(um.n_tiles), cudaMemcpyHostToDevice));
    }
    void init() {
        CB(cublasCreate(&cub));
        CB(cublasSetMathMode(cub, CUBLAS_TF32_TENSOR_OP_MATH));
        all_p.reserve(512);
        cb.alloc(all_p);
        auto rm = [&](int r, int c, float sd) { std::vector<float> v(size_t(r)*c); for (auto& x : v) x = rand_norm(sd); return v; };
        std::vector<float> gs3(R4_H_S3*9, 0.0f); for (int h = 0; h < R4_H_S3; ++h) gs3[h*9+1] = 0.125f;
        std::vector<float> kura(R4_H_S3, 0.05f), gv(R4_H_S3, 0.5f), ones_d(D, 1.0f), zeros_d(D, 0.0f);
        for (int b = 0; b < R4_N_BLK; ++b) {
            int si = blk_s_inter(b); blk[b].s_inter = si;
            std::string pf = "b" + std::to_string(b) + ".";
            blk[b].ln1    = make_p(pf+"ln1",    ones_d, D, 1, false, false);
            blk[b].wq     = make_p(pf+"wq",     rm(R4_R_ATTN, D, 1.0f/std::sqrt(float(D))), R4_R_ATTN, D, true, true);
            blk[b].wk     = make_p(pf+"wk",     rm(R4_R_ATTN, D, 1.0f/std::sqrt(float(D))), R4_R_ATTN, D, true, true);
            blk[b].wv     = make_p(pf+"wv",     rm(R4_R_ATTN, D, 1.0f/std::sqrt(float(D))), R4_R_ATTN, D, true, true);
            blk[b].wo     = make_p(pf+"wo",     rm(D, R4_R_ATTN, 0.5f/std::sqrt(float(R4_R_ATTN))), D, R4_R_ATTN, true, true);
            blk[b].g_s3   = make_p(pf+"g_s3",   gs3, R4_H_S3, 9, false, false);
            blk[b].w1_wd  = make_p(pf+"w1_wd",  rm(R4_H_S3, R4_WD_W1, 0.05f), R4_H_S3, R4_WD_W1, false, false);
            blk[b].w2_wd  = make_p(pf+"w2_wd",  rm(R4_H_S3, R4_WD_W2, 0.05f), R4_H_S3, R4_WD_W2, false, false);
            blk[b].omega  = make_p(pf+"omega",  rm(R4_H_S3, 3, 0.05f), R4_H_S3, 3, false, false);
            blk[b].kura_k = make_p(pf+"kura_k", kura, R4_H_S3, 1, false, false);
            blk[b].g_v11f = make_p(pf+"g_v11f", gv, R4_H_S3, 1, false, false);
            if (si > 0) {
                blk[b].ln2     = make_p(pf+"ln2",     ones_d, D, 1, false, false);
                blk[b].ln2_out = make_p(pf+"ln2_out", std::vector<float>(D, 0.5f), D, 1, false, false);
                blk[b].wg      = make_p(pf+"wg",      rm(si, D, 1.0f/std::sqrt(float(D))), si, D, true, true);
                blk[b].wu      = make_p(pf+"wu",      rm(si, D, 1.0f/std::sqrt(float(D))), si, D, true, true);
                blk[b].wd      = make_p(pf+"wd",      rm(D, si, 0.5f/std::sqrt(float(si))), D, si, true, true);
            } else {
                blk[b].ln2 = blk[b].ln2_out = blk[b].wg = blk[b].wu = blk[b].wd = nullptr;
            }
        }
        auto init_cl = [&](Cl06Router& cr, const std::string& nm) {
            cr.W_cl = make_p(nm, rm(N_CL, D, 1.0f/std::sqrt(float(D))), N_CL, D, true, true);
            CK(cudaMalloc(&cr.d_bias, N_CL*4)); CK(cudaMemset(cr.d_bias, 0, N_CL*4));
            CK(cudaMalloc(&cr.d_hits, N_CL*4)); CK(cudaMemset(cr.d_hits, 0, N_CL*4));
        };
        for (int m = 0; m < R4_N_UP_M; ++m)  init_cl(clr_up[m],  "clu" + std::to_string(m) + ".W");
        for (int m = 0; m < R4_N_MID_M; ++m) init_cl(clr_mid[m], "clm" + std::to_string(m) + ".W");
        auto init_moe = [&](R4Moe2IParams& mp, const std::string& pf, int re, uint64_t bsalt) {
            mp.r_e = re;
            float sd_u = 1.0f / std::sqrt(float(D));
            mp.ln = make_p(pf+"ln", ones_d, D, 1, false, false);
            mp.R  = make_p(pf+"R",  rm(R4_N_2I, D, sd_u), R4_N_2I, D, true, true);
            init_uort(mp.Wgm, pf+"Wg", R4_N_2I*re, D, bsalt + 101ULL);
            init_uort(mp.Wum, pf+"Wu", R4_N_2I*re, D, bsalt + 313ULL);
            init_uort(mp.Wdm, pf+"Wd", R4_N_2I*re, D, bsalt + 719ULL);
            mp.gate_sc = make_p(pf+"gate_sc", std::vector<float>(D, 0.5f), D, 1, false, false);
            CK(cudaMalloc(&mp.d_b, R4_N_2I*4)); CK(cudaMemset(mp.d_b, 0, R4_N_2I*4));
            CK(cudaMalloc(&mp.d_h, R4_N_2I*4)); CK(cudaMemset(mp.d_h, 0, R4_N_2I*4));
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) init_moe(moe_up[b], "mu"+std::to_string(b)+".", R4_RE_UP, uint64_t(b) * 1999ULL);
        for (int b = 0; b < R4_N_MOE_LO; ++b) init_moe(moe_lo[b], "ml"+std::to_string(b)+".", R4_RE_LO, 10000ULL + uint64_t(b) * 1999ULL);
        for (int k = 0; k < N_MTP; ++k) {
            std::string pf = "mtp"+std::to_string(k)+".";
            mtp[k].A  = make_p(pf+"A",  rm(MTP_R, D, 1.0f/std::sqrt(float(D))), MTP_R, D, true, true);
            mtp[k].B  = make_p(pf+"B",  rm(D, MTP_R, 0.5f/std::sqrt(float(MTP_R))), D, MTP_R, true, true);
            mtp[k].sc = make_p(pf+"sc", std::vector<float>(D, 0.25f), D, 1, false, false);
        }
        w_up_inj = make_p("w_up_inj", std::vector<float>(D, 0.5f), D, 1, false, false);
        ln_out   = make_p("ln_out", ones_d, D, 1, false, false);
        sc_out   = make_p("sc_out", ones_d, D, 1, false, false);
        b_out    = make_p("b_out",  zeros_d, D, 1, false, false);
        cb.quantize(true);
    }
    void print_codebook_health(const char* tag) const {
        std::vector<int> used(R4_K_CB, 0);
        double s_sq = 0.0; size_t nt_tot = 0;
        auto acc = [&](const R4UortMat& um) { um.measure_health(s_sq, used); nt_tot += size_t(um.n_tiles); };
        for (int b = 0; b < R4_N_MOE_UP; ++b) { acc(moe_up[b].Wgm); acc(moe_up[b].Wum); acc(moe_up[b].Wdm); }
        for (int b = 0; b < R4_N_MOE_LO; ++b) { acc(moe_lo[b].Wgm); acc(moe_lo[b].Wum); acc(moe_lo[b].Wdm); }
        int active = 0; for (int u : used) if (u > 0) active++;
        printf("[CB %s] active=%d/%d (%.2f%%) tile_s_rms=%.4f total_tiles=%zu\n",
               tag, active, R4_K_CB, 100.0 * active / R4_K_CB,
               nt_tot ? std::sqrt(s_sq / double(nt_tot)) : 0.0, nt_tot);
        fflush(stdout);
    }
    void print_router_health(const char* tag) const {
        auto pr = [&](const char* nm, const R4Moe2IParams& mp) {
            std::vector<int> h(R4_N_2I);
            CK(cudaMemcpy(h.data(), mp.d_h, R4_N_2I*4, cudaMemcpyDeviceToHost));
            int tot = 0, mn = INT_MAX, mx = 0, act = 0;
            for (int v : h) { tot += v; mn = std::min(mn, v); mx = std::max(mx, v); if (v > 0) act++; }
            double ent = 0.0;
            if (tot > 0) {
                for (int v : h) if (v > 0) { double p = double(v)/tot; ent -= p * std::log(p); }
                ent /= std::log(double(R4_N_2I));
            }
            printf("[RTR %s %s] act=%d/%d H=%.3f min=%d max=%d tot=%d\n", tag, nm, act, R4_N_2I, ent, mn, mx, tot);
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) { std::string nm = "mu" + std::to_string(b); pr(nm.c_str(), moe_up[b]); }
        for (int b = 0; b < R4_N_MOE_LO; ++b) { std::string nm = "ml" + std::to_string(b); pr(nm.c_str(), moe_lo[b]); }
        fflush(stdout);
    }
    size_t total_params() const { size_t s = 0; for (const auto& p : all_p) s += p.n; return s; }
    void zero_grads() { for (auto& p : all_p) CK(cudaMemset(p.g, 0, p.n*4)); }
    void cache_1p(bool ste_1p) const {
        if (!ste_1p) return;
        for (const auto& p : all_p) if (p.is_q) k_r4v1_quant_1p_rows_deq<<<p.rows, 256>>>(p.w, p.wq, p.rows, p.cols);
    }
    ParamT* find_param(const std::string& nm) {
        for (auto& p : all_p) if (p.nm == nm) return &p;
        throw std::runtime_error("param not found: " + nm);
    }

    void save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        uint32_t hdr[5] = {MAGIC_R4V2B, VER_R4V2B, uint32_t(all_p.size()), R4_K_CB, R4_N_2I};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (const auto& p : all_p) {
            std::vector<float> hv(p.n); CK(cudaMemcpy(hv.data(), p.w, p.n*4, cudaMemcpyDeviceToHost));
            uint64_t sz = p.n; ofs.write(reinterpret_cast<const char*>(&sz), 8);
            ofs.write(reinterpret_cast<const char*>(hv.data()), std::streamsize(sz*4));
        }
        auto wum = [&](const R4UortMat& um) {
            std::vector<uint16_t> hid(um.n_tiles); std::vector<uint8_t> hg(um.n_tiles);
            CK(cudaMemcpy(hid.data(), um.tile_id, size_t(um.n_tiles)*2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hg.data(), um.tile_g, size_t(um.n_tiles), cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(hid.data()), std::streamsize(hid.size()*2));
            ofs.write(reinterpret_cast<const char*>(hg.data()), std::streamsize(hg.size()));
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) { wum(moe_up[b].Wgm); wum(moe_up[b].Wum); wum(moe_up[b].Wdm); }
        for (int b = 0; b < R4_N_MOE_LO; ++b) { wum(moe_lo[b].Wgm); wum(moe_lo[b].Wum); wum(moe_lo[b].Wdm); }
        auto wb = [&](const Cl06Router& cr) {
            std::vector<float> hb(N_CL); CK(cudaMemcpy(hb.data(), cr.d_bias, N_CL*4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(hb.data()), N_CL*4);
        };
        for (int m = 0; m < R4_N_UP_M; ++m) wb(clr_up[m]);
        for (int m = 0; m < R4_N_MID_M; ++m) wb(clr_mid[m]);
        auto wmb = [&](const R4Moe2IParams& mp) {
            std::vector<float> h(R4_N_2I);
            CK(cudaMemcpy(h.data(), mp.d_b, R4_N_2I*4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(h.data()), R4_N_2I*4);
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) wmb(moe_up[b]);
        for (int b = 0; b < R4_N_MOE_LO; ++b) wmb(moe_lo[b]);
    }
    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open R4V2B ckpt: " + path);
        uint32_t hdr[5]; ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != MAGIC_R4V2B || hdr[2] != all_p.size() || hdr[3] != R4_K_CB || hdr[4] != R4_N_2I)
            throw std::runtime_error("R4V2B ckpt header mismatch");
        for (auto& p : all_p) {
            uint64_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), 8);
            if (sz != p.n) throw std::runtime_error("R4V2B param size mismatch: " + p.nm);
            std::vector<float> hv(sz); ifs.read(reinterpret_cast<char*>(hv.data()), std::streamsize(sz*4));
            CK(cudaMemcpy(p.w, hv.data(), sz*4, cudaMemcpyHostToDevice));
        }
        auto rum = [&](R4UortMat& um) {
            std::vector<uint16_t> hid(um.n_tiles); std::vector<uint8_t> hg(um.n_tiles);
            ifs.read(reinterpret_cast<char*>(hid.data()), std::streamsize(hid.size()*2));
            ifs.read(reinterpret_cast<char*>(hg.data()), std::streamsize(hg.size()));
            CK(cudaMemcpy(um.tile_id, hid.data(), size_t(um.n_tiles)*2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(um.tile_g, hg.data(), size_t(um.n_tiles), cudaMemcpyHostToDevice));
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) { rum(moe_up[b].Wgm); rum(moe_up[b].Wum); rum(moe_up[b].Wdm); }
        for (int b = 0; b < R4_N_MOE_LO; ++b) { rum(moe_lo[b].Wgm); rum(moe_lo[b].Wum); rum(moe_lo[b].Wdm); }
        auto rb = [&](Cl06Router& cr) {
            std::vector<float> hb(N_CL); ifs.read(reinterpret_cast<char*>(hb.data()), N_CL*4);
            CK(cudaMemcpy(cr.d_bias, hb.data(), N_CL*4, cudaMemcpyHostToDevice));
        };
        for (int m = 0; m < R4_N_UP_M; ++m) rb(clr_up[m]);
        for (int m = 0; m < R4_N_MID_M; ++m) rb(clr_mid[m]);
        auto rmb = [&](R4Moe2IParams& mp) {
            std::vector<float> h(R4_N_2I);
            ifs.read(reinterpret_cast<char*>(h.data()), R4_N_2I*4);
            CK(cudaMemcpy(mp.d_b, h.data(), R4_N_2I*4, cudaMemcpyHostToDevice));
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) rmb(moe_up[b]);
        for (int b = 0; b < R4_N_MOE_LO; ++b) rmb(moe_lo[b]);
        cb.quantize(true);
    }

    // Function-preserving 2T(24) -> 2I(120) coset warm-start from Stage-2A (MAGIC_R4V2)
    void warm_from_v2a(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open Stage-2A ckpt: " + path);
        uint32_t hdr[4]; ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != MAGIC_R4V2_LEG || hdr[3] != R4_K_CB_LEG)
            throw std::runtime_error("Stage-2A ckpt header mismatch");
        auto rd_vec = [&]() -> std::vector<float> {
            uint64_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), 8);
            std::vector<float> hv(sz);
            ifs.read(reinterpret_cast<char*>(hv.data()), std::streamsize(sz * 4));
            return hv;
        };
        auto cp_exact = [&](ParamT* p) {
            auto hv = rd_vec();
            if (hv.size() != p->n) throw std::runtime_error("warm_from_v2a size mismatch: " + p->nm);
            CK(cudaMemcpy(p->w, hv.data(), p->n * 4, cudaMemcpyHostToDevice));
        };
        // 1. Codebook: copy 0..16383 verbatim, fill 3 cosets with unit_norm(C[k] + 0.05*randn)
        auto cb_old = rd_vec();
        if (cb_old.size() != size_t(R4_K_CB_LEG) * R4_TILE_D) throw std::runtime_error("bad v2a cb size");
        std::vector<float> cb_new(size_t(R4_K_CB) * R4_TILE_D);
        std::mt19937 rng(0x20261226u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int k = 0; k < R4_K_CB_LEG; ++k) {
            const float* src = cb_old.data() + size_t(k) * R4_TILE_D;
            std::memcpy(cb_new.data() + size_t(k) * R4_TILE_D, src, R4_TILE_D * 4);
            for (int c = 1; c < 4; ++c) {
                float* dst = cb_new.data() + size_t(c * R4_K_CB_LEG + k) * R4_TILE_D;
                float ss = 0.0f;
                for (int j = 0; j < R4_TILE_D; ++j) { float v = src[j] + 0.05f * nd(rng); dst[j] = v; ss += v * v; }
                float inv = 1.0f / std::sqrt(ss + 1e-12f);
                for (int j = 0; j < R4_TILE_D; ++j) dst[j] *= inv;
            }
        }
        CK(cudaMemcpy(cb.C.w, cb_new.data(), cb_new.size() * 4, cudaMemcpyHostToDevice));

        // 2. Blocks 0..7 + Cl+(0,6) routers
        for (int b = 0; b < R4_N_BLK; ++b) {
            cp_exact(blk[b].ln1); cp_exact(blk[b].wq); cp_exact(blk[b].wk); cp_exact(blk[b].wv); cp_exact(blk[b].wo);
            cp_exact(blk[b].g_s3); cp_exact(blk[b].w1_wd); cp_exact(blk[b].w2_wd);
            cp_exact(blk[b].omega); cp_exact(blk[b].kura_k); cp_exact(blk[b].g_v11f);
            if (blk[b].s_inter > 0) {
                cp_exact(blk[b].ln2); cp_exact(blk[b].ln2_out); cp_exact(blk[b].wg); cp_exact(blk[b].wu); cp_exact(blk[b].wd);
            }
        }
        for (int m = 0; m < R4_N_UP_M; ++m)  cp_exact(clr_up[m].W_cl);
        for (int m = 0; m < R4_N_MID_M; ++m) cp_exact(clr_mid[m].W_cl);

        // 3. MoE banks: stash old R and tile_s while skipping shadow W.w
        const int n_banks = R4_N_MOE_UP + R4_N_MOE_LO;
        std::vector<std::vector<float>> old_R(n_banks), old_ts_g(n_banks), old_ts_u(n_banks), old_ts_d(n_banks);
        auto read_bank = [&](int bi, R4Moe2IParams& mp) {
            cp_exact(mp.ln);
            old_R[bi] = rd_vec();
            (void)rd_vec(); old_ts_g[bi] = rd_vec(); // skip Wgm.W, read Wgm.ts
            (void)rd_vec(); old_ts_u[bi] = rd_vec(); // skip Wum.W, read Wum.ts
            (void)rd_vec(); old_ts_d[bi] = rd_vec(); // skip Wdm.W, read Wdm.ts
            cp_exact(mp.gate_sc);
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) read_bank(b, moe_up[b]);
        for (int b = 0; b < R4_N_MOE_LO; ++b) read_bank(R4_N_MOE_UP + b, moe_lo[b]);

        // 4. MTP + output norms
        for (int k = 0; k < N_MTP; ++k) { cp_exact(mtp[k].A); cp_exact(mtp[k].B); cp_exact(mtp[k].sc); }
        cp_exact(w_up_inj); cp_exact(ln_out); cp_exact(sc_out); cp_exact(b_out);

        // 5. Read old tile_id/tile_g and expand 2T(24) -> 2I(120) across 5 cosets
        float sd_u = 1.0f / std::sqrt(float(D));
        auto expand_mat = [&](R4UortMat& um, int re, const std::vector<float>& ts_old) {
            int nt_exp = (re / 8) * um.nt_c;
            int nt_old = R4_N_2T_LEG * nt_exp;
            if (int(ts_old.size()) != nt_old) throw std::runtime_error("warm_from_v2a ts size mismatch");
            std::vector<uint16_t> id_old(nt_old), id_new(size_t(R4_N_2I) * nt_exp);
            std::vector<uint8_t>  g_old(nt_old),  g_new(size_t(R4_N_2I) * nt_exp);
            std::vector<float>    s_new(size_t(R4_N_2I) * nt_exp);
            ifs.read(reinterpret_cast<char*>(id_old.data()), std::streamsize(id_old.size() * 2));
            ifs.read(reinterpret_cast<char*>(g_old.data()),  std::streamsize(g_old.size()));
            for (int c = 0; c < 5; ++c) {
                for (int e = 0; e < R4_N_2T_LEG; ++e) {
                    size_t dst_off = size_t(c * R4_N_2T_LEG + e) * nt_exp;
                    size_t src_off = size_t(e) * nt_exp;
                    for (int t = 0; t < nt_exp; ++t) {
                        uint16_t tid = id_old[src_off + t];
                        if (c >= 1 && c <= 3) tid = uint16_t(tid + c * R4_K_CB_LEG);
                        id_new[dst_off + t] = tid;
                        g_new[dst_off + t]  = g_old[src_off + t];
                        float s = ts_old[src_off + t];
                        if (c == 4) s *= (1.0f + 0.02f * nd(rng));
                        s_new[dst_off + t] = s;
                    }
                }
            }
            CK(cudaMemcpy(um.tile_id, id_new.data(), id_new.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(um.tile_g,  g_new.data(),  g_new.size(),      cudaMemcpyHostToDevice));
            CK(cudaMemcpy(um.tile_s.w, s_new.data(), s_new.size() * 4,  cudaMemcpyHostToDevice));
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) {
            expand_mat(moe_up[b].Wgm, moe_up[b].r_e, old_ts_g[b]);
            expand_mat(moe_up[b].Wum, moe_up[b].r_e, old_ts_u[b]);
            expand_mat(moe_up[b].Wdm, moe_up[b].r_e, old_ts_d[b]);
        }
        for (int b = 0; b < R4_N_MOE_LO; ++b) {
            int bi = R4_N_MOE_UP + b;
            expand_mat(moe_lo[b].Wgm, moe_lo[b].r_e, old_ts_g[bi]);
            expand_mat(moe_lo[b].Wum, moe_lo[b].r_e, old_ts_u[bi]);
            expand_mat(moe_lo[b].Wdm, moe_lo[b].r_e, old_ts_d[bi]);
        }

        // 6. Cl+(0,6) router biases verbatim
        auto rb = [&](Cl06Router& cr) {
            std::vector<float> hb(N_CL); ifs.read(reinterpret_cast<char*>(hb.data()), N_CL*4);
            CK(cudaMemcpy(cr.d_bias, hb.data(), N_CL*4, cudaMemcpyHostToDevice));
        };
        for (int m = 0; m < R4_N_UP_M; ++m) rb(clr_up[m]);
        for (int m = 0; m < R4_N_MID_M; ++m) rb(clr_mid[m]);

        // 7. MoE routers R + biases d_b: coset 0 bias 0.0f, cosets 1..4 perturbed R & bias -0.25f
        auto expand_rtr = [&](int bi, R4Moe2IParams& mp) {
            std::vector<float> b_old(R4_N_2T_LEG), b_new(R4_N_2I);
            ifs.read(reinterpret_cast<char*>(b_old.data()), R4_N_2T_LEG * 4);
            std::vector<float> R_new(size_t(R4_N_2I) * D);
            for (int c = 0; c < 5; ++c) {
                for (int e = 0; e < R4_N_2T_LEG; ++e) {
                    int en = c * R4_N_2T_LEG + e;
                    const float* sr = old_R[bi].data() + size_t(e) * D;
                    float* dr = R_new.data() + size_t(en) * D;
                    for (int d = 0; d < D; ++d) dr[d] = (c == 0) ? sr[d] : (sr[d] + 0.02f * sd_u * nd(rng));
                    b_new[en] = (c == 0) ? 0.0f : -0.25f;
                }
            }
            CK(cudaMemcpy(mp.R->w, R_new.data(), R_new.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(mp.d_b, b_new.data(), R4_N_2I * 4, cudaMemcpyHostToDevice));
        };
        for (int b = 0; b < R4_N_MOE_UP; ++b) expand_rtr(b, moe_up[b]);
        for (int b = 0; b < R4_N_MOE_LO; ++b) expand_rtr(R4_N_MOE_UP + b, moe_lo[b]);
        cb.quantize(true);
        printf("[WARM-START] Expanded 2T(24)/K=16384 -> 2I(120)/K=65536 from %s (coset 0 bias 0.0f, 1..4 bias -0.25f, rtr_scale=0.125)\n", path.c_str());
    }
};

// -----------------------------------------------------------------------------
// Activations & Workspace (SINGLE shared s_hist_tmp -> 18x lower VRAM!)
// -----------------------------------------------------------------------------
struct R4BlockActs {
    int s_inter = 1024;
    float *xn, *ir1, *Q, *K, *V, *R_hist, *inv_n_hist, *Qr, *Kr, *T_s3;
    uint8_t *qi, *ki; float *qg, *kg, *save_s, *save_w, *save_sum;
    float *s3_o, *v11_o, *comb_o, *ao, *x_mid, *xn2, *ir2, *fg, *fu, *fh, *fd, *fd_norm, *ir2_out, *out;
    float *x_in_cl, *cl_logits, *cl_g, *y_blk_unrot; int *cl_f;
    std::vector<void*> _allocs;
    void alloc(int T, int si) {
        s_inter = si;
        auto af = [&](float** p, size_t n) { CK(cudaMalloc(p, n*4)); _allocs.push_back(*p); };
        auto au = [&](uint8_t** p, size_t n) { CK(cudaMalloc(p, n)); _allocs.push_back(*p); };
        af(&xn, size_t(T)*D); af(&ir1, T);
        af(&Q, size_t(T)*R4_R_ATTN); af(&K, size_t(T)*R4_R_ATTN); af(&V, size_t(T)*R4_R_ATTN);
        af(&R_hist, size_t(T)*R4_H_S3*4); af(&inv_n_hist, size_t(T)*R4_H_S3);
        af(&Qr, size_t(T)*R4_R_ATTN); af(&Kr, size_t(T)*R4_R_ATTN); af(&T_s3, R4_H_S3*120);
        au(&qi, size_t(T)*R4_H_S3*R4_NB_H); au(&ki, size_t(T)*R4_H_S3*R4_NB_H);
        af(&qg, size_t(T)*R4_H_S3*R4_NB_H); af(&kg, size_t(T)*R4_H_S3*R4_NB_H);
        af(&save_s, size_t(T)*R4_H_S3*R4_S3_WIN); af(&save_w, size_t(T)*R4_H_S3*R4_S3_WIN);
        af(&save_sum, size_t(T)*R4_H_S3);
        af(&s3_o, size_t(T)*R4_R_ATTN); af(&v11_o, size_t(T)*R4_R_ATTN); af(&comb_o, size_t(T)*R4_R_ATTN);
        af(&ao, size_t(T)*D); af(&x_mid, size_t(T)*D);
        if (si > 0) {
            af(&xn2, size_t(T)*D); af(&ir2, T);
            af(&fg, size_t(T)*si); af(&fu, size_t(T)*si); af(&fh, size_t(T)*si);
            af(&fd, size_t(T)*D); af(&fd_norm, size_t(T)*D); af(&ir2_out, T); af(&out, size_t(T)*D);
        } else {
            xn2 = ir2 = fg = fu = fh = fd = fd_norm = ir2_out = nullptr;
            out = x_mid;
        }
        af(&x_in_cl, size_t(T)*D); af(&cl_logits, size_t(T)*N_CL); af(&cl_g, T);
        CK(cudaMalloc(&cl_f, size_t(T)*4)); _allocs.push_back(cl_f); af(&y_blk_unrot, size_t(T)*D);
    }
    void free_all() { for (void* p : _allocs) cudaFree(p); _allocs.clear(); }
};
struct R4Moe2IActs {
    int r_e = 112;
    float *xn, *ir, *scores, *slot_w, *X_buck, *fg_buck, *fu_buck, *fh_buck, *Y_buck, *y_raw, *y_norm, *ir_out, *out;
    int *idx, *slots, *inv_pos;
    int h_off[R4_N_2I + 1];
    std::vector<void*> _allocs;
    void alloc(int N, int re) {
        r_e = re;
        int n_slots = N * R4_K_MOE;
        auto af = [&](float** p, size_t n) { CK(cudaMalloc(p, n*4)); _allocs.push_back(*p); };
        auto ai = [&](int** p, size_t n)   { CK(cudaMalloc(p, n*4)); _allocs.push_back(*p); };
        af(&xn, size_t(N)*D); af(&ir, N);
        af(&scores, size_t(N)*R4_N_2I);
        ai(&idx, n_slots); ai(&slots, n_slots); ai(&inv_pos, n_slots);
        af(&slot_w, n_slots);
        af(&X_buck, size_t(n_slots)*D);
        af(&fg_buck, size_t(n_slots)*re); af(&fu_buck, size_t(n_slots)*re); af(&fh_buck, size_t(n_slots)*re);
        af(&Y_buck, size_t(n_slots)*D);
        af(&y_raw, size_t(N)*D); af(&y_norm, size_t(N)*D); af(&ir_out, N);
        af(&out, size_t(N)*D);
        std::memset(h_off, 0, sizeof(h_off));
    }
    void free_all() { for (void* p : _allocs) cudaFree(p); _allocs.clear(); }
};
struct R4SeqMeta {
    int T = 0, T_up = 0, n_seqs = 0, n_up_seqs = 0;
    int *d_soff, *d_slen, *d_sid, *d_pos, *d_uoff, *d_ulen, *d_usid;
    void alloc_max(int max_T, int max_seqs) {
        CK(cudaMalloc(&d_soff, max_seqs*4)); CK(cudaMalloc(&d_slen, max_seqs*4));
        CK(cudaMalloc(&d_sid, max_T*4)); CK(cudaMalloc(&d_pos, max_T*4));
        CK(cudaMalloc(&d_uoff, max_seqs*4)); CK(cudaMalloc(&d_ulen, max_seqs*4));
        CK(cudaMalloc(&d_usid, (max_T/R4_CHUNK_S)*4));
    }
    void upload(const std::vector<int>& soff, const std::vector<int>& slen, int T_in) {
        T = T_in; T_up = T_in / R4_CHUNK_S; n_seqs = int(soff.size()); n_up_seqs = n_seqs;
        std::vector<int> sid(T, 0), pos(T, 0), uoff(n_seqs), ulen(n_seqs), usid(T_up, 0);
        for (int s = 0; s < n_seqs; ++s) {
            for (int p = 0; p < slen[s]; ++p) { sid[soff[s]+p] = s; pos[soff[s]+p] = p; }
            uoff[s] = soff[s] / R4_CHUNK_S; ulen[s] = slen[s] / R4_CHUNK_S;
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
struct R4WS {
    float *emb, *h_up_pool, *h_up_cur[R4_N_UP_M+1], *h_up_moe_in[R4_N_MOE_UP];
    float *h_inj, *h_mid_cur[R4_N_MID_M+1], *h_mid_moe_in[R4_N_MOE_LO];
    float *h_norm, *ir_out, *h_final, *hc, *Z, *logits;
    R4BlockActs ba_bot, ba_up[R4_N_UP_M], ba_mid[R4_N_MID_M], ba_top;
    R4Moe2IActs ma_up[R4_N_MOE_UP], ma_lo[R4_N_MOE_LO];
    MtpActs mtpa[N_MTP];
    __half* s_hist_tmp = nullptr; // SINGLE shared V11-F recompute buffer!
    // ONE shared UOR-ADDR on-the-fly reconstruction scratch pair (~630 MiB total instead of ~9 GiB!)
    float *d_W_hat_g, *d_W_hat_u, *d_W_hat_d;
    float *d_dW_hat_g, *d_dW_hat_u, *d_dW_hat_d;
    float *d_buf0, *d_buf1, *d_buf_up, *d_buf_cl, *d_buf_m;
    float *d_ao, *d_Q, *d_K, *d_V, *d_R_hist, *d_T_s3;
    float *d_fh, *d_fg, *d_fu, *d_cl_g, *d_cl_logits;
    float *d_s, *d_sw, *d_dY_buck, *d_dX_buck, *d_dfh_buck, *d_dfg_buck, *d_dfu_buck;
    float *d_Z, *d_H, *d_Xup;
    float *d_mtp_pre, *d_mtp_h, *d_mtp_b, *d_s3_ds;
    int *d_cnt, *d_off, *d_cur;
    double *d_loss, *d_ce, *d_gnorm, *d_mtp_loss, *d_vq;

    std::vector<void*> _allocs;
    void alloc(int T) {
        int T_up = T / R4_CHUNK_S;
        size_t max_nslots = size_t(T) * R4_K_MOE;
        size_t max_buck_h = std::max(size_t(T_up) * R4_K_MOE * R4_RE_UP, size_t(T) * R4_K_MOE * R4_RE_LO);
        size_t max_bank_w = size_t(R4_N_2I) * R4_RE_UP * D;
        auto af = [&](float** p, size_t n) { CK(cudaMalloc(p, n*4)); _allocs.push_back(*p); };
        auto am = [&](void** p, size_t b) { CK(cudaMalloc(p, b)); _allocs.push_back(*p); };
        af(&emb, size_t(T)*D); af(&h_up_pool, size_t(T_up)*D);
        for (int m = 0; m <= R4_N_UP_M; ++m) af(&h_up_cur[m], size_t(T_up)*D);
        for (int b = 0; b < R4_N_MOE_UP; ++b) af(&h_up_moe_in[b], size_t(T_up)*D);
        af(&h_inj, size_t(T)*D);
        for (int m = 0; m <= R4_N_MID_M; ++m) af(&h_mid_cur[m], size_t(T)*D);
        for (int b = 0; b < R4_N_MOE_LO; ++b) af(&h_mid_moe_in[b], size_t(T)*D);
        af(&h_norm, size_t(T)*D); af(&ir_out, T); af(&h_final, size_t(T)*D);
        af(&hc, size_t(T)*D); af(&Z, size_t(T)*RO_DIM); af(&logits, size_t(T)*V32);
        ba_bot.alloc(T, 512);
        for (int m = 0; m < R4_N_UP_M; ++m) ba_up[m].alloc(T_up, 0);
        for (int m = 0; m < R4_N_MID_M; ++m) ba_mid[m].alloc(T, 0);
        ba_top.alloc(T, 512);
        for (int b = 0; b < R4_N_MOE_UP; ++b) ma_up[b].alloc(T_up, R4_RE_UP);
        for (int b = 0; b < R4_N_MOE_LO; ++b) ma_lo[b].alloc(T, R4_RE_LO);
        for (int k = 0; k < N_MTP; ++k) {
            af(&mtpa[k].pre, size_t(T)*MTP_R); af(&mtpa[k].h, size_t(T)*MTP_R); af(&mtpa[k].bout, size_t(T)*D);
            af(&mtpa[k].h_mtp, size_t(T)*D); af(&mtpa[k].Z, size_t(T)*RO_DIM); af(&mtpa[k].logits, size_t(T)*V32);
        }
        am((void**)&s_hist_tmp, size_t(T) * R4_H_S3 * R4_HD * R4_HD * 2);
        af(&d_W_hat_g, max_bank_w);  af(&d_W_hat_u, max_bank_w);  af(&d_W_hat_d, max_bank_w);
        af(&d_dW_hat_g, max_bank_w); af(&d_dW_hat_u, max_bank_w); af(&d_dW_hat_d, max_bank_w);
        af(&d_buf0, size_t(T)*D); af(&d_buf1, size_t(T)*D); af(&d_buf_up, size_t(T)*D);
        af(&d_buf_cl, size_t(T)*D); af(&d_buf_m, size_t(T)*D);
        af(&d_ao, size_t(T)*D); af(&d_Q, size_t(T)*R4_R_ATTN); af(&d_K, size_t(T)*R4_R_ATTN); af(&d_V, size_t(T)*R4_R_ATTN);
        af(&d_R_hist, size_t(T)*R4_H_S3*4); af(&d_T_s3, R4_H_S3*120);
        af(&d_fh, size_t(T)*1024); af(&d_fg, size_t(T)*1024); af(&d_fu, size_t(T)*1024);
        af(&d_cl_g, T); af(&d_cl_logits, size_t(T)*N_CL);
        af(&d_s, size_t(T)*R4_N_2I); af(&d_sw, max_nslots);
        af(&d_dY_buck, max_nslots * D); af(&d_dX_buck, max_nslots * D);
        af(&d_dfh_buck, max_buck_h); af(&d_dfg_buck, max_buck_h); af(&d_dfu_buck, max_buck_h);
        af(&d_Z, size_t(T)*RO_DIM); af(&d_H, size_t(T)*D);
        af(&d_Xup, size_t(T_up)*D);
        af(&d_mtp_pre, size_t(T)*MTP_R); af(&d_mtp_h, size_t(T)*MTP_R); af(&d_mtp_b, size_t(T)*D);
        af(&d_s3_ds, size_t(T)*R4_H_S3*R4_S3_WIN);
        am((void**)&d_cnt, R4_N_2I*4); am((void**)&d_off, (R4_N_2I+1)*4);
        am((void**)&d_cur, R4_N_2I*4);
        am((void**)&d_loss, 8); am((void**)&d_ce, 8); am((void**)&d_gnorm, 8);
        am((void**)&d_mtp_loss, 8); am((void**)&d_vq, 8);
    }
    void free_all() {
        ba_bot.free_all(); ba_top.free_all();
        for (int m = 0; m < R4_N_UP_M; ++m) ba_up[m].free_all();
        for (int m = 0; m < R4_N_MID_M; ++m) ba_mid[m].free_all();
        for (int b = 0; b < R4_N_MOE_UP; ++b) ma_up[b].free_all();
        for (int b = 0; b < R4_N_MOE_LO; ++b) ma_lo[b].free_all();
        for (void* p : _allocs) cudaFree(p);
        _allocs.clear();
    }
};

// -----------------------------------------------------------------------------
// Forward & Backward Passes (per-stage s_hist recomputation)
// -----------------------------------------------------------------------------
static void r4v1_blk_fwd(cublasHandle_t cub, const R4BlockParams& bp, R4BlockActs& ba,
                         const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid,
                         int n_seqs, bool ste, int l_max, bool freeze, bool zero_wigner) {
    int si = bp.s_inter;
    k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, ba.xn, ba.ir1, T, D, RMS_EPS);
    gemm_f32(cub, ba.xn, get_w_cached(bp.wq, ste), ba.Q, T, R4_R_ATTN, D);
    gemm_f32(cub, ba.xn, get_w_cached(bp.wk, ste), ba.K, T, R4_R_ATTN, D);
    gemm_f32(cub, ba.xn, get_w_cached(bp.wv, ste), ba.V, T, R4_R_ATTN, D);
    k_rotor_kuramoto_fwd<<<n_seqs, R4_H_S3>>>(bp.omega->w, bp.kura_k->w, d_soff, d_slen, ba.R_hist, ba.inv_n_hist, n_seqs);
    size_t nb_all = size_t(T) * R4_H_S3 * R4_NB_H;
    k_r4v1_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(ba.Q, ba.R_hist, ba.Qr, T);
    k_r4v1_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(ba.K, ba.R_hist, ba.Kr, T);
    k_r4v1_wigner_contract_fwd<<<R4_H_S3, 120>>>(bp.g_s3->w, bp.w1_wd->w, bp.w2_wd->w, ba.T_s3, l_max, zero_wigner ? 1 : 0);
    k_encode_2i<<<(nb_all+255)/256, 256>>>(ba.Qr, ba.qi, ba.qg, T, R4_R_ATTN, freeze ? 1 : 0);
    k_encode_2i<<<(nb_all+255)/256, 256>>>(ba.Kr, ba.ki, ba.kg, T, R4_R_ATTN, freeze ? 1 : 0);
    k_r4v1_s3_fwd<<<dim3(T, R4_H_S3), 128>>>(ba.qi, ba.qg, ba.ki, ba.kg, ba.V, ba.T_s3, d_sid, ba.s3_o, ba.save_s, ba.save_w, ba.save_sum, T);
    k_r4v1_v11f_fwd<<<dim3(n_seqs, R4_H_S3), R4_HD>>>(ba.Qr, ba.Kr, ba.V, bp.g_v11f->w, d_soff, d_slen, ba.v11_o, nullptr, n_seqs);
    k_add<<<(size_t(T)*R4_R_ATTN+255)/256, 256>>>(ba.s3_o, ba.v11_o, ba.comb_o, size_t(T)*R4_R_ATTN);
    gemm_f32(cub, ba.comb_o, get_w_cached(bp.wo, ste), ba.ao, T, D, R4_R_ATTN);
    k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, ba.ao, ba.x_mid, size_t(T)*D);
    if (si == 0) return;
    k_rmsnorm_fwd<<<T, 256>>>(ba.x_mid, bp.ln2->w, ba.xn2, ba.ir2, T, D, RMS_EPS);
    gemm_f32(cub, ba.xn2, get_w_cached(bp.wg, ste), ba.fg, T, si, D);
    gemm_f32(cub, ba.xn2, get_w_cached(bp.wu, ste), ba.fu, T, si, D);
    k_r4v2_reglu_fwd<<<(size_t(T)*si+255)/256, 256>>>(ba.fg, ba.fu, ba.fh, size_t(T)*si);
    gemm_f32(cub, ba.fh, get_w_cached(bp.wd, ste), ba.fd, T, D, si);
    k_rmsnorm_fwd<<<T, 256>>>(ba.fd, bp.ln2_out->w, ba.fd_norm, ba.ir2_out, T, D, RMS_EPS);
    k_add<<<(size_t(T)*D+255)/256, 256>>>(ba.x_mid, ba.fd_norm, ba.out, size_t(T)*D);
}

static void r4v1_blk_bwd(cublasHandle_t cub, const R4BlockParams& bp, const R4BlockActs& ba, R4WS& W,
                         const float* d_in_act, const float* d_out_g, float* d_in_g,
                         int T, const int* d_soff, const int* d_slen, const int* d_sid,
                         int n_seqs, bool ste, int l_max, float s3_sob, bool zero_wigner) {
    int si = bp.s_inter;
    CK(cudaMemcpy(W.d_buf1, d_out_g, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    if (si > 0) {
        CK(cudaMemset(W.d_ao, 0, size_t(T)*D*4));
        k_rmsnorm_bwd<<<T, 256>>>(d_out_g, ba.fd, bp.ln2_out->w, ba.ir2_out, W.d_ao, bp.ln2_out->g, T, D);
        gemm_at_b_add(cub, W.d_ao, ba.fh, bp.wd->g, T, D, si, 1.0f);
        gemm_a_b_add(cub, W.d_ao, get_w_cached(bp.wd, ste), W.d_fh, T, si, D, 0.0f);
        k_r4v2_reglu_bwd<<<(size_t(T)*si+255)/256, 256>>>(W.d_fh, ba.fg, ba.fu, W.d_fg, W.d_fu, size_t(T)*si);
        gemm_at_b_add(cub, W.d_fg, ba.xn2, bp.wg->g, T, si, D, 1.0f);
        gemm_at_b_add(cub, W.d_fu, ba.xn2, bp.wu->g, T, si, D, 1.0f);
        gemm_a_b_add(cub, W.d_fg, get_w_cached(bp.wg, ste), W.d_ao, T, D, si, 0.0f);
        gemm_a_b_add(cub, W.d_fu, get_w_cached(bp.wu, ste), W.d_ao, T, D, si, 1.0f);
        k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, ba.x_mid, bp.ln2->w, ba.ir2, W.d_buf1, bp.ln2->g, T, D);
    }
    CK(cudaMemcpy(d_in_g, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    gemm_at_b_add(cub, W.d_buf1, ba.comb_o, bp.wo->g, T, D, R4_R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_buf1, get_w_cached(bp.wo, ste), W.d_Q, T, R4_R_ATTN, D, 0.0f);
    CK(cudaMemcpy(W.d_ao, W.d_Q, size_t(T)*R4_R_ATTN*4, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(W.d_Q, 0, size_t(T)*R4_R_ATTN*4));
    CK(cudaMemset(W.d_K, 0, size_t(T)*R4_R_ATTN*4));
    CK(cudaMemset(W.d_V, 0, size_t(T)*R4_R_ATTN*4));
    CK(cudaMemset(W.d_T_s3, 0, R4_H_S3*120*4));
    k_r4v1_s3_bwd_q<<<dim3(T, R4_H_S3), 128>>>(W.d_ao, ba.Qr, ba.V, ba.qi, ba.qg, ba.ki, ba.kg, ba.T_s3, ba.save_s, ba.save_w, ba.save_sum, d_sid, W.d_Q, W.d_T_s3, W.d_s3_ds, T);
    k_r4v1_s3_bwd_kv<<<dim3(T, R4_H_S3), R4_HD>>>(W.d_ao, ba.Kr, ba.qi, ba.qg, ba.ki, ba.kg, ba.T_s3, ba.save_w, W.d_s3_ds, d_sid, W.d_K, W.d_V, T);
    k_r4v1_wigner_contract_bwd<<<R4_H_S3, 64>>>(W.d_T_s3, bp.g_s3->w, bp.w1_wd->w, bp.w2_wd->w, bp.g_s3->g, bp.w1_wd->g, bp.w2_wd->g, l_max, s3_sob, zero_wigner ? 1 : 0);
    // Recompute s_hist into SINGLE shared buffer, then run V11-F backward!
    k_r4v1_v11f_fwd<<<dim3(n_seqs, R4_H_S3), R4_HD>>>(ba.Qr, ba.Kr, ba.V, bp.g_v11f->w, d_soff, d_slen, nullptr, W.s_hist_tmp, n_seqs);
    k_r4v1_v11f_bwd<<<dim3(n_seqs, R4_H_S3), R4_HD>>>(W.d_ao, ba.Qr, ba.Kr, ba.V, bp.g_v11f->w, W.s_hist_tmp, d_soff, d_slen, W.d_Q, W.d_K, W.d_V, bp.g_v11f->g, n_seqs);
    CK(cudaMemset(W.d_R_hist, 0, size_t(T)*R4_H_S3*4*4));
    CK(cudaMemset(W.d_fg, 0, size_t(T)*R4_R_ATTN*4));
    CK(cudaMemset(W.d_fu, 0, size_t(T)*R4_R_ATTN*4));
    size_t nb_all = size_t(T) * R4_H_S3 * R4_NB_H;
    k_r4v1_rotor_apply_bwd<<<(nb_all+255)/256, 256>>>(W.d_Q, ba.Q, ba.R_hist, W.d_fg, W.d_R_hist, T);
    k_r4v1_rotor_apply_bwd<<<(nb_all+255)/256, 256>>>(W.d_K, ba.K, ba.R_hist, W.d_fu, W.d_R_hist, T);
    k_rotor_kuramoto_bwd<<<n_seqs, R4_H_S3>>>(W.d_R_hist, ba.R_hist, ba.inv_n_hist, bp.omega->w, bp.kura_k->w, d_soff, d_slen, bp.omega->g, bp.kura_k->g, n_seqs);
    gemm_at_b_add(cub, W.d_fg, ba.xn, bp.wq->g, T, R4_R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, W.d_fu, ba.xn, bp.wk->g, T, R4_R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, W.d_V,  ba.xn, bp.wv->g, T, R4_R_ATTN, D, 1.0f);
    gemm_a_b_add(cub, W.d_fg, get_w_cached(bp.wq, ste), W.d_ao, T, D, R4_R_ATTN, 0.0f);
    gemm_a_b_add(cub, W.d_fu, get_w_cached(bp.wk, ste), W.d_ao, T, D, R4_R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_V,  get_w_cached(bp.wv, ste), W.d_ao, T, D, R4_R_ATTN, 1.0f);
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, d_in_act, bp.ln1->w, ba.ir1, d_in_g, bp.ln1->g, T, D);
}

static void r4v2b_moe_fwd(cublasHandle_t cub, const R4Codebook& cb, const R4Moe2IParams& mp, R4Moe2IActs& ma, R4WS& W,
                          const float* d_in, int N, bool ste, bool rec_hits, bool freeze,
                          bool shuf_exp, bool zero_moe, int shuf_tile_seed, bool clear_hits = true) {
    int re = mp.r_e, n_slots = N * R4_K_MOE;
    k_rmsnorm_fwd<<<N, 256>>>(d_in, mp.ln->w, ma.xn, ma.ir, N, D, RMS_EPS);
    gemm_f32(cub, ma.xn, get_w_cached(mp.R, ste), ma.scores, N, R4_N_2I, D);
    if (rec_hits && clear_hits) CK(cudaMemset(mp.d_h, 0, R4_N_2I*4));
    k_r4v2b_2i_route_fwd<<<N, 1>>>(ma.scores, mp.d_b, ma.idx, ma.slot_w,
                                   rec_hits ? mp.d_h : nullptr, N, freeze ? 1 : 0, shuf_exp ? 1 : 0);
    if (!freeze) {
        CK(cudaMemset(W.d_cnt, 0, R4_N_2I*4));
        k_r4v1_bucket_count<<<(n_slots+255)/256, 256>>>(ma.idx, W.d_cnt, n_slots);
        k_r4v1_bucket_prefix<<<1, 1>>>(W.d_cnt, W.d_off, W.d_cur, R4_N_2I);
        k_r4v2_bucket_scatter_inv<<<(n_slots+255)/256, 256>>>(ma.idx, W.d_cur, ma.slots, ma.inv_pos, n_slots);
        CK(cudaMemcpy(ma.h_off, W.d_off, (R4_N_2I + 1) * 4, cudaMemcpyDeviceToHost));
    }
    if (!zero_moe) {
        mp.Wgm.reconstruct(cb, W.d_W_hat_g, shuf_tile_seed ? (shuf_tile_seed) : 0);
        mp.Wum.reconstruct(cb, W.d_W_hat_u, shuf_tile_seed ? (shuf_tile_seed + 7) : 0);
        mp.Wdm.reconstruct(cb, W.d_W_hat_d, shuf_tile_seed ? (shuf_tile_seed + 13) : 0);
        k_r4v2_gather_x<<<(size_t(n_slots)*D+255)/256, 256>>>(ma.xn, ma.slots, ma.X_buck, n_slots, D);
        for (int e = 0; e < R4_N_2I; ++e) {
            int off = ma.h_off[e], m = ma.h_off[e+1] - off;
            if (m <= 0) continue;
            gemm_f32(cub, ma.X_buck + size_t(off)*D, W.d_W_hat_g + size_t(e*re)*D, ma.fg_buck + size_t(off)*re, m, re, D);
            gemm_f32(cub, ma.X_buck + size_t(off)*D, W.d_W_hat_u + size_t(e*re)*D, ma.fu_buck + size_t(off)*re, m, re, D);
        }
        k_r4v2_reglu_fwd<<<(size_t(n_slots)*re+255)/256, 256>>>(ma.fg_buck, ma.fu_buck, ma.fh_buck, size_t(n_slots)*re);
        for (int e = 0; e < R4_N_2I; ++e) {
            int off = ma.h_off[e], m = ma.h_off[e+1] - off;
            if (m <= 0) continue;
            gemm_a_b_add(cub, ma.fh_buck + size_t(off)*re, W.d_W_hat_d + size_t(e*re)*D, ma.Y_buck + size_t(off)*D, m, D, re, 0.0f);
        }
        k_r4v2_moe_unbucket_sum_fwd<<<(size_t(N)*D+255)/256, 256>>>(ma.Y_buck, ma.inv_pos, ma.slot_w, ma.y_raw, N, D);
        k_rmsnorm_fwd<<<N, 256>>>(ma.y_raw, mp.gate_sc->w, ma.y_norm, ma.ir_out, N, D, RMS_EPS);
        k_add<<<(size_t(N)*D+255)/256, 256>>>(d_in, ma.y_norm, ma.out, size_t(N)*D);
    } else {
        CK(cudaMemcpy(ma.out, d_in, size_t(N)*D*4, cudaMemcpyDeviceToDevice));
    }
}

static void r4v2b_moe_bwd(cublasHandle_t cub, const R4Codebook& cb, const R4Moe2IParams& mp, const R4Moe2IActs& ma, R4WS& W,
                          const float* d_in, const float* d_out_g, float* d_in_g, int N, bool ste) {
    int re = mp.r_e, n_slots = N * R4_K_MOE;
    mp.Wgm.reconstruct(cb, W.d_W_hat_g, 0);
    mp.Wum.reconstruct(cb, W.d_W_hat_u, 0);
    mp.Wdm.reconstruct(cb, W.d_W_hat_d, 0);
    CK(cudaMemcpy(d_in_g, d_out_g, size_t(N)*D*4, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(W.d_buf_m, 0, size_t(N)*D*4));
    k_rmsnorm_bwd<<<N, 256>>>(d_out_g, ma.y_raw, mp.gate_sc->w, ma.ir_out, W.d_buf_m, mp.gate_sc->g, N, D);
    k_r4v2_moe_unbucket_bwd_raw<<<N, 256>>>(W.d_buf_m, ma.Y_buck, ma.inv_pos, ma.slot_w, W.d_dY_buck, W.d_sw, N, D);
    CK(cudaMemset(W.d_dW_hat_g, 0, mp.Wgm.n_elem * 4));
    CK(cudaMemset(W.d_dW_hat_u, 0, mp.Wum.n_elem * 4));
    CK(cudaMemset(W.d_dW_hat_d, 0, mp.Wdm.n_elem * 4));
    for (int e = 0; e < R4_N_2I; ++e) {
        int off = ma.h_off[e], m = ma.h_off[e+1] - off;
        if (m <= 0) continue;
        gemm_f32(cub, W.d_dY_buck + size_t(off)*D, W.d_W_hat_d + size_t(e*re)*D, W.d_dfh_buck + size_t(off)*re, m, re, D);
        gemm_at_b_add(cub, ma.fh_buck + size_t(off)*re, W.d_dY_buck + size_t(off)*D, W.d_dW_hat_d + size_t(e*re)*D, m, re, D, 1.0f);
    }
    k_r4v2_reglu_bwd<<<(size_t(n_slots)*re+255)/256, 256>>>(W.d_dfh_buck, ma.fg_buck, ma.fu_buck, W.d_dfg_buck, W.d_dfu_buck, size_t(n_slots)*re);
    for (int e = 0; e < R4_N_2I; ++e) {
        int off = ma.h_off[e], m = ma.h_off[e+1] - off;
        if (m <= 0) continue;
        gemm_at_b_add(cub, W.d_dfg_buck + size_t(off)*re, ma.X_buck + size_t(off)*D, W.d_dW_hat_g + size_t(e*re)*D, m, re, D, 1.0f);
        gemm_at_b_add(cub, W.d_dfu_buck + size_t(off)*re, ma.X_buck + size_t(off)*D, W.d_dW_hat_u + size_t(e*re)*D, m, re, D, 1.0f);
        gemm_a_b_add(cub, W.d_dfg_buck + size_t(off)*re, W.d_W_hat_g + size_t(e*re)*D, W.d_dX_buck + size_t(off)*D, m, D, re, 0.0f);
        gemm_a_b_add(cub, W.d_dfu_buck + size_t(off)*re, W.d_W_hat_u + size_t(e*re)*D, W.d_dX_buck + size_t(off)*D, m, D, re, 1.0f);
    }
    k_r4v2_moe_dx_unbucket<<<(size_t(N)*D+255)/256, 256>>>(W.d_dX_buck, ma.inv_pos, W.d_buf_m, N, D);

    // Pure Codebook-Native UOR-ADDR Cl+(0,6) backward (zero shadow W, zero VQ commit loss!)
    mp.Wgm.backward(cb, W.d_dW_hat_g);
    mp.Wum.backward(cb, W.d_dW_hat_u);
    mp.Wdm.backward(cb, W.d_dW_hat_d);

    CK(cudaMemset(W.d_s, 0, size_t(N)*R4_N_2I*4));
    k_r4v2b_2i_route_bwd<<<N, 1>>>(W.d_sw, ma.slot_w, ma.idx, W.d_s, N);
    gemm_at_b_add(cub, W.d_s, ma.xn, mp.R->g, N, R4_N_2I, D, 1.0f);
    gemm_a_b_add(cub, W.d_s, get_w_cached(mp.R, ste), W.d_buf_m, N, D, R4_N_2I, 1.0f);
    k_rmsnorm_bwd<<<N, 256>>>(W.d_buf_m, d_in, mp.ln->w, ma.ir, d_in_g, mp.ln->g, N, D);
}

static void r4v1_full_fwd(
    const R4Model& M, const FrozenAssets& fa, const R4Readout* ro, R4WS& W, const R4SeqMeta& sm,
    const int* d_toks, int l_max, bool ste, bool rec_hits, bool run_mtp, bool freeze,
    bool use_ro_wq, bool zero_wigner, bool shuf_exp, bool cb_int8, int shuf_tile_seed,
    bool zero_moe = false, bool clear_hits = true
) {
    M.cache_1p(ste);
    M.cb.quantize(cb_int8);
    int T = sm.T, T_up = sm.T_up;
    k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, T, D);
    r4v1_blk_fwd(M.cub, M.blk[0], W.ba_bot, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, freeze, zero_wigner);

    k_r4v1_chunk_pool_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.ba_bot.out, W.h_up_pool, T_up, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < R4_N_UP_M; ++m) {
        gemm_f32(M.cub, W.h_up_cur[m], get_w_cached(M.clr_up[m].W_cl, ste), W.ba_up[m].cl_logits, T_up, N_CL, D);
        if (rec_hits) CK(cudaMemset(M.clr_up[m].d_hits, 0, N_CL*4));
        k_cl06_route_fwd<<<T_up, 1>>>(W.ba_up[m].cl_logits, M.clr_up[m].d_bias, W.ba_up[m].cl_f, W.ba_up[m].cl_g,
                                      rec_hits ? M.clr_up[m].d_hits : nullptr, T_up, freeze ? 1 : 0);
        k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].cl_f, W.ba_up[m].x_in_cl, T_up, D, 0);
        r4v1_blk_fwd(M.cub, M.blk[1 + (m & 1)], W.ba_up[m], W.ba_up[m].x_in_cl, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste, l_max, freeze, zero_wigner);
        k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.ba_up[m].out, W.ba_up[m].cl_f, W.ba_up[m].y_blk_unrot, T_up, D, 1);
        if ((m & 1) == 1) {
            int mb = m >> 1;
            k_cl06_blend_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.h_up_moe_in[mb], T_up, D);
            r4v2b_moe_fwd(M.cub, M.cb, M.moe_up[mb], W.ma_up[mb], W, W.h_up_moe_in[mb], T_up, ste, rec_hits, freeze, shuf_exp, zero_moe, shuf_tile_seed ? (shuf_tile_seed + mb*23) : 0, clear_hits);
            CK(cudaMemcpy(W.h_up_cur[m+1], W.ma_up[mb].out, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        } else {
            k_cl06_blend_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.h_up_cur[m+1], T_up, D);
        }
    }

    k_r4v1_causal_inject_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.ba_bot.out, W.h_up_cur[R4_N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    CK(cudaMemcpy(W.h_mid_cur[0], W.h_inj, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < R4_N_MID_M; ++m) {
        gemm_f32(M.cub, W.h_mid_cur[m], get_w_cached(M.clr_mid[m].W_cl, ste), W.ba_mid[m].cl_logits, T, N_CL, D);
        if (rec_hits) CK(cudaMemset(M.clr_mid[m].d_hits, 0, N_CL*4));
        k_cl06_route_fwd<<<T, 1>>>(W.ba_mid[m].cl_logits, M.clr_mid[m].d_bias, W.ba_mid[m].cl_f, W.ba_mid[m].cl_g,
                                   rec_hits ? M.clr_mid[m].d_hits : nullptr, T, freeze ? 1 : 0);
        k_cl06_apply_dyn<<<(size_t(T)*D+255)/256, 256>>>(W.h_mid_cur[m], W.ba_mid[m].cl_f, W.ba_mid[m].x_in_cl, T, D, 0);
        r4v1_blk_fwd(M.cub, M.blk[3 + (m & 3)], W.ba_mid[m], W.ba_mid[m].x_in_cl, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, freeze, zero_wigner);
        k_cl06_apply_dyn<<<(size_t(T)*D+255)/256, 256>>>(W.ba_mid[m].out, W.ba_mid[m].cl_f, W.ba_mid[m].y_blk_unrot, T, D, 1);
        if ((m & 1) == 1) {
            int mb = m >> 1;
            k_cl06_blend_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.h_mid_cur[m], W.ba_mid[m].y_blk_unrot, W.ba_mid[m].cl_g, W.h_mid_moe_in[mb], T, D);
            r4v2b_moe_fwd(M.cub, M.cb, M.moe_lo[mb], W.ma_lo[mb], W, W.h_mid_moe_in[mb], T, ste, rec_hits, freeze, shuf_exp, zero_moe, shuf_tile_seed ? (shuf_tile_seed + 131 + mb*23) : 0, clear_hits);
            CK(cudaMemcpy(W.h_mid_cur[m+1], W.ma_lo[mb].out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
        } else {
            k_cl06_blend_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.h_mid_cur[m], W.ba_mid[m].y_blk_unrot, W.ba_mid[m].cl_g, W.h_mid_cur[m+1], T, D);
        }
    }
    r4v1_blk_fwd(M.cub, M.blk[7], W.ba_top, W.h_mid_cur[R4_N_MID_M], T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, freeze, zero_wigner);
    k_rmsnorm_fwd<<<T, 256>>>(W.ba_top.out, M.ln_out->w, W.h_norm, W.ir_out, T, D, RMS_EPS);
    k_affine_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, T, D);

    const float* P_use = use_ro_wq ? ro->P_ro.wq : (ro ? ro->P_ro.w : fa.d_P_ro_2p);
    const float* W_use = use_ro_wq ? ro->W_ro.wq : (ro ? ro->W_ro.w : fa.d_W_ro_2p);
    const float* b_use = ro ? ro->b_vocab.w : fa.d_bvocab;

    k_sub_vec_rows<<<(size_t(T)*D+255)/256, 256>>>(W.h_final, fa.d_hbar, W.hc, T, D);
    gemm_f32(M.cub, W.hc, P_use, W.Z, T, RO_DIM, D);
    gemm_f32(M.cub, W.Z, W_use, W.logits, T, V32, RO_DIM);
    k_add_vec_rows<<<(size_t(T)*V32+255)/256, 256>>>(W.logits, b_use, T, V32);

    if (run_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            gemm_f32(M.cub, W.h_norm, get_w_cached(M.mtp[k].A, ste), W.mtpa[k].pre, T, MTP_R, D);
            k_relu2_fwd<<<(size_t(T)*MTP_R+255)/256, 256>>>(W.mtpa[k].pre, W.mtpa[k].h, size_t(T)*MTP_R);
            gemm_f32(M.cub, W.mtpa[k].h, get_w_cached(M.mtp[k].B, ste), W.mtpa[k].bout, T, D, MTP_R);
            k_mtp_res_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.h_final, W.mtpa[k].bout, M.mtp[k].sc->w, W.mtpa[k].h_mtp, T, D);
            k_sub_vec_rows<<<(size_t(T)*D+255)/256, 256>>>(W.mtpa[k].h_mtp, fa.d_hbar, W.hc, T, D);
            gemm_f32(M.cub, W.hc, P_use, W.mtpa[k].Z, T, RO_DIM, D);
            gemm_f32(M.cub, W.mtpa[k].Z, W_use, W.mtpa[k].logits, T, V32, RO_DIM);
            k_add_vec_rows<<<(size_t(T)*V32+255)/256, 256>>>(W.mtpa[k].logits, b_use, T, V32);
        }
    }
}

static void r4v1_full_bwd(
    const R4Model& M, const FrozenAssets& fa, const R4Readout* ro, R4WS& W, const R4SeqMeta& sm,
    int l_max, float s3_sob, bool ste, bool run_mtp, bool unfreeze_ro, bool use_ro_wq,
    bool zero_wigner
) {
    int T = sm.T, T_up = sm.T_up;
    const float* P_use = use_ro_wq ? ro->P_ro.wq : (ro ? ro->P_ro.w : fa.d_P_ro_2p);
    const float* W_use = use_ro_wq ? ro->W_ro.wq : (ro ? ro->W_ro.w : fa.d_W_ro_2p);
    if (unfreeze_ro && ro) {
        k_sub_vec_rows<<<(size_t(T)*D+255)/256, 256>>>(W.h_final, fa.d_hbar, W.hc, T, D);
        gemm_f32(M.cub, W.hc, P_use, W.Z, T, RO_DIM, D);
        gemm_at_b_add(M.cub, W.logits, W.Z, ro->W_ro.g, T, V32, RO_DIM, 1.0f);
        k_r4v1_sum_rows_add<<<(V32+255)/256, 256>>>(W.logits, ro->b_vocab.g, T, V32);
    }
    gemm_a_b_add(M.cub, W.logits, W_use, W.d_Z, T, RO_DIM, V32, 0.0f);
    if (unfreeze_ro && ro) gemm_at_b_add(M.cub, W.d_Z, W.hc, ro->P_ro.g, T, RO_DIM, D, 1.0f);
    gemm_a_b_add(M.cub, W.d_Z, P_use, W.d_H, T, D, RO_DIM, 0.0f);

    CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
    if (run_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            if (unfreeze_ro && ro) {
                k_sub_vec_rows<<<(size_t(T)*D+255)/256, 256>>>(W.mtpa[k].h_mtp, fa.d_hbar, W.hc, T, D);
                gemm_at_b_add(M.cub, W.mtpa[k].logits, W.mtpa[k].Z, ro->W_ro.g, T, V32, RO_DIM, 1.0f);
                k_r4v1_sum_rows_add<<<(V32+255)/256, 256>>>(W.mtpa[k].logits, ro->b_vocab.g, T, V32);
            }
            gemm_a_b_add(M.cub, W.mtpa[k].logits, W_use, W.d_Z, T, RO_DIM, V32, 0.0f);
            if (unfreeze_ro && ro) gemm_at_b_add(M.cub, W.d_Z, W.hc, ro->P_ro.g, T, RO_DIM, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_Z, P_use, W.d_buf1, T, D, RO_DIM, 0.0f);
            k_mtp_res_bwd<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf1, W.mtpa[k].bout, M.mtp[k].sc->w, W.d_H, W.d_mtp_b, M.mtp[k].sc->g, T, D);
            gemm_at_b_add(M.cub, W.d_mtp_b, W.mtpa[k].h, M.mtp[k].B->g, T, D, MTP_R, 1.0f);
            gemm_a_b_add(M.cub, W.d_mtp_b, get_w_cached(M.mtp[k].B, ste), W.d_mtp_h, T, MTP_R, D, 0.0f);
            k_relu2_bwd<<<(size_t(T)*MTP_R+255)/256, 256>>>(W.d_mtp_h, W.mtpa[k].pre, W.d_mtp_pre, size_t(T)*MTP_R);
            gemm_at_b_add(M.cub, W.d_mtp_pre, W.h_norm, M.mtp[k].A->g, T, MTP_R, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_mtp_pre, get_w_cached(M.mtp[k].A, ste), W.d_buf0, T, D, MTP_R, 1.0f);
        }
    }
    k_affine_bwd<<<(size_t(T)*D+255)/256, 256>>>(W.d_H, W.h_norm, M.sc_out->w, W.d_buf1, M.sc_out->g, M.b_out->g, T, D);
    tg1::k_add_inplace<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf0, W.d_buf1, size_t(T)*D);
    CK(cudaMemset(W.d_buf1, 0, size_t(T)*D*4));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_buf0, W.ba_top.out, M.ln_out->w, W.ir_out, W.d_buf1, M.ln_out->g, T, D);
    CK(cudaMemcpy(W.d_H, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));

    r4v1_blk_bwd(M.cub, M.blk[7], W.ba_top, W, W.h_mid_cur[R4_N_MID_M], W.d_H, W.d_buf0, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, s3_sob, zero_wigner);
    for (int m = R4_N_MID_M - 1; m >= 0; --m) {
        if ((m & 1) == 1) {
            int mb = m >> 1;
            r4v2b_moe_bwd(M.cub, M.cb, M.moe_lo[mb], W.ma_lo[mb], W, W.h_mid_moe_in[mb], W.d_buf0, W.d_buf_up, T, ste);
        } else {
            CK(cudaMemcpy(W.d_buf_up, W.d_buf0, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
        }
        k_cl06_blend_bwd<<<T, 256>>>(W.d_buf_up, W.h_mid_cur[m], W.ba_mid[m].y_blk_unrot, W.ba_mid[m].cl_g, W.d_buf0, W.d_buf_cl, W.d_cl_g, T, D);
        CK(cudaMemset(W.d_cl_logits, 0, size_t(T)*N_CL*4));
        k_cl06_route_bwd<<<T, 1>>>(W.d_cl_g, W.ba_mid[m].cl_g, W.ba_mid[m].cl_f, W.d_cl_logits, T);
        gemm_at_b_add(M.cub, W.d_cl_logits, W.h_mid_cur[m], M.clr_mid[m].W_cl->g, T, N_CL, D, 1.0f);
        gemm_a_b_add(M.cub, W.d_cl_logits, get_w_cached(M.clr_mid[m].W_cl, ste), W.d_buf0, T, D, N_CL, 1.0f);
        k_cl06_apply_dyn<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf_cl, W.ba_mid[m].cl_f, W.d_buf_up, T, D, 0);
        r4v1_blk_bwd(M.cub, M.blk[3 + (m & 3)], W.ba_mid[m], W, W.ba_mid[m].x_in_cl, W.d_buf_up, W.d_buf_cl, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, s3_sob, zero_wigner);
        k_cl06_apply_dyn<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf_cl, W.ba_mid[m].cl_f, W.d_buf_up, T, D, 1);
        tg1::k_add_inplace<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf0, W.d_buf_up, size_t(T)*D);
    }

    CK(cudaMemset(W.d_H, 0, size_t(T)*D*4));
    CK(cudaMemset(W.d_Xup, 0, size_t(T_up)*D*4));
    k_r4v1_causal_inject_bwd<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf0, W.h_up_cur[R4_N_UP_M], M.w_up_inj->w, sm.d_pos, W.d_H, W.d_Xup, M.w_up_inj->g, T, D);
    for (int m = R4_N_UP_M - 1; m >= 0; --m) {
        if ((m & 1) == 1) {
            int mb = m >> 1;
            r4v2b_moe_bwd(M.cub, M.cb, M.moe_up[mb], W.ma_up[mb], W, W.h_up_moe_in[mb], W.d_Xup, W.d_buf_up, T_up, ste);
        } else {
            CK(cudaMemcpy(W.d_buf_up, W.d_Xup, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
        k_cl06_blend_bwd<<<T_up, 256>>>(W.d_buf_up, W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.d_Xup, W.d_buf_cl, W.d_cl_g, T_up, D);
        CK(cudaMemset(W.d_cl_logits, 0, size_t(T_up)*N_CL*4));
        k_cl06_route_bwd<<<T_up, 1>>>(W.d_cl_g, W.ba_up[m].cl_g, W.ba_up[m].cl_f, W.d_cl_logits, T_up);
        gemm_at_b_add(M.cub, W.d_cl_logits, W.h_up_cur[m], M.clr_up[m].W_cl->g, T_up, N_CL, D, 1.0f);
        gemm_a_b_add(M.cub, W.d_cl_logits, get_w_cached(M.clr_up[m].W_cl, ste), W.d_Xup, T_up, D, N_CL, 1.0f);
        k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 0);
        r4v1_blk_bwd(M.cub, M.blk[1 + (m & 1)], W.ba_up[m], W, W.ba_up[m].x_in_cl, W.d_buf_up, W.d_buf_cl, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste, l_max, s3_sob, zero_wigner);
        k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 1);
        tg1::k_add_inplace<<<(size_t(T_up)*D+255)/256, 256>>>(W.d_Xup, W.d_buf_up, size_t(T_up)*D);
    }
    k_r4v1_chunk_pool_bwd<<<(size_t(T)*D+255)/256, 256>>>(W.d_Xup, W.d_H, T_up, D);
    r4v1_blk_bwd(M.cub, M.blk[0], W.ba_bot, W, W.emb, W.d_H, W.d_buf0, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, s3_sob, zero_wigner);
}

static int count_shards(const std::string& dir) {
    int n = 0;
    while (true) {
        char fn[512]; snprintf(fn, sizeof(fn), "%s/shard-%06d.uord", dir.c_str(), n);
        std::ifstream f(fn, std::ios::binary); if (!f) break; n++;
    }
    return n;
}

static ValMetrics eval_r4v1(
    const R4Model& M, const FrozenAssets& fa, const R4Readout* ro, R4WS& W, R4SeqMeta& sm,
    const std::vector<std::vector<int>>& seqs, bool use_ro_wq = true,
    bool zero_wigner = false, bool shuf_exp = false, int shuf_tile_seed = 0,
    bool zero_moe = false, bool rec_hits = false
) {
    if (rec_hits) {
        for (int b = 0; b < R4_N_MOE_UP; ++b) CK(cudaMemset(M.moe_up[b].d_h, 0, R4_N_2I*4));
        for (int b = 0; b < R4_N_MOE_LO; ++b) CK(cudaMemset(M.moe_lo[b].d_h, 0, R4_N_2I*4));
    }
    double sd = 0.0, sh = 0.0; int n1 = 0, n5 = 0, tot = 0, nm1[N_MTP] = {}, mtot[N_MTP] = {};
    float *d_Tf, *d_zb, *d_tb, *d_lsc, *d_s1; int8_t* d_Ti8; int* d_toks;
    const int ms = 512;
    CK(cudaMalloc(&d_Tf, size_t(ms)*PQ_B*PQ_K*4)); CK(cudaMalloc(&d_zb, size_t(ms)*PQ_SUB*4));
    CK(cudaMalloc(&d_tb, size_t(ms)*PQ_K*4)); CK(cudaMalloc(&d_Ti8, size_t(ms)*PQ_B*PQ_K));
    CK(cudaMalloc(&d_lsc, ms*4)); CK(cudaMalloc(&d_s1, size_t(ms)*V32*4)); CK(cudaMalloc(&d_toks, ms*4));
    std::vector<int> idx(V32); std::vector<float> hyb(V32);
    for (const auto& seq : seqs) {
        int np = int(seq.size()) - 1;
        int T_pad = ((int(seq.size()) + R4_CHUNK_S - 1) / R4_CHUNK_S) * R4_CHUNK_S;
        if (T_pad > ms) T_pad = ms;
        std::vector<int> tk(T_pad, 0);
        for (int i = 0; i < std::min(T_pad, int(seq.size())); ++i) tk[i] = seq[i];
        CK(cudaMemcpy(d_toks, tk.data(), T_pad*4, cudaMemcpyHostToDevice));
        sm.upload({0}, {T_pad}, T_pad);
        r4v1_full_fwd(M, fa, ro, W, sm, d_toks, 8, true, rec_hits, true, false, use_ro_wq, zero_wigner, shuf_exp, true, shuf_tile_seed, zero_moe, false);
        for (int b = 0; b < PQ_B; ++b) {
            k_extract_sub<<<(size_t(np)*PQ_SUB+255)/256, 256>>>(W.Z, d_zb, np, RO_DIM, b*PQ_SUB, PQ_SUB);
            gemm_f32(M.cub, d_zb, fa.d_cent_i8+size_t(b)*PQ_K*PQ_SUB, d_tb, np, PQ_K, PQ_SUB);
            CK(cudaMemcpy2D(d_Tf+b*PQ_K, size_t(PQ_B)*PQ_K*4, d_tb, size_t(PQ_K)*4, size_t(PQ_K)*4, np, cudaMemcpyDeviceToDevice));
        }
        k_quant_lut_i8<<<np, 256>>>(d_Tf, d_Ti8, d_lsc, np, PQ_B*PQ_K);
        k_pq_score_all<<<dim3(V32/256, np), 256>>>(d_Ti8, d_lsc, fa.d_codes, ro ? ro->b_vocab.w : fa.d_bvocab, d_s1, np, V32, PQ_B, PQ_K);
        std::vector<float> h_lg(size_t(np)*V32), h_s1(size_t(np)*V32);
        CK(cudaMemcpy(h_lg.data(), W.logits, size_t(np)*V32*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_s1.data(), d_s1, size_t(np)*V32*4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < np; ++r) {
            const float *qr = h_lg.data()+size_t(r)*V32, *sr = h_s1.data()+size_t(r)*V32;
            int tgt = seq[r+1];
            float mx = -1e30f; int bi = 0;
            for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
            double se = 0.0; float tv = qr[tgt]; int gt = 0;
            for (int v = 0; v < V32; ++v) { se += std::exp(double(qr[v]-mx)); if (qr[v] > tv) gt++; }
            sd += double(mx) + std::log(std::max(se, 1e-300)) - double(tv);
            if (bi == tgt) n1++; if (gt < 5) n5++;
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin()+PQ_M, idx.end(), [&](int a, int b) { return sr[a] > sr[b]; });
            std::memcpy(hyb.data(), sr, size_t(V32)*4);
            for (int i = 0; i < PQ_M; ++i) hyb[idx[i]] = qr[idx[i]];
            float hmx = -1e30f; for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0.0; for (int v = 0; v < V32; ++v) hse += std::exp(double(hyb[v]-hmx));
            sh += double(hmx) + std::log(std::max(hse, 1e-300)) - double(hyb[tgt]);
            tot++;
        }
        for (int k = 0; k < N_MTP; ++k) {
            int mnp = int(seq.size()) - (2+k); if (mnp <= 0) continue;
            std::vector<float> h_ml(size_t(mnp)*V32);
            CK(cudaMemcpy(h_ml.data(), W.mtpa[k].logits, size_t(mnp)*V32*4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < mnp; ++r) {
                const float* qr = h_ml.data()+size_t(r)*V32;
                float mx = -1e30f; int bi = 0;
                for (int v = 0; v < V32; ++v) if (qr[v] > mx) { mx = qr[v]; bi = v; }
                if (bi == seq[r+2+k]) nm1[k]++; mtot[k]++;
            }
        }
    }
    cudaFree(d_Tf); cudaFree(d_zb); cudaFree(d_tb); cudaFree(d_Ti8); cudaFree(d_lsc); cudaFree(d_s1); cudaFree(d_toks);
    ValMetrics vm; vm.dense_2p = sd/tot; vm.pq_hyb = sh/tot; vm.top1 = 100.0*n1/tot; vm.top5 = 100.0*n5/tot;
    for (int k = 0; k < N_MTP; ++k) vm.mtp_t1[k] = mtot[k] ? (100.0*nm1[k]/mtot[k]) : 0.0;
    return vm;
}

// -----------------------------------------------------------------------------
// VERIFY MODE: Budget + 2I Align + Pure-Int Parity + 18/18 FD + VRAM/Speed
// -----------------------------------------------------------------------------
static int run_verify(const std::string& bank, const std::string& ro_path, bool wigner_null) {
    printf("=== R4-V2B STAGE-2B VERIFY: BUDGET + INT PARITY + 18-PARAM FD + B=4/B=8 BENCH ===\n");
    print_r4v2b_budget();
    FrozenAssets fa; fa.load(bank, ro_path);
    init_wigner_d_tables("/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin", wigner_null);
    R4Readout ro; ro.load(ro_path);
    R4Model M; M.init();
    printf("[MODEL] trainable_params=%zu (%.2f M)\n", M.total_params(), double(M.total_params())/1e6);
    M.print_codebook_health("INIT");

    // 1. Pure-Integer (0 FP) Wigner-D Q10 GPU_int == CPU_int parity + W1=W2=0 0-bit-diff
    {
        std::vector<int16_t> cls_q10(R4_H_S3 * 9), w1_q12(R4_H_S3 * R4_WD_W1), w2_q12(R4_H_S3 * R4_WD_W2);
        std::vector<int16_t> gpu_out(R4_H_S3 * 120), cpu_out(R4_H_S3 * 120);
        uint64_t rng = 0x123456789ABCDEFULL;
        for (auto& x : cls_q10) x = int16_t(int(splitmix64(rng) % 4001) - 2000);
        for (auto& x : w1_q12)  x = int16_t(int(splitmix64(rng) % 2001) - 1000);
        for (auto& x : w2_q12)  x = int16_t(int(splitmix64(rng) % 2001) - 1000);
        int16_t *dc, *dw1, *dw2, *doq;
        CK(cudaMalloc(&dc, cls_q10.size()*2)); CK(cudaMalloc(&dw1, w1_q12.size()*2));
        CK(cudaMalloc(&dw2, w2_q12.size()*2)); CK(cudaMalloc(&doq, gpu_out.size()*2));
        CK(cudaMemcpy(dc, cls_q10.data(), cls_q10.size()*2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw1, w1_q12.data(), w1_q12.size()*2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw2, w2_q12.data(), w2_q12.size()*2, cudaMemcpyHostToDevice));
        k_r4v1_wigner_contract_q10_int<<<R4_H_S3, 120>>>(dc, dw1, dw2, d_wd_d1_q15, d_wd_d2_q15, doq);
        CK(cudaMemcpy(gpu_out.data(), doq, gpu_out.size()*2, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (int h = 0; h < R4_H_S3; ++h) for (int g = 0; g < 120; ++g) {
            int64_t base = cls_q10[h*9 + h_2i_class[g]];
            int ge = h_wd_perm[g]; int64_t d27 = 0;
            for (int k = 0; k < R4_WD_W1; ++k) d27 += int64_t(w1_q12[h*R4_WD_W1+k]) * int64_t(h_wd_d1_q15[ge][k]);
            for (int k = 0; k < R4_WD_W2; ++k) d27 += int64_t(w2_q12[h*R4_WD_W2+k]) * int64_t(h_wd_d2_q15[ge][k]);
            int64_t half = 1LL << 16;
            int64_t dq = (d27 >= 0) ? ((d27 + half) >> 17) : (-((-d27 + half) >> 17));
            int64_t tot = std::max<int64_t>(-32767, std::min<int64_t>(32767, base + dq));
            cpu_out[h*120+g] = int16_t(tot);
            if (gpu_out[h*120+g] != cpu_out[h*120+g]) mism++;
        }
        // W1=W2=0 exact 0-bit-diff check
        CK(cudaMemset(dw1, 0, w1_q12.size()*2)); CK(cudaMemset(dw2, 0, w2_q12.size()*2));
        k_r4v1_wigner_contract_q10_int<<<R4_H_S3, 120>>>(dc, dw1, dw2, d_wd_d1_q15, d_wd_d2_q15, doq);
        CK(cudaMemcpy(gpu_out.data(), doq, gpu_out.size()*2, cudaMemcpyDeviceToHost));
        int z_mism = 0;
        for (int h = 0; h < R4_H_S3; ++h) for (int g = 0; g < 120; ++g)
            if (gpu_out[h*120+g] != cls_q10[h*9 + h_2i_class[g]]) z_mism++;
        cudaFree(dc); cudaFree(dw1); cudaFree(dw2); cudaFree(doq);
        printf("[INT-PARITY WIGNER-D Q10] GPU_int==CPU_int mism=%d/1920 | W1=W2=0 0-bit-diff mism=%d/1920\n", mism, z_mism);
        if (mism != 0 || z_mism != 0) return 2;
    }

    // 2. Pure-Integer (0 FP) UOR-ADDR Cl+(0,6) 8x8 MatVec GPU_int == CPU_int parity
    {
        const int rows = 2048, cols = 2048, nt_c = cols / 8, n_tiles = (rows / 8) * nt_c;
        std::vector<int8_t> hC(size_t(R4_K_CB)*64), hx(cols), hts(n_tiles);
        std::vector<uint16_t> hid(n_tiles); std::vector<uint8_t> hg(n_tiles);
        uint64_t rng = 0xCAFEBABE12345678ULL;
        for (auto& x : hC) x = int8_t(int(splitmix64(rng) % 255) - 127);
        for (auto& x : hx) x = int8_t(int(splitmix64(rng) % 255) - 127);
        for (auto& x : hts) x = int8_t(int(splitmix64(rng) % 255) - 127);
        for (auto& x : hid) x = uint16_t(splitmix64(rng) % R4_K_CB);
        for (auto& x : hg)  x = uint8_t(splitmix64(rng) % 64);
        Cl06 cl = build_cl06();
        int8_t *dC, *dx, *dts; uint16_t *did; uint8_t *dg; int64_t *dy;
        CK(cudaMalloc(&dC, hC.size())); CK(cudaMemcpy(dC, hC.data(), hC.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dx, hx.size())); CK(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dts, hts.size())); CK(cudaMemcpy(dts, hts.data(), hts.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&did, hid.size()*2)); CK(cudaMemcpy(did, hid.data(), hid.size()*2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dg, hg.size())); CK(cudaMemcpy(dg, hg.data(), hg.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dy, rows*8));
        k_r4v1_uort_matvec_int<<<rows/256, 256>>>(dC, nullptr, did, dg, dts, dx, dy, rows, cols);
        std::vector<int64_t> hy(rows); CK(cudaMemcpy(hy.data(), dy, rows*8, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (int r = 0; r < rows; ++r) {
            int tr = r >> 3, rr = r & 7; int64_t acc = 0;
            for (int tc = 0; tc < nt_c; ++tc) {
                int t = tr * nt_c + tc;
                int id = hid[t], g = hg[t], pr = cl.perm[g][rr];
                int64_t sg = cl.sign[g][rr], ts = hts[t];
                int32_t dot = 0;
                for (int c = 0; c < 8; ++c) dot += int32_t(hC[(size_t(id)*8+pr)*8+c]) * int32_t(hx[tc*8+c]);
                acc += ts * sg * int64_t(dot);
            }
            if (hy[r] != acc) mism++;
        }
        cudaFree(dC); cudaFree(dx); cudaFree(dts); cudaFree(did); cudaFree(dg); cudaFree(dy);
        printf("[INT-PARITY UOR-ADDR Cl06 8x8] GPU_int==CPU_int mism=%d/%d\n", mism, rows);
        if (mism != 0) return 2;
    }

    // 3. 18-Param Central-FD Gradcheck (FP32 CUBLAS_PEDANTIC_MATH, T=32, freeze_idx=true)
    const int Bv = 2, Sv = 16, Tv = Bv * Sv;
    R4WS W; W.alloc(Tv);
    R4SeqMeta sm; sm.alloc_max(Tv, Bv); sm.upload({0, Sv}, {Sv, Sv}, Tv);
    std::vector<int> toks(Tv), tgt(Tv), valid(Tv, 1), tm[N_MTP], vm[N_MTP];
    for (int k = 0; k < N_MTP; ++k) { tm[k].assign(Tv, 0); vm[k].assign(Tv, 0); }
    for (int t = 0; t < Tv; ++t) { toks[t] = (t*97+13)%30000; tgt[t] = ((t+1)*97+13)%30000; }
    valid[Sv-1] = 0; valid[Tv-1] = 0;
    for (int b = 0; b < Bv; ++b) for (int p = 0; p < Sv; ++p) for (int k = 0; k < N_MTP; ++k)
        if (p+2+k < Sv) { tm[k][b*Sv+p] = toks[b*Sv+p+2+k]; vm[k][b*Sv+p] = 1; }
    std::vector<uint32_t> cids(size_t(Tv)*16); std::vector<int16_t> q88(size_t(Tv)*16);
    for (int t = 0; t < Tv; ++t) for (int k = 0; k < 16; ++k) { cids[t*16+k] = (tgt[t]+k*7)%32000; q88[t*16+k] = int16_t(-k*128); }
    int *dt, *dg, *dv, *dtm[N_MTP], *dvm[N_MTP]; uint32_t* dc; int16_t* dq;
    CK(cudaMalloc(&dt, Tv*4)); CK(cudaMemcpy(dt, toks.data(), Tv*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dg, Tv*4)); CK(cudaMemcpy(dg, tgt.data(), Tv*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dv, Tv*4)); CK(cudaMemcpy(dv, valid.data(), Tv*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dc, cids.size()*4)); CK(cudaMemcpy(dc, cids.data(), cids.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dq, q88.size()*2)); CK(cudaMemcpy(dq, q88.data(), q88.size()*2, cudaMemcpyHostToDevice));
    for (int k = 0; k < N_MTP; ++k) {
        CK(cudaMalloc(&dtm[k], Tv*4)); CK(cudaMemcpy(dtm[k], tm[k].data(), Tv*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dvm[k], Tv*4)); CK(cudaMemcpy(dvm[k], vm[k].data(), Tv*4, cudaMemcpyHostToDevice));
    }
    float inv_nv = 1.0f / float(Tv - Bv);
    CB(cublasSetMathMode(M.cub, CUBLAS_PEDANTIC_MATH));
    // Reconstruct on-the-fly with FP32 codebook (no INT8 rounding step discontinuities in FD)
    auto eval_l = [&](bool bwd, bool freeze) -> double {
        r4v1_full_fwd(M, fa, &ro, W, sm, dt, 8, false, false, true, freeze, false, false, false, false, 0);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_uord_kl_ce_bwd<<<Tv, 256>>>(W.logits, dg, dv, dc, dq, 16, inv_nv, 0.8f, W.d_loss, nullptr, Tv);
        for (int k = 0; k < N_MTP; ++k)
            k_ce_only_bwd<<<Tv, 256>>>(W.mtpa[k].logits, dtm[k], dvm[k], 0.1f / float(Tv - Bv*(2+k)), W.d_loss, Tv);
        double l = 0; CK(cudaMemcpy(&l, W.d_loss, 8, cudaMemcpyDeviceToHost));
        if (bwd) {
            M.zero_grads(); ro.zero_grads();
            r4v1_full_bwd(M, fa, &ro, W, sm, 8, 0.0f, false, true, true, false, false);
        }
        return l;
    };
    (void)eval_l(true, false);
    auto argmax_g = [&](const ParamT* p) -> size_t {
        std::vector<float> hg(p->n); CK(cudaMemcpy(hg.data(), p->g, p->n*4, cudaMemcpyDeviceToHost));
        size_t bi = 0; float bv = -1.0f;
        for (size_t i = 0; i < p->n; ++i) if (std::fabs(hg[i]) > bv) { bv = std::fabs(hg[i]); bi = i; }
        return bi;
    };
    struct Fdc { const char* lbl; ParamT* p; float eps; double tol; };
    std::vector<Fdc> fds = {
        {"b0.g_s3",     M.blk[0].g_s3,             1e-5f, 0.02},
        {"b0.w1_wd",    M.blk[0].w1_wd,            5e-5f, 0.02},
        {"b0.w2_wd",    M.blk[0].w2_wd,            5e-4f, 0.02},
        {"b0.g_v11f",   M.blk[0].g_v11f,           5e-2f, 0.02},
        {"b0.wq",       M.blk[0].wq,               1e-4f, 0.02},
        {"b0.wg",       M.blk[0].wg,               2e-3f, 0.02},
        {"clm0.W",      M.clr_mid[0].W_cl,         5e-3f, 0.03},
        {"cb.C",        M.find_param("cb.C"),      2e-3f, 0.03},
        {"mu0.R",       M.moe_up[0].R,             5e-3f, 0.03},
        {"mu0.Wg.ts",   M.find_param("mu0.Wg.ts"), 1e-3f, 0.03},
        {"ml1.R",       M.moe_lo[1].R,             5e-3f, 0.03},
        {"mu0.Wu.ts",   M.find_param("mu0.Wu.ts"), 1e-3f, 0.03},
        {"mu0.Wd.ts",   M.find_param("mu0.Wd.ts"), 1e-3f, 0.03},
        {"mu0.gate_sc", M.moe_up[0].gate_sc,       5e-3f, 0.03},
        {"ml1.Wd.ts",   M.find_param("ml1.Wd.ts"), 1e-2f, 0.03},
        {"ro.P_ro",     &ro.P_ro,                  5e-3f, 0.02},
        {"ro.W_ro",     &ro.W_ro,                  5e-3f, 0.02},
        {"ro.b_vocab",  &ro.b_vocab,               5e-3f, 0.02}
    };
    int pass = 0;
    for (auto& f : fds) {
        size_t idx = argmax_g(f.p); float ga = 0, w0 = 0;
        CK(cudaMemcpy(&ga, f.p->g + idx, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&w0, f.p->w + idx, 4, cudaMemcpyDeviceToHost));
        float wp = w0 + f.eps, wm = w0 - f.eps;
        CK(cudaMemcpy(f.p->w + idx, &wp, 4, cudaMemcpyHostToDevice)); double lp = eval_l(false, true);
        CK(cudaMemcpy(f.p->w + idx, &wm, 4, cudaMemcpyHostToDevice)); double lm = eval_l(false, true);
        CK(cudaMemcpy(f.p->w + idx, &w0, 4, cudaMemcpyHostToDevice));
        double gf = (lp - lm) / (2.0 * f.eps);
        double rel = std::fabs(double(ga) - gf) / std::max(1e-5, std::max(std::fabs(double(ga)), std::fabs(gf)));
        bool ok = (rel < f.tol); if (ok) pass++;
        printf("  [%s] %-12s ana=%+.5e fd=%+.5e rel=%.3e\n", ok ? "PASS" : "FAIL", f.lbl, double(ga), gf, rel);
    }
    printf("[R4V2B-FD] %d/%zu %s\n", pass, fds.size(), (pass == int(fds.size())) ? "PASS" : "FAIL");
    if (pass != int(fds.size())) return 2;

    // 4. Speed & VRAM Benchmark at B=4 (T=2048) and B=8 (T=4096)
    CB(cublasSetMathMode(M.cub, CUBLAS_TF32_TENSOR_OP_MATH));
    for (int B : {4, 8}) {
        const int S = 512, T = B * S;
        R4WS WB; WB.alloc(T);
        R4SeqMeta smb; smb.alloc_max(T, B);
        std::vector<int> soff(B), slen(B, S); for (int i = 0; i < B; ++i) soff[i] = i*S;
        smb.upload(soff, slen, T);
        std::vector<int> ht(T, 100), hg(T, 101), hv(T, 1);
        std::vector<uint32_t> hc(size_t(T)*16, 101); std::vector<int16_t> hq(size_t(T)*16, -256);
        int *bdt, *bdg, *bdv; uint32_t* bdc; int16_t* bdq;
        CK(cudaMalloc(&bdt, T*4)); CK(cudaMemcpy(bdt, ht.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&bdg, T*4)); CK(cudaMemcpy(bdg, hg.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&bdv, T*4)); CK(cudaMemcpy(bdv, hv.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&bdc, hc.size()*4)); CK(cudaMemcpy(bdc, hc.data(), hc.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&bdq, hq.size()*2)); CK(cudaMemcpy(bdq, hq.data(), hq.size()*2, cudaMemcpyHostToDevice));
        float invb = 1.0f / float(T);
        auto step1 = [&]() {
            ro.cache_2p();
            r4v1_full_fwd(M, fa, &ro, WB, smb, bdt, 8, true, true, true, false, true, false, false, true, 0);
            CK(cudaMemset(WB.d_loss, 0, 8));
            k_uord_kl_ce_bwd<<<T, 256>>>(WB.logits, bdg, bdv, bdc, bdq, 16, invb, 0.8f, WB.d_loss, nullptr, T);
            for (int k = 0; k < N_MTP; ++k) k_ce_only_bwd<<<T, 256>>>(WB.mtpa[k].logits, bdg, bdv, 0.1f*invb, WB.d_loss, T);
            M.zero_grads(); ro.zero_grads();
            r4v1_full_bwd(M, fa, &ro, WB, smb, 8, 1e-4f, true, true, true, true, false);
            for (auto& p : M.all_p) k_adamw_vec<<<(p.n+255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, 1e-4f, 0.0f, 0.9f, 0.999f, 1.0f);
        };
        cudaError_t err_ok = cudaSuccess;
        for (int i = 0; i < 2; ++i) step1();
        err_ok = cudaDeviceSynchronize();
        if (err_ok != cudaSuccess) { printf("[BENCH B=%d T=%d] FAILED: %s\n", B, T, cudaGetErrorString(err_ok)); break; }
        size_t fb = 0, tb = 0; cudaMemGetInfo(&fb, &tb);
        double used_gb = double(tb - fb) / 1073741824.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 8; ++i) step1();
        CK(cudaDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8.0;
        printf("[BENCH B=%d T=%d] %.2f ms/step | %.1f tok/s | VRAM=%.2f GiB / %.2f GiB\n",
               B, T, ms, double(T)/(ms*1e-3), used_gb, double(tb)/1073741824.0);
        cudaFree(bdt); cudaFree(bdg); cudaFree(bdv); cudaFree(bdc); cudaFree(bdq);
        WB.free_all();
    }
    printf("=== R4V2B_VERIFY_PASS ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Training Loop (--mode train)
// -----------------------------------------------------------------------------
static int run_train(
    const std::string& bank, const std::string& ro_path,
    const std::string& uord_dir, const std::string& replay_dir, float replay_frac,
    const std::string& prose_data, const std::string& code_data, uint64_t code_val_off,
    const std::string& warm_v2a, const std::string& init_ckpt, const std::string& out_ckpt, const std::string& out_ro,
    int B, int grad_accum, int max_steps, int lr_steps, int eval_every,
    float lr_peak, float lr_min, int warmup, float ro_lr_mult, float moe_lr_mult, float kl_alpha,
    bool unfreeze_ro, bool wigner_null, int lmax_start
) {
    int lr_hor = (lr_steps > 0) ? lr_steps : max_steps;
    int n_main = count_shards(uord_dir);
    int n_rep = replay_dir.empty() ? 0 : count_shards(replay_dir);
    printf("=== R4-V2B STAGE-2B TRAIN (B=%d ga=%d steps=%d lr_hor=%d lr=%.2e->%.2e ro_mult=%.2f moe_mult=%.2f unfreeze_ro=%d replay=%.2f wigner_null=%d lmax_start=%d) ===\n",
           B, grad_accum, max_steps, lr_hor, lr_peak, lr_min, ro_lr_mult, moe_lr_mult, int(unfreeze_ro), replay_frac, int(wigner_null), lmax_start);
    print_r4v2b_budget();
    FrozenAssets fa; fa.load(bank, ro_path);
    init_wigner_d_tables("/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin", wigner_null);
    R4Readout ro; ro.load(ro_path); ro.sync_into_fa(fa);
    R4Model M; M.init();
    if (!init_ckpt.empty()) { M.load_ckpt(init_ckpt); printf("[INIT] resumed R4-v2B from %s\n", init_ckpt.c_str()); }
    else if (!warm_v2a.empty()) { M.warm_from_v2a(warm_v2a); }
    printf("[MODEL] trainable_params=%zu (%.2f M) | main_shards=%d replay_shards=%d\n",
           M.total_params(), double(M.total_params())/1e6, n_main, n_rep);
    M.print_codebook_health("START");

    const int S = 512, T = B * S;
    R4WS W; W.alloc(T);
    R4SeqMeta sm; sm.alloc_max(T, B);
    auto val_prose = load_val_seqs(prose_data, 654250223ULL, 4096, 512);
    auto val_code = code_data.empty() ? std::vector<std::vector<int>>{} : load_val_seqs(code_data, code_val_off, 4096, 512);
    printf("[VAL] prose=%zu seqs | code=%zu seqs (off=%llu)\n", val_prose.size(), val_code.size(), (unsigned long long)code_val_off);

    UordStream us_m; us_m.dir = uord_dir; us_m.n_shards = n_main; us_m.open_shard(0);
    UordStream us_r; if (n_rep > 0 && replay_frac > 0.0f) { us_r.dir = replay_dir; us_r.n_shards = n_rep; us_r.open_shard(0); }
    UordBatch ub;
    int *dt, *dg, *dv, *dtm[N_MTP], *dvm[N_MTP]; uint32_t* dc; int16_t* dq;
    CK(cudaMalloc(&dt, T*4)); CK(cudaMalloc(&dg, T*4)); CK(cudaMalloc(&dv, T*4));
    CK(cudaMalloc(&dc, size_t(T)*16*4)); CK(cudaMalloc(&dq, size_t(T)*16*2));
    for (int k = 0; k < N_MTP; ++k) { CK(cudaMalloc(&dtm[k], T*4)); CK(cudaMalloc(&dvm[k], T*4)); }

    auto do_eval = [&](int st, double el, uint64_t tok) -> double {
        ro.sync_into_fa(fa);
        M.cb.quantize(true);
        auto vp = eval_r4v1(M, fa, &ro, W, sm, val_prose, true, false, false, 0, false, false);
        double sc = vp.dense_2p;
        if (!val_code.empty()) {
            auto vc = eval_r4v1(M, fa, &ro, W, sm, val_code, true, false, false, 0, false, true);
            sc = vc.dense_2p + 0.25 * vp.dense_2p;
            printf("[EVAL] t=%5ds step=%5d tok=%9llu tps=%7.1f | CODE d2P=%.4f pq=%.4f top1=%5.2f%% top5=%5.2f%% mtp=%.1f/%.1f/%.1f%% | PROSE d2P=%.4f pq=%.4f top1=%5.2f%%\n",
                   int(el), st, (unsigned long long)tok, double(tok)/std::max(0.1, el),
                   vc.dense_2p, vc.pq_hyb, vc.top1, vc.top5, vc.mtp_t1[0], vc.mtp_t1[1], vc.mtp_t1[2],
                   vp.dense_2p, vp.pq_hyb, vp.top1);
        } else {
            printf("[EVAL] t=%5ds step=%5d tok=%9llu tps=%7.1f | PROSE d2P=%.4f pq=%.4f top1=%5.2f%% top5=%5.2f%%\n",
                   int(el), st, (unsigned long long)tok, double(tok)/std::max(0.1, el), vp.dense_2p, vp.pq_hyb, vp.top1, vp.top5);
        }
        char tag[32]; snprintf(tag, sizeof(tag), "step=%d", st);
        M.print_codebook_health(tag);
        if (!val_code.empty()) M.print_router_health(tag);
        fflush(stdout); return sc;
    };

    double best_sc = do_eval(0, 0.0, 0);
    M.save_ckpt(out_ckpt); ro.save_pq_bin(out_ro, fa);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t tot_tok = 0, code_tok = 0, rep_tok = 0, rng = 0x84712026ULL;
    double sl = 0, sc_sum = 0, sm_sum = 0; int lc = 0, log_every = std::max(100, eval_every / 5);

    // S^3 dynamic harmonic growth schedule (or stay at L=lmax_start when warm-starting!)
    auto lmax_for_step = [lmax_start](int s) -> int {
        int l = 1;
        if (s >= 400) l = 2;
        if (s >= 900) l = 4;
        if (s >= 1400) l = 8;
        return std::max(l, lmax_start);
    };

    for (int step = 1; step <= max_steps; ++step) {
        int l_max = lmax_for_step(step);
        if (unfreeze_ro) ro.cache_2p();
        M.zero_grads(); if (unfreeze_ro) ro.zero_grads();
        double step_hl = 0, step_hc = 0, step_hm = 0;
        int step_nv = 0;
        for (int ga = 0; ga < grad_accum; ++ga) {
            double u = double(splitmix64(rng) & 0xFFFFFFu) / 16777216.0;
            bool use_r = (n_rep > 0 && u < double(replay_frac));
            if (use_r) us_r.next_batch(B, S, ub); else us_m.next_batch(B, S, ub);
            int nv = 0; for (int x : ub.valid) nv += x;
            if (nv < 16) continue;
            float inv_nv = (1.0f / float(nv)) / float(grad_accum);
            CK(cudaMemcpy(dt, ub.toks.data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dg, ub.tgt.data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv, ub.valid.data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dc, ub.cids.data(), size_t(T)*16*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dq, ub.q88.data(), size_t(T)*16*2, cudaMemcpyHostToDevice));
            int nv_m[N_MTP] = {};
            for (int k = 0; k < N_MTP; ++k) {
                for (int x : ub.val_mtp[k]) nv_m[k] += x;
                CK(cudaMemcpy(dtm[k], ub.tgt_mtp[k].data(), T*4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dvm[k], ub.val_mtp[k].data(), T*4, cudaMemcpyHostToDevice));
            }
            sm.upload(ub.soff, ub.slen, T);
            r4v1_full_fwd(M, fa, &ro, W, sm, dt, l_max, true, true, true, false, true, false, false, true, 0, false, (ga == 0));
            CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_mtp_loss, 0, 8));
            k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, dg, dv, dc, dq, 16, inv_nv, kl_alpha, W.d_loss, W.d_ce, T);
            for (int k = 0; k < N_MTP; ++k) if (nv_m[k] > 0)
                k_ce_only_bwd<<<T, 256>>>(W.mtpa[k].logits, dtm[k], dvm[k], (0.1f/float(nv_m[k]))/float(grad_accum), W.d_mtp_loss, T);
            double hl=0, hc=0, hm=0;
            CK(cudaMemcpy(&hl, W.d_loss, 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&hc, W.d_ce, 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&hm, W.d_mtp_loss, 8, cudaMemcpyDeviceToHost));
            if (!std::isfinite(hl) || !std::isfinite(hm)) { fprintf(stderr, "FATAL: NaN at step %d ga %d\n", step, ga); return 3; }
            r4v1_full_bwd(M, fa, &ro, W, sm, l_max, 1e-4f, true, true, unfreeze_ro, true, false);
            step_hl += hl; step_hc += hc * float(grad_accum); step_hm += hm * float(grad_accum);
            step_nv += nv;
            if (use_r) rep_tok += uint64_t(nv); else code_tok += uint64_t(nv);
        }
        if (step_nv < 16) continue;
        // Zero-mean [-8,+8] aux-loss-free bias balancers for 2I(120) diversity!
        float bstep_cl = 5e-4f, bstep_up = 5e-3f, bstep_lo = 2e-3f;
        for (int m = 0; m < R4_N_UP_M; ++m) k_update_bias_bal<<<1, N_CL>>>(M.clr_up[m].d_bias, M.clr_up[m].d_hits, N_CL, T/R4_CHUNK_S, bstep_cl);
        for (int m = 0; m < R4_N_MID_M; ++m) k_update_bias_bal<<<1, N_CL>>>(M.clr_mid[m].d_bias, M.clr_mid[m].d_hits, N_CL, T, bstep_cl);
        for (int b = 0; b < R4_N_MOE_UP; ++b) {
            k_r4v2b_update_bias_bal<<<1, 128>>>(M.moe_up[b].d_b, M.moe_up[b].d_h, R4_N_2I, (T/R4_CHUNK_S)*R4_K_MOE*grad_accum, bstep_up);
        }
        for (int b = 0; b < R4_N_MOE_LO; ++b) {
            k_r4v2b_update_bias_bal<<<1, 128>>>(M.moe_lo[b].d_b, M.moe_lo[b].d_h, R4_N_2I, T*R4_K_MOE*grad_accum, bstep_lo);
        }
        CK(cudaMemset(W.d_gnorm, 0, 8));
        for (const auto& p : M.all_p) {
            k_sum_sq_d<<<std::min<size_t>(64, (p.n+255)/256), 256>>>(p.g, p.n, W.d_gnorm);
        }
        if (unfreeze_ro) {
            k_sum_sq_d<<<std::min<size_t>(64, (ro.P_ro.n+255)/256), 256>>>(ro.P_ro.g, ro.P_ro.n, W.d_gnorm);
            k_sum_sq_d<<<std::min<size_t>(64, (ro.W_ro.n+255)/256), 256>>>(ro.W_ro.g, ro.W_ro.n, W.d_gnorm);
            k_sum_sq_d<<<std::min<size_t>(64, (ro.b_vocab.n+255)/256), 256>>>(ro.b_vocab.g, ro.b_vocab.n, W.d_gnorm);
        }
        double g2 = 0; CK(cudaMemcpy(&g2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
        float gnorm = float(std::sqrt(g2));
        float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f/gnorm) : (std::isfinite(gnorm) ? 1.0f : 0.0f);
        tot_tok += uint64_t(step_nv);
        float prog = float(std::min(1.0, double(std::max(0, step - warmup)) / double(std::max(1, lr_hor - warmup))));
        float lr = (step < warmup) ? (lr_peak * float(step) / float(std::max(1, warmup)))
                                   : (lr_min + 0.5f * (lr_peak - lr_min) * (1.0f + std::cos(3.14159265f * prog)));
        float bc1 = 1.0f - std::pow(0.9f, float(step)), bc2 = 1.0f - std::pow(0.999f, float(step));
        for (auto& p : M.all_p) {
            bool is_cb = (p.nm == "cb.C");
            bool is_moe = is_cb || p.nm.rfind("mu", 0) == 0 || p.nm.rfind("ml", 0) == 0;
            bool is_uort = is_cb || p.nm.find(".ts") != std::string::npos;
            float plr = is_moe ? (lr * moe_lr_mult) : lr;
            float wd = (p.is_mat && !is_uort) ? 0.01f : 0.0f;
            k_adamw_vec<<<(p.n+255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, plr, wd, bc1, bc2, gscale);
        }
        if (unfreeze_ro) {
            float rlr = lr * ro_lr_mult;
            k_adamw_vec<<<(ro.P_ro.n+255)/256, 256>>>(ro.P_ro.w, ro.P_ro.m, ro.P_ro.v, ro.P_ro.g, ro.P_ro.n, rlr, 0.01f, bc1, bc2, gscale);
            k_adamw_vec<<<(ro.W_ro.n+255)/256, 256>>>(ro.W_ro.w, ro.W_ro.m, ro.W_ro.v, ro.W_ro.g, ro.W_ro.n, rlr, 0.01f, bc1, bc2, gscale);
            k_adamw_vec<<<(ro.b_vocab.n+255)/256, 256>>>(ro.b_vocab.w, ro.b_vocab.m, ro.b_vocab.v, ro.b_vocab.g, ro.b_vocab.n, rlr, 0.0f, bc1, bc2, gscale);
        }
        sl += step_hl; sc_sum += step_hc / float(grad_accum); sm_sum += step_hm / float(grad_accum); lc++;
        if (step % log_every == 0 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[TRAIN] step=%5d L=%d t=%6.1fs tok=%9llu (code=%llu rep=%llu) tps=%7.1f | loss=%.4f ce=%.4f mtp=%.4f gnorm=%.2f lr=%.2e\n",
                   step, l_max, el, (unsigned long long)tot_tok, (unsigned long long)code_tok, (unsigned long long)rep_tok,
                   double(tot_tok)/std::max(0.1, el), sl/lc, sc_sum/lc, sm_sum/lc, gnorm, lr);
            sl = 0; sc_sum = 0; sm_sum = 0; lc = 0; fflush(stdout);
        }
        if (step % eval_every == 0 || step == 2500 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double sc = do_eval(step, el, tot_tok);
            M.save_ckpt(out_ckpt + ".last");
            if (unfreeze_ro) ro.save_pq_bin(out_ro + ".last", fa);
            if (sc < best_sc) {
                best_sc = sc; M.save_ckpt(out_ckpt); ro.save_pq_bin(out_ro, fa);
                printf("[CKPT] saved best score=%.4f -> %s + %s\n", best_sc, out_ckpt.c_str(), out_ro.c_str());
            }
        }
    }
    printf("[DONE] best_score=%.4f out_ckpt=%s out_ro=%s\n", best_sc, out_ckpt.c_str(), out_ro.c_str());
    printf("=== R4V2B_TRAIN_DONE ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Diagnostic Mode: Clean + SHUF-TILE-ID + SHUF-EXPERT + WIGNER-ZERO + MOE-ZERO + CB/RTR Health
// -----------------------------------------------------------------------------
static void print_runtime_rms(
    const R4Model& M, const FrozenAssets& fa, const R4Readout* ro, R4WS& W, R4SeqMeta& sm,
    const std::vector<int>& seq
) {
    const int T = 512, T_up = T / R4_CHUNK_S;
    std::vector<int> tk(T, 0);
    for (int i = 0; i < std::min(T, int(seq.size())); ++i) tk[i] = seq[i];
    int* d_toks = nullptr; CK(cudaMalloc(&d_toks, T*4));
    CK(cudaMemcpy(d_toks, tk.data(), T*4, cudaMemcpyHostToDevice));
    sm.upload({0}, {T}, T);
    r4v1_full_fwd(M, fa, ro, W, sm, d_toks, 8, true, false, false, false, true, false, false, true, 0, false);
    cudaFree(d_toks);

    auto report = [&](const char* nm, const float* d_xin, const float* d_out, int n_tok, const float* d_act, int n_act) {
        size_t nt = size_t(n_tok) * D;
        std::vector<float> hx(nt), ho(nt), ha(n_act);
        CK(cudaMemcpy(hx.data(), d_xin, nt*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ho.data(), d_out, nt*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ha.data(), d_act, size_t(n_act)*4, cudaMemcpyDeviceToHost));
        double sx = 0.0, sd = 0.0;
        for (size_t i = 0; i < nt; ++i) { double d = double(ho[i]) - double(hx[i]); sx += double(hx[i])*double(hx[i]); sd += d*d; }
        double rx = std::sqrt(sx / double(nt)), rd = std::sqrt(sd / double(nt));
        int nz = 0; for (int i = 0; i < n_act; ++i) if (ha[i] != 0.0f) nz++;
        printf("[RMS %-5s] x_in=%.3f delta=%.3f ratio=%.3f active=%.1f%%\n",
               nm, rx, rd, (rx > 1e-12) ? (rd / rx) : 0.0, 100.0 * double(nz) / double(n_act));
    };
    report("blk0", W.ba_bot.x_mid, W.ba_bot.out, T, W.ba_bot.fh, T * 512);
    report("blk7", W.ba_top.x_mid, W.ba_top.out, T, W.ba_top.fh, T * 512);
    for (int b = 0; b < R4_N_MOE_UP; ++b) {
        char nm[16]; snprintf(nm, sizeof(nm), "mu%d", b);
        report(nm, W.h_up_moe_in[b], W.ma_up[b].out, T_up, W.ma_up[b].fh_buck, T_up * R4_K_MOE * R4_RE_UP);
    }
    for (int b = 0; b < R4_N_MOE_LO; ++b) {
        char nm[16]; snprintf(nm, sizeof(nm), "ml%d", b);
        report(nm, W.h_mid_moe_in[b], W.ma_lo[b].out, T, W.ma_lo[b].fh_buck, T * R4_K_MOE * R4_RE_LO);
    }
    fflush(stdout);
}

static int run_diag(
    const std::string& bank, const std::string& ro_path, const std::string& ckpt_path,
    const std::string& prose_data, uint64_t prose_off, const std::string& code_data, uint64_t code_val_off,
    bool wigner_null
) {
    printf("=== R4-V2B DIAGNOSTIC AUDIT (ckpt=%s wigner_null=%d prose_off=%llu code_off=%llu) ===\n",
           ckpt_path.c_str(), int(wigner_null), (unsigned long long)prose_off, (unsigned long long)code_val_off);
    print_r4v2b_budget();
    FrozenAssets fa; fa.load(bank, ro_path);
    init_wigner_d_tables("/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin", wigner_null);
    R4Readout ro; ro.load(ro_path); ro.sync_into_fa(fa);
    R4Model M; M.init(); M.load_ckpt(ckpt_path);
    R4WS W; W.alloc(512); R4SeqMeta sm; sm.alloc_max(512, 1);
    auto vp_seq = load_val_seqs(prose_data, prose_off, 4096, 512);
    auto vc_seq = load_val_seqs(code_data, code_val_off, 4096, 512);

    auto vc_clean  = eval_r4v1(M, fa, &ro, W, sm, vc_seq, true, false, false, 0,    false, true);
    auto vp_clean  = eval_r4v1(M, fa, &ro, W, sm, vp_seq, true, false, false, 0,    false, false);
    auto vc_shuf_t = eval_r4v1(M, fa, &ro, W, sm, vc_seq, true, false, false, 1337, false, false);
    auto vc_shuf_e = eval_r4v1(M, fa, &ro, W, sm, vc_seq, true, false, true,  0,    false, false);
    auto vc_wz     = eval_r4v1(M, fa, &ro, W, sm, vc_seq, true, true,  false, 0,    false, false);
    auto vc_mz     = eval_r4v1(M, fa, &ro, W, sm, vc_seq, true, false, false, 0,    true,  false);

    printf("[DIAG CLEAN]        CODE d2P=%.4f pq=%.4f top1=%.2f%% top5=%.2f%% mtp=%.1f/%.1f/%.1f%% | PROSE d2P=%.4f pq=%.4f top1=%.2f%%\n",
           vc_clean.dense_2p, vc_clean.pq_hyb, vc_clean.top1, vc_clean.top5,
           vc_clean.mtp_t1[0], vc_clean.mtp_t1[1], vc_clean.mtp_t1[2],
           vp_clean.dense_2p, vp_clean.pq_hyb, vp_clean.top1);
    printf("[DIAG SHUF-TILE-ID] CODE d2P=%.4f (delta=%+.4f) top1=%.2f%%\n",
           vc_shuf_t.dense_2p, vc_shuf_t.dense_2p - vc_clean.dense_2p, vc_shuf_t.top1);
    printf("[DIAG SHUF-EXPERT]  CODE d2P=%.4f (delta=%+.4f) top1=%.2f%%\n",
           vc_shuf_e.dense_2p, vc_shuf_e.dense_2p - vc_clean.dense_2p, vc_shuf_e.top1);
    printf("[DIAG WIGNER-ZERO]  CODE d2P=%.4f (delta=%+.4f) top1=%.2f%%\n",
           vc_wz.dense_2p, vc_wz.dense_2p - vc_clean.dense_2p, vc_wz.top1);
    printf("[DIAG MOE-ZERO]     CODE d2P=%.4f (delta=%+.4f) top1=%.2f%%\n",
           vc_mz.dense_2p, vc_mz.dense_2p - vc_clean.dense_2p, vc_mz.top1);
    M.print_codebook_health("FINAL");
    M.print_router_health("FINAL");
    if (!vc_seq.empty()) print_runtime_rms(M, fa, &ro, W, sm, vc_seq[0]);
    printf("=== R4V2B_DIAG_DONE ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Live Eval-Stdio Serving Engine (JSONL, MAX_T=1024 for long-context recall)
// -----------------------------------------------------------------------------
static int run_eval_stdio(const std::string& bank, const std::string& ro_path, const std::string& ckpt_path, bool wigner_null) {
    FrozenAssets fa; fa.load(bank, ro_path);
    init_wigner_d_tables("/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin", wigner_null);
    R4Readout ro; ro.load(ro_path); ro.sync_into_fa(fa);
    R4Model M; M.init(); M.load_ckpt(ckpt_path);
    const int MAX_T = 1024;
    R4WS W; W.alloc(MAX_T);
    R4SeqMeta sm; sm.alloc_max(MAX_T, 1);
    int* d_toks; CK(cudaMalloc(&d_toks, MAX_T*4));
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
        for (int s = 0; s < max_new && int(seq.size()) < MAX_T; ++s) {
            int cur_len = int(seq.size());
            int T_pad = ((cur_len + R4_CHUNK_S - 1) / R4_CHUNK_S) * R4_CHUNK_S;
            if (T_pad > MAX_T) break;
            std::vector<int> tk(T_pad, 0); for (int i = 0; i < cur_len; ++i) tk[i] = seq[i];
            CK(cudaMemcpy(d_toks, tk.data(), T_pad*4, cudaMemcpyHostToDevice));
            sm.upload({0}, {T_pad}, T_pad);
            r4v1_full_fwd(M, fa, &ro, W, sm, d_toks, 8, true, false, false, false, true, false, false, true, 0);
            int last = cur_len - 1;
            for (int b = 0; b < PQ_B; ++b) {
                k_extract_sub<<<1, PQ_SUB>>>(W.Z+size_t(last)*RO_DIM, d_zb, 1, RO_DIM, b*PQ_SUB, PQ_SUB);
                gemm_f32(M.cub, d_zb, fa.d_cent_i8+size_t(b)*PQ_K*PQ_SUB, d_tb, 1, PQ_K, PQ_SUB);
                CK(cudaMemcpy(d_Tf+b*PQ_K, d_tb, size_t(PQ_K)*4, cudaMemcpyDeviceToDevice));
            }
            k_quant_lut_i8<<<1, 256>>>(d_Tf, d_Ti8, d_lsc, 1, PQ_B*PQ_K);
            k_pq_score_all<<<V32/256, 256>>>(d_Ti8, d_lsc, fa.d_codes, ro.b_vocab.w, d_s1, 1, V32, PQ_B, PQ_K);
            CK(cudaMemcpy(h_s1.data(), d_s1, size_t(V32)*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_lg.data(), W.logits+size_t(last)*V32, size_t(V32)*4, cudaMemcpyDeviceToHost));
            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin()+PQ_M, idx.end(), [&](int a, int b) { return h_s1[a] > h_s1[b]; });
            int best_v = idx[0]; float best_s = h_lg[best_v];
            for (int i = 1; i < PQ_M; ++i) if (h_lg[idx[i]] > best_s) { best_s = h_lg[idx[i]]; best_v = idx[i]; }
            gen.push_back(best_v); seq.push_back(best_v);
            if (best_v == 32765) break;
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("{\"id\":\"%s\",\"gen_ids\":[", id.c_str());
        for (size_t i = 0; i < gen.size(); ++i) printf("%s%d", i ? "," : "", gen[i]);
        printf("],\"tps\":%.2f}\n", double(gen.size())/std::max(1e-4, el));
        fflush(stdout);
    }
    return 0;
}

} // namespace r4v2b

int main(int argc, char** argv) {
    std::string mode = "verify";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string readout = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string uord_dir = "/mnt/nvme2tb/claude/uor-native/data/r4_corpus_v2/uord_50m";
    std::string replay_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/uord_250m";
    std::string prose_data = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string code_data = "/mnt/nvme2tb/claude/uor-native/data/r4_corpus_v2/val_code.u16";
    std::string warm_v2a = "", init_ckpt = "", ckpt = "r4v2b_stage2b_best.bin", out_ro = "r4v2b_stage2b_readout.bin";
    uint64_t code_val_off = 0ULL, prose_off = 654250223ULL;
    int B = 8, ga = 1, steps = 33000, lr_steps = 0, eval_every = 1500, warmup = 300, lmax_start = -1;
    float lr = 3e-4f, lr_min = 2e-5f, ro_mult = 0.25f, moe_mult = 2.0f, replay_frac = 0.0f, kl_alpha = 0.80f;
    bool unfreeze_ro = false, wigner_null = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--eval-stdio") mode = "eval-stdio";
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) readout = argv[++i];
        else if (a == "--uord" && i+1<argc) uord_dir = argv[++i];
        else if ((a == "--replay-uord" || a == "--replay-dir") && i+1<argc) replay_dir = argv[++i];
        else if (a == "--replay-frac" && i+1<argc) replay_frac = float(std::atof(argv[++i]));
        else if (a == "--kl-alpha" && i+1<argc) kl_alpha = float(std::atof(argv[++i]));
        else if (a == "--data" && i+1<argc) prose_data = argv[++i];
        else if (a == "--prose-off" && i+1<argc) prose_off = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--val-code" && i+1<argc) code_data = argv[++i];
        else if (a == "--val-code-off" && i+1<argc) code_val_off = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--warm-from-v2a" && i+1<argc) warm_v2a = argv[++i];
        else if ((a == "--init-ckpt" || a == "--init") && i+1<argc) init_ckpt = argv[++i];
        else if (a == "--ckpt" && i+1<argc) ckpt = argv[++i];
        else if ((a == "--out-ckpt" || a == "--out") && i+1<argc) ckpt = argv[++i];
        else if ((a == "--save-readout" || a == "--out-ro") && i+1<argc) out_ro = argv[++i];
        else if ((a == "--batch" || a == "--B") && i+1<argc) B = std::atoi(argv[++i]);
        else if (a == "--grad-accum" && i+1<argc) ga = std::atoi(argv[++i]);
        else if (a == "--steps" && i+1<argc) steps = std::atoi(argv[++i]);
        else if (a == "--lr-steps" && i+1<argc) lr_steps = std::atoi(argv[++i]);
        else if (a == "--eval-every" && i+1<argc) eval_every = std::atoi(argv[++i]);
        else if (a == "--warmup" && i+1<argc) warmup = std::atoi(argv[++i]);
        else if (a == "--lmax-start" && i+1<argc) lmax_start = std::atoi(argv[++i]);
        else if (a == "--lr" && i+1<argc) lr = float(std::atof(argv[++i]));
        else if (a == "--lr-min" && i+1<argc) lr_min = float(std::atof(argv[++i]));
        else if (a == "--ro-lr-mult" && i+1<argc) ro_mult = float(std::atof(argv[++i]));
        else if (a == "--moe-lr-mult" && i+1<argc) moe_mult = float(std::atof(argv[++i]));
        else if (a == "--unfreeze-readout" || a == "--unfreeze-ro") unfreeze_ro = true;
        else if (a == "--wigner-null") wigner_null = true;
    }
    if (lmax_start < 1) lmax_start = (!warm_v2a.empty() || !init_ckpt.empty()) ? 8 : 1;
    if (mode == "verify")     return r4v2b::run_verify(bank, readout, wigner_null);
    if (mode == "train")      return r4v2b::run_train(bank, readout, uord_dir, replay_dir, replay_frac,
                                                        prose_data, code_data, code_val_off,
                                                        warm_v2a, init_ckpt, ckpt, out_ro,
                                                        B, ga, steps, lr_steps, eval_every,
                                                        lr, lr_min, warmup, ro_mult, moe_mult, kl_alpha,
                                                        unfreeze_ro, wigner_null, lmax_start);
    if (mode == "diag")       return r4v2b::run_diag(bank, readout, ckpt, prose_data, prose_off, code_data, code_val_off, wigner_null);
    if (mode == "eval-stdio") return r4v2b::run_eval_stdio(bank, readout, ckpt, wigner_null);
    fprintf(stderr, "unknown --mode %s\n", mode.c_str());
    return 1;
}
