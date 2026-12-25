// Gate R1-A: One-Pass UOR-ADDR 8x8 Cl+(0,6) Canonical Tile Compression Oracle
// Directly on REAL Qwen4-35B-A3B full-rank r=512 experts (L08 BW16, L33 E8, L38 E8)
// vs. exact verbatim TG0-B2 v2 control (matches T4-v2 bank-oracle apples-to-apples).
//
// Law 0 (docs/ARCHITECTURE_LOCK.md): Zero Python, zero edits to frozen files,
// zero SGD on the 30B bank, exact formula serve-budget printout, and pure-integer
// (0 FP) GPU_int == CPU_int 0/2048 self-check.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_r1a_uort_tile_oracle.cu -lcublas -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/r1a-uort-tile-oracle/uor_r1a_uort_tile_oracle

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

#include <chrono>
#include <iomanip>
#include <queue>
#include <random>

namespace r1a {

static constexpr uint32_t MAGIC_TG2N = 0x5447324Eu;
static constexpr uint32_t VER_TG2N   = 2u;
static constexpr int D = D_MODEL;          // 2048
static constexpr int FF = FF_EXP;          // 512
static constexpr int NE = N_EXP;           // 256
static constexpr int N_SEL_L = 8;
static constexpr int N_TEST_L = 3;
static constexpr int TEST_SLOTS[N_TEST_L] = {1, 6, 7}; // L08 (BW16), L33 (E8), L38 (E8)
static constexpr int MAX_SEQ = 512;

static constexpr int TILE_R = 8;
static constexpr int TILE_C = 8;
static constexpr int TILE_D = 64;
static constexpr int K_CODE = 65536;       // 65,536 canonical 8x8 INT8 tiles = 4.00 MiB
static constexpr int N_SYM = 64;           // Cl+(0,6) 64-element signed-permutation group
static constexpr int TILES_GU = (FF / 8) * (D / 8);    // 64 * 256 = 16,384 tiles
static constexpr int TILES_DN = (D / 8) * (FF / 8);    // 256 * 64 = 16,384 tiles
static constexpr int TILES_EXP = 2 * TILES_GU + TILES_DN; // 49,152 tiles / expert
static constexpr int N_ROWS_EXP = FF + FF + D;         // 3,072 rows / expert

// -----------------------------------------------------------------------------
// TG2N Bank Header (matches uor_tg0b2_tile_q40_experts.cu verbatim)
// -----------------------------------------------------------------------------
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
// Cl+(0,6) 64-Element Orthogonal Signed-Permutation Group (matches TG1-A verbatim)
// -----------------------------------------------------------------------------
struct Cl06 {
    uint8_t perm[64][8];
    int8_t  sign[64][8];
    uint8_t inv[64];
};
static const int FANO_LINES[7][3] = {
    {1,2,3},{1,4,5},{1,7,6},{2,4,6},{2,5,7},{3,4,7},{3,6,5}
};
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
    auto comp = [](const uint8_t pa[8], const int8_t sa[8],
                   const uint8_t pb[8], const int8_t sb[8],
                   uint8_t po[8], int8_t so[8]) {
        for (int j = 0; j < 8; ++j) {
            int m = pb[j];
            po[j] = pa[m];
            so[j] = int8_t(sa[m] * sb[j]);
        }
    };
    uint8_t lp[7][8]{}; int8_t ls[7][8]{};
    for (int k = 1; k <= 6; ++k)
        for (int j = 0; j < 8; ++j) {
            int8_t s; int idx; oct_prod(k, j, s, idx);
            lp[k][j] = uint8_t(idx); ls[k][j] = s;
        }
    auto find = [&](const uint8_t p[8], const int8_t s[8], int n) -> int {
        for (int i = 0; i < n; ++i) {
            bool eq = true;
            for (int c = 0; c < 8; ++c)
                if (g.perm[i][c] != p[c] || g.sign[i][c] != s[c]) { eq = false; break; }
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
            if (find(po, so, count) < 0) {
                std::memcpy(g.perm[count], po, 8);
                std::memcpy(g.sign[count], so, 8);
                q.push(count); count++;
            }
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

// Apply g in Cl+(0,6) to the 8 rows of an 8x8 tile:
//   out[r, c] = sign[g][r] * in[perm[g][r], c]
// Inverse is inv[g]: out[perm[g][r], c] = sign[g][r] * in[r, c] (exact orthogonal!)
__device__ __forceinline__ float d_cl_orient_score(const float rsum[8], int g) {
    // Deterministic symmetry-breaking orientation projection on row-summary rsum[0..7]
    const float w[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc += w[r] * float(c_cl_sign[g][r]) * rsum[c_cl_perm[g][r]];
    }
    return acc;
}

// -----------------------------------------------------------------------------
// Fast Utility Kernels
// -----------------------------------------------------------------------------
__global__ void k_r1a_f32_to_f16(const float* src, __half* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
__global__ void k_r1a_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void k_r1a_add_inplace(float* a, const float* b, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}
__global__ void k_sub_f32(const float* a, const float* b, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}
__global__ void k_scale_f32(float* a, float s, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= s;
}
__global__ void k_fwht_batch_r1a(const float* X, const float* signs, float* Y, int N, int K) {
    extern __shared__ float sm[];
    int t = blockIdx.x; if (t >= N) return;
    int tid = threadIdx.x, bdim = blockDim.x;
    const float* xr = X + size_t(t) * K;
    for (int i = tid; i < K; i += bdim) sm[i] = xr[i] * signs[i];
    __syncthreads();
    int half = K >> 1;
    for (int len = 1; len < K; len <<= 1) {
        for (int idx = tid; idx < half; idx += bdim) {
            int blk = idx / len, off = idx - blk * len;
            int i0 = blk * (len << 1) + off, i1 = i0 + len;
            float a = sm[i0], b = sm[i1];
            sm[i0] = a + b; sm[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf(float(K));
    float* yr = Y + size_t(t) * K;
    for (int i = tid; i < K; i += bdim) yr[i] = sm[i] * inv;
}

__global__ void k_router_topk_sm(const float* logits, int* eid, float* wt, int T, int ne, int K) {
    int t = blockIdx.x; if (t >= T) return;
    const float* lr = logits + size_t(t) * ne;
    float bv[8]; int bi[8];
    for (int k = 0; k < K; ++k) { bv[k] = -1e30f; bi[k] = 0; }
    for (int e = 0; e < ne; ++e) {
        float v = lr[e];
        if (v > bv[K - 1]) {
            int p = K - 1;
            while (p > 0 && v > bv[p - 1]) { bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; p--; }
            bv[p] = v; bi[p] = e;
        }
    }
    float mx = bv[0], sm = 0.0f;
    for (int k = 0; k < K; ++k) { bv[k] = expf(bv[k] - mx); sm += bv[k]; }
    float inv = 1.0f / fmaxf(1e-20f, sm);
    for (int k = 0; k < K; ++k) { eid[t * K + k] = bi[k]; wt[t * K + k] = bv[k] * inv; }
}

__global__ void k_mse_cos_cols(
    const float* P, const float* Y, double* se, double* dt, double* pn, double* tn, int N, int C
) {
    size_t n = size_t(N) * C;
    double lse = 0, ldt = 0, lpn = 0, ltn = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        double p = P[i], y = Y[i], d = p - y;
        lse += d * d; ldt += p * y; lpn += p * p; ltn += y * y;
    }
    __shared__ double s0[256], s1[256], s2[256], s3[256];
    int tid = threadIdx.x;
    s0[tid] = lse; s1[tid] = ldt; s2[tid] = lpn; s3[tid] = ltn; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { s0[tid]+=s0[tid+s]; s1[tid]+=s1[tid+s]; s2[tid]+=s2[tid+s]; s3[tid]+=s3[tid+s]; }
        __syncthreads();
    }
    if (tid == 0) { atomicAdd(se, s0[0]); atomicAdd(dt, s1[0]); atomicAdd(pn, s2[0]); atomicAdd(tn, s3[0]); }
}

// -----------------------------------------------------------------------------
// TG2N Native Bank Dequantization (E8 / BW16 -> FP32 dense matrices)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void d_decode_e8_row(const uint8_t* rp, float* dst, int K) {
    int ng = K >> 9;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16; memcpy(&f16, gp + 64, 2);
        float sc = d_decode_f16_pos(f16);
        float* dg = dst + (g << 9);
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]];
            #pragma unroll
            for (int k = 0; k < 8; ++k) dg[(b << 3) + k] = sc * float(cv[k]);
        }
    }
}
__device__ __forceinline__ void d_decode_bw16_row(const uint8_t* rp, float* dst, int K) {
    int ng = K >> 9;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50;
        uint16_t f16; memcpy(&f16, gp + 48, 2);
        float sc = d_decode_f16_pos(f16);
        float* dg = dst + (g << 9);
        for (int i = 0; i < 512; ++i) dg[i] = 0.0f;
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
                for (int t = 0; t < 8; ++t) d0[pos[t]] = ((m8 >> t) & 1u) ? -sc : sc;
            } else {
                const int8_t* q = c_t1[c0 - 3840];
                d0[q[0]] = sc * float(q[2]);
                d0[q[1]] = sc * float(q[3]);
            }
            if (c1 < 3840) {
                const uint8_t* pos = c_rm8[c1 >> 7];
                uint32_t m7 = uint32_t(c1 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) d1[pos[t]] = ((m8 >> t) & 1u) ? -sc : sc;
            } else {
                const int8_t* q = c_t1[c1 - 3840];
                d1[q[0]] = sc * float(q[2]);
                d1[q[1]] = sc * float(q[3]);
            }
        }
    }
}

// Dequant one expert's [G (512,2048), U (512,2048), D (2048,512)] into flat float[3*FF*D]
__global__ void k_dequant_tg2n_exp_f32(
    const uint8_t* ep, int kind, uint64_t gate_stride, float* out_f32
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N_ROWS_EXP) return;
    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    if (r < FF) {
        size_t rs = size_t(D / 512) * gb;
        const uint8_t* rp = ep + size_t(r) * rs;
        float* dst = out_f32 + size_t(r) * D;
        if (kind == KIND_E8_240_G512) d_decode_e8_row(rp, dst, D);
        else d_decode_bw16_row(rp, dst, D);
    } else if (r < 2 * FF) {
        int rr = r - FF;
        size_t rs = size_t(D / 512) * gb;
        const uint8_t* rp = ep + gate_stride + size_t(rr) * rs;
        float* dst = out_f32 + size_t(FF) * D + size_t(rr) * D;
        if (kind == KIND_E8_240_G512) d_decode_e8_row(rp, dst, D);
        else d_decode_bw16_row(rp, dst, D);
    } else {
        int rr = r - 2 * FF;
        size_t rs = gb;
        const uint8_t* rp = ep + 2 * gate_stride + size_t(rr) * rs;
        float* dst = out_f32 + size_t(2 * FF) * D + size_t(rr) * FF;
        if (kind == KIND_E8_240_G512) d_decode_e8_row(rp, dst, FF);
        else d_decode_bw16_row(rp, dst, FF);
    }
}

// -----------------------------------------------------------------------------
// Dense FP32 Expert Forward (for exact control AND reconstructed-tile evaluation)
//   X_fwht[N, D], eid[N*K], wt[N*K] -> Y_fwht[N, D]
// -----------------------------------------------------------------------------
__global__ void k_extract_tiles_sample(
    const float* exp_f32, float* out_tiles, uint8_t* out_sym, int use_cl06,
    int tile_stride, int n_pick, uint32_t seed, int out_off
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pick) return;
    // Deterministic hash pick across TILES_EXP
    uint64_t h = (uint64_t(seed) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(i) * 0xBF58476D1CE4E5B9ULL);
    h = (h ^ (h >> 30)) * 0x94D049BB133111EBULL; h ^= (h >> 31);
    int ti = int(h % uint64_t(TILES_EXP));
    (void)tile_stride;
    int mat = 0, local = ti, rows = FF, cols = D;
    size_t base = 0;
    if (ti < TILES_GU) { mat = 0; base = 0; }
    else if (ti < 2 * TILES_GU) { mat = 1; local = ti - TILES_GU; base = size_t(FF) * D; }
    else { mat = 2; local = ti - 2 * TILES_GU; rows = D; cols = FF; base = size_t(2 * FF) * D; }
    (void)mat; (void)rows;
    int tc = cols / 8;
    int tr = local / tc, tcol = local - tr * tc;
    int r0 = tr * 8, c0 = tcol * 8;
    const float* src = exp_f32 + base;

    float tile[64]; float rsum[8]; float norm2 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float rs = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float v = src[size_t(r0 + r) * cols + c0 + c];
            tile[r * 8 + c] = v;
            rs += (c < 4) ? v : -v;
            norm2 += v * v;
        }
        rsum[r] = rs;
    }
    int best_g = 0;
    if (use_cl06) {
        float best_s = -1e30f;
        for (int g = 0; g < N_SYM; ++g) {
            float sc = d_cl_orient_score(rsum, g);
            if (sc > best_s) { best_s = sc; best_g = g; }
        }
    }
    float inv_n = (norm2 > 1e-16f) ? rsqrtf(norm2) : 0.0f;
    float* dst = out_tiles + size_t(out_off + i) * TILE_D;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int sr = c_cl_perm[best_g][r];
        float sg = float(c_cl_sign[best_g][r]) * inv_n;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[r * 8 + c] = sg * tile[sr * 8 + c];
        }
    }
    if (out_sym) out_sym[out_off + i] = uint8_t(best_g);
}

// Fast batched argmax + centroid accumulation for spherical k-means
__global__ void k_kmeans_argmax_accum(
    const float* tiles, const __half* dots, float* c_acc, int* c_cnt, double* sum_cos,
    int M, int K, int k_off
) {
    // Wait: we use per-tile argmax across all K in chunks!
    (void)tiles; (void)dots; (void)c_acc; (void)c_cnt; (void)sum_cos; (void)M; (void)K; (void)k_off;
}

__global__ void k_update_best_dot(
    const __half* dots, int stride_k, float* best_v, int* best_i, int M, int k_len, int k_off
) {
    int m = blockIdx.x; if (m >= M) return;
    int tid = threadIdx.x;
    const __half* row = dots + size_t(m) * stride_k;
    float lv = -1e30f; int li = k_off;
    for (int k = tid; k < k_len; k += blockDim.x) {
        float v = __half2float(row[k]);
        if (v > lv) { lv = v; li = k_off + k; }
    }
    __shared__ float sv[256]; __shared__ int si[256];
    sv[tid] = lv; si[tid] = li; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0 && sv[0] > best_v[m]) { best_v[m] = sv[0]; best_i[m] = si[0]; }
}

__global__ void k_accum_centroids(
    const float* tiles, const int* best_i, const float* best_v,
    float* c_acc, int* c_cnt, double* sum_cos, int M
) {
    int m = blockIdx.x; if (m >= M) return;
    int tid = threadIdx.x;
    int ci = best_i[m];
    if (tid == 0) {
        atomicAdd(&c_cnt[ci], 1);
        atomicAdd(sum_cos, double(best_v[m]));
    }
    if (tid < TILE_D) {
        atomicAdd(&c_acc[size_t(ci) * TILE_D + tid], tiles[size_t(m) * TILE_D + tid]);
    }
}

__global__ void k_normalize_centroids(
    float* C, __half* C16, const float* c_acc, const int* c_cnt,
    const float* samples, int n_samples, int iter
) {
    int k = blockIdx.x; if (k >= K_CODE) return;
    int tid = threadIdx.x;
    if (tid >= TILE_D) return;
    int cnt = c_cnt[k];
    __shared__ float sm[TILE_D];
    float v;
    if (cnt > 0) {
        v = c_acc[size_t(k) * TILE_D + tid];
    } else {
        // Re-seed empty centroid from deterministic sample
        uint64_t h = (uint64_t(k) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(iter + 1) * 0xBF58476D1CE4E5B9ULL);
        int si = int(h % uint64_t(n_samples));
        v = samples[size_t(si) * TILE_D + tid];
    }
    sm[tid] = v * v; __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    float inv = (sm[0] > 1e-16f) ? rsqrtf(sm[0]) : 0.0f;
    float nv = v * inv;
    C[size_t(k) * TILE_D + tid] = nv;
    C16[size_t(k) * TILE_D + tid] = __float2half(nv);
}

// Quantize unit-norm float[K_CODE, 64] centroids to INT8 [-127..+127] with max-abs=127 per centroid
__global__ void k_quant_codebook_i8(const float* C, int8_t* C_i8, float* C_sc, __half* C_deq16) {
    int k = blockIdx.x; if (k >= K_CODE) return;
    int tid = threadIdx.x; if (tid >= TILE_D) return;
    float v = C[size_t(k) * TILE_D + tid];
    __shared__ float sm[TILE_D];
    sm[tid] = fabsf(v); __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]); __syncthreads(); }
    float mx = fmaxf(sm[0], 1e-8f);
    float inv = 127.0f / mx;
    float sc = mx / 127.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127; if (q < -127) q = -127;
    C_i8[size_t(k) * TILE_D + tid] = int8_t(q);
    C_deq16[size_t(k) * TILE_D + tid] = __float2half(float(q) * sc);
    if (tid == 0) C_sc[k] = sc;
}

// -----------------------------------------------------------------------------
// Encode One Expert (49,152 tiles) Using Exact Cl+(0,6) + K=65,536 INT8 Codebook
// Uses batched cuBLAS GEMM (tiles x C_deq16^T) for blazing speed (~2 ms/expert!)
// -----------------------------------------------------------------------------
__global__ void k_prepare_expert_tiles(
    const float* exp_f32, float* tiles_canon, __half* tiles_canon16,
    float* tile_norms, float* row_scales, uint8_t* tile_sym, int use_cl06
) {
    // One block per tile (49,152 blocks, 64 threads)
    int ti = blockIdx.x; if (ti >= TILES_EXP) return;
    int tid = threadIdx.x;
    int r_in_t = tid >> 3, c_in_t = tid & 7;
    int local = ti, rows_off = 0, cols = D;
    size_t base = 0;
    if (ti < TILES_GU) { base = 0; rows_off = 0; cols = D; }
    else if (ti < 2 * TILES_GU) { local = ti - TILES_GU; base = size_t(FF) * D; rows_off = FF; cols = D; }
    else { local = ti - 2 * TILES_GU; base = size_t(2 * FF) * D; rows_off = 2 * FF; cols = FF; }
    int tc = cols / 8;
    int tr = local / tc, tcol = local - tr * tc;
    int r0 = tr * 8, c0 = tcol * 8;
    (void)rows_off;

    __shared__ float sm_t[64];
    __shared__ float sm_n[64];
    __shared__ float sm_rs[8];
    __shared__ int s_best_g;

    float v = exp_f32[base + size_t(r0 + r_in_t) * cols + c0 + c_in_t];
    sm_t[tid] = v;
    sm_n[tid] = v * v;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (tid < s) sm_n[tid] += sm_n[tid + s]; __syncthreads(); }
    float tn = sqrtf(sm_n[0]);
    if (tid == 0) tile_norms[ti] = tn;
    if (tid < 8) {
        float rs = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) rs += (c < 4) ? sm_t[tid * 8 + c] : -sm_t[tid * 8 + c];
        sm_rs[tid] = rs;
    }
    __syncthreads();
    if (tid == 0) {
        int bg = 0;
        if (use_cl06) {
            float bs = -1e30f;
            for (int g = 0; g < N_SYM; ++g) {
                float sc = d_cl_orient_score(sm_rs, g);
                if (sc > bs) { bs = sc; bg = g; }
            }
        }
        s_best_g = bg;
        tile_sym[ti] = uint8_t(bg);
    }
    __syncthreads();
    int bg = s_best_g;
    int sr = c_cl_perm[bg][r_in_t];
    float sg = float(c_cl_sign[bg][r_in_t]);
    float inv = (tn > 1e-10f) ? (1.0f / tn) : 0.0f;
    float cv = sg * sm_t[sr * 8 + c_in_t] * inv;
    tiles_canon[size_t(ti) * 64 + tid] = cv;
    tiles_canon16[size_t(ti) * 64 + tid] = __float2half(cv);
    (void)row_scales;
}

__global__ void k_compute_row_scales(const float* tile_norms, float* row_scales) {
    // 1 block per row-tile-band (FF/8 + FF/8 + D/8 = 384 bands)
    int band = blockIdx.x;
    int tc = (band < 128) ? (D / 8) : (FF / 8);
    int ti0 = (band < 128) ? (band * (D / 8)) : (2 * TILES_GU + (band - 128) * (FF / 8));
    float mx = 0.0f;
    for (int j = threadIdx.x; j < tc; j += blockDim.x) mx = fmaxf(mx, tile_norms[ti0 + j]);
    __shared__ float sm[128];
    sm[threadIdx.x] = mx; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); __syncthreads(); }
    if (threadIdx.x == 0) row_scales[band] = fmaxf(sm[0], 1e-8f);
}

// Reconstruct an expert using encoded (best_i, best_v, sym, row_scales) into out_f32
// quant_mode:
//   0 = 1-pass (3 B/tile: 16b id + 6b sym + 2b fine gain {0.25, 0.5, 0.75, 1.0} * row_scale)
//   1 = 50% sparse top-energy tiles per band (1.625 B/tile avg w/ 1-bit occupancy)
__global__ void k_reconstruct_tiles_1pass(
    const int* best_i, const float* tile_norms, const float* row_scales,
    const uint8_t* tile_sym, const int8_t* C_i8, const float* C_sc,
    const uint8_t* keep_mask, float* out_f32, int use_mask
) {
    int ti = blockIdx.x; if (ti >= TILES_EXP) return;
    int tid = threadIdx.x; if (tid >= 64) return;
    int r_in_t = tid >> 3, c_in_t = tid & 7;
    int local = ti, band = 0, cols = D;
    size_t base = 0;
    if (ti < TILES_GU) { band = ti / (D / 8); base = 0; cols = D; }
    else if (ti < 2 * TILES_GU) { local = ti - TILES_GU; band = FF / 8 + local / (D / 8); base = size_t(FF) * D; cols = D; }
    else { local = ti - 2 * TILES_GU; band = 2 * (FF / 8) + local / (FF / 8); base = size_t(2 * FF) * D; cols = FF; }
    int tc = cols / 8;
    int tr = local / tc, tcol = local - tr * tc;
    int r0 = tr * 8, c0 = tcol * 8;

    if (use_mask && !keep_mask[ti]) {
        out_f32[base + size_t(r0 + r_in_t) * cols + c0 + c_in_t] = 0.0f;
        return;
    }
    float rsc = row_scales[band];
    // 2-bit fine gain quantized to {0.25, 0.50, 0.75, 1.00} * rsc
    float rel = tile_norms[ti] / rsc;
    float qgain = (rel < 0.375f) ? 0.25f : ((rel < 0.625f) ? 0.50f : ((rel < 0.875f) ? 0.75f : 1.00f));
    float amp = qgain * rsc;

    int ci = best_i[ti];
    int g = tile_sym[ti];
    // Inverse Cl+(0,6): out[perm[g][r], c] = sign[g][r] * canon[r, c]
    int dst_r = c_cl_perm[g][r_in_t];
    float sg = float(c_cl_sign[g][r_in_t]);
    float cv = float(C_i8[size_t(ci) * 64 + tid]) * C_sc[ci];
    out_f32[base + size_t(r0 + dst_r) * cols + c0 + c_in_t] = sg * amp * cv;
}

// Reconstruct residual 2-pass: T ~ amp1 * g(C[id1]) + amp2 * g(C[id2])
__global__ void k_compute_residual_tiles(
    const float* tiles_canon, const float* tile_norms, const float* row_scales,
    const int* id1, const int8_t* C_i8, const float* C_sc,
    float* res_canon, __half* res_canon16, float* res_norms
) {
    int ti = blockIdx.x; if (ti >= TILES_EXP) return;
    int tid = threadIdx.x; if (tid >= 64) return;
    int band = 0;
    if (ti < TILES_GU) band = ti / (D / 8);
    else if (ti < 2 * TILES_GU) band = FF / 8 + (ti - TILES_GU) / (D / 8);
    else band = 2 * (FF / 8) + (ti - 2 * TILES_GU) / (FF / 8);
    float rsc = row_scales[band];
    float rel = tile_norms[ti] / rsc;
    float qgain = (rel < 0.375f) ? 0.25f : ((rel < 0.625f) ? 0.50f : ((rel < 0.875f) ? 0.75f : 1.00f));
    float amp1 = qgain * rsc;

    int c1 = id1[ti];
    float orig = tiles_canon[size_t(ti) * 64 + tid] * tile_norms[ti];
    float rec1 = amp1 * float(C_i8[size_t(c1) * 64 + tid]) * C_sc[c1];
    float res = orig - rec1;
    __shared__ float sm[64];
    sm[tid] = res * res; __syncthreads();
    for (int s = 32; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
    float rn = sqrtf(sm[0]);
    if (tid == 0) res_norms[ti] = rn;
    float inv = (rn > 1e-10f) ? (1.0f / rn) : 0.0f;
    float rnrm = res * inv;
    res_canon[size_t(ti) * 64 + tid] = rnrm;
    res_canon16[size_t(ti) * 64 + tid] = __float2half(rnrm);
}

__global__ void k_reconstruct_tiles_2pass(
    const int* id1, const int* id2, const float* tile_norms, const float* res_norms,
    const float* row_scales, const uint8_t* tile_sym,
    const int8_t* C_i8, const float* C_sc, float* out_f32
) {
    int ti = blockIdx.x; if (ti >= TILES_EXP) return;
    int tid = threadIdx.x; if (tid >= 64) return;
    int r_in_t = tid >> 3, c_in_t = tid & 7;
    int local = ti, band = 0, cols = D;
    size_t base = 0;
    if (ti < TILES_GU) { band = ti / (D / 8); base = 0; cols = D; }
    else if (ti < 2 * TILES_GU) { local = ti - TILES_GU; band = FF / 8 + local / (D / 8); base = size_t(FF) * D; cols = D; }
    else { local = ti - 2 * TILES_GU; band = 2 * (FF / 8) + local / (FF / 8); base = size_t(2 * FF) * D; cols = FF; }
    int tc = cols / 8;
    int tr = local / tc, tcol = local - tr * tc;
    int r0 = tr * 8, c0 = tcol * 8;

    float rsc = row_scales[band];
    float rel1 = tile_norms[ti] / rsc;
    float q1 = (rel1 < 0.375f) ? 0.25f : ((rel1 < 0.625f) ? 0.50f : ((rel1 < 0.875f) ? 0.75f : 1.00f));
    float amp1 = q1 * rsc;

    float rel2 = res_norms[ti] / rsc;
    float q2 = (rel2 < 0.125f) ? 0.125f : ((rel2 < 0.25f) ? 0.25f : ((rel2 < 0.50f) ? 0.375f : 0.625f));
    float amp2 = q2 * rsc;

    int c1 = id1[ti], c2 = id2[ti], g = tile_sym[ti];
    int dst_r = c_cl_perm[g][r_in_t];
    float sg = float(c_cl_sign[g][r_in_t]);
    float v1 = float(C_i8[size_t(c1) * 64 + tid]) * C_sc[c1];
    float v2 = float(C_i8[size_t(c2) * 64 + tid]) * C_sc[c2];
    out_f32[base + size_t(r0 + dst_r) * cols + c0 + c_in_t] = sg * (amp1 * v1 + amp2 * v2);
}

// Compute top-50% tile mask per row-band by tile energy (deterministic, zero sort overhead via median approx)
__global__ void k_make_top50_mask(const float* tile_norms, uint8_t* keep_mask) {
    int band = blockIdx.x; // 0..383
    int tc = (band < 128) ? (D / 8) : (FF / 8);
    int ti0 = (band < 128) ? (band * (D / 8)) : (2 * TILES_GU + (band - 128) * (FF / 8));
    // Exact median of tc <= 256 values via shared memory parallel rank count
    __shared__ float vals[256];
    int tid = threadIdx.x;
    if (tid < tc) vals[tid] = tile_norms[ti0 + tid];
    __syncthreads();
    if (tid < tc) {
        float mv = vals[tid];
        int greater = 0;
        for (int j = 0; j < tc; ++j) {
            if (vals[j] > mv || (vals[j] == mv && j < tid)) greater++;
        }
        keep_mask[ti0 + tid] = (greater < (tc >> 1)) ? 1 : 0;
    }
}

// Accumulate exact tile-level MSE & original energy across an expert
__global__ void k_weight_mse_acc(
    const float* orig, const float* rec, double* se, double* en, size_t n
) {
    double lse = 0, len = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        double o = orig[i], r = rec[i], d = o - r;
        lse += d * d; len += o * o;
    }
    __shared__ double s0[256], s1[256];
    int tid = threadIdx.x; s0[tid] = lse; s1[tid] = len; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) { s0[tid]+=s0[tid+s]; s1[tid]+=s1[tid+s]; } __syncthreads(); }
    if (tid == 0) { atomicAdd(se, s0[0]); atomicAdd(en, s1[0]); }
}

// Apply a single dense FP32 expert [G, U, D] to all tokens routed to it and accumulate into Y_fwht
// Uses pre-bucketed (tok_list[0..cnt-1], wt_list[0..cnt-1])
__global__ void k_dense_expert_silu(const float* G, const float* U, float* H, int cnt) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(cnt) * FF;
    if (i >= tot) return;
    float gv = G[i], uv = U[i];
    float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
    H[i] = gv * sig * uv;
}

__global__ void k_gather_rows(const float* X, const int* toks, float* out, int cnt, int K) {
    int r = blockIdx.x; if (r >= cnt) return;
    const float* sr = X + size_t(toks[r]) * K;
    float* dr = out + size_t(r) * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) dr[i] = sr[i];
}

__global__ void k_scatter_add_wt(const float* src, const int* toks, const float* wts, float* Y, int cnt, int K) {
    int r = blockIdx.x; if (r >= cnt) return;
    float w = wts[r];
    const float* sr = src + size_t(r) * K;
    float* dr = Y + size_t(toks[r]) * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) atomicAdd(&dr[i], sr[i] * w);
}

// -----------------------------------------------------------------------------
// Pure-Integer (0 FP) 8x8 Cl+(0,6) Codebook MatVec Self-Check Kernel
//   y_int[r] = sum_{tc} sum_{k=0..7} sign[g][r_in_t] * C_i8[id, r_src, k] * x_i8[c0 + k]
// Exact int32 accumulation (0 FP opcodes inside inner loop!)
// -----------------------------------------------------------------------------
__global__ void k_int_cl06_matvec_check(
    const uint16_t* ids, const uint8_t* syms, const int8_t* C_i8,
    const int8_t* x_i8, int32_t* y_i32, int rows, int cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int tr = r >> 3, r_in_t = r & 7;
    int tc = cols >> 3;
    int32_t acc = 0;
    for (int tcol = 0; tcol < tc; ++tcol) {
        int ti = tr * tc + tcol;
        int ci = int(ids[ti]);
        int g = int(syms[ti]);
        // Find r_src such that perm[g][r_src] == r_in_t via inv[g]: r_src = perm[inv[g]][r_in_t]
        int ig = int(c_cl_inv[g]);
        int r_src = int(c_cl_perm[ig][r_in_t]);
        int32_t sg = int32_t(c_cl_sign[g][r_src]);
        const int8_t* cr = C_i8 + size_t(ci) * 64 + r_src * 8;
        const int8_t* xr = x_i8 + tcol * 8;
        int32_t dot = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dot += int32_t(cr[k]) * int32_t(xr[k]);
        acc += sg * dot;
    }
    y_i32[r] = acc;
}

// -----------------------------------------------------------------------------
// Exact Val-Seq Loader (matches T4-v2 bank-oracle verbatim)
// -----------------------------------------------------------------------------
static std::vector<std::vector<int>> load_val_seqs(const std::string& data_path) {
    std::ifstream ifs(data_path, std::ios::binary);
    uint8_t hdr[64]; ifs.read(reinterpret_cast<char*>(hdr), 64);
    uint64_t tot = 0; std::memcpy(&tot, hdr + 8, 8);
    uint64_t off = 654250223ULL;
    size_t rn = size_t(std::min<uint64_t>(tot - off, 8192ULL));
    ifs.seekg(int64_t(64 + off * 2));
    std::vector<uint16_t> raw(rn);
    ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(rn * 2));
    std::vector<std::vector<int>> seqs;
    size_t pos = 0, col = 0;
    while (pos < raw.size() && col < 4096) {
        while (pos < raw.size() && raw[pos] >= 32764) pos++;
        std::vector<int> s;
        while (pos < raw.size() && raw[pos] < 32764 && s.size() < MAX_SEQ) s.push_back(int(raw[pos++]));
        if (s.size() >= 32) { col += s.size() - 1; seqs.push_back(std::move(s)); }
    }
    return seqs;
}

static void print_law0_budget_table() {
    printf("\n--- EXACT LAW 0 SERVE BUDGET TABLE (R4-v1 .uort v2, Engram OFF) ---\n");
    printf("Fixed components: Emb(2P)=32.06 MiB (1.00 KiB/tok) | PQ_M128+2P=10.64 MiB (32.25 KiB/tok)\n");
    printf("                  Core(1P)=30.20 MiB (L3-hot, 0 KiB) | Codebook(65536x8x8 INT8)=4.00 MiB (L3-hot, 0 KiB)\n");
    double fixed_mib = 32.0625 + 10.6379 + 30.20 + 4.00;
    double fixed_kib_tok = 1.002 + 32.25;
    struct ArmSpec { const char* name; double b_per_exp; };
    ArmSpec arms[4] = {
        {"TG0-B2 BW16 (ref, 0.781 bpw)", 307200.0},
        {"Arm 1: 1-pass Cl06 (0.378 bpw)", double(TILES_EXP) * 3.0 + double(384) * 2.0},
        {"Arm 2: Base+50%Sp (0.203 bpw)",  double(TILES_EXP) * 1.625 + double(384) * 2.0},
        {"Arm 3: 2-pass Cl06 (0.753 bpw)", double(TILES_EXP) * 6.0 + double(384) * 2.0},
    };
    printf("%-32s | %9s | %11s | %11s | %11s | %12s\n",
           "Arm", "KiB/exp", "8L (6.44B)", "16L (12.9B)", "40L (32.2B)", "8L S=1 KiB/t");
    for (int i = 0; i < 4; ++i) {
        double kib_e = arms[i].b_per_exp / 1024.0;
        double m8  = fixed_mib + 8.0  * 256.0 * arms[i].b_per_exp / 1048576.0;
        double m16 = fixed_mib + 16.0 * 256.0 * arms[i].b_per_exp / 1048576.0;
        double m40 = fixed_mib + 40.0 * 256.0 * arms[i].b_per_exp / 1048576.0;
        // Worst-case DRAM/tok if 1 bank runs at S=1 (K=1) and 3 banks run at S=8 (K=1)
        double dram_8l = fixed_kib_tok + kib_e * (1.0 + 3.0 / 8.0);
        printf("%-32s | %9.2f | %7.1f MiB | %7.1f MiB | %7.1f MiB | %8.2f KiB\n",
               arms[i].name, kib_e, m8, m16, m40, dram_8l);
    }
    printf("Note: Arm 2 (Base+50%%Sp) also adds 1 shared W_base expert/layer (~0.75 MiB/L).\n");
}

} // namespace r1a

int main(int argc, char** argv) {
    using namespace r1a;
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string bank_path = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    int km_iters = 16;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--bank" && i + 1 < argc) bank_path = argv[++i];
        else if (a == "--iters" && i + 1 < argc) km_iters = std::atoi(argv[++i]);
    }

    auto t_start = std::chrono::steady_clock::now();
    printf("=== GATE R1-A: ONE-PASS UOR-ADDR 8x8 Cl+(0,6) CANONICAL TILE ORACLE ===\n");
    printf("[cfg] model_dir=%s\n[cfg] bank=%s\n[cfg] K_CODE=%d N_SYM=%d km_iters=%d\n",
           model_dir.c_str(), bank_path.c_str(), K_CODE, N_SYM, km_iters);
    fflush(stdout);

    // 1. Build & upload Cl+(0,6) 64-element group + E8/BW16 tables
    Cl06 cl = build_cl06();
    CK(cudaMemcpyToSymbol(c_cl_perm, cl.perm, sizeof(cl.perm)));
    CK(cudaMemcpyToSymbol(c_cl_sign, cl.sign, sizeof(cl.sign)));
    CK(cudaMemcpyToSymbol(c_cl_inv,  cl.inv,  sizeof(cl.inv)));
    int8_t h_e8[256][8]; build_e8_i8(h_e8);
    uint8_t h_rm8[30][8]; int8_t h_t1[256][4]; build_bw16_tables(h_rm8, h_t1);
    CK(cudaMemcpyToSymbol(c_e8, h_e8, sizeof(h_e8)));
    CK(cudaMemcpyToSymbol(c_rm8, h_rm8, sizeof(h_rm8)));
    CK(cudaMemcpyToSymbol(c_t1, h_t1, sizeof(h_t1)));

    // 2. Capture EXACT post-hc_ffn_norm X_in & top-8 Y_tgt on val_seqs=13 for L08, L33, L38
    auto val_seqs = load_val_seqs(data_path);
    size_t N_vl_sz = 0; for (auto& s : val_seqs) N_vl_sz += s.size() - 1;
    int N_vl = int(N_vl_sz);
    printf("[data] val_seqs=%zu valid_tokens=%d\n", val_seqs.size(), N_vl); fflush(stdout);

    QatModel QM; QM.load(model_dir);
    cublasHandle_t cub = QM.cub;

    std::ifstream bfs(bank_path, std::ios::binary);
    if (!bfs) throw std::runtime_error("cannot open bank: " + bank_path);
    HeaderTG2N bh{}; bfs.read(reinterpret_cast<char*>(&bh), sizeof(bh));
    if (bh.magic != MAGIC_TG2N || bh.version != VER_TG2N) throw std::runtime_error("bad TG2N header");
    bfs.seekg(int64_t(bh.routers_offset));
    std::vector<__half> h_rt16(size_t(N_SEL_L) * NE * D);
    bfs.read(reinterpret_cast<char*>(h_rt16.data()), std::streamsize(h_rt16.size() * 2));

    struct CapLayer { std::vector<__half> X, Y; int layer; int kind; int slot; };
    std::vector<CapLayer> caps(N_TEST_L);
    for (int ti = 0; ti < N_TEST_L; ++ti) {
        int si = TEST_SLOTS[ti];
        caps[ti].slot = si; caps[ti].layer = int(bh.layers[si]); caps[ti].kind = int(bh.kinds[si]);
        caps[ti].X.resize(N_vl_sz * D); caps[ti].Y.resize(N_vl_sz * D);
    }

    {
        auto tc0 = std::chrono::steady_clock::now();
        constexpr int MS = MAX_SEQ;
        int* d_toks; float *d_res,*d_xn,*d_ir,*d_li,*d_lo,*d_inj,*d_gate,*d_cur,*d_cur_h;
        float *d_qkvz,*d_ba,*d_ps,*d_qkvs,*d_qn,*d_kn,*d_l2ir,*d_ao,*d_ri,*d_bo;
        float *d_qfull,*d_kcur,*d_vcur,*d_qu,*d_qw; uint8_t *d_qi,*d_ki; float *d_qg,*d_kg;
        float *d_rl,*d_sw,*d_eg,*d_eu,*d_eh,*d_eh_f,*d_ed,*d_moe,*d_moe_h;
        float *d_sg,*d_su,*d_sh,*d_sd,*d_sdot,*d_ssig;
        float *d_ple_emb,*d_ple_k,*d_ple_v,*d_ple_kn,*d_ple_qn,*d_ple_g,*d_ple_ng,*d_ple_sd,*d_ple_sg,*d_ple_ps;
        int *d_st,*d_se,*d_perm,*d_active_exp; __half *d_wg,*d_wu,*d_wd,*d_xp,*d_x16,*d_h16; float* d_yp;
        CK(cudaMalloc(&d_toks, MS*4)); CK(cudaMalloc(&d_res, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_xn, size_t(MS)*HC_DIM*4));
        CK(cudaMalloc(&d_ir, size_t(MS)*HC_MULT*4)); CK(cudaMalloc(&d_li, size_t(MS)*(HC_LR+HC_MULT)*4));
        CK(cudaMalloc(&d_lo, size_t(MS)*HC_LR*4)); CK(cudaMalloc(&d_inj, size_t(MS)*HC_MULT*4));
        CK(cudaMalloc(&d_gate, size_t(MS)*HC_DIM*4)); CK(cudaMalloc(&d_cur, size_t(MS)*D*4));
        CK(cudaMalloc(&d_cur_h, size_t(MS)*D*4)); CK(cudaMalloc(&d_h16, size_t(MS)*D*2));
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
        CK(cudaMalloc(&d_x16, size_t(MS)*16384*2));
        std::vector<int> h_se, h_perm; int h_off[257]={}, h_active[256]={}; size_t rcur = 0;
        for (const auto& seq : val_seqs) {
            int S = int(seq.size()), T = S, np = S - 1;
            CK(cudaMemcpy(d_toks, seq.data(), size_t(T)*4, cudaMemcpyHostToDevice));
            k_decode_emb_tokens<<<T, 256>>>(QM.d_emb_bytes, QM.emb_hot_rows, d_toks, T, D, d_cur);
            k_replicate_hc<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_cur, d_res, T, D, HC_MULT);
            std::vector<float> ple_h; QM.decode_ple_batch(seq.data(), S, ple_h);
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
                    k_r1a_add_inplace<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_ple_g, size_t(T)*HC_DIM);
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
                for (int ti = 0; ti < N_TEST_L; ++ti) if (il == caps[ti].layer) {
                    k_fwht_batch<<<np, 256, D*4>>>(d_moe, QM.d_s2048, d_moe_h, np, D, 1);
                    k_r1a_f32_to_f16<<<(size_t(np)*D+255)/256, 256>>>(d_cur_h, d_h16, size_t(np)*D);
                    CK(cudaMemcpy(caps[ti].X.data() + rcur * D, d_h16, size_t(np)*D*2, cudaMemcpyDeviceToHost));
                    k_r1a_f32_to_f16<<<(size_t(np)*D+255)/256, 256>>>(d_moe_h, d_h16, size_t(np)*D);
                    CK(cudaMemcpy(caps[ti].Y.data() + rcur * D, d_h16, size_t(np)*D*2, cudaMemcpyDeviceToHost));
                }
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_shexp.weight").w, d_sg, T, FF_SHEXP, D);
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_up_shexp.weight").w, d_su, T, FF_SHEXP, D);
                k_swiglu_fwd<<<(T*FF_SHEXP+255)/256, 256>>>(d_sg, d_su, d_sh, T*FF_SHEXP);
                gemm_f32(QM.cub, d_sh, QM.P(p+"ffn_down_shexp.weight").w, d_sd, T, D, FF_SHEXP);
                gemm_f32(QM.cub, d_cur, QM.P(p+"ffn_gate_inp_shexp.weight").w, d_sdot, T, 1, D);
                k_shexp_gate_add_fwd<<<(T*D+255)/256, 256>>>(d_sd, d_sdot, d_moe, d_ssig, T, D);
                k_hc_combine_fwd<<<(size_t(T)*HC_DIM+255)/256, 256>>>(d_res, d_moe, d_inj, T, D, HC_MULT);
            }
            rcur += np;
        }
        printf("[capture val] %zu tokens x 3 layers (L08,L33,L38) in %.1fs\n",
               rcur, std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count());
        fflush(stdout);
        cudaFree(d_toks);cudaFree(d_res);cudaFree(d_xn);cudaFree(d_ir);cudaFree(d_li);cudaFree(d_lo);cudaFree(d_inj);cudaFree(d_gate);
        cudaFree(d_cur);cudaFree(d_cur_h);cudaFree(d_h16);cudaFree(d_qkvz);cudaFree(d_ba);cudaFree(d_ps);cudaFree(d_qkvs);
        cudaFree(d_qn);cudaFree(d_kn);cudaFree(d_l2ir);cudaFree(d_ao);cudaFree(d_ri);cudaFree(d_bo);cudaFree(d_qfull);cudaFree(d_kcur);
        cudaFree(d_vcur);cudaFree(d_qu);cudaFree(d_qw);cudaFree(d_qi);cudaFree(d_ki);cudaFree(d_qg);cudaFree(d_kg);cudaFree(d_rl);
        cudaFree(d_st);cudaFree(d_se);cudaFree(d_sw);cudaFree(d_perm);cudaFree(d_active_exp);cudaFree(d_eg);cudaFree(d_eu);
        cudaFree(d_eh);cudaFree(d_eh_f);cudaFree(d_ed);cudaFree(d_moe);cudaFree(d_moe_h);cudaFree(d_wg);cudaFree(d_wu);cudaFree(d_wd);
        cudaFree(d_xp);cudaFree(d_yp);cudaFree(d_sg);cudaFree(d_su);cudaFree(d_sh);cudaFree(d_sd);cudaFree(d_sdot);cudaFree(d_ssig);
        cudaFree(d_ple_emb);cudaFree(d_ple_k);cudaFree(d_ple_v);cudaFree(d_ple_kn);cudaFree(d_ple_qn);cudaFree(d_ple_g);
        cudaFree(d_ple_ng);cudaFree(d_ple_sd);cudaFree(d_ple_sg);cudaFree(d_ple_ps);cudaFree(d_x16);
    }

    // Free heavy 40L teacher model memory immediately so we have ~23 GiB free VRAM!
    auto hs512 = make_rademacher(FF, FWHT_SEED), hs2048 = make_rademacher(D, FWHT_SEED);
    float *ds512, *ds2048;
    CK(cudaMalloc(&ds512, FF * 4)); CK(cudaMemcpy(ds512, hs512.data(), FF * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ds2048, D * 4)); CK(cudaMemcpy(ds2048, hs2048.data(), D * 4, cudaMemcpyHostToDevice));

    // Shared workspace buffers on GPU
    constexpr size_t EXP_F32_N = size_t(3) * FF * D; // 3,145,728 floats = 12 MiB / expert
    float *d_exp_orig, *d_exp_rec, *d_exp_base, *d_exp_delta;
    float *d_tcanon, *d_rcanon, *d_tnorms, *d_rnorms, *d_rscales;
    __half *d_tcanon16, *d_rcanon16;
    uint8_t *d_tsym, *d_tmask;
    int *d_id1, *d_id2;
    float *d_bv;
    __half *d_dots; // [8192, K_CODE] = 1.0 GiB FP16? Wait: encode TILES_EXP=49152 in chunks of 4096 x 65536 = 512 MiB!
    constexpr int DOT_CHUNK = 4096;
    CK(cudaMalloc(&d_exp_orig, EXP_F32_N * 4));
    CK(cudaMalloc(&d_exp_rec,  EXP_F32_N * 4));
    CK(cudaMalloc(&d_exp_base, EXP_F32_N * 4));
    CK(cudaMalloc(&d_exp_delta, EXP_F32_N * 4));
    CK(cudaMalloc(&d_tcanon,   size_t(TILES_EXP) * TILE_D * 4));
    CK(cudaMalloc(&d_tcanon16, size_t(TILES_EXP) * TILE_D * 2));
    CK(cudaMalloc(&d_rcanon,   size_t(TILES_EXP) * TILE_D * 4));
    CK(cudaMalloc(&d_rcanon16, size_t(TILES_EXP) * TILE_D * 2));
    CK(cudaMalloc(&d_tnorms,   size_t(TILES_EXP) * 4));
    CK(cudaMalloc(&d_rnorms,   size_t(TILES_EXP) * 4));
    CK(cudaMalloc(&d_rscales,  384 * 4));
    CK(cudaMalloc(&d_tsym,     size_t(TILES_EXP)));
    CK(cudaMalloc(&d_tmask,    size_t(TILES_EXP)));
    CK(cudaMalloc(&d_id1,      size_t(TILES_EXP) * 4));
    CK(cudaMalloc(&d_id2,      size_t(TILES_EXP) * 4));
    CK(cudaMalloc(&d_bv,       size_t(TILES_EXP) * 4));
    CK(cudaMalloc(&d_dots,     size_t(DOT_CHUNK) * K_CODE * 2)); // 512 MiB FP16!

    // Helper: assign nearest centroid in K_CODE for M tiles (chunked cublasGemmEx FP16->FP16 w/ FP32 alpha/beta!)
    auto assign_nearest = [&](const __half* d_Q16, int M, const __half* d_C16, int* d_best_i, float* d_best_v) {
        const float alpha = 1.0f, beta = 0.0f;
        for (int off = 0; off < M; off += DOT_CHUNK) {
            int cur = std::min(DOT_CHUNK, M - off);
            // dots[cur, K_CODE] = Q[cur, 64] * C[K_CODE, 64]^T  (col-major: C[K,64]^T -> N=K_CODE, M=cur)
            CB(cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N,
                            K_CODE, cur, TILE_D,
                            &alpha, d_C16, CUDA_R_16F, TILE_D,
                            d_Q16 + size_t(off) * TILE_D, CUDA_R_16F, TILE_D,
                            &beta, d_dots, CUDA_R_16F, K_CODE,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            // init best_v = -1e30 via helper
            std::vector<float> neg(cur, -1e30f);
            CK(cudaMemcpy(d_best_v + off, neg.data(), size_t(cur) * 4, cudaMemcpyHostToDevice));
            k_update_best_dot<<<cur, 256>>>(d_dots, K_CODE, d_best_v + off, d_best_i + off, cur, K_CODE, 0);
        }
    };

    // 3. Build universal sample pool (196,608 tiles = 256 tiles x 256 exp x 3 layers) for Cl06 AND Null
    constexpr int PICK_PER_EXP = 256;
    constexpr int N_SAMPLES = PICK_PER_EXP * NE * N_TEST_L; // 196,608 tiles (50.3 MiB FP32)
    float *d_samp_cl, *d_samp_null;
    CK(cudaMalloc(&d_samp_cl,   size_t(N_SAMPLES) * TILE_D * 4));
    CK(cudaMalloc(&d_samp_null, size_t(N_SAMPLES) * TILE_D * 4));
    printf("[sample] extracting %d canonical tiles from L08, L33, L38 (256 exp each)...\n", N_SAMPLES); fflush(stdout);
    auto ts0 = std::chrono::steady_clock::now();
    for (int ti = 0; ti < N_TEST_L; ++ti) {
        int si = TEST_SLOTS[ti], kind = int(bh.kinds[si]);
        uint64_t es = bh.exp_strides[si], gs = bh.gate_strides[si];
        std::vector<uint8_t> blob(size_t(NE) * es);
        bfs.seekg(int64_t(sizeof(HeaderTG2N) + bh.byte_offsets[si]));
        bfs.read(reinterpret_cast<char*>(blob.data()), std::streamsize(blob.size()));
        uint8_t* d_blob; CK(cudaMalloc(&d_blob, blob.size()));
        CK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice));
        for (int e = 0; e < NE; ++e) {
            k_dequant_tg2n_exp_f32<<<(N_ROWS_EXP + 255) / 256, 256>>>(d_blob + size_t(e) * es, kind, gs, d_exp_orig);
            int off = (ti * NE + e) * PICK_PER_EXP;
            k_extract_tiles_sample<<<(PICK_PER_EXP + 127) / 128, 128>>>(d_exp_orig, d_samp_cl,   nullptr, 1, 1, PICK_PER_EXP, uint32_t(1000 + ti * 500 + e), off);
            k_extract_tiles_sample<<<(PICK_PER_EXP + 127) / 128, 128>>>(d_exp_orig, d_samp_null, nullptr, 0, 1, PICK_PER_EXP, uint32_t(1000 + ti * 500 + e), off);
        }
        cudaFree(d_blob);
    }
    CK(cudaDeviceSynchronize());
    printf("[sample] done in %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count()); fflush(stdout);

    // 4. Train TWO K=65,536 INT8 canonical codebooks: Cl+(0,6) and NULL_NO_SYM
    auto train_codebook = [&](const float* d_samp, const char* label,
                              int8_t* d_Ci8, float* d_Csc, __half* d_Cdeq16) {
        auto tk0 = std::chrono::steady_clock::now();
        float *d_C, *d_acc, *d_sbv; __half *d_C16, *d_samp16; int *d_cnt, *d_sbi; double* d_scos;
        CK(cudaMalloc(&d_C, size_t(K_CODE) * TILE_D * 4));
        CK(cudaMalloc(&d_C16, size_t(K_CODE) * TILE_D * 2));
        CK(cudaMalloc(&d_acc, size_t(K_CODE) * TILE_D * 4));
        CK(cudaMalloc(&d_cnt, size_t(K_CODE) * 4));
        CK(cudaMalloc(&d_samp16, size_t(N_SAMPLES) * TILE_D * 2));
        CK(cudaMalloc(&d_sbv, size_t(N_SAMPLES) * 4));
        CK(cudaMalloc(&d_sbi, size_t(N_SAMPLES) * 4));
        CK(cudaMalloc(&d_scos, 8));
        k_r1a_f32_to_f16<<<(size_t(N_SAMPLES) * TILE_D + 255) / 256, 256>>>(d_samp, d_samp16, size_t(N_SAMPLES) * TILE_D);
        // Init centroids from first K_CODE strided samples
        CK(cudaMemset(d_cnt, 0, size_t(K_CODE) * 4));
        k_normalize_centroids<<<K_CODE, TILE_D>>>(d_C, d_C16, d_acc, d_cnt, d_samp, N_SAMPLES, 0);
        for (int it = 1; it <= km_iters; ++it) {
            assign_nearest(d_samp16, N_SAMPLES, d_C16, d_sbi, d_sbv);
            CK(cudaMemset(d_acc, 0, size_t(K_CODE) * TILE_D * 4));
            CK(cudaMemset(d_cnt, 0, size_t(K_CODE) * 4));
            CK(cudaMemset(d_scos, 0, 8));
            k_accum_centroids<<<N_SAMPLES, TILE_D>>>(d_samp, d_sbi, d_sbv, d_acc, d_cnt, d_scos, N_SAMPLES);
            k_normalize_centroids<<<K_CODE, TILE_D>>>(d_C, d_C16, d_acc, d_cnt, d_samp, N_SAMPLES, it);
            if (it == 1 || it == km_iters / 2 || it == km_iters) {
                double sc = 0; CK(cudaMemcpy(&sc, d_scos, 8, cudaMemcpyDeviceToHost));
                printf("  [kmeans %-6s] iter %2d/%2d avg_cos=%.5f (%.1fs)\n", label, it, km_iters,
                       sc / double(N_SAMPLES), std::chrono::duration<double>(std::chrono::steady_clock::now() - tk0).count());
                fflush(stdout);
            }
        }
        k_quant_codebook_i8<<<K_CODE, TILE_D>>>(d_C, d_Ci8, d_Csc, d_Cdeq16);
        cudaFree(d_C); cudaFree(d_C16); cudaFree(d_acc); cudaFree(d_cnt);
        cudaFree(d_samp16); cudaFree(d_sbv); cudaFree(d_sbi); cudaFree(d_scos);
    };

    int8_t *d_Ccl_i8, *d_Cnu_i8; float *d_Ccl_sc, *d_Cnu_sc; __half *d_Ccl_deq16, *d_Cnu_deq16;
    CK(cudaMalloc(&d_Ccl_i8, size_t(K_CODE) * TILE_D));
    CK(cudaMalloc(&d_Ccl_sc, size_t(K_CODE) * 4));
    CK(cudaMalloc(&d_Ccl_deq16, size_t(K_CODE) * TILE_D * 2));
    CK(cudaMalloc(&d_Cnu_i8, size_t(K_CODE) * TILE_D));
    CK(cudaMalloc(&d_Cnu_sc, size_t(K_CODE) * 4));
    CK(cudaMalloc(&d_Cnu_deq16, size_t(K_CODE) * TILE_D * 2));

    train_codebook(d_samp_cl,   "CL06", d_Ccl_i8, d_Ccl_sc, d_Ccl_deq16);
    train_codebook(d_samp_null, "NULL", d_Cnu_i8, d_Cnu_sc, d_Cnu_deq16);
    cudaFree(d_samp_cl); cudaFree(d_samp_null);

    // 5. Evaluate ALL 5 arms (CONTROL, NULL_NO_SYM, ARM1_CL06, ARM2_BASE_SP50, ARM3_2PASS)
    //    on L08 (BW16), L33 (E8), L38 (E8) across ALL 4,424 val tokens (top-8 AND top-1)!
    float *d_Xv, *d_Yv, *d_Yp, *d_rt, *d_rl, *d_tw; __half *d_16; int *d_eid;
    float *d_gx, *d_gg, *d_gu, *d_gh, *d_ghf, *d_gd;
    int *d_btok; float *d_bwt; double *d_se, *d_dt, *d_pn, *d_tn, *d_wse, *d_wen;
    CK(cudaMalloc(&d_Xv, size_t(N_vl) * D * 4)); CK(cudaMalloc(&d_Yv, size_t(N_vl) * D * 4));
    CK(cudaMalloc(&d_Yp, size_t(N_vl) * D * 4)); CK(cudaMalloc(&d_16, size_t(N_vl) * D * 2));
    CK(cudaMalloc(&d_rt, size_t(NE) * D * 4));   CK(cudaMalloc(&d_rl, size_t(N_vl) * NE * 4));
    CK(cudaMalloc(&d_tw, size_t(N_vl) * 8 * 4)); CK(cudaMalloc(&d_eid, size_t(N_vl) * 8 * 4));
    CK(cudaMalloc(&d_gx, size_t(N_vl) * D * 4)); CK(cudaMalloc(&d_gg, size_t(N_vl) * FF * 4));
    CK(cudaMalloc(&d_gu, size_t(N_vl) * FF * 4)); CK(cudaMalloc(&d_gh, size_t(N_vl) * FF * 4));
    CK(cudaMalloc(&d_ghf, size_t(N_vl) * FF * 4)); CK(cudaMalloc(&d_gd, size_t(N_vl) * D * 4));
    CK(cudaMalloc(&d_btok, size_t(N_vl) * 4)); CK(cudaMalloc(&d_bwt, size_t(N_vl) * 4));
    CK(cudaMalloc(&d_se, 8)); CK(cudaMalloc(&d_dt, 8)); CK(cudaMalloc(&d_pn, 8)); CK(cudaMalloc(&d_tn, 8));
    CK(cudaMalloc(&d_wse, 8)); CK(cudaMalloc(&d_wen, 8));

    auto eval_score = [&](double& cos_o, double& r2_raw, double& r2_a) {
        CK(cudaMemset(d_se, 0, 8)); CK(cudaMemset(d_dt, 0, 8)); CK(cudaMemset(d_pn, 0, 8)); CK(cudaMemset(d_tn, 0, 8));
        k_mse_cos_cols<<<128, 256>>>(d_Yp, d_Yv, d_se, d_dt, d_pn, d_tn, N_vl, D);
        double se=0,dt=0,pn=0,tn=0;
        CK(cudaMemcpy(&se, d_se, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&dt, d_dt, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&pn, d_pn, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&tn, d_tn, 8, cudaMemcpyDeviceToHost));
        cos_o = (pn > 1e-30 && tn > 1e-30) ? (dt / std::sqrt(pn * tn)) : 0.0;
        r2_raw = 1.0 - se / std::max(1e-30, tn);
        double a = (pn > 1e-30) ? (dt / pn) : 0.0;
        r2_a = (a * dt) / std::max(1e-30, tn);
    };

    const char* ARM_NAMES[5] = {
        "CONTROL (Verbatim TG0-B2)",
        "Arm 1-Null (0.378b g=0)",
        "Arm 1: 1-pass Cl06 (0.378b)",
        "Arm 2: Base+50%Sp (0.203b)",
        "Arm 3: 2-pass Cl06 (0.753b)",
    };

    printf("\n=== RATE-DISTORTION COMPARISON (val n=%d, REAL Qwen4-35B post-hc_ffn_norm) ===\n", N_vl);
    bool pure_int_checked[N_TEST_L] = {false, false, false};

    for (int ti = 0; ti < N_TEST_L; ++ti) {
        int si = TEST_SLOTS[ti], il = caps[ti].layer, kind = caps[ti].kind;
        uint64_t es = bh.exp_strides[si], gs = bh.gate_strides[si];
        std::vector<uint8_t> blob(size_t(NE) * es);
        bfs.seekg(int64_t(sizeof(HeaderTG2N) + bh.byte_offsets[si]));
        bfs.read(reinterpret_cast<char*>(blob.data()), std::streamsize(blob.size()));
        uint8_t* d_blob; CK(cudaMalloc(&d_blob, blob.size()));
        CK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice));

        // Load Xv, Yv, router, and compute exact top-8 / top-1 token buckets on host
        CK(cudaMemcpy(d_16, caps[ti].X.data(), size_t(N_vl) * D * 2, cudaMemcpyHostToDevice));
        k_r1a_f16_to_f32<<<(size_t(N_vl)*D+255)/256, 256>>>(d_16, d_Xv, size_t(N_vl)*D);
        CK(cudaMemcpy(d_16, caps[ti].Y.data(), size_t(N_vl) * D * 2, cudaMemcpyHostToDevice));
        k_r1a_f16_to_f32<<<(size_t(N_vl)*D+255)/256, 256>>>(d_16, d_Yv, size_t(N_vl)*D);
        CK(cudaMemcpy(d_16, h_rt16.data() + size_t(si) * NE * D, size_t(NE) * D * 2, cudaMemcpyHostToDevice));
        k_r1a_f16_to_f32<<<(size_t(NE)*D+255)/256, 256>>>(d_16, d_rt, size_t(NE)*D);
        gemm_f32(cub, d_Xv, d_rt, d_rl, N_vl, NE, D);

        auto build_buckets = [&](int K, std::vector<std::vector<int>>& bt, std::vector<std::vector<float>>& bw) {
            k_router_topk_sm<<<N_vl, 1>>>(d_rl, d_eid, d_tw, N_vl, NE, K);
            std::vector<int> he(size_t(N_vl) * K); std::vector<float> hw(size_t(N_vl) * K);
            CK(cudaMemcpy(he.data(), d_eid, he.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hw.data(), d_tw,  hw.size() * 4, cudaMemcpyDeviceToHost));
            bt.assign(NE, {}); bw.assign(NE, {});
            for (int t = 0; t < N_vl; ++t) for (int k = 0; k < K; ++k) {
                int e = he[t * K + k]; bt[e].push_back(t); bw[e].push_back(hw[t * K + k]);
            }
        };
        std::vector<std::vector<int>> bt8, bt1; std::vector<std::vector<float>> bw8, bw1;
        build_buckets(8, bt8, bw8);
        build_buckets(1, bt1, bw1);

        // Compute per-layer shared W_base = mean(W_e) for Arm 2
        CK(cudaMemset(d_exp_base, 0, EXP_F32_N * 4));
        for (int e = 0; e < NE; ++e) {
            k_dequant_tg2n_exp_f32<<<(N_ROWS_EXP + 255) / 256, 256>>>(d_blob + size_t(e) * es, kind, gs, d_exp_orig);
            k_r1a_add_inplace<<<(EXP_F32_N + 255) / 256, 256>>>(d_exp_base, d_exp_orig, EXP_F32_N);
        }
        k_scale_f32<<<(EXP_F32_N + 255) / 256, 256>>>(d_exp_base, 1.0f / float(NE), EXP_F32_N);

        printf("\n--- L%02d (%s) ---\n", il, kind == KIND_E8_240_G512 ? "E8 1.031 bpw" : "BW16 0.781 bpw");
        printf("%-28s | %8s | %-24s | %-24s\n", "Arm", "W_SNR_dB", "top-8 (cos/R2raw/R2a)", "top-1 (cos/R2raw/R2a)");
        printf("------------------------------------------------------------------------------------------------\n");

        for (int arm = 0; arm < 5; ++arm) {
            // Stream all 256 experts once, accumulating BOTH top-8 and top-1 outputs!
            float *d_Y8, *d_Y1;
            CK(cudaMalloc(&d_Y8, size_t(N_vl) * D * 4)); CK(cudaMemset(d_Y8, 0, size_t(N_vl) * D * 4));
            CK(cudaMalloc(&d_Y1, size_t(N_vl) * D * 4)); CK(cudaMemset(d_Y1, 0, size_t(N_vl) * D * 4));
            CK(cudaMemset(d_wse, 0, 8)); CK(cudaMemset(d_wen, 0, 8));

            auto run_bucket = [&](const std::vector<int>& toks, const std::vector<float>& wts, float* d_Yout, const float* d_W) {
                int cnt = int(toks.size()); if (cnt == 0) return;
                CK(cudaMemcpy(d_btok, toks.data(), size_t(cnt) * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_bwt,  wts.data(),  size_t(cnt) * 4, cudaMemcpyHostToDevice));
                k_gather_rows<<<cnt, 256>>>(d_Xv, d_btok, d_gx, cnt, D);
                gemm_f32(cub, d_gx, d_W, d_gg, cnt, FF, D);
                gemm_f32(cub, d_gx, d_W + size_t(FF) * D, d_gu, cnt, FF, D);
                k_dense_expert_silu<<<(size_t(cnt) * FF + 255) / 256, 256>>>(d_gg, d_gu, d_gh, cnt);
                k_fwht_batch_r1a<<<cnt, 128, FF * 4>>>(d_gh, ds512, d_ghf, cnt, FF);
                gemm_f32(cub, d_ghf, d_W + size_t(2 * FF) * D, d_gd, cnt, D, FF);
                k_fwht_batch_r1a<<<cnt, 256, D * 4>>>(d_gd, ds2048, d_gd, cnt, D);
                k_scatter_add_wt<<<cnt, 256>>>(d_gd, d_btok, d_bwt, d_Yout, cnt, D);
            };

            for (int e = 0; e < NE; ++e) {
                if (bt8[e].empty() && bt1[e].empty()) continue;
                k_dequant_tg2n_exp_f32<<<(N_ROWS_EXP + 255) / 256, 256>>>(d_blob + size_t(e) * es, kind, gs, d_exp_orig);
                const float* d_Wuse = d_exp_orig;
                if (arm == 1) { // NULL_NO_SYM
                    k_prepare_expert_tiles<<<TILES_EXP, 64>>>(d_exp_orig, d_tcanon, d_tcanon16, d_tnorms, d_rscales, d_tsym, 0);
                    k_compute_row_scales<<<384, 128>>>(d_tnorms, d_rscales);
                    assign_nearest(d_tcanon16, TILES_EXP, d_Cnu_deq16, d_id1, d_bv);
                    k_reconstruct_tiles_1pass<<<TILES_EXP, 64>>>(d_id1, d_tnorms, d_rscales, d_tsym, d_Cnu_i8, d_Cnu_sc, nullptr, d_exp_rec, 0);
                    d_Wuse = d_exp_rec;
                } else if (arm == 2) { // ARM1 CL06 1-pass
                    k_prepare_expert_tiles<<<TILES_EXP, 64>>>(d_exp_orig, d_tcanon, d_tcanon16, d_tnorms, d_rscales, d_tsym, 1);
                    k_compute_row_scales<<<384, 128>>>(d_tnorms, d_rscales);
                    assign_nearest(d_tcanon16, TILES_EXP, d_Ccl_deq16, d_id1, d_bv);
                    k_reconstruct_tiles_1pass<<<TILES_EXP, 64>>>(d_id1, d_tnorms, d_rscales, d_tsym, d_Ccl_i8, d_Ccl_sc, nullptr, d_exp_rec, 0);
                    d_Wuse = d_exp_rec;

                    // Pure-Integer (0 FP) GPU_int == CPU_int check on first active expert for L08 & L38!
                    if (!pure_int_checked[ti] && (il == 8 || il == 38)) {
                        pure_int_checked[ti] = true;
                        std::vector<int> h_id(TILES_GU); std::vector<uint8_t> h_sy(TILES_GU);
                        std::vector<int8_t> h_Ci8(size_t(K_CODE) * TILE_D);
                        CK(cudaMemcpy(h_id.data(), d_id1, TILES_GU * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(h_sy.data(), d_tsym, TILES_GU, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(h_Ci8.data(), d_Ccl_i8, h_Ci8.size(), cudaMemcpyDeviceToHost));
                        std::vector<uint16_t> h_u16(TILES_GU); for (int k = 0; k < TILES_GU; ++k) h_u16[k] = uint16_t(h_id[k]);
                        std::vector<int8_t> h_xi8(D);
                        for (int k = 0; k < D; ++k) h_xi8[k] = int8_t(((k * 37 + 13) % 255) - 127);
                        uint16_t* d_u16; int8_t* d_xi8; int32_t* d_yi32;
                        CK(cudaMalloc(&d_u16, TILES_GU * 2)); CK(cudaMalloc(&d_xi8, D)); CK(cudaMalloc(&d_yi32, FF * 4));
                        CK(cudaMemcpy(d_u16, h_u16.data(), TILES_GU * 2, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(d_xi8, h_xi8.data(), D, cudaMemcpyHostToDevice));
                        k_int_cl06_matvec_check<<<(FF + 127) / 128, 128>>>(d_u16, d_tsym, d_Ccl_i8, d_xi8, d_yi32, FF, D);
                        std::vector<int32_t> h_gpu(FF); CK(cudaMemcpy(h_gpu.data(), d_yi32, FF * 4, cudaMemcpyDeviceToHost));
                        int mism = 0;
                        for (int r = 0; r < FF; ++r) {
                            int tr = r >> 3, ri = r & 7, tc = D >> 3;
                            int32_t acc = 0;
                            for (int tcol = 0; tcol < tc; ++tcol) {
                                int idx = tr * tc + tcol;
                                int ci = int(h_u16[idx]), g = int(h_sy[idx]), ig = int(cl.inv[g]);
                                int rs = int(cl.perm[ig][ri]);
                                int32_t sg = int32_t(cl.sign[g][rs]);
                                int32_t dot = 0;
                                for (int k = 0; k < 8; ++k) dot += int32_t(h_Ci8[size_t(ci) * 64 + rs * 8 + k]) * int32_t(h_xi8[tcol * 8 + k]);
                                acc += sg * dot;
                            }
                            if (acc != h_gpu[r]) mism++;
                        }
                        printf("  [INT-CHECK L%02d E0] pure-int Cl+(0,6) 8x8 matvec GPU==CPU mism=%d/%d\n", il, mism, FF);
                        fflush(stdout);
                        cudaFree(d_u16); cudaFree(d_xi8); cudaFree(d_yi32);
                    }
                } else if (arm == 3) { // ARM2 Shared Base + 50% sparse delta
                    k_sub_f32<<<(EXP_F32_N + 255) / 256, 256>>>(d_exp_orig, d_exp_base, d_exp_delta, EXP_F32_N);
                    k_prepare_expert_tiles<<<TILES_EXP, 64>>>(d_exp_delta, d_tcanon, d_tcanon16, d_tnorms, d_rscales, d_tsym, 1);
                    k_compute_row_scales<<<384, 128>>>(d_tnorms, d_rscales);
                    k_make_top50_mask<<<384, 256>>>(d_tnorms, d_tmask);
                    assign_nearest(d_tcanon16, TILES_EXP, d_Ccl_deq16, d_id1, d_bv);
                    k_reconstruct_tiles_1pass<<<TILES_EXP, 64>>>(d_id1, d_tnorms, d_rscales, d_tsym, d_Ccl_i8, d_Ccl_sc, d_tmask, d_exp_rec, 1);
                    k_r1a_add_inplace<<<(EXP_F32_N + 255) / 256, 256>>>(d_exp_rec, d_exp_base, EXP_F32_N);
                    d_Wuse = d_exp_rec;
                } else if (arm == 4) { // ARM3 2-pass residual Cl06
                    k_prepare_expert_tiles<<<TILES_EXP, 64>>>(d_exp_orig, d_tcanon, d_tcanon16, d_tnorms, d_rscales, d_tsym, 1);
                    k_compute_row_scales<<<384, 128>>>(d_tnorms, d_rscales);
                    assign_nearest(d_tcanon16, TILES_EXP, d_Ccl_deq16, d_id1, d_bv);
                    k_compute_residual_tiles<<<TILES_EXP, 64>>>(d_tcanon, d_tnorms, d_rscales, d_id1, d_Ccl_i8, d_Ccl_sc, d_rcanon, d_rcanon16, d_rnorms);
                    assign_nearest(d_rcanon16, TILES_EXP, d_Ccl_deq16, d_id2, d_bv);
                    k_reconstruct_tiles_2pass<<<TILES_EXP, 64>>>(d_id1, d_id2, d_tnorms, d_rnorms, d_rscales, d_tsym, d_Ccl_i8, d_Ccl_sc, d_exp_rec);
                    d_Wuse = d_exp_rec;
                }

                k_weight_mse_acc<<<128, 256>>>(d_exp_orig, d_Wuse, d_wse, d_wen, EXP_F32_N);
                run_bucket(bt8[e], bw8[e], d_Y8, d_Wuse);
                run_bucket(bt1[e], bw1[e], d_Y1, d_Wuse);
            }

            double wse = 0, wen = 0;
            CK(cudaMemcpy(&wse, d_wse, 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&wen, d_wen, 8, cudaMemcpyDeviceToHost));
            double snr_db = (wse > 1e-30) ? 10.0 * std::log10(std::max(1e-30, wen) / wse) : 99.99;

            double c8, r8, o8, c1, r1, o1;
            CK(cudaMemcpy(d_Yp, d_Y8, size_t(N_vl) * D * 4, cudaMemcpyDeviceToDevice));
            eval_score(c8, r8, o8);
            CK(cudaMemcpy(d_Yp, d_Y1, size_t(N_vl) * D * 4, cudaMemcpyDeviceToDevice));
            eval_score(c1, r1, o1);
            printf("%-28s | %8.2f | %+.4f / %+.4f / %+.4f | %+.4f / %+.4f / %+.4f\n",
                   ARM_NAMES[arm], snr_db, c8, r8, o8, c1, r1, o1);
            fflush(stdout);
            cudaFree(d_Y8); cudaFree(d_Y1);
        }
        cudaFree(d_blob);
    }

    print_law0_budget_table();
    printf("\n=== R1A_ORACLE_DONE (elapsed=%.1fs) ===\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    return 0;
}
