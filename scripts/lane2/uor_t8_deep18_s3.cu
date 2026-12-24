// =============================================================================
// UOR-R4 T8-Deep18 (Phase B1): 18-Effective-Layer Cl+(0,6) Multi-Frame S^3
//   + CHUNK_S=8 Upper-R4 + S_INTER=1024 Deep Blocks + 6 x 2I x 2I (K=1, 86,400
//     virtual experts) + Trainable 2P STE Readout + Function-Preserving Growth
//     from T7-CodeChat (t7_codechat_best.bin + t7_codechat_readout.bin)
//
// Exact Law 0 Budget (Engram OFF, zero FP/softmax at serve):
//   Emb 2P = 33,619,968 B | Readout PQ+2P = 11,154,688 B
//   8 phys 1P blk (1x512 + 7x1024) = 20,375,296 B | 16 Cl06 rtr = 528,384 B
//   4x up MoE (r=48, K=1) = 26,880,256 B | 2x lo MoE (r=32, K=1) = 9,031,808 B
//   MTP-4 = 1,600,512 B | misc = 16,384 B
//   Total package = 103,207,296 B (98.43 MiB, 0.096 GiB << 1.000 GiB)
//   DRAM/tok (worst-case): up_S8=24,697 + lo=65,860 + PQ=33,024 + emb=1,026
//                        = 124,607 B (121.69 KiB/tok <= 128.00 KiB/tok)
//
// Pure CUDA C++17 (Law 8: Zero Python tooling). Zero edits to frozen files.
// =============================================================================

#define T6_AS_LIB
#include "uor_t6_s3_scale.cu"

namespace t8 {
using namespace tg1;
using namespace t6;

static constexpr int T8_CHUNK_S   = 8;
static constexpr int T8_N_BLK     = 8;   // 0=bot(512), 1..2=up(1024), 3..6=mid(1024), 7=top_out(1024)
static constexpr int T8_N_UP_M    = 8;   // 8 Upper-R4 Cl+(0,6) stages @ CHUNK_S=8
static constexpr int T8_N_MID_M   = 8;   // 8 token-rate Cl+(0,6) stages reusing blk[3..6]
static constexpr int T8_N_MOE_UP  = 4;   // placed after up stages 1, 3, 5, 7 (r_e=48, K=1)
static constexpr int T8_N_MOE_LO  = 2;   // placed after mid stages 3, 7 (r_e=32, K=1)
static constexpr int T8_RE_UP     = 48;
static constexpr int T8_RE_LO     = 32;
static constexpr uint32_t MAGIC_T8 = 0x54385333u; // "T8S3"
static constexpr uint32_t VER_T8   = 1u;

static inline int blk_s_inter(int b) { return (b == 0) ? 512 : 1024; }

static void print_t8_budget() {
    auto r1p = [](int c) { return size_t(2) + size_t((c + 7) / 8) * 2; };
    auto m1p = [&](int r, int c) { return size_t(r) * r1p(c); };
    size_t b_blk = 0;
    for (int b = 0; b < T8_N_BLK; ++b) {
        int si = blk_s_inter(b);
        b_blk += 3 * m1p(R_ATTN, D) + m1p(D, R_ATTN) + 2 * m1p(si, D) + m1p(D, si)
               + 2 * D * 2 + H_S3 * 18 + H_S3 * 8 + H_S3 * 4;
    }
    size_t b_cl = size_t(T8_N_UP_M + T8_N_MID_M) * (m1p(N_CL, D) + N_CL * 2);
    auto moe_bytes = [&](int re) {
        return D * 2 + m1p(R_PK, D) + 2 * m1p(N_2I, R_PK2) + 2 * m1p(N_2I * re, D)
             + size_t(NE_2I2I) * (re + 2) + D * 2 + 2 * N_2I * 2;
    };
    size_t b_mup = size_t(T8_N_MOE_UP) * moe_bytes(T8_RE_UP);
    size_t b_mlo = size_t(T8_N_MOE_LO) * moe_bytes(T8_RE_LO);
    size_t b_emb = 33619968ULL, b_ro = 11154688ULL, b_mtp = 1600512ULL, b_misc = 16384ULL;
    size_t tot = b_emb + b_ro + b_blk + b_cl + b_mup + b_mlo + b_mtp + b_misc;
    size_t dram_up = (size_t(T8_N_MOE_UP) * (2 * T8_RE_UP * r1p(D) + T8_RE_UP + 2)) / T8_CHUNK_S;
    size_t dram_lo = size_t(T8_N_MOE_LO) * (2 * T8_RE_LO * r1p(D) + T8_RE_LO + 2);
    size_t dram_pq = 33024ULL, dram_emb = 1026ULL;
    size_t dram_tot = dram_up + dram_lo + dram_pq + dram_emb;
    printf("\n--- EXACT SERVE BUDGET (LAW 0, T8-DEEP18 CANONICAL, ENGRAM OFF) ---\n");
    printf("  Emb 2P=%zu B | Readout PQ+2P=%zu B | 8 phys 1P blk=%zu B (%.2f MiB) | 16 Cl06=%zu B\n",
           b_emb, b_ro, b_blk, double(b_blk)/1048576.0, b_cl);
    printf("  4x up MoE(r=48,K=1)=%zu B | 2x lo MoE(r=32,K=1)=%zu B | MTP-4=%zu B\n",
           b_mup, b_mlo, b_mtp);
    printf("  Total serve package=%zu B (%.2f MiB, %.3f GiB << 1.000 GiB)\n",
           tot, double(tot)/1048576.0, double(tot)/1073741824.0);
    printf("  DRAM/tok (worst-case): up_S8=%zu + lo=%zu + PQ_M128=%zu + emb=%zu = %zu B (%.2f KiB/tok <= 128.00 KiB)\n",
           dram_up, dram_lo, dram_pq, dram_emb, dram_tot, double(dram_tot)/1024.0);
}

// -----------------------------------------------------------------------------
// Parameterized Zero-Atomic Kernels (CHUNK_S=8, K_MOE=1, variable r_e)
// -----------------------------------------------------------------------------
__global__ void k_t8_quant_2p_rows_deq_out(const float* W, float* Wq_scaled, float* Wq_int, float* s_out, int rows, int cols) {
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

__global__ void k_t8_sum_rows_add(const float* G, float* db, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += G[size_t(r) * cols + c];
    db[c] += s;
}

__global__ void k_t8_chunk_pool_fwd(const float* X, float* X_up, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up) * dim) return;
    int c = int(i / dim), d = int(i % dim);
    float a = 0.0f;
    for (int s = 0; s < T8_CHUNK_S; ++s) a += X[size_t(c * T8_CHUNK_S + s) * dim + d];
    X_up[i] = a * (1.0f / float(T8_CHUNK_S));
}
__global__ void k_t8_chunk_pool_bwd(const float* dX_up, float* dX, int T_up, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T_up * T8_CHUNK_S) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    dX[i] += dX_up[size_t(t / T8_CHUNK_S) * dim + d] * (1.0f / float(T8_CHUNK_S));
}
__global__ void k_t8_causal_inject_fwd(const float* X, const float* U, const float* w_up, const int* pos_in_seq, float* out, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    out[i] = (pos_in_seq[t] < T8_CHUNK_S) ? X[i] : (X[i] + w_up[d] * U[size_t((t / T8_CHUNK_S) - 1) * dim + d]);
}
__global__ void k_t8_causal_inject_bwd(const float* d_out, const float* U, const float* w_up, const int* pos_in_seq, float* dX, float* dU, float* dw_up, int T, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * dim) return;
    int t = int(i / dim), d = int(i % dim);
    float dy = d_out[i];
    dX[i] += dy;
    if (pos_in_seq[t] >= T8_CHUNK_S) {
        int cp = (t / T8_CHUNK_S) - 1;
        atomicAdd(&dU[size_t(cp) * dim + d], dy * w_up[d]);
        atomicAdd(&dw_up[d], dy * U[size_t(cp) * dim + d]);
    }
}

// K_MOE=1 product-key 2I x 2I router (exact top-1 pair with sigmoid gate)
__global__ void k_t8_pk_route_fwd(
    const float* s1, const float* s2, const float* b1, const float* b2,
    int* out_i, int* out_j, float* out_w, int* h1, int* h2, int N, int freeze_idx
) {
    int n = blockIdx.x; if (n >= N || threadIdx.x != 0) return;
    const float* r1 = s1 + size_t(n) * N_2I;
    const float* r2 = s2 + size_t(n) * N_2I;
    int bi = out_i[n], bj = out_j[n];
    if (!freeze_idx) {
        bi = 0; float bv1 = -1e30f;
        for (int i = 0; i < N_2I; ++i) { float v = r1[i] + b1[i]; if (v > bv1) { bv1 = v; bi = i; } }
        bj = 0; float bv2 = -1e30f;
        for (int j = 0; j < N_2I; ++j) { float v = r2[j] + b2[j]; if (v > bv2) { bv2 = v; bj = j; } }
        out_i[n] = bi; out_j[n] = bj;
        if (h1) atomicAdd(&h1[bi], 1);
        if (h2) atomicAdd(&h2[bj], 1);
    }
    float sc = r1[bi] + r2[bj];
    out_w[n] = 1.0f / (1.0f + expf(-sc));
}
__global__ void k_t8_pk_route_bwd(
    const float* d_w, const float* w, const int* idx_i, const int* idx_j,
    float* d_s1, float* d_s2, int N
) {
    int n = blockIdx.x; if (n >= N || threadIdx.x != 0) return;
    float wn = w[n];
    float dsc = d_w[n] * wn * (1.0f - wn);
    d_s1[size_t(n) * N_2I + idx_i[n]] += dsc;
    d_s2[size_t(n) * N_2I + idx_j[n]] += dsc;
}

// K_MOE=1 MoE forward (grid=N, block=256)
__global__ void k_t8_moe_fwd(
    const float* Xn, const float* U, const float* V, const float* alpha,
    const int* idx_i, const int* idx_j, const float* slot_w,
    float* hpre, float* hact, float* y_out, int N, int r_e
) {
    int n = blockIdx.x; if (n >= N) return;
    int bi = idx_i[n], bj = idx_j[n];
    float sw = slot_w[n];
    const float* xn = Xn + size_t(n) * D;
    const float* Ur = U + size_t(bi * r_e) * D;
    const float* Vr = V + size_t(bj * r_e) * D;
    const float* ar = alpha + size_t(bi * N_2I + bj) * r_e;
    float* hp = hpre + size_t(n) * r_e;
    float* ha = hact + size_t(n) * r_e;
    __shared__ float s_h[64]; // max r_e = 48 <= 64
    for (int r = threadIdx.x; r < r_e; r += blockDim.x) {
        const float* ur = Ur + size_t(r) * D;
        float dot = 0.0f;
        for (int c = 0; c < D; ++c) dot += xn[c] * ur[c];
        hp[r] = dot;
        float g = (dot > 0.0f) ? (dot * dot) : 0.0f;
        ha[r] = g;
        s_h[r] = sw * ar[r] * g;
    }
    __syncthreads();
    float* yo = y_out + size_t(n) * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float s = 0.0f;
        for (int r = 0; r < r_e; ++r) s += s_h[r] * Vr[size_t(r) * D + c];
        yo[c] = s;
    }
}

// K_MOE=1 MoE token backward (ZERO atomics on dXn!)
__global__ void k_t8_moe_bwd_tok(
    const float* dy, const float* Xn, const float* U, const float* V, const float* alpha,
    const int* idx_i, const int* idx_j, const float* slot_w,
    const float* hpre, const float* hact,
    float* dXn, float* dalpha, float* d_sw, float* dhpre_out, float* hsc_out, int N, int r_e
) {
    int n = blockIdx.x; if (n >= N) return;
    int bi = idx_i[n], bj = idx_j[n];
    float sw = slot_w[n];
    const float* dyr = dy + size_t(n) * D;
    const float* Ur = U + size_t(bi * r_e) * D;
    const float* Vr = V + size_t(bj * r_e) * D;
    const float* ar = alpha + size_t(bi * N_2I + bj) * r_e;
    const float* hp = hpre + size_t(n) * r_e;
    const float* ha = hact + size_t(n) * r_e;
    __shared__ float s_dhp[64];
    __shared__ float s_sw[256];
    float sw_acc = 0.0f;
    for (int r = threadIdx.x; r < r_e; r += blockDim.x) {
        const float* vr = Vr + size_t(r) * D;
        float gv = 0.0f;
        for (int c = 0; c < D; ++c) gv += dyr[c] * vr[c];
        float al = ar[r], ha_r = ha[r], hp_r = hp[r];
        atomicAdd(&dalpha[size_t(bi * N_2I + bj) * r_e + r], gv * sw * ha_r);
        sw_acc += gv * al * ha_r;
        float dha = gv * sw * al;
        float dhp = (hp_r > 0.0f) ? (dha * 2.0f * hp_r) : 0.0f;
        s_dhp[r] = dhp;
        dhpre_out[size_t(n) * r_e + r] = dhp;
        hsc_out[size_t(n) * r_e + r] = sw * al * ha_r;
    }
    s_sw[threadIdx.x] = sw_acc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) s_sw[threadIdx.x] += s_sw[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) d_sw[n] = s_sw[0];
    __syncthreads();
    float* dxr = dXn + size_t(n) * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float s = 0.0f;
        for (int r = 0; r < r_e; ++r) s += s_dhp[r] * Ur[size_t(r) * D + c];
        dxr[c] = s;
    }
}

// Bucketed ZERO-ATOMIC dU / dV (grid=(N_2I, r_e), block=256)
__global__ void k_t8_moe_bwd_uv(
    const float* vec, const float* coeff, const int* off, const int* slots, float* dW, int r_e
) {
    int e = blockIdx.x, r = blockIdx.y;
    int s0 = off[e], s1 = off[e + 1];
    if (s0 >= s1) return;
    float* dw = dW + size_t(e * r_e + r) * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float acc = 0.0f;
        for (int p = s0; p < s1; ++p) {
            int n = slots[p];
            acc += coeff[size_t(n) * r_e + r] * vec[size_t(n) * D + c];
        }
        dw[c] += acc;
    }
}

// Note: reuse k_t6_bucket_count / prefix / scatter directly!

// -----------------------------------------------------------------------------
// T8 Model, Activations, Workspace & Function-Preserving Warm-Start from T7
// -----------------------------------------------------------------------------
struct T8BlockParams {
    int s_inter = 1024;
    ParamT *ln1, *wq, *wk, *wv, *wo, *g_s3, *omega, *kura_k, *g_v11f, *ln2, *wg, *wu, *wd;
};
struct T8MoeParams {
    int r_e = 48;
    ParamT *ln, *P, *K1, *K2, *U, *V, *alpha, *gate_sc;
    float *d_b1 = nullptr, *d_b2 = nullptr;
    int *d_h1 = nullptr, *d_h2 = nullptr;
};
struct T8Readout {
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
        k_t8_quant_2p_rows_deq_out<<<RO_DIM, 256>>>(P_ro.w, P_ro.wq, nullptr, nullptr, RO_DIM, D);
        k_t8_quant_2p_rows_deq_out<<<V32, 256>>>(W_ro.w, W_ro.wq, nullptr, nullptr, V32, RO_DIM);
    }
    void zero_grads() const {
        CK(cudaMemset(P_ro.g, 0, P_ro.n*4)); CK(cudaMemset(W_ro.g, 0, W_ro.n*4)); CK(cudaMemset(b_vocab.g, 0, b_vocab.n*4));
    }
    void sync_into_fa(FrozenAssets& fa) const {
        k_t8_quant_2p_rows_deq_out<<<RO_DIM, 256>>>(P_ro.w, fa.d_P_ro_2p, fa.d_P_ro_int, fa.d_P_ro_s, RO_DIM, D);
        k_t8_quant_2p_rows_deq_out<<<V32, 256>>>(W_ro.w, fa.d_W_ro_2p, fa.d_W_ro_int, fa.d_W_ro_s, V32, RO_DIM);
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
            int c0 = b * PQ_SUB;
            float* cb = cent.data() + size_t(b)*PQ_K*PQ_SUB;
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

struct T8Model {
    std::vector<ParamT> all_p;
    T8BlockParams blk[T8_N_BLK];
    Cl06Router clr_up[T8_N_UP_M];
    Cl06Router clr_mid[T8_N_MID_M];
    T8MoeParams moe_up[T8_N_MOE_UP];
    T8MoeParams moe_lo[T8_N_MOE_LO];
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
    void init() {
        CB(cublasCreate(&cub));
        CB(cublasSetMathMode(cub, CUBLAS_TF32_TENSOR_OP_MATH));
        all_p.reserve(384);
        auto rm = [&](int r, int c, float sd) { std::vector<float> v(size_t(r)*c); for (auto& x : v) x = rand_norm(sd); return v; };
        std::vector<float> gs3(H_S3*9, 0.0f); for (int h = 0; h < H_S3; ++h) gs3[h*9+1] = 0.125f;
        std::vector<float> kura(H_S3, 0.05f), gv(H_S3, 0.5f), ones_d(D, 1.0f), zeros_d(D, 0.0f);
        for (int b = 0; b < T8_N_BLK; ++b) {
            int si = blk_s_inter(b); blk[b].s_inter = si;
            std::string pf = "b" + std::to_string(b) + ".";
            blk[b].ln1    = make_p(pf+"ln1",    ones_d, D, 1, false, false);
            blk[b].wq     = make_p(pf+"wq",     rm(R_ATTN, D, 1.0f/std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wk     = make_p(pf+"wk",     rm(R_ATTN, D, 1.0f/std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wv     = make_p(pf+"wv",     rm(R_ATTN, D, 1.0f/std::sqrt(float(D))), R_ATTN, D, true, true);
            blk[b].wo     = make_p(pf+"wo",     rm(D, R_ATTN, 0.5f/std::sqrt(float(R_ATTN))), D, R_ATTN, true, true);
            blk[b].g_s3   = make_p(pf+"g_s3",   gs3, H_S3, 9, false, false);
            blk[b].omega  = make_p(pf+"omega",  rm(H_S3, 3, 0.05f), H_S3, 3, false, false);
            blk[b].kura_k = make_p(pf+"kura_k", kura, H_S3, 1, false, false);
            blk[b].g_v11f = make_p(pf+"g_v11f", gv, H_S3, 1, false, false);
            blk[b].ln2    = make_p(pf+"ln2",    ones_d, D, 1, false, false);
            blk[b].wg     = make_p(pf+"wg",     rm(si, D, 1.0f/std::sqrt(float(D))), si, D, true, true);
            blk[b].wu     = make_p(pf+"wu",     rm(si, D, 1.0f/std::sqrt(float(D))), si, D, true, true);
            blk[b].wd     = make_p(pf+"wd",     rm(D, si, 0.5f/std::sqrt(float(si))), D, si, true, true);
        }
        auto init_cl = [&](Cl06Router& cr, const std::string& nm) {
            cr.W_cl = make_p(nm, rm(N_CL, D, 1.0f/std::sqrt(float(D))), N_CL, D, true, true);
            CK(cudaMalloc(&cr.d_bias, N_CL*4)); CK(cudaMemset(cr.d_bias, 0, N_CL*4));
            CK(cudaMalloc(&cr.d_hits, N_CL*4)); CK(cudaMemset(cr.d_hits, 0, N_CL*4));
        };
        for (int m = 0; m < T8_N_UP_M; ++m)  init_cl(clr_up[m],  "clu" + std::to_string(m) + ".W");
        for (int m = 0; m < T8_N_MID_M; ++m) init_cl(clr_mid[m], "clm" + std::to_string(m) + ".W");
        auto init_moe = [&](T8MoeParams& mp, const std::string& pf, int re) {
            mp.r_e = re;
            mp.ln = make_p(pf+"ln", ones_d, D, 1, false, false);
            mp.P  = make_p(pf+"P",  rm(R_PK, D, 1.0f/std::sqrt(float(D))), R_PK, D, true, true);
            mp.K1 = make_p(pf+"K1", rm(N_2I, R_PK2, 1.0f/std::sqrt(float(R_PK2))), N_2I, R_PK2, true, true);
            mp.K2 = make_p(pf+"K2", rm(N_2I, R_PK2, 1.0f/std::sqrt(float(R_PK2))), N_2I, R_PK2, true, true);
            mp.U  = make_p(pf+"U",  rm(N_2I*re, D, 1.0f/std::sqrt(float(D))), N_2I*re, D, true, true);
            mp.V  = make_p(pf+"V",  rm(N_2I*re, D, 0.5f/std::sqrt(float(re))), N_2I*re, D, true, true);
            std::vector<float> al(size_t(NE_2I2I)*re); for (auto& x : al) x = 0.25f + rand_norm(0.02f);
            mp.alpha   = make_p(pf+"alpha", al, NE_2I2I, re, false, false);
            mp.gate_sc = make_p(pf+"gate_sc", std::vector<float>(D, 0.25f), D, 1, false, false);
            CK(cudaMalloc(&mp.d_b1, N_2I*4)); CK(cudaMemset(mp.d_b1, 0, N_2I*4));
            CK(cudaMalloc(&mp.d_b2, N_2I*4)); CK(cudaMemset(mp.d_b2, 0, N_2I*4));
            CK(cudaMalloc(&mp.d_h1, N_2I*4)); CK(cudaMemset(mp.d_h1, 0, N_2I*4));
            CK(cudaMalloc(&mp.d_h2, N_2I*4)); CK(cudaMemset(mp.d_h2, 0, N_2I*4));
        };
        for (int b = 0; b < T8_N_MOE_UP; ++b) init_moe(moe_up[b], "mu"+std::to_string(b)+".", T8_RE_UP);
        for (int b = 0; b < T8_N_MOE_LO; ++b) init_moe(moe_lo[b], "ml"+std::to_string(b)+".", T8_RE_LO);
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
    }
    size_t total_params() const { size_t s = 0; for (const auto& p : all_p) s += p.n; return s; }
    void zero_grads() { for (auto& p : all_p) CK(cudaMemset(p.g, 0, p.n*4)); }
    void cache_1p(bool ste_1p) const {
        if (!ste_1p) return;
        for (const auto& p : all_p) if (p.is_q) k_t6_quant_1p_rows_deq<<<p.rows, 256>>>(p.w, p.wq, p.rows, p.cols);
    }

    void save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        uint32_t hdr[4] = {MAGIC_T8, VER_T8, uint32_t(all_p.size()), 0};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (const auto& p : all_p) {
            std::vector<float> hv(p.n); CK(cudaMemcpy(hv.data(), p.w, p.n*4, cudaMemcpyDeviceToHost));
            uint64_t sz = p.n; ofs.write(reinterpret_cast<const char*>(&sz), 8);
            ofs.write(reinterpret_cast<const char*>(hv.data()), std::streamsize(sz*4));
        }
        auto wb = [&](const Cl06Router& cr) {
            std::vector<float> hb(N_CL); CK(cudaMemcpy(hb.data(), cr.d_bias, N_CL*4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(hb.data()), N_CL*4);
        };
        for (int m = 0; m < T8_N_UP_M; ++m) wb(clr_up[m]);
        for (int m = 0; m < T8_N_MID_M; ++m) wb(clr_mid[m]);
        auto wmb = [&](const T8MoeParams& mp) {
            std::vector<float> h1(N_2I), h2(N_2I);
            CK(cudaMemcpy(h1.data(), mp.d_b1, N_2I*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h2.data(), mp.d_b2, N_2I*4, cudaMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char*>(h1.data()), N_2I*4);
            ofs.write(reinterpret_cast<const char*>(h2.data()), N_2I*4);
        };
        for (int b = 0; b < T8_N_MOE_UP; ++b) wmb(moe_up[b]);
        for (int b = 0; b < T8_N_MOE_LO; ++b) wmb(moe_lo[b]);
    }
    void load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open T8 ckpt: " + path);
        uint32_t hdr[4]; ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != MAGIC_T8 || hdr[2] != all_p.size()) throw std::runtime_error("T8 ckpt header mismatch");
        for (auto& p : all_p) {
            uint64_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), 8);
            std::vector<float> hv(sz); ifs.read(reinterpret_cast<char*>(hv.data()), std::streamsize(sz*4));
            CK(cudaMemcpy(p.w, hv.data(), sz*4, cudaMemcpyHostToDevice));
        }
        auto rb = [&](Cl06Router& cr) {
            std::vector<float> hb(N_CL); ifs.read(reinterpret_cast<char*>(hb.data()), N_CL*4);
            CK(cudaMemcpy(cr.d_bias, hb.data(), N_CL*4, cudaMemcpyHostToDevice));
        };
        for (int m = 0; m < T8_N_UP_M; ++m) rb(clr_up[m]);
        for (int m = 0; m < T8_N_MID_M; ++m) rb(clr_mid[m]);
        auto rmb = [&](T8MoeParams& mp) {
            std::vector<float> h1(N_2I), h2(N_2I);
            ifs.read(reinterpret_cast<char*>(h1.data()), N_2I*4);
            ifs.read(reinterpret_cast<char*>(h2.data()), N_2I*4);
            CK(cudaMemcpy(mp.d_b1, h1.data(), N_2I*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(mp.d_b2, h2.data(), N_2I*4, cudaMemcpyHostToDevice));
        };
        for (int b = 0; b < T8_N_MOE_UP; ++b) rmb(moe_up[b]);
        for (int b = 0; b < T8_N_MOE_LO; ++b) rmb(moe_lo[b]);
    }

    // Exact function-preserving growth from T7 (TG1Model) checkpoint!
    void load_from_t7_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open T7 ckpt: " + path);
        uint32_t hdr[4]; ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != MAGIC_CKPT) throw std::runtime_error("expected TG1/T7 ckpt magic");
        uint32_t n_t = hdr[2];
        std::vector<std::vector<float>> tv(n_t);
        for (uint32_t i = 0; i < n_t; ++i) {
            uint64_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), 8);
            tv[i].resize(sz); ifs.read(reinterpret_cast<char*>(tv[i].data()), std::streamsize(sz*4));
        }
        std::vector<std::vector<float>> t_cb(4, std::vector<float>(N_CL));
        for (int m = 0; m < 4; ++m) ifs.read(reinterpret_cast<char*>(t_cb[m].data()), N_CL*4);
        std::vector<std::vector<float>> t_b1(5, std::vector<float>(N_2I)), t_b2(5, std::vector<float>(N_2I));
        for (int b = 0; b < 5; ++b) {
            ifs.read(reinterpret_cast<char*>(t_b1[b].data()), N_2I*4);
            ifs.read(reinterpret_cast<char*>(t_b2[b].data()), N_2I*4);
        }
        auto put = [](ParamT* p, const std::vector<float>& v) {
            if (p->n != v.size()) throw std::runtime_error("size mismatch on " + p->nm);
            CK(cudaMemcpy(p->w, v.data(), p->n*4, cudaMemcpyHostToDevice));
        };
        auto copy_blk = [&](int tb, int dst, bool zero_res) {
            int o = tb * 13;
            T8BlockParams& B = blk[dst];
            put(B.ln1, tv[o+0]); put(B.wq, tv[o+1]); put(B.wk, tv[o+2]); put(B.wv, tv[o+3]);
            if (zero_res) CK(cudaMemset(B.wo->w, 0, B.wo->n*4)); else put(B.wo, tv[o+4]);
            put(B.g_s3, tv[o+5]); put(B.omega, tv[o+6]); put(B.kura_k, tv[o+7]); put(B.g_v11f, tv[o+8]);
            put(B.ln2, tv[o+9]);
            if (B.s_inter == 512) {
                put(B.wg, tv[o+10]); put(B.wu, tv[o+11]);
                if (zero_res) CK(cudaMemset(B.wd->w, 0, B.wd->n*4)); else put(B.wd, tv[o+12]);
            } else {
                // Widen S_INTER 512 -> 1024 (function-preserving: new 512 cols of wd = 0!)
                std::vector<float> wg(size_t(1024)*D, 0.0f), wu(size_t(1024)*D, 0.0f), wd(size_t(D)*1024, 0.0f);
                std::memcpy(wg.data(), tv[o+10].data(), size_t(512)*D*4);
                std::memcpy(wu.data(), tv[o+11].data(), size_t(512)*D*4);
                for (size_t i = size_t(512)*D; i < wg.size(); ++i) { wg[i] = rand_norm(0.01f); wu[i] = rand_norm(0.01f); }
                if (!zero_res) {
                    for (int r = 0; r < D; ++r) std::memcpy(wd.data()+size_t(r)*1024, tv[o+12].data()+size_t(r)*512, 512*4);
                }
                put(B.wg, wg); put(B.wu, wu); put(B.wd, wd);
            }
        };
        // T7 blk[0] -> bot, blk[1,2] -> up0,up1, blk[3] -> mid0, blk[4] -> top_out; mid1..mid3 identity!
        copy_blk(0, 0, false);
        copy_blk(1, 1, false);
        copy_blk(2, 2, false);
        copy_blk(3, 3, false);
        copy_blk(3, 4, true); // mid1 identity residual
        copy_blk(4, 5, true); // mid2 identity residual
        copy_blk(4, 6, true); // mid3 identity residual
        copy_blk(4, 7, false);

        int cl_off = 5 * 13;
        for (int m = 0; m < 4; ++m) {
            put(clr_up[m].W_cl, tv[cl_off + m]);
            CK(cudaMemcpy(clr_up[m].d_bias, t_cb[m].data(), N_CL*4, cudaMemcpyHostToDevice));
        }
        // Copy learned Cl+(0,6) frames to clr_up[4..7] (wrapping live T7 blk[1..2])
        for (int m = 4; m < T8_N_UP_M; ++m) {
            put(clr_up[m].W_cl, tv[cl_off + (m - 4)]);
            CK(cudaMemcpy(clr_up[m].d_bias, t_cb[m - 4].data(), N_CL*4, cudaMemcpyHostToDevice));
        }
        // Pin clr_mid[0,4] (wrapping live T7 blk[3]) to identity frame 0 so bias balancer never scrambles blk[3]
        // Break symmetry cleanly on clr_mid[1,2,3,5,6,7] (wrapping zero-init identity blk[4..6])
        for (int m = 0; m < T8_N_MID_M; ++m) {
            bool wraps_live_b3 = (m == 0 || m == 4);
            std::vector<float> rw(clr_mid[m].W_cl->n);
            for (auto& x : rw) x = rand_norm(wraps_live_b3 ? 0.01f : 0.02f);
            put(clr_mid[m].W_cl, rw);
            std::vector<float> rb(N_CL, 0.0f);
            if (wraps_live_b3) rb[0] = 2.0f;
            CK(cudaMemcpy(clr_mid[m].d_bias, rb.data(), N_CL*4, cudaMemcpyHostToDevice));
        }

        int moe_off = cl_off + 4;
        auto copy_moe = [&](int tm, T8MoeParams& dst, bool zero_gate) {
            int o = moe_off + tm * 8;
            put(dst.ln, tv[o+0]); put(dst.P, tv[o+1]); put(dst.K1, tv[o+2]); put(dst.K2, tv[o+3]);
            int re = dst.r_e;
            if (re == 32) {
                put(dst.U, tv[o+4]); put(dst.V, tv[o+5]); put(dst.alpha, tv[o+6]);
            } else {
                // Grow r_e 32 -> 48 (first 32 verbatim, new 16 V=0 -> function-preserving!)
                std::vector<float> U(size_t(N_2I)*re*D, 0.0f), V(size_t(N_2I)*re*D, 0.0f), al(size_t(NE_2I2I)*re, 0.25f);
                for (int e = 0; e < N_2I; ++e) {
                    std::memcpy(U.data()+size_t(e*re)*D, tv[o+4].data()+size_t(e*32)*D, size_t(32)*D*4);
                    std::memcpy(V.data()+size_t(e*re)*D, tv[o+5].data()+size_t(e*32)*D, size_t(32)*D*4);
                    for (int r = 32; r < re; ++r) for (int c = 0; c < D; ++c) U[size_t(e*re+r)*D+c] = rand_norm(0.01f);
                }
                for (int e = 0; e < NE_2I2I; ++e) std::memcpy(al.data()+size_t(e)*re, tv[o+6].data()+size_t(e)*32, 32*4);
                put(dst.U, U); put(dst.V, V); put(dst.alpha, al);
            }
            if (zero_gate) CK(cudaMemset(dst.gate_sc->w, 0, D*4)); else put(dst.gate_sc, tv[o+7]);
            CK(cudaMemcpy(dst.d_b1, t_b1[tm].data(), N_2I*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dst.d_b2, t_b2[tm].data(), N_2I*4, cudaMemcpyHostToDevice));
        };
        for (int b = 0; b < 4; ++b) copy_moe(b, moe_up[b], false);
        copy_moe(4, moe_lo[0], false);
        copy_moe(4, moe_lo[1], true); // brand new lo[1] starts as exact identity residual!

        int mtp_off = moe_off + 5 * 8;
        for (int k = 0; k < N_MTP; ++k) {
            put(mtp[k].A, tv[mtp_off+k*3+0]); put(mtp[k].B, tv[mtp_off+k*3+1]); put(mtp[k].sc, tv[mtp_off+k*3+2]);
        }
        int tail_off = mtp_off + N_MTP * 3;
        put(w_up_inj, tv[tail_off+0]); put(ln_out, tv[tail_off+1]); put(sc_out, tv[tail_off+2]); put(b_out, tv[tail_off+3]);
    }
};

struct T8BlockActs {
    int s_inter = 1024;
    float *xn, *ir1, *Q, *K, *V, *R_hist, *inv_n_hist, *Qr, *Kr, *c_eff;
    uint8_t *qi, *ki; float *qg, *kg, *save_s, *save_w, *save_sum; __half *s_hist;
    float *s3_o, *v11_o, *comb_o, *ao, *x_mid, *xn2, *ir2, *fg, *fu, *fh, *fd, *out;
    float *x_in_cl, *cl_logits, *cl_g, *y_blk_unrot; int *cl_f;
    void alloc(int T, int si) {
        s_inter = si;
        auto af = [](float** p, size_t n) { CK(cudaMalloc(p, n*4)); };
        auto au = [](uint8_t** p, size_t n) { CK(cudaMalloc(p, n)); };
        af(&xn, size_t(T)*D); af(&ir1, T);
        af(&Q, size_t(T)*R_ATTN); af(&K, size_t(T)*R_ATTN); af(&V, size_t(T)*R_ATTN);
        af(&R_hist, size_t(T)*H_S3*4); af(&inv_n_hist, size_t(T)*H_S3);
        af(&Qr, size_t(T)*R_ATTN); af(&Kr, size_t(T)*R_ATTN); af(&c_eff, H_S3*9);
        au(&qi, size_t(T)*H_S3*NB_H); au(&ki, size_t(T)*H_S3*NB_H);
        af(&qg, size_t(T)*H_S3*NB_H); af(&kg, size_t(T)*H_S3*NB_H);
        af(&save_s, size_t(T)*H_S3*S3_WIN); af(&save_w, size_t(T)*H_S3*S3_WIN);
        af(&save_sum, size_t(T)*H_S3); CK(cudaMalloc(&s_hist, size_t(T)*H_S3*HD*HD*2));
        af(&s3_o, size_t(T)*R_ATTN); af(&v11_o, size_t(T)*R_ATTN); af(&comb_o, size_t(T)*R_ATTN);
        af(&ao, size_t(T)*D); af(&x_mid, size_t(T)*D); af(&xn2, size_t(T)*D); af(&ir2, T);
        af(&fg, size_t(T)*si); af(&fu, size_t(T)*si); af(&fh, size_t(T)*si);
        af(&fd, size_t(T)*D); af(&out, size_t(T)*D);
        af(&x_in_cl, size_t(T)*D); af(&cl_logits, size_t(T)*N_CL); af(&cl_g, T); CK(cudaMalloc(&cl_f, size_t(T)*4)); af(&y_blk_unrot, size_t(T)*D);
    }
};
struct T8MoeActs {
    int r_e = 48;
    float *xn, *ir, *z, *s1, *s2, *slot_w, *hpre, *hact, *yslot, *out;
    int *idx_i, *idx_j;
    void alloc(int N, int re) {
        r_e = re;
        auto af = [](float** p, size_t n) { CK(cudaMalloc(p, n*4)); };
        af(&xn, size_t(N)*D); af(&ir, N); af(&z, size_t(N)*R_PK);
        af(&s1, size_t(N)*N_2I); af(&s2, size_t(N)*N_2I);
        CK(cudaMalloc(&idx_i, N*4)); CK(cudaMalloc(&idx_j, N*4)); af(&slot_w, N);
        af(&hpre, size_t(N)*re); af(&hact, size_t(N)*re);
        af(&yslot, size_t(N)*D); af(&out, size_t(N)*D);
    }
};
struct T8SeqMeta {
    int T = 0, T_up = 0, n_seqs = 0, n_up_seqs = 0;
    int *d_soff, *d_slen, *d_sid, *d_pos, *d_uoff, *d_ulen, *d_usid;
    void alloc_max(int max_T, int max_seqs) {
        CK(cudaMalloc(&d_soff, max_seqs*4)); CK(cudaMalloc(&d_slen, max_seqs*4));
        CK(cudaMalloc(&d_sid, max_T*4)); CK(cudaMalloc(&d_pos, max_T*4));
        CK(cudaMalloc(&d_uoff, max_seqs*4)); CK(cudaMalloc(&d_ulen, max_seqs*4));
        CK(cudaMalloc(&d_usid, (max_T/T8_CHUNK_S)*4));
    }
    void upload(const std::vector<int>& soff, const std::vector<int>& slen, int T_in) {
        T = T_in; T_up = T_in / T8_CHUNK_S; n_seqs = int(soff.size()); n_up_seqs = n_seqs;
        std::vector<int> sid(T, 0), pos(T, 0), uoff(n_seqs), ulen(n_seqs), usid(T_up, 0);
        for (int s = 0; s < n_seqs; ++s) {
            for (int p = 0; p < slen[s]; ++p) { sid[soff[s]+p] = s; pos[soff[s]+p] = p; }
            uoff[s] = soff[s] / T8_CHUNK_S; ulen[s] = slen[s] / T8_CHUNK_S;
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
struct T8WS {
    float *emb, *h_up_pool, *h_up_cur[T8_N_UP_M+1], *h_up_moe_in[T8_N_MOE_UP];
    float *h_inj, *h_mid_cur[T8_N_MID_M+1], *h_mid_moe_in[T8_N_MOE_LO];
    float *h_norm, *ir_out, *h_final, *hc, *Z, *logits;
    T8BlockActs ba_bot, ba_up[T8_N_UP_M], ba_mid[T8_N_MID_M], ba_top;
    T8MoeActs ma_up[T8_N_MOE_UP], ma_lo[T8_N_MOE_LO];
    MtpActs mtpa[N_MTP];
    // Backward scratch
    float *d_buf0, *d_buf1, *d_buf_up, *d_buf_cl, *d_buf_m;
    float *d_ao, *d_Q, *d_K, *d_V, *d_R_hist, *d_c_eff;
    float *d_fh, *d_fg, *d_fu, *d_cl_g, *d_cl_logits;
    float *d_z, *d_s1, *d_s2, *d_sw, *d_ytot, *d_Z, *d_H, *d_Xup;
    float *d_mtp_pre, *d_mtp_h, *d_mtp_b, *d_s3_ds, *d_moe_dhpre, *d_moe_hscaled;
    int *d_cnt, *d_off, *d_cur, *d_slots;
    double *d_loss, *d_ce, *d_gnorm, *d_mtp_loss;

    void alloc(int T) {
        int T_up = T / T8_CHUNK_S;
        auto af = [](float** p, size_t n) { CK(cudaMalloc(p, n*4)); };
        af(&emb, size_t(T)*D); af(&h_up_pool, size_t(T_up)*D);
        for (int m = 0; m <= T8_N_UP_M; ++m) af(&h_up_cur[m], size_t(T_up)*D);
        for (int b = 0; b < T8_N_MOE_UP; ++b) af(&h_up_moe_in[b], size_t(T_up)*D);
        af(&h_inj, size_t(T)*D);
        for (int m = 0; m <= T8_N_MID_M; ++m) af(&h_mid_cur[m], size_t(T)*D);
        for (int b = 0; b < T8_N_MOE_LO; ++b) af(&h_mid_moe_in[b], size_t(T)*D);
        af(&h_norm, size_t(T)*D); af(&ir_out, T); af(&h_final, size_t(T)*D);
        af(&hc, size_t(T)*D); af(&Z, size_t(T)*RO_DIM); af(&logits, size_t(T)*V32);
        ba_bot.alloc(T, 512);
        for (int m = 0; m < T8_N_UP_M; ++m) ba_up[m].alloc(T_up, 1024);
        for (int m = 0; m < T8_N_MID_M; ++m) ba_mid[m].alloc(T, 1024);
        ba_top.alloc(T, 1024);
        for (int b = 0; b < T8_N_MOE_UP; ++b) ma_up[b].alloc(T_up, T8_RE_UP);
        for (int b = 0; b < T8_N_MOE_LO; ++b) ma_lo[b].alloc(T, T8_RE_LO);
        for (int k = 0; k < N_MTP; ++k) {
            af(&mtpa[k].pre, size_t(T)*MTP_R); af(&mtpa[k].h, size_t(T)*MTP_R); af(&mtpa[k].bout, size_t(T)*D);
            af(&mtpa[k].h_mtp, size_t(T)*D); af(&mtpa[k].Z, size_t(T)*RO_DIM); af(&mtpa[k].logits, size_t(T)*V32);
        }
        af(&d_buf0, size_t(T)*D); af(&d_buf1, size_t(T)*D); af(&d_buf_up, size_t(T)*D);
        af(&d_buf_cl, size_t(T)*D); af(&d_buf_m, size_t(T)*D);
        af(&d_ao, size_t(T)*D); af(&d_Q, size_t(T)*R_ATTN); af(&d_K, size_t(T)*R_ATTN); af(&d_V, size_t(T)*R_ATTN);
        af(&d_R_hist, size_t(T)*H_S3*4); af(&d_c_eff, H_S3*9);
        af(&d_fh, size_t(T)*1024); af(&d_fg, size_t(T)*1024); af(&d_fu, size_t(T)*1024);
        af(&d_cl_g, T); af(&d_cl_logits, size_t(T)*N_CL);
        af(&d_z, size_t(T)*R_PK); af(&d_s1, size_t(T)*N_2I); af(&d_s2, size_t(T)*N_2I);
        af(&d_sw, T); af(&d_ytot, size_t(T)*D); af(&d_Z, size_t(T)*RO_DIM); af(&d_H, size_t(T)*D);
        af(&d_Xup, size_t(T_up)*D);
        af(&d_mtp_pre, size_t(T)*MTP_R); af(&d_mtp_h, size_t(T)*MTP_R); af(&d_mtp_b, size_t(T)*D);
        af(&d_s3_ds, size_t(T)*H_S3*S3_WIN);
        af(&d_moe_dhpre, size_t(T)*T8_RE_UP); af(&d_moe_hscaled, size_t(T)*T8_RE_UP);
        CK(cudaMalloc(&d_cnt, N_2I*4)); CK(cudaMalloc(&d_off, (N_2I+1)*4));
        CK(cudaMalloc(&d_cur, N_2I*4)); CK(cudaMalloc(&d_slots, size_t(T)*4));
        CK(cudaMalloc(&d_loss, 8)); CK(cudaMalloc(&d_ce, 8)); CK(cudaMalloc(&d_gnorm, 8)); CK(cudaMalloc(&d_mtp_loss, 8));
    }
};

// -----------------------------------------------------------------------------
// Forward & Zero-Atomic Backward Helpers
// -----------------------------------------------------------------------------
static void t8_blk_fwd(cublasHandle_t cub, const T8BlockParams& bp, T8BlockActs& ba,
                       const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid,
                       int n_seqs, bool ste, int l_max, bool freeze) {
    int si = bp.s_inter;
    k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, ba.xn, ba.ir1, T, D, RMS_EPS);
    gemm_f32(cub, ba.xn, get_w_cached(bp.wq, ste), ba.Q, T, R_ATTN, D);
    gemm_f32(cub, ba.xn, get_w_cached(bp.wk, ste), ba.K, T, R_ATTN, D);
    gemm_f32(cub, ba.xn, get_w_cached(bp.wv, ste), ba.V, T, R_ATTN, D);
    k_rotor_kuramoto_fwd<<<n_seqs, H_S3>>>(bp.omega->w, bp.kura_k->w, d_soff, d_slen, ba.R_hist, ba.inv_n_hist, n_seqs);
    size_t nb_all = size_t(T) * H_S3 * NB_H;
    k_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(ba.Q, ba.R_hist, ba.Qr, T);
    k_rotor_apply_fwd<<<(nb_all+255)/256, 256>>>(ba.K, ba.R_hist, ba.Kr, T);
    k_s3_gains_to_class<<<H_S3, 9>>>(bp.g_s3->w, ba.c_eff, l_max);
    k_encode_2i<<<(nb_all+255)/256, 256>>>(ba.Qr, ba.qi, ba.qg, T, R_ATTN, freeze ? 1 : 0);
    k_encode_2i<<<(nb_all+255)/256, 256>>>(ba.Kr, ba.ki, ba.kg, T, R_ATTN, freeze ? 1 : 0);
    k_s3_fwd<<<dim3(T, H_S3), 64>>>(ba.qi, ba.qg, ba.ki, ba.kg, ba.V, ba.c_eff, d_sid, ba.s3_o, ba.save_s, ba.save_w, ba.save_sum, T);
    k_v11f_fwd<<<dim3(n_seqs, H_S3), HD>>>(ba.Qr, ba.Kr, ba.V, bp.g_v11f->w, d_soff, d_slen, ba.v11_o, ba.s_hist, n_seqs);
    k_add<<<(size_t(T)*R_ATTN+255)/256, 256>>>(ba.s3_o, ba.v11_o, ba.comb_o, size_t(T)*R_ATTN);
    gemm_f32(cub, ba.comb_o, get_w_cached(bp.wo, ste), ba.ao, T, D, R_ATTN);
    k_add<<<(size_t(T)*D+255)/256, 256>>>(d_in, ba.ao, ba.x_mid, size_t(T)*D);
    k_rmsnorm_fwd<<<T, 256>>>(ba.x_mid, bp.ln2->w, ba.xn2, ba.ir2, T, D, RMS_EPS);
    gemm_f32(cub, ba.xn2, get_w_cached(bp.wg, ste), ba.fg, T, si, D);
    gemm_f32(cub, ba.xn2, get_w_cached(bp.wu, ste), ba.fu, T, si, D);
    k_relu2_gate_fwd<<<(size_t(T)*si+255)/256, 256>>>(ba.fg, ba.fu, ba.fh, size_t(T)*si);
    gemm_f32(cub, ba.fh, get_w_cached(bp.wd, ste), ba.fd, T, D, si);
    k_add<<<(size_t(T)*D+255)/256, 256>>>(ba.x_mid, ba.fd, ba.out, size_t(T)*D);
}

static void t8_blk_bwd(cublasHandle_t cub, const T8BlockParams& bp, const T8BlockActs& ba, T8WS& W,
                       const float* d_in_act, const float* d_out_g, float* d_in_g,
                       int T, const int* d_soff, const int* d_slen, const int* d_sid,
                       int n_seqs, bool ste, int l_max, float s3_sob) {
    int si = bp.s_inter;
    gemm_at_b_add(cub, d_out_g, ba.fh, bp.wd->g, T, D, si, 1.0f);
    gemm_a_b_add(cub, d_out_g, get_w_cached(bp.wd, ste), W.d_fh, T, si, D, 0.0f);
    k_relu2_gate_bwd<<<(size_t(T)*si+255)/256, 256>>>(W.d_fh, ba.fg, ba.fu, W.d_fg, W.d_fu, size_t(T)*si);
    gemm_at_b_add(cub, W.d_fg, ba.xn2, bp.wg->g, T, si, D, 1.0f);
    gemm_at_b_add(cub, W.d_fu, ba.xn2, bp.wu->g, T, si, D, 1.0f);
    gemm_a_b_add(cub, W.d_fg, get_w_cached(bp.wg, ste), W.d_ao, T, D, si, 0.0f);
    gemm_a_b_add(cub, W.d_fu, get_w_cached(bp.wu, ste), W.d_ao, T, D, si, 1.0f);
    CK(cudaMemcpy(W.d_buf1, d_out_g, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, ba.x_mid, bp.ln2->w, ba.ir2, W.d_buf1, bp.ln2->g, T, D);
    CK(cudaMemcpy(d_in_g, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    gemm_at_b_add(cub, W.d_buf1, ba.comb_o, bp.wo->g, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_buf1, get_w_cached(bp.wo, ste), W.d_Q, T, R_ATTN, D, 0.0f);
    CK(cudaMemcpy(W.d_ao, W.d_Q, size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(W.d_Q, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_K, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_V, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_c_eff, 0, H_S3*9*4));
    k_t6_s3_bwd_q<<<dim3(T, H_S3), 64>>>(W.d_ao, ba.Qr, ba.V, ba.qi, ba.qg, ba.ki, ba.kg, ba.c_eff, ba.save_s, ba.save_w, ba.save_sum, d_sid, W.d_Q, W.d_c_eff, W.d_s3_ds, T);
    k_t6_s3_bwd_kv<<<dim3(T, H_S3), 32>>>(W.d_ao, ba.Kr, ba.qi, ba.qg, ba.ki, ba.kg, ba.c_eff, ba.save_w, W.d_s3_ds, d_sid, W.d_K, W.d_V, T);
    k_s3_class_to_gains_bwd<<<H_S3, 9>>>(W.d_c_eff, bp.g_s3->w, bp.g_s3->g, l_max, s3_sob);
    k_v11f_bwd<<<dim3(n_seqs, H_S3), HD>>>(W.d_ao, ba.Qr, ba.Kr, ba.V, bp.g_v11f->w, ba.s_hist, d_soff, d_slen, W.d_Q, W.d_K, W.d_V, bp.g_v11f->g, n_seqs);
    CK(cudaMemset(W.d_R_hist, 0, size_t(T)*H_S3*4*4));
    CK(cudaMemset(W.d_fg, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_fu, 0, size_t(T)*R_ATTN*4));
    size_t nb_all = size_t(T) * H_S3 * NB_H;
    k_rotor_apply_bwd<<<(nb_all+255)/256, 256>>>(W.d_Q, ba.Q, ba.R_hist, W.d_fg, W.d_R_hist, T);
    k_rotor_apply_bwd<<<(nb_all+255)/256, 256>>>(W.d_K, ba.K, ba.R_hist, W.d_fu, W.d_R_hist, T);
    k_rotor_kuramoto_bwd<<<n_seqs, H_S3>>>(W.d_R_hist, ba.R_hist, ba.inv_n_hist, bp.omega->w, bp.kura_k->w, d_soff, d_slen, bp.omega->g, bp.kura_k->g, n_seqs);
    gemm_at_b_add(cub, W.d_fg, ba.xn, bp.wq->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, W.d_fu, ba.xn, bp.wk->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, W.d_V,  ba.xn, bp.wv->g, T, R_ATTN, D, 1.0f);
    gemm_a_b_add(cub, W.d_fg, get_w_cached(bp.wq, ste), W.d_ao, T, D, R_ATTN, 0.0f);
    gemm_a_b_add(cub, W.d_fu, get_w_cached(bp.wk, ste), W.d_ao, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_V,  get_w_cached(bp.wv, ste), W.d_ao, T, D, R_ATTN, 1.0f);
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, d_in_act, bp.ln1->w, ba.ir1, d_in_g, bp.ln1->g, T, D);
}

__global__ void k_t8_res_gate_fwd(const float* x, const float* y, const float* g, float* out, int N, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * dim) return;
    int d = int(i % dim);
    out[i] = x[i] + g[d] * y[i];
}
__global__ void k_t8_res_gate_bwd(const float* dy_out, const float* y, const float* g, float* dx, float* dy, float* dg, int N, int dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(N) * dim) return;
    int d = int(i % dim);
    float go = dy_out[i];
    dx[i] = go;
    dy[i] = go * g[d];
    atomicAdd(&dg[d], go * y[i]);
}

static void t8_moe_fwd(cublasHandle_t cub, const T8MoeParams& mp, T8MoeActs& ma,
                       const float* d_in, int N, bool ste, bool rec_hits, bool freeze) {
    k_rmsnorm_fwd<<<N, 256>>>(d_in, mp.ln->w, ma.xn, ma.ir, N, D, RMS_EPS);
    gemm_f32(cub, ma.xn, get_w_cached(mp.P, ste), ma.z, N, R_PK, D);
    gemm_strided_split_pk(cub, ma.z, get_w_cached(mp.K1, ste), get_w_cached(mp.K2, ste), ma.s1, ma.s2, N);
    if (rec_hits) { CK(cudaMemset(mp.d_h1, 0, N_2I*4)); CK(cudaMemset(mp.d_h2, 0, N_2I*4)); }
    k_t8_pk_route_fwd<<<N, 1>>>(ma.s1, ma.s2, mp.d_b1, mp.d_b2, ma.idx_i, ma.idx_j, ma.slot_w,
                                rec_hits ? mp.d_h1 : nullptr, rec_hits ? mp.d_h2 : nullptr, N, freeze ? 1 : 0);
    k_t8_moe_fwd<<<N, 256>>>(ma.xn, get_w_cached(mp.U, ste), get_w_cached(mp.V, ste), mp.alpha->w,
                             ma.idx_i, ma.idx_j, ma.slot_w, ma.hpre, ma.hact, ma.yslot, N, mp.r_e);
    k_t8_res_gate_fwd<<<(size_t(N)*D+255)/256, 256>>>(d_in, ma.yslot, mp.gate_sc->w, ma.out, N, D);
}

static void t8_moe_bwd(cublasHandle_t cub, const T8MoeParams& mp, const T8MoeActs& ma, T8WS& W,
                       const float* d_in, const float* d_out_g, float* d_in_g, int N, bool ste) {
    int re = mp.r_e;
    k_t8_res_gate_bwd<<<(size_t(N)*D+255)/256, 256>>>(d_out_g, ma.yslot, mp.gate_sc->w, d_in_g, W.d_ytot, mp.gate_sc->g, N, D);
    k_t8_moe_bwd_tok<<<N, 256>>>(
        W.d_ytot, ma.xn, get_w_cached(mp.U, ste), get_w_cached(mp.V, ste), mp.alpha->w,
        ma.idx_i, ma.idx_j, ma.slot_w, ma.hpre, ma.hact,
        W.d_buf_m, mp.alpha->g, W.d_sw, W.d_moe_dhpre, W.d_moe_hscaled, N, re);
    // Bucket by idx_i -> dU
    CK(cudaMemset(W.d_cnt, 0, N_2I*4));
    k_t6_bucket_count<<<(N+255)/256, 256>>>(ma.idx_i, W.d_cnt, N);
    k_t6_bucket_prefix<<<1, 1>>>(W.d_cnt, W.d_off, W.d_cur, N_2I);
    k_t6_bucket_scatter<<<(N+255)/256, 256>>>(ma.idx_i, W.d_cur, W.d_slots, N);
    k_t8_moe_bwd_uv<<<dim3(N_2I, re), 256>>>(ma.xn, W.d_moe_dhpre, W.d_off, W.d_slots, mp.U->g, re);
    // Bucket by idx_j -> dV
    CK(cudaMemset(W.d_cnt, 0, N_2I*4));
    k_t6_bucket_count<<<(N+255)/256, 256>>>(ma.idx_j, W.d_cnt, N);
    k_t6_bucket_prefix<<<1, 1>>>(W.d_cnt, W.d_off, W.d_cur, N_2I);
    k_t6_bucket_scatter<<<(N+255)/256, 256>>>(ma.idx_j, W.d_cur, W.d_slots, N);
    k_t8_moe_bwd_uv<<<dim3(N_2I, re), 256>>>(W.d_ytot, W.d_moe_hscaled, W.d_off, W.d_slots, mp.V->g, re);

    CK(cudaMemset(W.d_s1, 0, size_t(N)*N_2I*4));
    CK(cudaMemset(W.d_s2, 0, size_t(N)*N_2I*4));
    k_t8_pk_route_bwd<<<N, 1>>>(W.d_sw, ma.slot_w, ma.idx_i, ma.idx_j, W.d_s1, W.d_s2, N);
    gemm_pk_bwd_k(cub, W.d_s1, W.d_s2, ma.z, mp.K1->g, mp.K2->g, N);
    gemm_pk_bwd_z(cub, W.d_s1, W.d_s2, get_w_cached(mp.K1, ste), get_w_cached(mp.K2, ste), W.d_z, N);
    gemm_at_b_add(cub, W.d_z, ma.xn, mp.P->g, N, R_PK, D, 1.0f);
    gemm_a_b_add(cub, W.d_z, get_w_cached(mp.P, ste), W.d_buf_m, N, D, R_PK, 1.0f);
    k_rmsnorm_bwd<<<N, 256>>>(W.d_buf_m, d_in, mp.ln->w, ma.ir, d_in_g, mp.ln->g, N, D);
}

static void t8_full_fwd(
    const T8Model& M, const FrozenAssets& fa, const T8Readout* ro, T8WS& W, const T8SeqMeta& sm,
    const int* d_toks, int l_max, bool ste, bool rec_hits, bool run_mtp, bool freeze, bool use_ro_wq
) {
    M.cache_1p(ste);
    int T = sm.T, T_up = sm.T_up;
    k_embed_gather_f32<<<(size_t(T)*D+255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, T, D);
    t8_blk_fwd(M.cub, M.blk[0], W.ba_bot, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, freeze);

    // Stage 3B Upper-R4: 8 Cl+(0,6) stages @ CHUNK_S=8 reusing blk[1..2], MoE after stages 1,3,5,7
    k_t8_chunk_pool_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.ba_bot.out, W.h_up_pool, T_up, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < T8_N_UP_M; ++m) {
        gemm_f32(M.cub, W.h_up_cur[m], get_w_cached(M.clr_up[m].W_cl, ste), W.ba_up[m].cl_logits, T_up, N_CL, D);
        if (rec_hits) CK(cudaMemset(M.clr_up[m].d_hits, 0, N_CL*4));
        k_cl06_route_fwd<<<T_up, 1>>>(W.ba_up[m].cl_logits, M.clr_up[m].d_bias, W.ba_up[m].cl_f, W.ba_up[m].cl_g,
                                      rec_hits ? M.clr_up[m].d_hits : nullptr, T_up, freeze ? 1 : 0);
        k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].cl_f, W.ba_up[m].x_in_cl, T_up, D, 0);
        t8_blk_fwd(M.cub, M.blk[1 + (m & 1)], W.ba_up[m], W.ba_up[m].x_in_cl, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste, l_max, freeze);
        k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.ba_up[m].out, W.ba_up[m].cl_f, W.ba_up[m].y_blk_unrot, T_up, D, 1);
        if ((m & 1) == 1) {
            int mb = m >> 1;
            k_cl06_blend_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.h_up_moe_in[mb], T_up, D);
            t8_moe_fwd(M.cub, M.moe_up[mb], W.ma_up[mb], W.h_up_moe_in[mb], T_up, ste, rec_hits, freeze);
            CK(cudaMemcpy(W.h_up_cur[m+1], W.ma_up[mb].out, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        } else {
            k_cl06_blend_fwd<<<(size_t(T_up)*D+255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.h_up_cur[m+1], T_up, D);
        }
    }

    // Causal injection (pos >= 8) -> 8 token-rate Cl+(0,6) stages reusing blk[3..6], MoE after stages 3,7 -> blk[7]
    k_t8_causal_inject_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.ba_bot.out, W.h_up_cur[T8_N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    CK(cudaMemcpy(W.h_mid_cur[0], W.h_inj, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < T8_N_MID_M; ++m) {
        gemm_f32(M.cub, W.h_mid_cur[m], get_w_cached(M.clr_mid[m].W_cl, ste), W.ba_mid[m].cl_logits, T, N_CL, D);
        if (rec_hits) CK(cudaMemset(M.clr_mid[m].d_hits, 0, N_CL*4));
        k_cl06_route_fwd<<<T, 1>>>(W.ba_mid[m].cl_logits, M.clr_mid[m].d_bias, W.ba_mid[m].cl_f, W.ba_mid[m].cl_g,
                                   rec_hits ? M.clr_mid[m].d_hits : nullptr, T, freeze ? 1 : 0);
        k_cl06_apply_dyn<<<(size_t(T)*D+255)/256, 256>>>(W.h_mid_cur[m], W.ba_mid[m].cl_f, W.ba_mid[m].x_in_cl, T, D, 0);
        t8_blk_fwd(M.cub, M.blk[3 + (m & 3)], W.ba_mid[m], W.ba_mid[m].x_in_cl, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, freeze);
        k_cl06_apply_dyn<<<(size_t(T)*D+255)/256, 256>>>(W.ba_mid[m].out, W.ba_mid[m].cl_f, W.ba_mid[m].y_blk_unrot, T, D, 1);
        if (m == 3 || m == 7) {
            int mb = (m == 3) ? 0 : 1;
            k_cl06_blend_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.h_mid_cur[m], W.ba_mid[m].y_blk_unrot, W.ba_mid[m].cl_g, W.h_mid_moe_in[mb], T, D);
            t8_moe_fwd(M.cub, M.moe_lo[mb], W.ma_lo[mb], W.h_mid_moe_in[mb], T, ste, rec_hits, freeze);
            CK(cudaMemcpy(W.h_mid_cur[m+1], W.ma_lo[mb].out, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
        } else {
            k_cl06_blend_fwd<<<(size_t(T)*D+255)/256, 256>>>(W.h_mid_cur[m], W.ba_mid[m].y_blk_unrot, W.ba_mid[m].cl_g, W.h_mid_cur[m+1], T, D);
        }
    }
    t8_blk_fwd(M.cub, M.blk[7], W.ba_top, W.h_mid_cur[T8_N_MID_M], T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, freeze);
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

static void t8_full_bwd(
    const T8Model& M, const FrozenAssets& fa, const T8Readout* ro, T8WS& W, const T8SeqMeta& sm,
    int l_max, float s3_sob, bool ste, bool run_mtp, bool unfreeze_ro, bool use_ro_wq
) {
    int T = sm.T, T_up = sm.T_up;
    const float* P_use = use_ro_wq ? ro->P_ro.wq : (ro ? ro->P_ro.w : fa.d_P_ro_2p);
    const float* W_use = use_ro_wq ? ro->W_ro.wq : (ro ? ro->W_ro.w : fa.d_W_ro_2p);
    if (unfreeze_ro && ro) {
        k_sub_vec_rows<<<(size_t(T)*D+255)/256, 256>>>(W.h_final, fa.d_hbar, W.hc, T, D);
        gemm_f32(M.cub, W.hc, P_use, W.Z, T, RO_DIM, D);
        gemm_at_b_add(M.cub, W.logits, W.Z, ro->W_ro.g, T, V32, RO_DIM, 1.0f);
        k_t8_sum_rows_add<<<(V32+255)/256, 256>>>(W.logits, ro->b_vocab.g, T, V32);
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
                k_t8_sum_rows_add<<<(V32+255)/256, 256>>>(W.mtpa[k].logits, ro->b_vocab.g, T, V32);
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

    // top_out (blk[7]) -> reverse 8 mid stages
    t8_blk_bwd(M.cub, M.blk[7], W.ba_top, W, W.h_mid_cur[T8_N_MID_M], W.d_H, W.d_buf0, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, s3_sob);
    for (int m = T8_N_MID_M - 1; m >= 0; --m) {
        if (m == 3 || m == 7) {
            int mb = (m == 3) ? 0 : 1;
            t8_moe_bwd(M.cub, M.moe_lo[mb], W.ma_lo[mb], W, W.h_mid_moe_in[mb], W.d_buf0, W.d_buf_up, T, ste);
        } else {
            CK(cudaMemcpy(W.d_buf_up, W.d_buf0, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
        }
        k_cl06_blend_bwd<<<T, 256>>>(W.d_buf_up, W.h_mid_cur[m], W.ba_mid[m].y_blk_unrot, W.ba_mid[m].cl_g, W.d_buf0, W.d_buf_cl, W.d_cl_g, T, D);
        CK(cudaMemset(W.d_cl_logits, 0, size_t(T)*N_CL*4));
        k_cl06_route_bwd<<<T, 1>>>(W.d_cl_g, W.ba_mid[m].cl_g, W.ba_mid[m].cl_f, W.d_cl_logits, T);
        gemm_at_b_add(M.cub, W.d_cl_logits, W.h_mid_cur[m], M.clr_mid[m].W_cl->g, T, N_CL, D, 1.0f);
        gemm_a_b_add(M.cub, W.d_cl_logits, get_w_cached(M.clr_mid[m].W_cl, ste), W.d_buf0, T, D, N_CL, 1.0f);
        k_cl06_apply_dyn<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf_cl, W.ba_mid[m].cl_f, W.d_buf_up, T, D, 0);
        t8_blk_bwd(M.cub, M.blk[3 + (m & 3)], W.ba_mid[m], W, W.ba_mid[m].x_in_cl, W.d_buf_up, W.d_buf_cl, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, s3_sob);
        k_cl06_apply_dyn<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf_cl, W.ba_mid[m].cl_f, W.d_buf_up, T, D, 1);
        tg1::k_add_inplace<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf0, W.d_buf_up, size_t(T)*D);
    }

    // Causal inject bwd (pos >= 8) -> reverse 8 Upper-R4 stages
    CK(cudaMemset(W.d_H, 0, size_t(T)*D*4));
    CK(cudaMemset(W.d_Xup, 0, size_t(T_up)*D*4));
    k_t8_causal_inject_bwd<<<(size_t(T)*D+255)/256, 256>>>(W.d_buf0, W.h_up_cur[T8_N_UP_M], M.w_up_inj->w, sm.d_pos, W.d_H, W.d_Xup, M.w_up_inj->g, T, D);
    for (int m = T8_N_UP_M - 1; m >= 0; --m) {
        if ((m & 1) == 1) {
            int mb = m >> 1;
            t8_moe_bwd(M.cub, M.moe_up[mb], W.ma_up[mb], W, W.h_up_moe_in[mb], W.d_Xup, W.d_buf_up, T_up, ste);
        } else {
            CK(cudaMemcpy(W.d_buf_up, W.d_Xup, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
        k_cl06_blend_bwd<<<T_up, 256>>>(W.d_buf_up, W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.d_Xup, W.d_buf_cl, W.d_cl_g, T_up, D);
        CK(cudaMemset(W.d_cl_logits, 0, size_t(T_up)*N_CL*4));
        k_cl06_route_bwd<<<T_up, 1>>>(W.d_cl_g, W.ba_up[m].cl_g, W.ba_up[m].cl_f, W.d_cl_logits, T_up);
        gemm_at_b_add(M.cub, W.d_cl_logits, W.h_up_cur[m], M.clr_up[m].W_cl->g, T_up, N_CL, D, 1.0f);
        gemm_a_b_add(M.cub, W.d_cl_logits, get_w_cached(M.clr_up[m].W_cl, ste), W.d_Xup, T_up, D, N_CL, 1.0f);
        k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 0);
        t8_blk_bwd(M.cub, M.blk[1 + (m & 1)], W.ba_up[m], W, W.ba_up[m].x_in_cl, W.d_buf_up, W.d_buf_cl, T_up, sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste, l_max, s3_sob);
        k_cl06_apply_dyn<<<(size_t(T_up)*D+255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 1);
        tg1::k_add_inplace<<<(size_t(T_up)*D+255)/256, 256>>>(W.d_Xup, W.d_buf_up, size_t(T_up)*D);
    }
    k_t8_chunk_pool_bwd<<<(size_t(T)*D+255)/256, 256>>>(W.d_Xup, W.d_H, T_up, D);
    t8_blk_bwd(M.cub, M.blk[0], W.ba_bot, W, W.emb, W.d_H, W.d_buf0, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste, l_max, s3_sob);
}

static int count_shards(const std::string& dir) {
    int n = 0;
    while (true) {
        char fn[512]; snprintf(fn, sizeof(fn), "%s/shard-%06d.uord", dir.c_str(), n);
        std::ifstream f(fn, std::ios::binary); if (!f) break; n++;
    }
    return n;
}

static ValMetrics eval_t8(
    const T8Model& M, const FrozenAssets& fa, const T8Readout* ro, T8WS& W, T8SeqMeta& sm,
    const std::vector<std::vector<int>>& seqs, bool use_ro_wq = true
) {
    double sd = 0.0, sh = 0.0; int n1 = 0, n5 = 0, tot = 0, nm1[N_MTP] = {}, mtot[N_MTP] = {};
    float *d_Tf, *d_zb, *d_tb, *d_lsc, *d_s1; int8_t* d_Ti8; int* d_toks;
    const int ms = 512;
    CK(cudaMalloc(&d_Tf, size_t(ms)*PQ_B*PQ_K*4)); CK(cudaMalloc(&d_zb, size_t(ms)*PQ_SUB*4));
    CK(cudaMalloc(&d_tb, size_t(ms)*PQ_K*4)); CK(cudaMalloc(&d_Ti8, size_t(ms)*PQ_B*PQ_K));
    CK(cudaMalloc(&d_lsc, ms*4)); CK(cudaMalloc(&d_s1, size_t(ms)*V32*4)); CK(cudaMalloc(&d_toks, ms*4));
    std::vector<int> idx(V32); std::vector<float> hyb(V32);
    for (const auto& seq : seqs) {
        int np = int(seq.size()) - 1;
        int T_pad = ((int(seq.size()) + T8_CHUNK_S - 1) / T8_CHUNK_S) * T8_CHUNK_S;
        if (T_pad > ms) T_pad = ms;
        std::vector<int> tk(T_pad, 0);
        for (int i = 0; i < std::min(T_pad, int(seq.size())); ++i) tk[i] = seq[i];
        CK(cudaMemcpy(d_toks, tk.data(), T_pad*4, cudaMemcpyHostToDevice));
        sm.upload({0}, {T_pad}, T_pad);
        t8_full_fwd(M, fa, ro, W, sm, d_toks, 8, true, false, true, false, use_ro_wq);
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

static int run_verify(const std::string& bank, const std::string& ro_path, const std::string& t7_ckpt,
                      const std::string& prose_data, const std::string& code_data, uint64_t code_val_off) {
    printf("=== T8-DEEP18 VERIFY: BUDGET + 11-PARAM FD + WARM-START + B=8 VRAM/SPEED ===\n");
    print_t8_budget();
    FrozenAssets fa; fa.load(bank, ro_path);
    T8Readout ro; ro.load(ro_path);
    T8Model M; M.init();
    printf("[MODEL] trainable_params=%zu (%.2f M)\n", M.total_params(), double(M.total_params())/1e6);

    // 1. 11-Param Central-FD Gradcheck (smooth FP32, B=2, S=64)
    const int Bv = 2, Sv = 64, Tv = Bv * Sv;
    T8WS W; W.alloc(Tv);
    T8SeqMeta sm; sm.alloc_max(Tv, Bv); sm.upload({0, Sv}, {Sv, Sv}, Tv);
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
    CB(cublasSetMathMode(M.cub, CUBLAS_DEFAULT_MATH));
    auto eval_l = [&](bool bwd, bool freeze) -> double {
        t8_full_fwd(M, fa, &ro, W, sm, dt, 8, false, false, true, freeze, false);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_uord_kl_ce_bwd<<<Tv, 256>>>(W.logits, dg, dv, dc, dq, 16, inv_nv, 0.8f, W.d_loss, nullptr, Tv);
        for (int k = 0; k < N_MTP; ++k)
            k_ce_only_bwd<<<Tv, 256>>>(W.mtpa[k].logits, dtm[k], dvm[k], 0.1f / float(Tv - Bv*(2+k)), W.d_loss, Tv);
        double l = 0; CK(cudaMemcpy(&l, W.d_loss, 8, cudaMemcpyDeviceToHost));
        if (bwd) { M.zero_grads(); ro.zero_grads(); t8_full_bwd(M, fa, &ro, W, sm, 8, 0.0f, false, true, true, false); }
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
        {"b0.g_s3[max]", M.blk[0].g_s3, 5e-5f, 0.02},
        {"b4.wq[max]", M.blk[4].wq, 1e-3f, 0.02},
        {"b4.wg[max]", M.blk[4].wg, 2e-3f, 0.02},
        {"clm0.W[max]", M.clr_mid[0].W_cl, 5e-3f, 0.03},
        {"mu0.U[max]", M.moe_up[0].U, 5e-3f, 0.03},
        {"mu0.V[max]", M.moe_up[0].V, 5e-3f, 0.03},
        {"ml1.U[max]", M.moe_lo[1].U, 5e-3f, 0.03},
        {"ml1.alpha[max]", M.moe_lo[1].alpha, 5e-3f, 0.03},
        {"ro.P_ro[max]", &ro.P_ro, 5e-3f, 0.02},
        {"ro.W_ro[max]", &ro.W_ro, 5e-3f, 0.02},
        {"ro.b_vocab[max]", &ro.b_vocab, 5e-3f, 0.02}
    };
    int pass = 0;
    for (auto& f : fds) {
        size_t idx = argmax_g(f.p); float ga = 0, w0 = 0;
        CK(cudaMemcpy(&ga, f.p->g+idx, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&w0, f.p->w+idx, 4, cudaMemcpyDeviceToHost));
        float wp = w0+f.eps, wm = w0-f.eps;
        CK(cudaMemcpy(f.p->w+idx, &wp, 4, cudaMemcpyHostToDevice)); double lp = eval_l(false, true);
        CK(cudaMemcpy(f.p->w+idx, &wm, 4, cudaMemcpyHostToDevice)); double lm = eval_l(false, true);
        CK(cudaMemcpy(f.p->w+idx, &w0, 4, cudaMemcpyHostToDevice));
        double gf = (lp - lm) / (2.0 * f.eps);
        double rel = std::fabs(double(ga)-gf) / std::max(1e-5, std::max(std::fabs(double(ga)), std::fabs(gf)));
        bool ok = (rel < f.tol); if (ok) pass++;
        printf("  [%s] %-16s ana=%+.5e fd=%+.5e rel=%.3e\n", ok ? "PASS" : "FAIL", f.lbl, double(ga), gf, rel);
    }
    printf("[T8-FD] %d/%zu %s\n", pass, fds.size(), (pass == int(fds.size())) ? "PASS" : "FAIL");
    if (pass != int(fds.size())) return 2;

    // 2. Function-Preserving Warm-Start Check from T7
    if (!t7_ckpt.empty()) {
        CB(cublasSetMathMode(M.cub, CUBLAS_TF32_TENSOR_OP_MATH));
        M.load_from_t7_ckpt(t7_ckpt);
        ro.sync_into_fa(fa);
        T8WS W512; W512.alloc(512);
        T8SeqMeta sm512; sm512.alloc_max(512, 1);
        auto vp = eval_t8(M, fa, &ro, W512, sm512, load_val_seqs(prose_data, 654250223ULL, 4096, 512), true);
        auto vc = code_data.empty() ? vp : eval_t8(M, fa, &ro, W512, sm512, load_val_seqs(code_data, code_val_off, 4096, 512), true);
        printf("[WARM-START] CODE d2P=%.4f pq=%.4f top1=%.2f%% | PROSE d2P=%.4f pq=%.4f top1=%.2f%%\n",
               vc.dense_2p, vc.pq_hyb, vc.top1, vp.dense_2p, vp.pq_hyb, vp.top1);
        if (vc.dense_2p > 4.5) { fprintf(stderr, "FATAL: warm-start diverged (CODE d2P=%.4f > 4.5)\n", vc.dense_2p); return 4; }
    }

    // 3. Speed & VRAM Check at B=8, S=512
    {
        const int B = 8, S = 512, T = B * S;
        T8WS WB; WB.alloc(T);
        T8SeqMeta smb; smb.alloc_max(T, B);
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
            t8_full_fwd(M, fa, &ro, WB, smb, bdt, 8, true, true, true, false, true);
            CK(cudaMemset(WB.d_loss, 0, 8));
            k_uord_kl_ce_bwd<<<T, 256>>>(WB.logits, bdg, bdv, bdc, bdq, 16, invb, 0.8f, WB.d_loss, nullptr, T);
            for (int k = 0; k < N_MTP; ++k) k_ce_only_bwd<<<T, 256>>>(WB.mtpa[k].logits, bdg, bdv, 0.1f*invb, WB.d_loss, T);
            M.zero_grads(); ro.zero_grads();
            t8_full_bwd(M, fa, &ro, WB, smb, 8, 1e-4f, true, true, true, true);
            for (auto& p : M.all_p) k_adamw_vec<<<(p.n+255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, 1e-4f, 0.0f, 0.9f, 0.999f, 1.0f);
        };
        for (int i = 0; i < 2; ++i) step1();
        CK(cudaDeviceSynchronize());
        size_t fb = 0, tb = 0; cudaMemGetInfo(&fb, &tb);
        double used_gb = double(tb - fb) / 1073741824.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) step1();
        CK(cudaDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        printf("[BENCH B=8 T=4096] %.2f ms/step | %.1f tok/s | VRAM=%.2f GiB / %.2f GiB\n",
               ms, double(T)/(ms*1e-3), used_gb, double(tb)/1073741824.0);
    }
    printf("=== T8_VERIFY_PASS ===\n");
    return 0;
}

static inline bool is_new_t8_param(const std::string& nm) {
    return nm.rfind("b4.", 0) == 0 || nm.rfind("b5.", 0) == 0 || nm.rfind("b6.", 0) == 0
        || nm == "clm1.W" || nm == "clm2.W" || nm == "clm3.W"
        || nm == "clm5.W" || nm == "clm6.W" || nm == "clm7.W"
        || nm.rfind("ml1.", 0) == 0 || nm == "w_up_inj";
}

static int run_train(
    const std::string& bank, const std::string& ro_path,
    const std::string& uord_dir, const std::string& replay_dir, float replay_frac,
    const std::string& prose_data, const std::string& code_data, uint64_t code_val_off,
    const std::string& init_t7, const std::string& init_t8,
    const std::string& out_ckpt, const std::string& out_ro,
    int B, int max_steps, int eval_every, float lr_peak, float lr_min, int warmup,
    float ro_lr_mult, float old_lr_mult, bool unfreeze_ro, float kl_alpha
) {
    int n_main = count_shards(uord_dir);
    int n_rep = replay_dir.empty() ? 0 : count_shards(replay_dir);
    printf("=== T8-DEEP18 TRAIN (B=%d steps=%d lr=%.2e->%.2e old_mult=%.2f ro_mult=%.2f unfreeze_ro=%d replay=%.2f) ===\n",
           B, max_steps, lr_peak, lr_min, old_lr_mult, ro_lr_mult, int(unfreeze_ro), replay_frac);
    print_t8_budget();
    FrozenAssets fa; fa.load(bank, ro_path);
    T8Readout ro; ro.load(ro_path); ro.sync_into_fa(fa);
    T8Model M; M.init();
    if (!init_t8.empty()) { M.load_ckpt(init_t8); printf("[INIT] resumed T8 from %s\n", init_t8.c_str()); }
    else if (!init_t7.empty()) { M.load_from_t7_ckpt(init_t7); printf("[INIT] function-preserving growth from T7 %s\n", init_t7.c_str()); }
    printf("[MODEL] trainable_params=%zu (%.2f M) | main_shards=%d replay_shards=%d\n",
           M.total_params(), double(M.total_params())/1e6, n_main, n_rep);

    const int S = 512, T = B * S;
    T8WS W; W.alloc(T);
    T8SeqMeta sm; sm.alloc_max(T, B);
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
        auto vp = eval_t8(M, fa, &ro, W, sm, val_prose, true);
        double sc = vp.dense_2p;
        if (!val_code.empty()) {
            auto vc = eval_t8(M, fa, &ro, W, sm, val_code, true);
            sc = vc.dense_2p + 0.25 * vp.dense_2p;
            printf("[EVAL] t=%5ds step=%4d tok=%8llu tps=%7.1f | CODE d2P=%.4f pq=%.4f top1=%5.2f%% top5=%5.2f%% mtp=%.1f/%.1f/%.1f%% | PROSE d2P=%.4f pq=%.4f top1=%5.2f%%\n",
                   int(el), st, (unsigned long long)tok, double(tok)/std::max(0.1, el),
                   vc.dense_2p, vc.pq_hyb, vc.top1, vc.top5, vc.mtp_t1[0], vc.mtp_t1[1], vc.mtp_t1[2],
                   vp.dense_2p, vp.pq_hyb, vp.top1);
        } else {
            printf("[EVAL] t=%5ds step=%4d tok=%8llu tps=%7.1f | PROSE d2P=%.4f pq=%.4f top1=%5.2f%% top5=%5.2f%%\n",
                   int(el), st, (unsigned long long)tok, double(tok)/std::max(0.1, el), vp.dense_2p, vp.pq_hyb, vp.top1, vp.top5);
        }
        fflush(stdout); return sc;
    };

    double best_sc = do_eval(0, 0.0, 0);
    M.save_ckpt(out_ckpt); ro.save_pq_bin(out_ro, fa);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t tot_tok = 0, code_tok = 0, rep_tok = 0, rng = 0x88D182026ULL;
    double sl = 0, sc_sum = 0, sm_sum = 0; int lc = 0, log_every = std::max(100, eval_every / 5);
    for (int step = 1; step <= max_steps; ++step) {
        double u = double(splitmix64(rng) & 0xFFFFFFu) / 16777216.0;
        bool use_r = (n_rep > 0 && u < double(replay_frac));
        if (use_r) us_r.next_batch(B, S, ub); else us_m.next_batch(B, S, ub);
        int nv = 0; for (int x : ub.valid) nv += x;
        if (nv < 16) continue;
        float inv_nv = 1.0f / float(nv);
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
        if (unfreeze_ro) ro.cache_2p();
        sm.upload(ub.soff, ub.slen, T);
        t8_full_fwd(M, fa, &ro, W, sm, dt, 8, true, true, true, false, true);
        CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_mtp_loss, 0, 8));
        k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, dg, dv, dc, dq, 16, inv_nv, kl_alpha, W.d_loss, W.d_ce, T);
        for (int k = 0; k < N_MTP; ++k) if (nv_m[k] > 0)
            k_ce_only_bwd<<<T, 256>>>(W.mtpa[k].logits, dtm[k], dvm[k], 0.1f/float(nv_m[k]), W.d_mtp_loss, T);
        double hl=0, hc=0, hm=0;
        CK(cudaMemcpy(&hl, W.d_loss, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hc, W.d_ce, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hm, W.d_mtp_loss, 8, cudaMemcpyDeviceToHost));
        if (!std::isfinite(hl) || !std::isfinite(hm)) { fprintf(stderr, "FATAL: NaN at step %d\n", step); return 3; }
        M.zero_grads(); if (unfreeze_ro) ro.zero_grads();
        t8_full_bwd(M, fa, &ro, W, sm, 8, 1e-4f, true, true, unfreeze_ro, true);

        float bstep_old = 5e-4f * old_lr_mult;
        float bstep_new = 5e-4f;
        for (int m = 0; m < T8_N_UP_M; ++m)
            if (bstep_old > 0.0f) k_update_bias_bal<<<1, N_CL>>>(M.clr_up[m].d_bias, M.clr_up[m].d_hits, N_CL, T/T8_CHUNK_S, bstep_old);
        for (int m = 0; m < T8_N_MID_M; ++m) {
            if (m == 0 || m == 4) continue; // keep live blk[3] in trained identity frame 0 (no forced bias ejection)
            k_update_bias_bal<<<1, N_CL>>>(M.clr_mid[m].d_bias, M.clr_mid[m].d_hits, N_CL, T, bstep_new);
        }
        for (int b = 0; b < T8_N_MOE_UP; ++b) if (bstep_old > 0.0f) {
            k_update_bias_bal<<<1, N_2I>>>(M.moe_up[b].d_b1, M.moe_up[b].d_h1, N_2I, T/T8_CHUNK_S, bstep_old);
            k_update_bias_bal<<<1, N_2I>>>(M.moe_up[b].d_b2, M.moe_up[b].d_h2, N_2I, T/T8_CHUNK_S, bstep_old);
        }
        for (int b = 0; b < T8_N_MOE_LO; ++b) {
            float bs = (b == 0) ? bstep_old : bstep_new;
            if (bs > 0.0f) {
                k_update_bias_bal<<<1, N_2I>>>(M.moe_lo[b].d_b1, M.moe_lo[b].d_h1, N_2I, T, bs);
                k_update_bias_bal<<<1, N_2I>>>(M.moe_lo[b].d_b2, M.moe_lo[b].d_h2, N_2I, T, bs);
            }
        }
        CK(cudaMemset(W.d_gnorm, 0, 8));
        for (const auto& p : M.all_p) k_sum_sq_d<<<std::min<size_t>(64, (p.n+255)/256), 256>>>(p.g, p.n, W.d_gnorm);
        if (unfreeze_ro) {
            k_sum_sq_d<<<std::min<size_t>(64, (ro.P_ro.n+255)/256), 256>>>(ro.P_ro.g, ro.P_ro.n, W.d_gnorm);
            k_sum_sq_d<<<std::min<size_t>(64, (ro.W_ro.n+255)/256), 256>>>(ro.W_ro.g, ro.W_ro.n, W.d_gnorm);
            k_sum_sq_d<<<std::min<size_t>(64, (ro.b_vocab.n+255)/256), 256>>>(ro.b_vocab.g, ro.b_vocab.n, W.d_gnorm);
        }
        double g2 = 0; CK(cudaMemcpy(&g2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
        float gnorm = float(std::sqrt(g2));
        float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f/gnorm) : (std::isfinite(gnorm) ? 1.0f : 0.0f);
        tot_tok += uint64_t(nv); if (use_r) rep_tok += uint64_t(nv); else code_tok += uint64_t(nv);
        float prog = float(std::min(1.0, double(std::max(0, step - warmup)) / double(std::max(1, max_steps - warmup))));
        float lr = (step < warmup) ? (lr_peak * float(step) / float(std::max(1, warmup)))
                                   : (lr_min + 0.5f * (lr_peak - lr_min) * (1.0f + std::cos(3.14159265f * prog)));
        float bc1 = 1.0f - std::pow(0.9f, float(step)), bc2 = 1.0f - std::pow(0.999f, float(step));
        for (auto& p : M.all_p) {
            bool is_new = is_new_t8_param(p.nm);
            float plr = is_new ? lr : (lr * old_lr_mult);
            float wd = (p.is_mat && !(is_new && old_lr_mult < 0.5f)) ? 0.01f : 0.0f;
            k_adamw_vec<<<(p.n+255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, plr, wd, bc1, bc2, gscale);
        }
        if (unfreeze_ro) {
            float rlr = lr * ro_lr_mult;
            k_adamw_vec<<<(ro.P_ro.n+255)/256, 256>>>(ro.P_ro.w, ro.P_ro.m, ro.P_ro.v, ro.P_ro.g, ro.P_ro.n, rlr, 0.01f, bc1, bc2, gscale);
            k_adamw_vec<<<(ro.W_ro.n+255)/256, 256>>>(ro.W_ro.w, ro.W_ro.m, ro.W_ro.v, ro.W_ro.g, ro.W_ro.n, rlr, 0.01f, bc1, bc2, gscale);
            k_adamw_vec<<<(ro.b_vocab.n+255)/256, 256>>>(ro.b_vocab.w, ro.b_vocab.m, ro.b_vocab.v, ro.b_vocab.g, ro.b_vocab.n, rlr, 0.0f, bc1, bc2, gscale);
        }
        sl += hl; sc_sum += hc; sm_sum += hm; lc++;
        if (step % log_every == 0 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[TRAIN] step=%4d t=%6.1fs tok=%8llu (code=%llu rep=%llu) tps=%7.1f | loss=%.4f ce=%.4f mtp=%.4f gnorm=%.2f lr=%.2e\n",
                   step, el, (unsigned long long)tot_tok, (unsigned long long)code_tok, (unsigned long long)rep_tok,
                   double(tot_tok)/std::max(0.1, el), sl/lc, sc_sum/lc, sm_sum/lc, gnorm, lr);
            sl = 0; sc_sum = 0; sm_sum = 0; lc = 0; fflush(stdout);
        }
        if (step % eval_every == 0 || step == max_steps) {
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
    printf("=== T8_TRAIN_DONE ===\n");
    return 0;
}

static int run_eval_stdio(const std::string& bank, const std::string& ro_path, const std::string& ckpt_path) {
    FrozenAssets fa; fa.load(bank, ro_path);
    T8Readout ro; ro.load(ro_path); ro.sync_into_fa(fa);
    T8Model M; M.init(); M.load_ckpt(ckpt_path);
    const int MAX_T = 256;
    T8WS W; W.alloc(MAX_T);
    T8SeqMeta sm; sm.alloc_max(MAX_T, 1);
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
            int T_pad = ((cur_len + T8_CHUNK_S - 1) / T8_CHUNK_S) * T8_CHUNK_S;
            if (T_pad > MAX_T) break;
            std::vector<int> tk(T_pad, 0); for (int i = 0; i < cur_len; ++i) tk[i] = seq[i];
            CK(cudaMemcpy(d_toks, tk.data(), T_pad*4, cudaMemcpyHostToDevice));
            sm.upload({0}, {T_pad}, T_pad);
            t8_full_fwd(M, fa, &ro, W, sm, d_toks, 8, true, false, false, false, true);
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

} // namespace t8

int main(int argc, char** argv) {
    std::string mode = "verify";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string readout = "/mnt/nvme2tb/claude/uor-native/runs/t7-codechat/t7_codechat_readout.bin";
    std::string uord_dir = "/mnt/nvme2tb/claude/uor-native/runs/t8-deep18/uord_multilang";
    std::string replay_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/uord_250m";
    std::string prose_data = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string code_data = "/mnt/nvme2tb/claude/uor-native/runs/t8-deep18/t8_multilang.tokens.u16";
    std::string init_t7 = "", init_t8 = "", ckpt = "t8_deep18_best.bin", out_ro = "t8_deep18_readout.bin";
    uint64_t code_val_off = 12137626ULL;
    int B = 8, steps = 8000, eval_every = 1000, warmup = 200;
    float lr = 5e-4f, lr_min = 4e-5f, ro_mult = 0.25f, old_mult = 1.0f, replay_frac = 0.15f, kl_alpha = 0.80f;
    bool unfreeze_ro = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--eval-stdio") mode = "eval-stdio";
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) readout = argv[++i];
        else if (a == "--uord" && i+1<argc) uord_dir = argv[++i];
        else if (a == "--replay-uord" && i+1<argc) replay_dir = argv[++i];
        else if (a == "--replay-frac" && i+1<argc) replay_frac = float(std::atof(argv[++i]));
        else if (a == "--kl-alpha" && i+1<argc) kl_alpha = float(std::atof(argv[++i]));
        else if (a == "--data" && i+1<argc) prose_data = argv[++i];
        else if (a == "--val-code" && i+1<argc) code_data = argv[++i];
        else if (a == "--val-code-off" && i+1<argc) code_val_off = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--init-t7-ckpt" && i+1<argc) init_t7 = argv[++i];
        else if (a == "--init-ckpt" && i+1<argc) init_t8 = argv[++i];
        else if (a == "--ckpt" && i+1<argc) ckpt = argv[++i];
        else if (a == "--out-ckpt" && i+1<argc) ckpt = argv[++i];
        else if (a == "--save-readout" && i+1<argc) out_ro = argv[++i];
        else if (a == "--batch" && i+1<argc) B = std::atoi(argv[++i]);
        else if (a == "--steps" && i+1<argc) steps = std::atoi(argv[++i]);
        else if (a == "--eval-every" && i+1<argc) eval_every = std::atoi(argv[++i]);
        else if (a == "--warmup" && i+1<argc) warmup = std::atoi(argv[++i]);
        else if (a == "--lr" && i+1<argc) lr = float(std::atof(argv[++i]));
        else if (a == "--lr-min" && i+1<argc) lr_min = float(std::atof(argv[++i]));
        else if (a == "--ro-lr-mult" && i+1<argc) ro_mult = float(std::atof(argv[++i]));
        else if (a == "--old-lr-mult" && i+1<argc) old_mult = float(std::atof(argv[++i]));
        else if (a == "--unfreeze-readout") unfreeze_ro = true;
    }
    if (mode == "verify")     return t8::run_verify(bank, readout, init_t7, prose_data, code_data, code_val_off);
    if (mode == "train")      return t8::run_train(bank, readout, uord_dir, replay_dir, replay_frac,
                                                     prose_data, code_data, code_val_off,
                                                     init_t7, init_t8, ckpt, out_ro,
                                                     B, steps, eval_every, lr, lr_min, warmup,
                                                     ro_mult, old_mult, unfreeze_ro, kl_alpha);
    if (mode == "eval-stdio") return t8::run_eval_stdio(bank, readout, ckpt);
    fprintf(stderr, "unknown --mode %s\n", mode.c_str());
    return 1;
}
