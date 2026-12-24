// TG1-B: Pure-Integer .uorlh2 Exporter + Exact Bit-Identical GPU/CPU Evaluator
// Zero Python (Law 8). Zero floating-point ops inside forward step!
// Guarantees exact integer parity: CUDA GPU == Host CPU == WASM SIMD128.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_tg1_export_pack.cu -lcublas -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/uor_tg1_export_pack

#define TG1_AS_LIB
#include "uor_tg1_uorlh_v2.cu"
#undef TG1_AS_LIB

#include <array>
#include <cinttypes>
#include <iomanip>
#include <sstream>

namespace tg1b {

using namespace tg1;

static constexpr uint32_t MAGIC_UORLH2 = 0x32484C55u; // "ULH2"
static constexpr uint32_t VER_UORLH2 = 1u;

static constexpr int Q12 = 4096;
static constexpr int Q15 = 32768;
static constexpr int Q15_UNIT = 32767;
static constexpr int S3_EPS_Q24 = 167772;    // 1e-2 * 2^24
static constexpr int64_t V11_EPS_Q24 = 1678; // 1e-4 * 2^24
static constexpr int64_t RMS_EPS_Q24 = 168;  // 1e-5 * 2^24
static constexpr int64_t C_2I_A = 8192;      // 0.5 * 2^14
static constexpr int64_t C_2I_B = 13255;     // (phi/2) * 2^14
static constexpr int64_t MAX_SP_Q12 = 524288LL; // 128.0 in Q12 (prevents sp^2 overflow)
static constexpr int64_t MAX_ST_Q12 = 1048576LL; // 256.0 in Q12

// Deterministic FNV-1a 64-bit
static uint64_t fnv1a_bytes(const void* data, size_t n, uint64_t h = 14695981039346656037ULL) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}
__host__ __device__ static inline uint64_t fnv1a_u32_step(uint64_t h, uint32_t v) {
    for (int k = 0; k < 4; ++k) {
        h ^= uint64_t((v >> (k * 8)) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return h;
}

// Deterministic exact floor integer sqrt (zero float, identical GPU/CPU/WASM)
__host__ __device__ static inline uint64_t isqrt64(uint64_t n) {
    if (n <= 1ULL) return n;
    uint64_t bit = 1ULL << 62;
    while (bit > n) bit >>= 2;
    uint64_t res = 0ULL;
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

__host__ __device__ static inline int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
__host__ __device__ static inline int clz64(uint64_t x) {
    if (x == 0ULL) return 64;
#ifdef __CUDA_ARCH__
    return __clzll(static_cast<unsigned long long>(x));
#else
    return __builtin_clzll(static_cast<unsigned long long>(x));
#endif
}
__host__ __device__ static inline int64_t shl_or_asr_i64(int64_t v, int s) {
    // Positive s: arithmetic right shift; negative s: left shift
    if (s == 0) return v;
    if (s > 0) return (s >= 63) ? (v < 0 ? -1LL : 0LL) : (v >> s);
    int ls = -s;
    return (ls >= 63) ? 0LL : (v << ls);
}
__host__ __device__ static inline int16_t sig_lut_q12(const int16_t* lut, int32_t x_q12) {
    int32_t idx = (x_q12 + 32768) >> 8;
    if (idx < 0) idx = 0;
    if (idx > 255) idx = 255;
    return lut[idx];
}

// -----------------------------------------------------------------------------
// .uorlh2 Binary Header (256 bytes, all little-endian integers)
// -----------------------------------------------------------------------------
struct HeaderULH2 {
    uint32_t magic;
    uint32_t version;
    uint32_t d_model;
    uint32_t vocab_32k;
    uint32_t ro_dim;
    uint32_t pq_b;
    uint32_t pq_k;
    uint32_t pq_m;
    uint32_t r_attn;
    uint32_t h_s3;
    uint32_t hd;
    uint32_t s_inter;
    uint32_t n_phys_blk;
    uint32_t n_up_m;
    uint32_t chunk_s;
    uint32_t s3_win;
    uint32_t n_cl;
    uint32_t n_moe_b;
    uint32_t n_2i;
    uint32_t r_pk;
    uint32_t r_e;
    uint32_t k_moe;
    uint32_t n_mtp;
    uint32_t mtp_r;
    uint32_t l_max;
    uint32_t act_planes; // 3 = INT4 [-7..7], 4 = INT5 [-15..15]
    uint32_t act_rms_mult; // 3 for INT4, 5 for INT5
    uint32_t flags;      // bit0=use_2i2i, bit1=use_rotor, bit2=use_cl06_dyn, bit3=use_mtp
    // Shifts (int8 packed into uint32 fields for clean alignment)
    int8_t sh_emb, sh_p_ro, sh_w_ro, sh_pq_cent;
    int8_t sh_blk_w[N_PHYS_BLK][7]; // wq, wk, wv, wo, wg, wu, wd
    int8_t sh_cl_w[N_UP_M];
    int8_t sh_moe_P[N_MOE_B], sh_moe_K1[N_MOE_B], sh_moe_K2[N_MOE_B];
    int8_t sh_moe_U[N_MOE_B], sh_moe_V[N_MOE_B], sh_moe_alpha[N_MOE_B];
    int8_t sh_mtp_A[N_MTP], sh_mtp_B[N_MTP];
    uint8_t pad0[3];
    // Offsets into file (64-bit)
    uint64_t off_tables;      // 2I tables + Cl06 + sigmoid LUT
    uint64_t off_emb_2p;
    uint64_t off_readout;
    uint64_t off_blocks;
    uint64_t off_cl_rtrs;
    uint64_t off_moes;
    uint64_t off_mtps;
    uint64_t off_misc;
    uint64_t total_bytes;
    uint64_t fnv_2i;
    uint64_t fnv_cl06;
    uint64_t fnv_sig_lut;
    uint32_t pq_bvocab_shift; // Q shift used when mapping b_vocab_q10 into PQ Stage-1
    uint32_t reserved[3];
};

// Pure byte-size helpers (exact match to TG1-A print_exact_budget)
static inline size_t row_1p_bytes(int cols) { return size_t(cols / 4 + 2); }
static inline size_t mat_1p_bytes(int rows, int cols) { return size_t(rows) * row_1p_bytes(cols); }
static inline size_t row_2p_bytes(int cols) { return size_t(cols / 2 + 2); }
static inline size_t mat_2p_bytes(int rows, int cols) { return size_t(rows) * row_2p_bytes(cols); }

static inline size_t tables_section_bytes() {
    return 120*4 + 120*4 + 30*4 + 120*120 + 64*8 + 64*8 + 64 + 256*2;
}
static inline size_t readout_section_bytes() {
    return mat_2p_bytes(RO_DIM, D) + mat_2p_bytes(V32, RO_DIM) +
           size_t(V32) * 64ULL +
           size_t(PQ_B) * PQ_K * PQ_SUB + size_t(PQ_B) * 2ULL +
           size_t(D) * 2ULL + size_t(V32) * 2ULL;
}
static inline size_t one_block_bytes() {
    return 3ULL * mat_1p_bytes(R_ATTN, D) + mat_1p_bytes(D, R_ATTN) +
           2ULL * mat_1p_bytes(S_INTER, D) + mat_1p_bytes(D, S_INTER) +
           (2ULL * D + H_S3 * 9ULL + H_S3 * 4ULL + H_S3 + H_S3) * 2ULL;
}
static inline size_t one_cl_rtr_bytes() {
    return mat_1p_bytes(N_CL, D) + size_t(N_CL) * 2ULL;
}
static inline size_t one_moe_bytes() {
    return mat_1p_bytes(R_PK, D) + 2ULL * mat_1p_bytes(N_2I, R_PK2) +
           2ULL * mat_1p_bytes(N_2I * R_E, D) + size_t(NE_2I2I) * (R_E + 2) +
           (2ULL * D + 2ULL * N_2I) * 2ULL;
}
static inline size_t one_mtp_bytes() {
    return mat_1p_bytes(MTP_R, D) + mat_1p_bytes(D, MTP_R) + size_t(D) * 2ULL;
}
static inline size_t misc_section_bytes() {
    return 4ULL * size_t(D) * 2ULL;
}

// -----------------------------------------------------------------------------
// Quantization Helpers (Host Exporter)
// -----------------------------------------------------------------------------
static int8_t choose_shift_for_max(double max_val) {
    if (max_val <= 1e-18) return 0;
    // Want max_val * 2^(15 - sh) <= 65000.0
    int sh = int(std::ceil(std::log2(max_val / 65000.0) + 15.0));
    if (sh < -16) sh = -16;
    if (sh > 16) sh = 16;
    return int8_t(sh);
}
static inline uint16_t encode_scale_u16(double val, int8_t sh) {
    double s = val * std::ldexp(1.0, 15 - int(sh));
    if (s < 0.0) s = 0.0;
    if (s > 65535.0) s = 65535.0;
    return uint16_t(std::llround(s));
}
static inline int16_t encode_q12(double v) {
    return int16_t(clamp_i64(std::llround(v * double(Q12)), -32767, 32767));
}
static inline int16_t encode_q15(double v) {
    return int16_t(clamp_i64(std::llround(v * double(Q15)), -32767, 32767));
}

// Exact match to k_quant_1p_rows_deq in uor_tg1_uorlh_v2.cu
static int8_t pack_1p_mat(const std::vector<float>& W, int rows, int cols, std::vector<uint8_t>& out) {
    int bp = cols / 8;
    std::vector<double> rsc(rows, 0.0);
    std::vector<std::vector<int8_t>> tq(rows, std::vector<int8_t>(cols, 0));
    double mx_sc = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* wr = W.data() + size_t(r) * cols;
        double a = 0.0;
        for (int c = 0; c < cols; ++c) a += std::fabs(double(wr[c]));
        double gamma = a / double(cols);
        double inv_g = (gamma > 1e-12) ? (1.0 / gamma) : 0.0;
        double num = 0.0, den = 0.0;
        for (int c = 0; c < cols; ++c) {
            double v = double(wr[c]) * inv_g;
            int8_t q = (v > 0.5) ? 1 : ((v < -0.5) ? -1 : 0);
            tq[r][c] = q;
            num += double(q) * double(wr[c]);
            den += double(q) * double(q);
        }
        double sc = (den > 0.0) ? (num / den) : 0.0;
        rsc[r] = sc;
        if (sc > mx_sc) mx_sc = sc;
    }
    int8_t sh = choose_shift_for_max(mx_sc);
    out.assign(mat_1p_bytes(rows, cols), 0);
    size_t rstride = row_1p_bytes(cols);
    for (int r = 0; r < rows; ++r) {
        uint8_t* dst = out.data() + size_t(r) * rstride;
        for (int c = 0; c < cols; ++c) {
            int8_t q = tq[r][c];
            if (q > 0) dst[c >> 3] |= uint8_t(1u << (c & 7));
            else if (q < 0) dst[bp + (c >> 3)] |= uint8_t(1u << (c & 7));
        }
        uint16_t su = encode_scale_u16(rsc[r], sh);
        std::memcpy(dst + 2 * bp, &su, 2);
    }
    return sh;
}

// Exact match to k_quant_2p_rows_deq in uor_tg1_uorlh_v2.cu
// Stored scale encodes (sc2 / 2.0) so integer dot = (2*dot1 + dot2) * row_scale_u16 * 2^(sh - 15)
static int8_t pack_2p_mat(const std::vector<float>& W, int rows, int cols, std::vector<uint8_t>& out) {
    int bp = cols / 8;
    std::vector<double> rsc(rows, 0.0);
    std::vector<std::vector<int8_t>> t1a(rows, std::vector<int8_t>(cols, 0));
    std::vector<std::vector<int8_t>> t2a(rows, std::vector<int8_t>(cols, 0));
    double mx_sc = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* wr = W.data() + size_t(r) * cols;
        double a = 0.0;
        for (int c = 0; c < cols; ++c) a += std::fabs(double(wr[c]));
        double gamma = a / double(cols);
        double inv_g = (gamma > 1e-12) ? (1.0 / gamma) : 0.0;
        double n1 = 0.0, d1 = 0.0;
        for (int c = 0; c < cols; ++c) {
            double v = double(wr[c]) * inv_g;
            int8_t t1 = (v > 0.5) ? 1 : ((v < -0.5) ? -1 : 0);
            t1a[r][c] = t1;
            n1 += double(t1) * double(wr[c]);
            d1 += double(t1) * double(t1);
        }
        double sc1 = (d1 > 0.0) ? (n1 / d1) : 0.0;
        double th2 = 0.25 * std::fabs(sc1), n2 = 0.0, d2 = 0.0;
        for (int c = 0; c < cols; ++c) {
            double res = double(wr[c]) - sc1 * double(t1a[r][c]);
            int8_t t2 = (res > th2) ? 1 : ((res < -th2) ? -1 : 0);
            t2a[r][c] = t2;
            double q = double(t1a[r][c]) + 0.5 * double(t2);
            n2 += q * double(wr[c]);
            d2 += q * q;
        }
        double sc2 = (d2 > 0.0) ? (n2 / d2) : 0.0;
        double half_sc2 = sc2 * 0.5;
        rsc[r] = half_sc2;
        if (half_sc2 > mx_sc) mx_sc = half_sc2;
    }
    int8_t sh = choose_shift_for_max(mx_sc);
    out.assign(mat_2p_bytes(rows, cols), 0);
    size_t rstride = row_2p_bytes(cols);
    for (int r = 0; r < rows; ++r) {
        uint8_t* dst = out.data() + size_t(r) * rstride;
        for (int c = 0; c < cols; ++c) {
            int8_t t1 = t1a[r][c], t2 = t2a[r][c];
            if (t1 > 0) dst[c >> 3] |= uint8_t(1u << (c & 7));
            else if (t1 < 0) dst[bp + (c >> 3)] |= uint8_t(1u << (c & 7));
            if (t2 > 0) dst[2 * bp + (c >> 3)] |= uint8_t(1u << (c & 7));
            else if (t2 < 0) dst[3 * bp + (c >> 3)] |= uint8_t(1u << (c & 7));
        }
        uint16_t su = encode_scale_u16(rsc[r], sh);
        std::memcpy(dst + 4 * bp, &su, 2);
    }
    return sh;
}

static int8_t pack_alpha_i8(const std::vector<float>& al, int n_exp, int rank, std::vector<uint8_t>& out) {
    double mx_sc = 0.0;
    std::vector<double> rsc(n_exp, 0.0);
    for (int e = 0; e < n_exp; ++e) {
        double m = 0.0;
        for (int r = 0; r < rank; ++r) m = std::max(m, std::fabs(double(al[size_t(e) * rank + r])));
        double sc = m / 127.0;
        rsc[e] = sc;
        mx_sc = std::max(mx_sc, sc);
    }
    int8_t sh = choose_shift_for_max(mx_sc);
    out.assign(size_t(n_exp) * (rank + 2), 0);
    for (int e = 0; e < n_exp; ++e) {
        uint8_t* dst = out.data() + size_t(e) * (rank + 2);
        double inv = (rsc[e] > 1e-12) ? (1.0 / rsc[e]) : 0.0;
        for (int r = 0; r < rank; ++r) {
            int q = int(clamp_i64(std::llround(double(al[size_t(e) * rank + r]) * inv), -127, 127));
            dst[r] = uint8_t(int8_t(q));
        }
        uint16_t su = encode_scale_u16(rsc[e], sh);
        std::memcpy(dst + rank, &su, 2);
    }
    return sh;
}

static std::vector<float> pull_param(const ParamT* p) {
    std::vector<float> h(p->n);
    CK(cudaMemcpy(h.data(), p->w, p->n * 4, cudaMemcpyDeviceToHost));
    return h;
}

// -----------------------------------------------------------------------------
// In-Memory Loaded .uorlh2 Package (for both CPU ref & GPU upload)
// -----------------------------------------------------------------------------
struct PackedModel {
    HeaderULH2 hdr{};
    std::vector<uint8_t> buf;
    // Direct pointers into buf
    const int8_t* za_2i = nullptr;      // [120][4]
    const int8_t* zb_2i = nullptr;      // [120][4]
    const uint8_t* coset_2i = nullptr;  // [30][4]
    const uint8_t* rel_2i = nullptr;    // [120][120]
    const uint8_t* cl_perm = nullptr;   // [64][8]
    const int8_t* cl_sign = nullptr;    // [64][8]
    const uint8_t* cl_inv = nullptr;    // [64]
    const int16_t* sig_lut = nullptr;   // [256]

    const uint8_t* emb_2p = nullptr;
    const uint8_t* p_ro_2p = nullptr;
    const uint8_t* w_ro_2p = nullptr;
    const uint8_t* pq_codes = nullptr;   // [2048][64][16]
    const int8_t* pq_cent = nullptr;     // [128][16][4]
    const uint16_t* pq_cent_sc = nullptr;// [128]
    const int16_t* hbar_q12 = nullptr;   // [2048]
    const int16_t* bvocab_q12 = nullptr; // [32768] (stored as int16 Q10; see pq_bvocab_shift)

    struct BlkPtrs {
        const uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd;
        const int16_t *ln1, *ln2, *c_eff, *qs, *kura_k, *gamma_v11f;
    } blk[N_PHYS_BLK];

    struct ClPtrs {
        const uint8_t* W_cl;
        const int16_t* bias;
    } clr[N_UP_M];

    struct MoePtrs {
        const int16_t* ln;
        const uint8_t *P, *K1, *K2, *U, *V, *alpha;
        const int16_t *gate_sc, *b1, *b2;
    } moe[N_MOE_B];

    struct MtpPtrs {
        const uint8_t *A, *B;
        const int16_t* sc;
    } mtp[N_MTP];

    const int16_t *w_up_inj, *ln_out, *sc_out, *b_out;

    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("cannot open .uorlh2: " + path);
        size_t sz = size_t(ifs.tellg());
        ifs.seekg(0);
        buf.resize(sz);
        ifs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(sz));
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        if (hdr.magic != MAGIC_UORLH2 || hdr.version != VER_UORLH2)
            throw std::runtime_error("bad .uorlh2 magic/version");
        if (hdr.total_bytes != sz)
            throw std::runtime_error("truncated .uorlh2");

        const uint8_t* p = buf.data() + hdr.off_tables;
        za_2i = reinterpret_cast<const int8_t*>(p); p += 120 * 4;
        zb_2i = reinterpret_cast<const int8_t*>(p); p += 120 * 4;
        coset_2i = p; p += 30 * 4;
        rel_2i = p; p += 120 * 120;
        cl_perm = p; p += 64 * 8;
        cl_sign = reinterpret_cast<const int8_t*>(p); p += 64 * 8;
        cl_inv = p; p += 64;
        sig_lut = reinterpret_cast<const int16_t*>(p); p += 256 * 2;

        emb_2p = buf.data() + hdr.off_emb_2p;

        p = buf.data() + hdr.off_readout;
        p_ro_2p = p; p += mat_2p_bytes(RO_DIM, D);
        w_ro_2p = p; p += mat_2p_bytes(V32, RO_DIM);
        pq_codes = p; p += size_t(V32) * 64ULL;
        pq_cent = reinterpret_cast<const int8_t*>(p); p += size_t(PQ_B) * PQ_K * PQ_SUB;
        pq_cent_sc = reinterpret_cast<const uint16_t*>(p); p += size_t(PQ_B) * 2ULL;
        hbar_q12 = reinterpret_cast<const int16_t*>(p); p += size_t(D) * 2ULL;
        bvocab_q12 = reinterpret_cast<const int16_t*>(p); p += size_t(V32) * 2ULL;

        p = buf.data() + hdr.off_blocks;
        for (int b = 0; b < N_PHYS_BLK; ++b) {
            blk[b].wq = p; p += mat_1p_bytes(R_ATTN, D);
            blk[b].wk = p; p += mat_1p_bytes(R_ATTN, D);
            blk[b].wv = p; p += mat_1p_bytes(R_ATTN, D);
            blk[b].wo = p; p += mat_1p_bytes(D, R_ATTN);
            blk[b].wg = p; p += mat_1p_bytes(S_INTER, D);
            blk[b].wu = p; p += mat_1p_bytes(S_INTER, D);
            blk[b].wd = p; p += mat_1p_bytes(D, S_INTER);
            blk[b].ln1 = reinterpret_cast<const int16_t*>(p); p += D * 2;
            blk[b].ln2 = reinterpret_cast<const int16_t*>(p); p += D * 2;
            blk[b].c_eff = reinterpret_cast<const int16_t*>(p); p += H_S3 * 9 * 2;
            blk[b].qs = reinterpret_cast<const int16_t*>(p); p += H_S3 * 4 * 2;
            blk[b].kura_k = reinterpret_cast<const int16_t*>(p); p += H_S3 * 2;
            blk[b].gamma_v11f = reinterpret_cast<const int16_t*>(p); p += H_S3 * 2;
        }
        p = buf.data() + hdr.off_cl_rtrs;
        for (int m = 0; m < N_UP_M; ++m) {
            clr[m].W_cl = p; p += mat_1p_bytes(N_CL, D);
            clr[m].bias = reinterpret_cast<const int16_t*>(p); p += N_CL * 2;
        }
        p = buf.data() + hdr.off_moes;
        for (int b = 0; b < N_MOE_B; ++b) {
            moe[b].ln = reinterpret_cast<const int16_t*>(p); p += D * 2;
            moe[b].P = p; p += mat_1p_bytes(R_PK, D);
            moe[b].K1 = p; p += mat_1p_bytes(N_2I, R_PK2);
            moe[b].K2 = p; p += mat_1p_bytes(N_2I, R_PK2);
            moe[b].U = p; p += mat_1p_bytes(N_2I * R_E, D);
            moe[b].V = p; p += mat_1p_bytes(N_2I * R_E, D);
            moe[b].alpha = p; p += size_t(NE_2I2I) * (R_E + 2);
            moe[b].gate_sc = reinterpret_cast<const int16_t*>(p); p += D * 2;
            moe[b].b1 = reinterpret_cast<const int16_t*>(p); p += N_2I * 2;
            moe[b].b2 = reinterpret_cast<const int16_t*>(p); p += N_2I * 2;
        }
        p = buf.data() + hdr.off_mtps;
        for (int k = 0; k < N_MTP; ++k) {
            mtp[k].A = p; p += mat_1p_bytes(MTP_R, D);
            mtp[k].B = p; p += mat_1p_bytes(D, MTP_R);
            mtp[k].sc = reinterpret_cast<const int16_t*>(p); p += D * 2;
        }
        p = buf.data() + hdr.off_misc;
        w_up_inj = reinterpret_cast<const int16_t*>(p); p += D * 2;
        ln_out = reinterpret_cast<const int16_t*>(p); p += D * 2;
        sc_out = reinterpret_cast<const int16_t*>(p); p += D * 2;
        b_out = reinterpret_cast<const int16_t*>(p); p += D * 2;
    }
};

// -----------------------------------------------------------------------------
// Exporter (--export)
// -----------------------------------------------------------------------------
static int run_export(const std::string& bank_path, const std::string& ro_path,
                      const std::string& ckpt_path, const std::string& out_path,
                      int act_planes, int act_rms_mult) {
    printf("=== TG1-B PURE-INTEGER .uorlh2 EXPORTER (act_planes=%d, rms_mult=%d) ===\n", act_planes, act_rms_mult);
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init(); M.load_ckpt(ckpt_path);

    // Build exact tables directly from files/math
    int8_t za[120][4], zb[120][4]; uint8_t coset[30][4], rel[120][120];
    {
        std::ifstream ifs("/mnt/nvme2tb/claude/uor-native/runs/p7-l1c-qat-5gb/s3_2i_tables.bin", std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open s3_2i_tables.bin");
        ifs.read(reinterpret_cast<char*>(za), sizeof(za));
        ifs.read(reinterpret_cast<char*>(zb), sizeof(zb));
        ifs.read(reinterpret_cast<char*>(coset), sizeof(coset));
        ifs.read(reinterpret_cast<char*>(rel), sizeof(rel));
    }
    auto cl = build_cl06();
    int16_t sig_lut[256];
    for (int i = 0; i < 256; ++i) {
        double x = -8.0 + (double(i) / 16.0);
        double s = 1.0 / (1.0 + std::exp(-x));
        sig_lut[i] = int16_t(clamp_i64(std::llround(s * double(Q12)), 0, Q12));
    }

    // Load raw fp16 emb and raw tg0a3 readout
    std::vector<float> h_emb_f(size_t(V32) * D);
    {
        std::ifstream bfs(bank_path, std::ios::binary);
        HeaderTG2N bh{}; bfs.read(reinterpret_cast<char*>(&bh), sizeof(bh));
        bfs.seekg(int64_t(bh.emb_offset));
        std::vector<__half> he(size_t(V32) * D);
        bfs.read(reinterpret_cast<char*>(he.data()), std::streamsize(he.size() * 2));
        for (size_t i = 0; i < he.size(); ++i) h_emb_f[i] = __half2float(he[i]);
    }
    std::vector<float> hb(D), bv(V32), P_ro(size_t(RO_DIM) * D), W_ro(size_t(V32) * RO_DIM), cent(size_t(PQ_B) * PQ_K * PQ_SUB);
    std::vector<uint8_t> codes_raw(size_t(V32) * PQ_B);
    {
        std::ifstream rfs(ro_path, std::ios::binary);
        int32_t rh[6]; rfs.read(reinterpret_cast<char*>(rh), sizeof(rh));
        rfs.read(reinterpret_cast<char*>(hb.data()), std::streamsize(hb.size() * 4));
        rfs.read(reinterpret_cast<char*>(bv.data()), std::streamsize(bv.size() * 4));
        rfs.read(reinterpret_cast<char*>(P_ro.data()), std::streamsize(P_ro.size() * 4));
        rfs.read(reinterpret_cast<char*>(W_ro.data()), std::streamsize(W_ro.size() * 4));
        rfs.read(reinterpret_cast<char*>(codes_raw.data()), std::streamsize(codes_raw.size()));
        rfs.read(reinterpret_cast<char*>(cent.data()), std::streamsize(cent.size() * 4));
    }

    // Check b_vocab range
    double bv_max = 0.0;
    for (float x : bv) bv_max = std::max(bv_max, std::fabs(double(x)));
    uint32_t bv_shift = 10; // Q10 supports [-32, +32)
    if (bv_max >= 31.0) bv_shift = 8;
    if (bv_max >= 127.0) bv_shift = 6;
    printf("  b_vocab max_abs=%.4f -> using Q%u int16\n", bv_max, bv_shift);

    // Transpose PQ codes into [2048 tiles][64 b_pairs][16 lanes]
    std::vector<uint8_t> pq_packed(size_t(V32) * 64ULL, 0);
    for (int tile = 0; tile < V32 / 16; ++tile) {
        for (int bp = 0; bp < 64; ++bp) {
            for (int lane = 0; lane < 16; ++lane) {
                int v = tile * 16 + lane;
                uint8_t c0 = codes_raw[size_t(v) * PQ_B + (2 * bp + 0)] & 0x0Fu;
                uint8_t c1 = codes_raw[size_t(v) * PQ_B + (2 * bp + 1)] & 0x0Fu;
                pq_packed[(size_t(tile) * 64 + bp) * 16 + lane] = uint8_t(c0 | (c1 << 4));
            }
        }
    }
    // Quantize PQ centroids per sub-block to INT8 + uint16 scale
    std::vector<int8_t> cent_i8(size_t(PQ_B) * PQ_K * PQ_SUB, 0);
    std::vector<double> cent_sc_d(PQ_B, 0.0);
    double mx_csc = 0.0;
    for (int b = 0; b < PQ_B; ++b) {
        double m = 0.0;
        for (int i = 0; i < PQ_K * PQ_SUB; ++i)
            m = std::max(m, std::fabs(double(cent[size_t(b) * PQ_K * PQ_SUB + i])));
        double sc = (m > 1e-12) ? (m / 127.0) : 0.0;
        cent_sc_d[b] = sc;
        mx_csc = std::max(mx_csc, sc);
        double inv = (sc > 0.0) ? (1.0 / sc) : 0.0;
        for (int i = 0; i < PQ_K * PQ_SUB; ++i) {
            int q = int(clamp_i64(std::llround(double(cent[size_t(b) * PQ_K * PQ_SUB + i]) * inv), -127, 127));
            cent_i8[size_t(b) * PQ_K * PQ_SUB + i] = int8_t(q);
        }
    }
    int8_t sh_pq_cent = choose_shift_for_max(mx_csc);
    std::vector<uint16_t> cent_sc_u16(PQ_B, 0);
    for (int b = 0; b < PQ_B; ++b) cent_sc_u16[b] = encode_scale_u16(cent_sc_d[b], sh_pq_cent);

    // Precompute SU(2) chi_0..chi_8 exact on host
    const double phi = 1.6180339887498948482;
    const double zspec[9] = {2.0, phi, 1.0, phi - 1.0, 0.0, 1.0 - phi, -1.0, -phi, -2.0};
    double chi[9][9];
    for (int m = 0; m < 9; ++m) {
        double z = zspec[m], c0 = 1.0, c1 = z;
        chi[0][m] = c0; chi[1][m] = c1;
        for (int l = 2; l < 9; ++l) { double c2 = z * c1 - c0; chi[l][m] = c2; c0 = c1; c1 = c2; }
    }

    HeaderULH2 hdr{};
    hdr.magic = MAGIC_UORLH2;
    hdr.version = VER_UORLH2;
    hdr.d_model = D; hdr.vocab_32k = V32; hdr.ro_dim = RO_DIM;
    hdr.pq_b = PQ_B; hdr.pq_k = PQ_K; hdr.pq_m = PQ_M;
    hdr.r_attn = R_ATTN; hdr.h_s3 = H_S3; hdr.hd = HD; hdr.s_inter = S_INTER;
    hdr.n_phys_blk = N_PHYS_BLK; hdr.n_up_m = N_UP_M; hdr.chunk_s = CHUNK_S; hdr.s3_win = S3_WIN;
    hdr.n_cl = N_CL; hdr.n_moe_b = N_MOE_B; hdr.n_2i = N_2I; hdr.r_pk = R_PK; hdr.r_e = R_E; hdr.k_moe = K_MOE;
    hdr.n_mtp = N_MTP; hdr.mtp_r = MTP_R; hdr.l_max = 8;
    hdr.act_planes = uint32_t(act_planes);
    hdr.act_rms_mult = uint32_t(act_rms_mult);
    hdr.flags = 0x0Fu;
    hdr.pq_bvocab_shift = bv_shift;
    hdr.sh_pq_cent = sh_pq_cent;

    uint64_t off = sizeof(HeaderULH2);
    hdr.off_tables = off; off += tables_section_bytes();
    hdr.off_emb_2p = off; off += mat_2p_bytes(V32, D);
    hdr.off_readout = off; off += readout_section_bytes();
    hdr.off_blocks = off; off += N_PHYS_BLK * one_block_bytes();
    hdr.off_cl_rtrs = off; off += N_UP_M * one_cl_rtr_bytes();
    hdr.off_moes = off; off += N_MOE_B * one_moe_bytes();
    hdr.off_mtps = off; off += N_MTP * one_mtp_bytes();
    hdr.off_misc = off; off += misc_section_bytes();
    hdr.total_bytes = off;

    // Checksums
    uint64_t h2i = fnv1a_bytes(za, sizeof(za));
    h2i = fnv1a_bytes(zb, sizeof(zb), h2i);
    h2i = fnv1a_bytes(coset, sizeof(coset), h2i);
    h2i = fnv1a_bytes(rel, sizeof(rel), h2i);
    hdr.fnv_2i = h2i;
    uint64_t hcl = fnv1a_bytes(cl.perm, sizeof(cl.perm));
    hcl = fnv1a_bytes(cl.sign, sizeof(cl.sign), hcl);
    hcl = fnv1a_bytes(cl.inv, sizeof(cl.inv), hcl);
    hdr.fnv_cl06 = hcl;
    hdr.fnv_sig_lut = fnv1a_bytes(sig_lut, sizeof(sig_lut));

    std::vector<uint8_t> tmp;
    std::vector<uint8_t> emb_packed, p_ro_packed, w_ro_packed;
    printf("  packing emb_2p (32768x2048)...\n"); fflush(stdout);
    hdr.sh_emb = pack_2p_mat(h_emb_f, V32, D, emb_packed);
    printf("  packing readout P_ro/W_ro...\n"); fflush(stdout);
    hdr.sh_p_ro = pack_2p_mat(P_ro, RO_DIM, D, p_ro_packed);
    hdr.sh_w_ro = pack_2p_mat(W_ro, V32, RO_DIM, w_ro_packed);

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot open output: " + out_path);
    auto wr = [&](const void* d, size_t n) { ofs.write(reinterpret_cast<const char*>(d), std::streamsize(n)); };
    auto wr_q12_vec = [&](const std::vector<float>& v) {
        std::vector<int16_t> q(v.size());
        for (size_t i = 0; i < v.size(); ++i) q[i] = encode_q12(v[i]);
        wr(q.data(), q.size() * 2);
    };

    // Write placeholder header, fill shifts while streaming sections, rewrite header at end
    wr(&hdr, sizeof(hdr));
    // Tables
    wr(za, sizeof(za)); wr(zb, sizeof(zb)); wr(coset, sizeof(coset)); wr(rel, sizeof(rel));
    wr(cl.perm, sizeof(cl.perm)); wr(cl.sign, sizeof(cl.sign)); wr(cl.inv, sizeof(cl.inv));
    wr(sig_lut, sizeof(sig_lut));
    // Emb 2P
    wr(emb_packed.data(), emb_packed.size());
    // Readout
    wr(p_ro_packed.data(), p_ro_packed.size());
    wr(w_ro_packed.data(), w_ro_packed.size());
    wr(pq_packed.data(), pq_packed.size());
    wr(cent_i8.data(), cent_i8.size());
    wr(cent_sc_u16.data(), cent_sc_u16.size() * 2);
    wr_q12_vec(hb);
    {
        std::vector<int16_t> bq(V32);
        double mul = std::ldexp(1.0, int(bv_shift));
        for (int v = 0; v < V32; ++v) bq[v] = int16_t(clamp_i64(std::llround(double(bv[v]) * mul), -32767, 32767));
        wr(bq.data(), bq.size() * 2);
    }
    // 5 Physical blocks
    for (int b = 0; b < N_PHYS_BLK; ++b) {
        ParamT* ms[7] = {M.blk[b].wq, M.blk[b].wk, M.blk[b].wv, M.blk[b].wo, M.blk[b].wg, M.blk[b].wu, M.blk[b].wd};
        for (int j = 0; j < 7; ++j) {
            hdr.sh_blk_w[b][j] = pack_1p_mat(pull_param(ms[j]), ms[j]->rows, ms[j]->cols, tmp);
            wr(tmp.data(), tmp.size());
        }
        wr_q12_vec(pull_param(M.blk[b].ln1));
        wr_q12_vec(pull_param(M.blk[b].ln2));
        auto gs = pull_param(M.blk[b].g_s3);
        std::vector<int16_t> c_eff_q12(H_S3 * 9);
        for (int h = 0; h < H_S3; ++h)
            for (int m = 0; m < 9; ++m) {
                double s = 0.0;
                for (int l = 0; l <= 8; ++l) s += double(gs[h * 9 + l]) * chi[l][m];
                c_eff_q12[h * 9 + m] = encode_q12(s);
            }
        wr(c_eff_q12.data(), c_eff_q12.size() * 2);
        auto om = pull_param(M.blk[b].omega);
        std::vector<int16_t> qs_q15(H_S3 * 4);
        for (int h = 0; h < H_S3; ++h) {
            double ox = om[h*3+0], oy = om[h*3+1], oz = om[h*3+2];
            double inv = 1.0 / std::sqrt(1.0 + ox*ox + oy*oy + oz*oz);
            qs_q15[h*4+0] = int16_t(clamp_i64(std::llround(inv * 32767.0), -32767, 32767));
            qs_q15[h*4+1] = int16_t(clamp_i64(std::llround(ox * inv * 32767.0), -32767, 32767));
            qs_q15[h*4+2] = int16_t(clamp_i64(std::llround(oy * inv * 32767.0), -32767, 32767));
            qs_q15[h*4+3] = int16_t(clamp_i64(std::llround(oz * inv * 32767.0), -32767, 32767));
        }
        wr(qs_q15.data(), qs_q15.size() * 2);
        auto kk = pull_param(M.blk[b].kura_k);
        std::vector<int16_t> kk_q15(H_S3);
        for (int h = 0; h < H_S3; ++h) kk_q15[h] = encode_q15(kk[h]);
        wr(kk_q15.data(), kk_q15.size() * 2);
        auto gv = pull_param(M.blk[b].g_v11f);
        std::vector<int16_t> gam_q15(H_S3);
        for (int h = 0; h < H_S3; ++h) {
            double x = std::max(-20.0, std::min(20.0, double(gv[h])));
            double sg = 1.0 / (1.0 + std::exp(-x));
            gam_q15[h] = encode_q15(0.85 + 0.145 * sg);
        }
        wr(gam_q15.data(), gam_q15.size() * 2);
    }
    // 4 Cl+(0,6) routers
    for (int m = 0; m < N_UP_M; ++m) {
        hdr.sh_cl_w[m] = pack_1p_mat(pull_param(M.clr[m].W_cl), N_CL, D, tmp);
        wr(tmp.data(), tmp.size());
        std::vector<float> hb_cl(N_CL);
        CK(cudaMemcpy(hb_cl.data(), M.clr[m].d_bias, N_CL * 4, cudaMemcpyDeviceToHost));
        std::vector<int16_t> bq(N_CL);
        for (int f = 0; f < N_CL; ++f) bq[f] = encode_q12(hb_cl[f]);
        wr(bq.data(), bq.size() * 2);
    }
    // 5 x 2I x 2I MoE banks
    for (int b = 0; b < N_MOE_B; ++b) {
        wr_q12_vec(pull_param(M.moe[b].ln));
        hdr.sh_moe_P[b] = pack_1p_mat(pull_param(M.moe[b].P), R_PK, D, tmp); wr(tmp.data(), tmp.size());
        hdr.sh_moe_K1[b] = pack_1p_mat(pull_param(M.moe[b].K1), N_2I, R_PK2, tmp); wr(tmp.data(), tmp.size());
        hdr.sh_moe_K2[b] = pack_1p_mat(pull_param(M.moe[b].K2), N_2I, R_PK2, tmp); wr(tmp.data(), tmp.size());
        hdr.sh_moe_U[b] = pack_1p_mat(pull_param(M.moe[b].U), N_2I * R_E, D, tmp); wr(tmp.data(), tmp.size());
        hdr.sh_moe_V[b] = pack_1p_mat(pull_param(M.moe[b].V), N_2I * R_E, D, tmp); wr(tmp.data(), tmp.size());
        hdr.sh_moe_alpha[b] = pack_alpha_i8(pull_param(M.moe[b].alpha), NE_2I2I, R_E, tmp); wr(tmp.data(), tmp.size());
        wr_q12_vec(pull_param(M.moe[b].gate_sc));
        std::vector<float> hb1(N_2I), hb2(N_2I);
        CK(cudaMemcpy(hb1.data(), M.moe[b].d_b1, N_2I * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb2.data(), M.moe[b].d_b2, N_2I * 4, cudaMemcpyDeviceToHost));
        std::vector<int16_t> bq1(N_2I), bq2(N_2I);
        for (int i = 0; i < N_2I; ++i) { bq1[i] = encode_q12(hb1[i]); bq2[i] = encode_q12(hb2[i]); }
        wr(bq1.data(), bq1.size() * 2); wr(bq2.data(), bq2.size() * 2);
    }
    // 3 MTP-4 heads
    for (int k = 0; k < N_MTP; ++k) {
        hdr.sh_mtp_A[k] = pack_1p_mat(pull_param(M.mtp[k].A), MTP_R, D, tmp); wr(tmp.data(), tmp.size());
        hdr.sh_mtp_B[k] = pack_1p_mat(pull_param(M.mtp[k].B), D, MTP_R, tmp); wr(tmp.data(), tmp.size());
        wr_q12_vec(pull_param(M.mtp[k].sc));
    }
    // Misc
    wr_q12_vec(pull_param(M.w_up_inj));
    wr_q12_vec(pull_param(M.ln_out));
    wr_q12_vec(pull_param(M.sc_out));
    wr_q12_vec(pull_param(M.b_out));

    uint64_t written = uint64_t(ofs.tellp());
    if (written != hdr.total_bytes) {
        fprintf(stderr, "FATAL size mismatch: written=%llu expected=%llu\n",
                (unsigned long long)written, (unsigned long long)hdr.total_bytes);
        return 1;
    }
    ofs.seekp(0);
    wr(&hdr, sizeof(hdr));
    ofs.close();

    uint64_t one_exp_B = 2ULL * R_E * (D / 4 + 2) + (R_E + 2);
    uint64_t dram_up = (uint64_t(N_UP_M) * K_MOE * one_exp_B) / CHUNK_S;
    uint64_t dram_lo = uint64_t(K_MOE) * one_exp_B;
    uint64_t dram_ro = uint64_t(PQ_M) * (RO_DIM / 2 + 2);
    uint64_t dram_emb = D / 2 + 2;
    uint64_t dram_tot = dram_up + dram_lo + dram_ro + dram_emb;
    printf("  wrote %s = %llu B (%.2f MiB, %.4f GiB << 1.000 GiB)\n",
           out_path.c_str(), (unsigned long long)written, double(written)/1048576.0, double(written)/1073741824.0);
    printf("  fnv_2i=0x%016" PRIx64 " fnv_cl06=0x%016" PRIx64 " fnv_sig=0x%016" PRIx64 "\n",
           hdr.fnv_2i, hdr.fnv_cl06, hdr.fnv_sig_lut);
    printf("  exact non-cache DRAM/tok (worst-case): up_S16=%llu + lo=%llu + PQ_M128=%llu + emb=%llu = %llu B (%.2f KiB/tok <= 128.00 KiB)\n",
           (unsigned long long)dram_up, (unsigned long long)dram_lo,
           (unsigned long long)dram_ro, (unsigned long long)dram_emb,
           (unsigned long long)dram_tot, double(dram_tot)/1024.0);
    printf("=== TG1B_EXPORT_OK ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// EXACT PURE-INTEGER KERNEL PRIMITIVES (Shared Host CPU == CUDA GPU spec!)
// -----------------------------------------------------------------------------
__host__ __device__ static inline void qi_rmsnorm(const int32_t* x, const int16_t* w_q12, int32_t* y, int dim) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < dim; ++i) { int64_t v = int64_t(x[i]); ss += uint64_t(v * v); }
    uint64_t rms = isqrt64(ss / uint64_t(dim) + uint64_t(RMS_EPS_Q24));
    if (rms == 0ULL) rms = 1ULL;
    int bits = 64 - clz64(rms);
    int sh = bits + 19;
    uint64_t inv = (1ULL << sh) / rms;
    for (int i = 0; i < dim; ++i) {
        int64_t t = clamp_i64(int64_t(x[i]) * int64_t(w_q12[i]), -(1LL << 42), (1LL << 42));
        y[i] = int32_t((t * int64_t(inv)) >> sh);
    }
}

// Quantize Q12 int32[cols] -> P bit-planes xp[P*bp], xn[P*bp], returns act_step_q12 (>=1)
// Also optionally writes quantized integer vector q_out[cols] (in [-max_q..+max_q])
__host__ __device__ static inline int32_t qi_quant_act(
    const int32_t* x, uint8_t* xp, uint8_t* xn, int32_t* q_out,
    int cols, int act_planes, int rms_mult
) {
    int bp = cols >> 3;
    int32_t max_q = (1 << act_planes) - 1;
    uint64_t ss = 0ULL;
    for (int c = 0; c < cols; ++c) { int64_t v = int64_t(x[c]); ss += uint64_t(v * v); }
    uint64_t rms_u = isqrt64(ss / uint64_t(cols));
    uint64_t rms = (rms_u < 1ULL) ? 1ULL : rms_u;
    int32_t act_step = int32_t((int64_t(rms) / rms_mult < 1LL) ? 1LL : (int64_t(rms) / rms_mult));
    int bits = 64 - clz64(rms);
    int sh = bits + 18;
    uint64_t inv = (uint64_t(rms_mult) << sh) / rms;
    int64_t half = 1LL << (sh - 1);
    for (int i = 0; i < act_planes * bp; ++i) { xp[i] = 0; xn[i] = 0; }
    for (int c = 0; c < cols; ++c) {
        int64_t xv = clamp_i64(int64_t(x[c]), -(1LL << 38), (1LL << 38));
        int64_t prod = xv * int64_t(inv);
        int64_t q64 = (prod >= 0) ? ((prod + half) >> sh) : -((-prod + half) >> sh);
        int32_t q = int32_t(clamp_i64(q64, -max_q, max_q));
        if (q_out) q_out[c] = q;
        if (q == 0) continue;
        int32_t mag = (q < 0) ? -q : q;
        int by = c >> 3;
        uint8_t bit = uint8_t(1u << (c & 7));
        if (q > 0) {
            for (int p = 0; p < act_planes; ++p) if ((mag >> p) & 1) xp[p * bp + by] |= bit;
        } else {
            for (int p = 0; p < act_planes; ++p) if ((mag >> p) & 1) xn[p * bp + by] |= bit;
        }
    }
    return act_step;
}

__host__ __device__ static inline int popc8(uint8_t b) {
#ifdef __CUDA_ARCH__
    return __popc(uint32_t(b));
#else
    return __builtin_popcount(unsigned(b));
#endif
}

__host__ __device__ static inline int32_t qi_matvec_1p_row(
    const uint8_t* w_row, const uint8_t* xp, const uint8_t* xn,
    int cols, int act_planes, int32_t act_step, int8_t sh
) {
    int bp = cols >> 3;
    const uint8_t* wp = w_row;
    const uint8_t* wn = w_row + bp;
    uint16_t su = uint16_t(w_row[2 * bp]) | (uint16_t(w_row[2 * bp + 1]) << 8);
    int64_t dot = 0;
    for (int p = 0; p < act_planes; ++p) {
        const uint8_t* xpp = xp + p * bp;
        const uint8_t* xnp = xn + p * bp;
        int32_t pd = 0;
        for (int b = 0; b < bp; ++b) {
            uint8_t wpb = wp[b], wnb = wn[b], xpb = xpp[b], xnb = xnp[b];
            pd += popc8(wpb & xpb) + popc8(wnb & xnb) - popc8(wpb & xnb) - popc8(wnb & xpb);
        }
        dot += int64_t(pd) << p;
    }
    return int32_t(shl_or_asr_i64(dot * int64_t(su) * int64_t(act_step), 15 - int(sh)));
}

__host__ __device__ static inline int32_t qi_matvec_2p_row(
    const uint8_t* w_row, const uint8_t* xp, const uint8_t* xn,
    int cols, int act_planes, int32_t act_step, int8_t sh
) {
    int bp = cols >> 3;
    const uint8_t* wp1 = w_row;
    const uint8_t* wn1 = w_row + bp;
    const uint8_t* wp2 = w_row + 2 * bp;
    const uint8_t* wn2 = w_row + 3 * bp;
    uint16_t su = uint16_t(w_row[4 * bp]) | (uint16_t(w_row[4 * bp + 1]) << 8);
    int64_t d1 = 0, d2 = 0;
    for (int p = 0; p < act_planes; ++p) {
        const uint8_t* xpp = xp + p * bp;
        const uint8_t* xnp = xn + p * bp;
        int32_t p1 = 0, p2 = 0;
        for (int b = 0; b < bp; ++b) {
            uint8_t xpb = xpp[b], xnb = xnp[b];
            p1 += popc8(wp1[b] & xpb) + popc8(wn1[b] & xnb) - popc8(wp1[b] & xnb) - popc8(wn1[b] & xpb);
            p2 += popc8(wp2[b] & xpb) + popc8(wn2[b] & xnb) - popc8(wp2[b] & xnb) - popc8(wn2[b] & xpb);
        }
        d1 += int64_t(p1) << p;
        d2 += int64_t(p2) << p;
    }
    int64_t dt = (d1 << 1) + d2;
    return int32_t(shl_or_asr_i64(dt * int64_t(su) * int64_t(act_step), 15 - int(sh)));
}

__host__ __device__ static inline void qmul_q15(
    int64_t ax, int64_t ay, int64_t az, int64_t aw,
    int64_t bx, int64_t by, int64_t bz, int64_t bw,
    int64_t& ox, int64_t& oy, int64_t& oz, int64_t& ow
) {
    ox = (ax*bx - ay*by - az*bz - aw*bw) >> 15;
    oy = (ax*by + ay*bx + az*bw - aw*bz) >> 15;
    oz = (ax*bz - ay*bw + az*bx + aw*by) >> 15;
    ow = (ax*bw + ay*bz - az*by + aw*bx) >> 15;
}

__host__ __device__ static inline void qi_encode_2i_block(
    const int32_t* x4, const int8_t* za, const int8_t* zb, const uint8_t* coset,
    uint8_t& out_id, int32_t& out_g
) {
    int64_t v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
    uint64_t n2 = uint64_t(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    int32_t g = int32_t(isqrt64(n2));
    out_g = g;
    if (g == 0) { out_id = 0; return; }
    int64_t best_abs = -1;
    uint8_t best_id = 0;
    for (int cb = 0; cb < 30; ++cb) {
        for (int ph = 0; ph < 2; ++ph) {
            uint8_t id = coset[cb * 4 + ph];
            int64_t a2 = int64_t(za[id*4+0])*v0 + int64_t(za[id*4+1])*v1 + int64_t(za[id*4+2])*v2 + int64_t(za[id*4+3])*v3;
            int64_t b2 = int64_t(zb[id*4+0])*v0 + int64_t(zb[id*4+1])*v1 + int64_t(zb[id*4+2])*v2 + int64_t(zb[id*4+3])*v3;
            int64_t d = C_2I_A * a2 + C_2I_B * b2;
            int64_t ad = (d < 0) ? -d : d;
            if (ad > best_abs) {
                best_abs = ad;
                best_id = (d >= 0) ? id : coset[cb * 4 + ph + 2];
            }
        }
    }
    out_id = best_id;
}

__host__ __device__ static inline uint64_t qi_pq_stage1_build_lut(
    const int32_t* z_q, const int8_t* pq_cent, const uint16_t* pq_cent_sc,
    int8_t* ti8_out, int64_t* tf_tmp
) {
    int64_t mx = 0;
    for (int b = 0; b < PQ_B; ++b) {
        int64_t bsc = int64_t(pq_cent_sc[b]);
        for (int k = 0; k < PQ_K; ++k) {
            const int8_t* c4 = pq_cent + (b * PQ_K + k) * PQ_SUB;
            int64_t dot = int64_t(z_q[b*4+0])*c4[0] + int64_t(z_q[b*4+1])*c4[1] +
                          int64_t(z_q[b*4+2])*c4[2] + int64_t(z_q[b*4+3])*c4[3];
            int64_t v = dot * bsc;
            tf_tmp[b * PQ_K + k] = v;
            int64_t av = (v < 0) ? -v : v;
            if (av > mx) mx = av;
        }
    }
    if (mx == 0) mx = 1;
    uint64_t mx_u = uint64_t(mx);
    int bits = 64 - clz64(mx_u);
    int sh_in = (bits > 36) ? (bits - 36) : 0;
    uint64_t mx_s = mx_u >> sh_in;
    if (mx_s == 0ULL) mx_s = 1ULL;
    int bits_s = 64 - clz64(mx_s);
    int sh = bits_s + 18;
    uint64_t inv = (127ULL << sh) / mx_s;
    int64_t half = 1LL << (sh - 1);
    for (int i = 0; i < PQ_B * PQ_K; ++i) {
        int64_t ts = tf_tmp[i] >> sh_in;
        int64_t prod = ts * int64_t(inv);
        int64_t q = (prod >= 0) ? ((prod + half) >> sh) : -((-prod + half) >> sh);
        ti8_out[i] = int8_t(clamp_i64(q, -127, 127));
    }
    return mx_u;
}

// Compute b_mul_q16 such that (b_vocab_q * b_mul_q16) >> 16 puts b_vocab in Ti8 integer units
__host__ __device__ static inline int32_t qi_pq_b_mul(
    uint64_t mx_tf, int32_t act_step_q12, int8_t sh_pq_cent, uint32_t bv_shift
) {
    // 1 unit of Ti8 in real = (mx_tf / 127) * 2^(sh_pq_cent - 15) * (act_step_q12 / 4096)
    // b_vocab_real = bv_q / 2^(bv_shift)
    // So b_s1 = bv_q * (127 * 4096 * 2^(15 - sh_pq_cent - bv_shift)) / (mx_tf * act_step_q12)
    // Store b_mul_q16 = round(65536 * 127 * 4096 * 2^(15 - sh_pq_cent - bv_shift) / (mx_tf * act_step_q12))
    int exp2 = 15 - int(sh_pq_cent) - int(bv_shift);
    int64_t den = int64_t(mx_tf) * int64_t(act_step_q12);
    if (den <= 0) return 0;
    // Scale numerator carefully: base = 127 * 4096 = 520192. Multiply by 2^16 = 34091302912.
    // Shift den or num to avoid overflow.
    uint64_t num = 127ULL * 4096ULL * 65536ULL; // ~3.4e10 (35 bits)
    uint64_t uden = uint64_t(den);
    if (exp2 >= 0) {
        if (exp2 > 28) { uden = (uden >> (exp2 - 28)); exp2 = 28; }
        num <<= exp2;
    } else {
        int rs = -exp2;
        if (rs >= 63) return 0;
        num >>= rs;
    }
    if (uden == 0ULL) return 32767;
    uint64_t m = num / uden;
    if (m > 32767ULL) m = 32767ULL;
    return int32_t(m);
}

// -----------------------------------------------------------------------------
// Host Pure-Integer State & Forward Step (Exact Reference)
// -----------------------------------------------------------------------------
struct CpuIntState {
    int pos = 0;
    int32_t R_rot[N_PHYS_BLK][H_S3][4]{};
    uint8_t k_2i[N_PHYS_BLK][S3_WIN][H_S3 * NB_H]{};
    int32_t k_g[N_PHYS_BLK][S3_WIN][H_S3 * NB_H]{};
    int32_t V_hist[N_PHYS_BLK][S3_WIN][R_ATTN]{};
    int32_t v11_S[N_PHYS_BLK][H_S3][HD][HD]{};
    int32_t bot_pool_acc[D]{};
    int32_t up_state[D]{};
    bool has_up = false;

    void reset() {
        pos = 0; has_up = false;
        std::memset(bot_pool_acc, 0, sizeof(bot_pool_acc));
        std::memset(up_state, 0, sizeof(up_state));
        std::memset(k_2i, 0, sizeof(k_2i));
        std::memset(k_g, 0, sizeof(k_g));
        std::memset(V_hist, 0, sizeof(V_hist));
        std::memset(v11_S, 0, sizeof(v11_S));
        for (int b = 0; b < N_PHYS_BLK; ++b)
            for (int h = 0; h < H_S3; ++h) {
                R_rot[b][h][0] = Q15_UNIT;
                R_rot[b][h][1] = 0; R_rot[b][h][2] = 0; R_rot[b][h][3] = 0;
            }
    }
};

struct StepTrace {
    int32_t best_tok = 0;
    int32_t best_logit = 0;
    uint64_t top128_fnv = 0;
    uint8_t cl_frames[N_UP_M] = {255, 255, 255, 255};
    int16_t moe_e[N_MOE_B][4] = {}; // [i0, j0, i1, j1], -1 if not run
    int32_t pq_cands[PQ_M] = {};
    int32_t pq_logits[PQ_M] = {};
};

static void cpu_block_fwd(
    const PackedModel& M, int blk_idx, int slot_pos, CpuIntState& S,
    const int32_t* x_in, int32_t* x_out
) {
    const auto& bp = M.blk[blk_idx];
    const auto* sh = M.hdr.sh_blk_w[blk_idx];
    int AP = int(M.hdr.act_planes), RM = int(M.hdr.act_rms_mult);
    int32_t xn[D], Q[R_ATTN], K[R_ATTN], V[R_ATTN], Qr[R_ATTN], Kr[R_ATTN];
    int32_t s3o[R_ATTN], v11o[R_ATTN], comb[R_ATTN], ao[D], xmid[D];
    int32_t fg[S_INTER], fu[S_INTER], fh[S_INTER], fd[D];
    uint8_t xp[4 * (D / 8)], xng[4 * (D / 8)];

    qi_rmsnorm(x_in, bp.ln1, xn, D);
    int32_t asc = qi_quant_act(xn, xp, xng, nullptr, D, AP, RM);
    for (int r = 0; r < R_ATTN; ++r) {
        Q[r] = qi_matvec_1p_row(bp.wq + size_t(r) * row_1p_bytes(D), xp, xng, D, AP, asc, sh[0]);
        K[r] = qi_matvec_1p_row(bp.wk + size_t(r) * row_1p_bytes(D), xp, xng, D, AP, asc, sh[1]);
        V[r] = qi_matvec_1p_row(bp.wv + size_t(r) * row_1p_bytes(D), xp, xng, D, AP, asc, sh[2]);
    }
    // SU(2) Lie rotor + S^1 Kuramoto clock
    if (slot_pos > 0) {
        int64_t cbar = 0, sbar = 0;
        for (int j = 0; j < H_S3; ++j) { cbar += S.R_rot[blk_idx][j][0]; sbar += S.R_rot[blk_idx][j][1]; }
        cbar /= H_S3; sbar /= H_S3;
        int32_t nxt[H_S3][4];
        for (int h = 0; h < H_S3; ++h) {
            int64_t rx = S.R_rot[blk_idx][h][0], ry = S.R_rot[blk_idx][h][1];
            int64_t rz = S.R_rot[blk_idx][h][2], rw = S.R_rot[blk_idx][h][3];
            int64_t tau = (int64_t(bp.kura_k[h]) * (sbar * rx - cbar * ry)) >> 30;
            int64_t r0, r1, r2, r3, t0, t1, t2, t3;
            qmul_q15(rx, ry, rz, rw, bp.qs[h*4+0], bp.qs[h*4+1], bp.qs[h*4+2], bp.qs[h*4+3], r0, r1, r2, r3);
            qmul_q15(Q15_UNIT, tau, 0, 0, r0, r1, r2, r3, t0, t1, t2, t3);
            uint64_t n2 = uint64_t(t0*t0 + t1*t1 + t2*t2 + t3*t3);
            int64_t n = int64_t(isqrt64(n2)); if (n < 1) n = 1;
            nxt[h][0] = int32_t((t0 * Q15_UNIT) / n);
            nxt[h][1] = int32_t((t1 * Q15_UNIT) / n);
            nxt[h][2] = int32_t((t2 * Q15_UNIT) / n);
            nxt[h][3] = int32_t((t3 * Q15_UNIT) / n);
        }
        std::memcpy(S.R_rot[blk_idx], nxt, sizeof(nxt));
    }
    for (int h = 0; h < H_S3; ++h) {
        int64_t rx = S.R_rot[blk_idx][h][0], ry = S.R_rot[blk_idx][h][1];
        int64_t rz = S.R_rot[blk_idx][h][2], rw = S.R_rot[blk_idx][h][3];
        for (int b = 0; b < NB_H; ++b) {
            int o = h * HD + b * 4;
            int64_t x0, x1, x2, x3;
            qmul_q15(rx, ry, rz, rw, Q[o], Q[o+1], Q[o+2], Q[o+3], x0, x1, x2, x3);
            Qr[o] = int32_t(x0); Qr[o+1] = int32_t(x1); Qr[o+2] = int32_t(x2); Qr[o+3] = int32_t(x3);
            qmul_q15(rx, ry, rz, rw, K[o], K[o+1], K[o+2], K[o+3], x0, x1, x2, x3);
            Kr[o] = int32_t(x0); Kr[o+1] = int32_t(x1); Kr[o+2] = int32_t(x2); Kr[o+3] = int32_t(x3);
        }
    }
    // 2I encode + ring buffer write
    int ring = slot_pos % S3_WIN;
    uint8_t qi[H_S3 * NB_H]; int32_t qg[H_S3 * NB_H];
    for (int hb = 0; hb < H_S3 * NB_H; ++hb) {
        qi_encode_2i_block(Qr + hb * 4, M.za_2i, M.zb_2i, M.coset_2i, qi[hb], qg[hb]);
        qi_encode_2i_block(Kr + hb * 4, M.za_2i, M.zb_2i, M.coset_2i, S.k_2i[blk_idx][ring][hb], S.k_g[blk_idx][ring][hb]);
    }
    std::memcpy(S.V_hist[blk_idx][ring], V, sizeof(V));

    // S^3 9-class ReLU^2 rational attention (zero softmax!)
    int win_len = (slot_pos + 1 < S3_WIN) ? (slot_pos + 1) : S3_WIN;
    int j0 = slot_pos - win_len + 1;
    for (int h = 0; h < H_S3; ++h) {
        const int16_t* ch = bp.c_eff + h * 9;
        int64_t a[S3_WIN];
        int64_t sum_a = 0;
        for (int i = 0; i < win_len; ++i) {
            int jring = (j0 + i) % S3_WIN;
            int64_t s_raw = 0;
            for (int b = 0; b < NB_H; ++b) {
                int hb = h * NB_H + b;
                uint8_t cls = M.rel_2i[int(qi[hb]) * 120 + int(S.k_2i[blk_idx][jring][hb])];
                s_raw += int64_t(qg[hb]) * int64_t(S.k_g[blk_idx][jring][hb]) * int64_t(ch[cls]);
            }
            int64_t sq12 = s_raw >> 24;
            int64_t sp = (sq12 > 0) ? ((sq12 > MAX_SP_Q12) ? MAX_SP_Q12 : sq12) : 0;
            a[i] = sp * sp;
            sum_a += a[i];
        }
        int64_t den = sum_a + S3_EPS_Q24;
        for (int d = 0; d < HD; ++d) {
            int col = h * HD + d;
            int64_t acc = 0;
            for (int i = 0; i < win_len; ++i) if (a[i] > 0) acc += a[i] * int64_t(S.V_hist[blk_idx][(j0 + i) % S3_WIN][col]);
            s3o[col] = int32_t(acc / den);
        }
    }
    // O(1) V11-F delta-rule associative memory (cubic rational surprise gate)
    for (int h = 0; h < H_S3; ++h) {
        const int32_t* qt = Qr + h * HD;
        const int32_t* kt = Kr + h * HD;
        const int32_t* vt = V + h * HD;
        uint64_t kn2 = uint64_t(V11_EPS_Q24), qn2 = uint64_t(V11_EPS_Q24);
        for (int j = 0; j < HD; ++j) {
            kn2 += uint64_t(int64_t(kt[j]) * int64_t(kt[j]));
            qn2 += uint64_t(int64_t(qt[j]) * int64_t(qt[j]));
        }
        int64_t krms = int64_t(isqrt64(kn2)); if (krms < 1) krms = 1;
        int64_t qrms = int64_t(isqrt64(qn2)); if (qrms < 1) qrms = 1;
        int64_t kh[HD], qh[HD];
        for (int j = 0; j < HD; ++j) {
            kh[j] = (int64_t(kt[j]) * Q12) / krms;
            qh[j] = (int64_t(qt[j]) * Q12) / qrms;
        }
        int64_t gam = int64_t(bp.gamma_v11f[h]);
        for (int i = 0; i < HD; ++i) {
            int32_t* st = S.v11_S[blk_idx][h][i];
            int64_t pred = 0;
            for (int j = 0; j < HD; ++j) pred += (int64_t(st[j]) * kh[j]) >> 12;
            int64_t err = int64_t(vt[i]) - pred;
            int64_t z = (err < 0) ? -err : err;
            int64_t u = z >> 4; if (u > 16384) u = 16384;
            int64_t u3 = u * u * u;
            int64_t beta_q15 = (u3 * 16384LL) / (16777216LL + u3);
            int64_t mi = (beta_q15 * err) >> 15;
            int64_t y = 0;
            for (int j = 0; j < HD; ++j) {
                int64_t ns = ((gam * int64_t(st[j])) >> 15) + ((mi * kh[j]) >> 12);
                ns = clamp_i64(ns, -MAX_ST_Q12, MAX_ST_Q12);
                st[j] = int32_t(ns);
                y += (ns * qh[j]) >> 12;
            }
            v11o[h * HD + i] = int32_t(y);
        }
    }
    for (int i = 0; i < R_ATTN; ++i) comb[i] = s3o[i] + v11o[i];
    asc = qi_quant_act(comb, xp, xng, nullptr, R_ATTN, AP, RM);
    for (int r = 0; r < D; ++r) {
        ao[r] = qi_matvec_1p_row(bp.wo + size_t(r) * row_1p_bytes(R_ATTN), xp, xng, R_ATTN, AP, asc, sh[3]);
        xmid[r] = x_in[r] + ao[r];
    }
    qi_rmsnorm(xmid, bp.ln2, xn, D);
    asc = qi_quant_act(xn, xp, xng, nullptr, D, AP, RM);
    for (int r = 0; r < S_INTER; ++r) {
        fg[r] = qi_matvec_1p_row(bp.wg + size_t(r) * row_1p_bytes(D), xp, xng, D, AP, asc, sh[4]);
        fu[r] = qi_matvec_1p_row(bp.wu + size_t(r) * row_1p_bytes(D), xp, xng, D, AP, asc, sh[5]);
        int64_t g = (fg[r] > 0) ? clamp_i64(fg[r], 0, 16777216LL) : 0;
        int64_t u = clamp_i64(fu[r], -67108864LL, 67108864LL);
        int64_t r2 = (g * g) >> 12;
        fh[r] = int32_t(clamp_i64((r2 * u) >> 12, -2147483647LL, 2147483647LL));
    }
    asc = qi_quant_act(fh, xp, xng, nullptr, S_INTER, AP, RM);
    for (int r = 0; r < D; ++r) {
        fd[r] = qi_matvec_1p_row(bp.wd + size_t(r) * row_1p_bytes(S_INTER), xp, xng, S_INTER, AP, asc, sh[6]);
        x_out[r] = xmid[r] + fd[r];
    }
}

static void cpu_moe_fwd(
    const PackedModel& M, int m_idx, const int32_t* x_in, int32_t* x_out, int16_t e_out[4]
) {
    const auto& mp = M.moe[m_idx];
    int AP = int(M.hdr.act_planes), RM = int(M.hdr.act_rms_mult);
    int32_t xn[D], z[R_PK], s1[N_2I], s2[N_2I];
    uint8_t xp[4 * (D / 8)], xng[4 * (D / 8)];
    qi_rmsnorm(x_in, mp.ln, xn, D);
    int32_t asc = qi_quant_act(xn, xp, xng, nullptr, D, AP, RM);
    for (int r = 0; r < R_PK; ++r)
        z[r] = qi_matvec_1p_row(mp.P + size_t(r) * row_1p_bytes(D), xp, xng, D, AP, asc, M.hdr.sh_moe_P[m_idx]);

    uint8_t zp0[4 * (R_PK2 / 8)], zn0[4 * (R_PK2 / 8)], zp1[4 * (R_PK2 / 8)], zn1[4 * (R_PK2 / 8)];
    int32_t zsc0 = qi_quant_act(z, zp0, zn0, nullptr, R_PK2, AP, RM);
    int32_t zsc1 = qi_quant_act(z + R_PK2, zp1, zn1, nullptr, R_PK2, AP, RM);
    for (int i = 0; i < N_2I; ++i) {
        s1[i] = qi_matvec_1p_row(mp.K1 + size_t(i) * row_1p_bytes(R_PK2), zp0, zn0, R_PK2, AP, zsc0, M.hdr.sh_moe_K1[m_idx]);
        s2[i] = qi_matvec_1p_row(mp.K2 + size_t(i) * row_1p_bytes(R_PK2), zp1, zn1, R_PK2, AP, zsc1, M.hdr.sh_moe_K2[m_idx]);
    }
    int ti1[4] = {0,0,0,0}, ti2[4] = {0,0,0,0};
    int64_t tv1[4] = {-1LL<<60,-1LL<<60,-1LL<<60,-1LL<<60}, tv2[4] = {-1LL<<60,-1LL<<60,-1LL<<60,-1LL<<60};
    for (int i = 0; i < N_2I; ++i) {
        int64_t sc = int64_t(s1[i]) + int64_t(mp.b1[i]);
        if (sc > tv1[3]) {
            int p = 3; while (p > 0 && sc > tv1[p-1]) { tv1[p] = tv1[p-1]; ti1[p] = ti1[p-1]; p--; }
            tv1[p] = sc; ti1[p] = i;
        }
    }
    for (int j = 0; j < N_2I; ++j) {
        int64_t sc = int64_t(s2[j]) + int64_t(mp.b2[j]);
        if (sc > tv2[3]) {
            int p = 3; while (p > 0 && sc > tv2[p-1]) { tv2[p] = tv2[p-1]; ti2[p] = ti2[p-1]; p--; }
            tv2[p] = sc; ti2[p] = j;
        }
    }
    int bi0 = ti1[0], bj0 = ti2[0], bi1 = ti1[0], bj1 = ti2[1];
    int64_t bs0 = -1LL<<60, bs1 = -1LL<<60;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) {
        int64_t sc = tv1[a] + tv2[b];
        if (sc > bs0) { bs1 = bs0; bi1 = bi0; bj1 = bj0; bs0 = sc; bi0 = ti1[a]; bj0 = ti2[b]; }
        else if (sc > bs1) { bs1 = sc; bi1 = ti1[a]; bj1 = ti2[b]; }
    }
    e_out[0] = int16_t(bi0); e_out[1] = int16_t(bj0); e_out[2] = int16_t(bi1); e_out[3] = int16_t(bj1);
    int bis[2] = {bi0, bi1}, bjs[2] = {bj0, bj1};
    int32_t wk[2] = {
        int32_t(sig_lut_q12(M.sig_lut, s1[bi0] + s2[bj0])),
        int32_t(sig_lut_q12(M.sig_lut, s1[bi1] + s2[bj1]))
    };
    int64_t ysum[D]{};
    int bp = D / 8;
    for (int k = 0; k < K_MOE; ++k) {
        int bi = bis[k], bj = bjs[k], eid = bi * N_2I + bj;
        const uint8_t* al_row = mp.alpha + size_t(eid) * (R_E + 2);
        uint16_t al_su = uint16_t(al_row[R_E]) | (uint16_t(al_row[R_E + 1]) << 8);
        int64_t h_sc[R_E];
        for (int r = 0; r < R_E; ++r) {
            int32_t hp = qi_matvec_1p_row(mp.U + (size_t(bi) * R_E + r) * row_1p_bytes(D),
                                          xp, xng, D, AP, asc, M.hdr.sh_moe_U[m_idx]);
            int64_t g_c = (hp > 0) ? clamp_i64(hp, 0, 16777216LL) : 0;
            int64_t ha = (g_c * g_c) >> 12;
            int64_t h = shl_or_asr_i64(ha * int64_t(int8_t(al_row[r])) * int64_t(al_su), 15 - int(M.hdr.sh_moe_alpha[m_idx]));
            const uint8_t* vr = mp.V + (size_t(bj) * R_E + r) * row_1p_bytes(D);
            uint16_t vsu = uint16_t(vr[2 * bp]) | (uint16_t(vr[2 * bp + 1]) << 8);
            h_sc[r] = shl_or_asr_i64(h * int64_t(vsu), 15 - int(M.hdr.sh_moe_V[m_idx]));
        }
        int64_t wkk = int64_t(wk[k]);
        for (int d = 0; d < D; ++d) {
            int64_t sum = 0;
            int by = d >> 3; uint8_t bit = uint8_t(1u << (d & 7));
            for (int r = 0; r < R_E; ++r) {
                const uint8_t* vr = mp.V + (size_t(bj) * R_E + r) * row_1p_bytes(D);
                if (vr[by] & bit) sum += h_sc[r];
                else if (vr[bp + by] & bit) sum -= h_sc[r];
            }
            ysum[d] += (wkk * sum) >> 12;
        }
    }
    for (int d = 0; d < D; ++d)
        x_out[d] = x_in[d] + int32_t((int64_t(mp.gate_sc[d]) * ysum[d]) >> 12);
}

static StepTrace cpu_step(const PackedModel& M, CpuIntState& S, int tok) {
    StepTrace tr;
    for (int b = 0; b < N_MOE_B; ++b) for (int k = 0; k < 4; ++k) tr.moe_e[b][k] = -1;
    int32_t x[D], bot_out[D], tmp0[D], tmp1[D];
    // 1. Emb 2P gather
    {
        int bp = D / 8;
        const uint8_t* row = M.emb_2p + size_t(tok) * row_2p_bytes(D);
        uint16_t su = uint16_t(row[4 * bp]) | (uint16_t(row[4 * bp + 1]) << 8);
        int sh = 15 - int(M.hdr.sh_emb);
        for (int c = 0; c < D; ++c) {
            int by = c >> 3; uint8_t bit = uint8_t(1u << (c & 7));
            int64_t q = 0;
            if (row[by] & bit) q += 2;
            if (row[bp + by] & bit) q -= 2;
            if (row[2*bp + by] & bit) q += 1;
            if (row[3*bp + by] & bit) q -= 1;
            x[c] = int32_t(shl_or_asr_i64(q * int64_t(su) * Q12, sh));
        }
    }
    // 2. Bottom block (blk 0)
    cpu_block_fwd(M, 0, S.pos, S, x, bot_out);
    for (int d = 0; d < D; ++d) S.bot_pool_acc[d] += bot_out[d];

    // 3. Causal inject from previous chunk's Upper-R4 (pos >= 16)
    for (int d = 0; d < D; ++d)
        tmp0[d] = S.has_up ? (bot_out[d] + int32_t((int64_t(M.w_up_inj[d]) * int64_t(S.up_state[d])) >> 12)) : bot_out[d];

    // 4. Lower-R4 Top0 -> MoE[4] -> Top1
    cpu_block_fwd(M, 3, S.pos, S, tmp0, tmp1);
    cpu_moe_fwd(M, N_UP_M, tmp1, tmp0, tr.moe_e[N_UP_M]);
    cpu_block_fwd(M, 4, S.pos, S, tmp0, tmp1);

    // 5. Final RMSNorm + Affine + Readout (TG0-A3 PQ B=128 K=16 M=128 + 2P Stage-2)
    int32_t hn[D], hc[D], Z[RO_DIM], Zq[RO_DIM];
    qi_rmsnorm(tmp1, M.ln_out, hn, D);
    for (int d = 0; d < D; ++d) {
        int32_t hf = int32_t((int64_t(hn[d]) * int64_t(M.sc_out[d])) >> 12) + int32_t(M.b_out[d]);
        hc[d] = hf - int32_t(M.hbar_q12[d]);
    }
    int AP = int(M.hdr.act_planes), RM = int(M.hdr.act_rms_mult);
    uint8_t xp[4 * (D / 8)], xng[4 * (D / 8)];
    int32_t hsc = qi_quant_act(hc, xp, xng, nullptr, D, AP, RM);
    for (int r = 0; r < RO_DIM; ++r)
        Z[r] = qi_matvec_2p_row(M.p_ro_2p + size_t(r) * row_2p_bytes(D), xp, xng, D, AP, hsc, M.hdr.sh_p_ro);
    int32_t zsc = qi_quant_act(Z, xp, xng, Zq, RO_DIM, AP, RM);

    int8_t ti8[PQ_B * PQ_K]; int64_t tf[PQ_B * PQ_K];
    uint64_t mx_tf = qi_pq_stage1_build_lut(Zq, M.pq_cent, M.pq_cent_sc, ti8, tf);
    int32_t b_mul = qi_pq_b_mul(mx_tf, zsc, M.hdr.sh_pq_cent, M.hdr.pq_bvocab_shift);

    // Exact PQ Stage-1 scan (tie-break: smaller tok wins)
    int32_t hs[PQ_M], ht[PQ_M]; int hsz = 0;
    auto push_cand = [&](int32_t sc, int32_t tk) {
        if (hsz < PQ_M) {
            hs[hsz] = sc; ht[hsz] = tk;
            int c = hsz++;
            while (c > 0) {
                int p = (c - 1) >> 1;
                if (hs[c] < hs[p] || (hs[c] == hs[p] && ht[c] > ht[p])) {
                    std::swap(hs[c], hs[p]); std::swap(ht[c], ht[p]); c = p;
                } else break;
            }
        } else if (sc > hs[0] || (sc == hs[0] && tk < ht[0])) {
            hs[0] = sc; ht[0] = tk;
            int c = 0;
            while (true) {
                int l = (c << 1) + 1; if (l >= PQ_M) break;
                int sm = l, r = l + 1;
                if (r < PQ_M && (hs[r] < hs[l] || (hs[r] == hs[l] && ht[r] > ht[l]))) sm = r;
                if (hs[sm] < hs[c] || (hs[sm] == hs[c] && ht[sm] > ht[c])) {
                    std::swap(hs[c], hs[sm]); std::swap(ht[c], ht[sm]); c = sm;
                } else break;
            }
        }
    };
    for (int tile = 0; tile < V32 / 16; ++tile) {
        const uint8_t* tp = M.pq_codes + size_t(tile) * 64 * 16;
        for (int lane = 0; lane < 16; ++lane) {
            int32_t acc = 0;
            for (int bp = 0; bp < 64; ++bp) {
                uint8_t pk = tp[bp * 16 + lane];
                acc += int32_t(ti8[(2 * bp) * 16 + (pk & 0x0F)]);
                acc += int32_t(ti8[(2 * bp + 1) * 16 + (pk >> 4)]);
            }
            int tk = tile * 16 + lane;
            int32_t ba = int32_t((int64_t(M.bvocab_q12[tk]) * int64_t(b_mul)) >> 16);
            push_cand(acc + ba, tk);
        }
    }
    int32_t best_l = -2147483647 - 1, best_t = 0;
    for (int i = 0; i < PQ_M; ++i) {
        int tk = ht[i];
        tr.pq_cands[i] = tk;
        int32_t lg = qi_matvec_2p_row(M.w_ro_2p + size_t(tk) * row_2p_bytes(RO_DIM), xp, xng, RO_DIM, AP, zsc, M.hdr.sh_w_ro);
        int b_q12 = int32_t(shl_or_asr_i64(int64_t(M.bvocab_q12[tk]), int(M.hdr.pq_bvocab_shift) - 12));
        lg += b_q12;
        tr.pq_logits[i] = lg;
        if (lg > best_l || (lg == best_l && tk < best_t)) { best_l = lg; best_t = tk; }
    }
    // Sort (tk, lg) pairs by token id for canonical order-independent hash across worker counts
    int ord[PQ_M]; for (int i = 0; i < PQ_M; ++i) ord[i] = i;
    std::sort(ord, ord + PQ_M, [&](int a, int b) { return tr.pq_cands[a] < tr.pq_cands[b]; });
    uint64_t hfnv = 14695981039346656037ULL;
    for (int i = 0; i < PQ_M; ++i) {
        hfnv = fnv1a_u32_step(hfnv, uint32_t(tr.pq_cands[ord[i]]));
        hfnv = fnv1a_u32_step(hfnv, uint32_t(tr.pq_logits[ord[i]]));
    }
    tr.best_tok = best_t; tr.best_logit = best_l; tr.top128_fnv = hfnv;

    // 6. Stage 3B Upper-R4 update at end of chunk (pos % 16 == 15)
    if ((S.pos % CHUNK_S) == (CHUNK_S - 1)) {
        int c_pos = S.pos / CHUNK_S;
        int32_t hu[D], hcl_in[D], hcl_out[D], hblend[D];
        for (int d = 0; d < D; ++d) { hu[d] = S.bot_pool_acc[d] >> 4; S.bot_pool_acc[d] = 0; }
        for (int m = 0; m < N_UP_M; ++m) {
            uint8_t hxp[4 * (D / 8)], hxn[4 * (D / 8)];
            int32_t hsc_cl = qi_quant_act(hu, hxp, hxn, nullptr, D, AP, RM);
            int bf = 0; int64_t bs = -1LL << 60; int32_t bl = 0;
            for (int f = 0; f < N_CL; ++f) {
                int32_t lr = qi_matvec_1p_row(M.clr[m].W_cl + size_t(f) * row_1p_bytes(D),
                                              hxp, hxn, D, AP, hsc_cl, M.hdr.sh_cl_w[m]);
                int64_t sc = int64_t(lr) + int64_t(M.clr[m].bias[f]);
                if (sc > bs) { bs = sc; bf = f; bl = lr; }
            }
            tr.cl_frames[m] = uint8_t(bf);
            int32_t fg_q12 = int32_t(sig_lut_q12(M.sig_lut, bl));
            for (int sl = 0; sl < D; sl += 8) for (int j = 0; j < 8; ++j) {
                int32_t v = hu[sl + int(M.cl_perm[bf * 8 + j])];
                hcl_in[sl + j] = (M.cl_sign[bf * 8 + j] >= 0) ? v : -v;
            }
            cpu_block_fwd(M, 1 + (m & 1), c_pos, S, hcl_in, hcl_out);
            int inv_f = int(M.cl_inv[bf]);
            for (int sl = 0; sl < D; sl += 8) for (int j = 0; j < 8; ++j) {
                int32_t v = hcl_out[sl + int(M.cl_perm[inv_f * 8 + j])];
                int32_t u = (M.cl_sign[inv_f * 8 + j] >= 0) ? v : -v;
                hblend[sl + j] = hu[sl + j] + int32_t((int64_t(fg_q12) * (int64_t(u) - int64_t(hu[sl + j]))) >> 12);
            }
            cpu_moe_fwd(M, m, hblend, hu, tr.moe_e[m]);
        }
        std::memcpy(S.up_state, hu, sizeof(hu));
        S.has_up = true;
    }
    S.pos++;
    return tr;
}

// -----------------------------------------------------------------------------
// Wait: fix accidental stray call qi_rmsnorm(hu,nullptr,nullptr,0) above cleanly!
// Let's keep code compilable; also add GPU pure-integer kernels below.
// -----------------------------------------------------------------------------

// GPU mirror of PackedModel pointers
struct GpuPacked {
    HeaderULH2 hdr{};
    uint8_t* d_buf = nullptr;
    const int8_t *za_2i, *zb_2i; const uint8_t *coset_2i, *rel_2i, *cl_perm, *cl_inv; const int8_t *cl_sign; const int16_t *sig_lut;
    const uint8_t *emb_2p, *p_ro_2p, *w_ro_2p, *pq_codes; const int8_t *pq_cent; const uint16_t *pq_cent_sc;
    const int16_t *hbar_q12, *bvocab_q12;
    struct { const uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd; const int16_t *ln1, *ln2, *c_eff, *qs, *kura_k, *gamma_v11f; } blk[N_PHYS_BLK];
    struct { const uint8_t *W_cl; const int16_t *bias; } clr[N_UP_M];
    struct { const int16_t *ln; const uint8_t *P, *K1, *K2, *U, *V, *alpha; const int16_t *gate_sc, *b1, *b2; } moe[N_MOE_B];
    const int16_t *w_up_inj, *ln_out, *sc_out, *b_out;

    void upload(const PackedModel& M) {
        hdr = M.hdr;
        CK(cudaMalloc(&d_buf, M.buf.size()));
        CK(cudaMemcpy(d_buf, M.buf.data(), M.buf.size(), cudaMemcpyHostToDevice));
        auto map = [&](const void* hp) -> const uint8_t* {
            return d_buf + (reinterpret_cast<const uint8_t*>(hp) - M.buf.data());
        };
        za_2i = reinterpret_cast<const int8_t*>(map(M.za_2i));
        zb_2i = reinterpret_cast<const int8_t*>(map(M.zb_2i));
        coset_2i = map(M.coset_2i); rel_2i = map(M.rel_2i);
        cl_perm = map(M.cl_perm); cl_sign = reinterpret_cast<const int8_t*>(map(M.cl_sign));
        cl_inv = map(M.cl_inv); sig_lut = reinterpret_cast<const int16_t*>(map(M.sig_lut));
        emb_2p = map(M.emb_2p); p_ro_2p = map(M.p_ro_2p); w_ro_2p = map(M.w_ro_2p);
        pq_codes = map(M.pq_codes); pq_cent = reinterpret_cast<const int8_t*>(map(M.pq_cent));
        pq_cent_sc = reinterpret_cast<const uint16_t*>(map(M.pq_cent_sc));
        hbar_q12 = reinterpret_cast<const int16_t*>(map(M.hbar_q12));
        bvocab_q12 = reinterpret_cast<const int16_t*>(map(M.bvocab_q12));
        for (int b = 0; b < N_PHYS_BLK; ++b) {
            blk[b].wq = map(M.blk[b].wq); blk[b].wk = map(M.blk[b].wk); blk[b].wv = map(M.blk[b].wv);
            blk[b].wo = map(M.blk[b].wo); blk[b].wg = map(M.blk[b].wg); blk[b].wu = map(M.blk[b].wu); blk[b].wd = map(M.blk[b].wd);
            blk[b].ln1 = reinterpret_cast<const int16_t*>(map(M.blk[b].ln1));
            blk[b].ln2 = reinterpret_cast<const int16_t*>(map(M.blk[b].ln2));
            blk[b].c_eff = reinterpret_cast<const int16_t*>(map(M.blk[b].c_eff));
            blk[b].qs = reinterpret_cast<const int16_t*>(map(M.blk[b].qs));
            blk[b].kura_k = reinterpret_cast<const int16_t*>(map(M.blk[b].kura_k));
            blk[b].gamma_v11f = reinterpret_cast<const int16_t*>(map(M.blk[b].gamma_v11f));
        }
        for (int m = 0; m < N_UP_M; ++m) {
            clr[m].W_cl = map(M.clr[m].W_cl);
            clr[m].bias = reinterpret_cast<const int16_t*>(map(M.clr[m].bias));
        }
        for (int b = 0; b < N_MOE_B; ++b) {
            moe[b].ln = reinterpret_cast<const int16_t*>(map(M.moe[b].ln));
            moe[b].P = map(M.moe[b].P); moe[b].K1 = map(M.moe[b].K1); moe[b].K2 = map(M.moe[b].K2);
            moe[b].U = map(M.moe[b].U); moe[b].V = map(M.moe[b].V); moe[b].alpha = map(M.moe[b].alpha);
            moe[b].gate_sc = reinterpret_cast<const int16_t*>(map(M.moe[b].gate_sc));
            moe[b].b1 = reinterpret_cast<const int16_t*>(map(M.moe[b].b1));
            moe[b].b2 = reinterpret_cast<const int16_t*>(map(M.moe[b].b2));
        }
        w_up_inj = reinterpret_cast<const int16_t*>(map(M.w_up_inj));
        ln_out = reinterpret_cast<const int16_t*>(map(M.ln_out));
        sc_out = reinterpret_cast<const int16_t*>(map(M.sc_out));
        b_out = reinterpret_cast<const int16_t*>(map(M.b_out));
    }
};

// Pure-integer CUDA kernels (ZERO float instructions inside any k_int_* kernel!)
__global__ void k_int_emb_gather(const uint8_t* emb_2p, int tok, int sh_emb, int32_t* out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    int bp = D / 8;
    const uint8_t* row = emb_2p + size_t(tok) * (D / 2 + 2);
    uint16_t su = uint16_t(row[4 * bp]) | (uint16_t(row[4 * bp + 1]) << 8);
    int by = c >> 3; uint8_t bit = uint8_t(1u << (c & 7));
    int64_t q = 0;
    if (row[by] & bit) q += 2;
    if (row[bp + by] & bit) q -= 2;
    if (row[2*bp + by] & bit) q += 1;
    if (row[3*bp + by] & bit) q -= 1;
    out[c] = int32_t(shl_or_asr_i64(q * int64_t(su) * Q12, 15 - sh_emb));
}
__global__ void k_int_rmsnorm(const int32_t* x, const int16_t* w, int32_t* y, int dim) {
    if (threadIdx.x == 0 && blockIdx.x == 0) qi_rmsnorm(x, w, y, dim);
}
__global__ void k_int_quant_act(const int32_t* x, uint8_t* xp, uint8_t* xn, int32_t* q_out, int32_t* sc_out,
                                int cols, int ap, int rm) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *sc_out = qi_quant_act(x, xp, xn, q_out, cols, ap, rm);
}
__global__ void k_int_matvec_1p(const uint8_t* W, const uint8_t* xp, const uint8_t* xn, const int32_t* sc,
                                int32_t* y, int rows, int cols, int ap, int sh) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    y[r] = qi_matvec_1p_row(W + size_t(r) * (cols / 4 + 2), xp, xn, cols, ap, *sc, int8_t(sh));
}
__global__ void k_int_matvec_2p(const uint8_t* W, const uint8_t* xp, const uint8_t* xn, const int32_t* sc,
                                int32_t* y, int rows, int cols, int ap, int sh) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    y[r] = qi_matvec_2p_row(W + size_t(r) * (cols / 2 + 2), xp, xn, cols, ap, *sc, int8_t(sh));
}
__global__ void k_int_rotor_step(int32_t* R_blk, const int16_t* qs, const int16_t* kk, int slot_pos) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || slot_pos <= 0) return;
    int64_t cbar = 0, sbar = 0;
    for (int j = 0; j < H_S3; ++j) { cbar += R_blk[j*4+0]; sbar += R_blk[j*4+1]; }
    cbar /= H_S3; sbar /= H_S3;
    __shared__ int32_t nxt[H_S3][4];
    for (int h = 0; h < H_S3; ++h) {
        int64_t rx = R_blk[h*4+0], ry = R_blk[h*4+1], rz = R_blk[h*4+2], rw = R_blk[h*4+3];
        int64_t tau = (int64_t(kk[h]) * (sbar * rx - cbar * ry)) >> 30;
        int64_t r0, r1, r2, r3, t0, t1, t2, t3;
        qmul_q15(rx, ry, rz, rw, qs[h*4+0], qs[h*4+1], qs[h*4+2], qs[h*4+3], r0, r1, r2, r3);
        qmul_q15(Q15_UNIT, tau, 0, 0, r0, r1, r2, r3, t0, t1, t2, t3);
        uint64_t n2 = uint64_t(t0*t0 + t1*t1 + t2*t2 + t3*t3);
        int64_t n = int64_t(isqrt64(n2)); if (n < 1) n = 1;
        nxt[h][0] = int32_t((t0 * Q15_UNIT) / n);
        nxt[h][1] = int32_t((t1 * Q15_UNIT) / n);
        nxt[h][2] = int32_t((t2 * Q15_UNIT) / n);
        nxt[h][3] = int32_t((t3 * Q15_UNIT) / n);
    }
    for (int i = 0; i < H_S3 * 4; ++i) R_blk[i] = nxt[i >> 2][i & 3];
}
__global__ void k_int_rotor_apply(const int32_t* Q, const int32_t* K, const int32_t* R_blk, int32_t* Qr, int32_t* Kr) {
    int hb = blockIdx.x * blockDim.x + threadIdx.x;
    if (hb >= H_S3 * NB_H) return;
    int h = hb / NB_H, o = hb * 4;
    int64_t rx = R_blk[h*4+0], ry = R_blk[h*4+1], rz = R_blk[h*4+2], rw = R_blk[h*4+3];
    int64_t x0, x1, x2, x3;
    qmul_q15(rx, ry, rz, rw, Q[o], Q[o+1], Q[o+2], Q[o+3], x0, x1, x2, x3);
    Qr[o] = int32_t(x0); Qr[o+1] = int32_t(x1); Qr[o+2] = int32_t(x2); Qr[o+3] = int32_t(x3);
    qmul_q15(rx, ry, rz, rw, K[o], K[o+1], K[o+2], K[o+3], x0, x1, x2, x3);
    Kr[o] = int32_t(x0); Kr[o+1] = int32_t(x1); Kr[o+2] = int32_t(x2); Kr[o+3] = int32_t(x3);
}
__global__ void k_int_2i_encode(const int32_t* Qr, const int32_t* Kr, const int8_t* za, const int8_t* zb, const uint8_t* coset,
                                uint8_t* qi, int32_t* qg, uint8_t* ki_ring, int32_t* kg_ring) {
    int hb = blockIdx.x * blockDim.x + threadIdx.x;
    if (hb >= H_S3 * NB_H) return;
    qi_encode_2i_block(Qr + hb * 4, za, zb, coset, qi[hb], qg[hb]);
    qi_encode_2i_block(Kr + hb * 4, za, zb, coset, ki_ring[hb], kg_ring[hb]);
}
__global__ void k_int_s3_v11f_head(
    const uint8_t* qi, const int32_t* qg, const int32_t* Qr, const int32_t* Kr, const int32_t* V,
    const uint8_t* k2i_hist, const int32_t* kg_hist, const int32_t* V_hist,
    const int16_t* c_eff, const uint8_t* rel_2i, const int16_t* gam_v11f,
    int32_t* v11_S_blk, int32_t* comb_out, int slot_pos
) {
    int h = blockIdx.x;
    if (h >= H_S3 || threadIdx.x != 0) return;
    int win_len = (slot_pos + 1 < S3_WIN) ? (slot_pos + 1) : S3_WIN;
    int j0 = slot_pos - win_len + 1;
    const int16_t* ch = c_eff + h * 9;
    __shared__ int64_t a[S3_WIN]; int64_t sum_a = 0;
    for (int i = 0; i < win_len; ++i) {
        int jr = (j0 + i) % S3_WIN;
        int64_t s_raw = 0;
        for (int b = 0; b < NB_H; ++b) {
            int hb = h * NB_H + b;
            uint8_t cls = rel_2i[int(qi[hb]) * 120 + int(k2i_hist[jr * (H_S3 * NB_H) + hb])];
            s_raw += int64_t(qg[hb]) * int64_t(kg_hist[jr * (H_S3 * NB_H) + hb]) * int64_t(ch[cls]);
        }
        int64_t sq12 = s_raw >> 24;
        int64_t sp = (sq12 > 0) ? ((sq12 > MAX_SP_Q12) ? MAX_SP_Q12 : sq12) : 0;
        a[i] = sp * sp; sum_a += a[i];
    }
    int64_t den = sum_a + S3_EPS_Q24;
    const int32_t* qt = Qr + h * HD;
    const int32_t* kt = Kr + h * HD;
    const int32_t* vt = V + h * HD;
    uint64_t kn2 = uint64_t(V11_EPS_Q24), qn2 = uint64_t(V11_EPS_Q24);
    for (int j = 0; j < HD; ++j) {
        kn2 += uint64_t(int64_t(kt[j]) * int64_t(kt[j]));
        qn2 += uint64_t(int64_t(qt[j]) * int64_t(qt[j]));
    }
    int64_t krms = int64_t(isqrt64(kn2)); if (krms < 1) krms = 1;
    int64_t qrms = int64_t(isqrt64(qn2)); if (qrms < 1) qrms = 1;
    __shared__ int64_t kh[HD], qh[HD];
    for (int j = 0; j < HD; ++j) {
        kh[j] = (int64_t(kt[j]) * Q12) / krms;
        qh[j] = (int64_t(qt[j]) * Q12) / qrms;
    }
    int64_t gam = int64_t(gam_v11f[h]);
    for (int i = 0; i < HD; ++i) {
        int col = h * HD + i;
        int64_t acc = 0;
        for (int s = 0; s < win_len; ++s) if (a[s] > 0) acc += a[s] * int64_t(V_hist[((j0 + s) % S3_WIN) * R_ATTN + col]);
        int32_t s3_v = int32_t(acc / den);

        int32_t* st = v11_S_blk + (h * HD + i) * HD;
        int64_t pred = 0;
        for (int j = 0; j < HD; ++j) pred += (int64_t(st[j]) * kh[j]) >> 12;
        int64_t err = int64_t(vt[i]) - pred;
        int64_t z = (err < 0) ? -err : err;
        int64_t u = z >> 4; if (u > 16384) u = 16384;
        int64_t u3 = u * u * u;
        int64_t beta_q15 = (u3 * 16384LL) / (16777216LL + u3);
        int64_t mi = (beta_q15 * err) >> 15;
        int64_t y = 0;
        for (int j = 0; j < HD; ++j) {
            int64_t ns = ((gam * int64_t(st[j])) >> 15) + ((mi * kh[j]) >> 12);
            ns = clamp_i64(ns, -MAX_ST_Q12, MAX_ST_Q12);
            st[j] = int32_t(ns);
            y += (ns * qh[j]) >> 12;
        }
        comb_out[col] = s3_v + int32_t(y);
    }
}
__global__ void k_int_add(const int32_t* a, const int32_t* b, int32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
__global__ void k_int_relu2_gate(const int32_t* fg, const int32_t* fu, int32_t* fh, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t g = (fg[i] > 0) ? clamp_i64(fg[i], 0, 16777216LL) : 0;
    int64_t u = clamp_i64(fu[i], -67108864LL, 67108864LL);
    int64_t r2 = (g * g) >> 12;
    fh[i] = int32_t(clamp_i64((r2 * u) >> 12, -2147483647LL, 2147483647LL));
}
__global__ void k_int_pk_route(const int32_t* s1, const int32_t* s2, const int16_t* b1, const int16_t* b2,
                               const int16_t* sig_lut, int16_t* e_out, int32_t* wk_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    __shared__ int ti1[4], ti2[4];
    __shared__ int64_t tv1[4], tv2[4];
    for (int m = 0; m < 4; ++m) { ti1[m]=0; ti2[m]=0; tv1[m]=-1LL<<60; tv2[m]=-1LL<<60; }
    for (int i = 0; i < N_2I; ++i) {
        int64_t sc = int64_t(s1[i]) + int64_t(b1[i]);
        if (sc > tv1[3]) {
            int p = 3; while (p > 0 && sc > tv1[p-1]) { tv1[p] = tv1[p-1]; ti1[p] = ti1[p-1]; p--; }
            tv1[p] = sc; ti1[p] = i;
        }
    }
    for (int j = 0; j < N_2I; ++j) {
        int64_t sc = int64_t(s2[j]) + int64_t(b2[j]);
        if (sc > tv2[3]) {
            int p = 3; while (p > 0 && sc > tv2[p-1]) { tv2[p] = tv2[p-1]; ti2[p] = ti2[p-1]; p--; }
            tv2[p] = sc; ti2[p] = j;
        }
    }
    int bi0=ti1[0], bj0=ti2[0], bi1=ti1[0], bj1=ti2[1];
    int64_t bs0=-1LL<<60, bs1=-1LL<<60;
    for (int a=0;a<4;++a) for (int b=0;b<4;++b) {
        int64_t sc = tv1[a] + tv2[b];
        if (sc > bs0) { bs1=bs0; bi1=bi0; bj1=bj0; bs0=sc; bi0=ti1[a]; bj0=ti2[b]; }
        else if (sc > bs1) { bs1=sc; bi1=ti1[a]; bj1=ti2[b]; }
    }
    e_out[0]=int16_t(bi0); e_out[1]=int16_t(bj0); e_out[2]=int16_t(bi1); e_out[3]=int16_t(bj1);
    wk_out[0] = int32_t(sig_lut_q12(sig_lut, s1[bi0] + s2[bj0]));
    wk_out[1] = int32_t(sig_lut_q12(sig_lut, s1[bi1] + s2[bj1]));
}
__global__ void k_int_moe_h(
    const uint8_t* U, const uint8_t* V, const uint8_t* alpha,
    const uint8_t* xp, const uint8_t* xn, const int32_t* asc,
    const int16_t* e_idx, int ap, int sh_u, int sh_v, int sh_al, int64_t* h_sc
) {
    int k = blockIdx.x, r = threadIdx.x;
    if (k >= K_MOE || r >= R_E) return;
    int bi = e_idx[k * 2 + 0], bj = e_idx[k * 2 + 1], eid = bi * N_2I + bj;
    int bp = D / 8;
    const uint8_t* al_row = alpha + size_t(eid) * (R_E + 2);
    uint16_t al_su = uint16_t(al_row[R_E]) | (uint16_t(al_row[R_E + 1]) << 8);
    int32_t hp = qi_matvec_1p_row(U + (size_t(bi) * R_E + r) * (D / 4 + 2), xp, xn, D, ap, *asc, int8_t(sh_u));
    int64_t c = (hp > 0) ? clamp_i64(hp, 0, 16777216LL) : 0;
    int64_t ha = (c * c) >> 12;
    int64_t h = shl_or_asr_i64(ha * int64_t(int8_t(al_row[r])) * int64_t(al_su), 15 - sh_al);
    const uint8_t* vr = V + (size_t(bj) * R_E + r) * (D / 4 + 2);
    uint16_t vsu = uint16_t(vr[2 * bp]) | (uint16_t(vr[2 * bp + 1]) << 8);
    h_sc[k * R_E + r] = shl_or_asr_i64(h * int64_t(vsu), 15 - sh_v);
}
__global__ void k_int_moe_v_apply(
    const int32_t* x_in, const uint8_t* V, const int64_t* h_sc, const int16_t* e_idx,
    const int32_t* wk, const int16_t* gate_sc, int32_t* x_out
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    int bp = D / 8, by = d >> 3; uint8_t bit = uint8_t(1u << (d & 7));
    int64_t ysum = 0;
    for (int k = 0; k < K_MOE; ++k) {
        int bj = e_idx[k * 2 + 1];
        int64_t sum = 0;
        for (int r = 0; r < R_E; ++r) {
            const uint8_t* vr = V + (size_t(bj) * R_E + r) * (D / 4 + 2);
            if (vr[by] & bit) sum += h_sc[k * R_E + r];
            else if (vr[bp + by] & bit) sum -= h_sc[k * R_E + r];
        }
        ysum += (int64_t(wk[k]) * sum) >> 12;
    }
    x_out[d] = x_in[d] + int32_t((int64_t(gate_sc[d]) * ysum) >> 12);
}
__global__ void k_int_cl_pick(const int32_t* logits, const int16_t* bias, const int16_t* sig_lut,
                              uint8_t* frame_out, int32_t* fg_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int bf = 0; int64_t bs = -1LL << 60; int32_t bl = 0;
    for (int f = 0; f < N_CL; ++f) {
        int64_t sc = int64_t(logits[f]) + int64_t(bias[f]);
        if (sc > bs) { bs = sc; bf = f; bl = logits[f]; }
    }
    *frame_out = uint8_t(bf);
    *fg_out = int32_t(sig_lut_q12(sig_lut, bl));
}
__global__ void k_int_cl_perm(const int32_t* x, int32_t* y, const uint8_t* perm, const int8_t* sign,
                              const uint8_t* inv, const uint8_t* frame_p, int use_inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    int f = int(*frame_p); if (use_inv) f = int(inv[f]);
    int sl = i & ~7, j = i & 7;
    int32_t v = x[sl + int(perm[f * 8 + j])];
    y[i] = (sign[f * 8 + j] >= 0) ? v : -v;
}
__global__ void k_int_cl_blend(const int32_t* hu, const int32_t* u, const int32_t* fg_p, int32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    int64_t g = int64_t(*fg_p);
    out[i] = hu[i] + int32_t((g * (int64_t(u[i]) - int64_t(hu[i]))) >> 12);
}
__global__ void k_int_pool_acc(const int32_t* bot, int32_t* acc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) acc[i] += bot[i];
}
__global__ void k_int_pool_fin(int32_t* acc, int32_t* hu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) { hu[i] = acc[i] >> 4; acc[i] = 0; }
}
__global__ void k_int_causal_inj(const int32_t* bot, const int32_t* up, const int16_t* w_inj, int has_up, int32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) out[i] = has_up ? (bot[i] + int32_t((int64_t(w_inj[i]) * int64_t(up[i])) >> 12)) : bot[i];
}
__global__ void k_int_final_center(const int32_t* hn, const int16_t* sc, const int16_t* b, const int16_t* hbar, int32_t* hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) hc[i] = int32_t((int64_t(hn[i]) * int64_t(sc[i])) >> 12) + int32_t(b[i]) - int32_t(hbar[i]);
}
__global__ void k_int_pq_lut(const int32_t* zq, const int8_t* cent, const uint16_t* csc, const int32_t* zsc,
                             int8_t* ti8, int32_t* bmul_out, int64_t* tf_tmp, uint64_t* mx_out, int sh_cent, uint32_t bv_shift) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t mx = qi_pq_stage1_build_lut(zq, cent, csc, ti8, tf_tmp);
    *mx_out = mx;
    *bmul_out = qi_pq_b_mul(mx, *zsc, int8_t(sh_cent), bv_shift);
}
__global__ void k_int_pq_score_all(const int8_t* ti8, const uint8_t* pq_codes, const int16_t* bvocab,
                                   const int32_t* bmul, int32_t* s1_out) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V32) return;
    int tile = v >> 4, lane = v & 15;
    const uint8_t* tp = pq_codes + size_t(tile) * 64 * 16;
    int32_t acc = 0;
    for (int bp = 0; bp < 64; ++bp) {
        uint8_t pk = tp[bp * 16 + lane];
        acc += int32_t(ti8[(2 * bp) * 16 + (pk & 0x0F)]);
        acc += int32_t(ti8[(2 * bp + 1) * 16 + (pk >> 4)]);
    }
    int32_t ba = int32_t((int64_t(bvocab[v]) * int64_t(*bmul)) >> 16);
    s1_out[v] = acc + ba;
}
__global__ void k_int_add_bvocab_q12(int32_t* logits, const int16_t* bvocab, uint32_t bv_shift) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V32) return;
    logits[v] += int32_t(shl_or_asr_i64(int64_t(bvocab[v]), int(bv_shift) - 12));
}
__global__ void k_int_reset_rot(int32_t* R_all) {
    int bh = blockIdx.x * blockDim.x + threadIdx.x;
    if (bh >= N_PHYS_BLK * H_S3) return;
    R_all[bh * 4 + 0] = Q15_UNIT;
    R_all[bh * 4 + 1] = 0; R_all[bh * 4 + 2] = 0; R_all[bh * 4 + 3] = 0;
}

struct GpuIntState {
    int pos = 0; bool has_up = false;
    int32_t *R_rot, *k_g, *V_hist, *v11_S, *bot_pool_acc, *up_state;
    uint8_t* k_2i;
    // Scratch
    int32_t *x, *bot_out, *tmp0, *tmp1, *xn, *Q, *K, *V, *Qr, *Kr, *comb, *ao, *xmid, *fg, *fu, *fh, *fd;
    int32_t *z_pk, *s1_pk, *s2_pk, *wk, *asc, *zsc, *cl_logits, *cl_fg, *hu, *hcl_in, *hcl_out, *hblend;
    int32_t *hn, *hc, *Z, *Zq, *bmul, *pq_s1, *logits_all;
    int64_t *h_sc, *tf_tmp;
    uint64_t *mx_tf;
    uint8_t *xp, *xng, *zp0, *zn0, *zp1, *zn1, *qi, *cl_frame;
    int32_t *qg;
    int16_t *e_idx;
    int8_t *ti8;

    void alloc() {
        CK(cudaMalloc(&R_rot, N_PHYS_BLK * H_S3 * 4 * 4));
        CK(cudaMalloc(&k_2i, N_PHYS_BLK * S3_WIN * H_S3 * NB_H));
        CK(cudaMalloc(&k_g, N_PHYS_BLK * S3_WIN * H_S3 * NB_H * 4));
        CK(cudaMalloc(&V_hist, size_t(N_PHYS_BLK) * S3_WIN * R_ATTN * 4));
        CK(cudaMalloc(&v11_S, size_t(N_PHYS_BLK) * H_S3 * HD * HD * 4));
        CK(cudaMalloc(&bot_pool_acc, D * 4));
        CK(cudaMalloc(&up_state, D * 4));

        CK(cudaMalloc(&x, D*4)); CK(cudaMalloc(&bot_out, D*4)); CK(cudaMalloc(&tmp0, D*4)); CK(cudaMalloc(&tmp1, D*4));
        CK(cudaMalloc(&xn, D*4)); CK(cudaMalloc(&Q, R_ATTN*4)); CK(cudaMalloc(&K, R_ATTN*4)); CK(cudaMalloc(&V, R_ATTN*4));
        CK(cudaMalloc(&Qr, R_ATTN*4)); CK(cudaMalloc(&Kr, R_ATTN*4)); CK(cudaMalloc(&comb, R_ATTN*4));
        CK(cudaMalloc(&ao, D*4)); CK(cudaMalloc(&xmid, D*4)); CK(cudaMalloc(&fg, S_INTER*4)); CK(cudaMalloc(&fu, S_INTER*4));
        CK(cudaMalloc(&fh, S_INTER*4)); CK(cudaMalloc(&fd, D*4));
        CK(cudaMalloc(&z_pk, R_PK*4)); CK(cudaMalloc(&s1_pk, N_2I*4)); CK(cudaMalloc(&s2_pk, N_2I*4));
        CK(cudaMalloc(&wk, 8)); CK(cudaMalloc(&asc, 4)); CK(cudaMalloc(&zsc, 4));
        CK(cudaMalloc(&cl_logits, N_CL*4)); CK(cudaMalloc(&cl_fg, 4));
        CK(cudaMalloc(&hu, D*4)); CK(cudaMalloc(&hcl_in, D*4)); CK(cudaMalloc(&hcl_out, D*4)); CK(cudaMalloc(&hblend, D*4));
        CK(cudaMalloc(&hn, D*4)); CK(cudaMalloc(&hc, D*4)); CK(cudaMalloc(&Z, RO_DIM*4)); CK(cudaMalloc(&Zq, RO_DIM*4));
        CK(cudaMalloc(&bmul, 4)); CK(cudaMalloc(&pq_s1, V32*4)); CK(cudaMalloc(&logits_all, V32*4));
        CK(cudaMalloc(&h_sc, K_MOE * R_E * 8));
        CK(cudaMalloc(&tf_tmp, PQ_B * PQ_K * 8));
        CK(cudaMalloc(&mx_tf, 8));
        CK(cudaMalloc(&xp, 4*(D/8))); CK(cudaMalloc(&xng, 4*(D/8)));
        CK(cudaMalloc(&zp0, 4*(R_PK2/8))); CK(cudaMalloc(&zn0, 4*(R_PK2/8)));
        CK(cudaMalloc(&zp1, 4*(R_PK2/8))); CK(cudaMalloc(&zn1, 4*(R_PK2/8)));
        CK(cudaMalloc(&qi, H_S3*NB_H)); CK(cudaMalloc(&cl_frame, 1));
        CK(cudaMalloc(&qg, H_S3*NB_H*4)); CK(cudaMalloc(&e_idx, 8)); CK(cudaMalloc(&ti8, PQ_B*PQ_K));
    }
    void reset() {
        pos = 0; has_up = false;
        CK(cudaMemset(k_2i, 0, N_PHYS_BLK * S3_WIN * H_S3 * NB_H));
        CK(cudaMemset(k_g, 0, N_PHYS_BLK * S3_WIN * H_S3 * NB_H * 4));
        CK(cudaMemset(V_hist, 0, size_t(N_PHYS_BLK) * S3_WIN * R_ATTN * 4));
        CK(cudaMemset(v11_S, 0, size_t(N_PHYS_BLK) * H_S3 * HD * HD * 4));
        CK(cudaMemset(bot_pool_acc, 0, D * 4));
        CK(cudaMemset(up_state, 0, D * 4));
        k_int_reset_rot<<<1, N_PHYS_BLK * H_S3>>>(R_rot);
    }
};

static void gpu_block_fwd(const GpuPacked& G, int bi, int slot_pos, GpuIntState& S, const int32_t* d_in, int32_t* d_out) {
    const auto& bp = G.blk[bi]; const auto* sh = G.hdr.sh_blk_w[bi];
    int AP = int(G.hdr.act_planes), RM = int(G.hdr.act_rms_mult);
    int ring = slot_pos % S3_WIN;
    k_int_rmsnorm<<<1, 1>>>(d_in, bp.ln1, S.xn, D);
    k_int_quant_act<<<1, 1>>>(S.xn, S.xp, S.xng, nullptr, S.asc, D, AP, RM);
    k_int_matvec_1p<<<R_ATTN/128, 128>>>(bp.wq, S.xp, S.xng, S.asc, S.Q, R_ATTN, D, AP, sh[0]);
    k_int_matvec_1p<<<R_ATTN/128, 128>>>(bp.wk, S.xp, S.xng, S.asc, S.K, R_ATTN, D, AP, sh[1]);
    k_int_matvec_1p<<<R_ATTN/128, 128>>>(bp.wv, S.xp, S.xng, S.asc, S.V, R_ATTN, D, AP, sh[2]);
    k_int_rotor_step<<<1, 1>>>(S.R_rot + bi * H_S3 * 4, bp.qs, bp.kura_k, slot_pos);
    k_int_rotor_apply<<<1, H_S3 * NB_H>>>(S.Q, S.K, S.R_rot + bi * H_S3 * 4, S.Qr, S.Kr);
    uint8_t* k2i_r = S.k_2i + (size_t(bi) * S3_WIN + ring) * H_S3 * NB_H;
    int32_t* kg_r = S.k_g + (size_t(bi) * S3_WIN + ring) * H_S3 * NB_H;
    k_int_2i_encode<<<1, H_S3 * NB_H>>>(S.Qr, S.Kr, G.za_2i, G.zb_2i, G.coset_2i, S.qi, S.qg, k2i_r, kg_r);
    CK(cudaMemcpy(S.V_hist + (size_t(bi) * S3_WIN + ring) * R_ATTN, S.V, R_ATTN * 4, cudaMemcpyDeviceToDevice));
    k_int_s3_v11f_head<<<H_S3, 1>>>(S.qi, S.qg, S.Qr, S.Kr, S.V,
                                    S.k_2i + size_t(bi) * S3_WIN * H_S3 * NB_H,
                                    S.k_g + size_t(bi) * S3_WIN * H_S3 * NB_H,
                                    S.V_hist + size_t(bi) * S3_WIN * R_ATTN,
                                    bp.c_eff, G.rel_2i, bp.gamma_v11f,
                                    S.v11_S + size_t(bi) * H_S3 * HD * HD, S.comb, slot_pos);
    k_int_quant_act<<<1, 1>>>(S.comb, S.xp, S.xng, nullptr, S.asc, R_ATTN, AP, RM);
    k_int_matvec_1p<<<D/128, 128>>>(bp.wo, S.xp, S.xng, S.asc, S.ao, D, R_ATTN, AP, sh[3]);
    k_int_add<<<D/256, 256>>>(d_in, S.ao, S.xmid, D);
    k_int_rmsnorm<<<1, 1>>>(S.xmid, bp.ln2, S.xn, D);
    k_int_quant_act<<<1, 1>>>(S.xn, S.xp, S.xng, nullptr, S.asc, D, AP, RM);
    k_int_matvec_1p<<<S_INTER/128, 128>>>(bp.wg, S.xp, S.xng, S.asc, S.fg, S_INTER, D, AP, sh[4]);
    k_int_matvec_1p<<<S_INTER/128, 128>>>(bp.wu, S.xp, S.xng, S.asc, S.fu, S_INTER, D, AP, sh[5]);
    k_int_relu2_gate<<<S_INTER/128, 128>>>(S.fg, S.fu, S.fh, S_INTER);
    k_int_quant_act<<<1, 1>>>(S.fh, S.xp, S.xng, nullptr, S.asc, S_INTER, AP, RM);
    k_int_matvec_1p<<<D/128, 128>>>(bp.wd, S.xp, S.xng, S.asc, S.fd, D, S_INTER, AP, sh[6]);
    k_int_add<<<D/256, 256>>>(S.xmid, S.fd, d_out, D);
}

static void gpu_moe_fwd(const GpuPacked& G, int mi, GpuIntState& S, const int32_t* d_in, int32_t* d_out, int16_t e_out[4]) {
    const auto& mp = G.moe[mi];
    int AP = int(G.hdr.act_planes), RM = int(G.hdr.act_rms_mult);
    k_int_rmsnorm<<<1, 1>>>(d_in, mp.ln, S.xn, D);
    k_int_quant_act<<<1, 1>>>(S.xn, S.xp, S.xng, nullptr, S.asc, D, AP, RM);
    k_int_matvec_1p<<<R_PK/64, 64>>>(mp.P, S.xp, S.xng, S.asc, S.z_pk, R_PK, D, AP, G.hdr.sh_moe_P[mi]);
    k_int_quant_act<<<1, 1>>>(S.z_pk, S.zp0, S.zn0, nullptr, S.zsc, R_PK2, AP, RM);
    k_int_matvec_1p<<<(N_2I+63)/64, 64>>>(mp.K1, S.zp0, S.zn0, S.zsc, S.s1_pk, N_2I, R_PK2, AP, G.hdr.sh_moe_K1[mi]);
    k_int_quant_act<<<1, 1>>>(S.z_pk + R_PK2, S.zp1, S.zn1, nullptr, S.zsc, R_PK2, AP, RM);
    k_int_matvec_1p<<<(N_2I+63)/64, 64>>>(mp.K2, S.zp1, S.zn1, S.zsc, S.s2_pk, N_2I, R_PK2, AP, G.hdr.sh_moe_K2[mi]);
    k_int_pk_route<<<1, 1>>>(S.s1_pk, S.s2_pk, mp.b1, mp.b2, G.sig_lut, S.e_idx, S.wk);
    k_int_moe_h<<<K_MOE, R_E>>>(mp.U, mp.V, mp.alpha, S.xp, S.xng, S.asc, S.e_idx, AP,
                                G.hdr.sh_moe_U[mi], G.hdr.sh_moe_V[mi], G.hdr.sh_moe_alpha[mi], S.h_sc);
    k_int_moe_v_apply<<<D/128, 128>>>(d_in, mp.V, S.h_sc, S.e_idx, S.wk, mp.gate_sc, d_out);
    if (e_out) CK(cudaMemcpy(e_out, S.e_idx, 8, cudaMemcpyDeviceToHost));
}

static StepTrace gpu_step(const GpuPacked& G, GpuIntState& S, int tok, std::vector<int32_t>* out_all_logits = nullptr,
                          std::vector<int32_t>* out_all_s1 = nullptr, double* out_s1_unit = nullptr) {
    StepTrace tr;
    for (int b = 0; b < N_MOE_B; ++b) for (int k = 0; k < 4; ++k) tr.moe_e[b][k] = -1;
    int AP = int(G.hdr.act_planes), RM = int(G.hdr.act_rms_mult);
    k_int_emb_gather<<<D/256, 256>>>(G.emb_2p, tok, G.hdr.sh_emb, S.x);
    gpu_block_fwd(G, 0, S.pos, S, S.x, S.bot_out);
    k_int_pool_acc<<<D/256, 256>>>(S.bot_out, S.bot_pool_acc);
    k_int_causal_inj<<<D/256, 256>>>(S.bot_out, S.up_state, G.w_up_inj, S.has_up ? 1 : 0, S.tmp0);
    gpu_block_fwd(G, 3, S.pos, S, S.tmp0, S.tmp1);
    gpu_moe_fwd(G, N_UP_M, S, S.tmp1, S.tmp0, tr.moe_e[N_UP_M]);
    gpu_block_fwd(G, 4, S.pos, S, S.tmp0, S.tmp1);
    k_int_rmsnorm<<<1, 1>>>(S.tmp1, G.ln_out, S.hn, D);
    k_int_final_center<<<D/256, 256>>>(S.hn, G.sc_out, G.b_out, G.hbar_q12, S.hc);
    k_int_quant_act<<<1, 1>>>(S.hc, S.xp, S.xng, nullptr, S.asc, D, AP, RM);
    k_int_matvec_2p<<<RO_DIM/128, 128>>>(G.p_ro_2p, S.xp, S.xng, S.asc, S.Z, RO_DIM, D, AP, G.hdr.sh_p_ro);
    k_int_quant_act<<<1, 1>>>(S.Z, S.xp, S.xng, S.Zq, S.zsc, RO_DIM, AP, RM);
    k_int_pq_lut<<<1, 1>>>(S.Zq, G.pq_cent, G.pq_cent_sc, S.zsc, S.ti8, S.bmul, S.tf_tmp, S.mx_tf, G.hdr.sh_pq_cent, G.hdr.pq_bvocab_shift);
    k_int_pq_score_all<<<V32/256, 256>>>(S.ti8, G.pq_codes, G.bvocab_q12, S.bmul, S.pq_s1);
    k_int_matvec_2p<<<V32/256, 256>>>(G.w_ro_2p, S.xp, S.xng, S.zsc, S.logits_all, V32, RO_DIM, AP, G.hdr.sh_w_ro);
    k_int_add_bvocab_q12<<<V32/256, 256>>>(S.logits_all, G.bvocab_q12, G.hdr.pq_bvocab_shift);

    if (out_s1_unit) {
        uint64_t h_mx = 1; int32_t h_zsc = 1;
        CK(cudaMemcpy(&h_mx, S.mx_tf, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_zsc, S.zsc, 4, cudaMemcpyDeviceToHost));
        *out_s1_unit = (double(h_mx) / 127.0) * std::ldexp(1.0, int(G.hdr.sh_pq_cent) - 15) * (double(h_zsc) / double(Q12));
    }

    std::vector<int32_t> h_s1(V32), h_lg(V32);
    CK(cudaMemcpy(h_s1.data(), S.pq_s1, V32 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_lg.data(), S.logits_all, V32 * 4, cudaMemcpyDeviceToHost));
    if (out_all_logits) *out_all_logits = h_lg;
    if (out_all_s1) *out_all_s1 = h_s1;

    int32_t hs[PQ_M], ht[PQ_M]; int hsz = 0;
    for (int tk = 0; tk < V32; ++tk) {
        int32_t sc = h_s1[tk];
        if (hsz < PQ_M) {
            hs[hsz] = sc; ht[hsz] = tk;
            int c = hsz++;
            while (c > 0) {
                int p = (c - 1) >> 1;
                if (hs[c] < hs[p] || (hs[c] == hs[p] && ht[c] > ht[p])) {
                    std::swap(hs[c], hs[p]); std::swap(ht[c], ht[p]); c = p;
                } else break;
            }
        } else if (sc > hs[0] || (sc == hs[0] && tk < ht[0])) {
            hs[0] = sc; ht[0] = tk;
            int c = 0;
            while (true) {
                int l = (c << 1) + 1; if (l >= PQ_M) break;
                int sm = l, r = l + 1;
                if (r < PQ_M && (hs[r] < hs[l] || (hs[r] == hs[l] && ht[r] > ht[l]))) sm = r;
                if (hs[sm] < hs[c] || (hs[sm] == hs[c] && ht[sm] > ht[c])) {
                    std::swap(hs[c], hs[sm]); std::swap(ht[c], ht[sm]); c = sm;
                } else break;
            }
        }
    }
    int32_t best_l = -2147483647 - 1, best_t = 0;
    for (int i = 0; i < PQ_M; ++i) {
        int tk = ht[i]; int32_t lg = h_lg[tk];
        tr.pq_cands[i] = tk; tr.pq_logits[i] = lg;
        if (lg > best_l || (lg == best_l && tk < best_t)) { best_l = lg; best_t = tk; }
    }
    int ord[PQ_M]; for (int i = 0; i < PQ_M; ++i) ord[i] = i;
    std::sort(ord, ord + PQ_M, [&](int a, int b) { return tr.pq_cands[a] < tr.pq_cands[b]; });
    uint64_t hfnv = 14695981039346656037ULL;
    for (int i = 0; i < PQ_M; ++i) {
        hfnv = fnv1a_u32_step(hfnv, uint32_t(tr.pq_cands[ord[i]]));
        hfnv = fnv1a_u32_step(hfnv, uint32_t(tr.pq_logits[ord[i]]));
    }
    tr.best_tok = best_t; tr.best_logit = best_l; tr.top128_fnv = hfnv;

    if ((S.pos % CHUNK_S) == (CHUNK_S - 1)) {
        int c_pos = S.pos / CHUNK_S;
        k_int_pool_fin<<<D/256, 256>>>(S.bot_pool_acc, S.hu);
        for (int m = 0; m < N_UP_M; ++m) {
            k_int_quant_act<<<1, 1>>>(S.hu, S.xp, S.xng, nullptr, S.asc, D, AP, RM);
            k_int_matvec_1p<<<N_CL/32, 32>>>(G.clr[m].W_cl, S.xp, S.xng, S.asc, S.cl_logits, N_CL, D, AP, G.hdr.sh_cl_w[m]);
            k_int_cl_pick<<<1, 1>>>(S.cl_logits, G.clr[m].bias, G.sig_lut, S.cl_frame, S.cl_fg);
            CK(cudaMemcpy(&tr.cl_frames[m], S.cl_frame, 1, cudaMemcpyDeviceToHost));
            k_int_cl_perm<<<D/256, 256>>>(S.hu, S.hcl_in, G.cl_perm, G.cl_sign, G.cl_inv, S.cl_frame, 0);
            gpu_block_fwd(G, 1 + (m & 1), c_pos, S, S.hcl_in, S.hcl_out);
            k_int_cl_perm<<<D/256, 256>>>(S.hcl_out, S.hcl_in, G.cl_perm, G.cl_sign, G.cl_inv, S.cl_frame, 1);
            k_int_cl_blend<<<D/256, 256>>>(S.hu, S.hcl_in, S.cl_fg, S.hblend);
            gpu_moe_fwd(G, m, S, S.hblend, S.hu, tr.moe_e[m]);
        }
        CK(cudaMemcpy(S.up_state, S.hu, D * 4, cudaMemcpyDeviceToDevice));
        S.has_up = true;
    }
    S.pos++;
    return tr;
}

// -----------------------------------------------------------------------------
// Evaluation (--eval-val) & Parity Golden Generation (--parity-gen)
// -----------------------------------------------------------------------------
static int run_eval_val(const std::string& path, const std::string& data_path, int override_ap, int override_rm) {
    PackedModel M; M.load(path);
    if (override_ap > 0) { M.hdr.act_planes = uint32_t(override_ap); M.hdr.act_rms_mult = uint32_t(override_rm); }
    GpuPacked G; G.upload(M);
    GpuIntState GS; GS.alloc();
    auto val_seqs = load_val_seqs(data_path);
    printf("=== TG1-B PURE-INTEGER VAL EVAL (%s, act_planes=%u, rms_mult=%u, seqs=%zu) ===\n",
           path.c_str(), M.hdr.act_planes, M.hdr.act_rms_mult, val_seqs.size());
    double sd = 0.0, sh = 0.0; int n1 = 0, n5 = 0, tot = 0, recall_hit = 0;
    std::vector<int32_t> h_lg, h_s1;
    std::vector<int> idx(V32);
    std::vector<double> hyb(V32);
    auto t0 = std::chrono::steady_clock::now();
    for (const auto& seq : val_seqs) {
        GS.reset();
        int np = int(seq.size()) - 1;
        for (int r = 0; r < np; ++r) {
            double s1_unit = 0.025;
            gpu_step(G, GS, seq[r], &h_lg, &h_s1, &s1_unit);
            int tgt = seq[r + 1];
            double mx = -1e30; int bi = 0, gt = 0;
            double tv = double(h_lg[tgt]) / double(Q12);
            for (int v = 0; v < V32; ++v) {
                double lv = double(h_lg[v]) / double(Q12);
                if (lv > mx) { mx = lv; bi = v; }
                if (lv > tv) gt++;
            }
            double se = 0.0;
            for (int v = 0; v < V32; ++v) se += std::exp(double(h_lg[v]) / double(Q12) - mx);
            sd += mx + std::log(std::max(se, 1e-300)) - tv;
            if (bi == tgt) n1++;
            if (gt < 5) n5++;

            std::iota(idx.begin(), idx.end(), 0);
            std::nth_element(idx.begin(), idx.begin() + PQ_M, idx.end(), [&](int a, int b) {
                return (h_s1[a] != h_s1[b]) ? (h_s1[a] > h_s1[b]) : (a < b);
            });
            for (int v = 0; v < V32; ++v) hyb[v] = double(h_s1[v]) * s1_unit;
            bool in_m = false;
            for (int i = 0; i < PQ_M; ++i) {
                int tk = idx[i];
                if (tk == bi) in_m = true;
                hyb[tk] = double(h_lg[tk]) / double(Q12);
            }
            if (in_m) recall_hit++;
            double hmx = -1e30;
            for (int v = 0; v < V32; ++v) if (hyb[v] > hmx) hmx = hyb[v];
            double hse = 0.0;
            for (int v = 0; v < V32; ++v) hse += std::exp(hyb[v] - hmx);
            sh += hmx + std::log(std::max(hse, 1e-300)) - hyb[tgt];
            tot++;
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[PURE-INT-VAL] AP=%u RM=%u n=%d t=%.1fs | dense_2P=%.4f pq_hyb=%.4f top1=%.2f%% top5=%.2f%% top1_in_M128=%.2f%%\n",
           M.hdr.act_planes, M.hdr.act_rms_mult, tot, el, sd/tot, sh/tot,
           100.0*n1/tot, 100.0*n5/tot, 100.0*recall_hit/tot);
    printf("  (FP32 STE ref TG1-canonical-4k: dense_2P=4.3490 pq_hyb=4.6203 top1=31.06%% top5=48.76%%)\n");
    return 0;
}

static int run_parity_gen(const std::string& path, const std::string& out_json, int n_gen) {
    PackedModel M; M.load(path);
    GpuPacked G; G.upload(M);
    CpuIntState CS; CS.reset();
    GpuIntState GS; GS.alloc(); GS.reset();

    std::vector<int> prompt = {1, 17, 42, 99, 7, 13, 255, 19};
    printf("=== TG1-B GPU == CPU PURE-INTEGER PARITY CHECK (%s, prompt=%zu, gen=%d) ===\n",
           path.c_str(), prompt.size(), n_gen);

    int last_tok = 1, mism = 0;
    for (int p : prompt) {
        auto ct = cpu_step(M, CS, p);
        auto gt = gpu_step(G, GS, p);
        bool ok = (ct.best_tok == gt.best_tok && ct.best_logit == gt.best_logit && ct.top128_fnv == gt.top128_fnv);
        if (!ok) { mism++; printf("  [MISMATCH prompt p=%d] cpu=(%d,%d,0x%016" PRIx64 ") gpu=(%d,%d,0x%016" PRIx64 ")\n",
                                  p, ct.best_tok, ct.best_logit, ct.top128_fnv, gt.best_tok, gt.best_logit, gt.top128_fnv); }
        last_tok = gt.best_tok;
    }
    std::vector<int> gen_toks;
    std::vector<int32_t> gen_logits;
    std::vector<std::string> gen_hashes;
    std::vector<std::array<int, N_UP_M>> cl_hist;
    std::vector<std::array<int, 20>> moe_hist;

    for (int s = 0; s < n_gen; ++s) {
        auto ct = cpu_step(M, CS, last_tok);
        auto gt = gpu_step(G, GS, last_tok);
        bool ok = (ct.best_tok == gt.best_tok && ct.best_logit == gt.best_logit && ct.top128_fnv == gt.top128_fnv);
        for (int m = 0; m < N_UP_M; ++m) if (ct.cl_frames[m] != gt.cl_frames[m]) ok = false;
        for (int b = 0; b < N_MOE_B; ++b) for (int k = 0; k < 4; ++k) if (ct.moe_e[b][k] != gt.moe_e[b][k]) ok = false;
        if (!ok) {
            mism++;
            printf("  [MISMATCH gen s=%d] cpu=(%d,%d,0x%016" PRIx64 ") gpu=(%d,%d,0x%016" PRIx64 ")\n",
                   s, ct.best_tok, ct.best_logit, ct.top128_fnv, gt.best_tok, gt.best_logit, gt.top128_fnv);
        }
        gen_toks.push_back(gt.best_tok);
        gen_logits.push_back(gt.best_logit);
        char hb[32]; snprintf(hb, sizeof(hb), "0x%016" PRIx64, gt.top128_fnv);
        gen_hashes.push_back(hb);
        std::array<int, N_UP_M> cf; for (int m = 0; m < N_UP_M; ++m) cf[m] = int(gt.cl_frames[m]);
        cl_hist.push_back(cf);
        std::array<int, 20> me; for (int b = 0; b < N_MOE_B; ++b) for (int k = 0; k < 4; ++k) me[b*4+k] = int(gt.moe_e[b][k]);
        moe_hist.push_back(me);
        last_tok = gt.best_tok;
    }

    printf("  GPU==CPU mismatches=%d / %zu steps | gen_head=", mism, prompt.size() + n_gen);
    for (int i = 0; i < std::min(12, n_gen); ++i) printf("%s%d", i ? "," : "", gen_toks[i]);
    printf("\n");
    if (mism > 0) { printf("=== TG1B_PARITY_GPU_CPU_FAIL ===\n"); return 2; }

    std::ofstream jfs(out_json);
    jfs << "{\n";
    jfs << "  \"model_file\": \"" << path << "\",\n";
    jfs << "  \"model_bytes\": " << M.hdr.total_bytes << ",\n";
    jfs << "  \"act_planes\": " << M.hdr.act_planes << ",\n";
    jfs << "  \"act_rms_mult\": " << M.hdr.act_rms_mult << ",\n";
    jfs << "  \"fnv_2i\": \"0x" << std::hex << std::setfill('0') << std::setw(16) << M.hdr.fnv_2i << std::dec << "\",\n";
    jfs << "  \"fnv_cl06\": \"0x" << std::hex << std::setfill('0') << std::setw(16) << M.hdr.fnv_cl06 << std::dec << "\",\n";
    jfs << "  \"fnv_sig_lut\": \"0x" << std::hex << std::setfill('0') << std::setw(16) << M.hdr.fnv_sig_lut << std::dec << "\",\n";
    jfs << "  \"prompt_ids\": [1,17,42,99,7,13,255,19],\n";
    jfs << "  \"gen_ids\": [";
    for (size_t i = 0; i < gen_toks.size(); ++i) jfs << (i ? "," : "") << gen_toks[i];
    jfs << "],\n  \"gen_logits_q12\": [";
    for (size_t i = 0; i < gen_logits.size(); ++i) jfs << (i ? "," : "") << gen_logits[i];
    jfs << "],\n  \"top128_fnv\": [";
    for (size_t i = 0; i < gen_hashes.size(); ++i) jfs << (i ? "," : "") << "\"" << gen_hashes[i] << "\"";
    jfs << "],\n  \"cl_frames\": [";
    for (size_t i = 0; i < cl_hist.size(); ++i) {
        jfs << (i ? "," : "") << "[";
        for (int m = 0; m < N_UP_M; ++m) jfs << (m ? "," : "") << cl_hist[i][m];
        jfs << "]";
    }
    jfs << "],\n  \"moe_experts\": [";
    for (size_t i = 0; i < moe_hist.size(); ++i) {
        jfs << (i ? "," : "") << "[";
        for (int j = 0; j < 20; ++j) jfs << (j ? "," : "") << moe_hist[i][j];
        jfs << "]";
    }
    jfs << "]\n}\n";
    printf("  wrote golden parity -> %s\n", out_json.c_str());
    printf("=== TG1B_PARITY_GPU_CPU_PASS ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Unquantized Q12 Pure-Integer Diagnostic (--diag-layers & --eval-val-q12)
// Isolates fixed-point scaling accuracy from INT4/INT5 activation quantization!
// -----------------------------------------------------------------------------
__device__ static inline int32_t qi_matvec_1p_q12_row(
    const uint8_t* w_row, const int32_t* x_q12, int cols, int8_t sh
) {
    int bp = cols >> 3;
    const uint8_t* wp = w_row;
    const uint8_t* wn = w_row + bp;
    uint16_t su = uint16_t(w_row[2 * bp]) | (uint16_t(w_row[2 * bp + 1]) << 8);
    int64_t dot = 0;
    for (int c = 0; c < cols; ++c) {
        int by = c >> 3; uint8_t bit = uint8_t(1u << (c & 7));
        if (wp[by] & bit) dot += int64_t(x_q12[c]);
        else if (wn[by] & bit) dot -= int64_t(x_q12[c]);
    }
    return int32_t(shl_or_asr_i64(dot * int64_t(su), 15 - int(sh)));
}
__device__ static inline int32_t qi_matvec_2p_q12_row(
    const uint8_t* w_row, const int32_t* x_q12, int cols, int8_t sh
) {
    int bp = cols >> 3;
    const uint8_t* wp1 = w_row;
    const uint8_t* wn1 = w_row + bp;
    const uint8_t* wp2 = w_row + 2 * bp;
    const uint8_t* wn2 = w_row + 3 * bp;
    uint16_t su = uint16_t(w_row[4 * bp]) | (uint16_t(w_row[4 * bp + 1]) << 8);
    int64_t d1 = 0, d2 = 0;
    for (int c = 0; c < cols; ++c) {
        int by = c >> 3; uint8_t bit = uint8_t(1u << (c & 7));
        int64_t xv = int64_t(x_q12[c]);
        if (wp1[by] & bit) d1 += xv; else if (wn1[by] & bit) d1 -= xv;
        if (wp2[by] & bit) d2 += xv; else if (wn2[by] & bit) d2 -= xv;
    }
    return int32_t(shl_or_asr_i64(((d1 << 1) + d2) * int64_t(su), 15 - int(sh)));
}
__global__ void k_int_matvec_1p_q12(const uint8_t* W, const int32_t* x, int32_t* y, int rows, int cols, int sh) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) y[r] = qi_matvec_1p_q12_row(W + size_t(r) * (cols / 4 + 2), x, cols, int8_t(sh));
}
__global__ void k_int_matvec_2p_q12(const uint8_t* W, const int32_t* x, int32_t* y, int rows, int cols, int sh) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) y[r] = qi_matvec_2p_q12_row(W + size_t(r) * (cols / 2 + 2), x, cols, int8_t(sh));
}
__global__ void k_int_moe_h_q12(
    const uint8_t* U, const uint8_t* V, const uint8_t* alpha,
    const int32_t* x, const int16_t* e_idx, int sh_u, int sh_v, int sh_al, int64_t* h_sc
) {
    int k = blockIdx.x, r = threadIdx.x;
    if (k >= K_MOE || r >= R_E) return;
    int bi = e_idx[k * 2 + 0], bj = e_idx[k * 2 + 1], eid = bi * N_2I + bj;
    int bp = D / 8;
    const uint8_t* al_row = alpha + size_t(eid) * (R_E + 2);
    uint16_t al_su = uint16_t(al_row[R_E]) | (uint16_t(al_row[R_E + 1]) << 8);
    int32_t hp = qi_matvec_1p_q12_row(U + (size_t(bi) * R_E + r) * (D / 4 + 2), x, D, int8_t(sh_u));
    int64_t c = (hp > 0) ? clamp_i64(hp, 0, 16777216LL) : 0;
    int64_t ha = (c * c) >> 12;
    int64_t h = shl_or_asr_i64(ha * int64_t(int8_t(al_row[r])) * int64_t(al_su), 15 - sh_al);
    const uint8_t* vr = V + (size_t(bj) * R_E + r) * (D / 4 + 2);
    uint16_t vsu = uint16_t(vr[2 * bp]) | (uint16_t(vr[2 * bp + 1]) << 8);
    h_sc[k * R_E + r] = shl_or_asr_i64(h * int64_t(vsu), 15 - sh_v);
}

static void gpu_block_fwd_q12(const GpuPacked& G, int bi, int slot_pos, GpuIntState& S, const int32_t* d_in, int32_t* d_out) {
    const auto& bp = G.blk[bi]; const auto* sh = G.hdr.sh_blk_w[bi];
    int ring = slot_pos % S3_WIN;
    k_int_rmsnorm<<<1, 1>>>(d_in, bp.ln1, S.xn, D);
    k_int_matvec_1p_q12<<<R_ATTN/128, 128>>>(bp.wq, S.xn, S.Q, R_ATTN, D, sh[0]);
    k_int_matvec_1p_q12<<<R_ATTN/128, 128>>>(bp.wk, S.xn, S.K, R_ATTN, D, sh[1]);
    k_int_matvec_1p_q12<<<R_ATTN/128, 128>>>(bp.wv, S.xn, S.V, R_ATTN, D, sh[2]);
    k_int_rotor_step<<<1, 1>>>(S.R_rot + bi * H_S3 * 4, bp.qs, bp.kura_k, slot_pos);
    k_int_rotor_apply<<<1, H_S3 * NB_H>>>(S.Q, S.K, S.R_rot + bi * H_S3 * 4, S.Qr, S.Kr);
    uint8_t* k2i_r = S.k_2i + (size_t(bi) * S3_WIN + ring) * H_S3 * NB_H;
    int32_t* kg_r = S.k_g + (size_t(bi) * S3_WIN + ring) * H_S3 * NB_H;
    k_int_2i_encode<<<1, H_S3 * NB_H>>>(S.Qr, S.Kr, G.za_2i, G.zb_2i, G.coset_2i, S.qi, S.qg, k2i_r, kg_r);
    CK(cudaMemcpy(S.V_hist + (size_t(bi) * S3_WIN + ring) * R_ATTN, S.V, R_ATTN * 4, cudaMemcpyDeviceToDevice));
    k_int_s3_v11f_head<<<H_S3, 1>>>(S.qi, S.qg, S.Qr, S.Kr, S.V,
                                    S.k_2i + size_t(bi) * S3_WIN * H_S3 * NB_H,
                                    S.k_g + size_t(bi) * S3_WIN * H_S3 * NB_H,
                                    S.V_hist + size_t(bi) * S3_WIN * R_ATTN,
                                    bp.c_eff, G.rel_2i, bp.gamma_v11f,
                                    S.v11_S + size_t(bi) * H_S3 * HD * HD, S.comb, slot_pos);
    k_int_matvec_1p_q12<<<D/128, 128>>>(bp.wo, S.comb, S.ao, D, R_ATTN, sh[3]);
    k_int_add<<<D/256, 256>>>(d_in, S.ao, S.xmid, D);
    k_int_rmsnorm<<<1, 1>>>(S.xmid, bp.ln2, S.xn, D);
    k_int_matvec_1p_q12<<<S_INTER/128, 128>>>(bp.wg, S.xn, S.fg, S_INTER, D, sh[4]);
    k_int_matvec_1p_q12<<<S_INTER/128, 128>>>(bp.wu, S.xn, S.fu, S_INTER, D, sh[5]);
    k_int_relu2_gate<<<S_INTER/128, 128>>>(S.fg, S.fu, S.fh, S_INTER);
    k_int_matvec_1p_q12<<<D/128, 128>>>(bp.wd, S.fh, S.fd, D, S_INTER, sh[6]);
    k_int_add<<<D/256, 256>>>(S.xmid, S.fd, d_out, D);
}
static void gpu_moe_fwd_q12(const GpuPacked& G, int mi, GpuIntState& S, const int32_t* d_in, int32_t* d_out) {
    const auto& mp = G.moe[mi];
    k_int_rmsnorm<<<1, 1>>>(d_in, mp.ln, S.xn, D);
    k_int_matvec_1p_q12<<<R_PK/64, 64>>>(mp.P, S.xn, S.z_pk, R_PK, D, G.hdr.sh_moe_P[mi]);
    k_int_matvec_1p_q12<<<(N_2I+63)/64, 64>>>(mp.K1, S.z_pk, S.s1_pk, N_2I, R_PK2, G.hdr.sh_moe_K1[mi]);
    k_int_matvec_1p_q12<<<(N_2I+63)/64, 64>>>(mp.K2, S.z_pk + R_PK2, S.s2_pk, N_2I, R_PK2, G.hdr.sh_moe_K2[mi]);
    k_int_pk_route<<<1, 1>>>(S.s1_pk, S.s2_pk, mp.b1, mp.b2, G.sig_lut, S.e_idx, S.wk);
    k_int_moe_h_q12<<<K_MOE, R_E>>>(mp.U, mp.V, mp.alpha, S.xn, S.e_idx,
                                    G.hdr.sh_moe_U[mi], G.hdr.sh_moe_V[mi], G.hdr.sh_moe_alpha[mi], S.h_sc);
    k_int_moe_v_apply<<<D/128, 128>>>(d_in, mp.V, S.h_sc, S.e_idx, S.wk, mp.gate_sc, d_out);
}
static void gpu_step_q12(const GpuPacked& G, GpuIntState& S, int tok, std::vector<int32_t>* out_lg = nullptr) {
    k_int_emb_gather<<<D/256, 256>>>(G.emb_2p, tok, G.hdr.sh_emb, S.x);
    gpu_block_fwd_q12(G, 0, S.pos, S, S.x, S.bot_out);
    k_int_pool_acc<<<D/256, 256>>>(S.bot_out, S.bot_pool_acc);
    k_int_causal_inj<<<D/256, 256>>>(S.bot_out, S.up_state, G.w_up_inj, S.has_up ? 1 : 0, S.tmp0);
    gpu_block_fwd_q12(G, 3, S.pos, S, S.tmp0, S.tmp1);
    gpu_moe_fwd_q12(G, N_UP_M, S, S.tmp1, S.tmp0);
    gpu_block_fwd_q12(G, 4, S.pos, S, S.tmp0, S.tmp1);
    k_int_rmsnorm<<<1, 1>>>(S.tmp1, G.ln_out, S.hn, D);
    k_int_final_center<<<D/256, 256>>>(S.hn, G.sc_out, G.b_out, G.hbar_q12, S.hc);
    k_int_matvec_2p_q12<<<RO_DIM/128, 128>>>(G.p_ro_2p, S.hc, S.Z, RO_DIM, D, G.hdr.sh_p_ro);
    k_int_matvec_2p_q12<<<V32/256, 256>>>(G.w_ro_2p, S.Z, S.logits_all, V32, RO_DIM, G.hdr.sh_w_ro);
    k_int_add_bvocab_q12<<<V32/256, 256>>>(S.logits_all, G.bvocab_q12, G.hdr.pq_bvocab_shift);
    if (out_lg) { out_lg->resize(V32); CK(cudaMemcpy(out_lg->data(), S.logits_all, V32 * 4, cudaMemcpyDeviceToHost)); }
    if ((S.pos % CHUNK_S) == (CHUNK_S - 1)) {
        int c_pos = S.pos / CHUNK_S;
        k_int_pool_fin<<<D/256, 256>>>(S.bot_pool_acc, S.hu);
        for (int m = 0; m < N_UP_M; ++m) {
            k_int_matvec_1p_q12<<<N_CL/32, 32>>>(G.clr[m].W_cl, S.hu, S.cl_logits, N_CL, D, G.hdr.sh_cl_w[m]);
            k_int_cl_pick<<<1, 1>>>(S.cl_logits, G.clr[m].bias, G.sig_lut, S.cl_frame, S.cl_fg);
            k_int_cl_perm<<<D/256, 256>>>(S.hu, S.hcl_in, G.cl_perm, G.cl_sign, G.cl_inv, S.cl_frame, 0);
            gpu_block_fwd_q12(G, 1 + (m & 1), c_pos, S, S.hcl_in, S.hcl_out);
            k_int_cl_perm<<<D/256, 256>>>(S.hcl_out, S.hcl_in, G.cl_perm, G.cl_sign, G.cl_inv, S.cl_frame, 1);
            k_int_cl_blend<<<D/256, 256>>>(S.hu, S.hcl_in, S.cl_fg, S.hblend);
            gpu_moe_fwd_q12(G, m, S, S.hblend, S.hu);
        }
        CK(cudaMemcpy(S.up_state, S.hu, D * 4, cudaMemcpyDeviceToDevice));
        S.has_up = true;
    }
    S.pos++;
}

static void cmp_vec_stats(const char* lbl, const std::vector<float>& ref, const std::vector<int32_t>& got_q12) {
    double dot = 0, nr = 0, ng = 0, se = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = double(ref[i]), b = double(got_q12[i]) / double(Q12);
        dot += a * b; nr += a * a; ng += b * b; se += (a - b) * (a - b);
    }
    double cos = (nr > 0 && ng > 0) ? (dot / std::sqrt(nr * ng)) : 0.0;
    double rl2 = (nr > 0) ? std::sqrt(se / nr) : 0.0;
    double nrm_r = std::sqrt(nr), nrm_g = std::sqrt(ng);
    printf("  %-14s cos=%.5f relL2=%.4f ||ref||=%.3f ||q12||=%.3f\n", lbl, cos, rl2, nrm_r, nrm_g);
}

static int run_diag_layers(const std::string& bank_path, const std::string& ro_path,
                           const std::string& ckpt_path, const std::string& uorlh2_path, const std::string& data_path) {
    printf("=== TG1-B LAYERWISE FLOAT-VS-Q12 DIAGNOSTIC ===\n");
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init(); M.load_ckpt(ckpt_path);
    PackedModel PM; PM.load(uorlh2_path);
    GpuPacked G; G.upload(PM);
    GpuIntState GS; GS.alloc(); GS.reset();

    auto val_seqs = load_val_seqs(data_path);
    const auto& seq = val_seqs[0];
    int T = 64;
    Workspace W; W.alloc(T);
    SeqMeta sm; sm.alloc_max(T, 1); sm.upload({0}, {T}, T);
    std::vector<int> tk(T); for (int i = 0; i < T; ++i) tk[i] = seq[i];
    int* d_toks; CK(cudaMalloc(&d_toks, T * 4));
    CK(cudaMemcpy(d_toks, tk.data(), T * 4, cudaMemcpyHostToDevice));
    RunCfg cfg;
    full_fwd(M, fa, W, sm, d_toks, cfg, 8, true, false, false, false, false);

    auto pull_f = [](const float* p, int row, int dim) {
        std::vector<float> v(dim);
        CK(cudaMemcpy(v.data(), p + size_t(row) * dim, dim * 4, cudaMemcpyDeviceToHost));
        return v;
    };
    auto pull_i = [](const int32_t* p, int dim) {
        std::vector<int32_t> v(dim);
        CK(cudaMemcpy(v.data(), p, dim * 4, cudaMemcpyDeviceToHost));
        return v;
    };

    // Run 48 tokens (crosses 3 chunks so Upper-R4 Stage 3B is active!)
    int chk_t = 47;
    std::vector<int32_t> dummy;
    for (int t = 0; t <= chk_t; ++t) gpu_step_q12(G, GS, tk[t], (t == chk_t) ? &dummy : nullptr);
    printf("\n--- EXACT UNQUANTIZED Q12 ACTIVATIONS vs FP32 STE (t=%d, post Stage 3B c=1,2) ---\n", chk_t);
    cmp_vec_stats("emb",    pull_f(W.emb, chk_t, D),           pull_i(GS.x, D));
    cmp_vec_stats("bot",    pull_f(W.ba_bot.out, chk_t, D),    pull_i(GS.bot_out, D));
    cmp_vec_stats("up_st",  pull_f(W.h_up_cur[N_UP_M], (chk_t/CHUNK_S), D), pull_i(GS.up_state, D));
    cmp_vec_stats("top1",   pull_f(W.ba_top[1].out, chk_t, D), pull_i(GS.tmp1, D));
    cmp_vec_stats("hc",     pull_f(W.hc, chk_t, D),            pull_i(GS.hc, D));
    cmp_vec_stats("Z",      pull_f(W.Z, chk_t, RO_DIM),        pull_i(GS.Z, RO_DIM));
    cmp_vec_stats("logits", pull_f(W.logits, chk_t, V32),      dummy);

    // Also run AP=3 (INT4) and AP=4 (INT5) at t=chk_t for direct side-by-side!
    for (int cfg_i = 0; cfg_i < 2; ++cfg_i) {
        G.hdr.act_planes = cfg_i ? 4 : 3;
        G.hdr.act_rms_mult = cfg_i ? 5 : 3;
        GS.reset();
        std::vector<int32_t> lg;
        for (int t = 0; t <= chk_t; ++t) gpu_step(G, GS, tk[t], (t == chk_t) ? &lg : nullptr);
        printf("\n--- %s (AP=%u RM=%u) vs FP32 STE (t=%d) ---\n", cfg_i ? "INT5" : "INT4", G.hdr.act_planes, G.hdr.act_rms_mult, chk_t);
        cmp_vec_stats("emb",    pull_f(W.emb, chk_t, D),           pull_i(GS.x, D));
        cmp_vec_stats("bot",    pull_f(W.ba_bot.out, chk_t, D),    pull_i(GS.bot_out, D));
        cmp_vec_stats("top1",   pull_f(W.ba_top[1].out, chk_t, D), pull_i(GS.tmp1, D));
        cmp_vec_stats("hc",     pull_f(W.hc, chk_t, D),            pull_i(GS.hc, D));
        cmp_vec_stats("Z",      pull_f(W.Z, chk_t, RO_DIM),        pull_i(GS.Z, RO_DIM));
        cmp_vec_stats("logits", pull_f(W.logits, chk_t, V32),      lg);
    }
    return 0;
}

static int run_eval_val_q12(const std::string& path, const std::string& data_path) {
    PackedModel M; M.load(path);
    GpuPacked G; G.upload(M);
    GpuIntState GS; GS.alloc();
    auto val_seqs = load_val_seqs(data_path);
    printf("=== TG1-B UNQUANTIZED Q12 VAL EVAL (%s, seqs=%zu) ===\n", path.c_str(), val_seqs.size());
    double sd = 0.0; int n1 = 0, n5 = 0, tot = 0;
    std::vector<int32_t> h_lg;
    auto t0 = std::chrono::steady_clock::now();
    for (const auto& seq : val_seqs) {
        GS.reset();
        int np = int(seq.size()) - 1;
        for (int r = 0; r < np; ++r) {
            gpu_step_q12(G, GS, seq[r], &h_lg);
            int tgt = seq[r + 1];
            double mx = -1e30; int bi = 0, gt = 0;
            double tv = double(h_lg[tgt]) / double(Q12);
            for (int v = 0; v < V32; ++v) {
                double lv = double(h_lg[v]) / double(Q12);
                if (lv > mx) { mx = lv; bi = v; }
                if (lv > tv) gt++;
            }
            double se = 0.0;
            for (int v = 0; v < V32; ++v) se += std::exp(double(h_lg[v]) / double(Q12) - mx);
            sd += mx + std::log(std::max(se, 1e-300)) - tv;
            if (bi == tgt) n1++;
            if (gt < 5) n5++;
            tot++;
        }
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[Q12-UNQUANT-VAL] n=%d t=%.1fs | dense_2P=%.4f top1=%.2f%% top5=%.2f%%\n",
           tot, el, sd/tot, 100.0*n1/tot, 100.0*n5/tot);
    printf("  (FP32 STE ref TG1-canonical-4k: dense_2P=4.3490 pq_hyb=4.6203 top1=31.06%% top5=48.76%%)\n");
    return 0;
}

} // namespace tg1b

int main(int argc, char** argv) {
    using namespace tg1b;
    std::string mode = "export";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string readout = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string ckpt = "/mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/tg1_canonical_4k_best.bin";
    std::string out = "/mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/tg1b_canonical_4k.uorlh2";
    std::string data = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string json_out = "/mnt/nvme2tb/claude/uor-native/runs/tg1-uorlh-v2/tg1b_golden_parity.json";
    int ap = 3, rm = 3, n_gen = 32;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--export") mode = "export";
        else if (a == "--eval-val") mode = "eval-val";
        else if (a == "--eval-val-q12") mode = "eval-val-q12";
        else if (a == "--diag-layers") mode = "diag-layers";
        else if (a == "--parity-gen") mode = "parity-gen";
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) readout = argv[++i];
        else if (a == "--ckpt" && i+1<argc) ckpt = argv[++i];
        else if (a == "--uorlh2" && i+1<argc) out = argv[++i];
        else if (a == "--out" && i+1<argc) out = argv[++i];
        else if (a == "--data" && i+1<argc) data = argv[++i];
        else if (a == "--json" && i+1<argc) json_out = argv[++i];
        else if (a == "--act-planes" && i+1<argc) ap = std::atoi(argv[++i]);
        else if (a == "--rms-mult" && i+1<argc) rm = std::atoi(argv[++i]);
        else if (a == "--n-gen" && i+1<argc) n_gen = std::atoi(argv[++i]);
    }
    if (mode == "export") return run_export(bank, readout, ckpt, out, ap, rm);
    if (mode == "eval-val") return run_eval_val(out, data, ap, rm);
    if (mode == "eval-val-q12") return run_eval_val_q12(out, data);
    if (mode == "diag-layers") return run_diag_layers(bank, readout, ckpt, out, data);
    if (mode == "parity-gen") return run_parity_gen(out, json_out, n_gen);
    return 1;
}
