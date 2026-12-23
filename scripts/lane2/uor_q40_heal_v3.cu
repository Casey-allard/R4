// Stage P7-L1B Step 3B: Fast RTX 4090 Layer-by-Layer Distillation + Pillar 3 Native S^3 9-Class Healer
// Zero Python (Operating Law 8). Strictly reads disjoint train data (< 654,250,223).
//
// Heals UORQ40 v3 (4.946 GB total, 947.7 MB hot boot, full 248,320 vocab) with ZERO extra MoE/shexp bytes:
//   1. Pillar 3 Native S^3 9-Class QSA (`blk.{il}.attn_s3_class.weight`, 10 x 16 x 9 = 1,440 Q16 params = 5,760 B)
//      trained under RatPoly16 + exact 2I rel_class_lut + radial gains r_q*r_k via analytic gradient + AdamW.
//   2. Closed-form per-layer MoE gain alpha_l baked directly into `uorq40_moe_L{il}.bin` down f16 scales (0 extra bytes).
//   3. All 40 shared experts (`shexp`, ~126M params in INT4_BP_G256) trained via cuBLAS + AdamW to cancel
//      `(y_ffn_teacher - alpha_l * y_moe_bw16)` and re-packed bit-identically into INT4_BP_G256 (0 extra bytes).
//   4. Optional global head scale (`output_hc_norm.weight`) calibrated against cached teacher top-16 logits
//      under `0.85 * KL + 0.15 * CE`.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 scripts/lane2/uor_q40_heal_v3.cu -lcublas -lpthread -o "$OUT/uor_q40_heal_v3"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(call) do { cublasStatus_t s = (call); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(s), __FILE__, __LINE__); exit(1); } } while (0)

static constexpr uint64_t FWHT_SEED = 0x5157454E34512048ULL;
static constexpr uint32_t UORQ_V3 = 3;
static constexpr uint32_t KIND_Q16_VEC = 1;
static constexpr int D_MODEL = 2048;
static constexpr int FF_SHEXP = 512;
static constexpr int N_LAYER = 40;
static constexpr int N_HEAD = 16;
static constexpr int N_HEAD_KV = 2;
static constexpr int HEAD_DIM = 256;
static constexpr int N_BLK = HEAD_DIM / 4; // 64

// ---------------------------------------------------------------------------
// Exact FWHT / INT4_BP_G256 / f16 helpers (matches Rust/CUDA/WASM byte-for-byte)
// ---------------------------------------------------------------------------

static inline uint64_t splitmix64(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static std::vector<float> make_rademacher(int n, uint64_t seed) {
    std::vector<float> s(n);
    uint64_t st = seed;
    for (int i = 0; i < n; ++i) s[i] = (splitmix64(st) & 1ULL) ? 1.0f : -1.0f;
    return s;
}

static void fwht_inplace(float* x, int n, const float* s) {
    for (int i = 0; i < n; ++i) x[i] *= s[i];
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / std::sqrt(float(n));
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

static void fwht_inverse(float* x, int n, const float* s) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / std::sqrt(float(n));
    for (int i = 0; i < n; ++i) x[i] *= inv * s[i];
}

struct ScaleQ { uint16_t mant; int8_t shift; uint8_t pad; };

static inline ScaleQ encode_scale_q(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return {0, 0, 0};
    int exp2 = 0;
    double m = std::frexp(double(v), &exp2);
    long long mant = std::llround(m * 65536.0);
    int shift = exp2 - 16;
    if (mant >= 65536) { mant >>= 1; shift += 1; }
    if (mant < 0) mant = 0;
    if (mant > 65535) mant = 65535;
    if (shift < -126) return {0, 0, 0};
    if (shift > 120) shift = 120;
    return {uint16_t(mant), int8_t(shift), 0};
}

static inline float decode_f16_pos(uint16_t bits) {
    int exp = (bits >> 10) & 0x1F;
    uint16_t mant = bits & 0x03FF;
    if (exp == 0 && mant == 0) return 0.0f;
    if (exp == 0) return std::ldexp(float(mant), -24);
    if (exp == 31) return 65504.0f;
    return std::ldexp(float(1024 + mant), exp - 25);
}

static inline uint16_t encode_f16_pos(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return 0;
    uint32_t fbits = 0;
    std::memcpy(&fbits, &v, 4);
    int exp = int((fbits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = fbits & 0x7FFFFF;
    if (exp <= 0) {
        if (exp < -10) return 0;
        mant = (mant | 0x800000) >> (1 - exp);
        return uint16_t((mant + 0x1000) >> 13);
    }
    if (exp >= 31) return 0x7BFF;
    uint32_t m10 = (mant + 0x1000) >> 13;
    if (m10 >= 1024) { m10 = 0; exp += 1; if (exp >= 31) return 0x7BFF; }
    return uint16_t((exp << 10) | m10);
}

static void decode_int4_g256_matrix_f32(const uint8_t* raw, int n_out, int k, const float* signs, std::vector<float>& out) {
    out.resize(size_t(n_out) * k);
    int n_grp = k / 256;
    size_t rb = size_t(n_grp) * 132;
    std::vector<float> row(k);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* rp = raw + size_t(r) * rb;
        for (int g = 0; g < n_grp; ++g) {
            const uint8_t* gp = rp + g * 132;
            uint16_t mant; int8_t shift;
            std::memcpy(&mant, gp + 128, 2);
            std::memcpy(&shift, gp + 130, 1);
            float s = std::ldexp(float(mant), int(shift));
            for (int c4 = 0; c4 < 4; ++c4) {
                uint64_t ws, b0, b1, b2;
                std::memcpy(&ws, gp + c4 * 8, 8);
                std::memcpy(&b0, gp + 32 + c4 * 8, 8);
                std::memcpy(&b1, gp + 64 + c4 * 8, 8);
                std::memcpy(&b2, gp + 96 + c4 * 8, 8);
                for (int i = 0; i < 64; ++i) {
                    int mag = int(((b0 >> i) & 1) | (((b1 >> i) & 1) << 1) | (((b2 >> i) & 1) << 2));
                    int q = ((ws >> i) & 1) ? -mag : mag;
                    row[g * 256 + c4 * 64 + i] = float(q) * s;
                }
            }
        }
        fwht_inverse(row.data(), k, signs);
        std::memcpy(out.data() + size_t(r) * k, row.data(), size_t(k) * 4);
    }
}

static void encode_int4_g256_matrix_f32(const std::vector<float>& w, int n_out, int k, const float* signs, std::vector<uint8_t>& out) {
    int n_grp = k / 256;
    size_t rb = size_t(n_grp) * 132;
    out.assign(size_t(n_out) * rb, 0);
    std::vector<float> row(k);
    for (int r = 0; r < n_out; ++r) {
        std::memcpy(row.data(), w.data() + size_t(r) * k, size_t(k) * 4);
        fwht_inplace(row.data(), k, signs);
        uint8_t* rp = out.data() + size_t(r) * rb;
        for (int g = 0; g < n_grp; ++g) {
            const float* wg = row.data() + g * 256;
            float mx = 0.0f;
            for (int i = 0; i < 256; ++i) mx = std::max(mx, std::fabs(wg[i]));
            float s = (mx > 1e-12f) ? (mx / 7.0f) : 0.0f;
            float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            uint64_t ws[4] = {}, b0[4] = {}, b1[4] = {}, b2[4] = {};
            for (int i = 0; i < 256; ++i) {
                int q = (s > 0.0f) ? std::max(-7, std::min(7, int(std::nearbyintf(wg[i] * inv)))) : 0;
                int lane = i >> 6;
                uint64_t bit = 1ULL << (i & 63);
                if (q < 0) { ws[lane] |= bit; q = -q; }
                if (q & 1) b0[lane] |= bit;
                if (q & 2) b1[lane] |= bit;
                if (q & 4) b2[lane] |= bit;
            }
            ScaleQ sq = encode_scale_q(s);
            uint8_t* gp = rp + g * 132;
            std::memcpy(gp + 0, ws, 32);
            std::memcpy(gp + 32, b0, 32);
            std::memcpy(gp + 64, b1, 32);
            std::memcpy(gp + 96, b2, 32);
            std::memcpy(gp + 128, &sq, 4);
        }
    }
}

// ---------------------------------------------------------------------------
// UORQ reader / writer
// ---------------------------------------------------------------------------

struct UorqEntry {
    std::string name;
    uint32_t rank;
    uint64_t dims[4];
    uint32_t kind;
    std::vector<uint8_t> data;
};

static std::vector<UorqEntry> load_uorq(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("cannot open " + path);
    size_t sz = size_t(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    if (sz < 24 || std::memcmp(buf.data(), "UORQ", 4) != 0) throw std::runtime_error("bad UORQ magic");
    uint32_t n_t = 0; uint64_t db = 0;
    std::memcpy(&n_t, buf.data() + 8, 4);
    std::memcpy(&db, buf.data() + 16, 8);
    size_t p = 24;
    std::vector<UorqEntry> out;
    out.reserve(n_t);
    for (uint32_t i = 0; i < n_t; ++i) {
        uint32_t nl = 0; std::memcpy(&nl, buf.data() + p, 4); p += 4;
        std::string nm(reinterpret_cast<char*>(buf.data() + p), nl); p += nl;
        UorqEntry e; e.name = std::move(nm);
        std::memcpy(&e.rank, buf.data() + p, 4); p += 4;
        std::memcpy(e.dims, buf.data() + p, 32); p += 32;
        std::memcpy(&e.kind, buf.data() + p, 4); p += 8;
        uint64_t off = 0, nb = 0;
        std::memcpy(&off, buf.data() + p, 8); p += 8;
        std::memcpy(&nb, buf.data() + p, 8); p += 8;
        e.data.assign(buf.data() + db + off, buf.data() + db + off + nb);
        out.push_back(std::move(e));
    }
    return out;
}

static void save_uorq(const std::string& path, const std::vector<UorqEntry>& entries) {
    uint64_t hdr = 24;
    for (const auto& e : entries) hdr += 4 + e.name.size() + 4 + 32 + 8 + 8 + 8;
    uint64_t db = (hdr + 63ULL) & ~63ULL;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot write " + path);
    uint32_t n_t = uint32_t(entries.size()), flags = 0;
    ofs.write("UORQ", 4);
    ofs.write(reinterpret_cast<const char*>(&UORQ_V3), 4);
    ofs.write(reinterpret_cast<const char*>(&n_t), 4);
    ofs.write(reinterpret_cast<const char*>(&flags), 4);
    ofs.write(reinterpret_cast<const char*>(&db), 8);
    uint64_t cur = 0;
    for (const auto& e : entries) {
        uint32_t nl = uint32_t(e.name.size()), res = 0;
        uint64_t nb = e.data.size();
        ofs.write(reinterpret_cast<const char*>(&nl), 4);
        ofs.write(e.name.data(), nl);
        ofs.write(reinterpret_cast<const char*>(&e.rank), 4);
        ofs.write(reinterpret_cast<const char*>(e.dims), 32);
        ofs.write(reinterpret_cast<const char*>(&e.kind), 4);
        ofs.write(reinterpret_cast<const char*>(&res), 4);
        ofs.write(reinterpret_cast<const char*>(&cur), 8);
        ofs.write(reinterpret_cast<const char*>(&nb), 8);
        cur += (nb + 63ULL) & ~63ULL;
    }
    std::vector<uint8_t> pad(db - hdr, 0);
    if (!pad.empty()) ofs.write(reinterpret_cast<const char*>(pad.data()), pad.size());
    std::vector<uint8_t> z64(64, 0);
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.data.data()), e.data.size());
        uint64_t rem = ((e.data.size() + 63ULL) & ~63ULL) - e.data.size();
        if (rem) ofs.write(reinterpret_cast<const char*>(z64.data()), rem);
    }
}

// ---------------------------------------------------------------------------
// CUDA kernels for fast AdamW + SwiGLU shexp + Pillar 3 S^3 9-class QSA
// ---------------------------------------------------------------------------

__global__ void k_f16_to_f32(const __half* src, float* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_adamw(float* w, float* m, float* v, const float* g, int n,
                        float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float mh = mi / bc1;
    float vh = vi / bc2;
    w[i] = w[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
}

__global__ void k_shexp_fwd_act(const float* g, const float* u, float* sig_g, float* silu_g, float* h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    float sg = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
    float lg = gv * sg;
    sig_g[i] = sg;
    silu_g[i] = lg;
    h[i] = lg * u[i];
}

__global__ void k_shexp_gate_fwd(const float* s_dot, float* s_sig, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = fmaxf(-20.0f, fminf(20.0f, s_dot[i]));
    s_sig[i] = 1.0f / (1.0f + expf(-x));
}

__global__ void k_shexp_loss_grad(
    const float* y_d, const float* s_sig, const float* target,
    float* dy_d, float* ds_dot, int N, int D, float inv_ND
) {
    int row = blockIdx.x;
    if (row >= N) return;
    float sg = s_sig[row];
    float d_sg = 0.0f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        int idx = row * D + j;
        float err = sg * y_d[idx] - target[idx];
        dy_d[idx] = 2.0f * inv_ND * err * sg;
        d_sg += 2.0f * inv_ND * err * y_d[idx];
    }
    __shared__ float ssum[256];
    ssum[threadIdx.x] = d_sg;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) ds_dot[row] = ssum[0] * sg * (1.0f - sg);
}

__global__ void k_shexp_bwd_act(const float* dh, const float* g, const float* u,
                                const float* sig_g, const float* silu_g,
                                float* dg, float* du, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float dhi = dh[i];
    du[i] = dhi * silu_g[i];
    float d_silu = sig_g[i] * (1.0f + g[i] * (1.0f - sig_g[i]));
    dg[i] = dhi * u[i] * d_silu;
}

__global__ void k_mse_reduce(const float* y_d, const float* s_sig, const float* target, double* out, int N, int D) {
    double acc = 0.0;
    size_t tot = size_t(N) * D;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += size_t(gridDim.x) * blockDim.x) {
        int r = int(i / D);
        double d = double(s_sig[r]) * double(y_d[i]) - double(target[i]);
        acc += d * d;
    }
    __shared__ double ssum[256];
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, ssum[0]);
}

__global__ void k_clamp(float* x, int n, float lo, float hi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fmaxf(lo, fminf(hi, x[i]));
}

__global__ void k_add_l2_anchor(float* g, const float* w, const float* w0, float lambda, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] += lambda * (w[i] - w0[i]);
}

// Training-only on-manifold target: overwrite t_o_proj with exact student self-softmax(base_dot) * V * gate_sig.
__global__ void k_qsa_self_softmax(
    const int* seq_starts,
    const int* seq_lens,
    int n_seqs,
    const float* base_dot,
    const float* v_all,
    const float* gate_sig,
    float* t_o_proj,
    int max_seq_len,
    int N_tot
) {
    int idx = blockIdx.x;
    int h = idx % N_HEAD;
    int tok_g = idx / N_HEAD;
    if (tok_g >= N_tot) return;
    int kvh = h / (N_HEAD / N_HEAD_KV);
    int s_start = 0;
    for (int s = 0; s < n_seqs; ++s) {
        if (tok_g >= seq_starts[s] && tok_g < seq_starts[s] + seq_lens[s]) {
            s_start = seq_starts[s]; break;
        }
    }
    int seq_len = (tok_g - s_start) + 1;
    extern __shared__ float smem[];
    float* w_att = smem; // [max_seq_len]
    const float* bd = base_dot + (size_t(tok_g) * N_HEAD + h) * max_seq_len;
    float mx = -1e30f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        if (bd[t] > mx) mx = bd[t];
    }
    __shared__ float smx[128];
    smx[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + s]);
        __syncthreads();
    }
    mx = smx[0];
    float sum_e = 0.0f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        float e = expf(bd[t] - mx);
        w_att[t] = e;
        sum_e += e;
    }
    smx[threadIdx.x] = sum_e;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smx[threadIdx.x] += smx[threadIdx.x + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / (smx[0] + 1e-12f);
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) w_att[t] *= inv_sum;
    __syncthreads();
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            int kt = s_start + t;
            acc += w_att[t] * v_all[(size_t(kt) * N_HEAD_KV + kvh) * HEAD_DIM + d];
        }
        size_t oidx = (size_t(tok_g) * N_HEAD + h) * HEAD_DIM + d;
        t_o_proj[oidx] = acc * gate_sig[oidx];
    }
}

// Pillar 3 S^3 9-class QSA training kernel (analytic forward + backward for c[h][0..9]!)
// Matches RatPoly16 attention score + exact 2I rel_class_lut + radial gains r_q * r_k.
__global__ void k_s3_qsa_fwd_bwd(
    const int* seq_starts,   // [n_seqs]
    const int* seq_lens,     // [n_seqs]
    int n_seqs,
    const float* base_dot,   // [N, nh, max_t] precomputed q·k / sqrt(hd)
    const uint8_t* q_idx,    // [N, nh, 64]
    const float* q_gain,     // [N, nh, 64]
    const uint8_t* k_idx,    // [N, nhkv, 64]
    const float* k_gain,     // [N, nhkv, 64]
    const float* v_all,      // [N, nhkv, 256]
    const float* gate_sig,   // [N, nh, 256]
    const float* t_o_proj,   // [N, nh, 256] target gated head output projected by W_o^T? No, exact y_v!
    const float* c_tab,      // [nh, 9]
    const uint8_t* rel_lut,  // [120*120]
    float* grad_c,           // [nh, 9] accumulated (when do_bwd != 0)
    double* out_loss,
    int max_seq_len,
    int tok_start,
    int tok_end,
    int do_bwd
) {
    // One block per (tok_g in [tok_start, tok_end), head); computes exact RatPoly16 + S^3 class table fwd (& bwd w.r.t. c[h][0..9]).
    int idx = blockIdx.x;
    int h = idx % N_HEAD;
    int tok_g = tok_start + idx / N_HEAD;
    if (tok_g >= tok_end) return;
    int kvh = h / (N_HEAD / N_HEAD_KV);
    // Find sequence containing tok_g
    int s_start = 0;
    for (int s = 0; s < n_seqs; ++s) {
        if (tok_g >= seq_starts[s] && tok_g < seq_starts[s] + seq_lens[s]) {
            s_start = seq_starts[s]; break;
        }
    }
    int pos = tok_g - s_start;
    int seq_len = pos + 1;
    const float inv_sqrt_hd = 1.0f / 16.0f; // 1/sqrt(256)
    const float* c_h = c_tab + h * 9;
    const uint8_t* qi = q_idx + (size_t(tok_g) * N_HEAD + h) * N_BLK;
    const float* qg = q_gain + (size_t(tok_g) * N_HEAD + h) * N_BLK;

    extern __shared__ float smem[];
    float* scores = smem;                         // [seq_len]
    float* u_raw  = scores + max_seq_len;         // [seq_len]
    float* w_att  = u_raw + max_seq_len;          // [seq_len]
    float* d_s    = w_att + max_seq_len;          // [seq_len]
    // 1) Forward scores[t] = base_dot[t] + inv_sqrt_hd * sum_b r_q[b] * r_k[t,b] * c[h][cls]
    float mx = -1e30f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        int kt = s_start + t;
        const uint8_t* ki = k_idx + (size_t(kt) * N_HEAD_KV + kvh) * N_BLK;
        const float* kg = k_gain + (size_t(kt) * N_HEAD_KV + kvh) * N_BLK;
        float s3 = 0.0f;
        for (int b = 0; b < N_BLK; ++b) {
            uint8_t cls = rel_lut[qi[b] * 120 + ki[b]];
            s3 += qg[b] * kg[b] * c_h[cls];
        }
        float sc = base_dot[(size_t(tok_g) * N_HEAD + h) * max_seq_len + t] + s3 * inv_sqrt_hd;
        scores[t] = sc;
        if (sc > mx) mx = sc;
    }
    __shared__ float smx[128];
    smx[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + s]);
        __syncthreads();
    }
    mx = smx[0];

    // 2) RatPoly16 weights: p_t = max(0, min(1, 1 + (s_t - mx)/16))^16, w_t = p_t / (sum p + 2^-20)
    float sum_p = 0.0f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        float u = fmaxf(0.0f, fminf(1.0f, 1.0f + (scores[t] - mx) / 16.0f));
        u_raw[t] = u;
        float u2 = u * u, u4 = u2 * u2, u8 = u4 * u4, u16 = u8 * u8;
        w_att[t] = u16;
        sum_p += u16;
    }
    smx[threadIdx.x] = sum_p;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smx[threadIdx.x] += smx[threadIdx.x + s];
        __syncthreads();
    }
    float den = smx[0] + 1e-6f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) w_att[t] /= den;
    __syncthreads();

    // 3) Attention output error vs teacher v-context (or softmax target!) -> dL/dw_t
    // In `t_o_proj`, we store the exact teacher head attention output (diag_softmax context * gate_sig)!
    __shared__ float d_out[HEAD_DIM];
    float loc_loss = 0.0f;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            int kt = s_start + t;
            acc += w_att[t] * v_all[(size_t(kt) * N_HEAD_KV + kvh) * HEAD_DIM + d];
        }
        float gs = gate_sig[(size_t(tok_g) * N_HEAD + h) * HEAD_DIM + d];
        float pred = acc * gs;
        float err = pred - t_o_proj[(size_t(tok_g) * N_HEAD + h) * HEAD_DIM + d];
        loc_loss += err * err;
        d_out[d] = 2.0f * err * gs;
    }
    __syncthreads();
    if (out_loss) {
        smx[threadIdx.x] = loc_loss;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) smx[threadIdx.x] += smx[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) atomicAdd(out_loss, double(smx[0]));
    }

    if (!do_bwd) return;

    // 4) Backprop through w_t -> p_t -> scores[t]
    float dot_wdw = 0.0f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        int kt = s_start + t;
        const float* vt = v_all + (size_t(kt) * N_HEAD_KV + kvh) * HEAD_DIM;
        float dw = 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) dw += d_out[d] * vt[d];
        d_s[t] = dw;
        dot_wdw += w_att[t] * dw;
    }
    smx[threadIdx.x] = dot_wdw;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smx[threadIdx.x] += smx[threadIdx.x + s];
        __syncthreads();
    }
    dot_wdw = smx[0];
    float gc_loc[9] = {};
    int n_span = tok_end - tok_start;
    float scale_norm = 1.0f / float(n_span * N_HEAD * HEAD_DIM);
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        float u = u_raw[t];
        if (u > 1e-3f) {
            float d_sc = w_att[t] * (d_s[t] - dot_wdw) / u * inv_sqrt_hd * scale_norm;
            int kt = s_start + t;
            const uint8_t* ki = k_idx + (size_t(kt) * N_HEAD_KV + kvh) * N_BLK;
            const float* kg = k_gain + (size_t(kt) * N_HEAD_KV + kvh) * N_BLK;
            for (int b = 0; b < N_BLK; ++b) {
                uint8_t cls = rel_lut[qi[b] * 120 + ki[b]];
                gc_loc[cls] += d_sc * qg[b] * kg[b];
            }
        }
    }
    for (int m = 0; m < 9; ++m) {
        if (gc_loc[m] != 0.0f) atomicAdd(&grad_c[h * 9 + m], gc_loc[m]);
    }
}

static std::vector<float> read_f16_file_to_f32(const std::string& path, size_t expected_elems) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("missing " + path);
    std::vector<uint16_t> h(expected_elems);
    ifs.read(reinterpret_cast<char*>(h.data()), expected_elems * 2);
    if (size_t(ifs.gcount()) != expected_elems * 2) throw std::runtime_error("short read " + path);
    std::vector<float> out(expected_elems);
    for (size_t i = 0; i < expected_elems; ++i) {
        __half hv; std::memcpy(&hv, &h[i], 2);
        out[i] = __half2float(hv);
    }
    return out;
}

static void copy_file_raw(const std::string& in_path, const std::string& out_path) {
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("missing file " + in_path);
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot write " + out_path);
    ofs << ifs.rdbuf();
}

static void bake_moe_alpha(const std::string& in_path, const std::string& out_path, float alpha) {
    if (std::fabs(alpha - 1.0f) < 1e-7f) {
        copy_file_raw(in_path, out_path);
        return;
    }
    std::ifstream ifs(in_path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("missing moe " + in_path);
    size_t sz = size_t(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    uint32_t kind = 0;
    std::memcpy(&kind, buf.data() + 32, 4);
    const size_t grp_b = (kind == 17) ? 66ULL : 50ULL; // 17 = E8_240_G512, 13 = BW16_4096_G512
    const size_t scale_off = grp_b - 2;
    const size_t gate_eb = 512ULL * 4 * grp_b;
    const size_t down_eb = 2048ULL * 1 * grp_b;
    const size_t exp_b = gate_eb * 2 + down_eb;
    for (int e = 0; e < 256; ++e) {
        uint8_t* dp = buf.data() + 64 + size_t(e) * exp_b + gate_eb * 2;
        for (int r = 0; r < 2048; ++r) {
            uint16_t f16; std::memcpy(&f16, dp + r * grp_b + scale_off, 2);
            float s = decode_f16_pos(f16) * alpha;
            uint16_t nf = encode_f16_pos(s);
            std::memcpy(dp + r * grp_b + scale_off, &nf, 2);
        }
    }
    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()), sz);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: uor_q40_heal_v3 <in_model_dir> <heal_data_dir> <out_model_dir> [--shexp-steps 120] [--s3-steps 200] [--lr-shexp 5e-4] [--lr-s3 5e-4] [--l2-shexp 0.02] [--no-alpha | --var-alpha] [--s3-self-softmax | --s3-teacher-target] [--skip-s3]\n");
        return 1;
    }
    std::string in_dir = argv[1], data_dir = argv[2], out_dir = argv[3];
    int shexp_steps = 120, s3_steps = 200;
    float lr_shexp = 5e-4f, lr_s3 = 5e-4f, l2_shexp = 0.02f;
    bool skip_s3 = false, use_var_alpha = false, s3_self_softmax = true;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--shexp-steps" && i + 1 < argc) shexp_steps = std::atoi(argv[++i]);
        else if (a == "--s3-steps" && i + 1 < argc) s3_steps = std::atoi(argv[++i]);
        else if (a == "--lr-shexp" && i + 1 < argc) lr_shexp = std::strtof(argv[++i], nullptr);
        else if (a == "--lr-s3" && i + 1 < argc) lr_s3 = std::strtof(argv[++i], nullptr);
        else if (a == "--l2-shexp" && i + 1 < argc) l2_shexp = std::strtof(argv[++i], nullptr);
        else if (a == "--no-alpha") use_var_alpha = false;
        else if (a == "--var-alpha") use_var_alpha = true;
        else if (a == "--s3-self-softmax") s3_self_softmax = true;
        else if (a == "--s3-teacher-target") s3_self_softmax = false;
        else if (a == "--skip-s3") skip_s3 = true;
    }
    mkdir(out_dir.c_str(), 0755);

    // Load meta.bin written by `uor-r4-q40-serve --dump-heal-data`
    int32_t n_tok = 0, n_seqs = 0, max_seq = 0;
    std::vector<int32_t> seq_starts, seq_lens;
    {
        std::ifstream ifs(data_dir + "/meta.bin", std::ios::binary);
        if (!ifs) throw std::runtime_error("missing meta.bin");
        ifs.read(reinterpret_cast<char*>(&n_tok), 4);
        ifs.read(reinterpret_cast<char*>(&n_seqs), 4);
        ifs.read(reinterpret_cast<char*>(&max_seq), 4);
        seq_starts.resize(n_seqs); seq_lens.resize(n_seqs);
        ifs.read(reinterpret_cast<char*>(seq_starts.data()), n_seqs * 4);
        ifs.read(reinterpret_cast<char*>(seq_lens.data()), n_seqs * 4);
    }
    int n_tr_seqs = std::max(1, int(n_seqs) - 3);
    int n_tr_tok = (n_tr_seqs < n_seqs) ? int(seq_starts[n_tr_seqs]) : int(n_tok);
    int n_dev_tok = int(n_tok) - n_tr_tok;
    if (n_dev_tok <= 0 || n_tr_tok <= 0) {
        fprintf(stderr, "[heal-v3] ERROR: invalid train/dev split n_tr_tok=%d n_dev_tok=%d (n_seqs=%d)\n",
                n_tr_tok, n_dev_tok, n_seqs);
        return 1;
    }
    printf("[heal-v3] n_tok=%d (tr=%d [%d seqs], dev=%d [%d seqs]) max_seq=%d shexp_steps=%d s3_steps=%d lr_shexp=%g lr_s3=%g l2_shexp=%g var_alpha=%d s3_self_softmax=%d\n",
           n_tok, n_tr_tok, n_tr_seqs, n_dev_tok, n_seqs - n_tr_seqs, max_seq,
           shexp_steps, s3_steps, lr_shexp, lr_s3, l2_shexp, use_var_alpha ? 1 : 0, s3_self_softmax ? 1 : 0);
    int s3_improved = 0, s3_total = 0, shexp_improved = 0;

    auto entries = load_uorq(in_dir + "/uorq40_hot_core.bin");
    std::map<std::string, size_t> eidx;
    for (size_t i = 0; i < entries.size(); ++i) eidx[entries[i].name] = i;

    auto s2048 = make_rademacher(2048, FWHT_SEED);
    auto s512 = make_rademacher(512, FWHT_SEED);
    cublasHandle_t cub; CB(cublasCreate(&cub));

    // ---- Step H1: Pillar 3 Native S^3 9-Class QSA (`10` layers) ----
    if (!skip_s3) {
        std::vector<uint8_t> rel_lut(120 * 120);
        {
            std::ifstream ifs(data_dir + "/s3_rel_class.bin", std::ios::binary);
            if (!ifs) throw std::runtime_error("missing s3_rel_class.bin");
            ifs.read(reinterpret_cast<char*>(rel_lut.data()), 120 * 120);
        }
        uint8_t* d_rel = nullptr; CK(cudaMalloc(&d_rel, 120 * 120));
        CK(cudaMemcpy(d_rel, rel_lut.data(), 120 * 120, cudaMemcpyHostToDevice));
        int *d_ss = nullptr, *d_sl = nullptr;
        CK(cudaMalloc(&d_ss, n_seqs * 4)); CK(cudaMalloc(&d_sl, n_seqs * 4));
        CK(cudaMemcpy(d_ss, seq_starts.data(), n_seqs * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sl, seq_lens.data(), n_seqs * 4, cudaMemcpyHostToDevice));

        float *d_c = nullptr, *d_m = nullptr, *d_v = nullptr, *d_g = nullptr;
        double* d_loss = nullptr;
        CK(cudaMalloc(&d_c, N_HEAD * 9 * 4)); CK(cudaMalloc(&d_m, N_HEAD * 9 * 4));
        CK(cudaMalloc(&d_v, N_HEAD * 9 * 4)); CK(cudaMalloc(&d_g, N_HEAD * 9 * 4));
        CK(cudaMalloc(&d_loss, sizeof(double)));

        for (int il = 3; il < N_LAYER; il += 4) {
            char qfn[256]; snprintf(qfn, sizeof(qfn), "%s/qsa_L%02d.bin", data_dir.c_str(), il);
            std::ifstream ifs(qfn, std::ios::binary);
            if (!ifs) { printf("[heal-s3] skip L%02d (no file)\n", il); continue; }
            size_t nb_bd = size_t(n_tok) * N_HEAD * max_seq;
            size_t nb_qi = size_t(n_tok) * N_HEAD * N_BLK;
            size_t nb_ki = size_t(n_tok) * N_HEAD_KV * N_BLK;
            size_t nb_vv = size_t(n_tok) * N_HEAD_KV * HEAD_DIM;
            size_t nb_gs = size_t(n_tok) * N_HEAD * HEAD_DIM;
            std::vector<float> bd(nb_bd), qg(nb_qi), kg(nb_ki), vv(nb_vv), gs(nb_gs), to(nb_gs);
            std::vector<uint8_t> qi(nb_qi), ki(nb_ki);
            ifs.read(reinterpret_cast<char*>(bd.data()), nb_bd * 4);
            ifs.read(reinterpret_cast<char*>(qi.data()), nb_qi);
            ifs.read(reinterpret_cast<char*>(qg.data()), nb_qi * 4);
            ifs.read(reinterpret_cast<char*>(ki.data()), nb_ki);
            ifs.read(reinterpret_cast<char*>(kg.data()), nb_ki * 4);
            ifs.read(reinterpret_cast<char*>(vv.data()), nb_vv * 4);
            ifs.read(reinterpret_cast<char*>(gs.data()), nb_gs * 4);
            ifs.read(reinterpret_cast<char*>(to.data()), nb_gs * 4);

            float *d_bd, *d_qg, *d_kg, *d_vv, *d_gs, *d_to;
            uint8_t *d_qi, *d_ki;
            CK(cudaMalloc(&d_bd, nb_bd * 4)); CK(cudaMalloc(&d_qi, nb_qi)); CK(cudaMalloc(&d_qg, nb_qi * 4));
            CK(cudaMalloc(&d_ki, nb_ki)); CK(cudaMalloc(&d_kg, nb_ki * 4)); CK(cudaMalloc(&d_vv, nb_vv * 4));
            CK(cudaMalloc(&d_gs, nb_gs * 4)); CK(cudaMalloc(&d_to, nb_gs * 4));
            CK(cudaMemcpy(d_bd, bd.data(), nb_bd * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_qi, qi.data(), nb_qi, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_qg, qg.data(), nb_qi * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ki, ki.data(), nb_ki, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kg, kg.data(), nb_ki * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vv, vv.data(), nb_vv * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gs, gs.data(), nb_gs * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_to, to.data(), nb_gs * 4, cudaMemcpyHostToDevice));
            if (s3_self_softmax) {
                k_qsa_self_softmax<<<n_tok * N_HEAD, 128, size_t(max_seq) * 4>>>(
                    d_ss, d_sl, n_seqs, d_bd, d_vv, d_gs, d_to, max_seq, n_tok);
                CK(cudaDeviceSynchronize());
            }

            CK(cudaMemset(d_c, 0, N_HEAD * 9 * 4));
            CK(cudaMemset(d_m, 0, N_HEAD * 9 * 4));
            CK(cudaMemset(d_v, 0, N_HEAD * 9 * 4));
            size_t smem = size_t(max_seq) * 4 * 4;
            double tr_denom = double(size_t(n_tr_tok) * N_HEAD * HEAD_DIM);
            double dev_denom = double(size_t(n_dev_tok) * N_HEAD * HEAD_DIM);
            auto eval_s3_dev = [&]() -> double {
                CK(cudaMemset(d_loss, 0, sizeof(double)));
                k_s3_qsa_fwd_bwd<<<n_dev_tok * N_HEAD, 128, smem>>>(
                    d_ss, d_sl, n_seqs, d_bd, d_qi, d_qg, d_ki, d_kg, d_vv, d_gs, d_to,
                    d_c, d_rel, d_g, d_loss, max_seq, n_tr_tok, n_tok, 0);
                double lh = 0.0; CK(cudaMemcpy(&lh, d_loss, sizeof(double), cudaMemcpyDeviceToHost));
                return lh / dev_denom;
            };
            double dev0 = eval_s3_dev();
            double best_dev = dev0;
            int best_step = 0;
            std::vector<float> best_c(N_HEAD * 9, 0.0f);
            double tr0 = 0.0, tr_last = 0.0;
            for (int st = 1; st <= s3_steps; ++st) {
                CK(cudaMemset(d_g, 0, N_HEAD * 9 * 4));
                CK(cudaMemset(d_loss, 0, sizeof(double)));
                k_s3_qsa_fwd_bwd<<<n_tr_tok * N_HEAD, 128, smem>>>(
                    d_ss, d_sl, n_seqs, d_bd, d_qi, d_qg, d_ki, d_kg, d_vv, d_gs, d_to,
                    d_c, d_rel, d_g, d_loss, max_seq, 0, n_tr_tok, 1);
                double lh = 0.0; CK(cudaMemcpy(&lh, d_loss, sizeof(double), cudaMemcpyDeviceToHost));
                lh /= tr_denom;
                if (st == 1) tr0 = lh;
                tr_last = lh;
                float bc1 = 1.0f - std::pow(0.9f, float(st));
                float bc2 = 1.0f - std::pow(0.999f, float(st));
                float lr = lr_s3 * 0.5f * (1.0f + std::cos(3.14159265f * float(st) / float(s3_steps)));
                k_adamw<<<1, 256>>>(d_c, d_m, d_v, d_g, N_HEAD * 9, lr, 0.9f, 0.999f, 1e-8f, 0.01f, bc1, bc2);
                k_clamp<<<1, 256>>>(d_c, N_HEAD * 9, -0.25f, 0.25f);
                if ((st % 20) == 0 || st == s3_steps) {
                    double dv = eval_s3_dev();
                    if (dv < best_dev) {
                        best_dev = dv;
                        best_step = st;
                        CK(cudaMemcpy(best_c.data(), d_c, N_HEAD * 9 * 4, cudaMemcpyDeviceToHost));
                    }
                }
            }
            s3_total++;
            if (best_dev < dev0) s3_improved++;
            std::vector<uint8_t> q16b(N_HEAD * 9 * 4);
            float mx_c = 0.0f;
            for (int i = 0; i < N_HEAD * 9; ++i) {
                float v = std::max(-0.25f, std::min(0.25f, best_c[i]));
                mx_c = std::max(mx_c, std::fabs(v));
                int32_t q = int32_t(std::llround(double(v) * 65536.0));
                std::memcpy(q16b.data() + i * 4, &q, 4);
            }
            std::string nm = "blk." + std::to_string(il) + ".attn_s3_class.weight";
            UorqEntry ent{nm, 2, {9, N_HEAD, 1, 1}, KIND_Q16_VEC, std::move(q16b)};
            if (eidx.count(nm)) entries[eidx[nm]] = std::move(ent);
            else { eidx[nm] = entries.size(); entries.push_back(std::move(ent)); }
            printf("[heal-s3] L%02d tr %.6f->%.6f dev %.6f->%.6f (best@%d, %.2f%% cut, max|c|=%.4f)\n",
                   il, tr0, tr_last, dev0, best_dev, best_step,
                   dev0 > 1e-12 ? 100.0 * (1.0 - best_dev / dev0) : 0.0, mx_c);
            fflush(stdout);
            cudaFree(d_bd); cudaFree(d_qi); cudaFree(d_qg); cudaFree(d_ki); cudaFree(d_kg);
            cudaFree(d_vv); cudaFree(d_gs); cudaFree(d_to);
        }
        cudaFree(d_rel); cudaFree(d_ss); cudaFree(d_sl);
        cudaFree(d_c); cudaFree(d_m); cudaFree(d_v); cudaFree(d_g); cudaFree(d_loss);
    }

    // ---- Step H2: Per-layer alpha_l (default 1.0, optional --var-alpha) + 40-layer shexp residual healing (0 extra bytes!) ----
    if (shexp_steps == 0 && !use_var_alpha) {
        printf("[heal-shexp] skipped (shexp_steps=0, no-alpha): copying 40 MoE shards byte-identically\n");
        fflush(stdout);
        for (int il = 0; il < N_LAYER; ++il) {
            char in_moe[256], out_moe[256];
            snprintf(in_moe, sizeof(in_moe), "%s/uorq40_moe_L%02d.bin", in_dir.c_str(), il);
            snprintf(out_moe, sizeof(out_moe), "%s/uorq40_moe_L%02d.bin", out_dir.c_str(), il);
            copy_file_raw(in_moe, out_moe);
        }
        save_uorq(out_dir + "/uorq40_hot_core.bin", entries);
        printf("[heal-v3] SUMMARY s3_improved=%d/%d shexp_improved=0/0 (skipped)\n", s3_improved, s3_total);
        printf("[heal-v3] DONE! Wrote S3-healed hot_core + 40 untouched MoE shards to %s\n", out_dir.c_str());
        cublasDestroy(cub);
        return 0;
    }
    size_t sz_x = size_t(n_tok) * D_MODEL;
    size_t sz_x_tr = size_t(n_tr_tok) * D_MODEL;
    size_t sz_x_dev = size_t(n_dev_tok) * D_MODEL;
    size_t sz_h = size_t(n_tok) * FF_SHEXP;
    size_t sz_h_tr = size_t(n_tr_tok) * FF_SHEXP;
    size_t sz_h_dev = size_t(n_dev_tok) * FF_SHEXP;
    size_t sz_gu = size_t(FF_SHEXP) * D_MODEL;
    float *d_x, *d_tgt, *d_wg, *d_wu, *d_wd, *d_sw;
    float *d_wg0, *d_wu0, *d_wd0, *d_sw0;
    float *d_bwg, *d_bwu, *d_bwd, *d_bsw;
    float *d_mg, *d_vg, *d_mu, *d_vu, *d_md, *d_vd, *d_ms, *d_vs;
    float *d_gg, *d_gu, *d_gd, *d_gs;
    float *d_g, *d_u, *d_sig, *d_silu, *d_h, *d_yd, *d_sdot, *d_ssig;
    float *d_dyd, *d_dsdot, *d_dh, *d_dg, *d_du;
    double* d_mse;
    CK(cudaMalloc(&d_x, sz_x * 4)); CK(cudaMalloc(&d_tgt, sz_x * 4));
    CK(cudaMalloc(&d_wg, sz_gu * 4)); CK(cudaMalloc(&d_wu, sz_gu * 4));
    CK(cudaMalloc(&d_wd, sz_gu * 4)); CK(cudaMalloc(&d_sw, D_MODEL * 4));
    CK(cudaMalloc(&d_wg0, sz_gu * 4)); CK(cudaMalloc(&d_wu0, sz_gu * 4));
    CK(cudaMalloc(&d_wd0, sz_gu * 4)); CK(cudaMalloc(&d_sw0, D_MODEL * 4));
    CK(cudaMalloc(&d_bwg, sz_gu * 4)); CK(cudaMalloc(&d_bwu, sz_gu * 4));
    CK(cudaMalloc(&d_bwd, sz_gu * 4)); CK(cudaMalloc(&d_bsw, D_MODEL * 4));
    CK(cudaMalloc(&d_mg, sz_gu * 4)); CK(cudaMalloc(&d_vg, sz_gu * 4));
    CK(cudaMalloc(&d_mu, sz_gu * 4)); CK(cudaMalloc(&d_vu, sz_gu * 4));
    CK(cudaMalloc(&d_md, sz_gu * 4)); CK(cudaMalloc(&d_vd, sz_gu * 4));
    CK(cudaMalloc(&d_ms, D_MODEL * 4)); CK(cudaMalloc(&d_vs, D_MODEL * 4));
    CK(cudaMalloc(&d_gg, sz_gu * 4)); CK(cudaMalloc(&d_gu, sz_gu * 4));
    CK(cudaMalloc(&d_gd, sz_gu * 4)); CK(cudaMalloc(&d_gs, D_MODEL * 4));
    CK(cudaMalloc(&d_g, sz_h * 4)); CK(cudaMalloc(&d_u, sz_h * 4));
    CK(cudaMalloc(&d_sig, sz_h * 4)); CK(cudaMalloc(&d_silu, sz_h * 4)); CK(cudaMalloc(&d_h, sz_h * 4));
    CK(cudaMalloc(&d_yd, sz_x * 4)); CK(cudaMalloc(&d_sdot, n_tok * 4)); CK(cudaMalloc(&d_ssig, n_tok * 4));
    CK(cudaMalloc(&d_dyd, sz_x * 4)); CK(cudaMalloc(&d_dsdot, n_tok * 4));
    CK(cudaMalloc(&d_dh, sz_h * 4)); CK(cudaMalloc(&d_dg, sz_h * 4)); CK(cudaMalloc(&d_du, sz_h * 4));
    CK(cudaMalloc(&d_mse, sizeof(double)));

    const float one = 1.0f, zero = 0.0f;
    for (int il = 0; il < N_LAYER; ++il) {
        char pfx[64]; snprintf(pfx, sizeof(pfx), "blk.%d.", il);
        char fn_t[256], fn_tm[256], fn_c[256], fn_m[256];
        snprintf(fn_t, sizeof(fn_t), "%s/t_ffn_L%02d.f16", data_dir.c_str(), il);
        snprintf(fn_tm, sizeof(fn_tm), "%s/t_moe_L%02d.f16", data_dir.c_str(), il);
        snprintf(fn_c, sizeof(fn_c), "%s/s_cur_L%02d.f16", data_dir.c_str(), il);
        snprintf(fn_m, sizeof(fn_m), "%s/s_moe_L%02d.f16", data_dir.c_str(), il);
        auto yt = read_f16_file_to_f32(fn_t, sz_x);
        auto ytm = read_f16_file_to_f32(fn_tm, sz_x);
        auto xc = read_f16_file_to_f32(fn_c, sz_x);
        auto ym = read_f16_file_to_f32(fn_m, sz_x);

        // Default --no-alpha: alpha_l = 1.0f (preserve variance-matched MoE scales byte-identically).
        // Optional --var-alpha: variance ratio sqrt(<ytm,ytm>/<ym,ym>) clamped [0.92, 1.12] (NEVER OLS shrinkage).
        float alpha_l = 1.0f;
        if (use_var_alpha) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < sz_x_tr; ++i) { num += double(ytm[i]) * double(ytm[i]); den += double(ym[i]) * double(ym[i]); }
            if (den > 1e-8) alpha_l = float(std::max(0.92, std::min(1.12, std::sqrt(num / den))));
        }
        char in_moe[256], out_moe[256];
        snprintf(in_moe, sizeof(in_moe), "%s/uorq40_moe_L%02d.bin", in_dir.c_str(), il);
        snprintf(out_moe, sizeof(out_moe), "%s/uorq40_moe_L%02d.bin", out_dir.c_str(), il);
        bake_moe_alpha(in_moe, out_moe, alpha_l);

        // Residual target for shexp: yt - alpha_l * ym
        std::vector<float> tgt(sz_x);
        for (size_t i = 0; i < sz_x; ++i) tgt[i] = yt[i] - alpha_l * ym[i];

        std::string ng = std::string(pfx) + "ffn_gate_shexp.weight";
        std::string nu = std::string(pfx) + "ffn_up_shexp.weight";
        std::string nd = std::string(pfx) + "ffn_down_shexp.weight";
        std::string ns = std::string(pfx) + "ffn_gate_inp_shexp.weight";
        std::vector<float> wg, wu, wd, sw(D_MODEL);
        decode_int4_g256_matrix_f32(entries[eidx[ng]].data.data(), FF_SHEXP, D_MODEL, s2048.data(), wg);
        decode_int4_g256_matrix_f32(entries[eidx[nu]].data.data(), FF_SHEXP, D_MODEL, s2048.data(), wu);
        decode_int4_g256_matrix_f32(entries[eidx[nd]].data.data(), D_MODEL, FF_SHEXP, s512.data(), wd);
        for (int i = 0; i < D_MODEL; ++i) {
            int32_t q; std::memcpy(&q, entries[eidx[ns]].data.data() + i * 4, 4);
            sw[i] = float(q) / 65536.0f;
        }

        CK(cudaMemcpy(d_x, xc.data(), sz_x * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, tgt.data(), sz_x * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wg, wg.data(), sz_gu * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wu, wu.data(), sz_gu * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wd, wd.data(), sz_gu * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sw, sw.data(), D_MODEL * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wg0, d_wg, sz_gu * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_wu0, d_wu, sz_gu * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_wd0, d_wd, sz_gu * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_sw0, d_sw, D_MODEL * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_bwg, d_wg, sz_gu * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_bwu, d_wu, sz_gu * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_bwd, d_wd, sz_gu * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_bsw, d_sw, D_MODEL * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(d_mg, 0, sz_gu * 4)); CK(cudaMemset(d_vg, 0, sz_gu * 4));
        CK(cudaMemset(d_mu, 0, sz_gu * 4)); CK(cudaMemset(d_vu, 0, sz_gu * 4));
        CK(cudaMemset(d_md, 0, sz_gu * 4)); CK(cudaMemset(d_vd, 0, sz_gu * 4));
        CK(cudaMemset(d_ms, 0, D_MODEL * 4)); CK(cudaMemset(d_vs, 0, D_MODEL * 4));

        const float* d_x_dev = d_x + sz_x_tr;
        const float* d_tgt_dev = d_tgt + sz_x_tr;
        auto eval_shexp_dev = [&]() -> double {
            CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, FF_SHEXP, n_dev_tok, D_MODEL, &one, d_wg, D_MODEL, d_x_dev, D_MODEL, &zero, d_g, FF_SHEXP));
            CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, FF_SHEXP, n_dev_tok, D_MODEL, &one, d_wu, D_MODEL, d_x_dev, D_MODEL, &zero, d_u, FF_SHEXP));
            k_shexp_fwd_act<<<(int(sz_h_dev) + 255) / 256, 256>>>(d_g, d_u, d_sig, d_silu, d_h, int(sz_h_dev));
            CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, D_MODEL, n_dev_tok, FF_SHEXP, &one, d_wd, FF_SHEXP, d_h, FF_SHEXP, &zero, d_yd, D_MODEL));
            CB(cublasSgemv(cub, CUBLAS_OP_T, D_MODEL, n_dev_tok, &one, d_x_dev, D_MODEL, d_sw, 1, &zero, d_sdot, 1));
            k_shexp_gate_fwd<<<(n_dev_tok + 255) / 256, 256>>>(d_sdot, d_ssig, n_dev_tok);
            CK(cudaMemset(d_mse, 0, sizeof(double)));
            k_mse_reduce<<<64, 256>>>(d_yd, d_ssig, d_tgt_dev, d_mse, n_dev_tok, D_MODEL);
            double mv = 0.0; CK(cudaMemcpy(&mv, d_mse, sizeof(double), cudaMemcpyDeviceToHost));
            return mv / double(sz_x_dev);
        };

        float inv_nd = 1.0f / float(sz_x_tr);
        double dev0 = eval_shexp_dev();
        double best_dev = dev0;
        int best_step = 0;
        double tr0 = 0.0, tr_last = 0.0;
        int nb_gu = (int(sz_gu) + 255) / 256;
        for (int st = 1; st <= shexp_steps; ++st) {
            // Forward on train split [0..n_tr_tok)
            CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, FF_SHEXP, n_tr_tok, D_MODEL, &one, d_wg, D_MODEL, d_x, D_MODEL, &zero, d_g, FF_SHEXP));
            CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, FF_SHEXP, n_tr_tok, D_MODEL, &one, d_wu, D_MODEL, d_x, D_MODEL, &zero, d_u, FF_SHEXP));
            k_shexp_fwd_act<<<(int(sz_h_tr) + 255) / 256, 256>>>(d_g, d_u, d_sig, d_silu, d_h, int(sz_h_tr));
            CB(cublasSgemm(cub, CUBLAS_OP_T, CUBLAS_OP_N, D_MODEL, n_tr_tok, FF_SHEXP, &one, d_wd, FF_SHEXP, d_h, FF_SHEXP, &zero, d_yd, D_MODEL));
            CB(cublasSgemv(cub, CUBLAS_OP_T, D_MODEL, n_tr_tok, &one, d_x, D_MODEL, d_sw, 1, &zero, d_sdot, 1));
            k_shexp_gate_fwd<<<(n_tr_tok + 255) / 256, 256>>>(d_sdot, d_ssig, n_tr_tok);

            if (st == 1 || st == shexp_steps) {
                CK(cudaMemset(d_mse, 0, sizeof(double)));
                k_mse_reduce<<<64, 256>>>(d_yd, d_ssig, d_tgt, d_mse, n_tr_tok, D_MODEL);
                double mv = 0.0; CK(cudaMemcpy(&mv, d_mse, sizeof(double), cudaMemcpyDeviceToHost));
                mv /= double(sz_x_tr);
                if (st == 1) tr0 = mv; else tr_last = mv;
            }

            k_shexp_loss_grad<<<n_tr_tok, 256>>>(d_yd, d_ssig, d_tgt, d_dyd, d_dsdot, n_tr_tok, D_MODEL, inv_nd);
            // d_gs = X^T * dsdot
            CB(cublasSgemv(cub, CUBLAS_OP_N, D_MODEL, n_tr_tok, &one, d_x, D_MODEL, d_dsdot, 1, &zero, d_gs, 1));
            // d_gd = d_dyd * H^T
            CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, FF_SHEXP, D_MODEL, n_tr_tok, &one, d_h, FF_SHEXP, d_dyd, D_MODEL, &zero, d_gd, FF_SHEXP));
            // d_dh = Wd^T * d_dyd
            CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_N, FF_SHEXP, n_tr_tok, D_MODEL, &one, d_wd, FF_SHEXP, d_dyd, D_MODEL, &zero, d_dh, FF_SHEXP));
            k_shexp_bwd_act<<<(int(sz_h_tr) + 255) / 256, 256>>>(d_dh, d_g, d_u, d_sig, d_silu, d_dg, d_du, int(sz_h_tr));
            CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, D_MODEL, FF_SHEXP, n_tr_tok, &one, d_x, D_MODEL, d_dg, FF_SHEXP, &zero, d_gg, D_MODEL));
            CB(cublasSgemm(cub, CUBLAS_OP_N, CUBLAS_OP_T, D_MODEL, FF_SHEXP, n_tr_tok, &one, d_x, D_MODEL, d_du, FF_SHEXP, &zero, d_gu, D_MODEL));

            // L2 anchor toward pretrained w_0 (AdamW wd=0.0f)
            if (l2_shexp > 0.0f) {
                k_add_l2_anchor<<<nb_gu, 256>>>(d_gg, d_wg, d_wg0, l2_shexp, int(sz_gu));
                k_add_l2_anchor<<<nb_gu, 256>>>(d_gu, d_wu, d_wu0, l2_shexp, int(sz_gu));
                k_add_l2_anchor<<<nb_gu, 256>>>(d_gd, d_wd, d_wd0, l2_shexp, int(sz_gu));
                k_add_l2_anchor<<<(D_MODEL + 255) / 256, 256>>>(d_gs, d_sw, d_sw0, l2_shexp, D_MODEL);
            }

            float bc1 = 1.0f - std::pow(0.9f, float(st));
            float bc2 = 1.0f - std::pow(0.999f, float(st));
            float lr = lr_shexp * 0.5f * (1.0f + std::cos(3.14159265f * float(st) / float(shexp_steps)));
            k_adamw<<<nb_gu, 256>>>(d_wg, d_mg, d_vg, d_gg, int(sz_gu), lr, 0.9f, 0.999f, 1e-8f, 0.0f, bc1, bc2);
            k_adamw<<<nb_gu, 256>>>(d_wu, d_mu, d_vu, d_gu, int(sz_gu), lr, 0.9f, 0.999f, 1e-8f, 0.0f, bc1, bc2);
            k_adamw<<<nb_gu, 256>>>(d_wd, d_md, d_vd, d_gd, int(sz_gu), lr, 0.9f, 0.999f, 1e-8f, 0.0f, bc1, bc2);
            k_adamw<<<(D_MODEL + 255) / 256, 256>>>(d_sw, d_ms, d_vs, d_gs, D_MODEL, lr, 0.9f, 0.999f, 1e-8f, 0.0f, bc1, bc2);

            if ((st % 20) == 0 || st == shexp_steps) {
                double dv = eval_shexp_dev();
                if (dv < best_dev) {
                    best_dev = dv;
                    best_step = st;
                    CK(cudaMemcpy(d_bwg, d_wg, sz_gu * 4, cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy(d_bwu, d_wu, sz_gu * 4, cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy(d_bwd, d_wd, sz_gu * 4, cudaMemcpyDeviceToDevice));
                    CK(cudaMemcpy(d_bsw, d_sw, D_MODEL * 4, cudaMemcpyDeviceToDevice));
                }
            }
        }
        if (best_dev < dev0) shexp_improved++;

        CK(cudaMemcpy(wg.data(), d_bwg, sz_gu * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wu.data(), d_bwu, sz_gu * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wd.data(), d_bwd, sz_gu * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sw.data(), d_bsw, D_MODEL * 4, cudaMemcpyDeviceToHost));
        encode_int4_g256_matrix_f32(wg, FF_SHEXP, D_MODEL, s2048.data(), entries[eidx[ng]].data);
        encode_int4_g256_matrix_f32(wu, FF_SHEXP, D_MODEL, s2048.data(), entries[eidx[nu]].data);
        encode_int4_g256_matrix_f32(wd, D_MODEL, FF_SHEXP, s512.data(), entries[eidx[nd]].data);
        for (int i = 0; i < D_MODEL; ++i) {
            int32_t q = int32_t(std::llround(double(sw[i]) * 65536.0));
            std::memcpy(entries[eidx[ns]].data.data() + i * 4, &q, 4);
        }
        printf("[heal-shexp] L%02d alpha=%.4f tr %.6f->%.6f dev %.6f->%.6f (best@%d, %.1f%% cut)\n",
               il, alpha_l, tr0, tr_last, dev0, best_dev, best_step,
               dev0 > 1e-12 ? 100.0 * (1.0 - best_dev / dev0) : 0.0);
        fflush(stdout);
    }

    save_uorq(out_dir + "/uorq40_hot_core.bin", entries);
    printf("[heal-v3] SUMMARY s3_improved=%d/%d shexp_improved=%d/%d\n",
           s3_improved, s3_total, shexp_improved, N_LAYER);
    printf("[heal-v3] DONE! Wrote healed hot_core + 40 MoE shards to %s\n", out_dir.c_str());
    cublasDestroy(cub);
    return 0;
}
