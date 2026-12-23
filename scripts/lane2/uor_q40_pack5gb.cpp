// Stage P7-L1B Step 2: Pure-C++17 UORQ40 v2 (< 5.00 GB Total / < 1.00 GB Hot Boot) Packer
// Zero Python (Operating Law 8). Streams Qwen4-35B-A3B GGUF shards tensor-by-tensor (< 4 GB RAM).
//
// Formats produced:
//   - uorq40_hot_core.bin     (UORQ v2, < 1.00 GB):
//       * norms/biases/conv/ssm_a/ssm_dt -> KIND_Q16_VEC (1)
//       * deltanet/qsa/shexp/router/ple_proj -> KIND_INT4_BP_G256 (6, 132 B / 256 w = 4.125 bpw)
//       * hc_* -> KIND_INT3_BP_G256 (7, 100 B / 256 w = 3.125 bpw)
//       * token_embd.weight (full 248,320 rows, raw no-FWHT) -> KIND_E8_240_G256 (8, 34 B / 256 w = 1.0625 bpw)
//   - uorq40_output_ter.bin   (UORQ v2, 135.1 MB): full 248,320 output.weight TERNARY_BP_G256 (4, 68 B / 256)
//   - uorq40_output_e8.bin    (UORQ v2,  71.5 MB): full 248,320 output.weight E8_240_G256 (8, 34 B / 256)
//   - uorq40_moe_L00..39.bin  (UORM v2, 2.77 GB total): M_16d_k64_sym16 (22 B / 256 w = 0.6875 bpw)
//       Header (64 B) + 3 x 1024 B i8 codebooks [gate, up, down] + 256 experts x packed rows
//   - uorq40_ple_vq6b.bin     (UORP v2, 960.0 MB): 4 x 32-dim K=256 x sym16 (6 B/row)
//   - uorq40_ple_vq8b.bin     (UORP v2, 1280.0 MB): 8 x 16-dim K=256 nosym (8 B/row)
//   - uorq40_tokenizer.bin    (copied from P7-L1A or generated)
//   - uorq40_manifest.json    (metadata + exact byte counts + SHA-256)
//
// Build on wick:
//   LL=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -march=native -std=c++17 -pthread -I"$LL/ggml/include" \
//     scripts/lane2/uor_q40_pack5gb.cpp -L"$LL/build/bin" -Wl,-rpath,"$LL/build/bin" \
//     -lggml -lggml-base -lggml-cpu -lpthread -lm -o "$OUT/uor_q40_pack5gb"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t FWHT_SEED = 0x5157454E34512048ULL;
constexpr uint32_t UORQ_V2 = 2;
constexpr uint32_t KIND_Q16_VEC = 1;
constexpr uint32_t KIND_TERNARY_BP_G256 = 4;
constexpr uint32_t KIND_INT4_BP_G256 = 6;
constexpr uint32_t KIND_INT3_BP_G256 = 7;
constexpr uint32_t KIND_E8_240_G256 = 8;
constexpr uint32_t KIND_E8_240_G256_RAW = 12; // no FWHT (token_embd row lookup)
constexpr uint32_t KIND_UOR_ADDR_16D_K64_SYM16 = 9;
constexpr uint32_t KIND_PLE_VQ6B = 10;
constexpr uint32_t KIND_PLE_VQ8B = 11;

constexpr int N_LAYERS = 40;
constexpr int N_EXPERTS = 256;
constexpr int NUM_THREADS = 24;

inline uint64_t splitmix64(uint64_t& x) {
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
        const int step = len << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

struct ScaleQ {
    uint16_t mant;
    int8_t shift;
    uint8_t pad;
};

static inline ScaleQ encode_scale_q(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return {0, 0, 0};
    int exp2 = 0;
    double m = std::frexp(static_cast<double>(v), &exp2);
    long long mant = std::llround(m * 65536.0);
    int shift = exp2 - 16;
    if (mant >= 65536) { mant >>= 1; shift += 1; }
    if (mant < 0) mant = 0;
    if (mant > 65535) mant = 65535;
    if (shift < -126) return {0, 0, 0};
    if (shift > 120) shift = 120;
    return {static_cast<uint16_t>(mant), static_cast<int8_t>(shift), 0};
}

static inline uint16_t encode_scale_u16_pos(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return 0;
    uint32_t fbits = 0;
    std::memcpy(&fbits, &v, 4);
    int exp = static_cast<int>((fbits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = fbits & 0x7FFFFF;
    if (exp <= 0) {
        if (exp < -10) return 0;
        mant = (mant | 0x800000) >> (1 - exp);
        return static_cast<uint16_t>((mant + 0x1000) >> 13);
    }
    if (exp >= 31) return 0x7BFF;
    uint32_t m10 = (mant + 0x1000) >> 13;
    if (m10 >= 1024) { m10 = 0; exp += 1; if (exp >= 31) return 0x7BFF; }
    return static_cast<uint16_t>((exp << 10) | m10);
}

static inline float decode_scale_u16_pos(uint16_t bits) {
    int exp = (bits >> 10) & 0x1F;
    int mant = bits & 0x03FF;
    if (exp == 0 && mant == 0) return 0.0f;
    if (exp == 0) return std::ldexp(static_cast<float>(mant), -24);
    if (exp == 31) return 65504.0f;
    return std::ldexp(static_cast<float>(1024 + mant), exp - 25);
}

static inline int32_t encode_q16(float v) {
    double scaled = std::llround(static_cast<double>(v) * 65536.0);
    if (scaled > 2147483647.0) return 2147483647;
    if (scaled < -2147483648.0) return -2147483648;
    return static_cast<int32_t>(scaled);
}

// Integer E8_240 + 16 axis vectors table (exact coordinates in {-3..+3}).
// Must match Rust uor-r4-core::q40::int_ops::make_e8_256_i8(), CUDA, and WASM byte-for-byte.
static void build_e8_256_i8(int8_t tab[256][8], float tab_f[256][8]) {
    int idx = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            for (int si : {-2, 2}) {
                for (int sj : {-2, 2}) {
                    for (int k = 0; k < 8; ++k) tab[idx][k] = 0;
                    tab[idx][i] = static_cast<int8_t>(si);
                    tab[idx][j] = static_cast<int8_t>(sj);
                    idx++;
                }
            }
        }
    }
    for (int m = 0; m < 256; ++m) {
        if (__builtin_popcount(m) & 1) continue;
        for (int k = 0; k < 8; ++k) tab[idx][k] = ((m >> k) & 1) ? -1 : 1;
        idx++;
    }
    for (int i = 0; i < 8; ++i) {
        for (int s : {-3, 3}) {
            for (int k = 0; k < 8; ++k) tab[idx][k] = 0;
            tab[idx][i] = static_cast<int8_t>(s);
            idx++;
        }
    }
    // Precompute float versions matching exact integer vectors (no extra renorm bias).
    for (int c = 0; c < 256; ++c) {
        for (int k = 0; k < 8; ++k) tab_f[c][k] = static_cast<float>(tab[c][k]);
    }
}

static inline void pack_int4_bp_g256_group(const float* w, uint8_t* out132) {
    float mx = 0.0f;
    for (int i = 0; i < 256; ++i) mx = std::max(mx, std::fabs(w[i]));
    const float s = (mx > 1e-12f) ? (mx / 7.0f) : 0.0f;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    uint64_t ws[4] = {}, b0[4] = {}, b1[4] = {}, b2[4] = {};
    for (int i = 0; i < 256; ++i) {
        int q = (s > 0.0f) ? std::max(-7, std::min(7, static_cast<int>(std::nearbyintf(w[i] * inv)))) : 0;
        int lane = i >> 6;
        uint64_t bit = 1ULL << (i & 63);
        if (q < 0) { ws[lane] |= bit; q = -q; }
        if (q & 1) b0[lane] |= bit;
        if (q & 2) b1[lane] |= bit;
        if (q & 4) b2[lane] |= bit;
    }
    ScaleQ sq = encode_scale_q(s);
    std::memcpy(out132 + 0,   ws, 32);
    std::memcpy(out132 + 32,  b0, 32);
    std::memcpy(out132 + 64,  b1, 32);
    std::memcpy(out132 + 96,  b2, 32);
    std::memcpy(out132 + 128, &sq, 4);
}

static inline void pack_int3_bp_g256_group(const float* w, uint8_t* out100) {
    float mx = 0.0f;
    for (int i = 0; i < 256; ++i) mx = std::max(mx, std::fabs(w[i]));
    const float s = (mx > 1e-12f) ? (mx / 3.0f) : 0.0f;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    uint64_t ws[4] = {}, b0[4] = {}, b1[4] = {};
    for (int i = 0; i < 256; ++i) {
        int q = (s > 0.0f) ? std::max(-3, std::min(3, static_cast<int>(std::nearbyintf(w[i] * inv)))) : 0;
        int lane = i >> 6;
        uint64_t bit = 1ULL << (i & 63);
        if (q < 0) { ws[lane] |= bit; q = -q; }
        if (q & 1) b0[lane] |= bit;
        if (q & 2) b1[lane] |= bit;
    }
    ScaleQ sq = encode_scale_q(s);
    std::memcpy(out100 + 0,  ws, 32);
    std::memcpy(out100 + 32, b0, 32);
    std::memcpy(out100 + 64, b1, 32);
    std::memcpy(out100 + 96, &sq, 4);
}

static inline void pack_ternary_bp_g256_group(const float* w, uint8_t* out68) {
    double sa = 0.0;
    for (int i = 0; i < 256; ++i) sa += std::fabs(w[i]);
    const float thr = 0.7f * static_cast<float>(sa / 256.0);
    double ss = 0.0; int cs = 0;
    for (int i = 0; i < 256; ++i) if (std::fabs(w[i]) > thr) { ss += std::fabs(w[i]); ++cs; }
    const float alpha = (cs > 0) ? static_cast<float>(ss / cs) : 0.0f;
    uint64_t pos[4] = {}, neg[4] = {};
    for (int i = 0; i < 256; ++i) {
        if (w[i] > thr) pos[i >> 6] |= (1ULL << (i & 63));
        else if (w[i] < -thr) neg[i >> 6] |= (1ULL << (i & 63));
    }
    ScaleQ sq = encode_scale_q(alpha);
    std::memcpy(out68 + 0, pos, 32);
    std::memcpy(out68 + 32, neg, 32);
    std::memcpy(out68 + 64, &sq, 4);
}

static inline void pack_e8_g256_group(const float* w, const float e8_f[256][8], const float e8_norm2[256], uint8_t* out34) {
    uint8_t idx[32];
    double g_num = 0.0, g_den = 0.0;
    for (int b = 0; b < 32; ++b) {
        const float* v = w + b * 8;
        float best = -1e30f;
        int bc = 0;
        for (int c = 0; c < 256; ++c) {
            const float* cp = e8_f[c];
            float dot = v[0]*cp[0]+v[1]*cp[1]+v[2]*cp[2]+v[3]*cp[3]+v[4]*cp[4]+v[5]*cp[5]+v[6]*cp[6]+v[7]*cp[7];
            float score = (c >= 240) ? (dot * 0.94280904f) : dot; // sqrt(8/9)
            if (score > best) { best = score; bc = c; }
        }
        idx[b] = static_cast<uint8_t>(bc);
        const float* cp = e8_f[bc];
        double d = 0.0;
        for (int j = 0; j < 8; ++j) d += double(v[j]) * cp[j];
        g_num += d;
        g_den += e8_norm2[bc];
    }
    float gs = (g_den > 1e-12 && g_num > 0.0) ? static_cast<float>(g_num / g_den) : 0.0f;
    uint16_t gs_f16 = encode_scale_u16_pos(gs);
    std::memcpy(out34, idx, 32);
    std::memcpy(out34 + 32, &gs_f16, 2);
}

static inline void apply_sym16(const float* src, int dim, int sym, float* dst) {
    float sg = (sym & 1) ? -1.0f : 1.0f;
    bool rev = (sym & 2) != 0;
    int rot = (sym >> 2) & 3;
    int q = dim / 4;
    for (int i = 0; i < dim; ++i) {
        int idx = rev ? (dim - 1 - i) : i;
        idx = (idx + rot * q) & (dim - 1);
        dst[i] = sg * src[idx];
    }
}

static inline void apply_sym16_i8(const int8_t* src, int dim, int sym, int8_t* dst) {
    int sg = (sym & 1) ? -1 : 1;
    bool rev = (sym & 2) != 0;
    int rot = (sym >> 2) & 3;
    int q = dim / 4;
    for (int i = 0; i < dim; ++i) {
        int idx = rev ? (dim - 1 - i) : i;
        idx = (idx + rot * q) & (dim - 1);
        dst[i] = static_cast<int8_t>(sg * static_cast<int>(src[idx]));
    }
}

// Quantize unit-norm float centroids [K, dim] to int8 [-127, +127] (global max=127).
static void quantize_centroids_i8(const std::vector<float>& cb_f, int K, int dim, std::vector<int8_t>& cb_i8, float& out_scale) {
    float mx = 0.0f;
    for (float v : cb_f) mx = std::max(mx, std::fabs(v));
    out_scale = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
    float inv = (out_scale > 0.0f) ? (1.0f / out_scale) : 0.0f;
    cb_i8.resize(static_cast<size_t>(K) * dim);
    for (size_t i = 0; i < cb_f.size(); ++i) {
        int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(cb_f[i] * inv))));
        cb_i8[i] = static_cast<int8_t>(q);
    }
}

static void fit_vq_lloyd(const std::vector<float>& samples_unit, int dim, int K, bool sym16, int iters, std::vector<float>& cb_out, uint64_t seed) {
    const int ns = static_cast<int>(samples_unit.size()) / dim;
    const int n_sym = sym16 ? 16 : 1;
    cb_out.assign(static_cast<size_t>(K) * dim, 0.0f);
    uint64_t rng = seed;
    for (int k = 0; k < K; ++k) {
        int idx = static_cast<int>(splitmix64(rng) % ns);
        std::memcpy(cb_out.data() + k * dim, samples_unit.data() + static_cast<size_t>(idx) * dim, dim * 4);
    }
    std::vector<float> sym_cb(static_cast<size_t>(K) * n_sym * dim);
    std::vector<double> sums(static_cast<size_t>(K) * dim);
    std::vector<int> cnts(K);
    const int q = dim / 4;
    for (int it = 0; it < iters; ++it) {
        for (int k = 0; k < K; ++k) {
            for (int s = 0; s < n_sym; ++s) {
                apply_sym16(cb_out.data() + k * dim, dim, s, sym_cb.data() + (static_cast<size_t>(k) * n_sym + s) * dim);
            }
        }
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(cnts.begin(), cnts.end(), 0);
        std::vector<std::vector<double>> t_sums(NUM_THREADS, std::vector<double>(K * dim, 0.0));
        std::vector<std::vector<int>> t_cnts(NUM_THREADS, std::vector<int>(K, 0));
        std::vector<std::thread> ths;
        for (int ti = 0; ti < NUM_THREADS; ++ti) {
            ths.emplace_back([&, ti]() {
                int lo = (ns * ti) / NUM_THREADS;
                int hi = (ns * (ti + 1)) / NUM_THREADS;
                auto& ls = t_sums[ti];
                auto& lc = t_cnts[ti];
                for (int i = lo; i < hi; ++i) {
                    const float* v = samples_unit.data() + static_cast<size_t>(i) * dim;
                    float best = -1e30f;
                    int bk = 0, bs = 0;
                    for (int k = 0; k < K; ++k) {
                        for (int s = 0; s < n_sym; ++s) {
                            const float* c = sym_cb.data() + (static_cast<size_t>(k) * n_sym + s) * dim;
                            float dot = 0.0f;
                            for (int j = 0; j < dim; ++j) dot += v[j] * c[j];
                            if (dot > best) { best = dot; bk = k; bs = s; }
                        }
                    }
                    float sg = (bs & 1) ? -1.0f : 1.0f;
                    bool rev = (bs & 2) != 0;
                    int rot = (bs >> 2) & 3;
                    for (int j = 0; j < dim; ++j) {
                        int idx = rev ? (dim - 1 - j) : j;
                        idx = (idx + rot * q) & (dim - 1);
                        ls[bk * dim + idx] += sg * v[j];
                    }
                    lc[bk]++;
                }
            });
        }
        for (auto& th : ths) th.join();
        for (int ti = 0; ti < NUM_THREADS; ++ti) {
            for (size_t j = 0; j < sums.size(); ++j) sums[j] += t_sums[ti][j];
            for (int k = 0; k < K; ++k) cnts[k] += t_cnts[ti][k];
        }
        for (int k = 0; k < K; ++k) {
            if (cnts[k] == 0) continue;
            double ss = 0.0;
            for (int j = 0; j < dim; ++j) ss += sums[k * dim + j] * sums[k * dim + j];
            float inv = ss > 1e-12 ? 1.0f / static_cast<float>(std::sqrt(ss)) : 0.0f;
            for (int j = 0; j < dim; ++j) cb_out[k * dim + j] = static_cast<float>(sums[k * dim + j]) * inv;
        }
    }
}

struct Sha256 {
    uint64_t total_len = 0;
    uint32_t h[8] = {
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    static inline uint32_t ror(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[i*4])<<24)|(uint32_t(p[i*4+1])<<16)|(uint32_t(p[i*4+2])<<8)|p[i*4+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = ror(w[i-15],7)^ror(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = ror(w[i-2],17)^ror(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16]+s0+w[i-7]+s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1=ror(e,6)^ror(e,11)^ror(e,25);
            uint32_t ch=(e&f)^((~e)&g);
            uint32_t t1=hh+S1+ch+K[i]+w[i];
            uint32_t S0=ror(a,2)^ror(a,13)^ror(a,22);
            uint32_t maj=(a&b)^(a&c)^(b&c);
            uint32_t t2=S0+maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_len += len;
        while (len > 0) {
            size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take; p += take; len -= take;
            if (buf_len == 64) { block(buf); buf_len = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = total_len * 8;
        uint8_t pad = 0x80; update(&pad, 1);
        uint8_t z = 0; while (buf_len != 56) update(&z, 1);
        uint8_t lb[8];
        for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>((bits >> (56 - 8*i)) & 0xFF);
        update(lb, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + i*8, 9, "%08x", h[i]);
        out[64] = 0;
        return std::string(out);
    }
};

struct TensorEntry {
    std::string name;
    uint32_t rank;
    uint64_t dims[4];
    uint32_t kind;
    uint64_t offset;
    uint64_t nbytes;
};

static void write_uorq_file(const std::string& path, const std::vector<TensorEntry>& meta, const std::vector<std::vector<uint8_t>>& blobs) {
    uint64_t hdr = 24;
    for (const auto& m : meta) hdr += 4 + m.name.size() + 4 + 32 + 8 + 8 + 8;
    uint64_t data_base = (hdr + 63ULL) & ~63ULL;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot open " + path);
    uint32_t n_t = static_cast<uint32_t>(meta.size());
    uint32_t flags = 0;
    ofs.write("UORQ", 4);
    ofs.write(reinterpret_cast<const char*>(&UORQ_V2), 4);
    ofs.write(reinterpret_cast<const char*>(&n_t), 4);
    ofs.write(reinterpret_cast<const char*>(&flags), 4);
    ofs.write(reinterpret_cast<const char*>(&data_base), 8);
    uint64_t cur = 0;
    for (size_t i = 0; i < meta.size(); ++i) {
        const auto& m = meta[i];
        uint32_t nl = static_cast<uint32_t>(m.name.size());
        ofs.write(reinterpret_cast<const char*>(&nl), 4);
        ofs.write(m.name.data(), nl);
        ofs.write(reinterpret_cast<const char*>(&m.rank), 4);
        ofs.write(reinterpret_cast<const char*>(m.dims), 32);
        ofs.write(reinterpret_cast<const char*>(&m.kind), 4);
        uint32_t res = 0; ofs.write(reinterpret_cast<const char*>(&res), 4);
        uint64_t nb = blobs[i].size();
        ofs.write(reinterpret_cast<const char*>(&cur), 8);
        ofs.write(reinterpret_cast<const char*>(&nb), 8);
        cur += (nb + 63ULL) & ~63ULL;
    }
    std::vector<uint8_t> pad(data_base - hdr, 0);
    if (!pad.empty()) ofs.write(reinterpret_cast<const char*>(pad.data()), pad.size());
    std::vector<uint8_t> z64(64, 0);
    for (const auto& b : blobs) {
        ofs.write(reinterpret_cast<const char*>(b.data()), b.size());
        uint64_t rem = ((b.size() + 63ULL) & ~63ULL) - b.size();
        if (rem) ofs.write(reinterpret_cast<const char*>(z64.data()), rem);
    }
}

static inline void pack_4_10bit(int c0, int c1, int c2, int c3, uint8_t out5[5]) {
    out5[0] = static_cast<uint8_t>(c0 & 0xFF);
    out5[1] = static_cast<uint8_t>(((c0 >> 8) & 0x03) | ((c1 & 0x3F) << 2));
    out5[2] = static_cast<uint8_t>(((c1 >> 6) & 0x0F) | ((c2 & 0x0F) << 4));
    out5[3] = static_cast<uint8_t>(((c2 >> 4) & 0x3F) | ((c3 & 0x03) << 6));
    out5[4] = static_cast<uint8_t>((c3 >> 2) & 0xFF);
}

static inline void pack_2_12bit(int c0, int c1, uint8_t out3[3]) {
    out3[0] = static_cast<uint8_t>(c0 & 0xFF);
    out3[1] = static_cast<uint8_t>(((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4));
    out3[2] = static_cast<uint8_t>((c1 >> 4) & 0xFF);
}

static bool is_hc_mat(const std::string& nm) {
    return nm.find("hc_") != std::string::npos && nm.find("_norm") == std::string::npos;
}

static inline void decode_row_f32(enum ggml_type type, const ggml_type_traits* tr, const uint8_t* src, float* dst, int K) {
    if (type == GGML_TYPE_F32) std::memcpy(dst, src, static_cast<size_t>(K) * 4);
    else if (tr && tr->to_float) tr->to_float(src, dst, K);
    else throw std::runtime_error(std::string("unsupported ggml type without to_float: ") + ggml_type_name(type));
}

static std::vector<uint8_t> pack_matrix(
    const ggml_tensor* t, const uint8_t* raw, int K, int N_out,
    const float* signs, uint32_t kind, const float e8_f[256][8], const float e8_n2[256]
) {
    const auto* tr = ggml_get_type_traits(t->type);
    const size_t rb = ggml_row_size(t->type, K);
    const int n_grp = K / 256;
    const size_t g_bytes = (kind == KIND_INT4_BP_G256) ? 132 :
                           (kind == KIND_INT3_BP_G256) ? 100 :
                           (kind == KIND_TERNARY_BP_G256) ? 68 : 34;
    std::vector<uint8_t> out(static_cast<size_t>(N_out) * n_grp * g_bytes);
    std::vector<std::thread> ths;
    for (int ti = 0; ti < NUM_THREADS; ++ti) {
        ths.emplace_back([&, ti]() {
            std::vector<float> row(K);
            int r0 = (N_out * ti) / NUM_THREADS;
            int r1 = (N_out * (ti + 1)) / NUM_THREADS;
            for (int r = r0; r < r1; ++r) {
                decode_row_f32(t->type, tr, raw + static_cast<size_t>(r) * rb, row.data(), K);
                if (signs) fwht_inplace(row.data(), K, signs);
                uint8_t* dst = out.data() + static_cast<size_t>(r) * n_grp * g_bytes;
                for (int g = 0; g < n_grp; ++g) {
                    if (kind == KIND_INT4_BP_G256) pack_int4_bp_g256_group(row.data() + g * 256, dst + g * g_bytes);
                    else if (kind == KIND_INT3_BP_G256) pack_int3_bp_g256_group(row.data() + g * 256, dst + g * g_bytes);
                    else if (kind == KIND_TERNARY_BP_G256) pack_ternary_bp_g256_group(row.data() + g * 256, dst + g * g_bytes);
                    else pack_e8_g256_group(row.data() + g * 256, e8_f, e8_n2, dst + g * g_bytes);
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    return out;
}

static void pack_moe_matrix(
    const ggml_tensor* t, const uint8_t* raw, int E, int N_out, int K,
    const float* signs, std::vector<int8_t>& out_cb_i8, float& out_cb_scale,
    std::vector<uint8_t>& out_packed, uint64_t seed
) {
    const auto* tr = ggml_get_type_traits(t->type);
    const size_t rb = ggml_row_size(t->type, K);
    // 1. Sample 32,768 unit-normalized 16-dim FWHT vectors across all 256 experts
    const int n_total_vecs = E * N_out * (K / 16);
    const int target_s = 24576;
    const int exp_step = std::max(1, E / 32);
    std::vector<float> samples;
    samples.reserve(size_t(target_s) * 16);
    {
        std::vector<float> row(K);
        int row_stride = std::max(1, (32 * N_out * (K / 16)) / target_s);
        int seen = 0;
        for (int e = 0; e < E; e += exp_step) {
            for (int r = 0; r < N_out; ++r) {
                bool need = false;
                for (int b = 0; b < K / 16; ++b) {
                    if (((seen + b) % row_stride) == 0) { need = true; break; }
                }
                if (!need) { seen += K / 16; continue; }
                tr->to_float(raw + (static_cast<size_t>(e) * N_out + r) * rb, row.data(), K);
                fwht_inplace(row.data(), K, signs);
                for (int b = 0; b < K / 16; ++b) {
                    if ((seen % row_stride) == 0 && static_cast<int>(samples.size()) / 16 < target_s) {
                        const float* v = row.data() + b * 16;
                        double ss = 0.0; for (int j = 0; j < 16; ++j) ss += v[j]*v[j];
                        float inv = ss > 1e-12 ? 1.0f / static_cast<float>(std::sqrt(ss)) : 0.0f;
                        for (int j = 0; j < 16; ++j) samples.push_back(v[j] * inv);
                    }
                    seen++;
                }
            }
        }
    }
    (void)n_total_vecs;
    // 2. Fit K=64 x sym16 Lloyd codebook (float), then quantize to int8 [-127, 127]
    std::vector<float> cb_f;
    fit_vq_lloyd(samples, 16, 64, true, 6, cb_f, seed);
    quantize_centroids_i8(cb_f, 64, 16, out_cb_i8, out_cb_scale);
    // Precompute exact float views of the QUANTIZED int8 centroids x 16 sym (so encoder optimizes exact runtime grid!)
    std::vector<float> sym_cb(64 * 16 * 16);
    std::vector<float> sym_n2(64 * 16);
    for (int k = 0; k < 64; ++k) {
        int8_t tmp[16];
        for (int s = 0; s < 16; ++s) {
            apply_sym16_i8(out_cb_i8.data() + k * 16, 16, s, tmp);
            double ss = 0.0;
            for (int j = 0; j < 16; ++j) {
                float fv = static_cast<float>(tmp[j]);
                sym_cb[(k * 16 + s) * 16 + j] = fv;
                ss += fv * fv;
            }
            sym_n2[k * 16 + s] = static_cast<float>(ss);
        }
    }
    // 3. Encode every row into 22 B per 256 weights: 20 B (16 x 10-bit code) + 2 B f16 scale
    const int n_grp = K / 256;
    const size_t row_out_bytes = static_cast<size_t>(n_grp) * 22;
    out_packed.resize(static_cast<size_t>(E) * N_out * row_out_bytes);
    std::vector<std::thread> ths;
    for (int ti = 0; ti < NUM_THREADS; ++ti) {
        ths.emplace_back([&, ti]() {
            std::vector<float> row(K);
            int e0 = (E * ti) / NUM_THREADS;
            int e1 = (E * (ti + 1)) / NUM_THREADS;
            for (int e = e0; e < e1; ++e) {
                for (int r = 0; r < N_out; ++r) {
                    tr->to_float(raw + (static_cast<size_t>(e) * N_out + r) * rb, row.data(), K);
                    fwht_inplace(row.data(), K, signs);
                    uint8_t* dst = out_packed.data() + (static_cast<size_t>(e) * N_out + r) * row_out_bytes;
                    for (int g = 0; g < n_grp; ++g) {
                        int codes[16];
                        double g_num = 0.0, g_den = 0.0;
                        for (int b = 0; b < 16; ++b) {
                            const float* v = row.data() + g * 256 + b * 16;
                            // Precompute 8 unsigned sym views of v (rev in {0,1}, rot in {0..3}); |dot| selects sg!
                            float pv[8][16];
                            for (int p = 0; p < 8; ++p) {
                                bool rev = (p & 1) != 0;
                                int rot = (p >> 1) & 3;
                                for (int j = 0; j < 16; ++j) {
                                    int idx = rev ? (15 - j) : j;
                                    idx = (idx + rot * 4) & 15;
                                    pv[p][idx] = v[j];
                                }
                            }
                            float best_abs = -1.0f;
                            int bc = 0;
                            for (int k = 0; k < 64; ++k) {
                                const float* cp = sym_cb.data() + (k * 16) * 16; // s=0 base centroid
                                for (int p = 0; p < 8; ++p) {
                                    const float* vp = pv[p];
                                    float dot = 0.0f;
                                    for (int j = 0; j < 16; ++j) dot += vp[j] * cp[j];
                                    float ad = std::fabs(dot);
                                    if (ad > best_abs) {
                                        best_abs = ad;
                                        int sg = (dot < 0.0f) ? 1 : 0;
                                        int sym = sg | (p << 1);
                                        bc = (k << 4) | sym;
                                    }
                                }
                            }
                            codes[b] = bc;
                            g_num += std::max(0.0f, best_abs);
                            g_den += sym_n2[bc];
                        }
                        uint8_t* gp = dst + g * 22;
                        for (int q = 0; q < 4; ++q) {
                            pack_4_10bit(codes[q*4], codes[q*4+1], codes[q*4+2], codes[q*4+3], gp + q*5);
                        }
                        // Note: scale converts raw i8 centroid units -> weight units!
                        float gs = (g_den > 1e-12 && g_num > 0.0) ? static_cast<float>(g_num / g_den) : 0.0f;
                        uint16_t gs16 = encode_scale_u16_pos(gs);
                        std::memcpy(gp + 20, &gs16, 2);
                    }
                }
            }
        });
    }
    for (auto& th : ths) th.join();
}

static void pack_ple_vq(const std::string& p2_path, const std::string& out6b, const std::string& out8b) {
    struct ggml_context* gctx = nullptr;
    struct gguf_init_params p = { true, &gctx };
    struct gguf_context* uctx = gguf_init_from_file(p2_path.c_str(), p);
    uint64_t off = gguf_get_data_offset(uctx) + gguf_get_tensor_offset(uctx, 0);
    struct ggml_tensor* t = ggml_get_tensor(gctx, "per_layer_token_embd.weight");
    const uint64_t nrows = static_cast<uint64_t>(t->ne[1]);
    const int dim = static_cast<int>(t->ne[0]);
    const size_t rb = ggml_row_size(t->type, dim);
    const auto* tr = ggml_get_type_traits(t->type);
    std::printf("[ple-vq] packing %llu x %d (raw row=%zu B) -> 6B & 8B ...\n", (unsigned long long)nrows, dim, rb);

    std::ifstream ifs(p2_path, std::ios::binary);
    // Sample 65,536 rows evenly for Lloyd VQ fitting
    std::vector<float> s32, s16;
    const uint64_t s_step = std::max<uint64_t>(1, nrows / 16384);
    double sum_nrm = 0.0; uint64_t cnt_nrm = 0;
    std::vector<uint8_t> rbuf(rb);
    std::vector<float> fbuf(dim);
    for (uint64_t r = 0; r < nrows; r += s_step) {
        ifs.seekg(static_cast<std::streamoff>(off + r * rb));
        ifs.read(reinterpret_cast<char*>(rbuf.data()), rb);
        tr->to_float(rbuf.data(), fbuf.data(), dim);
        for (int b = 0; b < 4; ++b) {
            double ss = 0.0; for (int j = 0; j < 32; ++j) ss += fbuf[b*32+j]*fbuf[b*32+j];
            if (ss < 1e-12) continue;
            float nrm = static_cast<float>(std::sqrt(ss));
            float inv = 1.0f / nrm;
            for (int j = 0; j < 32; ++j) s32.push_back(fbuf[b*32+j]*inv);
            sum_nrm += nrm; cnt_nrm++;
        }
        for (int b = 0; b < 8; ++b) {
            double ss = 0.0; for (int j = 0; j < 16; ++j) ss += fbuf[b*16+j]*fbuf[b*16+j];
            if (ss < 1e-12) continue;
            float inv = 1.0f / static_cast<float>(std::sqrt(ss));
            for (int j = 0; j < 16; ++j) s16.push_back(fbuf[b*16+j]*inv);
        }
    }
    const float avg_nrm32 = static_cast<float>(sum_nrm / std::max<uint64_t>(1, cnt_nrm));
    const float avg_nrm16 = avg_nrm32 * 0.70710678f;

    std::vector<float> cb32_f, cb16_f;
    fit_vq_lloyd(s32, 32, 256, true, 6, cb32_f, 0x9932256ULL);
    fit_vq_lloyd(s16, 16, 256, false, 6, cb16_f, 0x9916256ULL);
    std::vector<int8_t> cb32_i8, cb16_i8;
    float sc32 = 0, sc16 = 0;
    quantize_centroids_i8(cb32_f, 256, 32, cb32_i8, sc32);
    quantize_centroids_i8(cb16_f, 256, 16, cb16_i8, sc16);
    const uint16_t ple_sc32_f16 = encode_scale_u16_pos(avg_nrm32 * sc32);
    const uint16_t ple_sc16_f16 = encode_scale_u16_pos(avg_nrm16 * sc16);

    // Precompute float views for fast encoding
    std::vector<float> sym32(256 * 16 * 32);
    for (int k = 0; k < 256; ++k) {
        int8_t tmp[32];
        for (int s = 0; s < 16; ++s) {
            apply_sym16_i8(cb32_i8.data() + k * 32, 32, s, tmp);
            for (int j = 0; j < 32; ++j) sym32[(k * 16 + s) * 32 + j] = static_cast<float>(tmp[j]);
        }
    }
    std::vector<float> f16cb(256 * 16);
    for (size_t i = 0; i < cb16_i8.size(); ++i) f16cb[i] = static_cast<float>(cb16_i8[i]);

    auto write_hdr = [&](std::ofstream& ofs, uint32_t kind, uint32_t row_bytes, uint16_t sc16_bits, const std::vector<int8_t>& cb) {
        uint8_t hdr[64] = {};
        std::memcpy(hdr, "UORP", 4);
        uint32_t ver = 2;
        std::memcpy(hdr + 4, &ver, 4);
        uint32_t d = static_cast<uint32_t>(dim);
        std::memcpy(hdr + 8, &d, 4);
        std::memcpy(hdr + 12, &row_bytes, 4);
        std::memcpy(hdr + 16, &nrows, 8);
        std::memcpy(hdr + 24, &kind, 4);
        uint32_t sc_u = sc16_bits;
        std::memcpy(hdr + 28, &sc_u, 4);
        uint32_t cb_len = static_cast<uint32_t>(cb.size());
        std::memcpy(hdr + 32, &cb_len, 4);
        ofs.write(reinterpret_cast<const char*>(hdr), 64);
        ofs.write(reinterpret_cast<const char*>(cb.data()), cb.size());
    };

    std::ofstream o6(out6b, std::ios::binary), o8(out8b, std::ios::binary);
    write_hdr(o6, KIND_PLE_VQ6B, 6, ple_sc32_f16, cb32_i8);
    write_hdr(o8, KIND_PLE_VQ8B, 8, ple_sc16_f16, cb16_i8);

    // Stream in chunks of 65,536 rows (< 16 MB RAM)
    ifs.clear();
    ifs.seekg(static_cast<std::streamoff>(off));
    const uint64_t CHUNK = 65536;
    std::vector<uint8_t> raw_ch(CHUNK * rb);
    std::vector<uint8_t> out6_ch(CHUNK * 6);
    std::vector<uint8_t> out8_ch(CHUNK * 8);
    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t base = 0; base < nrows; base += CHUNK) {
        uint64_t n_cur = std::min(CHUNK, nrows - base);
        ifs.read(reinterpret_cast<char*>(raw_ch.data()), n_cur * rb);
        std::vector<std::thread> ths;
        for (int ti = 0; ti < NUM_THREADS; ++ti) {
            ths.emplace_back([&, ti]() {
                std::vector<float> row(dim);
                uint64_t i0 = (n_cur * ti) / NUM_THREADS;
                uint64_t i1 = (n_cur * (ti + 1)) / NUM_THREADS;
                for (uint64_t i = i0; i < i1; ++i) {
                    tr->to_float(raw_ch.data() + i * rb, row.data(), dim);
                    // 6B: 4 x 32-dim (K=256 x sym16 = 12 bits; 8 perms + |dot| -> 2x faster!)
                    int c32[4];
                    for (int b = 0; b < 4; ++b) {
                        const float* v = row.data() + b * 32;
                        float pv[8][32];
                        for (int p = 0; p < 8; ++p) {
                            bool rev = (p & 1) != 0;
                            int rot = (p >> 1) & 3;
                            for (int j = 0; j < 32; ++j) {
                                int idx = rev ? (31 - j) : j;
                                idx = (idx + rot * 8) & 31;
                                pv[p][idx] = v[j];
                            }
                        }
                        float best_abs = -1.0f; int bc = 0;
                        for (int k = 0; k < 256; ++k) {
                            const float* cp = sym32.data() + (k * 16) * 32; // s=0 base centroid
                            for (int p = 0; p < 8; ++p) {
                                const float* vp = pv[p];
                                float dot = 0.0f;
                                for (int j = 0; j < 32; ++j) dot += vp[j] * cp[j];
                                float ad = std::fabs(dot);
                                if (ad > best_abs) {
                                    best_abs = ad;
                                    int sg = (dot < 0.0f) ? 1 : 0;
                                    bc = (k << 4) | sg | (p << 1);
                                }
                            }
                        }
                        c32[b] = bc;
                    }
                    pack_2_12bit(c32[0], c32[1], out6_ch.data() + i * 6);
                    pack_2_12bit(c32[2], c32[3], out6_ch.data() + i * 6 + 3);
                    // 8B: 8 x 16-dim (K=256 nosym = 8 bits)
                    for (int b = 0; b < 8; ++b) {
                        const float* v = row.data() + b * 16;
                        float best = -1e30f; int bc = 0;
                        for (int c = 0; c < 256; ++c) {
                            const float* cp = f16cb.data() + c * 16;
                            float dot = 0.0f;
                            for (int j = 0; j < 16; ++j) dot += v[j] * cp[j];
                            if (dot > best) { best = dot; bc = c; }
                        }
                        out8_ch[i * 8 + b] = static_cast<uint8_t>(bc);
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        o6.write(reinterpret_cast<const char*>(out6_ch.data()), n_cur * 6);
        o8.write(reinterpret_cast<const char*>(out8_ch.data()), n_cur * 8);
        if (((base / CHUNK) & 63) == 0) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[ple-vq] %llu / %llu rows (%.1f%%) %.1fs\n",
                (unsigned long long)(base + n_cur), (unsigned long long)nrows,
                100.0 * double(base + n_cur) / double(nrows), dt);
            std::fflush(stdout);
        }
    }
    gguf_free(uctx); ggml_free(gctx);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: uor_q40_pack5gb <out_dir> [--ple-only | --skip-ple]\n");
        return 1;
    }
    const std::string out_dir = argv[1];
    bool ple_only = (argc >= 3 && std::string(argv[2]) == "--ple-only");
    bool skip_ple = (argc >= 3 && std::string(argv[2]) == "--skip-ple");
    mkdir(out_dir.c_str(), 0755);

    const std::string p1 = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
    const std::string p2 = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";

    if (!ple_only) {
        int8_t e8_i8[256][8];
        float e8_f[256][8], e8_n2[256];
        build_e8_256_i8(e8_i8, e8_f);
        for (int c = 0; c < 256; ++c) {
            double ss = 0.0; for (int j = 0; j < 8; ++j) ss += e8_f[c][j] * e8_f[c][j];
            e8_n2[c] = static_cast<float>(ss);
        }
        auto s256 = make_rademacher(256, FWHT_SEED);
        auto s512 = make_rademacher(512, FWHT_SEED);
        auto s2048 = make_rademacher(2048, FWHT_SEED);
        auto s4096 = make_rademacher(4096, FWHT_SEED);
        auto s8192 = make_rademacher(8192, FWHT_SEED);
        auto pick_sign = [&](int K) -> const float* {
            switch (K) {
                case 256: return s256.data(); case 512: return s512.data();
                case 2048: return s2048.data(); case 4096: return s4096.data();
                case 8192: return s8192.data(); default: return nullptr;
            }
        };

        struct ggml_context* gctx = nullptr;
        struct gguf_init_params p = { true, &gctx };
        struct gguf_context* uctx = gguf_init_from_file(p1.c_str(), p);
        uint64_t data_off = gguf_get_data_offset(uctx);
        std::ifstream ifs(p1, std::ios::binary);

        std::vector<TensorEntry> hot_meta;
        std::vector<std::vector<uint8_t>> hot_blobs;
        std::vector<TensorEntry> out_ter_meta, out_e8_meta;
        std::vector<std::vector<uint8_t>> out_ter_blobs, out_e8_blobs;

        const int64_t nt = gguf_get_n_tensors(uctx);
        std::printf("[pack5gb] scanning %lld tensors in shard 1...\n", (long long)nt);
        auto t0 = std::chrono::steady_clock::now();
        for (int64_t i = 0; i < nt; ++i) {
            std::string nm = gguf_get_tensor_name(uctx, i);
            if (nm.rfind("blk.40.", 0) == 0) continue;
            if (nm.find("_exps.weight") != std::string::npos) continue; // packed per-layer below
            struct ggml_tensor* t = ggml_get_tensor(gctx, nm.c_str());
            uint64_t nb_raw = ggml_nbytes(t);
            std::vector<uint8_t> raw(nb_raw);
            ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(uctx, i)));
            ifs.read(reinterpret_cast<char*>(raw.data()), nb_raw);

            if (nm == "output.weight") {
                int K = static_cast<int>(t->ne[0]), N = static_cast<int>(t->ne[1]);
                auto bt = pack_matrix(t, raw.data(), K, N, pick_sign(K), KIND_TERNARY_BP_G256, e8_f, e8_n2);
                auto be = pack_matrix(t, raw.data(), K, N, pick_sign(K), KIND_E8_240_G256, e8_f, e8_n2);
                TensorEntry mt{nm, 2, {static_cast<uint64_t>(K), static_cast<uint64_t>(N), 1, 1}, KIND_TERNARY_BP_G256, 0, bt.size()};
                TensorEntry me{nm, 2, {static_cast<uint64_t>(K), static_cast<uint64_t>(N), 1, 1}, KIND_E8_240_G256, 0, be.size()};
                out_ter_meta.push_back(mt); out_ter_blobs.push_back(std::move(bt));
                out_e8_meta.push_back(me); out_e8_blobs.push_back(std::move(be));
                std::printf("[pack5gb] output.weight packed: ternary=%.1f MB, e8=%.1f MB\n",
                    out_ter_blobs[0].size()/1e6, out_e8_blobs[0].size()/1e6);
                continue;
            }
            if (nm == "token_embd.weight") {
                int K = static_cast<int>(t->ne[0]), N = static_cast<int>(t->ne[1]);
                auto b = pack_matrix(t, raw.data(), K, N, nullptr, KIND_E8_240_G256_RAW, e8_f, e8_n2);
                hot_meta.push_back({nm, 2, {static_cast<uint64_t>(K), static_cast<uint64_t>(N), 1, 1}, KIND_E8_240_G256_RAW, 0, b.size()});
                hot_blobs.push_back(std::move(b));
                continue;
            }
            bool is_2d = (t->ne[1] > 1 && t->ne[2] == 1 && (t->ne[0] % 256) == 0 && nm.find("ssm_conv1d") == std::string::npos && nm.find("ple_conv1d") == std::string::npos);
            if (is_2d) {
                int K = static_cast<int>(t->ne[0]), N = static_cast<int>(t->ne[1]);
                uint32_t kind = is_hc_mat(nm) ? KIND_INT3_BP_G256 : KIND_INT4_BP_G256;
                auto b = pack_matrix(t, raw.data(), K, N, pick_sign(K), kind, e8_f, e8_n2);
                hot_meta.push_back({nm, 2, {static_cast<uint64_t>(K), static_cast<uint64_t>(N), 1, 1}, kind, 0, b.size()});
                hot_blobs.push_back(std::move(b));
            } else {
                uint64_t ne = ggml_nelements(t);
                const auto* tr = ggml_get_type_traits(t->type);
                std::vector<float> fbuf(ne);
                if (t->type == GGML_TYPE_F32) std::memcpy(fbuf.data(), raw.data(), ne * 4);
                else decode_row_f32(t->type, tr, raw.data(), fbuf.data(), static_cast<int>(ne));
                std::vector<uint8_t> b(ne * 4);
                for (uint64_t j = 0; j < ne; ++j) {
                    int32_t q = encode_q16(fbuf[j]);
                    std::memcpy(b.data() + j * 4, &q, 4);
                }
                hot_meta.push_back({nm, static_cast<uint32_t>(ggml_n_dims(t)),
                    {static_cast<uint64_t>(t->ne[0]), static_cast<uint64_t>(t->ne[1]), static_cast<uint64_t>(t->ne[2]), static_cast<uint64_t>(t->ne[3])},
                    KIND_Q16_VEC, 0, b.size()});
                hot_blobs.push_back(std::move(b));
            }
        }
        write_uorq_file(out_dir + "/uorq40_hot_core.bin", hot_meta, hot_blobs);
        write_uorq_file(out_dir + "/uorq40_output_ter.bin", out_ter_meta, out_ter_blobs);
        write_uorq_file(out_dir + "/uorq40_output_e8.bin", out_e8_meta, out_e8_blobs);
        std::printf("[pack5gb] hot_core + outputs written in %.1fs\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);

        // Pack 40 MoE layers into UORM v2 (`M_16d_k64_sym16`)
        for (int il = 0; il < N_LAYERS; ++il) {
            auto tl = std::chrono::steady_clock::now();
            std::string names[3] = {
                "blk." + std::to_string(il) + ".ffn_gate_exps.weight",
                "blk." + std::to_string(il) + ".ffn_up_exps.weight",
                "blk." + std::to_string(il) + ".ffn_down_exps.weight"
            };
            std::vector<int8_t> cbs[3];
            float cb_sc[3];
            std::vector<uint8_t> packed[3];
            for (int m = 0; m < 3; ++m) {
                int64_t tid = gguf_find_tensor(uctx, names[m].c_str());
                struct ggml_tensor* t = ggml_get_tensor(gctx, names[m].c_str());
                int K = static_cast<int>(t->ne[0]), N = static_cast<int>(t->ne[1]), E = static_cast<int>(t->ne[2]);
                uint64_t nb = ggml_nbytes(t);
                std::vector<uint8_t> raw(nb);
                ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(uctx, tid)));
                ifs.read(reinterpret_cast<char*>(raw.data()), nb);
                pack_moe_matrix(t, raw.data(), E, N, K, pick_sign(K), cbs[m], cb_sc[m], packed[m],
                    0x51570000ULL + static_cast<uint64_t>(il) * 16 + m);
            }
            char fn[256];
            std::snprintf(fn, sizeof(fn), "%s/uorq40_moe_L%02d.bin", out_dir.c_str(), il);
            std::ofstream ofs(fn, std::ios::binary);
            uint8_t hdr[64] = {};
            std::memcpy(hdr, "UORM", 4);
            uint32_t ver = 2, u_il = il, u_e = N_EXPERTS, u_d = 2048, u_ff = 512;
            uint64_t gate_eb = 512ULL * (2048 / 256) * 22;
            uint64_t down_eb = 2048ULL * (512 / 256) * 22;
            uint64_t exp_bytes = gate_eb * 2 + down_eb;
            uint32_t kind = KIND_UOR_ADDR_16D_K64_SYM16;
            std::memcpy(hdr + 4, &ver, 4);
            std::memcpy(hdr + 8, &u_il, 4);
            std::memcpy(hdr + 12, &u_e, 4);
            std::memcpy(hdr + 16, &u_d, 4);
            std::memcpy(hdr + 20, &u_ff, 4);
            std::memcpy(hdr + 24, &exp_bytes, 8);
            std::memcpy(hdr + 32, &kind, 4);
            ofs.write(reinterpret_cast<const char*>(hdr), 64);
            for (int m = 0; m < 3; ++m) ofs.write(reinterpret_cast<const char*>(cbs[m].data()), 1024);
            // Interleave by expert: [gate_e, up_e, down_e]
            for (int e = 0; e < N_EXPERTS; ++e) {
                ofs.write(reinterpret_cast<const char*>(packed[0].data() + size_t(e) * gate_eb), gate_eb);
                ofs.write(reinterpret_cast<const char*>(packed[1].data() + size_t(e) * gate_eb), gate_eb);
                ofs.write(reinterpret_cast<const char*>(packed[2].data() + size_t(e) * down_eb), down_eb);
            }
            if ((il % 5) == 0 || il == 39) {
                std::printf("[pack5gb] MoE L%02d packed (%.2f MB) in %.1fs\n",
                    il, (64.0 + 3072.0 + N_EXPERTS * double(exp_bytes)) / 1e6,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count());
                std::fflush(stdout);
            }
        }
        gguf_free(uctx); ggml_free(gctx);
    }

    if (!skip_ple) {
        pack_ple_vq(p2, out_dir + "/uorq40_ple_vq6b.bin", out_dir + "/uorq40_ple_vq8b.bin");
    }
    std::printf("[pack5gb] DONE!\n");
    return 0;
}
