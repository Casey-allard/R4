// Stage P7-L1B (UORQ40 v3): Pure-C++17 < 5.00 GB Total / < 1.00 GB Hot Boot Packer
// Zero Python (Operating Law 8). Streams Qwen4-35B-A3B shard-1 (< 4 GB peak RAM).
//
// Exact layout (4.944 GB decimal / 4.604 GiB total; 945 MB hot boot; FULL 248,320 vocab):
//   - uorq40_hot_core.bin   (UORQ v3, ~936 MB): ALL 2D trunk mats -> INT4_BP_G256 (kind=6), 1D -> Q16_VEC (1)
//   - uorq40_tokenizer.bin  (8.95 MB, copied from P7-L1A)
//   - uorq40_vocab.bin      (UORQ v3, ~212 MB):
//       * token_embd.weight -> KIND_HYBRID_INT4_E8_RAW (14): rows 0..32768 INT4_BP_G256, 32768..248320 E8_240_G256
//       * output.weight     -> KIND_HYBRID_INT4_E8     (15): rows 0..65536 INT4_BP_G256, 65536..248320 E8_240_G256
//   - uorq40_moe_L00..39.bin (UORM v3, 3,145.7 MB):
//       * KIND_BW16_4096_G512 (13): 50 B / 512 w = 0.78125 bpw (48 B packed 32x12b + 2 B f16 scale)
//       * ZERO codebook bytes, ZERO multiplies (RM(1,4) weight-8 even parity + 256 Type-I pairs)
//
// Build on wick:
//   LL=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -march=native -std=c++17 -pthread -I"$LL/ggml/include" \
//     scripts/lane2/uor_q40_pack_v3.cpp -L"$LL/build/bin" -Wl,-rpath,"$LL/build/bin" \
//     -lggml -lggml-base -lggml-cpu -lpthread -lm -o "$OUT/uor_q40_pack_v3"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t FWHT_SEED = 0x5157454E34512048ULL;
constexpr uint32_t UORQ_V3 = 3;
constexpr uint32_t KIND_Q16_VEC = 1;
constexpr uint32_t KIND_INT4_BP_G256 = 6;
constexpr uint32_t KIND_INT3_BP_G256 = 7;
constexpr uint32_t KIND_BW16_4096_G512 = 13;
constexpr uint32_t KIND_HYBRID_INT4_E8_RAW = 14;
constexpr uint32_t KIND_HYBRID_INT4_E8 = 15;
constexpr uint32_t KIND_E8_240_G512 = 17;

static uint32_t g_hot_emb_rows = 32768;
static uint32_t g_hot_out_rows = 65536;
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
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

struct ScaleQ { uint16_t mant; int8_t shift; uint8_t pad; };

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

static inline int32_t encode_q16(float v) {
    double scaled = std::llround(static_cast<double>(v) * 65536.0);
    if (scaled > 2147483647.0) return 2147483647;
    if (scaled < -2147483648.0) return -2147483648;
    return static_cast<int32_t>(scaled);
}

static inline void decode_row_f32(enum ggml_type type, const ggml_type_traits* tr, const uint8_t* src, float* dst, int K) {
    if (type == GGML_TYPE_F32) std::memcpy(dst, src, static_cast<size_t>(K) * 4);
    else if (tr && tr->to_float) tr->to_float(src, dst, K);
    else throw std::runtime_error(std::string("no to_float for ") + ggml_type_name(type));
}

// Exact integer E8_240 + 16 axes table (matches Rust/CUDA/WASM byte-for-byte)
static void build_e8_256(float tab_f[256][8], float n2[256]) {
    int idx = 0;
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j)
            for (int si : {-2, 2})
                for (int sj : {-2, 2}) {
                    for (int k = 0; k < 8; ++k) tab_f[idx][k] = 0.0f;
                    tab_f[idx][i] = float(si); tab_f[idx][j] = float(sj);
                    n2[idx] = 8.0f; idx++;
                }
    for (int m = 0; m < 256; ++m) {
        if (__builtin_popcount(m) & 1) continue;
        for (int k = 0; k < 8; ++k) tab_f[idx][k] = ((m >> k) & 1) ? -1.0f : 1.0f;
        n2[idx] = 8.0f; idx++;
    }
    for (int i = 0; i < 8; ++i)
        for (int s : {-3, 3}) {
            for (int k = 0; k < 8; ++k) tab_f[idx][k] = 0.0f;
            tab_f[idx][i] = float(s);
            n2[idx] = 9.0f; idx++;
        }
}

// Exact BW16_4096 structural tables (matches Rust/CUDA/WASM byte-for-byte!)
struct Bw16Tables {
    uint8_t rm8_pos[30][8];     // 240 B: 30 RM(1,4) weight-8 hyperplanes
    int8_t t1[256][4];          // 1024 B: [i, j, si, sj] for first 256 Type-I pairs
    Bw16Tables() {
        int r = 0;
        for (int a = 1; a < 16; ++a) {
            for (int b = 0; b < 2; ++b) {
                int np = 0;
                for (int x = 0; x < 16; ++x)
                    if ((__builtin_popcount(a & x) & 1) == b) rm8_pos[r][np++] = static_cast<uint8_t>(x);
                r++;
            }
        }
        int ti = 0;
        for (int i = 0; i < 16 && ti < 256; ++i) {
            for (int j = i + 1; j < 16 && ti < 256; ++j) {
                for (int si : {-2, 2}) {
                    for (int sj : {-2, 2}) {
                        if (ti >= 256) break;
                        t1[ti][0] = static_cast<int8_t>(i);
                        t1[ti][1] = static_cast<int8_t>(j);
                        t1[ti][2] = static_cast<int8_t>(si);
                        t1[ti][3] = static_cast<int8_t>(sj);
                        ti++;
                    }
                }
            }
        }
    }
};

// O(30*8 + 256) exact global argmax over all 4,096 BW16 lattice vectors (all have norm^2 = 8!).
static inline int encode_bw16_4096(const float* v, const Bw16Tables& tab, float& out_dot) {
    float best_dot = -1e30f;
    int best_code = 0;
    // Type-II: 30 RM(1,4) weight-8 hyperplanes x exact optimal even-parity sign pattern
    for (int r = 0; r < 30; ++r) {
        const uint8_t* pos = tab.rm8_pos[r];
        float sum = 0.0f;
        int parity = 0;
        int m7 = 0;
        int min_t = 0;
        float min_a = 1e30f;
        for (int t = 0; t < 8; ++t) {
            float u = v[pos[t]];
            float au = std::fabs(u);
            sum += au;
            int neg = (u < 0.0f) ? 1 : 0;
            parity ^= neg;
            if (t < 7) m7 |= (neg << t);
            if (au < min_a) { min_a = au; min_t = t; }
        }
        if (parity) {
            sum -= 2.0f * min_a;
            if (min_t < 7) m7 ^= (1 << min_t);
        }
        if (sum > best_dot) {
            best_dot = sum;
            best_code = (r << 7) | m7;
        }
    }
    // Type-I: first 256 (+-2, +-2, 0^14)
    for (int t = 0; t < 256; ++t) {
        const int8_t* p = tab.t1[t];
        float d = float(p[2]) * v[p[0]] + float(p[3]) * v[p[1]];
        if (d > best_dot) {
            best_dot = d;
            best_code = 3840 + t;
        }
    }
    out_dot = best_dot;
    return best_code;
}

static inline void pack_2_12bit(int c0, int c1, uint8_t out3[3]) {
    out3[0] = static_cast<uint8_t>(c0 & 0xFF);
    out3[1] = static_cast<uint8_t>(((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4));
    out3[2] = static_cast<uint8_t>((c1 >> 4) & 0xFF);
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

static inline void pack_e8_g256_group(const float* w, const float e8_f[256][8], const float e8_n2[256], uint8_t* out34, float e8_beta = 0.0f) {
    uint8_t idx[32];
    double g_num = 0.0, g_den = 0.0, w_norm2 = 0.0;
    for (int i = 0; i < 256; ++i) w_norm2 += double(w[i]) * double(w[i]);
    for (int b = 0; b < 32; ++b) {
        const float* v = w + b * 8;
        float best = -1e30f; int bc = 0;
        for (int c = 0; c < 256; ++c) {
            const float* cp = e8_f[c];
            float dot = v[0]*cp[0]+v[1]*cp[1]+v[2]*cp[2]+v[3]*cp[3]+v[4]*cp[4]+v[5]*cp[5]+v[6]*cp[6]+v[7]*cp[7];
            float score = (c >= 240) ? (dot * 0.94280904f) : dot;
            if (score > best) { best = score; bc = c; }
        }
        idx[b] = static_cast<uint8_t>(bc);
        const float* cp = e8_f[bc];
        double d = 0.0; for (int j = 0; j < 8; ++j) d += double(v[j]) * cp[j];
        g_num += d; g_den += e8_n2[bc];
    }
    double s_mse = (g_den > 1e-12 && g_num > 0.0) ? (g_num / g_den) : 0.0;
    double gs = s_mse;
    if (e8_beta > 0.0f && s_mse > 1e-12 && w_norm2 > 0.0) {
        double s_var = std::sqrt(w_norm2 / g_den);
        gs = s_mse * std::pow(s_var / s_mse, double(e8_beta));
    }
    uint16_t gs_f16 = encode_scale_u16_pos(static_cast<float>(gs));
    std::memcpy(out34, idx, 32);
    std::memcpy(out34 + 32, &gs_f16, 2);
}

// Pack hybrid vocab matrix: rows [0..hot_rows) INT4_BP_G256 (132 B/256), [hot_rows..N) E8_240_G256 (34 B/256).
// Preceded by 8-byte header: [hot_rows: u32, reserved: u32].
static std::vector<uint8_t> pack_hybrid_vocab(
    const ggml_tensor* t, const uint8_t* raw, int K, int N_out, uint32_t hot_rows,
    const float* signs, const float e8_f[256][8], const float e8_n2[256], float e8_beta = 0.0f
) {
    const auto* tr = ggml_get_type_traits(t->type);
    const size_t rb = ggml_row_size(t->type, K);
    const int n_grp = K / 256;
    const size_t hot_rb = size_t(n_grp) * 132;
    const size_t tail_rb = size_t(n_grp) * 34;
    const size_t tail_rows = size_t(N_out) - hot_rows;
    std::vector<uint8_t> out(8 + hot_rows * hot_rb + tail_rows * tail_rb);
    std::memcpy(out.data(), &hot_rows, 4);
    uint32_t res = 0; std::memcpy(out.data() + 4, &res, 4);
    const size_t tail_base = 8 + hot_rows * hot_rb;
    std::vector<std::thread> ths;
    for (int ti = 0; ti < NUM_THREADS; ++ti) {
        ths.emplace_back([&, ti]() {
            std::vector<float> row(K);
            int r0 = (N_out * ti) / NUM_THREADS, r1 = (N_out * (ti + 1)) / NUM_THREADS;
            for (int r = r0; r < r1; ++r) {
                decode_row_f32(t->type, tr, raw + size_t(r) * rb, row.data(), K);
                if (signs) fwht_inplace(row.data(), K, signs);
                if (uint32_t(r) < hot_rows) {
                    uint8_t* dst = out.data() + 8 + size_t(r) * hot_rb;
                    for (int g = 0; g < n_grp; ++g) pack_int4_bp_g256_group(row.data() + g * 256, dst + g * 132);
                } else {
                    uint8_t* dst = out.data() + tail_base + size_t(r - hot_rows) * tail_rb;
                    for (int g = 0; g < n_grp; ++g) pack_e8_g256_group(row.data() + g * 256, e8_f, e8_n2, dst + g * 34, e8_beta);
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    return out;
}

struct TensorEntry {
    std::string name; uint32_t rank; uint64_t dims[4]; uint32_t kind; uint64_t offset; uint64_t nbytes;
};

static void write_uorq_v3(const std::string& path, const std::vector<TensorEntry>& meta, const std::vector<std::vector<uint8_t>>& blobs) {
    uint64_t hdr = 24;
    for (const auto& m : meta) hdr += 4 + m.name.size() + 4 + 32 + 8 + 8 + 8;
    uint64_t data_base = (hdr + 63ULL) & ~63ULL;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot open " + path);
    uint32_t n_t = static_cast<uint32_t>(meta.size()), flags = 0;
    ofs.write("UORQ", 4);
    ofs.write(reinterpret_cast<const char*>(&UORQ_V3), 4);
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

static std::vector<uint8_t> pack_e8_g512_matrix(
    const ggml_tensor* t, const uint8_t* raw, int E, int N_out, int K,
    const float* signs, const float e8_f[256][8], const float e8_n2[256], float e8_beta
) {
    const auto* tr = ggml_get_type_traits(t->type);
    const size_t rb = ggml_row_size(t->type, K);
    const int n_grp = K / 512;
    const size_t row_out_b = size_t(n_grp) * 66; // 64 B (64 x E8) + 2 B f16 scale
    std::vector<uint8_t> out(size_t(E) * N_out * row_out_b);
    std::vector<std::thread> ths;
    for (int ti = 0; ti < NUM_THREADS; ++ti) {
        ths.emplace_back([&, ti]() {
            std::vector<float> row(K);
            int e0 = (E * ti) / NUM_THREADS, e1 = (E * (ti + 1)) / NUM_THREADS;
            for (int e = e0; e < e1; ++e) {
                for (int r = 0; r < N_out; ++r) {
                    decode_row_f32(t->type, tr, raw + (size_t(e) * N_out + r) * rb, row.data(), K);
                    fwht_inplace(row.data(), K, signs);
                    uint8_t* dst = out.data() + (size_t(e) * N_out + r) * row_out_b;
                    for (int g = 0; g < n_grp; ++g) {
                        const float* wg = row.data() + g * 512;
                        uint8_t* gp = dst + g * 66;
                        double g_num = 0.0, g_den = 0.0, w_sq = 0.0;
                        for (int i = 0; i < 512; ++i) w_sq += double(wg[i]) * double(wg[i]);
                        for (int b = 0; b < 64; ++b) {
                            const float* v = wg + b * 8;
                            float best = -1e30f; int bc = 0;
                            for (int c = 0; c < 256; ++c) {
                                const float* cp = e8_f[c];
                                float dot = v[0]*cp[0]+v[1]*cp[1]+v[2]*cp[2]+v[3]*cp[3]+v[4]*cp[4]+v[5]*cp[5]+v[6]*cp[6]+v[7]*cp[7];
                                float score = (c >= 240) ? (dot * 0.94280904f) : dot;
                                if (score > best) { best = score; bc = c; }
                            }
                            gp[b] = static_cast<uint8_t>(bc);
                            const float* cp = e8_f[bc];
                            double d = 0.0; for (int j = 0; j < 8; ++j) d += double(v[j]) * cp[j];
                            g_num += d; g_den += e8_n2[bc];
                        }
                        double s_mse = (g_den > 1e-12 && g_num > 0.0) ? (g_num / g_den) : 0.0;
                        double gs = s_mse;
                        if (e8_beta > 0.0f && s_mse > 1e-12 && w_sq > 0.0) {
                            double s_var = std::sqrt(w_sq / g_den);
                            gs = s_mse * std::pow(s_var / s_mse, double(e8_beta));
                        }
                        uint16_t gs16 = encode_scale_u16_pos(static_cast<float>(gs));
                        std::memcpy(gp + 64, &gs16, 2);
                    }
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    return out;
}

static std::vector<uint8_t> pack_bw16_matrix(
    const ggml_tensor* t, const uint8_t* raw, int E, int N_out, int K,
    const float* signs, const Bw16Tables& tab, float bw_beta
) {
    const auto* tr = ggml_get_type_traits(t->type);
    const size_t rb = ggml_row_size(t->type, K);
    const int n_grp = K / 512;
    const size_t row_out_b = size_t(n_grp) * 50; // 48 B (32 x 12-bit) + 2 B f16 scale
    std::vector<uint8_t> out(size_t(E) * N_out * row_out_b);
    std::vector<std::thread> ths;
    for (int ti = 0; ti < NUM_THREADS; ++ti) {
        ths.emplace_back([&, ti]() {
            std::vector<float> row(K);
            int e0 = (E * ti) / NUM_THREADS, e1 = (E * (ti + 1)) / NUM_THREADS;
            for (int e = e0; e < e1; ++e) {
                for (int r = 0; r < N_out; ++r) {
                    decode_row_f32(t->type, tr, raw + (size_t(e) * N_out + r) * rb, row.data(), K);
                    fwht_inplace(row.data(), K, signs);
                    uint8_t* dst = out.data() + (size_t(e) * N_out + r) * row_out_b;
                    for (int g = 0; g < n_grp; ++g) {
                        const float* wg = row.data() + g * 512;
                        uint8_t* gp = dst + g * 50;
                        double g_num = 0.0;
                        for (int p = 0; p < 16; ++p) {
                            float d0 = 0.0f, d1 = 0.0f;
                            int c0 = encode_bw16_4096(wg + (p * 2) * 16, tab, d0);
                            int c1 = encode_bw16_4096(wg + (p * 2 + 1) * 16, tab, d1);
                            g_num += std::max(0.0f, d0) + std::max(0.0f, d1);
                            pack_2_12bit(c0, c1, gp + p * 3);
                        }
                        // Exact least-squares scale: every BW16_4096 vector has norm^2 = 8 -> sum_den = 32 * 8 = 256.
                        // Variance-preserving scale: s_var = ||w_g||_2 / sqrt(256) = ||w_g||_2 / 16.0.
                        double s_mse = (g_num > 0.0) ? (g_num / 256.0) : 0.0;
                        double gs = s_mse;
                        if (bw_beta > 0.0f && s_mse > 1e-12) {
                            double w_sq = 0.0;
                            for (int i = 0; i < 512; ++i) w_sq += double(wg[i]) * double(wg[i]);
                            double s_var = std::sqrt(w_sq) / 16.0;
                            if (s_var > 0.0) gs = s_mse * std::pow(s_var / s_mse, double(bw_beta));
                        }
                        uint16_t gs16 = encode_scale_u16_pos(static_cast<float>(gs));
                        std::memcpy(gp + 48, &gs16, 2);
                    }
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: uor_q40_pack_v3 <out_dir> [--bw-beta-gu F] [--bw-beta-dn F] [--e8-beta F] [--skip-hot]\n");
        return 1;
    }
    const std::string out_dir = argv[1];
    float bw_beta_gu = 0.0f, bw_beta_dn = 0.0f, e8_beta = 0.0f, e8_moe_beta = 0.0f;
    bool skip_hot = false, skip_moe = false, only_vocab = false, moe_e8 = false, int3_attn = false;
    int moe_e8_layers = 40;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bw-beta-gu" && i + 1 < argc) bw_beta_gu = std::strtof(argv[++i], nullptr);
        else if (a == "--bw-beta-dn" && i + 1 < argc) bw_beta_dn = std::strtof(argv[++i], nullptr);
        else if (a == "--e8-beta" && i + 1 < argc) e8_beta = std::strtof(argv[++i], nullptr);
        else if (a == "--e8-moe-beta" && i + 1 < argc) e8_moe_beta = std::strtof(argv[++i], nullptr);
        else if (a == "--moe-e8") moe_e8 = true;
        else if (a == "--moe-e8-layers" && i + 1 < argc) moe_e8_layers = std::atoi(argv[++i]);
        else if (a == "--int3-attn") int3_attn = true;
        else if (a == "--hot-vocab" && i + 1 < argc) {
            std::string v = argv[++i];
            auto cm = v.find(',');
            if (cm != std::string::npos) {
                g_hot_emb_rows = static_cast<uint32_t>(std::strtoul(v.substr(0, cm).c_str(), nullptr, 10));
                g_hot_out_rows = static_cast<uint32_t>(std::strtoul(v.substr(cm + 1).c_str(), nullptr, 10));
            }
        }
        else if (a == "--skip-hot") skip_hot = true;
        else if (a == "--skip-moe") skip_moe = true;
        else if (a == "--only-vocab") only_vocab = true;
    }
    std::printf("[pack-v3] out=%s moe_e8=%d e8_layers=%d e8_moe_beta=%.3f bw_gu=%.3f bw_dn=%.3f int3_attn=%d hot_vocab=%u,%u skip_hot=%d\n",
        out_dir.c_str(), int(moe_e8), moe_e8_layers, e8_moe_beta, bw_beta_gu, bw_beta_dn, int(int3_attn), g_hot_emb_rows, g_hot_out_rows, int(skip_hot));
    mkdir(out_dir.c_str(), 0755);
    const std::string p1 = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";

    float e8_f[256][8], e8_n2[256];
    build_e8_256(e8_f, e8_n2);
    Bw16Tables bw_tab;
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

    std::vector<TensorEntry> hot_meta, voc_meta;
    std::vector<std::vector<uint8_t>> hot_blobs, voc_blobs;

    auto t0 = std::chrono::steady_clock::now();
    const int64_t nt = gguf_get_n_tensors(uctx);
    if (!skip_hot) {
        for (int64_t i = 0; i < nt; ++i) {
            std::string nm = gguf_get_tensor_name(uctx, i);
            if (nm.rfind("blk.40.", 0) == 0) continue;
            if (nm.find("_exps.weight") != std::string::npos) continue;
            if (only_vocab && nm != "token_embd.weight" && nm != "output.weight") continue;
            struct ggml_tensor* t = ggml_get_tensor(gctx, nm.c_str());
            uint64_t nb_raw = ggml_nbytes(t);
            std::vector<uint8_t> raw(nb_raw);
            ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(uctx, i)));
            ifs.read(reinterpret_cast<char*>(raw.data()), nb_raw);

            if (nm == "token_embd.weight") {
                int K = int(t->ne[0]), N = int(t->ne[1]);
                auto b = pack_hybrid_vocab(t, raw.data(), K, N, g_hot_emb_rows, nullptr, e8_f, e8_n2, e8_beta);
                voc_meta.push_back({nm, 2, {uint64_t(K), uint64_t(N), 1, 1}, KIND_HYBRID_INT4_E8_RAW, 0, b.size()});
                voc_blobs.push_back(std::move(b));
                continue;
            }
            if (nm == "output.weight") {
                int K = int(t->ne[0]), N = int(t->ne[1]);
                auto b = pack_hybrid_vocab(t, raw.data(), K, N, g_hot_out_rows, pick_sign(K), e8_f, e8_n2, e8_beta);
                voc_meta.push_back({nm, 2, {uint64_t(K), uint64_t(N), 1, 1}, KIND_HYBRID_INT4_E8, 0, b.size()});
                voc_blobs.push_back(std::move(b));
                continue;
            }
            bool is_2d = (t->ne[1] > 1 && t->ne[2] == 1 && (t->ne[0] % 256) == 0
                          && nm.find("ssm_conv1d") == std::string::npos && nm.find("ple_conv1d") == std::string::npos);
            if (is_2d) {
                int K = int(t->ne[0]), N = int(t->ne[1]);
                const auto* tr = ggml_get_type_traits(t->type);
                size_t rb = ggml_row_size(t->type, K);
                int n_grp = K / 256;
                const float* s = pick_sign(K);
                bool use_int3 = int3_attn && (
                    nm.find("attn_qkv_gate") != std::string::npos ||
                    nm.find("ssm_beta_alpha") != std::string::npos ||
                    nm.find("ssm_out") != std::string::npos ||
                    nm.find("attn_q.weight") != std::string::npos ||
                    nm.find("attn_k.weight") != std::string::npos ||
                    nm.find("attn_v.weight") != std::string::npos ||
                    nm.find("attn_output.weight") != std::string::npos
                );
                size_t gb = use_int3 ? 100 : 132;
                std::vector<uint8_t> out(size_t(N) * n_grp * gb);
                std::vector<std::thread> ths;
                for (int ti = 0; ti < NUM_THREADS; ++ti) {
                    ths.emplace_back([&, ti]() {
                        std::vector<float> row(K);
                        int r0 = (N * ti) / NUM_THREADS, r1 = (N * (ti + 1)) / NUM_THREADS;
                        for (int r = r0; r < r1; ++r) {
                            decode_row_f32(t->type, tr, raw.data() + size_t(r) * rb, row.data(), K);
                            if (s) fwht_inplace(row.data(), K, s);
                            uint8_t* dst = out.data() + size_t(r) * n_grp * gb;
                            for (int g = 0; g < n_grp; ++g) {
                                if (use_int3) pack_int3_bp_g256_group(row.data() + g * 256, dst + g * 100);
                                else pack_int4_bp_g256_group(row.data() + g * 256, dst + g * 132);
                            }
                        }
                    });
                }
                for (auto& th : ths) th.join();
                hot_meta.push_back({nm, 2, {uint64_t(K), uint64_t(N), 1, 1}, use_int3 ? KIND_INT3_BP_G256 : KIND_INT4_BP_G256, 0, out.size()});
                hot_blobs.push_back(std::move(out));
            } else {
                uint64_t ne = ggml_nelements(t);
                const auto* tr = ggml_get_type_traits(t->type);
                std::vector<float> fbuf(ne);
                decode_row_f32(t->type, tr, raw.data(), fbuf.data(), int(ne));
                std::vector<uint8_t> b(ne * 4);
                for (uint64_t j = 0; j < ne; ++j) {
                    int32_t q = encode_q16(fbuf[j]);
                    std::memcpy(b.data() + j * 4, &q, 4);
                }
                hot_meta.push_back({nm, uint32_t(ggml_n_dims(t)),
                    {uint64_t(t->ne[0]), uint64_t(t->ne[1]), uint64_t(t->ne[2]), uint64_t(t->ne[3])},
                    KIND_Q16_VEC, 0, b.size()});
                hot_blobs.push_back(std::move(b));
            }
        }
        if (!only_vocab) write_uorq_v3(out_dir + "/uorq40_hot_core.bin", hot_meta, hot_blobs);
        write_uorq_v3(out_dir + "/uorq40_vocab.bin", voc_meta, voc_blobs);
        std::printf("[pack-v3] hot_core/vocab written in %.1fs\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }
    if (only_vocab || skip_moe) {
        gguf_free(uctx); ggml_free(gctx);
        std::printf("[pack-v3] DONE (%s)!\n", only_vocab ? "only-vocab" : "skip-moe");
        return 0;
    }

    // Pack 40 MoE layers -> UORM v3/v4 (outer moe_e8_layers as E8_240_G512 66B/512w, inner as BW16 50B/512w)
    const int e8_head = moe_e8_layers / 2;
    const int e8_tail = N_LAYERS - (moe_e8_layers - e8_head);
    for (int il = 0; il < N_LAYERS; ++il) {
        auto tl = std::chrono::steady_clock::now();
        bool use_e8 = moe_e8 && (il < e8_head || il >= e8_tail || moe_e8_layers >= N_LAYERS);
        uint32_t kind = use_e8 ? KIND_E8_240_G512 : KIND_BW16_4096_G512;
        uint64_t gb_w = use_e8 ? 66 : 50;
        std::string names[3] = {
            "blk." + std::to_string(il) + ".ffn_gate_exps.weight",
            "blk." + std::to_string(il) + ".ffn_up_exps.weight",
            "blk." + std::to_string(il) + ".ffn_down_exps.weight"
        };
        std::vector<uint8_t> packed[3];
        for (int m = 0; m < 3; ++m) {
            int64_t tid = gguf_find_tensor(uctx, names[m].c_str());
            struct ggml_tensor* t = ggml_get_tensor(gctx, names[m].c_str());
            int K = int(t->ne[0]), N = int(t->ne[1]), E = int(t->ne[2]);
            uint64_t nb = ggml_nbytes(t);
            std::vector<uint8_t> raw(nb);
            ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(uctx, tid)));
            ifs.read(reinterpret_cast<char*>(raw.data()), nb);
            if (use_e8) {
                packed[m] = pack_e8_g512_matrix(t, raw.data(), E, N, K, pick_sign(K), e8_f, e8_n2, e8_moe_beta);
            } else {
                float beta = (m == 2) ? bw_beta_dn : bw_beta_gu;
                packed[m] = pack_bw16_matrix(t, raw.data(), E, N, K, pick_sign(K), bw_tab, beta);
            }
        }
        char fn[256];
        std::snprintf(fn, sizeof(fn), "%s/uorq40_moe_L%02d.bin", out_dir.c_str(), il);
        std::ofstream ofs(fn, std::ios::binary);
        uint8_t hdr[64] = {};
        std::memcpy(hdr, "UORM", 4);
        uint32_t ver = 3, u_il = il, u_e = N_EXPERTS, u_d = 2048, u_ff = 512;
        uint64_t gate_eb = 512ULL * (2048 / 512) * gb_w;
        uint64_t down_eb = 2048ULL * (512 / 512) * gb_w;
        uint64_t exp_bytes = gate_eb * 2 + down_eb;
        std::memcpy(hdr + 4, &ver, 4);
        std::memcpy(hdr + 8, &u_il, 4);
        std::memcpy(hdr + 12, &u_e, 4);
        std::memcpy(hdr + 16, &u_d, 4);
        std::memcpy(hdr + 20, &u_ff, 4);
        std::memcpy(hdr + 24, &exp_bytes, 8);
        std::memcpy(hdr + 32, &kind, 4);
        ofs.write(reinterpret_cast<const char*>(hdr), 64);
        for (int e = 0; e < N_EXPERTS; ++e) {
            ofs.write(reinterpret_cast<const char*>(packed[0].data() + size_t(e) * gate_eb), gate_eb);
            ofs.write(reinterpret_cast<const char*>(packed[1].data() + size_t(e) * gate_eb), gate_eb);
            ofs.write(reinterpret_cast<const char*>(packed[2].data() + size_t(e) * down_eb), down_eb);
        }
        if ((il % 5) == 0 || il == 39) {
            std::printf("[pack-v3] MoE L%02d %s (%.2f MB) in %.1fs\n",
                il, use_e8 ? "E8_G512" : "BW16", (64.0 + N_EXPERTS * double(exp_bytes)) / 1e6,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count());
            std::fflush(stdout);
        }
    }
    gguf_free(uctx); ggml_free(gctx);
    std::printf("[pack-v3] DONE!\n");
    return 0;
}
