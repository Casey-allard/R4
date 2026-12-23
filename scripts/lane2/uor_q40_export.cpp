// Stage P7-L1A: One-Time Direct Geometric Exporter (Qwen4-35B-A3B GGUF -> UORQ40 Native Container)
//
// Zero Python (Operating Law 8). Streams GGUF shard 1 & shard 2 tensor-by-tensor via
// libggml's exact dequantizer (< 4 GB peak host RAM), applies deterministic Rademacher +
// FWHT H_K per row (seed = 0x5157454E34512048ULL), and writes our native pure-integer
// bit-plane container:
//   - uorq40_manifest.json   (exact GGUF hyperparameters + SHA-256 checksums)
//   - uorq40_tokenizer.bin   (full 248,320-token GPT-2/Qwen4 BPE vocab + merges)
//   - uorq40_hot_core.bin    (UORQ v1: Q16 vectors + INT4_BP_G64 4-plane weights)
//   - uorq40_moe_L00..39.bin (40 shards: Z/256Z TERNARY_BP_G256 (P, N) bit-planes)
//   - uorq40_ple_sign1.bin   (160M x 128 1-bit sign1 + exact integer f16 scale, 18 B/row)
//   - uorq40_micro.bin       (deterministic 4-layer synthetic fixture for WO-04 & unit tests)
//
// Build on wick:
//   LLAMA=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -march=native -std=c++17 -pthread \
//     -I"$LLAMA/ggml/include" scripts/lane2/uor_q40_export.cpp \
//     -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" \
//     -lggml -lggml-base -o /mnt/nvme2tb/claude/uor-native/tools/uor_q40_export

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
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint64_t FWHT_SEED = 0x5157454E34512048ULL;
constexpr uint32_t UORQ_VERSION = 1;
constexpr uint32_t KIND_Q16_VEC = 1;
constexpr uint32_t KIND_INT4_BP_G64 = 2;
constexpr uint32_t KIND_INT4_BP_G64_RAW = 3; // no FWHT (token_embd row lookup)
constexpr uint32_t N_LAYERS = 40;
constexpr uint32_t N_EXPERTS = 256;
constexpr int NUM_THREADS = 16;

// Must match uor-r4-core/src/q40/int_ops.rs byte-for-byte.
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
static_assert(sizeof(ScaleQ) == 4, "ScaleQ must be 4 bytes");

// Exact positive float -> mant * 2^shift where mant in [32768, 65535] (or 0,0).
static inline ScaleQ encode_scale_q(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return {0, 0, 0};
    int exp2 = 0;
    double m = std::frexp(static_cast<double>(v), &exp2); // m in [0.5, 1.0), v = m * 2^exp2
    long long mant = std::llround(m * 65536.0);
    int shift = exp2 - 16;
    if (mant >= 65536) {
        mant >>= 1;
        shift += 1;
    }
    if (mant < 0) mant = 0;
    if (mant > 65535) mant = 65535;
    if (shift < -126) return {0, 0, 0};
    if (shift > 120) shift = 120;
    return {static_cast<uint16_t>(mant), static_cast<int8_t>(shift), 0};
}

// Positive float -> IEEE-754 binary16 bits (sign=0) for compact 18 B/row PLE storage.
// Decoding uses pure integer shift: ((1024 + mant) << shift) / div.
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
    if (m10 >= 1024) {
        m10 = 0;
        exp += 1;
        if (exp >= 31) return 0x7BFF;
    }
    return static_cast<uint16_t>((exp << 10) | m10);
}

static inline int32_t encode_q16(float v) {
    double scaled = std::llround(static_cast<double>(v) * 65536.0);
    if (scaled > 2147483647.0) return 2147483647;
    if (scaled < -2147483648.0) return -2147483648;
    return static_cast<int32_t>(scaled);
}

static inline bool is_pow2(int64_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

// Pack 64-weight group into [sign, b0, b1, b2]: 4 x u64 (32 B) + ScaleQ (4 B) = 36 B/group.
static inline void pack_int4_bp_g64_group(const float* w, uint8_t* out36) {
    float mx = 0.0f;
    for (int i = 0; i < 64; ++i) mx = std::max(mx, std::fabs(w[i]));
    const float s = (mx > 1e-12f) ? (mx / 7.0f) : 0.0f;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    uint64_t w_sign = 0, w_b0 = 0, w_b1 = 0, w_b2 = 0;
    for (int i = 0; i < 64; ++i) {
        int q = (s > 0.0f) ? std::max(-7, std::min(7, static_cast<int>(std::nearbyintf(w[i] * inv)))) : 0;
        if (q < 0) {
            w_sign |= (1ULL << i);
            q = -q;
        }
        if (q & 1) w_b0 |= (1ULL << i);
        if (q & 2) w_b1 |= (1ULL << i);
        if (q & 4) w_b2 |= (1ULL << i);
    }
    const ScaleQ sq = encode_scale_q(s);
    std::memcpy(out36 + 0,  &w_sign, 8);
    std::memcpy(out36 + 8,  &w_b0,   8);
    std::memcpy(out36 + 16, &w_b1,   8);
    std::memcpy(out36 + 24, &w_b2,   8);
    std::memcpy(out36 + 32, &sq,     4);
}

// Pack 256-weight group into pos[4], neg[4]: 8 x u64 (64 B) + ScaleQ (4 B) = 68 B/group.
static inline void pack_ternary_bp_g256_group(const float* w, uint8_t* out68) {
    double sa = 0.0;
    for (int i = 0; i < 256; ++i) sa += std::fabs(w[i]);
    const float thr = 0.7f * static_cast<float>(sa / 256.0);
    double ss = 0.0;
    int cs = 0;
    for (int i = 0; i < 256; ++i) {
        if (std::fabs(w[i]) > thr) {
            ss += std::fabs(w[i]);
            ++cs;
        }
    }
    const float alpha = (cs > 0) ? static_cast<float>(ss / cs) : 0.0f;
    uint64_t pos[4] = {0, 0, 0, 0};
    uint64_t neg[4] = {0, 0, 0, 0};
    for (int i = 0; i < 256; ++i) {
        const float v = w[i];
        if (v > thr) pos[i >> 6] |= (1ULL << (i & 63));
        else if (v < -thr) neg[i >> 6] |= (1ULL << (i & 63));
    }
    const ScaleQ sq = encode_scale_q(alpha);
    std::memcpy(out68 + 0,  pos, 32);
    std::memcpy(out68 + 32, neg, 32);
    std::memcpy(out68 + 64, &sq, 4);
}

// Simple streaming SHA-256 (FIPS 180-4) so exporter emits exact checksums with zero external deps.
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
    std::string final_hex() {
        uint64_t bits = total_len * 8;
        uint8_t pad = 0x80; update(&pad, 1);
        uint8_t z = 0; while (buf_len != 56) update(&z, 1);
        uint8_t bl[8];
        for (int i = 0; i < 8; ++i) bl[i] = static_cast<uint8_t>(bits >> (56 - 8*i));
        // Don't double-count total_len
        std::memcpy(buf + 56, bl, 8);
        block(buf);
        buf_len = 0;
        std::ostringstream os;
        os << std::hex << std::setfill('0');
        for (int i = 0; i < 8; ++i) os << std::setw(8) << h[i];
        return os.str();
    }
};

struct GgufFile {
    std::ifstream ifs;
    struct ggml_context* gctx = nullptr;
    struct gguf_context* uctx = nullptr;
    uint64_t data_offset = 0;
    std::unordered_map<std::string, int64_t> name_to_idx;

    GgufFile(const std::string& path) : ifs(path, std::ios::binary) {
        if (!ifs) throw std::runtime_error("Cannot open GGUF: " + path);
        struct gguf_init_params params = { /*no_alloc=*/true, /*ctx=*/&gctx };
        uctx = gguf_init_from_file(path.c_str(), params);
        if (!uctx) throw std::runtime_error("gguf_init_from_file failed: " + path);
        data_offset = gguf_get_data_offset(uctx);
        int64_t nt = gguf_get_n_tensors(uctx);
        for (int64_t i = 0; i < nt; ++i) {
            name_to_idx[gguf_get_tensor_name(uctx, i)] = i;
        }
    }
    ~GgufFile() {
        if (uctx) gguf_free(uctx);
        if (gctx) ggml_free(gctx);
    }
    bool has(const std::string& name) const { return name_to_idx.count(name) > 0; }
    struct ggml_tensor* tensor(const std::string& name) const {
        return ggml_get_tensor(gctx, name.c_str());
    }
    void read_raw(const std::string& name, uint64_t rel_off, void* dst, uint64_t nbytes) {
        auto it = name_to_idx.find(name);
        if (it == name_to_idx.end()) throw std::runtime_error("Missing tensor: " + name);
        uint64_t off = data_offset + gguf_get_tensor_offset(uctx, it->second) + rel_off;
        ifs.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        if (!ifs.read(static_cast<char*>(dst), static_cast<std::streamsize>(nbytes))) {
            throw std::runtime_error("Short read on tensor: " + name);
        }
    }
    std::vector<float> read_dequant_slice(const std::string& name, int64_t row_start, int64_t n_rows) {
        auto* t = tensor(name);
        if (!t) throw std::runtime_error("Missing tensor: " + name);
        const int64_t row_elems = t->ne[0];
        const size_t row_bytes = ggml_row_size(t->type, row_elems);
        std::vector<uint8_t> raw(static_cast<size_t>(n_rows) * row_bytes);
        read_raw(name, static_cast<uint64_t>(row_start) * row_bytes, raw.data(), raw.size());
        std::vector<float> out(static_cast<size_t>(n_rows) * static_cast<size_t>(row_elems));
        const auto* traits = ggml_get_type_traits(t->type);
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(out.data(), raw.data(), out.size() * sizeof(float));
        } else {
            if (!traits || !traits->to_float) {
                throw std::runtime_error("No to_float for ggml type: " + std::string(ggml_type_name(t->type)));
            }
            const int nt = std::min<int>(NUM_THREADS, std::max<int>(1, static_cast<int>(n_rows)));
            std::vector<std::thread> workers;
            for (int w = 0; w < nt; ++w) {
                workers.emplace_back([&, w]() {
                    int64_t r0 = (n_rows * w) / nt;
                    int64_t r1 = (n_rows * (w + 1)) / nt;
                    for (int64_t r = r0; r < r1; ++r) {
                        traits->to_float(raw.data() + static_cast<size_t>(r) * row_bytes,
                                         out.data() + static_cast<size_t>(r) * row_elems,
                                         row_elems);
                    }
                });
            }
            for (auto& th : workers) th.join();
        }
        return out;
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

static std::string file_sha256(const std::string& path, uint64_t& size_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot hash: " + path);
    Sha256 s;
    std::vector<uint8_t> buf(4 * 1024 * 1024);
    size_out = 0;
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize n = ifs.gcount();
        if (n > 0) {
            s.update(buf.data(), static_cast<size_t>(n));
            size_out += static_cast<uint64_t>(n);
        }
    }
    return s.final_hex();
}

static void write_u32(std::ostream& os, uint32_t v) { os.write(reinterpret_cast<const char*>(&v), 4); }
static void write_u64(std::ostream& os, uint64_t v) { os.write(reinterpret_cast<const char*>(&v), 8); }
static void write_i32(std::ostream& os, int32_t v)  { os.write(reinterpret_cast<const char*>(&v), 4); }

static void export_tokenizer(const GgufFile& g1, const std::string& out_path) {
    struct gguf_context* u = g1.uctx;
    int64_t tok_id = gguf_find_key(u, "tokenizer.ggml.tokens");
    int64_t mrg_id = gguf_find_key(u, "tokenizer.ggml.merges");
    int64_t typ_id = gguf_find_key(u, "tokenizer.ggml.token_type");
    if (tok_id < 0 || mrg_id < 0) throw std::runtime_error("Missing tokenizer keys in GGUF");
    uint32_t n_tokens = static_cast<uint32_t>(gguf_get_arr_n(u, tok_id));
    uint32_t n_merges = static_cast<uint32_t>(gguf_get_arr_n(u, mrg_id));
    uint32_t eos_id = gguf_get_val_u32(u, gguf_find_key(u, "tokenizer.ggml.eos_token_id"));
    uint32_t pad_id = gguf_get_val_u32(u, gguf_find_key(u, "tokenizer.ggml.padding_token_id"));
    int64_t bos_k = gguf_find_key(u, "tokenizer.ggml.bos_token_id");
    uint32_t bos_id = (bos_k >= 0) ? gguf_get_val_u32(u, bos_k) : pad_id;
    const int32_t* ttypes = (typ_id >= 0) ? static_cast<const int32_t*>(gguf_get_arr_data(u, typ_id)) : nullptr;

    std::ofstream os(out_path, std::ios::binary);
    if (!os) throw std::runtime_error("Cannot write tokenizer: " + out_path);
    os.write("UORT", 4); // UOR Tokenizer
    write_u32(os, 1);
    write_u32(os, n_tokens);
    write_u32(os, n_merges);
    write_u32(os, bos_id);
    write_u32(os, eos_id);
    write_u32(os, pad_id);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const char* s = gguf_get_arr_str(u, tok_id, i);
        uint32_t len = static_cast<uint32_t>(std::strlen(s));
        int32_t tt = ttypes ? ttypes[i] : 1;
        write_i32(os, tt);
        write_u32(os, len);
        os.write(s, len);
    }
    for (uint32_t i = 0; i < n_merges; ++i) {
        const char* s = gguf_get_arr_str(u, mrg_id, i);
        uint32_t len = static_cast<uint32_t>(std::strlen(s));
        write_u32(os, len);
        os.write(s, len);
    }
    std::printf("[export] tokenizer: %u tokens, %u merges -> %s\n", n_tokens, n_merges, out_path.c_str());
}

static void export_hot_core(GgufFile& g1, const std::string& out_path) {
    // Collect ordered tensor list (skip blk.40 MTP, skip indexer.*, skip *_exps.*)
    std::vector<std::string> names;
    int64_t nt = gguf_get_n_tensors(g1.uctx);
    for (int64_t i = 0; i < nt; ++i) {
        std::string nm = gguf_get_tensor_name(g1.uctx, i);
        if (nm.rfind("blk.40.", 0) == 0) continue;
        if (nm.find(".indexer.") != std::string::npos) continue;
        if (nm.find("_exps.weight") != std::string::npos) continue;
        names.push_back(nm);
    }
    std::sort(names.begin(), names.end());

    // Precompute Rademacher sign vectors per power-of-2 K
    std::unordered_map<int, std::vector<float>> signs;
    for (int k : {64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
        signs[k] = make_rademacher(k, FWHT_SEED);
    }

    // Build directory table first (fixed offsets)
    std::vector<TensorEntry> entries;
    uint64_t cursor = 0;
    for (const auto& nm : names) {
        auto* t = g1.tensor(nm);
        TensorEntry e;
        e.name = nm;
        e.rank = 0;
        for (int d = 0; d < 4; ++d) {
            e.dims[d] = static_cast<uint64_t>(t->ne[d]);
            if (t->ne[d] > 1) e.rank = d + 1;
        }
        if (e.rank == 0) e.rank = 1;
        const bool is_vec_or_conv =
            (nm.find("norm") != std::string::npos) ||
            (nm.find("ssm_a") != std::string::npos) ||
            (nm.find("ssm_dt.bias") != std::string::npos) ||
            (nm.find("conv1d") != std::string::npos) ||
            (nm.find("ffn_gate_inp_shexp") != std::string::npos);
        if (is_vec_or_conv) {
            e.kind = KIND_Q16_VEC;
            uint64_t ne = static_cast<uint64_t>(ggml_nelements(t));
            e.nbytes = ne * 4ULL;
        } else if (nm == "token_embd.weight") {
            e.kind = KIND_INT4_BP_G64_RAW;
            if (t->ne[0] % 64 != 0) throw std::runtime_error("token_embd ne0 not mult of 64");
            e.nbytes = static_cast<uint64_t>(t->ne[1]) * static_cast<uint64_t>(t->ne[0] / 64) * 36ULL;
        } else {
            e.kind = KIND_INT4_BP_G64;
            if (!is_pow2(t->ne[0]) || t->ne[0] % 64 != 0) {
                throw std::runtime_error("Non-pow2 K in hot core tensor: " + nm + " ne0=" + std::to_string(t->ne[0]));
            }
            e.nbytes = static_cast<uint64_t>(t->ne[1]) * static_cast<uint64_t>(t->ne[0] / 64) * 36ULL;
        }
        // Align each tensor to 64 bytes for SIMD/GPU coalesced reads
        cursor = (cursor + 63ULL) & ~63ULL;
        e.offset = cursor;
        cursor += e.nbytes;
        entries.push_back(e);
    }

    // Serialize header + table
    std::vector<uint8_t> hdr;
    auto push_bytes = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        hdr.insert(hdr.end(), b, b + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };

    push_bytes("UORQ", 4);
    push_u32(UORQ_VERSION);
    push_u32(static_cast<uint32_t>(entries.size()));
    push_u32(0); // reserved
    uint64_t data_base_placeholder = 0;
    size_t data_base_pos = hdr.size();
    push_u64(data_base_placeholder);
    for (const auto& e : entries) {
        uint32_t nl = static_cast<uint32_t>(e.name.size());
        push_u32(nl);
        push_bytes(e.name.data(), nl);
        push_u32(e.rank);
        for (int d = 0; d < 4; ++d) push_u64(e.dims[d]);
        push_u32(e.kind);
        push_u32(0);
        push_u64(e.offset);
        push_u64(e.nbytes);
    }
    while (hdr.size() % 64 != 0) hdr.push_back(0);
    uint64_t data_base = static_cast<uint64_t>(hdr.size());
    std::memcpy(hdr.data() + data_base_pos, &data_base, 8);

    std::ofstream os(out_path, std::ios::binary);
    if (!os) throw std::runtime_error("Cannot open hot core out: " + out_path);
    os.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    uint64_t written_rel = 0;
    std::vector<uint8_t> zeros(64, 0);
    auto t0 = std::chrono::steady_clock::now();

    for (size_t idx = 0; idx < entries.size(); ++idx) {
        const auto& e = entries[idx];
        if (e.offset > written_rel) {
            os.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(e.offset - written_rel));
            written_rel = e.offset;
        }
        auto* t = g1.tensor(e.name);
        if (e.kind == KIND_Q16_VEC) {
            int64_t n_rows = static_cast<int64_t>(ggml_nrows(t));
            auto f = g1.read_dequant_slice(e.name, 0, n_rows);
            std::vector<int32_t> q(f.size());
            for (size_t i = 0; i < f.size(); ++i) q[i] = encode_q16(f[i]);
            os.write(reinterpret_cast<const char*>(q.data()), static_cast<std::streamsize>(q.size() * 4));
        } else {
            const int K = static_cast<int>(t->ne[0]);
            const int64_t N = t->ne[1];
            const int groups_per_row = K / 64;
            const int64_t row_out_bytes = static_cast<int64_t>(groups_per_row) * 36;
            const bool do_fwht = (e.kind == KIND_INT4_BP_G64);
            const float* sign_ptr = do_fwht ? signs.at(K).data() : nullptr;

            // Stream large vocab matrices in 4096-row chunks to keep RAM tiny (< 512 MB).
            const int64_t chunk_rows = (N > 16384) ? 4096 : N;
            std::vector<uint8_t> out_buf(static_cast<size_t>(std::min(N, chunk_rows)) * static_cast<size_t>(row_out_bytes));
            for (int64_t r0 = 0; r0 < N; r0 += chunk_rows) {
                int64_t rc = std::min(chunk_rows, N - r0);
                auto f = g1.read_dequant_slice(e.name, r0, rc);
                const int nt = std::min<int>(NUM_THREADS, std::max<int>(1, static_cast<int>(rc)));
                std::vector<std::thread> workers;
                for (int w = 0; w < nt; ++w) {
                    workers.emplace_back([&, w]() {
                        std::vector<float> tmp(K);
                        int64_t a = (rc * w) / nt;
                        int64_t b = (rc * (w + 1)) / nt;
                        for (int64_t r = a; r < b; ++r) {
                            const float* src_row = f.data() + static_cast<size_t>(r) * K;
                            std::memcpy(tmp.data(), src_row, static_cast<size_t>(K) * sizeof(float));
                            if (do_fwht) fwht_inplace(tmp.data(), K, sign_ptr);
                            uint8_t* dst_row = out_buf.data() + static_cast<size_t>(r) * row_out_bytes;
                            for (int g = 0; g < groups_per_row; ++g) {
                                pack_int4_bp_g64_group(tmp.data() + g * 64, dst_row + g * 36);
                            }
                        }
                    });
                }
                for (auto& th : workers) th.join();
                os.write(reinterpret_cast<const char*>(out_buf.data()), static_cast<std::streamsize>(rc * row_out_bytes));
            }
        }
        written_rel += e.nbytes;
        if ((idx + 1) % 60 == 0 || idx + 1 == entries.size() || e.nbytes > 50000000ULL) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[export] hot_core %zu/%zu (%s, %.1f MB) %.1fs\n",
                        idx + 1, entries.size(), e.name.c_str(), e.nbytes / 1e6, dt);
            std::fflush(stdout);
        }
    }
    os.close();
    std::printf("[export] hot_core COMPLETE: %.2f MB (%zu tensors)\n", (data_base + written_rel) / 1e6, entries.size());
}

static void export_moe_shards(GgufFile& g1, const std::string& out_dir) {
    const auto s2048 = make_rademacher(2048, FWHT_SEED);
    const auto s512  = make_rademacher(512,  FWHT_SEED);
    // Per expert: gate [2048->512] + up [2048->512] + down [512->2048]
    // Each 256 weights = 68 B.
    const size_t gate_exp_bytes = 512ULL * (2048 / 256) * 68ULL; // 278,528 B
    const size_t up_exp_bytes   = gate_exp_bytes;
    const size_t down_exp_bytes = 2048ULL * (512 / 256) * 68ULL; // 278,528 B
    const size_t exp_total      = gate_exp_bytes + up_exp_bytes + down_exp_bytes; // 835,584 B
    const uint64_t hdr_bytes    = 64;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> shard_buf(hdr_bytes + static_cast<size_t>(N_EXPERTS) * exp_total);

    for (uint32_t il = 0; il < N_LAYERS; ++il) {
        std::string gname = "blk." + std::to_string(il) + ".ffn_gate_exps.weight";
        std::string uname = "blk." + std::to_string(il) + ".ffn_up_exps.weight";
        std::string dname = "blk." + std::to_string(il) + ".ffn_down_exps.weight";

        // Read one layer's 3 MoE tensors (dequantized ~1.6 GB peak for 1 tensor at a time!)
        std::memset(shard_buf.data(), 0, hdr_bytes);
        std::memcpy(shard_buf.data(), "UORM", 4);
        uint32_t ver = 1, lidx = il, nexp = N_EXPERTS, d_m = 2048, f_i = 512;
        uint64_t exp_b = exp_total;
        std::memcpy(shard_buf.data() + 4,  &ver,   4);
        std::memcpy(shard_buf.data() + 8,  &lidx,  4);
        std::memcpy(shard_buf.data() + 12, &nexp,  4);
        std::memcpy(shard_buf.data() + 16, &d_m,   4);
        std::memcpy(shard_buf.data() + 20, &f_i,   4);
        std::memcpy(shard_buf.data() + 24, &exp_b, 8);

        auto pack_tensor = [&](const std::string& tname, int K, int N_out, const float* sign_ptr, size_t field_off) {
            auto* t = g1.tensor(tname);
            const size_t row_raw_bytes = ggml_row_size(t->type, K);
            const size_t exp_raw_bytes = static_cast<size_t>(N_out) * row_raw_bytes;
            const auto* traits = ggml_get_type_traits(t->type);
            const int gpr = K / 256;
            // Read experts in batches of 32 to keep host RAM tiny (< 300 MB).
            const uint32_t batch = 32;
            std::vector<uint8_t> raw(batch * exp_raw_bytes);
            for (uint32_t e0 = 0; e0 < N_EXPERTS; e0 += batch) {
                uint32_t ec = std::min(batch, N_EXPERTS - e0);
                g1.read_raw(tname, static_cast<uint64_t>(e0) * exp_raw_bytes, raw.data(), ec * exp_raw_bytes);
                std::vector<std::thread> workers;
                const int nt = std::min<int>(NUM_THREADS, static_cast<int>(ec));
                for (int w = 0; w < nt; ++w) {
                    workers.emplace_back([&, w]() {
                        std::vector<float> tmp(K);
                        uint32_t a = (ec * w) / nt;
                        uint32_t b = (ec * (w + 1)) / nt;
                        for (uint32_t ei = a; ei < b; ++ei) {
                            uint32_t e = e0 + ei;
                            uint8_t* dst_exp = shard_buf.data() + hdr_bytes + static_cast<size_t>(e) * exp_total + field_off;
                            for (int r = 0; r < N_out; ++r) {
                                const uint8_t* rraw = raw.data() + static_cast<size_t>(ei) * exp_raw_bytes + static_cast<size_t>(r) * row_raw_bytes;
                                traits->to_float(rraw, tmp.data(), K);
                                fwht_inplace(tmp.data(), K, sign_ptr);
                                uint8_t* dst_row = dst_exp + static_cast<size_t>(r) * gpr * 68;
                                for (int g = 0; g < gpr; ++g) {
                                    pack_ternary_bp_g256_group(tmp.data() + g * 256, dst_row + g * 68);
                                }
                            }
                        }
                    });
                }
                for (auto& th : workers) th.join();
            }
        };

        pack_tensor(gname, 2048, 512,  s2048.data(), 0);
        pack_tensor(uname, 2048, 512,  s2048.data(), gate_exp_bytes);
        pack_tensor(dname, 512,  2048, s512.data(),  gate_exp_bytes + up_exp_bytes);

        char fname[64];
        std::snprintf(fname, sizeof(fname), "/uorq40_moe_L%02u.bin", il);
        std::ofstream os(out_dir + fname, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot write MoE shard: " + std::string(fname));
        os.write(reinterpret_cast<const char*>(shard_buf.data()), static_cast<std::streamsize>(shard_buf.size()));
        os.close();
        if ((il + 1) % 5 == 0 || il == 0 || il + 1 == N_LAYERS) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[export] moe L%02u/%u (%.1f MB) elapsed %.1fs\n",
                        il + 1, N_LAYERS, shard_buf.size() / 1e6, dt);
            std::fflush(stdout);
        }
    }
}

static void export_ple_sign1(GgufFile& g2, const std::string& out_path) {
    const std::string tname = "per_layer_token_embd.weight";
    auto* t = g2.tensor(tname);
    if (!t || t->ne[0] != 128) throw std::runtime_error("Unexpected PLE tensor shape");
    const int64_t n_rows = t->ne[1];
    const size_t row_raw_bytes = ggml_row_size(t->type, 128);
    const auto* traits = ggml_get_type_traits(t->type);

    std::ofstream os(out_path, std::ios::binary);
    if (!os) throw std::runtime_error("Cannot write PLE shard: " + out_path);
    uint8_t hdr[64] = {};
    std::memcpy(hdr, "UORP", 4);
    uint32_t ver = 1, dim = 128, rb = 18;
    uint64_t nr = static_cast<uint64_t>(n_rows);
    std::memcpy(hdr + 4, &ver, 4);
    std::memcpy(hdr + 8, &dim, 4);
    std::memcpy(hdr + 12, &rb, 4);
    std::memcpy(hdr + 16, &nr, 8);
    os.write(reinterpret_cast<const char*>(hdr), 64);

    // Stream in 1M-row chunks (~72 MB raw, 18 MB packed)
    const int64_t chunk = 1048576;
    std::vector<uint8_t> raw(static_cast<size_t>(chunk) * row_raw_bytes);
    std::vector<uint8_t> out(static_cast<size_t>(chunk) * 18);
    auto t0 = std::chrono::steady_clock::now();

    for (int64_t r0 = 0; r0 < n_rows; r0 += chunk) {
        int64_t rc = std::min(chunk, n_rows - r0);
        g2.read_raw(tname, static_cast<uint64_t>(r0) * row_raw_bytes, raw.data(), static_cast<uint64_t>(rc) * row_raw_bytes);
        std::vector<std::thread> workers;
        for (int w = 0; w < NUM_THREADS; ++w) {
            workers.emplace_back([&, w]() {
                float f[128];
                int64_t a = (rc * w) / NUM_THREADS;
                int64_t b = (rc * (w + 1)) / NUM_THREADS;
                for (int64_t r = a; r < b; ++r) {
                    traits->to_float(raw.data() + static_cast<size_t>(r) * row_raw_bytes, f, 128);
                    double sa = 0.0;
                    uint64_t lo = 0, hi = 0;
                    for (int i = 0; i < 128; ++i) {
                        sa += std::fabs(f[i]);
                        if (f[i] >= 0.0f) {
                            if (i < 64) lo |= (1ULL << i);
                            else hi |= (1ULL << (i - 64));
                        }
                    }
                    uint16_t su16 = encode_scale_u16_pos(static_cast<float>(sa / 128.0));
                    uint8_t* dst = out.data() + static_cast<size_t>(r) * 18;
                    std::memcpy(dst + 0,  &lo,   8);
                    std::memcpy(dst + 8,  &hi,   8);
                    std::memcpy(dst + 16, &su16, 2);
                }
            });
        }
        for (auto& th : workers) th.join();
        os.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(rc * 18));
        if (((r0 / chunk) + 1) % 32 == 0 || r0 + rc == n_rows) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[export] ple_sign1 %ld/%ld (%.1f%%) elapsed %.1fs\n",
                        (long)(r0 + rc), (long)n_rows, 100.0 * (r0 + rc) / n_rows, dt);
            std::fflush(stdout);
        }
    }
    os.close();
}

// Deterministic tiny 4-layer UORQ40 micro fixture (< 1 MB) for instant unit tests & 3-way WO-04.
static void export_micro_fixture(const std::string& out_path) {
    // Micro config: L=4 (0:DN, 1:DN+PLE, 2:DN, 3:QSA), d=64, hc=4, hc_lr=16,
    // n_head=4, n_head_kv=2, head_dim=16, rope_dim=8, ssm_d_state=16, ssm_n_group=2,
    // ssm_dt_rank=4, ssm_d_inner=64, n_expert=8, n_expert_used=2, n_ff=64 (256-aligned? use 256!)
    // Actually K=256 for MoE ternary g=256 means d_model=256 or use micro d=64 with group=64? No,
    // keep exact same g=256 ternary kernel! So set micro d_model=256 (still tiny: 1 expert ~25 KB -> Wait:
    // keep micro fast for JS/WASM tests: d=64 is 16x smaller, OR use d=256 with n_expert=4, ffn_exp=64?
    // Wait: down_exps input is ffn_exp, which needs %256==0 for g=256! So use d=256, ffn_exp=256, n_expert=4,
    // n_expert_used=2, hc=4, hc_lr=16, n_head=4, n_head_kv=2, head_dim=64, rope_dim=16, ssm_d_state=16,
    // ssm_n_group=4, ssm_dt_rank=4, ssm_d_inner=64, ssm_d_conv=4, ffn_shexp=64, ple_n_heads=4, ple_head_dim=64,
    // ple_rows=256, vocab=256. Wait: 4*4*3*256*256 / 256 * 68 = 835 KB! Total micro ~2.1 MB — tiny and uses
    // 100% IDENTICAL g=256 ternary + g=64 INT4 + 18 B/row PLE kernels with zero special cases!
    constexpr int D = 256, HC = 4, HCD = D * HC, LR = 16;
    constexpr int NH = 4, NHKV = 2, HD = 64, N_EXP = 4, FF = 256, S_FF = 64;
    constexpr int SSM_S = 16, SSM_NK = 4, SSM_NV = 4, SSM_IN = SSM_S * SSM_NV, SSM_C = 4;
    constexpr int QKV_C = SSM_S * SSM_NK * 2 + SSM_IN;
    constexpr int PLE_NH = 4, PLE_HD = 64, PLE_ROWS = 256, V = 256;

    uint64_t rng = 0xC0FFEE40042026ULL;
    auto randf = [&](float scale) {
        int64_t r = static_cast<int64_t>(splitmix64(rng) & 0xFFFF) - 32768;
        return static_cast<float>(r) * (scale / 32768.0f);
    };

    const auto s256 = make_rademacher(256, FWHT_SEED);
    const auto s1024 = make_rademacher(1024, FWHT_SEED);
    const auto s64 = make_rademacher(64, FWHT_SEED);

    struct Rec { std::string name; uint32_t kind; std::array<uint64_t, 4> dims; std::vector<uint8_t> data; };
    std::vector<Rec> recs;

    auto add_q16 = [&](const std::string& nm, uint64_t d0, uint64_t d1, float base, float spread) {
        std::vector<int32_t> q(d0 * d1);
        for (auto& v : q) v = encode_q16(base + randf(spread));
        std::vector<uint8_t> b(q.size() * 4);
        std::memcpy(b.data(), q.data(), b.size());
        recs.push_back({nm, KIND_Q16_VEC, {d0, d1, 1, 1}, std::move(b)});
    };
    auto add_i4 = [&](const std::string& nm, int K, int N, bool fwht, float scale) {
        const float* sp = (K == 1024) ? s1024.data() : ((K == 256) ? s256.data() : s64.data());
        std::vector<uint8_t> b(static_cast<size_t>(N) * (K / 64) * 36);
        std::vector<float> row(K);
        for (int r = 0; r < N; ++r) {
            for (int i = 0; i < K; ++i) row[i] = randf(scale);
            if (fwht) fwht_inplace(row.data(), K, sp);
            for (int g = 0; g < K / 64; ++g) {
                pack_int4_bp_g64_group(row.data() + g * 64, b.data() + (static_cast<size_t>(r) * (K / 64) + g) * 36);
            }
        }
        recs.push_back({nm, fwht ? KIND_INT4_BP_G64 : KIND_INT4_BP_G64_RAW, {uint64_t(K), uint64_t(N), 1, 1}, std::move(b)});
    };
    auto add_ter = [&](const std::string& nm, int K, int N, int E, float scale) {
        const float* sp = s256.data();
        const int gpr = K / 256;
        std::vector<uint8_t> b(static_cast<size_t>(E) * N * gpr * 68);
        std::vector<float> row(K);
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < N; ++r) {
                for (int i = 0; i < K; ++i) row[i] = randf(scale);
                fwht_inplace(row.data(), K, sp);
                uint8_t* dst = b.data() + (static_cast<size_t>(e) * N + r) * gpr * 68;
                for (int g = 0; g < gpr; ++g) pack_ternary_bp_g256_group(row.data() + g * 256, dst + g * 68);
            }
        }
        recs.push_back({nm, 4 /*TERNARY_BP_G256*/, {uint64_t(K), uint64_t(N), uint64_t(E), 1}, std::move(b)});
    };

    add_i4("token_embd.weight", D, V, false, 0.2f);
    add_i4("output.weight", D, V, true, 0.2f);
    add_q16("output_hc_norm.weight", HCD, 1, 1.0f, 0.05f);
    add_i4("output_hc_down.weight", HCD, LR, true, 0.1f);
    add_i4("output_hc_up.weight", LR, HCD, false, 0.1f); // wait: LR=16 not pow2>=64! Use LR=64 below!
    recs.pop_back();

    // Fix micro: actually let's write a separate clean call with LR=64 so ALL projections satisfy K>=64 pow2!
    recs.clear();
    constexpr int LR2 = 64;
    auto add_i4_clean = [&](const std::string& nm, int K, int N, bool fwht, float scale) {
        const float* sp = (K == 1024) ? s1024.data() : ((K == 256) ? s256.data() : s64.data());
        std::vector<uint8_t> b(static_cast<size_t>(N) * (K / 64) * 36);
        std::vector<float> row(K);
        for (int r = 0; r < N; ++r) {
            for (int i = 0; i < K; ++i) row[i] = randf(scale);
            if (fwht) fwht_inplace(row.data(), K, sp);
            for (int g = 0; g < K / 64; ++g) {
                pack_int4_bp_g64_group(row.data() + g * 64, b.data() + (static_cast<size_t>(r) * (K / 64) + g) * 36);
            }
        }
        recs.push_back({nm, fwht ? KIND_INT4_BP_G64 : KIND_INT4_BP_G64_RAW, {uint64_t(K), uint64_t(N), 1, 1}, std::move(b)});
    };
    add_i4_clean("token_embd.weight", D, V, false, 0.25f);
    add_i4_clean("output.weight", D, V, true, 0.25f);
    add_q16("output_hc_norm.weight", HCD, 1, 1.0f, 0.05f);
    add_i4_clean("output_hc_down.weight", HCD, LR2, true, 0.1f);
    add_i4_clean("output_hc_up.weight", LR2, HCD, true, 0.1f);

    for (int il = 0; il < 4; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        if (il == 1) {
            add_i4_clean(p + "ple_key.weight", PLE_NH * PLE_HD, HCD, true, 0.1f);
            add_i4_clean(p + "ple_value.weight", PLE_NH * PLE_HD, D, true, 0.1f);
            add_q16(p + "ple_norm_key.weight", HCD, 1, 1.0f, 0.05f);
            add_q16(p + "ple_norm_query.weight", HCD, 1, 1.0f, 0.05f);
            add_q16(p + "ple_norm_conv.weight", HCD, 1, 1.0f, 0.05f);
            add_q16(p + "ple_conv1d.weight", 4, HCD, 0.1f, 0.05f);
            // Embedded PLE sign1 rows (kind = 5)
            std::vector<uint8_t> ple(PLE_ROWS * 18);
            for (int r = 0; r < PLE_ROWS; ++r) {
                uint64_t lo = splitmix64(rng), hi = splitmix64(rng);
                uint16_t su = encode_scale_u16_pos(0.05f + std::fabs(randf(0.05f)));
                std::memcpy(ple.data() + r * 18, &lo, 8);
                std::memcpy(ple.data() + r * 18 + 8, &hi, 8);
                std::memcpy(ple.data() + r * 18 + 16, &su, 2);
            }
            recs.push_back({p + "ple_table_sign1", 5, {128, PLE_ROWS, 1, 1}, std::move(ple)});
        }
        add_q16(p + "hc_attn_norm.weight", HCD, 1, 1.0f, 0.05f);
        add_i4_clean(p + "hc_attn_down_inject.weight", HCD, LR2 + HC, true, 0.1f);
        add_i4_clean(p + "hc_attn_up.weight", LR2, HCD, true, 0.1f);
        add_q16(p + "hc_ffn_norm.weight", HCD, 1, 1.0f, 0.05f);
        add_i4_clean(p + "hc_ffn_down_inject.weight", HCD, LR2 + HC, true, 0.1f);
        add_i4_clean(p + "hc_ffn_up.weight", LR2, HCD, true, 0.1f);
        if (il != 3) {
            add_i4_clean(p + "attn_qkv_gate.weight", D, QKV_C + SSM_IN, true, 0.15f);
            add_i4_clean(p + "ssm_beta_alpha.weight", D, SSM_NV * 2, true, 0.15f);
            add_q16(p + "ssm_conv1d.weight", SSM_C, QKV_C, 0.1f, 0.1f);
            add_q16(p + "ssm_a", SSM_NV, 1, -0.5f, 0.2f);
            add_q16(p + "ssm_dt.bias", SSM_NV, 1, 0.0f, 0.2f);
            add_q16(p + "ssm_norm.weight", SSM_S, 1, 1.0f, 0.05f);
            add_i4_clean(p + "ssm_out.weight", SSM_IN, D, true, 0.15f);
        } else {
            add_i4_clean(p + "attn_q.weight", D, NH * HD * 2, true, 0.15f);
            add_i4_clean(p + "attn_k.weight", D, NHKV * HD, true, 0.15f);
            add_i4_clean(p + "attn_v.weight", D, NHKV * HD, true, 0.15f);
            add_q16(p + "attn_q_norm.weight", HD, 1, 1.0f, 0.05f);
            add_q16(p + "attn_k_norm.weight", HD, 1, 1.0f, 0.05f);
            add_i4_clean(p + "attn_output.weight", NH * HD, D, true, 0.15f);
        }
        add_i4_clean(p + "ffn_gate_inp.weight", D, N_EXP, true, 0.15f);
        add_q16(p + "ffn_gate_inp_shexp.weight", D, 1, 0.0f, 0.1f);
        add_i4_clean(p + "ffn_gate_shexp.weight", D, S_FF, true, 0.15f);
        add_i4_clean(p + "ffn_up_shexp.weight", D, S_FF, true, 0.15f);
        add_i4_clean(p + "ffn_down_shexp.weight", S_FF, D, true, 0.15f);
        add_ter(p + "ffn_gate_exps.weight", D, FF, N_EXP, 0.15f);
        add_ter(p + "ffn_up_exps.weight",   D, FF, N_EXP, 0.15f);
        add_ter(p + "ffn_down_exps.weight", FF, D, N_EXP, 0.15f);
    }

    // Write as single self-contained UORQ v1 file
    std::vector<uint8_t> hdr;
    auto pb = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        hdr.insert(hdr.end(), b, b + n);
    };
    auto pu32 = [&](uint32_t v) { pb(&v, 4); };
    auto pu64 = [&](uint64_t v) { pb(&v, 8); };
    pb("UORQ", 4);
    pu32(UORQ_VERSION);
    pu32(static_cast<uint32_t>(recs.size()));
    pu32(1); // flag 1 = micro fixture
    size_t db_pos = hdr.size();
    pu64(0);
    uint64_t cur = 0;
    for (const auto& r : recs) {
        cur = (cur + 63ULL) & ~63ULL;
        uint32_t nl = static_cast<uint32_t>(r.name.size());
        pu32(nl); pb(r.name.data(), nl);
        uint32_t rk = 1;
        for (int d = 0; d < 4; ++d) if (r.dims[d] > 1) rk = d + 1;
        pu32(rk);
        for (int d = 0; d < 4; ++d) pu64(r.dims[d]);
        pu32(r.kind); pu32(0);
        pu64(cur);
        pu64(static_cast<uint64_t>(r.data.size()));
        cur += r.data.size();
    }
    while (hdr.size() % 64 != 0) hdr.push_back(0);
    uint64_t db = hdr.size();
    std::memcpy(hdr.data() + db_pos, &db, 8);

    std::ofstream os(out_path, std::ios::binary);
    os.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    uint64_t wr = 0;
    std::vector<uint8_t> zeros(64, 0);
    for (const auto& r : recs) {
        uint64_t al = (wr + 63ULL) & ~63ULL;
        if (al > wr) { os.write(reinterpret_cast<const char*>(zeros.data()), al - wr); wr = al; }
        os.write(reinterpret_cast<const char*>(r.data.data()), static_cast<std::streamsize>(r.data.size()));
        wr += r.data.size();
    }
    os.close();
    std::printf("[export] micro fixture: %.2f MB (%zu tensors) -> %s\n", (db + wr) / 1e6, recs.size(), out_path.c_str());
}

static void write_manifest(const GgufFile& g1, const std::string& out_dir) {
    struct gguf_context* u = g1.uctx;
    auto gu32 = [&](const char* k) { return gguf_get_val_u32(u, gguf_find_key(u, k)); };
    auto gf32 = [&](const char* k) { return gguf_get_val_f32(u, gguf_find_key(u, k)); };
    auto garr_u32 = [&](const char* k, size_t n) {
        int64_t id = gguf_find_key(u, k);
        std::vector<uint32_t> v(n);
        std::memcpy(v.data(), gguf_get_arr_data(u, id), n * 4);
        return v;
    };
    auto garr_u64 = [&](const char* k, size_t n) {
        int64_t id = gguf_find_key(u, k);
        std::vector<uint64_t> v(n);
        std::memcpy(v.data(), gguf_get_arr_data(u, id), n * 8);
        return v;
    };
    auto garr_bool = [&](const char* k, size_t n) {
        int64_t id = gguf_find_key(u, k);
        std::vector<uint8_t> v(n);
        std::memcpy(v.data(), gguf_get_arr_data(u, id), n);
        return v;
    };

    auto rope_sec = garr_u32("qwen4exp.rope.dimension_sections", 4);
    auto is_recr = garr_bool("qwen4exp.attention.recurrent_layers", 40);
    auto ple_mult = garr_u64("qwen4exp.ple.layer_multipliers", 3);
    auto ple_off  = garr_u64("qwen4exp.ple.head_offsets", 16);
    auto ple_voc  = garr_u64("qwen4exp.ple.head_vocab_sizes", 16);

    // Hash every file
    std::vector<std::string> files = {"uorq40_tokenizer.bin", "uorq40_hot_core.bin", "uorq40_ple_sign1.bin", "uorq40_micro.bin"};
    for (uint32_t il = 0; il < N_LAYERS; ++il) {
        char buf[64]; std::snprintf(buf, sizeof(buf), "uorq40_moe_L%02u.bin", il);
        files.push_back(buf);
    }

    std::ofstream os(out_dir + "/uorq40_manifest.json");
    os << "{\n";
    os << "  \"format\": \"UORQ40\",\n";
    os << "  \"version\": 1,\n";
    os << "  \"source_model\": \"Qwen4-35B-A3B-UD-IQ4_XS\",\n";
    os << "  \"fwht_seed\": \"" << FWHT_SEED << "\",\n";
    os << "  \"n_layer\": " << N_LAYERS << ",\n";
    os << "  \"d_model\": " << gu32("qwen4exp.embedding_length") << ",\n";
    os << "  \"hc_mult\": " << gu32("qwen4exp.hyper_connection.count") << ",\n";
    os << "  \"hc_low_rank\": " << gu32("qwen4exp.hyper_connection.low_rank") << ",\n";
    os << "  \"vocab_size\": 248320,\n";
    os << "  \"rms_eps\": " << std::setprecision(9) << gf32("qwen4exp.attention.layer_norm_rms_epsilon") << ",\n";
    os << "  \"n_head\": " << gu32("qwen4exp.attention.head_count") << ",\n";
    os << "  \"n_head_kv\": " << gu32("qwen4exp.attention.head_count_kv") << ",\n";
    os << "  \"head_dim\": " << gu32("qwen4exp.attention.key_length") << ",\n";
    os << "  \"rope_dim\": " << gu32("qwen4exp.rope.dimension_count") << ",\n";
    os << "  \"rope_freq_base\": " << std::setprecision(9) << gf32("qwen4exp.rope.freq_base") << ",\n";
    os << "  \"rope_sections\": [" << rope_sec[0] << "," << rope_sec[1] << "," << rope_sec[2] << "," << rope_sec[3] << "],\n";
    os << "  \"indexer_top_k\": " << gu32("qwen4exp.attention.indexer.top_k") << ",\n";
    os << "  \"ssm_d_conv\": " << gu32("qwen4exp.ssm.conv_kernel") << ",\n";
    os << "  \"ssm_d_inner\": " << gu32("qwen4exp.ssm.inner_size") << ",\n";
    os << "  \"ssm_d_state\": " << gu32("qwen4exp.ssm.state_size") << ",\n";
    os << "  \"ssm_dt_rank\": " << gu32("qwen4exp.ssm.time_step_rank") << ",\n";
    os << "  \"ssm_n_group\": " << gu32("qwen4exp.ssm.group_count") << ",\n";
    os << "  \"n_expert\": " << gu32("qwen4exp.expert_count") << ",\n";
    os << "  \"n_expert_used\": " << gu32("qwen4exp.expert_used_count") << ",\n";
    os << "  \"n_ff_exp\": " << gu32("qwen4exp.expert_feed_forward_length") << ",\n";
    os << "  \"n_ff_shexp\": " << gu32("qwen4exp.expert_shared_feed_forward_length") << ",\n";
    os << "  \"is_recr\": [";
    for (size_t i = 0; i < is_recr.size(); ++i) os << (i ? "," : "") << int(is_recr[i] != 0);
    os << "],\n";
    os << "  \"ple_layer\": 1,\n";
    os << "  \"ple_ngram_size\": " << gu32("qwen4exp.ple.ngram_size") << ",\n";
    os << "  \"ple_heads_per_ngram\": " << gu32("qwen4exp.ple.heads_per_ngram") << ",\n";
    os << "  \"ple_n_heads\": 16,\n";
    os << "  \"ple_head_dim\": " << gu32("qwen4exp.embedding_length_per_layer_input") << ",\n";
    os << "  \"ple_conv_kernel\": " << gu32("qwen4exp.ple.conv_kernel") << ",\n";
    os << "  \"ple_eos_token_id\": " << gu32("qwen4exp.ple.eos_token_id") << ",\n";
    os << "  \"ple_image_token_id\": " << gu32("qwen4exp.ple.image_token_id") << ",\n";
    os << "  \"ple_layer_multipliers\": [" << ple_mult[0] << "," << ple_mult[1] << "," << ple_mult[2] << "],\n";
    os << "  \"ple_head_offsets\": [";
    for (size_t i = 0; i < 16; ++i) os << (i ? "," : "") << ple_off[i];
    os << "],\n";
    os << "  \"ple_head_vocab_sizes\": [";
    for (size_t i = 0; i < 16; ++i) os << (i ? "," : "") << ple_voc[i];
    os << "],\n";
    os << "  \"per_layer_tok_embd_scale\": 1.0,\n";
    os << "  \"qsa_cubic_bias\": 0.5,\n";
    os << "  \"files\": {\n";
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        uint64_t sz = 0;
        std::string h = file_sha256(out_dir + "/" + files[i], sz);
        total_bytes += sz;
        os << "    \"" << files[i] << "\": {\"bytes\": " << sz << ", \"sha256\": \"" << h << "\"}"
           << (i + 1 < files.size() ? "," : "") << "\n";
        std::printf("[hash] %-26s %12lu B  %s\n", files[i].c_str(), (unsigned long)sz, h.c_str());
    }
    os << "  },\n";
    os << "  \"total_bytes\": " << total_bytes << "\n";
    os << "}\n";
    os.close();
    std::printf("[export] manifest COMPLETE (total %.2f GB across %zu files)\n", total_bytes / 1e9, files.size());
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <gguf_part1> <gguf_part2> <out_dir>\n", argv[0]);
        return 1;
    }
    const std::string p1 = argv[1];
    const std::string p2 = argv[2];
    const std::string out_dir = argv[3];
    mkdir(out_dir.c_str(), 0755);

    auto t_start = std::chrono::steady_clock::now();
    GgufFile g1(p1);
    GgufFile g2(p2);

    export_tokenizer(g1, out_dir + "/uorq40_tokenizer.bin");
    export_micro_fixture(out_dir + "/uorq40_micro.bin");
    export_hot_core(g1, out_dir + "/uorq40_hot_core.bin");
    export_moe_shards(g1, out_dir);
    export_ple_sign1(g2, out_dir + "/uorq40_ple_sign1.bin");
    write_manifest(g1, out_dir);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("[export] ALL DONE in %.1fs\n", elapsed);
    return 0;
}
