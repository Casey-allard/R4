// Fast C++ libllama Option-A Qwen4-35B-A3B -> UORD v1 Teacher Logit Exporter.
//
// Feeds Qwen4-35B-A3B its full native 248,044-vocab tokenization (0.7884 BPB)
// and projects exact top-64 probabilities onto qwen4_prefix32k (0..32,763) via
// byte-aligned prefix-tree marginalization, writing SHA-256 verified UORD v1
// shards + canonical manifest.uord.json in exact lockstep with gate1.rs
// fill_batch_from_slice().
//
// Build on wick:
//   LLAMA=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -std=c++17 -fopenmp -I"$LLAMA/include" -I"$LLAMA/ggml/include" qwen4_export_uord.cpp -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" -lllama -lggml -lggml-base -lcrypto -o /mnt/nvme2tb/claude/uor-native/tools/qwen4_export_uord

#include "ggml-backend.h"
#include "llama.h"
#include "qwen4_gpu_topm.h"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t UORD_MAGIC = 0x554F5244u;
constexpr uint32_t UORD_VERSION = 1u;
constexpr uint32_t Q4OA_MAGIC = 0x414F3451u; // "Q4OA" LE

struct Q4OATables {
    uint32_t vocab_32k = 0;
    uint32_t vocab_full = 0;
    std::vector<uint8_t> is_special;
    std::vector<uint32_t> offsets;
    std::vector<uint8_t> raw_bytes;
    std::vector<uint16_t> map_248k_to_32k;

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Failed to open tables: " + path);
        uint32_t hdr[5] = {};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || hdr[0] != Q4OA_MAGIC || hdr[1] != 1u) {
            throw std::runtime_error("Invalid Q4OA header in " + path);
        }
        vocab_32k = hdr[2];
        vocab_full = hdr[3];
        uint32_t n_bytes = hdr[4];
        is_special.resize(vocab_32k);
        offsets.resize(vocab_32k + 1);
        raw_bytes.resize(n_bytes);
        map_248k_to_32k.resize(vocab_full);
        f.read(reinterpret_cast<char*>(is_special.data()), is_special.size());
        f.read(reinterpret_cast<char*>(offsets.data()), offsets.size() * sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(raw_bytes.data()), raw_bytes.size());
        f.read(reinterpret_cast<char*>(map_248k_to_32k.data()), map_248k_to_32k.size() * sizeof(uint16_t));
        if (!f) throw std::runtime_error("Truncated Q4OA table file: " + path);
    }

    inline const uint8_t* tok_data(uint32_t id, uint32_t& len) const {
        uint32_t s = offsets[id];
        uint32_t e = offsets[id + 1];
        len = e - s;
        return raw_bytes.data() + s;
    }
};

struct UortStream {
    uint32_t vocab_size = 0;
    uint64_t total_tokens = 0;
    uint64_t train_len = 0;
    std::vector<uint16_t> tokens;

    void load_train(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Failed to open UORT tokens: " + path);
        std::streamsize sz = f.tellg();
        f.seekg(0, std::ios::beg);
        if (sz < 64) throw std::runtime_error("Truncated UORT file: " + path);
        uint8_t hdr[64] = {};
        f.read(reinterpret_cast<char*>(hdr), 64);
        if (std::memcmp(hdr, "UORT", 4) != 0) {
            throw std::runtime_error("Expected UORT magic in " + path);
        }
        uint32_t ver = 0;
        std::memcpy(&ver, hdr + 4, 4);
        if (ver != 1) throw std::runtime_error("Expected UORT version 1");
        uint64_t hdr_count = 0;
        std::memcpy(&hdr_count, hdr + 8, 8);
        std::memcpy(&vocab_size, hdr + 16, 4);
        if (vocab_size == 0) vocab_size = 4096;
        uint64_t avail = static_cast<uint64_t>(sz - 64) / 2;
        total_tokens = (hdr_count > 0) ? std::min(hdr_count, avail) : avail;
        // Exact gate1.rs split (non-smoke): val_len = min(2_000_000, total / 10)
        uint64_t val_len = std::min<uint64_t>(2000000ULL, total_tokens / 10ULL);
        train_len = total_tokens - val_len;
        tokens.resize(train_len);
        f.read(reinterpret_cast<char*>(tokens.data()), train_len * sizeof(uint16_t));
        if (!f) throw std::runtime_error("Failed to read UORT train tokens from " + path);
    }
};

std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) {
    std::array<uint8_t, 32> out{};
    unsigned int out_len = 0;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1 ||
        EVP_DigestUpdate(ctx, data, len) != 1 ||
        EVP_DigestFinal_ex(ctx, out.data(), &out_len) != 1 ||
        out_len != 32) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("OpenSSL SHA-256 failed");
    }
    EVP_MD_CTX_free(ctx);
    return out;
}

std::string hex_encode(const std::array<uint8_t, 32>& d) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t b : d) oss << std::setw(2) << static_cast<unsigned>(b);
    return oss.str();
}

inline void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    buf.insert(buf.end(), b, b + 4);
}

inline void append_i16(std::vector<uint8_t>& buf, int16_t v) {
    uint8_t b[2];
    std::memcpy(b, &v, 2);
    buf.insert(buf.end(), b, b + 2);
}

inline int16_t logprob_to_q88(double lp) {
    long long q = std::llround(lp * 256.0);
    if (q < -32768) q = -32768;
    if (q > 32767) q = 32767;
    return static_cast<int16_t>(q);
}

struct Cand {
    uint32_t id;
    int16_t q88;
};

struct TokenRec {
    uint32_t token_id;
    std::vector<Cand> cands;
};

struct ShardEntry {
    size_t index = 0;
    std::string filename;
    uint64_t num_tokens = 0;
    uint64_t byte_length = 0;
    uint64_t token_offset_start = 0;
    uint64_t token_offset_end = 0;
    std::string sha256;
};

void write_manifest_atomic(
    const std::string& out_dir,
    uint32_t vocab_size,
    uint32_t top_k,
    uint32_t tokens_per_shard,
    uint64_t total_tokens,
    uint64_t total_bytes,
    const std::vector<ShardEntry>& shards
) {
    auto make_body = [&](bool pretty) {
        std::ostringstream o;
        const char* sp = pretty ? ": " : ":";
        auto nl = [&](int ind) {
            return pretty ? (std::string("\n") + std::string(ind * 2, ' ')) : std::string();
        };
        o << "{";
        o << nl(1) << "\"flags\"" << sp << 0 << ",";
        o << nl(1) << "\"format\"" << sp << "\"UORD-v1-shards\"" << ",";
        o << nl(1) << "\"schemaVersion\"" << sp << 1 << ",";
        o << nl(1) << "\"shardCount\"" << sp << shards.size() << ",";
        o << nl(1) << "\"shards\"" << sp << "[";
        for (size_t i = 0; i < shards.size(); ++i) {
            const auto& s = shards[i];
            if (i > 0) o << ",";
            o << nl(2) << "{";
            o << nl(3) << "\"byteLength\"" << sp << s.byte_length << ",";
            o << nl(3) << "\"filename\"" << sp << "\"" << s.filename << "\"" << ",";
            o << nl(3) << "\"index\"" << sp << s.index << ",";
            o << nl(3) << "\"numTokens\"" << sp << s.num_tokens << ",";
            o << nl(3) << "\"sha256\"" << sp << "\"" << s.sha256 << "\"" << ",";
            o << nl(3) << "\"tokenOffsetEnd\"" << sp << s.token_offset_end << ",";
            o << nl(3) << "\"tokenOffsetStart\"" << sp << s.token_offset_start << ",";
            o << nl(3) << "\"uorAddr\"" << sp << "\"uor://sha256/" << s.sha256 << "\"";
            o << nl(2) << "}";
        }
        if (!shards.empty()) o << nl(1);
        o << "],";
        o << nl(1) << "\"tokensPerShard\"" << sp << tokens_per_shard << ",";
        o << nl(1) << "\"topK\"" << sp << top_k << ",";
        o << nl(1) << "\"totalBytes\"" << sp << total_bytes << ",";
        o << nl(1) << "\"totalTokens\"" << sp << total_tokens << ",";
        o << nl(1) << "\"vocabSize\"" << sp << vocab_size;
        if (pretty) o << "\n";
        o << "}";
        return o.str();
    };

    std::string canonical = make_body(false);
    std::string m_sha = hex_encode(sha256_bytes(reinterpret_cast<const uint8_t*>(canonical.data()), canonical.size()));

    std::ostringstream out;
    out << "{\n";
    out << "  \"flags\": 0,\n";
    out << "  \"format\": \"UORD-v1-shards\",\n";
    out << "  \"manifestSha256\": \"" << m_sha << "\",\n";
    out << "  \"manifestUorAddr\": \"uor://sha256/" << m_sha << "\",\n";
    out << "  \"schemaVersion\": 1,\n";
    out << "  \"shardCount\": " << shards.size() << ",\n";
    out << "  \"shards\": [";
    for (size_t i = 0; i < shards.size(); ++i) {
        const auto& s = shards[i];
        if (i > 0) out << ",";
        out << "\n    {\n";
        out << "      \"byteLength\": " << s.byte_length << ",\n";
        out << "      \"filename\": \"" << s.filename << "\",\n";
        out << "      \"index\": " << s.index << ",\n";
        out << "      \"numTokens\": " << s.num_tokens << ",\n";
        out << "      \"sha256\": \"" << s.sha256 << "\",\n";
        out << "      \"tokenOffsetEnd\": " << s.token_offset_end << ",\n";
        out << "      \"tokenOffsetStart\": " << s.token_offset_start << ",\n";
        out << "      \"uorAddr\": \"uor://sha256/" << s.sha256 << "\"\n";
        out << "    }";
    }
    if (!shards.empty()) out << "\n  ";
    out << "],\n";
    out << "  \"tokensPerShard\": " << tokens_per_shard << ",\n";
    out << "  \"topK\": " << top_k << ",\n";
    out << "  \"totalBytes\": " << total_bytes << ",\n";
    out << "  \"totalTokens\": " << total_tokens << ",\n";
    out << "  \"vocabSize\": " << vocab_size << "\n";
    out << "}\n";

    std::string tmp_path = out_dir + "/manifest.uord.json.tmp";
    std::string final_path = out_dir + "/manifest.uord.json";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Failed to write " + tmp_path);
    std::string s = out.str();
    f.write(s.data(), s.size());
    f.close();
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        throw std::runtime_error("Failed to rename manifest into place");
    }
}

void make_sharp_one_hot(uint32_t target_id, uint32_t vocab_32k, uint32_t top_k, std::vector<Cand>& out) {
    out.resize(top_k);
    uint32_t t = (target_id < vocab_32k) ? target_id : 0u;
    out[0] = Cand{t, 0};
    uint32_t pad = 0;
    for (uint32_t j = 1; j < top_k; ++j) {
        if (pad == t) ++pad;
        out[j] = Cand{pad, -4096};
        ++pad;
    }
}

struct Options {
    std::string model = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
    std::string tables = "/mnt/nvme2tb/claude/uor-native/teachers/tokenizers/qwen4_option_a_tables.bin";
    std::string data = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string out_dir;
    uint32_t batch = 24;
    uint32_t seq_len = 512;
    uint64_t start_step = 0;
    uint64_t num_steps = 16;
    uint32_t tokens_per_shard = 196608;
    uint32_t top_k = 16;
    uint32_t max_batch_toks = 1024;
    uint32_t n_seq_max = 1;
    int32_t ngl = 99;
    int32_t threads = 16;
    int32_t top_m_full = 64;
    bool no_cpu_embd = false;
    bool cpu_proj = false;
    bool quiet_llama = true;
};

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") o.model = next();
        else if (a == "--tables") o.tables = next();
        else if (a == "--data") o.data = next();
        else if (a == "--out-dir") o.out_dir = next();
        else if (a == "--batch") o.batch = std::stoul(next());
        else if (a == "--seq-len") o.seq_len = std::stoul(next());
        else if (a == "--start-step") o.start_step = std::stoull(next());
        else if (a == "--num-steps") o.num_steps = std::stoull(next());
        else if (a == "--tokens-per-shard") o.tokens_per_shard = std::stoul(next());
        else if (a == "--top-k") o.top_k = std::stoul(next());
        else if (a == "--max-batch-toks") o.max_batch_toks = std::stoul(next());
        else if (a == "--n-seq-max") o.n_seq_max = std::stoul(next());
        else if (a == "--ngl") o.ngl = std::stoi(next());
        else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--top-m-full") o.top_m_full = std::stoi(next());
        else if (a == "--no-cpu-embd") o.no_cpu_embd = true;
        else if (a == "--cpu-proj") o.cpu_proj = true;
        else if (a == "--verbose-llama") o.quiet_llama = false;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (o.out_dir.empty()) throw std::runtime_error("--out-dir is required");
    if (o.top_k < 1 || o.top_k > 64) throw std::runtime_error("--top-k must be in 1..=64");
    return o;
}

void quiet_log_cb(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

struct PendingPos {
    uint32_t out_idx;     // index in seq_out [0..seq_len-1]
    uint32_t tgt_tok;     // expected next 32k token (< 32764)
    int32_t batch_tok_idx;
};

struct Segment {
    std::vector<llama_token> q_toks;
    std::vector<PendingPos> pending;
};

} // namespace

int main(int argc, char** argv) {
    try {
        Options opt = parse_args(argc, argv);
        if (opt.quiet_llama) llama_log_set(quiet_log_cb, nullptr);

        Q4OATables tab;
        tab.load(opt.tables);
        UortStream ds;
        ds.load_train(opt.data);
        if (ds.vocab_size != tab.vocab_32k) {
            throw std::runtime_error("Dataset vocab_size mismatch vs Q4OA tables");
        }
        uint64_t cursor_mod = (ds.train_len > static_cast<uint64_t>(opt.seq_len + 2))
            ? (ds.train_len - (opt.seq_len + 2))
            : 1ULL;

        std::cout << "[Q4-UORD] Loaded tables (vocab_32k=" << tab.vocab_32k
                  << ", vocab_full=" << tab.vocab_full
                  << ") & UORT train=" << ds.train_len
                  << " (cursor_mod=" << cursor_mod << ")\n";
        std::cout << "[Q4-UORD] Plan: batch=" << opt.batch << " seq_len=" << opt.seq_len
                  << " start_step=" << opt.start_step << " num_steps=" << opt.num_steps
                  << " total_tokens=" << (opt.num_steps * opt.batch * opt.seq_len)
                  << " top_k=" << opt.top_k << " tokens_per_shard=" << opt.tokens_per_shard
                  << " max_batch_toks=" << opt.max_batch_toks << " n_seq_max=" << opt.n_seq_max
                  << " threads=" << opt.threads << "\n" << std::flush;

        std::string mkdir_cmd = "mkdir -p '" + opt.out_dir + "'";
        if (std::system(mkdir_cmd.c_str()) != 0) {
            throw std::runtime_error("Failed to create out_dir: " + opt.out_dir);
        }

        llama_backend_init();
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = opt.ngl;
        llama_model_tensor_buft_override ov[2] = {
            {"per_layer_token_embd.weight", ggml_backend_cpu_buffer_type()},
            {nullptr, nullptr},
        };
        if (!opt.no_cpu_embd) {
            mparams.tensor_buft_overrides = ov;
        }
        auto t_load0 = std::chrono::steady_clock::now();
        llama_model* model = llama_model_load_from_file(opt.model.c_str(), mparams);
        if (!model) throw std::runtime_error("llama_model_load_from_file failed");
        const llama_vocab* vocab = llama_model_get_vocab(model);
        int32_t gguf_n_vocab = llama_vocab_n_tokens(vocab);
        if (gguf_n_vocab < static_cast<int32_t>(tab.vocab_full)) {
            throw std::runtime_error("GGUF n_vocab smaller than Q4OA vocab_full");
        }

        // Cross-check first 32,764 token pieces against Q4OA table
        int piece_mism = 0;
        char pbuf[1024];
        for (uint32_t id = 0; id < 32764; ++id) {
            int32_t pn = llama_token_to_piece(vocab, static_cast<llama_token>(id), pbuf, sizeof(pbuf), 0, false);
            uint32_t tlen = 0;
            const uint8_t* tptr = tab.tok_data(id, tlen);
            if (pn != static_cast<int32_t>(tlen) || (tlen > 0 && std::memcmp(pbuf, tptr, tlen) != 0)) {
                if (piece_mism < 5) {
                    std::cerr << "[WARN] piece mismatch id=" << id << " gguf_len=" << pn << " tab_len=" << tlen << "\n";
                }
                ++piece_mism;
            }
        }
        if (piece_mism > 0) {
            throw std::runtime_error("Prefix 0..32763 GGUF vs Q4OA raw byte mismatch count=" + std::to_string(piece_mism));
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = opt.max_batch_toks;
        cparams.n_batch = opt.max_batch_toks;
        cparams.n_ubatch = opt.max_batch_toks;
        cparams.n_seq_max = opt.n_seq_max;
        cparams.n_outputs_max = opt.max_batch_toks;
        cparams.kv_unified = false;
        cparams.n_threads = opt.threads;
        cparams.n_threads_batch = opt.threads;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context* ctx = llama_init_from_model(model, cparams);
        if (!ctx) throw std::runtime_error("llama_init_from_model failed");

        struct GpuCbCtx {
            Qwen4GpuTopMState* st = nullptr;
            int32_t top_m = 64;
            int rc = 0;
        };
        const int32_t gpu_top_m = std::max(opt.top_m_full, static_cast<int32_t>(opt.top_k));
        GpuCbCtx gpu_ctx;
        if (!opt.cpu_proj) {
            gpu_ctx.st = qwen4_gpu_topm_create(static_cast<int32_t>(opt.max_batch_toks), 512, gguf_n_vocab);
            if (!gpu_ctx.st) throw std::runtime_error("qwen4_gpu_topm_create failed");
            gpu_ctx.top_m = gpu_top_m;
            auto on_logits_gpu = [](const float* d_logits, int32_t n_outputs, int32_t n_vocab, int32_t row_offset, bool is_host, void* user_data) {
                auto* gc = static_cast<GpuCbCtx*>(user_data);
                if (gc->rc != 0) return;
                gc->rc = qwen4_gpu_topm_run(gc->st, d_logits, n_outputs, n_vocab, row_offset, gc->top_m, is_host);
            };
            llama_set_logits_gpu_cb(ctx, on_logits_gpu, &gpu_ctx);
        }

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::cout << "[Q4-UORD] Loaded model (gguf_n_vocab=" << gguf_n_vocab
                  << ", prefix_verified=32764/32764, mode=" << (opt.cpu_proj ? "cpu" : "gpu_topm") << ") in "
                  << std::fixed << std::setprecision(2) << load_s << "s\n" << std::flush;

        llama_batch batch = llama_batch_init(static_cast<int32_t>(opt.max_batch_toks), 0, 1);

        const uint32_t first_special = 32764u;
        std::vector<TokenRec> shard_recs;
        shard_recs.reserve(opt.tokens_per_shard);
        std::vector<ShardEntry> shard_entries;
        uint64_t shard_start_off = 0;
        uint64_t total_bytes = 0;
        uint64_t exported_tokens = 0;
        std::vector<uint8_t> shard_buf;

        auto flush_shard = [&]() {
            if (shard_recs.empty()) return;
            size_t idx = shard_entries.size();
            std::ostringstream fn;
            fn << "shard-" << std::setw(6) << std::setfill('0') << idx << ".uord";
            std::string filename = fn.str();

            size_t payload_sz = 24 + shard_recs.size() * (4 + opt.top_k * 6);
            shard_buf.clear();
            shard_buf.reserve(payload_sz + 32);
            append_u32(shard_buf, UORD_MAGIC);
            append_u32(shard_buf, UORD_VERSION);
            append_u32(shard_buf, static_cast<uint32_t>(shard_recs.size()));
            append_u32(shard_buf, opt.top_k);
            append_u32(shard_buf, tab.vocab_32k);
            append_u32(shard_buf, 0u);
            for (const auto& rec : shard_recs) {
                append_u32(shard_buf, rec.token_id);
                for (const auto& c : rec.cands) {
                    append_u32(shard_buf, c.id);
                    append_i16(shard_buf, c.q88);
                }
            }
            auto payload_sha = sha256_bytes(shard_buf.data(), shard_buf.size());
            shard_buf.insert(shard_buf.end(), payload_sha.begin(), payload_sha.end());
            auto file_sha = sha256_bytes(shard_buf.data(), shard_buf.size());
            std::string file_sha_hex = hex_encode(file_sha);

            std::string path = opt.out_dir + "/" + filename;
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            if (!out) throw std::runtime_error("Failed to write shard " + path);
            out.write(reinterpret_cast<const char*>(shard_buf.data()), shard_buf.size());
            out.close();

            ShardEntry e;
            e.index = idx;
            e.filename = filename;
            e.num_tokens = shard_recs.size();
            e.byte_length = shard_buf.size();
            e.token_offset_start = shard_start_off;
            e.token_offset_end = shard_start_off + e.num_tokens;
            e.sha256 = file_sha_hex;
            shard_entries.push_back(std::move(e));

            shard_start_off += shard_recs.size();
            total_bytes += shard_buf.size();
            shard_recs.clear();

            write_manifest_atomic(
                opt.out_dir, tab.vocab_32k, opt.top_k, opt.tokens_per_shard,
                shard_start_off, total_bytes, shard_entries
            );
        };

        // Stats
        uint64_t stat_total = 0;
        uint64_t stat_aligned = 0;
        uint64_t stat_interior = 0;
        uint64_t stat_special = 0;
        uint64_t stat_fallback = 0;
        uint64_t stat_teacher_top1_hits = 0;
        uint64_t stat_tgt_in_topk = 0;
        double stat_teacher_nll_sum = 0.0;
        uint64_t stat_qwen_toks = 0;
        uint64_t stat_decode_calls = 0;
        uint64_t stat_fallback_msgs = 0;
        double stat_decode_s = 0.0;
        double stat_proj_s = 0.0;

        auto t_start = std::chrono::steady_clock::now();
        omp_set_num_threads(opt.threads);

        std::vector<uint16_t> in_toks(opt.seq_len);
        std::vector<uint16_t> tgt_toks(opt.seq_len);
        std::vector<std::vector<Cand>> seq_cands(opt.seq_len);
        std::vector<uint32_t> end_byte_32k(opt.seq_len);
        std::vector<llama_token> q_toks_tmp;
        std::vector<uint32_t> end_byte_q;
        std::string seg_text;

        const uint64_t n_tok_step = static_cast<uint64_t>(opt.batch) * static_cast<uint64_t>(opt.seq_len);

        // Build all segments for the packed batch buffer across sequences
        struct PackedJob {
            uint32_t seq_idx; // 0..batch-1 (for storing results back in exact order)
            std::vector<llama_token> q_toks;
            std::vector<PendingPos> pending;
        };

        auto run_packed_batch = [&](std::vector<PackedJob>& jobs, std::vector<std::vector<std::vector<Cand>>>& batch_out) {
            if (jobs.empty()) return;
            llama_memory_clear(llama_get_memory(ctx), true);
            batch.n_tokens = 0;
            struct ProjTask {
                uint32_t seq_idx;
                uint32_t out_idx;
                uint32_t tgt_tok;
                int32_t batch_idx;
            };
            std::vector<ProjTask> tasks;

            for (size_t j = 0; j < jobs.size(); ++j) {
                const auto& job = jobs[j];
                int32_t base_idx = batch.n_tokens;
                for (size_t p = 0; p < job.q_toks.size(); ++p) {
                    int32_t bi = batch.n_tokens++;
                    batch.token[bi] = job.q_toks[p];
                    batch.pos[bi] = static_cast<llama_pos>(p);
                    batch.n_seq_id[bi] = 1;
                    batch.seq_id[bi][0] = static_cast<llama_seq_id>(j);
                    batch.logits[bi] = 0;
                }
                for (const auto& pp : job.pending) {
                    int32_t bi = base_idx + pp.batch_tok_idx;
                    batch.logits[bi] = 1;
                    tasks.push_back(ProjTask{job.seq_idx, pp.out_idx, pp.tgt_tok, bi});
                }
            }

            if (gpu_ctx.st) {
                qwen4_gpu_topm_clear_batch(gpu_ctx.st);
                gpu_ctx.rc = 0;
            }
            auto td0 = std::chrono::steady_clock::now();
            int32_t rc = llama_decode(ctx, batch);
            double td1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            stat_decode_s += td1;
            stat_decode_calls += 1;
            stat_qwen_toks += static_cast<uint64_t>(batch.n_tokens);
            if (rc != 0) {
                throw std::runtime_error("llama_decode failed with code " + std::to_string(rc));
            }
            if (gpu_ctx.st && gpu_ctx.rc != 0) {
                throw std::runtime_error(std::string("qwen4_gpu_topm_run failed: ") + qwen4_gpu_topm_last_error(gpu_ctx.st));
            }

            std::vector<int64_t> row_idx;
            const int32_t* g_counts = nullptr;
            const float* g_max = nullptr;
            const double* g_sum_exp = nullptr;
            const float* g_vals = nullptr;
            const int32_t* g_ids = nullptr;
            int32_t g_max_cand = 0;
            if (gpu_ctx.st) {
                row_idx.resize(tasks.size());
                for (size_t ti = 0; ti < tasks.size(); ++ti) {
                    row_idx[ti] = llama_output_resolve_row(ctx, tasks[ti].batch_idx);
                }
                g_counts = qwen4_gpu_topm_counts(gpu_ctx.st);
                g_max = qwen4_gpu_topm_max(gpu_ctx.st);
                g_sum_exp = qwen4_gpu_topm_sum_exp(gpu_ctx.st);
                g_vals = qwen4_gpu_topm_vals(gpu_ctx.st);
                g_ids = qwen4_gpu_topm_ids(gpu_ctx.st);
                g_max_cand = qwen4_gpu_topm_max_cand(gpu_ctx.st);
            }

            auto tp0 = std::chrono::steady_clock::now();
            uint64_t local_hits = 0;
            uint64_t local_in_topk = 0;
            double local_nll = 0.0;
            const int32_t V = gguf_n_vocab;
            const uint32_t top_k = opt.top_k;
            const uint32_t top_m = static_cast<uint32_t>(std::max(opt.top_m_full, static_cast<int32_t>(top_k)));

            #pragma omp parallel reduction(+:local_hits,local_in_topk,local_nll)
            {
                std::vector<std::pair<float, int32_t>> cand_full;
                cand_full.reserve(512);
                std::vector<std::pair<uint32_t, double>> agg;
                agg.reserve(top_m);
                std::vector<std::pair<double, uint32_t>> sorted32;
                sorted32.reserve(top_m);

                #pragma omp for schedule(static)
                for (size_t ti = 0; ti < tasks.size(); ++ti) {
                    const auto& task = tasks[ti];
                    float max_l = -std::numeric_limits<float>::infinity();
                    cand_full.clear();

                    const float* logits = nullptr;
                    bool used_gpu = false;
                    double gpu_sum_exp = 0.0;
                    if (gpu_ctx.st) {
                        const int32_t r = static_cast<int32_t>(row_idx[ti]);
                        if (r < 0 || r >= static_cast<int32_t>(opt.max_batch_toks)) continue;
                        const int32_t cnt = g_counts[r];
                        if (cnt >= 0) {
                            max_l = g_max[r];
                            gpu_sum_exp = g_sum_exp[r];
                            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(g_max_cand);
                            cand_full.resize(static_cast<size_t>(cnt));
                            for (int32_t k = 0; k < cnt; ++k) {
                                cand_full[static_cast<size_t>(k)] = {g_vals[base + k], g_ids[base + k]};
                            }
                            used_gpu = true;
                        } else {
                            logits = qwen4_gpu_topm_fallback_row(gpu_ctx.st, r);
                        }
                    } else {
                        logits = llama_get_logits_ith(ctx, task.batch_idx);
                    }

                    if (!used_gpu) {
                        if (!logits) continue;
                        // Pass 1: find max logit (auto-vectorized float scan, zero exp)
                        for (int32_t v = 0; v < V; ++v) {
                            float lv = logits[v];
                            if (lv > max_l) max_l = lv;
                        }
                        // Pass 2: collect surviving logits >= max_l - 14.0f (zero exp in full-V scan!)
                        float thresh = max_l - 14.0f;
                        for (int32_t v = 0; v < V; ++v) {
                            float lv = logits[v];
                            if (lv >= thresh) {
                                cand_full.emplace_back(lv, v);
                            }
                        }
                        if (cand_full.size() < top_m) {
                            cand_full.clear();
                            float thresh2 = max_l - 24.0f;
                            for (int32_t v = 0; v < V; ++v) {
                                float lv = logits[v];
                                if (lv >= thresh2) cand_full.emplace_back(lv, v);
                            }
                        }
                        if (cand_full.size() < top_m) {
                            cand_full.clear();
                            for (int32_t v = 0; v < V; ++v) {
                                cand_full.emplace_back(logits[v], v);
                            }
                        }
                    }
                    double sum_exp = 0.0;
                    if (used_gpu) {
                        sum_exp = gpu_sum_exp;
                    } else {
                        for (const auto& kv : cand_full) {
                            sum_exp += static_cast<double>(std::exp(kv.first - max_l));
                        }
                    }
                    size_t take_m = std::min<size_t>(top_m, cand_full.size());
                    auto cand_cmp = [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    };
                    if (cand_full.size() > take_m) {
                        std::partial_sort(cand_full.begin(), cand_full.begin() + take_m, cand_full.end(), cand_cmp);
                    } else {
                        std::sort(cand_full.begin(), cand_full.end(), cand_cmp);
                    }
                    double log_z = static_cast<double>(max_l) + std::log(std::max(sum_exp, 1e-30));

                    // Prefix-tree marginalization onto 0..32,763
                    agg.clear();
                    for (size_t mi = 0; mi < take_m; ++mi) {
                        int32_t v = cand_full[mi].second;
                        if (v < 0 || static_cast<uint32_t>(v) >= tab.vocab_full) continue;
                        uint32_t c32 = tab.map_248k_to_32k[v];
                        if (c32 >= first_special) continue;
                        double p = std::exp(static_cast<double>(cand_full[mi].first) - log_z);
                        bool found = false;
                        for (auto& kv : agg) {
                            if (kv.first == c32) {
                                kv.second += p;
                                found = true;
                                break;
                            }
                        }
                        if (!found) agg.emplace_back(c32, p);
                    }

                    sorted32.clear();
                    for (const auto& kv : agg) {
                        sorted32.emplace_back(kv.second, kv.first);
                    }
                    std::sort(sorted32.begin(), sorted32.end(), [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });

                    auto& out_c = batch_out[task.seq_idx][task.out_idx];
                    if (sorted32.empty()) {
                        make_sharp_one_hot(task.tgt_tok, tab.vocab_32k, top_k, out_c);
                        continue;
                    }

                    // Diagnostics on projected distribution
                    if (sorted32[0].second == task.tgt_tok) ++local_hits;
                    double tgt_p = 0.0;
                    bool in_tk = false;
                    bool found_tgt = false;
                    size_t take_k = std::min<size_t>(top_k, sorted32.size());
                    out_c.clear();
                    out_c.reserve(top_k);
                    for (size_t ki = 0; ki < take_k; ++ki) {
                        double p = sorted32[ki].first;
                        uint32_t cid = sorted32[ki].second;
                        double lp = std::log(std::max(p, 1e-12));
                        out_c.push_back(Cand{cid, logprob_to_q88(lp)});
                        if (cid == task.tgt_tok) {
                            tgt_p = p;
                            in_tk = true;
                            found_tgt = true;
                        }
                    }
                    if (!in_tk) {
                        for (size_t ki = take_k; ki < sorted32.size(); ++ki) {
                            if (sorted32[ki].second == task.tgt_tok) {
                                tgt_p = sorted32[ki].first;
                                found_tgt = true;
                                break;
                            }
                        }
                    }
                    if (in_tk) ++local_in_topk;
                    if (found_tgt) {
                        local_nll += -std::log(std::max(tgt_p, 1e-10));
                    } else if (task.tgt_tok < static_cast<uint32_t>(V)) {
                        if (logits != nullptr) {
                            double raw_nll = -(static_cast<double>(logits[task.tgt_tok]) - log_z);
                            local_nll += std::min(20.0, std::max(0.0, raw_nll));
                        } else {
                            bool found_c = false;
                            float val_c = 0.0f;
                            for (const auto& kv : cand_full) {
                                if (kv.second == static_cast<int32_t>(task.tgt_tok)) {
                                    val_c = kv.first;
                                    found_c = true;
                                    break;
                                }
                            }
                            if (found_c) {
                                double raw_nll = -(static_cast<double>(val_c) - log_z);
                                local_nll += std::min(20.0, std::max(0.0, raw_nll));
                            } else {
                                double raw_nll = -(static_cast<double>(max_l - 14.0f) - log_z);
                                local_nll += std::min(20.0, std::max(14.0, raw_nll));
                            }
                        }
                    } else {
                        local_nll += 20.0;
                    }

                    // Pad with distinct unused IDs at -4096 if fewer than top_k unique mapped IDs
                    uint32_t pad_id = 0;
                    while (out_c.size() < top_k) {
                        bool dup = false;
                        for (const auto& ec : out_c) {
                            if (ec.id == pad_id) { dup = true; break; }
                        }
                        if (!dup) out_c.push_back(Cand{pad_id, -4096});
                        ++pad_id;
                    }
                }
            }

            stat_teacher_top1_hits += local_hits;
            stat_tgt_in_topk += local_in_topk;
            stat_teacher_nll_sum += local_nll;
            stat_proj_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            jobs.clear();
        };

        for (uint64_t s = 0; s < opt.num_steps; ++s) {
            uint64_t step_idx = opt.start_step + s;
            uint64_t cursor = (step_idx * n_tok_step) % cursor_mod;

            std::vector<std::vector<uint16_t>> step_in(opt.batch, std::vector<uint16_t>(opt.seq_len));
            std::vector<std::vector<std::vector<Cand>>> step_cands(
                opt.batch, std::vector<std::vector<Cand>>(opt.seq_len)
            );
            std::vector<PackedJob> jobs;
            uint32_t cur_toks = 0;

            for (uint32_t b = 0; b < opt.batch; ++b) {
                uint64_t off = (cursor + static_cast<uint64_t>(b) * (opt.seq_len + 1ULL) + static_cast<uint64_t>(b) * 104729ULL) % cursor_mod;
                for (uint32_t t = 0; t < opt.seq_len; ++t) {
                    in_toks[t] = ds.tokens[off + t];
                    tgt_toks[t] = ds.tokens[off + t + 1];
                    step_in[b][t] = in_toks[t];
                }

                uint32_t t = 0;
                while (t < opt.seq_len) {
                    if (tab.is_special[in_toks[t]]) {
                        make_sharp_one_hot(tgt_toks[t], tab.vocab_32k, opt.top_k, step_cands[b][t]);
                        ++stat_special;
                        ++stat_total;
                        ++t;
                        continue;
                    }
                    uint32_t seg_s = t;
                    seg_text.clear();
                    while (t < opt.seq_len && !tab.is_special[in_toks[t]]) {
                        uint32_t tlen = 0;
                        const uint8_t* tptr = tab.tok_data(in_toks[t], tlen);
                        seg_text.append(reinterpret_cast<const char*>(tptr), tlen);
                        end_byte_32k[t] = static_cast<uint32_t>(seg_text.size());
                        ++t;
                    }
                    uint32_t seg_e = t;
                    uint32_t seg_len_32k = seg_e - seg_s;
                    stat_total += seg_len_32k;

                    // Tokenize segment with Qwen4 native 248k tokenizer
                    q_toks_tmp.resize(seg_text.size() + 8);
                    int32_t nq = llama_tokenize(
                        vocab, seg_text.data(), static_cast<int32_t>(seg_text.size()),
                        q_toks_tmp.data(), static_cast<int32_t>(q_toks_tmp.size()),
                        /*add_special=*/false, /*parse_special=*/false
                    );
                    if (nq <= 0) {
                        for (uint32_t i = seg_s; i < seg_e; ++i) {
                            make_sharp_one_hot(tgt_toks[i], tab.vocab_32k, opt.top_k, step_cands[b][i]);
                            ++stat_fallback;
                        }
                        continue;
                    }
                    q_toks_tmp.resize(static_cast<size_t>(nq));

                    // Build exact raw byte end offsets for Qwen4 tokens
                    end_byte_q.resize(static_cast<size_t>(nq));
                    uint32_t q_bytes = 0;
                    bool piece_ok = true;
                    for (int32_t j = 0; j < nq; ++j) {
                        int32_t pn = llama_token_to_piece(vocab, q_toks_tmp[j], pbuf, sizeof(pbuf), 0, false);
                        if (pn < 0) {
                            piece_ok = false;
                            break;
                        }
                        q_bytes += static_cast<uint32_t>(pn);
                        end_byte_q[j] = q_bytes;
                    }
                    if (!piece_ok || q_bytes != static_cast<uint32_t>(seg_text.size()) || static_cast<uint32_t>(nq) > opt.max_batch_toks) {
                        if (stat_fallback_msgs < 3) {
                            std::cout << "[FALLBACK] step=" << step_idx << " b=" << b
                                      << " seg=[" << seg_s << "," << seg_e << ") piece_ok=" << piece_ok
                                      << " q_bytes=" << q_bytes << " seg_bytes=" << seg_text.size()
                                      << " nq=" << nq << " max_batch=" << opt.max_batch_toks << "\n";
                            ++stat_fallback_msgs;
                        }
                        for (uint32_t i = seg_s; i < seg_e; ++i) {
                            make_sharp_one_hot(tgt_toks[i], tab.vocab_32k, opt.top_k, step_cands[b][i]);
                            ++stat_fallback;
                        }
                        continue;
                    }

                    // Two-pointer exact byte alignment
                    PackedJob job;
                    job.seq_idx = b;
                    job.q_toks = q_toks_tmp;
                    int32_t qi = 0;
                    for (uint32_t i = seg_s; i < seg_e; ++i) {
                        uint32_t eb = end_byte_32k[i];
                        while (qi < nq && end_byte_q[qi] < eb) ++qi;
                        // Emit sharp target on last token of segment or if target is special (<|eos|>)
                        if (i + 1 == seg_e || tgt_toks[i] >= first_special) {
                            make_sharp_one_hot(tgt_toks[i], tab.vocab_32k, opt.top_k, step_cands[b][i]);
                            ++stat_special;
                            continue;
                        }
                        if (qi < nq && end_byte_q[qi] == eb) {
                            job.pending.push_back(PendingPos{i, tgt_toks[i], qi});
                            ++stat_aligned;
                        } else {
                            make_sharp_one_hot(tgt_toks[i], tab.vocab_32k, opt.top_k, step_cands[b][i]);
                            ++stat_interior;
                        }
                    }

                    if (!job.pending.empty()) {
                        uint32_t qn = static_cast<uint32_t>(job.q_toks.size());
                        if (jobs.size() >= opt.n_seq_max || cur_toks + qn > opt.max_batch_toks) {
                            run_packed_batch(jobs, step_cands);
                            cur_toks = 0;
                        }
                        cur_toks += qn;
                        jobs.push_back(std::move(job));
                    }
                }
            }
            if (!jobs.empty()) {
                run_packed_batch(jobs, step_cands);
            }

            // Append in exact (b, t) order matching gate1.rs fill_batch_from_slice
            for (uint32_t b = 0; b < opt.batch; ++b) {
                for (uint32_t t = 0; t < opt.seq_len; ++t) {
                    TokenRec rec;
                    rec.token_id = step_in[b][t];
                    rec.cands = std::move(step_cands[b][t]);
                    if (rec.cands.size() != opt.top_k) {
                        make_sharp_one_hot(0, tab.vocab_32k, opt.top_k, rec.cands);
                    }
                    shard_recs.push_back(std::move(rec));
                    ++exported_tokens;
                    if (shard_recs.size() >= opt.tokens_per_shard) {
                        flush_shard();
                    }
                }
            }

            if ((s + 1) == 1 || (s + 1) % 4 == 0 || (s + 1) == opt.num_steps) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                double tok_s = static_cast<double>(exported_tokens) / std::max(el, 1e-6);
                double aligned_pct = 100.0 * stat_aligned / std::max<uint64_t>(stat_aligned + stat_interior + stat_fallback, 1);
                double top1_pct = 100.0 * stat_teacher_top1_hits / std::max<uint64_t>(stat_aligned, 1);
                double in_topk_pct = 100.0 * stat_tgt_in_topk / std::max<uint64_t>(stat_aligned, 1);
                double tnll = stat_teacher_nll_sum / std::max<uint64_t>(stat_aligned, 1);
                std::cout << "[Q4-UORD step=" << (s + 1) << "/" << opt.num_steps << "]"
                          << " tokens=" << exported_tokens
                          << " shards=" << shard_entries.size()
                          << " rate=" << std::fixed << std::setprecision(1) << tok_s << " r4_tok/s"
                          << " aligned=" << std::setprecision(2) << aligned_pct << "%"
                          << " interior=" << stat_interior
                          << " special=" << stat_special
                          << " fallback=" << stat_fallback
                          << " teacher_nll=" << std::setprecision(4) << tnll
                          << " teacher_top1=" << std::setprecision(2) << top1_pct << "%"
                          << " tgt_in_top" << opt.top_k << "=" << in_topk_pct << "%"
                          << " dec=" << std::setprecision(2) << stat_decode_s << "s"
                          << " gpu_filt=" << (gpu_ctx.st ? qwen4_gpu_topm_elapsed_s(gpu_ctx.st) : 0.0) << "s"
                          << " gpu_fb=" << (gpu_ctx.st ? qwen4_gpu_topm_fallback_count(gpu_ctx.st) : 0)
                          << " host_fb=" << (gpu_ctx.st ? qwen4_gpu_topm_host_count(gpu_ctx.st) : 0)
                          << " proj=" << stat_proj_s << "s\n"
                          << std::flush;
            }
        }

        flush_shard();
        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "[Q4-UORD DONE] tokens=" << exported_tokens
                  << " shards=" << shard_entries.size()
                  << " bytes=" << total_bytes
                  << " elapsed=" << std::fixed << std::setprecision(2) << total_s << "s"
                  << " rate=" << std::setprecision(1) << (exported_tokens / std::max(total_s, 1e-6)) << " r4_tok/s"
                  << " qwen_decode_toks=" << stat_qwen_toks
                  << " qwen_decode_rate=" << (stat_qwen_toks / std::max(stat_decode_s, 1e-6)) << " q_tok/s"
                  << " dec=" << std::setprecision(2) << stat_decode_s << "s"
                  << " gpu_filt=" << (gpu_ctx.st ? qwen4_gpu_topm_elapsed_s(gpu_ctx.st) : 0.0) << "s"
                  << " gpu_fb=" << (gpu_ctx.st ? qwen4_gpu_topm_fallback_count(gpu_ctx.st) : 0)
                  << " host_fb=" << (gpu_ctx.st ? qwen4_gpu_topm_host_count(gpu_ctx.st) : 0)
                  << " proj=" << stat_proj_s << "s"
                  << " decode_calls=" << stat_decode_calls
                  << "\n" << std::flush;

        if (gpu_ctx.st) {
            qwen4_gpu_topm_destroy(gpu_ctx.st);
            gpu_ctx.st = nullptr;
        }
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[Q4-UORD ERROR] " << ex.what() << "\n";
        return 1;
    }
}
