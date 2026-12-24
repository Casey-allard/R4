// Stage P7-L1C Phase C2: Pure C++17 Disjoint Qwen4-35B-A3B Top-32 Teacher Logit Cache
// Zero Python (Operating Law 8). Strictly reads disjoint train corpus (< 654,250,223)
// + verified passing RLVR rollouts (disjoint from heldout_tasks_p5_32k.jsonl).
//
// Build on wick:
//   LL=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -std=c++17 -fopenmp -I"$LL/include" -I"$LL/ggml/include" \
//     scripts/lane2/qwen4_dump_q40_kl.cpp \
//     -L"$LL/build/bin" -Wl,-rpath,"$LL/build/bin" \
//     -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda -lpthread -lm \
//     -o "$OUTC/qwen4_dump_q40_kl"

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <omp.h>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

static constexpr uint64_t VAL_OFFSET_LIMIT = 654250223ULL;
static constexpr int32_t EOS_TOKEN_ID = 248044;

inline uint16_t f32_to_f16_bits(float v) {
    uint32_t f = 0;
    std::memcpy(&f, &v, 4);
    uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    int exp = static_cast<int>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t m10 = (mant + 0x1000u) >> 13;
    if (m10 >= 1024u) {
        m10 = 0;
        exp += 1;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m10);
}

static std::vector<std::vector<int32_t>> load_corpus_seqs(
    const std::string& path, int n_seqs, int seq_len
) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { std::fprintf(stderr, "Failed to open %s\n", path.c_str()); exit(1); }
    uint64_t fsz = static_cast<uint64_t>(ifs.tellg());
    ifs.seekg(0);
    uint8_t hdr[64] = {};
    ifs.read(reinterpret_cast<char*>(hdr), 64);
    if (std::memcmp(hdr, "UORT", 4) != 0) { std::fprintf(stderr, "Bad UORT magic\n"); exit(1); }
    uint64_t total_tok = 0;
    std::memcpy(&total_tok, hdr + 8, 8);
    uint64_t avail = (fsz - 64) / 2;
    total_tok = std::min(total_tok, avail);
    uint64_t max_start = std::min(VAL_OFFSET_LIMIT, total_tok) - static_cast<uint64_t>(seq_len) * 8ULL;
    uint64_t stride = (n_seqs > 1) ? (max_start / static_cast<uint64_t>(n_seqs)) : 0;

    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(n_seqs);
    std::vector<uint16_t> raw(seq_len * 4);
    for (int i = 0; i < n_seqs; ++i) {
        uint64_t base = static_cast<uint64_t>(i) * stride + 1024ULL;
        assert(base + static_cast<uint64_t>(seq_len) * 4ULL < VAL_OFFSET_LIMIT);
        ifs.seekg(static_cast<std::streamoff>(64 + base * 2));
        ifs.read(reinterpret_cast<char*>(raw.data()), raw.size() * 2);
        std::vector<int32_t> s;
        s.reserve(seq_len);
        size_t p = 0;
        while (p < raw.size() && raw[p] >= 32764) p++;
        while (p < raw.size() && static_cast<int>(s.size()) < seq_len) {
            uint16_t t = raw[p++];
            if (t >= 32764) break;
            s.push_back(static_cast<int32_t>(t));
        }
        // If hit doc boundary early, continue with EOS separator and next doc inside same slice
        while (static_cast<int>(s.size()) < seq_len && p < raw.size()) {
            uint16_t t = raw[p++];
            if (t >= 32764) {
                if (!s.empty() && s.back() != EOS_TOKEN_ID) s.push_back(EOS_TOKEN_ID);
                continue;
            }
            s.push_back(static_cast<int32_t>(t));
        }
        if (static_cast<int>(s.size()) == seq_len) seqs.push_back(std::move(s));
    }
    return seqs;
}

static std::vector<std::vector<int32_t>> load_rlvr_seqs(
    const std::string& jsonl_path, int n_seqs, int seq_len, int& out_unique_rollouts
) {
    std::ifstream ifs(jsonl_path);
    if (!ifs) { std::fprintf(stderr, "Failed to open %s\n", jsonl_path.c_str()); exit(1); }
    std::vector<std::vector<int32_t>> rows;
    std::string line;
    int kept = 0;
    while (std::getline(ifs, line)) {
        if (line.find("\"passed\": true") == std::string::npos &&
            line.find("\"passed\":true") == std::string::npos) continue;
        size_t kpos = line.find("\"tokens\":");
        if (kpos == std::string::npos) continue;
        size_t lbr = line.find('[', kpos);
        size_t rbr = line.find(']', lbr);
        if (lbr == std::string::npos || rbr == std::string::npos) continue;
        std::vector<int32_t> tok_row;
        const char* p = line.c_str() + lbr + 1;
        const char* end = line.c_str() + rbr;
        while (p < end) {
            while (p < end && (*p == ' ' || *p == ',' || *p == '\t')) p++;
            if (p >= end) break;
            char* next = nullptr;
            long v = std::strtol(p, &next, 10);
            if (next == p) break;
            p = next;
            if (v >= 0 && v < 32764) tok_row.push_back(static_cast<int32_t>(v));
        }
        if (tok_row.size() >= 8) {
            tok_row.push_back(EOS_TOKEN_ID);
            rows.push_back(std::move(tok_row));
            kept++;
        }
    }
    out_unique_rollouts = kept;
    if (rows.empty()) { std::fprintf(stderr, "No passing RLVR rollouts found!\n"); exit(1); }
    std::mt19937_64 rng_rlvr(0x5157454E34524C56ULL);
    std::vector<int32_t> flat;
    auto refill_shuffled = [&]() {
        std::shuffle(rows.begin(), rows.end(), rng_rlvr);
        flat.clear();
        for (const auto& r : rows) flat.insert(flat.end(), r.begin(), r.end());
    };
    refill_shuffled();
    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(n_seqs);
    size_t cur = 0;
    for (int i = 0; i < n_seqs; ++i) {
        std::vector<int32_t> s(seq_len);
        for (int j = 0; j < seq_len; ++j) {
            if (cur >= flat.size()) {
                refill_shuffled();
                cur = 0;
            }
            s[j] = flat[cur++];
        }
        seqs.push_back(std::move(s));
    }
    return seqs;
}

static bool json_extract_string(const std::string& line, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\":";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) pos++;
    if (pos >= line.size() || line[pos] != '"') return false;
    pos++;
    out.clear();
    while (pos < line.size()) {
        char c = line[pos++];
        if (c == '\\' && pos < line.size()) {
            char e = line[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'u': {
                    if (pos + 4 <= line.size()) {
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = line[pos++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= (10 + h - 'A');
                        }
                        if (cp < 0x80) out.push_back(char(cp));
                        else if (cp < 0x800) { out.push_back(char(0xC0 | (cp >> 6))); out.push_back(char(0x80 | (cp & 0x3F))); }
                        else { out.push_back(char(0xE0 | (cp >> 12))); out.push_back(char(0x80 | ((cp >> 6) & 0x3F))); out.push_back(char(0x80 | (cp & 0x3F))); }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else if (c == '"') {
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return s;
}

static void append_tokenized_stream(
    const llama_vocab* vocab, const std::string& text, bool parse_special, int n_vocab,
    std::vector<llama_token>& tbuf, std::vector<int32_t>& stream_out
) {
    int32_t nt = llama_tokenize(vocab, text.c_str(), int32_t(text.size()),
                                tbuf.data(), int32_t(tbuf.size()), false, parse_special);
    if (nt <= 0) return;
    if (nt > int32_t(tbuf.size())) nt = int32_t(tbuf.size());
    bool any = false;
    for (int32_t i = 0; i < nt; ++i) {
        int32_t tok = tbuf[i];
        if (tok >= 0 && tok < n_vocab) {
            stream_out.push_back(tok);
            any = true;
        }
    }
    if (any && (stream_out.empty() || stream_out.back() != EOS_TOKEN_ID)) {
        stream_out.push_back(EOS_TOKEN_ID);
    }
}

static std::vector<std::vector<int32_t>> pack_stream_seqs(
    const std::vector<int32_t>& stream, int n_seqs, int seq_len
) {
    std::vector<std::vector<int32_t>> out;
    if (n_seqs <= 0 || stream.size() < size_t(seq_len)) return out;
    out.reserve(n_seqs);
    size_t cur = 0;
    for (int i = 0; i < n_seqs; ++i) {
        std::vector<int32_t> s(seq_len);
        for (int j = 0; j < seq_len; ++j) {
            if (cur >= stream.size()) cur = 0;
            s[j] = stream[cur++];
        }
        out.push_back(std::move(s));
    }
    return out;
}

static std::vector<std::vector<int32_t>> load_magicoder_seqs(
    const llama_vocab* vocab, int n_vocab, const std::string& path, int n_seqs, int seq_len, int chat_pct = 50
) {
    std::ifstream ifs(path);
    if (!ifs) { std::fprintf(stderr, "Failed to open magicoder %s\n", path.c_str()); exit(1); }
    struct Doc { std::string problem; std::string solution; };
    const std::array<std::string, 7> buckets = {"python", "rust", "typescript", "javascript", "cpp", "java", "other"};
    std::map<std::string, std::vector<Doc>> by_lang;
    std::string line, lang, prob, sol;
    int total_docs = 0;
    while (std::getline(ifs, line)) {
        if (!json_extract_string(line, "problem", prob)) continue;
        if (!json_extract_string(line, "solution", sol)) continue;
        if (!json_extract_string(line, "lang", lang)) lang = "other";
        std::string ll = to_lower_ascii(lang);
        if (ll == "js") ll = "javascript";
        else if (ll == "ts") ll = "typescript";
        else if (ll == "py") ll = "python";
        else if (ll == "rs") ll = "rust";
        else if (ll == "c++") ll = "cpp";
        bool known = false;
        for (size_t b = 0; b < 6; ++b) if (ll == buckets[b]) { known = true; break; }
        if (!known) ll = "other";
        by_lang[ll].push_back({std::move(prob), std::move(sol)});
        total_docs++;
    }
    std::mt19937_64 rng(0x4D41474943304445ULL ^ ((chat_pct != 50) ? uint64_t(chat_pct) : 0ULL));
    for (const auto& b : buckets) {
        auto& v = by_lang[b];
        std::shuffle(v.begin(), v.end(), rng);
        std::printf("[kl-dump] magicoder lang=%-10s docs=%zu\n", b.c_str(), v.size());
    }
    // Log special token check once
    std::vector<llama_token> tbuf(8192);
    const std::string probe = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int32_t pn = llama_tokenize(vocab, probe.c_str(), int32_t(probe.size()), tbuf.data(), int32_t(tbuf.size()), false, true);
    std::printf("[kl-dump] chat-template probe (%d toks):", pn);
    for (int32_t i = 0; i < std::min<int32_t>(pn, 12); ++i) std::printf(" %d", int(tbuf[i]));
    std::printf("\n");

    // Round-robin across language buckets; 50% Qwen4 chat template, 50% direct code prompt+solution
    std::map<std::string, size_t> cursor;
    std::vector<int32_t> stream;
    size_t target_toks = size_t(n_seqs) * size_t(seq_len) + 4096;
    stream.reserve(target_toks + 16384);
    int doc_idx = 0;
    int n_chat = 0, n_raw = 0;
    while (stream.size() < target_toks) {
        bool progressed = false;
        for (const auto& b : buckets) {
            auto& v = by_lang[b];
            if (v.empty()) continue;
            size_t& c = cursor[b];
            if (c >= v.size()) c = 0;
            const auto& d = v[c++];
            progressed = true;
            if ((doc_idx % 100) < chat_pct) {
                std::string txt = "<|im_start|>user\n" + d.problem + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + d.solution + "<|im_end|>\n";
                append_tokenized_stream(vocab, txt, true, n_vocab, tbuf, stream);
                n_chat++;
            } else {
                std::string txt = d.problem + "\n" + d.solution;
                append_tokenized_stream(vocab, txt, false, n_vocab, tbuf, stream);
                n_raw++;
            }
            doc_idx++;
            if (stream.size() >= target_toks) break;
        }
        if (!progressed) break;
    }
    std::printf("[kl-dump] magicoder total_docs=%d sampled_docs=%d (chat=%d raw=%d) stream_toks=%zu -> %d seqs\n",
                total_docs, doc_idx, n_chat, n_raw, stream.size(), n_seqs);
    return pack_stream_seqs(stream, n_seqs, seq_len);
}

static std::vector<std::vector<int32_t>> load_stack_smol_seqs(
    const llama_vocab* vocab, int n_vocab, const std::string& dir, int n_seqs, int seq_len
) {
    struct Spec { const char* lang; double frac; };
    const std::array<Spec, 5> specs = {{
        {"javascript", 0.5208},
        {"typescript", 0.2083},
        {"python",     0.1354},
        {"rust",       0.1355},
        {"c",          0.0000},
    }};
    std::vector<int> counts(5, 0);
    int used = 0;
    for (int i = 0; i < 4; ++i) {
        counts[i] = int(std::lround(double(n_seqs) * specs[i].frac));
        used += counts[i];
    }
    counts[4] = std::max(0, n_seqs - used);

    std::mt19937_64 rng(0x535441434B534D4CULL);
    std::vector<llama_token> tbuf(16384);
    std::vector<std::vector<int32_t>> out;
    out.reserve(n_seqs);
    for (int i = 0; i < 5; ++i) {
        int want = counts[i];
        if (want <= 0) continue;
        std::string fp = dir + "/" + specs[i].lang + "/data.json";
        std::ifstream ifs(fp);
        if (!ifs) { std::fprintf(stderr, "Failed to open stack-smol %s\n", fp.c_str()); exit(1); }
        std::vector<std::string> docs;
        std::string line, content;
        while (std::getline(ifs, line)) {
            if (!json_extract_string(line, "content", content) &&
                !json_extract_string(line, "text", content)) continue;
            if (content.size() >= 32) docs.push_back(std::move(content));
        }
        std::shuffle(docs.begin(), docs.end(), rng);
        std::vector<int32_t> stream;
        size_t target_toks = size_t(want) * size_t(seq_len) + 2048;
        stream.reserve(target_toks + 16384);
        size_t di = 0;
        while (stream.size() < target_toks && !docs.empty()) {
            if (di >= docs.size()) di = 0;
            append_tokenized_stream(vocab, docs[di++], false, n_vocab, tbuf, stream);
        }
        auto lseqs = pack_stream_seqs(stream, want, seq_len);
        std::printf("[kl-dump] stack-smol lang=%-10s docs=%zu stream_toks=%zu -> %zu seqs\n",
                    specs[i].lang, docs.size(), stream.size(), lseqs.size());
        for (auto& s : lseqs) out.push_back(std::move(s));
    }
    return out;
}

static std::vector<std::vector<int32_t>> load_opencode_seqs(
    const llama_vocab* vocab, int n_vocab, const std::string& path, int n_seqs, int seq_len, int chat_pct = 50
) {
    std::ifstream ifs(path);
    if (!ifs) { std::fprintf(stderr, "Failed to open opencode %s\n", path.c_str()); exit(1); }
    struct Doc { std::string problem; std::string solution; };
    std::vector<Doc> docs;
    std::string line, prob, sol;
    while (std::getline(ifs, line)) {
        if (!json_extract_string(line, "problem", prob)) continue;
        if (!json_extract_string(line, "solution", sol)) continue;
        docs.push_back({std::move(prob), std::move(sol)});
    }
    std::mt19937_64 rng(0x4F50454E434F4445ULL ^ ((chat_pct != 50) ? uint64_t(chat_pct) : 0ULL));
    std::shuffle(docs.begin(), docs.end(), rng);
    std::vector<llama_token> tbuf(8192);
    std::vector<int32_t> stream;
    size_t target_toks = size_t(n_seqs) * size_t(seq_len) + 4096;
    stream.reserve(target_toks + 16384);
    int n_chat = 0, n_raw = 0;
    size_t di = 0;
    while (stream.size() < target_toks && !docs.empty()) {
        if (di >= docs.size()) di = 0;
        const auto& d = docs[di++];
        if (((n_chat + n_raw) % 100) < chat_pct) {
            std::string txt = "<|im_start|>user\n" + d.problem + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + d.solution + "<|im_end|>\n";
            append_tokenized_stream(vocab, txt, true, n_vocab, tbuf, stream);
            n_chat++;
        } else {
            std::string txt = d.problem + "\n" + d.solution;
            append_tokenized_stream(vocab, txt, false, n_vocab, tbuf, stream);
            n_raw++;
        }
    }
    std::printf("[kl-dump] opencode total_docs=%zu sampled_docs=%d (chat=%d raw=%d) stream_toks=%zu -> %d seqs\n",
                docs.size(), n_chat + n_raw, n_chat, n_raw, stream.size(), n_seqs);
    return pack_stream_seqs(stream, n_seqs, seq_len);
}

static std::vector<std::vector<int32_t>> load_cosmopedia_seqs(
    const llama_vocab* vocab, int n_vocab, const std::string& path, int n_seqs, int seq_len
) {
    std::ifstream ifs(path);
    if (!ifs) { std::fprintf(stderr, "Failed to open cosmopedia %s\n", path.c_str()); exit(1); }
    std::vector<std::string> docs;
    std::string line, text;
    while (std::getline(ifs, line)) {
        if (!json_extract_string(line, "text", text)) continue;
        if (text.size() >= 64) docs.push_back(std::move(text));
    }
    std::mt19937_64 rng(0x434F534D4F504544ULL);
    std::shuffle(docs.begin(), docs.end(), rng);
    std::vector<llama_token> tbuf(8192);
    std::vector<int32_t> stream;
    size_t target_toks = size_t(n_seqs) * size_t(seq_len) + 4096;
    stream.reserve(target_toks + 16384);
    size_t di = 0;
    while (stream.size() < target_toks && !docs.empty()) {
        if (di >= docs.size()) di = 0;
        append_tokenized_stream(vocab, docs[di++], false, n_vocab, tbuf, stream);
    }
    std::printf("[kl-dump] cosmopedia total_docs=%zu sampled_docs=%zu stream_toks=%zu -> %d seqs\n",
                docs.size(), di, stream.size(), n_seqs);
    return pack_stream_seqs(stream, n_seqs, seq_len);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <model_part1.gguf> <corpus.u16> <rlvr.jsonl> <out_uork.bin> [n_corpus=820] [n_rlvr=204] [seq_len=256] [topk=32] [--chat-frac <0..100>] [--magicoder <path> <n_seqs>] [--stack-smol <dir> <n_seqs>] [--opencode <path> <n_seqs>] [--cosmopedia <path> <n_seqs>]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string corpus_path = argv[2];
    const std::string rlvr_path = argv[3];
    const std::string out_path = argv[4];
    int n_corpus = 820, n_rlvr = 204, seq_len = 256, topk = 32, chat_pct = 50;
    std::string magic_path, stack_dir, opencode_path, cosmo_path;
    int n_magic = 0, n_stack = 0, n_opencode = 0, n_cosmo = 0;
    int pos_idx = 0;
    for (int i = 5; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--chat-frac" && i + 1 < argc) {
            chat_pct = std::max(0, std::min(100, std::atoi(argv[++i])));
        } else if (a == "--magicoder" && i + 2 < argc) {
            magic_path = argv[++i];
            n_magic = std::atoi(argv[++i]);
        } else if (a == "--stack-smol" && i + 2 < argc) {
            stack_dir = argv[++i];
            n_stack = std::atoi(argv[++i]);
        } else if (a == "--opencode" && i + 2 < argc) {
            opencode_path = argv[++i];
            n_opencode = std::atoi(argv[++i]);
        } else if (a == "--cosmopedia" && i + 2 < argc) {
            cosmo_path = argv[++i];
            n_cosmo = std::atoi(argv[++i]);
        } else {
            if (pos_idx == 0) n_corpus = std::atoi(a.c_str());
            else if (pos_idx == 1) n_rlvr = std::atoi(a.c_str());
            else if (pos_idx == 2) seq_len = std::atoi(a.c_str());
            else if (pos_idx == 3) topk = std::atoi(a.c_str());
            pos_idx++;
        }
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.lazy_mode = LLAMA_LAZY_MODE_OFF;
    static llama_model_tensor_buft_override overrides[] = {
        { "per_layer_token_embd.weight", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr }
    };
    mparams.tensor_buft_overrides = overrides;

    llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { std::fprintf(stderr, "Failed to load teacher model\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    auto c_seqs = (n_corpus > 0) ? load_corpus_seqs(corpus_path, n_corpus, seq_len) : std::vector<std::vector<int32_t>>{};
    int n_unique_rlvr = 0;
    auto r_seqs = (n_rlvr > 0) ? load_rlvr_seqs(rlvr_path, n_rlvr, seq_len, n_unique_rlvr) : std::vector<std::vector<int32_t>>{};
    auto m_seqs = (n_magic > 0 && !magic_path.empty()) ? load_magicoder_seqs(vocab, n_vocab, magic_path, n_magic, seq_len, chat_pct) : std::vector<std::vector<int32_t>>{};
    auto s_seqs = (n_stack > 0 && !stack_dir.empty()) ? load_stack_smol_seqs(vocab, n_vocab, stack_dir, n_stack, seq_len) : std::vector<std::vector<int32_t>>{};
    auto o_seqs = (n_opencode > 0 && !opencode_path.empty()) ? load_opencode_seqs(vocab, n_vocab, opencode_path, n_opencode, seq_len, chat_pct) : std::vector<std::vector<int32_t>>{};
    auto p_seqs = (n_cosmo > 0 && !cosmo_path.empty()) ? load_cosmopedia_seqs(vocab, n_vocab, cosmo_path, n_cosmo, seq_len) : std::vector<std::vector<int32_t>>{};

    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(c_seqs.size() + r_seqs.size() + m_seqs.size() + s_seqs.size() + o_seqs.size() + p_seqs.size());
    for (auto& s : c_seqs) seqs.push_back(std::move(s));
    for (auto& s : r_seqs) seqs.push_back(std::move(s));
    for (auto& s : m_seqs) seqs.push_back(std::move(s));
    for (auto& s : s_seqs) seqs.push_back(std::move(s));
    for (auto& s : o_seqs) seqs.push_back(std::move(s));
    for (auto& s : p_seqs) seqs.push_back(std::move(s));
    std::mt19937_64 rng_qat(0x5157454E34514154ULL);
    std::shuffle(seqs.begin(), seqs.end(), rng_qat);
    const int n_seqs = static_cast<int>(seqs.size());
    std::printf("[kl-dump] loaded n_corpus=%zu n_rlvr=%zu (unique_rollouts=%d) n_magic=%zu n_stack=%zu n_opencode=%zu n_cosmo=%zu total_seqs=%d seq_len=%d topk=%d shuffled=1\n",
                c_seqs.size(), r_seqs.size(), n_unique_rlvr, m_seqs.size(), s_seqs.size(), o_seqs.size(), p_seqs.size(), n_seqs, seq_len, topk);
    std::fflush(stdout);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::fprintf(stderr, "Failed to create llama context\n"); return 1; }

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) { std::fprintf(stderr, "Failed to open output %s\n", out_path.c_str()); return 1; }
    uint8_t hdr[64] = {};
    std::memcpy(hdr, "UORK", 4);
    uint32_t ver = 1, u_ns = n_seqs, u_sl = seq_len, u_tk = topk, u_v = n_vocab;
    std::memcpy(hdr + 4, &ver, 4);
    std::memcpy(hdr + 8, &u_ns, 4);
    std::memcpy(hdr + 12, &u_sl, 4);
    std::memcpy(hdr + 16, &u_tk, 4);
    std::memcpy(hdr + 20, &u_v, 4);
    ofs.write(reinterpret_cast<const char*>(hdr), 64);

    llama_batch batch = llama_batch_init(seq_len, 0, 1);
    const int n_pred = seq_len - 1;
    std::vector<uint32_t> top_ids(static_cast<size_t>(n_pred) * topk);
    std::vector<uint16_t> top_probs(static_cast<size_t>(n_pred) * topk);

    double sum_nll = 0.0, sum_mass = 0.0;
    uint64_t total_pred = 0, bad_nonfinite = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int si = 0; si < n_seqs; ++si) {
        const auto& s = seqs[si];
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = seq_len;
        for (int p = 0; p < seq_len; ++p) {
            batch.token[p] = s[p];
            batch.pos[p] = p;
            batch.n_seq_id[p] = 1;
            batch.seq_id[p][0] = 0;
            batch.logits[p] = (p < n_pred) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "llama_decode failed at seq %d\n", si);
            return 1;
        }

        double seq_nll = 0.0, seq_mass = 0.0;
        uint64_t seq_bad = 0;
        #pragma omp parallel for reduction(+:seq_nll,seq_mass,seq_bad) schedule(static)
        for (int p = 0; p < n_pred; ++p) {
            const float* lg = llama_get_logits_ith(ctx, p);
            int tgt = s[p + 1];
            float mx = -1e30f;
            std::vector<std::pair<float, int>> heap;
            heap.reserve(topk + 1);
            for (int v = 0; v < n_vocab; ++v) {
                float lv = lg[v];
                if (!std::isfinite(lv)) { seq_bad++; continue; }
                if (lv > mx) mx = lv;
                if (static_cast<int>(heap.size()) < topk) {
                    heap.push_back({lv, v});
                    if (static_cast<int>(heap.size()) == topk) {
                        std::make_heap(heap.begin(), heap.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                    }
                } else if (lv > heap[0].first) {
                    std::pop_heap(heap.begin(), heap.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                    heap.back() = {lv, v};
                    std::push_heap(heap.begin(), heap.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                }
            }
            double se = 0.0;
            for (int v = 0; v < n_vocab; ++v) {
                float d = lg[v] - mx;
                if (d >= -24.0f) se += std::exp(static_cast<double>(d));
            }
            double log_z = static_cast<double>(mx) + std::log(std::max(se, 1e-30));
            seq_nll += log_z - static_cast<double>(lg[tgt]);

            std::sort(heap.begin(), heap.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            double mass = 0.0;
            size_t base = static_cast<size_t>(p) * topk;
            for (int k = 0; k < topk; ++k) {
                float pr = (k < static_cast<int>(heap.size()))
                    ? static_cast<float>(std::exp(static_cast<double>(heap[k].first) - log_z))
                    : 0.0f;
                uint32_t id = (k < static_cast<int>(heap.size())) ? static_cast<uint32_t>(heap[k].second) : 0u;
                top_ids[base + k] = id;
                top_probs[base + k] = f32_to_f16_bits(pr);
                mass += pr;
            }
            seq_mass += mass;
        }
        sum_nll += seq_nll;
        sum_mass += seq_mass;
        total_pred += static_cast<uint64_t>(n_pred);
        bad_nonfinite += seq_bad;

        ofs.write(reinterpret_cast<const char*>(s.data()), static_cast<size_t>(seq_len) * 4);
        ofs.write(reinterpret_cast<const char*>(top_ids.data()), top_ids.size() * 4);
        ofs.write(reinterpret_cast<const char*>(top_probs.data()), top_probs.size() * 2);

        if (((si + 1) % 64) == 0 || (si + 1) == n_seqs) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double tps = static_cast<double>(si + 1) * seq_len / std::max(dt, 1e-6);
            std::printf("[kl-dump] %4d/%d tok/s=%.1f teacher_ce=%.4f top%d_mass=%.4f nonfinite=%llu elapsed=%.1fs\n",
                        si + 1, n_seqs, tps, sum_nll / total_pred, topk, sum_mass / total_pred,
                        (unsigned long long)bad_nonfinite, dt);
            std::fflush(stdout);
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::printf("[kl-dump] DONE n_seqs=%d total_pred=%llu teacher_ce=%.4f top%d_mass=%.4f nonfinite=%llu\n",
                n_seqs, (unsigned long long)total_pred, sum_nll / total_pred, topk, sum_mass / total_pred,
                (unsigned long long)bad_nonfinite);
    return (bad_nonfinite == 0) ? 0 : 2;
}
