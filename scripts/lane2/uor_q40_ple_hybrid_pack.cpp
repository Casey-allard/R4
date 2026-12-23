// Stage P7-L1D Step 2B: Pure C++17 Frequency-Tiered `KIND_PLE_HYBRID_SIGN1 = 19` Packer
// Zero Python (Operating Law 8). Strictly training-only hit counting (ZERO leakage from val/heldout):
//   - First 200M tokens of corpus_p5_clean/train.tokens.u16 (< 654,250,223)
//   - ALL Magicoder (data-oss_instruct-decontaminated.jsonl) + stack-smol-xs ({python,rust,javascript,typescript,c})
//     tokenized via exact Qwen4 llama_tokenize, weighted 4x so code N-grams are heavily prioritized.
//
// Build on wick:
//   LL=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -std=c++17 -fopenmp -I"$LL/include" -I"$LL/ggml/include" \
//     scripts/lane2/uor_q40_ple_hybrid_pack.cpp \
//     -L"$LL/build/bin" -Wl,-rpath,"$LL/build/bin" \
//     -lllama -lggml -lggml-base -lggml-cpu -lpthread -lm \
//     -o "$OUTD/uor_q40_ple_hybrid_pack"

#include "llama.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <omp.h>
#include <string>
#include <vector>

namespace {

constexpr uint32_t KIND_PLE_HYBRID_SIGN1 = 19;
constexpr uint64_t VAL_OFFSET_LIMIT = 654250223ULL;
constexpr int PLE_NGRAM = 3;
constexpr int PLE_PER_GRAM = 8;
constexpr int64_t PLE_EOS = 248044;
constexpr uint64_t PLE_MULT[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
constexpr uint64_t PLE_OFF[16] = {
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
};
constexpr uint64_t PLE_VOC[16] = {
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
};

static inline void bump_sat(uint16_t& c, uint16_t add) {
    uint32_t v = uint32_t(c) + uint32_t(add);
    c = uint16_t(v > 65535u ? 65535u : v);
}

static inline void count_stream(const int32_t* toks, size_t n, uint16_t* cnt, uint64_t n_rows, uint16_t weight) {
    int64_t prev[2] = {-1, -1};
    for (size_t t = 0; t < n; ++t) {
        int32_t tok = toks[t];
        if (tok < 0 || tok == PLE_EOS) {
            prev[0] = -1; prev[1] = -1;
            continue;
        }
        int64_t ctx[PLE_NGRAM];
        ctx[0] = tok;
        bool cut = false;
        for (int s = 1; s < PLE_NGRAM; ++s) {
            int64_t tv = cut ? -1 : prev[s - 1];
            if (tv < 0 || tv == PLE_EOS) cut = true;
            ctx[s] = cut ? PLE_EOS : tv;
        }
        for (int ng = 2; ng <= PLE_NGRAM; ++ng) {
            uint64_t mixed = uint64_t(ctx[0]) * PLE_MULT[0];
            for (int j = 1; j < ng; ++j) mixed ^= uint64_t(ctx[j]) * PLE_MULT[j];
            int base = (ng - 2) * PLE_PER_GRAM;
            for (int g = 0; g < PLE_PER_GRAM; ++g) {
                int hi = base + g;
                uint64_t row = (mixed % PLE_VOC[hi]) + PLE_OFF[hi];
                if (row < n_rows) bump_sat(cnt[row], weight);
            }
        }
        prev[1] = prev[0];
        prev[0] = tok;
    }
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

static uint64_t find_threshold(const uint16_t* cnt, uint64_t n_rows, uint64_t target_hot, uint16_t& out_thr, uint64_t& out_keep_eq) {
    uint64_t hist[65536] = {};
    for (uint64_t r = 0; r < n_rows; ++r) hist[cnt[r]]++;
    uint64_t cum = 0;
    for (int v = 65535; v >= 0; --v) {
        if (cum + hist[v] >= target_hot) {
            out_thr = uint16_t(v);
            out_keep_eq = target_hot - cum;
            return cum;
        }
        cum += hist[v];
    }
    out_thr = 0;
    out_keep_eq = 0;
    return n_rows;
}

static void write_hybrid(
    const std::string& out_path,
    const uint16_t* cnt, uint64_t n_rows, uint64_t target_hot, bool has_vq1b,
    const std::string& sign1_path, const std::string& vq1b_path,
    uint32_t vq1b_scale_f16, const std::vector<uint8_t>& vq1b_cb,
    const std::vector<std::vector<int32_t>>& val_seqs
) {
    auto t0 = std::chrono::steady_clock::now();
    uint16_t thr = 0; uint64_t keep_eq = 0;
    uint64_t strictly_above = find_threshold(cnt, n_rows, target_hot, thr, keep_eq);
    const uint64_t n_words = (n_rows + 63) / 64;
    const uint64_t n_blocks = (n_words + 7) / 8;
    std::vector<uint64_t> bitmap(n_words, 0);
    uint64_t actual_hot = 0;
    uint64_t eq_taken = 0;
    for (uint64_t r = 0; r < n_rows; ++r) {
        uint16_t c = cnt[r];
        bool hot = false;
        if (c > thr) hot = true;
        else if (c == thr && eq_taken < keep_eq) { hot = true; eq_taken++; }
        if (hot) {
            bitmap[r >> 6] |= (1ULL << (r & 63));
            actual_hot++;
        }
    }
    assert(actual_hot == target_hot);

    std::vector<uint32_t> rank_prefix(n_blocks, 0);
    uint32_t acc = 0;
    for (uint64_t b = 0; b < n_blocks; ++b) {
        rank_prefix[b] = acc;
        for (int j = 0; j < 8; ++j) {
            uint64_t w = b * 8 + j;
            if (w < n_words) acc += uint32_t(__builtin_popcountll(bitmap[w]));
        }
    }
    assert(uint64_t(acc) == actual_hot);

    // Diagnostic read-only hit-rate on disjoint val slice (NEVER used for row selection!)
    uint64_t val_hits = 0, val_tot = 0, g2_hit = 0, g2_tot = 0, g3_hit = 0, g3_tot = 0;
    for (const auto& s : val_seqs) {
        int64_t prev[2] = {-1, -1};
        for (int32_t tok : s) {
            int64_t ctx[3] = {tok, prev[0] < 0 ? PLE_EOS : prev[0], (prev[0] < 0 || prev[1] < 0) ? PLE_EOS : prev[1]};
            for (int ng = 2; ng <= PLE_NGRAM; ++ng) {
                uint64_t mixed = uint64_t(ctx[0]) * PLE_MULT[0];
                for (int j = 1; j < ng; ++j) mixed ^= uint64_t(ctx[j]) * PLE_MULT[j];
                int base = (ng - 2) * PLE_PER_GRAM;
                for (int g = 0; g < PLE_PER_GRAM; ++g) {
                    uint64_t row = (mixed % PLE_VOC[base + g]) + PLE_OFF[base + g];
                    bool hit = ((bitmap[row >> 6] >> (row & 63)) & 1ULL) != 0;
                    if (hit) val_hits++;
                    val_tot++;
                    if (ng == 2) { g2_tot++; if (hit) g2_hit++; }
                    else { g3_tot++; if (hit) g3_hit++; }
                }
            }
            prev[1] = prev[0]; prev[0] = tok;
        }
    }
    std::printf("[ple-hyb] %s n_hot=%llu has_vq1b=%d thr=%u (above=%llu, eq=%llu) | diag_val_hit=%.2f%% (2g=%.2f%% 3g=%.2f%%)\n",
                out_path.c_str(), (unsigned long long)actual_hot, int(has_vq1b), unsigned(thr),
                (unsigned long long)strictly_above, (unsigned long long)eq_taken,
                100.0 * double(val_hits) / std::max<uint64_t>(1, val_tot),
                100.0 * double(g2_hit) / std::max<uint64_t>(1, g2_tot),
                100.0 * double(g3_hit) / std::max<uint64_t>(1, g3_tot));
    std::fflush(stdout);

    // Write UORP v3
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) { std::fprintf(stderr, "cannot open %s\n", out_path.c_str()); std::exit(1); }
    uint8_t hdr[64] = {};
    std::memcpy(hdr, "UORP", 4);
    uint32_t ver = 3, dim = 128, rbytes = 18, kind = KIND_PLE_HYBRID_SIGN1;
    uint32_t sc_u = has_vq1b ? vq1b_scale_f16 : 0;
    uint32_t cb_len = has_vq1b ? uint32_t(vq1b_cb.size()) : 0;
    uint64_t hvq = has_vq1b ? 1ULL : 0ULL;
    std::memcpy(hdr + 4, &ver, 4); std::memcpy(hdr + 8, &dim, 4); std::memcpy(hdr + 12, &rbytes, 4);
    std::memcpy(hdr + 16, &n_rows, 8); std::memcpy(hdr + 24, &kind, 4);
    std::memcpy(hdr + 28, &sc_u, 4); std::memcpy(hdr + 32, &cb_len, 4);
    std::memcpy(hdr + 36, &actual_hot, 8); std::memcpy(hdr + 44, &hvq, 8);
    ofs.write(reinterpret_cast<const char*>(hdr), 64);
    if (cb_len > 0) ofs.write(reinterpret_cast<const char*>(vq1b_cb.data()), cb_len);
    ofs.write(reinterpret_cast<const char*>(bitmap.data()), bitmap.size() * 8);
    ofs.write(reinterpret_cast<const char*>(rank_prefix.data()), rank_prefix.size() * 4);

    // Stream exact 18 B rows sequentially from sign1_path
    std::ifstream sfs(sign1_path, std::ios::binary);
    sfs.seekg(64);
    const uint64_t CH = 262144;
    std::vector<uint8_t> in_buf(CH * 18), out_buf;
    out_buf.reserve(CH * 18);
    uint64_t written = 0;
    for (uint64_t base = 0; base < n_rows; base += CH) {
        uint64_t nr = std::min(CH, n_rows - base);
        sfs.read(reinterpret_cast<char*>(in_buf.data()), nr * 18);
        out_buf.clear();
        for (uint64_t i = 0; i < nr; ++i) {
            uint64_t r = base + i;
            if ((bitmap[r >> 6] >> (r & 63)) & 1ULL) {
                const uint8_t* p = in_buf.data() + i * 18;
                out_buf.insert(out_buf.end(), p, p + 18);
                written++;
            }
        }
        if (!out_buf.empty()) ofs.write(reinterpret_cast<const char*>(out_buf.data()), out_buf.size());
    }
    assert(written == actual_hot);

    if (has_vq1b) {
        std::ifstream vfs(vq1b_path, std::ios::binary);
        vfs.seekg(64 + vq1b_cb.size());
        std::vector<uint8_t> vbuf(4 * 1024 * 1024);
        uint64_t rem = n_rows;
        while (rem > 0) {
            uint64_t take = std::min<uint64_t>(rem, vbuf.size());
            vfs.read(reinterpret_cast<char*>(vbuf.data()), take);
            ofs.write(reinterpret_cast<const char*>(vbuf.data()), take);
            rem -= take;
        }
    }
    ofs.close();
    std::printf("[ple-hyb] wrote %s in %.1fs\n", out_path.c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <model_part1.gguf> <sign1.bin> <vq1b.bin> <out_dir> [corpus_tokens=200000000]\n", argv[0]);
        return 1;
    }
    const std::string gguf_path = argv[1];
    const std::string sign1_path = argv[2];
    const std::string vq1b_path = argv[3];
    const std::string out_dir = argv[4];
    const uint64_t corpus_limit = (argc >= 6) ? std::strtoull(argv[5], nullptr, 10) : 200000000ULL;

    // Read n_rows from sign1 header
    uint64_t n_rows = 0;
    {
        std::ifstream sfs(sign1_path, std::ios::binary);
        uint8_t h[64]; sfs.read(reinterpret_cast<char*>(h), 64);
        if (std::memcmp(h, "UORP", 4) != 0) { std::fprintf(stderr, "bad sign1 magic\n"); return 1; }
        std::memcpy(&n_rows, h + 16, 8);
    }
    // Read VQ1B header + codebook
    uint32_t vq1b_scale_f16 = 0, cb_len = 0;
    std::vector<uint8_t> vq1b_cb;
    {
        std::ifstream vfs(vq1b_path, std::ios::binary);
        uint8_t h[64]; vfs.read(reinterpret_cast<char*>(h), 64);
        std::memcpy(&vq1b_scale_f16, h + 28, 4);
        std::memcpy(&cb_len, h + 32, 4);
        vq1b_cb.resize(cb_len);
        vfs.read(reinterpret_cast<char*>(vq1b_cb.data()), cb_len);
    }
    std::printf("[ple-hyb] n_rows=%llu vq1b_cb=%u corpus_limit=%llu\n",
                (unsigned long long)n_rows, cb_len, (unsigned long long)corpus_limit);

    // Load vocab-only Qwen4 GGUF (fast, zero GPU VRAM!)
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model* model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!model) { std::fprintf(stderr, "failed to load vocab\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    std::vector<uint16_t> cnt(n_rows, 0);
    auto t0 = std::chrono::steady_clock::now();

    // 1. Count training corpus (< 654,250,223, weight=1)
    const std::string corpus_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::vector<std::vector<int32_t>> val_seqs;
    {
        std::ifstream cfs(corpus_path, std::ios::binary);
        uint8_t ch[64]; cfs.read(reinterpret_cast<char*>(ch), 64);
        uint64_t total_tok = 0; std::memcpy(&total_tok, ch + 8, 8);
        uint64_t take_total = std::min<uint64_t>(corpus_limit, VAL_OFFSET_LIMIT);
        const size_t CH = 4 * 1024 * 1024;
        std::vector<uint16_t> raw(CH);
        std::vector<int32_t> toks(CH);
        uint64_t done = 0;
        while (done < take_total) {
            size_t cur = size_t(std::min<uint64_t>(CH, take_total - done));
            cfs.read(reinterpret_cast<char*>(raw.data()), cur * 2);
            for (size_t i = 0; i < cur; ++i) toks[i] = (raw[i] >= 32764) ? -1 : int32_t(raw[i]);
            count_stream(toks.data(), cur, cnt.data(), n_rows, 1);
            done += cur;
        }
        std::printf("[ple-hyb] counted %llu corpus tokens in %.1fs\n",
                    (unsigned long long)done, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

        // Read-only diagnostic val slice (identical to uor-r4-q40-serve --val-offset 654250223 --n-eval 4096 --seq-len 512)
        uint64_t read_n = std::min<uint64_t>(total_tok - VAL_OFFSET_LIMIT, 8192);
        std::vector<uint16_t> vraw(read_n);
        cfs.seekg(std::streamoff(64 + VAL_OFFSET_LIMIT * 2));
        cfs.read(reinterpret_cast<char*>(vraw.data()), read_n * 2);
        size_t pos = 0, collected = 0;
        while (pos < vraw.size() && collected < 4096) {
            while (pos < vraw.size() && vraw[pos] >= 32764) pos++;
            std::vector<int32_t> s;
            while (pos < vraw.size() && vraw[pos] < 32764 && s.size() < 512) { s.push_back(int32_t(vraw[pos])); pos++; }
            if (s.size() >= 32) { collected += s.size() - 1; val_seqs.push_back(std::move(s)); }
        }
    }

    // 2. Count ALL Magicoder rows (weight=4 for Python/Rust/JS/TS/CPP/etc.)
    uint64_t code_toks = 0;
    std::vector<llama_token> tbuf(8192);
    {
        const std::string magic = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_raw/magicoder/data-oss_instruct-decontaminated.jsonl";
        std::ifstream mfs(magic);
        std::string line, prob, sol;
        int n_docs = 0;
        while (std::getline(mfs, line)) {
            if (!json_extract_string(line, "problem", prob)) continue;
            if (!json_extract_string(line, "solution", sol)) continue;
            std::string txt = prob + "\n" + sol;
            int32_t nt = llama_tokenize(vocab, txt.c_str(), int32_t(txt.size()), tbuf.data(), int32_t(tbuf.size()), false, false);
            if (nt > 1) {
                count_stream(tbuf.data(), size_t(nt), cnt.data(), n_rows, 4);
                code_toks += uint64_t(nt);
                n_docs++;
            }
        }
        std::printf("[ple-hyb] counted Magicoder docs=%d tokens=%llu (4x weight)\n", n_docs, (unsigned long long)code_toks);
    }

    // 3. Count ALL stack-smol-xs files (weight=4)
    {
        const std::array<std::string, 5> langs = {"python", "rust", "javascript", "typescript", "c"};
        for (const auto& l : langs) {
            std::string fp = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_raw/stack-smol-xs/data/" + l + "/data.json";
            std::ifstream ffs(fp);
            if (!ffs) continue;
            std::string line, content;
            int n_docs = 0; uint64_t lt = 0;
            while (std::getline(ffs, line)) {
                if (!json_extract_string(line, "content", content) && !json_extract_string(line, "text", content)) continue;
                int32_t nt = llama_tokenize(vocab, content.c_str(), int32_t(content.size()), tbuf.data(), int32_t(tbuf.size()), false, false);
                if (nt > 1) {
                    count_stream(tbuf.data(), size_t(nt), cnt.data(), n_rows, 4);
                    lt += uint64_t(nt);
                    n_docs++;
                }
            }
            std::printf("[ple-hyb] counted stack-smol-xs/%s docs=%d tokens=%llu (4x weight)\n", l.c_str(), n_docs, (unsigned long long)lt);
            code_toks += lt;
        }
    }

    uint64_t nonzero = 0;
    for (uint64_t r = 0; r < n_rows; ++r) if (cnt[r] > 0) nonzero++;
    std::printf("[ple-hyb] total nonzero rows=%llu / %llu (%.2f%%), code_toks=%llu\n",
                (unsigned long long)nonzero, (unsigned long long)n_rows,
                100.0 * double(nonzero) / double(n_rows), (unsigned long long)code_toks);
    std::fflush(stdout);

    // Emit Config A, B, C in one pass!
    write_hybrid(out_dir + "/ple_hybrid_8m_zero.bin",    cnt.data(), n_rows,  8000000ULL, false, sign1_path, vq1b_path, vq1b_scale_f16, vq1b_cb, val_seqs);
    write_hybrid(out_dir + "/ple_hybrid_19m2_zero.bin",  cnt.data(), n_rows, 19200000ULL, false, sign1_path, vq1b_path, vq1b_scale_f16, vq1b_cb, val_seqs);
    write_hybrid(out_dir + "/ple_hybrid_10m3_vq1b.bin",  cnt.data(), n_rows, 10300000ULL, true,  sign1_path, vq1b_path, vq1b_scale_f16, vq1b_cb, val_seqs);

    llama_model_free(model);
    llama_backend_free();
    std::printf("[ple-hyb] ALL DONE in %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
