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

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <model_part1.gguf> <corpus.u16> <rlvr.jsonl> <out_uork.bin> [n_corpus=820] [n_rlvr=204] [seq_len=256] [topk=32]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string corpus_path = argv[2];
    const std::string rlvr_path = argv[3];
    const std::string out_path = argv[4];
    const int n_corpus = (argc >= 6) ? std::atoi(argv[5]) : 820;
    const int n_rlvr = (argc >= 7) ? std::atoi(argv[6]) : 204;
    const int seq_len = (argc >= 8) ? std::atoi(argv[7]) : 256;
    const int topk = (argc >= 9) ? std::atoi(argv[8]) : 32;

    auto c_seqs = load_corpus_seqs(corpus_path, n_corpus, seq_len);
    int n_unique_rlvr = 0;
    auto r_seqs = (n_rlvr > 0) ? load_rlvr_seqs(rlvr_path, n_rlvr, seq_len, n_unique_rlvr) : std::vector<std::vector<int32_t>>{};
    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(c_seqs.size() + r_seqs.size());
    for (auto& s : c_seqs) seqs.push_back(std::move(s));
    for (auto& s : r_seqs) seqs.push_back(std::move(s));
    std::mt19937_64 rng_qat(0x5157454E34514154ULL);
    std::shuffle(seqs.begin(), seqs.end(), rng_qat);
    const int n_seqs = static_cast<int>(seqs.size());
    std::printf("[kl-dump] loaded n_corpus=%zu n_rlvr=%zu (unique_rollouts=%d) total_seqs=%d seq_len=%d topk=%d shuffled=1\n",
                c_seqs.size(), r_seqs.size(), n_unique_rlvr, n_seqs, seq_len, topk);
    std::fflush(stdout);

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
