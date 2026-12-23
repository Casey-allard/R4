// Stage P7-L1D Step 1A: Pure C++17 Qwen4-35B-A3B FWHT-Basis MoE Activation Hessian Dumper
// Zero Python (Operating Law 8).
// Collects exact second-moment activation Hessians H = (1/N) X^T X in the exact FWHT basis
// (FWHT_SEED = 0x5157454E34512048ULL) for both gate/up inputs (K=2048) and down inputs (K=512)
// across all 40 MoE layers on 512 balanced sequences x 256 tokens (256 Magicoder + 256 corpus).
//
// Build on wick:
//   LL=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -std=c++17 -fopenmp -I"$LL/include" -I"$LL/ggml/include" -I/usr/local/cuda/include \
//     scripts/lane2/qwen4_dump_moe_hessians.cpp \
//     -L"$LL/build/bin" -L/usr/local/cuda/lib64 -Wl,-rpath,"$LL/build/bin" \
//     -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda -lcublas -lcudart -lpthread -lm \
//     -o "$OUTD/qwen4_dump_moe_hessians"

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
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <fstream>
#include <map>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

namespace {

static constexpr uint64_t FWHT_SEED = 0x5157454E34512048ULL;
static constexpr uint64_t VAL_OFFSET_LIMIT = 654250223ULL;
static constexpr int N_LAYERS = 40;
static constexpr int D_GU = 2048;
static constexpr int D_DN = 512;

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CB(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, int(_s)); \
        std::exit(1); \
    } \
} while (0)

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
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv;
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
    out.reserve(512);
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
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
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

static std::vector<std::vector<int32_t>> load_corpus_seqs(
    const std::string& path, int n_seqs, int seq_len
) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { std::fprintf(stderr, "Failed to open %s\n", path.c_str()); std::exit(1); }
    uint64_t fsz = static_cast<uint64_t>(ifs.tellg());
    ifs.seekg(0);
    uint8_t hdr[64] = {};
    ifs.read(reinterpret_cast<char*>(hdr), 64);
    if (std::memcmp(hdr, "UORT", 4) != 0) { std::fprintf(stderr, "Bad UORT magic\n"); std::exit(1); }
    uint64_t total_tok = 0;
    std::memcpy(&total_tok, hdr + 8, 8);
    total_tok = std::min(total_tok, (fsz - 64) / 2);
    uint64_t max_start = std::min(VAL_OFFSET_LIMIT, total_tok) - static_cast<uint64_t>(seq_len) * 8ULL;
    uint64_t stride = (n_seqs > 1) ? (max_start / static_cast<uint64_t>(n_seqs)) : 0;

    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(n_seqs);
    std::vector<uint16_t> raw(seq_len * 4);
    for (int i = 0; i < n_seqs; ++i) {
        uint64_t base = static_cast<uint64_t>(i) * stride + 2048ULL;
        assert(base + static_cast<uint64_t>(seq_len) * 4ULL < VAL_OFFSET_LIMIT);
        ifs.seekg(static_cast<std::streamoff>(64 + base * 2));
        ifs.read(reinterpret_cast<char*>(raw.data()), raw.size() * 2);
        std::vector<int32_t> s;
        s.reserve(seq_len);
        size_t p = 0;
        while (p < raw.size() && raw[p] >= 32764) p++;
        while (p < raw.size() && static_cast<int>(s.size()) < seq_len) {
            uint16_t t = raw[p++];
            if (t >= 32764) continue;
            s.push_back(static_cast<int32_t>(t));
        }
        if (static_cast<int>(s.size()) == seq_len) seqs.push_back(std::move(s));
    }
    return seqs;
}

static std::vector<std::vector<int32_t>> load_magicoder_seqs(
    const std::string& path, const llama_vocab* vocab, int n_seqs, int seq_len
) {
    std::ifstream ifs(path);
    if (!ifs) { std::fprintf(stderr, "Failed to open %s\n", path.c_str()); std::exit(1); }
    const std::array<std::string, 5> langs = {"python", "rust", "typescript", "cpp", "java"};
    std::map<std::string, std::vector<std::vector<int32_t>>> buckets;
    std::string line, lang, prob, sol;
    const int per_lang_cap = (n_seqs / int(langs.size())) + 16;
    std::vector<llama_token> tok_buf(4096);
    while (std::getline(ifs, line)) {
        if (!json_extract_string(line, "lang", lang)) continue;
        bool want = false;
        for (const auto& l : langs) if (l == lang) { want = true; break; }
        if (!want) continue;
        if (int(buckets[lang].size()) >= per_lang_cap) continue;
        if (!json_extract_string(line, "problem", prob)) continue;
        if (!json_extract_string(line, "solution", sol)) continue;
        std::string txt = prob + "\n" + sol;
        int32_t nt = llama_tokenize(vocab, txt.c_str(), int32_t(txt.size()),
                                    tok_buf.data(), int32_t(tok_buf.size()), false, false);
        if (nt >= seq_len) {
            std::vector<int32_t> s(seq_len);
            for (int k = 0; k < seq_len; ++k) s[k] = tok_buf[k];
            buckets[lang].push_back(std::move(s));
        }
        bool full = true;
        for (const auto& l : langs) if (int(buckets[l].size()) < per_lang_cap) full = false;
        if (full) break;
    }
    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(n_seqs);
    std::printf("[hess-data] magicoder buckets:");
    for (const auto& l : langs) std::printf(" %s=%zu", l.c_str(), buckets[l].size());
    std::printf("\n");
    std::size_t idx = 0;
    while (int(seqs.size()) < n_seqs) {
        bool added = false;
        for (const auto& l : langs) {
            if (idx < buckets[l].size() && int(seqs.size()) < n_seqs) {
                seqs.push_back(std::move(buckets[l][idx]));
                added = true;
            }
        }
        if (!added) break;
        idx++;
    }
    return seqs;
}

struct HessState {
    std::vector<float> s2048;
    std::vector<float> s512;
    cublasHandle_t cub = nullptr;
    float* d_X_gu = nullptr;   // [256 * 2048]
    float* d_X_dn = nullptr;   // [256 * 8 * 512]
    float* d_H_gu = nullptr;   // [2048 * 2048]
    float* d_H_dn = nullptr;   // [512 * 512]
    std::vector<float> h_buf_gu;
    std::vector<float> h_buf_dn;
    std::vector<float> h_H_tmp_gu;
    std::vector<float> h_H_tmp_dn;
    std::vector<std::vector<double>> H_gu;
    std::vector<std::vector<double>> H_dn;
    std::array<uint64_t, N_LAYERS> cnt_gu{};
    std::array<uint64_t, N_LAYERS> cnt_dn{};
    bool logged_gu = false;
    bool logged_dn = false;
};

static bool parse_layer_name(const char* name, const char* prefix, int& out_il) {
    size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) return false;
    char* end = nullptr;
    long il = std::strtol(name + plen, &end, 10);
    if (end == name + plen || *end != '\0') return false;
    if (il < 0 || il >= N_LAYERS) return false;
    out_il = static_cast<int>(il);
    return true;
}

static void convert_to_f32_rows(const ggml_tensor* src, std::vector<float>& out, int64_t n_rows, int K) {
    out.resize(size_t(n_rows) * K);
    if (src->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(src, out.data(), 0, size_t(n_rows) * K * 4);
    } else if (src->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(size_t(n_rows) * K);
        ggml_backend_tensor_get(src, tmp.data(), 0, tmp.size() * 2);
        ggml_fp16_to_fp32_row(tmp.data(), out.data(), int64_t(n_rows) * K);
    } else if (src->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> tmp(size_t(n_rows) * K);
        ggml_backend_tensor_get(src, tmp.data(), 0, tmp.size() * 2);
        ggml_bf16_to_fp32_row(tmp.data(), out.data(), int64_t(n_rows) * K);
    } else {
        std::fprintf(stderr, "Unsupported activation type %s on %s\n", ggml_type_name(src->type), src->name);
        std::exit(1);
    }
}

static bool hess_cb_eval(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* st = static_cast<HessState*>(user_data);
    int il = -1;
    bool is_gu = parse_layer_name(t->name, "ffn_moe_gate-", il)
              || parse_layer_name(t->name, "ffn_moe_gate_up-", il);
    bool is_dn = false;
    if (!is_gu) is_dn = parse_layer_name(t->name, "ffn_moe_down-", il);
    if (!is_gu && !is_dn) return false;
    if (ask) return true;

    if (t->op != GGML_OP_MUL_MAT_ID) return true;
    const ggml_tensor* act = t->src[1];
    if (!act) return true;
    const int64_t K = act->ne[0];
    const int64_t n_rows = act->ne[1] * act->ne[2] * act->ne[3];
    const float one = 1.0f, zero = 0.0f;

    if (is_gu) {
        if (K != D_GU) {
            std::fprintf(stderr, "Unexpected GU K=%lld on %s (op=%s)\n", (long long)K, t->name, ggml_op_name(t->op));
            std::exit(1);
        }
        if (!st->logged_gu) {
            std::printf("[hess-probe] GU node=%s op=%s act_name=%s type=%s ne=[%lld,%lld,%lld]\n",
                        t->name, ggml_op_name(t->op), act->name, ggml_type_name(act->type),
                        (long long)act->ne[0], (long long)act->ne[1], (long long)act->ne[2]);
            std::fflush(stdout);
            st->logged_gu = true;
        }
        convert_to_f32_rows(act, st->h_buf_gu, n_rows, D_GU);
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n_rows; ++r) {
            fwht_inplace(st->h_buf_gu.data() + size_t(r) * D_GU, D_GU, st->s2048.data());
        }
        CK(cudaMemcpy(st->d_X_gu, st->h_buf_gu.data(), size_t(n_rows) * D_GU * 4, cudaMemcpyHostToDevice));
        CB(cublasSgemm(st->cub, CUBLAS_OP_N, CUBLAS_OP_T, D_GU, D_GU, int(n_rows),
                       &one, st->d_X_gu, D_GU, st->d_X_gu, D_GU, &zero, st->d_H_gu, D_GU));
        CK(cudaMemcpy(st->h_H_tmp_gu.data(), st->d_H_gu, size_t(D_GU) * D_GU * 4, cudaMemcpyDeviceToHost));
        double* dst = st->H_gu[il].data();
        const float* src = st->h_H_tmp_gu.data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < size_t(D_GU) * D_GU; ++i) dst[i] += double(src[i]);
        st->cnt_gu[il] += uint64_t(n_rows);
    } else {
        if (K != D_DN) {
            std::fprintf(stderr, "Unexpected DN K=%lld on %s (op=%s)\n", (long long)K, t->name, ggml_op_name(t->op));
            std::exit(1);
        }
        if (!st->logged_dn) {
            std::printf("[hess-probe] DN node=%s op=%s act_name=%s type=%s ne=[%lld,%lld,%lld]\n",
                        t->name, ggml_op_name(t->op), act->name, ggml_type_name(act->type),
                        (long long)act->ne[0], (long long)act->ne[1], (long long)act->ne[2]);
            std::fflush(stdout);
            st->logged_dn = true;
        }
        convert_to_f32_rows(act, st->h_buf_dn, n_rows, D_DN);
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n_rows; ++r) {
            fwht_inplace(st->h_buf_dn.data() + size_t(r) * D_DN, D_DN, st->s512.data());
        }
        CK(cudaMemcpy(st->d_X_dn, st->h_buf_dn.data(), size_t(n_rows) * D_DN * 4, cudaMemcpyHostToDevice));
        CB(cublasSgemm(st->cub, CUBLAS_OP_N, CUBLAS_OP_T, D_DN, D_DN, int(n_rows),
                       &one, st->d_X_dn, D_DN, st->d_X_dn, D_DN, &zero, st->d_H_dn, D_DN));
        CK(cudaMemcpy(st->h_H_tmp_dn.data(), st->d_H_dn, size_t(D_DN) * D_DN * 4, cudaMemcpyDeviceToHost));
        double* dst = st->H_dn[il].data();
        const float* src = st->h_H_tmp_dn.data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < size_t(D_DN) * D_DN; ++i) dst[i] += double(src[i]);
        st->cnt_dn[il] += uint64_t(n_rows);
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <model_part1.gguf> <corpus.u16> <magicoder.jsonl> <out_hess.bin> [n_code=256] [n_corpus=256] [seq_len=256]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string corpus_path = argv[2];
    const std::string magic_path = argv[3];
    const std::string out_path = argv[4];
    const int n_code = (argc >= 6) ? std::atoi(argv[5]) : 256;
    const int n_corpus = (argc >= 7) ? std::atoi(argv[6]) : 256;
    const int seq_len = (argc >= 8) ? std::atoi(argv[7]) : 256;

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
    if (!model) { std::fprintf(stderr, "Failed to load model\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    auto code_seqs = load_magicoder_seqs(magic_path, vocab, n_code, seq_len);
    auto corp_seqs = load_corpus_seqs(corpus_path, n_corpus, seq_len);
    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(code_seqs.size() + corp_seqs.size());
    for (auto& s : code_seqs) seqs.push_back(std::move(s));
    for (auto& s : corp_seqs) seqs.push_back(std::move(s));
    const int n_seqs = int(seqs.size());
    std::printf("[hess] loaded n_code=%zu n_corpus=%zu total_seqs=%d seq_len=%d total_tok=%d\n",
                code_seqs.size(), corp_seqs.size(), n_seqs, seq_len, n_seqs * seq_len);
    std::fflush(stdout);

    HessState st;
    st.s2048 = make_rademacher(D_GU, FWHT_SEED);
    st.s512 = make_rademacher(D_DN, FWHT_SEED);
    CB(cublasCreate(&st.cub));
    CK(cudaMalloc(&st.d_X_gu, size_t(seq_len) * D_GU * 4));
    CK(cudaMalloc(&st.d_X_dn, size_t(seq_len) * 8 * D_DN * 4));
    CK(cudaMalloc(&st.d_H_gu, size_t(D_GU) * D_GU * 4));
    CK(cudaMalloc(&st.d_H_dn, size_t(D_DN) * D_DN * 4));
    st.h_H_tmp_gu.resize(size_t(D_GU) * D_GU);
    st.h_H_tmp_dn.resize(size_t(D_DN) * D_DN);
    st.H_gu.assign(N_LAYERS, std::vector<double>(size_t(D_GU) * D_GU, 0.0));
    st.H_dn.assign(N_LAYERS, std::vector<double>(size_t(D_DN) * D_DN, 0.0));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval = hess_cb_eval;
    cparams.cb_eval_user_data = &st;
    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::fprintf(stderr, "Failed to create context\n"); return 1; }

    llama_batch batch = llama_batch_init(seq_len, 0, 1);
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
            batch.logits[p] = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "llama_decode failed at seq %d\n", si);
            return 1;
        }
        if (((si + 1) % 64) == 0 || si == 0 || si + 1 == n_seqs) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[hess] seq %4d/%d elapsed=%.1fs (%.1f tok/s) L00_gu=%llu L00_dn=%llu\n",
                        si + 1, n_seqs, dt, double(si + 1) * seq_len / std::max(dt, 1e-6),
                        (unsigned long long)st.cnt_gu[0], (unsigned long long)st.cnt_dn[0]);
            std::fflush(stdout);
        }
    }

    // Strict assertions & write UORH v1
    const uint64_t exp_gu = uint64_t(n_seqs) * seq_len;
    const uint64_t exp_dn = uint64_t(n_seqs) * seq_len * 8ULL;
    for (int il = 0; il < N_LAYERS; ++il) {
        if (st.cnt_gu[il] != exp_gu || st.cnt_dn[il] != exp_dn) {
            std::fprintf(stderr, "COUNT MISMATCH L%02d: gu=%llu (exp %llu) dn=%llu (exp %llu)\n",
                         il, (unsigned long long)st.cnt_gu[il], (unsigned long long)exp_gu,
                         (unsigned long long)st.cnt_dn[il], (unsigned long long)exp_dn);
            return 2;
        }
    }

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) { std::fprintf(stderr, "Failed to open %s\n", out_path.c_str()); return 1; }
    uint8_t hdr[64] = {};
    std::memcpy(hdr, "UORH", 4);
    uint32_t ver = 1, u_nl = N_LAYERS, u_dgu = D_GU, u_ddn = D_DN, u_ns = n_seqs, u_sl = seq_len;
    std::memcpy(hdr + 4, &ver, 4);
    std::memcpy(hdr + 8, &u_nl, 4);
    std::memcpy(hdr + 12, &u_dgu, 4);
    std::memcpy(hdr + 16, &u_ddn, 4);
    std::memcpy(hdr + 20, &u_ns, 4);
    std::memcpy(hdr + 24, &u_sl, 4);
    ofs.write(reinterpret_cast<const char*>(hdr), 64);

    std::vector<float> out_gu(size_t(D_GU) * D_GU), out_dn(size_t(D_DN) * D_DN);
    for (int il = 0; il < N_LAYERS; ++il) {
        double tr_gu = 0.0, tr_dn = 0.0;
        const double inv_gu = 1.0 / double(st.cnt_gu[il]);
        const double inv_dn = 1.0 / double(st.cnt_dn[il]);
        for (size_t i = 0; i < out_gu.size(); ++i) {
            double v = st.H_gu[il][i] * inv_gu;
            if (!std::isfinite(v)) { std::fprintf(stderr, "NaN/Inf in H_gu L%02d\n", il); return 3; }
            out_gu[i] = float(v);
        }
        for (int k = 0; k < D_GU; ++k) tr_gu += double(out_gu[size_t(k) * D_GU + k]);
        for (size_t i = 0; i < out_dn.size(); ++i) {
            double v = st.H_dn[il][i] * inv_dn;
            if (!std::isfinite(v)) { std::fprintf(stderr, "NaN/Inf in H_dn L%02d\n", il); return 3; }
            out_dn[i] = float(v);
        }
        for (int k = 0; k < D_DN; ++k) tr_dn += double(out_dn[size_t(k) * D_DN + k]);
        if (!(tr_gu > 0.0 && tr_dn > 0.0)) {
            std::fprintf(stderr, "Non-positive trace L%02d: gu=%g dn=%g\n", il, tr_gu, tr_dn);
            return 3;
        }
        if ((il % 10) == 0 || il == 39) {
            std::printf("[hess-stat] L%02d mean_diag_gu=%.6f mean_diag_dn=%.6f\n",
                        il, tr_gu / D_GU, tr_dn / D_DN);
        }
        ofs.write(reinterpret_cast<const char*>(out_gu.data()), out_gu.size() * 4);
        ofs.write(reinterpret_cast<const char*>(out_dn.data()), out_dn.size() * 4);
    }
    ofs.close();
    std::printf("[hess] DONE wrote %s (40/40 layers verified, 0 NaN/Inf)\n", out_path.c_str());

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    cudaFree(st.d_X_gu); cudaFree(st.d_X_dn); cudaFree(st.d_H_gu); cudaFree(st.d_H_dn);
    cublasDestroy(st.cub);
    return 0;
}
