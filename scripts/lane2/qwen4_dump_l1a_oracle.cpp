// Stage P7-L1A: One-Time Oracle Activation Dumper (Qwen4-35B-A3B via libllama)
//
// Zero Python (Operating Law 8). Used ONLY as a test oracle for Step 2 layer-by-layer
// verification of our pure-Rust native UORQ40 engine (ZERO llama.cpp at serve time!).
// Runs fixed prompt "def add(a, b):\n    return" and saves exact token IDs, hc_init,
// blk.{0,1,2,3,39} l_last residuals, result_norm, and full logits (last token) to oracle_ref.bin.
//
// Build on wick:
//   LLAMA=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O2 -std=c++17 \
//     -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
//     scripts/lane2/qwen4_dump_l1a_oracle.cpp \
//     -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" \
//     -lllama -lggml -lggml-base -o /mnt/nvme2tb/claude/uor-native/tools/qwen4_dump_l1a_oracle

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct CaptureState {
    struct Entry {
        std::string name;
        int32_t ne[4];
        std::vector<float> data;
    };
    std::vector<Entry> entries;
    int32_t cur_n_tokens = 0;

    static bool want(const std::string& nm) {
        return nm == "hc_init" ||
               nm == "ple_embd" ||
               nm == "ple_gate-1" ||
               nm == "l_last-0" ||
               nm == "l_last-1" ||
               nm == "l_last-2" ||
               nm == "l_last-3" ||
               nm == "l_last-39" ||
               nm == "result_norm" ||
               nm == "result_output" ||
               nm == "attn_output-3" ||
               nm == "linear_attn_out-0" ||
               nm == "ffn_moe_topk-0" ||
               nm == "ffn_moe_weights_scaled-0";
    }
};

static bool cb_eval(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* st = static_cast<CaptureState*>(user_data);
    std::string nm = t->name ? t->name : "";
    if (ask) return CaptureState::want(nm);
    if (!CaptureState::want(nm)) return true;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return true;
    size_t n = ggml_nelements(t);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    CaptureState::Entry e;
    e.name = nm;
    for (int i = 0; i < 4; ++i) e.ne[i] = static_cast<int32_t>(t->ne[i]);
    e.data.resize(n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(e.data.data(), raw.data(), n * 4);
    } else {
        const int32_t* ip = reinterpret_cast<const int32_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) e.data[i] = static_cast<float>(ip[i]);
    }
    st->entries.push_back(std::move(e));
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model_part1.gguf> <out_oracle.bin> [prompt]\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const char* out_path = argv[2];
    const std::string prompt = (argc >= 4) ? argv[3] : "def add(a, b):\n    return";

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.lazy_mode = LLAMA_LAZY_MODE_OFF;

    // Keep PLE table on CPU (saves 11 GB VRAM)
    static llama_model_tensor_buft_override overrides[] = {
        { "per_layer_token_embd.weight", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr }
    };
    mparams.tensor_buft_overrides = overrides;

    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) { std::fprintf(stderr, "Failed to load model\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(256);
    int n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
    if (n_tok < 1) { std::fprintf(stderr, "Tokenize failed\n"); return 1; }
    tokens.resize(n_tok);
    std::printf("[oracle] prompt=%d tokens:", n_tok);
    for (int t : tokens) std::printf(" %d", t);
    std::printf("\n");

    CaptureState cap;
    cap.cur_n_tokens = n_tok;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; // needed for UOR_L0_CUBIC_QSA
    cparams.cb_eval = cb_eval;
    cparams.cb_eval_user_data = &cap;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::fprintf(stderr, "Failed to create context\n"); return 1; }

    llama_batch batch = llama_batch_get_one(tokens.data(), n_tok);
    if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "llama_decode failed\n"); return 1; }

    // Write binary oracle file: MAGIC "UORO", ver=1, n_tok, tokens[n_tok], n_entries, entries...
    std::ofstream os(out_path, std::ios::binary);
    os.write("UORO", 4);
    uint32_t ver = 1, nt = static_cast<uint32_t>(n_tok), ne = static_cast<uint32_t>(cap.entries.size());
    os.write(reinterpret_cast<const char*>(&ver), 4);
    os.write(reinterpret_cast<const char*>(&nt), 4);
    os.write(reinterpret_cast<const char*>(tokens.data()), nt * 4);
    os.write(reinterpret_cast<const char*>(&ne), 4);
    for (const auto& e : cap.entries) {
        uint32_t nl = static_cast<uint32_t>(e.name.size());
        uint32_t cnt = static_cast<uint32_t>(e.data.size());
        os.write(reinterpret_cast<const char*>(&nl), 4);
        os.write(e.name.data(), nl);
        os.write(reinterpret_cast<const char*>(e.ne), 16);
        os.write(reinterpret_cast<const char*>(&cnt), 4);
        os.write(reinterpret_cast<const char*>(e.data.data()), cnt * 4);
        std::printf("[oracle] captured %-26s [%d,%d,%d,%d] (%u floats)\n",
                    e.name.c_str(), e.ne[0], e.ne[1], e.ne[2], e.ne[3], cnt);
    }
    os.close();

    // Print top-10 predicted next tokens
    const float* logits = llama_get_logits_ith(ctx, n_tok - 1);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    std::printf("[oracle] top-10 next tokens:\n");
    for (int k = 0; k < 10; ++k) {
        char buf[64] = {};
        int len = llama_token_to_piece(vocab, idx[k], buf, sizeof(buf) - 1, 0, true);
        if (len < 0) len = 0;
        buf[len] = 0;
        std::printf("  #%d id=%d logit=%.4f piece=\"%s\"\n", k + 1, idx[k], logits[idx[k]], buf);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
