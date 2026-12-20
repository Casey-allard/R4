// Dump Qwen4-35B-A3B exact final hidden states h_final[N, 2048] (pre-output.weight)
// and reference FP32 logits top-1/target NLL over clean corpus tokens for Phase 6A-2
// zero-training readout algebraic lift probe (ro_dim = 256 vs 512 vs 2048).
//
// Build on wick:
//   LLAMA=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -march=native -std=c++17 -I"$LLAMA/include" -I"$LLAMA/ggml/include" qwen4_dump_hidden.cpp -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" -lllama -lggml -lggml-base -o /mnt/nvme2tb/claude/uor-native/tools/qwen4_dump_hidden

#include "ggml-backend.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void quiet_log_cb(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: qwen4_dump_hidden <model.gguf> <train.tokens.u16> <out_prefix> [n_tok=256]\n";
        return 1;
    }
    std::string model_p = argv[1];
    std::string data_p = argv[2];
    std::string out_prefix = argv[3];
    int32_t n_tok = (argc >= 5) ? std::stoi(argv[4]) : 256;
    if (n_tok < 8 || n_tok > 512) n_tok = 256;

    // Load first clean document chunk (skipping leading specials) from UORT train.tokens.u16
    std::ifstream f(data_p, std::ios::binary);
    if (!f) throw std::runtime_error("open data failed");
    uint8_t hdr[64] = {};
    f.read(reinterpret_cast<char*>(hdr), 64);
    std::vector<uint16_t> raw(4096);
    f.read(reinterpret_cast<char*>(raw.data()), raw.size() * 2);

    std::vector<llama_token> toks;
    std::vector<uint32_t> tgts;
    size_t start = 0;
    while (start < raw.size() && raw[start] >= 32764) ++start;
    for (size_t i = start; i + 1 < raw.size() && static_cast<int32_t>(toks.size()) < n_tok; ++i) {
        if (raw[i] >= 32764 || raw[i + 1] >= 32764) break;
        toks.push_back(static_cast<llama_token>(raw[i]));
        tgts.push_back(static_cast<uint32_t>(raw[i + 1]));
    }
    int32_t N = static_cast<int32_t>(toks.size());

    llama_log_set(quiet_log_cb, nullptr);
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    llama_model_tensor_buft_override ov[2] = {
        {"per_layer_token_embd.weight", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    mparams.tensor_buft_overrides = ov;
    llama_model* model = llama_model_load_from_file(model_p.c_str(), mparams);
    if (!model) throw std::runtime_error("model load failed");
    const llama_vocab* vocab = llama_model_get_vocab(model);
    int32_t n_embd = llama_model_n_embd(model);
    int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_seq_max = 1;
    cparams.n_outputs_max = 512;
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cparams.kv_unified = false;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) throw std::runtime_error("ctx init failed");

    llama_batch batch = llama_batch_init(N, 0, 1);
    batch.n_tokens = N;
    for (int32_t i = 0; i < N; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    int32_t rc = llama_decode(ctx, batch);
    if (rc != 0) throw std::runtime_error("llama_decode failed: " + std::to_string(rc));

    std::vector<float> H(static_cast<size_t>(N) * n_embd);
    std::vector<float> fp_logits(static_cast<size_t>(N) * 32764);
    for (int32_t i = 0; i < N; ++i) {
        const float* e = llama_get_embeddings_ith(ctx, i);
        if (!e) throw std::runtime_error("null embedding at i=" + std::to_string(i));
        std::memcpy(H.data() + static_cast<size_t>(i) * n_embd, e, n_embd * sizeof(float));
        const float* l = llama_get_logits_ith(ctx, i);
        if (!l) throw std::runtime_error("null logits at i=" + std::to_string(i));
        std::memcpy(fp_logits.data() + static_cast<size_t>(i) * 32764, l, 32764 * sizeof(float));
    }

    auto write_bin = [](const std::string& p, const void* d, size_t n) {
        std::ofstream o(p, std::ios::binary | std::ios::trunc);
        if (!o) throw std::runtime_error("write failed: " + p);
        o.write(reinterpret_cast<const char*>(d), n);
    };
    int32_t meta[3] = {N, n_embd, n_vocab};
    write_bin(out_prefix + ".meta.i32", meta, sizeof(meta));
    write_bin(out_prefix + ".h.f32", H.data(), H.size() * sizeof(float));
    write_bin(out_prefix + ".toks.i32", toks.data(), toks.size() * sizeof(int32_t));
    write_bin(out_prefix + ".tgts.u32", tgts.data(), tgts.size() * sizeof(uint32_t));
    write_bin(out_prefix + ".logits32k.f32", fp_logits.data(), fp_logits.size() * sizeof(float));

    std::cout << "[Q4-DUMP] N=" << N << " n_embd=" << n_embd << " n_vocab=" << n_vocab
              << " out_prefix=" << out_prefix << "\n";
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
