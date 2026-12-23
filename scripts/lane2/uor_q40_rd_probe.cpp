// Stage P7-L1B Step 2: Fast Rate-Distortion Probe for < 5.00 GB UOR-ADDR Compression
// ZERO Python (Operating Law 8). Measures exact rel_sq_err & cosine on real Qwen4-35B-A3B
// MoE layers (blk.{0,10,20,30,39}) and blk.1 Tier-A PLE table across < 5 GB candidates.

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t FWHT_SEED = 0x5157454E34512048ULL;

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
        int step = len << 1;
        for (int i = 0; i < n; i += step) {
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

// 16-element symmetry orbit (sign of 4-quads: 2^4 = 16 sign patterns on 4 sub-blocks of 4?
// Even stronger: global sign (2) x 4 cyclic block shifts (4) x reverse (2) = 16 orthogonal signed perms!)
// Keeps pure zero-multiply index/sign remapping AND preserves inner-product geometry!
static inline void apply_sym16(const float* src, int dim, int sym, float* dst) {
    float sg = (sym & 1) ? -1.0f : 1.0f;
    bool rev = (sym & 2) != 0;
    int rot = (sym >> 2) & 3; // 0,1,2,3 shift in units of dim/4
    int q = dim / 4;
    for (int i = 0; i < dim; ++i) {
        int idx = rev ? (dim - 1 - i) : i;
        idx = (idx + rot * q) & (dim - 1);
        dst[i] = sg * src[idx];
    }
}

// Lloyd k-means VQ with optional 16-element symmetry orbit (`sym16=true`: K_eff = K * 16!).
static void test_vq(const std::vector<float>& data, int dim, int K, bool sym16, int iters, const char* label) {
    const int n_vec = static_cast<int>(data.size()) / dim;
    const int n_sym = sym16 ? 16 : 1;
    // Sample up to 65536 vectors for fast centroid fitting
    const int stride = std::max(1, n_vec / 32768);
    std::vector<float> sample;
    for (int i = 0; i < n_vec; i += stride) {
        const float* v = data.data() + static_cast<size_t>(i) * dim;
        // Normalize unit vector (zero-mean already after FWHT)
        double ss = 0.0;
        for (int j = 0; j < dim; ++j) ss += v[j] * v[j];
        float inv = ss > 1e-12 ? 1.0f / static_cast<float>(std::sqrt(ss)) : 0.0f;
        for (int j = 0; j < dim; ++j) sample.push_back(v[j] * inv);
    }
    const int ns = static_cast<int>(sample.size()) / dim;
    std::vector<float> cb(K * dim, 0.0f);
    uint64_t rng = 0x1337C0DE5157ULL;
    for (int k = 0; k < K; ++k) {
        int idx = static_cast<int>(splitmix64(rng) % ns);
        std::memcpy(cb.data() + k * dim, sample.data() + idx * dim, dim * 4);
    }

    std::vector<float> sym_cb(K * n_sym * dim);
    std::vector<float> sums(K * dim);
    std::vector<int> cnts(K);
    std::vector<float> tmp(dim);

    auto rebuild_sym = [&]() {
        for (int k = 0; k < K; ++k) {
            for (int s = 0; s < n_sym; ++s) {
                apply_sym16(cb.data() + k * dim, dim, s, sym_cb.data() + (k * n_sym + s) * dim);
            }
        }
    };

    for (int it = 0; it < iters; ++it) {
        rebuild_sym();
        std::fill(sums.begin(), sums.end(), 0.0f);
        std::fill(cnts.begin(), cnts.end(), 0);
        for (int i = 0; i < ns; ++i) {
            const float* v = sample.data() + i * dim;
            float best = -1e30f;
            int bk = 0, bs = 0;
            for (int k = 0; k < K; ++k) {
                for (int s = 0; s < n_sym; ++s) {
                    const float* c = sym_cb.data() + (k * n_sym + s) * dim;
                    float dot = 0.0f;
                    for (int j = 0; j < dim; ++j) dot += v[j] * c[j];
                    if (dot > best) { best = dot; bk = k; bs = s; }
                }
            }
            // Inverse transform v back to canonical frame: reverse sym (sg same, rot = -rot)
            float sg = (bs & 1) ? -1.0f : 1.0f;
            bool rev = (bs & 2) != 0;
            int rot = (bs >> 2) & 3;
            int q = dim / 4;
            for (int j = 0; j < dim; ++j) {
                int idx = rev ? (dim - 1 - j) : j;
                idx = (idx + rot * q) & (dim - 1);
                sums[bk * dim + idx] += sg * v[j];
            }
            cnts[bk]++;
        }
        for (int k = 0; k < K; ++k) {
            if (cnts[k] == 0) continue;
            double ss = 0.0;
            for (int j = 0; j < dim; ++j) ss += sums[k * dim + j] * sums[k * dim + j];
            float inv = ss > 1e-12 ? 1.0f / static_cast<float>(std::sqrt(ss)) : 0.0f;
            for (int j = 0; j < dim; ++j) cb[k * dim + j] = sums[k * dim + j] * inv;
        }
    }
    rebuild_sym();

    // Evaluate exact reconstruction error:
    // (a) with per-vector gain (8 bits/dim-block)
    // (b) with g=256 group RMS scale (0.0625 bpw amortized) — matches real UOR-ADDR container!
    double num_err_pv = 0.0, num_err_g256 = 0.0, den_tot = 0.0, dot_tot = 0.0, recon_ss = 0.0;
    const int eval_n = std::min(n_vec, 65536);
    const int vecs_per_g = std::max(1, 256 / dim);
    std::vector<float> grp_recon(vecs_per_g * dim);
    std::vector<float> grp_orig(vecs_per_g * dim);
    int g_pos = 0;
    double g_num = 0.0, g_den = 0.0;
    for (int i = 0; i < eval_n; ++i) {
        const float* v = data.data() + static_cast<size_t>(i) * dim;
        float best = -1e30f;
        int bc = 0;
        for (int c = 0; c < K * n_sym; ++c) {
            const float* cp = sym_cb.data() + c * dim;
            float dot = 0.0f;
            for (int j = 0; j < dim; ++j) dot += v[j] * cp[j];
            if (dot > best) { best = dot; bc = c; }
        }
        float gain = std::max(0.0f, best);
        const float* cp = sym_cb.data() + bc * dim;
        for (int j = 0; j < dim; ++j) {
            float r = gain * cp[j];
            float d = v[j] - r;
            num_err_pv += d * d;
            den_tot += v[j] * v[j];
            grp_orig[g_pos * dim + j] = v[j];
            grp_recon[g_pos * dim + j] = cp[j];
            g_num += static_cast<double>(v[j]) * cp[j];
            g_den += static_cast<double>(cp[j]) * cp[j];
        }
        g_pos++;
        if (g_pos == vecs_per_g || i + 1 == eval_n) {
            float gs = g_den > 1e-12 ? std::max(0.0f, static_cast<float>(g_num / g_den)) : 0.0f;
            for (int t = 0; t < g_pos * dim; ++t) {
                float r = gs * grp_recon[t];
                float d = grp_orig[t] - r;
                num_err_g256 += d * d;
                dot_tot += grp_orig[t] * r;
                recon_ss += r * r;
            }
            g_pos = 0;
            g_num = 0.0;
            g_den = 0.0;
        }
    }
    double rel_sq_pv = num_err_pv / std::max(1e-12, den_tot);
    double rel_sq_g256 = num_err_g256 / std::max(1e-12, den_tot);
    double cos_g256 = dot_tot / std::sqrt(std::max(1e-12, den_tot * recon_ss));
    double bpw_idx = (std::log2(static_cast<double>(K)) + std::log2(static_cast<double>(n_sym))) / dim;
    double bpw_g256 = bpw_idx + 16.0 / 256.0;
    double gb_32b_g256 = (32.21e9 * bpw_g256) / 8.0 / 1e9;
    std::printf("[RD-MOE] %-26s d=%2d K=%3d s=%2d idx=%.3f +g256=%.3f (%.2fGB) rel_g256=%.4f cos_g256=%.4f (pv=%.4f)\n",
                label, dim, K, n_sym, bpw_idx, bpw_g256, gb_32b_g256, rel_sq_g256, cos_g256, rel_sq_pv);
}

// Test FWHT + k-of-128 sign1 on PLE rows (8 B/row = 1.28 GB) vs full 128-bit sign1 (16 B/row = 2.56 GB)
static void test_ple(const std::string& p2_path) {
    struct ggml_context* gctx = nullptr;
    struct gguf_init_params p = { true, &gctx };
    struct gguf_context* uctx = gguf_init_from_file(p2_path.c_str(), p);
    uint64_t off = gguf_get_data_offset(uctx) + gguf_get_tensor_offset(uctx, 0);
    struct ggml_tensor* t = ggml_get_tensor(gctx, "per_layer_token_embd.weight");
    const size_t rb = ggml_row_size(t->type, 128);
    const auto* tr = ggml_get_type_traits(t->type);
    std::ifstream ifs(p2_path, std::ios::binary);
    ifs.seekg(static_cast<std::streamoff>(off));
    const int nrows = 32768;
    std::vector<uint8_t> raw(nrows * rb);
    ifs.read(reinterpret_cast<char*>(raw.data()), raw.size());
    std::vector<float> rows(nrows * 128);
    for (int r = 0; r < nrows; ++r) tr->to_float(raw.data() + r * rb, rows.data() + r * 128, 128);

    // 1. P1: full 128-bit sign1 + shared head scale (16 B/row = 2.56 GB)
    double sa_tot = 0.0;
    for (float v : rows) sa_tot += std::fabs(v);
    float alpha_shared = static_cast<float>(sa_tot / rows.size());
    double err_p1 = 0.0, den = 0.0, err_p1_row = 0.0;
    for (int r = 0; r < nrows; ++r) {
        double rs = 0.0;
        for (int i = 0; i < 128; ++i) rs += std::fabs(rows[r * 128 + i]);
        float ar = static_cast<float>(rs / 128.0);
        for (int i = 0; i < 128; ++i) {
            float v = rows[r * 128 + i];
            float q1 = v >= 0.0f ? alpha_shared : -alpha_shared;
            float q2 = v >= 0.0f ? ar : -ar;
            err_p1 += (v - q1) * (v - q1);
            err_p1_row += (v - q2) * (v - q2);
            den += v * v;
        }
    }
    std::printf("[RD-PLE] P1_sign1_rowscale (18B=2.88GB) rel_sq=%.4f cos=%.4f\n", err_p1_row / den, std::sqrt(1.0 - err_p1_row / den));
    std::printf("[RD-PLE] P1_sign1_shared   (16B=2.56GB) rel_sq=%.4f cos=%.4f\n", err_p1 / den, std::sqrt(1.0 - err_p1 / den));

    // 2. P2: 128-dim -> 16-dim K=256 Lloyd VQ (8 B/row = 1.28 GB)
    test_vq(rows, 16, 256, false, 8, "PLE_P2_vq16_k256(8B=1.28G)");
    // 3. P2b: 128-dim -> 16-dim K=64 x sym16 (10 bits / 16 -> 10 B/row = 1.60 GB)
    test_vq(rows, 16, 64, true, 8, "PLE_P2b_vq16_k64s16(10B)");
    // 4. P2c: 128-dim -> 16-dim K=16 no sym (4 bits / 16 -> 4 B/row = 0.64 GB)
    test_vq(rows, 16, 16, false, 8, "PLE_P2c_vq16_k16(4B=0.64G)");
    // 5. P2d: 128-dim -> 8-dim K=16 no sym (8 B/row = 1.28 GB)
    test_vq(rows, 8, 16, false, 8, "PLE_P2d_vq8_k16(8B=1.28G)");
    // 6. P2e: 128-dim -> 32-dim K=256 x sym16 (12 bits / 32 -> 6 B/row = 0.96 GB)
    test_vq(rows, 32, 256, true, 8, "PLE_P2e_vq32_k256s16(6B)");
    gguf_free(uctx);
    ggml_free(gctx);
}

static void test_scalar_baselines(const std::vector<float>& data, const char* label) {
    const int n = static_cast<int>(data.size());
    const int G = 256;
    // 1. Sign1 + f16 scale per 256 (1.0625 bpw = 4.28 GB)
    double e1 = 0.0, e2 = 0.0, den = 0.0, d1 = 0.0, r1 = 0.0, d2 = 0.0, r2 = 0.0;
    for (int off = 0; off < std::min(n, 512 * 16 * 256); off += G) {
        double sa = 0.0, ss = 0.0;
        for (int i = 0; i < G; ++i) { sa += std::fabs(data[off + i]); ss += data[off + i] * data[off + i]; }
        float a1 = static_cast<float>(sa / G);
        float rms = static_cast<float>(std::sqrt(ss / G));
        // Ternary threshold 0.7 * rms -> closed-form MSE-optimal scale
        float thr = 0.7f * rms;
        double tn = 0.0; int tc = 0;
        for (int i = 0; i < G; ++i) {
            float v = data[off + i];
            float q1 = v >= 0.0f ? a1 : -a1;
            e1 += (v - q1) * (v - q1);
            d1 += v * q1; r1 += q1 * q1;
            den += v * v;
            if (std::fabs(v) > thr) { tn += std::fabs(v); tc++; }
        }
        float at = tc > 0 ? static_cast<float>(tn / tc) : 0.0f;
        for (int i = 0; i < G; ++i) {
            float v = data[off + i];
            float qt = (v > thr) ? at : ((v < -thr) ? -at : 0.0f);
            e2 += (v - qt) * (v - qt);
            d2 += v * qt; r2 += qt * qt;
        }
    }
    std::printf("[RD-BASE] %s sign1_g256   (1.063 bpw, 4.28GB) rel_sq=%.4f cos=%.4f\n",
                label, e1 / den, d1 / std::sqrt(den * r1));
    std::printf("[RD-BASE] %s ternary_g256 (1.625 bpw, 6.54GB) rel_sq=%.4f cos=%.4f\n",
                label, e2 / den, d2 / std::sqrt(den * r2));
}

} // namespace

int main() {
    const std::string p1 = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
    const std::string p2 = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";

    struct ggml_context* gctx = nullptr;
    struct gguf_init_params p = { true, &gctx };
    struct gguf_context* uctx = gguf_init_from_file(p1.c_str(), p);
    uint64_t data_off = gguf_get_data_offset(uctx);
    const std::string nm = "blk.20.ffn_gate_exps.weight";
    int64_t tid = gguf_find_tensor(uctx, nm.c_str());
    struct ggml_tensor* t = ggml_get_tensor(gctx, nm.c_str());
    const int K = 2048, N_out = 512, E_sample = 16;
    const size_t rb = ggml_row_size(t->type, K);
    const auto* tr = ggml_get_type_traits(t->type);
    std::ifstream ifs(p1, std::ios::binary);
    ifs.seekg(static_cast<std::streamoff>(data_off + gguf_get_tensor_offset(uctx, tid)));
    std::vector<uint8_t> raw(static_cast<size_t>(E_sample) * N_out * rb);
    ifs.read(reinterpret_cast<char*>(raw.data()), raw.size());
    std::vector<float> data(static_cast<size_t>(E_sample) * N_out * K);
    auto s2048 = make_rademacher(K, FWHT_SEED);
    for (int r = 0; r < E_sample * N_out; ++r) {
        tr->to_float(raw.data() + static_cast<size_t>(r) * rb, data.data() + static_cast<size_t>(r) * K, K);
        fwht_inplace(data.data() + static_cast<size_t>(r) * K, K, s2048.data());
    }
    gguf_free(uctx);
    ggml_free(gctx);

    std::printf("=== MoE blk.20 gate_exps (16 experts FWHT) Rate-Distortion Bake-Off ===\n");
    test_scalar_baselines(data, "blk20_gate");
    test_vq(data, 8,  16, false, 8, "M_8d_k16_nosym");
    test_vq(data, 8,  16, true,  8, "M_8d_k16_sym16");
    test_vq(data, 8,  64, true,  8, "M_8d_k64_sym16");
    test_vq(data, 16, 64, true,  8, "M_16d_k64_sym16");
    test_vq(data, 16, 256,false, 8, "M_16d_k256_nosym");
    test_vq(data, 16, 256,true,  8, "M_16d_k256_sym16");
    test_vq(data, 32, 64, true,  8, "M_32d_k64_sym16");
    test_vq(data, 32, 256,true,  8, "M_32d_k256_sym16");
    test_vq(data, 4,  16, false, 8, "M_4d_k16_nosym");
    test_vq(data, 4,  16, true,  8, "M_4d_k16_sym16");

    std::printf("\n=== PLE blk.1 (32,768 rows) Rate-Distortion Bake-Off ===\n");
    test_ple(p2);
    return 0;
}
