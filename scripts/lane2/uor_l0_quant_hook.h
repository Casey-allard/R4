#pragma once
// Stage L0 env-gated tensor quantization hook (100% no-op unless UOR_L0_MOE_QUANT,
// UOR_L0_PLE_QUANT, or UOR_L0_TRUNK_QUANT is set). Pure C++17 — ZERO Python.

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace uor_l0 {

static inline uint64_t splitmix64(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline std::vector<float> make_rademacher(int n, uint64_t seed) {
    std::vector<float> s(n);
    uint64_t st = seed;
    for (int i = 0; i < n; ++i) s[i] = (splitmix64(st) & 1ULL) ? 1.0f : -1.0f;
    return s;
}

static inline void fwht_inplace(float* x, int n, const float* s) {
    for (int i = 0; i < n; ++i) x[i] *= s[i];
    for (int len = 1; len < n; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < n; i += step) {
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

static inline void ifwht_inplace(float* x, int n, const float* s) {
    for (int len = 1; len < n; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] = x[i] * inv * s[i];
}

static inline void quant_sign1_g128(float* w, int64_t n) {
    for (int64_t g = 0; g < n; g += 128) {
        int64_t end = std::min<int64_t>(n, g + 128);
        double sa = 0.0;
        for (int64_t i = g; i < end; ++i) sa += std::fabs(w[i]);
        float alpha = (float)(sa / (end - g));
        for (int64_t i = g; i < end; ++i) w[i] = (w[i] >= 0.0f) ? alpha : -alpha;
    }
}

static inline void quant_ternary_g(float* w, int64_t n, int grp) {
    for (int64_t g = 0; g < n; g += grp) {
        int64_t end = std::min<int64_t>(n, g + grp);
        double sa = 0.0;
        for (int64_t i = g; i < end; ++i) sa += std::fabs(w[i]);
        float thr = 0.7f * (float)(sa / (end - g));
        double ss = 0.0; int cs = 0;
        for (int64_t i = g; i < end; ++i) {
            if (std::fabs(w[i]) > thr) { ss += std::fabs(w[i]); ++cs; }
        }
        float alpha = (cs > 0) ? (float)(ss / cs) : 0.0f;
        for (int64_t i = g; i < end; ++i) {
            float v = w[i];
            w[i] = (v > thr) ? alpha : ((v < -thr) ? -alpha : 0.0f);
        }
    }
}

static inline void quant_intn_g(float* w, int64_t n, int bits, int grp) {
    const int qmax = (1 << (bits - 1)) - 1;
    for (int64_t g = 0; g < n; g += grp) {
        int64_t end = std::min<int64_t>(n, g + grp);
        float mx = 0.0f;
        for (int64_t i = g; i < end; ++i) mx = std::max(mx, std::fabs(w[i]));
        float s = mx > 1e-12f ? mx / (float)qmax : 0.0f;
        float inv = s > 0.0f ? 1.0f / s : 0.0f;
        for (int64_t i = g; i < end; ++i) {
            int q = std::max(-qmax, std::min(qmax, (int)std::nearbyintf(w[i] * inv)));
            w[i] = q * s;
        }
    }
}

static const uint8_t B4_PERM[24][4] = {
    {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
    {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
    {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
    {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0},
};

static inline void quant_tile4_b4_matrix(float* W, int n_in, int n_out, uint64_t seed) {
    const int K = 32;
    const int n_trow = n_out / 4;
    const int n_tcol = n_in / 4;
    const int total_tiles = n_trow * n_tcol;
    std::array<std::array<float, 16>, K> cb;
    uint64_t rng = seed;
    for (int k = 0; k < K; ++k) {
        int ti = (int)(splitmix64(rng) % (uint64_t)total_tiles);
        int tr = ti / n_tcol, tc = ti % n_tcol;
        float nrm = 0.0f;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                float v = W[(tr * 4 + r) * n_in + (tc * 4 + c)];
                cb[k][r * 4 + c] = v; nrm += v * v;
            }
        float inv = nrm > 1e-12f ? 1.0f / std::sqrt(nrm) : 0.0f;
        for (int j = 0; j < 16; ++j) cb[k][j] *= inv;
    }
    auto match = [&](const float t[16], int& bk, int& bp, int& bsm, float& bd) {
        bk = 0; bp = 0; bsm = 0; bd = -1.0f;
        for (int k = 0; k < K; ++k) {
            const float* c = cb[k].data();
            float M[4][4];
            for (int j = 0; j < 4; ++j)
                for (int l = 0; l < 4; ++l)
                    M[j][l] = t[j]*c[l] + t[4+j]*c[4+l] + t[8+j]*c[8+l] + t[12+j]*c[12+l];
            for (int p = 0; p < 24; ++p) {
                const uint8_t* pr = B4_PERM[p];
                float d = std::fabs(M[0][pr[0]]) + std::fabs(M[1][pr[1]]) + std::fabs(M[2][pr[2]]) + std::fabs(M[3][pr[3]]);
                if (d > bd) {
                    bd = d; bk = k; bp = p;
                    int sm = 0;
                    for (int j = 0; j < 4; ++j) if (M[j][pr[j]] < 0.0f) sm |= (1 << j);
                    bsm = sm;
                }
            }
        }
    };
    const int ns = std::min(1024, total_tiles);
    for (int it = 0; it < 3; ++it) {
        std::array<std::array<double, 16>, K> acc{};
        std::array<int, K> cnt{};
        for (int si = 0; si < ns; ++si) {
            int ti = (int)((uint64_t)si * (uint64_t)total_tiles / (uint64_t)ns);
            int tr = ti / n_tcol, tc = ti % n_tcol;
            float t[16];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) t[r * 4 + c] = W[(tr * 4 + r) * n_in + (tc * 4 + c)];
            int bk, bp, bsm; float bd;
            match(t, bk, bp, bsm, bd);
            if (bd <= 1e-12f) continue;
            const uint8_t* pr = B4_PERM[bp];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    acc[bk][r * 4 + pr[c]] += (double)(((bsm & (1 << c)) ? -1.0f : 1.0f) * t[r * 4 + c]);
            cnt[bk]++;
        }
        for (int k = 0; k < K; ++k) {
            if (!cnt[k]) continue;
            double n2 = 0.0;
            for (int j = 0; j < 16; ++j) n2 += acc[k][j] * acc[k][j];
            if (n2 < 1e-18) continue;
            double inv = 1.0 / std::sqrt(n2);
            for (int j = 0; j < 16; ++j) cb[k][j] = (float)(acc[k][j] * inv);
        }
    }
    for (int tr = 0; tr < n_trow; ++tr) {
        for (int g = 0; g < n_tcol; g += 16) {
            int gend = std::min(n_tcol, g + 16);
            int bk[16], bp[16], bsm[16]; float bd[16]; float mx = 0.0f;
            for (int bi = 0; bi < gend - g; ++bi) {
                int tc = g + bi; float t[16];
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c) t[r * 4 + c] = W[(tr * 4 + r) * n_in + (tc * 4 + c)];
                match(t, bk[bi], bp[bi], bsm[bi], bd[bi]);
                if (bd[bi] > mx) mx = bd[bi];
            }
            float bgs = mx / 7.0f; double berr = 1e30;
            if (mx > 1e-12f) {
                for (int ci = 0; ci < 6; ++ci) {
                    float gs = (mx / 7.0f) * (1.0f + 0.08f * (float)ci);
                    double err = 0.0;
                    for (int bi = 0; bi < gend - g; ++bi) {
                        int q = std::max(0, std::min(7, (int)std::nearbyintf(bd[bi] / gs)));
                        float d = bd[bi] - q * gs; err += (double)d * d;
                    }
                    if (err < berr) { berr = err; bgs = gs; }
                }
            }
            for (int bi = 0; bi < gend - g; ++bi) {
                int tc = g + bi;
                int q = (bgs > 1e-12f) ? std::max(0, std::min(7, (int)std::nearbyintf(bd[bi] / bgs))) : 0;
                float gain = q * bgs;
                const uint8_t* pr = B4_PERM[bp[bi]];
                const float* cv = cb[bk[bi]].data();
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        W[(tr * 4 + r) * n_in + (tc * 4 + c)] = gain * ((bsm[bi] & (1 << c)) ? -1.0f : 1.0f) * cv[r * 4 + pr[c]];
            }
        }
    }
}

static inline bool is_pow2_ge256(int64_t n) {
    return n >= 256 && (n & (n - 1)) == 0;
}

static inline bool is_trunk_target(const std::string& name) {
    if (name == "output.weight") return true;
    if (name.rfind("blk.", 0) != 0 || name.rfind("blk.40.", 0) == 0) return false;
    static const char* kSuffixes[] = {
        ".attn_qkv_gate.weight",
        ".ssm_out.weight",
        ".ssm_beta_alpha.weight",
        ".attn_q.weight",
        ".attn_k.weight",
        ".attn_v.weight",
        ".attn_output.weight",
        ".ffn_gate_shexp.weight",
        ".ffn_up_shexp.weight",
        ".ffn_down_shexp.weight",
        ".hc_attn_down_inject.weight",
        ".hc_attn_up.weight",
        ".hc_ffn_down_inject.weight",
        ".hc_ffn_up.weight",
        ".ple_key.weight",
        ".ple_value.weight",
    };
    for (const char* s : kSuffixes) {
        if (name.size() >= std::strlen(s) && name.compare(name.size() - std::strlen(s), std::strlen(s), s) == 0) return true;
    }
    return false;
}

static inline void apply_quant_overrides_on_ctx(struct ggml_context* ctx) {
    const char* moe_env   = std::getenv("UOR_L0_MOE_QUANT");
    const char* ple_env   = std::getenv("UOR_L0_PLE_QUANT");
    const char* trunk_env = std::getenv("UOR_L0_TRUNK_QUANT");
    if (!moe_env && !ple_env && !trunk_env) return;
    const bool use_fwht = std::getenv("UOR_L0_NO_FWHT") == nullptr;
    const std::string moe_mode   = moe_env   ? moe_env   : "";
    const std::string ple_mode   = ple_env   ? ple_env   : "";
    const std::string trunk_mode = trunk_env ? trunk_env : "";

    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> s256  = make_rademacher(256,  0x5157454E34510100ULL);
    std::vector<float> s512  = make_rademacher(512,  0x5157454E34512048ULL);
    std::vector<float> s2048 = make_rademacher(2048, 0x5157454E34512048ULL);
    std::vector<float> s4096 = make_rademacher(4096, 0x5157454E34511000ULL);
    std::vector<float> s8192 = make_rademacher(8192, 0x5157454E34512000ULL);
    auto get_signs = [&](int64_t n) -> const float* {
        if (n == 256)  return s256.data();
        if (n == 512)  return s512.data();
        if (n == 2048) return s2048.data();
        if (n == 4096) return s4096.data();
        if (n == 8192) return s8192.data();
        return nullptr;
    };

    int n_moe_mod = 0, n_ple_mod = 0, n_trunk_mod = 0;
    double tot_moe_rel = 0.0, tot_trunk_rel = 0.0;

    for (struct ggml_tensor* t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        const std::string name = t->name;
        const bool is_ple   = (!ple_mode.empty()   && name == "per_layer_token_embd.weight");
        const bool is_moe   = (!moe_mode.empty()   &&
            name.rfind("blk.", 0) == 0 && name.rfind("blk.40.", 0) != 0 &&
            (name.find("ffn_gate_exps.weight") != std::string::npos ||
             name.find("ffn_up_exps.weight")   != std::string::npos ||
             name.find("ffn_down_exps.weight") != std::string::npos));
        const bool is_trunk = (!trunk_mode.empty() && is_trunk_target(name));
        if (!is_ple && !is_moe && !is_trunk) continue;

        const auto* tr = ggml_get_type_traits(t->type);
        if (!tr || !tr->to_float || ggml_is_quantized(t->type) == false) {
            if (is_trunk && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16)) {
                // Skip tiny F32/BF16 if any
            }
            continue;
        }
        const int64_t n_in = t->ne[0];
        const int64_t n_out = t->ne[1];
        const int64_t n_exp = (t->ne[2] > 0) ? t->ne[2] : 1;
        const size_t row_bytes = ggml_row_size(t->type, n_in);
        const size_t exp_bytes = row_bytes * (size_t)n_out;

        if (is_ple) {
            const int64_t chunk_rows = 65536;
            const int64_t n_chunks = (n_out + chunk_rows - 1) / chunk_rows;
            std::atomic<int64_t> next_c{0};
            auto ple_worker = [&]() {
                for (int64_t ci; (ci = next_c.fetch_add(1)) < n_chunks; ) {
                    int64_t r0 = ci * chunk_rows;
                    int64_t nr = std::min<int64_t>(chunk_rows, n_out - r0);
                    std::vector<uint8_t> raw((size_t)nr * row_bytes);
                    std::vector<float> wf((size_t)nr * (size_t)n_in);
                    std::memcpy(raw.data(), (const uint8_t*)t->data + (size_t)r0 * row_bytes, raw.size());
                    tr->to_float(raw.data(), wf.data(), nr * n_in);
                    if (ple_mode == "sign1") quant_sign1_g128(wf.data(), nr * n_in);
                    else if (ple_mode == "ternary") quant_ternary_g(wf.data(), nr * n_in, 128);
                    else if (ple_mode == "int2") quant_intn_g(wf.data(), nr * n_in, 2, 64);
                    else if (ple_mode == "int3") quant_intn_g(wf.data(), nr * n_in, 3, 64);
                    ggml_quantize_chunk(t->type, wf.data(), raw.data(), 0, nr, n_in, nullptr);
                    std::memcpy((uint8_t*)t->data + (size_t)r0 * row_bytes, raw.data(), raw.size());
                }
            };
            std::vector<std::thread> ths;
            for (int ti = 0; ti < 16; ++ti) ths.emplace_back(ple_worker);
            for (auto& th : ths) th.join();
            ++n_ple_mod;
            continue;
        }

        const std::string& mode = is_moe ? moe_mode : trunk_mode;
        std::vector<uint8_t> buf(exp_bytes * (size_t)n_exp);
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        const float* s_in = (use_fwht && is_pow2_ge256(n_in)) ? get_signs(n_in) : nullptr;
        double tens_diff = 0.0, tens_norm = 0.0;

        if (is_moe) {
            std::atomic<int64_t> next_e{0};
            std::vector<double> ldiff(16, 0.0), lnorm(16, 0.0);
            auto moe_worker = [&](int tid) {
                for (int64_t e; (e = next_e.fetch_add(1)) < n_exp; ) {
                    uint8_t* ep = buf.data() + (size_t)e * exp_bytes;
                    std::vector<float> orig((size_t)(n_in * n_out));
                    tr->to_float(ep, orig.data(), n_in * n_out);
                    std::vector<float> wf = orig;
                    if (mode != "iq4_rt") {
                        if (s_in) for (int64_t r = 0; r < n_out; ++r) fwht_inplace(wf.data() + r * n_in, (int)n_in, s_in);
                        if (mode == "ternary") quant_ternary_g(wf.data(), n_in * n_out, 256);
                        else if (mode == "int2") quant_intn_g(wf.data(), n_in * n_out, 2, 64);
                        else if (mode == "int3") quant_intn_g(wf.data(), n_in * n_out, 3, 64);
                        else if (mode == "int4") quant_intn_g(wf.data(), n_in * n_out, 4, 64);
                        else if (mode == "tile4") quant_tile4_b4_matrix(wf.data(), (int)n_in, (int)n_out, 0x54494C4534ULL ^ (uint64_t)e);
                        if (s_in) for (int64_t r = 0; r < n_out; ++r) ifwht_inplace(wf.data() + r * n_in, (int)n_in, s_in);
                    }
                    for (int64_t i = 0; i < n_in * n_out; ++i) {
                        double d = (double)orig[i] - (double)wf[i];
                        ldiff[tid] += d * d; lnorm[tid] += (double)orig[i] * orig[i];
                    }
                    ggml_quantize_chunk(t->type, wf.data(), ep, 0, n_out, n_in, nullptr);
                }
            };
            std::vector<std::thread> ths;
            for (int ti = 0; ti < 16; ++ti) ths.emplace_back(moe_worker, ti);
            for (auto& th : ths) th.join();
            for (int ti = 0; ti < 16; ++ti) { tens_diff += ldiff[ti]; tens_norm += lnorm[ti]; }
            tot_moe_rel += tens_diff / std::max(1e-30, tens_norm);
            ++n_moe_mod;
        } else {
            // Trunk 2D matrix: chunk rows across 16 threads
            const int64_t chunk_rows = std::max<int64_t>(16, (n_out + 15) / 16);
            const int64_t n_chunks = (n_out + chunk_rows - 1) / chunk_rows;
            std::atomic<int64_t> next_c{0};
            std::vector<double> ldiff(16, 0.0), lnorm(16, 0.0);
            auto t_worker = [&](int tid) {
                for (int64_t ci; (ci = next_c.fetch_add(1)) < n_chunks; ) {
                    int64_t r0 = ci * chunk_rows;
                    int64_t nr = std::min<int64_t>(chunk_rows, n_out - r0);
                    uint8_t* rp = buf.data() + (size_t)r0 * row_bytes;
                    std::vector<float> orig((size_t)(nr * n_in));
                    tr->to_float(rp, orig.data(), nr * n_in);
                    std::vector<float> wf = orig;
                    if (s_in) for (int64_t r = 0; r < nr; ++r) fwht_inplace(wf.data() + r * n_in, (int)n_in, s_in);
                    if (mode == "ternary") quant_ternary_g(wf.data(), nr * n_in, 256);
                    else if (mode == "int3") quant_intn_g(wf.data(), nr * n_in, 3, 64);
                    else if (mode == "int4") quant_intn_g(wf.data(), nr * n_in, 4, 64);
                    if (s_in) for (int64_t r = 0; r < nr; ++r) ifwht_inplace(wf.data() + r * n_in, (int)n_in, s_in);
                    for (int64_t i = 0; i < nr * n_in; ++i) {
                        double d = (double)orig[i] - (double)wf[i];
                        ldiff[tid] += d * d; lnorm[tid] += (double)orig[i] * orig[i];
                    }
                    ggml_quantize_chunk(t->type, wf.data(), rp, 0, nr, n_in, nullptr);
                }
            };
            std::vector<std::thread> ths;
            for (int ti = 0; ti < 16; ++ti) ths.emplace_back(t_worker, ti);
            for (auto& th : ths) th.join();
            for (int ti = 0; ti < 16; ++ti) { tens_diff += ldiff[ti]; tens_norm += lnorm[ti]; }
            tot_trunk_rel += tens_diff / std::max(1e-30, tens_norm);
            ++n_trunk_mod;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (n_moe_mod > 0 || n_ple_mod > 0 || n_trunk_mod > 0) {
        std::fprintf(stderr, "[UOR-L0] DONE moe=%d(%s,rel=%.4f) trunk=%d(%s,rel=%.4f) ple=%d(%s) fwht=%d in %.2fs\n",
            n_moe_mod, moe_mode.c_str(), n_moe_mod ? tot_moe_rel / n_moe_mod : 0.0,
            n_trunk_mod, trunk_mode.c_str(), n_trunk_mod ? tot_trunk_rel / n_trunk_mod : 0.0,
            n_ple_mod, ple_mode.c_str(), (int)use_fwht, dt);
    }
}

} // namespace uor_l0
