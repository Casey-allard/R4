// Phase 6B-2a: Direct Geometric Transplant Bundle Extractor (Qwen4-35B-A3B -> R4 d=2048).
//
// Reads Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf tensor-by-tensor directly from disk
// (~2 GB peak host RAM), dequantizes ALL 7 GGML types (F32, BF16, Q8_0, Q4_K, Q5_K, Q6_K,
// IQ4_XS) via libggml's exact ggml_get_type_traits(type)->to_float, applies the deterministic
// global orthogonal Walsh-Hadamard frame Q = (1/sqrt(2048)) * H_2048 * diag(s), verifies
// Q6_K logits cos >= 0.99995 and exact R4 Z/256Z integer readout agreement >= 42.0%, and
// writes a contiguous f32 transplant bundle for uor-r4-cuda-train --init-qwen4-bundle.
//
// Build on wick:
//   LLAMA=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   g++ -O3 -march=native -std=c++17 -fopenmp \
//     -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
//     qwen4_extract_fwht_bundle.cpp \
//     -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" \
//     -lggml -lggml-base -o /mnt/nvme2tb/claude/uor-native/tools/qwen4_extract_fwht_bundle

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace {

constexpr int D = 2048;
constexpr int V_TOTAL = 32768;
constexpr int V_PREFIX = 32764;
constexpr int N_MACRO = 10;
constexpr int S_INTER = 512;
constexpr int QK_DIM = 512;
constexpr int MOE_SRC = 256;
constexpr int MOE_DST = 240;
constexpr int MOE_INTER_SRC = 512;
constexpr int MOE_INTER_DST = 64;
constexpr uint64_t FWHT_SEED = 0x5157454E34512048ULL;

inline uint64_t splitmix64(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void make_rademacher_signs(float s[D], uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < D; ++i) {
        s[i] = (splitmix64(st) & 1ULL) ? 1.0f : -1.0f;
    }
}

// Forward orthogonal Walsh-Hadamard transform: y = Q x = (1 / sqrt(D)) * H_D * diag(s) * x
// Note: D must be a power of 2 (2048 = 2^11).
inline void fwht_q_inplace(float* x, const float s[D]) {
    for (int i = 0; i < D; ++i) {
        x[i] *= s[i];
    }
    for (int len = 1; len < D; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < D; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    for (int i = 0; i < D; ++i) {
        x[i] *= inv_sqrt_d;
    }
}

// Transpose Q^T y = diag(s) * (1 / sqrt(D)) * H_D * y
inline void fwht_qt_inplace(float* x, const float s[D]) {
    for (int len = 1; len < D; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < D; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    for (int i = 0; i < D; ++i) {
        x[i] = x[i] * inv_sqrt_d * s[i];
    }
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    ggml_type type = GGML_TYPE_COUNT;
    uint64_t offset = 0;
};

struct GgufReader {
    std::string path;
    std::ifstream f;
    uint64_t data_start = 0;
    std::unordered_map<std::string, TensorInfo> tensors;

    explicit GgufReader(const std::string& p) : path(p), f(p, std::ios::binary) {
        if (!f) throw std::runtime_error("Cannot open GGUF: " + p);
        char magic[4] = {};
        f.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Bad GGUF magic");
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        f.read(reinterpret_cast<char*>(&ver), 4);
        f.read(reinterpret_cast<char*>(&n_tensors), 8);
        f.read(reinterpret_cast<char*>(&n_kv), 8);

        auto rstr = [&]() -> std::string {
            uint64_t n = 0;
            f.read(reinterpret_cast<char*>(&n), 8);
            std::string s(n, '\0');
            if (n > 0) f.read(&s[0], static_cast<std::streamsize>(n));
            return s;
        };
        auto skip_val = [&](auto&& self, uint32_t t) -> void {
            switch (t) {
                case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
                case 2: case 3: f.seekg(2, std::ios::cur); break;
                case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
                case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
                case 8: (void)rstr(); break;
                case 9: {
                    uint32_t et = 0;
                    uint64_t cnt = 0;
                    f.read(reinterpret_cast<char*>(&et), 4);
                    f.read(reinterpret_cast<char*>(&cnt), 8);
                    size_t esz = 0;
                    if (et == 0 || et == 1 || et == 7) esz = 1;
                    else if (et == 2 || et == 3) esz = 2;
                    else if (et == 4 || et == 5 || et == 6) esz = 4;
                    else if (et == 10 || et == 11 || et == 12) esz = 8;
                    if (esz > 0) {
                        f.seekg(static_cast<std::streamoff>(cnt * esz), std::ios::cur);
                    } else {
                        for (uint64_t i = 0; i < cnt; ++i) self(self, et);
                    }
                    break;
                }
                default:
                    throw std::runtime_error("Unknown GGUF KV type: " + std::to_string(t));
            }
        };

        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rstr();
            uint32_t vt = 0;
            f.read(reinterpret_cast<char*>(&vt), 4);
            if (k == "general.alignment" && vt == 4) {
                uint32_t a = 32;
                f.read(reinterpret_cast<char*>(&a), 4);
                align = a;
            } else {
                skip_val(skip_val, vt);
            }
        }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = rstr();
            uint32_t nd = 0;
            f.read(reinterpret_cast<char*>(&nd), 4);
            ti.dims.resize(nd);
            f.read(reinterpret_cast<char*>(ti.dims.data()), static_cast<std::streamsize>(nd * 8));
            uint32_t ttype = 0;
            f.read(reinterpret_cast<char*>(&ttype), 4);
            f.read(reinterpret_cast<char*>(&ti.offset), 8);
            ti.type = static_cast<ggml_type>(ttype);
            tensors[ti.name] = ti;
        }
        const uint64_t cur = static_cast<uint64_t>(f.tellg());
        data_start = ((cur + align - 1) / align) * align;
    }

    const TensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    // Dequantizes full tensor or first `take_outer` slices of the outermost dim into f32.
    std::vector<float> read_f32(const std::string& name, uint64_t take_outer = 0) {
        const TensorInfo& ti = get(name);
        const auto* traits = ggml_get_type_traits(ti.type);
        if (!traits) throw std::runtime_error("No type traits for " + name);
        uint64_t total_elems = 1;
        for (size_t i = 0; i + 1 < ti.dims.size(); ++i) total_elems *= ti.dims[i];
        const uint64_t outer = (take_outer > 0 && take_outer < ti.dims.back()) ? take_outer : ti.dims.back();
        const uint64_t n_elems = total_elems * outer;

        const size_t blk_sz = static_cast<size_t>(traits->blck_size);
        const size_t type_sz = traits->type_size;
        if (n_elems % blk_sz != 0) throw std::runtime_error("Unaligned block size for " + name);
        const uint64_t n_bytes = (n_elems / blk_sz) * type_sz;

        std::vector<uint8_t> raw(n_bytes);
        f.seekg(static_cast<std::streamoff>(data_start + ti.offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n_bytes));
        if (!f) throw std::runtime_error("Short read on tensor: " + name);

        std::vector<float> out(n_elems);
        if (ti.type == GGML_TYPE_F32) {
            std::memcpy(out.data(), raw.data(), n_bytes);
        } else if (traits->to_float != nullptr) {
            const int64_t chunk_elems = static_cast<int64_t>(total_elems);
            const size_t chunk_bytes = (total_elems / blk_sz) * type_sz;
            #pragma omp parallel for schedule(static)
            for (int64_t oi = 0; oi < static_cast<int64_t>(outer); ++oi) {
                traits->to_float(raw.data() + static_cast<size_t>(oi) * chunk_bytes,
                                 out.data() + static_cast<size_t>(oi) * total_elems,
                                 chunk_elems);
            }
        } else {
            throw std::runtime_error("No to_float converter for type " + std::to_string(ti.type) + " on " + name);
        }
        return out;
    }
};

void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write: " + path);
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    if (!out) throw std::runtime_error("Write failed: " + path);
}

std::vector<float> read_bin_f32(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open: " + path);
    const std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<float> v(static_cast<size_t>(sz) / sizeof(float));
    in.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

template <typename T>
std::vector<T> read_bin_t(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open: " + path);
    const std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<T> v(static_cast<size_t>(sz) / sizeof(T));
    in.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

double vector_rms(const std::vector<float>& v) {
    double s2 = 0.0;
    for (float x : v) s2 += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(s2 / std::max<size_t>(v.size(), 1));
}

void fill_special_rows(std::vector<float>& mat, int start_row, int end_row, int cols, double target_rms, uint64_t seed) {
    uint64_t st = seed;
    for (int r = start_row; r < end_row; ++r) {
        double s2 = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double u = (static_cast<double>(splitmix64(st) & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL)) * 2.0 - 1.0;
            mat[static_cast<size_t>(r) * cols + c] = static_cast<float>(u);
            s2 += u * u;
        }
        const float sc = static_cast<float>(target_rms / std::sqrt(s2 / cols + 1e-12));
        for (int c = 0; c < cols; ++c) {
            mat[static_cast<size_t>(r) * cols + c] *= sc;
        }
    }
}

void apply_fwht_rows(std::vector<float>& mat, int rows, const float s[D]) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        fwht_q_inplace(mat.data() + static_cast<size_t>(r) * D, s);
    }
}

// Matrix stored as [rows=D, cols=C] row-major; apply Q along the D (column) axis for each c in 0..C.
void apply_fwht_cols_d(std::vector<float>& mat, int cols, const float s[D]) {
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < cols; ++c) {
        float tmp[D];
        for (int r = 0; r < D; ++r) tmp[r] = mat[static_cast<size_t>(r) * cols + c];
        fwht_q_inplace(tmp, s);
        for (int r = 0; r < D; ++r) mat[static_cast<size_t>(r) * cols + c] = tmp[r];
    }
}

struct ReadoutCheckResult {
    double q6k_cos = 0.0;
    double q6k_max_diff = 0.0;
    double sigma_h = 0.0;
    double z256_agree_pct = 0.0;
    double z256_tgt_pct = 0.0;
    double z256_nll32k = 0.0;
    int sc_min = 0, sc_p50 = 0, sc_p95 = 0, sc_max = 0, sc_clipped = 0;
};

ReadoutCheckResult verify_fwht_and_z256_readout(
    const std::vector<float>& W_raw, // [V_PREFIX, D]
    const std::vector<float>& W_rot, // [V_PREFIX, D] (FWHT-rotated)
    const std::string& hidden_prefix,
    const float s[D]
) {
    auto meta = read_bin_t<int32_t>(hidden_prefix + ".meta.i32");
    const int N = meta[0];
    if (meta[1] != D) throw std::runtime_error("Hidden D != 2048");
    auto H = read_bin_f32(hidden_prefix + ".h.f32");
    auto tgts = read_bin_t<uint32_t>(hidden_prefix + ".tgts.u32");
    auto fp_ref = read_bin_f32(hidden_prefix + ".logits32k.f32");

    ReadoutCheckResult res;
    // 1. Q6_K dequant vs llama.cpp FP32 logits
    double dot = 0.0, n_a = 0.0, n_b = 0.0, max_d = 0.0;
    std::vector<int> ref_top1(N, 0);
    #pragma omp parallel for reduction(+:dot,n_a,n_b) reduction(max:max_d) schedule(static)
    for (int i = 0; i < N; ++i) {
        const float* hi = H.data() + static_cast<size_t>(i) * D;
        const float* refi = fp_ref.data() + static_cast<size_t>(i) * V_PREFIX;
        int best_v = 0;
        float best_l = -1e30f;
        for (int v = 0; v < V_PREFIX; ++v) {
            const float* wv = W_raw.data() + static_cast<size_t>(v) * D;
            float acc = 0.0f;
            for (int c = 0; c < D; ++c) acc += hi[c] * wv[c];
            const float rf = refi[v];
            dot += static_cast<double>(acc) * static_cast<double>(rf);
            n_a += static_cast<double>(acc) * static_cast<double>(acc);
            n_b += static_cast<double>(rf) * static_cast<double>(rf);
            max_d = std::max(max_d, static_cast<double>(std::fabs(acc - rf)));
            if (rf > best_l) {
                best_l = rf;
                best_v = v;
            }
        }
        ref_top1[i] = best_v;
    }
    res.q6k_cos = dot / (std::sqrt(n_a * n_b) + 1e-12);
    res.q6k_max_diff = max_d;
    res.sigma_h = vector_rms(H);

    // 2. Quantize W_rot with exact R4 formula (row_scale_q15 = clamp(round((8192/3)*sigma_h*ls_scale), 1, 384))
    std::vector<int8_t> Wq(static_cast<size_t>(V_PREFIX) * D, 0);
    std::vector<int32_t> row_sc(V_PREFIX, 1);
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < V_PREFIX; ++v) {
        const float* wv = W_rot.data() + static_cast<size_t>(v) * D;
        double am_sum = 0.0;
        for (int c = 0; c < D; ++c) am_sum += std::fabs(static_cast<double>(wv[c]));
        const float am = static_cast<float>(std::max(am_sum / D, 1e-8));
        const float thr = 0.5f * am;
        double num = 0.0, den = 0.0;
        int8_t* qv = Wq.data() + static_cast<size_t>(v) * D;
        for (int c = 0; c < D; ++c) {
            int8_t q = 0;
            if (wv[c] > thr) q = 1;
            else if (wv[c] < -thr) q = -1;
            qv[c] = q;
            num += static_cast<double>(wv[c]) * static_cast<double>(q);
            den += static_cast<double>(q) * static_cast<double>(q);
        }
        const double ls = std::max(num / std::max(den, 1.0), 1e-8);
        const int sc_raw = static_cast<int>(std::llround((8192.0 / 3.0) * res.sigma_h * ls));
        row_sc[v] = std::max(1, std::min(384, sc_raw));
    }
    std::vector<int32_t> sc_sorted = row_sc;
    std::sort(sc_sorted.begin(), sc_sorted.end());
    res.sc_min = sc_sorted.front();
    res.sc_p50 = sc_sorted[V_PREFIX / 2];
    res.sc_p95 = sc_sorted[(V_PREFIX * 95) / 100];
    res.sc_max = sc_sorted.back();
    res.sc_clipped = static_cast<int>(std::count(row_sc.begin(), row_sc.end(), 384));

    // 3. Rotate H -> Q*H and pack_rms_int4 (exact R4 integer formula!)
    std::vector<int8_t> Hq(static_cast<size_t>(N) * D, 0);
    for (int i = 0; i < N; ++i) {
        float tmp[D];
        std::memcpy(tmp, H.data() + static_cast<size_t>(i) * D, sizeof(tmp));
        fwht_q_inplace(tmp, s);
        double mean = 0.0;
        for (int c = 0; c < D; ++c) mean += tmp[c];
        mean /= D;
        double var = 0.0;
        for (int c = 0; c < D; ++c) {
            const double dc = tmp[c] - mean;
            var += dc * dc;
        }
        const double rms = std::max(std::sqrt(var / D + 1e-8), 1e-8);
        int8_t* hqi = Hq.data() + static_cast<size_t>(i) * D;
        for (int c = 0; c < D; ++c) {
            double xn = (tmp[c] - mean) * (256.0 / rms);
            if (xn > 2047.0) xn = 2047.0;
            if (xn < -2048.0) xn = -2048.0;
            int mag = static_cast<int>(std::floor((std::fabs(xn) * 3.0 + 128.0) / 256.0));
            if (mag > 7) mag = 7;
            hqi[c] = static_cast<int8_t>((xn >= 0.0) ? mag : -mag);
        }
    }

    // 4. Exact integer dot product: logit_i32 = (raw * row_scale_q15) >> 8, logit_f = logit_i32 / 32.0
    int agree = 0, tgt_hit = 0;
    double nll_sum = 0.0;
    #pragma omp parallel for reduction(+:agree,tgt_hit,nll_sum) schedule(static)
    for (int i = 0; i < N; ++i) {
        const int8_t* hqi = Hq.data() + static_cast<size_t>(i) * D;
        std::vector<float> logits(V_PREFIX);
        int best_v = 0;
        int32_t best_li = std::numeric_limits<int32_t>::min();
        float max_lf = -1e30f;
        for (int v = 0; v < V_PREFIX; ++v) {
            const int8_t* qv = Wq.data() + static_cast<size_t>(v) * D;
            int32_t raw = 0;
            for (int c = 0; c < D; ++c) raw += static_cast<int32_t>(hqi[c]) * static_cast<int32_t>(qv[c]);
            const int32_t li = static_cast<int32_t>((static_cast<int64_t>(raw) * static_cast<int64_t>(row_sc[v])) >> 8);
            const float lf = static_cast<float>(li) * (1.0f / 32.0f);
            logits[v] = lf;
            if (li > best_li || (li == best_li && v < best_v)) {
                best_li = li;
                best_v = v;
            }
            if (lf > max_lf) max_lf = lf;
        }
        double sum_e = 0.0;
        for (int v = 0; v < V_PREFIX; ++v) sum_e += std::exp(static_cast<double>(logits[v] - max_lf));
        const double l_tgt = static_cast<double>(logits[tgts[i]] - max_lf);
        nll_sum += -(l_tgt - std::log(sum_e));
        if (best_v == ref_top1[i]) agree += 1;
        if (best_v == static_cast<int>(tgts[i])) tgt_hit += 1;
    }
    res.z256_agree_pct = 100.0 * agree / N;
    res.z256_tgt_pct = 100.0 * tgt_hit / N;
    res.z256_nll32k = nll_sum / N;
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string gguf_path = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
    std::string hidden_prefix = "/mnt/nvme2tb/claude/uor-native/runs/p6a-d2048-foundation/q4_hidden";
    std::string out_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b2a-transplant/qwen4_fwht_bundle";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--gguf") gguf_path = argv[i + 1];
        else if (a == "--hidden-prefix") hidden_prefix = argv[i + 1];
        else if (a == "--out-dir") out_dir = argv[i + 1];
        else throw std::runtime_error("Unknown arg: " + a);
    }

    mkdir(out_dir.c_str(), 0775);
    float s[D];
    make_rademacher_signs(s, FWHT_SEED);

    // Orthogonality check: ||Q^T Q x - x||_inf < 1e-5
    float test_x[D], test_orig[D];
    uint64_t tst = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < D; ++i) {
        test_x[i] = (static_cast<float>(splitmix64(tst) & 0xFFFFU) / 65535.0f) * 2.0f - 1.0f;
        test_orig[i] = test_x[i];
    }
    fwht_q_inplace(test_x, s);
    fwht_qt_inplace(test_x, s);
    float ortho_err = 0.0f;
    for (int i = 0; i < D; ++i) ortho_err = std::max(ortho_err, std::fabs(test_x[i] - test_orig[i]));
    std::cout << "[FWHT] D=" << D << " seed=0x" << std::hex << FWHT_SEED << std::dec
              << " ortho_inf_err=" << std::scientific << std::setprecision(3) << ortho_err << "\n" << std::flush;
    if (ortho_err >= 1e-5f) throw std::runtime_error("FWHT orthogonality check failed");

    GgufReader r(gguf_path);
    std::cout << "[GGUF] Opened " << gguf_path << " (" << r.tensors.size() << " tensors, data_start=" << r.data_start << ")\n" << std::flush;

    // 1. Verify output.weight (Q6_K) & exact R4 Z/256Z integer readout
    std::cout << "[1/3] Reading & verifying output.weight (Q6_K) [0..32764, 2048]...\n" << std::flush;
    auto voc_raw = r.read_f32("output.weight", V_PREFIX);
    auto voc_rot = voc_raw;
    apply_fwht_rows(voc_rot, V_PREFIX, s);
    const ReadoutCheckResult chk = verify_fwht_and_z256_readout(voc_raw, voc_rot, hidden_prefix, s);
    voc_raw.clear();
    voc_raw.shrink_to_fit();

    std::cout << std::fixed << std::setprecision(6)
              << "[VERIFY] Q6_K dequant vs llama.cpp logits: cos=" << chk.q6k_cos
              << " max_abs_diff=" << std::scientific << chk.q6k_max_diff << "\n"
              << std::fixed << std::setprecision(4)
              << "[VERIFY] sigma_h=" << chk.sigma_h
              << " | exact R4 Z/256Z readout: top1_agree=" << chk.z256_agree_pct
              << "% tgt_top1=" << chk.z256_tgt_pct
              << "% nll32k=" << chk.z256_nll32k
              << " | row_scale_q15 min=" << chk.sc_min << " p50=" << chk.sc_p50
              << " p95=" << chk.sc_p95 << " max=" << chk.sc_max
              << " clipped384=" << chk.sc_clipped << "/" << V_PREFIX << "\n" << std::flush;

    if (chk.q6k_cos < 0.99995) throw std::runtime_error("Q6_K cos < 0.99995!");
    if (chk.z256_agree_pct < 42.0 || chk.z256_nll32k > 3.65) {
        throw std::runtime_error("Exact Z/256Z FWHT readout failed assertion (>=42.0% agree, <=3.65 NLL)!");
    }

    // Export vocab.f32 pre-multiplied by sigma_h (Rust applies (8192/3)*ls_scale)
    std::vector<float> vocab_out(static_cast<size_t>(V_TOTAL) * D, 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(V_PREFIX) * D; ++i) {
        vocab_out[i] = voc_rot[i] * static_cast<float>(chk.sigma_h);
    }
    const double voc_rms_scaled = vector_rms(vocab_out);
    fill_special_rows(vocab_out, V_PREFIX, V_TOTAL, D, voc_rms_scaled * 0.25, 0x564F433400000001ULL);
    write_f32(out_dir + "/vocab.f32", vocab_out);
    voc_rot.clear();
    voc_rot.shrink_to_fit();
    vocab_out.clear();
    vocab_out.shrink_to_fit();

    // 2. token_embd.weight (Q5_K) -> FWHT -> RMS 1.0
    std::cout << "[2/3] Extracting token_embd.weight (Q5_K) [0..32764, 2048]...\n" << std::flush;
    auto emb_raw = r.read_f32("token_embd.weight", V_PREFIX);
    apply_fwht_rows(emb_raw, V_PREFIX, s);
    std::vector<float> emb_out(static_cast<size_t>(V_TOTAL) * D, 0.0f);
    const double emb_rms = std::max(vector_rms(emb_raw), 1e-8);
    const float emb_inv = static_cast<float>(1.0 / emb_rms);
    for (size_t i = 0; i < static_cast<size_t>(V_PREFIX) * D; ++i) {
        emb_out[i] = emb_raw[i] * emb_inv;
    }
    fill_special_rows(emb_out, V_PREFIX, V_TOTAL, D, 1.0, 0x454D423400000001ULL);
    write_f32(out_dir + "/embed.f32", emb_out);
    emb_raw.clear();
    emb_raw.shrink_to_fit();
    emb_out.clear();
    emb_out.shrink_to_fit();
    std::cout << "[EMBED] raw_fwht_rms=" << emb_rms << " -> normalized to 1.0\n" << std::flush;

    // 3. Macro-blocks m = 0..9 (src_layer = 4*m + 3: blk.3, 7, ..., 39)
    std::cout << "[3/3] Extracting 10 macro-blocks (blk.3, 7, ..., 39)...\n" << std::flush;
    for (int m = 0; m < N_MACRO; ++m) {
        const int src = 4 * m + 3;
        const std::string pfx = "blk." + std::to_string(src) + ".";
        const std::string opfx = out_dir + "/blk" + std::to_string(m) + "_";

        // shared_up [512, 2048] (Q8_0)
        auto sh_up = r.read_f32(pfx + "ffn_up_shexp.weight");
        apply_fwht_rows(sh_up, S_INTER, s);
        write_f32(opfx + "shared_up.f32", sh_up);

        // shared_down [2048, 512] (Q8_0) -> FWHT along 2048 output axis
        auto sh_dn = r.read_f32(pfx + "ffn_down_shexp.weight");
        apply_fwht_cols_d(sh_dn, S_INTER, s);
        write_f32(opfx + "shared_down.f32", sh_dn);

        // wk [512, 2048] (Q8_0)
        auto wk = r.read_f32(pfx + "attn_k.weight");
        apply_fwht_rows(wk, QK_DIM, s);
        write_f32(opfx + "wk.f32", wk);

        // wq [512, 2048] (BF16)
        auto wq = r.read_f32(pfx + "indexer.q_proj.weight");
        apply_fwht_rows(wq, QK_DIM, s);
        write_f32(opfx + "wq.f32", wq);

        // MoE experts: up [256, 512, 2048] (IQ4_XS), down [256, 2048, 512] (Q4_K), gate [256, 2048] (F32)
        auto ex_up = r.read_f32(pfx + "ffn_up_exps.weight");
        auto ex_dn = r.read_f32(pfx + "ffn_down_exps.weight");
        auto ex_gt = r.read_f32(pfx + "ffn_gate_inp.weight");

        std::vector<std::pair<double, int>> exp_imp(MOE_SRC);
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < MOE_SRC; ++e) {
            const float* eu = ex_up.data() + static_cast<size_t>(e) * MOE_INTER_SRC * D;
            const float* ed = ex_dn.data() + static_cast<size_t>(e) * D * MOE_INTER_SRC;
            double su = 0.0, sd = 0.0;
            for (size_t i = 0; i < static_cast<size_t>(MOE_INTER_SRC) * D; ++i) {
                su += static_cast<double>(eu[i]) * static_cast<double>(eu[i]);
                sd += static_cast<double>(ed[i]) * static_cast<double>(ed[i]);
            }
            exp_imp[e] = {std::sqrt(su) * std::sqrt(sd), e};
        }
        std::sort(exp_imp.begin(), exp_imp.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        std::vector<float> out_up(static_cast<size_t>(MOE_DST) * MOE_INTER_DST * D);
        std::vector<float> out_dn(static_cast<size_t>(MOE_DST) * D * MOE_INTER_DST);
        std::vector<float> out_gt(static_cast<size_t>(MOE_DST) * D);

        #pragma omp parallel for schedule(static)
        for (int di = 0; di < MOE_DST; ++di) {
            const int e = exp_imp[di].second;
            const float* eu = ex_up.data() + static_cast<size_t>(e) * MOE_INTER_SRC * D;
            const float* ed = ex_dn.data() + static_cast<size_t>(e) * D * MOE_INTER_SRC;

            // Paired channel importance ||up[c, :]||_2 * ||down[:, c]||_2
            std::vector<std::pair<double, int>> ch_imp(MOE_INTER_SRC);
            for (int c = 0; c < MOE_INTER_SRC; ++c) {
                double nu = 0.0;
                const float* row = eu + static_cast<size_t>(c) * D;
                for (int k = 0; k < D; ++k) nu += static_cast<double>(row[k]) * static_cast<double>(row[k]);
                ch_imp[c] = {nu, c};
            }
            std::vector<double> nd(MOE_INTER_SRC, 0.0);
            for (int r_i = 0; r_i < D; ++r_i) {
                const float* row = ed + static_cast<size_t>(r_i) * MOE_INTER_SRC;
                for (int c = 0; c < MOE_INTER_SRC; ++c) {
                    nd[c] += static_cast<double>(row[c]) * static_cast<double>(row[c]);
                }
            }
            for (int c = 0; c < MOE_INTER_SRC; ++c) {
                ch_imp[c].first = std::sqrt(ch_imp[c].first) * std::sqrt(nd[c]);
            }
            std::sort(ch_imp.begin(), ch_imp.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

            // Copy & FWHT selected 64 up rows [64, 2048]
            float* dst_u = out_up.data() + static_cast<size_t>(di) * MOE_INTER_DST * D;
            for (int hc = 0; hc < MOE_INTER_DST; ++hc) {
                const int src_c = ch_imp[hc].second;
                float* row_out = dst_u + static_cast<size_t>(hc) * D;
                std::memcpy(row_out, eu + static_cast<size_t>(src_c) * D, D * sizeof(float));
                fwht_q_inplace(row_out, s);
            }

            // Copy & FWHT selected 64 down columns -> stored [2048, 64]
            float* dst_d = out_dn.data() + static_cast<size_t>(di) * D * MOE_INTER_DST;
            float tmp_col[D];
            for (int hc = 0; hc < MOE_INTER_DST; ++hc) {
                const int src_c = ch_imp[hc].second;
                for (int r_i = 0; r_i < D; ++r_i) {
                    tmp_col[r_i] = ed[static_cast<size_t>(r_i) * MOE_INTER_SRC + src_c];
                }
                fwht_q_inplace(tmp_col, s);
                for (int r_i = 0; r_i < D; ++r_i) {
                    dst_d[static_cast<size_t>(r_i) * MOE_INTER_DST + hc] = tmp_col[r_i];
                }
            }

            // Copy & FWHT gate row [2048]
            float* dst_g = out_gt.data() + static_cast<size_t>(di) * D;
            std::memcpy(dst_g, ex_gt.data() + static_cast<size_t>(e) * D, D * sizeof(float));
            fwht_q_inplace(dst_g, s);
        }

        write_f32(opfx + "exp_up.f32", out_up);
        write_f32(opfx + "exp_down.f32", out_dn);
        write_f32(opfx + "gate.f32", out_gt);

        std::cout << "[BLK " << m << " <- " << pfx.substr(0, pfx.size() - 1) << "]"
                  << " sh_up_rms=" << std::setprecision(4) << vector_rms(sh_up)
                  << " sh_dn_rms=" << vector_rms(sh_dn)
                  << " wk_rms=" << vector_rms(wk)
                  << " wq_rms=" << vector_rms(wq)
                  << " exp_up_rms=" << vector_rms(out_up)
                  << " exp_dn_rms=" << vector_rms(out_dn)
                  << " gate_rms=" << vector_rms(out_gt)
                  << " top_exp_imp=" << std::setprecision(2) << exp_imp.front().first
                  << " cut240_imp=" << exp_imp[MOE_DST - 1].first << "\n" << std::flush;
    }

    // Write meta.json
    std::ofstream mj(out_dir + "/meta.json");
    mj << std::fixed << std::setprecision(6)
       << "{\n"
       << "  \"d_model\": " << D << ",\n"
       << "  \"vocab_size\": " << V_TOTAL << ",\n"
       << "  \"vocab_prefix\": " << V_PREFIX << ",\n"
       << "  \"num_blocks\": " << N_MACRO << ",\n"
       << "  \"s_inter\": " << S_INTER << ",\n"
       << "  \"qk_dim\": " << QK_DIM << ",\n"
       << "  \"moe_experts\": " << MOE_DST << ",\n"
       << "  \"moe_inter\": " << MOE_INTER_DST << ",\n"
       << "  \"fwht_seed\": \"0x" << std::hex << FWHT_SEED << std::dec << "\",\n"
       << "  \"ortho_inf_err\": " << std::scientific << ortho_err << std::fixed << ",\n"
       << "  \"sigma_h\": " << chk.sigma_h << ",\n"
       << "  \"q6k_cos\": " << chk.q6k_cos << ",\n"
       << "  \"q6k_max_diff\": " << std::scientific << chk.q6k_max_diff << std::fixed << ",\n"
       << "  \"z256_top1_agree\": " << std::setprecision(4) << chk.z256_agree_pct << ",\n"
       << "  \"z256_tgt_top1\": " << chk.z256_tgt_pct << ",\n"
       << "  \"z256_nll32k\": " << chk.z256_nll32k << ",\n"
       << "  \"row_scale_q15_min\": " << chk.sc_min << ",\n"
       << "  \"row_scale_q15_p50\": " << chk.sc_p50 << ",\n"
       << "  \"row_scale_q15_p95\": " << chk.sc_p95 << ",\n"
       << "  \"row_scale_q15_max\": " << chk.sc_max << ",\n"
       << "  \"row_scale_q15_clipped384\": " << chk.sc_clipped << "\n"
       << "}\n";
    mj.close();
    std::cout << "[DONE] Wrote FWHT bundle to " << out_dir << "\n";
    return 0;
}
