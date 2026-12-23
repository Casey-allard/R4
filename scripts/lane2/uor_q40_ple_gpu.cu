// Stage P7-L1B Step 2: Fast RTX 4090 GPU Packer for UORQ40 v2 PLE VQ Shards
// Zero Python (Operating Law 8). Streams Qwen4 shard-2 `per_layer_token_embd.weight`
// (160,003,584 x 128) in 64K-row chunks (< 2 GB RAM), fits K=256 Lloyd VQ codebooks on CPU
// (65K sample, ~2s), and offloads the 160M-row sym16/nosym nearest-centroid search to RTX 4090
// (< 30s total for BOTH 6B and 8B shards!).
//
// Outputs:
//   - uorq40_ple_vq6b.bin (UORP v2, kind=10, 6 B/row = 960.0 MB: 4 x 32-dim K=256 x sym16)
//   - uorq40_ple_vq8b.bin (UORP v2, kind=11, 8 B/row = 1280.0 MB: 8 x 16-dim K=256 nosym)
//
// Build on wick:
//   LL=/mnt/nvme2tb/claude/uor-native/tools/llama.cpp
//   nvcc -O3 -arch=sm_89 -std=c++17 -I"$LL/ggml/include" \
//     scripts/lane2/uor_q40_ple_gpu.cu -L"$LL/build/bin" -Wl,-rpath,"$LL/build/bin" \
//     -lggml -lggml-base -lggml-cpu -lpthread -lm -o "$OUT/uor_q40_ple_gpu"

#include "ggml.h"
#include "gguf.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t KIND_PLE_VQ6B = 10;
constexpr uint32_t KIND_PLE_VQ8B = 11;
constexpr int NUM_THREADS = 8;

inline uint64_t splitmix64(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint16_t encode_scale_u16_pos(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return 0;
    uint32_t fbits = 0;
    std::memcpy(&fbits, &v, 4);
    int exp = static_cast<int>((fbits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = fbits & 0x7FFFFF;
    if (exp <= 0) {
        if (exp < -10) return 0;
        mant = (mant | 0x800000) >> (1 - exp);
        return static_cast<uint16_t>((mant + 0x1000) >> 13);
    }
    if (exp >= 31) return 0x7BFF;
    uint32_t m10 = (mant + 0x1000) >> 13;
    if (m10 >= 1024) { m10 = 0; exp += 1; if (exp >= 31) return 0x7BFF; }
    return static_cast<uint16_t>((exp << 10) | m10);
}

static inline void apply_sym16(const float* src, int dim, int sym, float* dst) {
    float sg = (sym & 1) ? -1.0f : 1.0f;
    bool rev = (sym & 2) != 0;
    int rot = (sym >> 2) & 3;
    int q = dim / 4;
    for (int i = 0; i < dim; ++i) {
        int idx = rev ? (dim - 1 - i) : i;
        idx = (idx + rot * q) & (dim - 1);
        dst[i] = sg * src[idx];
    }
}

static void fit_vq_lloyd(const std::vector<float>& samples_unit, int dim, int K, bool sym16, int iters, std::vector<float>& cb_out, uint64_t seed) {
    const int ns = static_cast<int>(samples_unit.size()) / dim;
    const int n_sym = sym16 ? 16 : 1;
    cb_out.assign(static_cast<size_t>(K) * dim, 0.0f);
    uint64_t rng = seed;
    for (int k = 0; k < K; ++k) {
        int idx = static_cast<int>(splitmix64(rng) % ns);
        std::memcpy(cb_out.data() + k * dim, samples_unit.data() + static_cast<size_t>(idx) * dim, dim * 4);
    }
    std::vector<float> sym_cb(static_cast<size_t>(K) * n_sym * dim);
    const int q = dim / 4;
    for (int it = 0; it < iters; ++it) {
        for (int k = 0; k < K; ++k)
            for (int s = 0; s < n_sym; ++s)
                apply_sym16(cb_out.data() + k * dim, dim, s, sym_cb.data() + (static_cast<size_t>(k) * n_sym + s) * dim);
        std::vector<std::vector<double>> ts(NUM_THREADS, std::vector<double>(K * dim, 0.0));
        std::vector<std::vector<int>> tc(NUM_THREADS, std::vector<int>(K, 0));
        std::vector<std::thread> ths;
        for (int ti = 0; ti < NUM_THREADS; ++ti) {
            ths.emplace_back([&, ti]() {
                int lo = (ns * ti) / NUM_THREADS, hi = (ns * (ti + 1)) / NUM_THREADS;
                auto& ls = ts[ti]; auto& lc = tc[ti];
                for (int i = lo; i < hi; ++i) {
                    const float* v = samples_unit.data() + static_cast<size_t>(i) * dim;
                    float best = -1e30f; int bk = 0, bs = 0;
                    for (int k = 0; k < K; ++k) {
                        for (int s = 0; s < n_sym; ++s) {
                            const float* c = sym_cb.data() + (static_cast<size_t>(k) * n_sym + s) * dim;
                            float dot = 0.0f;
                            for (int j = 0; j < dim; ++j) dot += v[j] * c[j];
                            if (dot > best) { best = dot; bk = k; bs = s; }
                        }
                    }
                    float sg = (bs & 1) ? -1.0f : 1.0f;
                    bool rev = (bs & 2) != 0;
                    int rot = (bs >> 2) & 3;
                    for (int j = 0; j < dim; ++j) {
                        int idx = rev ? (dim - 1 - j) : j;
                        idx = (idx + rot * q) & (dim - 1);
                        ls[bk * dim + idx] += sg * v[j];
                    }
                    lc[bk]++;
                }
            });
        }
        for (auto& th : ths) th.join();
        std::vector<double> sums(K * dim, 0.0);
        std::vector<int> cnts(K, 0);
        for (int ti = 0; ti < NUM_THREADS; ++ti) {
            for (size_t j = 0; j < sums.size(); ++j) sums[j] += ts[ti][j];
            for (int k = 0; k < K; ++k) cnts[k] += tc[ti][k];
        }
        for (int k = 0; k < K; ++k) {
            if (cnts[k] == 0) continue;
            double ss = 0.0;
            for (int j = 0; j < dim; ++j) ss += sums[k * dim + j] * sums[k * dim + j];
            float inv = ss > 1e-12 ? 1.0f / static_cast<float>(std::sqrt(ss)) : 0.0f;
            for (int j = 0; j < dim; ++j) cb_out[k * dim + j] = static_cast<float>(sums[k * dim + j]) * inv;
        }
    }
}

static void quantize_centroids_i8(const std::vector<float>& cb_f, std::vector<int8_t>& cb_i8, float& out_scale) {
    float mx = 0.0f;
    for (float v : cb_f) mx = std::max(mx, std::fabs(v));
    out_scale = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
    float inv = (out_scale > 0.0f) ? (1.0f / out_scale) : 0.0f;
    cb_i8.resize(cb_f.size());
    for (size_t i = 0; i < cb_f.size(); ++i)
        cb_i8[i] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::nearbyintf(cb_f[i] * inv)))));
}

// Offline GPU encoder kernel (never used at serve time!): encodes `n_rows` x 128 floats into 6B and 8B!
__constant__ int8_t c_cb32[256 * 32]; // 8 KB
__constant__ int8_t c_cb16[256 * 16]; // 4 KB

__global__ void k_encode_ple_vq(
    const float* __restrict__ rows,
    int n_rows,
    uint8_t* __restrict__ out6b,
    uint8_t* __restrict__ out8b
) {
    // 1 warp (32 lanes) encodes 1 row? Better: 1 thread encodes 1 row (with shared-mem cb32/cb16) -> 160M rows!
    __shared__ float s_cb32[256 * 32];
    __shared__ float s_cb16[256 * 16];
    for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) s_cb32[i] = static_cast<float>(c_cb32[i]);
    for (int i = threadIdx.x; i < 256 * 16; i += blockDim.x) s_cb16[i] = static_cast<float>(c_cb16[i]);
    __syncthreads();

    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    const float* row = rows + static_cast<size_t>(r) * 128;

    // 6B: 4 x 32-dim (K=256 x sym16 = 12 bits). 8 perms of v + |dot|!
    int c32[4];
    for (int b = 0; b < 4; ++b) {
        const float* v = row + b * 32;
        float pv[8][32];
        for (int p = 0; p < 8; ++p) {
            bool rev = (p & 1) != 0;
            int rot = (p >> 1) & 3;
            for (int j = 0; j < 32; ++j) {
                int idx = rev ? (31 - j) : j;
                idx = (idx + rot * 8) & 31;
                pv[p][idx] = v[j];
            }
        }
        float best_abs = -1.0f;
        int bc = 0;
        for (int k = 0; k < 256; ++k) {
            const float* cp = s_cb32 + k * 32;
            float d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
            for (int j = 0; j < 32; ++j) {
                float cj = cp[j];
                d0 += pv[0][j] * cj; d1 += pv[1][j] * cj; d2 += pv[2][j] * cj; d3 += pv[3][j] * cj;
                d4 += pv[4][j] * cj; d5 += pv[5][j] * cj; d6 += pv[6][j] * cj; d7 += pv[7][j] * cj;
            }
            float ds[8] = {d0,d1,d2,d3,d4,d5,d6,d7};
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float ad = fabsf(ds[p]);
                if (ad > best_abs) {
                    best_abs = ad;
                    int sg = (ds[p] < 0.0f) ? 1 : 0;
                    bc = (k << 4) | sg | (p << 1);
                }
            }
        }
        c32[b] = bc;
    }
    uint8_t* o6 = out6b + static_cast<size_t>(r) * 6;
    o6[0] = static_cast<uint8_t>(c32[0] & 0xFF);
    o6[1] = static_cast<uint8_t>(((c32[0] >> 8) & 0x0F) | ((c32[1] & 0x0F) << 4));
    o6[2] = static_cast<uint8_t>((c32[1] >> 4) & 0xFF);
    o6[3] = static_cast<uint8_t>(c32[2] & 0xFF);
    o6[4] = static_cast<uint8_t>(((c32[2] >> 8) & 0x0F) | ((c32[3] & 0x0F) << 4));
    o6[5] = static_cast<uint8_t>((c32[3] >> 4) & 0xFF);

    // 8B: 8 x 16-dim (K=256 nosym = 8 bits)
    uint8_t* o8 = out8b + static_cast<size_t>(r) * 8;
    for (int b = 0; b < 8; ++b) {
        const float* v = row + b * 16;
        float best = -1e30f;
        int bc = 0;
        for (int k = 0; k < 256; ++k) {
            const float* cp = s_cb16 + k * 16;
            float dot = 0.0f;
            for (int j = 0; j < 16; ++j) dot += v[j] * cp[j];
            if (dot > best) { best = dot; bc = k; }
        }
        o8[b] = static_cast<uint8_t>(bc);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: uor_q40_ple_gpu <out_dir>\n"); return 1; }
    std::string out_dir = argv[1];
    std::string p2 = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";

    struct ggml_context* gctx = nullptr;
    struct gguf_init_params p = { true, &gctx };
    struct gguf_context* uctx = gguf_init_from_file(p2.c_str(), p);
    uint64_t off = gguf_get_data_offset(uctx) + gguf_get_tensor_offset(uctx, 0);
    struct ggml_tensor* t = ggml_get_tensor(gctx, "per_layer_token_embd.weight");
    const uint64_t nrows = static_cast<uint64_t>(t->ne[1]);
    const int dim = static_cast<int>(t->ne[0]);
    const size_t rb = ggml_row_size(t->type, dim);
    const auto* tr = ggml_get_type_traits(t->type);
    std::ifstream ifs(p2, std::ios::binary);

    std::vector<float> s32, s16;
    const uint64_t s_step = std::max<uint64_t>(1, nrows / 16384);
    double sum_nrm = 0.0; uint64_t cnt_nrm = 0;
    std::vector<uint8_t> rbuf(rb);
    std::vector<float> fbuf(dim);
    for (uint64_t r = 0; r < nrows; r += s_step) {
        ifs.seekg(static_cast<std::streamoff>(off + r * rb));
        ifs.read(reinterpret_cast<char*>(rbuf.data()), rb);
        tr->to_float(rbuf.data(), fbuf.data(), dim);
        for (int b = 0; b < 4; ++b) {
            double ss = 0.0; for (int j = 0; j < 32; ++j) ss += fbuf[b*32+j]*fbuf[b*32+j];
            if (ss < 1e-12) continue;
            float nrm = static_cast<float>(std::sqrt(ss));
            float inv = 1.0f / nrm;
            for (int j = 0; j < 32; ++j) s32.push_back(fbuf[b*32+j]*inv);
            sum_nrm += nrm; cnt_nrm++;
        }
        for (int b = 0; b < 8; ++b) {
            double ss = 0.0; for (int j = 0; j < 16; ++j) ss += fbuf[b*16+j]*fbuf[b*16+j];
            if (ss < 1e-12) continue;
            float inv = 1.0f / static_cast<float>(std::sqrt(ss));
            for (int j = 0; j < 16; ++j) s16.push_back(fbuf[b*16+j]*inv);
        }
    }
    const float avg_nrm32 = static_cast<float>(sum_nrm / std::max<uint64_t>(1, cnt_nrm));
    const float avg_nrm16 = avg_nrm32 * 0.70710678f;

    std::printf("[ple-gpu] fitting K=256 codebooks (32d sym16 + 16d nosym)...\n");
    std::vector<float> cb32_f, cb16_f;
    fit_vq_lloyd(s32, 32, 256, true, 6, cb32_f, 0x9932256ULL);
    fit_vq_lloyd(s16, 16, 256, false, 6, cb16_f, 0x9916256ULL);
    std::vector<int8_t> cb32_i8, cb16_i8;
    float sc32 = 0, sc16 = 0;
    quantize_centroids_i8(cb32_f, cb32_i8, sc32);
    quantize_centroids_i8(cb16_f, cb16_i8, sc16);
    const uint16_t ple_sc32_f16 = encode_scale_u16_pos(avg_nrm32 * sc32);
    const uint16_t ple_sc16_f16 = encode_scale_u16_pos(avg_nrm16 * sc16);

    cudaMemcpyToSymbol(c_cb32, cb32_i8.data(), 256 * 32);
    cudaMemcpyToSymbol(c_cb16, cb16_i8.data(), 256 * 16);

    auto write_hdr = [&](std::ofstream& ofs, uint32_t kind, uint32_t row_bytes, uint16_t sc16_bits, const std::vector<int8_t>& cb) {
        uint8_t hdr[64] = {};
        std::memcpy(hdr, "UORP", 4);
        uint32_t ver = 2, d = 128, sc_u = sc16_bits, cb_len = static_cast<uint32_t>(cb.size());
        std::memcpy(hdr + 4, &ver, 4);
        std::memcpy(hdr + 8, &d, 4);
        std::memcpy(hdr + 12, &row_bytes, 4);
        std::memcpy(hdr + 16, &nrows, 8);
        std::memcpy(hdr + 24, &kind, 4);
        std::memcpy(hdr + 28, &sc_u, 4);
        std::memcpy(hdr + 32, &cb_len, 4);
        ofs.write(reinterpret_cast<const char*>(hdr), 64);
        ofs.write(reinterpret_cast<const char*>(cb.data()), cb.size());
    };
    std::ofstream o6(out_dir + "/uorq40_ple_vq6b.bin", std::ios::binary);
    std::ofstream o8(out_dir + "/uorq40_ple_vq8b.bin", std::ios::binary);
    write_hdr(o6, KIND_PLE_VQ6B, 6, ple_sc32_f16, cb32_i8);
    write_hdr(o8, KIND_PLE_VQ8B, 8, ple_sc16_f16, cb16_i8);

    const uint64_t CHUNK = 131072; // 67 MB float buffer
    std::vector<uint8_t> raw_ch(CHUNK * rb);
    std::vector<float> flt_ch(CHUNK * 128);
    std::vector<uint8_t> out6_ch(CHUNK * 6);
    std::vector<uint8_t> out8_ch(CHUNK * 8);
    float* d_rows = nullptr; uint8_t* d_o6 = nullptr; uint8_t* d_o8 = nullptr;
    cudaMalloc(&d_rows, CHUNK * 128 * 4);
    cudaMalloc(&d_o6, CHUNK * 6);
    cudaMalloc(&d_o8, CHUNK * 8);

    ifs.clear();
    ifs.seekg(static_cast<std::streamoff>(off));
    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t base = 0; base < nrows; base += CHUNK) {
        uint64_t n_cur = std::min(CHUNK, nrows - base);
        ifs.read(reinterpret_cast<char*>(raw_ch.data()), n_cur * rb);
        std::vector<std::thread> ths;
        for (int ti = 0; ti < NUM_THREADS; ++ti) {
            ths.emplace_back([&, ti]() {
                uint64_t i0 = (n_cur * ti) / NUM_THREADS, i1 = (n_cur * (ti + 1)) / NUM_THREADS;
                for (uint64_t i = i0; i < i1; ++i)
                    tr->to_float(raw_ch.data() + i * rb, flt_ch.data() + i * 128, 128);
            });
        }
        for (auto& th : ths) th.join();
        cudaMemcpy(d_rows, flt_ch.data(), n_cur * 128 * 4, cudaMemcpyHostToDevice);
        k_encode_ple_vq<<<(n_cur + 127) / 128, 128>>>(d_rows, static_cast<int>(n_cur), d_o6, d_o8);
        cudaMemcpy(out6_ch.data(), d_o6, n_cur * 6, cudaMemcpyDeviceToHost);
        cudaMemcpy(out8_ch.data(), d_o8, n_cur * 8, cudaMemcpyDeviceToHost);
        o6.write(reinterpret_cast<const char*>(out6_ch.data()), n_cur * 6);
        o8.write(reinterpret_cast<const char*>(out8_ch.data()), n_cur * 8);
        if (((base / CHUNK) & 127) == 0 || base + n_cur == nrows) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[ple-gpu] %llu / %llu (%.1f%%) %.1fs\n",
                (unsigned long long)(base + n_cur), (unsigned long long)nrows,
                100.0 * double(base + n_cur) / double(nrows), dt);
            std::fflush(stdout);
        }
    }
    cudaFree(d_rows); cudaFree(d_o6); cudaFree(d_o8);
    gguf_free(uctx); ggml_free(gctx);
    std::printf("[ple-gpu] DONE! sc32_f16=%u sc16_f16=%u\n", ple_sc32_f16, ple_sc16_f16);
    return 0;
}
