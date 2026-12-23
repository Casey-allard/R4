// Stage P7-L1B (UORQ40 v4): Fast RTX 4090 GPU Packer for `uorq40_ple_vq1b.bin` (160.0 MB!)
// Zero Python (Operating Law 8). 160,003,584 x 128 -> 1 x 128-dim K=16 x sym16 = 1 B/row!
// Frees 480 MB vs PLE_VQ4B for Pillar 2 E8_240_G512 MoE inside < 5.00 GB total budget.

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

constexpr uint32_t KIND_PLE_VQ1B = 18;
constexpr int NUM_THREADS = 16;

inline uint64_t splitmix64(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint16_t encode_scale_u16_pos(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return 0;
    uint32_t fbits = 0; std::memcpy(&fbits, &v, 4);
    int exp = int((fbits >> 23) & 0xFF) - 127 + 15;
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

static inline void apply_sym16_128(const float* src, int sym, float* dst) {
    float sg = (sym & 1) ? -1.0f : 1.0f;
    bool rev = (sym & 2) != 0;
    int rot = (sym >> 2) & 3;
    for (int i = 0; i < 128; ++i) {
        int idx = rev ? (127 - i) : i;
        idx = (idx + rot * 32) & 127;
        dst[i] = sg * src[idx];
    }
}

__constant__ float c_cb128_16[16 * 128]; // 8 KB

__global__ void k_encode_ple_vq1b(const float* __restrict__ rows, int n_rows, uint8_t* __restrict__ out1b) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    const float* v = rows + size_t(r) * 128;
    float best_abs = -1.0f;
    int bc = 0;
    for (int k = 0; k < 16; ++k) {
        const float* cp = c_cb128_16 + k * 128;
        float d[8] = {};
        for (int j = 0; j < 128; ++j) {
            float vj = v[j];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                bool rev = (p & 1) != 0;
                int rot = (p >> 1) & 3;
                int idx = rev ? (127 - j) : j;
                idx = (idx + rot * 32) & 127;
                d[p] += vj * cp[idx];
            }
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float ad = fabsf(d[p]);
            if (ad > best_abs) {
                best_abs = ad;
                int sg = (d[p] < 0.0f) ? 1 : 0;
                bc = (k << 4) | sg | (p << 1);
            }
        }
    }
    out1b[r] = static_cast<uint8_t>(bc);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: uor_q40_ple_vq1b_gpu <out_path>\n"); return 1; }
    std::string out_path = argv[1];
    std::string p2 = "/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";

    struct ggml_context* gctx = nullptr;
    struct gguf_init_params p = { true, &gctx };
    struct gguf_context* uctx = gguf_init_from_file(p2.c_str(), p);
    uint64_t off = gguf_get_data_offset(uctx) + gguf_get_tensor_offset(uctx, 0);
    struct ggml_tensor* t = ggml_get_tensor(gctx, "per_layer_token_embd.weight");
    const uint64_t nrows = uint64_t(t->ne[1]);
    const size_t rb = ggml_row_size(t->type, 128);
    const auto* tr = ggml_get_type_traits(t->type);
    std::ifstream ifs(p2, std::ios::binary);

    // Sample 16,384 rows -> fit K=16 x sym16 Lloyd codebook (128-dim)
    std::vector<float> s128;
    uint64_t step = std::max<uint64_t>(1, nrows / 16384);
    double sum_nrm = 0.0; uint64_t cnt_nrm = 0;
    std::vector<uint8_t> rbuf(rb); std::vector<float> fbuf(128);
    for (uint64_t r = 0; r < nrows; r += step) {
        ifs.seekg(std::streamoff(off + r * rb));
        ifs.read(reinterpret_cast<char*>(rbuf.data()), rb);
        tr->to_float(rbuf.data(), fbuf.data(), 128);
        double ss = 0.0; for (int j = 0; j < 128; ++j) ss += fbuf[j] * fbuf[j];
        if (ss < 1e-12) continue;
        float nrm = std::sqrt(float(ss)), inv = 1.0f / nrm;
        for (int j = 0; j < 128; ++j) s128.push_back(fbuf[j] * inv);
        sum_nrm += nrm; cnt_nrm++;
    }
    float avg_nrm = float(sum_nrm / std::max<uint64_t>(1, cnt_nrm));
    const int ns = int(s128.size()) / 128;
    std::vector<float> cb(16 * 128, 0.0f), sym_cb(16 * 16 * 128);
    uint64_t rng = 0x12816001ULL;
    for (int k = 0; k < 16; ++k) std::memcpy(cb.data() + k * 128, s128.data() + size_t(splitmix64(rng) % ns) * 128, 128 * 4);
    double sum_cos = 0.0;
    for (int it = 0; it < 10; ++it) {
        if (it == 9) sum_cos = 0.0;
        for (int k = 0; k < 16; ++k)
            for (int s = 0; s < 16; ++s) apply_sym16_128(cb.data() + k * 128, s, sym_cb.data() + (k * 16 + s) * 128);
        std::vector<double> sums(16 * 128, 0.0); std::vector<int> cnts(16, 0);
        for (int i = 0; i < ns; ++i) {
            const float* v = s128.data() + size_t(i) * 128;
            float best = -1e30f; int bk = 0, bs = 0;
            for (int k = 0; k < 16; ++k) for (int s = 0; s < 16; ++s) {
                const float* c = sym_cb.data() + (k * 16 + s) * 128;
                float d = 0.0f; for (int j = 0; j < 128; ++j) d += v[j] * c[j];
                if (d > best) { best = d; bk = k; bs = s; }
            }
            if (it == 9) sum_cos += double(best);
            float sg = (bs & 1) ? -1.0f : 1.0f; bool rev = (bs & 2) != 0; int rot = (bs >> 2) & 3;
            for (int j = 0; j < 128; ++j) {
                int idx = rev ? (127 - j) : j; idx = (idx + rot * 32) & 127;
                sums[bk * 128 + idx] += sg * v[j];
            }
            cnts[bk]++;
        }
        for (int k = 0; k < 16; ++k) if (cnts[k] > 0) {
            double ss = 0.0; for (int j = 0; j < 128; ++j) ss += sums[k*128+j]*sums[k*128+j];
            float inv = ss > 1e-12 ? 1.0f / std::sqrt(float(ss)) : 0.0f;
            for (int j = 0; j < 128; ++j) cb[k*128+j] = float(sums[k*128+j]) * inv;
        }
    }
    float avg_cos = float(sum_cos / std::max(1, ns));
    float mx = 0.0f; for (float v : cb) mx = std::max(mx, std::fabs(v));
    float sc = mx / 127.0f, inv = 1.0f / sc;
    std::vector<int8_t> cb_i8(16 * 128);
    std::vector<float> cb_qf(16 * 128);
    for (int i = 0; i < 16 * 128; ++i) {
        cb_i8[i] = static_cast<int8_t>(std::max(-127, std::min(127, int(std::nearbyintf(cb[i] * inv)))));
        cb_qf[i] = float(cb_i8[i]);
    }
    float eff_scale = avg_cos * avg_nrm * sc;
    uint16_t sc_f16 = encode_scale_u16_pos(eff_scale);
    std::printf("[ple-vq1b] avg_nrm=%.4f avg_cos=%.4f eff_scale=%.4f\n", avg_nrm, avg_cos, eff_scale);
    std::fflush(stdout);
    cudaMemcpyToSymbol(c_cb128_16, cb_qf.data(), 16 * 128 * 4);

    std::ofstream ofs(out_path, std::ios::binary);
    uint8_t hdr[64] = {};
    std::memcpy(hdr, "UORP", 4);
    uint32_t ver = 2, d = 128, rbytes = 1, kind = KIND_PLE_VQ1B, sc_u = sc_f16, cb_len = 2048;
    std::memcpy(hdr + 4, &ver, 4); std::memcpy(hdr + 8, &d, 4); std::memcpy(hdr + 12, &rbytes, 4);
    std::memcpy(hdr + 16, &nrows, 8); std::memcpy(hdr + 24, &kind, 4);
    std::memcpy(hdr + 28, &sc_u, 4); std::memcpy(hdr + 32, &cb_len, 4);
    ofs.write(reinterpret_cast<const char*>(hdr), 64);
    ofs.write(reinterpret_cast<const char*>(cb_i8.data()), 2048);

    const uint64_t CHUNK = 262144;
    std::vector<uint8_t> raw_ch(CHUNK * rb), out_ch(CHUNK);
    std::vector<float> flt_ch(CHUNK * 128);
    float* d_rows = nullptr; uint8_t* d_out = nullptr;
    cudaMalloc(&d_rows, CHUNK * 128 * 4); cudaMalloc(&d_out, CHUNK);
    ifs.clear(); ifs.seekg(std::streamoff(off));
    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t base = 0; base < nrows; base += CHUNK) {
        uint64_t n_cur = std::min(CHUNK, nrows - base);
        ifs.read(reinterpret_cast<char*>(raw_ch.data()), n_cur * rb);
        std::vector<std::thread> ths;
        for (int ti = 0; ti < NUM_THREADS; ++ti) {
            ths.emplace_back([&, ti]() {
                uint64_t i0 = (n_cur * ti) / NUM_THREADS, i1 = (n_cur * (ti + 1)) / NUM_THREADS;
                for (uint64_t i = i0; i < i1; ++i) tr->to_float(raw_ch.data() + i * rb, flt_ch.data() + i * 128, 128);
            });
        }
        for (auto& th : ths) th.join();
        cudaMemcpy(d_rows, flt_ch.data(), n_cur * 128 * 4, cudaMemcpyHostToDevice);
        k_encode_ple_vq1b<<<(n_cur + 255) / 256, 256>>>(d_rows, int(n_cur), d_out);
        cudaMemcpy(out_ch.data(), d_out, n_cur, cudaMemcpyDeviceToHost);
        ofs.write(reinterpret_cast<const char*>(out_ch.data()), n_cur);
        if (((base / CHUNK) & 127) == 0 || base + n_cur == nrows) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[ple-vq1b] %llu / %llu (%.1f%%) %.1fs\n",
                (unsigned long long)(base + n_cur), (unsigned long long)nrows, 100.0 * double(base + n_cur) / double(nrows), dt);
            std::fflush(stdout);
        }
    }
    cudaFree(d_rows); cudaFree(d_out); gguf_free(uctx); ggml_free(gctx);
    std::printf("[ple-vq1b] DONE!\n");
    return 0;
}
