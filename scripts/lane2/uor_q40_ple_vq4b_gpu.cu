// Stage P7-L1B (UORQ40 v3): Fast RTX 4090 GPU Packer for `uorq40_ple_vq4b.bin` (640.0 MB!)
// Zero Python (Operating Law 8). 160,003,584 x 128 -> 4 x 32-dim K=16 x sym16 = 4 B/row!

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

constexpr uint32_t KIND_PLE_VQ4B = 16;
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

__constant__ float c_cb32_16[16 * 32]; // 2 KB

__global__ void k_encode_ple_vq4b(const float* __restrict__ rows, int n_rows, uint8_t* __restrict__ out4b) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    const float* row = rows + size_t(r) * 128;
    uint8_t* dst = out4b + size_t(r) * 4;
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
        float best_abs = -1.0f; int bc = 0;
        for (int k = 0; k < 16; ++k) {
            const float* cp = c_cb32_16 + k * 32;
            float d[8] = {};
            for (int j = 0; j < 32; ++j) {
                float cj = cp[j];
                d[0] += pv[0][j] * cj; d[1] += pv[1][j] * cj; d[2] += pv[2][j] * cj; d[3] += pv[3][j] * cj;
                d[4] += pv[4][j] * cj; d[5] += pv[5][j] * cj; d[6] += pv[6][j] * cj; d[7] += pv[7][j] * cj;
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
        dst[b] = static_cast<uint8_t>(bc);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: uor_q40_ple_vq4b_gpu <out_path>\n"); return 1; }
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

    // Sample 16,384 rows -> 65,536 32-dim blocks
    std::vector<float> s32;
    uint64_t step = std::max<uint64_t>(1, nrows / 16384);
    double sum_nrm = 0.0; uint64_t cnt_nrm = 0;
    std::vector<uint8_t> rbuf(rb); std::vector<float> fbuf(128);
    for (uint64_t r = 0; r < nrows; r += step) {
        ifs.seekg(std::streamoff(off + r * rb));
        ifs.read(reinterpret_cast<char*>(rbuf.data()), rb);
        tr->to_float(rbuf.data(), fbuf.data(), 128);
        for (int b = 0; b < 4; ++b) {
            double ss = 0.0; for (int j = 0; j < 32; ++j) ss += fbuf[b*32+j]*fbuf[b*32+j];
            if (ss < 1e-12) continue;
            float nrm = std::sqrt(float(ss)), inv = 1.0f / nrm;
            for (int j = 0; j < 32; ++j) s32.push_back(fbuf[b*32+j]*inv);
            sum_nrm += nrm; cnt_nrm++;
        }
    }
    float avg_nrm = float(sum_nrm / std::max<uint64_t>(1, cnt_nrm));
    // Fit K=16 x sym16 Lloyd codebook (8 iters)
    const int ns = int(s32.size()) / 32;
    std::vector<float> cb(16 * 32, 0.0f), sym_cb(16 * 16 * 32);
    uint64_t rng = 0x55320016ULL;
    for (int k = 0; k < 16; ++k) std::memcpy(cb.data() + k * 32, s32.data() + size_t(splitmix64(rng) % ns) * 32, 32 * 4);
    for (int it = 0; it < 10; ++it) {
        for (int k = 0; k < 16; ++k)
            for (int s = 0; s < 16; ++s) apply_sym16(cb.data() + k * 32, 32, s, sym_cb.data() + (k * 16 + s) * 32);
        std::vector<double> sums(16 * 32, 0.0); std::vector<int> cnts(16, 0);
        for (int i = 0; i < ns; ++i) {
            const float* v = s32.data() + size_t(i) * 32;
            float best = -1e30f; int bk = 0, bs = 0;
            for (int k = 0; k < 16; ++k) for (int s = 0; s < 16; ++s) {
                const float* c = sym_cb.data() + (k * 16 + s) * 32;
                float d = 0.0f; for (int j = 0; j < 32; ++j) d += v[j] * c[j];
                if (d > best) { best = d; bk = k; bs = s; }
            }
            float sg = (bs & 1) ? -1.0f : 1.0f; bool rev = (bs & 2) != 0; int rot = (bs >> 2) & 3;
            for (int j = 0; j < 32; ++j) {
                int idx = rev ? (31 - j) : j; idx = (idx + rot * 8) & 31;
                sums[bk * 32 + idx] += sg * v[j];
            }
            cnts[bk]++;
        }
        for (int k = 0; k < 16; ++k) if (cnts[k] > 0) {
            double ss = 0.0; for (int j = 0; j < 32; ++j) ss += sums[k*32+j]*sums[k*32+j];
            float inv = ss > 1e-12 ? 1.0f / std::sqrt(float(ss)) : 0.0f;
            for (int j = 0; j < 32; ++j) cb[k*32+j] = float(sums[k*32+j]) * inv;
        }
    }
    // Quantize K=16 x 32 to i8 (512 B codebook!)
    float mx = 0.0f; for (float v : cb) mx = std::max(mx, std::fabs(v));
    float sc = mx / 127.0f, inv = 1.0f / sc;
    std::vector<int8_t> cb_i8(16 * 32);
    std::vector<float> cb_qf(16 * 32);
    for (int i = 0; i < 16 * 32; ++i) {
        cb_i8[i] = static_cast<int8_t>(std::max(-127, std::min(127, int(std::nearbyintf(cb[i] * inv)))));
        cb_qf[i] = float(cb_i8[i]);
    }
    uint16_t sc_f16 = encode_scale_u16_pos(avg_nrm * sc);
    cudaMemcpyToSymbol(c_cb32_16, cb_qf.data(), 16 * 32 * 4);

    std::ofstream ofs(out_path, std::ios::binary);
    uint8_t hdr[64] = {};
    std::memcpy(hdr, "UORP", 4);
    uint32_t ver = 2, d = 128, rbytes = 4, kind = KIND_PLE_VQ4B, sc_u = sc_f16, cb_len = 512;
    std::memcpy(hdr + 4, &ver, 4); std::memcpy(hdr + 8, &d, 4); std::memcpy(hdr + 12, &rbytes, 4);
    std::memcpy(hdr + 16, &nrows, 8); std::memcpy(hdr + 24, &kind, 4);
    std::memcpy(hdr + 28, &sc_u, 4); std::memcpy(hdr + 32, &cb_len, 4);
    ofs.write(reinterpret_cast<const char*>(hdr), 64);
    ofs.write(reinterpret_cast<const char*>(cb_i8.data()), 512);

    const uint64_t CHUNK = 262144;
    std::vector<uint8_t> raw_ch(CHUNK * rb), out_ch(CHUNK * 4);
    std::vector<float> flt_ch(CHUNK * 128);
    float* d_rows = nullptr; uint8_t* d_out = nullptr;
    cudaMalloc(&d_rows, CHUNK * 128 * 4); cudaMalloc(&d_out, CHUNK * 4);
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
        k_encode_ple_vq4b<<<(n_cur + 255) / 256, 256>>>(d_rows, int(n_cur), d_out);
        cudaMemcpy(out_ch.data(), d_out, n_cur * 4, cudaMemcpyDeviceToHost);
        ofs.write(reinterpret_cast<const char*>(out_ch.data()), n_cur * 4);
        if (((base / CHUNK) & 127) == 0 || base + n_cur == nrows) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[ple-vq4b] %llu / %llu (%.1f%%) %.1fs\n",
                (unsigned long long)(base + n_cur), (unsigned long long)nrows, 100.0 * double(base + n_cur) / double(nrows), dt);
            std::fflush(stdout);
        }
    }
    cudaFree(d_rows); cudaFree(d_out); gguf_free(uctx); ggml_free(gctx);
    std::printf("[ple-vq4b] DONE!\n");
    return 0;
}
