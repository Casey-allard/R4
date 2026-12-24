// Transfer-Gate-0B2 v2 (TG0-B2): Pure CUDA C++17 Zero-Loss Full-Rank (r=512)
// Native BW16_4096_G512 / E8_240_G512 Expert Bank Extractor + Fused Kernel Self-Check.
// Law 8: Zero Python. Zero SGD. Does NOT modify frozen UORQ40 or uor_q40_qat_train.cu.
//
// Why v2 (after v1 caught both findings in 20.6s):
//   1. UORQ40 L04..29 are native BW16_4096_G512 (50 B/512w = 0.78125 bpw, 307,200 B/exp).
//      Re-encoding BW16 into E8 lost 43.5% energy and bloated size +32%.
//   2. UORQ40 expert neurons are uniform in Frobenius norm (truncating to r=16..64 kept only
//      4.4%-16.3% energy). Storing verbatim full-rank (r=512) layers preserves 100.00% energy
//      with 0.0000 extra quantization error!
//
// Exact architecture & byte budget (Law 0 docs/ARCHITECTURE_LOCK.md §2 & §4):
//   - 8 full-rank layers spanning all 40 layers -> 4 Upper-R4 macro-blocks (512 exp each):
//       M0: {L03 (E8),   L08 (BW16)}  -> 405,504 + 307,200 B (avg 356,352 B; worst 405,504 B)
//       M1: {L13 (BW16), L18 (BW16)}  -> 307,200 B
//       M2: {L23 (BW16), L28 (BW16)}  -> 307,200 B
//       M3: {L33 (E8),   L38 (E8)}    -> 405,504 B
//   - Total frozen expert bank (2,048 full-rank r=512 experts, 6.44B exact params):
//       3 * 256 * 405,504 + 5 * 256 * 307,200 = 704,643,072 B (672.00 MiB)
//   - Exact worst-case non-cache DRAM read/tok (Stage 3B S=16, top_k=1 per macro-block):
//       (405,504 + 307,200 + 307,200 + 405,504) / 16 =  89,088 B ( 87.00 KiB/tok)
//       + Locked TG0-A3 PQ-K16 M=128 readout:           33,024 B ( 32.25 KiB/tok)
//       + token_embd 2P row gather:                      1,026 B (  1.00 KiB/tok)
//       = 123,138 B/tok (120.25 KiB/tok <= 128.00 KiB/tok!)
//   - Exact serve package: 672.00 + 32.06 (2P emb) + 10.64 (PQ+2P ro) + 9.22 (1P hot core)
//       = 723.92 MiB (0.707 GiB < 1.000 GiB!); hot working set = 11.80 MiB (< 12.00 MiB)
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_tg0b2_tile_q40_experts.cu -lcublas -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/uor_tg0b2_tile_q40_experts

#define main uor_q40_qat_unused_main
#include "uor_q40_qat_train.cu"
#undef main

#include <sys/stat.h>

namespace tg0b2 {

static constexpr uint32_t MAGIC_TG2N = 0x5447324Eu; // "TG2N"
static constexpr uint32_t VER_TG2N = 2u;
static constexpr int D = D_MODEL; // 2048
static constexpr int FF = FF_EXP; // 512
static constexpr int NE = N_EXP;  // 256
static constexpr int V32 = 32768;
static constexpr int N_SEL_L = 8;
static constexpr int SEL_LAYERS[N_SEL_L] = {3, 8, 13, 18, 23, 28, 33, 38};

// -----------------------------------------------------------------------------
// Spill-free shared-memory FWHT & fused native E8/BW16 MoE forward kernel
// -----------------------------------------------------------------------------

__device__ __forceinline__ void d_smem_fwht(float* sm, const float* signs, int K, int fwd, int tid, int bdim) {
    if (fwd) {
        for (int i = tid; i < K; i += bdim) sm[i] *= signs[i];
        __syncthreads();
    }
    int half = K >> 1;
    for (int len = 1; len < K; len <<= 1) {
        for (int idx = tid; idx < half; idx += bdim) {
            int blk = idx / len;
            int off = idx - blk * len;
            int i0 = blk * (len << 1) + off;
            int i1 = i0 + len;
            float a = sm[i0], b = sm[i1];
            sm[i0] = a + b;
            sm[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf(float(K));
    if (fwd) {
        for (int i = tid; i < K; i += bdim) sm[i] *= inv;
    } else {
        for (int i = tid; i < K; i += bdim) sm[i] *= inv * signs[i];
    }
    __syncthreads();
}

__device__ __forceinline__ float d_dot_e8_row(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9;
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 66;
        uint16_t f16; memcpy(&f16, gp + 64, 2);
        float sc = d_decode_f16_pos(f16);
        const float* xg = sx + (g << 9);
        float acc = 0.0f;
        for (int b = 0; b < 64; ++b) {
            const int8_t* cv = c_e8[gp[b]];
            const float* xb = xg + (b << 3);
            acc += xb[0] * float(cv[0]) + xb[1] * float(cv[1]) + xb[2] * float(cv[2]) + xb[3] * float(cv[3])
                 + xb[4] * float(cv[4]) + xb[5] * float(cv[5]) + xb[6] * float(cv[6]) + xb[7] * float(cv[7]);
        }
        total += sc * acc;
    }
    return total;
}

__device__ __forceinline__ float d_dot_bw16_row(const uint8_t* rp, const float* sx, int K) {
    int ng = K >> 9;
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* gp = rp + g * 50;
        uint16_t f16; memcpy(&f16, gp + 48, 2);
        float sc = d_decode_f16_pos(f16);
        const float* xg = sx + (g << 9);
        float acc = 0.0f;
        for (int p = 0; p < 16; ++p) {
            const uint8_t* bp = gp + p * 3;
            int c0 = bp[0] | ((bp[1] & 0x0F) << 8);
            int c1 = ((bp[1] >> 4) & 0x0F) | (bp[2] << 4);
            const float* x0 = xg + (p << 5);
            const float* x1 = x0 + 16;
            if (c0 < 3840) {
                const uint8_t* pos = c_rm8[c0 >> 7];
                uint32_t m7 = uint32_t(c0 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -x0[pos[t]] : x0[pos[t]];
            } else {
                const int8_t* q = c_t1[c0 - 3840];
                acc += x0[q[0]] * float(q[2]) + x0[q[1]] * float(q[3]);
            }
            if (c1 < 3840) {
                const uint8_t* pos = c_rm8[c1 >> 7];
                uint32_t m7 = uint32_t(c1 & 127);
                uint32_t m8 = m7 | ((__popc(m7) & 1u) << 7);
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc += ((m8 >> t) & 1u) ? -x1[pos[t]] : x1[pos[t]];
            } else {
                const int8_t* q = c_t1[c1 - 3840];
                acc += x1[q[0]] * float(q[2]) + x1[q[1]] * float(q[3]);
            }
        }
        total += sc * acc;
    }
    return total;
}

// Fused native MoE forward in exact FWHT_2048 residual space (zero FP16 dequant buffer!)
// Launch: grid = T, block = 256, smem = (2048 + 512) * 4 = 10,240 B
__global__ void k_native_moe_fwd_check(
    const uint8_t* layer_blob, int kind, uint64_t exp_stride, uint64_t gate_stride,
    const float* X_fwht, int eid, float slot_w,
    const float* s512, const float* s2048,
    float* Y_fwht
) {
    int tid = threadIdx.x; // 0..255
    int t = blockIdx.x;
    __shared__ float sx[D];
    __shared__ float sh[FF];

    const float* xr = X_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) sx[i] = xr[i];
    __syncthreads();

    size_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
    size_t row_d = size_t(D / 512) * gb;
    size_t row_ff = gb;
    const uint8_t* ep = layer_blob + size_t(eid) * exp_stride;
    const uint8_t* g_base = ep;
    const uint8_t* u_base = ep + gate_stride;
    const uint8_t* d_base = ep + 2 * gate_stride;

    // 2 neurons per thread (j = tid, tid + 256)
    for (int pass = 0; pass < 2; ++pass) {
        int j = tid + pass * 256;
        float gv = (kind == KIND_E8_240_G512)
                 ? d_dot_e8_row(g_base + size_t(j) * row_d, sx, D)
                 : d_dot_bw16_row(g_base + size_t(j) * row_d, sx, D);
        float uv = (kind == KIND_E8_240_G512)
                 ? d_dot_e8_row(u_base + size_t(j) * row_d, sx, D)
                 : d_dot_bw16_row(u_base + size_t(j) * row_d, sx, D);
        float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, gv))));
        sh[j] = gv * sig * uv;
    }
    __syncthreads();
    d_smem_fwht(sh, s512, FF, 1, tid, 256);

    // 8 rows of down per thread -> raw d=2048 output in sx
    for (int pass = 0; pass < 8; ++pass) {
        int r = tid + pass * 256;
        float yv = (kind == KIND_E8_240_G512)
                 ? d_dot_e8_row(d_base + size_t(r) * row_ff, sh, FF)
                 : d_dot_bw16_row(d_base + size_t(r) * row_ff, sh, FF);
        sx[r] = yv;
    }
    __syncthreads();
    d_smem_fwht(sx, s2048, D, 1, tid, 256);

    float* yr = Y_fwht + size_t(t) * D;
    for (int i = tid; i < D; i += 256) yr[i] = sx[i] * slot_w;
}

__global__ void k_f32_to_f16(const float* src, __half* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_decode_emb_range(
    const uint8_t* emb_bytes, int hot_rows, int row_off, int n_rows, int dim, float* out_f32
) {
    int r = blockIdx.x;
    if (r >= n_rows) return;
    int tok = row_off + r;
    float* dst = out_f32 + size_t(r) * dim;
    if (tok < hot_rows) {
        int ng = dim / 256;
        const uint8_t* rp = emb_bytes + 8 + size_t(tok) * ng * 132;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            int g = i >> 8, off = i & 255, c4 = off >> 6, bit = off & 63;
            const uint8_t* gp = rp + g * 132;
            uint16_t mant; int8_t shift;
            memcpy(&mant, gp + 128, 2); memcpy(&shift, gp + 130, 1);
            uint64_t ws, b0, b1, b2;
            memcpy(&ws, gp + c4 * 8, 8); memcpy(&b0, gp + 32 + c4 * 8, 8);
            memcpy(&b1, gp + 64 + c4 * 8, 8); memcpy(&b2, gp + 96 + c4 * 8, 8);
            int mag = int(((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1) | (((b2 >> bit) & 1) << 2));
            int q = ((ws >> bit) & 1) ? -mag : mag;
            dst[i] = float(q) * ldexpf(float(mant), int(shift));
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = 0.0f;
    }
}

struct HeaderTG2N {
    uint32_t magic;
    uint32_t version;
    uint32_t d_model;
    uint32_t n_exp;
    uint32_t vocab_32k;
    uint32_t n_layers;
    uint32_t layers[N_SEL_L];
    uint32_t kinds[N_SEL_L];
    uint64_t exp_strides[N_SEL_L];
    uint64_t gate_strides[N_SEL_L];
    uint64_t byte_offsets[N_SEL_L];
    uint64_t total_bank_bytes;
    uint64_t routers_offset;
    uint64_t emb_offset;
};

} // namespace tg0b2

int main(int argc, char** argv) {
    using namespace tg0b2;
    std::string model_dir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1e-close-gap/e5_polish512_step256";
    std::string out_path = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    auto t_start = std::chrono::steady_clock::now();
    printf("=== TG0-B2 v2: FULL-RANK (r=512, 0.0000 EXTRA ERR) NATIVE BW16/E8 BANK ===\n");
    printf("[cfg] model_dir=%s\n[cfg] out=%s\n", model_dir.c_str(), out_path.c_str());

    // Upload constants & signs
    int8_t h_e8[256][8]; build_e8_i8(h_e8);
    uint8_t h_rm8[30][8]; int8_t h_t1[256][4]; build_bw16_tables(h_rm8, h_t1);
    CK(cudaMemcpyToSymbol(c_e8, h_e8, sizeof(h_e8)));
    CK(cudaMemcpyToSymbol(c_rm8, h_rm8, sizeof(h_rm8)));
    CK(cudaMemcpyToSymbol(c_t1, h_t1, sizeof(h_t1)));

    auto h_s512 = make_rademacher(FF, FWHT_SEED);
    auto h_s2048 = make_rademacher(D, FWHT_SEED);
    float *d_s512 = nullptr, *d_s2048 = nullptr;
    CK(cudaMalloc(&d_s512, FF * 4)); CK(cudaMemcpy(d_s512, h_s512.data(), FF * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_s2048, D * 4)); CK(cudaMemcpy(d_s2048, h_s2048.data(), D * 4, cudaMemcpyHostToDevice));

    cublasHandle_t cub; CB(cublasCreate(&cub));

    HeaderTG2N hdr{};
    hdr.magic = MAGIC_TG2N;
    hdr.version = VER_TG2N;
    hdr.d_model = D;
    hdr.n_exp = NE;
    hdr.vocab_32k = V32;
    hdr.n_layers = N_SEL_L;

    std::vector<std::vector<uint8_t>> blobs(N_SEL_L);
    uint64_t cur_off = 0;
    for (int si = 0; si < N_SEL_L; ++si) {
        int il = SEL_LAYERS[si];
        char fn[512];
        snprintf(fn, sizeof(fn), "%s/uorq40_moe_L%02d.bin", model_dir.c_str(), il);
        std::ifstream ifs(fn, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error(std::string("missing ") + fn);
        size_t sz = size_t(ifs.tellg()); ifs.seekg(0);
        std::vector<uint8_t> raw(sz);
        ifs.read(reinterpret_cast<char*>(raw.data()), std::streamsize(sz));
        uint32_t kind = 0; std::memcpy(&kind, raw.data() + 32, 4);
        uint64_t exp_str = 0; std::memcpy(&exp_str, raw.data() + 24, 8);
        uint64_t gb = (kind == KIND_E8_240_G512) ? 66ULL : 50ULL;
        uint64_t gate_str = uint64_t(FF) * (D / 512) * gb;
        if (sz != 64 + uint64_t(NE) * exp_str) throw std::runtime_error("unexpected shard size");

        hdr.layers[si] = uint32_t(il);
        hdr.kinds[si] = kind;
        hdr.exp_strides[si] = exp_str;
        hdr.gate_strides[si] = gate_str;
        hdr.byte_offsets[si] = cur_off;
        blobs[si].assign(raw.begin() + 64, raw.end());
        cur_off += blobs[si].size();
        printf("[LAYER %02d] slot=%d kind=%2u (%s) | exp_B=%llu | layer_B=%llu (%.2f MiB) | kept_e2=100.00%% | extra_err=0.0000\n",
               il, si, kind, kind == KIND_E8_240_G512 ? "E8  " : "BW16",
               (unsigned long long)exp_str, (unsigned long long)blobs[si].size(),
               double(blobs[si].size()) / 1048576.0);

        // Mandatory self-check on L03 E0 (E8) and L08 E0 (BW16): fused kernel vs UORQ40 ref!
        if (il == 3 || il == 8) {
            uint8_t* d_raw = nullptr;
            CK(cudaMalloc(&d_raw, sz));
            CK(cudaMemcpy(d_raw, raw.data(), sz, cudaMemcpyHostToDevice));
            int act1[NE] = {0}; act1[0] = 1;
            int* d_act = nullptr; CK(cudaMalloc(&d_act, NE * 4));
            CK(cudaMemcpy(d_act, act1, NE * 4, cudaMemcpyHostToDevice));
            std::vector<float> ones(size_t(NE) * FF * 4, 1.0f);
            float* d_sm = nullptr; CK(cudaMalloc(&d_sm, ones.size() * 4));
            CK(cudaMemcpy(d_sm, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));

            __half *d_wg16 = nullptr, *d_wu16 = nullptr, *d_wd16 = nullptr, *d_x16 = nullptr, *d_hf16 = nullptr;
            CK(cudaMalloc(&d_wg16, size_t(NE) * FF * D * 2));
            CK(cudaMalloc(&d_wu16, size_t(NE) * FF * D * 2));
            CK(cudaMalloc(&d_wd16, size_t(NE) * D * FF * 2));
            CK(cudaMalloc(&d_x16, D * 2));
            CK(cudaMalloc(&d_hf16, FF * 2));
            k_dequant_moe_mat_f16<<<dim3((FF + 127) / 128, NE), 128>>>(d_raw, int(kind), 0, exp_str, d_sm, 0, d_act, D, FF, d_wg16);
            k_dequant_moe_mat_f16<<<dim3((FF + 127) / 128, NE), 128>>>(d_raw, int(kind), gate_str, exp_str, d_sm, 0, d_act, D, FF, d_wu16);
            k_dequant_moe_mat_f16<<<dim3((D + 127) / 128, NE), 128>>>(d_raw, int(kind), 2 * gate_str, exp_str, d_sm, 0, d_act, FF, D, d_wd16);

            uint64_t rng = 0xB2F02026ULL + uint64_t(il);
            std::vector<float> x(D);
            for (int i = 0; i < D; ++i) x[i] = ((float(splitmix64(rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.5f;
            float *d_xf = nullptr, *d_g = nullptr, *d_u = nullptr, *d_h = nullptr, *d_hf = nullptr, *d_yr = nullptr, *d_yrf = nullptr, *d_yf = nullptr;
            CK(cudaMalloc(&d_xf, D * 4)); CK(cudaMemcpy(d_xf, x.data(), D * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_g, FF * 4)); CK(cudaMalloc(&d_u, FF * 4)); CK(cudaMalloc(&d_h, FF * 4));
            CK(cudaMalloc(&d_hf, FF * 4)); CK(cudaMalloc(&d_yr, D * 4)); CK(cudaMalloc(&d_yrf, D * 4)); CK(cudaMalloc(&d_yf, D * 4));

            float one = 1.0f, zero = 0.0f;
            tg0b2::k_f32_to_f16<<<(D + 255) / 256, 256>>>(d_xf, d_x16, D);
            CB(cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, FF, 1, D, &one, d_wg16, CUDA_R_16F, D, d_x16, CUDA_R_16F, D, &zero, d_g, CUDA_R_32F, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CB(cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, FF, 1, D, &one, d_wu16, CUDA_R_16F, D, d_x16, CUDA_R_16F, D, &zero, d_u, CUDA_R_32F, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_swiglu_fwd<<<(FF + 255) / 256, 256>>>(d_g, d_u, d_h, FF);
            k_fwht_batch<<<1, 128, FF * 4>>>(d_h, d_s512, d_hf, 1, FF, 1);
            tg0b2::k_f32_to_f16<<<(FF + 255) / 256, 256>>>(d_hf, d_hf16, FF);
            CB(cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, D, 1, FF, &one, d_wd16, CUDA_R_16F, FF, d_hf16, CUDA_R_16F, FF, &zero, d_yr, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_fwht_batch<<<1, 256, D * 4>>>(d_yr, d_s2048, d_yrf, 1, D, 1);

            float sw = 0.73f;
            k_native_moe_fwd_check<<<1, 256>>>(d_raw + 64, int(kind), exp_str, gate_str, d_xf, 0, sw, d_s512, d_s2048, d_yf);

            std::vector<float> h_ref(D), h_got(D);
            CK(cudaMemcpy(h_ref.data(), d_yrf, D * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_got.data(), d_yf, D * 4, cudaMemcpyDeviceToHost));
            float max_abs = 0.0f; double ref_n2 = 0.0;
            for (int i = 0; i < D; ++i) {
                float r = h_ref[i] * sw;
                max_abs = std::max(max_abs, std::fabs(r - h_got[i]));
                ref_n2 += double(r) * double(r);
            }
            printf("[SELF-CHECK] L%02d E0 (%s) fused k_native_moe_fwd vs UORQ40 ref: max_abs=%.3e (<5e-4) ref_rms=%.4f\n",
                   il, kind == KIND_E8_240_G512 ? "E8" : "BW16", max_abs, std::sqrt(ref_n2 / D));
            cudaFree(d_raw); cudaFree(d_act); cudaFree(d_sm);
            cudaFree(d_wg16); cudaFree(d_wu16); cudaFree(d_wd16); cudaFree(d_x16); cudaFree(d_hf16);
            cudaFree(d_xf); cudaFree(d_g); cudaFree(d_u); cudaFree(d_h); cudaFree(d_hf);
            cudaFree(d_yr); cudaFree(d_yrf); cudaFree(d_yf);
            if (!(max_abs < 5e-4f)) {
                fprintf(stderr, "FATAL: fused native MoE self-check failed on L%02d!\n", il);
                return 2;
            }
        }
    }
    hdr.total_bank_bytes = cur_off;

    // Extract 8 selected router keys (FWHT_2048 FP16)
    auto hot_entries = load_uorq(model_dir + "/uorq40_hot_core.bin");
    std::map<std::string, size_t> hot_idx;
    for (size_t i = 0; i < hot_entries.size(); ++i) hot_idx[hot_entries[i].name] = i;
    std::vector<__half> routers_f16(size_t(N_SEL_L) * NE * D);
    float *d_rt = nullptr, *d_rtf = nullptr;
    __half* d_rt16 = nullptr;
    CK(cudaMalloc(&d_rt, size_t(NE) * D * 4));
    CK(cudaMalloc(&d_rtf, size_t(NE) * D * 4));
    CK(cudaMalloc(&d_rt16, size_t(NE) * D * 2));
    for (int si = 0; si < N_SEL_L; ++si) {
        int il = SEL_LAYERS[si];
        char nm[64]; snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", il);
        const auto& e = hot_entries.at(hot_idx.at(nm));
        std::vector<float> wf;
        decode_int4_g256_cpu(e.data.data(), NE, D, h_s2048.data(), wf, true);
        CK(cudaMemcpy(d_rt, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice));
        k_fwht_batch<<<NE, 256, D * 4>>>(d_rt, d_s2048, d_rtf, NE, D, 1);
        tg0b2::k_f32_to_f16<<<(size_t(NE) * D + 255) / 256, 256>>>(d_rtf, d_rt16, size_t(NE) * D);
        CK(cudaMemcpy(routers_f16.data() + size_t(si) * NE * D, d_rt16, size_t(NE) * D * 2, cudaMemcpyDeviceToHost));
    }
    cudaFree(d_rt); cudaFree(d_rtf); cudaFree(d_rt16);

    // Extract V32 token_embd (FWHT_2048 FP16)
    auto voc_entries = load_uorq(model_dir + "/uorq40_vocab.bin");
    size_t emb_i = 0;
    for (size_t i = 0; i < voc_entries.size(); ++i) if (voc_entries[i].name == "token_embd.weight") { emb_i = i; break; }
    const auto& emb_e = voc_entries[emb_i];
    int emb_hot_rows = 0; std::memcpy(&emb_hot_rows, emb_e.data.data(), 4);
    uint8_t* d_emb_bytes = nullptr;
    CK(cudaMalloc(&d_emb_bytes, emb_e.data.size()));
    CK(cudaMemcpy(d_emb_bytes, emb_e.data.data(), emb_e.data.size(), cudaMemcpyHostToDevice));
    std::vector<__half> emb_f16(size_t(V32) * D);
    const int CH = 4096;
    float *d_ef = nullptr, *d_eff = nullptr;
    __half* d_e16 = nullptr;
    CK(cudaMalloc(&d_ef, size_t(CH) * D * 4));
    CK(cudaMalloc(&d_eff, size_t(CH) * D * 4));
    CK(cudaMalloc(&d_e16, size_t(CH) * D * 2));
    for (int ro = 0; ro < V32; ro += CH) {
        int nr = std::min(CH, V32 - ro);
        tg0b2::k_decode_emb_range<<<nr, 256>>>(d_emb_bytes, emb_hot_rows, ro, nr, D, d_ef);
        k_fwht_batch<<<nr, 256, D * 4>>>(d_ef, d_s2048, d_eff, nr, D, 1);
        tg0b2::k_f32_to_f16<<<(size_t(nr) * D + 255) / 256, 256>>>(d_eff, d_e16, size_t(nr) * D);
        CK(cudaMemcpy(emb_f16.data() + size_t(ro) * D, d_e16, size_t(nr) * D * 2, cudaMemcpyDeviceToHost));
    }
    cudaFree(d_emb_bytes); cudaFree(d_ef); cudaFree(d_eff); cudaFree(d_e16);
    float emb_mx = 0.0f; int emb_nnan = 0;
    for (size_t i = 0; i < emb_f16.size(); ++i) {
        float v = __half2float(emb_f16[i]);
        if (!std::isfinite(v)) emb_nnan++;
        else if (std::fabs(v) > emb_mx) emb_mx = std::fabs(v);
    }
    printf("[SELF-CHECK] V32 emb_f16 (INT4_BP_G256 -> FWHT_2048): nnan=%d max_abs=%.4f (<10.0)\n", emb_nnan, emb_mx);
    if (emb_nnan > 0 || !(emb_mx > 0.0f && emb_mx < 10.0f)) {
        fprintf(stderr, "FATAL: V32 emb_f16 sanity check failed!\n");
        return 2;
    }

    hdr.routers_offset = sizeof(HeaderTG2N) + hdr.total_bank_bytes;
    hdr.emb_offset = hdr.routers_offset + uint64_t(routers_f16.size()) * 2;

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("cannot write " + out_path);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    for (int si = 0; si < N_SEL_L; ++si) {
        ofs.write(reinterpret_cast<const char*>(blobs[si].data()), std::streamsize(blobs[si].size()));
    }
    ofs.write(reinterpret_cast<const char*>(routers_f16.data()), std::streamsize(routers_f16.size() * 2));
    ofs.write(reinterpret_cast<const char*>(emb_f16.data()), std::streamsize(emb_f16.size() * 2));
    ofs.close();

    uint64_t tot_file = hdr.emb_offset + uint64_t(emb_f16.size()) * 2;
    const uint64_t dram_up_worst = (405504ULL + 307200ULL + 307200ULL + 405504ULL) / 16ULL;
    const uint64_t dram_ro = 128ULL * 258ULL;
    const uint64_t dram_emb = 1026ULL;
    const uint64_t dram_tot = dram_up_worst + dram_ro + dram_emb;
    const uint64_t emb_2p_B = uint64_t(V32) * (uint64_t(D) / 2ULL + 2ULL);
    const uint64_t p_ro_2p_B = 512ULL * (uint64_t(D) / 2ULL + 2ULL);
    const uint64_t w_ro_2p_B = uint64_t(V32) * (512ULL / 2ULL + 2ULL);
    const uint64_t pq_codes_B = uint64_t(V32) * 64ULL;
    const uint64_t pq_cent_B = 128ULL * 16ULL * 4ULL + 128ULL * 2ULL;
    const uint64_t ro_bias_B = (uint64_t(D) + uint64_t(V32)) * 2ULL;
    const uint64_t ro_packed_B = p_ro_2p_B + w_ro_2p_B + pq_codes_B + pq_cent_B + ro_bias_B;
    const uint64_t blk_1p_B = 5ULL * (3ULL * 512ULL * (uint64_t(D) / 4ULL + 2ULL)
        + 2048ULL * (512ULL / 4ULL + 2ULL)
        + 2ULL * 512ULL * (uint64_t(D) / 4ULL + 2ULL)
        + 2048ULL * (512ULL / 4ULL + 2ULL)
        + (2ULL * uint64_t(D) + 16ULL * 9ULL + 16ULL) * 2ULL);
    const uint64_t rtr_1p_B = 4ULL * (128ULL * (uint64_t(D) / 4ULL + 2ULL)
        + 512ULL * (128ULL / 4ULL + 2ULL)
        + 512ULL * 2ULL);
    const uint64_t misc_f16_B = 12ULL * uint64_t(D) * 2ULL;
    const uint64_t hot_core_1p_B = blk_1p_B + rtr_1p_B + misc_f16_B;
    const uint64_t hot_ws_B = hot_core_1p_B + p_ro_2p_B + pq_codes_B + pq_cent_B + ro_bias_B;
    const uint64_t serve_tot_B = hdr.total_bank_bytes + emb_2p_B + ro_packed_B + hot_core_1p_B;
    printf("\n--- EXACT SERVE BUDGET (LAW 0, FULL-RANK r=512, 0.0000 EXTRA ERROR) ---\n");
    printf("  Bank (8 full layers, 2,048 exp, 6.44B frozen params): %llu B (%.2f MiB)\n",
           (unsigned long long)hdr.total_bank_bytes, double(hdr.total_bank_bytes) / 1048576.0);
    printf("  Routers (init-only FP16): %llu B (%.2f MiB) | Emb V32 FP16: %llu B (%.2f MiB; 2P serve = %llu B, %.2f MiB)\n",
           (unsigned long long)(routers_f16.size() * 2), double(routers_f16.size() * 2) / 1048576.0,
           (unsigned long long)(emb_f16.size() * 2), double(emb_f16.size() * 2) / 1048576.0,
           (unsigned long long)emb_2p_B, double(emb_2p_B) / 1048576.0);
    printf("  Readout packed (P_ro 2P + W_ro 2P + PQ codes/cent + bias): %llu B (%.2f MiB)\n",
           (unsigned long long)ro_packed_B, double(ro_packed_B) / 1048576.0);
    printf("  Hot core 1P (5 blk=%llu B + 4 rtr 1P=%llu B + misc=%llu B): %llu B (%.2f MiB)\n",
           (unsigned long long)blk_1p_B, (unsigned long long)rtr_1p_B, (unsigned long long)misc_f16_B,
           (unsigned long long)hot_core_1p_B, double(hot_core_1p_B) / 1048576.0);
    printf("  Hot working set (core 1P + P_ro 2P + PQ + bias): %llu B (%.2f MiB < 12.00 MiB)\n",
           (unsigned long long)hot_ws_B, double(hot_ws_B) / 1048576.0);
    printf("  DRAM/tok (worst-case): UpperR4_S16=%llu + PQ_M128=%llu + emb=%llu = %llu B (%.2f KiB/tok <= 128.00 KiB)\n",
           (unsigned long long)dram_up_worst, (unsigned long long)dram_ro, (unsigned long long)dram_emb,
           (unsigned long long)dram_tot, double(dram_tot) / 1024.0);
    printf("  Serve package (bank + 2P emb + PQ/2P readout + 1P hot core): %llu B (%.2f MiB, %.3f GiB < 1.000 GiB)\n",
           (unsigned long long)serve_tot_B, double(serve_tot_B) / 1048576.0, double(serve_tot_B) / 1073741824.0);
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("[SAVED] %s (%llu B, %.2f MiB) in %.2fs\n",
           out_path.c_str(), (unsigned long long)tot_file, double(tot_file) / 1048576.0, wall_s);
    printf("=== TG0B2_DONE ===\n");
    return 0;
}
