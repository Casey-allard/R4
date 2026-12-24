// =============================================================================
// UOR-R4 T7: Phase A High-Density Coding/Chat Distillation + Trainable 2P STE
//            Readout (breaks TG0-A3 3.23 ceiling) + Mixed Replay + Dual Val
//
// Extends uor_t6_s3_scale.cu cleanly (#define T6_AS_LIB) with ZERO edits to
// frozen files. Produces exact TG0-A3-compatible readout binary (0x54473033)
// so uor_tg1_export_pack, uor_t3_onepass_tile, eval_tg0c_pass1.mjs, and
// tg1b_wasm_multicore.mjs work unchanged (74.77 MiB, 113.65 KiB/tok <= 128 KiB).
//
// Pure CUDA C++17 (Law 8: Zero Python tooling).
// =============================================================================

#define T6_AS_LIB
#include "uor_t6_s3_scale.cu"

namespace t7 {
using namespace tg1;
using namespace t6;

// -----------------------------------------------------------------------------
// Race-free 2P row-wise STE quantization kernel (exact 2-plane residual ternary t1 + 0.5*t2,
// matching tg1::k_quant_2p_rows_deq and uor_tg1_export_pack, with __syncthreads() after sm[0]!)
// -----------------------------------------------------------------------------
__global__ void k_t7_quant_2p_rows_deq_out(const float* W, float* Wq_scaled, float* Wq_int, float* s_out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* wr = W + size_t(r) * cols;
    __shared__ float sm[256];
    float a = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) a += fabsf(wr[c]);
    sm[threadIdx.x] = a; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float gamma = sm[0] / float(cols), inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    __syncthreads();
    float n1 = 0.0f, d1 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        n1 += t1 * wr[c]; d1 += t1 * t1;
    }
    sm[threadIdx.x] = n1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tn1 = sm[0]; __syncthreads();
    sm[threadIdx.x] = d1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc1 = (sm[0] > 0.0f) ? (tn1 / sm[0]) : 0.0f;
    __syncthreads();
    float th2 = 0.25f * fabsf(sc1), n2 = 0.0f, d2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1, t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        float q = t1 + 0.5f * t2;
        n2 += q * wr[c]; d2 += q * q;
    }
    sm[threadIdx.x] = n2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tn2 = sm[0]; __syncthreads();
    sm[threadIdx.x] = d2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc2 = (sm[0] > 0.0f) ? (tn2 / sm[0]) : 0.0f;
    if (threadIdx.x == 0 && s_out) s_out[r] = sc2;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1, t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        float q = t1 + 0.5f * t2;
        if (Wq_int) Wq_int[size_t(r) * cols + c] = q;
        if (Wq_scaled) Wq_scaled[size_t(r) * cols + c] = q * sc2;
    }
}
__global__ void k_t7_quant_2p_rows_deq(const float* W, float* Wq, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* wr = W + size_t(r) * cols;
    float* wqr = Wq + size_t(r) * cols;
    __shared__ float sm[256];
    float a = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) a += fabsf(wr[c]);
    sm[threadIdx.x] = a; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float gamma = sm[0] / float(cols), inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    __syncthreads();
    float n1 = 0.0f, d1 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        n1 += t1 * wr[c]; d1 += t1 * t1;
    }
    sm[threadIdx.x] = n1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tn1 = sm[0]; __syncthreads();
    sm[threadIdx.x] = d1; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc1 = (sm[0] > 0.0f) ? (tn1 / sm[0]) : 0.0f;
    __syncthreads();
    float th2 = 0.25f * fabsf(sc1), n2 = 0.0f, d2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1, t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        float q = t1 + 0.5f * t2;
        n2 += q * wr[c]; d2 += q * q;
    }
    sm[threadIdx.x] = n2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tn2 = sm[0]; __syncthreads();
    sm[threadIdx.x] = d2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc2 = (sm[0] > 0.0f) ? (tn2 / sm[0]) : 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, t1 = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        float res = wr[c] - sc1 * t1, t2 = (res > th2) ? 1.0f : ((res < -th2) ? -1.0f : 0.0f);
        wqr[c] = (t1 + 0.5f * t2) * sc2;
    }
}

__global__ void k_t7_sum_rows_add(const float* G, float* db, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += G[size_t(r) * cols + c];
    db[c] += s;
}

// -----------------------------------------------------------------------------
// Trainable 2P Readout (mirrors TG0-A3 0x54473033 binary format)
// -----------------------------------------------------------------------------
struct ReadoutTrainable {
    int32_t hdr[6] = {0x54473033, V32, RO_DIM, D, PQ_B, PQ_K};
    std::vector<float> hbar, cent_orig;
    std::vector<uint8_t> codes_orig;
    ParamT P_ro, W_ro, b_vocab;
    bool loaded = false;

    static void alloc_param(ParamT& p, const std::string& nm, const std::vector<float>& init,
                            int rows, int cols, bool is_mat, bool is_q) {
        p.nm = nm; p.n = init.size(); p.rows = rows; p.cols = cols; p.is_mat = is_mat; p.is_q = is_q;
        CK(cudaMalloc(&p.w, p.n * 4)); CK(cudaMemcpy(p.w, init.data(), p.n * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.m, p.n * 4)); CK(cudaMemset(p.m, 0, p.n * 4));
        CK(cudaMalloc(&p.v, p.n * 4)); CK(cudaMemset(p.v, 0, p.n * 4));
        CK(cudaMalloc(&p.g, p.n * 4)); CK(cudaMemset(p.g, 0, p.n * 4));
        if (is_q) CK(cudaMalloc(&p.wq, p.n * 4));
    }

    void load_from_bin(const std::string& ro_path) {
        std::ifstream rfs(ro_path, std::ios::binary);
        if (!rfs) throw std::runtime_error("cannot open readout: " + ro_path);
        rfs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != 0x54473033 || hdr[2] != RO_DIM || hdr[4] != PQ_B || hdr[5] != PQ_K)
            throw std::runtime_error("unexpected tg0a3 readout header");
        hbar.resize(D);
        std::vector<float> bv(V32), P(size_t(RO_DIM) * D), W(size_t(V32) * RO_DIM);
        codes_orig.resize(size_t(V32) * PQ_B);
        cent_orig.resize(size_t(PQ_B) * PQ_K * PQ_SUB);
        rfs.read(reinterpret_cast<char*>(hbar.data()), std::streamsize(hbar.size() * 4));
        rfs.read(reinterpret_cast<char*>(bv.data()), std::streamsize(bv.size() * 4));
        rfs.read(reinterpret_cast<char*>(P.data()), std::streamsize(P.size() * 4));
        rfs.read(reinterpret_cast<char*>(W.data()), std::streamsize(W.size() * 4));
        rfs.read(reinterpret_cast<char*>(codes_orig.data()), std::streamsize(codes_orig.size()));
        rfs.read(reinterpret_cast<char*>(cent_orig.data()), std::streamsize(cent_orig.size() * 4));
        alloc_param(P_ro, "ro.P_ro", P, RO_DIM, D, true, true);
        alloc_param(W_ro, "ro.W_ro", W, V32, RO_DIM, true, true);
        alloc_param(b_vocab, "ro.b_vocab", bv, 1, V32, false, false);
        cache_2p();
        loaded = true;
    }

    void cache_2p() const {
        k_t7_quant_2p_rows_deq<<<RO_DIM, 256>>>(P_ro.w, P_ro.wq, RO_DIM, D);
        k_t7_quant_2p_rows_deq<<<V32, 256>>>(W_ro.w, W_ro.wq, V32, RO_DIM);
    }

    void zero_grads() const {
        CK(cudaMemset(P_ro.g, 0, P_ro.n * 4));
        CK(cudaMemset(W_ro.g, 0, W_ro.n * 4));
        CK(cudaMemset(b_vocab.g, 0, b_vocab.n * 4));
    }

    // Refit PQ B=128 K=16 codebook on updated W_ro (quantized 2P rows) & save TG0-A3 binary
    void save_pq_bin(const std::string& out_path, FrozenAssets& fa, bool refit_pq = true) {
        std::vector<float> h_P(P_ro.n), h_W(W_ro.n), h_b(b_vocab.n);
        CK(cudaMemcpy(h_P.data(), P_ro.w, P_ro.n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_W.data(), W_ro.w, W_ro.n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_b.data(), b_vocab.w, b_vocab.n * 4, cudaMemcpyDeviceToHost));

        std::vector<uint8_t> codes(size_t(V32) * PQ_B);
        std::vector<float> cent(size_t(PQ_B) * PQ_K * PQ_SUB);
        if (refit_pq) {
            // Compute 2P-dequantized W_ro for exact PQ k-means matching serve-time W_ro
            cache_2p();
            std::vector<float> h_Wq(W_ro.n);
            CK(cudaMemcpy(h_Wq.data(), W_ro.wq, W_ro.n * 4, cudaMemcpyDeviceToHost));
            // Deterministic Lloyd k-means per subspace b=0..127 (12 iters on V32=32768, PQ_SUB=4, PQ_K=16)
            for (int b = 0; b < PQ_B; ++b) {
                int c0 = b * PQ_SUB;
                float* cb = cent.data() + size_t(b) * PQ_K * PQ_SUB;
                // Spread deterministic initial centroids
                for (int k = 0; k < PQ_K; ++k) {
                    int vi = (k * (V32 / PQ_K) + b * 37) % V32;
                    for (int s = 0; s < PQ_SUB; ++s) cb[k * PQ_SUB + s] = h_Wq[size_t(vi) * RO_DIM + c0 + s];
                }
                std::vector<float> sum(PQ_K * PQ_SUB, 0.0f);
                std::vector<int> cnt(PQ_K, 0);
                for (int it = 0; it < 12; ++it) {
                    std::fill(sum.begin(), sum.end(), 0.0f);
                    std::fill(cnt.begin(), cnt.end(), 0);
                    for (int v = 0; v < V32; ++v) {
                        const float* x = h_Wq.data() + size_t(v) * RO_DIM + c0;
                        float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
                        int best = 0; float bd = 1e30f;
                        for (int k = 0; k < PQ_K; ++k) {
                            const float* c = cb + k * PQ_SUB;
                            float d0 = x0 - c[0], d1 = x1 - c[1], d2 = x2 - c[2], d3 = x3 - c[3];
                            float dist = d0*d0 + d1*d1 + d2*d2 + d3*d3;
                            if (dist < bd) { bd = dist; best = k; }
                        }
                        codes[size_t(v) * PQ_B + b] = uint8_t(best);
                        cnt[best]++;
                        sum[best * PQ_SUB + 0] += x0;
                        sum[best * PQ_SUB + 1] += x1;
                        sum[best * PQ_SUB + 2] += x2;
                        sum[best * PQ_SUB + 3] += x3;
                    }
                    for (int k = 0; k < PQ_K; ++k) {
                        if (cnt[k] > 0) {
                            float inv = 1.0f / float(cnt[k]);
                            for (int s = 0; s < PQ_SUB; ++s) cb[k * PQ_SUB + s] = sum[k * PQ_SUB + s] * inv;
                        }
                    }
                }
            }
            // Refresh fa.d_codes & fa.d_cent_i8 for accurate eval_val!
            CK(cudaMemcpy(fa.d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
            float* d_ct = nullptr; CK(cudaMalloc(&d_ct, size_t(PQ_K) * PQ_SUB * 4));
            for (int b = 0; b < PQ_B; ++b) {
                CK(cudaMemcpy(d_ct, cent.data() + size_t(b) * PQ_K * PQ_SUB, size_t(PQ_K) * PQ_SUB * 4, cudaMemcpyHostToDevice));
                k_quant_int8_sym<<<1, 256>>>(d_ct, fa.d_cent_i8 + size_t(b) * PQ_K * PQ_SUB, PQ_K * PQ_SUB);
            }
            cudaFree(d_ct);
            codes_orig = codes;
            cent_orig = cent;
        } else {
            codes = codes_orig;
            cent = cent_orig;
        }

        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("cannot write readout: " + out_path);
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(hbar.data()), std::streamsize(hbar.size() * 4));
        ofs.write(reinterpret_cast<const char*>(h_b.data()), std::streamsize(h_b.size() * 4));
        ofs.write(reinterpret_cast<const char*>(h_P.data()), std::streamsize(h_P.size() * 4));
        ofs.write(reinterpret_cast<const char*>(h_W.data()), std::streamsize(h_W.size() * 4));
        ofs.write(reinterpret_cast<const char*>(codes.data()), std::streamsize(codes.size()));
        ofs.write(reinterpret_cast<const char*>(cent.data()), std::streamsize(cent.size() * 4));
    }

    void sync_into_fa(FrozenAssets& fa, bool ste_2p) {
        if (ste_2p) cache_2p();
        const float* p_src = ste_2p ? P_ro.wq : P_ro.w;
        const float* w_src = ste_2p ? W_ro.wq : W_ro.w;
        CK(cudaMemcpy(fa.d_P_ro_2p, p_src, P_ro.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(fa.d_W_ro_2p, w_src, W_ro.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(fa.d_bvocab, b_vocab.w, b_vocab.n * 4, cudaMemcpyDeviceToDevice));
        // Also keep INT4-quantized mirrors updated for eval_val(int4_ro=true)! (race-free!)
        k_t7_quant_2p_rows_deq_out<<<RO_DIM, 256>>>(P_ro.w, fa.d_P_ro_2p, fa.d_P_ro_int, fa.d_P_ro_s, RO_DIM, D);
        k_t7_quant_2p_rows_deq_out<<<V32, 256>>>(W_ro.w, fa.d_W_ro_2p, fa.d_W_ro_int, fa.d_W_ro_s, V32, RO_DIM);
    }
};

static void t7_full_bwd(
    const TG1Model& M, const FrozenAssets& fa, const ReadoutTrainable* ro,
    T6Workspace& W, const SeqMeta& sm, const RunCfg& cfg, int l_max,
    bool ste_1p, bool run_mtp, bool unfreeze_ro
) {
    int T = sm.T, T_up = sm.T_up;
    const float* P_use = unfreeze_ro ? ro->P_ro.wq : fa.d_P_ro_2p;
    const float* W_use = unfreeze_ro ? ro->W_ro.wq : fa.d_W_ro_2p;
    if (unfreeze_ro) {
        // Recompute clean hc_main & Z_main (since MTP overwrites W.hc)
        k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.h_final, fa.d_hbar, W.hc, T, D);
        gemm_f32(M.cub, W.hc, P_use, W.Z, T, RO_DIM, D);
        gemm_at_b_add(M.cub, W.logits, W.Z, ro->W_ro.g, T, V32, RO_DIM, 1.0f);
        k_t7_sum_rows_add<<<(V32 + 255)/256, 256>>>(W.logits, ro->b_vocab.g, T, V32);
    }
    gemm_a_b_add(M.cub, W.logits, W_use, W.d_Z, T, RO_DIM, V32, 0.0f);
    if (unfreeze_ro) {
        gemm_at_b_add(M.cub, W.d_Z, W.hc, ro->P_ro.g, T, RO_DIM, D, 1.0f);
    }
    gemm_a_b_add(M.cub, W.d_Z, P_use, W.d_H, T, D, RO_DIM, 0.0f);

    CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
    if (run_mtp && cfg.use_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            if (unfreeze_ro) {
                k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.mtpa[k].h_mtp, fa.d_hbar, W.hc, T, D);
                gemm_at_b_add(M.cub, W.mtpa[k].logits, W.mtpa[k].Z, ro->W_ro.g, T, V32, RO_DIM, 1.0f);
                k_t7_sum_rows_add<<<(V32 + 255)/256, 256>>>(W.mtpa[k].logits, ro->b_vocab.g, T, V32);
            }
            gemm_a_b_add(M.cub, W.mtpa[k].logits, W_use, W.d_Z, T, RO_DIM, V32, 0.0f);
            if (unfreeze_ro) {
                gemm_at_b_add(M.cub, W.d_Z, W.hc, ro->P_ro.g, T, RO_DIM, D, 1.0f);
            }
            gemm_a_b_add(M.cub, W.d_Z, P_use, W.d_buf1, T, D, RO_DIM, 0.0f);
            k_mtp_res_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_buf1, W.mtpa[k].bout, M.mtp[k].sc->w, W.d_H, W.d_mtp_b, M.mtp[k].sc->g, T, D);
            gemm_at_b_add(M.cub, W.d_mtp_b, W.mtpa[k].h, M.mtp[k].B->g, T, D, MTP_R, 1.0f);
            gemm_a_b_add(M.cub, W.d_mtp_b, get_w_cached(M.mtp[k].B, ste_1p), W.d_mtp_h, T, MTP_R, D, 0.0f);
            k_relu2_bwd<<<(size_t(T)*MTP_R + 255)/256, 256>>>(W.d_mtp_h, W.mtpa[k].pre, W.d_mtp_pre, size_t(T)*MTP_R);
            gemm_at_b_add(M.cub, W.d_mtp_pre, W.h_norm, M.mtp[k].A->g, T, MTP_R, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_mtp_pre, get_w_cached(M.mtp[k].A, ste_1p), W.d_buf0, T, D, MTP_R, 1.0f);
        }
    }
    k_affine_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, W.h_norm, M.sc_out->w, W.d_buf1, M.sc_out->g, M.b_out->g, T, D);
    tg1::k_add_inplace<<<(size_t(T)*D + 255)/256, 256>>>(W.d_buf0, W.d_buf1, size_t(T)*D);
    CK(cudaMemset(W.d_buf1, 0, size_t(T)*D*4));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_buf0, W.ba_top[1].out, M.ln_out->w, W.ir_out, W.d_buf1, M.ln_out->g, T, D);
    CK(cudaMemcpy(W.d_H, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));

    const float* top1_in = cfg.use_2i2i ? W.ma[N_UP_M].out : W.ba_top[0].out;
    t6_block_bwd(M.cub, M.blk[4], W.ba_top[1], W, top1_in, W.d_H, W.d_buf0, T,
                 sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);
    if (cfg.use_2i2i) {
        t6_moe_2i2i_bwd(M.cub, M.moe[N_UP_M], W.ma[N_UP_M], W, W.ba_top[0].out, W.d_buf0, W.d_buf1, T, ste_1p);
        CK(cudaMemcpy(W.d_buf0, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    }
    t6_block_bwd(M.cub, M.blk[3], W.ba_top[0], W, W.h_inj, W.d_buf0, W.d_H, T,
                 sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);

    CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
    CK(cudaMemset(W.d_Xup, 0, size_t(T_up)*D*4));
    k_causal_inject_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_H, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.d_buf0, W.d_Xup, M.w_up_inj->g, T, D);
    CK(cudaMemcpy(W.d_H, W.d_buf0, size_t(T)*D*4, cudaMemcpyDeviceToDevice));

    for (int m = N_UP_M - 1; m >= 0; --m) {
        if (cfg.use_2i2i) {
            t6_moe_2i2i_bwd(M.cub, M.moe[m], W.ma[m], W, W.ma[m].pre_moe, W.d_Xup, W.d_buf_up, T_up, ste_1p);
        } else {
            CK(cudaMemcpy(W.d_buf_up, W.d_Xup, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
        if (cfg.use_cl06_dyn) {
            k_cl06_blend_bwd<<<T_up, 256>>>(W.d_buf_up, W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g,
                                            W.d_Xup, W.d_buf_cl, W.d_cl_g, T_up, D);
            CK(cudaMemset(W.d_cl_logits, 0, size_t(T_up)*N_CL*4));
            k_cl06_route_bwd<<<T_up, 1>>>(W.d_cl_g, W.ba_up[m].cl_g, W.ba_up[m].cl_f, W.d_cl_logits, T_up);
            gemm_at_b_add(M.cub, W.d_cl_logits, W.h_up_cur[m], M.clr[m].W_cl->g, T_up, N_CL, D, 1.0f);
            gemm_a_b_add(M.cub, W.d_cl_logits, get_w_cached(M.clr[m].W_cl, ste_1p), W.d_Xup, T_up, D, N_CL, 1.0f);
            k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 0);
            t6_block_bwd(M.cub, M.blk[1 + (m & 1)], W.ba_up[m], W, W.ba_up[m].x_in_cl, W.d_buf_up, W.d_buf_cl, T_up,
                         sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);
            k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_cl, W.ba_up[m].cl_f, W.d_buf_up, T_up, D, 1);
            tg1::k_add_inplace<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_Xup, W.d_buf_up, size_t(T_up)*D);
        } else {
            k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_up, W.d_buf_cl, T_up, D, M.static_frames[m]);
            t6_block_bwd(M.cub, M.blk[1 + (m & 1)], W.ba_up[m], W, W.ba_up[m].x_in_cl, W.d_buf_cl, W.d_buf_up, T_up,
                         sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);
            k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.d_buf_up, W.d_Xup, T_up, D, M.static_inv[m]);
        }
    }
    k_chunk_pool_bwd<<<(size_t(T)*D + 255)/256, 256>>>(W.d_Xup, W.d_H, T_up, D);
    t6_block_bwd(M.cub, M.blk[0], W.ba_bot, W, W.emb, W.d_H, W.d_buf0, T,
                 sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs, ste_1p, l_max, cfg.s3_sob, cfg.use_rotor);
}

static int count_uord_shards(const std::string& dir) {
    int n = 0;
    while (true) {
        char fn[512]; snprintf(fn, sizeof(fn), "%s/shard-%06d.uord", dir.c_str(), n);
        std::ifstream f(fn, std::ios::binary);
        if (!f) break;
        n++;
    }
    return n;
}

// -----------------------------------------------------------------------------
// Stage 1: --mode verify (Central-FD gradcheck on P_ro, W_ro, b_vocab + trunk!)
// -----------------------------------------------------------------------------
static int run_verify(const std::string& bank_path, const std::string& ro_path) {
    printf("=== T7 VERIFY: UNFREEZE-READOUT CENTRAL-FD GRADCHECK ===\n");
    FrozenAssets fa; fa.load(bank_path, ro_path);
    ReadoutTrainable ro; ro.load_from_bin(ro_path);
    TG1Model M; M.init();
    RunCfg cfg; cfg.s3_sob = 0.0f;
    const int Bv = 2, Sv = 64, Tv = Bv * Sv;
    T6Workspace W; W.alloc_t6(Tv);
    SeqMeta sm; sm.alloc_max(Tv, Bv);
    sm.upload({0, Sv}, {Sv, Sv}, Tv);

    std::vector<int> toks(Tv), tgt(Tv), valid(Tv, 1);
    std::vector<int> tgt_m[N_MTP], val_m[N_MTP];
    for (int k = 0; k < N_MTP; ++k) { tgt_m[k].assign(Tv, 0); val_m[k].assign(Tv, 0); }
    for (int t = 0; t < Tv; ++t) { toks[t] = (t * 97 + 13) % 30000; tgt[t] = ((t + 1) * 97 + 13) % 30000; }
    valid[Sv - 1] = 0; valid[Tv - 1] = 0;
    for (int b = 0; b < Bv; ++b) for (int p = 0; p < Sv; ++p) for (int k = 0; k < N_MTP; ++k)
        if (p + 2 + k < Sv) { tgt_m[k][b*Sv+p] = toks[b*Sv+p+2+k]; val_m[k][b*Sv+p] = 1; }
    std::vector<uint32_t> cids(size_t(Tv)*16); std::vector<int16_t> q88(size_t(Tv)*16);
    for (int t = 0; t < Tv; ++t) for (int k = 0; k < 16; ++k) { cids[t*16+k] = (tgt[t] + k * 7) % 32000; q88[t*16+k] = int16_t(-k * 128); }
    int *d_toks, *d_tgt, *d_val, *d_tm[N_MTP], *d_vm[N_MTP]; uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, Tv*4)); CK(cudaMemcpy(d_toks, toks.data(), Tv*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tgt, Tv*4));  CK(cudaMemcpy(d_tgt, tgt.data(), Tv*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_val, Tv*4));  CK(cudaMemcpy(d_val, valid.data(), Tv*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_cids, cids.size()*4)); CK(cudaMemcpy(d_cids, cids.data(), cids.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_q88, q88.size()*2));   CK(cudaMemcpy(d_q88, q88.data(), q88.size()*2, cudaMemcpyHostToDevice));
    for (int k = 0; k < N_MTP; ++k) {
        CK(cudaMalloc(&d_tm[k], Tv*4)); CK(cudaMemcpy(d_tm[k], tgt_m[k].data(), Tv*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_vm[k], Tv*4)); CK(cudaMemcpy(d_vm[k], val_m[k].data(), Tv*4, cudaMemcpyHostToDevice));
    }
    float inv_nv = 1.0f / float(Tv - Bv);
    CB(cublasSetMathMode(M.cub, CUBLAS_DEFAULT_MATH));

    auto eval_l = [&](bool bwd, bool freeze) -> double {
        // Copy raw FP32 weights (smooth mode for FD check!)
        CK(cudaMemcpy(ro.P_ro.wq, ro.P_ro.w, ro.P_ro.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(ro.W_ro.wq, ro.W_ro.w, ro.W_ro.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(fa.d_P_ro_2p, ro.P_ro.w, ro.P_ro.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(fa.d_W_ro_2p, ro.W_ro.w, ro.W_ro.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(fa.d_bvocab, ro.b_vocab.w, ro.b_vocab.n * 4, cudaMemcpyDeviceToDevice));
        t6_full_fwd(M, fa, W, sm, d_toks, cfg, 8, false, false, true, freeze, 0);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_uord_kl_ce_bwd<<<Tv, 256>>>(W.logits, d_tgt, d_val, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, nullptr, Tv);
        for (int k = 0; k < N_MTP; ++k)
            k_ce_only_bwd<<<Tv, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], cfg.mtp_w / float(Tv - Bv*(2+k)), W.d_loss, Tv);
        double l = 0; CK(cudaMemcpy(&l, W.d_loss, 8, cudaMemcpyDeviceToHost));
        if (bwd) {
            M.zero_grads(); ro.zero_grads();
            t7_full_bwd(M, fa, &ro, W, sm, cfg, 8, false, true, true);
        }
        return l;
    };

    // Race-free repeatability check on k_t7_quant_2p_rows_deq
    ro.cache_2p();
    std::vector<float> q1(ro.P_ro.n), q2(ro.P_ro.n);
    CK(cudaMemcpy(q1.data(), ro.P_ro.wq, ro.P_ro.n * 4, cudaMemcpyDeviceToHost));
    ro.cache_2p();
    CK(cudaMemcpy(q2.data(), ro.P_ro.wq, ro.P_ro.n * 4, cudaMemcpyDeviceToHost));
    bool q_rep = (q1 == q2);
    printf("[2P-QUANT-REPEAT] %s\n", q_rep ? "PASS (bit-exact)" : "FAIL");

    (void)eval_l(true, false);
    auto argmax_g = [&](const ParamT* p) -> size_t {
        std::vector<float> hg(p->n); CK(cudaMemcpy(hg.data(), p->g, p->n * 4, cudaMemcpyDeviceToHost));
        size_t bi = 0; float bv = -1.0f;
        for (size_t i = 0; i < p->n; ++i) if (std::fabs(hg[i]) > bv) { bv = std::fabs(hg[i]); bi = i; }
        return bi;
    };
    struct Fdc { const char* lbl; ParamT* p; float eps; double tol; };
    std::vector<Fdc> fds = {
        {"ro.P_ro[max]", &ro.P_ro, 5e-3f, 0.02},
        {"ro.W_ro[max]", &ro.W_ro, 5e-3f, 0.02},
        {"ro.b_vocab[max]", &ro.b_vocab, 5e-3f, 0.02},
        {"b0.g_s3[max]", M.blk[0].g_s3, 2e-4f, 0.02},
        {"m4.U[max]", M.moe[4].U, 5e-3f, 0.03},
        {"m4.V[max]", M.moe[4].V, 5e-3f, 0.03},
        {"w_up_inj[max]", M.w_up_inj, 5e-3f, 0.02}
    };
    int pass = 0;
    for (auto& f : fds) {
        size_t idx = argmax_g(f.p);
        float ga = 0, w0 = 0;
        CK(cudaMemcpy(&ga, f.p->g + idx, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&w0, f.p->w + idx, 4, cudaMemcpyDeviceToHost));
        float wp = w0 + f.eps, wm = w0 - f.eps;
        CK(cudaMemcpy(f.p->w + idx, &wp, 4, cudaMemcpyHostToDevice)); double lp = eval_l(false, true);
        CK(cudaMemcpy(f.p->w + idx, &wm, 4, cudaMemcpyHostToDevice)); double lm = eval_l(false, true);
        CK(cudaMemcpy(f.p->w + idx, &w0, 4, cudaMemcpyHostToDevice));
        double gf = (lp - lm) / (2.0 * f.eps);
        double rel = std::fabs(double(ga) - gf) / std::max(1e-5, std::max(std::fabs(double(ga)), std::fabs(gf)));
        bool ok = (rel < f.tol); if (ok) pass++;
        printf("  [%s] %-16s ana=%+.5e fd=%+.5e rel=%.3e\n", ok ? "PASS" : "FAIL", f.lbl, double(ga), gf, rel);
    }
    printf("[T7-FD] %d/%zu %s\n", pass, fds.size(), (pass == int(fds.size()) && q_rep) ? "PASS" : "FAIL");
    if (!q_rep || pass != int(fds.size())) return 2;
    printf("=== T7_VERIFY_PASS ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Stage 2: --mode train (CodeChat UORD + Replay + Unfrozen 2P Readout + Dual Val)
// -----------------------------------------------------------------------------
static int run_train(
    const std::string& bank_path, const std::string& ro_path,
    const std::string& uord_dir, const std::string& replay_dir, float replay_frac,
    const std::string& prose_data, const std::string& code_data, uint64_t code_val_off,
    const std::string& init_ckpt, const std::string& out_ckpt, const std::string& out_ro,
    int B, int max_steps, int eval_every, float lr_peak, float lr_min, int warmup_steps,
    float ro_lr_mult, bool unfreeze_ro, int start_shard, float kl_alpha
) {
    int n_main = count_uord_shards(uord_dir);
    int n_rep = replay_dir.empty() ? 0 : count_uord_shards(replay_dir);
    if (n_main <= 0) { fprintf(stderr, "FATAL: no shards in %s\n", uord_dir.c_str()); return 1; }
    printf("=== T7 CODECHAT S^3 TRAIN (B=%d steps=%d lr=%.2e->%.2e ro_mult=%.2f unfreeze_ro=%d kl_alpha=%.2f warmup=%d) ===\n",
           B, max_steps, lr_peak, lr_min, ro_lr_mult, int(unfreeze_ro), kl_alpha, warmup_steps);
    printf("  main_uord=%s (%d shards) | replay_uord=%s (%d shards, frac=%.2f)\n",
           uord_dir.c_str(), n_main, replay_dir.c_str(), n_rep, replay_frac);

    FrozenAssets fa; fa.load(bank_path, ro_path);
    ReadoutTrainable ro; ro.load_from_bin(ro_path);
    if (unfreeze_ro) ro.sync_into_fa(fa, true);

    TG1Model M; M.init();
    if (!init_ckpt.empty()) { M.load_ckpt(init_ckpt); printf("[INIT] resumed from %s\n", init_ckpt.c_str()); }

    RunCfg cfg; cfg.s3_grow[0] = 0; cfg.s3_grow[1] = 0; cfg.s3_grow[2] = 0;
    const int S = 512, T = B * S;
    T6Workspace W; W.alloc_t6(T);
    SeqMeta sm; sm.alloc_max(T, B);

    auto val_prose = load_val_seqs(prose_data, 654250223ULL, 4096, 512);
    std::vector<std::vector<int>> val_code;
    if (!code_data.empty()) val_code = load_val_seqs(code_data, code_val_off, 4096, 512);
    printf("[VAL] prose=%zu seqs | code=%zu seqs (off=%llu)\n", val_prose.size(), val_code.size(), (unsigned long long)code_val_off);

    UordStream us_main; us_main.dir = uord_dir; us_main.n_shards = n_main; us_main.open_shard(start_shard);
    UordStream us_rep;
    if (n_rep > 0 && replay_frac > 0.0f) { us_rep.dir = replay_dir; us_rep.n_shards = n_rep; us_rep.open_shard(0); }

    UordBatch ub;
    int *d_toks, *d_tgt, *d_valid, *d_tm[N_MTP], *d_vm[N_MTP];
    uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMalloc(&d_valid, T*4));
    CK(cudaMalloc(&d_cids, size_t(T)*16*4)); CK(cudaMalloc(&d_q88, size_t(T)*16*2));
    for (int k = 0; k < N_MTP; ++k) { CK(cudaMalloc(&d_tm[k], T*4)); CK(cudaMalloc(&d_vm[k], T*4)); }

    auto do_eval = [&](int st, double el, uint64_t tot_tok, bool save_ro_pq) -> double {
        if (unfreeze_ro) {
            ro.sync_into_fa(fa, true);
            if (save_ro_pq) ro.save_pq_bin(out_ro + ".tmp", fa, true);
        }
        auto vp = eval_val(M, fa, W, sm, val_prose, cfg, 8, true);
        double score = vp.dense_2p;
        if (!val_code.empty()) {
            auto vc = eval_val(M, fa, W, sm, val_code, cfg, 8, true);
            score = vc.dense_2p + 0.25 * vp.dense_2p;
            printf("[EVAL] t=%5ds step=%4d tok=%8llu tps=%7.1f | CODE d2P=%.4f pq=%.4f top1=%5.2f%% top5=%5.2f%% mtp=%.1f/%.1f/%.1f%% | PROSE d2P=%.4f pq=%.4f top1=%5.2f%%\n",
                   int(el), st, (unsigned long long)tot_tok, double(tot_tok)/std::max(0.1, el),
                   vc.dense_2p, vc.pq_hyb, vc.top1, vc.top5, vc.mtp_t1[0], vc.mtp_t1[1], vc.mtp_t1[2],
                   vp.dense_2p, vp.pq_hyb, vp.top1);
        } else {
            printf("[EVAL] t=%5ds step=%4d tok=%8llu tps=%7.1f | PROSE d2P=%.4f pq=%.4f top1=%5.2f%% top5=%5.2f%%\n",
                   int(el), st, (unsigned long long)tot_tok, double(tot_tok)/std::max(0.1, el),
                   vp.dense_2p, vp.pq_hyb, vp.top1, vp.top5);
        }
        fflush(stdout);
        return score;
    };

    double best_score = do_eval(0, 0.0, 0, false);
    M.save_ckpt(out_ckpt);
    if (unfreeze_ro) ro.save_pq_bin(out_ro, fa, true);

    auto t0 = std::chrono::steady_clock::now();
    int step = 0; uint64_t total_tok = 0, code_tok = 0, rep_tok = 0;
    double sum_loss = 0.0, sum_ce = 0.0, sum_mtp = 0.0; int log_cnt = 0;
    int log_every = std::max(50, eval_every / 5);
    uint64_t rng = 0x77C0DE2026ULL;

    while (step < max_steps) {
        double u = double(splitmix64(rng) & 0xFFFFFFu) / 16777216.0;
        bool use_rep = (n_rep > 0 && u < double(replay_frac));
        if (use_rep) us_rep.next_batch(B, S, ub); else us_main.next_batch(B, S, ub);

        int nv = 0; for (int x : ub.valid) nv += x;
        if (nv < 16) continue;
        float inv_nv = 1.0f / float(nv);
        CK(cudaMemcpy(d_toks, ub.toks.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, ub.tgt.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_valid, ub.valid.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cids, ub.cids.data(), size_t(T)*16*4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_q88, ub.q88.data(), size_t(T)*16*2, cudaMemcpyHostToDevice));
        int nv_m[N_MTP] = {};
        for (int k = 0; k < N_MTP; ++k) {
            for (int x : ub.val_mtp[k]) nv_m[k] += x;
            CK(cudaMemcpy(d_tm[k], ub.tgt_mtp[k].data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vm[k], ub.val_mtp[k].data(), T*4, cudaMemcpyHostToDevice));
        }

        if (unfreeze_ro) {
            ro.cache_2p();
            CK(cudaMemcpy(fa.d_P_ro_2p, ro.P_ro.wq, ro.P_ro.n * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(fa.d_W_ro_2p, ro.W_ro.wq, ro.W_ro.n * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(fa.d_bvocab, ro.b_vocab.w, ro.b_vocab.n * 4, cudaMemcpyDeviceToDevice));
        }

        sm.upload(ub.soff, ub.slen, T);
        t6_full_fwd(M, fa, W, sm, d_toks, cfg, 8, true, true, true, false, 0);
        CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_mtp_loss, 0, 8));
        k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, inv_nv, kl_alpha, W.d_loss, W.d_ce, T);
        for (int k = 0; k < N_MTP; ++k) if (nv_m[k] > 0)
            k_ce_only_bwd<<<T, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], cfg.mtp_w / float(nv_m[k]), W.d_mtp_loss, T);
        double hl = 0.0, hc = 0.0, hm = 0.0;
        CK(cudaMemcpy(&hl, W.d_loss, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hc, W.d_ce, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hm, W.d_mtp_loss, 8, cudaMemcpyDeviceToHost));
        if (!std::isfinite(hl) || !std::isfinite(hm)) {
            fprintf(stderr, "FATAL: NaN/Inf loss at step %d (hl=%g hm=%g)!\n", step, hl, hm);
            return 3;
        }
        M.zero_grads();
        if (unfreeze_ro) ro.zero_grads();
        t7_full_bwd(M, fa, unfreeze_ro ? &ro : nullptr, W, sm, cfg, 8, true, true, unfreeze_ro);

        for (int m = 0; m < N_UP_M; ++m)
            k_update_bias_bal<<<1, N_CL>>>(M.clr[m].d_bias, M.clr[m].d_hits, N_CL, T / CHUNK_S, 5e-3f);
        for (int b = 0; b < N_MOE_B; ++b) {
            int ns = ((b < N_UP_M) ? (T / CHUNK_S) : T) * K_MOE;
            k_update_bias_bal<<<1, N_2I>>>(M.moe[b].d_b1, M.moe[b].d_h1, N_2I, ns, 3e-3f);
            k_update_bias_bal<<<1, N_2I>>>(M.moe[b].d_b2, M.moe[b].d_h2, N_2I, ns, 3e-3f);
        }

        CK(cudaMemset(W.d_gnorm, 0, 8));
        for (const auto& p : M.all_p) k_sum_sq_d<<<std::min<size_t>(64, (p.n+255)/256), 256>>>(p.g, p.n, W.d_gnorm);
        if (unfreeze_ro) {
            k_sum_sq_d<<<std::min<size_t>(64, (ro.P_ro.n+255)/256), 256>>>(ro.P_ro.g, ro.P_ro.n, W.d_gnorm);
            k_sum_sq_d<<<std::min<size_t>(64, (ro.W_ro.n+255)/256), 256>>>(ro.W_ro.g, ro.W_ro.n, W.d_gnorm);
            k_sum_sq_d<<<std::min<size_t>(64, (ro.b_vocab.n+255)/256), 256>>>(ro.b_vocab.g, ro.b_vocab.n, W.d_gnorm);
        }
        double g2 = 0.0; CK(cudaMemcpy(&g2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
        float gnorm = float(std::sqrt(g2));
        float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f / gnorm) : (std::isfinite(gnorm) ? 1.0f : 0.0f);

        step++; total_tok += uint64_t(nv);
        if (use_rep) rep_tok += uint64_t(nv); else code_tok += uint64_t(nv);
        float prog = float(std::min(1.0, double(std::max(0, step - warmup_steps)) / double(std::max(1, max_steps - warmup_steps))));
        float lr = (step < warmup_steps)
            ? (lr_peak * float(step) / float(std::max(1, warmup_steps)))
            : (lr_min + 0.5f * (lr_peak - lr_min) * (1.0f + std::cos(3.14159265f * prog)));
        float bc1 = 1.0f - std::pow(0.9f, float(step));
        float bc2 = 1.0f - std::pow(0.999f, float(step));
        for (auto& p : M.all_p) {
            float wd = p.is_mat ? 0.01f : 0.0f;
            k_adamw_vec<<<(p.n + 255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, lr, wd, bc1, bc2, gscale);
        }
        if (unfreeze_ro) {
            float rlr = lr * ro_lr_mult;
            k_adamw_vec<<<(ro.P_ro.n + 255)/256, 256>>>(ro.P_ro.w, ro.P_ro.m, ro.P_ro.v, ro.P_ro.g, ro.P_ro.n, rlr, 0.01f, bc1, bc2, gscale);
            k_adamw_vec<<<(ro.W_ro.n + 255)/256, 256>>>(ro.W_ro.w, ro.W_ro.m, ro.W_ro.v, ro.W_ro.g, ro.W_ro.n, rlr, 0.01f, bc1, bc2, gscale);
            k_adamw_vec<<<(ro.b_vocab.n + 255)/256, 256>>>(ro.b_vocab.w, ro.b_vocab.m, ro.b_vocab.v, ro.b_vocab.g, ro.b_vocab.n, rlr, 0.0f, bc1, bc2, gscale);
        }
        sum_loss += hl; sum_ce += hc; sum_mtp += hm; log_cnt++;

        if (step % log_every == 0 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[TRAIN] step=%4d t=%6.1fs tok=%8llu (code=%llu rep=%llu) tps=%7.1f | loss=%.4f ce=%.4f mtp=%.4f gnorm=%.2f lr=%.2e\n",
                   step, el, (unsigned long long)total_tok, (unsigned long long)code_tok, (unsigned long long)rep_tok,
                   double(total_tok)/std::max(0.1, el), sum_loss/log_cnt, sum_ce/log_cnt, sum_mtp/log_cnt, gnorm, lr);
            sum_loss = 0.0; sum_ce = 0.0; sum_mtp = 0.0; log_cnt = 0; fflush(stdout);
        }
        if (step % eval_every == 0 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double sc = do_eval(step, el, total_tok, false);
            M.save_ckpt(out_ckpt + ".last");
            if (sc < best_score) {
                best_score = sc;
                M.save_ckpt(out_ckpt);
                if (unfreeze_ro) ro.save_pq_bin(out_ro, fa, true);
                printf("[CKPT] saved best score=%.4f -> %s%s\n", best_score, out_ckpt.c_str(), unfreeze_ro ? (" + " + out_ro).c_str() : "");
            }
        }
    }
    if (unfreeze_ro) {
        // Reload best readout? Best is already saved to out_ro; just log summary.
        printf("[DONE] best_score=%.4f out_ckpt=%s out_ro=%s\n", best_score, out_ckpt.c_str(), out_ro.c_str());
    } else {
        printf("[DONE] best_score=%.4f out_ckpt=%s\n", best_score, out_ckpt.c_str());
    }
    printf("=== T7_TRAIN_DONE ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Stage 4: --mode sft-rlvr (Compiler-Verified Rollout SFT/Polish + Prose Replay)
// -----------------------------------------------------------------------------
struct TokSeq { std::vector<int> ids; int prompt_len = 0; };
static int run_sft_rlvr(
    const std::string& bank_path, const std::string& ro_path,
    const std::string& rollouts_jsonl, const std::string& replay_dir, float replay_frac,
    const std::string& prose_data, const std::string& code_data, uint64_t code_val_off,
    const std::string& init_ckpt, const std::string& out_ckpt,
    int max_steps, int eval_every, float lr_peak, float lr_min, int warmup_steps
) {
    // Minimal JSONL integer-array loader (Zero Python, Law 8)
    std::vector<TokSeq> pos_seqs;
    {
        std::ifstream ifs(rollouts_jsonl);
        if (!ifs) { fprintf(stderr, "FATAL: cannot open %s\n", rollouts_jsonl.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            if (line.find("\"passed\":true") == std::string::npos && line.find("\"passed\": true") == std::string::npos) continue;
            auto ids = json_get_int_arr(line, "tokens");
            int pl = json_get_int(line, "prompt_len", 0);
            if (ids.size() >= 12 && pl >= 0 && pl < int(ids.size()) - 2) {
                if (ids.size() > 512) ids.resize(512);
                pos_seqs.push_back({std::move(ids), pl});
            }
        }
    }
    if (pos_seqs.empty()) { fprintf(stderr, "FATAL: 0 passing rollouts in %s\n", rollouts_jsonl.c_str()); return 1; }
    printf("=== T7 VERIFIED-ROLLOUT POLISH (passing_seqs=%zu steps=%d lr=%.2e->%.2e replay=%.2f) ===\n",
           pos_seqs.size(), max_steps, lr_peak, lr_min, replay_frac);

    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init();
    M.load_ckpt(init_ckpt);
    RunCfg cfg; cfg.s3_grow[0] = 0; cfg.s3_grow[1] = 0; cfg.s3_grow[2] = 0;
    const int B = 8, S = 512, T = B * S;
    T6Workspace W; W.alloc_t6(T);
    SeqMeta sm; sm.alloc_max(T, B);
    auto val_prose = load_val_seqs(prose_data, 654250223ULL, 4096, 512);
    auto val_code = code_data.empty() ? std::vector<std::vector<int>>{} : load_val_seqs(code_data, code_val_off, 4096, 512);

    int n_rep = replay_dir.empty() ? 0 : count_uord_shards(replay_dir);
    UordStream us_rep;
    if (n_rep > 0 && replay_frac > 0.0f) { us_rep.dir = replay_dir; us_rep.n_shards = n_rep; us_rep.open_shard(0); }
    UordBatch ub;

    int *d_toks, *d_tgt, *d_val; uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMalloc(&d_val, T*4));
    CK(cudaMalloc(&d_cids, size_t(T)*16*4)); CK(cudaMalloc(&d_q88, size_t(T)*16*2));

    auto do_eval = [&](int st) -> double {
        auto vp = eval_val(M, fa, W, sm, val_prose, cfg, 8, true);
        double sc = vp.dense_2p;
        if (!val_code.empty()) {
            auto vc = eval_val(M, fa, W, sm, val_code, cfg, 8, true);
            sc = vc.dense_2p + 0.25 * vp.dense_2p;
            printf("[EVAL-RLVR] step=%4d | CODE d2P=%.4f top1=%5.2f%% | PROSE d2P=%.4f top1=%5.2f%%\n",
                   st, vc.dense_2p, vc.top1, vp.dense_2p, vp.top1);
        } else {
            printf("[EVAL-RLVR] step=%4d | PROSE d2P=%.4f top1=%5.2f%%\n", st, vp.dense_2p, vp.top1);
        }
        fflush(stdout);
        return sc;
    };
    double best_sc = do_eval(0);
    M.save_ckpt(out_ckpt);

    uint64_t rng = 0x5F1F2026ULL;
    auto t0 = std::chrono::steady_clock::now();
    for (int step = 1; step <= max_steps; ++step) {
        double u = double(splitmix64(rng) & 0xFFFFFFu) / 16777216.0;
        bool use_rep = (n_rep > 0 && u < double(replay_frac));
        int nv = 0;
        if (use_rep) {
            us_rep.next_batch(B, S, ub);
            for (int x : ub.valid) nv += x;
            CK(cudaMemcpy(d_toks, ub.toks.data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tgt, ub.tgt.data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_val, ub.valid.data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_cids, ub.cids.data(), size_t(T)*16*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_q88, ub.q88.data(), size_t(T)*16*2, cudaMemcpyHostToDevice));
            sm.upload(ub.soff, ub.slen, T);
        } else {
            // Pack passing rollouts densely into B=8 x S=512 sequences (mask loss to completion tokens only!)
            std::vector<int> toks(T, 0), tgt(T, 0), val(T, 0), soff(B), slen(B, S);
            for (int b = 0; b < B; ++b) {
                soff[b] = b * S;
                int p = 0;
                while (p < S - 16) {
                    const auto& seq = pos_seqs[size_t(splitmix64(rng) % pos_seqs.size())];
                    int take = std::min<int>(int(seq.ids.size()), S - p);
                    for (int i = 0; i < take; ++i) {
                        int tid = seq.ids[i];
                        toks[b*S + p + i] = (tid < V32) ? tid : 0;
                        if (i > 0 && i >= seq.prompt_len && tid < 32766) {
                            tgt[b*S + p + i - 1] = tid;
                            val[b*S + p + i - 1] = 1;
                            nv++;
                        }
                    }
                    p += take;
                }
            }
            CK(cudaMemcpy(d_toks, toks.data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tgt, tgt.data(), T*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_val, val.data(), T*4, cudaMemcpyHostToDevice));
            sm.upload(soff, slen, T);
        }
        if (nv < 8) continue;
        float inv_nv = 1.0f / float(nv);
        t6_full_fwd(M, fa, W, sm, d_toks, cfg, 8, true, true, false, false, 0);
        CK(cudaMemset(W.d_loss, 0, 8));
        if (use_rep)
            k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, d_tgt, d_val, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, nullptr, T);
        else
            k_ce_only_bwd<<<T, 256>>>(W.logits, d_tgt, d_val, inv_nv, W.d_loss, T);
        double hl = 0; CK(cudaMemcpy(&hl, W.d_loss, 8, cudaMemcpyDeviceToHost));
        if (!std::isfinite(hl)) { fprintf(stderr, "FATAL: NaN at step %d\n", step); return 3; }
        M.zero_grads();
        t6_full_bwd(M, fa, W, sm, cfg, 8, true, false);
        CK(cudaMemset(W.d_gnorm, 0, 8));
        for (const auto& p : M.all_p) k_sum_sq_d<<<std::min<size_t>(64, (p.n+255)/256), 256>>>(p.g, p.n, W.d_gnorm);
        double g2 = 0; CK(cudaMemcpy(&g2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
        float gnorm = float(std::sqrt(g2));
        float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f / gnorm) : (std::isfinite(gnorm) ? 1.0f : 0.0f);
        float prog = float(std::min(1.0, double(std::max(0, step - warmup_steps)) / double(std::max(1, max_steps - warmup_steps))));
        float lr = (step < warmup_steps) ? (lr_peak * float(step) / float(std::max(1, warmup_steps)))
                                         : (lr_min + 0.5f * (lr_peak - lr_min) * (1.0f + std::cos(3.14159265f * prog)));
        float bc1 = 1.0f - std::pow(0.9f, float(step)), bc2 = 1.0f - std::pow(0.999f, float(step));
        for (auto& p : M.all_p)
            k_adamw_vec<<<(p.n + 255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, lr, p.is_mat ? 0.01f : 0.0f, bc1, bc2, gscale);

        if (step % 25 == 0 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[RLVR] step=%4d t=%5.1fs mode=%s nv=%4d loss=%.4f gnorm=%.2f lr=%.2e\n",
                   step, el, use_rep ? "rep" : "sft", nv, hl, gnorm, lr);
            fflush(stdout);
        }
        if (step % eval_every == 0 || step == max_steps) {
            double sc = do_eval(step);
            if (sc < best_sc) { best_sc = sc; M.save_ckpt(out_ckpt); printf("[CKPT] saved best -> %s\n", out_ckpt.c_str()); }
        }
    }
    M.save_ckpt(out_ckpt + ".last");
    printf("=== T7_RLVR_DONE ===\n");
    return 0;
}

} // namespace t7

int main(int argc, char** argv) {
    using namespace t7;
    std::string mode = "verify";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string readout = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string uord_dir = "/mnt/nvme2tb/claude/uor-native/runs/t7-codechat/uord_codechat";
    std::string replay_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/uord_250m";
    std::string prose_data = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string code_data = "";
    std::string rollouts = "";
    std::string init_ckpt = "";
    std::string out_ckpt = "t7_best.bin";
    std::string out_ro = "t7_readout.bin";
    uint64_t code_val_off = 0;
    int B = 16, steps = 4000, eval_every = 500, warmup = 150, start_shard = 0;
    float lr = 4e-4f, lr_min = 4e-5f, ro_lr_mult = 0.25f, replay_frac = 0.20f, kl_alpha = 0.8f;
    bool unfreeze_ro = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) readout = argv[++i];
        else if (a == "--uord" && i+1<argc) uord_dir = argv[++i];
        else if (a == "--replay-uord" && i+1<argc) replay_dir = argv[++i];
        else if (a == "--replay-frac" && i+1<argc) replay_frac = float(std::atof(argv[++i]));
        else if (a == "--kl-alpha" && i+1<argc) kl_alpha = float(std::atof(argv[++i]));
        else if (a == "--data" && i+1<argc) prose_data = argv[++i];
        else if (a == "--val-code" && i+1<argc) code_data = argv[++i];
        else if (a == "--val-code-off" && i+1<argc) code_val_off = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--rollouts" && i+1<argc) rollouts = argv[++i];
        else if (a == "--init-ckpt" && i+1<argc) init_ckpt = argv[++i];
        else if (a == "--out-ckpt" && i+1<argc) out_ckpt = argv[++i];
        else if (a == "--save-readout" && i+1<argc) out_ro = argv[++i];
        else if (a == "--batch" && i+1<argc) B = std::atoi(argv[++i]);
        else if (a == "--steps" && i+1<argc) steps = std::atoi(argv[++i]);
        else if (a == "--eval-every" && i+1<argc) eval_every = std::atoi(argv[++i]);
        else if (a == "--warmup" && i+1<argc) warmup = std::atoi(argv[++i]);
        else if (a == "--start-shard" && i+1<argc) start_shard = std::atoi(argv[++i]);
        else if (a == "--lr" && i+1<argc) lr = float(std::atof(argv[++i]));
        else if (a == "--lr-min" && i+1<argc) lr_min = float(std::atof(argv[++i]));
        else if (a == "--ro-lr-mult" && i+1<argc) ro_lr_mult = float(std::atof(argv[++i]));
        else if (a == "--unfreeze-readout") unfreeze_ro = true;
    }
    if (mode == "verify") return t7::run_verify(bank, readout);
    if (mode == "train") return t7::run_train(bank, readout, uord_dir, replay_dir, replay_frac,
                                              prose_data, code_data, code_val_off,
                                              init_ckpt, out_ckpt, out_ro,
                                              B, steps, eval_every, lr, lr_min, warmup,
                                              ro_lr_mult, unfreeze_ro, start_shard, kl_alpha);
    if (mode == "sft-rlvr") return t7::run_sft_rlvr(bank, readout, rollouts, replay_dir, replay_frac,
                                                    prose_data, code_data, code_val_off,
                                                    init_ckpt, out_ckpt,
                                                    steps, eval_every, lr, lr_min, warmup);
    fprintf(stderr, "unknown --mode %s\n", mode.c_str());
    return 1;
}
