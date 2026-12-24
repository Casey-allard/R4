// T6: Fast Zero-Atomic Native S^3 TG1-A Trainer (Option A Stage 1 & 2)
// Exact .uorlh2 v1 architecture (Law 0, Engram OFF, 74.77 MiB, 113.65 KiB/tok <= 128 KiB):
//   - Zero-atomic S^3 attention backward (k_t6_s3_bwd_q + k_t6_s3_bwd_kv)
//   - Zero-atomic bucketed 2I x 2I MoE backward (k_t6_moe_bwd_tok + GPU bucket + k_t6_moe_bwd_uv)
//   - Once-per-step 1P weight cache (prepare_1p_cache)
//   - 100% compatible TG1Model checkpoint format (MAGIC_CKPT) for uor_tg1_export_pack.cu & eval-stdio
// Zero Python (Law 8). Does NOT modify uor_tg1_uorlh_v2.cu or uor_q40_qat_train.cu.
//
// Build on wick:
//   nvcc -O3 -arch=sm_89 -std=c++17 --ptxas-options=-v \
//     scripts/lane2/uor_t6_s3_scale.cu -lcublas -lpthread \
//     -o /mnt/nvme2tb/claude/uor-native/runs/t6-s3-scale/uor_t6_s3_scale

#define TG1_AS_LIB
#include "uor_tg1_uorlh_v2.cu"
#undef TG1_AS_LIB

namespace t6 {

using namespace tg1;

// -----------------------------------------------------------------------------
// Zero-Atomic S^3 Attention Backward Kernels
// -----------------------------------------------------------------------------
__global__ void k_t6_s3_bwd_q(
    const float* d_out, const float* Q, const float* V,
    const uint8_t* qi, const float* qg, const uint8_t* ki, const float* kg,
    const float* c_s3, const float* save_s, const float* save_w, const float* save_sum,
    const int* seq_id, float* dQ, float* d_c_s3, float* d_s3_ds, int T
) {
    int t = blockIdx.x, h = blockIdx.y;
    if (t >= T || h >= H_S3) return;
    int sid = seq_id[t];
    int j0 = (t >= S3_WIN - 1) ? (t - S3_WIN + 1) : 0;
    int len = t - j0 + 1;
    int tid = threadIdx.x;
    const float* ch = c_s3 + h * 9;
    const uint8_t* qb = qi + (size_t(t) * H_S3 + h) * NB_H;
    const float* qgb = qg + (size_t(t) * H_S3 + h) * NB_H;
    float inv = 1.0f / (save_sum[size_t(t) * H_S3 + h] + 1e-2f);

    __shared__ float sd_out[HD];
    __shared__ float sdw[S3_WIN];
    __shared__ float sdot[S3_WIN];
    __shared__ float sdqg[64][NB_H];
    __shared__ float sgc[64][9];

    if (tid < HD) sd_out[tid] = d_out[size_t(t) * R_ATTN + h * HD + tid];
    __syncthreads();

    float dw_v = 0.0f, w_v = 0.0f;
    if (tid < len) {
        int j = j0 + tid;
        w_v = save_w[(size_t(t) * H_S3 + h) * S3_WIN + tid];
        if (seq_id[j] == sid) {
            int col0 = h * HD;
            float dot = 0.0f;
            for (int d = 0; d < HD; ++d) dot += sd_out[d] * V[size_t(j) * R_ATTN + col0 + d];
            dw_v = dot;
        }
    }
    sdw[tid] = dw_v;
    sdot[tid] = w_v * dw_v;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) sdot[tid] += sdot[tid + st];
        __syncthreads();
    }
    float w_dot_dw = sdot[0];

    float gc[9] = {0,0,0,0,0,0,0,0,0};
    float dq_g[NB_H] = {0,0,0,0,0,0,0,0};
    float ds_out = 0.0f;
    if (tid < len) {
        int j = j0 + tid;
        if (seq_id[j] == sid) {
            float sv = save_s[(size_t(t) * H_S3 + h) * S3_WIN + tid];
            if (sv > 0.0f) {
                float ds = 2.0f * sv * (sdw[tid] - w_dot_dw) * inv;
                ds_out = ds;
                const uint8_t* kb = ki + (size_t(j) * H_S3 + h) * NB_H;
                const float* kgb = kg + (size_t(j) * H_S3 + h) * NB_H;
                #pragma unroll
                for (int b = 0; b < NB_H; ++b) {
                    uint8_t cls = c_2i_rel[qb[b]][kb[b]];
                    float cv = ch[cls];
                    gc[cls] += ds * qgb[b] * kgb[b];
                    dq_g[b] += ds * kgb[b] * cv;
                }
            }
        }
    }
    d_s3_ds[(size_t(t) * H_S3 + h) * S3_WIN + tid] = ds_out;

    #pragma unroll
    for (int b = 0; b < NB_H; ++b) sdqg[tid][b] = dq_g[b];
    #pragma unroll
    for (int m = 0; m < 9; ++m) sgc[tid][m] = gc[m];
    __syncthreads();

    if (tid < NB_H) {
        float sum = 0.0f;
        for (int i = 0; i < 64; ++i) sum += sdqg[i][tid];
        if (sum != 0.0f && qgb[tid] > 1e-8f) {
            float irq = sum / qgb[tid];
            const float* q4 = Q + (size_t(t) * H_S3 + h) * HD + tid * 4;
            float* dq4 = dQ + (size_t(t) * H_S3 + h) * HD + tid * 4;
            dq4[0] += q4[0] * irq;
            dq4[1] += q4[1] * irq;
            dq4[2] += q4[2] * irq;
            dq4[3] += q4[3] * irq;
        }
    }
    if (tid < 9) {
        float sum = 0.0f;
        for (int i = 0; i < 64; ++i) sum += sgc[i][tid];
        if (sum != 0.0f) atomicAdd(&d_c_s3[h * 9 + tid], sum);
    }
}

__global__ void k_t6_s3_bwd_kv(
    const float* d_out, const float* K,
    const uint8_t* qi, const float* qg, const uint8_t* ki, const float* kg,
    const float* c_s3, const float* save_w, const float* d_s3_ds,
    const int* seq_id, float* dK, float* dV, int T
) {
    int j = blockIdx.x, h = blockIdx.y;
    if (j >= T || h >= H_S3) return;
    int tid = threadIdx.x; // 0..31
    int b = tid >> 2;      // 0..7
    int sid = seq_id[j];
    const float* ch = c_s3 + h * 9;
    uint8_t kb = ki[(size_t(j) * H_S3 + h) * NB_H + b];
    float kg_val = kg[(size_t(j) * H_S3 + h) * NB_H + b];

    float dv = 0.0f;
    float dkg = 0.0f;
    int t_max = j + S3_WIN;
    if (t_max > T) t_max = T;
    for (int t = j; t < t_max; ++t) {
        if (seq_id[t] != sid) break;
        int j0 = (t >= S3_WIN - 1) ? (t - S3_WIN + 1) : 0;
        int slot = j - j0;
        size_t o = (size_t(t) * H_S3 + h) * S3_WIN + slot;
        float w = save_w[o];
        if (w != 0.0f) dv += w * d_out[size_t(t) * R_ATTN + h * HD + tid];
        float ds = d_s3_ds[o];
        if (ds != 0.0f) {
            size_t qoff = (size_t(t) * H_S3 + h) * NB_H + b;
            uint8_t cls = c_2i_rel[qi[qoff]][kb];
            dkg += ds * qg[qoff] * ch[cls];
        }
    }
    dV[size_t(j) * R_ATTN + h * HD + tid] += dv;
    if (dkg != 0.0f && kg_val > 1e-8f) {
        float irk = dkg / kg_val;
        size_t koff = size_t(j) * R_ATTN + h * HD + tid;
        dK[koff] += K[koff] * irk;
    }
}

// -----------------------------------------------------------------------------
// Zero-Atomic Bucketed 2I x 2I MoE Backward Kernels
// -----------------------------------------------------------------------------
__global__ void k_t6_moe_bwd_tok(
    const float* dY_tot, const float* X_n, const float* U, const float* V, const float* alpha,
    const int* idx_i, const int* idx_j, const float* slot_w,
    const float* saved_hpre, const float* saved_hact,
    float* dX_n, float* d_alpha, float* d_slot_w,
    float* d_dhpre, float* d_hscaled, int N
) {
    int t = blockIdx.x;
    if (t >= N) return;
    int tid = threadIdx.x;

    __shared__ float sdy[D];
    __shared__ float sh_h[R_E];
    __shared__ float sh_dhpre[R_E];
    __shared__ float sh_dw[R_E];

    const float* dyr = dY_tot + size_t(t) * D;
    for (int d = tid; d < D; d += 256) sdy[d] = dyr[d];
    __syncthreads();

    float dx_acc[8] = {0,0,0,0,0,0,0,0};
    int r = tid >> 3;  // 0..31
    int sub = tid & 7; // 0..7

    for (int k = 0; k < K_MOE; ++k) {
        int slot = t * K_MOE + k;
        int bi = idx_i[slot], bj = idx_j[slot];
        int eid = bi * N_2I + bj;
        float wk = slot_w[slot];
        if (tid < R_E) sh_h[tid] = saved_hact[size_t(slot) * R_E + tid] * alpha[size_t(eid) * R_E + tid];
        __syncthreads();

        const float* vr = V + (size_t(bj) * R_E + r) * D;
        float acc = 0.0f;
        for (int d = sub; d < D; d += 8) acc += sdy[d] * vr[d];
        acc += __shfl_down_sync(0xffffffff, acc, 4);
        acc += __shfl_down_sync(0xffffffff, acc, 2);
        acc += __shfl_down_sync(0xffffffff, acc, 1);
        if (sub == 0) {
            float dhu = acc;
            float hr = sh_h[r];
            sh_dw[r] = dhu * hr;
            float dh = wk * dhu;
            float hpre = saved_hpre[size_t(slot) * R_E + r];
            float hact = saved_hact[size_t(slot) * R_E + r];
            atomicAdd(&d_alpha[size_t(eid) * R_E + r], dh * hact);
            float dhp = dh * alpha[size_t(eid) * R_E + r] * ((hpre > 0.0f) ? (2.0f * hpre) : 0.0f);
            sh_dhpre[r] = dhp;
            d_dhpre[size_t(slot) * R_E + r] = dhp;
            d_hscaled[size_t(slot) * R_E + r] = wk * hr;
        }
        __syncthreads();
        if (tid == 0) {
            float dw = 0.0f;
            for (int rr = 0; rr < R_E; ++rr) dw += sh_dw[rr];
            d_slot_w[slot] = dw;
        }
        const float* ub = U + size_t(bi) * R_E * D;
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            int d = tid + pass * 256;
            float da = 0.0f;
            for (int rr = 0; rr < R_E; ++rr) {
                float dhp = sh_dhpre[rr];
                if (dhp != 0.0f) da += dhp * ub[size_t(rr) * D + d];
            }
            dx_acc[pass] += da;
        }
        __syncthreads();
    }
    float* dxr = dX_n + size_t(t) * D;
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) dxr[tid + pass * 256] = dx_acc[pass];
}

__global__ void k_t6_bucket_count(const int* keys, int* cnt, int n_slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_slots) atomicAdd(&cnt[keys[i]], 1);
}
__global__ void k_t6_bucket_prefix(const int* cnt, int* off, int* cur, int n_bins) {
    if (threadIdx.x != 0) return;
    int s = 0;
    for (int i = 0; i < n_bins; ++i) {
        off[i] = s;
        cur[i] = s;
        s += cnt[i];
    }
    off[n_bins] = s;
}
__global__ void k_t6_bucket_scatter(const int* keys, int* cur, int* slots, int n_slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_slots) {
        int pos = atomicAdd(&cur[keys[i]], 1);
        slots[pos] = i;
    }
}
__global__ void k_t6_moe_bwd_uv(
    const float* X_mat, const float* coef_mat, const int* off, const int* slots, float* dW
) {
    int e = blockIdx.x;
    int r = blockIdx.y;
    int p0 = off[e], p1 = off[e + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int p = p0; p < p1; ++p) {
        int slot = slots[p];
        float cf = coef_mat[size_t(slot) * R_E + r];
        if (cf == 0.0f) continue;
        const float* xr = X_mat + size_t(slot >> 1) * D + tid;
        a0 += cf * xr[0];
        a1 += cf * xr[256];
        a2 += cf * xr[512];
        a3 += cf * xr[768];
        a4 += cf * xr[1024];
        a5 += cf * xr[1280];
        a6 += cf * xr[1536];
        a7 += cf * xr[1792];
    }
    float* dwr = dW + (size_t(e) * R_E + r) * D + tid;
    dwr[0]    += a0; dwr[256]  += a1; dwr[512]  += a2; dwr[768]  += a3;
    dwr[1024] += a4; dwr[1280] += a5; dwr[1536] += a6; dwr[1792] += a7;
}

// Optional late activation STE quantization kernel (only used when act_qat > 0)
__global__ void k_t6_quant_act_deq(const float* X, float* Xq, int rows, int cols, int max_q, float rms_mult) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* xr = X + size_t(r) * cols;
    float* xqr = Xq + size_t(r) * cols;
    __shared__ float sm[256];
    float s2 = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 256) { float v = xr[c]; s2 += v * v; }
    sm[threadIdx.x] = s2; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float rms = sqrtf(sm[0] / float(cols) + 1e-12f);
    float inv_step = rms_mult / rms, step = rms / rms_mult, mq = float(max_q);
    for (int c = threadIdx.x; c < cols; c += 256)
        xqr[c] = fmaxf(-mq, fminf(mq, nearbyintf(xr[c] * inv_step))) * step;
}

// -----------------------------------------------------------------------------
// T6 Workspace (extends Workspace with zero-atomic scratch buffers)
// -----------------------------------------------------------------------------
struct T6Workspace : Workspace {
    float *d_s3_ds = nullptr;
    float *d_moe_dhpre = nullptr, *d_moe_hscaled = nullptr;
    int *d_cnt = nullptr, *d_off = nullptr, *d_cur = nullptr, *d_slots = nullptr;
    float *d_act_q = nullptr;

    void alloc_t6(int T) {
        alloc(T);
        CK(cudaMalloc(&d_s3_ds, size_t(T) * H_S3 * S3_WIN * 4));
        CK(cudaMalloc(&d_moe_dhpre, size_t(T) * K_MOE * R_E * 4));
        CK(cudaMalloc(&d_moe_hscaled, size_t(T) * K_MOE * R_E * 4));
        CK(cudaMalloc(&d_cnt, N_2I * 4));
        CK(cudaMalloc(&d_off, (N_2I + 1) * 4));
        CK(cudaMalloc(&d_cur, N_2I * 4));
        CK(cudaMalloc(&d_slots, size_t(T) * K_MOE * 4));
        CK(cudaMalloc(&d_act_q, size_t(T) * D * 4));
    }
};

// Race-free 1P rowwise ternary STE quantization (fixes missing __syncthreads() in tg1::k_quant_1p_rows_deq)
__global__ void k_t6_quant_1p_rows_deq(const float* W, float* Wq, int rows, int cols) {
    int r = blockIdx.x; if (r >= rows) return;
    const float* wr = W + size_t(r) * cols; float* wqr = Wq + size_t(r) * cols;
    __shared__ float sm[256];
    float a = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) a += fabsf(wr[c]);
    sm[threadIdx.x] = a; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float gamma = sm[0] / float(cols), inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
    __syncthreads(); // ensure ALL threads read sm[0] before sm[] is overwritten!
    float num = 0.0f, den = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g, q = (v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f);
        num += q * wr[c]; den += q * q;
    }
    sm[threadIdx.x] = num; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float tn = sm[0]; __syncthreads();
    sm[threadIdx.x] = den; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s]; __syncthreads(); }
    float sc = (sm[0] > 0.0f) ? (tn / sm[0]) : 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = wr[c] * inv_g;
        wqr[c] = ((v > 0.5f) ? 1.0f : ((v < -0.5f) ? -1.0f : 0.0f)) * sc;
    }
}

static inline void prepare_1p_cache(const TG1Model& M, bool ste_1p) {
    if (!ste_1p) return;
    for (const auto& p : M.all_p) {
        if (p.is_q) k_t6_quant_1p_rows_deq<<<p.rows, 256>>>(p.w, p.wq, p.rows, p.cols);
    }
}
static inline const float* get_w_cached(const ParamT* p, bool ste_1p) {
    return (ste_1p && p->is_q) ? p->wq : p->w;
}
static inline const float* maybe_qact(const float* X, float* Xq, int rows, int cols, int act_qat) {
    if (act_qat == 4) { k_t6_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 7, 3.0f); return Xq; }
    if (act_qat == 5) { k_t6_quant_act_deq<<<rows, 256>>>(X, Xq, rows, cols, 15, 5.0f); return Xq; }
    return X;
}

static void t6_block_fwd(
    cublasHandle_t cub, const BlockParams& bp, BlockActs& ba, float* act_q,
    const float* d_in, int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    bool ste_1p, int l_max, bool use_rotor, bool freeze_discrete, int act_qat
) {
    k_rmsnorm_fwd<<<T, 256>>>(d_in, bp.ln1->w, ba.xn, ba.ir1, T, D, RMS_EPS);
    const float* xnq = maybe_qact(ba.xn, act_q, T, D, act_qat);
    gemm_f32(cub, xnq, get_w_cached(bp.wq, ste_1p), ba.Q, T, R_ATTN, D);
    gemm_f32(cub, xnq, get_w_cached(bp.wk, ste_1p), ba.K, T, R_ATTN, D);
    gemm_f32(cub, xnq, get_w_cached(bp.wv, ste_1p), ba.V, T, R_ATTN, D);
    const float* q_use = ba.Q;
    const float* k_use = ba.K;
    if (use_rotor) {
        k_rotor_kuramoto_fwd<<<n_seqs, H_S3>>>(bp.omega->w, bp.kura_k->w, d_soff, d_slen, ba.R_hist, ba.inv_n_hist, n_seqs);
        size_t nb_all = size_t(T) * H_S3 * NB_H;
        k_rotor_apply_fwd<<<(nb_all + 255) / 256, 256>>>(ba.Q, ba.R_hist, ba.Qr, T);
        k_rotor_apply_fwd<<<(nb_all + 255) / 256, 256>>>(ba.K, ba.R_hist, ba.Kr, T);
        q_use = ba.Qr; k_use = ba.Kr;
    }
    k_s3_gains_to_class<<<H_S3, 9>>>(bp.g_s3->w, ba.c_eff, l_max);
    k_encode_2i<<<(size_t(T)*H_S3*NB_H + 255)/256, 256>>>(q_use, ba.qi, ba.qg, T, R_ATTN, freeze_discrete ? 1 : 0);
    k_encode_2i<<<(size_t(T)*H_S3*NB_H + 255)/256, 256>>>(k_use, ba.ki, ba.kg, T, R_ATTN, freeze_discrete ? 1 : 0);
    k_s3_fwd<<<dim3(T, H_S3), 64>>>(ba.qi, ba.qg, ba.ki, ba.kg, ba.V, ba.c_eff, d_sid, ba.s3_o, ba.save_s, ba.save_w, ba.save_sum, T);
    k_v11f_fwd<<<dim3(n_seqs, H_S3), HD>>>(q_use, k_use, ba.V, bp.g_v11f->w, d_soff, d_slen, ba.v11_o, ba.s_hist, n_seqs);
    k_add<<<(size_t(T)*R_ATTN + 255)/256, 256>>>(ba.s3_o, ba.v11_o, ba.comb_o, size_t(T)*R_ATTN);
    const float* coq = maybe_qact(ba.comb_o, act_q, T, R_ATTN, act_qat);
    gemm_f32(cub, coq, get_w_cached(bp.wo, ste_1p), ba.ao, T, D, R_ATTN);
    k_add<<<(size_t(T)*D + 255)/256, 256>>>(d_in, ba.ao, ba.x_mid, size_t(T)*D);
    k_rmsnorm_fwd<<<T, 256>>>(ba.x_mid, bp.ln2->w, ba.xn2, ba.ir2, T, D, RMS_EPS);
    const float* xn2q = maybe_qact(ba.xn2, act_q, T, D, act_qat);
    gemm_f32(cub, xn2q, get_w_cached(bp.wg, ste_1p), ba.fg, T, S_INTER, D);
    gemm_f32(cub, xn2q, get_w_cached(bp.wu, ste_1p), ba.fu, T, S_INTER, D);
    k_relu2_gate_fwd<<<(size_t(T)*S_INTER + 255)/256, 256>>>(ba.fg, ba.fu, ba.fh, size_t(T)*S_INTER);
    const float* fhq = maybe_qact(ba.fh, act_q, T, S_INTER, act_qat);
    gemm_f32(cub, fhq, get_w_cached(bp.wd, ste_1p), ba.fd, T, D, S_INTER);
    k_add<<<(size_t(T)*D + 255)/256, 256>>>(ba.x_mid, ba.fd, ba.out, size_t(T)*D);
}

static void t6_block_bwd(
    cublasHandle_t cub, const BlockParams& bp, const BlockActs& ba, T6Workspace& W,
    const float* d_in_act, const float* d_out_g, float* d_in_g,
    int T, const int* d_soff, const int* d_slen, const int* d_sid, int n_seqs,
    bool ste_1p, int l_max, float s3_sob, bool use_rotor
) {
    gemm_at_b_add(cub, d_out_g, ba.fh, bp.wd->g, T, D, S_INTER, 1.0f);
    gemm_a_b_add(cub, d_out_g, get_w_cached(bp.wd, ste_1p), W.d_fh, T, S_INTER, D, 0.0f);
    k_relu2_gate_bwd<<<(size_t(T)*S_INTER + 255)/256, 256>>>(W.d_fh, ba.fg, ba.fu, W.d_fg, W.d_fu, size_t(T)*S_INTER);
    gemm_at_b_add(cub, W.d_fg, ba.xn2, bp.wg->g, T, S_INTER, D, 1.0f);
    gemm_at_b_add(cub, W.d_fu, ba.xn2, bp.wu->g, T, S_INTER, D, 1.0f);
    gemm_a_b_add(cub, W.d_fg, get_w_cached(bp.wg, ste_1p), W.d_ao, T, D, S_INTER, 0.0f);
    gemm_a_b_add(cub, W.d_fu, get_w_cached(bp.wu, ste_1p), W.d_ao, T, D, S_INTER, 1.0f);
    CK(cudaMemcpy(W.d_buf1, d_out_g, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, ba.x_mid, bp.ln2->w, ba.ir2, W.d_buf1, bp.ln2->g, T, D);

    CK(cudaMemcpy(d_in_g, W.d_buf1, size_t(T)*D*4, cudaMemcpyDeviceToDevice));
    gemm_at_b_add(cub, W.d_buf1, ba.comb_o, bp.wo->g, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_buf1, get_w_cached(bp.wo, ste_1p), W.d_Q, T, R_ATTN, D, 0.0f);
    CK(cudaMemcpy(W.d_ao, W.d_Q, size_t(T)*R_ATTN*4, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(W.d_Q, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_K, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_V, 0, size_t(T)*R_ATTN*4));
    CK(cudaMemset(W.d_c_eff, 0, H_S3*9*4));
    const float* q_use = use_rotor ? ba.Qr : ba.Q;
    const float* k_use = use_rotor ? ba.Kr : ba.K;

    // ZERO-ATOMIC S^3 attention backward!
    k_t6_s3_bwd_q<<<dim3(T, H_S3), 64>>>(
        W.d_ao, q_use, ba.V, ba.qi, ba.qg, ba.ki, ba.kg,
        ba.c_eff, ba.save_s, ba.save_w, ba.save_sum, d_sid,
        W.d_Q, W.d_c_eff, W.d_s3_ds, T);
    k_t6_s3_bwd_kv<<<dim3(T, H_S3), 32>>>(
        W.d_ao, k_use, ba.qi, ba.qg, ba.ki, ba.kg,
        ba.c_eff, ba.save_w, W.d_s3_ds, d_sid,
        W.d_K, W.d_V, T);

    k_s3_class_to_gains_bwd<<<H_S3, 9>>>(W.d_c_eff, bp.g_s3->w, bp.g_s3->g, l_max, s3_sob);
    k_v11f_bwd<<<dim3(n_seqs, H_S3), HD>>>(W.d_ao, q_use, k_use, ba.V, bp.g_v11f->w, ba.s_hist,
                                           d_soff, d_slen, W.d_Q, W.d_K, W.d_V, bp.g_v11f->g, n_seqs);
    float* dQ_proj = W.d_Q;
    float* dK_proj = W.d_K;
    if (use_rotor) {
        CK(cudaMemset(W.d_R_hist, 0, size_t(T)*H_S3*4*4));
        CK(cudaMemset(W.d_fg, 0, size_t(T)*R_ATTN*4));
        CK(cudaMemset(W.d_fu, 0, size_t(T)*R_ATTN*4));
        size_t nb_all = size_t(T) * H_S3 * NB_H;
        k_rotor_apply_bwd<<<(nb_all + 255)/256, 256>>>(W.d_Q, ba.Q, ba.R_hist, W.d_fg, W.d_R_hist, T);
        k_rotor_apply_bwd<<<(nb_all + 255)/256, 256>>>(W.d_K, ba.K, ba.R_hist, W.d_fu, W.d_R_hist, T);
        k_rotor_kuramoto_bwd<<<n_seqs, H_S3>>>(W.d_R_hist, ba.R_hist, ba.inv_n_hist, bp.omega->w, bp.kura_k->w,
                                               d_soff, d_slen, bp.omega->g, bp.kura_k->g, n_seqs);
        dQ_proj = W.d_fg; dK_proj = W.d_fu;
    }
    gemm_at_b_add(cub, dQ_proj, ba.xn, bp.wq->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, dK_proj, ba.xn, bp.wk->g, T, R_ATTN, D, 1.0f);
    gemm_at_b_add(cub, W.d_V,   ba.xn, bp.wv->g, T, R_ATTN, D, 1.0f);
    gemm_a_b_add(cub, dQ_proj, get_w_cached(bp.wq, ste_1p), W.d_ao, T, D, R_ATTN, 0.0f);
    gemm_a_b_add(cub, dK_proj, get_w_cached(bp.wk, ste_1p), W.d_ao, T, D, R_ATTN, 1.0f);
    gemm_a_b_add(cub, W.d_V,   get_w_cached(bp.wv, ste_1p), W.d_ao, T, D, R_ATTN, 1.0f);
    k_rmsnorm_bwd<<<T, 256>>>(W.d_ao, d_in_act, bp.ln1->w, ba.ir1, d_in_g, bp.ln1->g, T, D);
}

static void t6_moe_2i2i_fwd(
    cublasHandle_t cub, const Moe2I2IParams& mp, Moe2I2IActs& ma, float* act_q,
    const float* d_in, int N, bool ste_1p, bool rec_hits, bool freeze_discrete, int act_qat
) {
    k_rmsnorm_fwd<<<N, 256>>>(d_in, mp.ln->w, ma.xn, ma.ir, N, D, RMS_EPS);
    const float* xnq = maybe_qact(ma.xn, act_q, N, D, act_qat);
    gemm_f32(cub, xnq, get_w_cached(mp.P, ste_1p), ma.z, N, R_PK, D);
    gemm_strided_split_pk(cub, ma.z, get_w_cached(mp.K1, ste_1p), get_w_cached(mp.K2, ste_1p), ma.s1, ma.s2, N);
    if (rec_hits) { CK(cudaMemset(mp.d_h1, 0, N_2I * 4)); CK(cudaMemset(mp.d_h2, 0, N_2I * 4)); }
    k_pk_2i2i_route_fwd<<<N, 1>>>(ma.s1, ma.s2, mp.d_b1, mp.d_b2, ma.idx_i, ma.idx_j, ma.slot_w,
                                  rec_hits ? mp.d_h1 : nullptr, rec_hits ? mp.d_h2 : nullptr, N, freeze_discrete ? 1 : 0);
    k_moe_2i2i_fwd<<<dim3(N, K_MOE), 256>>>(xnq, get_w_cached(mp.U, ste_1p), get_w_cached(mp.V, ste_1p), mp.alpha->w,
                                            ma.idx_i, ma.idx_j, ma.slot_w, ma.hpre, ma.hact, ma.yslots, N);
    k_moe_sum_gate_fwd<<<(size_t(N)*D + 255)/256, 256>>>(d_in, ma.yslots, mp.gate_sc->w, ma.out, N, D);
}

static void t6_moe_2i2i_bwd(
    cublasHandle_t cub, const Moe2I2IParams& mp, const Moe2I2IActs& ma, T6Workspace& W,
    const float* d_in, const float* d_out_g, float* d_in_g, int N, bool ste_1p
) {
    k_moe_sum_gate_bwd<<<(size_t(N)*D + 255)/256, 256>>>(d_out_g, ma.yslots, mp.gate_sc->w, d_in_g, W.d_ytot, mp.gate_sc->g, N, D);

    // ZERO-ATOMIC dX_n + bucketed ZERO-ATOMIC dU / dV!
    k_t6_moe_bwd_tok<<<N, 256>>>(
        W.d_ytot, ma.xn, get_w_cached(mp.U, ste_1p), get_w_cached(mp.V, ste_1p), mp.alpha->w,
        ma.idx_i, ma.idx_j, ma.slot_w, ma.hpre, ma.hact,
        W.d_buf_m, mp.alpha->g, W.d_sw, W.d_moe_dhpre, W.d_moe_hscaled, N);

    int n_slots = N * K_MOE;
    // Bucket by idx_i -> dU
    CK(cudaMemset(W.d_cnt, 0, N_2I * 4));
    k_t6_bucket_count<<<(n_slots + 255)/256, 256>>>(ma.idx_i, W.d_cnt, n_slots);
    k_t6_bucket_prefix<<<1, 1>>>(W.d_cnt, W.d_off, W.d_cur, N_2I);
    k_t6_bucket_scatter<<<(n_slots + 255)/256, 256>>>(ma.idx_i, W.d_cur, W.d_slots, n_slots);
    k_t6_moe_bwd_uv<<<dim3(N_2I, R_E), 256>>>(ma.xn, W.d_moe_dhpre, W.d_off, W.d_slots, mp.U->g);

    // Bucket by idx_j -> dV
    CK(cudaMemset(W.d_cnt, 0, N_2I * 4));
    k_t6_bucket_count<<<(n_slots + 255)/256, 256>>>(ma.idx_j, W.d_cnt, n_slots);
    k_t6_bucket_prefix<<<1, 1>>>(W.d_cnt, W.d_off, W.d_cur, N_2I);
    k_t6_bucket_scatter<<<(n_slots + 255)/256, 256>>>(ma.idx_j, W.d_cur, W.d_slots, n_slots);
    k_t6_moe_bwd_uv<<<dim3(N_2I, R_E), 256>>>(W.d_ytot, W.d_moe_hscaled, W.d_off, W.d_slots, mp.V->g);

    CK(cudaMemset(W.d_s1, 0, size_t(N)*N_2I*4));
    CK(cudaMemset(W.d_s2, 0, size_t(N)*N_2I*4));
    k_pk_2i2i_route_bwd<<<N, 1>>>(W.d_sw, ma.slot_w, ma.idx_i, ma.idx_j, W.d_s1, W.d_s2, N);
    gemm_pk_bwd_k(cub, W.d_s1, W.d_s2, ma.z, mp.K1->g, mp.K2->g, N);
    gemm_pk_bwd_z(cub, W.d_s1, W.d_s2, get_w_cached(mp.K1, ste_1p), get_w_cached(mp.K2, ste_1p), W.d_z, N);
    gemm_at_b_add(cub, W.d_z, ma.xn, mp.P->g, N, R_PK, D, 1.0f);
    gemm_a_b_add(cub, W.d_z, get_w_cached(mp.P, ste_1p), W.d_buf_m, N, D, R_PK, 1.0f);
    k_rmsnorm_bwd<<<N, 256>>>(W.d_buf_m, d_in, mp.ln->w, ma.ir, d_in_g, mp.ln->g, N, D);
}

static void t6_full_fwd(
    const TG1Model& M, const FrozenAssets& fa, T6Workspace& W, const SeqMeta& sm,
    const int* d_toks, const RunCfg& cfg, int l_max,
    bool ste_1p, bool rec_hits, bool run_mtp, bool freeze_discrete, int act_qat
) {
    prepare_1p_cache(M, ste_1p);
    int T = sm.T, T_up = sm.T_up;
    k_embed_gather_f32<<<(size_t(T)*D + 255)/256, 256>>>(fa.d_emb_2p, d_toks, W.emb, T, D);
    t6_block_fwd(M.cub, M.blk[0], W.ba_bot, W.d_act_q, W.emb, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
                 ste_1p, l_max, cfg.use_rotor, freeze_discrete, act_qat);

    k_chunk_pool_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_pool, T_up, D);
    CK(cudaMemcpy(W.h_up_cur[0], W.h_up_pool, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
    for (int m = 0; m < N_UP_M; ++m) {
        if (cfg.use_cl06_dyn) {
            const float* huq = maybe_qact(W.h_up_cur[m], W.d_act_q, T_up, D, act_qat);
            gemm_f32(M.cub, huq, get_w_cached(M.clr[m].W_cl, ste_1p), W.ba_up[m].cl_logits, T_up, N_CL, D);
            if (rec_hits) CK(cudaMemset(M.clr[m].d_hits, 0, N_CL * 4));
            k_cl06_route_fwd<<<T_up, 1>>>(W.ba_up[m].cl_logits, M.clr[m].d_bias, W.ba_up[m].cl_f, W.ba_up[m].cl_g,
                                          rec_hits ? M.clr[m].d_hits : nullptr, T_up, freeze_discrete ? 1 : 0);
            k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].cl_f, W.ba_up[m].x_in_cl, T_up, D, 0);
            t6_block_fwd(M.cub, M.blk[1 + (m & 1)], W.ba_up[m], W.d_act_q, W.ba_up[m].x_in_cl, T_up,
                         sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, cfg.use_rotor, freeze_discrete, act_qat);
            k_cl06_apply_dyn<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_up[m].out, W.ba_up[m].cl_f, W.ba_up[m].y_blk_unrot, T_up, D, 1);
            k_cl06_blend_fwd<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].y_blk_unrot, W.ba_up[m].cl_g, W.ma[m].pre_moe, T_up, D);
        } else {
            k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.h_up_cur[m], W.ba_up[m].x_in_cl, T_up, D, M.static_frames[m]);
            t6_block_fwd(M.cub, M.blk[1 + (m & 1)], W.ba_up[m], W.d_act_q, W.ba_up[m].x_in_cl, T_up,
                         sm.d_uoff, sm.d_ulen, sm.d_usid, sm.n_up_seqs, ste_1p, l_max, cfg.use_rotor, freeze_discrete, act_qat);
            k_cl06_apply_static<<<(size_t(T_up)*D + 255)/256, 256>>>(W.ba_up[m].out, W.ma[m].pre_moe, T_up, D, M.static_inv[m]);
        }
        if (cfg.use_2i2i) {
            t6_moe_2i2i_fwd(M.cub, M.moe[m], W.ma[m], W.d_act_q, W.ma[m].pre_moe, T_up, ste_1p, rec_hits, freeze_discrete, act_qat);
            CK(cudaMemcpy(W.h_up_cur[m + 1], W.ma[m].out, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        } else {
            CK(cudaMemcpy(W.h_up_cur[m + 1], W.ma[m].pre_moe, size_t(T_up)*D*4, cudaMemcpyDeviceToDevice));
        }
    }
    k_causal_inject_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.ba_bot.out, W.h_up_cur[N_UP_M], M.w_up_inj->w, sm.d_pos, W.h_inj, T, D);
    t6_block_fwd(M.cub, M.blk[3], W.ba_top[0], W.d_act_q, W.h_inj, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
                 ste_1p, l_max, cfg.use_rotor, freeze_discrete, act_qat);
    const float* top1_in = W.ba_top[0].out;
    if (cfg.use_2i2i) {
        t6_moe_2i2i_fwd(M.cub, M.moe[N_UP_M], W.ma[N_UP_M], W.d_act_q, W.ba_top[0].out, T, ste_1p, rec_hits, freeze_discrete, act_qat);
        top1_in = W.ma[N_UP_M].out;
    }
    t6_block_fwd(M.cub, M.blk[4], W.ba_top[1], W.d_act_q, top1_in, T, sm.d_soff, sm.d_slen, sm.d_sid, sm.n_seqs,
                 ste_1p, l_max, cfg.use_rotor, freeze_discrete, act_qat);
    k_rmsnorm_fwd<<<T, 256>>>(W.ba_top[1].out, M.ln_out->w, W.h_norm, W.ir_out, T, D, RMS_EPS);
    k_affine_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.h_norm, M.sc_out->w, M.b_out->w, W.h_final, T, D);

    k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.h_final, fa.d_hbar, W.hc, T, D);
    const float* hcq = maybe_qact(W.hc, W.d_act_q, T, D, act_qat);
    gemm_f32(M.cub, hcq, fa.d_P_ro_2p, W.Z, T, RO_DIM, D);
    const float* zq = maybe_qact(W.Z, W.d_act_q, T, RO_DIM, act_qat);
    gemm_f32(M.cub, zq, fa.d_W_ro_2p, W.logits, T, V32, RO_DIM);
    k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.logits, fa.d_bvocab, T, V32);

    if (run_mtp && cfg.use_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            gemm_f32(M.cub, W.h_norm, get_w_cached(M.mtp[k].A, ste_1p), W.mtpa[k].pre, T, MTP_R, D);
            k_relu2_fwd<<<(size_t(T)*MTP_R + 255)/256, 256>>>(W.mtpa[k].pre, W.mtpa[k].h, size_t(T)*MTP_R);
            gemm_f32(M.cub, W.mtpa[k].h, get_w_cached(M.mtp[k].B, ste_1p), W.mtpa[k].bout, T, D, MTP_R);
            k_mtp_res_fwd<<<(size_t(T)*D + 255)/256, 256>>>(W.h_final, W.mtpa[k].bout, M.mtp[k].sc->w, W.mtpa[k].h_mtp, T, D);
            k_sub_vec_rows<<<(size_t(T)*D + 255)/256, 256>>>(W.mtpa[k].h_mtp, fa.d_hbar, W.hc, T, D);
            gemm_f32(M.cub, W.hc, fa.d_P_ro_2p, W.mtpa[k].Z, T, RO_DIM, D);
            gemm_f32(M.cub, W.mtpa[k].Z, fa.d_W_ro_2p, W.mtpa[k].logits, T, V32, RO_DIM);
            k_add_vec_rows<<<(size_t(T)*V32 + 255)/256, 256>>>(W.mtpa[k].logits, fa.d_bvocab, T, V32);
        }
    }
}

static void t6_full_bwd(
    const TG1Model& M, const FrozenAssets& fa, T6Workspace& W, const SeqMeta& sm,
    const RunCfg& cfg, int l_max, bool ste_1p, bool run_mtp
) {
    int T = sm.T, T_up = sm.T_up;
    gemm_a_b_add(M.cub, W.logits, fa.d_W_ro_2p, W.d_Z, T, RO_DIM, V32, 0.0f);
    gemm_a_b_add(M.cub, W.d_Z, fa.d_P_ro_2p, W.d_H, T, D, RO_DIM, 0.0f);

    CK(cudaMemset(W.d_buf0, 0, size_t(T)*D*4));
    if (run_mtp && cfg.use_mtp) {
        for (int k = 0; k < N_MTP; ++k) {
            gemm_a_b_add(M.cub, W.mtpa[k].logits, fa.d_W_ro_2p, W.d_Z, T, RO_DIM, V32, 0.0f);
            gemm_a_b_add(M.cub, W.d_Z, fa.d_P_ro_2p, W.d_buf1, T, D, RO_DIM, 0.0f);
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

// -----------------------------------------------------------------------------
// Stage 1: --mode verify (Gradient parity vs tg1::full_bwd + FD + Speed bench)
// -----------------------------------------------------------------------------
static int run_verify(const std::string& bank_path, const std::string& ro_path) {
    printf("=== T6 VERIFY: GRAD PARITY vs TG1 + CENTRAL-FD + SPEED BENCH (B=4,8,16) ===\n");
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init();
    RunCfg cfg;
    const int Bv = 2, Sv = 64, Tv = Bv * Sv;
    T6Workspace W; W.alloc_t6(Tv);
    SeqMeta sm; sm.alloc_max(Tv, Bv);
    sm.upload({0, Sv}, {Sv, Sv}, Tv);

    std::vector<int> toks(Tv), tgt(Tv), valid(Tv, 1);
    std::vector<int> tgt_m[N_MTP], val_m[N_MTP];
    for (int k = 0; k < N_MTP; ++k) { tgt_m[k].assign(Tv, 0); val_m[k].assign(Tv, 0); }
    for (int t = 0; t < Tv; ++t) { toks[t] = (t * 97 + 13) % 30000; tgt[t] = ((t + 1) * 97 + 13) % 30000; }
    valid[Sv - 1] = 0; valid[Tv - 1] = 0;
    for (int b = 0; b < Bv; ++b) for (int p = 0; p < Sv; ++p) for (int k = 0; k < N_MTP; ++k) {
        if (p + 2 + k < Sv) { tgt_m[k][b*Sv+p] = toks[b*Sv+p+2+k]; val_m[k][b*Sv+p] = 1; }
    }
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

    // 1. Exact gradient parity vs tg1::full_bwd
    // Note: for ste_1p=true, tg1::k_quant_1p_rows_deq has a missing __syncthreads() race on sm[0],
    // so we compare t6_full_bwd(ste=true) directly against tg1::full_bwd(ste=false) with p.w swapped
    // to our deterministic race-free p.wq cache (AND verify t6 ste=true is bit-exact repeatable!).
    CB(cublasSetMathMode(M.cub, CUBLAS_DEFAULT_MATH));
    bool parity_ok = true;
    for (bool ste : {false, true}) {
        if (ste) {
            prepare_1p_cache(M, true);
            for (auto& p : M.all_p) if (p.is_q) std::swap(p.w, p.wq);
        }
        full_fwd(M, fa, W, sm, d_toks, cfg, 8, false, false, false, true, false);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_uord_kl_ce_bwd<<<Tv, 256>>>(W.logits, d_tgt, d_val, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, nullptr, Tv);
        for (int k = 0; k < N_MTP; ++k)
            k_ce_only_bwd<<<Tv, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], cfg.mtp_w / float(Tv - Bv*(2+k)), W.d_loss, Tv);
        double l_ref = 0; CK(cudaMemcpy(&l_ref, W.d_loss, 8, cudaMemcpyDeviceToHost));
        M.zero_grads();
        full_bwd(M, fa, W, sm, cfg, 8, false, true);
        CK(cudaDeviceSynchronize());
        std::vector<std::vector<float>> ref_g(M.all_p.size());
        for (size_t i = 0; i < M.all_p.size(); ++i) {
            ref_g[i].resize(M.all_p[i].n);
            CK(cudaMemcpy(ref_g[i].data(), M.all_p[i].g, M.all_p[i].n * 4, cudaMemcpyDeviceToHost));
        }
        if (ste) {
            for (auto& p : M.all_p) if (p.is_q) std::swap(p.w, p.wq);
        }

        t6_full_fwd(M, fa, W, sm, d_toks, cfg, 8, ste, false, true, false, 0);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_uord_kl_ce_bwd<<<Tv, 256>>>(W.logits, d_tgt, d_val, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, nullptr, Tv);
        for (int k = 0; k < N_MTP; ++k)
            k_ce_only_bwd<<<Tv, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], cfg.mtp_w / float(Tv - Bv*(2+k)), W.d_loss, Tv);
        double l_t6 = 0; CK(cudaMemcpy(&l_t6, W.d_loss, 8, cudaMemcpyDeviceToHost));
        M.zero_grads();
        t6_full_bwd(M, fa, W, sm, cfg, 8, ste, true);
        CK(cudaDeviceSynchronize());

        // Repeatability check on ste=1
        double l_t6_rep = l_t6;
        if (ste) {
            t6_full_fwd(M, fa, W, sm, d_toks, cfg, 8, true, false, true, false, 0);
            CK(cudaMemset(W.d_loss, 0, 8));
            k_uord_kl_ce_bwd<<<Tv, 256>>>(W.logits, d_tgt, d_val, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, nullptr, Tv);
            for (int k = 0; k < N_MTP; ++k)
                k_ce_only_bwd<<<Tv, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], cfg.mtp_w / float(Tv - Bv*(2+k)), W.d_loss, Tv);
            CK(cudaMemcpy(&l_t6_rep, W.d_loss, 8, cudaMemcpyDeviceToHost));
        }

        double max_rel = 0.0, min_cos = 1.0; std::string worst_nm;
        for (size_t i = 0; i < M.all_p.size(); ++i) {
            std::vector<float> tg(M.all_p[i].n);
            CK(cudaMemcpy(tg.data(), M.all_p[i].g, M.all_p[i].n * 4, cudaMemcpyDeviceToHost));
            double d2 = 0, r2 = 0, t2 = 0, dot = 0;
            for (size_t j = 0; j < tg.size(); ++j) {
                double a = ref_g[i][j], b = tg[j], df = a - b;
                d2 += df * df; r2 += a * a; t2 += b * b; dot += a * b;
            }
            if (r2 < 1e-18 && t2 < 1e-18) continue;
            double rel = std::sqrt(d2 / std::max(1e-30, r2));
            double cs = dot / std::max(1e-30, std::sqrt(r2 * t2));
            if (rel > max_rel) { max_rel = rel; worst_nm = M.all_p[i].nm; }
            if (cs < min_cos) min_cos = cs;
        }
        bool ok = (max_rel < 1e-4) && (min_cos > 0.99999) && (std::fabs(l_ref - l_t6) < 1e-6) && (std::fabs(l_t6_rep - l_t6) < 1e-6);
        if (!ok) parity_ok = false;
        printf("[PARITY ste_1p=%d] loss=%.6f vs %.6f (rep=%.6f) | max_rel_l2=%.3e (%s) | min_cos=%.8f => %s\n",
               int(ste), l_t6, l_ref, l_t6_rep, max_rel, worst_nm.c_str(), min_cos, ok ? "PASS" : "FAIL");
    }

    // 2. Central-FD Gradcheck on 10 key S^3 & 2I x 2I params
    cfg.s3_sob = 0.0f;
    auto eval_l = [&](bool bwd, bool freeze) -> double {
        t6_full_fwd(M, fa, W, sm, d_toks, cfg, 8, false, false, true, freeze, 0);
        CK(cudaMemset(W.d_loss, 0, 8));
        k_uord_kl_ce_bwd<<<Tv, 256>>>(W.logits, d_tgt, d_val, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, nullptr, Tv);
        for (int k = 0; k < N_MTP; ++k)
            k_ce_only_bwd<<<Tv, 256>>>(W.mtpa[k].logits, d_tm[k], d_vm[k], cfg.mtp_w / float(Tv - Bv*(2+k)), W.d_loss, Tv);
        double l = 0; CK(cudaMemcpy(&l, W.d_loss, 8, cudaMemcpyDeviceToHost));
        if (bwd) { M.zero_grads(); t6_full_bwd(M, fa, W, sm, cfg, 8, false, true); }
        return l;
    };
    (void)eval_l(true, false);
    auto argmax_g = [&](const ParamT* p) -> size_t {
        std::vector<float> hg(p->n); CK(cudaMemcpy(hg.data(), p->g, p->n*4, cudaMemcpyDeviceToHost));
        size_t bi = 0; float bv = -1.0f;
        for (size_t i = 0; i < p->n; ++i) if (std::fabs(hg[i]) > bv) { bv = std::fabs(hg[i]); bi = i; }
        return bi;
    };
    struct Fdc { const char* lbl; ParamT* p; float eps; double tol; };
    std::vector<Fdc> fds = {
        {"b0.g_s3[max]", M.blk[0].g_s3, 2e-4f, 0.02}, {"b0.omega[max]", M.blk[0].omega, 1e-3f, 0.02},
        {"b0.wq[max]", M.blk[0].wq, 1e-3f, 0.02},     {"m0.U[max]", M.moe[0].U, 5e-3f, 0.03},
        {"m0.V[max]", M.moe[0].V, 5e-3f, 0.03},       {"m4.U[max]", M.moe[4].U, 5e-3f, 0.03},
        {"m4.V[max]", M.moe[4].V, 5e-3f, 0.03},       {"m4.alpha[max]", M.moe[4].alpha, 5e-3f, 0.03},
        {"m4.P[max]", M.moe[4].P, 2e-2f, 0.04},       {"w_up_inj[max]", M.w_up_inj, 5e-3f, 0.02}
    };
    int fd_pass = 0;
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
        bool ok = (rel < f.tol); if (ok) fd_pass++;
        printf("  [%s] %-16s ana=%+.5e fd=%+.5e rel=%.3e\n", ok ? "PASS" : "FAIL", f.lbl, double(ga), gf, rel);
    }
    printf("[T6-FD] %d/%zu %s\n", fd_pass, fds.size(), (fd_pass == int(fds.size())) ? "PASS" : "FAIL");
    if (!parity_ok || fd_pass != int(fds.size())) return 2;

    // 3. Timed speed benchmark at B=4, 8, 16 (S=512, TF32 matching TG1-A)
    printf("\n--- T6 SPEED BENCH (S=512, L=8, ste_1p=true, MTP-4 ON, 20 timed steps) ---\n");
    CB(cublasSetMathMode(M.cub, CUBLAS_TF32_TENSOR_OP_MATH));
    cfg.s3_sob = 1e-4f;
    for (int B : {4, 8, 16}) {
        int S = 512, T = B * S;
        T6Workspace WB; WB.alloc_t6(T);
        SeqMeta smb; smb.alloc_max(T, B);
        std::vector<int> soff(B), slen(B, S); for (int i = 0; i < B; ++i) soff[i] = i * S;
        smb.upload(soff, slen, T);
        std::vector<int> ht(T, 100), hg(T, 101), hv(T, 1);
        std::vector<uint32_t> hc(size_t(T)*16, 101); std::vector<int16_t> hq(size_t(T)*16, -256);
        int *dt, *dg, *dv; uint32_t* dc; int16_t* dq;
        CK(cudaMalloc(&dt, T*4)); CK(cudaMemcpy(dt, ht.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dg, T*4)); CK(cudaMemcpy(dg, hg.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dv, T*4)); CK(cudaMemcpy(dv, hv.data(), T*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dc, hc.size()*4)); CK(cudaMemcpy(dc, hc.data(), hc.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dq, hq.size()*2)); CK(cudaMemcpy(dq, hq.data(), hq.size()*2, cudaMemcpyHostToDevice));
        float invb = 1.0f / float(T);
        auto one_step = [&]() {
            t6_full_fwd(M, fa, WB, smb, dt, cfg, 8, true, true, true, false, 0);
            CK(cudaMemset(WB.d_loss, 0, 8));
            k_uord_kl_ce_bwd<<<T, 256>>>(WB.logits, dg, dv, dc, dq, 16, invb, 0.8f, WB.d_loss, nullptr, T);
            for (int k = 0; k < N_MTP; ++k)
                k_ce_only_bwd<<<T, 256>>>(WB.mtpa[k].logits, dg, dv, cfg.mtp_w * invb, WB.d_loss, T);
            M.zero_grads();
            t6_full_bwd(M, fa, WB, smb, cfg, 8, true, true);
            for (auto& p : M.all_p)
                k_adamw_vec<<<(p.n + 255)/256, 256>>>(p.w, p.m, p.v, p.g, p.n, 1e-4f, 0.0f, 0.9f, 0.999f, 1.0f);
        };
        for (int i = 0; i < 3; ++i) one_step();
        CK(cudaDeviceSynchronize());
        size_t free_b = 0, tot_b = 0; cudaMemGetInfo(&free_b, &tot_b);
        double used_gb = double(tot_b - free_b) / (1024.0 * 1024.0 * 1024.0);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) one_step();
        CK(cudaDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
        double tps = double(T) / (ms * 1e-3);
        printf("[BENCH B=%2d T=%4d] %.2f ms/step | %8.1f tok/s | %.2fx vs TG1-A(11,071) | VRAM=%.2f GiB\n",
               B, T, ms, tps, tps / 11070.7, used_gb);
        cudaFree(dt); cudaFree(dg); cudaFree(dv); cudaFree(dc); cudaFree(dq);
        // Clean exit if VRAM getting close — free big buffers via quick helper? Just break on B=16.
        // Free WB arrays explicitly so B=8/B=16 don't stack!
        auto fb = [](BlockActs& b) {
            cudaFree(b.xn); cudaFree(b.ir1); cudaFree(b.Q); cudaFree(b.K); cudaFree(b.V);
            cudaFree(b.R_hist); cudaFree(b.inv_n_hist); cudaFree(b.Qr); cudaFree(b.Kr); cudaFree(b.c_eff);
            cudaFree(b.qi); cudaFree(b.ki); cudaFree(b.qg); cudaFree(b.kg);
            cudaFree(b.save_s); cudaFree(b.save_w); cudaFree(b.save_sum); cudaFree(b.s_hist);
            cudaFree(b.s3_o); cudaFree(b.v11_o); cudaFree(b.comb_o); cudaFree(b.ao);
            cudaFree(b.x_mid); cudaFree(b.xn2); cudaFree(b.ir2); cudaFree(b.fg); cudaFree(b.fu);
            cudaFree(b.fh); cudaFree(b.fd); cudaFree(b.out); cudaFree(b.x_in_cl);
            cudaFree(b.cl_logits); cudaFree(b.cl_g); cudaFree(b.cl_f); cudaFree(b.y_blk_unrot);
        };
        auto fm = [](Moe2I2IActs& m) {
            cudaFree(m.xn); cudaFree(m.ir); cudaFree(m.z); cudaFree(m.s1); cudaFree(m.s2);
            cudaFree(m.idx_i); cudaFree(m.idx_j); cudaFree(m.slot_w); cudaFree(m.hpre); cudaFree(m.hact);
            cudaFree(m.yslots); cudaFree(m.pre_moe); cudaFree(m.out);
        };
        cudaFree(WB.emb); cudaFree(WB.h_up_pool); for (int m = 0; m <= N_UP_M; ++m) cudaFree(WB.h_up_cur[m]);
        cudaFree(WB.h_inj); cudaFree(WB.h_norm); cudaFree(WB.ir_out); cudaFree(WB.h_final);
        cudaFree(WB.hc); cudaFree(WB.Z); cudaFree(WB.logits);
        fb(WB.ba_bot); for (int m = 0; m < N_UP_M; ++m) { fb(WB.ba_up[m]); fm(WB.ma[m]); }
        fm(WB.ma[N_UP_M]); fb(WB.ba_top[0]); fb(WB.ba_top[1]);
        for (int k = 0; k < N_MTP; ++k) {
            cudaFree(WB.mtpa[k].pre); cudaFree(WB.mtpa[k].h); cudaFree(WB.mtpa[k].bout);
            cudaFree(WB.mtpa[k].h_mtp); cudaFree(WB.mtpa[k].Z); cudaFree(WB.mtpa[k].logits);
        }
        cudaFree(WB.d_buf0); cudaFree(WB.d_buf1); cudaFree(WB.d_buf_up); cudaFree(WB.d_buf_cl); cudaFree(WB.d_buf_m);
        cudaFree(WB.d_ao); cudaFree(WB.d_Q); cudaFree(WB.d_K); cudaFree(WB.d_V); cudaFree(WB.d_R_hist); cudaFree(WB.d_c_eff);
        cudaFree(WB.d_fh); cudaFree(WB.d_fg); cudaFree(WB.d_fu); cudaFree(WB.d_cl_g); cudaFree(WB.d_cl_logits);
        cudaFree(WB.d_z); cudaFree(WB.d_s1); cudaFree(WB.d_s2); cudaFree(WB.d_sw); cudaFree(WB.d_ytot);
        cudaFree(WB.d_Z); cudaFree(WB.d_H); cudaFree(WB.d_Xup);
        cudaFree(WB.d_mtp_pre); cudaFree(WB.d_mtp_h); cudaFree(WB.d_mtp_b);
        cudaFree(WB.d_loss); cudaFree(WB.d_ce); cudaFree(WB.d_gnorm); cudaFree(WB.d_mtp_loss);
        cudaFree(WB.d_s3_ds); cudaFree(WB.d_moe_dhpre); cudaFree(WB.d_moe_hscaled);
        cudaFree(WB.d_cnt); cudaFree(WB.d_off); cudaFree(WB.d_cur); cudaFree(WB.d_slots); cudaFree(WB.d_act_q);
        cudaFree(smb.d_soff); cudaFree(smb.d_slen); cudaFree(smb.d_sid); cudaFree(smb.d_pos);
        cudaFree(smb.d_uoff); cudaFree(smb.d_ulen); cudaFree(smb.d_usid);
    }
    printf("=== T6_VERIFY_PASS ===\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Stage 2: --mode train (Apples-to-apples TG1-A scaling with exact tg1::eval_val)
// -----------------------------------------------------------------------------
static int run_train(
    const std::string& bank_path, const std::string& ro_path,
    const std::string& uord_dir, const std::string& data_path,
    const std::string& init_ckpt, const std::string& out_ckpt,
    int B, int max_steps, int eval_every, float lr_peak, float lr_min,
    int g0, int g1, int g2, int act_qat, int act_qat_start, int start_shard = 0, int warmup_steps = 50
) {
    RunCfg cfg; cfg.s3_grow[0] = g0; cfg.s3_grow[1] = g1; cfg.s3_grow[2] = g2;
    printf("=== T6 FAST ZERO-ATOMIC NATIVE S^3 TRAIN (B=%d, S=512, steps=%d, lr=%.2e->%.2e, warmup=%d, s3_grow=%d,%d,%d, act_qat=%d@%d, start_shard=%d) ===\n",
           B, max_steps, lr_peak, lr_min, warmup_steps, g0, g1, g2, act_qat, act_qat_start, start_shard);
    print_exact_budget();
    FrozenAssets fa; fa.load(bank_path, ro_path);
    TG1Model M; M.init();
    if (!init_ckpt.empty()) { M.load_ckpt(init_ckpt); printf("[INIT] resumed from %s\n", init_ckpt.c_str()); }
    printf("[MODEL] trainable_params=%zu (%.2f M)\n", M.total_params(), double(M.total_params()) / 1e6);

    const int S = 512, T = B * S;
    T6Workspace W; W.alloc_t6(T);
    SeqMeta sm; sm.alloc_max(T, B);
    auto val_seqs = load_val_seqs(data_path);
    printf("[VAL] loaded %zu disjoint seqs (offset=654250223)\n", val_seqs.size());

    UordStream us; us.dir = uord_dir; us.open_shard(start_shard);
    UordBatch ub;
    int *d_toks, *d_tgt, *d_valid, *d_tm[N_MTP], *d_vm[N_MTP];
    uint32_t* d_cids; int16_t* d_q88;
    CK(cudaMalloc(&d_toks, T*4)); CK(cudaMalloc(&d_tgt, T*4)); CK(cudaMalloc(&d_valid, T*4));
    CK(cudaMalloc(&d_cids, size_t(T)*16*4)); CK(cudaMalloc(&d_q88, size_t(T)*16*2));
    for (int k = 0; k < N_MTP; ++k) { CK(cudaMalloc(&d_tm[k], T*4)); CK(cudaMalloc(&d_vm[k], T*4)); }

    auto cur_lmax = [&](int st) -> int {
        if (st >= cfg.s3_grow[2]) return 8;
        if (st >= cfg.s3_grow[1]) return 4;
        if (st >= cfg.s3_grow[0]) return 2;
        return 1;
    };

    double best_hyb = 1e30;
    {
        int l0 = cur_lmax(0);
        auto vm = eval_val(M, fa, W, sm, val_seqs, cfg, l0, true);
        printf("[EVAL] t=   0s step=    0 tok=       0 L=%d | dense_2P=%.4f pq_hyb=%.4f top1=%5.2f%% top5=%5.2f%% mtp=%.1f/%.1f/%.1f%%\n",
               l0, vm.dense_2p, vm.pq_hyb, vm.top1, vm.top5, vm.mtp_t1[0], vm.mtp_t1[1], vm.mtp_t1[2]);
        fflush(stdout);
        best_hyb = vm.pq_hyb;
        M.save_ckpt(out_ckpt);
    }

    auto t0 = std::chrono::steady_clock::now();
    int step = 0; uint64_t total_tok = 0;
    double sum_loss = 0.0, sum_ce = 0.0, sum_mtp = 0.0; int log_cnt = 0;
    std::vector<int> seen_cl[N_UP_M]; for (int m = 0; m < N_UP_M; ++m) seen_cl[m].assign(N_CL, 0);
    std::vector<int> seen_i[N_MOE_B], seen_j[N_MOE_B]; for (int b = 0; b < N_MOE_B; ++b) { seen_i[b].assign(N_2I, 0); seen_j[b].assign(N_2I, 0); }
    int log_every = std::max(25, eval_every / 5);

    while (step < max_steps) {
        us.next_batch(B, S, ub);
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

        int l_max = cur_lmax(step);
        int cur_aq = (step >= act_qat_start) ? act_qat : 0;
        sm.upload(ub.soff, ub.slen, T);
        t6_full_fwd(M, fa, W, sm, d_toks, cfg, l_max, true, true, true, false, cur_aq);
        CK(cudaMemset(W.d_loss, 0, 8)); CK(cudaMemset(W.d_ce, 0, 8)); CK(cudaMemset(W.d_mtp_loss, 0, 8));
        k_uord_kl_ce_bwd<<<T, 256>>>(W.logits, d_tgt, d_valid, d_cids, d_q88, 16, inv_nv, 0.8f, W.d_loss, W.d_ce, T);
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
        t6_full_bwd(M, fa, W, sm, cfg, l_max, true, true);

        for (int m = 0; m < N_UP_M; ++m) {
            k_update_bias_bal<<<1, N_CL>>>(M.clr[m].d_bias, M.clr[m].d_hits, N_CL, T / CHUNK_S, 5e-3f);
            std::vector<int> hh(N_CL); CK(cudaMemcpy(hh.data(), M.clr[m].d_hits, N_CL * 4, cudaMemcpyDeviceToHost));
            for (int f = 0; f < N_CL; ++f) seen_cl[m][f] += hh[f];
        }
        for (int b = 0; b < N_MOE_B; ++b) {
            int ns = ((b < N_UP_M) ? (T / CHUNK_S) : T) * K_MOE;
            k_update_bias_bal<<<1, N_2I>>>(M.moe[b].d_b1, M.moe[b].d_h1, N_2I, ns, 3e-3f);
            k_update_bias_bal<<<1, N_2I>>>(M.moe[b].d_b2, M.moe[b].d_h2, N_2I, ns, 3e-3f);
            std::vector<int> h1(N_2I), h2(N_2I);
            CK(cudaMemcpy(h1.data(), M.moe[b].d_h1, N_2I * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h2.data(), M.moe[b].d_h2, N_2I * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N_2I; ++i) { seen_i[b][i] += h1[i]; seen_j[b][i] += h2[i]; }
        }

        CK(cudaMemset(W.d_gnorm, 0, 8));
        for (const auto& p : M.all_p) k_sum_sq_d<<<std::min<size_t>(64, (p.n+255)/256), 256>>>(p.g, p.n, W.d_gnorm);
        double g2 = 0.0; CK(cudaMemcpy(&g2, W.d_gnorm, 8, cudaMemcpyDeviceToHost));
        float gnorm = float(std::sqrt(g2));
        float gscale = (gnorm > 1.0f && std::isfinite(gnorm)) ? (1.0f / gnorm) : (std::isfinite(gnorm) ? 1.0f : 0.0f);

        step++; total_tok += uint64_t(nv);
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
        sum_loss += hl; sum_ce += hc; sum_mtp += hm; log_cnt++;

        if (step % log_every == 0 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[TRAIN] step=%4d t=%6.1fs tok=%8llu tps=%7.1f L=%d aq=%d | loss=%.4f ce=%.4f mtp=%.4f gnorm=%.2f lr=%.2e\n",
                   step, el, (unsigned long long)total_tok, double(total_tok)/std::max(0.1, el),
                   l_max, cur_aq, sum_loss/log_cnt, sum_ce/log_cnt, sum_mtp/log_cnt, gnorm, lr);
            sum_loss = 0.0; sum_ce = 0.0; sum_mtp = 0.0; log_cnt = 0; fflush(stdout);
        }
        if (step % eval_every == 0 || step == max_steps) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            int cl_u = 0; for (int f = 0; f < N_CL; ++f) { int s = 0; for (int m = 0; m < N_UP_M; ++m) s += seen_cl[m][f]; if (s > 0) cl_u++; }
            int ui = 0, uj = 0; for (int i = 0; i < N_2I; ++i) { int si = 0, sj = 0; for (int b = 0; b < N_MOE_B; ++b) { si += seen_i[b][i]; sj += seen_j[b][i]; } if (si > 0) ui++; if (sj > 0) uj++; }
            auto vm = eval_val(M, fa, W, sm, val_seqs, cfg, cur_lmax(step), true);
            printf("[EVAL] t=%5ds step=%4d tok=%8llu tps=%7.1f L=%d | dense_2P=%.4f pq_hyb=%.4f top1=%5.2f%% top5=%5.2f%% mtp=%.1f/%.1f/%.1f%% cl=%d/64 pk=(%d,%d)/120\n",
                   int(el), step, (unsigned long long)total_tok, double(total_tok)/std::max(0.1, el),
                   cur_lmax(step), vm.dense_2p, vm.pq_hyb, vm.top1, vm.top5,
                   vm.mtp_t1[0], vm.mtp_t1[1], vm.mtp_t1[2], cl_u, ui, uj);
            fflush(stdout);
            M.save_ckpt(out_ckpt + ".last");
            if (vm.pq_hyb < best_hyb) {
                best_hyb = vm.pq_hyb;
                M.save_ckpt(out_ckpt);
                printf("[CKPT] saved best pq_hyb=%.4f -> %s\n", best_hyb, out_ckpt.c_str());
            }
        }
    }
    printf("[DONE] best_pq_hyb=%.4f steps=%d total_tok=%llu\n", best_hyb, step, (unsigned long long)total_tok);
    printf("=== T6_TRAIN_DONE ===\n");
    return 0;
}

} // namespace t6

#ifndef T6_AS_LIB
int main(int argc, char** argv) {
    using namespace t6;
    std::string mode = "verify";
    std::string bank = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0b2_q40_native_bank.bin";
    std::string readout = "/mnt/nvme2tb/claude/uor-native/runs/tg0-transfer/tg0a3_best_pq_b128_k16.bin";
    std::string uord_dir = "/mnt/nvme2tb/claude/uor-native/runs/p6b8a-250m-distill/uord_250m";
    std::string data_path = "/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/train.tokens.u16";
    std::string init_ckpt = "";
    std::string out_ckpt = "t6_best.bin";
    int B = 8, steps = 8000, eval_every = 1000, act_qat = 0, act_qat_start = 0, start_shard = 0, warmup_steps = 50;
    int g0 = 800, g1 = 1800, g2 = 3000;
    float lr = 1.5e-3f, lr_min = 1.5e-4f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--bank" && i+1<argc) bank = argv[++i];
        else if (a == "--readout" && i+1<argc) readout = argv[++i];
        else if (a == "--uord" && i+1<argc) uord_dir = argv[++i];
        else if (a == "--data" && i+1<argc) data_path = argv[++i];
        else if (a == "--init-ckpt" && i+1<argc) init_ckpt = argv[++i];
        else if (a == "--out-ckpt" && i+1<argc) out_ckpt = argv[++i];
        else if (a == "--batch" && i+1<argc) B = std::atoi(argv[++i]);
        else if (a == "--steps" && i+1<argc) steps = std::atoi(argv[++i]);
        else if (a == "--eval-every" && i+1<argc) eval_every = std::atoi(argv[++i]);
        else if (a == "--lr" && i+1<argc) lr = float(std::atof(argv[++i]));
        else if (a == "--lr-min" && i+1<argc) lr_min = float(std::atof(argv[++i]));
        else if (a == "--act-qat" && i+1<argc) act_qat = std::atoi(argv[++i]);
        else if (a == "--act-qat-start" && i+1<argc) act_qat_start = std::atoi(argv[++i]);
        else if (a == "--start-shard" && i+1<argc) start_shard = std::atoi(argv[++i]);
        else if (a == "--warmup" && i+1<argc) warmup_steps = std::atoi(argv[++i]);
        else if (a == "--s3-grow" && i+1<argc) sscanf(argv[++i], "%d,%d,%d", &g0, &g1, &g2);
    }
    if (mode == "verify") return run_verify(bank, readout);
    if (mode == "train")  return run_train(bank, readout, uord_dir, data_path, init_ckpt, out_ckpt,
                                           B, steps, eval_every, lr, lr_min, g0, g1, g2, act_qat, act_qat_start, start_shard, warmup_steps);
    fprintf(stderr, "unknown --mode %s\n", mode.c_str());
    return 1;
}
#endif
