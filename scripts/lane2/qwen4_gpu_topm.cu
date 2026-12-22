#include "qwen4_gpu_topm.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (other > v) v = other;
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ __launch_bounds__(256) void qwen4_filter_logits_kernel(
    const float* __restrict__ d_logits,
    int32_t n_outputs,
    int32_t n_vocab,
    int32_t top_m,
    int32_t max_cand,
    float* __restrict__ d_vals,
    int32_t* __restrict__ d_ids,
    int32_t* __restrict__ d_counts,
    float* __restrict__ d_max,
    double* __restrict__ d_sum_exp
) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= n_outputs) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const float* row = d_logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
    float* out_v = d_vals + static_cast<size_t>(r) * static_cast<size_t>(max_cand);
    int32_t* out_i = d_ids + static_cast<size_t>(r) * static_cast<size_t>(max_cand);

    __shared__ float s_wmax[8];
    __shared__ double s_wsum[8];
    __shared__ int32_t s_wcnt[8];
    __shared__ int32_t s_hist[512];
    __shared__ float s_max;
    __shared__ float s_top_thresh;
    __shared__ double s_sum_exp;
    __shared__ int32_t s_total_cnt;
    __shared__ int32_t s_out_cnt;

    // Pass 1: exact row max (zero exp)
    float local_max = -INFINITY;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        float lv = row[v];
        if (lv > local_max) local_max = lv;
    }
    local_max = warp_max_f32(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    s_hist[tid] = 0;
    s_hist[tid + 256] = 0;
    __syncthreads();

    if (warp == 0) {
        float wm = (lane < 8) ? s_wmax[lane] : -INFINITY;
        wm = warp_max_f32(wm);
        if (lane == 0) s_max = wm;
    }
    __syncthreads();

    const float row_max = s_max;

    // Pass 2: exact double sum_exp + 512-bin histogram over [row_max - 14.0f, row_max]
    const float thresh1 = row_max - 14.0f;
    double local_sum = 0.0;
    int32_t local_cnt = 0;
    for (int32_t v = tid; v < n_vocab; v += 256) {
        float lv = row[v];
        if (lv >= thresh1) {
            local_sum += static_cast<double>(expf(lv - row_max));
            ++local_cnt;
            int b = static_cast<int>((row_max - lv) * 32.0f);
            if (b < 0) b = 0;
            else if (b > 511) b = 511;
            atomicAdd(&s_hist[b], 1);
        }
    }
    local_sum = warp_sum_f64(local_sum);
    local_cnt = warp_sum_i32(local_cnt);
    if (lane == 0) {
        s_wsum[warp] = local_sum;
        s_wcnt[warp] = local_cnt;
    }
    __syncthreads();

    if (warp == 0) {
        double ws = (lane < 8) ? s_wsum[lane] : 0.0;
        int32_t wc = (lane < 8) ? s_wcnt[lane] : 0;
        ws = warp_sum_f64(ws);
        wc = warp_sum_i32(wc);
        if (lane == 0) {
            s_sum_exp = ws;
            s_total_cnt = wc;
        }
    }
    __syncthreads();

    bool used_thresh2 = false;
    if (s_total_cnt < top_m) {
        used_thresh2 = true;
        s_hist[tid] = 0;
        s_hist[tid + 256] = 0;
        __syncthreads();

        const float thresh2 = row_max - 24.0f;
        const float scale2 = 511.0f / 24.0f;
        double local_sum2 = 0.0;
        int32_t local_cnt2 = 0;
        for (int32_t v = tid; v < n_vocab; v += 256) {
            float lv = row[v];
            if (lv >= thresh2) {
                local_sum2 += static_cast<double>(expf(lv - row_max));
                ++local_cnt2;
                int b = static_cast<int>((row_max - lv) * scale2);
                if (b < 0) b = 0;
                else if (b > 511) b = 511;
                atomicAdd(&s_hist[b], 1);
            }
        }
        local_sum2 = warp_sum_f64(local_sum2);
        local_cnt2 = warp_sum_i32(local_cnt2);
        if (lane == 0) {
            s_wsum[warp] = local_sum2;
            s_wcnt[warp] = local_cnt2;
        }
        __syncthreads();

        if (warp == 0) {
            double ws = (lane < 8) ? s_wsum[lane] : 0.0;
            int32_t wc = (lane < 8) ? s_wcnt[lane] : 0;
            ws = warp_sum_f64(ws);
            wc = warp_sum_i32(wc);
            if (lane == 0) {
                s_sum_exp = ws;
                s_total_cnt = wc;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (s_total_cnt < top_m) {
            s_out_cnt = -1;
        } else {
            const float bin_width = used_thresh2 ? (24.0f / 511.0f) : (1.0f / 32.0f);
            const float active_thresh = used_thresh2 ? (row_max - 24.0f) : thresh1;
            int32_t cum = 0;
            int32_t sel_b = 511;
            for (int32_t b = 0; b < 512; ++b) {
                cum += s_hist[b];
                if (cum >= top_m) {
                    sel_b = b;
                    break;
                }
            }
            s_top_thresh = fmaxf(active_thresh, row_max - static_cast<float>(sel_b + 1) * bin_width - 1e-4f);
            s_out_cnt = 0;
        }
    }
    __syncthreads();

    // Pass 3: collect tight top-M superset (>= s_top_thresh)
    if (s_out_cnt >= 0) {
        const float top_thresh = s_top_thresh;
        for (int32_t v = tid; v < n_vocab; v += 256) {
            float lv = row[v];
            if (lv >= top_thresh) {
                int32_t pos = atomicAdd(&s_out_cnt, 1);
                if (pos < max_cand) {
                    out_v[pos] = lv;
                    out_i[pos] = v;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_max[r] = row_max;
        d_sum_exp[r] = s_sum_exp;
        const int32_t oc = s_out_cnt;
        d_counts[r] = (s_total_cnt >= top_m && oc >= top_m && oc <= max_cand) ? oc : -1;
    }
}

} // namespace

struct Qwen4GpuTopMState {
    int32_t max_rows = 0;
    int32_t max_cand = 0;
    int32_t max_vocab = 0;
    cudaStream_t stream = nullptr;

    float* d_vals = nullptr;
    int32_t* d_ids = nullptr;
    int32_t* d_counts = nullptr;
    float* d_max = nullptr;
    double* d_sum_exp = nullptr;

    float* h_vals = nullptr;
    int32_t* h_ids = nullptr;
    int32_t* h_counts = nullptr;
    float* h_max = nullptr;
    double* h_sum_exp = nullptr;

    std::unordered_map<int32_t, std::vector<float>> fallback_rows;
    double elapsed_s = 0.0;
    uint64_t fallback_count = 0;
    uint64_t host_count = 0;
    std::string last_error;
};

static bool check_cuda(Qwen4GpuTopMState* st, cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    st->last_error = std::string(what) + ": " + cudaGetErrorString(err);
    return false;
}

extern "C" {

Qwen4GpuTopMState* qwen4_gpu_topm_create(int32_t max_rows, int32_t max_cand, int32_t max_vocab) {
    auto* st = new Qwen4GpuTopMState();
    st->max_rows = max_rows;
    st->max_cand = max_cand;
    st->max_vocab = max_vocab;

    const size_t n_cand_elems = static_cast<size_t>(max_rows) * static_cast<size_t>(max_cand);
    const size_t bytes_vals = n_cand_elems * sizeof(float);
    const size_t bytes_ids = n_cand_elems * sizeof(int32_t);
    const size_t bytes_cnt = static_cast<size_t>(max_rows) * sizeof(int32_t);
    const size_t bytes_max = static_cast<size_t>(max_rows) * sizeof(float);
    const size_t bytes_sum = static_cast<size_t>(max_rows) * sizeof(double);

    bool ok = true;
    ok = ok && check_cuda(st, cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    ok = ok && check_cuda(st, cudaMalloc(&st->d_vals, bytes_vals), "cudaMalloc d_vals");
    ok = ok && check_cuda(st, cudaMalloc(&st->d_ids, bytes_ids), "cudaMalloc d_ids");
    ok = ok && check_cuda(st, cudaMalloc(&st->d_counts, bytes_cnt), "cudaMalloc d_counts");
    ok = ok && check_cuda(st, cudaMalloc(&st->d_max, bytes_max), "cudaMalloc d_max");
    ok = ok && check_cuda(st, cudaMalloc(&st->d_sum_exp, bytes_sum), "cudaMalloc d_sum_exp");

    ok = ok && check_cuda(st, cudaHostAlloc(&st->h_vals, bytes_vals, cudaHostAllocDefault), "cudaHostAlloc h_vals");
    ok = ok && check_cuda(st, cudaHostAlloc(&st->h_ids, bytes_ids, cudaHostAllocDefault), "cudaHostAlloc h_ids");
    ok = ok && check_cuda(st, cudaHostAlloc(&st->h_counts, bytes_cnt, cudaHostAllocDefault), "cudaHostAlloc h_counts");
    ok = ok && check_cuda(st, cudaHostAlloc(&st->h_max, bytes_max, cudaHostAllocDefault), "cudaHostAlloc h_max");
    ok = ok && check_cuda(st, cudaHostAlloc(&st->h_sum_exp, bytes_sum, cudaHostAllocDefault), "cudaHostAlloc h_sum_exp");

    if (!ok) {
        qwen4_gpu_topm_destroy(st);
        return nullptr;
    }
    std::memset(st->h_counts, 0, bytes_cnt);
    return st;
}

void qwen4_gpu_topm_destroy(Qwen4GpuTopMState* st) {
    if (!st) return;
    if (st->stream) cudaStreamDestroy(st->stream);
    if (st->d_vals) cudaFree(st->d_vals);
    if (st->d_ids) cudaFree(st->d_ids);
    if (st->d_counts) cudaFree(st->d_counts);
    if (st->d_max) cudaFree(st->d_max);
    if (st->d_sum_exp) cudaFree(st->d_sum_exp);
    if (st->h_vals) cudaFreeHost(st->h_vals);
    if (st->h_ids) cudaFreeHost(st->h_ids);
    if (st->h_counts) cudaFreeHost(st->h_counts);
    if (st->h_max) cudaFreeHost(st->h_max);
    if (st->h_sum_exp) cudaFreeHost(st->h_sum_exp);
    delete st;
}

void qwen4_gpu_topm_clear_batch(Qwen4GpuTopMState* st) {
    if (!st) return;
    st->fallback_rows.clear();
    st->last_error.clear();
}

int qwen4_gpu_topm_run(
    Qwen4GpuTopMState* st,
    const float* d_logits,
    int32_t n_outputs,
    int32_t n_vocab,
    int32_t row_offset,
    int32_t top_m,
    bool is_host
) {
    if (!st || !d_logits || n_outputs <= 0) return 0;
    auto t0 = std::chrono::steady_clock::now();

    if (row_offset < 0 || row_offset + n_outputs > st->max_rows) {
        st->last_error = "qwen4_gpu_topm_run: row_offset + n_outputs exceeds max_rows";
        return -1;
    }
    if (n_vocab > st->max_vocab) {
        st->last_error = "qwen4_gpu_topm_run: n_vocab exceeds max_vocab";
        return -2;
    }

    if (is_host) {
        st->host_count += static_cast<uint64_t>(n_outputs);
        for (int32_t r = 0; r < n_outputs; ++r) {
            const int32_t dst_r = row_offset + r;
            st->h_counts[dst_r] = -1;
            auto& buf = st->fallback_rows[dst_r];
            buf.resize(static_cast<size_t>(n_vocab));
            std::memcpy(buf.data(), d_logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab), static_cast<size_t>(n_vocab) * sizeof(float));
        }
        st->elapsed_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    qwen4_filter_logits_kernel<<<n_outputs, 256, 0, st->stream>>>(
        d_logits,
        n_outputs,
        n_vocab,
        top_m,
        st->max_cand,
        st->d_vals,
        st->d_ids,
        st->d_counts,
        st->d_max,
        st->d_sum_exp
    );
    if (!check_cuda(st, cudaGetLastError(), "launch qwen4_filter_logits_kernel")) return -3;

    const size_t cand_elems = static_cast<size_t>(n_outputs) * static_cast<size_t>(st->max_cand);
    const size_t dst_cand_off = static_cast<size_t>(row_offset) * static_cast<size_t>(st->max_cand);

    if (!check_cuda(st, cudaMemcpyAsync(st->h_counts + row_offset, st->d_counts, static_cast<size_t>(n_outputs) * sizeof(int32_t), cudaMemcpyDeviceToHost, st->stream), "cudaMemcpyAsync h_counts")) return -4;
    if (!check_cuda(st, cudaMemcpyAsync(st->h_max + row_offset, st->d_max, static_cast<size_t>(n_outputs) * sizeof(float), cudaMemcpyDeviceToHost, st->stream), "cudaMemcpyAsync h_max")) return -5;
    if (!check_cuda(st, cudaMemcpyAsync(st->h_sum_exp + row_offset, st->d_sum_exp, static_cast<size_t>(n_outputs) * sizeof(double), cudaMemcpyDeviceToHost, st->stream), "cudaMemcpyAsync h_sum_exp")) return -6;
    if (!check_cuda(st, cudaMemcpyAsync(st->h_vals + dst_cand_off, st->d_vals, cand_elems * sizeof(float), cudaMemcpyDeviceToHost, st->stream), "cudaMemcpyAsync h_vals")) return -7;
    if (!check_cuda(st, cudaMemcpyAsync(st->h_ids + dst_cand_off, st->d_ids, cand_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, st->stream), "cudaMemcpyAsync h_ids")) return -8;
    if (!check_cuda(st, cudaStreamSynchronize(st->stream), "cudaStreamSynchronize")) return -9;

    // Copy full row ONLY for rare rows that fell outside [top_m, max_cand]
    for (int32_t r = 0; r < n_outputs; ++r) {
        const int32_t dst_r = row_offset + r;
        if (st->h_counts[dst_r] < 0) {
            st->fallback_count += 1;
            auto& buf = st->fallback_rows[dst_r];
            buf.resize(static_cast<size_t>(n_vocab));
            if (!check_cuda(
                st,
                cudaMemcpy(
                    buf.data(),
                    d_logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab),
                    static_cast<size_t>(n_vocab) * sizeof(float),
                    cudaMemcpyDeviceToHost
                ),
                "cudaMemcpy fallback_row"
            )) {
                return -10;
            }
        }
    }

    st->elapsed_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

int32_t qwen4_gpu_topm_max_cand(const Qwen4GpuTopMState* st) { return st ? st->max_cand : 0; }
const int32_t* qwen4_gpu_topm_counts(const Qwen4GpuTopMState* st) { return st ? st->h_counts : nullptr; }
const float* qwen4_gpu_topm_max(const Qwen4GpuTopMState* st) { return st ? st->h_max : nullptr; }
const double* qwen4_gpu_topm_sum_exp(const Qwen4GpuTopMState* st) { return st ? st->h_sum_exp : nullptr; }
const float* qwen4_gpu_topm_vals(const Qwen4GpuTopMState* st) { return st ? st->h_vals : nullptr; }
const int32_t* qwen4_gpu_topm_ids(const Qwen4GpuTopMState* st) { return st ? st->h_ids : nullptr; }

const float* qwen4_gpu_topm_fallback_row(const Qwen4GpuTopMState* st, int32_t row) {
    if (!st) return nullptr;
    auto it = st->fallback_rows.find(row);
    if (it == st->fallback_rows.end()) return nullptr;
    return it->second.data();
}

double qwen4_gpu_topm_elapsed_s(const Qwen4GpuTopMState* st) { return st ? st->elapsed_s : 0.0; }
uint64_t qwen4_gpu_topm_fallback_count(const Qwen4GpuTopMState* st) { return st ? st->fallback_count : 0; }
uint64_t qwen4_gpu_topm_host_count(const Qwen4GpuTopMState* st) { return st ? st->host_count : 0; }
const char* qwen4_gpu_topm_last_error(const Qwen4GpuTopMState* st) { return st ? st->last_error.c_str() : ""; }

} // extern "C"
