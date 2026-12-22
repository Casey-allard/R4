#pragma once

#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen4GpuTopMState Qwen4GpuTopMState;

Qwen4GpuTopMState* qwen4_gpu_topm_create(int32_t max_rows, int32_t max_cand, int32_t max_vocab);
void qwen4_gpu_topm_destroy(Qwen4GpuTopMState* st);
void qwen4_gpu_topm_clear_batch(Qwen4GpuTopMState* st);

// Called from llama.cpp logits_gpu_cb (after backend sync).
// Returns 0 on success, non-zero on error.
int qwen4_gpu_topm_run(
    Qwen4GpuTopMState* st,
    const float* d_logits,
    int32_t n_outputs,
    int32_t n_vocab,
    int32_t row_offset,
    int32_t top_m,
    bool is_host
);

// Accessors valid after llama_decode() returns for rows [0, max_rows).
// count >= 0 means GPU candidates are in vals/ids at row * max_cand and
// exact full-threshold double sum_exp is in qwen4_gpu_topm_sum_exp(st)[row].
// count < 0 means full raw row is in qwen4_gpu_topm_fallback_row(st, row).
int32_t qwen4_gpu_topm_max_cand(const Qwen4GpuTopMState* st);
const int32_t* qwen4_gpu_topm_counts(const Qwen4GpuTopMState* st);
const float* qwen4_gpu_topm_max(const Qwen4GpuTopMState* st);
const double* qwen4_gpu_topm_sum_exp(const Qwen4GpuTopMState* st);
const float* qwen4_gpu_topm_vals(const Qwen4GpuTopMState* st);
const int32_t* qwen4_gpu_topm_ids(const Qwen4GpuTopMState* st);
const float* qwen4_gpu_topm_fallback_row(const Qwen4GpuTopMState* st, int32_t row);

double qwen4_gpu_topm_elapsed_s(const Qwen4GpuTopMState* st);
uint64_t qwen4_gpu_topm_fallback_count(const Qwen4GpuTopMState* st);
uint64_t qwen4_gpu_topm_host_count(const Qwen4GpuTopMState* st);
const char* qwen4_gpu_topm_last_error(const Qwen4GpuTopMState* st);

#ifdef __cplusplus
}
#endif
