// Rule 4 Geometric Weight Code CUDA STE Helpers (SM_89 / RTX 4090)
//
// Drop-in __device__ quantizers for straight-through estimator (STE) training in
// `uor-r4-cuda-train`. Bit-aligned with `crates/uor-r4-core/src/weight_codes.rs`
// and `src/engine/geometricWeightCodes.ts`.
//
// Usage in CUDA training bake-off:
//   - Call `e8_ste_quantize_8_lvl1(w8, q8, &idx1, &gain1)` for 1-level E8 (~1.75 bpw)
//   - Call `e8_ste_quantize_8_lvl2(w8, q8, &idx1, &idx2, &gain1, share_half)` for 2-level E8 (~2.75 bpw)
//   - Backward pass uses standard STE: pass dL/dq straight through to master float weights w.

#pragma once
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint8_t e8_encode_type_a(int i, int j, int si, int sj) {
  int pair_idx = 0;
  for (int a = 0; a < i; ++a) pair_idx += (7 - a);
  pair_idx += (j - i - 1);
  int s_bits = (si < 0 ? 2 : 0) | (sj < 0 ? 1 : 0);
  return (uint8_t)(pair_idx * 4 + s_bits);
}

// Exact O(1) spherical nearest-E8-root quantizer (~16 comparisons + 8 adds, ZERO LUT reads!)
// Writes quantized 8-vector `q_out[0..7] = gain * r`, root index `0..239` (or 240 if zero), and gain.
__device__ __forceinline__ void e8_ste_quantize_8_lvl1(
    const float w[8],
    float q_out[8],
    uint8_t* idx_out,
    float* gain_out) {
  // 1. Best Type A root: top-2 coordinates by |w[k]|
  int i1 = 0, i2 = 1;
  float abs1 = -1.0f, abs2 = -1.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float a = fabsf(w[k]);
    if (a > abs1) {
      abs2 = abs1; i2 = i1;
      abs1 = a;    i1 = k;
    } else if (a > abs2) {
      abs2 = a;    i2 = k;
    }
  }
  float dot_a = abs1 + abs2;
  if (dot_a <= 1e-12f) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) q_out[k] = 0.0f;
    *idx_out = 240;
    *gain_out = 0.0f;
    return;
  }

  // 2. Best Type B root: even-parity (±1/2)^8 (Hamming [8,4,4] Construction A)
  float sum_abs = 0.0f;
  int neg_count = 0;
  int min_idx = 0;
  float min_abs = 1e30f;
  uint32_t mask8 = 0u;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float a = fabsf(w[k]);
    sum_abs += a;
    if (w[k] < 0.0f) {
      neg_count++;
      mask8 |= (1u << k);
    }
    if (a < min_abs) {
      min_abs = a;
      min_idx = k;
    }
  }
  float dot_b = 0.5f * sum_abs;
  if (neg_count & 1) {
    dot_b -= min_abs;
    mask8 ^= (1u << min_idx);
  }

  if (dot_a >= dot_b) {
    int lo = (i1 < i2) ? i1 : i2;
    int hi = (i1 < i2) ? i2 : i1;
    int si = (w[lo] < 0.0f) ? -1 : 1;
    int sj = (w[hi] < 0.0f) ? -1 : 1;
    float g = 0.5f * dot_a;
    #pragma unroll
    for (int k = 0; k < 8; ++k) q_out[k] = 0.0f;
    q_out[lo] = (float)si * g;
    q_out[hi] = (float)sj * g;
    *idx_out = e8_encode_type_a(lo, hi, si, sj);
    *gain_out = g;
  } else {
    float g = 0.5f * dot_b;
    float half_g = 0.5f * g;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      q_out[k] = ((mask8 >> k) & 1u) ? -half_g : half_g;
    }
    *idx_out = (uint8_t)(112u + (mask8 & 0x7fu));
    *gain_out = g;
  }
}

// 2-Level E8 residual STE quantizer (~2.75 bpw when share_half=true, ~3.25 bpw when false).
__device__ __forceinline__ void e8_ste_quantize_8_lvl2(
    const float w[8],
    float q_out[8],
    uint8_t* idx1_out,
    uint8_t* idx2_out,
    float* gain1_out,
    float* gain2_out,
    bool share_half) {
  float q1[8];
  e8_ste_quantize_8_lvl1(w, q1, idx1_out, gain1_out);

  float res[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) res[k] = w[k] - q1[k];

  float q2_free[8];
  float g2_free = 0.0f;
  e8_ste_quantize_8_lvl1(res, q2_free, idx2_out, &g2_free);

  if (share_half) {
    // Dyadic g2 = g1 / 2 (pure right-shift at serving time) if it reduces MSE
    float g2_cand = 0.5f * (*gain1_out);
    float dot2 = 2.0f * g2_free; // since g2_free = dot2 / 2
    if (dot2 * g2_cand - g2_cand * g2_cand > 0.0f && g2_free > 1e-12f) {
      float scale_ratio = g2_cand / g2_free;
      #pragma unroll
      for (int k = 0; k < 8; ++k) q_out[k] = q1[k] + q2_free[k] * scale_ratio;
      *gain2_out = g2_cand;
    } else {
      #pragma unroll
      for (int k = 0; k < 8; ++k) q_out[k] = q1[k];
      *idx2_out = 240;
      *gain2_out = 0.0f;
    }
  } else {
    #pragma unroll
    for (int k = 0; k < 8; ++k) q_out[k] = q1[k] + q2_free[k];
    *gain2_out = g2_free;
  }
}
