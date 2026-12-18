// Rule 4 Geometric Weight Code CUDA STE Helpers (SM_89 / RTX 4090)
//
// Drop-in __device__ quantizers for straight-through estimator (STE) training in
// `uor-r4-cuda-train`. Bit-aligned with `crates/uor-r4-core/src/weight_codes.rs`
// and `src/engine/geometricWeightCodes.ts`.
//
// Honest bit-budget accounting (matches TS/Rust serving bit-rates):
//   Every group of 64 weights shares ONE FP16-compatible `group_scale = max_gain / 15.0f`,
//   and each sub-block's gain is snapped to a 4-bit integer `q in [0..15]`:
//     - `e8_ste_quantize_group64(..., levels=1)`                -> 1.75 bpw (8b idx + 4b gain / 8w + 16b/64w)
//     - `e8_ste_quantize_group64(..., levels=2, share_half=true)` -> 2.75 bpw (16b idx + 4b gain / 8w + 16b/64w)
//     - `hopf2i_ste_quantize_group64(..., levels=1)`            -> 3.00 bpw (7b idx + 4b gain / 4w + 16b/64w)
//     - `hopf2i_ste_quantize_group64(..., levels=2, share_half=true)` -> 4.75 bpw
//
// Backward pass uses standard STE: pass dL/dq straight through to master float weights w.

#pragma once
#include <math.h>
#include <stdint.h>

// ============================================================================
// 1. 8D E8 LATTICE MINIMAL-ROOT QUANTIZER (240 ROOTS, O(1) CONWAY-SLOANE)
// ============================================================================

__device__ __forceinline__ uint8_t e8_encode_type_a(int i, int j, int si, int sj) {
  int pair_idx = 0;
  for (int a = 0; a < i; ++a) pair_idx += (7 - a);
  pair_idx += (j - i - 1);
  int s_bits = (si < 0 ? 2 : 0) | (sj < 0 ? 1 : 0);
  return (uint8_t)(pair_idx * 4 + s_bits);
}

// Reconstruct unit-scale E8 root (||r||^2 = 2.0) into r_out[0..7] from canonical index 0..239.
__device__ __forceinline__ void e8_decode_root_float(uint8_t idx, float r_out[8]) {
  #pragma unroll
  for (int k = 0; k < 8; ++k) r_out[k] = 0.0f;
  if (idx >= 240) return;

  if (idx < 112) {
    int pair_idx = idx >> 2;
    int s_bits = idx & 3;
    int i = 0;
    while (pair_idx >= (7 - i)) {
      pair_idx -= (7 - i);
      ++i;
    }
    int j = i + 1 + pair_idx;
    r_out[i] = (s_bits & 2) ? -1.0f : 1.0f;
    r_out[j] = (s_bits & 1) ? -1.0f : 1.0f;
    return;
  }

  uint32_t mask7 = (uint32_t)(idx - 112);
  int neg_count = 0;
  #pragma unroll
  for (int k = 0; k < 7; ++k) {
    int neg = (mask7 >> k) & 1;
    neg_count += neg;
    r_out[k] = neg ? -0.5f : 0.5f;
  }
  r_out[7] = (neg_count & 1) ? -0.5f : 0.5f;
}

// Exact O(1) spherical nearest-E8-root finder (~16 comparisons + 8 adds, ZERO LUT reads).
__device__ __forceinline__ void e8_find_nearest_root(
    const float w[8],
    uint8_t* idx_out,
    float* dot_out,
    float* gain_out) {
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
    *idx_out = 240;
    *dot_out = 0.0f;
    *gain_out = 0.0f;
    return;
  }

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
    *idx_out = e8_encode_type_a(lo, hi, si, sj);
    *dot_out = dot_a;
    *gain_out = 0.5f * dot_a;
  } else {
    *idx_out = (uint8_t)(112u + (mask8 & 0x7fu));
    *dot_out = dot_b;
    *gain_out = 0.5f * dot_b;
  }
}

// Honest group-64 E8 STE quantizer (8 blocks of 8 weights sharing 1 group scale + 4-bit block gains).
// Exact bit-budget parity with TS/Rust:
//   levels=1                 -> 1.75 bpw
//   levels=2, share_half=1   -> 2.75 bpw (dyadic g2 = g1 / 2)
//   levels=2, share_half=0   -> 3.25 bpw (independent 4-bit g2)
__device__ __forceinline__ void e8_ste_quantize_group64(
    const float w64[64],
    float q64_out[64],
    int levels,
    bool share_half) {
  uint8_t idx1[8];
  float raw_g1[8];
  float max_g = 0.0f;

  for (int b = 0; b < 8; ++b) {
    float dot1 = 0.0f;
    e8_find_nearest_root(&w64[b * 8], &idx1[b], &dot1, &raw_g1[b]);
    if (raw_g1[b] > max_g) max_g = raw_g1[b];
  }

  float g_scale = (max_g > 1e-12f) ? (max_g / 15.0f) : 0.0f;

  for (int b = 0; b < 8; ++b) {
    float* q_dst = &q64_out[b * 8];
    const float* w_src = &w64[b * 8];
    if (g_scale == 0.0f || idx1[b] >= 240) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) q_dst[k] = 0.0f;
      continue;
    }

    int q1_int = (int)lrintf(raw_g1[b] / g_scale);
    if (q1_int < 0) q1_int = 0;
    if (q1_int > 15) q1_int = 15;
    float g1_quant = (float)q1_int * g_scale;

    float r1[8];
    e8_decode_root_float(idx1[b], r1);
    #pragma unroll
    for (int k = 0; k < 8; ++k) q_dst[k] = g1_quant * r1[k];

    if (levels >= 2) {
      float res[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) res[k] = w_src[k] - q_dst[k];
      uint8_t idx2 = 240;
      float dot2 = 0.0f, g2_free = 0.0f;
      e8_find_nearest_root(res, &idx2, &dot2, &g2_free);

      float g2_quant = 0.0f;
      if (idx2 < 240) {
        if (share_half) {
          float g2_cand = 0.5f * g1_quant;
          if (dot2 * g2_cand - g2_cand * g2_cand > 0.0f) {
            g2_quant = g2_cand;
          }
        } else {
          int q2_int = (int)lrintf(g2_free / g_scale);
          if (q2_int < 0) q2_int = 0;
          if (q2_int > 15) q2_int = 15;
          g2_quant = (float)q2_int * g_scale;
        }
      }
      if (g2_quant > 0.0f) {
        float r2[8];
        e8_decode_root_float(idx2, r2);
        #pragma unroll
        for (int k = 0; k < 8; ++k) q_dst[k] += g2_quant * r2[k];
      }
    }
  }
}

// Integer E8 root scaled by 2 (exact): type-A entries are +-2, type-B entries are +-1,
// index >= 240 gives all zeros. Derived from e8_decode_root_float.
__device__ __forceinline__ void e8_root2x_i8(uint8_t idx, int8_t out[8]) {
  float r[8];
  e8_decode_root_float(idx, r);
  #pragma unroll
  for (int k = 0; k < 8; ++k) out[k] = (int8_t)lrintf(2.0f * r[k]);
}

// .uor-lut v10 E8 group-64 quantizer: 2-level E8 with dyadic g2 = g1/2, emitting the
// integer code planes alongside the dequantized weights.
//   idx_out[0..8)  = level-1 root index per block, idx_out[8..16) = level-2 root index
//   q_out[b>>1]    = 4-bit q1 of block b (low nibble even b, high nibble odd b)
//   *g_out         = integer group scale G (gs = G / 131072), G == 0 iff all blocks zero
//   q64_out[k]     = G * q1 * (2*R1[k] + R2[k]) / 524288, with R = root x 2 as an integer
//   *g_overflow    = 1 when the unclamped G exceeded 32767
__device__ void e8_ste_quantize_group64_v10(
    const float w64[64],
    float q64_out[64],
    uint8_t idx_out[16],
    uint8_t q_out[4],
    uint16_t* g_out,
    int* g_overflow) {
  uint8_t idx1[8];
  uint8_t idx2[8];
  int q1[8];
  float raw_g1[8];
  float max_g = 0.0f;

  for (int b = 0; b < 8; ++b) {
    float dot1 = 0.0f;
    e8_find_nearest_root(&w64[b * 8], &idx1[b], &dot1, &raw_g1[b]);
    if (raw_g1[b] > max_g) max_g = raw_g1[b];
  }

  float g_scale = (max_g > 1e-12f) ? (max_g / 15.0f) : 0.0f;
  int Graw = (int)lrintf(g_scale * 131072.0f);
  *g_overflow = (Graw > 32767) ? 1 : 0;
  int G = (Graw < 32767) ? Graw : 32767;

  // Guard: a zero group scale codes the whole group as zero.
  if (G == 0) {
    for (int i = 0; i < 16; ++i) idx_out[i] = 240;
    for (int i = 0; i < 4; ++i) q_out[i] = 0;
    for (int i = 0; i < 64; ++i) q64_out[i] = 0.0f;
    *g_out = 0;
    return;
  }

  float gs = (float)G / 131072.0f;
  bool all_zero = true;

  for (int b = 0; b < 8; ++b) {
    idx2[b] = 240;
    q1[b] = 0;
    if (idx1[b] >= 240) {
      idx1[b] = 240;
      continue;
    }
    int q = (int)lrintf(raw_g1[b] / gs);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    // Canonicalization: a block whose gain rounds to 0 is a zero block.
    if (q == 0) {
      idx1[b] = 240;
      idx2[b] = 240;
      continue;
    }
    q1[b] = q;
    all_zero = false;

    float r1[8];
    e8_decode_root_float(idx1[b], r1);
    float g1 = (float)q * gs;
    float res[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) res[k] = w64[b * 8 + k] - g1 * r1[k];
    uint8_t i2 = 240;
    float dot2 = 0.0f, unused = 0.0f;
    e8_find_nearest_root(res, &i2, &dot2, &unused);
    float g2 = 0.5f * g1;
    idx2[b] = (i2 < 240 && dot2 * g2 - g2 * g2 > 0.0f) ? i2 : (uint8_t)240;
  }

  if (all_zero) G = 0;

  for (int b = 0; b < 8; ++b) {
    int8_t R1[8], R2[8];
    e8_root2x_i8(idx1[b], R1);
    e8_root2x_i8(idx2[b], R2);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int v = 2 * (int)R1[k] + (int)R2[k];
      q64_out[b * 8 + k] = (float)(G * q1[b] * v) * (1.0f / 524288.0f);
    }
    idx_out[b] = idx1[b];
    idx_out[8 + b] = idx2[b];
  }
  for (int i = 0; i < 4; ++i) {
    q_out[i] = (uint8_t)((q1[2 * i] & 0xF) | ((q1[2 * i + 1] & 0xF) << 4));
  }
  *g_out = (uint16_t)G;
}

// ============================================================================
// 2. 4D HOPF S^3 -> S^2 x S^1 ICOSIAN QUANTIZER (120 UNIT QUATERNIONS OF 2I)
//    Uses exact antipodal symmetry (60 half-space directions -> 120 signed unit
//    quaternions = 30 base points on S^2 x 4 fiber phases on S^1).
// ============================================================================

// 60 half-space directions of 2I (zero host upload required; exact float constants):
//   - 4 axis directions:      (1, 0, 0, 0) and permutations
//   - 8 half-int directions:  (+1/2, ±1/2, ±1/2, ±1/2)
//   - 48 golden directions:   even perms of (+phi/2, ±1/2, ±1/(2*phi), 0)
// Testing |dot(w, q)| over these 60 directions and picking sign(dot) * q is
// mathematically identical to exhaustive argmax over all 120 unit icosians in 2I!
__device__ __forceinline__ void hopf2i_find_nearest_unit(
    const float w[4],
    float q_unit_out[4],
    float* dot_out) {
  constexpr float P = 0.8090169943749474f; // phi / 2
  constexpr float H = 0.5f;                // 1 / 2
  constexpr float I = 0.3090169943749474f; // 1 / (2 * phi)

  static const int8_t EVEN_PERMS[12][4] = {
    {0, 1, 2, 3}, {0, 2, 3, 1}, {0, 3, 1, 2},
    {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 1, 3, 0}, {2, 3, 0, 1},
    {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 2, 1, 0}
  };

  float best_abs = -1.0f;
  float best_q[4] = {1.0f, 0.0f, 0.0f, 0.0f};

  // 1. 4 axis pairs (8 quaternions)
  #pragma unroll
  for (int ax = 0; ax < 4; ++ax) {
    float d = w[ax];
    float ad = fabsf(d);
    if (ad > best_abs) {
      best_abs = ad;
      best_q[0] = best_q[1] = best_q[2] = best_q[3] = 0.0f;
      best_q[ax] = (d >= 0.0f) ? 1.0f : -1.0f;
    }
  }

  // 2. 8 half-integer pairs (16 quaternions: w0 fixed +1/2, signs on w1,w2,w3)
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    float s1 = (m & 1) ? -H : H;
    float s2 = (m & 2) ? -H : H;
    float s3 = (m & 4) ? -H : H;
    float d = H * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3];
    float ad = fabsf(d);
    if (ad > best_abs) {
      best_abs = ad;
      float sgn = (d >= 0.0f) ? 1.0f : -1.0f;
      best_q[0] = sgn * H;
      best_q[1] = sgn * s1;
      best_q[2] = sgn * s2;
      best_q[3] = sgn * s3;
    }
  }

  // 3. 48 golden pairs (96 quaternions: 12 even perms x 4 relative signs on (H, I), P fixed +)
  for (int p = 0; p < 12; ++p) {
    int p0 = EVEN_PERMS[p][0];
    int p1 = EVEN_PERMS[p][1];
    int p2 = EVEN_PERMS[p][2];
    int p3 = EVEN_PERMS[p][3];
    float t0 = P * w[p0];
    float t1 = H * w[p1];
    float t2 = I * w[p2];

    #pragma unroll
    for (int sm = 0; sm < 4; ++sm) {
      float s1 = (sm & 1) ? -1.0f : 1.0f;
      float s2 = (sm & 2) ? -1.0f : 1.0f;
      float d = t0 + s1 * t1 + s2 * t2;
      float ad = fabsf(d);
      if (ad > best_abs) {
        best_abs = ad;
        float sgn = (d >= 0.0f) ? 1.0f : -1.0f;
        best_q[p0] = sgn * P;
        best_q[p1] = sgn * s1 * H;
        best_q[p2] = sgn * s2 * I;
        best_q[p3] = 0.0f;
      }
    }
  }

  #pragma unroll
  for (int k = 0; k < 4; ++k) q_unit_out[k] = best_q[k];
  *dot_out = (best_abs > 0.0f) ? best_abs : 0.0f;
}

// Honest group-64 Hopf 2I STE quantizer (16 blocks of 4 weights sharing 1 group scale + 4-bit block gains).
// Exact bit-budget parity with TS/Rust:
//   levels=1                 -> 3.00 bpw (7b idx + 4b gain / 4w + 16b/64w)
//   levels=2, share_half=1   -> 4.75 bpw
__device__ __forceinline__ void hopf2i_ste_quantize_group64(
    const float w64[64],
    float q64_out[64],
    int levels,
    bool share_half) {
  float q1_unit[16][4];
  float raw_g1[16];
  float max_g = 0.0f;

  for (int b = 0; b < 16; ++b) {
    hopf2i_find_nearest_unit(&w64[b * 4], q1_unit[b], &raw_g1[b]);
    if (raw_g1[b] > max_g) max_g = raw_g1[b];
  }

  float g_scale = (max_g > 1e-12f) ? (max_g / 15.0f) : 0.0f;

  for (int b = 0; b < 16; ++b) {
    float* q_dst = &q64_out[b * 4];
    const float* w_src = &w64[b * 4];
    if (g_scale == 0.0f) {
      #pragma unroll
      for (int k = 0; k < 4; ++k) q_dst[k] = 0.0f;
      continue;
    }

    int q1_int = (int)lrintf(raw_g1[b] / g_scale);
    if (q1_int < 0) q1_int = 0;
    if (q1_int > 15) q1_int = 15;
    float g1_quant = (float)q1_int * g_scale;

    #pragma unroll
    for (int k = 0; k < 4; ++k) q_dst[k] = g1_quant * q1_unit[b][k];

    if (levels >= 2) {
      float res[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) res[k] = w_src[k] - q_dst[k];
      float q2_unit[4];
      float dot2 = 0.0f;
      hopf2i_find_nearest_unit(res, q2_unit, &dot2);

      float g2_quant = 0.0f;
      if (share_half) {
        float g2_cand = 0.5f * g1_quant;
        if (2.0f * dot2 * g2_cand - g2_cand * g2_cand > 0.0f) {
          g2_quant = g2_cand;
        }
      } else {
        int q2_int = (int)lrintf(dot2 / g_scale);
        if (q2_int < 0) q2_int = 0;
        if (q2_int > 15) q2_int = 15;
        g2_quant = (float)q2_int * g_scale;
      }

      if (g2_quant > 0.0f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) q_dst[k] += g2_quant * q2_unit[k];
      }
    }
  }
}

// ============================================================================
// Stage 2B Pre-Registered `hopf-retained-fibre-test` Ablation Helpers
//   fibre_mode == 0 (`full`):      exact 30 base x 4 fibre = 120 2I units (3.00 bpw)
//   fibre_mode == 1 (`base_only`): exact 30 canonical +/-base axes = 60 units (fibre collapsed)
//   fibre_mode == 2 (`permuted`):  120 distinct S^3 units (3.00 bpw) with C_4 fibre phase
//                                  twisted out of S^3 -> S^2 x S^1 alignment
// ============================================================================

__device__ __forceinline__ void hopf2i_canonical_halfspace(float v[4]) {
  for (int k = 0; k < 4; ++k) {
    if (fabsf(v[k]) > 1e-6f) {
      if (v[k] < 0.0f) {
        for (int j = 0; j < 4; ++j) v[j] = -v[j];
      }
      return;
    }
  }
}

// Returns true for exactly one canonical antipodal pair {+/-q} out of each C_4 right-coset
// {+/-q, +/-(q*i)}, collapsing the quadrature fibre 120 -> 60 while keeping full +/- symmetry.
__device__ __forceinline__ bool hopf2i_is_canonical_c4_base(const float q[4]) {
  float c[4] = {q[0], q[1], q[2], q[3]};
  float p[4] = {-q[1], q[0], q[3], -q[2]};
  hopf2i_canonical_halfspace(c);
  hopf2i_canonical_halfspace(p);
  for (int k = 0; k < 4; ++k) {
    float diff = c[k] - p[k];
    if (fabsf(diff) > 1e-5f) return diff < 0.0f;
  }
  return true;
}

__device__ __forceinline__ void hopf2i_eval_candidate(
    const float w[4],
    const float cand[4],
    int fibre_mode,
    float* best_abs,
    float best_q[4]) {
  if (fibre_mode == 1 && !hopf2i_is_canonical_c4_base(cand)) {
    return;
  }
  float c0 = cand[0], c1 = cand[1], c2 = cand[2], c3 = cand[3];
  if (fibre_mode == 2 && !hopf2i_is_canonical_c4_base(cand)) {
    // Rotate (y, z) plane by alpha = 1/phi rad (0.6180339887f): preserves ||cand||_2 == 1
    // while breaking the C_4 = {1, i, -1, -i} Hopf fibre alignment.
    constexpr float CA = 0.8150038579f; // cos(0.6180339887)
    constexpr float SA = 0.5794555303f; // sin(0.6180339887)
    float y_rot = CA * c2 - SA * c3;
    float z_rot = SA * c2 + CA * c3;
    c2 = y_rot;
    c3 = z_rot;
  }
  float d = w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3;
  float ad = fabsf(d);
  if (ad > *best_abs) {
    *best_abs = ad;
    float sgn = (d >= 0.0f) ? 1.0f : -1.0f;
    best_q[0] = sgn * c0;
    best_q[1] = sgn * c1;
    best_q[2] = sgn * c2;
    best_q[3] = sgn * c3;
  }
}

__device__ __forceinline__ void hopf2i_find_nearest_unit_ablated(
    const float w[4],
    float q_unit_out[4],
    float* dot_out,
    int fibre_mode) {
  if (fibre_mode == 0) {
    hopf2i_find_nearest_unit(w, q_unit_out, dot_out);
    return;
  }
  constexpr float P = 0.8090169943749474f; // phi / 2
  constexpr float H = 0.5f;                // 1 / 2
  constexpr float I = 0.3090169943749474f; // 1 / (2 * phi)
  static const int8_t EVEN_PERMS[12][4] = {
    {0, 1, 2, 3}, {0, 2, 3, 1}, {0, 3, 1, 2},
    {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 1, 3, 0}, {2, 3, 0, 1},
    {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 2, 1, 0}
  };

  float best_abs = -1.0f;
  float best_q[4] = {1.0f, 0.0f, 0.0f, 0.0f};

  for (int ax = 0; ax < 4; ++ax) {
    float cand[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cand[ax] = 1.0f;
    hopf2i_eval_candidate(w, cand, fibre_mode, &best_abs, best_q);
  }
  for (int m = 0; m < 8; ++m) {
    float cand[4] = {
      H,
      (m & 1) ? -H : H,
      (m & 2) ? -H : H,
      (m & 4) ? -H : H
    };
    hopf2i_eval_candidate(w, cand, fibre_mode, &best_abs, best_q);
  }
  for (int p = 0; p < 12; ++p) {
    int p0 = EVEN_PERMS[p][0];
    int p1 = EVEN_PERMS[p][1];
    int p2 = EVEN_PERMS[p][2];
    int p3 = EVEN_PERMS[p][3];
    for (int sm = 0; sm < 4; ++sm) {
      float cand[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      cand[p0] = P;
      cand[p1] = ((sm & 1) ? -1.0f : 1.0f) * H;
      cand[p2] = ((sm & 2) ? -1.0f : 1.0f) * I;
      cand[p3] = 0.0f;
      hopf2i_eval_candidate(w, cand, fibre_mode, &best_abs, best_q);
    }
  }
  #pragma unroll
  for (int k = 0; k < 4; ++k) q_unit_out[k] = best_q[k];
  *dot_out = (best_abs > 0.0f) ? best_abs : 0.0f;
}

__device__ __forceinline__ void hopf2i_ste_quantize_group64_mode(
    const float w64[64],
    float q64_out[64],
    int levels,
    bool share_half,
    int fibre_mode) {
  if (fibre_mode == 0) {
    hopf2i_ste_quantize_group64(w64, q64_out, levels, share_half);
    return;
  }
  float q1_unit[16][4];
  float raw_g1[16];
  float max_g = 0.0f;
  for (int b = 0; b < 16; ++b) {
    hopf2i_find_nearest_unit_ablated(&w64[b * 4], q1_unit[b], &raw_g1[b], fibre_mode);
    if (raw_g1[b] > max_g) max_g = raw_g1[b];
  }
  float g_scale = (max_g > 1e-12f) ? (max_g / 15.0f) : 0.0f;
  for (int b = 0; b < 16; ++b) {
    float* q_dst = &q64_out[b * 4];
    const float* w_src = &w64[b * 4];
    if (g_scale == 0.0f) {
      #pragma unroll
      for (int k = 0; k < 4; ++k) q_dst[k] = 0.0f;
      continue;
    }
    int q1_int = (int)lrintf(raw_g1[b] / g_scale);
    if (q1_int < 0) q1_int = 0;
    if (q1_int > 15) q1_int = 15;
    float g1_quant = (float)q1_int * g_scale;
    #pragma unroll
    for (int k = 0; k < 4; ++k) q_dst[k] = g1_quant * q1_unit[b][k];

    if (levels >= 2) {
      float res[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) res[k] = w_src[k] - q_dst[k];
      float q2_unit[4];
      float dot2 = 0.0f;
      hopf2i_find_nearest_unit_ablated(res, q2_unit, &dot2, fibre_mode);
      float g2_quant = 0.0f;
      if (share_half) {
        float g2_cand = 0.5f * g1_quant;
        if (2.0f * dot2 * g2_cand - g2_cand * g2_cand > 0.0f) {
          g2_quant = g2_cand;
        }
      } else {
        int q2_int = (int)lrintf(dot2 / g_scale);
        if (q2_int < 0) q2_int = 0;
        if (q2_int > 15) q2_int = 15;
        g2_quant = (float)q2_int * g_scale;
      }
      if (g2_quant > 0.0f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) q_dst[k] += g2_quant * q2_unit[k];
      }
    }
  }
}
