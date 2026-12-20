#!/usr/bin/env python3
"""
Phase 6A-2: Zero-Training Embedding & Readout Algebraic Lift Probe.
Loads Qwen4-35B-A3B `output.weight` [32764, 2048] directly from GGUF (Q6_K dequant)
and dumped final hidden states `h_final[N, 2048]` (from `qwen4_dump_hidden`), then
compares pure-integer Z/256Z ternary readout (zero float at serve time) at:
  - ro_dim = 256  (SVD 2048 -> 256 + ternary quantize)
  - ro_dim = 512  (SVD 2048 -> 512 + ternary quantize)
  - ro_dim = 2048 (direct 1:1 ternary quantize, zero SVD bottleneck)
against exact FP32 Qwen4 logits (top-1 agreement, target NLL, and delta).
"""

from __future__ import annotations

import argparse
import struct
import numpy as np


def read_gguf_tensor_raw(gguf_path: str, target_name: str) -> tuple[list[int], int, bytes]:
    with open(gguf_path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rval(t: int):
            if t in (0, 1, 7):
                f.seek(1, 1)
            elif t in (2, 3):
                f.seek(2, 1)
            elif t in (4, 5, 6):
                f.seek(4, 1)
            elif t in (10, 11, 12):
                f.seek(8, 1)
            elif t == 8:
                rstr()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if et in sz:
                    f.seek(cnt * sz[et], 1)
                else:
                    for _ in range(cnt):
                        rval(et)
            return None

        align = 32
        for _ in range(n_kv):
            k = rstr()
            (vt,) = struct.unpack("<I", f.read(4))
            if k == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                rval(vt)

        info = None
        for _ in range(n_tensors):
            name = rstr()
            (ndim,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            if name == target_name:
                info = (dims, ttype, off)

        if info is None:
            raise ValueError(f"Tensor {target_name} not found")
        dims, ttype, off = info
        cur = f.tell()
        data_start = (cur + align - 1) // align * align
        # For Q6_K (type 14), 210 bytes per 256 elements; read only first 32,764 rows!
        if ttype != 14:
            raise ValueError(f"Expected Q6_K (type 14), got {ttype}")
        cols, rows = dims[0], dims[1]
        take_rows = min(rows, 32764)
        bytes_per_row = (cols // 256) * 210
        f.seek(data_start + off)
        raw = f.read(take_rows * bytes_per_row)
        return [cols, take_rows], ttype, raw


def dequant_q6_k(raw: bytes, rows: int, cols: int) -> np.ndarray:
    assert cols % 256 == 0
    nb = rows * (cols // 256)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    ql = b[:, :128].reshape(nb, 2, 64)
    qh = b[:, 128:192].reshape(nb, 2, 32)
    sc = b[:, 192:208].view(np.int8).reshape(nb, 2, 8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb, 1, 1)

    out = np.empty((nb, 2, 128), dtype=np.float32)
    q1 = ((ql[:, :, :32] & 0x0F) | (((qh[:, :, :] >> 0) & 3) << 4)).astype(np.int32) - 32
    q2 = ((ql[:, :, 32:] & 0x0F) | (((qh[:, :, :] >> 2) & 3) << 4)).astype(np.int32) - 32
    q3 = ((ql[:, :, :32] >> 4) | (((qh[:, :, :] >> 4) & 3) << 4)).astype(np.int32) - 32
    q4 = ((ql[:, :, 32:] >> 4) | (((qh[:, :, :] >> 6) & 3) << 4)).astype(np.int32) - 32

    s0 = np.repeat(sc[:, :, 0:2], 16, axis=2)
    s1 = np.repeat(sc[:, :, 2:4], 16, axis=2)
    s2 = np.repeat(sc[:, :, 4:6], 16, axis=2)
    s3 = np.repeat(sc[:, :, 6:8], 16, axis=2)

    out[:, :, 0:32] = d * s0 * q1
    out[:, :, 32:64] = d * s1 * q2
    out[:, :, 64:96] = d * s2 * q3
    out[:, :, 96:128] = d * s3 * q4
    return out.reshape(rows, cols)


def quantize_ternary_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row optimal absmean ternary {-1, 0, +1} + scale (matches R4 bitplane Q15)."""
    abs_mean = np.maximum(np.mean(np.abs(w), axis=1, keepdims=True), 1e-8)
    q = np.clip(np.round(w / abs_mean), -1.0, 1.0)
    # Least-squares optimal positive scale per row
    num = np.sum(w * q, axis=1, keepdims=True)
    den = np.maximum(np.sum(q * q, axis=1, keepdims=True), 1.0)
    scale = np.maximum(num / den, 1e-8)
    return q.astype(np.float32), scale.squeeze(1).astype(np.float32)


def quantize_act_z256(x: np.ndarray) -> np.ndarray:
    """Matches R4 pack_rms_int4_kernel: centered RMS=256 sphere -> {-7..+7} INT4."""
    xc = x - np.mean(x, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(xc * xc, axis=1, keepdims=True) + 1e-8)
    xn = np.clip(xc * (256.0 / rms), -2048.0, 2047.0)
    mag = np.clip(np.floor((np.abs(xn) * 3.0 + 128.0) / 256.0), 0.0, 7.0)
    q = np.where(xn >= 0.0, mag, -mag)
    return (q * (rms / 3.0)).astype(np.float32)


def eval_logits(logits: np.ndarray, ref_top1: np.ndarray, tgts: np.ndarray, label: str) -> None:
    pred = np.argmax(logits, axis=1)
    agree = float(np.mean(pred == ref_top1)) * 100.0
    tgt_acc = float(np.mean(pred == tgts)) * 100.0
    # Top-5 overlap & cross-entropy NLL
    l_shift = logits - np.max(logits, axis=1, keepdims=True)
    log_z = np.log(np.sum(np.exp(l_shift), axis=1))
    nll = float(np.mean(-(l_shift[np.arange(len(tgts)), tgts] - log_z)))
    print(f"{label:38s} | top1_agree={agree:6.2f}% | tgt_top1={tgt_acc:6.2f}% | nll32k={nll:7.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/mnt/nvme2tb/claude/uor-native/teachers/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
    ap.add_argument("--prefix", required=True)
    args = ap.parse_args()

    meta = np.fromfile(args.prefix + ".meta.i32", dtype=np.int32)
    N, D, V_full = int(meta[0]), int(meta[1]), int(meta[2])
    H = np.fromfile(args.prefix + ".h.f32", dtype=np.float32).reshape(N, D)
    tgts = np.fromfile(args.prefix + ".tgts.u32", dtype=np.uint32)
    fp_ref = np.fromfile(args.prefix + ".logits32k.f32", dtype=np.float32).reshape(N, 32764)

    print(f"[PROBE] N={N} D={D} V_full={V_full} (eval V_prefix=32764)")
    dims, ttype, raw = read_gguf_tensor_raw(args.gguf, "output.weight")
    print(f"[PROBE] Dequantizing output.weight Q6_K dims={dims}...")
    W = dequant_q6_k(raw, dims[1], dims[0])  # [32764, 2048]

    # Verify our dequant matches llama.cpp FP32 logits directly!
    l_deq = H @ W.T
    cos = float(np.sum(l_deq * fp_ref) / (np.linalg.norm(l_deq) * np.linalg.norm(fp_ref) + 1e-12))
    max_diff = float(np.max(np.abs(l_deq - fp_ref)))
    print(f"[VERIFY] Q6_K dequant vs llama.cpp logits: cos={cos:.6f} max_abs_diff={max_diff:.4e}")

    ref_top1 = np.argmax(fp_ref, axis=1)
    eval_logits(fp_ref, ref_top1, tgts, "FP32 Qwen4 reference")
    eval_logits(l_deq, ref_top1, tgts, "Q6_K dequant (sanity)")

    # Center & SVD of W (randomized truncated SVD via gram of sample/power iter for speed!)
    print("[PROBE] Computing randomized SVD of output.weight [32764, 2048]...")
    rng = np.random.default_rng(42)
    G = W.T @ W  # [2048, 2048] exact symmetric PSD!
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    V_orth = eigvecs[:, order].astype(np.float32)  # [2048, 2048]
    _ = rng

    # Z/256Z ternary readout comparison across ro_dim = 256, 512, 2048
    for ro_dim in (256, 512, 2048):
        if ro_dim == D:
            H_proj = H
            W_proj = W
            label_f = f"ro={ro_dim:4d} FP32 direct"
            label_q = f"ro={ro_dim:4d} Z/256Z ternary (2bpw)"
        else:
            P = V_orth[:, :ro_dim]  # [2048, ro_dim]
            H_proj = H @ P
            W_proj = W @ P
            label_f = f"ro={ro_dim:4d} FP32 SVD"
            label_q = f"ro={ro_dim:4d} SVD + Z/256Z ternary"

        if ro_dim < D:
            eval_logits(H_proj @ W_proj.T, ref_top1, tgts, label_f)

        Hq = quantize_act_z256(H_proj)
        Wq, Wsc = quantize_ternary_rows(W_proj)
        lq = (Hq @ Wq.T) * Wsc[None, :]
        # Also print integer-friendly optimal global temp scaling for NLL fairness
        num = float(np.sum(lq * (l_deq - np.mean(l_deq, axis=1, keepdims=True))))
        den = float(np.sum(lq * lq) + 1e-12)
        eval_logits(lq * (num / den), ref_top1, tgts, label_q)

        # Print exact 2-bpw readout table size at V=32,768
        bytes_2bpw = (32768 * ro_dim) // 4
        print(f"   -> 2-bpw voc_pos/neg size @ V=32,768: {bytes_2bpw / (1024*1024):.2f} MiB (scale_corr={num/den:.4f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
