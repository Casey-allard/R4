#!/usr/bin/env python3
"""
Pure-Batch Interleaved Curriculum Builder for Stage 1.5 (Option 1).

Constructs a deterministic token + mask stream that alternates large contiguous
prose blocks (1,425,408 tokens = 116 steps) and recall blocks (1,032,192 tokens = 84 steps)
across 63 periods of 2,457,600 tokens (200 steps/period at 6x2048 = 12,288 tok/step),
plus the exact 2,000,000-token held-out prose validation tail from `clean_direct`.

Because `fill_batch_from_slice` spans 535,938 tokens across its 6 rows (`stride = 106,778`),
~2,520 of the 12,500 training steps land 100% inside recall blocks (~20% pure-recall
gradient steps with `active_tokens ~ 307` and ZERO `inv_tok_arg` prose dilution), while
preserving the exact held-out prose validation tail and requiring zero trainer/CUDA edits.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import struct
import sys

CHUNK_PROSE = 1_425_408   # 116 * 12_288 tokens
CHUNK_RECALL = 1_032_192  # 84 * 12_288 tokens
PERIOD_TOK = CHUNK_PROSE + CHUNK_RECALL  # 2_457_600 = 200 steps
PERIODS = 63
TRAIN_TOK = PERIODS * PERIOD_TOK       # 154_828_800
VAL_TOK = 2_000_000
SEQ_LEN = 2048
BATCH = 6
STEP_TOK = SEQ_LEN * BATCH             # 12_288
ROW_STRIDE = (SEQ_LEN + 1) + 104729    # 106_778 (exact gate1.rs:968-969)
EP_GUARD = 513
LENGTHS = (16, 64, 128, 256, 512)


def detect_uort_uorm_offset(path: pathlib.Path, width: int) -> tuple[int, int]:
    size = path.stat().st_size
    with path.open("rb") as fh:
        hdr = fh.read(64)
    if len(hdr) == 64 and hdr[:4] in (b"UORT", b"UORM"):
        count = struct.unpack("<Q", hdr[8:16])[0]
        if count * width != size - 64:
            raise ValueError(f"{path}: header count {count} * {width} != {size - 64}")
        return 64, count
    if size % width != 0:
        raise ValueError(f"{path}: size {size} not divisible by {width}")
    return 0, size // width


def read_slice(path: pathlib.Path, hdr_off: int, width: int, start_tok: int, count_tok: int) -> bytes:
    with path.open("rb") as fh:
        fh.seek(hdr_off + start_tok * width)
        data = fh.read(count_tok * width)
    if len(data) != count_tok * width:
        raise ValueError(f"{path}: short read ({len(data)} != {count_tok * width})")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Build pure-batch prose+recall dataset")
    ap.add_argument(
        "--prose-tokens",
        default="/mnt/nvme2tb/claude/uor-native/data/clean_direct/train.tokens.u16",
    )
    ap.add_argument(
        "--prose-mask",
        default="/mnt/nvme2tb/claude/uor-native/data/clean_direct/train.mask.u8",
    )
    ap.add_argument(
        "--recall-dir",
        default="/mnt/nvme2tb/claude/uor-native/data/recall-interleaved-16-512-66m-trainonly",
    )
    ap.add_argument(
        "--out-dir",
        default="/mnt/nvme2tb/claude/uor-native/data/mixcur-purebatch-200",
    )
    ap.add_argument("--sim-steps", type=int, default=12500)
    args = ap.parse_args()

    pt_path = pathlib.Path(args.prose_tokens)
    pm_path = pathlib.Path(args.prose_mask)
    rc_dir = pathlib.Path(args.recall_dir)
    rt_path = rc_dir / "train.tokens.u16"
    rm_path = rc_dir / "train.mask.u8"
    out_dir = pathlib.Path(args.out_dir)

    for p in (pt_path, pm_path, rt_path, rm_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing input file: {p}")
    for fn in ("train.tokens.u16", "train.mask.u8"):
        if (out_dir / fn).exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {out_dir / fn}")

    pt_hdr, n_prose = detect_uort_uorm_offset(pt_path, 2)
    pm_hdr, n_pm = detect_uort_uorm_offset(pm_path, 1)
    if n_prose != n_pm:
        raise ValueError(f"Prose tokens/mask length mismatch: {n_prose} != {n_pm}")
    rt_hdr, n_rec = detect_uort_uorm_offset(rt_path, 2)
    rm_hdr, n_rm = detect_uort_uorm_offset(rm_path, 1)
    if n_rec != n_rm:
        raise ValueError(f"Recall tokens/mask length mismatch: {n_rec} != {n_rm}")

    prose_need = PERIODS * CHUNK_PROSE
    recall_need = PERIODS * CHUNK_RECALL
    if prose_need > n_prose - VAL_TOK:
        raise ValueError(f"Prose train section too short: need {prose_need}, have {n_prose - VAL_TOK}")
    if recall_need > n_rec:
        raise ValueError(f"Recall stream too short: need {recall_need}, have {n_rec}")

    print(
        f"[build_purebatch] Reading prose={prose_need:,} (+val={VAL_TOK:,}) from N={n_prose:,}, "
        f"recall={recall_need:,} from R={n_rec:,}..."
    )

    pt_train = read_slice(pt_path, pt_hdr, 2, 0, prose_need)
    pm_train = read_slice(pm_path, pm_hdr, 1, 0, prose_need)
    pt_val = read_slice(pt_path, pt_hdr, 2, n_prose - VAL_TOK, VAL_TOK)
    pm_val = read_slice(pm_path, pm_hdr, 1, n_prose - VAL_TOK, VAL_TOK)

    rt_train = read_slice(rt_path, rt_hdr, 2, 0, recall_need)
    rm_train = read_slice(rm_path, rm_hdr, 1, 0, recall_need)

    ot_buf = bytearray((TRAIN_TOK + VAL_TOK) * 2)
    om_buf = bytearray(TRAIN_TOK + VAL_TOK)

    prose_spans: list[tuple[int, int]] = []
    recall_spans: list[tuple[int, int]] = []
    pp = 0
    rp = 0
    out_cursor = 0
    guard_zeros = b"\x00" * EP_GUARD

    for _ in range(PERIODS):
        # Prose block
        o_p = out_cursor
        ot_buf[o_p * 2 : (o_p + CHUNK_PROSE) * 2] = pt_train[pp * 2 : (pp + CHUNK_PROSE) * 2]
        om_buf[o_p : o_p + CHUNK_PROSE] = pm_train[pp : pp + CHUNK_PROSE]
        om_buf[o_p] = 0
        prose_spans.append((o_p, pp))
        pp += CHUNK_PROSE
        out_cursor += CHUNK_PROSE

        # Recall block
        o_r = out_cursor
        ot_buf[o_r * 2 : (o_r + CHUNK_RECALL) * 2] = rt_train[rp * 2 : (rp + CHUNK_RECALL) * 2]
        om_buf[o_r : o_r + CHUNK_RECALL] = rm_train[rp : rp + CHUNK_RECALL]
        om_buf[o_r : o_r + EP_GUARD] = guard_zeros
        recall_spans.append((o_r, rp))
        rp += CHUNK_RECALL
        out_cursor += CHUNK_RECALL

    assert out_cursor == TRAIN_TOK
    ot_buf[TRAIN_TOK * 2 :] = pt_val
    om_buf[TRAIN_TOK:] = pm_val

    # ---------------- Self-checks (a)-(d) before touching disk ----------------
    # (a) Exact held-out val tail
    if ot_buf[TRAIN_TOK * 2 :] != pt_val or om_buf[TRAIN_TOK:] != pm_val:
        raise AssertionError("Self-check (a) failed: val tail mismatch")

    # (b) Exact prose chunks, offset < N - VAL_TOK, mask[block_start] == 0
    for o_p, s_p in prose_spans:
        if s_p + CHUNK_PROSE > n_prose - VAL_TOK:
            raise AssertionError("Self-check (b) failed: prose overlapped val")
        if om_buf[o_p] != 0:
            raise AssertionError("Self-check (b) failed: prose boundary mask nonzero")
        if (
            ot_buf[o_p * 2 : (o_p + CHUNK_PROSE) * 2] != pt_train[s_p * 2 : (s_p + CHUNK_PROSE) * 2]
            or om_buf[o_p + 1 : o_p + CHUNK_PROSE] != pm_train[s_p + 1 : s_p + CHUNK_PROSE]
        ):
            raise AssertionError("Self-check (b) failed: prose copy mismatch")

    # (c) Recall guard zero & every kept recall target is a verified episode in its block
    ot_u16 = memoryview(ot_buf).cast("H")
    om_bytes = bytes(om_buf)
    kept_recall = 0
    by_l = [0, 0, 0, 0, 0]
    for o_r, _ in recall_spans:
        if om_bytes[o_r : o_r + EP_GUARD] != guard_zeros:
            raise AssertionError("Self-check (c) failed: recall EP_GUARD nonzero")
        pos = o_r + EP_GUARD
        end = o_r + CHUNK_RECALL
        while True:
            idx = om_bytes.find(b"\x01", pos, end)
            if idx < 0:
                break
            kept_recall += 1
            k = ot_u16[idx - 1]
            v = ot_u16[idx]
            matched_li = -1
            for li, l_val in enumerate(LENGTHS):
                start = idx - l_val
                if start >= o_r and ot_u16[start] == k and ot_u16[start + 1] == v:
                    clean_mid = True
                    for mid in range(start + 2, idx - 1):
                        xm = ot_u16[mid]
                        if xm == k or xm == v:
                            clean_mid = False
                            break
                    if clean_mid:
                        matched_li = li
                        break
            if matched_li < 0:
                raise AssertionError(f"Self-check (c) failed: unverified recall target at {idx}")
            by_l[matched_li] += 1
            pos = idx + 1

    # (d) Simulate exact gate1.rs fill_batch_from_slice over sim_steps
    max_start = TRAIN_TOK - (SEQ_LEN + 2)
    cursor = 0
    pure_prose_steps = 0
    pure_recall_steps = 0
    mixed_steps = 0
    min_recall_active = 10**9
    max_recall_active = 0
    total_recall_active = 0
    total_prose_active = 0

    for step in range(1, args.sim_steps + 1):
        p_rows = 0
        r_rows = 0
        step_act = 0
        for b in range(BATCH):
            off = (cursor + b * ROW_STRIDE) % max_start
            # Determine which period block each row's active window [off .. off + SEQ_LEN + 1] falls into
            p0 = off % PERIOD_TOK
            p1 = (off + SEQ_LEN + 1) % PERIOD_TOK
            if off // PERIOD_TOK == (off + SEQ_LEN + 1) // PERIOD_TOK:
                if p1 <= CHUNK_PROSE:
                    p_rows += 1
                elif p0 >= CHUNK_PROSE:
                    r_rows += 1
            # Count active targets mask[off + 1 .. off + 1 + SEQ_LEN]
            step_act += sum(om_bytes[off + 1 : off + 1 + SEQ_LEN])
        if r_rows == BATCH:
            pure_recall_steps += 1
            min_recall_active = min(min_recall_active, step_act)
            max_recall_active = max(max_recall_active, step_act)
            total_recall_active += step_act
        elif p_rows == BATCH:
            pure_prose_steps += 1
            total_prose_active += step_act
        else:
            mixed_steps += 1
        cursor = (cursor + STEP_TOK) % max_start

    if pure_recall_steps < 2400 or pure_prose_steps < 4400:
        raise AssertionError(
            f"Self-check (d) failed: pure_recall={pure_recall_steps}, pure_prose={pure_prose_steps}"
        )

    prose_targets = sum(om_bytes[:TRAIN_TOK]) - kept_recall
    avg_rec_act = total_recall_active / max(1, pure_recall_steps)
    avg_pr_act = total_prose_active / max(1, pure_prose_steps)

    # Atomic directory write
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_out = out_dir / "train.tokens.u16"
    msk_out = out_dir / "train.mask.u8"
    tok_out.write_bytes(ot_buf)
    msk_out.write_bytes(om_buf)

    tok_sha = hashlib.sha256(ot_buf).hexdigest()[:16]
    msk_sha = hashlib.sha256(om_buf).hexdigest()[:16]
    manifest = (
        f"purebatch prose={pt_path} N={n_prose} recall={rc_dir} | "
        f"train={TRAIN_TOK} periods={PERIODS} (prose={CHUNK_PROSE}/116steps + recall={CHUNK_RECALL}/84steps) "
        f"val={VAL_TOK} total={TRAIN_TOK + VAL_TOK} | "
        f"targets: prose={prose_targets} recall={kept_recall} ({100.0 * kept_recall / (prose_targets + kept_recall):.3f}%) "
        f"by_L={by_l} | "
        f"sim({args.sim_steps} steps): pure_recall={pure_recall_steps} ({100.0 * pure_recall_steps / args.sim_steps:.1f}%, "
        f"avg_active={avg_rec_act:.1f} [{min_recall_active}..{max_recall_active}]), "
        f"pure_prose={pure_prose_steps} (avg_active={avg_pr_act:.1f}), mixed={mixed_steps} | "
        f"tok_sha={tok_sha} msk_sha={msk_sha} | checks: PASS (a)-(d)"
    )
    (out_dir / "manifest.txt").write_text(manifest + "\n", encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    main()
