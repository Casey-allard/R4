#!/usr/bin/env python3
"""Build a genuinely clean, multi-billion-token prose + code + clean-chat corpus
for UOR-R4 Phase 5 (`corpus_p5_clean/`), strictly eliminating broken scratchpads.

Quality guarantees:
  - Strictly DROPS `turns[i].reasoning` from ZFS `donor-jsonl/` (keeps ONLY clean `answer` turns!).
  - Strictly rejects any document containing banned scratchpad markers:
      `Need maybe mention`, `We need answer`, `<|thought>`, `<|thought|>`, `<think>`.
  - Deduplicates via 12-byte BLAKE2b digest.
  - Enforces minimum unique-bigram diversity (`>= 0.45` prose/chat, `>= 0.40` code)
    and rejects minified code lines (`avg line len >= 120`).
  - Supports either a freshly trained 32,768-vocab GPT-2 byte-level BPE tokenizer OR
    an existing `--tokenizer <path>` (e.g. a teacher's shared BPE prefix!).
  - Writes exact 64-byte `UORT v1` / `UORM v1` headers with `>= 2,000,000` strictly
    disjoint whole-document validation tokens at the tail.
  - Saves `corpus_samples.log` (10 random decoded val samples across all categories)
    and `manifest.txt` with exact SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import pathlib
import random
import struct
import time
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|unk|>", "<|pad|>"]
BOS_ID, EOS_ID, UNK_ID, PAD_ID = 0, 1, 2, 3
VAL_TARGET_TOKENS = 2_000_000

BANNED_MARKERS = (
    "Need maybe mention",
    "We need answer",
    "<|thought>",
    "<|thought|>",
    "<think>",
    "</think>",
)


def has_banned_marker(text: str) -> bool:
    for m in BANNED_MARKERS:
        if m in text:
            return True
    return False


def unique_bigram_ratio(text: str) -> float:
    words = text.split()
    if len(words) < 8:
        return 1.0
    bgs = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
    return len(set(bgs)) / max(len(bgs), 1)


def is_clean_text(text: str, min_len: int, max_len: int, min_bg: float, is_code: bool = False) -> bool:
    n = len(text)
    if n < min_len or n > max_len:
        return False
    if has_banned_marker(text):
        return False
    if is_code:
        lines = text.splitlines()
        if lines and (n / max(len(lines), 1)) > 120.0:
            return False
    if unique_bigram_ratio(text) < min_bg:
        return False
    return True


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def iter_clean_deepseek_zfs(donor_dir: pathlib.Path, max_chars: int) -> Iterator[tuple[str, str, list[tuple[str, int]]]]:
    """Extracts ONLY prompt + clean final `answer` (STRICTLY DROPS `reasoning`)."""
    shards = sorted(glob.glob(str(donor_dir / "shard-*.jsonl")))
    for sp in shards:
        with open(sp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                msgs = obj.get("messages") or []
                turns = obj.get("turns") or []
                if not msgs or not turns:
                    continue
                prompt = str(msgs[0].get("content", "")).strip()
                ans = str(turns[0].get("answer", "") or "").strip()
                if not prompt or len(ans) < 24:
                    continue
                if has_banned_marker(prompt) or has_banned_marker(ans):
                    continue
                if not is_clean_text(ans, 24, 16000, 0.45, is_code=False):
                    continue
                u = f"User:\n{prompt}\n\n"
                a = f"Assistant:\n{ans}\n\n"
                full = u + a
                if len(full) > max_chars:
                    continue
                yield ("deepseek_clean_chat", full, [(u, 0), (a, 1)])


def iter_parquet_column(paths: list[pathlib.Path], col: str, batch_size: int = 4096) -> Iterator[str]:
    for p in paths:
        if not p.exists():
            continue
        pf = pq.ParquetFile(p)
        if col not in pf.schema_arrow.names:
            continue
        for rb in pf.iter_batches(batch_size=batch_size, columns=[col]):
            for val in rb.column(0).to_pylist():
                if isinstance(val, str):
                    yield val


def iter_opencodeinstruct(paths: list[pathlib.Path], max_chars: int) -> Iterator[tuple[str, str, list[tuple[str, int]]]]:
    for p in paths:
        if not p.exists():
            continue
        pf = pq.ParquetFile(p)
        names = set(pf.schema_arrow.names)
        inp_col = "input" if "input" in names else ("instruction" if "instruction" in names else None)
        out_col = "output" if "output" in names else ("response" if "response" in names else None)
        score_col = "average_test_score" if "average_test_score" in names else None
        if not inp_col or not out_col:
            continue
        cols = [inp_col, out_col] + ([score_col] if score_col else [])
        for rb in pf.iter_batches(batch_size=2048, columns=cols):
            ins = rb.column(0).to_pylist()
            outs = rb.column(1).to_pylist()
            scores = rb.column(2).to_pylist() if score_col else [None] * len(ins)
            for q, a, sc in zip(ins, outs, scores):
                if not isinstance(q, str) or not isinstance(a, str):
                    continue
                if sc is not None:
                    try:
                        if float(sc) < 0.99:
                            continue
                    except Exception:
                        continue
                qs, as_ = q.strip(), a.strip()
                if not is_clean_text(as_, 32, 16000, 0.40, is_code=True):
                    continue
                u = f"User:\n{qs}\n\n"
                ans = f"Assistant:\n{as_}\n\n"
                full = u + ans
                if len(full) > max_chars:
                    continue
                yield ("code_opencode", full, [(u, 0), (ans, 1)])


def iter_magicoder(path: pathlib.Path, max_chars: int) -> Iterator[tuple[str, str, list[tuple[str, int]]]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            q = str(obj.get("problem", "") or "").strip()
            a = str(obj.get("solution", "") or "").strip()
            if not q or not is_clean_text(a, 40, 16000, 0.40, is_code=True):
                continue
            u = f"User:\n{q}\n\n"
            ans = f"Assistant:\n{a}\n\n"
            full = u + ans
            if len(full) > max_chars:
                continue
            yield ("code_magicoder", full, [(u, 0), (ans, 1)])


def iter_fineweb_edu(paths: list[pathlib.Path], min_score: int = 3) -> Iterator[str]:
    for p in paths:
        if not p.exists():
            continue
        pf = pq.ParquetFile(p)
        names = set(pf.schema_arrow.names)
        if "text" not in names:
            continue
        cols = ["text"] + (["int_score"] if "int_score" in names else [])
        for rb in pf.iter_batches(batch_size=4096, columns=cols):
            texts = rb.column(0).to_pylist()
            scores = rb.column(1).to_pylist() if len(cols) > 1 else [min_score] * len(texts)
            for val, sc in zip(texts, scores):
                if isinstance(val, str) and (sc is None or int(sc) >= min_score):
                    yield val


def iter_stack_smol_xs(root: pathlib.Path, max_chars: int) -> Iterator[tuple[str, str, list[tuple[str, int]]]]:
    if not root.exists():
        return
    for lang_dir in sorted(root.glob("data/*")):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        for pq_file in sorted(lang_dir.glob("*.parquet")):
            for content in iter_parquet_column([pq_file], "content", batch_size=1024):
                s = content.strip()
                if not is_clean_text(s, 80, max_chars, 0.40, is_code=True):
                    continue
                full = f"```{lang}\n{s}\n```\n\n"
                yield (f"code_{lang}", full, [(full, 1)])


def iter_teacher_seed(path: pathlib.Path) -> Iterator[tuple[str, str, list[tuple[str, int]]]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not obj.get("verified"):
                continue
            q = str(obj.get("prompt", "")).strip()
            a = str(obj.get("answer", "")).strip()
            if not q or not a or has_banned_marker(q) or has_banned_marker(a):
                continue
            u = f"User:\n{q}\n\n"
            ans = f"Assistant:\n{a}\n\n"
            yield ("teacher_seed", u + ans, [(u, 0), (ans, 1)])


def train_bpe_tokenizer(sample_texts: list[str], vocab_size: int, out_path: pathlib.Path) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(sample_texts, trainer=trainer)
    tok.save(str(out_path))
    return tok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/mnt/nvme2tb/claude/uor-native/data/corpus_p5_raw")
    ap.add_argument("--donor-dir", default="/mnt/plexpool/uor-r4-corpus/donor-jsonl")
    ap.add_argument("--teacher-seed", default="")
    ap.add_argument("--out-dir", default="/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean")
    ap.add_argument("--tokenizer", default="", help="Optional existing HF tokenizer.json to reuse")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--max-chars", type=int, default=16384)
    ap.add_argument("--prose-fw-docs", type=int, default=180_000)
    ap.add_argument("--prose-cosmo-docs", type=int, default=120_000)
    ap.add_argument("--deepseek-docs", type=int, default=200_000)
    ap.add_argument("--opencode-docs", type=int, default=250_000)
    ap.add_argument("--magicoder-docs", type=int, default=75_000)
    ap.add_argument("--stack-docs", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=202605)
    args = ap.parse_args()

    t0 = time.perf_counter()
    raw_dir = pathlib.Path(args.raw_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    seen: set[bytes] = set()
    docs: list[tuple[str, str, list[tuple[str, int]]]] = []
    src_counts: dict[str, int] = {}

    def add_doc(tag: str, full: str, segs: list[tuple[str, int]], cap: int | None = None) -> bool:
        if cap is not None and src_counts.get(tag, 0) >= cap:
            return False
        h = hashlib.blake2b(full.encode("utf-8", "ignore"), digest_size=12).digest()
        if h in seen:
            return False
        seen.add(h)
        docs.append((tag, full, segs))
        src_counts[tag] = src_counts.get(tag, 0) + 1
        return True

    print("[P5-CORPUS] 1/5 Clean DeepSeek ZFS answers (STRICTLY dropping reasoning)...")
    for tag, full, segs in iter_clean_deepseek_zfs(pathlib.Path(args.donor_dir), args.max_chars):
        add_doc(tag, full, segs, args.deepseek_docs)
        if src_counts.get("deepseek_clean_chat", 0) >= args.deepseek_docs:
            break

    print("[P5-CORPUS] 2/5 FineWeb-Edu clean prose (int_score >= 3)...")
    fw_files = sorted((raw_dir / "fineweb-edu").rglob("*.parquet"))
    for text in iter_fineweb_edu(fw_files, min_score=3):
        s = text.strip()
        if not is_clean_text(s, 160, args.max_chars, 0.45, is_code=False):
            continue
        full = s + "\n\n"
        add_doc("prose_fineweb_edu", full, [(full, 1)], args.prose_fw_docs)
        if src_counts.get("prose_fineweb_edu", 0) >= args.prose_fw_docs:
            break

    print("[P5-CORPUS] 3/5 Cosmopedia-v2 textbooks...")
    cosmo_files = sorted((raw_dir / "cosmopedia-v2").rglob("*.parquet"))
    for text in iter_parquet_column(cosmo_files, "text"):
        s = text.strip()
        if not is_clean_text(s, 160, args.max_chars, 0.45, is_code=False):
            continue
        full = s + "\n\n"
        add_doc("prose_cosmopedia", full, [(full, 1)], args.prose_cosmo_docs)
        if src_counts.get("prose_cosmopedia", 0) >= args.prose_cosmo_docs:
            break

    print("[P5-CORPUS] 4/5 Clean code (OpenCodeInstruct + Magicoder + The Stack Smol XS)...")
    oc_files = sorted((raw_dir / "opencodeinstruct").rglob("*.parquet"))
    for tag, full, segs in iter_opencodeinstruct(oc_files, args.max_chars):
        add_doc(tag, full, segs, args.opencode_docs)
        if src_counts.get("code_opencode", 0) >= args.opencode_docs:
            break
    for tag, full, segs in iter_magicoder(raw_dir / "magicoder" / "data-oss_instruct-decontaminated.jsonl", args.max_chars):
        add_doc(tag, full, segs, args.magicoder_docs)
        if src_counts.get("code_magicoder", 0) >= args.magicoder_docs:
            break
    stack_total = 0
    for tag, full, segs in iter_stack_smol_xs(raw_dir / "stack-smol-xs", args.max_chars):
        if add_doc(tag, full, segs):
            stack_total += 1
        if stack_total >= args.stack_docs:
            break

    if args.teacher_seed:
        print("[P5-CORPUS] 5/5 Compiler-verified teacher seed...")
        for tag, full, segs in iter_teacher_seed(pathlib.Path(args.teacher_seed)):
            add_doc(tag, full, segs)

    print(f"[P5-CORPUS] Collected {len(docs):,} deduplicated clean docs: {src_counts}")
    rng.shuffle(docs)

    tok_out = out_dir / "tokenizer32k.json"
    if args.tokenizer:
        print(f"[P5-CORPUS] Loading existing tokenizer: {args.tokenizer}")
        tok = Tokenizer.from_file(args.tokenizer)
        tok.save(str(tok_out))
    else:
        print(f"[P5-CORPUS] Training {args.vocab_size}-vocab ByteLevel BPE tokenizer on balanced sample...")
        sample = [d[1] for d in docs[: min(len(docs), 120_000)]]
        tok = train_bpe_tokenizer(sample, args.vocab_size, tok_out)

    actual_vocab = tok.get_vocab_size()
    if actual_vocab > 65535:
        raise RuntimeError(f"vocab_size={actual_vocab} exceeds u16 stream max 65535")

    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")
    if bos_id is None or eos_id is None:
        bos_id = BOS_ID if bos_id is None else bos_id
        eos_id = EOS_ID if eos_id is None else eos_id
    print(f"[P5-CORPUS] Using vocab_size={actual_vocab}, bos_id={bos_id}, eos_id={eos_id}")

    # Split strictly disjoint whole-doc val tail (>= 2,000,000 tokens estimated)
    val_docs: list[tuple[str, str, list[tuple[str, int]]]] = []
    train_docs: list[tuple[str, str, list[tuple[str, int]]]] = []
    val_bytes_est = 0
    val_target_bytes = int(VAL_TARGET_TOKENS * 4.4)
    for d in docs:
        if val_bytes_est < val_target_bytes:
            val_docs.append(d)
            val_bytes_est += len(d[1].encode("utf-8", "ignore"))
        else:
            train_docs.append(d)

    def encode_doc(segs: list[tuple[str, int]]) -> tuple[list[int], list[int]]:
        tids = [bos_id]
        msks = [0]
        for s_txt, mb in segs:
            ids = tok.encode(s_txt).ids
            tids.extend(ids)
            msks.extend([mb] * len(ids))
        tids.append(eos_id)
        msks.append(1)
        return tids, msks

    tok_file = out_dir / "train.tokens.u16"
    msk_file = out_dir / "train.mask.u8"
    tmp_tok = out_dir / "train.tokens.u16.tmp"
    tmp_msk = out_dir / "train.mask.u8.tmp"

    lang_tok_counts: dict[str, int] = {}
    total_raw_bytes = 0
    train_tokens = 0
    train_active = 0
    val_tokens = 0
    val_active = 0
    banned_hits = 0

    with tmp_tok.open("wb") as ft, tmp_msk.open("wb") as fm:
        ft.write(b"\x00" * 64)
        fm.write(b"\x00" * 64)
        tb: list[int] = []
        mb: list[int] = []

        def flush() -> None:
            if not tb:
                return
            ft.write(np.asarray(tb, dtype="<u2").tobytes())
            fm.write(np.asarray(mb, dtype=np.uint8).tobytes())
            tb.clear()
            mb.clear()

        for tag, full, segs in train_docs:
            if has_banned_marker(full):
                banned_hits += 1
            tids, msks = encode_doc(segs)
            tb.extend(tids)
            mb.extend(msks)
            n = len(tids)
            train_tokens += n
            train_active += sum(msks)
            lang_tok_counts[tag] = lang_tok_counts.get(tag, 0) + n
            total_raw_bytes += len(full.encode("utf-8", "ignore"))
            if len(tb) >= 2_000_000:
                flush()
        flush()

        for tag, full, segs in val_docs:
            if has_banned_marker(full):
                banned_hits += 1
            tids, msks = encode_doc(segs)
            tb.extend(tids)
            mb.extend(msks)
            n = len(tids)
            val_tokens += n
            val_active += sum(msks)
            total_raw_bytes += len(full.encode("utf-8", "ignore"))
            if len(tb) >= 2_000_000:
                flush()
        flush()

        total_tokens = train_tokens + val_tokens
        ft.seek(0)
        ft.write(struct.pack("<4sIQI", b"UORT", 1, total_tokens, actual_vocab) + b"\x00" * 44)
        fm.seek(0)
        fm.write(struct.pack("<4sIQ", b"UORM", 1, total_tokens) + b"\x00" * 48)

    tmp_tok.replace(tok_file)
    tmp_msk.replace(msk_file)

    assert banned_hits == 0, f"QUALITY GATE FAILED: {banned_hits} banned scratchpad hits!"

    # Save 10 decoded validation samples spanning categories for human inspection
    picked: list[tuple[str, str]] = []
    seen_tags: set[str] = set()
    for tag, full, _ in val_docs:
        if tag not in seen_tags:
            picked.append((tag, full[:500]))
            seen_tags.add(tag)
        if len(picked) >= 10:
            break
    for tag, full, _ in val_docs:
        if len(picked) >= 10:
            break
        picked.append((tag, full[:500]))
    samples_txt = "\n".join(f"=== SAMPLE {i+1} [{t}] ===\n{txt.strip()}\n" for i, (t, txt) in enumerate(picked))
    (out_dir / "corpus_samples.log").write_text(samples_txt, encoding="utf-8")

    bpt = total_raw_bytes / max(total_tokens, 1)
    manifest = "\n".join([
        f"corpus_p5_clean vocab_size={actual_vocab} seed={args.seed} banned_hits={banned_hits}",
        f"docs total={len(docs)} train={len(train_docs)} val={len(val_docs)}",
        f"tokens total={total_tokens} train={train_tokens} (active={train_active}) val={val_tokens} (active={val_active})",
        f"bytes_per_token={bpt:.4f} total_raw_bytes={total_raw_bytes}",
        "train_lang_tokens " + " ".join(f"{k}={v}({100.0*v/max(train_tokens,1):.2f}%)" for k, v in sorted(lang_tok_counts.items())),
        f"train.tokens.u16 bytes={tok_file.stat().st_size} sha256={sha256_file(tok_file)}",
        f"train.mask.u8 bytes={msk_file.stat().st_size} sha256={sha256_file(msk_file)}",
        f"tokenizer32k.json bytes={tok_out.stat().st_size} sha256={sha256_file(tok_out)}",
        f"disjoint_val=true val_tail_gte_2m={'true' if val_tokens >= 2_000_000 else 'false'}",
    ]) + "\n"
    (out_dir / "manifest.txt").write_text(manifest, encoding="utf-8")
    print(manifest)
    print(f"[P5-CORPUS] DONE in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
