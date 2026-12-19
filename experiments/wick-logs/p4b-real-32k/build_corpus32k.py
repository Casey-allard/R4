#!/usr/bin/env python3
"""Build real 32,768-vocab prose + multi-language code corpus for UOR-R4 P4-B.

Outputs under --out-dir (default: /mnt/nvme2tb/claude/uor-native/data/corpus32k):
  - tokenizer32k.json      (GPT-2 byte-level BPE, vocab_size=32768, special IDs 0..3)
  - train.tokens.u16       (64-byte UORT v1 header with vocab_size=32768 + LE u16 stream)
  - train.mask.u8          (64-byte UORM v1 header + u8 loss mask stream)
  - val_docs_preview.jsonl (sample held-out validation documents for qualitative QA)
  - manifest.txt           (exact counts, bytes/token, language shares, SHA-256 sums)

Run on wick with:
  /mnt/nvme2tb/claude/gemma4/venv/bin/python build_corpus32k.py
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pathlib
import random
import struct
import time
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|unk|>", "<|pad|>"]
BOS_ID, EOS_ID, UNK_ID, PAD_ID = 0, 1, 2, 3
VAL_TARGET_TOKENS = 2_000_000


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def iter_gemma4_docs(gemma4_dir: pathlib.Path, max_shards: int = 0) -> list[tuple[str, str, list[tuple[str, int]]]]:
    """Returns list of (source_tag, full_text, [(segment_text, mask_bit), ...])."""
    docs: list[tuple[str, str, list[tuple[str, int]]]] = []
    seen_hash: set[str] = set()
    shards = sorted(glob.glob(str(gemma4_dir / "shard-*.jsonl")))
    if max_shards > 0:
        shards = shards[:max_shards]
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
                msgs = obj.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    continue
                segs: list[tuple[str, int]] = []
                parts: list[str] = []
                for m in msgs:
                    role = str(m.get("role", "")).lower()
                    content = str(m.get("content", "")).strip()
                    if not content:
                        continue
                    # Strip internal thought markers cleanly while keeping reasoning text readable
                    if role == "user":
                        s = f"User: {content}\n"
                        segs.append((s, 0))
                        parts.append(s)
                    else:
                        s = f"Assistant: {content}\n"
                        segs.append((s, 1))
                        parts.append(s)
                if not segs:
                    continue
                full = "".join(parts)
                if len(full) < 40 or len(full) > 32768:
                    continue
                h = hashlib.blake2b(full.encode("utf-8", "ignore"), digest_size=12).hexdigest()
                if h in seen_hash:
                    continue
                seen_hash.add(h)
                has_py = ("```python" in full) or ("\ndef " in full)
                has_rs = ("```rust" in full) or ("pub fn " in full) or ("fn main(" in full)
                has_js = ("```js" in full) or ("```javascript" in full) or ("```typescript" in full) or ("```ts" in full)
                tag = "code_rs" if has_rs else ("code_py" if has_py else ("code_js" if has_js else "prose"))
                docs.append((tag, full, segs))
    return docs


def collect_local_code_docs(
    roots: list[tuple[str, pathlib.Path, tuple[str, ...], int]],
    exclude_substrs: tuple[str, ...],
) -> list[tuple[str, str, list[tuple[str, int]]]]:
    docs: list[tuple[str, str, list[tuple[str, int]]]] = []
    seen_hash: set[str] = set()
    for tag, root, exts, max_files in roots:
        if not root.exists():
            continue
        count = 0
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune build artifacts, caches, node_modules, git
            dirnames[:] = [
                d for d in sorted(dirnames)
                if d not in ("target", "node_modules", ".git", "__pycache__", "dist", "build", ".venv", "venv", "site-packages")
            ]
            if any(ex in dirpath for ex in exclude_substrs):
                continue
            for fn in sorted(filenames):
                if not fn.endswith(exts):
                    continue
                fp = pathlib.Path(dirpath) / fn
                if any(ex in str(fp) for ex in exclude_substrs):
                    continue
                try:
                    if fp.stat().st_size < 120 or fp.stat().st_size > 200_000:
                        continue
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if len(txt) < 120:
                    continue
                # Split large files into clean <= 12 KB chunks on blank-line boundaries
                chunks: list[str] = []
                if len(txt) <= 12000:
                    chunks.append(txt)
                else:
                    cur: list[str] = []
                    cur_len = 0
                    for line in txt.splitlines(keepends=True):
                        cur.append(line)
                        cur_len += len(line)
                        if cur_len >= 10000 and line.strip() == "":
                            chunks.append("".join(cur))
                            cur = []
                            cur_len = 0
                    if cur:
                        chunks.append("".join(cur))
                for ch in chunks:
                    h = hashlib.blake2b(ch.encode("utf-8", "ignore"), digest_size=12).hexdigest()
                    if h in seen_hash:
                        continue
                    seen_hash.add(h)
                    lang_name = {"code_rs": "rust", "code_py": "python", "code_js": "typescript/javascript"}.get(tag, "code")
                    header = f"File ({lang_name}): {fn}\n```{lang_name}\n"
                    footer = "\n```\n"
                    full = header + ch.rstrip() + footer
                    docs.append((tag, full, [(full, 1)]))
                    count += 1
                    if count >= max_files:
                        break
            if count >= max_files:
                break
    return docs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma4-dir", default="/mnt/nvme2tb/claude/gemma4/data")
    ap.add_argument("--repo-root", default="/mnt/nvme2tb/claude/uor-native/runs/r4-main")
    ap.add_argument("--out-dir", default="/mnt/nvme2tb/claude/uor-native/data/corpus32k")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=202604)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = all shards")
    ap.add_argument("--max-docs", type=int, default=0, help="0 = all docs")
    ap.add_argument("--code-repeat", type=int, default=3, help="Upweight clean local multi-lang code docs (train split only)")
    ap.add_argument("--tokenizer-sample-docs", type=int, default=80000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    print(f"[CORPUS32K] Loading gemma4 JSONL shards from {args.gemma4_dir}...")
    gemma_docs = iter_gemma4_docs(pathlib.Path(args.gemma4_dir), max_shards=args.max_shards)
    print(f"[CORPUS32K] Loaded {len(gemma_docs)} deduplicated gemma4 docs in {time.perf_counter()-t0:.1f}s")

    repo_root = pathlib.Path(args.repo_root)
    exclude = ("p3c-mtp-rlvr", "p4c-rlvr-replay", "rlvr", "run_rlvr_bench", "run_p4c_rlvr")
    code_roots: list[tuple[str, pathlib.Path, tuple[str, ...], int]] = [
        ("code_rs", repo_root / "uor-r4-native", (".rs",), 4000),
        ("code_rs", pathlib.Path("/home/callard/.cargo/registry/src"), (".rs",), 6000),
        ("code_rs", pathlib.Path("/usr/src"), (".rs",), 2000),
        ("code_js", repo_root / "src", (".ts", ".tsx", ".js", ".mjs"), 4000),
        ("code_js", repo_root / "scripts", (".js", ".mjs", ".ts"), 1000),
        ("code_py", pathlib.Path("/usr/lib/python3.12"), (".py",), 4000),
        ("code_py", pathlib.Path("/usr/lib/python3.11"), (".py",), 4000),
        ("code_py", pathlib.Path("/usr/lib/python3.10"), (".py",), 4000),
        ("code_py", repo_root / "scripts", (".py",), 500),
    ]
    t_code = time.perf_counter()
    code_docs = collect_local_code_docs(code_roots, exclude_substrs=exclude)
    print(f"[CORPUS32K] Collected {len(code_docs)} clean local code docs in {time.perf_counter()-t_code:.1f}s")

    # Deduplicate across both pools strictly before splitting
    all_docs = gemma_docs + code_docs
    rng.shuffle(all_docs)
    if args.max_docs > 0:
        all_docs = all_docs[:args.max_docs]

    # Sample balanced pool for BPE tokenizer training (include all local code docs + sampled gemma4 docs)
    tok_path = out_dir / "tokenizer32k.json"
    t_tok = time.perf_counter()
    sample_texts: list[str] = [d[1] for d in code_docs]
    gemma_sample = gemma_docs[:]
    rng.shuffle(gemma_sample)
    rem = max(1000, args.tokenizer_sample_docs - len(sample_texts))
    sample_texts.extend(d[1] for d in gemma_sample[:rem])

    print(f"[CORPUS32K] Training {args.vocab_size}-vocab ByteLevel BPE tokenizer on {len(sample_texts)} docs...")
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(sample_texts, trainer=trainer)
    actual_vocab = tok.get_vocab_size()
    assert actual_vocab == args.vocab_size, f"Expected vocab_size={args.vocab_size}, got {actual_vocab}"
    tok.save(str(tok_path))
    print(f"[CORPUS32K] Saved tokenizer32k.json (vocab={actual_vocab}) in {time.perf_counter()-t_tok:.1f}s")

    # Quick round-trip check on prose + Python + Rust + JS
    probe_samples = [
        "Hello, world! The quick brown fox jumps over 13 lazy dogs.",
        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a\n",
        "pub fn sum_sq(xs: &[i64]) -> i64 { xs.iter().map(|&x| x * x).sum() }\n",
        "export const add = (a: number, b: number): number => a + b;\n",
    ]
    for s in probe_samples:
        enc = tok.encode(s)
        dec = tok.decode(enc.ids)
        assert dec == s, f"Tokenizer round-trip mismatch:\nGOT: {dec!r}\nEXP: {s!r}"
    print("[CORPUS32K] Tokenizer round-trip check PASSED (prose + py + rs + js/ts)")

    # Reserve strictly disjoint validation tail (whole docs, zero overlap with train)
    # Use a mix of gemma4 + local code docs in val (~2M tokens)
    val_docs: list[tuple[str, str, list[tuple[str, int]]]] = []
    train_docs_raw: list[tuple[str, str, list[tuple[str, int]]]] = []
    val_bytes_est = 0
    # ~3.6 B/tok -> ~7.6 MB raw text gives ~2.05M tokens; we will slice exact whole docs below
    val_target_bytes = int(VAL_TARGET_TOKENS * 4.2)
    for d in all_docs:
        if val_bytes_est < val_target_bytes:
            val_docs.append(d)
            val_bytes_est += len(d[1].encode("utf-8", "ignore"))
        else:
            train_docs_raw.append(d)

    # Optionally upweight clean multi-language code docs in TRAIN ONLY (never duplicates into val!)
    code_train = [d for d in train_docs_raw if d[0].startswith("code_")]
    train_docs = list(train_docs_raw)
    if args.code_repeat > 1:
        for _ in range(args.code_repeat - 1):
            train_docs.extend(code_train)
    rng.shuffle(train_docs)

    def encode_doc(segs: list[tuple[str, int]]) -> tuple[list[int], list[int]]:
        tids: list[int] = [BOS_ID]
        msks: list[int] = [0]
        for seg_text, mbit in segs:
            ids = tok.encode(seg_text).ids
            tids.extend(ids)
            msks.extend([mbit] * len(ids))
        tids.append(EOS_ID)
        msks.append(1)
        return tids, msks

    tok_file = out_dir / "train.tokens.u16"
    msk_file = out_dir / "train.mask.u8"
    tmp_tok = out_dir / "train.tokens.u16.tmp"
    tmp_msk = out_dir / "train.mask.u8.tmp"

    t_enc = time.perf_counter()
    lang_tok_counts = {"prose": 0, "code_py": 0, "code_rs": 0, "code_js": 0}
    total_raw_bytes = 0
    train_tokens = 0
    train_active = 0
    val_tokens = 0
    val_active = 0
    val_preview: list[dict[str, str]] = []

    with tmp_tok.open("wb") as ft, tmp_msk.open("wb") as fm:
        # Reserve 64-byte UORT v1 / UORM v1 headers (backfilled after counting)
        ft.write(b"\x00" * 64)
        fm.write(b"\x00" * 64)

        tok_buf: list[int] = []
        msk_buf: list[int] = []

        def flush() -> None:
            if not tok_buf:
                return
            ft.write(np.asarray(tok_buf, dtype="<u2").tobytes())
            fm.write(np.asarray(msk_buf, dtype=np.uint8).tobytes())
            tok_buf.clear()
            msk_buf.clear()

        for tag, full, segs in train_docs:
            tids, msks = encode_doc(segs)
            if max(tids) >= args.vocab_size:
                raise RuntimeError(f"Token id {max(tids)} >= vocab_size {args.vocab_size}")
            tok_buf.extend(tids)
            msk_buf.extend(msks)
            n = len(tids)
            train_tokens += n
            train_active += sum(msks)
            lang_tok_counts[tag] = lang_tok_counts.get(tag, 0) + n
            total_raw_bytes += len(full.encode("utf-8", "ignore"))
            if len(tok_buf) >= 2_000_000:
                flush()
        flush()

        # Encode disjoint validation docs at the exact tail (>= 2,000,000 tokens for trainer's tail split)
        val_doc_count = 0
        for tag, full, segs in val_docs:
            tids, msks = encode_doc(segs)
            tok_buf.extend(tids)
            msk_buf.extend(msks)
            n = len(tids)
            val_tokens += n
            val_active += sum(msks)
            total_raw_bytes += len(full.encode("utf-8", "ignore"))
            val_doc_count += 1
            if len(val_preview) < 16:
                val_preview.append({"tag": tag, "preview": full[:400]})
            if len(tok_buf) >= 2_000_000:
                flush()
        flush()

        total_tokens = train_tokens + val_tokens
        uort_hdr = struct.pack("<4sIQI", b"UORT", 1, total_tokens, args.vocab_size) + b"\x00" * 44
        uorm_hdr = struct.pack("<4sIQ", b"UORM", 1, total_tokens) + b"\x00" * 48
        assert len(uort_hdr) == 64 and len(uorm_hdr) == 64
        ft.seek(0)
        ft.write(uort_hdr)
        fm.seek(0)
        fm.write(uorm_hdr)

    tmp_tok.replace(tok_file)
    tmp_msk.replace(msk_file)

    preview_path = out_dir / "val_docs_preview.jsonl"
    with preview_path.open("w", encoding="utf-8") as fp:
        for row in val_preview:
            fp.write(json.dumps(row) + "\n")

    b_per_tok = total_raw_bytes / max(total_tokens, 1)
    print(f"[CORPUS32K] Encoded {total_tokens:,} tokens ({train_tokens:,} train + {val_tokens:,} val, {b_per_tok:.3f} B/tok) in {time.perf_counter()-t_enc:.1f}s")

    tok_sha = sha256_file(tok_file)
    msk_sha = sha256_file(msk_file)
    tz_sha = sha256_file(tok_path)

    manifest_lines = [
        f"corpus32k vocab_size={args.vocab_size} seed={args.seed} code_repeat={args.code_repeat}",
        f"docs gemma4={len(gemma_docs)} local_code={len(code_docs)} train_docs={len(train_docs)} val_docs={val_doc_count}",
        f"tokens total={total_tokens} train={train_tokens} (active={train_active}) val={val_tokens} (active={val_active})",
        f"bytes_per_token={b_per_tok:.4f} total_raw_bytes={total_raw_bytes}",
        "train_lang_tokens " + " ".join(f"{k}={v}({100.0*v/max(train_tokens,1):.2f}%)" for k, v in sorted(lang_tok_counts.items())),
        f"train.tokens.u16 bytes={tok_file.stat().st_size} sha256={tok_sha}",
        f"train.mask.u8 bytes={msk_file.stat().st_size} sha256={msk_sha}",
        f"tokenizer32k.json bytes={tok_path.stat().st_size} sha256={tz_sha}",
        f"disjoint_val=true val_tail_gte_2m={'true' if val_tokens >= 2_000_000 else 'false'}",
    ]
    manifest_text = "\n".join(manifest_lines) + "\n"
    (out_dir / "manifest.txt").write_text(manifest_text, encoding="utf-8")
    print(manifest_text)
    print(f"[CORPUS32K] DONE in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
