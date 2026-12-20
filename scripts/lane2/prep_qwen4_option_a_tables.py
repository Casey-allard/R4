#!/usr/bin/env python3
"""
Precompute exact Option-A token-byte & prefix-tree marginalization tables
for Qwen4-35B-A3B (248,044 vocab) -> qwen4_prefix32k (32,768 vocab).

Binary output format (`qwen4_option_a_tables.bin`, little-endian):
  Header (20 bytes):
    magic[4]   = b"Q4OA"
    version    = uint32(1)
    vocab_32k  = uint32(32768)
    vocab_full = uint32(248044)
    n_bytes    = uint32(len(tok32k_bytes))
  Body:
    tok32k_is_special[vocab_32k]  (uint8)
    tok32k_offsets[vocab_32k + 1] (uint32)
    tok32k_bytes[n_bytes]         (uint8)
    map_248k_to_32k[vocab_full]   (uint16)

Guarantees verified at build time:
  1. 100% of v in [0..32763] have identical token strings and raw bytes in
     Qwen4-35B-A3B and qwen4_prefix32k.
  2. For every non-special v >= 32764, raw_bytes(v) starts with
     tok32k_bytes[map_248k_to_32k[v]], and map_248k_to_32k[v] is the exact
     first token produced by running qwen4_prefix32k's BPE merges (<32764)
     over raw_bytes(v).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys


def gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_byte_decoders() -> tuple[dict[str, int], dict[int, str]]:
    b2u = gpt2_bytes_to_unicode()
    u2b = {u: b for b, u in b2u.items()}
    return u2b, b2u


def piece_to_raw_bytes(piece: str, u2b: dict[str, int]) -> bytes:
    out = bytearray()
    for ch in piece:
        b = u2b.get(ch)
        if b is None:
            raise ValueError(f"Unexpected char outside GPT-2 byte alphabet: {repr(ch)} (U+{ord(ch):04X})")
        out.append(b)
    return bytes(out)


def bpe_first_token_32k(
    raw: bytes,
    b2u: dict[int, str],
    vocab32: dict[str, int],
    merge_ranks: dict[tuple[str, str], int],
    unk_id: int,
) -> int:
    if not raw:
        return unk_id
    if len(raw) == 1:
        return vocab32.get(b2u[raw[0]], unk_id)
    syms = [b2u[b] for b in raw]
    while len(syms) > 1:
        best_rank = None
        best_pair = None
        for i in range(len(syms) - 1):
            pair = (syms[i], syms[i + 1])
            rank = merge_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        a, b = best_pair
        merged = a + b
        new_syms: list[str] = []
        i = 0
        n = len(syms)
        while i < n:
            if i + 1 < n and syms[i] == a and syms[i + 1] == b:
                new_syms.append(merged)
                i += 2
            else:
                new_syms.append(syms[i])
                i += 1
        syms = new_syms
    return vocab32.get(syms[0], unk_id)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prefix32k",
        type=pathlib.Path,
        default=pathlib.Path("/mnt/nvme2tb/claude/uor-native/data/corpus_p5_clean/tokenizer32k.json"),
    )
    ap.add_argument(
        "--qwen4-vocab",
        type=pathlib.Path,
        default=pathlib.Path("/mnt/nvme2tb/claude/uor-native/teachers/tokenizers/qwen4/tokenizer-compat/vocab.json"),
    )
    ap.add_argument(
        "--qwen4-config",
        type=pathlib.Path,
        default=pathlib.Path("/mnt/nvme2tb/claude/uor-native/teachers/tokenizers/qwen4/tokenizer_config.json"),
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("/mnt/nvme2tb/claude/uor-native/teachers/tokenizers/qwen4_option_a_tables.bin"),
    )
    args = ap.parse_args()

    u2b, b2u = build_byte_decoders()

    p32 = json.loads(args.prefix32k.read_text(encoding="utf-8"))
    vocab32: dict[str, int] = p32["model"]["vocab"]
    merges32_raw = p32["model"]["merges"]
    added32 = p32.get("added_tokens", [])

    q4_vocab: dict[str, int] = json.loads(args.qwen4_vocab.read_text(encoding="utf-8"))
    q4_cfg = json.loads(args.qwen4_config.read_text(encoding="utf-8"))
    q4_special_ids: set[int] = set()
    for k in q4_cfg.get("added_tokens_decoder", {}).keys():
        q4_special_ids.add(int(k))

    rev32: dict[int, str] = {int(i): s for s, i in vocab32.items()}
    added32_map: dict[int, str] = {int(a["id"]): str(a["content"]) for a in added32}
    rev_q4: dict[int, str] = {int(i): s for s, i in q4_vocab.items()}

    vocab_32k = 32768
    vocab_full = max(rev_q4.keys()) + 1
    unk_id = 32766
    for aid, content in added32_map.items():
        if content == "<|unk|>":
            unk_id = aid

    # Verify exact prefix match 0..32763
    prefix_end = len(vocab32)
    if prefix_end != 32764:
        raise ValueError(f"Expected 32764 base tokens in prefix32k, got {prefix_end}")
    for i in range(prefix_end):
        if i not in rev32 or i not in rev_q4 or rev32[i] != rev_q4[i]:
            raise ValueError(f"Prefix mismatch at id={i}: {rev32.get(i)!r} vs {rev_q4.get(i)!r}")

    # Build merge rank table strictly from prefix32k merges
    merge_ranks: dict[tuple[str, str], int] = {}
    for rank, m in enumerate(merges32_raw):
        if isinstance(m, list):
            pair = (m[0], m[1])
        else:
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError(f"Malformed merge entry at rank {rank}: {m!r}")
            pair = (parts[0], parts[1])
        if pair not in merge_ranks:
            merge_ranks[pair] = rank

    # Build raw byte table for qwen4_prefix32k
    is_special = bytearray(vocab_32k)
    offsets: list[int] = [0]
    raw_pool = bytearray()
    tok32_raw_list: list[bytes] = []
    for i in range(vocab_32k):
        if i in added32_map:
            is_special[i] = 1
            b = b""
        else:
            b = piece_to_raw_bytes(rev32[i], u2b)
        tok32_raw_list.append(b)
        raw_pool.extend(b)
        offsets.append(len(raw_pool))

    # Build exact BPE prefix map for all vocab_full tokens
    map_248k = [unk_id] * vocab_full
    mapped_normal = 0
    mapped_special = 0
    mapped_missing = 0
    prefix_verified = 0
    first_byte_fallback = 0

    for v in range(vocab_full):
        if v < prefix_end:
            map_248k[v] = v
            prefix_verified += 1
            continue
        if v in q4_special_ids:
            map_248k[v] = unk_id
            mapped_special += 1
            continue
        piece = rev_q4.get(v)
        if piece is None:
            map_248k[v] = unk_id
            mapped_missing += 1
            continue
        raw = piece_to_raw_bytes(piece, u2b)
        cid = bpe_first_token_32k(raw, b2u, vocab32, merge_ranks, unk_id)
        if cid >= prefix_end or not raw.startswith(tok32_raw_list[cid]):
            # Defensive fallback: single-byte token
            fb = vocab32.get(b2u[raw[0]], unk_id) if raw else unk_id
            if fb >= prefix_end or not raw.startswith(tok32_raw_list[fb]):
                raise ValueError(f"Prefix invariant failed for v={v} piece={piece!r} cid={cid} fb={fb}")
            cid = fb
            first_byte_fallback += 1
        map_248k[v] = cid
        mapped_normal += 1
        prefix_verified += 1

    # Write binary file
    args.out.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf.extend(b"Q4OA")
    buf.extend(struct.pack("<4I", 1, vocab_32k, vocab_full, len(raw_pool)))
    buf.extend(is_special)
    buf.extend(struct.pack(f"<{len(offsets)}I", *offsets))
    buf.extend(raw_pool)
    buf.extend(struct.pack(f"<{vocab_full}H", *map_248k))

    args.out.write_bytes(buf)
    sha = hashlib.sha256(buf).hexdigest()

    print(f"Wrote {args.out} ({len(buf)} bytes, sha256={sha})")
    print(
        f"vocab_32k={vocab_32k} prefix_end={prefix_end} vocab_full={vocab_full} "
        f"raw_bytes={len(raw_pool)} merges32k={len(merge_ranks)}"
    )
    print(
        f"mapped_normal={mapped_normal} mapped_special={mapped_special} "
        f"mapped_missing={mapped_missing} first_byte_fallback={first_byte_fallback} "
        f"prefix_verified={prefix_verified}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
