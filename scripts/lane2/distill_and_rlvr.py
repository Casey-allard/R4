#!/usr/bin/env python3
"""
Lane 2 Pipeline: `UORD` v1 Binary Teacher Distillation Packets, Streaming Shard Export,
and Multi-Process Self-Healing RLVR Grader & Benchmarks.
Pure Python stdlib (no third-party packages required) — byte-exact with `src/engine/uorDistillSchema.ts`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.server
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Iterable, Iterator

UORD_MAGIC = 0x554F5244  # 'UORD'
UORD_VERSION = 1
UORD_HEADER_STRUCT = struct.Struct("<6I")
UORD_TOK_STRUCT = struct.Struct("<I")
UORD_CAND_STRUCT = struct.Struct("<Ih")


def float_logprob_to_q88(logprob: float) -> int:
    val = int(round(logprob * 256.0))
    return max(-32768, min(32767, val))


def encode_uord_packet(
    vocab_size: int,
    top_k: int,
    tokens: list[dict[str, Any]],
    flags: int = 0,
) -> bytes:
    if top_k < 1 or top_k > 256:
        raise ValueError(f"top_k out of range [1..256]: {top_k}")
    buf = bytearray()
    buf.extend(
        UORD_HEADER_STRUCT.pack(
            UORD_MAGIC, UORD_VERSION, len(tokens), top_k, vocab_size, flags
        )
    )
    for idx, rec in enumerate(tokens):
        cands = rec["candidates"]
        if len(cands) != top_k:
            raise ValueError(f"token {idx} expected {top_k} candidates, got {len(cands)}")
        buf.extend(UORD_TOK_STRUCT.pack(int(rec["tokenId"]) & 0xFFFFFFFF))
        for cand in cands:
            cid = int(cand["id"])
            if cid < 0 or cid >= vocab_size:
                raise ValueError(f"candidate id {cid} >= vocab_size {vocab_size}")
            q88 = max(-32768, min(32767, int(cand["q88LogProb"])))
            buf.extend(UORD_CAND_STRUCT.pack(cid, q88))
    digest = hashlib.sha256(buf).digest()
    return bytes(buf) + digest


def decode_uord_packet(raw: bytes) -> dict[str, Any]:
    if len(raw) < UORD_HEADER_STRUCT.size + 32:
        raise ValueError(f"Truncated UORD packet: {len(raw)} bytes")
    payload = raw[:-32]
    digest = raw[-32:]
    expected = hashlib.sha256(payload).digest()
    if digest != expected:
        raise ValueError(f"UORD SHA-256 mismatch: {digest.hex()} != {expected.hex()}")
    magic, version, num_tokens, top_k, vocab_size, flags = UORD_HEADER_STRUCT.unpack_from(
        payload, 0
    )
    if magic != UORD_MAGIC or version != UORD_VERSION:
        raise ValueError(f"Invalid UORD header: {hex(magic)} v{version}")
    expected_len = UORD_HEADER_STRUCT.size + num_tokens * (4 + top_k * 6)
    if len(payload) != expected_len:
        raise ValueError(f"UORD payload length mismatch: {len(payload)} != {expected_len}")
    cursor = UORD_HEADER_STRUCT.size
    tokens: list[dict[str, Any]] = []
    for _ in range(num_tokens):
        (tok_id,) = UORD_TOK_STRUCT.unpack_from(payload, cursor)
        cursor += 4
        cands = []
        for _ in range(top_k):
            cid, q88 = UORD_CAND_STRUCT.unpack_from(payload, cursor)
            if cid >= vocab_size:
                raise ValueError(f"Candidate id {cid} exceeds vocab_size {vocab_size}")
            cands.append({"id": cid, "q88LogProb": q88})
            cursor += 6
        tokens.append({"tokenId": tok_id, "candidates": cands})
    return {
        "version": version,
        "numTokens": num_tokens,
        "topK": top_k,
        "vocabSize": vocab_size,
        "flags": flags,
        "tokens": tokens,
        "sha256Hex": expected.hex(),
    }


def normalize_corpus_record(raw_rec: dict[str, Any], top_k: int) -> dict[str, Any]:
    if "tokenId" not in raw_rec or "candidates" not in raw_rec:
        raise ValueError("Corpus record must contain 'tokenId' and 'candidates'")
    raw_cands = raw_rec["candidates"]
    if len(raw_cands) != top_k:
        raise ValueError(f"Expected {top_k} candidates, got {len(raw_cands)}")
    norm_cands: list[dict[str, int]] = []
    for c in raw_cands:
        if "q88LogProb" in c:
            q88 = max(-32768, min(32767, int(c["q88LogProb"])))
        elif "logProb" in c:
            q88 = float_logprob_to_q88(float(c["logProb"]))
        else:
            raise ValueError("Candidate must contain 'q88LogProb' or 'logProb'")
        norm_cands.append({"id": int(c["id"]), "q88LogProb": q88})
    return {"tokenId": int(raw_rec["tokenId"]), "candidates": norm_cands}


def iter_corpus_records(
    input_path: pathlib.Path,
    top_k: int,
) -> Iterator[dict[str, Any]]:
    """Streams a JSONL teacher distillation corpus line-by-line in O(1) memory."""
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if "tokens" in obj and isinstance(obj["tokens"], list):
                for rec in obj["tokens"]:
                    yield normalize_corpus_record(rec, top_k)
            else:
                yield normalize_corpus_record(obj, top_k)


def compute_manifest_sha256(manifest_body: dict[str, Any]) -> str:
    canonical = json.dumps(manifest_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def export_uord_shards(
    records: Iterable[dict[str, Any]],
    out_dir: pathlib.Path,
    vocab_size: int,
    top_k: int,
    tokens_per_shard: int = 4096,
    flags: int = 0,
) -> dict[str, Any]:
    """
    Streams teacher logit records into deterministic `UORD` v1 binary shards and writes
    `manifest.uord.json` with SHA-256 + `uor://sha256/<hex>` content addressing.
    """
    if tokens_per_shard < 1:
        raise ValueError(f"tokens_per_shard must be >= 1, got {tokens_per_shard}")
    out_dir.mkdir(parents=True, exist_ok=True)

    shards: list[dict[str, Any]] = []
    chunk: list[dict[str, Any]] = []
    total_tokens = 0
    total_bytes = 0

    def flush_chunk(shard_idx: int, batch: list[dict[str, Any]], offset_start: int) -> None:
        nonlocal total_bytes
        raw = encode_uord_packet(vocab_size=vocab_size, top_k=top_k, tokens=batch, flags=flags)
        file_sha = hashlib.sha256(raw).hexdigest()
        filename = f"shard-{shard_idx:06d}.uord"
        (out_dir / filename).write_bytes(raw)
        num_tokens = len(batch)
        total_bytes += len(raw)
        shards.append(
            {
                "index": shard_idx,
                "filename": filename,
                "numTokens": num_tokens,
                "byteLength": len(raw),
                "tokenOffsetStart": offset_start,
                "tokenOffsetEnd": offset_start + num_tokens,
                "sha256": file_sha,
                "uorAddr": f"uor://sha256/{file_sha}",
            }
        )

    for rec in records:
        chunk.append(rec)
        if len(chunk) >= tokens_per_shard:
            flush_chunk(len(shards), chunk, total_tokens)
            total_tokens += len(chunk)
            chunk = []

    if chunk:
        flush_chunk(len(shards), chunk, total_tokens)
        total_tokens += len(chunk)

    manifest_body: dict[str, Any] = {
        "schemaVersion": 1,
        "format": "UORD-v1-shards",
        "vocabSize": vocab_size,
        "topK": top_k,
        "flags": flags,
        "tokensPerShard": tokens_per_shard,
        "totalTokens": total_tokens,
        "totalBytes": total_bytes,
        "shardCount": len(shards),
        "shards": shards,
    }
    manifest_sha = compute_manifest_sha256(manifest_body)
    manifest: dict[str, Any] = {
        **manifest_body,
        "manifestSha256": manifest_sha,
        "manifestUorAddr": f"uor://sha256/{manifest_sha}",
    }
    (out_dir / "manifest.uord.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_uord_shard_manifest(manifest_path: pathlib.Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schemaVersion") != 1 or manifest.get("format") != "UORD-v1-shards":
        raise ValueError("Invalid UORD shard manifest header")

    expected_manifest_sha = manifest.get("manifestSha256")
    body = {k: v for k, v in manifest.items() if k not in ("manifestSha256", "manifestUorAddr")}
    computed_manifest_sha = compute_manifest_sha256(body)
    if expected_manifest_sha != computed_manifest_sha:
        raise ValueError(
            f"Manifest SHA-256 mismatch: {expected_manifest_sha} != {computed_manifest_sha}"
        )

    base_dir = manifest_path.parent
    vocab_size = int(manifest["vocabSize"])
    top_k = int(manifest["topK"])
    flags = int(manifest["flags"])
    verified_tokens = 0
    verified_bytes = 0

    for shard in manifest["shards"]:
        shard_path = base_dir / shard["filename"]
        if not shard_path.is_file():
            raise ValueError(f"Missing UORD shard file: {shard_path}")
        raw = shard_path.read_bytes()
        if len(raw) != int(shard["byteLength"]):
            raise ValueError(
                f"Shard {shard['filename']} length mismatch: {len(raw)} != {shard['byteLength']}"
            )
        file_sha = hashlib.sha256(raw).hexdigest()
        if file_sha != shard["sha256"]:
            raise ValueError(
                f"Shard {shard['filename']} SHA-256 mismatch: {file_sha} != {shard['sha256']}"
            )
        dec = decode_uord_packet(raw)
        if dec["numTokens"] != int(shard["numTokens"]):
            raise ValueError(f"Shard {shard['filename']} token count mismatch")
        if dec["topK"] != top_k or dec["vocabSize"] != vocab_size or dec["flags"] != flags:
            raise ValueError(f"Shard {shard['filename']} metadata mismatch")
        verified_tokens += dec["numTokens"]
        verified_bytes += len(raw)

    if verified_tokens != int(manifest["totalTokens"]):
        raise ValueError(f"Total tokens mismatch: {verified_tokens} != {manifest['totalTokens']}")
    if verified_bytes != int(manifest["totalBytes"]):
        raise ValueError(f"Total bytes mismatch: {verified_bytes} != {manifest['totalBytes']}")

    return {
        "valid": True,
        "shardCount": len(manifest["shards"]),
        "totalTokens": verified_tokens,
        "totalBytes": verified_bytes,
        "manifestSha256": computed_manifest_sha,
    }


def load_token_to_id_map(tokenizer_path: pathlib.Path | None) -> dict[str, int]:
    if not tokenizer_path:
        return {}
    raw = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    mapping: dict[str, int] = {}
    vocab = raw.get("model", {}).get("vocab")
    if isinstance(vocab, dict):
        for tok, tid in vocab.items():
            mapping[str(tok)] = int(tid)
    added = raw.get("added_tokens")
    if isinstance(added, list):
        for entry in added:
            if isinstance(entry, dict) and "content" in entry and "id" in entry:
                mapping[str(entry["content"])] = int(entry["id"])
    return mapping


def token_str_to_id(
    token: str,
    vocab_size: int,
    token_to_id: dict[str, int] | None = None,
) -> int:
    if token_to_id and token in token_to_id:
        tid = token_to_id[token]
        if 0 <= tid < vocab_size:
            return tid
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % vocab_size


def parse_openai_logprobs_response(
    payload: dict[str, Any],
    top_k: int,
    vocab_size: int,
    token_to_id: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """
    Normalizes OpenAI `/v1/chat/completions` (`logprobs.content`) or `/v1/completions`
    (`logprobs.tokens` + `logprobs.top_logprobs`) into canonical `UORD` v1 records.
    """
    choices = payload.get("choices") or []
    if not choices:
        return []
    lp = choices[0].get("logprobs") or {}
    out: list[dict[str, Any]] = []

    def finalize_candidates(chosen_tok: str, chosen_lp: float, raw_map: dict[str, float]) -> list[dict[str, int]]:
        merged = dict(raw_map)
        merged.setdefault(chosen_tok, chosen_lp)
        sorted_items = sorted(merged.items(), key=lambda kv: (-float(kv[1]), kv[0]))[:top_k]
        cands = [
            {
                "id": token_str_to_id(tok, vocab_size, token_to_id),
                "q88LogProb": float_logprob_to_q88(float(val)),
            }
            for tok, val in sorted_items
        ]
        while len(cands) < top_k:
            cands.append({"id": 0, "q88LogProb": float_logprob_to_q88(-24.0)})
        return cands

    if isinstance(lp.get("content"), list):
        for item in lp["content"]:
            tok = str(item.get("token", ""))
            chosen_lp = float(item.get("logprob", -24.0))
            top_map: dict[str, float] = {}
            for cand in item.get("top_logprobs") or []:
                top_map[str(cand.get("token", ""))] = float(cand.get("logprob", -24.0))
            out.append(
                {
                    "tokenId": token_str_to_id(tok, vocab_size, token_to_id),
                    "candidates": finalize_candidates(tok, chosen_lp, top_map),
                }
            )
        return out

    tokens = lp.get("tokens")
    if isinstance(tokens, list):
        token_lps = lp.get("token_logprobs") or []
        top_lps_list = lp.get("top_logprobs") or []
        for idx, tok_raw in enumerate(tokens):
            tok = str(tok_raw)
            chosen_lp = float(token_lps[idx]) if idx < len(token_lps) and token_lps[idx] is not None else -24.0
            raw_top = top_lps_list[idx] if idx < len(top_lps_list) and isinstance(top_lps_list[idx], dict) else {}
            top_map = {str(k): float(v) for k, v in raw_top.items() if v is not None}
            out.append(
                {
                    "tokenId": token_str_to_id(tok, vocab_size, token_to_id),
                    "candidates": finalize_candidates(tok, chosen_lp, top_map),
                }
            )
        return out

    raise ValueError("OpenAI response missing choices[0].logprobs.content or logprobs.tokens")


def export_teacher_logprobs_uord(
    corpus_path: pathlib.Path,
    out_dir: pathlib.Path,
    endpoint: str,
    model: str,
    top_k: int = 5,
    vocab_size: int = 32000,
    tokens_per_shard: int = 4096,
    flags: int = 0,
    api_key: str | None = None,
    tokenizer_path: pathlib.Path | None = None,
    max_records: int = 0,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    token_to_id = load_token_to_id_map(tokenizer_path)
    is_chat = endpoint.rstrip("/").endswith("/chat/completions")
    exported_records = 0

    def iter_teacher_records() -> Iterator[dict[str, Any]]:
        nonlocal exported_records
        with corpus_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if max_records > 0 and exported_records >= max_records:
                    break
                obj = json.loads(s)
                prompt_text = str(obj.get("prompt") or obj.get("text") or "").strip()
                if not prompt_text:
                    continue

                if is_chat:
                    req_body: dict[str, Any] = {
                        "model": model,
                        "messages": [{"role": "user", "content": prompt_text}],
                        "logprobs": True,
                        "top_logprobs": min(20, top_k),
                        "temperature": 0,
                        "max_tokens": 128,
                    }
                else:
                    req_body = {
                        "model": model,
                        "prompt": prompt_text,
                        "echo": True,
                        "logprobs": min(20, top_k),
                        "temperature": 0,
                        "max_tokens": 1,
                    }

                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(req_body).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                parsed = parse_openai_logprobs_response(
                    payload,
                    top_k=top_k,
                    vocab_size=vocab_size,
                    token_to_id=token_to_id,
                )
                exported_records += 1
                for rec in parsed:
                    yield rec

    manifest = export_uord_shards(
        iter_teacher_records(),
        out_dir,
        vocab_size=vocab_size,
        top_k=top_k,
        tokens_per_shard=tokens_per_shard,
        flags=flags,
    )
    return {
        **manifest,
        "exportedRecords": exported_records,
        "endpoint": endpoint,
        "model": model,
    }


def grade_rlvr_task(
    task_id: str,
    candidate_code: str,
    test_code: str,
    timeout_sec: float = 5.0,
    language: str = "python",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="uor_rlvr_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        try:
            if language == "node":
                node_bin = shutil.which("node")
                if not node_bin:
                    raise FileNotFoundError("node binary not found on PATH")
                (tmp / "solution.cjs").write_text(candidate_code, encoding="utf-8")
                harness = f"const sol = require('./solution.cjs');\n{test_code}\n"
                (tmp / "test_runner.cjs").write_text(harness, encoding="utf-8")
                cmd = [node_bin, str(tmp / "test_runner.cjs")]
            else:
                (tmp / "solution.py").write_text(candidate_code, encoding="utf-8")
                harness = f"from solution import *\n\n{test_code}\n"
                (tmp / "test_runner.py").write_text(harness, encoding="utf-8")
                cmd = [sys.executable, str(tmp / "test_runner.py")]
            proc = subprocess.run(
                cmd,
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            passed = proc.returncode == 0
            err_msg = (proc.stderr or proc.stdout).strip()[:500] if not passed else ""
        except subprocess.TimeoutExpired:
            passed = False
            err_msg = f"timeout after {timeout_sec}s"
        except Exception as exc:
            passed = False
            err_msg = str(exc)[:500]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "task_id": task_id,
        "language": language,
        "passed": passed,
        "reward": 1.0 if passed else 0.0,
        "error": err_msg,
        "elapsed_ms": elapsed_ms,
    }


def _grade_rlvr_task_tuple(
    item: tuple[int, str, str, str, float, str],
) -> tuple[int, dict[str, Any]]:
    idx, task_id, candidate_code, test_code, timeout_sec, language = item
    return idx, grade_rlvr_task(task_id, candidate_code, test_code, timeout_sec, language)


def grade_rlvr_batch(
    tasks: list[dict[str, Any]],
    workers: int = 4,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    effective_workers = max(1, min(workers, max(1, len(tasks))))
    t0 = time.perf_counter()
    ordered_results: list[dict[str, Any] | None] = [None] * len(tasks)
    work_items = [
        (
            i,
            item["task_id"],
            item["candidate_code"],
            item["test_code"],
            timeout_sec,
            str(item.get("language", "python")),
        )
        for i, item in enumerate(tasks)
    ]

    used_workers = 1
    if effective_workers > 1 and len(work_items) > 1:
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=effective_workers) as pool:
                for idx, res in pool.map(_grade_rlvr_task_tuple, work_items):
                    ordered_results[idx] = res
            used_workers = effective_workers
        except (PermissionError, OSError):
            for item in work_items:
                idx, res = _grade_rlvr_task_tuple(item)
                ordered_results[idx] = res
    else:
        for item in work_items:
            idx, res = _grade_rlvr_task_tuple(item)
            ordered_results[idx] = res

    results = [r for r in ordered_results if r is not None]
    wall_elapsed_ms = round(max(0.01, (time.perf_counter() - t0) * 1000.0), 2)
    sum_task_elapsed_ms = round(sum(float(r["elapsed_ms"]) for r in results), 2)
    passed_count = sum(1 for r in results if r["passed"])
    failed_count = len(results) - passed_count
    tasks_per_sec = round((len(results) / (wall_elapsed_ms / 1000.0)), 2) if results else 0.0
    speedup_vs_serial = round(sum_task_elapsed_ms / wall_elapsed_ms, 2) if wall_elapsed_ms > 0 else 1.0

    return {
        "task_count": len(results),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "pass_rate": round(passed_count / len(results), 4) if results else 0.0,
        "workers": used_workers,
        "wall_elapsed_ms": wall_elapsed_ms,
        "sum_task_elapsed_ms": sum_task_elapsed_ms,
        "tasks_per_sec": tasks_per_sec,
        "speedup_vs_serial": speedup_vs_serial,
        "results": results,
    }


DEFAULT_CORPUS_EXCLUDE_DIRS = frozenset(
    {".git", "node_modules", "dist", "build", "target", ".scratch", "__pycache__", ".venv"}
)
DEFAULT_CORPUS_EXTENSIONS = frozenset({".ts", ".tsx", ".py", ".rs", ".md"})


def pack_coding_corpus(
    root_dir: pathlib.Path,
    out_dir: pathlib.Path,
    max_chars: int = 2048,
    max_file_bytes: int = 262144,
    extensions: frozenset[str] = DEFAULT_CORPUS_EXTENSIONS,
) -> dict[str, Any]:
    root = root_dir.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Corpus root directory does not exist: {root}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rel_paths: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_CORPUS_EXCLUDE_DIRS)
        cur = pathlib.Path(dirpath)
        for fname in sorted(filenames):
            fpath = cur / fname
            if fpath.suffix.lower() in extensions:
                rel_paths.append(fpath.relative_to(root))
    rel_paths.sort(key=lambda p: p.as_posix())

    seen_hashes: dict[str, str] = {}
    unique_files = 0
    deduplicated_files = 0
    total_bytes = 0
    total_chunks = 0
    by_extension: dict[str, int] = {}

    corpus_path = out_dir / "corpus.jsonl"
    corpus_hasher = hashlib.sha256()

    with corpus_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rel in rel_paths:
            full = root / rel
            raw = full.read_bytes()
            if not raw or len(raw) > max_file_bytes or b"\x00" in raw:
                continue
            try:
                text = raw.decode("utf-8").replace("\r\n", "\n")
            except UnicodeDecodeError:
                continue

            content_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            rel_posix = rel.as_posix()
            if content_sha in seen_hashes:
                deduplicated_files += 1
                continue
            seen_hashes[content_sha] = rel_posix
            unique_files += 1
            ext = full.suffix.lower()
            by_extension[ext] = by_extension.get(ext, 0) + 1
            total_bytes += len(text.encode("utf-8"))

            lines = text.splitlines(keepends=True)
            chunk_buf: list[str] = []
            chunk_chars = 0
            line_start = 1
            chunk_idx = 0

            for line_no, line in enumerate(lines, start=1):
                if chunk_buf and chunk_chars + len(line) > max_chars:
                    rec = json.dumps(
                        {
                            "path": rel_posix,
                            "ext": ext,
                            "sha256": content_sha,
                            "chunkIndex": chunk_idx,
                            "lineStart": line_start,
                            "lineEnd": line_no - 1,
                            "text": "".join(chunk_buf),
                        },
                        separators=(",", ":"),
                        sort_keys=True,
                    ) + "\n"
                    fh.write(rec)
                    corpus_hasher.update(rec.encode("utf-8"))
                    total_chunks += 1
                    chunk_idx += 1
                    chunk_buf = []
                    chunk_chars = 0
                    line_start = line_no
                chunk_buf.append(line)
                chunk_chars += len(line)

            if chunk_buf:
                rec = json.dumps(
                    {
                        "path": rel_posix,
                        "ext": ext,
                        "sha256": content_sha,
                        "chunkIndex": chunk_idx,
                        "lineStart": line_start,
                        "lineEnd": len(lines),
                        "text": "".join(chunk_buf),
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                ) + "\n"
                fh.write(rec)
                corpus_hasher.update(rec.encode("utf-8"))
                total_chunks += 1

    corpus_sha = corpus_hasher.hexdigest()
    manifest_core = {
        "format": "uor-code-corpus-v1",
        "totalScannedFiles": len(rel_paths),
        "uniqueFiles": unique_files,
        "deduplicatedFiles": deduplicated_files,
        "totalChunks": total_chunks,
        "totalBytes": total_bytes,
        "byExtension": dict(sorted(by_extension.items())),
        "corpusFile": "corpus.jsonl",
        "corpusSha256": corpus_sha,
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_core, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest = {**manifest_core, "manifestSha256": manifest_sha}
    (out_dir / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def build_rlvr_benchmark_suite(task_count: int = 32) -> list[dict[str, Any]]:
    # First 6 templates preserve legacy --tasks 6 expectation (5 pass, 1 planted bug at index 3).
    # Full 32-task multi-domain templates cover Algorithms, Data Structures, Graphs/DP,
    # Z[phi]/Hopf/Popcount Geometry, Parsing/Compilers, and Node.js WASM/Binary codecs (28 pass, 4 planted fail).
    templates: list[tuple[str, str, str, str, str]] = [
        # 0..5: Core Baseline (5 pass, 1 fail)
        (
            "alg-fib",
            "algorithms",
            "python",
            "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
            "assert [fib(i) for i in range(7)] == [0, 1, 1, 2, 3, 5, 8]\n",
        ),
        (
            "alg-bsearch",
            "algorithms",
            "python",
            "def bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
            "assert bsearch([1, 3, 5, 7, 9], 7) == 3\nassert bsearch([1, 3, 5], 2) == -1\n",
        ),
        (
            "alg-rle",
            "algorithms",
            "python",
            "def rle(s):\n    if not s:\n        return []\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append((cur, cnt))\n            cur, cnt = ch, 1\n    out.append((cur, cnt))\n    return out\n",
            "assert rle('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle('') == []\n",
        ),
        (
            "bug-parens",
            "parsing",
            "python",
            "def balanced(s):\n    return len(s) % 2 == 0\n",
            "assert balanced('(())') is True\nassert balanced(')(') is False\n",
        ),
        (
            "num-gcd",
            "algorithms",
            "python",
            "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n",
            "assert gcd(54, 24) == 6\nassert gcd(17, 5) == 1\n",
        ),
        (
            "mat-transpose",
            "algorithms",
            "python",
            "def transpose(m):\n    return [list(row) for row in zip(*m)] if m else []\n",
            "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n",
        ),
        # 6..11: Data Structures & Sorting (5 pass, 1 fail at idx 11)
        (
            "ds-lru",
            "data_structures",
            "python",
            "from collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.d = OrderedDict()\n    def get(self, k):\n        if k not in self.d:\n            return -1\n        self.d.move_to_end(k)\n        return self.d[k]\n    def put(self, k, v):\n        self.d[k] = v\n        self.d.move_to_end(k)\n        if len(self.d) > self.cap:\n            self.d.popitem(last=False)\n",
            "c = LRUCache(2)\nc.put(1, 10); c.put(2, 20); assert c.get(1) == 10\nc.put(3, 30); assert c.get(2) == -1; assert c.get(3) == 30\n",
        ),
        (
            "ds-trie",
            "data_structures",
            "python",
            "class Trie:\n    def __init__(self):\n        self.root = {}\n    def insert(self, word):\n        cur = self.root\n        for ch in word:\n            cur = cur.setdefault(ch, {})\n        cur['$'] = True\n    def search(self, word):\n        cur = self.root\n        for ch in word:\n            if ch not in cur:\n                return False\n            cur = cur[ch]\n        return '$' in cur\n    def starts_with(self, prefix):\n        cur = self.root\n        for ch in prefix:\n            if ch not in cur:\n                return False\n            cur = cur[ch]\n        return True\n",
            "t = Trie(); t.insert('hopf'); t.insert('harmonic')\nassert t.search('hopf') and not t.search('hop')\nassert t.starts_with('har') and not t.starts_with('e8')\n",
        ),
        (
            "ds-minheap",
            "data_structures",
            "python",
            "class MinHeap:\n    def __init__(self):\n        self.h = []\n    def push(self, x):\n        self.h.append(x)\n        i = len(self.h) - 1\n        while i > 0:\n            p = (i - 1) // 2\n            if self.h[p] <= self.h[i]:\n                break\n            self.h[p], self.h[i] = self.h[i], self.h[p]\n            i = p\n    def pop(self):\n        top = self.h[0]\n        last = self.h.pop()\n        if self.h:\n            self.h[0] = last\n            i, n = 0, len(self.h)\n            while True:\n                l, r, s = 2*i+1, 2*i+2, i\n                if l < n and self.h[l] < self.h[s]: s = l\n                if r < n and self.h[r] < self.h[s]: s = r\n                if s == i: break\n                self.h[i], self.h[s] = self.h[s], self.h[i]\n                i = s\n        return top\n",
            "mh = MinHeap()\nfor v in [9, 2, 7, 1, 5]: mh.push(v)\nassert [mh.pop() for _ in range(5)] == [1, 2, 5, 7, 9]\n",
        ),
        (
            "alg-mergesort",
            "algorithms",
            "python",
            "def mergesort(xs):\n    if len(xs) <= 1:\n        return list(xs)\n    mid = len(xs) // 2\n    a, b = mergesort(xs[:mid]), mergesort(xs[mid:])\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n",
            "assert mergesort([5, 1, 4, 2, 8, 5, 0]) == [0, 1, 2, 4, 5, 5, 8]\n",
        ),
        (
            "alg-intervals",
            "algorithms",
            "python",
            "def merge_intervals(iv):\n    if not iv:\n        return []\n    s = sorted(iv)\n    out = [list(s[0])]\n    for a, b in s[1:]:\n        if a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return [tuple(x) for x in out]\n",
            "assert merge_intervals([(1, 3), (2, 6), (8, 10), (10, 12)]) == [(1, 6), (8, 12)]\n",
        ),
        (
            "bug-quicksort",
            "algorithms",
            "python",
            "def qsort(xs):\n    if len(xs) <= 1:\n        return xs\n    p = xs[0]\n    return qsort([x for x in xs if x < p]) + [p] + qsort([x for x in xs if x > p])\n",
            "assert qsort([3, 1, 3, 2]) == [1, 2, 3, 3]\n",
        ),
        # 12..16: Graphs & Dynamic Programming
        (
            "graph-toposort",
            "graphs_dp",
            "python",
            "from collections import deque\ndef toposort(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in edges:\n        adj[u].append(v); indeg[v] += 1\n    q = deque(i for i in range(n) if indeg[i] == 0)\n    order = []\n    while q:\n        u = q.popleft(); order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    return order if len(order) == n else []\n",
            "ord_ = toposort(4, [(0, 1), (0, 2), (1, 3), (2, 3)])\nassert ord_[0] == 0 and ord_[-1] == 3 and len(ord_) == 4\nassert toposort(2, [(0, 1), (1, 0)]) == []\n",
        ),
        (
            "graph-dijkstra",
            "graphs_dp",
            "python",
            "import heapq\ndef dijkstra(n, edges, src):\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges:\n        adj[u].append((v, w))\n    dist = [10**18] * n\n    dist[src] = 0\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]: continue\n        for v, w in adj[u]:\n            if d + w < dist[v]:\n                dist[v] = d + w\n                heapq.heappush(pq, (dist[v], v))\n    return dist\n",
            "assert dijkstra(4, [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1)], 0) == [0, 3, 1, 4]\n",
        ),
        (
            "dp-lcs",
            "graphs_dp",
            "python",
            "def lcs_len(a, b):\n    dp = [0] * (len(b) + 1)\n    for ca in a:\n        prev = 0\n        for j, cb in enumerate(b, 1):\n            cur = dp[j]\n            dp[j] = prev + 1 if ca == cb else max(dp[j], dp[j - 1])\n            prev = cur\n    return dp[-1]\n",
            "assert lcs_len('AGGTAB', 'GXTXAYB') == 4\nassert lcs_len('abc', 'def') == 0\n",
        ),
        (
            "dp-coinchange",
            "graphs_dp",
            "python",
            "def min_coins(coins, amount):\n    inf = amount + 1\n    dp = [0] + [inf] * amount\n    for c in coins:\n        for x in range(c, amount + 1):\n            if dp[x - c] + 1 < dp[x]:\n                dp[x] = dp[x - c] + 1\n    return -1 if dp[amount] == inf else dp[amount]\n",
            "assert min_coins([1, 3, 4], 6) == 2\nassert min_coins([2, 5], 3) == -1\n",
        ),
        (
            "dp-knapsack01",
            "graphs_dp",
            "python",
            "def knapsack(weights, values, cap):\n    dp = [0] * (cap + 1)\n    for w, v in zip(weights, values):\n        for c in range(cap, w - 1, -1):\n            if dp[c - w] + v > dp[c]:\n                dp[c] = dp[c - w] + v\n    return dp[cap]\n",
            "assert knapsack([2, 3, 4, 5], [3, 4, 5, 6], 5) == 7\n",
        ),
        # 17..21: Z[phi] / Hopf / Bitwise Integer Geometry (4 pass, 1 planted bug at idx 21)
        (
            "geom-zphi-mul",
            "geometry_zphi",
            "python",
            "def zphi_mul(a1, b1, a2, b2):\n    # (a1 + b1*phi)(a2 + b2*phi) using phi^2 = phi + 1\n    return (a1 * a2 + b1 * b2, a1 * b2 + b1 * a2 + b1 * b2)\n",
            "assert zphi_mul(0, 1, 0, 1) == (1, 1)\nassert zphi_mul(1, 1, -1, 2) == (1, 3)\n",
        ),
        (
            "geom-popcount-xnor",
            "geometry_zphi",
            "python",
            "def ternary_popcount_dot(w_pos, w_neg, x_pos, x_neg, width=8):\n    mask = (1 << width) - 1\n    pp = (w_pos & x_pos & mask).bit_count() + (w_neg & x_neg & mask).bit_count()\n    pn = (w_pos & x_neg & mask).bit_count() + (w_neg & x_pos & mask).bit_count()\n    return pp - pn\n",
            "assert ternary_popcount_dot(0b1101, 0b0010, 0b1001, 0b0110, 4) == 2\nassert ternary_popcount_dot(0b1111, 0, 0b1111, 0, 4) == 4\n",
        ),
        (
            "geom-hopf-s3",
            "geometry_zphi",
            "python",
            "def hopf_map(w, x, y, z):\n    return (\n        2.0 * (x * z + w * y),\n        2.0 * (y * z - w * x),\n        w * w + z * z - x * x - y * y,\n    )\n",
            "px, py, pz = hopf_map(0.5, 0.5, 0.5, 0.5)\nassert abs((px*px + py*py + pz*pz) - 1.0) < 1e-12\n",
        ),
        (
            "geom-mod256-lut",
            "geometry_zphi",
            "python",
            "def clamp_i8_mod256(x):\n    v = ((x + 128) & 255) - 128\n    return v\ndef sat_i8(x):\n    return max(-128, min(127, int(x)))\n",
            "assert clamp_i8_mod256(127) == 127 and clamp_i8_mod256(128) == -128\nassert sat_i8(200) == 127 and sat_i8(-200) == -128\n",
        ),
        (
            "bug-zphi-conj",
            "geometry_zphi",
            "python",
            "def zphi_norm(a, b):\n    # Wrong sign on a*b term; true N(a + b*phi) = a^2 + ab - b^2\n    return a * a - a * b - b * b\n",
            "assert zphi_norm(2, 1) == 5\nassert zphi_norm(1, 1) == 1\n",
        ),
        # 22..27: Parsing & Compilers (5 pass, 1 planted bug at idx 27)
        (
            "parse-rpn",
            "parsing",
            "python",
            "def eval_rpn(tokens):\n    st = []\n    for t in tokens:\n        if t in ('+', '-', '*', '/'):\n            b, a = st.pop(), st.pop()\n            if t == '+': st.append(a + b)\n            elif t == '-': st.append(a - b)\n            elif t == '*': st.append(a * b)\n            else: st.append(int(a / b))\n        else:\n            st.append(int(t))\n    return st[0]\n",
            "assert eval_rpn(['2', '1', '+', '3', '*']) == 9\nassert eval_rpn(['4', '13', '5', '/', '+']) == 6\n",
        ),
        (
            "parse-ini",
            "parsing",
            "python",
            "def parse_ini(text):\n    out, sec = {}, 'DEFAULT'\n    for raw in text.splitlines():\n        line = raw.strip()\n        if not line or line[0] in ('#', ';'): continue\n        if line.startswith('[') and line.endswith(']'):\n            sec = line[1:-1].strip()\n            out.setdefault(sec, {})\n        elif '=' in line:\n            k, v = [p.strip() for p in line.split('=', 1)]\n            out.setdefault(sec, {})[k] = v\n    return out\n",
            "cfg = parse_ini('[hopf]\\nmode = 2i\\n[net]\\nport = 8080\\n')\nassert cfg['hopf']['mode'] == '2i' and cfg['net']['port'] == '8080'\n",
        ),
        (
            "parse-json-path",
            "parsing",
            "python",
            "def get_path(obj, path, default=None):\n    cur = obj\n    for part in path.split('.'):\n        if isinstance(cur, dict) and part in cur:\n            cur = cur[part]\n        elif isinstance(cur, list) and part.isdigit() and 0 <= int(part) < len(cur):\n            cur = cur[int(part)]\n        else:\n            return default\n    return cur\n",
            "doc = {'layers': [{'name': 'e8'}, {'name': '2i'}]}\nassert get_path(doc, 'layers.1.name') == '2i'\nassert get_path(doc, 'layers.9.name', 'none') == 'none'\n",
        ),
        (
            "parse-semver",
            "parsing",
            "python",
            "def parse_semver(s):\n    return tuple(int(p) for p in s.lstrip('v').split('.'))\ndef max_semver(versions):\n    return max(versions, key=parse_semver)\n",
            "assert max_semver(['v1.9.2', 'v1.10.0', 'v1.2.9']) == 'v1.10.0'\n",
        ),
        (
            "parse-glob",
            "parsing",
            "python",
            "def glob_match(pat, s):\n    m, n = len(pat), len(s)\n    dp = [[False]*(n+1) for _ in range(m+1)]\n    dp[0][0] = True\n    for i in range(1, m+1):\n        if pat[i-1] == '*': dp[i][0] = dp[i-1][0]\n    for i in range(1, m+1):\n        for j in range(1, n+1):\n            if pat[i-1] == '*':\n                dp[i][j] = dp[i-1][j] or dp[i][j-1]\n            elif pat[i-1] == '?' or pat[i-1] == s[j-1]:\n                dp[i][j] = dp[i-1][j-1]\n    return dp[m][n]\n",
            "assert glob_match('src/*.ts', 'src/uor.ts') is True\nassert glob_match('a?c', 'abbc') is False\n",
        ),
        (
            "bug-cidr",
            "parsing",
            "python",
            "def ip_in_cidr24(ip, net):\n    return ip.split('.')[:2] == net.split('.')[:2]\n",
            "assert ip_in_cidr24('10.0.1.5', '10.0.1.0') is True\nassert ip_in_cidr24('10.0.2.5', '10.0.1.0') is False\n",
        ),
        # 28..31: Node.js WASM / Binary Systems Domain (4 pass)
        (
            "js-uleb128",
            "wasm_binary",
            "node",
            "exports.encodeUleb = (n) => {\n  const out = []; let v = n >>> 0;\n  do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; out.push(b); } while (v);\n  return out;\n};\nexports.decodeUleb = (bytes) => {\n  let v = 0, s = 0;\n  for (const b of bytes) { v |= (b & 0x7f) << s; if (!(b & 0x80)) break; s += 7; }\n  return v >>> 0;\n};\n",
            "const assert = require('node:assert/strict');\nfor (const n of [0, 127, 128, 16384, 53020]) {\n  assert.equal(sol.decodeUleb(sol.encodeUleb(n)), n);\n}\n",
        ),
        (
            "js-sleb128",
            "wasm_binary",
            "node",
            "exports.encodeSleb = (n) => {\n  const out = []; let v = n | 0, more = true;\n  while (more) {\n    let b = v & 0x7f; v >>= 7;\n    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;\n    else b |= 0x80;\n    out.push(b);\n  }\n  return out;\n};\n",
            "const assert = require('node:assert/strict');\nassert.deepEqual(sol.encodeSleb(-1), [0x7f]);\nassert.deepEqual(sol.encodeSleb(53020), [0x9c, 0x9e, 0x03]);\n",
        ),
        (
            "js-ringbuf",
            "wasm_binary",
            "node",
            "exports.RingBuffer = class {\n  constructor(cap) { this.buf = new Int32Array(cap); this.cap = cap; this.head = 0; this.len = 0; }\n  push(x) { this.buf[(this.head + this.len) % this.cap] = x; if (this.len < this.cap) this.len++; else this.head = (this.head + 1) % this.cap; }\n  toArray() { const o = []; for (let i = 0; i < this.len; i++) o.push(this.buf[(this.head + i) % this.cap]); return o; }\n};\n",
            "const assert = require('node:assert/strict');\nconst rb = new sol.RingBuffer(3); [1, 2, 3, 4, 5].forEach((x) => rb.push(x));\nassert.deepEqual(rb.toArray(), [3, 4, 5]);\n",
        ),
        (
            "js-crc32",
            "wasm_binary",
            "node",
            "exports.crc32 = (bytes) => {\n  let crc = 0xffffffff;\n  for (const b of bytes) {\n    crc ^= b;\n    for (let k = 0; k < 8; k++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);\n  }\n  return (crc ^ 0xffffffff) >>> 0;\n};\n",
            "const assert = require('node:assert/strict');\nassert.equal(sol.crc32(Buffer.from('123456789')), 0xcbf43926);\n",
        ),
    ]
    suite: list[dict[str, Any]] = []
    for i in range(max(1, task_count)):
        name, domain, lang, cand, tests = templates[i % len(templates)]
        suite.append(
            {
                "task_id": f"{name}-{i:03d}",
                "domain": domain,
                "language": lang,
                "candidate_code": cand,
                "test_code": tests,
            }
        )
    return suite


def run_rlvr_benchmark(
    task_count: int = 32,
    workers: int = 4,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    suite = build_rlvr_benchmark_suite(task_count=task_count)
    report = grade_rlvr_batch(suite, workers=workers, timeout_sec=timeout_sec)
    domain_stats: dict[str, dict[str, int]] = {}
    for task, res in zip(suite, report["results"]):
        dom = str(task.get("domain", "general"))
        entry = domain_stats.setdefault(dom, {"total": 0, "passed": 0})
        entry["total"] += 1
        if res["passed"]:
            entry["passed"] += 1
    summary = {k: v for k, v in report.items() if k != "results"}
    summary["domains"] = domain_stats
    return summary


def canonical_fixture() -> bytes:
    return encode_uord_packet(
        vocab_size=32000,
        top_k=3,
        flags=0,
        tokens=[
            {
                "tokenId": 42,
                "candidates": [
                    {"id": 100, "q88LogProb": float_logprob_to_q88(-0.25)},
                    {"id": 200, "q88LogProb": float_logprob_to_q88(-1.5)},
                    {"id": 300, "q88LogProb": float_logprob_to_q88(-4.125)},
                ],
            },
            {
                "tokenId": 999,
                "candidates": [
                    {"id": 5, "q88LogProb": float_logprob_to_q88(-0.125)},
                    {"id": 77, "q88LogProb": float_logprob_to_q88(-2.75)},
                    {"id": 1234, "q88LogProb": float_logprob_to_q88(-6.5)},
                ],
            },
        ],
    )


def run_self_test() -> None:
    pkt = canonical_fixture()
    dec = decode_uord_packet(pkt)
    assert dec["numTokens"] == 2
    assert dec["topK"] == 3
    assert dec["tokens"][0]["tokenId"] == 42
    assert dec["tokens"][0]["candidates"][0]["q88LogProb"] == -64

    tampered = bytearray(pkt)
    tampered[26] ^= 0x01
    try:
        decode_uord_packet(bytes(tampered))
        raise AssertionError("Expected SHA-256 tamper error")
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc)

    # Streaming corpus chunking + deterministic UORD shard manifest verification
    with tempfile.TemporaryDirectory(prefix="uord_shards_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        corpus_path = tmp / "corpus.jsonl"
        lines = []
        for i in range(5):
            lines.append(
                json.dumps(
                    {
                        "tokenId": 100 + i,
                        "candidates": [
                            {"id": 10 + i, "logProb": -0.25},
                            {"id": 20 + i, "logProb": -1.5},
                            {"id": 30 + i, "logProb": -3.75},
                        ],
                    }
                )
            )
        corpus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_a = tmp / "shards_a"
        out_b = tmp / "shards_b"
        m_a = export_uord_shards(
            iter_corpus_records(corpus_path, top_k=3),
            out_a,
            vocab_size=32000,
            top_k=3,
            tokens_per_shard=2,
        )
        m_b = export_uord_shards(
            iter_corpus_records(corpus_path, top_k=3),
            out_b,
            vocab_size=32000,
            top_k=3,
            tokens_per_shard=2,
        )
        assert m_a["shardCount"] == 3
        assert m_a["totalTokens"] == 5
        assert m_a["manifestSha256"] == m_b["manifestSha256"]

        verified = verify_uord_shard_manifest(out_a / "manifest.uord.json")
        assert verified["valid"] is True and verified["totalTokens"] == 5

        # Planted 1-byte tamper in shard-000001.uord must fail verification
        shard1 = out_a / "shard-000001.uord"
        bad = bytearray(shard1.read_bytes())
        bad[25] ^= 0x01
        shard1.write_bytes(bytes(bad))
        try:
            verify_uord_shard_manifest(out_a / "manifest.uord.json")
            raise AssertionError("Expected shard tamper error")
        except ValueError:
            pass

    r_pass = grade_rlvr_task(
        "add-ok",
        "def add(a, b):\n    return a + b\n",
        "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n",
    )
    assert r_pass["passed"] is True and r_pass["reward"] == 1.0

    r_fail = grade_rlvr_task(
        "add-bug",
        "def add(a, b):\n    return a - b\n",
        "assert add(2, 3) == 5\n",
    )
    assert r_fail["passed"] is False and r_fail["reward"] == 0.0

    # Multi-process RLVR grading benchmark (both 6-task smoke & 32-task multi-domain)
    bench = run_rlvr_benchmark(task_count=6, workers=2)
    assert bench["task_count"] == 6
    assert bench["passed_count"] == 5
    assert bench["failed_count"] == 1
    assert bench["tasks_per_sec"] > 0

    bench32 = run_rlvr_benchmark(task_count=32, workers=4)
    assert bench32["task_count"] == 32
    assert bench32["passed_count"] == 28
    assert bench32["failed_count"] == 4
    assert len(bench32["domains"]) >= 5

    # Deterministic coding-corpus packager & SHA-256 deduplication check
    with tempfile.TemporaryDirectory(prefix="uor_code_corpus_") as cdir:
        croot = pathlib.Path(cdir)
        src_tree = croot / "repo"
        (src_tree / "sub").mkdir(parents=True)
        (src_tree / "node_modules").mkdir()
        (src_tree / "a.ts").write_text("export const x = 1;\n", encoding="utf-8")
        (src_tree / "dup.py").write_text("export const x = 1;\n", encoding="utf-8")  # duplicate hash
        (src_tree / "sub" / "b.rs").write_text("fn main() {}\n", encoding="utf-8")
        (src_tree / "node_modules" / "skip.ts").write_text("ignored();\n", encoding="utf-8")
        out_p1 = croot / "packed1"
        out_p2 = croot / "packed2"
        cm1 = pack_coding_corpus(src_tree, out_p1)
        cm2 = pack_coding_corpus(src_tree, out_p2)
        assert cm1["uniqueFiles"] == 2
        assert cm1["deduplicatedFiles"] == 1
        assert cm1["corpusSha256"] == cm2["corpusSha256"]

    # End-to-end teacher logprobs -> UORD shard exporter against localhost mock OpenAI API
    comp_records = parse_openai_logprobs_response(
        {
            "choices": [
                {
                    "logprobs": {
                        "tokens": ["def", " add"],
                        "token_logprobs": [-0.125, -0.25],
                        "top_logprobs": [
                            {"def": -0.125, "class": -2.5},
                            {" add": -0.25, " sub": -1.75},
                        ],
                    }
                }
            ]
        },
        top_k=3,
        vocab_size=32000,
    )
    assert len(comp_records) == 2 and len(comp_records[0]["candidates"]) == 3

    class _MockOpenAiHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            body = {
                "choices": [
                    {
                        "logprobs": {
                            "content": [
                                {
                                    "token": "return",
                                    "logprob": -0.125,
                                    "top_logprobs": [
                                        {"token": "return", "logprob": -0.125},
                                        {"token": "yield", "logprob": -2.25},
                                        {"token": "pass", "logprob": -4.0},
                                    ],
                                },
                                {
                                    "token": " x",
                                    "logprob": -0.5,
                                    "top_logprobs": [
                                        {"token": " x", "logprob": -0.5},
                                        {"token": " 0", "logprob": -1.5},
                                    ],
                                },
                            ]
                        }
                    }
                ]
            }
            raw = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAiHandler)
    port = server.server_address[1]
    thr = threading.Thread(target=server.serve_forever, daemon=True)
    thr.start()
    try:
        with tempfile.TemporaryDirectory(prefix="uor_teacher_uord_") as tdir:
            tp = pathlib.Path(tdir)
            in_jsonl = tp / "prompts.jsonl"
            in_jsonl.write_text(
                json.dumps({"text": "def add(a, b):"}) + "\n" + json.dumps({"prompt": "return a + b"}) + "\n",
                encoding="utf-8",
            )
            shard_out = tp / "teacher_shards"
            res = export_teacher_logprobs_uord(
                in_jsonl,
                shard_out,
                endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
                model="mock-teacher",
                top_k=3,
                vocab_size=32000,
                tokens_per_shard=3,
            )
            assert res["exportedRecords"] == 2
            assert res["totalTokens"] == 4
            assert res["shardCount"] == 2
            verified_t = verify_uord_shard_manifest(shard_out / "manifest.uord.json")
            assert verified_t["valid"] is True and verified_t["totalTokens"] == 4
    finally:
        server.shutdown()
        server.server_close()

    print(
        f"LANE2_PYTHON_SELFTEST_OK sha256={dec['sha256Hex'][:16]} "
        f"shards=3 rlvr_tps={bench32['tasks_per_sec']} domains={len(bench32['domains'])}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="UOR-R4 Lane 2 distillation & RLVR utility")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--emit-fixture-hex", action="store_true")
    ap.add_argument("--verify-uord", type=str)
    ap.add_argument("--chunk-corpus", nargs=2, metavar=("CORPUS_JSONL", "OUT_DIR"))
    ap.add_argument("--pack-coding-corpus", nargs=2, metavar=("ROOT_DIR", "OUT_DIR"))
    ap.add_argument("--export-teacher-uord", nargs=2, metavar=("CORPUS_JSONL", "OUT_DIR"))
    ap.add_argument("--endpoint", type=str, default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", type=str, default="qwen2.5-coder-32b")
    ap.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    ap.add_argument("--tokenizer", type=str)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=2048)
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--tokens-per-shard", type=int, default=4096)
    ap.add_argument("--flags", type=int, default=0)
    ap.add_argument("--verify-manifest", type=str)
    ap.add_argument("--grade-rlvr", nargs=2, metavar=("TASKS_JSONL", "OUT_JSONL"))
    ap.add_argument("--bench-rlvr", action="store_true")
    ap.add_argument("--tasks", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=5.0)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.emit_fixture_hex:
        print(canonical_fixture().hex())
    elif args.verify_uord:
        raw = pathlib.Path(args.verify_uord).read_bytes()
        dec = decode_uord_packet(raw)
        print(json.dumps({k: v for k, v in dec.items() if k != "tokens"}))
    elif args.pack_coding_corpus:
        root_dir, out_dir = pathlib.Path(args.pack_coding_corpus[0]), pathlib.Path(args.pack_coding_corpus[1])
        manifest = pack_coding_corpus(root_dir, out_dir, max_chars=args.max_chars)
        print(json.dumps(manifest))
    elif args.export_teacher_uord:
        in_path, out_dir = (
            pathlib.Path(args.export_teacher_uord[0]),
            pathlib.Path(args.export_teacher_uord[1]),
        )
        manifest = export_teacher_logprobs_uord(
            in_path,
            out_dir,
            endpoint=args.endpoint,
            model=args.model,
            top_k=args.top_k,
            vocab_size=args.vocab_size,
            tokens_per_shard=args.tokens_per_shard,
            flags=args.flags,
            api_key=os.environ.get(args.api_key_env) or None,
            tokenizer_path=pathlib.Path(args.tokenizer) if args.tokenizer else None,
            max_records=args.max_records,
        )
        print(json.dumps(manifest))
    elif args.chunk_corpus:
        in_path, out_dir = pathlib.Path(args.chunk_corpus[0]), pathlib.Path(args.chunk_corpus[1])
        manifest = export_uord_shards(
            iter_corpus_records(in_path, top_k=args.top_k),
            out_dir,
            vocab_size=args.vocab_size,
            top_k=args.top_k,
            tokens_per_shard=args.tokens_per_shard,
            flags=args.flags,
        )
        print(json.dumps(manifest))
    elif args.verify_manifest:
        res = verify_uord_shard_manifest(pathlib.Path(args.verify_manifest))
        print(json.dumps(res))
    elif args.grade_rlvr:
        in_path, out_path = pathlib.Path(args.grade_rlvr[0]), pathlib.Path(args.grade_rlvr[1])
        tasks = [
            json.loads(line)
            for line in in_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report = grade_rlvr_batch(tasks, workers=args.workers, timeout_sec=args.timeout)
        out_path.write_text(
            "\n".join(json.dumps(r) for r in report["results"]) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({k: v for k, v in report.items() if k != "results"}))
    elif args.bench_rlvr:
        report = run_rlvr_benchmark(
            task_count=args.tasks,
            workers=args.workers,
            timeout_sec=args.timeout,
        )
        print(json.dumps(report))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
