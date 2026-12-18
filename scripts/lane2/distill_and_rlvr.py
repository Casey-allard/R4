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
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import time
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


def grade_rlvr_task(
    task_id: str,
    candidate_code: str,
    test_code: str,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="uor_rlvr_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "solution.py").write_text(candidate_code, encoding="utf-8")
        harness = f"from solution import *\n\n{test_code}\n"
        (tmp / "test_runner.py").write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(tmp / "test_runner.py")],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            passed = proc.returncode == 0
            err_msg = proc.stderr.strip()[:500] if not passed else ""
        except subprocess.TimeoutExpired:
            passed = False
            err_msg = f"timeout after {timeout_sec}s"
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "task_id": task_id,
        "passed": passed,
        "reward": 1.0 if passed else 0.0,
        "error": err_msg,
        "elapsed_ms": elapsed_ms,
    }


def _grade_rlvr_task_tuple(
    item: tuple[int, str, str, str, float],
) -> tuple[int, dict[str, Any]]:
    idx, task_id, candidate_code, test_code, timeout_sec = item
    return idx, grade_rlvr_task(task_id, candidate_code, test_code, timeout_sec)


def grade_rlvr_batch(
    tasks: list[dict[str, Any]],
    workers: int = 4,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    effective_workers = max(1, min(workers, max(1, len(tasks))))
    t0 = time.perf_counter()
    ordered_results: list[dict[str, Any] | None] = [None] * len(tasks)
    work_items = [
        (i, item["task_id"], item["candidate_code"], item["test_code"], timeout_sec)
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


def build_rlvr_benchmark_suite(task_count: int = 12) -> list[dict[str, Any]]:
    templates = [
        (
            "fib",
            "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
            "assert [fib(i) for i in range(7)] == [0, 1, 1, 2, 3, 5, 8]\n",
        ),
        (
            "bsearch",
            "def bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
            "assert bsearch([1, 3, 5, 7, 9], 7) == 3\nassert bsearch([1, 3, 5], 2) == -1\n",
        ),
        (
            "rle",
            "def rle(s):\n    if not s:\n        return []\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append((cur, cnt))\n            cur, cnt = ch, 1\n    out.append((cur, cnt))\n    return out\n",
            "assert rle('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle('') == []\n",
        ),
        (
            "parens-bug",
            "def balanced(s):\n    return len(s) % 2 == 0\n",
            "assert balanced('(())') is True\nassert balanced(')(') is False\n",
        ),
        (
            "gcd",
            "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n",
            "assert gcd(54, 24) == 6\nassert gcd(17, 5) == 1\n",
        ),
        (
            "transpose",
            "def transpose(m):\n    return [list(row) for row in zip(*m)] if m else []\n",
            "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n",
        ),
    ]
    suite: list[dict[str, Any]] = []
    for i in range(max(1, task_count)):
        name, cand, tests = templates[i % len(templates)]
        suite.append(
            {
                "task_id": f"{name}-{i:03d}",
                "candidate_code": cand,
                "test_code": tests,
            }
        )
    return suite


def run_rlvr_benchmark(
    task_count: int = 12,
    workers: int = 4,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    suite = build_rlvr_benchmark_suite(task_count=task_count)
    report = grade_rlvr_batch(suite, workers=workers, timeout_sec=timeout_sec)
    return {k: v for k, v in report.items() if k != "results"}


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

    # Multi-process RLVR grading benchmark
    bench = run_rlvr_benchmark(task_count=6, workers=2)
    assert bench["task_count"] == 6
    assert bench["passed_count"] == 5
    assert bench["failed_count"] == 1
    assert bench["tasks_per_sec"] > 0

    print(
        f"LANE2_PYTHON_SELFTEST_OK sha256={dec['sha256Hex'][:16]} "
        f"shards=3 rlvr_tps={bench['tasks_per_sec']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="UOR-R4 Lane 2 distillation & RLVR utility")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--emit-fixture-hex", action="store_true")
    ap.add_argument("--verify-uord", type=str)
    ap.add_argument("--chunk-corpus", nargs=2, metavar=("CORPUS_JSONL", "OUT_DIR"))
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--tokens-per-shard", type=int, default=4096)
    ap.add_argument("--flags", type=int, default=0)
    ap.add_argument("--verify-manifest", type=str)
    ap.add_argument("--grade-rlvr", nargs=2, metavar=("TASKS_JSONL", "OUT_JSONL"))
    ap.add_argument("--bench-rlvr", action="store_true")
    ap.add_argument("--tasks", type=int, default=12)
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
