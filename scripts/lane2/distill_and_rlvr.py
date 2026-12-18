#!/usr/bin/env python3
"""
Lane 2 Pipeline: `UORD` v1 Binary Teacher Distillation Packets & Self-Healing RLVR Grader.
Pure Python stdlib (no third-party packages required) — byte-exact with `src/engine/uorDistillSchema.ts`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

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
    print(f"LANE2_PYTHON_SELFTEST_OK sha256={dec['sha256Hex'][:16]} bytes={len(pkt)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="UOR-R4 Lane 2 distillation & RLVR utility")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--emit-fixture-hex", action="store_true")
    ap.add_argument("--verify-uord", type=str)
    ap.add_argument("--grade-rlvr", nargs=2, metavar=("TASKS_JSONL", "OUT_JSONL"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.emit_fixture_hex:
        print(canonical_fixture().hex())
    elif args.verify_uord:
        raw = pathlib.Path(args.verify_uord).read_bytes()
        dec = decode_uord_packet(raw)
        print(json.dumps({k: v for k, v in dec.items() if k != "tokens"}))
    elif args.grade_rlvr:
        in_path, out_path = pathlib.Path(args.grade_rlvr[0]), pathlib.Path(args.grade_rlvr[1])
        rows = []
        for line in in_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append(
                grade_rlvr_task(item["task_id"], item["candidate_code"], item["test_code"])
            )
        out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
