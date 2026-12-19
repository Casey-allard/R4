#!/usr/bin/env python3
"""Generate & compiler-verify the P4-C 120-task multi-language RLVR suite.

Splits strictly into:
  - 90 train tasks (360 rollouts, G=4) -> --out-train-jsonl
  - 30 held-out test tasks (10 py, 10 rs, 10 js) -> --out-test-jsonl

Every candidate is executed via real `python3`, `rustc --edition 2021`, or `node`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tasks_p4c import all_tasks  # noqa: E402


def load_lane2_grader(repo_root: pathlib.Path):
    mod_path = repo_root / "scripts" / "lane2" / "distill_and_rlvr.py"
    spec = importlib.util.spec_from_file_location("lane2_distill_and_rlvr", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.grade_rlvr_task


def grade_rustc(task_id: str, cand: str, test_code: str, timeout_sec: float = 10.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    rustc_bin = shutil.which("rustc")
    if not rustc_bin:
        return {"task_id": task_id, "language": "rustc", "passed": False, "reward": 0.0, "error": "rustc missing"}
    with tempfile.TemporaryDirectory(prefix="uor_p4c_rs_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        src = tmp / "main.rs"
        exe = tmp / "test_bin"
        src.write_text(f"{cand}\n\n{test_code}\n", encoding="utf-8")
        try:
            c = subprocess.run([rustc_bin, "--edition", "2021", str(src), "-o", str(exe)],
                               cwd=str(tmp), capture_output=True, text=True, timeout=timeout_sec)
            if c.returncode != 0:
                passed, err = False, (c.stderr or c.stdout).strip()[:400]
            else:
                r = subprocess.run([str(exe)], cwd=str(tmp), capture_output=True, text=True, timeout=timeout_sec)
                passed, err = (r.returncode == 0), ((r.stderr or r.stdout).strip()[:400] if r.returncode != 0 else "")
        except subprocess.TimeoutExpired:
            passed, err = False, "timeout"
    return {
        "task_id": task_id,
        "language": "rustc",
        "passed": passed,
        "reward": 1.0 if passed else 0.0,
        "error": err,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def make_encoder(tok_path: pathlib.Path):
    try:
        from tokenizers import Tokenizer  # type: ignore
        tk = Tokenizer.from_file(str(tok_path))
        vocab = tk.get_vocab()
        bos_id = vocab.get("<|bos|>", 0)
        eos_id = vocab.get("<|eos|>", 1)
        return (lambda s: tk.encode(s).ids), bos_id, eos_id, "hf-tokenizers"
    except Exception:
        # Pure-Python exact fallback matching P3-C run_rlvr_bench.py
        p3c = HERE.parent / "p3c-mtp-rlvr" / "run_rlvr_bench.py"
        spec = importlib.util.spec_from_file_location("p3c_rlvr", str(p3c))
        if spec is None or spec.loader is None:
            raise RuntimeError("Neither `tokenizers` nor p3c HfByteLevelBpeEncoder available")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        enc = mod.HfByteLevelBpeEncoder(tok_path)
        bos_id = enc.vocab.get("<|bos|>", 0)
        eos_id = enc.vocab.get("<|eos|>", 1)
        return enc.encode, bos_id, eos_id, "py-bpe-fallback"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-train-jsonl", required=True)
    ap.add_argument("--out-test-jsonl", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tasks = all_tasks()
    train_tasks = [t for t in tasks if t["split"] == "train"]
    test_tasks = [t for t in tasks if t["split"] == "test"]
    assert len(train_tasks) == 90 and len(test_tasks) == 30, f"got {len(train_tasks)} train / {len(test_tasks)} test"
    assert not ({t["task_id"] for t in train_tasks} & {t["task_id"] for t in test_tasks})
    assert not ({t["prompt"] for t in train_tasks} & {t["prompt"] for t in test_tasks})

    grade_py_js = load_lane2_grader(pathlib.Path(args.repo_root))
    encode_fn, bos_id, eos_id, enc_kind = make_encoder(pathlib.Path(args.tokenizer))
    print(f"[P4C-SUITE] Loaded {len(tasks)} tasks ({len(train_tasks)} train / {len(test_tasks)} test) | encoder={enc_kind} bos={bos_id} eos={eos_id}")

    def grade_one(task: dict[str, Any], ci: int, cand: str) -> tuple[str, int, dict[str, Any]]:
        tid = f"{task['task_id']}_c{ci}"
        if task["language"] == "rustc":
            res = grade_rustc(tid, cand, task["test_code"])
        else:
            res = grade_py_js(tid, cand, task["test_code"], 5.0, task["language"])
        return task["task_id"], ci, res

    jobs: list[tuple[dict[str, Any], int, str]] = []
    for t in tasks:
        for ci, c in enumerate(t["candidates"]):
            jobs.append((t, ci, c))

    results: dict[tuple[str, int], dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(grade_one, t, ci, c) for t, ci, c in jobs]
        for fut in concurrent.futures.as_completed(futs):
            tid, ci, res = fut.result()
            results[(tid, ci)] = res

    train_rows: list[dict[str, Any]] = []
    lang_stats: dict[str, list[int]] = {}
    bad_tasks: list[str] = []
    for gid, t in enumerate(train_tasks):
        tid = t["task_id"]
        lang = t["language"]
        # Use direct code-completion prompt prefix aligned with real corpus32k code files
        prompt_text = t["prompt"] + "\n"
        prompt_ids = [bos_id] + encode_fn(prompt_text)
        p_cnt = 0
        for ci, cand in enumerate(t["candidates"]):
            res = results[(tid, ci)]
            # Completion is full body after prompt header (keep complete valid code when identical prefix)
            comp_text = cand[len(t["prompt"]):] if cand.startswith(t["prompt"]) else cand
            if comp_text.startswith("\n"):
                comp_text = comp_text[1:]
            comp_ids = encode_fn(comp_text) + [eos_id]
            tokens = prompt_ids + comp_ids
            st = lang_stats.setdefault(lang, [0, 0])
            if res["passed"]:
                p_cnt += 1
                st[0] += 1
            st[1] += 1
            train_rows.append({
                "task_id": res["task_id"],
                "language": lang,
                "tokens": tokens,
                "prompt_len": len(prompt_ids),
                "reward": float(res["reward"]),
                "group_id": gid,
                "passed": bool(res["passed"]),
            })
        if p_cnt == 0 or p_cnt == len(t["candidates"]):
            bad_tasks.append(f"{tid}(pass={p_cnt}/{len(t['candidates'])})")

    # Verify held-out reference candidates all behave cleanly (2 pass, 2 fail)
    test_rows: list[dict[str, Any]] = []
    for t in test_tasks:
        tid = t["task_id"]
        p_cnt = sum(1 for ci in range(len(t["candidates"])) if results[(tid, ci)]["passed"])
        if p_cnt == 0 or p_cnt == len(t["candidates"]):
            bad_tasks.append(f"TEST:{tid}(pass={p_cnt}/{len(t['candidates'])})")
        test_rows.append({
            "task_id": tid,
            "language": t["language"],
            "prompt": t["prompt"],
            "test_code": t["test_code"],
            "ref_pass": t["candidates"][0],
            "ref_fail": t["candidates"][2],
            "ref_pass_count": p_cnt,
        })

    if bad_tasks:
        print(f"[P4C-SUITE] ERROR: degenerate tasks (need mixed pass/fail): {bad_tasks}")
        for bt in bad_tasks[:10]:
            tid = bt.split("(")[0].replace("TEST:", "")
            for ci in range(4):
                print(f"  {tid}_c{ci}: {results[(tid, ci)]}")
        return 1

    out_train = pathlib.Path(args.out_train_jsonl)
    out_train.parent.mkdir(parents=True, exist_ok=True)
    with out_train.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")

    out_test = pathlib.Path(args.out_test_jsonl)
    out_test.parent.mkdir(parents=True, exist_ok=True)
    with out_test.open("w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r) + "\n")

    tot_pass = sum(1 for r in train_rows if r["passed"])
    max_len = max(len(r["tokens"]) for r in train_rows)
    print(f"[P4C-SUITE] VERIFIED 120/120 tasks (90 train = {len(train_rows)} rollouts, {tot_pass} pass / {len(train_rows)-tot_pass} fail; 30 held-out test) | max_tokens={max_len} | {time.perf_counter()-t0:.1f}s")
    for lang, (p, n) in sorted(lang_stats.items()):
        print(f"  train lang={lang:6s}: {p}/{n} pass, {n-p}/{n} fail")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
