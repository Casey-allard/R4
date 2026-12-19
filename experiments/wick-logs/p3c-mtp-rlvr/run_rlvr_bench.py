#!/usr/bin/env python3
"""Proof 3 RLVR Multi-Language Compiler-Verified Benchmark & Rollout Generator.

Grades 48 rollouts across 12 tasks (G = 4 per task; 4 Python, 4 Node.js, 4 Rust)
using `scripts/lane2/distill_and_rlvr.py::grade_rlvr_task` for Python/Node and
live `rustc --edition 2021` compilation + execution for Rust, then tokenizes
each rollout with `data/tokenizer.json` into `rlvr_rollouts.jsonl`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import shutil
import subprocess
import tempfile
import time
from typing import Any


def load_lane2_grader(repo_root: pathlib.Path):
    mod_path = repo_root / "scripts" / "lane2" / "distill_and_rlvr.py"
    spec = importlib.util.spec_from_file_location("lane2_distill_and_rlvr", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.grade_rlvr_task


def grade_rustc_task(
    task_id: str,
    candidate_code: str,
    test_code: str,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rustc_bin = shutil.which("rustc")
    if not rustc_bin:
        return {
            "task_id": task_id,
            "language": "rustc",
            "passed": False,
            "reward": 0.0,
            "error": "rustc binary not found on PATH",
            "elapsed_ms": 0.0,
        }
    with tempfile.TemporaryDirectory(prefix="uor_rlvr_rs_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        src = tmp / "main.rs"
        exe = tmp / "test_bin"
        src.write_text(f"{candidate_code}\n\n{test_code}\n", encoding="utf-8")
        try:
            comp = subprocess.run(
                [rustc_bin, "--edition", "2021", str(src), "-o", str(exe)],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if comp.returncode != 0:
                passed = False
                err_msg = (comp.stderr or comp.stdout).strip()[:500]
            else:
                run = subprocess.run(
                    [str(exe)],
                    cwd=str(tmp),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                passed = run.returncode == 0
                err_msg = (run.stderr or run.stdout).strip()[:500] if not passed else ""
        except subprocess.TimeoutExpired:
            passed = False
            err_msg = f"timeout after {timeout_sec}s"
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "task_id": task_id,
        "language": "rustc",
        "passed": passed,
        "reward": 1.0 if passed else 0.0,
        "error": err_msg,
        "elapsed_ms": elapsed_ms,
    }


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class HfByteLevelBpeEncoder:
    """Minimal exact GPT-2 byte-level BPE encoder over `data/tokenizer.json`."""

    def __init__(self, tok_json_path: pathlib.Path) -> None:
        raw = json.loads(tok_json_path.read_text(encoding="utf-8"))
        model = raw["model"]
        self.vocab: dict[str, int] = dict(model["vocab"])
        merges_raw = model.get("merges", [])
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for idx, m in enumerate(merges_raw):
            pair = tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m)
            if len(pair) == 2:
                self.bpe_ranks[(pair[0], pair[1])] = idx
        self.byte_enc = _bytes_to_unicode()
        self.unk_id = self.vocab.get("<|unk|>", 2)
        self.cache: dict[str, list[str]] = {}

    def _bpe(self, token: str) -> list[str]:
        if token in self.cache:
            return self.cache[token]
        word = list(token)
        if len(word) <= 1:
            self.cache[token] = word
            return word
        while True:
            best_pair = None
            best_rank = 10**9
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        encoded_chars = "".join(self.byte_enc[b] for b in text.encode("utf-8"))
        # Apply byte-level BPE over regex-free chunks (split whitespace/lines cleanly so vocab lookup stays fast & exact)
        ids: list[int] = []
        buf: list[str] = []
        for ch in encoded_chars:
            # Byte-level GPT-2 space marker 'Ġ' (0x20) and newline 'Ċ' (0x0A) start new words cleanly
            if ch in ("Ġ", "Ċ") and buf:
                for sub in self._bpe("".join(buf)):
                    ids.append(self.vocab.get(sub, self.unk_id))
                buf = [ch]
            else:
                buf.append(ch)
        if buf:
            for sub in self._bpe("".join(buf)):
                ids.append(self.vocab.get(sub, self.unk_id))
        return ids


TASKS: list[dict[str, Any]] = [
    # --- 4 Python Tasks ---
    {
        "task_id": "py_fib",
        "language": "python",
        "prompt": "Write Python function `fib(n)` returning the n-th Fibonacci number.",
        "test_code": "assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]",
        "candidates": [
            "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
            "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
            "def fib(n):\n    a, b = 1, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
            "def fib(n):\n    return 0 if n <= 0 else fib(n - 1) + fib(n - 2)\n",
        ],
    },
    {
        "task_id": "py_binsearch",
        "language": "python",
        "prompt": "Write Python `bsearch(arr, target)` returning index or -1.",
        "test_code": "assert bsearch([1,3,5,7,9], 9) == 4 and bsearch([1,3,5], 2) == -1 and bsearch([], 1) == -1",
        "candidates": [
            "def bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
            "def bsearch(arr, target):\n    for i, v in enumerate(arr):\n        if v == target:\n            return i\n    return -1\n",
            "def bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
            "def bsearch(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] <= target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n",
        ],
    },
    {
        "task_id": "py_is_prime",
        "language": "python",
        "prompt": "Write Python `is_prime(n)` returning True iff n is prime.",
        "test_code": "assert [x for x in range(15) if is_prime(x)] == [2, 3, 5, 7, 11, 13]",
        "candidates": [
            "def is_prime(n):\n    if n < 2:\n        return False\n    d = 2\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 1\n    return True\n",
            "def is_prime(n):\n    return n > 1 and all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))\n",
            "def is_prime(n):\n    if n < 2:\n        return True\n    return all(n % d != 0 for d in range(2, n))\n",
            "def is_prime(n):\n    if n < 2:\n        return False\n    d = 2\n    while d * d < n:\n        if n % d == 0:\n            return False\n        d += 1\n    return True\n",
        ],
    },
    {
        "task_id": "py_rle",
        "language": "python",
        "prompt": "Write Python `rle(s)` encoding consecutive equal chars as `(ch, count)` tuples.",
        "test_code": "assert rle('aaabbc') == [('a',3),('b',2),('c',1)] and rle('aba') == [('a',1),('b',1),('a',1)] and rle('') == []",
        "candidates": [
            "def rle(s):\n    out = []\n    for ch in s:\n        if out and out[-1][0] == ch:\n            out[-1] = (ch, out[-1][1] + 1)\n        else:\n            out.append((ch, 1))\n    return out\n",
            "def rle(s):\n    if not s:\n        return []\n    res, cur, cnt = [], s[0], 0\n    for ch in s:\n        if ch == cur:\n            cnt += 1\n        else:\n            res.append((cur, cnt))\n            cur, cnt = ch, 1\n    res.append((cur, cnt))\n    return res\n",
            "def rle(s):\n    out = []\n    for ch in s:\n        if out and out[-1][0] == ch:\n            out[-1] = (ch, out[-1][1] + 1)\n        else:\n            out.append((ch, 0))\n    return out\n",
            "def rle(s):\n    counts = {}\n    for ch in s:\n        counts[ch] = counts.get(ch, 0) + 1\n    return list(counts.items())\n",
        ],
    },
    # --- 4 Node.js Tasks ---
    {
        "task_id": "js_gcd",
        "language": "node",
        "prompt": "Write Node.js `gcd(a, b)` returning greatest common divisor.",
        "test_code": "if (sol.gcd(48, 18) !== 6 || sol.gcd(7, 5) !== 1 || sol.gcd(0, 9) !== 9) process.exit(1);",
        "candidates": [
            "exports.gcd = function gcd(a, b) { a = Math.abs(a); b = Math.abs(b); while (b !== 0) { const t = a % b; a = b; b = t; } return a; };\n",
            "exports.gcd = (a, b) => b === 0 ? Math.abs(a) : exports.gcd(b, a % b);\n",
            "exports.gcd = function gcd(a, b) { return a === 0 ? b : a % b; };\n",
            "exports.gcd = function gcd(a, b) { while (a !== b) { if (a > b) a -= b; else b -= a; } return a; };\n",
        ],
    },
    {
        "task_id": "js_flatten",
        "language": "node",
        "prompt": "Write Node.js `flat1(arr)` flattening one level of nested arrays.",
        "test_code": "const r = sol.flat1([[1,2],[],[3,[4]]]); if (JSON.stringify(r) !== '[1,2,3,[4]]') process.exit(1);",
        "candidates": [
            "exports.flat1 = (arr) => [].concat(...arr);\n",
            "exports.flat1 = (arr) => { const o = []; for (const x of arr) o.push(...x); return o; };\n",
            "exports.flat1 = (arr) => arr.flat(Infinity);\n",
            "exports.flat1 = (arr) => arr.slice(1);\n",
        ],
    },
    {
        "task_id": "js_anagram",
        "language": "node",
        "prompt": "Write Node.js `isAnagram(a, b)` ignoring spaces and case.",
        "test_code": "if (!sol.isAnagram('Listen', 'Silent') || sol.isAnagram('abc', 'abd') || !sol.isAnagram('a b', 'ba')) process.exit(1);",
        "candidates": [
            "const norm = s => s.toLowerCase().replace(/\\s+/g, '').split('').sort().join('');\nexports.isAnagram = (a, b) => norm(a) === norm(b);\n",
            "exports.isAnagram = (a, b) => {\n  const f = s => [...s.toLowerCase()].filter(c => c !== ' ').sort().join('');\n  return f(a) === f(b);\n};\n",
            "exports.isAnagram = (a, b) => a.length === b.length;\n",
            "exports.isAnagram = (a, b) => a.split('').sort().join('') === b.split('').sort().join('');\n",
        ],
    },
    {
        "task_id": "js_balanced_parens",
        "language": "node",
        "prompt": "Write Node.js `balanced(s)` validating `()[]{}` brackets.",
        "test_code": "if (!sol.balanced('([]{})') || sol.balanced('([)]') || sol.balanced('(') || !sol.balanced('')) process.exit(1);",
        "candidates": [
            "exports.balanced = (s) => {\n  const st = [], m = {')':'(', ']':'[', '}':'{'};\n  for (const c of s) {\n    if ('([{'.includes(c)) st.push(c);\n    else if (m[c]) { if (st.pop() !== m[c]) return false; }\n  }\n  return st.length === 0;\n};\n",
            "exports.balanced = (s) => {\n  const st = [], pair = {'(':')', '[':']', '{':'}'};\n  for (const c of s) {\n    if (pair[c]) st.push(pair[c]);\n    else if (c === ')' || c === ']' || c === '}') { if (st.pop() !== c) return false; }\n  }\n  return !st.length;\n};\n",
            "exports.balanced = (s) => s.split('(').length === s.split(')').length;\n",
            "exports.balanced = (s) => { let d = 0; for (const c of s) { if (c === '(') d++; else if (c === ')') d--; } return d === 0; };\n",
        ],
    },
    # --- 4 Rust Tasks ---
    {
        "task_id": "rs_sum_squares",
        "language": "rustc",
        "prompt": "Write Rust `pub fn sum_sq(xs: &[i64]) -> i64` returning sum of squares.",
        "test_code": "fn main() { assert_eq!(sum_sq(&[1, -2, 3, 4]), 30); assert_eq!(sum_sq(&[]), 0); }",
        "candidates": [
            "pub fn sum_sq(xs: &[i64]) -> i64 { xs.iter().map(|&x| x * x).sum() }\n",
            "pub fn sum_sq(xs: &[i64]) -> i64 { let mut s = 0; for &x in xs { s += x * x; } s }\n",
            "pub fn sum_sq(xs: &[i64]) -> i64 { xs.iter().map(|&x| x + x).sum() }\n",
            "pub fn sum_sq(xs: &[i64]) -> i32 { xs.iter().map(|&x| x * x).sum() }\n",
        ],
    },
    {
        "task_id": "rs_rev_words",
        "language": "rustc",
        "prompt": "Write Rust `pub fn rev_words(s: &str) -> String` reversing word order.",
        "test_code": "fn main() { assert_eq!(rev_words(\"one two  three\"), \"three two one\"); assert_eq!(rev_words(\"\"), \"\"); }",
        "candidates": [
            "pub fn rev_words(s: &str) -> String { s.split_whitespace().rev().collect::<Vec<_>>().join(\" \") }\n",
            "pub fn rev_words(s: &str) -> String { let mut v: Vec<&str> = s.split_whitespace().collect(); v.reverse(); v.join(\" \") }\n",
            "pub fn rev_words(s: &str) -> String { s.chars().rev().collect() }\n",
            "pub fn rev_words(s: &str) -> String { s.split(' ').rev().collect::<Vec<_>>().join(\" \") }\n",
        ],
    },
    {
        "task_id": "rs_max_subarray",
        "language": "rustc",
        "prompt": "Write Rust `pub fn max_sub(xs: &[i64]) -> i64` returning max contiguous subarray sum (0 if empty).",
        "test_code": "fn main() { assert_eq!(max_sub(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]), 6); assert_eq!(max_sub(&[-5, -2]), -2); assert_eq!(max_sub(&[]), 0); }",
        "candidates": [
            "pub fn max_sub(xs: &[i64]) -> i64 {\n    if xs.is_empty() { return 0; }\n    let (mut cur, mut best) = (xs[0], xs[0]);\n    for &x in &xs[1..] { cur = x.max(cur + x); best = best.max(cur); }\n    best\n}\n",
            "pub fn max_sub(xs: &[i64]) -> i64 {\n    let Some((&first, rest)) = xs.split_first() else { return 0; };\n    let (mut cur, mut best) = (first, first);\n    for &x in rest { cur = if cur + x > x { cur + x } else { x }; if cur > best { best = cur; } }\n    best\n}\n",
            "pub fn max_sub(xs: &[i64]) -> i64 {\n    let (mut cur, mut best) = (0i64, 0i64);\n    for &x in xs { cur = (cur + x).max(0); best = best.max(cur); }\n    best\n}\n",
            "pub fn max_sub(xs: &[i64]) -> i64 { xs.iter().sum() }\n",
        ],
    },
    {
        "task_id": "rs_dedup_sorted",
        "language": "rustc",
        "prompt": "Write Rust `pub fn dedup_sorted(xs: &[i32]) -> Vec<i32>` keeping unique elements in order.",
        "test_code": "fn main() { assert_eq!(dedup_sorted(&[1, 1, 2, 3, 3, 3, 5]), vec![1, 2, 3, 5]); assert_eq!(dedup_sorted(&[]), Vec::<i32>::new()); }",
        "candidates": [
            "pub fn dedup_sorted(xs: &[i32]) -> Vec<i32> { let mut v = xs.to_vec(); v.dedup(); v }\n",
            "pub fn dedup_sorted(xs: &[i32]) -> Vec<i32> {\n    let mut out = Vec::new();\n    for &x in xs { if out.last() != Some(&x) { out.push(x); } }\n    out\n}\n",
            "pub fn dedup_sorted(xs: &[i32]) -> Vec<i32> { xs.iter().copied().rev().collect() }\n",
            "pub fn dedup_sorted(xs: &[i32]) -> Vec<i32> { xs.windows(2).filter(|w| w[0] != w[1]).map(|w| w[0]).collect() }\n",
        ],
    },
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()

    repo_root = pathlib.Path(args.repo_root)
    grade_py_js = load_lane2_grader(repo_root)
    bpe = HfByteLevelBpeEncoder(pathlib.Path(args.tokenizer))

    out_path = pathlib.Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    lang_stats: dict[str, list[int]] = {}
    for gid, task in enumerate(TASKS):
        tid = task["task_id"]
        lang = task["language"]
        prompt_text = f"User: {task['prompt']}\nAssistant:\n"
        prompt_ids = [0] + bpe.encode(prompt_text)  # prepend <|bos|>
        for ci, cand in enumerate(task["candidates"]):
            if lang == "rustc":
                res = grade_rustc_task(f"{tid}_c{ci}", cand, task["test_code"])
            else:
                res = grade_py_js(f"{tid}_c{ci}", cand, task["test_code"], 5.0, lang)
            comp_ids = bpe.encode(cand) + [1]  # append <|eos|>
            tokens = prompt_ids + comp_ids
            st = lang_stats.setdefault(lang, [0, 0])
            st[0] += 1 if res["passed"] else 0
            st[1] += 1
            rows.append({
                "task_id": res["task_id"],
                "language": lang,
                "tokens": tokens,
                "prompt_len": len(prompt_ids),
                "reward": float(res["reward"]),
                "group_id": gid,
                "passed": bool(res["passed"]),
            })

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    tot_pass = sum(1 for r in rows if r["passed"])
    tot = len(rows)
    max_len = max(len(r["tokens"]) for r in rows)
    print(f"[RLVR-BENCH] Graded {tot} rollouts across {len(TASKS)} tasks (G=4): passed={tot_pass} failed={tot - tot_pass} | max_tokens={max_len} | out={out_path}")
    for lang, (p, n) in sorted(lang_stats.items()):
        print(f"  lang={lang:6s}: {p}/{n} passed, {n - p}/{n} failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
