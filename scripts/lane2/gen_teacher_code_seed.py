#!/usr/bin/env python3
"""Generate compiler-verified clean coding & reasoning seed examples from BOTH
local llama-server teachers (`Muse-Glimmer-1.5-30B` and `Qwen4-35B-A3B`).

Verifies Python (`python3`), Rust (`rustc --edition 2021`), and JS (`node`)
solutions with real compilers and unit tests before keeping them.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import tempfile
import time
import urllib.request
from typing import Any

TASKS: list[dict[str, Any]] = [
    {"id": "py_binary_search", "lang": "python", "prompt": "Write a Python function `binary_search(arr, target)` that returns the index of `target` in a sorted list `arr`, or `-1` if not found.", "test": "assert binary_search([1,3,5,7,9], 5)==2\nassert binary_search([1,3,5,7,9], 2)==-1\nassert binary_search([], 1)==-1\nassert binary_search([4], 4)==0"},
    {"id": "py_merge_intervals", "lang": "python", "prompt": "Write a Python function `merge_intervals(intervals)` that merges overlapping `[start, end]` intervals and returns them sorted.", "test": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]"},
    {"id": "py_unique_preserve", "lang": "python", "prompt": "Write a Python function `unique_items(arr)` that returns unique items in their first-seen order.", "test": "assert unique_items([3,1,2,1,3,4])==[3,1,2,4]\nassert unique_items([])==[]"},
    {"id": "py_is_palindrome", "lang": "python", "prompt": "Write a Python function `is_palindrome(s)` ignoring case and non-alphanumeric characters.", "test": "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('') is True"},
    {"id": "py_flatten", "lang": "python", "prompt": "Write a Python function `flatten(nested)` that flattens arbitrarily nested lists into a single list.", "test": "assert flatten([1,[2,[3,4],5],[]])==[1,2,3,4,5]\nassert flatten([])==[]"},
    {"id": "py_lru_like", "lang": "python", "prompt": "Write a Python function `top_k_frequent(nums, k)` returning the `k` most frequent numbers in descending frequency (tie-break by smaller number).", "test": "assert top_k_frequent([1,1,1,2,2,3], 2)==[1,2]\nassert top_k_frequent([4,2,2,4,1], 2)==[2,4]"},
    {"id": "py_balanced", "lang": "python", "prompt": "Write a Python function `is_balanced(s)` checking whether `()`, `[]`, `{}` brackets are properly nested and closed.", "test": "assert is_balanced('{[()]}') is True\nassert is_balanced('{[(])}') is False\nassert is_balanced('') is True"},
    {"id": "py_fib", "lang": "python", "prompt": "Write an iterative Python function `fib(n)` returning the `n`-th Fibonacci number with `fib(0)=0, fib(1)=1`.", "test": "assert [fib(i) for i in range(8)]==[0,1,1,2,3,5,8,13]"},
    {"id": "py_two_sum", "lang": "python", "prompt": "Write a Python function `two_sum(nums, target)` returning the pair of indices `[i, j]` (`i < j`) whose values sum to `target`, or `None`.", "test": "assert two_sum([2,7,11,15], 9)==[0,1]\nassert two_sum([1,2,3], 10) is None"},
    {"id": "py_gcd_lcm", "lang": "python", "prompt": "Write Python functions `gcd(a, b)` and `lcm(a, b)` using the Euclidean algorithm for non-negative integers.", "test": "assert gcd(48, 18)==6\nassert lcm(4, 6)==12\nassert lcm(0, 5)==0"},
    {"id": "py_rle", "lang": "python", "prompt": "Write a Python function `rle_encode(s)` that run-length encodes a string as a list of `(char, count)` tuples.", "test": "assert rle_encode('aaabbc')==[('a',3),('b',2),('c',1)]\nassert rle_encode('')==[]"},
    {"id": "py_matrix_transpose", "lang": "python", "prompt": "Write a Python function `transpose(mat)` returning the transpose of a rectangular 2D list.", "test": "assert transpose([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]]\nassert transpose([])==[]"},
    {"id": "py_anagrams", "lang": "python", "prompt": "Write a Python function `group_anagrams(words)` returning groups of anagrams sorted lexicographically within each group and by first word across groups.", "test": "assert group_anagrams(['eat','tea','tan','ate','nat','bat'])==[['ate','eat','tea'],['bat'],['nat','tan']]"},
    {"id": "py_quicksort", "lang": "python", "prompt": "Write a Python function `quicksort(arr)` returning a new sorted list without mutating the input.", "test": "a=[5,1,4,2,8,2]\nassert quicksort(a)==[1,2,2,4,5,8] and a==[5,1,4,2,8,2]"},
    {"id": "py_word_count", "lang": "python", "prompt": "Write a Python function `word_counts(text)` returning a dict of lowercase alphabetic word counts.", "test": "assert word_counts('Hello, hello world!')=={'hello':2,'world':1}"},
    {"id": "py_max_subarray", "lang": "python", "prompt": "Write a Python function `max_subarray(nums)` using Kadane's algorithm returning the maximum contiguous subarray sum.", "test": "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4])==6\nassert max_subarray([-5,-1,-3])==-1"},
    {"id": "rs_sum_squares", "lang": "rust", "prompt": "Write a Rust function `pub fn sum_squares(xs: &[i64]) -> i64` returning the sum of squares.", "test": "fn main() { assert_eq!(sum_squares(&[1,2,3,4]), 30); assert_eq!(sum_squares(&[]), 0); }"},
    {"id": "rs_gcd", "lang": "rust", "prompt": "Write a Rust function `pub fn gcd(mut a: u64, mut b: u64) -> u64` using the Euclidean algorithm.", "test": "fn main() { assert_eq!(gcd(48, 18), 6); assert_eq!(gcd(0, 7), 7); }"},
    {"id": "rs_is_prime", "lang": "rust", "prompt": "Write a Rust function `pub fn is_prime(n: u64) -> bool` returning whether `n` is prime.", "test": "fn main() { assert!(!is_prime(0)); assert!(!is_prime(1)); assert!(is_prime(2)); assert!(is_prime(29)); assert!(!is_prime(25)); }"},
    {"id": "rs_reverse_words", "lang": "rust", "prompt": "Write a Rust function `pub fn reverse_words(s: &str) -> String` reversing the order of whitespace-separated words joined by single spaces.", "test": "fn main() { assert_eq!(reverse_words(\"  hello   world  \"), \"world hello\"); assert_eq!(reverse_words(\"\"), \"\"); }"},
    {"id": "rs_unique_sorted", "lang": "rust", "prompt": "Write a Rust function `pub fn unique_sorted(xs: &[i32]) -> Vec<i32>` returning sorted deduplicated elements.", "test": "fn main() { assert_eq!(unique_sorted(&[3,1,2,1,3]), vec![1,2,3]); assert_eq!(unique_sorted(&[]), vec![]); }"},
    {"id": "rs_binary_search", "lang": "rust", "prompt": "Write a Rust function `pub fn binary_search(xs: &[i32], target: i32) -> Option<usize>`.", "test": "fn main() { assert_eq!(binary_search(&[1,3,5,7], 5), Some(2)); assert_eq!(binary_search(&[1,3,5,7], 4), None); assert_eq!(binary_search(&[], 1), None); }"},
    {"id": "rs_fib", "lang": "rust", "prompt": "Write an iterative Rust function `pub fn fib(n: u32) -> u64` with `fib(0)=0, fib(1)=1`.", "test": "fn main() { assert_eq!(fib(0), 0); assert_eq!(fib(1), 1); assert_eq!(fib(10), 55); }"},
    {"id": "rs_max_subarray", "lang": "rust", "prompt": "Write a Rust function `pub fn max_subarray(xs: &[i64]) -> Option<i64>` using Kadane's algorithm.", "test": "fn main() { assert_eq!(max_subarray(&[-2,1,-3,4,-1,2,1,-5,4]), Some(6)); assert_eq!(max_subarray(&[-5,-2]), Some(-2)); assert_eq!(max_subarray(&[]), None); }"},
    {"id": "js_unique", "lang": "javascript", "prompt": "Write a JavaScript function `function uniqueItems(arr)` returning unique items in first-seen order.", "test": "const assert=require('assert'); assert.deepStrictEqual(uniqueItems([3,1,2,1,3,4]),[3,1,2,4]); assert.deepStrictEqual(uniqueItems([]),[]);"},
    {"id": "js_chunk", "lang": "javascript", "prompt": "Write a JavaScript function `function chunk(arr, size)` splitting `arr` into subarrays of length `size`.", "test": "const assert=require('assert'); assert.deepStrictEqual(chunk([1,2,3,4,5],2),[[1,2],[3,4],[5]]);"},
    {"id": "js_flatten", "lang": "javascript", "prompt": "Write a JavaScript function `function flatten(arr)` flattening nested arrays recursively.", "test": "const assert=require('assert'); assert.deepStrictEqual(flatten([1,[2,[3,4],5],[]]),[1,2,3,4,5]);"},
    {"id": "js_debounce_like", "lang": "javascript", "prompt": "Write a JavaScript function `function groupBy(arr, keyFn)` returning a plain object mapping each key to the array of matching items.", "test": "const assert=require('assert'); assert.deepStrictEqual(groupBy(['a','bb','c'], s=>s.length), {1:['a','c'],2:['bb']});"},
    {"id": "js_binary_search", "lang": "javascript", "prompt": "Write a JavaScript function `function binarySearch(arr, target)` returning the index or `-1`.", "test": "const assert=require('assert'); assert.strictEqual(binarySearch([1,3,5,7],5),2); assert.strictEqual(binarySearch([1,3,5,7],2),-1);"},
    {"id": "js_is_balanced", "lang": "javascript", "prompt": "Write a JavaScript function `function isBalanced(s)` checking balanced `()`, `[]`, `{}` brackets.", "test": "const assert=require('assert'); assert.strictEqual(isBalanced('{[()]}'),true); assert.strictEqual(isBalanced('{[(])}'),false);"},
    {"id": "js_merge_intervals", "lang": "javascript", "prompt": "Write a JavaScript function `function mergeIntervals(intervals)` merging overlapping `[start, end]` intervals.", "test": "const assert=require('assert'); assert.deepStrictEqual(mergeIntervals([[1,3],[2,6],[8,10]]),[[1,6],[8,10]]);"},
    {"id": "js_memoize", "lang": "javascript", "prompt": "Write a JavaScript function `function memoize(fn)` caching results by JSON-serialized arguments.", "test": "const assert=require('assert'); let c=0; const f=memoize((a,b)=>{c++;return a+b;}); assert.strictEqual(f(1,2),3); assert.strictEqual(f(1,2),3); assert.strictEqual(c,1);"},
]


def query_llama_server(base_url: str, prompt: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": "You are a concise, precise software engineer. Return a brief explanation followed by one clean fenced code block containing only the requested function(s)."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def extract_code(text: str, lang: str) -> str:
    pat = re.compile(rf"```(?:{lang}|{ {'python':'py','javascript':'js','rust':'rs'}[lang] })?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    m = pat.search(text)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, re.DOTALL)
    return m2.group(1).strip() if m2 else text.strip()


def verify_code(lang: str, code: str, test_src: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        if lang == "python":
            f = p / "sol.py"
            f.write_text(f"{code}\n\n{test_src}\nprint('OK')\n", encoding="utf-8")
            res = subprocess.run(["python3", str(f)], capture_output=True, text=True, timeout=10)
            return res.returncode == 0, (res.stderr or res.stdout)[-240:]
        if lang == "javascript":
            f = p / "sol.js"
            f.write_text(f"{code}\n\n{test_src}\nconsole.log('OK');\n", encoding="utf-8")
            res = subprocess.run(["node", str(f)], capture_output=True, text=True, timeout=10)
            return res.returncode == 0, (res.stderr or res.stdout)[-240:]
        if lang == "rust":
            src = p / "sol.rs"
            bin_p = p / "sol"
            # Strip any accidental fn main() from model output
            cleaned = re.sub(r"\bfn\s+main\s*\([^)]*\)\s*\{.*\}", "", code, flags=re.DOTALL)
            src.write_text(f"{cleaned}\n\n{test_src}\n", encoding="utf-8")
            c = subprocess.run(["rustc", "--edition", "2021", str(src), "-o", str(bin_p)], capture_output=True, text=True, timeout=20)
            if c.returncode != 0:
                return False, c.stderr[-240:]
            r = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=10)
            return r.returncode == 0, (r.stderr or r.stdout)[-240:]
    return False, f"unsupported lang {lang}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:8088")
    ap.add_argument("--teacher-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    tasks = TASKS[: args.max_tasks] if args.max_tasks > 0 else TASKS
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    passed = 0
    t0 = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as fout:
        for t in tasks:
            try:
                ans = query_llama_server(args.server_url, t["prompt"], max_tokens=args.max_tokens)
                code = extract_code(ans, t["lang"])
                ok, msg = verify_code(t["lang"], code, t["test"])
            except Exception as e:
                ok, msg, ans = False, str(e)[:200], ""
            if ok:
                passed += 1
                rec = {
                    "id": f"{args.teacher_name}:{t['id']}",
                    "teacher": args.teacher_name,
                    "lang": t["lang"],
                    "prompt": t["prompt"],
                    "answer": ans.strip(),
                    "verified": True,
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
            print(f"[{args.teacher_name}] {t['id']}: {'PASS' if ok else 'FAIL'} {'' if ok else msg}")
    dt = time.perf_counter() - t0
    print(f"[SEED-DONE] teacher={args.teacher_name} passed={passed}/{len(tasks)} wall={dt:.1f}s out={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
