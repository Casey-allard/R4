#!/usr/bin/env python3
"""PreToolUse run_command guard for the UOR-R4 workspace.

Enforces two mechanical invariants:
1. Never run local Mac `cargo` or `nvcc` builds/tests (must execute via `ssh wick`).
2. Never run blanket `git add -A`/`--all`/`.` or stage `package-lock.json` or `uor-r4-native/target`.

Fails open on malformed input so ordinary shell usage is never broken.
"""

import json
import re
import shlex
import sys


def allow() -> None:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)


def deny(reason: str) -> None:
    print(json.dumps({"decision": "deny", "reason": reason}))
    sys.exit(0)


def main() -> None:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            allow()
        payload = json.loads(raw)
    except Exception:
        allow()

    tool_call = payload.get("toolCall") or {}
    if tool_call.get("name") != "run_command":
        allow()

    args = tool_call.get("args") or {}
    cmd = str(args.get("CommandLine") or "").strip()
    if not cmd:
        allow()

    # Allow remote execution on `wick` (when ssh wick is invoked before any cargo/nvcc)
    is_ssh_wick = bool(re.match(r"^\s*(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*ssh\s+(?:-\S+\s+)*wick\b", cmd))

    if not is_ssh_wick:
        # Block local cargo build/test/check/run or nvcc outside ssh wick
        if re.search(r"(?:^|[;&|(\s])(?:cargo\s+(?:build|test|check|run|clippy)|nvcc)\b", cmd):
            deny(
                "Run all Rust/CUDA builds and tests on `wick` via `ssh wick` "
                "(export PATH=\"/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH\") to prevent Mac memory blowups."
            )

    # Block blanket git staging or forbidden untracked artifacts
    if re.search(r"(?:^|[;&|(\s])git\b", cmd):
        # Check for git add -A / --all / standalone .
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()

        for i, tok in enumerate(tokens):
            if tok == "git":
                sub = tokens[i + 1 :]
                # Find subcommand 'add' skipping flags before it
                for j, stok in enumerate(sub):
                    if stok == "add":
                        add_args = sub[j + 1 :]
                        for a in add_args:
                            if a in ("-A", "--all", ".", "./"):
                                deny(
                                    "Stage scoped files explicitly; never run `git add -A`/`--all`/`.` "
                                    "(protects untracked `package-lock.json` and `uor-r4-native/target/`)."
                                )
                            if "package-lock.json" in a or "uor-r4-native/target" in a:
                                deny(
                                    "Never stage `package-lock.json` or `uor-r4-native/target/`."
                                )
                        break

    allow()


if __name__ == "__main__":
    main()
