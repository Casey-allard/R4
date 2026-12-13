# Butterfly V4 browser engine for the Studio — session_014aP9Y6M5evq9C7tkRc7wn1

- Dates: 2026-12-02 05:31Z – 21:56Z. Model claude-opus-5-5, effort medium. Side session of the claude top session, started by brief (all "user" inputs in the pages read are [peer] messages and task notifications — no direct Casey message seen). Repo UOR-Foundation/uor-r4, worktree `.claude/worktrees/angry-kowalevski-2bd4b9`. Unit claude-472.
- Coverage: 4 pages (05:57Z – 21:56Z) read; the first ≈26 minutes (05:31–05:57Z: brief, implementation) not read. No compaction summary in the pages read. PARTIAL.

## Ask (parent brief, inferred from the work and the PR title)
- Let the Studio load any pinned UORBFY04 catalog entry and prove reply parity against `uor-chat` on claude-470's copy-pointer file.

## What was done
1. Catalog-driven Butterfly V4 loading in the Studio runtime/worker (reusing claude-460's engine), parity script catalog mode.
2. Two fresh reviewers (diff ≈660 lines split in two), round 1 REQUEST CHANGES, round 2 APPROVE. Fixes: consent default (catalog entries with public URLs would have downloaded with no prompt — now need explicit yes); refusal of non-Butterfly formats with Butterfly-like ids (previously fell through to the Qwen V13 loader); release previous worker on refused load; catalog mode requires the Studio leg.
3. PR #4399 merged as e97b5859e (2 Dec 08:11Z); 21/21 tests on fresh main.

## Results
- Parity 128/128 conversations, byte-identical text and stop on five routes (uor-chat CLI, Wick recorded replies, WASM engine in Node, worker in Node, built Studio in headless Chrome via catalog entry); 117 natural stops, 11 cap. Changed-byte model/tokenizer refused; an entry without hashes (Codex's `butterfly-v4-4411`) refused with the missing fields named.
- Nothing published; Studio still lists the same three models.
- The model under test (claude-470 s5000) "still fails M2".

## What failed and why
- "`main` does not build the chat client or the Studio WASM. There are 17 compile errors, which look like a clash between #4139 and #4315. CI doesn't build these features, so nothing flagged it." Parity was therefore built from 6f670c82f (before #4139). Follow-up card proposed → became claude-486 (#4476, 4 Dec) and claude-487 (#4485, CI gate for serving builds).
- Inferred: multiple labs merging into the same crates with CI that does not build the serving features let main stay broken ≈2 days.

## Mechanisms touched
Studio WASM serving of UORBFY04, SHA-pinned catalog entries, consent-gated model download, CLI↔browser parity gate (M7).
