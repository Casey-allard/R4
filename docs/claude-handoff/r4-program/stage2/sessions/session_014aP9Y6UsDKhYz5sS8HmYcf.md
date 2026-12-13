# Run Butterfly V4 in the Studio — session_014aP9Y6UsDKhYz5sS8HmYcf

- Dates: 2026-11-30 (start ≈12Z; compaction 16:24Z; merge reported 16:24Z) and 2026-12-04 20:15–21:05Z. Side session of the claude top session (local_e28ec342…). Repo R4-Laboratories/uor-r4 (PR 252); by 4 Dec PRs cited are on UOR-Foundation/uor-r4 (#4399, #4476, #4477). Unit claude-460, branch claude/460-studio-butterfly-v4.
- Coverage: newest page (16:21Z 30 Nov – 5 Dec) read; earlier part via the 16:24Z compaction summary (lists all user messages: only the parent's brief and a CI-monitor event). Complete-by-summary.

## Asks
- Parent brief (not Casey's own words): make claude-454 arm c0 (`v4k_d1024_l6_h8sk16_lookback0.uorbfy04`, sha 21677385…, 21,734,468 B) selectable and runnable in the Studio; listing must say "short stock replies that usually end by themselves, and 0 of 256 told-fact replies"; done when Studio replies match `uor-chat` byte for byte on 15 conversations and the owner has seen a local preview; D94 holds (no pod, no full-corpus run, `m2-question-reader.d11` Studio work frozen); "Do not publish the public Studio without the owner's yes".
- Casey, 4 Dec: "can you give me the exact next step or tell me if it has already been superseded"; "Yes, delete it".

## What was done
1. New `crates/uor-r4-integer/src/butterfly_v4_chat.rs` (`ChatModel` with checkpoint/tokenizer SHA-256 pins; greedy `step_greedy`, protocol `literal_roles_v2`, stop on EOS/BOS/cap), WASM exports `loadButterflyV4`/`releaseButterflyV4`/reply in `wasm_serve.rs`/`wasm_bindgen_exports.rs`, a separate V4 worker, Studio entry `uor-r4:butterfly-v4-c0` (only with a same-origin/loopback mirror), parity script `web/studio/verify_butterfly_v4_parity.mjs` (headless Chrome via CDP).
2. PR 252 squash-merged as d41c1422 (20 files), verified on fresh main.
3. 4 Dec: confirmed superseded; deleted local branch.

## Results
- Parity 15/15 conversations, byte/token/stop/prompt-id identical across five hosts (laptop uor-chat, Wick recorded outputs, engine under Node, worker under Node, built Studio in headless Chrome). One-byte-changed checkpoint/tokenizer refused by pin. No cross-origin requests.
- Model quality: "The model still doesn't answer." Short stock replies; 0/256 told-fact replies.
- Not published; owner preview unconfirmed.

## State on 4 Dec (as reported by the agent)
- claude-472 (UOR-Foundation/uor-r4#4399) reused this worker/engine to load any pinned UORBFY04 file; 128/128 replies match uor-chat.
- A bad merge (#4139) had broken main's build; claude-486 (#4476) restored `uor-r4-integer`, `uor-chat`, butterfly-v4 (40 tests pass).
- "c0 itself is a dead end … The work moved on through claude-468 to claude-484, and you then switched to Path A." Live: claude-485 "Stage 1 of Path A: in-trunk integer sparsemax attention" (#4477, draft).

## What failed and why
- Serving infrastructure worked; the served model had no capability (0/256). Inferred: the period built bit-exact serving for models that could not answer — the serving path outpaced the model.
- Left undone: two parity-script fixes (debugger resume in `.then` not `finally`; missing `Array.isArray(got.promptIds)` check); zero-matmul audit list lacks the 3 new exports; UTF-8 U+FFFD on cap-cut; system messages dropped.

## Mechanisms touched
Studio WASM serving of UORBFY04 (Butterfly V4); SHA-pinned model loading; CLI↔browser byte parity gate (M7).
