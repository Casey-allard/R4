# Stage 2 — s2-sep-oct (Claude Code sessions, 9 Sep – 18 Oct 2026)

Sources: 16 sessions (per-session files in stage2/sessions/), plus the uor-r4 GitHub mirror `archive/history/github-archive-2026-10-15/` (issues/PRs/comments to 15 Oct 02:31Z, base uor-r4@21dcc8a) and `archive/integration/DECISIONS-2026-10-19.md`. Agents post as the shared `Casey-allard` login, so owner words are taken only where a record quotes "Casey:"/"owner" verbatim. Evidence classes: VERIFIED-LOG (seen in transcript tool output), DOC (PR body / decision record), INFERRED.

## Dated events
| date (2026) | event | source | class |
|---|---|---|---|
| 09 Sep | Non-R4 check of a pseudo-equation | session_01PsbnQ | VERIFIED-LOG |
| 06 Oct | Owner: never cancel a healthy run on a self-set budget (caps ≤4 pods, ≤$8/h) | #1802 | DOC |
| 08 Oct 04:09Z | Plan A pretrain done: NLL 2.0732 (196,608 targets), model 2b425ccd → HF uor-r4-store | session_01SRHX | VERIFIED-LOG |
| 08 Oct 04:39Z | AF B8 fine-tune: dev response NLL 2.279→0.0920, train 0.682, pointer hit 0.024→0.266; replies fluent but wrong ("3 x 9 = 128") | session_01SRHX | VERIFIED-LOG |
| 09 Oct 12:55Z | Casey: "all work MUST be merged into origin/main ... origin/main is the source of truth" | session_01SRHX | VERIFIED-LOG |
| 09 Oct | Branch archives (six DeepSeek, 64 stale), codex/lab-state retired; #2032 M4 "one served model" opened | #2019–#2052, #2032 | DOC |
| 09 Oct | D21 three-negatives pivot rule (33 DeepSeek + 15 Codex PRs in 8 h, headline unmoved) | #2135 | DOC |
| 10 Oct | Scheduled 3-hourly lab audit of every lab incl. Claude; DeepSeek peer-audits Claude | #2138, #2139; session_019PH | DOC |
| 10 Oct | Softmax-free reads REJECT: rank +0.040, Hamming-rank +0.259, learned rank table +0.0185 BPB (served softmax 0.886838) | #2150, #2160 | DOC |
| 10 Oct | M1 served bit-exact via D11 at 1.20–1.24 BPB vs ≤0.90 bar | #2163 | DOC |
| 10 Oct | D22: a negative closes a configuration, not a mechanism; five closures reopened ("D22 + reopen orders") | #2165 | DOC |
| 10–11 Oct | Casey asks "why the project keeps becoming matrix wrappers with 1–2 % gains"; geometry audit: geometric ops 0.05 % of arithmetic, 0 % addressed store | #2186 | DOC |
| 11 Oct | Arm S stopped: "a SoftSort/rank substitute for softmax that still scores by L2 distance is not a geometric read" | #2184 | DOC |
| 11 Oct | Casey: "adopt the spiralcore mechanism mechanics into our geometric structures through all paths"; "pursue your ideas above" (starling) | #2032 l.705/729 | DOC |
| 11–12 Oct | Starling read: addresses learn (hit 10→73 %), readout does not without softmax surrogate; with distillation recall 0.780 5/5 seeds; base-3 tree one seed 0.964; dense bootstrap 3/5 seeds = softmax at 1536 | #2201–#2249 | DOC |
| 12 Oct | PR #2227 mqar-bench tolerance fix | session_013aLw; 735d7579b | VERIFIED |
| 12 Oct 06:24Z | Kimi re-joins as fourth lab ("assign yourself as the fourth lab (kimi lab)"); stood down 30 Sep (D18 §9) | #2028 c6118939798, #2244 | DOC |
| 12 Oct 12:17Z | D23: "no softmax anywhere ever no matter what" (incl. CE log-softmax, teachers, sampling) | #2251 | DOC |
| 12 Oct | D24: "no CPU runs at all - rewrite for GPU", "do not waste GPU runs on bullshit that doesn't matter" | #2252 | DOC |
| 12 Oct 21:55Z | Owner decisions (Kimi session): sigmoid/tanh/softplus banned (SwiGLU carve-out closed); "Full matmul removal now"; Kimi appointed PM replacing Codex coordination | #2029 c6133330776 → D25 (#2263) | DOC |
| 13 Oct 00:46Z | G2 Hamilton gate only (G1 relu² withdrawn, "geometry only"); OP2 first; rule freeze, because the rules "changed four times on 12 Oct ... no training configuration ... is currently legal" | #2029 c6135511346; session_01DYuN | DOC/INFERRED |
| 13 Oct | D26 Vast.ai default; D27 Rust first + uor-foundation floor; "why are we using python?" → Python→Rust port wave | #2261, #2278, #2337, #2352 | DOC |
| 13 Oct | PR #2279 SpiralCore BFS + FBS replaces the dense quaternion contraction ("owner request") | #2279; spiralcore.md | DOC |
| 13 Oct | D28 no transformer comparisons; D29 no banned op in loaded modules, NVRTC banned; D30 no wrapper laundering, Rust only, GPU only | #2331–#2342; #2028 c6149487903 | DOC |
| 13 Oct ~20Z | D31 no result ruled out on an instrument technicality; D32 discrete substrate, no float incl. learning ("we do not want float point"; "spiralcore preserves the e8 geometry through transport homie"; "hamming distance is just one factor") | #2363, #2367, #2369 | DOC |
| 14 Oct | D33 delegated owner-release of rung-0 A2 pilot to Claude after its review; D34 reranker-first relational read + D19 object-store crate | DECISIONS:1620/1646; sessions 01BBJ, 01W9kR | DOC/INFERRED |
| 15 Oct | D35 seed-2 packet re-issue before any seed-2 GO (relayed by Claude); D36 Pages frozen at last good deploy; PR #2526 | DECISIONS:1674/1714; eb4c349a1 | DOC |
| 14–15 Oct | Claude TEST FITNESS window hits weekly cap; handoff to Kimi on #2029 | session_01BBJ | DOC |
| 18 Oct ~02:35Z | D37: "I'm revising D32: scalar float is allowed in offline training only"; bans are to "ban expensive operations" | DECISIONS:1742; session_013YBEj | DOC |
| 19 Oct | A8 address-cells dose record and verifiers (#2764–#2783) | git log | VERIFIED |

## Narrative (≤500 words)
The period opens quietly (two non-R4 or unread September sessions and a binding-review extraction) and turns sharply in October. On 8 Oct the Claude window finished "Plan A", a float-trained base (NLL 2.07) plus a B8 dialogue fine-tune whose dev NLL fell to 0.09 while its replies stayed fluent and wrong; the metric was not measuring capability. On 9 Oct Casey, short of disk and facing dozens of unmerged agent branches, ordered that origin/main be the single source of truth. The same day an owner review of eight hours of lab output (48 merged PRs, no headline movement) produced D21's three-negatives pivot rule, and on 10 Oct a 3-hourly scheduled lab audit of every lab including Claude. D22 corrected the opposite error: mechanisms had been closed on tests that could not judge them.

The M4 line then ran the decisive experiment of the period: can the attention read lose softmax? Every softmax-free read lost (0.0185–0.259 BPB). The starling read (geometric neighbour selection) showed the selection and value paths worked but the read could not learn content ranking without a softmax gradient; with a training-only surrogate or distillation it matched softmax on some seeds. In parallel Casey asked why the project kept "becoming matrix wrappers with 1–2 % gains"; the geometry audit answered that geometric operations were 0.05 % of the trained stack's arithmetic. This is the stated root of the bans: Casey's 11 Oct orders to stop L2-scored softmax substitutes and to "adopt the spiralcore mechanism mechanics ... through all paths", then D23 on 12 Oct ("no softmax anywhere ever no matter what"), D24, and that evening D25's sigmoid/tanh/softplus and full matmul removal. Kimi rejoined (12 Oct) and was appointed PM over Codex's coordination. The rules changed four times in one day, leaving no legal training configuration; the 13 Oct freeze, Vast.ai move, Rust-only rule, D28–D32 (no transformer comparison, no wrapper laundering, discrete substrate, no float even in learning) followed within 24 hours, together with SpiralCore BFS + FBS replacing the dense quaternion contraction (#2279).

From 14 Oct the work became review and release discipline (TEST FITNESS, D33 delegated release, D34 reranker-first, D35 seed-2 re-issue) while a Claude window ran into its weekly cap. On 18 Oct Casey reversed D32's float ban for offline training and gave the governing reason for all bans: exclude expensive operations in service of "fast local ai that can train fast and run fast", adding "we have so many mechanisms, at this point we just need to stitch the right ones together".

Where it went wrong (stated and inferred): (1) metric/reply mismatch on Plan A (inferred); (2) agent churn without headline movement (D21, stated); (3) closure of mechanisms on unfit tests (D22, stated); (4) the bans arrived before a softmax-free learning signal existed, so the starling evidence that worked became inactive the day it appeared, and D32 removed gradients as hard selection was shown to need them — partly undone by D37 (inferred, consistent with uor-r4-core-docs "Bans on training that the goal did not need").

## Coverage
- Read fully: 1 (session_01PsbnQ).
- Read partly: 1 (session_01SRHX — newest user/tool page, 8–9 Oct).
- Metadata + repo records only: 10 (019PH, 01KgNd, 01Rqap, 013aLw, 01DYuN, 01BBJ, 01W9kR, 01Fsrt, 013YBEj, 019K59).
- Not read: 4 (01Lo4DH, 014YDY8, 013xN1, 019XkA [personal, skipped by instruction]).
- Why: transcripts arrive inline, ~15k tokens per 100 events; the central sessions hold 0.68–0.94 M tokens of context each; result events carry no text. Owner words were recovered from the 15 Oct GitHub mirror and the decision record instead. Session↔decision attribution is by timestamp and "relayed from Claude's session" wording (INFERRED).
- Failures: none of the list_events calls failed; coverage was limited by size.

## Open questions for Casey
1. Was D23 triggered by the geometry audit (#2186, 0.05 %) or by the starling surrogate result itself? The records show both on 11–12 Oct.
2. The starling read with a dense bootstrap matched softmax on 3/5 seeds the morning D23 landed. Do you want that line reopened under D37/D97 (float training allowed)?
3. Plan A's AF fine-tune reached dev NLL 0.09 with broken replies. Was the dev panel known to overlap training templates?
4. What did the 12 Sep "binding review packet" session and the 10–11 Sep "permission issue" session cover?
5. Your 18 Oct reason ("ban expensive operations") implies D23/D25 were cost rules. Should the thesis treat 12–13 Oct as a cost decision that overshot, or as a purity decision later rationalised?
