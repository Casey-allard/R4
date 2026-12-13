# V4 xray speedup handoff (cloud) — session_014aP9Y8gAAwVcFebM8ZbQ4p

- Dates: 2026-11-29 00:10Z – 00:17Z. Origin: desktop app, cloud container (/home/user/uor-r4, branch claude/keen-bohr-alxali at main eb797733, repo R4-Laboratories/uor-r4). 2 pages, read fully.
- Abandoned after 7 minutes: Casey interrupted ("[Request interrupted by user for tool use]") and moved the work to the local Mac session session_014aP9Y7XQ3DitL62j72bhtp (started 00:18Z).

## Casey's ask
- Pasted the antigravity → claude handoff (written by antigravity/Gemini after antigravity-8; WIP commit b81d0fec0 on `antigravity/gate1-v4-xray-speedup`). Key content:
  - antigravity-7 (UORBFY04 v1 + RTX 5090 sm_120 pure-integer CUDA trainer) merged on R4-Laboratories/uor-r4 main 67ab3ca40 (PR #23). Checkpoints `v4_d512_l10_reglu4_h8sk32.uorbfy04` (20.40 MB) and `v4_d1024_l6_reglu4_h8sk16.uorbfy04` (21.73 MB), trained on 117.5M tokens (16% of 737.5M TRAIN).
  - antigravity-8: bit-exact ARM64 NEON optimisation of `ButterflyV4Prepared`: Arm2 (D1024 L6) instructions 221.36B → 128.79B (−41.8%), cycles −21.9% (≈1,288 tok/s uncontended P-core); Arm1 (D512 L10) −44.0% instructions, −20.1% cycles (≈1,579 tok/s). v4-xray tool: 16/16 tests, 0-diff parity to RTX 5090 sealed E1 reports (Arm1 E1_all 2,329,831, E1_nov 2,286,637; Arm2 2,256,247 / 2,213,205).
  - Six X-ray findings: (1) S³ fast forgetting: `gate_bias_q15` at i16 ceiling 32767, keep 378‰–683‰ per layer ("0.683^20 = 0.00048 — zero memory past ~10 tokens"); (2) 8-head PKM ≈50% of bytes, near deadweight, zeroing it improves E1_nov by 11,830 µBPB; (3) coarse centroid tail collapse (10× ratio), zeroing head_proj_coarse improves E1_nov by 29,663 — switch to frequency-balanced vocab perm; (4) untied readout embedding fixed input/output opposition (cosine −1‰); (5) S³ carry (+3.209 BPB when zeroed), ReGLU (+2.497), 8-tap shift_mix (+0.495) are the load-bearing parts; (6) E2 loops 59/64 and E3 0/256 — under-training + forgetting.
  - Next: finish antigravity-8; then GPU unit with multi-timescale S³ retention, balanced vocab perm, PKM → depth, full 737.5M TRAIN + dialogue SFT on 2× RTX 5090 to clear 5 Gate 1 bars before a one-shot Gate 2 on sealed DEV-test.

## What was done
- Checked what of the Mac-path handoff reached the cloud container (no `local/`, no worktree); tried Desktop Commander (attached to the container, not the Mac) and planned the private HF store; read `butterfly_rotor_v4.rs`; ran a scratch probe of S³ gate retention at random init (band mean keep 0.529 … 0.827). Interrupted.

## Failure
- Stated: handoff paths were on the Mac and unreachable from the cloud container. Casey restarted the work locally.

## Mechanisms touched
Butterfly-Rotor V4 (UORBFY04), S³ gate/carry, PKM, ReGLU, shift_mix, hierarchical vocab head, v4-xray.
