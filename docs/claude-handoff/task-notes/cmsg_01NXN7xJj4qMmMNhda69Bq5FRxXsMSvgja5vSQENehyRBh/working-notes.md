# Deep review of R4 vs mandate — notes (13 Dec 2026)
- Reviewed Casey-allard/r4 @ f8a0db3 (checked ls-remote at end, unchanged). Report: /mnt/project-files/r4-deep-review/REVIEW.md; evidence/ has scripts and logs.
- Wick (read only): paired v19 control vs EMA router to step 7,000 started 15:40Z; no v9 GPU time; P0 trainer commits live only in a local repo on the M1.
- Key measured findings: Rust v9 Cl06 table not a group (C++ proof uses correct bivector table); TS v8 forward diverges from Rust v8 at token 20; v9 browser 6m shape 132 tok/s, native sub-1GB 49 tok/s on 4-vCPU VM; debug cargo test fails 9/23 (overflow model.rs:587).
- Not done: no GPU, no Chrome, no HF downloads. Nothing changed anywhere.
- Next if asked: re-review when AI Studio pushes Hopf weight work; could write the Cl06 fix spec or a v8 contract test.
- 13 Dec ~18:10Z update: Casey objected that the "local repo" is AI Studio's and pushes constantly; clarified that I meant the wick session's trainer repo (~/gate2e-p0 on the M1), not AI Studio. Reviewed new HEAD dd958c2: Hopf 2I + E8 weight-code primitives (Rust/TS), rule 4 amended, contract test (self-referential; UORT 16B/u32 vs real 64B/u16), SHA-256 manifest, COOP/COEP, scoreboard. Not wired into v9/trainer; CUDA STE has E8 only. Cl06 and v8 TS divergence unchanged. REVIEW.md has an update section on top.
- 13 Dec ~18:35Z update 2: r4 main=dabab73 (UORT reader fixed, overflow fixed, CUDA Hopf 2I STE quantizer, not included by any trainer); branch wick-p0-diag=bcdfcf9 carries wick P0/diag trainer, scripts, logs, STATUS.md, and a real-checkpoint contract test FAIL (parity + greedy 5/5). EMA arm interim also collapses. REVIEW.md "Update 2" on top.
- 13 Dec ~18:50Z: Casey said merge. Merged wick-p0-diag -> main as c641a6c (pushed, no conflicts). v8 Rust/TS parity now matches. Wrote carrier-grad.md: leading suspect unmasked conv/mix backward in hopf_sh_seq_bwd (gate1.cu :1402/:1407/:1474) + w_conv pinned at cap; shown vs inferred separated. Bake-off: no results yet.

## 13 Dec ~19:40 UTC: relay 5 (Casey's carrier math check), done
- Casey's reading confirmed: 0.25 exact (64*q*hm/256), 1474 0.5 -> 1.0, masks for conv/mix ±512 and v ±2048. I added k/q ±256 mask.
- New finding: both norm bwd around mixer get normed output as vecs -> scale ~1; true scale 256/rms(input). Mid-norm input rms grows with 1+sum(wc). Without it, factor 1.0 raises gain (CPU ref: saturated mixer gain 1.75x v19 -> 2.3x exact; only exact+norm gives slope 1.00).
- Forward floor bias in (qv*next)>>12: ~-4 acc units per channel; flagged, not changed (parity).
- Branch carrier-grad-fix 902e372 pushed to Casey-allard/r4; draft PR #1. Do not merge until wick grad check + A/B.
- Verified here: NVRTC 12.9 + ptxas sm_89 compile (pip wheels in /tmp/nvrtc, /tmp/nvcc; nvcc shim /tmp/r4rev/cudacheck/bin/nvcc); 26 existing kernels identical PTX; cargo build/test 27/27; CPU ref /tmp/r4rev/cudacheck/carrier_fd_ref.py. Not run on GPU.
- Prompt for wick: /mnt/project-files/r4-deep-review/wick-carrier-prompt.md. carrier-grad.md updated with corrections; REVIEW.md Update 4.
- Next if asked: read wick results (read only), fold into carrier-grad.md.
## 13 Dec 19:12 UTC: relay 6 ("something else just went in")
- main unchanged c641a6c. New: wick-p0-diag a08514d (bake-off --weight-code, contract re-run PASS on 86d9219). Branch carrier-grad-fix untouched.
- Test merge carrier-grad-fix + a08514d: additive conflicts in gate1.rs (3) and main.rs (3), keep both (one needs a closing brace in the match arm); builds, 27/27, PTX same. Not pushed.
## 13 Dec 19:16 UTC: relay 7 (Casey: merge carrier-grad-fix into main)
- main: 15f1f78 = merge a08514d (wick-p0-diag); deb3435 = merge carrier-grad-fix. Pushed. PR #1 auto-closed as merged.
- Checks: PTX identical for all old kernels; cargo 27/27; bun 195/1/5 (pre-existing); v8 parity identical. Prompt now points at main deb3435 + smoke hash check.
