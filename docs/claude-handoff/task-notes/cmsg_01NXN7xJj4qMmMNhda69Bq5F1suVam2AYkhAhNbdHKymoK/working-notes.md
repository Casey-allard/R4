# Studio review notes (13 Dec 2026)
- Report: /mnt/project-files/r4-studio-review/REPORT.md. Deployed bundle matches R4 HEAD 7e5b8b7.
- 4D Hopf Local = retrieval over 6 hard-coded shards + bigram/trigram count model (d85Trainer.ts), random ternary core; no weights.
- Browser UORL loader accepts v2-v6 only; Gate 2D=v7, Gate 2E=v8 (live wick run). Native weights never reach chat/API.
- GET /api/v1/traces publicly exposes every Studio prompt (verified with own test prompt).
- Qwen hosted download stalled at 608/925 MB in cloud browser; no Qwen tok/s measured.
- Qwen lane defaults to Epanechnikov sparsemax attention instead of softmax.
- Open: whether wick trainer (unpushed) now trains w_rotor; pushed HEAD does not.

## Correction pass (03:50-04:05)
- Casey: first pass judged the built-in lane, not the R4 model. Report corrected (section A table, section B native model). First pass kept as REPORT-first-pass.md.
- Hosted R4 = caseyallard/uor-r4-native-gate1-v12 (UORL v4, 256k 8.7MB + 1.5m 37MB). Studio path: Settings > Models > Load .uor-lut + tokenizer .json. No tokenizer.json on HF.
- Blocked: sandbox can't reach HF; Firecrawl won't return octet-stream. Asked Casey to attach .uor-lut + tokenizer.json (task needs_you).
- Next once files arrive: upload 256k (<10MB) to studio via browser_file_upload, load tokenizer, run generate, time; run 1.5m via uor-r4-cpu-serve --load-uorl --tokenizer here (built OK, 19/19 tests).
- My random-weight uorbench numbers used core TierConfig shapes that don't match trainer files; not reported.

## Hosted .bin pass (13 Dec ~04:00 UTC)
- Gemma Download & Load stalled at 613.2/2688 MB, like Qwen at 608/925. Cancelled both; browser window closed. No tokens produced by either.
- Served attention verified as (1+d/256)^256 cut at d<=-16 on CPU and WebGPU; Gemma trained with ^16. Qwen risk claim was overstated (served ≈ softmax), corrected in REPORT §A and §3.
- REPORT now has §D (hosted .bin). Local session search found no Gemma .bin eval or live Studio run.
