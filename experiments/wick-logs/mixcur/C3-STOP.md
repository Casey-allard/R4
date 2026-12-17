# Mixed-curriculum check: stopped at gate C3 (17 Dec 2026, 13:27 UTC)

Head `252e230`, wick. C0, C1 and C2 passed; C3 stopped on its first command. No training ran. Logs are in `logs/`.

## What failed

`contract-ref` writes two things in turn:
1. the greedy reference, `greedy_log.json`;
2. an optional val slice.

It finished step 1 and wrote `greedy_log.json`. Its own parity probe matched the header at `0xbee16f5a6dd04a4d`, which is V11-F's parity with mode 10 read from the file. It then panicked in step 2, at `contract/contract-ref/src/main.rs:99`:

```
assertion `left == right` failed
  left: 749085270
 right: 749085302
```

**Cause: my script passed the wrong files.** Step 2 reads the token and mask files raw, with no header, and requires them to be the same length. I passed `clean_direct/train.tokens.u16` and `train.mask.u8`, which carry 64-byte UORT and UORM headers. Read raw, the header adds 32 to the token count and 64 to the mask count, hence 749,085,238 + 32 against 749,085,238 + 64.

The browser test was never reached. Nothing points to a fault in the model, the trainer, contract-ref or the browser engine. The WO-04 test does not use the val slice, because `UOR_CONTRACT_VAL_UORT` is not set.

## Gates that passed

- **C0.** `uor-r4-native` is identical to `7681436`.
  - Trainer `9e01658c2b40c230`, kqprobe `96bbc853700d9f7f`, recallprobe `2796f78a630b6388`.
  - recallgen `3e83ac2059d2aca2`, mixgen `b9fbc0d61bc1b1ee`, contract-ref `359f1e1e176badcd`.
- **C1.** The mode-10 smoke is BIT-EXACT and gives the reference file itself, `e94d4c628e879a7b`, with checksum `0x987361c73f294bc9`. Train NLL went 8.3531 → 7.5453 and val-after was 7.6349.
- **C2.** Recall stream: regenerated from `clean_direct` minus its last 2M tokens with stride 40 and seed 1. It has 399,996 episodes, all verified, at 307.2 targets per 12,288 tokens.
  - Planted defect `tail`: exit 1, caught by check (a) at val index 12345.
  - Planted defect `episode`: exit 1, caught by check (d) (kept 341,342, verified 341,341).
  - Clean build: passes checks (a) to (e).
    - Training section: 140,083,200 tokens, of which recall is exactly 10.00%.
    - Targets: 82,109,025 prose and 341,341 recall, so recall is 0.4140% of targets.
    - Recall targets by L: 68,229 / 68,279 / 68,520 / 68,169 / 68,144.
    - Hashes: tokens `bc78854ea74fd91b`, mask `1238e7416269a5f9`.
- **Node.** Node v22.23.4 runs the `.ts` tests directly (`c3-probe.log`: 4 pass, 0 fail, and 1 skip, which is WO-04 with no model set). `tsx` is not needed.

## Proposed fix (one line, script only)

In `mixcur.sh`, `contract()` passes `$CD/train.tokens.u16 $CD/train.mask.u8` to contract-ref. Replace them with `$MX/train.tokens.u16 $MX/train.mask.u8`:
- those files have no header and their lengths match;
- C2 has already checked that their last 2,000,000 tokens and mask are byte-equal to `clean_direct`'s val tail;
- so contract-ref's val slice, cut from the last 8,192 tokens, is the same text.

Nothing in Rust, CUDA, contract-ref or the browser changes. The rerun starts at C0. Builds are cached, the data files are reused after their manifests are re-checked, and both planted defects run again.
