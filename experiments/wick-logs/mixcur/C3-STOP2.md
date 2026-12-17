# Mixed-curriculum check: stopped at C3's planted defect (17 Dec 2026, 13:49 UTC)

This was the rerun at head `26c67f2`, with Studio's approved fix to line 72. C0 to C2 passed again, and C3's real check passed. The script then stopped because **C3's planted defect was not caught**. No training has run. The logs are in `logs/rerun1/`.

## C3's real check passed

V11-F's stamped mode-10 checkpoint is `8a6b94afacce8af7`. contract-ref's parity probe gives `0xbee16f5a6dd04a4d`, equal to the header. On that checkpoint, `node --test --test-reporter=tap src/engine/uorlContract.test.ts src/engine/uorlV10E8.test.ts` reports 12 tests: 12 pass, 0 fail and **0 skipped**. That includes `ok 5 - WO-04 (optional live checkpoint hook)` and `ok 10 - Gate V3 + V5 + V6 + WO-04`.

## The planted defect was not caught

C3 makes a copy of the checkpoint with one bit flipped (byte 52,250,624, the middle of the file, value XOR 1). WO-04 must fail on that copy. It **passed**: 12 of 12, exit 0.

The reason was found by reading only:
- **Where the byte is.** It is inside the E8 expert section, in the I plane. The file is 104,501,248 B and the expert section is its last 97.3 MB. So the flip changes one weight of one routed expert.
- **The parity probe does not see it.** Rust's `parity_probe` on the flipped copy still gives `0xbee16f5a6dd04a4d`, equal to the header.
- **What WO-04 checks.** On a v10 file it checks three things:
  - the parity probe against the header's stored value (bytes 48..56);
  - the tokenizer SHA-256;
  - five greedy prompts against contract-ref.
- **What it does not check.** It has no whole-file hash; only v9 files carry a SHA-256 manifest. So a change to a weight that neither the probe sequence nor the five prompts route through, or that does not change an argmax, is not seen. The trainer's GPU==CPU==disk parity uses the same probe, so it shares this blind spot.

My plan claimed that "one flipped byte makes it fail". That holds for weights the probe uses, not for any byte. The planted defect tested more than WO-04 claims to check.

## Proposed replacement for C3's planted defect (script only)

Plant two defects, each aimed at a check WO-04 does perform. Each must make WO-04 fail (`not ok ... WO-04`, nonzero exit):
1. **Parity field.** In a copy of the checkpoint, flip one bit of the stored parity checksum (byte 48). The browser's recomputed probe then differs from the header.
2. **Greedy reference.** In a copy of contract-ref's `greedy_log.json`, raise case 0's first expected token id by 1. The browser's greedy reply then differs from the reference.

Optional, Studio's choice: add a byte flip in a weight every token uses, such as the embedding row of the first prompt token. It is not certain to change the probe, so I would log it rather than gate on it.

I also suggest recording one more check next to every contract run: the sha256 of the `.uor-lut` file the browser test loads must equal the one written at export. That catches any change to the file after export. The probe logs already record the exported file's sha256; the script would record it again at the contract run and compare the two.

Nothing in Rust, CUDA, contract-ref or the browser changes. The rerun would start again at C0.
