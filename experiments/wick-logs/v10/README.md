# `.uor-lut` v10 (E8 two-level share-half, 2.75 bpw): build and smoke results, 13 Dec 2026

The format and forward follow the frozen spec `docs/uorl-v10-e8-spec.md`. All runs below used wick (RTX 4090), the stab7k flags, the 6m tier and `clean_direct`.

## Deliverables for Studio (V4 / V6)

| Item | Value |
|---|---|
| Smoke checkpoint | wick `/mnt/nvme2tb/claude/uor-native/runs/v10-smoke/v10smoke50.uor-lut`, 104,411,136 bytes, sha256 `20242e23859db72680dc6a54757b986c72f78ce88aa59193c5efde9cb10a408e`. Not committed and not on HF. |
| Training | 50 steps, `--weight-code e8v10`. Val NLL 8.4468 → 7.8605, val_bpb 6.1064, 17,535 train tok/s. |
| Reference parity checksum (§7 probe) | `0x7e3ae319c5b3730b`. The GPU forward, the Rust CPU forward and the CPU forward after reloading from disk give the same value, and it is written into the header. |
| Trainer commit (in the manifest) | `d887e375d2a0812c07b2b9b39175c5491b903c49` |
| Tokenizer sha256 (in the manifest) | `d36d3e8700a123e620012df77de195f244fbdb4d05d9e1aa7e77fa9407590f89`. It matches wick `data/tokenizer.json`. |
| 5-prompt greedy log | `greedy_log.json`, from `contract-ref` (now reads v10): the Rust CPU `UorlV10Model::forward_step`, store off, prompt in the User phase, greedy in the Assistant phase. |

**The greedy log is weak evidence.** After 50 steps the model emits only spaces (id 223) on 4 of the 5 prompts, and newlines (id 201) after 4 tokens on the raw prompt. A runtime that is wrong but still emits spaces would match it. The parity checksum is the check that discriminates: 32 steps, both speaker phases, every token's argmax folded into the hash.

## Gates

| Gate | Check | Result | Planted defect that makes it fail |
|---|---|---|---|
| V2 (deq = planes) | `[V10-V2]` at export, on blocks 0 and 11 (a sample of 2 of 12 blocks) | 0 weight mismatches, 0 non-canonical groups | — |
| V3 (round trip) | `v10_v3_round_trip` and the disk-reload parity at export | pass, `0x7e3ae319c5b3730b` both times | — |
| V5 (size) | `v10_v5_size`; the real 6m file is 104,411,136 bytes with 97,320,960 bytes of planes | pass | — |
| V7 (reject malformed) | 19 rejection tests in `uor-r4-core` `v10::tests` | pass | Without `validate_canonical` in the reader, 6 tests fail. Without the review fixes below, 5 tests fail. |
| V8 (quantizer edge cases) | `--v10-selftest`, 6 cases (a ordinary, b all-zero, c zero block, d overflow, e G rounds to 0, f small block rounds to zero) | 6/6 | Without the `q1==0 → 240/240` rule, case f fails. Without the overflow flag, case d fails. |
| v8 unchanged | v8 byte pin and v8 forward pin (`0x5b21b5884576f31a`, −16111), taken from main 51dc764 | pass | Dropping vocab_bias from the v8 writer fails the byte pin. Passing w_q15=0 fails the forward pin. |
| §5.3 integer forward (CPU) | `v10_forward_matches_reference` (an i128 reference) and `v10_forward_floor_on_negative_acc` | pass | An up shift of 15 instead of 16 fails it. |
| §5.3 integer forward (GPU) | Export runs a GPU==CPU parity check on the §7 probe | pass, `0x7e3ae319c5b3730b` | With the up shift changed to `acc >> 17` in `h4_routed_experts_fwd_e8v10_kernel`, export stops: `FULL-MODEL PARITY FAILURE at step t=0, dim=0: CPU carrier=340 vs GPU carrier=321`. |

**One rule has no gate that fails.** The quantizer's `G == 0` guard cannot be observed on this GPU: without it, the division by a zero scale still rounds every block to zero. The guard stays in as defensive code.

## Fresh-context review (three reviewers: format, CPU forward, CUDA/trainer)

- **Format: failed at first.** The fixes are in commit `1a23e5a`.
  - The writer accepted a base older than v8.
  - The reader's offset arithmetic used an unbounded `body_bytes` and group count.
  - The val_bpb rounding could overflow u32.
  - An empty tokenizer was accepted.
  - Lengths over 4 GiB were truncated.
  - Each fix has a test that fails with the fix set aside, except the 4 GiB one, which has no test.
- **CPU forward:** pass with nits. There is no §5.3 or §7 deviation and no v8 change.
- **CUDA/trainer:** pass with nits. Codes 0, 1 and 2 have the same kernel selection, parameters and buffers. The kernel matches §5.3. The f32 path is exact, since |G·W̃| ≤ 2,949,030 < 2²². The plane indexing and the parameter order at each launch also match.
- **Nits kept as they are:**
  - Training does not stop on overflow; only export refuses, as the spec says.
  - V2 checks a sample of blocks.
  - The self-test launch has a fixed size.

## Codes 0 and 1 unchanged (v10-cuda build against origin/main `0070448`)

| Check | origin/main | v10-cuda |
|---|---|---|
| `--smoke-test` checkpoint sha256 (deterministic; 2 runs per build) | `8a470c28…d7269` ×2 | `8a470c28…d7269` ×2 |
| 50-step ternary (code 0) val NLL | 8.1564, 8.1563, 8.1564 | 8.1563 |
| 50-step e8 (code 1) val NLL | 7.8722, 7.8686, 7.8729 | 7.8656 |

- **Smoke path:** the two builds' checkpoints are byte-identical.
- **Corpus runs:**
  - The trainer is not bit-deterministic on corpus runs: one build run 3 times gives 3 different checkpoint hashes.
  - So the 50-step numbers can only be compared against run-to-run spread.
  - Ternary falls inside main's spread.
  - The single e8 run is 0.003 below main's lowest. That is one sample against a 3-run range of 0.004, so it is not evidence of a change.
  - The reviewer found the code-1 kernels, parameters and buffers unchanged.
