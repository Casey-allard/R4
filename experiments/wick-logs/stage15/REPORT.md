# Stage 1.5 Two-Stage check: result

Studio ruling 18 Dec 2026 (item 4): "run the 30-minute Stage 1.5 Two-Stage prose+recall verification on the merged B2
binary and commit its report/logs." Script `two-stage.sh` at 6147b1f (bars fixed in it before the run), trainer = main
5500285 (B2, binary 7f385acbaa431058, the one the B2 gates passed), wick RTX 4090, 18 Dec 02:57–03:31 UTC.

Stage one is V11-F (`e-f10k`, pure recall, mode 10). Stage two resumes it on the 90/10 prose+recall file
(`mixcur-90-10`) for 5,000 steps of a `--steps 5000` schedule (lr 0.002, same flags as PR 25's arms), then runs PR 25's
recallprobe and kqprobe (128 trials, L = 16…512) and the WO-04 browser contract on the export.

## Result

**Prose does not reach the bar and recall is lost.** The two-stage model ends between arm P (prose only) and nothing on
prose, and its recall at L ≥ 128 is no better than the prose-only control.

| Bar (fixed before the run) | Result |
|---|---|
| 1 Prose: step-5000 val ≤ P@5000 2.9495 + 0.015 = 2.9645 | **FAIL**: 3.0420 (+0.0775 over the bar) |
| 2a Recall M−alt ≥ +85 / +85 / +85 / +70 / +35 | **FAIL** at every L: +16.4 / +10.1 / +3.1 / +0.8 / 0.0 |
| 2b M−alt(two-stage) − M−alt(P) ≥ +30 at every L | **FAIL**: +10.2 / +7.0 / +1.5 / +0.8 / 0.0 |
| 3 No NaN; GPU == CPU == disk parity; probe self-checks 0; WO-04 | **PASS**: parity 0x93b7d4c0d789325b, contract 12/12 (0 skipped), sha256 2634bf0927ee64d6 unchanged across the contract run |

Prose val (clean_direct tail of the 90/10 file): step 0 7.2858, 250 4.7106, 500 4.0782, 1000 3.6196, 2000 3.2871,
3000 3.1361, 4000 3.0651, 5000 3.0420. For comparison at step 5000: arm P 2.9495 and arm M 2.9922, both trained from
scratch on 20,000- and 22,000-step schedules, so at step 5000 their learning rate was still high, while the two-stage run's
had decayed to 0. The schedules differ; the bar was set on P@5000 by Studio's earlier ruling.

Recall (recallprobe, 128 trials; hit %):

| L | two-stage M / M0 / alt / **M−alt** | P M−alt | V11-F M−alt (stage one) |
|---|---|---|---|
| 16 | 16.4 / 0.8 / 0.0 / **+16.4** | +6.2 | +95.3 |
| 64 | 10.9 / 0.8 / 0.8 / **+10.1** | +3.1 | +94.5 |
| 128 | 3.9 / 0.0 / 0.8 / **+3.1** | +1.6 | +93.0 |
| 256 | 1.6 / 2.3 / 0.8 / **+0.8** | 0.0 | +78.9 |
| 512 | 0.0 / 0.0 / 0.0 / **0.0** | 0.0 | +44.5 |

kqprobe head-7 BETA median gap (fact − filler) at L = 512, b0…b11: +2 +4 +6 +6 +7 +7 +7 +8 +11 +14 +19 +43 (V11-F:
+5 … +37, median +12; P and M: median +3). Fuses: dhmem 0, d_qk 8. Throughput 33,073 train tok/s.

## Reading

- Stage two starts from a model with **no prose** (val 7.2858; V11-F's own 2.3175 counts recall targets only) and with
  the known **resume shock**: one resumed step from e-f10k takes recall val 2.3175 → ~5.0 even at lr 1e-9 (B1 report,
  unresolved). So bar 2 measures whether 5,000 steps at 0.41% recall targets rebuild recall after that shock, not whether
  recall is kept. They do not: recall is a little above P at short lags (+10 at L = 16) and gone from L = 128.
- Head 7 still writes facts more selectively than P or M (median gap ~+7 against +3), so some of V11-F's write gating
  survives; it is not enough to hold a fact past ~64 tokens at this target density.
- The prose shortfall (+0.0925 over P@5000) comes from starting at near-uniform with a 5,000-step decaying schedule.
  No variant was run.

The pre-registered outcomes did not include a next step for this case; this is a report, and nothing was rerun.

## Logs

`logs/two-stage.log` (the script's own log), `logs/ts.log` (trainer), `logs/probe-ts.log`, `logs/kq-ts.log`,
`logs/contract-ts.log`, `logs/ts.export.sha256`. The export is on wick at
`/mnt/nvme2tb/claude/uor-native/runs/stage15-runs/ts-6147b1f/ts.uor-lut` (not committed).
