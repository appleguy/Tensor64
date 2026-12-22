# Serialized baseline, same binary, 128 tokens (2026-12-21 ~2:35 AM PST)
Agent text. Build: `skel.c` with `-DSDASYNC=0` (serialized FatFs, 8 blocking reads/token, PWD0 re-arm after `'C',1`), LEAD on. Logs `run-sk-*-128tok.log`. Timing only (skeleton), not logits.
| runs (same plan, 128 tokens each) | ms/token mean | bad PWD0 words |
|---|---|---|
| plain (no extras) x2 earlier (`serial`, `serial-b`) | 522.5 / 522.3 | **42,624** (tokens 43-117 all bad) / **9,216** (tokens 31-47 bad) |
| plain x2 later (`plain1e`, `plain2e`, with `set rtc` before run) | 522.21 / 522.23 | 0 / 0 |
| double clear+re-arm after SD (SDDOUBLE) x3 | 522.27 / 522.25 / 522.25 | 0 / 576 (1 token, tok 38) / 576 (1 token, tok 120) |
| extra 32 B probe read + up to 4 clear+re-arm per token (SDPROBE; probe pattern wrong, always retried) x2 | 520.9 / 520.9 | 0 / 0 |
Findings:
1. **Same-binary serialized = 522.2 ms/token**, not 515.30: the 515.30 (m19 skel-dma, 8 tok) was an older binary without the lead-in handling; async 522.48 vs serialized 522.2 = async +0.3 ms. O3 stays dropped.
2. **Episodic PWD0 stream fault in the serialized arm**: when it hits, all 576 loads of a token are bad (word-shifted data: got[1] == expected[0], i.e. head/lead-in misalignment). It starts and stops on its own (spans of 75, 17, 1, 1 tokens) and is not deterministic: 2 of 2 early runs, 0 of 2 later plain runs, 2 of 3 double-re-arm runs (1 token each), 0 of 2 with extra probe/re-arms. The async arm showed 0 bad words in its one 128-token boot-copy run. Cause unresolved; consistent with the known post-SD cfg id1/PWD0 problem where `'C',1` + re-arm sometimes does not take. Re-arming several times per token (SDPROBE) was clean 2/2 but cost 0 ms visible (520.9 vs 522.2 mean; the lower mean is unexplained) and the sample is small.
3. **Console/tooling**: between runs `sc64deployer info` began failing with "Couldn't convert time from bytes to NaiveDateTime: input is out of range" (RTC bytes invalid), which makes coldrun abort with `stage_invalid`. `sc64deployer set rtc` fixes it; run before each coldrun. Cause of RTC corruption unknown (appeared after skeleton runs; plug cycle did not fix).
Idle ROM restored (run-17).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## Correction (2026-12-21, 9:55 PM PST)
Checked against the `sdasync=` field each log prints.
- `run-sk-serial-128tok.log` and `run-sk-serial-b-128tok.log` are **async** (a stale build skipped the relink). Their large bad counts (42,624 and 9,216) belong to async, not serialized.
- The `plain1e/2e`, `dbl*` and `probe*` runs are genuinely serialized. So serialized is 522.2 ms/token, async is 522.48, and async +0.3 ms **stands** (one async run, different builds). An earlier message calling that figure void was wrong.
- The fault is **not** async-only: `dbl2e` and `dbl3e` (serialized, before the checked cfg-1 clear) each had one bad token, 576 words.
- With the checked clear, one serialized 128-token run is clean (`run-s0-cap1.log`, 522.959 ms). Unfixed serialized runs are often clean too, so that run does not prove the fix.
Async SD is dropped; `SDASYNC` now defaults to 0.
Correction by: tensor64-sc64 (Claude Opus 5.6), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
