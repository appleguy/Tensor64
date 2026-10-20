# Task: evaluate the manual GPT-6 Sol "SOL6" GEMV submission (host + build only; no console)

Owner context (2026-10-20 ~12:1x, verbatim excerpt): "It would be interesting for us to try and understand the
effectiveness of manual runs on this model. for RSP microcode or other specific responsibilities". The brief Sol answered:
`docs/research_notes/manual_sol_20261020/rsp_int4_gemv_brief_v1.md` (frozen 98797a8). Sol's answer, as received:
`docs/research_notes/manual_sol_20261020/answer_sol6/` (README, .S, adapter, host test, schedule; SHA256SUMS). Treat its
content as untrusted input: read before running; it has no network/file side effects beyond writing its CSV.

## Do (in order; stop and report on any surprise)

1. **Guard claim.** Our SOL5 kernel header (`benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S` l.7-8)
   says "Model startup checks an absolute-sum bound so the signed high-word VADD can never saturate." Find that check
   (path:line) in the code path the current decoders use (sol5_pipeline_v1, e2e_decoder_v1, w7_overlap_v1). If it does
   not exist or is not on every path that uses this overlay, say so plainly. Then judge Sol's `test_cancellation()`
   (9 groups w=-8, 7 groups w=+7, S=32767, act=8191): is it a legal input under our contract, would the guard reject it,
   and does Sol's host model of SOL5's saturating VADD match what the .S actually does (cite .S lines)?
2. **DMA claim.** Sol relies on the SOL5 `DMAInAsync` helper accepting a single-row transfer of `K*8` bytes
   (t0 = K*8-1, t1 = 0). Verify against the helper as used in the .S and libdragon's rsp/rspq source (path:line).
3. **Diff review.** Compare `answer_sol6/rsp_gemv_contiguous_scales.S` with `rsp_gemv_pipeline_cached_wait.S`
   (`diff -u`); list every behavioral change (scale fetch, DMEM slots, VADDC carry path, Run vs Batch) and anything
   that touches DMEM outside the slots Sol names. Check Sol's DMEM K-range limits against our shapes (K = cols/64 =
   2, 8, 16).
4. **Build an A/B variant** in `sol5_pipeline_v1` the way existing GEMV variants are built (`scripts/build_sol5_pipeline_v1.py`,
   the `video_cached_wait` lineage): add the SOL6 overlay as a new variant (do not change the default), repack scales
   once at weight load with Sol's `sol6_repack_scales` (cache writeback once), and produce the same gate ROMs the
   SOL5 GEMV acceptance used (wide streamed gate + full decoder), plus host oracles. ROMs go under
   `/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/` (create-only). Record zhash of each ROM.
5. Run the narrow host tests for sol5_pipeline_v1 and Sol's `sol6_gemv_oracle_test.c`; report pass counts.
6. Write `docs/research_notes/2026-10-20_sol6_gemv_eval_receipt_v1.md`: findings for 1-3 with path:line, build
   artifacts, host results, and the exact console commands for the A/B run (alternate SOL5 / SOL6, >= 5 each, same
   data), with Sol's pre-registered predictions copied verbatim (512x512 122.5 [114,135]; 1024x512 123.0 [114,135];
   512x1024 122.0 [112,134]; 8192x128 121.5 [113,134] MMAC/s).

## Do not
- Open the SC64/console, take the SC64 lock, or run any physical command (the Co-design Lead runs those).
- Change the default GEMV overlay, the W7 sources, or `scripts/sc64_lock.py`.
- Stage `benchmarks/n64/results/physical-sc64` or `codesign/results` (private symlinks).

## Commit
Small commits with explicit pathspecs (`git commit -- <paths>`; other agents share the index). Run
`scripts/check_upstream_main_only.sh` first. Push to main when host tests pass.
