# Sonnet task: held-out X5 v3 ROM - 3x2 groups, cheap cache maintenance, ring prefetch (2026-10-19 22:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Build + host tests only: no console, cart, USB, serial or SD access;
do not run `scripts/run_*` or `scripts/sc64_*` (I run the console under the SC64 lock). Purpose: a NEW held-out geometry for the
fixed simulator (another worker is changing `codesign/tools/capacity_candidates_v1.py` now; do not touch it), plus a direct test of
two mechanisms. Start from the accepted build-24 path: `benchmarks/n64/heldout_x5_pingpong_v2/`,
`scripts/build_heldout_x5_pingpong_v2.py`, `scripts/run_heldout_x5_pingpong_v2_physical.py`,
`experiments/t64_quality/verify_heldout_x5_pingpong_capture_v2.py` + `test_heldout_x5_pingpong_v2.py`, receipt
`docs/research_notes/2026-10-19_heldout_x5_build_receipt_v1.md`. Copy to `_v3` names; leave v2 files unchanged.

## Evidence that sets the design (MEASURED-PHYS, b24 s1-s3, `/Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v2/`)
Per decoded token 843.5 ms = stage 444.1 + exposed PI wait ~320 (group cold start waits the full 76.6 ms layer transfer; later
layers overlap only one ~35 ms layer-pass; pass 1 reuses) + ~79 ms of CPU work outside stages around each transfer
(`data_cache_hit_writeback_invalidate` over the 1.13 MB destination before the DMA, `data_cache_hit_invalidate` after, then
`map_stream_layer`). PI rate 14.76 MB/s also when compute runs concurrently.

## Cases (one ROM, same protocol as b24: 127 prefill steps + 1 decoded token, `--reps 1`, sessions run by me)
1. `ctrl_resident`: unchanged from b24 (3 layers x 4 loops resident).
2. `x5g3`: same 6 physical layers and weights generator, grouped as 3 groups x 2 layers x 2 loops (12 layer-passes, step embeds
   indexed per group/loop/layer), b24 schedule policy (`group_depth1`: slots = 2 layers; issue layer 0 at group start; at a pass-0
   layer start fence, invalidate, map, then issue the next layer of the same group; no cross-group prefetch) and b24 cache calls.
3. `x5g3_cr`: x5g3 with cheap cache maintenance `cpu_read_ranges`: no per-transfer pre-DMA cache op (do one
   `data_cache_hit_writeback_invalidate` over all slot memory once at allocation, outside timing); after each fence
   `data_cache_hit_invalidate` ONLY over the byte ranges the CPU reads from that slot. Audit every CPU read of slot memory (norms,
   step embeds, anything reached through `e_mat` scales/codes on the CPU side, e.g. epilogue or quant code) and list them in the
   receipt; RSP-only ranges get no op. If the CPU reads scales, include them.
4. `x5g3_ring_cr`: x5g3_cr plus `ring` prefetch with 3 slots (2 + 1 spare; same RDRAM as b24's 3-layer buffer): load queue =
   layers in first-use order across groups and across tokens (g0L0, g0L1, g1L0, g1L1, g2L0, g2L1, next token g0L0 ...); load k goes
   to slot k mod 3; a slot is free once its previous layer has finished its last pass in its group; poll at every layer-pass start,
   right after each fence, and at a new token-end hook after the last layer-pass (before final norm/head; add the hook in the core
   patch); at a poll, issue the next load if no DMA is pending and its slot is free; fence at the pass-0 start of a layer whose
   load is incomplete. Exactly one DMA in flight. Prefill steps use the same policy (the queue runs across all 128 steps).
The math (oracle) is identical across cases 2-4: only data movement differs. Logits CRC and token must match the host oracle on
every decoded token; the oracle must implement the 3x2x2 order.

## Instrumentation (sub-timers inside the timed window; they only read the counter)
Accumulate per case and report in the case IO line: pre-DMA cache-op ticks, post-fence cache-op ticks, map ticks, fence wait ticks,
PI issue-to-fence ticks, number of transfers, number of polls that issued, max DMAs in flight (must be 1). Buffer the per-layer
boundary records in RAM during the timed decode token and print them after t1 (b24 printed inside the window). Keep the SOL5 stage
accounting and `unattributed_ticks` exactly as b24.

## Guards
- RDRAM high-water for every case <= b24's 6,591,584 B + 64 KiB and < the 7,597,480 B safety limit; report per case.
- Run `scripts/check_icache_alias.py --pair attention:lrintf` (fail the build on overlap) and record
  `scripts/audit_icache_hotset.py` output in the manifest.
- Crash recovery: keep `t64_crash_recovery_install()` first and the assertf wrap as in b24.
- Session fit: estimate the session wall time from b24 (ctrl 51 s, x5 ~110 s per case) and keep it < 900 s.

## Deliverables
Builder `scripts/build_heldout_x5_pingpong_v3.py`, ROM sources `benchmarks/n64/heldout_x5_pingpong_v3/`, runner v3, verifier v3
(strict: bit-exact per decoded token, `max_dma_in_flight == 1`, `pi_bytes` = transfers x layer bytes, all four cases present),
tests v3 incl. a synthetic ring-schedule test (slot never reused before its last pass). Build into
`/Volumes/NVM/Tensor64-Private/working/heldout_x5_pingpong_v3/build_v3_r1`. Host tests pass. Receipt
`docs/research_notes/2026-10-19_heldout_x5_v3_build_receipt_v1.md`: commits, ROM sha256, layer bytes, slot layout, CPU-read range
audit, alias check, RDRAM per case, test output, exact HIL command (`--output .../heldout_x5_pingpong_v3/captures/<session>`).
Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files,
`git commit -m "..." -- <paths>`, never `git add -A`; push to main; commit sources before building (builders refuse dirty sources);
verify the STAGED copies in the build dir (builders pin files to 8e73370: telemetry and crash recovery must be the live versions,
as in b24's ae9f138 fix).
