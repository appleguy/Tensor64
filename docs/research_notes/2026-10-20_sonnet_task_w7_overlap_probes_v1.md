# Sonnet task: W7 CPU+RSP+PI overlap probe ROMs P1-P6 (2026-10-20 07:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Build + host tests only: no console, cart, USB, serial or SD access;
do not run `scripts/run_*` or `scripts/sc64_*` (I run the console under the SC64 lock, after every W6 panel answer is in).
Do not read `docs/research_notes/w6_round_20261020/` (panel material; you do not need it) and do not edit `sc64aux.[ch]`,
`crash_recovery.[ch]` or `hardware_telemetry.[ch]` (an EBUS console run depends on them this morning).

Purpose: the owner asked whether the CPU can do useful work alongside the RSP (shared RDRAM, tight kernels, careful sequencing) and
whether keeping PI/RDRAM busy is the right principle. Today the decoder runs CPU and RSP strictly serially (the CPU waits during
every RSP call; SOL5 split of 439.8 ms/token: RSP 270.4, CPU 168.8). These ROMs change only the schedule, never the arithmetic.

## Base
Start from the accepted X5 v3 path (same core lineage for both ROMs): `benchmarks/n64/heldout_x5_pingpong_v3/` (main.c,
host_oracle.c, x5_ring_sched.h, test_ring_sched.c), `scripts/build_heldout_x5_pingpong_v3.py`,
`scripts/run_heldout_x5_pingpong_v3_physical.py`, `experiments/t64_quality/verify_heldout_x5_pingpong_capture_v3.py` + `test_heldout_x5_pingpong_v3.py`, receipt
`docs/research_notes/2026-10-19_heldout_x5_v3_build_receipt_v1.md`. Copy to `w7_overlap_v1` names; leave v1-v3 files unchanged.
Keep fixed: the cached_wait GEMV overlay, link order, I-cache alias check, fail-fast named steps, crash recovery first line,
D-cache handling, protocol 127 prefill steps + 1 decoded token at context 128, `--reps 1` (I run 3 sessions per ROM; metric =
median ms/token of the decoded token over the 3 sessions). Read the hang rules first: `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`
section 4 item 7 (Count deadline on every hardware wait and every interrupts-off span; never mask the CART IRQ).

## Cases (definitions verbatim from the frozen W6 brief; each must give the same token id and logits CRC as its control)
ROM A `w7a` (decoder schedule; control = `ctrl_resident`, b24 unchanged):
- `p1_head_pipe` - P1 Attention head pipelining: key dots and value dots issued per query head (8 + 8 RSP commands per pass instead
  of 2); the CPU runs softmax for head h while the RSP computes key dots for head h+1 and value dots for head h-1.
- `p2_ffn_chunk` - P2 FFN chunk pipelining: gate and up GEMVs split into 4 chunks of 256 rows (8 commands instead of 2); the CPU
  runs the epilogues and SwiGLU of chunk k while the RSP computes chunk k+1. Quantization for the down GEMV (one scale per vector)
  and the down GEMV start after the last chunk, as in CTRL.
- `p3_cpu_share` - P3 CPU GEMV share: the CPU computes the last 1/32 of the output rows of every body GEMV with its scalar INT4
  kernel while the RSP computes the rest. (Body = Q, K, V, output, gate, up, down; not the tied head.) If the RSP kernel's row
  granularity makes 1/32 impossible for a matrix (e.g. K/V), use the smallest aligned share >= 1/32 and list the exact CPU rows per
  matrix in the manifest. Use the existing core INT4 kernel that the host oracle already matches bit-exactly.
- `p6_head_ffn` - P6: P1 + P2 together.
ROM B `w7b` (PI; control = `x5g3_ring_cr` = "RING", unchanged from X5 v3):
- `p5_ring_irq` - P5 Interrupt-chained ring: RING with the next PI DMA issued from the PI-completion interrupt as soon as its slot is
  free. Same queue, slot rule, exactly one DMA in flight and `cpu_read_ranges` maintenance as RING; the existing poll points stay
  as a fallback (count ISR-issued vs poll-issued loads). The chain must be idle (queue drained or ISR issue disabled) before any
  USB/PI print, and must coexist with the sc64aux CART IRQ handler (read sc64aux.c; state the interaction in the receipt).
- `p4_contention` - P4 Contention matrix (synthetic, not a decoder). R = RSP INT4 GEMV 1024x512 from RDRAM in a loop; Cm = CPU FP32
  elementwise loop over 64 KiB (misses the data cache); P = back-to-back 64 KiB PI DMAs from SC64 SDRAM. Each alone, each pair, all
  three. Concretely: R = the decoder's INT4 GEMV command on a 1024x512 matrix resident in RDRAM, queued in large batches so the RSP
  never idles (rate = MMAC/s); Cm = in-place `y[i] = y[i]*a + b` over a 16,384-float cached (KSEG0) array (rate = MB/s of array
  per pass); P = 64 KiB PI DMAs chained from the PI interrupt (same mechanism as P5) into a 64 KiB RDRAM buffer (rate = MB/s).
  Measure each component's rate over a fixed window (e.g. 1 s by Count) while the others run continuously; 5 windows per
  combination, report all windows. The output the brief asks for: each rate as % of the same component alone, for R with Cm, R
  with P, R with Cm+P, Cm with R, Cm with R+P, P with R+Cm (also record P with R, P with Cm, Cm with P).

## Instrumentation
Per case: ms/token of the decoded token (primary), the SOL5 stage accounting where it still means something, CPU wait ticks inside
RSP syncs per stage, RSP commands per pass (verify 8+8 for P1, 8 for P2 gate/up), cache-maintenance ticks, RDRAM high-water.
P5 adds `X5_CASE_IO` fields + `isr_issued`, `poll_issued`, `max_dma_in_flight` (must be 1). All output buffered in RAM and printed
outside timed windows.

## Correctness and guards
- Strict verifier: bit-exact decoded id + logits CRC for every decoder case against the host oracle (P1-P3/P6 vs ctrl, P5 vs RING),
  command counts = plan, `max_dma_in_flight == 1`, P5 `isr_issued > 0`, P4 all 7 combinations x 5 windows present, RDRAM
  high-water < 7,597,480 B, no output inside a timed window.
- D-cache hazards are the main risk of overlap: the CPU must never write a cache line that an in-flight RSP DMA reads or writes,
  and must invalidate RSP outputs before reading them. List every CPU<->RSP shared buffer per case and how it is protected.
- Host tests: a synthetic schedule test per pipelined case (compiled with the host cc, like `test_ring_sched.c`) proving the
  dependency order (P1: V(h) after softmax(h) after K(h); P2: SwiGLU(k) after gate/up chunk k; P3: rows partition each matrix
  exactly once), and verifier accept/reject tests (wrong CRC, missing case, command count, two DMAs in flight, print in window).
- `scripts/check_icache_alias.py --pair attention:lrintf` must pass; record `scripts/audit_icache_hotset.py`.
- Session fit: estimate per ROM from X5 v3 timings, each session < 900 s. Telemetry SRAM payload ~31.9 KB per session:
  budget it; the verifier fails on `T64HW,TRUNCATED`.

## Deliverables
Sources `benchmarks/n64/w7_overlap_v1/`, builder `scripts/build_w7_overlap_v1.py` (builds both ROMs), runner
`scripts/run_w7_overlap_v1_physical.py` (`--rom a|b`), verifier `experiments/t64_quality/verify_w7_overlap_v1.py` + tests. Builds into
`/Volumes/NVM/Tensor64-Private/working/w7_overlap_v1/build_{a,b}_v1`. Receipt `docs/research_notes/2026-10-20_w7_overlap_build_receipt_v1.md`:
commits, ROM sha256s, per-case schedule (what overlaps what), shared-buffer protection list, CPU rows for P3, P5/CART IRQ
interaction, alias check, RDRAM per case, session-time estimates, test output, exact HIL commands
(`--output .../w7_overlap_v1/captures/<session>`). Any deviation from a case definition goes in a "Deviations" section at the top.
Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files,
`git commit -m "..." -- <paths>`, never `git add -A`; push to main; commit sources before building; verify the staged copies in
the build dir (telemetry, sc64aux and crash recovery must equal the live files, sc64aux at f9f8d2a or later).

## Amendment 2026-10-20 08:0x PDT (t64-codesign, after reading the worker cursor `2026-10-20_w7_overlap_worker_cursor_v1.md`)
The 32-row RSP granularity turned "1/32 of the rows" into 1/16 of Q/O/down and 1/4 of K/V (~1.6x the CPU MACs the panel
predicted). The panel's P3 predictions assume 1/32, so:
- `p3_cpu_share` (the scored P3) keeps the CPU share at ~1/32 of each matrix's MACs per token, using the worker's split blob
  (RSP rows [0, rows-32) + an independently tiled 32-row block): gate and up: the CPU computes the 32-row block every pass
  (exact 1/32). Q, output, down: the CPU computes the 32-row block on loops 0 and 2; on loops 1 and 3 the RSP computes it as
  a second command (average 1/32). K and V: no CPU share (RSP computes both blocks; K/V are 1.5% of body MACs, loop 0 only).
  Expected CPU MACs/token 786,432 vs exact 1/32 = 798,720 (-1.5%); record both in the manifest and the receipt Deviations.
- Keep the worker's uniform design as an extra, unscored case `p3_cpu_rows32` (32 CPU rows of every body matrix every pass) if
  ROM A still fits a session < 900 s; it shows the CPU-bound end of the split. Plan/command counts for both in the manifest.
