# data_cache_hit_invalidate audit (t64-lead, Claude, 2026-12-01)

Scope: live sources that current ROMs build from: pebble25_demo (base/chat visit ROMs) and
rsp_multipos_i4_probe (q6 gate). `git grep` finds 2,669 hits in total. 944 are in frozen `codesign/` source
snapshots, which are evidence and are never rebuilt. The other ~1,178 are in older `benchmarks/` probes and are not audited here.
Evidence class: static code review (no runtime claim).

libdragon rule: `data_cache_hit_invalidate` asserts that start and length are 16-byte aligned (otherwise it
would discard neighbouring dirty data). `data_cache_hit_writeback_invalidate` is the safe form before a DMA.

## pebble25_demo/main.c: OK
- All PI DMAs use writeback+invalidate *before* `dma_read_async` (lines 139, 150, 205) and never invalidate afterwards.
  The rule is stated in the comment at lines 130-133.
- Parity-mismatched transfers bounce through `g_bounce[512]`, which is aligned(16).
- **Risk for the pending double-buffer DMA work (t64-pipeline lane):** while slab N+1 is in flight, the CPU must not
  read or write any cache line overlapping slab N+1. This includes a shared line at the slab boundary; a CPU access there
  would refill the line with stale data or write back over the DMA data. Fix: give each slab buffer its own allocation,
  16-byte aligned and padded to a multiple of 16 bytes.

## rsp_multipos_i4_probe (q6): OK
- Every invalidated buffer (`output`, `production_raw`, `output_planes`, `trace_states`, mailbox records) is a
  static array with `__attribute__((aligned(16)))`, invalidated over its whole `sizeof`.
- Pattern: writeback_invalidate before submit, then invalidate after `rspq_wait`/`dma_wait`. That is correct for
  whole-buffer aligned ranges. `test_q6_boot_stages.py` pins the ordering (wait before invalidate).

No defects found in the audited files.
