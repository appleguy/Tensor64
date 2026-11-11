# Numerics topics — initial assessment

Tick counts below are event counts in the incomplete steady-state graph emitted
by `inventory.py`, not measured primitive counts. All ms/token stakes below are
**UNPRICED**: the current service catalog supplies no prices for these events,
and inclusive waits/overlap cannot be summed to produce token wall time.

| Topic | Status | Assessment / evidence | Tick stake |
|---|---|---|---|
| CPU–RSP handoff / polling vs interrupts | needs a console probe | The token DAG models 503 `rsp_submit`, 200 `rsp_syncpoint_issue` and 200 `rsp_syncpoint_wait` events; they are not one-to-one handoffs, and the zero-resource waits are dependency barriers, not a priced CPU poll. `tile_epilogue.h:g3_tile_epilogue` also polls a volatile tile counter before each output invalidate. Batching or overlapping handoffs could help, but neither benefit nor interrupt overhead follows from the count. Compare actual poll/interrupt end-to-end including setup, serialization and lost overlap before changing policy. | UNPRICED ms/token |
| D-cache maintenance / direct cache ops | needs a console probe | The DAG contains 1,234 invalidate, 486 writeback and 21 writeback-invalidate events; no event is priced. `attention_pipeline.h:g3_attention_pipeline` writes back weights before submission and invalidates DMA results after waiting; `tile_epilogue.h:g3_tile_epilogue` invalidates before consuming each completed tile. NEC VR4300 family manual U10504EJ7V0UMJ1, 7th ed., CACHE instruction table pp. 402–404 documents Create_Dirty_Exclusive and hit writeback/invalidate. It does not establish that replacing any particular runtime maintenance is safe or faster: dirty neighbors, full-line overwrite, aliases and DMA ownership need checking. Measure representative alignments and lengths before deciding whether coalescing or direct CACHE instructions help. | UNPRICED ms/token |

The cache API correctness warning is also in Nintendo *Functions Reference*,
`os/OS_DCACHE_ROUNDUP_ADDR.html` (HTML page-set revision unresolved): CPU data
sharing a dirty line with external DMA can be lost. Manual/source behavior is
not a physical timing measurement. There is no ranking of opportunities until
service costs and overlap are calibrated.
