# Numerics topics — initial assessment

Tick counts below are event counts in the incomplete steady-state graph emitted
by `inventory.py`, not measured primitive counts. All ms/token stakes below are
**UNPRICED**: the current service catalog supplies no prices for these events,
and inclusive waits/overlap cannot be summed to produce token wall time.

Tick **time** conversion is still provisional: the operator-specified 62.5-MHz
rate conflicts with the SDK NTSC CLOCK at 60.85 MHz, SGI's 62.5-MHz RSP nominal,
Nintendo's 62.5-MHz RCP specification and the 62.6-MHz draft. The RSP COP0
counter is `$c12` (`CMD_CLOCK`, CPU view `0x04100010`), not register 11
(S326,S478,S480,S488,S489,S493; see
`audit_b7bk12/RESEARCH_INTEGRATION.md`).

| Topic | Status | Assessment / evidence | Tick stake |
|---|---|---|---|
| CPU–RSP handoff / polling vs interrupts | needs a console probe | The token DAG models 503 `rsp_submit`, 200 `rsp_syncpoint_issue` and 200 `rsp_syncpoint_wait` events; they are not one-to-one handoffs, and the zero-resource waits are dependency barriers, not a priced CPU poll. `tile_epilogue.h:g3_tile_epilogue` also polls a volatile tile counter before each output invalidate. Batching or overlapping handoffs could help, but neither benefit nor interrupt overhead follows from the count. Compare actual poll/interrupt end-to-end including setup, serialization and lost overlap before changing policy. | UNPRICED ms/token |
| D-cache maintenance / direct cache ops | needs a console probe | The DAG contains 1,234 invalidate, 486 writeback and 21 writeback-invalidate events; no event is priced. `attention_pipeline.h:g3_attention_pipeline` writes back weights before submission and invalidates DMA results after waiting; `tile_epilogue.h:g3_tile_epilogue` invalidates before consuming each completed tile. NEC VR4300 family manual U10504EJ7V0UMJ1, 7th ed., CACHE instruction table pp. 402–404 documents Create_Dirty_Exclusive and hit writeback/invalidate. It does not establish that replacing any particular runtime maintenance is safe or faster: dirty neighbors, full-line overwrite, aliases and DMA ownership need checking. Measure representative alignments and lengths before deciding whether coalescing or direct CACHE instructions help. | UNPRICED ms/token |


| DMEM / IMEM residency and overlays | needs a console probe | `rsp_scaled_i4_sched.S` declares a saved-state region and documents command-local activation caching; `tile_epilogue.h` waits for command completion before overlay reuse. Nintendo *Programming Manual* NU6-06-0030-001G draft, p. 135 and RSP overview p. 44, describes separate 4 KiB IMEM and DMEM. Fusing epilogues could reduce round trips, but overlay instruction footprint, buffer ownership and measured setup costs determine the result; the G3 DAG leaves internal SP DMA opaque. Compare same-output resident versus reloaded variants on console. | UNPRICED ms/token |
| Runtime memory high-water telemetry | needs a console probe | The exact-G5L2 B1 physical capture reports a sampled 8,273,224-B RDRAM high-water, 6,724,144-B heap peak and 255/255 heap/stack canaries (ROM `2ca41645…`, ELF `f1d1685c…`), but the metric is `RDRAM size - heap total + heap used` sampled once per token, not continuous occupancy, and the canaries bound a 64-KiB stack region rather than measure stack depth (S463–S466). A separate 14,144-B paint-run stack depth is a different ROM (S467). libdragon's `sys_get_heap_stats` exposes current heap use only (`mallinfo().uordblks`), with no peak or stack field (S496–S497). Continuous and transient peaks and actual stack high-water need a finer receipt. | UNPRICED ms/token |
| TMEM as direct CPU/RSP scratch | not relevant | Nintendo *Programming Manual* NU6-06-0030-001G draft, pp. 239–240 describes the RDP texture-load and rasterization route to 4 KiB TMEM, not an extra CPU/RSP-addressable DMEM bank. It is therefore not a drop-in extension for these kernels. An indirect RDP table or rendering experiment is a different, currently unpriced question, with data movement and contention to include; this assessment does not claim such a route is impossible. | UNPRICED ms/token |
| VR4300 / RSP pipelines | needs a console probe | `codesign/pipeline/cpu.py` requires explicit per-opcode FPU occupancy; `codesign/pipeline/rsp.py` models hazards with explicit uncertainty. Neither by itself supplies a calibrated G3 token trace. RSP assembly in `rsp_scaled_i4_sched.S` contains `vsar` and staged vector loads, but static source occurrences are not dynamic cycles or a dual-issue utilization measurement. Collect executed instructions, dependencies, and measured service before valuing reordering, accumulator access or SU/VU overlap. SGI p. 68 defines `vsar` as reading the selected ACC slice to `vd` **and writing that same slice from `vs`**, so model it as read+write with a write-back/RAW hazard rather than a read-only accumulator read (S326; see `audit_b7bk12/RESEARCH_INTEGRATION.md`). | UNPRICED ms/token |
| RDRAM bank and page behavior | needs a console probe | The current Tick token inventory has 20 conditionally priced PI-weight transfers, but their isolated raw-DMA service model explicitly excludes cache and contention (`codesign/tick_e2e/service_catalog.py`); it does not identify an N64 bank/page mapping. Altering format or residency changes traffic, so test relevant strides and concurrent CPU/SP/PI accesses on the target console rather than extrapolating a cart-SDRAM row size to RDRAM. | UNPRICED ms/token |

The cache API correctness warning is also in Nintendo *Functions Reference*,
`os/OS_DCACHE_ROUNDUP_ADDR.html` (HTML page-set revision unresolved): CPU data
sharing a dirty line with external DMA can be lost. Manual/source behavior is
not a physical timing measurement. There is no ranking of opportunities until
service costs and overlap are calibrated.

The `n64-numerics` skill identifies an existing isolated physical SP DMA
capture: 1 KiB 158–173 CP0 ticks and 4 KiB 546–568 ticks, and 512 × 1 KiB
SP transfers under concurrent 256 KiB PI with SP slowdown 1.038–1.060×.
Source: `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md`, B-P2.
These are measured aggregate transfers in that capture, not gate-kernel,
handoff, cache-maintenance, or arbitrary-size service prices. In particular
they cannot price the candidate's 1,032-byte transfer by rounding to 1 KiB or
resolve overlap; the service catalog has no applicable calibrated gate model.

## Numerics design A: IR proposals

- **NumberFormat: adopt incrementally.** `FixedPointFormat` records dyadic storage,
  zero point, quantization rounding and overflow; it is optional metadata, not
  a complete kernel contract or a claim of numerical equivalence.
- **TensorRep: defer.** Operand-specific packing, placement, alignment and
  lifetime must be reconciled with existing region leases before they can be
  authoritative; a single event format cannot describe all operands.
- **KernelVariant: defer.** Existing alternatives and service references express
  choice, but a typed kernel contract requires calibrated costs and explicit
  input/output contracts, neither of which this metadata supplies.
- **TransferEvent: defer.** Existing transfer/cache events retain their resource
  and lease semantics; introducing a separate type without integrating the
  compiler and ownership rules would suggest unsupported scheduling fidelity.
- **Separate unit from resource: adopt existing approach.** Unit is descriptive;
  shared physical resources, not unit labels, constrain overlap.
- **Version the integer oracle: adopt.** A changed fixed-point algorithm cannot
  claim bit identity to the historical float oracle; quality comparison is a
  separate concern. No new whole-model integer oracle is implied here.
- **27.1 ms/token savings estimate: do not treat as measured.** It depends on
  unbound costs and overlap; current per-topic stakes remain unpriced.
