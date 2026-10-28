---
slice: OPR.99.0.2.2
candidate_sha: c9a8c226fe7939849b7a9e745576b01eeca30aab
artifact_type: guard
verdict: CONCERNING
money_evidence: Host tests and ROM build pass; unsupported standalone Tick cases
  still block physical execution.
self_check: I inspected the build receipt, host test log, and CLI smoke result;
  they support the host-only claims.
---

## Candidate and host build

- Candidate source commit: `c9a8c226fe7939849b7a9e745576b01eeca30aab`.
- Build ID: `c9a8c226f-2e4ce44de5b1`.
- Build receipt and ROM: `/Volumes/NVM/Tensor64-Private/working/rdram_stock_timing_probe/build_v2/`.
- ROM SHA-256: `7250981100672fe34b783922f2f618bc24d2ba391f2474fa663cad2d937613de` (540,672 bytes).
- Source digest: `2e4ce44de5b1018e65ac4ef0c36c0811e5fb2556b984fdfe764be0d04fe737c8`; physical runner SHA-256: `72829cb78ead3133ccd50b8211597804fb75e87a062b3a53538162b7f6bc1eb1`.
- The receipt says `dirty_sources=false`, `physical_run_performed=false`, 33 cases and 7 repetitions. Highest allocated ELF section ends at `0x26650`, below the `0x80000` heap limit. Build log contains no compiler warning or error.

## Verified host behavior

- `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v benchmarks/n64/rdram_stock_timing_probe/test_verify_capture.py` — 12 tests pass. Cases include missing raw RDRAM IDs, changed register state, altered ordered data CRC, forged caller-selected evidence class, mismatched build-receipt binding, and wrong SC64 readback.
- Strict CLI smoke check against this build: a synthetic 33-case capture is accepted only as `UNBOUND`; passing `--evidence-class MEASURED-PHYS` is rejected as an unknown argument.
- ROM protocol v2 captures raw RDRAM register IDs 2/3/4/5/6/8/9. Pinned libdragon source defines register 2 as DELAY and 5 as REF_ROW: `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/preview-39d0d6096130/boot/rdram.c:50-63`, revision `preview@39d0d6096130836a65710da6730290701d060272`. CPU read CRCs are computed in address order after the timed read windows.
- The strict verifier derives `MEASURED-PHYS` only from a complete runner record tied to the build receipt, exact ROM hash/size, expected console identity, upload log, SDRAM offset-0 ROM readback, and capture log. These checks were exercised with host fixtures; no real runner record was produced.

## Tick preregistration capability gap

- The frozen file `docs/research_notes/rdram_stock_timing_prediction_v1.json` labels its bands `ANALYTIC_COUNT_TICK_BOUNDS` and `sim_tick.status=not_applicable`. Its numbers remain prior-anchored analytic bands, not SIM-TICK.
- Current Tick `Machine` schedules aggregate CPU intervals and PI/RSP requests with supplied durations (`codesign/event_sim/engine.py:49-140`). Its trace vocabulary is token/runtime-operation oriented (`codesign/event_sim/trace.py:10-31`). The address-based D-cache model explicitly limits its output to cache event counts, not physical miss counters or cycle predictions (`codesign/event_sim/cache_sim.py:397-413`). There is no supported standalone CPU RDRAM row-hit/miss, cache-fill, or these PI/SP microbenchmark input/output path in the current prediction generator.
- Feeding measured Count durations back as simulator inputs would replay an assumption, not make a forecast. The smallest honest boundary is a separately calibrated RDRAM resource/event model with row/bank state, CPU cache state and PI/SP DMA request events; validate it on held-out physical cases before registering its prediction.

## Physical status and limits

No console or SC64 lock was used, no physical capture or upload/readback was produced, and no N64 performance result is established by this candidate. Slice 02 still says no registered Tick prediction, no run. Keep the physical baseline blocked until the Tick capability gap is addressed and a valid prediction is committed before the run. This artifact establishes host build and verifier behavior only.
