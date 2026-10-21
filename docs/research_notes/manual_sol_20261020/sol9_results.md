# SOL9 results and turn checkpoint (2026-10-20)

## Turn 1: read/model, HOST analyses of existing MEASURED-PHYS

**Status:** completed first increment. Physical-console work: **NONE** in SOL9; no reservation, no SC64 session, no ROM upload, no RI/RDRAM register writes, no per-device timing sweep. No new physical run claims.

- **MEASURED-PHYS, reused:** B-P2 v2 `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261020-0137-bp2v2/`, physical geometry and VI-off controls; B-P2 s1 `.../20261020-0114-bp2/`, row/stride and PI-SP same-bank contention. Original proofs are in `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md` (not re-run).
- **MEASURED-PHYS, reused:** `/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/run_r1_mode_1/strict.json`, `run_r1_mode_2/strict.json`, `run_r1_mode_3/strict.json`, `run_r1_mode_0/strict.json`, `run_r2_mode_1/strict.json`, `run_r2_mode_2/strict.json`; physical decoder bit-exact runs, not SOL9 runs. VI off ~438.52 ms/token; on 320-wide +1.4216 ms (+0.324%, paired n=2); on 640-wide +4.3565 ms (+0.994%, paired n=1). No inference about safe timing writes.
- **HOST/ANALYTIC:** `benchmarks/n64/sol9_rdram/rdram_cost_model.py` converts the existing CPU open-row hit (~344 ns), same-bank miss increment (+80.2 ns), cache line fill (~413.5 ns/16B), SP-DMA 1/4 KiB anchors (157.8/547.0 Count ticks), nominal 4 ns channel-cycle equivalents, VI tax and PI/SP bank contention into a minimal transparent prediction API. The 1/4-KiB linear DMA fit has 28.0667-tick intercept and 0.1266927 ticks/B slope; projected asymptote 370 MB/s is **not a separately measured bandwidth result**. Refresh/turnaround/RI packet latency remain unidentified.
- **HOST:** `python3 -m unittest -v test_rdram_cost_model.py`: 6/6 passed on Mac Pro. Physical hardware was untouched.
- **SOURCE/DATASHEET/EMULATOR:** Exact source, manual and emulator locators, distinctions, timing-tier constraints and the read-only profiling plan are in `sol9_source_model.md`.

## Decision

Retain the nominal boot RI and per-device registers. Do not claim Pak needs special placement or aggressive timing: all four dies currently have identical register timings and VI-blanked observed performance. Headless VI blanking is already confirmed to save ~0.32% versus 320-wide VI or ~0.99% versus the single 640-wide VI control. Separate concurrent PI landing bank/die from the SP-weight DMA bank when layout permits. Next highest-information work is direct SP-DMA wait attribution and CPU cache/row-behaviour controls on the *real decoder*; the effective model alone cannot predict a safe RI tuning gain.

**Next (turn 2):** Build a SOL9-scoped *read-only* decoder profiler. First freeze stage/DMA predictions with numerical intervals and commit before any new hardware run; verify independent CPU/RSP timing capture integrity and output CRC offline; request an exclusive hardware reservation only after current owners release the console; enforce global >=60-s gap and return SC64 promptly after capture.

**Blocked:** No Tier C writes until owner explicitly confirms they are physically at the console and able to press Reset after reviewing a recovery description. No Tier B tuning in this turn. Profiler attribution is incomplete and remains an open question.

Status (for lead):
- **Done:** source inventory, physical reuse, effective cost model, six passing host tests.
- **Next:** frozen read-only decoder RDRAM/SP-DMA profiling probe and physical validation.
- **Blocked:** Tier C needs human-at-console confirmation; no stop-rule determination until profiling plus two tuning increments.
