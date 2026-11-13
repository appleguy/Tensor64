Incomplete: pass 1; mapped E1–E13 to primary/manual or local-artifact evidence where available; saturation not met.
Integration target: b-7bk.12. Read first: `SOURCES.md` (source ledger, claim matrix, operation/format/placement map, Tick/CP-SAT interpretation).
Commit: `ae1e83d4` adds the evidence matrix; test: `PYTHONPATH="$PWD/.venv/lib/python3.14/site-packages" /Volumes/NVM/AI_Agent_Runtime/python/tick-cpsat/bin/python -m unittest codesign.numerics_v1.test_router_gate codesign.numerics_v1.test_inventory` — 13 passed.
Confirmed: VR4300 documented FPU delays/cache geometry and Create_Dirty_Exclusive semantics; RSP fixed-point/vector widths, DMA constraints; TMEM is RDP storage with a constrained RDP-copy counterexample. These do not establish workload speed.
Unresolved: per-op/dual-issue timing, actual guest DMEM/IMEM coexistence, RSP reciprocal error for target ranges, RDRAM/cache/handoff costs, useful TMEM compute/readback, G3 Tick prices and full-router quality/performance. Hardware-only checks remain prohibited here.
Next: continue primary-source and counterexample passes; record saturation only after two consecutive topic passes add no conclusion-changing evidence. No adoption decision or external integration action taken.
Next-difficulty: 4.0 — multiple interacting numeric paths, placement limits and unpriced Tick services remain.
