# Tick prediction registered before any probe: A' (10 blocks, FFN 1152) against the production shape (t64-codesign, 2026-10-25 10:41 PDT)

Chosen from the open question of `2026-10-25_tick_reprice_coverage_geometry_shapes_v1.md`: use the lowest-cost fallback A' (5 groups x 2 layers x 2 loops, width 512, FFN 1152) instead of building the odd-eleventh-block extension first. A' stays inside the calibrated shape generator, so it isolates the FFN-width effect of the geometry thread's first pair (A against D). Sum stays frozen; Tick is the only simulator used.

## Command (CPU, one thread, niced, 1.4 s wall; nothing physical)

```
cd /Volumes/NVM/AI_Coding_Projects/Tensor64   # HEAD 6f176d0b; codesign/event_sim last changed e4ce914c
PYTHONDONTWRITEBYTECODE=1 nice -n 10 /Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python -m codesign.event_sim.predict \
  --shapes /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/tick_aprime/shapes.csv --out /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/tick_aprime/out
```

shapes.csv (sha256 `6b55db05a33568b2962605b0e21d7a935a844d41cf1b5fe4353ea5732243a879`): `name,groups,loops,ffn,pi` rows `D_prod_g5l2_f1344,5,2,1344,fast` and `Aprime_g5l2_f1152,5,2,1152,fast`. Output `predictions.json` sha256 `4ba1a191e771d00afd08e314ffeb9872cd11db8f84a96a1b56ef94afabf440c3`, `predictions.csv` sha256 `4a3ec02a20c77c0864e78197d8d2fa66411b19ff0551812b0a96959fffdca990` (deterministic; rerun reproduces them).

## Registered numbers (SIM-TICK, fast PI, hold policy, steady state)

| shape | ms per token | interval | tok/s | evidence label | CPU / RSP / PI / SD ms | binding | trunk bytes |
|---|---|---|---|---|---|---|---|
| D production-like (FFN 1344) | 836.201 | 826.92 - 847.26 | 1.196 | HELD-OUT-VALIDATED (heldout pifast_v2 PASS) | 358.30 / 471.59 / 712.81 / 6.74 | RSP | 35,586,048 |
| A' (FFN 1152) | 774.476 | 743.28 - 805.67 | 1.291 | EXTRAPOLATED | 341.86 / 426.34 / 635.97 / 6.74 | RSP | 32,636,928 |

Predicted difference A' minus D: -61.7 ms per token (-7.4%). The two intervals do not overlap (A' tops out at 805.67 ms, D starts at 826.92 ms), but the A' interval is EXTRAPOLATED (the FFN scaling in `capacity.scale_dense_calibration` is calibrated at 1344 only and scales stage times and PI bytes linearly), so a probe that lands outside 743 - 806 ms refutes the FFN scaling, not the console. D's 836.2 ms is the Tick value for the matched shape; the measured plain fast-PI figure quoted in the coverage note is 839 ms.

## What this does not do

No ROM exists for A'; no probe has run. The prediction is registered here first so a later A' probe is a held-out test of the FFN scaling. Shapes B, C, D-looped and H still need the named Tick extensions of the coverage note. Capacity numbers are ANALYTIC-ONLY (printed by the tool). Hand-off: none (CPU lane; a console slot needs the SC64 lock and an A' build, neither requested).
