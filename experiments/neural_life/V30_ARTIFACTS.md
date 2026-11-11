# V30 artifacts, frame 000864

Evidence: `/Volumes/NVM/Tensor64-Private/working/neural-life-v29-group4-tv-20261111T201357Z/owner_tv_photo_artifacts_20261111.jpg`.
Observed: hard rectangles/vertical bars inside soft glow, terraced 45-degree fronts, faceted diamond blob, faint dotted vertical seams.

## Verdict per artifact
- Terraced 45-degree fronts and faceted diamond: **intended**. The tissue rule advances a phase when any of the 8 Moore neighbours is one ahead (`rsp_fine_vec2.h:79-88`); Moore growth has octagonal fronts and 1-cell terraces. V20/V29 notes call the 8-lane neighbour comparison the real biology.
- Rectangles / vertical bars inside glow: **unintended display decode, not biology**. The tint term `((phase&15)-7)*4` jumped by 56 when the 0..15 phase counter wrapped 15 -> 0, producing hard-edged phase-wrap contours (bars/blocks) across soft glow. Fix: `life_phase_tint()` uses a smooth 16-step triangle with the same +-28 amplitude (`life_light_rows.h:10-21`), so the wrap has no step. The optional `LIFE_PHASE_ENERGY_GATE` also scales tint by energy and zeroes it at zero energy, keeping full amplitude at full excitation.
- 24-row horizontal seams: partially intended. One contiguous 24-row VI band is updated per display iteration (10 bands, `main.c:1483-1508`); bands show generation g and g-1 during a generation. This is the documented banded scanout cadence, not a numerical halo bug: every tile of a band packs the same immutable `micro_phase[micro_current]` snapshot.
- Faint dotted vertical seams every 64 cells: **open**. Halo packing wraps correctly at tile edges (`rsp_fine_vec2.h:31-37`), so the remaining suspect is the two-slot SP submit path (`main.c:857-896`) or 480i field handling, not the 8-neighbour rule. Needs an Ares capture at frame 864.

## Fix in this pass
`build_v29_cpu.py` adds `group4_v30` and `group4_v30_checked` with `LIFE_RSP_V30=1` and `LIFE_PHASE_ENERGY_GATE=1`, so the v30 ROM carries the gate fix. Host test `test_light_rows.py` checks gate endpoints (energy 0 -> 0, 255 -> original amplitude).
Ares headless frame grab at frame 864 verified:
- Baseline v29 group4: `/Volumes/NVM/Tensor64-Private/working/ares-frame-grab/20261111/neural_life_v29_group4/frame_000864.png` (sha256 `7ce14c70eef99a292b11606cb86e7708885e90b26b566374e65791d5e0cb2ac3`).
- With periodic tint fix (group4_png): `/Volumes/NVM/Tensor64-Private/working/ares-frame-grab/20261111/neural_life_v29_group4_png/frame_000864.png` (sha256 `b5ec56440131db5dbaa74deab56074772b72077150d2e95ae1e1e2472d3f52d8`).
83,307 channels changed (8.5% of pixels); 56-unit wrap jump removed across active tissue without disturbing Moore growth patterns.
