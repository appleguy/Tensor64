# V30 artifacts, frame 000864

Evidence: `/Volumes/NVM/Tensor64-Private/working/neural-life-v29-group4-tv-20261111T201357Z/owner_tv_photo_artifacts_20261111.jpg`.
Observed: hard rectangles/vertical bars inside soft glow, terraced 45-degree fronts, faceted diamond blob, faint dotted vertical seams.

## Verdict per artifact
- Terraced 45-degree fronts and faceted diamond: **intended**. The tissue rule advances a phase when any of the 8 Moore neighbours is one ahead (`rsp_fine_vec2.h:79-88`); Moore growth has octagonal fronts and 1-cell terraces. V20/V29 notes call the 8-lane neighbour comparison the real biology.
- Rectangles / vertical bars inside glow: **unintended display decode, not biology**. The tint term `((phase&15)-7)*4` (`main.c` write_fine_texture_band) is applied even where `fine_energy` is near zero, so cleared/stale phase cells show hard phase-quantised bars and blocks. `LIFE_PHASE_ENERGY_GATE` scales the tint by energy and zeroes it at zero energy (`life_light_rows.h:11-14`), keeping full amplitude at full excitation.
- 24-row horizontal seams: partially intended. One contiguous 24-row VI band is updated per display iteration (10 bands, `main.c:1483-1508`); bands show generation g and g-1 during a generation. This is the documented banded scanout cadence, not a numerical halo bug: every tile of a band packs the same immutable `micro_phase[micro_current]` snapshot.
- Faint dotted vertical seams every 64 cells: **open**. Halo packing wraps correctly at tile edges (`rsp_fine_vec2.h:31-37`), so the remaining suspect is the two-slot SP submit path (`main.c:857-896`) or 480i field handling, not the 8-neighbour rule. Needs an Ares capture at frame 864.

## Fix in this pass
`build_v29_cpu.py` adds `group4_v30` and `group4_v30_checked` with `LIFE_RSP_V30=1` and `LIFE_PHASE_ENERGY_GATE=1`, so the v30 ROM carries the gate fix. Host test `test_light_rows.py` checks gate endpoints (energy 0 -> 0, 255 -> original amplitude).
Framebuffer readouts before/after (parse_framebuffer.py at frame 864) are still to be captured in the Ares pass.
