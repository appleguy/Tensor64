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

## Correction (physical frame 864, 1a0de3f2, console PNG screenshot-261111154528)
- Console frame 864 of the phase-tint-fixed ROM still shows hard rectangles/vertical stripes; matches Ares. So the phase-wrap tint was not the (only) cause of the rectangles.
- Likely cause (from code read, not yet measured): fine rule `matches||nucleate` (fine_world.h:88, rsp_fine_vec2.h:87) is threshold-1 Moore growth. Any one ahead neighbour advances the cell, so fronts grow at Chebyshev speed 1/step: squares/rectangles, octagons from mixed seeds. With 16 phases and energy kick 45+20*matches, fronts of different generations stack as nested rectangles (the "terraces"). Energy afterglow (13/16 decay) leaves the nested boundaries sharp; the macro light is the only smooth term.
- Not yet done: isotropic fix. Options (all change the RSP oracle, so lf2_oracle + rsp_fine_vec2*.S must change together): (a) require matches>=2 for non-seed cells, (b) per-cell hash gates diagonal neighbours 50% of steps (isotropises Chebyshev to ~Euclidean), (c) blur energy in the display decode only. (c) is host/CPU-only and safe; (b) is the physics fix. Next pass: host-simulate (b) in life.py/test, compare front shape, then port to lf2_oracle and the .S.

## Host front simulation (front_sim.py, 129x129 torus, 1 seed, 40 steps)
Diag/axis front radius: Moore threshold-1 = 1.412 (square); diagonal neighbours gated p=0.5 -> 1.219; p=0.4 -> 1.186; p=0.3 -> 1.104; p=0.25 -> 1.078; p=0.2 -> 1.054; p=0.15 -> 0.999; p=0.1 -> 0.979.
Confirms square fronts from the Moore rule. Recommended physics fix: orthogonal neighbours always count; a diagonal neighbour counts only when a per-cell,per-generation hash has (h&7)==0 (p=0.125..0.15). Needs the same hash bits in meta (lf2 input bit 9), C oracle, lf2_oracle and the .S; bit-exact tests then re-run.

## Result: diagonal gate (ca6964bb) in Ares
group4_v30_checked (sha256 df36cd015c1d71c9e07a7188e1326e9ae0eed88af38f38601d79e4c853a525cd, LIFE_RSP_VALIDATE oracle build) ran to frame 864 with no halt. Frame 864 shows smooth round fronts: the rectangles, vertical bars and terraces are gone (/Volumes/NVM/AI_Agent_Runtime/tmp/nl_v30/frame_000864.png). Look change: background is more uniform magenta; tune gate p / kick if the owner wants more texture.

## Texture stage timing (+13.1% in v30)
In physical run `neural-life-v30-png-20261112T001046Z`, texture ticks rose from 962,944 to 1,089,034 (+126,090 ticks, +13.09%).
Cause: `LIFE_PHASE_ENERGY_GATE=1` scales tint by energy per cell in `main.c:812-818`:
`(int16_t)energy[y * W + x] * (int16_t)tint >> 8` across all 512x240 = 122,880 texture cells.
126,090 ticks / 122,880 cells = 1.026 CPU COUNT ticks (~2 cycles) per cell.
This is entirely CPU per-cell math in the artifact-fix energy gate, not RSP fine-kernel regression.

### Texture optimization fix
In `life_light_rows.h:21`, replaced `(life_phase_tint(phase) * (int)energy) / 255` with fixed-point `(t * (e + (e >> 7))) >> 8`.
This maps 0 -> 0 and 255 -> tint exactly, eliminating the dual-MULT MIPS division sequence per cell on VR4300 (down to 1 MULT, 1 shift, 1 add, 1 final shift).
