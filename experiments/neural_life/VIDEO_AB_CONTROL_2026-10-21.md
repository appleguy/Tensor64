# Neural Life black-video A/B: unchanged Neural Dream control (2026-10-21 PDT)

## Owner-observed symptom and explicit control

Owner saw **240p mode detected but a black television** during multiple
Neural Life ROMs, including the 256x240 CPU-only scanout variant. Owner
requested an **older, previously visible Tensor64 visualizer** as a
control, then a comparison against Neural Life.

At approximately **15:12:58–15:14:00 PDT**, on original N64 +
Expansion Pak + SC64 SCv2, under `sc64_session` with a `neural-life`
reservation, we ran the **unchanged, existing Neural Dream Sculpture 2D
ROM**: `experiments/neural_dream_sculpture/dream_v2_2d_only.z64`,
SHA-256
`535d972a39b9df07dc3ff489f4f1fe2cb2d06ec4af5be3701317c02e2390c2c5`.

Private exact-source physical evidence:
`/Volumes/NVM/Tensor64-Private/working/neural-life-control-dream-2d-visible-20261021-1512/`.
Guest `DREAM,FRAME` monotonically advanced to 3,600 at approximately
60 FPS, `meta.json.status=captured`, no logged guest exception,
console parked afterward, no lock or reservation left.
**This verifies code execution and frame submission, NOT external TV
visibility. Owner's observation during the control run is still pending.**

Preceding Neural Life on-console runs:
- CPU VI-only color bars, 256x240, single FB, v10, ~70 s,
  352 heartbeat ticks and no logged crash, but owner did not report
  seeing output.
- Actual CPU-drawn Neural Life, 256x240, single FB, no RDPQ, v11,
  85 s, 384 frame iterations and 192 sim steps, no logged crash.
  Physical exact ROM SHA-256
  `0bb1d51a75bac08de57191313f9d362434b732096c4ad6101db2bdc1350e36c0`.
- v11 replay at 15:10 was **interrupted early at owner's request**
  after they confirmed black screen/240p signal. SIGINT triggered
  the lock manager's guaranteed physical-console park. Evidence
  directory:
  `.../Tensor64-Private/working/neural-life-visible-v11-viewing-20261021-1510/`.
  Interrupted runs are not called clean full sessions.

## Code-derived differences, not yet root cause

| Axis | Unchanged Neural Dream control | Neural Life v11 CPU video |
| --- | --- | --- |
| VI resolution | **320x240, 240p** | **256x240, 240p** |
| Pixel format | 16-bit RGBA5551 | 16-bit RGBA5551 |
| Display buffers | **3** framebuffer surfaces | **1** framebuffer surface |
| Separate Z | **1 x 320x240x16** | **none** |
| Display memory | **600 KiB** FB + Z | **120 KiB** framebuffer |
| Drawing | RDPQ textured 2D geometry, TLUT | CPU directly writes scanout buffer |
| Present | `rdpq_detach_show()` every frame | `display_show()` **once**, then CPU writes same uncached surface |
| Geometry | Dream NCA and palette cycling | Neural Life 32x32 8-channel hybrid NCA and palette |
| Actual HDMI observation | Pending for this repeat | Black, owner explicitly confirmed |

Reference source:
`experiments/neural_dream_sculpture/main.c:507,532-589` and
`experiments/neural_life/main.c:578-670`.
Both initialize libdragon video in RGB16 `FILTERS_RESAMPLE` mode.
Actual libdragon `display_show` enqueues an already locked surface for
VI; it is not itself an external-video capture or proof of visible pixels.

## Most useful next test conditioned on owner's result

- **If old Dream WAS VISIBLE:** the TV/console can display 320x240p.
  Try the newly built **320x240, single-buffer CPU Neural Life v12**
  next (same resolution, different renderer + buffer count), then if
  needed one 320x240 triple-buffer RDPQ test or a VI register snapshot,
  isolated to Neural Life. Do not abandon the 120 KiB minimum production
  goal merely to match Dream; use a temporary diagnostic build if needed.
- **If old Dream ALSO BLACK:** do **not** label it a Neural Life
  regression. First perform an **actual console power-off/on**, not
  just SC64 AUX reboot, then rerun the same frozen Dream ROM. The
  co-design lead's R-P3 Pak experiment on 2026-10-21 tried an unsafe
  combined RAS_INTERVAL setting and caused 25 guest crash/reboots
  (though each IPL3 boot logged the normal RAS value). A residual
  hardware state is *possible, not proven*. Inspect the video converter,
  cable and TV input if Dream still shows black after cold boot.
  A 512x480i Neural Life ROM also ran with no logged crash while the
  owner reported no picture, so the 240p standard alone cannot explain
  all observations.
- **If control was missed:** repeat the exact old Dream ROM for an
  explicitly observed viewing window; don't make hardware changes
  based on what USB logs suggest.

### Prepared, emulator-only 320x240 single-buffer comparison

`experiments/neural_life/neural_life_cpu_320_v12.z64` built with
`LIFE_COMPACT_VIDEO=0 LIFE_CPU_ART=1 LIFE_FRAMEBUFFERS=1`.
SHA-256
`102fb0b7301842eee35cfa406259f69e992ea66ee776882df5320a7adc8d58e2`.
Ares ran for 8 seconds without a reported crash and advanced to
frame 72. It logs 320x240, 153,600-byte 1-FB graphics, 0 depth.
**Not yet physically executed, not yet video-visible qualified.**
It is a conditional diagnostic, not a promoted improvement.

## Safety

All guest captures stay private; neither Dream source nor other
agents' changes were modified. Old ROM ran under exact SHA,
shared lock, reservation, and bounded park. No live console session
was left running when the owner was asked for screen feedback.
