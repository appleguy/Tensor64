# Neural Life: two-minute physical N64 viewing run (2026-10-21 PDT)

## Result: PASS, with a candid visual limitation

**The v7 ROM ran continuously for about 127 seconds of actual animation**,
completed 4,560 guest-submitted frames / 760 simulation updates,
captured a checksummed N64 RDP framebuffer sample at guest frame 4560,
and exited through `sc64_session` park cleanup without a guest error.
The host capture session spanned 14:07:40–14:09:50 PDT including boot,
USB logging and park. It did **not** remain displayed or reserve the
console afterward. Final `sc64_reserve.py status`: no lock holder and
no reservation.

The user requested a longer ROM run and further framebuffer refinement.
Ares was used independently for a 12-second boot/simulation smoke before
the final physical run. Do not confuse those emulator measurements with
physical-console timing.

**Physical ROM:** `neural_life_capture_2min_v7.z64` with
`LIFE_CAPTURE_PIXELS=1`, `LIFE_CAPTURE_AT=4560`,
`LIFE_CAPTURE_SERIES=0`, 256 Q8.8 motes, 32x32 CI8 texture,
eight chemical state channels and an 18→40→8 neural model,
with one-quarter of cells given a learned update per neural tick.
The remaining cells use procedural reaction–diffusion.
ROM SHA-256:
`00c6e16b31f11555d2758e469fd6ebaa27fb4e390cb4e27d659b0e4ec60cda52`.

## Evidence: physical N64, not emulator

**Raw immutable capture** (outside Git):
`/Volumes/NVM/Tensor64-Private/working/neural-life-physical-v7-2min-20261021/`

- `meta.json`: status `captured`, identified SC64 v2.
- `upload.log`: physical deployment receipt.
- `usb_log.txt`: **38** sequential 120-frame guest markers,
  120 through 4560; SHA-256
  `6e4868bc928a69b53c8c58b3bf0e735c3089a43c48188ea8edac10564aada94e`.
- **35.896 FPS**, independent host-USB timestamp rate measured across
  4,440 submitted frames (not a VI/HDMI frame-rate measurement).
  Final interval guest CP0: model + texture ~**16.556 ms**/frame;
  frame interval ~**27.814 ms**. Neither separates independent RSP/RDP
  utilization.
- The final sampled framebuffer is 80x60 RGB5551 (every fourth
  position in a 320x240 RDP framebuffer), expanded nearest-neighbor
  for viewing. All **120 40-pixel half-row records** verified, XOR
  `00004736`, **265 unique RGB5551 colors**; no logged
  `T64BENCH,CRASH`.
- Image SHA-256:
  `8ed57ad88c1d718c7f509c582e70d260250f9d19e24e455ea98c59c9ae90e741`.
  Offline independent decoder:
  `python parse_framebuffer.py <raw usb_log> --out physical_frame_2min.ppm`.
  This is a genuine RDP framebuffer *sample*, NOT actual HDMI/DAC
  footage, a full-resolution framebuffer dump or an Ares screenshot.

![Late physical N64 framebuffer, ~2m](gallery/n64_rdp_after_2min_v7.png)

## Early/late visual comparison

![Two separate hardware runs: early v4 vs late v7](gallery/n64_rdp_early_vs_late.png)

**Left**: previously qualified v4 physical frame 174, after several
seconds, 148 distinct sampled colors. **Right**: this v7 physical
frame 4560, after ~127 seconds, 265 colors. Both use the same chemical
display family but were captured in **different runs and compiled ROM
variants**, not successive frames of a single HDMI recording.
The late frame shows several dark-centered bubbles/colonies separated
by amber-magenta membranes. The visual motion was not video-recorded.
Inter-image mean absolute RGB difference ~53.7/255 is only a descriptive
pixel statistic and includes palette drift; it is not an emergence score.
The visual result remains basic compared with the 2,200-particle host
fusion. In particular it lacks filaments, depth, and refined highlights.

## What failed before the successful fallback

The experimental *intermediate multi-frame capture* retains four
80x60 RDP samples (38.4 KiB) in RDRAM, emitting USB rows only at the
end. Its host parser and six capture-fixture tests passed, but two
N64 implementation attempts **failed physically after the first
intermediate frame**:

- v5 SHA `72c7e2ade36d63f1c7988b3d936417dda5c9c78dcf12fbf2f3a1444748f50c48`:
  `display_show` asserted `drawing_mask & (1 << i)` after manually
  reshowing a detached framebuffer.
- v6 SHA `6e795132a557b4d7050ab353ebb0b2ee6e7b30b0d1bd58e4fbd747ece88bd515`:
  after `rdpq_detach_show(); rspq_wait();` and the first stored
  snapshot, `display_get` reported an RSP queue timeout / misaligned
  RDP command queue. Neither partial attempt is a qualified visual run.

The *source-level root cause* of the callback/queue failure is not
fully isolated. The system safely parked and released after **both**
crashes. The co-design owner used the console between sessions, so
the following physical attempt was only made after an additional
**explicit SC64 release #3**, recorded in
`docs/research_notes/2026-10-19_codesign_lead_cursor.md`.

**Decision:** The v7 long capture uses the previously hardware-proven
one-shot `rdpq_detach_wait` and nonreturning, split-half-row
logging only at the final frame. There is no mid-animation RSPQ
detach/reattach, no unsynchronized GPU reads, and no indefinite
ownership. `LIFE_CAPTURE_SERIES` stays default-off and must
not be promoted to production until its physical RSP/display ownership
is repaired and a clean repeated qualification exists.

## Ares evidence

Ares command-line boot with 8-MiB Expansion Pak enabled was run
**without touching the SC64 console**. The emulator stayed alive for
12 seconds and logged `LIFE,START`, `LIFE,CONFIG` and successive
120-frame progress lines through frame 480, with no captured guest
exception. Then only that emulator process was terminated.
Raw log:
`/Volumes/NVM/Tensor64-Private/working/neural-life-ares-smoke-v7/ares.log`.
No emulator FPS was promoted to physical-console authority; no HDMI
or emulator video capture was claimed.

## Reproduction and next work

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_life"
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make BUILD_DIR=build-long-final-v7 ROM_NAME=neural_life_capture_2min_v7 \
  LIFE_PARTICLES=1 LIFE_NEURAL_STRIDE=4 LIFE_VIEW_WORLD=1 \
  LIFE_CAPTURE_PIXELS=1 LIFE_CAPTURE_SERIES=0 LIFE_CAPTURE_AT=4560
OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python -m unittest -v \
  test_life test_visuals test_capture
```

Physical deployment still needs a current explicit Lane H release,
fresh upstream guard, reservation, and locked `run_physical.py --run`
with exact SHA and a new private capture destination.
The runner now supports bounded 10–210s sessions with a watchdog
longer than the requested session and always parks on exit.
Do not leave the ROM active after collecting evidence.

**Next priority:** Multiscale shading and persistent small motes
on the native texture to approach host fusion aesthetics while
preserving the long-run stability. To obtain true motion footage,
use a proven external HDMI capture chain; framebuffer samples from
separate runs do not establish continuous video. If revisiting
multi-sample RDP capture, first inspect libdragon ownership transitions
and isolate the RSP queue failure in Ares and a separately owned
physical qualification before returning it to the visualizer.
