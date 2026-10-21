# Neural Life v2–v4: first real Nintendo 64 results (2026-10-21 PDT)

**Outcome: independently compiled and executed on original N64; clean
one-shot framebuffer snapshot and clean 20-second continuous runtime.
Physical USB-marker cadence 39.88 FPS, not HDMI-measured refresh.**
These are not captures of the significantly richer host-only fusion.

## Hardware release and isolation

At ~13:31 PDT, \`t64-codesign\` explicitly recorded "console released to
Neural Life" in \`docs/research_notes/2026-10-19_codesign_lead_cursor.md\`.
The owner completed its SOL11 work before Neural Life began. The
\`sc64_reserve.py\` reservation was \`neural-life\`, and each uploaded ROM
used the mandatory \`sc64_session\` with a fresh upstream guard and
single physical cart lock. The one-minute inter-session cooldown was
honored. All four physical sessions were bounded and their teardown
printed \`[sc64_session] Teardown: parked console on ...\`; the
final run released the \`neural-life\` reservation. A final live
\`sc64_reserve.py status\` showed no lock holder and no reservations.
No active GPU, composer, visualizer or SOL11 job was terminated.

Hardware: original Nintendo 64 with Expansion Pak and SummerCart64 SC64;
Mac Pro USB/FTDI controller. Native compiled libdragon / GCC 16.2 toolchain,
\`320x240 RGBA16\` RDPQ output, \`32x32 CI8\` texture and rotating TLUT.

## Exact measured results

**Physical continuous run:** source version v3, ROM
\`neural_life_particles_v3.z64\`, SHA-256
\`6343fa2a97cc53326d07c4878170c5ba7eca3c7a793c7a94a0b3ee40a82ba1ef\`.

- Full raw capture: \`/Volumes/NVM/Tensor64-Private/working/neural-life-physical-v3-continuous-20261021/\`.
- Guest \`LIFE,FRAME\` markers at 120, 240, 360, 480, 600 and 720.
- **39.8830 FPS** from first-to-last wall-clock USB timestamps, 600
  submitted frames, not from guessed VI cadence.
- Averaged last five logged frame intervals: about **25.03 ms/frame**,
  with model + texture path **13.47 ms/frame**. Intervals are guest CPU
  CP0 wall-clock elapsed phases and may include stalls; not isolated RSP,
  RDP or video-out utilization.
- **120 simulation steps in 720 submitted frames**, so approximately
  **6.65 simulation steps/second** at the observed visual cadence.
- Original raw USB log SHA-256: `c2c9e995b511c2b9468e9561de7b73f1ca4c55eb0d0410e4678c43d770c6cef2`.
- No logged guest exception or RSP crash; session cleanly parked the
  console. The new native engine has 256 fixed-point advected motes,
  eight chemical state channels, one learned INT8 18→40→8 update for
  one quarter of the world cells each update, procedural Gray–Scott
  dynamics on all cells, and 2-triangle bilinear world-wide texture
  view. This is a deliberate hybrid; the neural path is not the sole
  cause of the visual behavior.

**Physical diagnostic screenshot:** source v4, ROM
\`neural_life_capture_v4.z64\`, SHA-256
\`f9f26f4077375d46109002c7d5bbf96d8026821d36f3276adeeeaa6fe6496064\`.

- Full raw capture: \`/Volumes/NVM/Tensor64-Private/working/neural-life-physical-v4-capture-20261021/\`.
- Logged one earlier 120-frame profile: model + texture **16.474 ms/frame**;
  total **27.745 ms/frame**. Do not use this one-marker run as
  independent FPS evidence.
- After \`rdpq_detach_wait\`, guest sampled every 4th pixel of the
  \`320x240 RGBA16\` RDP framebuffer, producing an **80×60 RGB5551**
  sample grid. Exactly 120 half-rows of 40 samples, a complete
  \`LIFE,PIX_END\` and \`LIFE,PIX_CAPTURE_DONE\` were present.
- Original raw USB log SHA-256: `73fef6e32df06e1b0fff5f5ff2cb7e69d75e3a952a3451092c67b35d160f09c2`.
- The independent offline decoder checked 4,800 RGB5551 words and XOR
  signature \`000017e4\`. It found 148 distinct sampled colors and
  nontrivial RGB contrast; no logged crash. The decoder expanded
  the 80×60 samples to 320×240 via nearest-neighbor repeats, **not**
  a pixel-perfect 320×240 frame or external HDMI video.
- Guest capture header reported \`frame=174\` even though the source
  has a capture selection at 179. That counter discrepancy is
  **unresolved** and must not be hidden or interpreted as exact VI frame
  timing. Row consistency, checksum and clean teardown were verified.

![Real N64 RDP sampled framebuffer](gallery/n64_rdp_frame_v4.png)

The image above is reconstructed from genuine N64 RDP framebuffer
samples. It is **not** a photograph, HDMI capture or emulator frame.
The currently compiled N64 view shows a small luminous chemical colony
over palette-cycled background. It does not yet match the host fusion's
depth and texture richness.

## Comparison with host-only visual target

![Host-only aurora fusion reference, not N64](gallery/aurora_fusion_host_still.png)

[Watch the twelve-second **host-only** aurora fusion animation](gallery/aurora_fusion_host_12s.mp4).

The host fusion uses about **2,200 motes**, offline NumPy, separate
procedural optical synthesis and a 12-FPS movie encoder with 8-Hz
simulation steps. These are creative target visuals; no claim of native
RDP or physical N64 frame rate applies to this video.

## The two diagnostic failures and recovery

Before the clean v4 diagnostic, the v2 kaleidoscope ROM and v3
widefield-capture ROM each uploaded and produced a complete pixel
terminator, but hit guest exceptions immediately afterward:
- v2: \`T64BENCH,CRASH\` code 3, invalid write address
  \`0x42f00000\`, EPC \`0x80011230\`; recorded in
  \`neural-life-physical-v2-capture-20261021/\`.
- v3: \`T64BENCH,CRASH\` code 4, misaligned PC
  \`0x3fc90fdb\`; recorded in
  \`neural-life-physical-v3-capture-20261021/\`.

The evidence suggested logging/return-path corruption, rather than
normal continuous-frame simulation failure. v4 split each 320-hex
sample row into two 160-hex USB records and made the capture routine
nonreturning after its checksum and completion marker. The resulting
v4 physical test completed without a logged crash. This supports the
pragmatic mitigation; it does not isolate which earlier long-log or
stack behavior caused the faults. All attempts parked cleanly after
their sessions, and no exceptions were erased from raw evidence.

## Reproduction & boundaries

\`\`\`sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_life"
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make BUILD_DIR=build-v3 ROM_NAME=neural_life_particles_v3 \
  LIFE_PARTICLES=1 LIFE_NEURAL_STRIDE=4 LIFE_VIEW_WORLD=1 \
  LIFE_CAPTURE_PIXELS=0
make BUILD_DIR=build-v4-capture ROM_NAME=neural_life_capture_v4 \
  LIFE_PARTICLES=1 LIFE_NEURAL_STRIDE=4 LIFE_VIEW_WORLD=1 \
  LIFE_CAPTURE_PIXELS=1
\`\`\`

The hardware run is **not** implicit in make: obtain a fresh explicit
owner release and SC64 reservation/lock, respect 60-second cooldown,
verify ROM SHA, and invoke \`run_physical.py --run\` with a fresh private
capture directory. The runner never overwrites prior evidence and
parks automatically. \`parse_framebuffer.py\` verifies actual original
raw USB logs and reconstructs the image offline; it never talks to the
physical device. Public gallery PNG and host MP4 are derived user-facing
media only. All original USB logs, crash records, ROMs, metrics, and
identification remain in \`Tensor64-Private\`.

## What to develop next

1. **Appearance:** introduce layered membrane lighting and
   multiscale feedback/particle density into the native texture; turn
   fixed 32×32 patches into recognizable growth, splitting and
   collisions. Use appearance comparisons against the rich host fusion.
2. **Performance:** target 50–60 FPS in 2D by reducing repeated
   float math in neural feature construction and texture generation,
   comparing a faster integer/GEMV kernel and lower-frequency mixed
   updates against the v3 39.88-FPS physical baseline.
3. **Correctness:** ensure long-run native ecology stability,
   deterministic damage/recovery tests and color contrast in all three
   modes. Explain or correct the v4 pixel frame-counter discrepancy.
4. **Evidence:** add authentic HDMI capture hardware if available.
   Until then, count RDP framebuffer samples as genuine N64 GPU memory
   content, not full-frame video output or actual footage.

No changes were made to Neural Dream Sculpture or Neural Composer.
