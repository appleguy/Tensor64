# Neural Life: CPU scanout visibility repair (2026-10-21 PDT)

## What changed

Earlier Neural Life ROMs submitted RDPQ triangles successfully, uploaded CI8/TLUT,
and yielded valid raw RDP framebuffer samples, but the owner **never saw pixels
on the connected display**, even with a 512x480i RDPQ color-bar test. 240p
incompatibility was an insufficient hypothesis. The SC64 session auto-parks the
console after bounded tests, which disables VI and explains the last "no signal"
transition; it does not explain why nothing appeared while the ROM ran.

v10/v11 now provide separate **CPU-owned, single-framebuffer VI** paths:

- `LIFE_CPU_VIDEO_DIAG=1`: known SOL5-inspired path, six CPU-written
  full-screen RGB5551 bars and a moving white block. RDPQ is never initialized.
- `LIFE_CPU_ART=1`: **real Neural Life neural+procedural simulation rendered
  straight into the one displayed 256x240 RGB5551 surface**. No RDPQ init,
  no depth surface, no display buffer swap or mid-run framebuffer capture.
  Bright six-color animated header, white animated footer, fine chemical
  world image, and gamepad controls. Uses CPU uncached stores; intentionally
  favors visibility and graphics provenance over high FPS.
- Default normal RDPQ mode still available for performance comparisons;
  it is **not considered TV-qualified** by owner observation.
- The shared model DMA weight ring is unrelated to video buffering and untouched.

The CPU-art mode allocates **one 122,880-byte 256x240 16-bit video buffer,
zero Z buffers**, a separate 1,024-byte CI8 chemistry texture, and an NCA
ping-pong state totaling 65,536 bytes. Those two simulation arrays are
not video double buffering.

## Physical N64 evidence (two bounded owner-released sessions)

Physical console is original N64 + Expansion Pak + SC64, with exclusive
`sc64_session` and `neural-life` reservation. The co-design owner explicitly
released slots #7. Raw logs and receipt directories in
`/Volumes/NVM/Tensor64-Private/working/`. Session manager parked both
runs at the end; no active console work was interrupted and there is no
remaining reservation.

1. CPU video diagnostic, ROM `neural_life_visible_cpu_v10.z64`,
   SHA-256 `1305fda156eb1e31b85b9e42619760c9da459032cfea902d51ae8f311c1b33cd`:
   70-second requested session, **44 monotonic VI-heartbeat markers**,
   last tick 352, ~4.994 ticks/s from USB timestamps, **no guest crash**.
   Raw USB SHA-256
   `f601b7a1fc27c26a77e05082b0c7a9532525758a2eb76da01fdef3c4701a5c95`.
   Old runner mislabeled this valid heartbeat run as `incomplete`
   because it looked for `LIFE,FRAME` markers (RDP mode), not
   `LIFE,VI_HEARTBEAT`. The reporter has been fixed; original raw
   meta preserved, not retroactively rewritten.
2. CPU art build, ROM `neural_life_visible_v11.z64`,
   SHA-256 `0bb1d51a75bac08de57191313f9d362434b732096c4ad6101db2bdc1350e36c0`:
   85-second requested session, **16 monotonic neural CPU-art markers**,
   final `frames=384,steps=192,mode=1`, average marker interval
   **4.557 frames/s** from independent USB timestamps.
   **No guest crash, metadata status `captured`**, auto-park verified.
   Raw USB SHA-256
   `ef86e37d64f10dad374d04cd3e265fa21031940f48b3945bfba8dba364e6a968`.

Host-only Ares was also run separately for 10 seconds:
`LIFE,CPU_ART_FRAME` through frame 72, no guest crash, and
`LIFE,VIDEO_ALLOC,framebuffers=1,depth_bytes=0,width=256,height=240,bpp=16,framebuffer_bytes=122880`.
This is **emulator execution evidence, not physical performance or HDMI**.
All 14 existing host tests pass.

## Remaining critical acceptance gate

**The owner has not confirmed that the CPU-rendered graphics actually
appeared on their external television.** Neither USB progress markers nor
Ares nor RDP framebuffer readback prove human-visible composite/HDMI output.
Ask what they actually saw during the v10/v11 live windows, and only then
mark visible-scanout PASS. If black/no signal persists with the CPU-only
bars, try a **cold console power cycle** (not SC64 AUX soft reboot)
to reset any lingering RDRAM timing-register experiment, then
retest a known-good SOL5 ROM in the same display chain. Do not
blindly change renderer/VI setup if that baseline fails.

The v11 CPU renderer is intentionally conservative and slow (~4.6
render updates/s on this physical run). If it is visible, optimize by
switching per-pixel writes from uncached to cached with explicit
cache writeback and dirty rectangle updates, then remeasure physical
speed without reintroducing secondary framebuffers. The existing
rich host particle-fusion aesthetic is still a separate target.

## Rebuilding/replaying, with fresh console release

```sh
cd "/Volumes/NVM/AI Coding Projects/Tensor64/experiments/neural_life"
export N64_INST="$HOME/.local/share/n64-toolchain"
export PATH="$N64_INST/bin:$PATH"
make BUILD_DIR=build-cpu-art-v11 ROM_NAME=neural_life_visible_v11 \
  LIFE_HIRES=0 LIFE_COMPACT_VIDEO=1 LIFE_INTERLACED=0 \
  LIFE_CPU_ART=1 LIFE_VIDEO_BARS=0 LIFE_CAPTURE_PIXELS=0
shasum -a 256 neural_life_visible_v11.z64
```

For another physical viewing session, *first* obtain a fresh explicit
Lane H release, reserve `neural-life`, and invoke `run_physical.py
--run --rom neural_life_visible_v11.z64 --expected-sha256
0bb1d51a75bac08de57191313f9d362434b732096c4ad6101db2bdc1350e36c0
--output <new unique Tensor64-Private/working folder> --seconds 180`.
The hardware session auto-parks to free the console. Do not leave it
occupying the shared SC64 after collecting the needed observation.
