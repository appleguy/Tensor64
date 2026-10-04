# Real-hardware N64 telemetry ROM plan

## Goal

Add a build option for a standalone N64 benchmark ROM that can be run once on a
physical console and leave a compact, uploadable telemetry record in cartridge
save memory. Preserve the existing benchmark ROM and default build behavior.

## Plan

1. Map the current benchmark entry point, timing helpers, SDK save-memory API,
   ROM save type, and existing CPU/RSP/PI probes. Keep the main checkout
   untouched and work on `claude/exciting-goodall-pnep0d`.
2. Add `MODEL_HARDWARE_TELEMETRY=1` to build a dedicated variant. Run a bounded
   deterministic suite covering machine identity/capacity, CPU integer and
   floating-point throughput, RDRAM sequential/strided/cache behavior, PI
   cartridge DMA size/alignment/offset sensitivity, RSP dispatch/DMA/compute,
   and CPU/RSP overlap. Record raw samples and checksums rather than just
   averages; include firmware/build identifiers and explicit skip/error rows.
3. Persist a versioned, checksummed CSV-like record in SRAM (or the SDK's
   supported cartridge save backend), checkpointing between phases and writing
   a run-complete marker last. Document the file extraction path for
   SummerCart64 and emulator save files, plus a one-command build and single-run
   procedure.
4. Build the option in the native N64 toolchain, inspect the ROM header and
   generated image, and run the mandated native Falcon golden check before any
   commit. Use Ares if available to validate output persistence, while clearly
   separating emulator evidence from physical-hardware measurements.
5. Commit and push the implementation and plan on the instructed branch, then
   provide another model with a file/commit checklist for independent review.

## Measurement design constraints

- Use guest CP0 Count deltas and report `TICKS_PER_SECOND`; do not label these
  as host or wall-clock measurements.
- Bound each sweep so the user can complete it in one manual run and SRAM
  capacity is respected. Prefer compact integer fields and per-case samples.
- Make data integrity observable with per-case checksums, a record CRC, format
  version, and a completion marker. Never treat a partially written record as
  complete.
- Keep test inputs deterministic and consume outputs so optimization cannot
  remove the work. Separate setup/warmup from timed intervals.
- Do not claim exhaustive electrical characterization. The ROM can characterize
  software-visible throughput, latency, cache behavior, and peripheral
  interactions; voltage, signal integrity, thermal behavior, and cycle-accurate
  bus waveforms require external instruments.
