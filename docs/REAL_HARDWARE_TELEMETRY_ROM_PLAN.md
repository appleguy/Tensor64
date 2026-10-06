# Real-hardware N64 telemetry ROM plan

## Goal

Add a build option for a standalone N64 benchmark ROM that can be run once on a
physical console and leave a compact, uploadable telemetry record in cartridge
save memory. Preserve the existing benchmark ROM and default build behavior.

## Plan

1. Map the current benchmark entry point, timing helpers, SDK save-memory API,
   ROM save type, and existing CPU/RSP/PI probes. Keep the canonical checkout
   clean and make all project changes on `main`; do not create side branches.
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
   generated image, and run the narrowest deterministic tests for the telemetry
   and N64 build contracts before committing. Run the historical Falcon
   regression only when the change is explicitly intended to preserve Falcon
   compatibility. Use Ares if available to validate output persistence, while
   clearly separating emulator evidence from physical-hardware measurements.
5. Commit and push the implementation and plan to `origin/main`, then provide
   a file/commit checklist for independent review.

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

## Follow-up: Falcon decode-path PI capture

The initial telemetry build used a generated 1 MiB PI asset and did not run the
Falcon decoder. That is insufficient to decide whether the 24 MB/s planning
case applies to model decoding. The combined build requires the real Falcon
pack and runs on an 8 MiB RDRAM system with `FALCON_PIN_SLABS=4`, which keeps
heap allocations below the top-of-RDRAM ring with telemetry enabled. It runs
the production decoder first, then pauses its PI ring and reuses that buffer
for controlled sweeps; this avoids a second large allocation.

1. The real two-token Falcon decoder pass, including its interrupt-chained PI
   ring, RSP kernels, and normal display refresh. Its step, PI-roofline, and
   fine-profile records are mirrored into SRAM while the decoder runs.
2. Replays sequential and seeded uniform-random reads from the real pack at
   4 KiB, 16 KiB, 64 KiB, 256 KiB, and the 488,448-byte maximum Falcon slab
   size, both without RSP load and with a calibrated real INT4 GEMV command
   stream. VI scanout remains active during every controlled run.
3. Replays all unpinned weight slabs in the decoder's production layer-then-head
   order and as a seeded permutation of the same real tensor/slab requests.

`T64HW02` checkpoints are written while the decoder's periodic records are
emitted and between controlled-sweep phases. The
controlled results include issue-to-observed-completion distributions,
aggregate transfer ticks, wall ticks, an RSP submit-through-drain interval
(including any PI wait), checksums, and decimal MB/s rates. PI service rates are
marked invalid and emitted as zero for RSP-overlap rows because CPU command
submission can contaminate the observed PI completion interval. The ROM reads the active PI
domain timing registers and leaves them unchanged. Firmware identity remains
a user-supplied capture note.

For an Ares persistence smoke run on macOS, invoke
`benchmarks/n64/tools/run_ares_mac.sh <rom.z64> <run_name> 900 --wait-sram-done`.
The explicit option waits for `T64BENCH,SAVE_DMA_COMPLETE,DONE`, then keeps
Ares running until the cartridge is unloaded or its ROM window is closed and
Ares writes `<run_name>.ram`. Without that option, generic Ares runs retain
their usual completion markers and stop behavior. A complete schema-3 payload
must contain 60 `PI_BLOCK` cases, four `PI_DECODE_SLABS` replays, passing status
records, and the final `DONE` marker. Extract the saved image with
`benchmarks/n64/extract_hardware_telemetry.py`. Ares validates execution and
save persistence only; do not interpret its timing as a physical-console
estimate.

No physical-console result is recorded here yet. Ares can validate execution,
payload size, and save integrity, but its PI model cannot establish SC64
ROM-to-RDRAM behavior. In particular, the prior 23.8 MiB/s microSD/USB figure
is not a cartridge PI measurement, and the 24 MB/s planning case remains
unconfirmed until the raw SRAM image from a physical N64/SummerCart64 run is
uploaded and analyzed.

## Ares preflight result (2026-10-04)

The Falcon telemetry smoke ROM completed a one-step decode and all controlled PI cases in Ares. Its schema-3 SRAM payload was 15,184 bytes, CRC-32 e8a1454e, sequence 9, with 60 PI_BLOCK rows and four PI_DECODE_SLABS rows; the extractor accepted it as a complete capture. This validates emulator execution, save persistence, SRAM capacity for the two-token smoke profile, and parser behavior. It does not validate a physical cartridge, determine Ares-versus-hardware accuracy, or establish the ROM's fit for a longer run.
