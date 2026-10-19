# Probe ROM 1a build receipt

**Task:** `20261019-160634-bb6e` · **Lane:** H — Hardware & Execution

**Status:** predictions frozen; host contract/verifier tests pass; native ROM build is pending an approved visible toolchain path.

**Physical status:** no console, SummerCart64, or serial access in this task.

## Question and scope

Does the direct grouped INT4 control reproduce the promoted SOL5 path, and does
signed row-scale INT4 or batch-k INT4 change resident compute throughput when
the same seeded activations and exact integer contracts are used?

This ROM includes only the promoted grouped INT4 control, symmetric signed
INT4 with one Q15 scale per output row, and grouped INT4 batch-k at k=2, 4, and
8. It runs 32x64 and 512x512. The optional 1024x512 and 512x1024 cases are
skipped because the planned matrix already contains ten cases and five timed
repetitions each. INT8, INT2, and ternary remain ROM 1b work.

The control calls command 1 (`ScaledGemv_Batch`) from the promoted
`benchmarks/n64/kernels/rsp_scaled_i4.S` as SOL5 links it. Its existing commands
are unchanged. The separate `rsp_i4_probe.S` overlay expands a packed 8x64
weight tile into DMEM once, then reuses it for k activation vectors. Mode 0
returns the unsigned grouped dot for the CPU's exact grouped INT4 epilogue;
mode 1 sign-extends two's-complement INT4 and returns raw signed dots for a
single row-scale epilogue after all K groups. Both modes have a resident-DMEM
compute command and a DMA-inclusive command.

## Frozen predictions

These are the plan's engineering predictions, not measured results or
posterior intervals. The same steady-state tile prediction is attached to both
shapes; the 512x512 aggregate additionally includes queue and DMA effects that
the plan does not model. Predictions are frozen in
[`manifest.json`](../../benchmarks/n64/probe_rom1a/manifest.json) before any
build or test execution.

| Case | Median | Frozen physical 80% interval |
|---|---:|---:|
| Promoted grouped INT4, both shapes | 121 MMAC/s | 108–134 MMAC/s |
| Symmetric row-scale INT4, both shapes | 150 MMAC/s | 115–185 MMAC/s |
| Batch-k INT4 k=2, both shapes | 160 MMAC/s | 125–205 MMAC/s |
| Batch-k INT4 k=4, both shapes | 205 MMAC/s | 150–270 MMAC/s |
| Batch-k INT4 k=8, both shapes | 245 MMAC/s | 165–330 MMAC/s |

The source is `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`,
§3 and §5. Its intervals are engineering ranges, not confidence intervals.

## Numerical contracts and schedule

- Activations are deterministic int16 values in [-8191, 8191]. All formats use
  the same first activation column. Batch-k cases use the next k columns from
  the same seed.
- Grouped INT4 stores unsigned nibbles 0..15, interprets each weight as q-8,
  uses Q15 scale 512 per 8-row x 64-column tile, and adds
  `floor(dot*scale/512)` per 64-column group.
- Symmetric INT4 stores signed two's-complement nibbles in [-8, 7]. It sums the
  full dot and applies one per-row Q15 scale `4096 + (row mod 5)*2048` once.
- Batch-k uses one packed weight tile and one decoded DMEM tile for k=2, 4, or
  8 independent activation vectors. The grouped-INT4 correction and scale are
  then applied per activation and group on the CPU, with that epilogue timed
  separately from the RSP interval.
- Every output is checked against a scalar int64 oracle, output CRC, RDRAM
  canaries, and the probe overlay's DMEM canary status. The resident compute
  control times one 8x64 tile after `Probe_Preload`; the full DMA-inclusive
  interval is reported separately.
- One warmup precedes five samples per case. Case order alternates forward and
  reverse. Records retain raw CP0 Count start, issue, and end values.

The RSP task graph is CPU data generation and oracle setup → SP DMA to DMEM →
single packed-tile decode → k resident dots → SP DMA output → CPU exact
epilogue/CRC/canary verification. A resident-DMEM sample preloads once outside
its timed interval and stores after it. DMEM and output buffers remain disjoint
from telemetry SRAM.

## Evidence boundaries

The promoted 120.662 MMAC/s SOL5 result and the prediction intervals are
physical evidence from earlier identified runs, not observations from this
ROM. The SGI/Nintendo RSP Programmer's Guide notes, printed pp. 96–97, document
SP-DMA alignment and interface behavior; its 8-byte/cycle rate is not used as
a calibrated coefficient. No timing from host or Ares will be labeled as
physical timing. Ares, if available, is a functional-control pass only.

## Build and HIL run

The build uses native libdragon and the repo's promoted SOL5 RSP source, with
`crash_recovery.o` and `sc64aux.o` linked. The build script writes its output
to `/Volumes/NVM/AI Coding Projects/Tensor64-work/probe-rom1a-20261019-bb6e`
and its objects to `/Volumes/NVM/AI_Coding_Projects/Tensor64-probe-rom1a-20261019-bb6e-obj`.
It requires an explicit `--n64-inst` or `N64_INST` pointing to a visible NVM
toolchain and refuses to use a home-directory default. The ROM emits
`META,schema=1,kind=probe_rom1a` so the shared hardware telemetry extractor can
read it; the ROM 1a strict verifier additionally checks case count, order,
raw counters, CRCs, canaries, and terminal status.

After the build is clean and its manifest verifies, the authorized HIL session
can run:

```sh
python3 scripts/run_probe_rom1a_physical.py \
  --build /Volumes/NVM/AI\ Coding\ Projects/Tensor64-work/probe-rom1a-20261019-bb6e \
  --output /Volumes/NVM/Tensor64-Private/probe-rom1a/<capture-id> \
  --wait-lock 300
```

That runner is required to hold one `scripts/sc64_lock.py` session across
upload, passive USB completion, SRAM capture, strict verification, and the
guaranteed AUX reboot. It does not poll SRAM during timed execution. The
physical run is deferred to the HIL operator by this task.

## Build results and risks

Host validation used the requested pytest command:
`/opt/anaconda3/bin/python3 -m pytest -q benchmarks/n64/probe_rom1a/test_probe_rom1a.py`;
all 4 tests passed. This includes compilation and execution of the same C
int64 dot/floor helpers included by the ROM oracle, plus complete, CRC-failing,
and order-failing synthetic telemetry captures through the shared extractor.
Python syntax and manifest JSON checks passed.

The native build did not run. The discovered native toolchain is installed
under the home directory, which this task explicitly forbids touching; no
visible NVM toolchain path was provided. No `.z64`, ELF, build manifest, or ROM
SHA256 has therefore been produced. The Ares pass also did not run because
there is no ROM artifact to load. Ares is installed at
`/Applications/ares.app/Contents/MacOS/ares`; its functional pass remains
pending the native build. RSP assembly, linking, and runtime exactness remain
unverified. The host oracle and strict verifier pass do not establish kernel
correctness on an N64 or in Ares.

No console, SummerCart64, or serial access was performed. The physical run is
deferred to the HIL operator under the session lock. No physical timing claim
is authorized by this receipt.
