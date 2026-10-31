# T64-TICK-HOLDOUT-LAUNCH-HALT-V1

**State:** HOST fixture and prospective SIM freeze only. No upload or PHYS result.
The prior five-case tick calibration remains FAIL at a 32.4732% worst residual.
The original `prediction_freeze.json` is superseded by `prediction_freeze_v2.json`;
v2 adds the explicit `rsp_init` preflight before upload and pins its separate ROM.

## Question and modes

Measure how the CPU Count launch-to-HALT wall changes with a small, controlled
amount of deterministic RSP scalar work. The four ordered modes execute 0, 128,
512, or 2,048 `addiu reg,reg,1` neutral operations. Four independent registers
are initialized before each loop; the result is not read by the CPU. A compact
loop keeps each microcode below the RSP's 4 KiB IMEM limit. The loop counter,
branch and delay slot are part of each exact instruction trace and prediction.

## Boundary

`CP0 Count start -> SP_PC write -> SP_STATUS HALT-clear launch -> bounded CPU
poll -> first CPU observation of SP_STATUS HALT -> CP0 Count end`. ROM upload,
boot, microcode upload, debug output, verification and final park are outside
the interval. There is no PI transfer in the interval. The code is staged with
`rsp_load` after `rsp_init` halts the SP. Interrupts are disabled only within the timed interval.
Polling timeout is 10,000,000 raw Count ticks. Elapsed count is the modulo-2^32
difference of the recorded start and end values.

All four rows are buffered before debug initialization/output. An incomplete,
timed-out, out-of-order, or unbound capture must fail closed in `parse_capture.py`.
That parser requires a host-side `ROM_SHA256=<digest>` attestation and checks it
against the supplied ROM. The parser is not a console runner and cannot upload.

## Evidence limit

`predict.py` reports the instruction-trace model only. Its 3/4 conversion maps
nominal RSP clocks to nominal CP0 Count ticks; it does not model or calibrate
CPU launch/register/poll/wait/observation cost. The zero point and 0..4096-tick
envelope are an explicitly unmeasured analytic prior. No RSP body-only CP0
timestamp is available in this fixture, so none is substituted for the stated
launch-to-HALT wall interval. HOST build success and ROM identity do not prove
physical execution, numerical correctness, or throughput.

## Build

From the Tensor64 root, using the installed native libdragon toolchain:

```sh
make -C benchmarks/n64/rsp_tick_holdout_v1 \
  N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain \
  TH_BUILD_ID=T64_TICK_HOLDOUT_LAUNCH_HALT_V1_HOST \
  BUILD_DIR=build_v2 TH_ROM_NAME=rsp_tick_holdout_v1_v2
```

Physical use requires a separate exact-ROM-hash run scope, exclusive SC64
ownership, bounded hold, and verified park/restore authorization.
