# Image C resource and register-read experiments

These options are offline transforms of the original eight-word design. They do not change a source tree in place. `stock` leaves it alone, `short` retires offsets 0x3000–0x37FF and stops the recorder at 2,048 events, and `quiet` returns zero trace status while leaving list disarm intact. `quiet-short` combines the two. `decode` selects MCU read data using a registered one-hot address. `decode-short` combines that with the shorter buffer.

Use the project PAR-only worker and a fresh result tag. Run from this directory with `FIT` set to the workspace's Image C `fit-continuation.py`. The worker uses the pinned design and release inputs read-only, creates changed inputs and runs only through PAR. The start argument accepts 33 or 1. Either search has 32 entries, including skipped designs.

```sh
python3 -B capacity.py "$FIT" decode-short "$TAG" --start 33
```

On the build host use `python3 -IB - impl1` with `space_evidence.py` on standard input in the generated project directory. The result includes the selected placement, completed and skipped attempts, hierarchy and scored PI delay endpoints. Use the workspace's `read-route.py` for total resources and scored violations and `compare-route-io.py` for the unconstrained endpoint comparison against the release build. All three read reports. A successful route process can still yield negative slack.

## Chip models

Set `FPGA` to the project area containing `rtl-e` and `sim/chip`. Use a new native build directory for each variant and generate on the workstation as in [the standard run](README.md). Run the generated makefile and simulation on the build machine. Configure the tool scratch directory inside each build. The example assumes a version with recording enabled. Omit `+TRACE=1` in the two quiet variants. Capture the four outputs as `readback.log`, `recovery.log`, `both64.log` and `cancel.log` respectively.

```sh
TMPDIR="$BUILD" python3 -B build.py "$FPGA" "$BUILD" --generate-only --capacity decode-short
# In the generated build directory on the native build machine
TMPDIR="$PWD" make -f Vtb_chip.mk -j4
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +READBACK
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +PAGES=300 +BUF=1 +TRACE=1
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +JOINT +MODE=3
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +SDL
```

Use `python3 -B space_evidence.py "$PARENT" --mock short decode-short --spi short decode-short` on sibling build directories. The reader checks completion and explicit success records, compares register samples including wrap and the pin digest, and uses the shared joint decoder. It emits JSON for the console tracking entry point. Report timing qualification independently of whether a data collection run finished.

The model uses mock MCU transactions and generated data. A model update is a sequence of transactions against simulated configuration memory. The bench does not supply the deployed CIC image or run actual MCU firmware. No hardware, package generator or programmer participates.

Author · Tensor64 FPGA · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.25
