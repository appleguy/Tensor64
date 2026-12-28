# Native four-rank service and CMD18 continuation

Use the original Image C `rtl-e` tree and the existing sc64_tail filter. The joint bench composes the MCU register predecode, the optional shorter buffer and the compact continuation study in memory. No installed image, release package, flash script or firmware source is changed.

## Build

Run from the repository root. Set `FPGA` to the workspace with `rtl-e` and `sim/chip`, `B` to a fresh build directory visible on the native build machine and `P` to this package.

```sh
P=codesign/event_sim/sc64_joint
mkdir "$B"
TMPDIR="$B" python3 -B "$P/build.py" "$FPGA" "$B" --generate-only --capacity decode --replay --follow --ledger
# On the native build machine in B
TMPDIR="$PWD" make -f Vtb_chip.mk -j4
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +SAFE_TEST +FOLLOW=4
./Vtb_chip +DIGEST=/dev/null +LIMIT=125000000 +FOLLOW_TEST +FOLLOW_TIMEOUT +FOLLOW=4
```

Use `decode-short` for the 12 KiB study. Use `--follow` with `capacity.py` and the existing workspace PAR driver to evaluate the same compact SD logic and SDRAM address plane. See [SPACE.md](SPACE.md) for provenance, native placement options, SPI, cancellation and mock recovery controls. The follow option is elaborated in the fixture. Its default runtime mode leaves the descriptor hint clear.

## Run and reduce

`ORIGINAL` is the original [traffic](TRAFFIC.md) events.json, `TRACE` is the native b01 solver trace, and `CASES` and `LAYERS` are fresh evidence directories. Register each console run with the project's tracking entry point. The native runner uses two workers, preserves a complete log and rejects changed input to an existing case.

```sh
export PYTHONPATH=.
python3 -B -m codesign.event_sim.sc64_joint.chains "$B" "$ORIGINAL" "$CASES" --run
python3 -B -m codesign.event_sim.sc64_joint.chains "$B" "$ORIGINAL" "$CASES"
python3 -B -m codesign.event_sim.sc64_joint.ledger "$TRACE" "$B" "$LAYERS" --run
python3 -B -m codesign.event_sim.sc64_joint.ledger "$TRACE" "$B" "$LAYERS"
python3 -B -m unittest codesign.event_sim.sc64_joint.test_ledger codesign.event_sim.sc64_joint.test_traffic
```

The single-rank matrix runs with or without a warm prefix, including the exact page seam, the rank D tail recut, and a two-prefix control with a one-sector discontinuity. `+FOLLOW=4` requests every boundary. The RTL independently checks publication, contiguity, high-half overflow and multiblock eligibility. `+RETAIN_PCT` prices an inherited latency at each actual handoff. The stop counter alone can no longer address this schedule. Read the relative descriptor ordinal instead.

For the ledger, select layers and modes on both invocations with e.g. `--layers 0 1 6 --modes off free half paid`. Add `--match "$LAYERS/events.json"` to compare selected observations against a control during reduction. The default bank is `single`. The current solver trace exports the logical release only. The D recut belongs to the separate rank experiment.

## What is replayed

The layer starts with its prefix bytes resident. Dummy CMD17s bring the real six-bit ring to the correct start slot before the modeled time origin. File sectors are relative to a hypothetical continuous packed file. A deterministic card pattern, driven through the DAT pins, is checked independently on DQ and AD. The original card and SDRAM behavioral models still supply the electrical abstraction. No MCU binary, CIC program or guest instructions execute here.

The compiler recomputes each descriptor, PI piece and byte ownership fence from the shared V6C planner. The bus master keeps trace order and models guest work in elapsed time. Every publication uses actual ring writes and TAIL. Polls use both PI status halfwords. Each PI call joins at the later of its wire return plus modeled join cost and its original work envelope. A synchronous transfer has only a service envelope, so its precise LEN edge is unknown. The byte ACK advances only through joined pieces with no gap. Both the RTL fixture and Python reducer check each writer fence independently.

The fixed control retains all scheduled idle reads. The off, free, half and paid modes replay the same wait groups with a fresh decision after each status read. Any missing HEAD at a later operation forces catch-up reads. The original consumer order, per-action gaps, recorded carries, warm owners and post order never change. This means that service improvements can be hidden or exposed differently by a scheduler that makes new decisions. A sum of times to final joined PI excludes later computation, early loads, prefill and controller costs.

Report 100 MHz ticks relative to each layer's start. The donor's DAT bracket sets an effective delay per command. Subtract 22,030 ns and 20,940 ns per subsequent sector from the elapsed bracket, then round to a 20 ns card clock. This imports the solver's effective command law, including its uncertainty. A single-rank intervention uses 17,508 clocks for all descriptors. Neither experiment measures a real card.

Author · Tensor64 FPGA · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.25
