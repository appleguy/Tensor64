# Image C simultaneous service

This offline bench asks whether a fixed-cadence PI reader receives every expected word while the SD path writes a disjoint region of cartridge SDRAM. It reuses [the existing generator](../sc64_tail/build.py), the normal Image C list controller, the card and memory models and the original PI master. The required FPGA directory contains `rtl-e` and `sim/chip`. An upstream [SummerCart64](https://github.com/Polprzewodnikowy/SummerCart64) checkout alone lacks Image C. The bench does not contact the cartridge.

## Run

From this directory on Studio, choose a new persistent `BUILD` on the Mac's shared volume. Set `FPGA` to the source directory and `OUT` to a result directory. This reproduces the measured split workflow using Verilator 5.054 on both hosts. Verilator's [input filter](https://verilator.org/guide/latest/exe_verilator.html#cmdoption-pipe-filter) changes the simulation stream in memory. It leaves the source tree unchanged.

```sh
for mode in base windows variants queues; do
    flags=
    case "$mode" in variants|queues) flags="--$mode" ;; esac
    mkdir -p "$BUILD/$mode" || exit 1
    TMPDIR="$BUILD/$mode" python3 -B build.py "$FPGA" "$BUILD/$mode" --generate-only $flags || exit 1
    fleet-ssh -C "$BUILD/$mode" mac.local 'export TMPDIR=$PWD; make -f Vtb_chip.mk -j4' || exit 1
    if [ "$mode" = windows ]; then flags=--windows; fi
    python3 -B run.py "$BUILD/$mode" $flags || test "$mode" = variants || exit 1
done
python3 -B study.py "$BUILD" --out "$OUT"
```

`run.py` schedules two native CPU workers, reuses completed logs and leaves failed samples in place. The variants sweep returns nonzero on PI mismatches. Inspect its failures. The decoder keeps each rejected case and omits its service rates. A stock chip-model warning about absent `cic.mem` is expected outside the original build tree. This test drives the pins directly and does not simulate cartridge authentication.

## What each field means

- `installed` contains controls and joint runs. `paired` identifies both isolated controls for each joint arm. `variants` reuses the tested [row and visit experiments](../sc64_tail/row_study.py). `queues` tests admission changes and queue sizes in simulation only. Each filtered build includes five unchanged controls checked against Image C.
- `slice` is the common [65,536, 524,288) interval in 100 MHz clock ticks after the TAIL write task returns. `rates_MBps.pi` counts checked words sampled on the PI pins. `sd` counts actual model WRITE commands, two bytes each. `pi_requests` includes every master setup and gap. `sd_to_head` includes command setup, two media delays and stops, plus list retirement. Full-interval counters cover the two jobs and all PI reads, including their unequal tails.
- `bins` give 17 adjacent 65,536-tick windows. Outstanding bytes are cumulative completed RX bytes minus committed WRITE bytes. They include the collector and bytes between stages. `debt.peak` tracks every clock through drain. `tail` records each descriptor's last assembled byte, last write, delay and bytes remaining after any simultaneous write.
- `pi.min_available` subtracts actual read from write pointers at the sampling instant. `min_sync` uses the original primed-domain monitor. `pi.first_ps` starts at the first request's address phase. `bad`, `empty` and `missing_oe` may overlap. PI is externally paced. A miss cannot stretch the input schedule.
- `sd.rx_peak` is a byte count. `collector_peak` is in 16-bit words. `blocked` counts cycles with a full collector, DMA request and no acknowledgement. `stop` detects card clock pauses. `wait` partitions request cycles before a collector visit in priority order by grant, refresh guard or pending refresh, PI admission guard near a row boundary or elsewhere, occupied memory request and residual controller state. Those labels describe sampled conditions. They do not establish the delay saved by removing any one condition.
- `PARK` retains rows, `GROUP32` writes 16 halfwords per visit, `DEEP` changes collector capacity from 16 to 64 halfwords, `RESERVE` adds eight prefetched words and raises admission to 20 on a widened PI FIFO, and `SOON` admits one word earlier. No synthesis, placement, clock closure or physical pin margin is implied.

Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.22.1
