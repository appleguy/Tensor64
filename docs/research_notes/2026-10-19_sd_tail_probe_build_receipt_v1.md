# SD tail probe build receipt v1

**Date:** 2026-10-19
**Evidence class:** ROM build and host-side checks only; no physical console/cart/USB/serial access occurred in this task.

## Frozen predictions

### Task-provided predictions (copied unchanged)

- RND_512B_100K: p50 793 us [785, 805]; p99.9 0.95 ms [0.85, 5.0]; max 8 ms [1.0, 60].
- TOKEN_8RND: per-token p50 6.4 ms [6.2, 6.7]; p99.9 7.5 ms [6.8, 20].
- TOKEN_8RND_PLUS_PI: SD part distribution within 5% of TOKEN_8RND at p50 (serialization, no interference) ; PI part p50 within 3% of 7.1 MB at the measured streaming rate for 64 KiB chunks; mid-stream variant total = before-variant total within 2% at p50.
- Fable's acceptance rule to evaluate: accept per-token SD if 8 x p99.9(single read) < 30 ms.

### T64-codesign frozen prediction

- T64-codesign (2026-10-19, before implementation/build): RND_512B_100K p50 793 us, p99.9 1.1 ms, max 12 ms; TOKEN_8RND per-token p50 6.4 ms, p99.9 8.5 ms, max 50 ms; for 100 tokens in each PI variant, p50 PI time is about 50.7 s per variant at the prior 14 MB/s 64 KiB streaming baseline, the SD part p50 remains within 5% of 6.4 ms, and the mid-stream total p50 remains within 2% of the before-PI total.

These are predictions, not measurements. The prior 14 MB/s rate and 793 us isolated-read median are physical evidence for the earlier `cart_card_rd_dram()` path. This probe measures the C1 `sc64_sd_engram_prefetch()` path into cart SDRAM; physical results must identify that path and compare domains explicitly.

## Probe and safety contract

- The ROM samples the existing safe inclusive LBA range 8,192 through 524,288 (the existing probe validates geometry through LBA 524,544). It uses rejection sampling over that range, so LBA selection is uniform.
- SD observations use `sc64_sd_engram_prefetch()` and `sc64_sd_engram_wait_ready()` to the isolated 64 KiB cart SDRAM staging arena at `0x13F00000`. Before the measurement cases, a sector staged through this path is PI-copied to RDRAM and compared with a `cart_card_rd_dram()` read.
- The exercised SD commands are reads only. There are no SD write, format, or erase calls. The ROM also validates sector-zero geometry and repeats an 8-sector read before sampling.
- `RND_512B_100K` records 100,000 512-byte reads. `TOKEN_8RND` records 12,500 tokens with eight reads each. Each PI variant records 100 tokens at 7,100,000 decimal bytes per token, in 64 KiB chunks (109 chunks; the last is 22,112 bytes). One variant does all eight SD reads before PI; the other places them between the two PI chunk groups.
- Each metric records a 65,536-bin tick histogram and nearest-rank p50/p95/p99/p99.9 plus max. If a percentile lands in the saturated final bucket, the reported bound falls back to the exact observed max. Exact top-32 records retain index, LBA list, raw Count endpoints, and elapsed ticks. For PI metrics, `ticks` is the sum of measured active chunk call/wait intervals; the Count endpoints delimit the PI window and include the interleaved SD interval in the mid-stream case.
- Tick metadata declares CP0 Count at 46.875 MHz. Physical results must be labeled as physical-console observations; host tests and ROM build output are not timing evidence.

## Build artifact

Build command:

```sh
make -C benchmarks/n64/sd_tail_probe N64_INST=/Users/tech/.local/share/n64-toolchain ROM_BUILD_ID=20261019-sd-tail-v1
```

- ROM: `benchmarks/n64/sd_tail_probe/sd_tail_probe.z64`
- Size: 212,992 bytes
- SHA-256: `fdd01bc561c10d3724513fb603c1c56a54ab3e921799bf1c52dc280d838407b0`
- ELF: `benchmarks/n64/sd_tail_probe/build/sd_tail_probe.elf` (text 123,800 B; data 23,372 B; BSS 1,060,124 B)
- Run time goal: under 360 seconds. This remains a physical-run check; no HIL run occurred in this task.

## Verification and HIL handoff

- Host stats and parser tests: passed (`make ... host-test`; four Python parser tests passed).
- Native ROM build: passed with the command above.
- Runner CLI check: `python3 scripts/run_sd_tail_probe_physical.py --help` passed. The runner uses `sc64_session`, captures raw USB output under the ignored `benchmarks/n64/results/physical-sc64/sd-tail-<date>/` path, and relies on session teardown for AUX reboot.
- Exact HIL command:

```sh
python3 scripts/run_sd_tail_probe_physical.py --timeout 420 --wait-lock 300 --repeats 1
```

The runner was not invoked. Its HIL run must be performed by the console operator under the SC64 sharing protocol.
