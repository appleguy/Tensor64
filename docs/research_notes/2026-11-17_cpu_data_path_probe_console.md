# CPU data-path probe: physical console capture

> **Superseded by [2026-11-17_cpu_data_path_probe.md](2026-11-17_cpu_data_path_probe.md)** (merged note, b-ypwr3, 2026-11-18): this run-0 capture is folded in there as Table P1, next to the corrected 3-repeat run (P3), the lead disposition and the CPU-role prices. Kept unchanged below for the record.

Source implementation and primary probe note are on main at `a8d4a735` (`benchmarks/n64/cpu_data_path_probe`; original note `2026-11-17_cpu_data_path_probe.md`). This is a console-result supplement. Physical evidence only; rates are decimal MB/s, median of 7 samples per row/condition in one repeat.

- ROM SHA256: `21d44979597ca87b2356300273384ed6a1b2443dfe50929cca9210561a37a1cf`; `T64CPU,START` build ID `abda8f52`.
- Raw output and source/build tree: `/Volumes/NVM/Tensor64-Private/results/20261117T215503Z-cpu-data-path-probe/`.
- `make test && make`: 3 analyzer tests passed; 4 MiB ROM built.
- Physical capture: 448/448 sample records, 7 reps per row/condition, but runner validation failed at repeat 0 (`done ok=0, fail=28, conflict_bad=14`) and aborted before repeat 1.
- Data checks failed for `dmem_lw` and `dmem_sw` under +SP and +PI+SP; the 28 failed samples are those two rows x two conditions x 7 reps. `cart_lw` +PI and +PI+SP had 14 PI-bus conflict mismatches, reported separately by the ROM. Treat those flagged throughput cells as invalid data-path results pending lead disposition.
- The first upload attempt timed out at `sc64deployer list`; reset verified SCv2 and parked it. The measured run then completed its capture and parked cleanly.

| row (PHYS) | bytes | solo MB/s | +PI MB/s | +SP MB/s | +PI+SP MB/s | PI+SP CPU time vs solo |
|---|---:|---:|---:|---:|---:|---:|
| idle | 0 | n/a | n/a | n/a | n/a | - |
| ld_warm | 65536 | 267.32 | 266.74 | 265.12 | 263.85 | 1.013x |
| ld_cold | 65536 | 33.07 | 31.21 | 18.60 | 18.26 | 1.811x |
| ld_line | 65536 | 36.22 | 34.54 | 23.66 | 22.41 | 1.617x |
| sd_alloc | 65536 | 20.92 | 19.79 | 13.01 | 12.42 | 1.685x |
| cde_sd | 65536 | 67.94 | 63.46 | 29.46 | 28.42 | 2.391x |
| hwbi_8k | 8192 | 63.72 | 59.31 | 26.63 | 25.69 | 2.481x |
| cde_sd_wb | 65536 | 40.19 | 38.42 | 21.45 | 21.04 | 1.910x |
| copy_cde | 65536 | 20.23 | 19.16 | 12.41 | 11.89 | 1.701x |
| unc_ld | 16384 | 19.07 | 18.07 | 11.85 | 11.19 | 1.704x |
| unc_lw | 16384 | 9.77 | 9.21 | 5.93 | 5.60 | 1.744x |
| unc_sd | 16384 | 37.45 | 34.80 | 13.37 | 12.88 | 2.908x |
| unc_sw | 16384 | 20.35 | 18.82 | 6.67 | 6.44 | 3.160x |
| dmem_lw | 16384 | 11.87 | 11.85 | 0.68 (DATA BAD) | 0.63 (DATA BAD) | 18.813x |
| dmem_sw | 16384 | 35.70 | 35.56 | 33.28 (DATA BAD) | 33.55 (DATA BAD) | 1.064x |
| cart_lw | 16384 | 4.85 | 13.10 (conflict: data bad) | 4.83 | 12.93 (conflict: data bad) | 0.375x |

| row (PHYS) | PI MB/s in window (+PI) | PI MB/s (+PI+SP) | SP MB/s in window (+SP) | SP MB/s (+PI+SP) |
|---|---:|---:|---:|---:|
| idle | 19.14 | 18.44 | 359.39 | 332.77 |
| ld_warm | 18.83 | 18.64 | 397.69 | 335.78 |
| ld_cold | 19.02 | 18.60 | 203.44 | 184.94 |
| ld_line | 19.04 | 18.57 | 162.67 | 150.53 |
| sd_alloc | 18.89 | 18.57 | 177.11 | 162.92 |
| cde_sd | 18.97 | 18.70 | 194.22 | 178.51 |
| hwbi_8k | 18.65 | 18.92 | 193.09 | 177.84 |
| cde_sd_wb | 19.07 | 18.65 | 221.93 | 207.81 |
| copy_cde | 18.85 | 18.57 | 180.04 | 165.49 |
| unc_ld | 18.79 | 18.55 | 162.82 | 151.19 |
| unc_lw | 18.94 | 18.53 | 162.12 | 150.97 |
| unc_sd | 18.83 | 18.71 | 189.57 | 175.04 |
| unc_sw | 18.99 | 18.75 | 189.21 | 174.15 |
| dmem_lw | 19.08 | 18.47 | 346.27 | 323.04 |
| dmem_sw | 19.20 | 18.40 | 357.37 | 322.79 |
| cart_lw | 19.15 | 18.40 | 359.17 | 332.63 |
