# RUN: rdp_tlut_dequant_probe (b-5fbif.4)

- Build + host test: `export N64_INST=$HOME/.local/share/n64-toolchain PATH=$N64_INST/bin:$PATH; make -C benchmarks/n64/rdp_tlut_dequant_probe all test` (last line `test_tlut ok`).
- Console: held. Do not upload, reset, or retry based on this receipt.
- Offline capture: one BEGIN, one FILL, five RUN rows, one END. END pass covers copy, not every row. An arbitrary 16-bit palette is exact only on CI8/CI4 copy; 1-cycle forces alpha in the archived Ares result.
- To audit the archived capture, run `python3 audit_ares_cache_control.py <log> <rom> <ares-binary> main.c` from this directory and compare with `ares_cache_control_receipt.json`. Inputs are hash-pinned.
- `python3 tlut_table.py <log>` checks copy exactness; `python3 run_ares.py <log>` retains the stricter all-row gate. Emulator times are not physical measurements.
