# RUN: rsp_weight_format_bench (b-5fbif.6 low-bit formats + MPEG opcode probe)

- Build + host test: `export N64_INST=$HOME/.local/share/n64-toolchain PATH=$N64_INST/bin:$PATH; make -C benchmarks/n64/rsp_weight_format_bench all test` (last line `test_lowbit ok`).
- Console (t64-console only, under its SC64 lease): `python3 benchmarks/n64/rsp_weight_format_bench/run_physical.py --execute --capture /Volumes/NVM/Tensor64-Private/results/rsp_lowbit_formats/sc64_<UTC>.log`
- Expected lines: BEGIN 1, KERNEL 15, TILE 30, DMA 15, PI 15, DEQUANT 1, HANDOFF 32, MPEGTIME 1, MPEGIN 3, MPEG 6, END 1. Run is about 2 min.
- Parse: `python3 benchmarks/n64/rsp_weight_format_bench/lowbit_table.py <capture> [--json]` prints the format table (exact, cyc/8 MACs, Tick ms/token) and MPEG vs Ares oracle.
- Exit 0 = every new variant exact and all six MPEG cases match Ares; exit 1 otherwise. An MPEG `DIFF` on silicon is the result to report, not a ROM fault.
- `END pass=0` is expected: w4_serial/grouped/swpipe/dualfill are inexact (vmudl unpack clobbers ACC), kept for comparison.
- Legacy check still works: `python3 predict_pipe.py --physical <capture>`. Emulator: `python3 run_ares.py <log>` (Ares PI lines report errors; ignore).
