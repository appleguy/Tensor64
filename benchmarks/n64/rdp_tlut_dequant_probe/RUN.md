# RUN: rdp_tlut_dequant_probe (b-5fbif.4)

- Build + host test: `export N64_INST=$HOME/.local/share/n64-toolchain PATH=$N64_INST/bin:$PATH; make -C benchmarks/n64/rdp_tlut_dequant_probe all test` (last line `test_tlut ok`).
- Console (t64-console only, under its SC64 lease): boot `rdp_tlut_dequant_probe.z64` with the usual SC64 upload + USB debug capture, the same as the rsp_weight_format_bench run_physical.py flow. Save the log to `/Volumes/NVM/Tensor64-Private/results/rdp_tlut_dequant_probe/sc64_<UTC>.log`.
- Lines: BEGIN 1, RUN 5 (copy ci8/ci4, 1cycle ci8/ci4, comb_tex_x_prim ci8), END 1. Runtime is under 5 s. The ROM then idles in `for(;;)`; reset or power-cycle as after any bench ROM.
- Parse: `python3 benchmarks/n64/rdp_tlut_dequant_probe/tlut_table.py <log>`. Exit 0 = both copy rows exact.
- Report `out0`/`want0` from the RUN lines if mismatch>0: Ares returned all-zero output, so silicon is the first functional check.
- Emulator: `python3 run_ares.py <log>`. Ares timings are not physical.
