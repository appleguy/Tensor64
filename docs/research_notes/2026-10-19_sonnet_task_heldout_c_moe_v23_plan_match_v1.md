# Sonnet task: MoE held-out ROM v2.3 - match the frozen plan's SOL5 base (overlay + I-cache layout) (2026-10-19 21:5x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Timebox ~45 min. Build + host tests only: no console, cart, USB,
serial or SD access, and do not run any `scripts/run_*` or `scripts/sc64_*` script (I run the physical runs under the SC64 lock).

## Evidence (MEASURED-PHYS 2026-10-19 + read-only diagnosis)
MoE v2.2 r1p2 session 1 (ROM 4ce57b0b, build `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v22_r1p2`) passed on the
console, but its ctrl_resident case is 530.9 ms/token against ROM A's ctrl 430.3 ms (same plan by design: d512, 3 layers x 4
loops, 8/2 heads, FFN 1024, ctx 128, vocab 8192). Two build-level causes:
1. asoft +67 ms: I-cache aliasing. `e_expf` calls libm `lrintf` (`kernels/t64_kernels.h:95`, at 0x80000870-0x80000954 in both
   ELFs). VR4300 I-cache = 16 KiB direct-mapped, 32 B lines. The MoE builder puts `moe_contract.o` BEFORE `e2e_core.o`
   (`scripts/build_heldout_c_moe_v1.py:221`), moving `attention` to 0x80014460 (I-cache offset 0x0460); its exp loop
   (0x80014828-0x8001490c) shares 6 I-cache lines with lrintf -> ~448 vs ~188 ticks per softmax element. ROM A's `attention` is at
   0x80012ae0 (offset 0x2ae0, no overlap). X5 builds b23/b24 have zero overlap.
2. gemv +25 ms / head +5 ms: wrong RSP GEMV overlay. The MoE builder stages the base
   `benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline.S` as `rsp_scaled_i4.S` (`scripts/build_heldout_c_moe_v1.py:214`). The frozen
   plan is the SOL5 profile that ROM A and X5 use: `rsp_gemv_pipeline_cached_wait.S` (`scripts/build_heldout_rom_a_x6_sd_v1.py:21`;
   `scripts/build_heldout_x5_pingpong_v2.py` stage_sources). Earlier hardware: base overlay gemv 237.1 / head 39.1 ms; cached_wait
   212.0 / 34.4 ms.

## Do
1. `scripts/build_heldout_c_moe_v1.py`: stage `rsp_gemv_pipeline_cached_wait.S` as the GEMV overlay. Before switching, compare how
   ROM A's `benchmarks/n64/heldout_rom_a_x6_sd_v1/main.c` (and X5's `heldout_x5_pingpong_v2/main.c`) drive the cached_wait overlay
   (command IDs, argument layout, completion/wait protocol, any host-side flag polling) with what MoE `benchmarks/n64/heldout_c_moe_v1/main.c`
   does for the shared and expert GEMVs and the head; port MoE's RSP call sites to ROM A's cached_wait usage exactly where they
   differ. Do not change what is computed (oracle rows must stay identical) or the timed window bounds.
2. Link order: make the MoE Makefile object order match ROM A's for the shared objects (e2e_core.o where ROM A has it; put
   `moe_contract.o` after the shared core objects), so the core text lands where ROM A's does or at least clear of lrintf.
3. New reusable check `scripts/check_icache_alias.py --elf ELF --pair attention:lrintf [--pair ...]`: from the ELF symbol table
   (`mips64-elf-nm -S` or pyelftools if present in the toolchain env), compute the set of 32 B I-cache line indices
   (`(addr >> 5) & 511` over 16 KiB) each symbol's range covers and report overlap per pair; exit 1 on overlap. Call it from the MoE
   builder after linking (fail the build on overlap) and record its JSON output in the manifest. Run it (read-only) on the ROM A
   control ELF `/Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/builds/20261019_heldout_retry3/control/` (find the
   .elf), the X5 build 24 ELF `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build24_reps1_20261019/heldout_x5_pingpong_v2.elf`, and
   the MoE v2.2 ELF, and report the three results in the receipt (expected: no / no / yes overlap). Host unit test with a synthetic
   symbol table.
4. Rebuild `--reps 1 --prompts 2` into `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v23_r1p2`. Oracle rows must
   equal build_v22_r1p2's (24/24). Host tests: `T64_HELDOUT_C_MOE_BUILD=<build_v23_r1p2> python3 -m unittest
   experiments.t64_quality.test_heldout_c_moe_v1` plus the new check's test. Also report `attention` and `lrintf` addresses and the
   overlay file + sha256 in the v2.3 build.
5. Git: `bash scripts/check_upstream_main_only.sh` first; other agents share this checkout and index: `git add` only your files,
   `git commit -m "..." -- <paths>`, never `git add -A` or a bare commit; push to main. Commit sources before building (builders
   refuse dirty sources). Verify the STAGED copy in the build dir (not just the repo file) contains each change.
6. Receipt: append "v2.3 (plan match: cached_wait overlay + I-cache layout)" to
   `docs/research_notes/2026-10-19_heldout_c_moe_build_receipt_v1.md`: commits, ROM sha256, overlay sha256, symbol addresses, alias
   check outputs, test output, oracle check, exact HIL command (output under `.../heldout_c_moe_v1/captures/`).
