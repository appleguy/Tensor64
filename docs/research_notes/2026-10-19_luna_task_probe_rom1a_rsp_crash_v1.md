# Luna task: ROM 1a RSP crash (DMEM overrun) fix (2026-10-19 17:5x PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Timebox ~60 min. No console, cart, USB or serial access (I
run HIL under the SC64 lock).

## Context
ROM 1a (`benchmarks/n64/probe_rom1a/`, receipt `docs/research_notes/2026-10-19_probe_rom1a_build_receipt_v2.md`) probes INT4/INT2
RSP GEMV formats: control grouped INT4, signed row-scale INT4, signed INT2, batch-k 2/4/8, at 32x64 and 512x512; 1 warmup per case,
then 5 samples. Frozen predictions: `benchmarks/n64/probe_rom1a/manifest.json` (df7ea01); do not change them.

Physical history (MEASURED-PHYS, 2026-10-19):
- Run 1 (ROM fcf5111b): CPU crash in newlib `_free_r` (all guarded frees passed base - GUARD_BYTES). Fixed 447ea44.
- Run 2 (v2b, build id t64rom1:22c95a2b..., `/Volumes/NVM/Tensor64_work/probe_rom1a_20261019_v2b`): during warmups,
  `RSP CRASH | rsp_queue | rspq_syncpoint_wait ... wait loop timed out (200 ms)`, RSP PC 0xa84, SP_STATUS 0x7000 (sig5-7),
  `Current Overlay: ? (67)`, and the DMEM command queue holds random-looking data: rspq's DMEM state was overwritten, most likely by
  the probe overlay (DMA or vector store past a buffer). Full dump: `benchmarks/n64/results/physical-sc64/probe-rom1a-v2b-20261019/
  guest_usb.log`. ROM 1a logs only to SRAM telemetry, so the crashing case is unknown. The console wedged on the crash screen and
  needed an owner Reset: the next run must not crash the RSP.

## Do
1. Find the overrun. Audit every DMEM buffer, DMA (dest + length) and vector store in `rsp_i4_probe.S` (and how `main.c` drives it
   and `kernels/rsp_scaled_i4.S`) per case and shape, against the overlay data segment and rspq's reserved DMEM (libdragon source:
   `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7/`, read-only). Cite file:line for the
   cause. Use the RSP ELF symbols (`mips64-elf-nm`/`readelf` under `N64_INST=/Users/tech/.local/share/n64-toolchain`, read-only).
2. Add a host-side static check + pytest: from the built RSP ELF symbol table and the case table, assert every DMA destination +
   length and every store range fits its buffer and stays inside the overlay's DMEM data region.
3. Add USB `debugf` markers at each case begin/end in warmups and samples (pattern: `benchmarks/n64/probe_rom2/main.c`
   `T64BENCH,PROBE_ROM2,...`), so a crash names its case. Keep the timed regions free of new logging.
4. Fix, then build with `python3 scripts/build_probe_rom1a.py --output /Volumes/NVM/Tensor64_work/probe_rom1a_20261019_v2c --obj
   /Volumes/NVM/Tensor64_work/probe_rom1a_20261019_v2c_obj --n64-inst /Users/tech/.local/share/n64-toolchain` (commit sources first;
   it refuses a dirty tree and a stray `probe_rom1a.z64`). Run `pytest benchmarks/n64/probe_rom1a/`. An Ares smoke is optional
   (Ares v148 has no ISViewer, so debugf is invisible there).
5. Append a "v2c" section to the receipt v2 (cause, fix, ROM sha256, HIL command with the v2c build dir and output
   `benchmarks/n64/results/physical-sc64/probe-rom1a-v2c-20261019`).

## Rules
Commit with `git commit -m "..." -- <your paths>` (the checkout's index is shared with other workers; never a plain `git commit`).
`scripts/check_upstream_main_only.sh` first; if origin moved, `git fetch` and rebase only when your tree is clean. Push. Then write
result.json with commits, ROM path + sha256, the cause (file:line) and a <=1000-char summary.
