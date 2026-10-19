# Luna task: ROM 2 physical hang diagnosis + fix (2026-10-19 16:52 PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Timebox ~45 min. No console / SC64 / USB access (I run HIL).

## Evidence
- ROM `benchmarks/n64/probe_rom2/build/t64_probe_rom2.z64` sha256 4896c878... (receipt `2026-10-19_probe_rom2_build_receipt_v1.md`).
- Physical run 16:42 PDT via `scripts/run_probe_rom2_physical.py` (676025a): upload + boot OK; guest USB log printed only
  `T64BENCH,SAVE_DMA_COMPLETE,RUN,seq=1`, then nothing for >10 minutes (receipt estimate 2-4 min). No `PROBE_ROM2_DONE`, no
  `SAVE_DMA_COMPLETE,DONE`. Run log + receipt: `benchmarks/n64/results/physical-sc64/probe-rom2-20261019/` (run_receipt.json,
  guest_usb.log). The runner's session limit (900 s) then AUX-rebooted the console.
- The receipt's Ares attempt also never reached its terminal event in ~35 s (state marker stayed RUN). Treat that as a likely
  reproduction: debug in Ares first (headless / no Vulkan if possible; if Ares forces paraLLEl-RDP, keep runs short).

## Suspects to check (not conclusions)
1. `PI_BSD_DOM1_REG` is set to LAT/PWD/PGS/RLS = 5/5/15/1 in `main()` BEFORE `dfs_init` and the 1 MiB `dma_read` in
   `setup_pi_source`. Compare with the LAT value the accepted SOL5 PWD=5 build used (grep the SOL5 pipeline source / receipts for
   `PI_BSD_DOM1` / LAT); a too-short LAT could corrupt or stall cart reads. Consider setting the fast timing only around the measured
   PI cases, after DFS setup.
2. Any wait without a timeout: libdragon `rsp_load_data` (SP DMA busy wait), `dma_read`, cache invalidation loops, the telemetry
   buffer when 370 records x ~90 B may exceed the 32 KiB SRAM image (check `hardware_telemetry.c` capacity behavior).
3. Progress markers: add a `debugf` heartbeat per phase (init done, warmups done, each sample index) so the next physical run shows
   where it stops; keep SRAM untouched during timed work (no host polling).

## Deliverables
Root cause (with evidence: Ares log line / code path), the minimal fix, rebuilt ROM (read-only toolchain
`N64_INST=/Users/tech/.local/share/n64-toolchain`), new sha256, an Ares functional pass to terminal DONE if Ares allows, updated
receipt section "Hang fix v2" in a NEW file `2026-10-19_probe_rom2_build_receipt_v2.md`, and the runner's pinned ROM_SHA256 updated in
`scripts/run_probe_rom2_physical.py`. Frozen predictions in `run_manifest.json` must not change (fix code only). Tests pass, commit on
main (scripts/check_upstream_main_only.sh first; pull --rebase if origin moved; never touch other agents' dirty files), then write the
zd result.json with commit, ROM path + sha256, root cause in <=1200 chars.
