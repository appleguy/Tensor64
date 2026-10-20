# Luna task: ROM 2 v4 physical results vs frozen predictions (2026-10-19 18:3x PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Timebox ~60 min. Host analysis only: no console access.

## Input (MEASURED-PHYS, verified capture)
`benchmarks/n64/results/physical-sc64/probe-rom2-v4-20261019/` (ROM 464c1857, strict verifier: 74 cases, 370 records, 185 PI
overlap records; `telemetry.txt` fields case_id|sample|start|issue|work_start|work_end|pi_end|result_crc32|pi_crc32|valid|overlap,
CP0 Count at 46.875 MHz; PI timing 5/5/15/1 only around measured transfers). Frozen predictions: `run_manifest.json` in that dir
(= `benchmarks/n64/probe_rom2/run_manifest.json` at 158287b; only CRC/ROM sha changed since the original freeze, see receipts
v1-v3). Probe design/task: `docs/research_notes/2026-10-19_probe_rom2_build_receipt_v1.md`,
`2026-10-19_luna_task_probe_rom2_rdram_bandwidth_v1.md`. Earlier failed runs (v1 hang, v2 CRC, v3 72/74) stay as evidence.

## First-pass numbers from the Lead (check them, do not trust them)
Inside the frozen 80% tick interval: 10/74 (CACHE 10/10, SP_DMA 0/32, CPU_GEMV 0/32). SP DMA much FASTER than predicted (fixed
~138 ticks; 4 KiB ~590 ticks ~ 325 MB/s vs predicted median 72 MB/s). CPU GEMV ~3x SLOWER (i8 64 rows ~352k ticks vs [76.8k,
192k]); warm vs cold weights nearly identical; PI concurrency costs ~0.5%. Check whether the CPU GEMV is a slow C implementation
(cycles/MAC vs VR4300 expectations; read `gemv_fast` and its disassembly with mips64-elf-objdump from
`N64_INST=/Users/tech/.local/share/n64-toolchain`, read-only) before calling it a hardware fact; check how the SP DMA timing
window and the predictions' units/basis were defined (API entry vs DMA busy), i.e. whether the miss is the model or the window.

## Deliver
1. `codesign/tools/analyze_probe_rom2_v1.py` (+ pytest on a tiny synthetic telemetry): per case median/p10/p90 ticks, derived
   rate in the manifest unit, inside/outside the frozen interval, solo vs pi_pwd5 delta, PI DMA duration/rate during overlap
   (pi_end - issue), and a fixed-overhead + per-byte fit for SP DMA (report residuals).
2. Report `docs/research_notes/2026-10-19_probe_rom2_physical_results_v1.md`: tables per family; what the misses imply for the
   simulator terms (SP DMA cost model, CPU GEMV rate, RDRAM contention under PI streaming) with each number labeled MEASURED-PHYS
   with path; which existing simulator parameters (`codesign/` - find the SP DMA / CPU GEMV / contention terms and cite file:line)
   would change and by how much; held-out status (these predictions were frozen before the run: this is a held-out test of the
   prior, not a fit). No simulator code changes in this task.
3. Commit with `git commit -m "..." -- <your paths>` (shared index; `git add` new files first). Results JSON may go under
   `codesign/results/` (ignored private symlink; do not stage it). Push if origin has not moved. Write result.json with commits and a
   <=1200-char summary of the key numbers.
