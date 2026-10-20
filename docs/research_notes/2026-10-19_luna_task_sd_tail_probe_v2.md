# Luna task: SD tail probe v2 - measure via cart_card_rd_dram (2026-10-19 18:2x PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Timebox ~40 min. Build + host tests only: no console, cart,
USB or serial access (I run HIL under the SC64 lock).

## Context
v1 (`benchmarks/n64/sd_tail_probe/`, receipt `docs/research_notes/2026-10-19_sd_tail_probe_build_receipt_v1.md`, ROM fdd01bc5,
task `2026-10-19_luna_task_sd_tail_probe_v1.md`). Physical run 2 (18:2x, MEASURED-PHYS; log
`/Volumes/NVM/Tensor64_work/sd_tail_hil_run_2.log`, capture under `benchmarks/n64/results/physical-sc64/sd-tail-2026-10-19_*`):
sd_read_only enabled, cart_init ok, sd_card_init ok, geometry validated (first_lba 2048, last_lba 250347519), repeat read passed,
sd_engram_init ok, then `STATUS,sd_engram_retrieval_check,failed` -> `SD_TAIL_DONE,0`, no measurements. (Run 1 failed only
because the runner closed the debug stdin; fixed in 9a52012.)

The frozen predictions and the earlier MEASURED-PHYS baseline (p50 793 us, `2026-10-17_sd_measured_v1.md`) are for libcart
`cart_card_rd_dram()` (SD -> RDRAM). v1 measures the untested `sc64_sd_engram_prefetch()` SD -> cart-SDRAM staging path, whose
self-check fails on the console.

## Do
1. Measure every case with `cart_card_rd_dram(buf, lba, 1u)` into a 16-byte-aligned static RDRAM buffer (timing only; keep the
   per-read COUNT timestamps, histograms, top-32, error logging). Set the logged `sd_path=cart_card_rd_dram`.
2. Keep the engram retrieval check as a NON-FATAL diagnostic run once before the cases: report which step failed
   (`prefetch`, `wait_ready`, `dma_to_rdram` with its return codes, or `memcmp` with the first differing offset and 8 bytes from
   each side), then deinit and continue. Only call `sc64_sd_engram_deinit()` if init succeeded. Do not change `sc64_sd_engram.c`.
3. Update `scripts/sd_tail_probe_capture.py` + its tests: no longer require a successful engram check; require
   `sd_path=cart_card_rd_dram`; record the diagnostic line.
4. Keep the TOKEN_8RND_PLUS_PI cases (PI from cart SDRAM in 64 KiB chunks, before and mid-stream variants) unchanged otherwise.
   Make sure the PI source range does not overlap the ROM's own code/data in SDRAM or the SC64 save area (cart_size reported
   66977792 = 0x3FE0000) and state the range in the receipt.
5. Rebuild natively (`N64_INST=/Users/tech/.local/share/n64-toolchain`, read-only; do not pass a resolve()d toolchain path: it has
   spaces), update `sd_tail_probe.z64` and the receipt (v2 section: change, ROM sha256, HIL command), host tests pass.

## Rules
Commit with `git commit -m "..." -- <your paths>` (shared index with other workers; never a plain `git commit`; for new files
`git add <file>` first). `scripts/check_upstream_main_only.sh` first; if origin moved, `git fetch` and rebase only when your tree is
clean. Push. Then write result.json with commits, ROM sha256 and a <=800-char summary.
