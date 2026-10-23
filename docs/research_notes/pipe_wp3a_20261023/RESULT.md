# Pipe WP3a result receipt

Task `20261023-125151-05fb` completed. The folder contains the per-basic-block inventory and deterministic stdlib Go generator, exact fv3_r1 `attention` disassembly plus SHA-256, symbolic ideal-cycle model, physical-stage comparison, and three manual-backed spot checks.

The input ELF/ROM hashes match fv3_r1. `go run gen_inventory.go fv3_r1_attention.objdump.txt` reproduces `inventory.json` byte for byte. The full-context regular-FP scenario's known FPU-chain subtotal is **ANALYTIC 44.18048 ms (53.85%)** against **MEASURED-PHYS 82.043 ms**. The actual token position, data-dependent path, library/callback timing, cache service, and other unmeasured terms remain **UNKNOWN**; no tuning or decoder code change was made.

The repository commit is recorded in the task's `result.json` receipt. Only this folder is included in that commit.
