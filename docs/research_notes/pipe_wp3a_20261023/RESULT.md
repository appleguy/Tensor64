# Pipe WP3a result receipt

Task `20261023-125151-05fb` is complete. The folder contains the per-basic-block instruction/dependency inventory, deterministic stdlib Go generator, exact fv3_r1 `attention` disassembly and SHA-256, symbolic cycle model, three manual-backed hand spot checks, and the source-cited deep research report in [`deep_research.md`](deep_research.md).

`go run gen_inventory.go fv3_r1_attention.objdump.txt` reproduces `inventory.json` byte for byte. The captured ELF/ROM hashes match fv3_r1. A full-context regular-FP scenario produces an **ANALYTIC 44.18048 ms** FPU-latency sum; its ratio to the **MEASURED-PHYS 82.043 ms** anchor is 53.85%, but that is not an attribution of measured time. The actual token position, dynamic FP paths, call costs, cache service, and stage-time allocation remain **UNKNOWN**. The report also identifies GCC 16.2.0's existing VR4300 scheduling description and compares its limits with the vendor manual.

No decoder changes or physical runs were made. Only this folder is included in the task commit.
