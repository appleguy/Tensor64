# Pipe WP3a result receipt

Task `20261023-125151-05fb` is complete. The folder contains the per-basic-block instruction/dependency inventory, deterministic stdlib Go generator, exact fv3_r1 `attention` disassembly and SHA-256, symbolic cycle model, three manual-backed hand spot checks, and the source-cited deep research report in [`deep_research.md`](deep_research.md).

`go run gen_inventory.go fv3_r1_attention.objdump.txt` reproduces `inventory.json` byte for byte. The captured ELF/ROM hashes match fv3_r1. A full-context regular-FP scenario produces an **ANALYTIC 44.18048 ms** FPU-latency sum; its ratio to the **MEASURED-PHYS 82.043 ms** anchor is 53.85%, but that is not an attribution of measured time. The actual token position, dynamic FP paths, call costs, cache service, and stage-time allocation remain **UNKNOWN**. The report also identifies GCC 16.2.0's existing VR4300 scheduling description and compares its limits with the vendor manual.

No decoder changes or physical runs were made. Only this folder is included in the task commit.

## Errata after the blind second grade (2026-10-23 PDT; GRADE2_DISPOSITIONS.md)

- "The actual token position ... remain UNKNOWN" is wrong for the anchor token: capture fv3_r1 telemetry logs `ctx=128` for token i=3 (`i=2` has ctx=127), so n=128 is the measured position, not a ceiling. Dynamic FP paths, call costs, cache service and stage-time allocation remain UNKNOWN.
- The 202-cycle row and the 44.18048 ms / 53.85% figures are invalidated as durations (three verified row errors, see `ideal_cycles.md` banner).
- "`go run gen_inventory.go ...` reproduces `inventory.json` byte for byte" was re-run by t64-codesign on 2026-10-23 with an NVM Go cache: byte-identical.

