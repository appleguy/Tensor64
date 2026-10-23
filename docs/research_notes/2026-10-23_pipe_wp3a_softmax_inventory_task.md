# Task: Pipe WP3a — source-cited instruction/dependency inventory of the CPU softmax stage (`asoft`)

Ask: build a reproducible instruction and dependency inventory for ONE function path, the VR4300 CPU softmax stage of the e2e decoder, and compare its ideal cycles with the measured stage time. This is the "next bounded result" of `docs/research_notes/2026-10-22_pipe_wp0_v2_review.md` (Sol failed the speculative-constants ranking). Owner context: pipeline/hazard-level scheduling of CPU and RSP is a standing owner ask (plan: `2026-10-22_pipe_microarch_scheduling_plan_v1.md`, WP3).

## Scope
- Source: `benchmarks/n64/e2e_decoder_v1/e2e_core.c` softmax loop (about lines 240-260: max scan, `sc[t] = e_expf(sc[t] - mxs)`, running sum, normalise) and `e_expf` -> `t64_expf` (find its definition). Exact floating-point semantics must be preserved in anything you propose.
- Binary: the ELF/ROM built from the same sources as the fv3 captures (`fv3_r1..r3`, stage `asoft`). Find the build recipe and ROM hash in the fv3 evidence under `/Volumes/NVM/Tensor64-Private/` and `benchmarks/n64/`; if you cannot reproduce that exact build, use the nearest build and label it so. Disassemble with the repo's MIPS toolchain (`mips64-elf-objdump -d`).
- Measured anchor (MEASURED-PHYS, review table): CPU softmax stage 82.043 ms in fv3_r1 token 3; CPU at 93.75 MHz. Treat as the target to explain, never to tune toward.

## Deliverables (new folder `docs/research_notes/pipe_wp3a_20261023/`)
1. `inventory.md`: per basic block: address range, instruction count, mix (load/store/int/FPU/branch), loop trip count with its derivation from the source (context length, heads), dependency chains (load-use, FPU latency, mul/div), each latency cited to a page or section of the pinned VR4300 manual (find it under `/Volumes/NVM/n64-research/n64-reference/`; read that directory's README and `skills/` index first) or marked UNKNOWN. Cache, DMA and queue effects are UNKNOWN unless measured.
2. `inventory.json` plus a generator (`gen_inventory.go`, stdlib only; Go per fleet policy) that rebuilds it from the objdump text; commit the objdump text you used and its SHA256.
3. `ideal_cycles.md`: symbolic total = sum(block cycles x trips) with UNKNOWN terms kept symbolic; ideal ms at 93.75 MHz; fraction of 82.043 ms explained; list of what would have to be measured to close the gap. No tuning.
4. Three spot checks done by hand, each quoting the objdump lines and the manual passage.
5. Candidate reorderings (optional, max 3), each with a legality note (data, flag and exact-FP constraints). No code changes to the decoder.

## Finish line
`go run gen_inventory.go <objdump.txt>` reproduces `inventory.json` byte for byte; every latency has a citation or UNKNOWN; the spot checks match. Failures and unknowns stay in the files.

## Rules
No console, GPU or SSH. Do not touch other agents' files or the SC64 lock. Label every number MEASURED-PHYS / EMULATOR / ANALYTIC / UNKNOWN. Do not invent latencies. Commit only your folder with `git commit -- <paths>`. Writing the `RESULT.md` receipt in your folder and a one-line herdr/peer receipt to `t64-codesign` is authorized. Final message: paths only, under 150 words.
