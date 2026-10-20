# Sonnet task: code placement, code size, I-cache and cache-control workstream, stage 1 (2026-10-19 22:4x PDT)

From `t64-codesign`. Claude Sonnet, medium effort, ~90 min. Host-only: no console/SC64/USB/SD, no `scripts/run_*` or `scripts/sc64_*`
(I run physical probes under the SC64 lock). Builds and host tests are allowed.

## Owner request (verbatim, 2026-10-19 ~22:4x PDT)
"Include a workstream to optimize code placement, size, icache and cache control generally"

## Trigger (MEASURED-PHYS 2026-10-19)
MoE held-out v2.2: identical source to ROM A but `moe_contract.o` linked before `e2e_core.o` moved `attention` to 0x80014460; its
softmax exp loop shared 8 direct-mapped I-cache lines with libm `lrintf` (called per element via `e_expf`,
`benchmarks/n64/kernels/t64_kernels.h:95`): asoft 117 vs 49 ms/token (+67 ms, ~448 vs ~188 ticks/element). Fixed by link order in
v2.3 (7038988) and `scripts/check_icache_alias.py` (pair check). Base GEMV overlay choice cost another ~25 ms.

## Mandatory reading (AGENTS.md)
`.agents/skills/n64-reference-research/SKILL.md`, `.agents/skills/codesign-provenance/SKILL.md`, `.agents/skills/physical-evidence/SKILL.md`;
`/Volumes/NVM/n64-research/AGENTS.md`, `n64-reference/RESEARCH_MAP.md`, `skills/n64-corpus-navigation/SKILL.md`, and the pertinent
specialized skills (`n64-cache-and-dma-coherency`, `n64-rsp-and-sp-dma`, `tensor64-codesign`). Cite primary-source locators for every
VR4300 cache fact (I-cache/D-cache size, line size, mapping, miss penalties, CACHE op semantics incl. Create Dirty Exclusive, uncached
segments, write-back behavior). Never copy restricted source files into this repo.

## Stage 1 deliverables
1. Generalize `scripts/check_icache_alias.py` into a hot-set audit: from the ELF (nm/objdump) plus the measured stage profile, list the
   decode hot functions/loops (softmax/exp, norm/quant, rope, CPU SwiGLU/epilogue, GEMV host wrappers, rspq submit paths, libm/libgcc
   helpers they call), their sizes, total hot footprint vs 16 KiB, and every pairwise I-cache conflict. Run it read-only on ROM A
   control, X5 build 24 and MoE v2.3 ELFs (paths in `2026-10-19_heldout_*_build_receipt_v1.md`); report results.
2. Code placement plan: `-ffunction-sections` + a linker ordering file or `.text.hot` section so the hot set is contiguous and
   conflict-free; remove the libm call from the exp loop (inline rounding); code-size levers (-O2 vs -Os per file, inlining limits) and
   their I-cache effect. Prototype on one ROM in a build dir (not committed defaults) only if cheap; host tests + byte-identical oracle.
3. D-cache and cache control: conflict analysis for activation/KV/scale buffers (8 KiB direct-mapped), Create Dirty Exclusive for
   write-only output buffers, writeback/invalidate cost around DMA, cached vs uncached access choices; list candidates with expected
   ms/token (ANALYTIC, label it).
4. Physical probe plan (not run): 2-3 small probe ROMs with predictions to be frozen before running (I-cache alias penalty curve,
   hot-set placement on/off for the real decode, D-cache conflict/CDE for one buffer), each linking crash_recovery and following
   `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`.
5. A builder guard proposal: run the hot-set audit in every ROM builder and fail on conflicts in the hot set; SIM note for a code-layout
   term.
Write `docs/research_notes/2026-10-19_code_placement_cache_workstream_v1.md` (<2,000 words + source table). Git:
`bash scripts/check_upstream_main_only.sh`; `git add` only your files; `git commit -m "..." -- <paths>`; push main.
