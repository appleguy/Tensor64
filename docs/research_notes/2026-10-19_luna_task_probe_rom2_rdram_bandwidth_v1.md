# Luna task: build probe ROM 2 (RDRAM / SP DMA / CPU cache bandwidth under PI), no physical run (2026-10-19 16:15 PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Owner (2026-10-19): "[...] pegging the data transfer busses
(both RDRAM and PI Bus) [...]?" RDRAM bandwidth was never measured on current code. Approved plan:
`docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` (ROM 2, section 5), with one addition below.

## Scope
1. ROM 2 exactly as planned: SP DMA RDRAM->DMEM sizes 32..4096 B, RDRAM offsets mod16 0/8 where the API permits; CPU cached sequential
   read working sets 4/8/16/32/64 KiB (warm 4 KiB vs cold/streaming); each alone and while a validated continuous PI DMA at PWD=5
   (LAT/PWD/PGS/RLS 5/5/15/1) writes a disjoint RDRAM range; five randomized repetitions; exact byte validation.
2. Addition (answers the owner's CPU question cheaply): CPU-only GEMV slices, INT8 and packed INT4 weights x INT8/INT16 activations,
   64x512 and 128x512, warm-cache and cold-weight modes, exact int64 oracle + CRC, alone and under PI. Frozen predictions from the
   plan (INT8 13 [8,20], INT4 9 [5,15] MMAC/s). ROM 3 (CPU+RSP split) is deferred; record that.
Frozen predictions for every case go into the manifest and doc BEFORE any run.

## Rules
Same as the ROM 1a task (`docs/research_notes/2026-10-19_luna_task_probe_rom1a_kernel_formats_v1.md`, "Rules"): physical-evidence +
codesign-provenance skills, crash recovery first line + link, META schema for strict extraction, reuse `cost_primitives*` /
`codesign_probe.c` / strict extractor, NO console/SC64/serial access (physical run is mine under the HIL lock), never touch running
WRX80 jobs / GPUs / queue files / other agents' uncommitted files / `~`, commit only your files on main after the guard, pytest from
repo root (no -I). Coordinate nothing with the ROM 1a worker except: do not edit the same files; if you both need a shared helper,
copy it into your own probe file.

## Deliverables
ROM source + build script + strict verifier + tests; `.z64` path and SHA256; run manifest; `docs/research_notes/2026-10-19_probe_rom2_build_receipt_v1.md`
with host/Ares results, the exact HIL run command, expected run time on hardware, and risks.
