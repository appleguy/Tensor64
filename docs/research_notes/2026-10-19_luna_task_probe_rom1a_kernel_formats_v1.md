# Luna task: build probe ROM 1a (INT4 kernel formats + batch-k), no physical run (2026-10-19 16:15 PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Owner (2026-10-19): "Are we fully utilizing the compute of both
CPU and RSP to the extent it could be conceivably valuable [...]?" The approved plan is
`docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` (ROM 1, section 5). I approved a SPLIT: this task builds ROM 1a only.

## Scope (ROM 1a)
Cases at 32x64 and 512x512 (and 1024x512 / 512x1024 if cheap), fixed seeds, identical activations, the SOL5 activation contract:
1. Control: the promoted `ScaledGemv_Batch` in `benchmarks/n64/kernels/rsp_scaled_i4.S` exactly as SOL5 links it (must reproduce
   120.7 MMAC/s within [108,134] at 512x512 on hardware later).
2. Symmetric INT4 with one Q-format scale per output row, no zero point, no per-64 group scale/sum correction (new overlay/command;
   do not modify the promoted kernel's existing commands).
3. Batch-k INT4: one weight unpack shared across k = 2, 4, 8 activation columns (current grouped-INT4 contract per column), outputs
   k vectors; handle accumulator/register pressure as the plan describes (DMEM partials).
Each case: exact int64 CPU oracle for its declared integer contract, output CRC, DMEM/output guard canaries, compute-only control
(resident DMEM) separated from DMA-inclusive timing, >= 5 alternating-order repetitions after warmup, raw CP0 Count start/issue/end.
Put the frozen predictions from the plan (median + 80% interval per case) into the ROM's manifest and the doc BEFORE any run.
ROM 1b (INT8, INT2, ternary) is NOT in scope.

## Rules
Load and follow `.agents/skills/physical-evidence/SKILL.md` and `.agents/skills/codesign-provenance/SKILL.md`; the n64-research corpus
skill `n64-rsp-and-sp-dma` for RSP hazards. `main()` must call `t64_crash_recovery_install();` as its first executable line and link
`crash_recovery.o` + `sc64aux.o` (AGENTS.md). Reuse the existing harnesses (`cost_primitives*`, `codesign_probe.c`, SOL5 build
scripts, strict capture extractor); META schema line required so `benchmarks/n64/extract_hardware_telemetry.py` and a strict verifier
accept the capture. Build natively, run host oracles/tests, and run an Ares functional pass if the toolchain is present (label ARES).
NO console/SC64/serial access in this task: the physical run is mine under the HIL lock. Never touch running WRX80 jobs, GPUs, queue
files, other agents' uncommitted files (e.g. `docs/research_notes/2026-10-18_data_lead_cursor.md`, `experiments/t64_quality/g3b_*`),
anything under `~`. Commit only your files on main (`bash scripts/check_upstream_main_only.sh`, `git pull --rebase --autostash`,
commit, push). Tests: `/opt/anaconda3/bin/python3 -m pytest -q <files>` from repo root (no -I).

## Deliverables
ROM source + build script + strict verifier (or verifier mode) + tests; built `.z64` path and SHA256; a run manifest (cases,
repetitions, PWD, expected SRAM layout, frozen predictions); `docs/research_notes/2026-10-19_probe_rom1a_build_receipt_v1.md` with
host/Ares results, exact run command for the HIL session (`scripts/sc64_lock.py` / `sc64_live.py` path), and known risks. If the
symmetric-row-scale or batch-k kernel cannot pass the exact oracle, ship the passing cases and record the failure.
