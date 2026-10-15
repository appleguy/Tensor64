# Engram eight-increment execution, 2026-10-15

Owner intent: optimize Engram training on WRX80 while preserving active coordinator and production queue. This is an independent worker note; coordinator remains owner of training admission.

## Plan and status
1. DONE: repository baseline. Main-only check passed (`./scripts/check_upstream_main_only.sh`). Working tree contains unrelated modifications; do not stage them. Principal coordinator cursor is `docs/research_notes/2026-10-13_principal_architect_cursor.md`.
2. DONE (bounded): WRX80 queue location verified at `T:\\z-scratch\\t64q1\\queue\\english_facts_long_20261013\\state.json`. E: free 26,915,393,536 bytes (~25.1 GiB), just ~5.1 GiB above mandated 20 GiB floor. GPU process list nonempty; no jobs launched or killed. Queue progress/current job not yet reliably parsed; must confirm before any GPU launch.
3. DONE (static inspection): code paths exist: `experiments/t64_quality/collision_aware_engram.py`, `audit_ultra_engram_hash_aliasing.py`, `probe_ultra_engram_causal_ablation.py`, `test_probe_ultra_engram_causal_ablation.py`, `t64cs_hybrid.py`, `e2e_decoder_v1/export_e2e_v1.py`. L110 Engram v2 has 8 hash tables, learned K/V projection and gate, physical prefetch. Existing causal ablation and hashing audits should be reused rather than reimplemented. Actual training optimizer settings require verification from L110 run config.
4. DONE (design): propose matched arms A=current Engram v2 control, B=3x/5x sparse-embedding LR with no decay if supported, C=frozen teacher-grafted 2/3-gram table at equal deployed bytes. First stage <=10M tokens or 2k optimizer steps; survivors 50–100M matched tokens only after measured runtime and resource admission. Predeclare heldout NLL, real generations, factual QA, memory ablation/shuffle, collision occupancy, quantized loss, and full-context physical latency. Two seeds for finalists. Teacher grafting blocked until owner reconciles teacher/GLM hold.
5. DONE (handoff): companion recommendation `2026-10-15_wrx80_engram_training_recommendation.md`; this note documents eight-increment status. No changes to coordinator's cursor because principal is paused until Friday 04:00 local. Both notes are left for its next read; not yet acknowledged by coordinator. No commit/push because repository is actively dirty and notes may be concurrently consumed.
6. PENDING: read actual WRX80 queue state and L110 configs; use existing queue admission mechanism to launch short A/B pilots when idle and E: floor is safe. Do not create a second scheduler.
7. PENDING: run existing independent eval and causal ablation; compare NLL, 48x128 generations, knowledge QA and table compression. Do not conflate training loss with intelligence.
8. PENDING: export winner and validate bit-exactness on host + physical N64 under SC64 lock; benchmark 128-token context and memory/ROM accounting; no ROM over 64 MiB SC64 SDRAM.

## Findings that change prioritization
- L110 Engram v2 reported -0.21 heldout NLL; physical integration 433.4ms/token and 6.89MiB RDRAM. Baseline 451.7ms/token comes from a different run, so do not assert an Engram speedup.
- Physical ROM staging had to compact 1,062 active table rows to ~79KB; full 79.7MB ROM wrapped 64MiB SC64 SDRAM. Favor sparse compact active-row export.
- At ~25.1 GiB E: free, staging large teacher features on E: risks the 20 GiB reserve. Prefer existing T: scratch only if its filesystem/free capacity and queue rules allow it.
- Coordinator is paused; active autonomous WRX80 queue is not an invitation to start competing experiments.

## Immediate next owner action
Read both notes, audit actual L110 optimizer/config and queue status, choose a cheap worker to add *only* the missing training flags/tests to existing code, and queue pilots behind existing jobs. Avoid agentic drift, new abstractions, and duplicate heavyweight runs.
