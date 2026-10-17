# Handoff: GLM R4 accepted follow-ups (Luna, 2026-10-17)

Context: `docs/research_notes/2026-10-17_glm_flash_r4_review_triage_v1.md` (Accepted table). Read `AGENTS.md` first.

Rules: work in the canonical checkout on main; run `scripts/check_upstream_main_only.sh` before each unit; one
small commit per task, stage only files you touched (never `git add -A`); pull --rebase before push; never touch
`training_material/sources/`, G3 SRAM files, `scripts/model_cost.py`; no GPU/large-model jobs, no WRX80, no N64
hardware. Host-only C (cc) and Python tests. If a task proves already done or wrong, record why and skip it.
Commit messages end with `Co-Authored-By: GPT-6-Luna (Codex) <noreply@openai.com>`.

- **T2 (highest value): Engram hash + dequant parity at scale.** Host test that draws ≥1e6 seeded random
  order-2 and order-3 token tuples (incl. sentinel 8192 / boundary positions) and asserts the Python training
  hash (find it from `experiments/t64_quality/export_engram_v2.py` / the Engram v3 model code) equals C
  `engram_v2_hash_o2/o3` in `benchmarks/n64/engram_reference.c` for all 8 tables and the v3 table sizes, plus
  INT8/INT4 row dequant bit-equality on random rows. Use a small C harness compiled with cc emitting a digest,
  or ctypes. Must run in < 2 min. Report the v3 config you covered.
- **T3: content-bound simulator fixtures.** Fixture generator stores `sim_source_sha256` (sha256 over the
  SIM_DEPS files listed in `experiments/t64_quality/test_sim_expected_freshness_guard.py`);
  `experiments/t64_quality/e2e_decoder_v1/verify_e2e_physical_sram_v1.py` refuses when it is missing or
  differs (with an explicit `--allow-legacy-fixture` escape that is reported in output). Unit test.
- **T4: Wilson 95% CIs** for every proportion in `experiments/t64_quality/scorecard_report_v1.py` output
  (mc600 acc, freeform win-rate, ifeval prompt/instruction strict/loose). Keep existing keys; add `_ci95`.
- **T1 (small): label + SD telemetry.** Relabel "7.60 MiB" → "7.245 MiB (7,597,480 B)" in
  `codesign/include/rdram_memory_map.h`, `codesign/tools/rdram_floorplan_visualizer.py`,
  `.agents/skills/n64-rdram-floorplan-codesign/SKILL.md`. In `benchmarks/n64/sc64_sd_engram.{c,h}` add
  `empty_slot_misses` (invalid-flag) separate from `collision_rejections`, and make `timeout_cycles==0` use a
  finite default. Keep it compiling (host build if one exists).

Finish: append a short results section to this file (commits, test commands + pass output, anything skipped),
commit, push, then stop.
