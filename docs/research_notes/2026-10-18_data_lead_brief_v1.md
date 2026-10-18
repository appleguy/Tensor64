# Brief: T64 Data Lead - grow the clean English pretraining corpus (owner-approved 2026-10-18)

Owner (10:55 PDT selector): "Massively grow the training data set. This learning from existing SLM models and datasets should
be a top priority." Long-running Claude session (Sonnet 5.5), Herdr `claude` session, cwd
`/Volumes/NVM/AI Coding Projects/Tensor64`. Reports to the T64 Lead (pane w1:p5). Keep a cursor + log at
`docs/research_notes/2026-10-18_data_lead_cursor.md` (z-agent docs/WORK_CONTINUITY_GUIDE.md shape).

## Goal and finish line
- **G1 (first, ~1 day):** >= 5B unique, policy-clean, document-deduplicated English tokens in the trainer's v2 corpus format on
  WRX80, with a receipt (sources, licences, filter counts, token counts, SHA manifests, locked-eval disjointness). This
  unblocks a 10B-token run at <= 2 passes.
- **G2 (stretch):** 15-20B unique tokens, plus an ablation-backed source mix.
- Today the trainer sees 961.6M unique general tokens (refined_v3), already ~3.6 passes at 3.5B tokens.

## Learn from existing small-model work first
Start from the published data recipes of small open models and their ablations: SmolLM2/SmolLM3 and the SmolLM corpus
(FineWeb-Edu-dedup, Cosmopedia v2, DCLM-Edu), FineWeb-Edu classifier thresholds, DCLM baselines, TinyStories, and
data-constrained scaling (Muennighoff et al.). Open the pages you cite. Also read `2026-10-17_gap_D_open_data_v1.md`
(prior source survey) and the refined_v3 receipts (`2026-10-16_refined_v3_policy_view_receipt_v1.json`,
`..._policy_exclusion_indices_v1.json`). Write findings to `2026-10-18_data_recipe_survey_v1.md` before bulk work.

## Fixed policy (owner; never relax)
English text only. No code, no math (documents, not just families), no non-English, no persona/roleplay, no refusal text.
Clean licences recorded per source. Run the same screening as refined_v3 (reuse its scripts) and keep locked-eval documents
out (`load_locked_eval_exclusions` in `experiments/t64_quality/train_t64cs.py`). Never stage
`training_material/sources/nintendo_power/`. Nothing private is uploaded anywhere.

## Resources and boundaries
- WRX80 host owner is the "WRX80 Lead" peer (GPUs, disks, llama-swap). Ask it before using disk space beyond a few hundred
  GB, CPU-heavy jobs that could starve training, or any GPU. GPUs are allocated by the T64 Lead; filtering should be CPU.
- WRX80 repo `T:\z-scratch\t64q1\repo` is deploy-only via git (commit on Mac, then `git fetch && git merge --ff-only` there).
- Tensor64 is main-only (`scripts/check_upstream_main_only.sh`); stage only your files; other agents commit concurrently.
- Downloads: public datasets from Hugging Face are fine within the disk budget; record the revision SHA of each.
- Do not touch the training queue (`queue_english_facts_long_wrx80_v2.py`); hand the T64 Lead a corpus root + receipt and it
  queues the run.
- Ask the owner only through AskUserQuestion selectors (recommended option first). Pacific time in all notes.
- Commit trailer: as in recent Tensor64 commits.

## Milestone reports to the T64 Lead
Survey done; first 1B new tokens screened (with filter-rate table); G1 receipt; any policy doubt (stop and ask).
