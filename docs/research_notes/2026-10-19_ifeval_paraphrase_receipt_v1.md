# IFP held-out IF fixture receipt (2026-10-19 20:5x PDT; built by Luna zd 20261019-202546-8cd4, committed by the T64 Lead)

Task: `2026-10-19_luna_task_ifeval_paraphrase_heldout_v1.md`. Luna built and tested the files, then stopped before committing:
its main-only preflight failed (origin advertises archive/* branches). The Lead reviewed and committed them unchanged.

- Fixture `experiments/t64_quality/ifeval_en_paraphrase_v1.jsonl`: 200 rows (ids IFP-*), 454 constraints over 22 SUPPORTED
  types, instruction-type mix matching IFEval lite+ext; deterministic builder `build_ifeval_paraphrase_v1.py`
  (hand-written paraphrase templates, no LLM). sha256 `89f21b6e7792e4cd6e8faedf940d2139f725fa84b5f3ec3bd1fd02ef9ed078a1`.
- Decontamination (builder report): 0 word-8-gram hits against the 541 official IFEval prompts and 91,399 training prompts
  (ifc12 teacher pairs + ifc1/ifc2 corpora); max 5-gram Jaccard of constraint sentences vs IFEval phrasing 0.0 for all 22 types.
- Tests: `test_ifeval_paraphrase_v1.py` 70 passed (compliant + non-compliant responses scored per template).
- Lead review: 6 random rows read; kwargs match the paraphrased wording (e.g. "Cap the text at three sentences" -> less than 4).
- Use: `direct_runs/ifp_heldout_direct_launcher.py` (L97n, DPO s50, DPO s100 x 5 seeds); rule in ledger 2026-10-19 20:35.
