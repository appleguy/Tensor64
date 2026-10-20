# Sonnet task: stale-assumption audit of the co-design lane's documents (2026-10-19 22:2x PDT)

From `t64-codesign`. Claude Sonnet, medium effort, ~60 min. Read-only except one committed note. No GPU/WRX80/console.

## Owner request (verbatim, 2026-10-19 ~22:2x PDT)
"Can you check all of your assumptions? For example, don't we have a clear path to solve 10 X data repetition and get it down to as
low as 1X if that's what we want? Pretty much no matter how long we train, probably the data is available?"
(The owner was right: "~962M unique tokens, ~10x repetition" was stale; G1 = 4.26-4.59B unique, G2 ~40-55B est. in build.)

## Do
For every factual premise in these documents, check it against the newest evidence in `docs/research_notes/ULTRA_DECISION_LEDGER.md`
(read entries from 2026-10-18 on), `docs/research_notes/2026-10-13_principal_architect_cursor.md` (latest sections),
`docs/research_notes/ASSUMPTIONS_REGISTER.md`, run specs and receipts:
- `2026-10-19_capacity_maximization_plan_v1.md` (Q1-Q12 tracker, W0-W7), `2026-10-19_capacity_candidates_pareto_v1.md`,
  `2026-10-19_w5_codesign_proxy_specs_v1.md`, `2026-10-19_w4_capacity_review_brief_v1.md` (fixed facts), the three held-out prediction
  notes (`2026-10-19_heldout_*_predictions_v1.md`), `2026-10-19_codesign_lead_cursor.md` ("Facts for picks"),
  `2026-10-19_distillation_upstream_survey_v1.md`, `2026-10-19_eval_instrument_upstream_survey_v1.md`, and the W1 simulator inputs
  named in those docs (`codesign/tools/capacity_candidates_v1.py` constants).
Categories: data quantity/repetition, model param counts, token budgets, GPU throughput/availability, N64 hardware constants
(RDRAM limit, PI MB/s, SD ms/read, CPU MMAC/s, head ms), eval noise (MC600 SE, seed spread), checkpoint verdicts (L255/L256/L257/L258,
MoE/Engram scores), teacher facts, owner decisions.

## Deliverable
`docs/research_notes/2026-10-19_codesign_assumption_audit_v1.md`: a table (assumption | where used, file:line | current evidence with
path/ledger date | status HOLDS / STALE / UNVERIFIED / CONTRADICTED | consequence | fix), most consequential first; then a short list
of decisions that change if the stale items are corrected. Do not edit the audited files. Git: `bash scripts/check_upstream_main_only.sh`;
`git add <file>`; `git commit -m "..." -- <file>`; push main.
