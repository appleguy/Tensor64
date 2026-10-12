# Tensor64 / Ultra independent persona comparison

**Status as of 2026-10-11:** 8 designed arms; 36 novel matched study prompts; 16 **coordinator-authored** preview replies for 2 matched scenes. Exactly 0 generated model replies, 0 independent human ratings and 0 human-voted winners. **B remains the baseline**.

## Files
- `voice_cards_v1.json`: eight orthogonal voice hypotheses with global shared ontology, correctness, brevity, boundaries, plus style-specific positive and negative constraints.
- `matched_study_v1.json`: 36 non-training, original research prompts, history, response budgets, age context and hard gates. All eight arms use each exact same prompt.
- `authored_prototypes_v1.json`: anonymized owner-only illustrations, **not a model benchmark**. Same eight stable numbers across two scenes. Do not send private key to blind scorers.
- `preview_key_PRIVATE_v1.json`: internal mapping of owner preview numbers to design arms. Exclude from independent scoring packages.
- `authored_token_metrics_v1.json`: true Tensor64 tokenizer counts and implied **decode-only** durations, not N64 hardware measurements.
- `blind_scoring_rubric_v1.json`: rating template and fatal failure taxonomy; **no ratings recorded**.
- `study_protocol_v1.md`: inference admission, isolation, randomization, rigorous design and next steps.
- `validate_study_v1.py`, `test_validate_study_v1.py`: input integrity, boundaries, 120/40 SHA-256 check only (old eval text never opened for prompt design) and tokenizer measurement.

## Evaluation boundary
Do not train on comparison prompts or authored previews. Keep frozen 120 and 40 eval fixtures separate. Research authorization allows private tests, not distribution. No external model services or host workload changes were made. Do not interpret the preview samples as source model outputs, independent preference or training gold.

## Run
```sh
./scripts/check_upstream_main_only.sh
.venv/bin/python -m unittest persona/ultra/research_persona_comparison/test_validate_study_v1.py -v
.venv/bin/python persona/ultra/research_persona_comparison/validate_study_v1.py --write-metrics
```
At the research-design checkpoint, 16/16 preview replies meet 48-token budget. Time estimates are tokens/1.0 and tokens/1.5 seconds, *decode only*, not measured on console.

## Next increments
1. Freeze voice cards and obtain owner top-two/three ranked prototype directions. Avoid treating owner taste as blind-model quality.
2. Observe Mac Pro and WRX80 inference workload state and arrange an already-idle, same-model endpoint without interrupting training or agents.
3. Generate all eight arms under matched tokenizer/model/settings with original 36 study prompts, preserve raw outputs and generation manifests.
4. Build per-prompt seeded blind rating packs, obtain independent human assessments and separate hardware identity/fact/boundary hard-gate reports.
5. Run repeated-seed uncertainty and real tokenizer distributions, contextual switching analyses, then user finalist adjudication.
6. Only after finalist choice, prepare equal-budget candidate SFT work from the same base checkpoint with no eval contamination; no deployment or production-model replacement.
