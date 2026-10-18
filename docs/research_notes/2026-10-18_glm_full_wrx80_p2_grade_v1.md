# Grade: GLM-5.3 Full (WRX80) on P2 bounded_prompts_v2@bca62a9 (2026-10-18 10:00 PDT)

Answer: NVM `benchmarks/colibri-optimization-20261014/wrx80-owner/wrx-results-20261018/full-P2-bca62a9/answer.md`.
Run: 681 / 1724 / 1061 tok, 2952 s, decode 0.72 tok/s, stop. Compared with Flash P2 (same prompt, `..._p2_grade_v1.md`).

**Grade: useful, slightly below Flash P2.**
- Same diagnosis as Flash (content, not volume; invert the mix to constraint-heavy; DPO as a follow-up after an SFT gate).
- Better than Flash: answer-length budget consistent with the 96-token cap (~75-token median answers, ~4M constraint
  tokens; Flash budgeted 160 tokens/answer); adds an MC >= .28 regression guard to the gate - ADOPTED.
- Errors: treats the student as a "3.5B model" (it is ~25M params trained on 3.5B tokens), so its "~44 steps" figure is
  invalid; argues 2 epochs is "the largest effect" from S3 (.008 -> .075) while ignoring the S4 1 -> 2 epoch null
  (.033 -> .042) that Flash used correctly. 25% general slice vs Flash's 20% - no material difference.
- Prediction 15-22% (Flash 15-25%); backbone trigger prompt-strict < .10 (Flash: <= .15 with instruction-strict >= .24).
  Keep the pre-registered gate at >= .15; record Full's < .10 as the "backbone, not data" threshold.

Gate for the first teacher arm (unchanged except the MC guard): prompt-strict >= .15, instruction-strict >= .24, MC600 >= .28,
clean EOS >= 98%, median <= 80 tokens.

Model capability note: Full's reasoning was shorter (1724 vs 2396 completion tokens) and made one scale error Flash did not;
at ~2.4x Flash's wall time, Flash remains the default for bounded design questions until a Full answer beats it.
