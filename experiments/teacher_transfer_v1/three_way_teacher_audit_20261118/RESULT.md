# D640 teacher choice: bind and compare the two retained 3-way judges

**Recommendation:** Nemotron is the strongest retained answer-style control for
a later comparison, not an approved D640 distillation teacher. Keep plain CE as
the default; keep LFM3 for scoring infrastructure, not default KD. Do not switch
to Ling based on stopping alone.

The [receipt](receipt.json) binds all 531 judge packet pairs to the three
original saved answer files and the key, including the exact common prompt
and stripped answer bytes. It validates strict rubric booleans and compares
the two judges only on their 530 common rows (176 complete three-pair
prompts; 131 shared reference-present pairs). The archived judge scripts
format the question and answers, not the packet IDs or key; there is no
independently authenticated service/request transcript in this audit. The
rubric explicitly **excludes factual accuracy**. Attaching a reference
does not turn the result into a correctness rating.

| Pair (first minus second) | DeepSeek wins / losses / ties | Qwen wins / losses / ties | Equal-side net win margin, DeepSeek / Qwen |
|---|---:|---:|---:|
| Nemotron vs Ling | 102 / 62 / 13 | 116 / 59 / 2 | +22.7 / +32.0 pp |
| Nemotron vs LFM3 | 131 / 39 / 6 | 92 / 84 / 0 | +51.4 / +5.8 pp |
| Ling vs LFM3 | 113 / 61 / 3 | 68 / 109 / 0 | +28.4 / −22.7 pp |

The margin averages `(wins−losses)/all` across the two observed position
strata with equal weight; it controls imbalance in assignment, **not**
counterfactual answer-order effects. DeepSeek picks A/B/tie 301/207/22;
Qwen 226/302/2. They agree, ties included, on 340/530 (64.2%). Both pick
Nemotron over Ling in both positions and by aggregate margin in the
reference-present slice. For Nemotron vs LFM3, Qwen changes direction with
position: Nemotron wins 49–32 when shown second, loses 43–52 when shown
first. Both aggregate margins still favor Nemotron on reference-present
rows, but the effect size is judge-dependent. Do not pool judges as
independent votes or count each answer's two appearances as independent items.

Both judges mark Ling clean-ending more often than either alternative
(304/354 DeepSeek, 273/354 Qwen). This agrees in direction with the
[separate stop-label audit](../ling_nemotron_quality_20261116/RESULT.md)
but does not reverse the stronger Nemotron full-rubric preference.
These data cover the common retained cohort, not filtered generations,
matched serving/quantization, or other prompts. No cross-teacher scoring
rate comparison on W680 follows from these files.

**Next gate:** Keep the saved comparison for style. To choose a KD
teacher, first require a held-out, reference-grounded comparison with
both presentation orders or independent readers, and matched serving
settings/caps. Then require a teacher-specific, exact student target
contract and a matched D640 CE-vs-KD student gain with the frozen EOS and
coherence gates. The retained CE and adverse KD evidence is in the
[D640 recipe decision](../../g2b_sft_design/retro_run/d640/RECIPE_DECISION_20261118.md).
Do not rerun a teacher, judge, or training job merely to fill missing
cells without separate admission.

Reproduce from this directory with
`python3 teacher_choice_audit.py --packet PRIVATE_THREE_WAY_PACKET --vault LOCAL_VAULT_TENSOR64`.
Only digests and aggregates are exported.
