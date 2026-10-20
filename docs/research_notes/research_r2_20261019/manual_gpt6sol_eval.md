# R2-EVAL: a high-sensitivity quality instrument for ~10–80M English LMs

## Bottom line

**HYPOTHESIS — overall recommendation.** The current direction is basically right, but the highest-leverage move is **not** to replace the existing v1 evaluator with another harness or to invent a new benchmark stack. Keep the existing per-item scorer as the measurement kernel; add a thin compatibility adapter to `lm-evaluation-harness`; import task definitions and methodological choices from OLMES/BabyLM; and turn v2 into a **continuous-score, paired, stratified instrument**. The minimum useful v2 is: fixed validation BPB/NLL + BLiMP log-likelihood margins + EWoK + the completed ~5k answer-span cloze set + a small domain-stratified Paloma slice. BEAR should enter as a shadow knowledge probe first. IFEval should be a separate post-instruction-tuning lane, not a pretraining gate.

**REPORTED — why MC600 is the wrong primary statistic.** OLMES explicitly notes that small/early base models need cloze-style evaluation and that apparently minor choices in formatting, formulation and probability normalization materially change measured MC performance; for ARC-Easy it recommends cloze formulation with character normalization. citeturn17view1turn19view0 Your MC600 further compounds that problem by using only 600 items near chance.

**ANALYTIC.** At accuracy \(p=.28,n=600\), independent-binomial SE is \(1.83\) percentage points, essentially your measured ~1.9 points. By contrast, at representative performance levels, nominal item-level SE is ~0.18 points for 67k BLiMP pairs, ~0.72 for 4,374 EWoK items, ~0.57 for 7,731 BEAR items, and ~0.71 for a 5k binary-equivalent cloze set. Those are optimistic because templates/domains induce dependence; v2 therefore needs hierarchical rather than naïve item bootstrap.

**REPORTED — the seed problem is real, not theoretical.** A 2026 BabyLM-scale study reports three otherwise matched runs spanning **1.03 BLiMP points and 1.43 EWoK points**, larger than the recipe effects it was trying to measure (0.06 and 0.51 points respectively); one Entity Tracking seed was an extreme outlier. citeturn20view1 BabyLlama-2 likewise reports much cleaner cross-entropy than benchmark scores and explicitly used at least four initializations to characterize variance. citeturn21view4

**REPORTED — distillation.** Do proceed. ALM is exactly the state-of-the-art family relevant to the Stage-0 work already underway: it performs pure cross-tokenizer likelihood matching rather than requiring a shared vocabulary, and its authors released `tokenkit`, including ALM, DSKD, ULD, MinED, FVT, an “ALM from scratch in PyTorch” guide, and cross-tokenizer training scripts. citeturn20view5turn20view6 The 2026 Byte-Level Distillation paper provides a useful independent baseline through a shared byte interface, but its experiments are at 1B–8B scale and it explicitly finds that CTD gains are not uniform across tasks. citeturn20view7

**HYPOTHESIS — implication for Tensor64.** Do **not** throw away the ALM-style trainer in progress, but stop treating its alignment math as bespoke. Differential-test its losses and token mappings against `tokenkit`; then run a small factorial experiment separating FVT initialization from the distillation objective. The 95.3% exact token-string overlap in the project brief is favorable, but it does not make naïve same-index logit KD valid because teacher segmentation and conditional distributions still differ.

## Answers to the research questions

**Question 1 — Harnesses.**

**REPORTED.** `lm-evaluation-harness` is the best external compatibility target. Current release **v0.4.13, commit `ddd6722`, August 31 2026**, is MIT licensed; its 2026 plugin system permits model backends, metrics, filters and aggregations to be registered outside the repository. The same release fixed few-shot leakage, an MC answer-filter bug, and incorrect grouped standard errors—useful evidence for keeping the statistical kernel under Tensor64’s control rather than trusting a black-box aggregate. citeturn16view0turn16view1

**HYPOTHESIS.** Integration cost for the custom PyTorch/tokenizer stack is low-to-medium: roughly **1–2 engineering days / 150–300 lines** if the existing v1 scorer is wrapped rather than reimplemented. Implement `loglikelihood` and rolling LL by delegating to the current scorer, plus generation only if later required. Pin v0.4.13.

**REPORTED.** LightEval is also viable and cleaner at the model interface: its documented custom model contract asks for `loglikelihood`, `loglikelihood_rolling`, and `greedy_until`, and it preserves sample-level outputs. Current repository metadata shows **v0.13.0**, MIT licensed. citeturn16view2turn22search1

**HYPOTHESIS.** Do not integrate both. lm-eval wins on ecosystem/task comparability; LightEval is a good reference implementation.

**REPORTED.** BabyLM-2025 is Apache-2.0 and unusually relevant to this parameter/data regime: its zero-shot suite contains BLiMP, EWoK and newer short-form tasks, and it deliberately evaluates checkpoints throughout early training. citeturn16view3 But its 2025 zero-shot scorer had a documented failure involving deterministic tie-breaking, reduced-precision arithmetic and length bias; one unstable model moved from 88–99.8% to ~chance after correction. citeturn17view0

**HYPOTHESIS.** Adopt BabyLM **tasks and published reference results**, not its runtime.

**REPORTED.** OLMES should be treated as a scoring standard rather than a required harness. For cloze-formulation MC it compares none/token/character/PMI normalization and recommends them per task; character normalization wins most tested ARC-Easy models, while PMI is preferred for ARC-Challenge/OpenBookQA. OLMES also cautions that normalization is for ranking answer alternatives, not a universal cross-tokenizer metric. citeturn19view0turn19view2

**HYPOTHESIS — 128-token contract.** Make one Tensor64 scoring primitive authoritative:

\[
\mathrm{BPB}=-\frac{\sum_i\log p(x_i|x_{<i})}{\ln 2\;N_{\text{UTF8 bytes scored}}}.
\]

For rolling text, left-crop to ≤128 model tokens but score every byte exactly once; for context+answer tasks, always retain the full answer span and as much rightmost context as fits. Reject items whose answer alone exceeds the window. Export total LL, token-average LL, character-average LL and BPB, but let each benchmark’s canonical rule select the answer. **Do not use BPB normalization automatically inside all MC tasks.**

### Candidate task matrix

| Instrument | Size / structure | License/status | Evidence at the relevant low-data/small-model frontier | Nominal accuracy SE | Verdict |
|---|---:|---|---|---:|---|
| **BLiMP** | 67 × 1,000 = **67k pairs** citeturn22search3 | Upstream repository does not clearly declare a blanket dataset license; FreqBLiMP authors explicitly flag this lineage issue. citeturn14search9 | BabyLM study: BabyLlama 10M-word/100M-word runs score **69.8/73.1**; note these columns are *training budgets*, not parameter counts. citeturn20view0 | **0.18 pp** at p=.70 | **Keep; make LL margin primary** |
| **EWoK-Core 1.0** | **4,374**, 11 domains citeturn17view3 | CC-BY-4.0 plus special TOU; plaintext redistribution discouraged and training use requires acknowledgement. citeturn18view0 | Same BabyLM table: **63.3/69.0** for BabyLlama 10M/100M-word conditions; other 10M conditions reach 67.3–70.0. citeturn20view0 | **0.72 pp** at p=.65 | **Add now** |
| **BEAR** | **7,731**; big variant **40,916** citeturn15search0 | Data CC-BY-SA-4.0; evaluator MIT. citeturn21view8turn21view9 | Paper evaluates 22 causal/masked LMs; I found no published 10–100M causal result in the primary sources opened. citeturn21view0 | worst case **0.57 pp** | **Shadow/pilot** |
| **LAMBADA** | **5,153 test items**, broad-context last-word prediction. citeturn21view1 | License not established in the primary material opened | 2025 early-training study ranks LAMBADA-Standard sixth overall, but it is explicitly a broad-context task. citeturn20view3 | worst case **0.70 pp** | **Do not make a 128-token gate** |
| **Paloma** | Current lm-eval implementation describes **585 domains**. citeturn21view10 | Source-corpus licensing is heterogeneous; verify each selected slice | Designed for domain-stratified model fit rather than MC accuracy. citeturn21view2 | empirical BPB CI, not binomial | **Add a small fixed slice** |
| **FreqBLiMP** | 67 paradigms × 1k × 3 frequency bands = **201k pairs**. citeturn21view6turn21view7 | No blanket license asserted because of BLiMP-derived code/data lineage. citeturn14search9 | New EMNLP-2026 benchmark; opened paper does not provide 10–100M evidence. | naïve **0.10 pp**, substantially optimistic | **Diagnostic, not gate yet** |
| **IFEval** | ~**500 prompts**, 25 verifiable instruction types. citeturn21view3 | Google Research release; redistribution terms should be checked before vendoring | Designed for instructed generation, not tiny untuned base LMs. | worst case **2.24 pp** | **Post-SFT lane only** |

**ANALYTIC.** The table exposes the core literature gap: there are excellent benchmarks around this regime, but exact published **10–100M-parameter** score matrices are scarce. BabyLM papers often report the 10M/100M *word budget* prominently rather than a uniform parameter sweep. That makes your own replicated 1B-token recipe family unusually valuable for calibrating which tasks actually separate Tensor64 candidates.

**REPORTED.** BEAR is a materially better starting point than reconstructing LAMA/T-REx probing. Its paper was explicitly motivated by LAMA problems including skewed answer spaces, revealing entity names and multiple-correct-answer errors, and converts each fact into alternative complete statements ranked by log-likelihood. citeturn21view0

**HYPOTHESIS.** For the unfinished answer-span set, reach the ~5k target rather than replacing it with BEAR. The in-house cloze has the huge advantage that scoring semantics can be designed around 128 tokens, and 5k gives a worst-case Bernoulli SE of ~0.71 points before exploiting continuous log-loss.

**Question 3 — Signal-to-noise and acceptance.**

**REPORTED.** The 2025 *Signal and Noise* study is unusually on-point: its model family includes **60M–1.3B models**, and it trains dedicated repeated 1B runs varying initialization and data order. It finds that benchmarks with noisy checkpoint trajectories also tend to have high seed/data-order noise. citeturn20view2turn22view1 It also shows that SNR-based subtask selection can beat using the complete benchmark: high-SNR subsets improved decision accuracy by **2.6 points on MMLU and 5 points on AutoBencher**. citeturn22view2 The paper explicitly investigates replacing discontinuous accuracy/exact-match with continuous scoring because thresholding destroys information. citeturn22view0

**REPORTED.** IRT is not ready to be your primary weighting scheme. A 2026 systematic study over 18,000 simulated conditions finds that ranking/item inferences can become unreliable with small or non-normally distributed model populations. citeturn20view4 That describes an internal Tensor64 candidate pool much better than leaderboard-scale IRT calibration.

**HYPOTHESIS — concrete calibration procedure.** Use the existing multi-seed 1B-token recipes to pre-register metrics *before* examining new 10B treatments. For every task report binary accuracy **and** continuous per-item margin/log-loss. Compute within-recipe seed SD, late-checkpoint SD, between-recipe separation and early→final Kendall rank correlation. Retain a gating channel only when early/final \(\tau\ge0.7\), median recipe separation is at least 2× within-recipe seed SD, and no major direction reversal appears. These thresholds are engineering choices, not literature constants.

**HYPOTHESIS — main-run acceptance test.**

1. **Language-fit guardrail:** candidate fixed-validation NLL 95% paired CI must have upper bound ≤ **baseline +0.005 NLL**; an improvement of ≥0.010 is independently sufficient evidence on this axis.
2. **Capability evidence:** among BLiMP margin, EWoK margin, cloze answer log-loss and Paloma-mini BPB, at least **two independent axes** must improve with Holm-corrected paired \(p<.05\), while none regresses by more than its empirically measured 1B seed-noise floor.
3. **Seed-floor test:** on each claimed win, its standardized effect must also exceed the **95th percentile of same-recipe seed-to-seed differences** observed in the replicated 1B experiments.
4. **Confirmation:** a candidate that passes becomes worthy of an additional matched-seed control/treatment run when compute permits.

**ANALYTIC.** With only one seed of the full baseline, steps 1–3 are an **engineering acceptance gate, not a frequentist claim about training-seed generalization**. Item bootstraps cannot manufacture the missing between-training-run variance. That distinction should be printed in every result artifact.

**HYPOTHESIS.** Bootstrap hierarchically: BLiMP by paradigm→item, EWoK by domain/template→item, BEAR by relation→fact, Paloma by domain→document. Use paired permutation or paired bootstrap on continuous scores; retain McNemar only as a secondary test for binary correctness.

**Question 4 — contamination.**

**REPORTED.** lm-eval’s decontamination implementation follows the GPT-3 procedure: GPT-3 used dataset-dependent **8–13-word n-grams**; lm-eval standardized on 13, maps evaluation n-grams to item IDs, scans sorted training n-grams and emits contaminated-item-excluded metrics. citeturn20view8 DataTrove is a current large-scale, low-memory local/distributed text-processing framework suitable for corpus scanning; current search metadata shows v0.10.1. citeturn20view9turn22search2

**HYPOTHESIS.** For G1/G2, invert the usual index: hold the relatively tiny benchmark n-gram hash set in RAM and stream the 4–55B-token corpus once. Use exact normalized-sentence matching plus adaptive 8–13 word n-grams—13 alone misses short BLiMP/EWoK examples. Flag the **entire pair/item** if either alternative overlaps. Produce overlap fraction by task/domain/relation and both contaminated and clean scores. This needs **0 GPU-hours**.

**REPORTED.** EWoK additionally ships canary UUIDs specifically to detect accidental inclusion and asks users not to redistribute plaintext benchmark materials. citeturn17view3

## Ranked recommendations

| Rank | Recommendation | Open code / data | Compute on WRX80 | Control arm | Acceptance |
|---|---|---|---|---|---|
| **A** | **Validate and run ALM distillation rather than inventing a CTD method.** Differential-test the in-progress implementation against `tokenkit`; 100M-token pilot separating CE, FVT and ALM. | `bminixhofer/tokenkit`; ALM + FVT + alternative CTD baselines; initial release 2025-04-02. citeturn20view6turn22search0 | **HYPOTHESIS:** ~4–12 aggregate GPU-h/100M-token arm with 0.8B teacher; 2B teacher roughly higher. Run small pilot before billion-token scale. | CE-only same data/token budget; CE+FVT; ALM+FVT; optionally ALM+CE+FVT | Pass R2-EVAL gate above; specifically knowledge must improve beyond historical seed floor without >0.005 NLL regression. |
| **B** | **Ship R2-EVAL v2 around continuous paired scores:** existing val BPB + BLiMP margins + EWoK + complete 5k cloze + Paloma-mini. | lm-eval v0.4.13 adapter; EWoK 1.0; existing v1 code remains kernel. citeturn16view0turn17view3 | **HYPOTHESIS:** <1 GPU-h/model once batched; Paloma byte budget dominates. | Current v1/MC600 emitted side-by-side for several releases | v2 must reproduce old val/BLiMP raw LL exactly; task metrics must satisfy the 1B replicate SNR criteria before gating. |
| **C** | **Use the replicated 1B recipes as an evaluation-calibration experiment.** Run every candidate metric at multiple checkpoints and estimate seed/checkpoint floors plus early→late rank stability. | No new framework; methodology from Signal & Noise. citeturn20view2turn22view1 | **HYPOTHESIS:** evaluator cost only; roughly a few GPU-h total if cached checkpoints are local | Existing replicate matrix | Retain only channels with \(\tau\ge.7\), separation/seed-SD ≥2, and useful non-saturated range |
| **D** | **Add a one-pass contamination manifest before trusting any public benchmark.** | lm-eval n-gram implementation + DataTrove streaming. citeturn20view8turn20view9 | **0 GPU-h**; CPU/I/O job | Raw vs clean benchmark scores | No hidden filtering: publish exact overlap rule, counts, domains and clean score alongside full score |

## What not to build

**HYPOTHESIS.** Do **not** build another general-purpose harness. The ecosystem problem is solved well enough by lm-eval/LightEval; Tensor64’s special value is exact 128-token scoring, byte-normalized reporting and sensitive statistics.

**HYPOTHESIS.** Do **not** replace BLiMP with FreqBLiMP wholesale. FreqBLiMP is a very good 2026 diagnostic of lexical-rarity robustness, but its 201k items are highly structured rather than 201k independent observations, its licensing lineage remains awkward, and low-parameter evidence is not yet mature. citeturn21view6turn14search9

**HYPOTHESIS.** Do **not** use IRT weighting for v2. First accumulate many heterogeneous Tensor64 checkpoints/architectures; until then, per-family stratification plus paired scores is more auditable. The 2026 IRT reliability study provides a particularly strong reason not to fit a sophisticated latent model to a tiny internal model population. citeturn20view4

**HYPOTHESIS.** Do **not** make LAMBADA or full IFEval hard gates. LAMBADA’s raison d’être is broad discourse context, which conflicts with a 128-token deployment model; IFEval’s roughly 500 long-form instruction prompts are appropriate after an instruction-tuning stage, not as a sensitive discriminator among tiny base LMs. citeturn21view1turn21view3

**HYPOTHESIS.** Do **not** report a single grand composite score yet. It can hide the exact capacity trade-off already visible in the project brief—better generic NLL while factual/knowledge loss worsens. Report a four-axis profile and use explicit guardrails.

## What changed in 2025–2026 and open questions

**REPORTED.** Three developments materially change the answer versus a 2024-only survey. First, cross-tokenizer distillation became a concrete open-source technique: ALM + `tokenkit` arrived in 2025, while 2026 work such as BLD independently validated byte-level common interfaces. citeturn20view5turn20view6turn20view7

**REPORTED.** Second, evaluation research moved from “more benchmark items” toward **measurement reliability**. The 2025 Signal-and-Noise work directly studies 60M–1B models, repeated seeds, checkpoint variance, continuous metrics and SNR-selected subsets; the 2026 IRT study places hard caveats around sophisticated item weighting. citeturn20view2turn20view4

**REPORTED.** Third, BabyLM now provides a much richer natural laboratory for tiny-model evaluation, while also supplying a cautionary example: its 2025 evaluation implementation produced hardware-dependent erroneous scores until a precision/tie-breaking problem was diagnosed. citeturn16view3turn17view0

**Open questions — HYPOTHESIS.** The decisive unknowns can all be answered cheaply before the next expensive run: whether EWoK remains comfortably above chance for the *actual* 11.4M Tensor64 architecture; whether continuous BLiMP/EWoK margins have materially higher recipe SNR than accuracy; whether BEAR survives a 128-token filter without relation bias; whether the 648→5k cloze expansion improves between-recipe resolution roughly as \(1/\sqrt n\); and whether 0.8B ALM already saturates the student’s distillable signal, making 2B/4B teachers wasteful.

## Source table

| Primary source | Version/date; license where relevant | Locator / what was read |
|---|---|---|
| https://github.com/EleutherAI/lm-evaluation-harness/releases | **v0.4.13**, commit `ddd6722`, 2026-08-31; MIT | Release notes, bug fixes, new tasks. citeturn16view0 |
| https://github.com/EleutherAI/lm-evaluation-harness | main accessed 2026-10-20; MIT | README plugin/backend sections. citeturn16view1 |
| https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/decontamination.md | main, accessed 2026-10-20; MIT | Implementation and GPT-3 8–13-gram lineage. citeturn20view8 |
| https://huggingface.co/docs/lighteval/evaluating-a-custom-model | current 2026 docs | Required custom-model methods. citeturn16view2 |
| https://github.com/huggingface/lighteval | v0.13.0 visible; MIT | Current repo/release state. citeturn22search1 |
| https://github.com/babylm/evaluation-pipeline-2025 | 2025 pipeline, accessed 2026-10-20; Apache-2.0 | README, task types, checkpoints. citeturn16view3 |
| https://github.com/babylm/evaluation-pipeline-2025/issues/34 | issue #34, 2025-09-11 | Tie/precision/length bugs and score changes. citeturn17view0 |
| https://arxiv.org/html/2406.08446v2 | OLMES v2, 2025-02-11 | §2–4, §3.3, Tables 2–3, App. C.2. citeturn17view1turn19view0 |
| https://arxiv.org/html/2405.14782v3 | rev. 2026-05-31 | Evaluation reproducibility/methodology. citeturn17view2 |
| https://github.com/ewok-core/ewok | EWoK-Core 1.0; CC-BY-4.0 + TOU | README, counts, canaries, terms. citeturn17view3turn18view0 |
| https://arxiv.org/abs/2405.09605 | EWoK paper, 2024/2025 publication line | Benchmark design. citeturn21view5 |
| https://arxiv.org/html/2410.21254v1 | 2024 | Tables 4–7; BabyLM BLiMP/EWoK results. citeturn20view0 |
| https://arxiv.org/html/2609.20530v1 | 2026-09 | Replicate/seed limitations section. citeturn20view1 |
| https://arxiv.org/html/2508.13144v1 | 2025-08 | §3 seed noise, §4 SNR, §5 interventions. citeturn20view2turn22view0turn22view2 |
| https://arxiv.org/html/2506.07731v1 | 2025-06 | Appendix G benchmark ranking. citeturn20view3 |
| https://arxiv.org/html/2607.15190v2 | 2026-07 | IRT simulation/reliability findings. citeturn20view4 |
| https://arxiv.org/html/2503.20083v2 | ALM, 2025 | Abstract/method/result tables. citeturn20view5 |
| https://github.com/bminixhofer/tokenkit | initial release 2025-04-02 | ALM/DSKD/ULD/MinED/FVT features and scripts. citeturn20view6turn22search0 |
| https://arxiv.org/html/2604.07466v1 | BLD, 2026-04 | Method and 1B–8B evaluation scope. citeturn20view7 |
| https://arxiv.org/html/2409.17312v1 | BabyLlama-2, 2024 | §5, Fig.1, Tables 3/5, Appendix B. citeturn21view4 |
| https://arxiv.org/html/2404.04113v1 | BEAR, 2024 | §§2–5; LAMA limitations and LL probe. citeturn21view0 |
| https://github.com/lm-pub-quiz/BEAR | main accessed 2026-10-20; CC-BY-SA-4.0 | Dataset variants/license. citeturn21view8 |
| https://github.com/lm-pub-quiz/lm-pub-quiz | main accessed 2026-10-20; MIT | CLM evaluator interface. citeturn21view9 |
| https://arxiv.org/abs/2312.10523 | Paloma, 2023/NeurIPS 2024 | Benchmark purpose/design. citeturn21view2 |
| https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/paloma/README.md | main accessed 2026-10-20 | Current Paloma task inventory. citeturn21view10 |
| https://arxiv.org/abs/1606.06031 | LAMBADA, 2016 | Dataset/task design. citeturn21view1 |
| https://arxiv.org/abs/2311.07911 | IFEval, 2023 | 25 instruction types/~500 prompts. citeturn21view3 |
| https://github.com/google-research/google-research/blob/master/instruction_following_eval/evaluation_main.py | master accessed 2026-10-20 | Strict/loose evaluation code. citeturn21view11 |
| https://arxiv.org/html/2609.07153v1 | FreqBLiMP, EMNLP 2026 | Dataset design/67 paradigms × frequency regimes. citeturn21view6 |
| https://github.com/TimeTravelerTy/freqblimp-generation | main/release artifact 2026-04-28 | Data layout and licensing caveat. citeturn14search9turn21view7 |
| https://github.com/huggingface/datatrove | v0.10.1 current in Oct. 2026 | Large-scale local/distributed corpus processing. citeturn20view9turn22search2 |

## Search log appendix

**ANALYTIC.** This pass explicitly opened **30 distinct primary-source pages** after search, exceeding the requested 25; additional primary search-result pages were screened but not counted as “opened.” The search interface does not expose a trustworthy global count of every result entry returned, so no artificial exact “sources searched” number is supplied. **Twenty-nine primary sources are represented in the table above**, with several providing multiple locators.

Representative query families run:

| Search family | Queries/variants included |
|---|---|
| Harnesses | `lm-evaluation-harness custom LM API 2026`; `LightEval custom model loglikelihood`; `BabyLM evaluation pipeline 2025`; `OLMES evaluation`; current release/license searches |
| Small-model tasks | `BabyLM BLiMP EWoK scores`; `EWoK small language model`; `BEAR causal LM knowledge probe`; `LAMBADA early training`; `Paloma bits per byte`; `FreqBLiMP 2026`; `IFEval small model` |
| Reliability | `language model benchmark signal noise seed variance`; `early training evaluation benchmarks 2025`; `IRT AI evaluation 2026`; `adaptive evaluation continuous scores`; repeated-seed BabyLM searches |
| Distillation | `cross tokenizer distillation 2025 ALM`; `tokenkit ALM`; `byte level distillation 2026`; `BabyLlama distillation`; newer 2026 cross-tokenizer methods |
| Contamination | `lm evaluation harness decontamination ngram`; `DataTrove dedup contamination`; `semantic contamination benchmark 2026`; train-test overlap methods |
| Licenses/releases | Official GitHub searches for EWoK, BEAR, Paloma, FreqBLiMP, LightEval, DataTrove, BLiMP and tokenkit |

**REPORTED — final research judgement.** The literature now supports a pretty clean division of labor: **use mature harnesses for compatibility, use Tensor64’s own scorer for measurement, use continuous/paired statistics for sensitivity, use replicated cheap runs to calibrate noise, and use ALM/tokenkit rather than re-deriving cross-tokenizer distillation.** The genuinely new work worth building is therefore quite small: a careful 128-token scoring contract, a decontaminated ~5k knowledge cloze set, a Paloma-mini stratification, and the empirical acceptance layer that turns those measurements into trustworthy go/no-go decisions. citeturn16view1turn17view1turn20view2turn20view5