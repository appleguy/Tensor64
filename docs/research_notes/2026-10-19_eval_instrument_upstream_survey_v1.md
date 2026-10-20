# Eval instrument upstream survey v1 (2026-10-19, Sonnet medium, for t64-codesign)

Research only. No GPU, console, downloads or paid APIs. Claims are tagged REPORTED (source says it), MEASURED-LOCAL (none here) or HYPOTHESIS. Several pages were read only via search snippets or an LLM-summarised fetch, so numbers marked "unverified" must be re-read at the source before use. Licenses I could not confirm are marked UNKNOWN; check them before adoption.

## (a) Ranked shortlist

| # | Harness + task | Why it fits | Integration cost | Expected SE |
|---|---|---|---|---|
| 1 | **Own scorer (`val_rescore_v1.py` machinery) + answer-span / stratified NLL on a fixed set, reported as bits-per-byte** | Signal-and-Noise reports BPB raised SNR on most benchmarks and especially helps sub-1B models near chance. Our MC accuracy is near chance, so NLL-style metrics are the right lever. It is also what Fable's W4 spec asks for. | Low. Reuses the model builder and fixed-seed sampler; add per-token loss output and a span mask. | HYPOTHESIS: at least 50k answer tokens per bucket gives per-token SE of about 0.01 nat (std ~2.5 nat, iid assumption). Paired SE is smaller. |
| 2 | **BLiMP (67 paradigms x 1000 pairs) via lm-evaluation-harness custom `LM`, or the BabyLM zero-shot task code** | 67k pairs gives SE of about 0.2 pp on the pooled score (binomial, HYPOTHESIS), and per-paradigm gives 1.5 pp. Models at 10-80M sit well above chance (REPORTED: BabyLM baselines ~71 on BLiMP, one study, unverified). | Medium. See harness notes below. | about 0.2 pp pooled |
| 3 | **EWoK-core-1.0 (4,374 items, 11 domains)** | Minimal-pair world knowledge, scored by log-likelihood. REPORTED BabyLM baseline ~53 (near chance, so low signal at our scale; unverified). | Medium. Gated HF dataset; terms require accepting a CC-BY license plus terms of use and reporting any training on the items. | about 0.75 pp (n=4374). Likely near chance, so poor signal. |
| 4 | **BEAR / BEAR-big via LM-Pub-Quiz** (7,731 / 40,916 relational-fact statements, ranked by log-likelihood) | A causal-LM-friendly factual probe, a better fit than ARC-style MC for tiny models (REPORTED design, NAACL Findings 2024). | Medium-high. The package is HF-model oriented, so we would wrap our model as a scorer, or reuse our own statement scoring. Dataset and tool licenses UNKNOWN. | about 0.5 pp (n=7.7k), if the score is above chance |
| 5 | **LAMBADA-style last-word cloze** (5.1k items test) | Standard in the tiny-model literature (HYPOTHESIS: our 8k tokenizer makes the final word multi-token, so we need a whole-word probability). | Low if built on rank 1; the harness already ships the task. | about 0.7 pp; likely very low accuracy at 10-80M, so report NLL of the last word instead |

Paloma (REPORTED: 546 English and code domains in v2; v1 said 585; mixed per-source licenses): it is a stratified perplexity set, but our 8k tokenizer and 128-token context make cross-domain comparison awkward. Use at most a few English subsets, only as a held-out stratified NLL. Not in the top 5.

### Harness notes
- **EleutherAI lm-evaluation-harness**: subclass `lm_eval.api.model.LM` (or `TemplateLM`) and implement `loglikelihood`, `loglikelihood_rolling` and `generate_until` (REPORTED, official custom-model docs). It returns (logprob, is_greedy) pairs. Our cost: a ~100-line adapter that wraps our tokenizer and `T64CSHybrid`, with `generate_until` raising `NotImplementedError` since it is not needed for loglikelihood tasks. Truncation is the adapter's job: truncate the context from the left to 128 tokens inside `loglikelihood`, and use windows of 128 in `loglikelihood_rolling`. This is a design choice we control, not a harness feature (HYPOTHESIS: I did not read `model.py`). License: harness is MIT (my recollection, UNVERIFIED). Gotcha: harness tasks are tokenised through our adapter, and many tasks use few-shot prompts that blow the 128-token budget, so use zero-shot only.
- **BabyLM evaluation-pipeline-2025** (github.com/babylm/evaluation-pipeline-2025, Apache-2.0, REPORTED): works out of the box for HF models via `AutoModelForCausalLM`; non-HF models need an HF conversion or code changes to a pure PyTorch implementation. Has a fast mode (fewer samples) for intermediate checkpoints. Sequence-length handling is not documented on the page I read. Task sizes not stated there. Best use: copy its data files and scoring logic for BLiMP / EWoK / entity tracking rather than adopt the whole pipeline.
- **OLMES / LightEval**: not examined; no evidence they beat the Eleuther adapter for a custom PyTorch model. Not recommended before the above.

## (b) Recommended instrument v1

Adopt as-is:
1. **BLiMP** pairs (and optionally BabyLM's BLiMP-supplement and entity-tracking files) with the sentence-pair log-likelihood rule.
2. **Signal-and-Noise methodology** (Heineman et al., arXiv 2508.13144, NeurIPS 2025) for the acceptance test, and BPB as the headline metric type.
3. Keep **val NLL (n1024, seed 1996)** as the general anchor.

Minimal glue:
- A per-token NLL dumper on top of `val_rescore_v1.py` that writes a per-item loss array (item id, token count, byte count, summed NLL) for every scored set. Everything else (paired bootstrap, seed spread) runs offline on those arrays and extends `mc600_paired_v1.py`.
- An answer-span set built from existing sourced items (the MC600 gold answers plus the facts set), cloze-formatted as "question + gold answer", with answer tokens separated from non-answer tokens. Target at least 5k items and at least 50k answer tokens, per Fable's W4 spec (`2026-10-19_w4_review_fable_v1.md`).
- A thin Eleuther `LM` adapter only if we want BLiMP/LAMBADA through the harness; a direct pair-scorer is about the same size and I would write that first.

Do NOT build: a new MC benchmark, a new harness, an LLM-judged set, or our own minimal-pair generator. Do not use EWoK or ARC-style MC as a decision gate at this scale (near chance, the same problem as MC600).

## (c) Seed-noise acceptance test

Definitions follow Signal-and-Noise (REPORTED): noise = relative std of a model's scores across replicates; signal = relative dispersion between models; SNR = signal / noise.

For each candidate metric M (answer-span BPB, non-answer BPB, general val BPB, BLiMP pooled accuracy, etc.):
1. Score L255 seeds s1, s2, s3 on the full fixed set. Compute `sd_M` = sample std of the three scores (n=3 is a loose bound; the paper says 5 is adequate for a loose bound and ~9 for 95% confidence on the std, so treat it as provisional and report the range).
2. Take the delta under judgment, `D` (e.g. L257 - L255 on M, with L255 as the mean of its seeds).
3. **Accept M for that decision iff `sd_M < D / 3`** (Fable's rule) **and** the paired item-level bootstrap CI of L257 versus each L255 seed excludes 0 in the same direction for all three seeds.
4. Also report SNR for M = |mean difference between the architectures under comparison| / `sd_M`, and rank metrics by it; drop metrics with SNR below 3 from the decision set.
5. Free noise reduction (REPORTED): average the final-N checkpoints' scores if we have them. HYPOTHESIS: for WSD runs the final checkpoints are near-identical after decay, so this may add little.

Use the existing MC600 as a calibration check: its seed spread should fail the rule for D = 0.030 (SE ~0.019, so `sd_M` is not below 0.010).

## (d) No-training first use: re-score L255 (3 seeds) and L257

Inputs I would need (I did not locate them; do not guess):
1. Run directories of the three L255 seeds and of L257, each with `final.pt` and `run_meta.json` (WRX80 copy-back or Mac Pro private tree). `val_rescore_v1.py` reads these read-only.
2. The tokenizer files and corpus slices the sampler uses: the fixed-seed validation sampler (seed 1996, 1024 sequences) and the held-out text for any new span set.
3. The frozen item sources (`factual_likelihood_v1/items_v1.jsonl`) for the answer-span set, plus BLiMP data from github.com/alexwarstadt/blimp (license UNKNOWN; verify).
4. A GPU or MPS slot to run the forward-only scoring; ~1024 sequences of 128 tokens per model is small, but I was told not to use GPU, so this is for a later authorised slot.
5. The per-token dump extension (above) written first, with a unit test that its summed NLL reproduces the receipt's `final_val` within the existing `--tolerance 0.002` check (`--check-train-val`).

Output: a table of per-metric means, `sd_M` over the 3 L255 seeds, L257 - L255 deltas with paired CIs, and the (c) pass/fail per metric.

## (e) Contamination
- Tools (REPORTED): the lm-evaluation-harness decontamination doc uses 13-gram overlap (GPT-3 style); Phi-4 used a 13-gram plus 7-gram hybrid; infini-gram / infini-gram mini give exact n-gram counts over an indexed corpus; NeMo Curator has a task-decontamination module.
- Plan: build a 13-gram set from each candidate set (BLiMP sentences are templated and short, so use 8-gram for them) and look them up in our training token stream, via a Bloom filter or an index over our training corpus. Tensor64 already has `audit_contamination_independent_v1.py` and `audit_compiled_english_facts_eval_leakage_v1.py`; extend those before adopting an external tool. Report the overlapping fraction per set and drop or flag overlapping items.

## Source table

| Source | URL | Version/date | License | Status |
|---|---|---|---|---|
| Signal and Noise (Heineman et al.) | https://arxiv.org/abs/2508.13144 | Aug 2025, NeurIPS 2025 | arXiv; code under allenai (not checked) | REPORTED; formulas read from the HTML version |
| BabyLM evaluation pipeline 2025 | https://github.com/babylm/evaluation-pipeline-2025 | 177 commits, date not seen | Apache-2.0 | README read via fetch summary |
| BabyLM Findings 2nd challenge | https://arxiv.org/pdf/2412.05149 | 2024 | n/a | snippet only |
| EWoK | https://arxiv.org/pdf/2405.09605 ; https://huggingface.co/datasets/ewok-core/ewok-core-1.0 | core-1.0, 4,374 items | CC-BY plus ToU, gated | snippet only |
| BLiMP | https://huggingface.co/papers/1912.00582 ; github.com/alexwarstadt/blimp | 2019 | UNKNOWN | snippet only |
| BEAR / LM-Pub-Quiz | https://arxiv.org/pdf/2404.04113 ; https://pypi.org/project/lm-pub-quiz | NAACL Findings 2024; pkg 0.2.1 | UNKNOWN | snippet only |
| Paloma | https://arxiv.org/pdf/2312.10523 ; https://huggingface.co/datasets/allenai/paloma | v2 | mixed per source | snippet only |
| lm-evaluation-harness custom model docs | https://lm-evaluation-harness.readthedocs.io/extending/custom_model/ | current | MIT (unverified) | snippet only |
| Infini-gram mini | https://arxiv.org/pdf/2506.12229 | 2025 | n/a | snippet only |
| NeMo Curator decontamination | https://docs.nvidia.com/nemo/curator/0.25.7/curate-text/process-data/specialized-processing/task-decontamination.html | 0.25.7 | n/a | snippet only |
