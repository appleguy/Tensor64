# Sonnet research task: a better quality instrument than MC600, upstream-first (2026-10-19 22:0x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Timebox ~60 min. Research + one committed note only: no GPU, no
WRX80, no console/SC64, no model downloads over 2 GB, no paid APIs. Use WebSearch/WebFetch for primary sources (papers, official
repos, dataset cards); record URL + version/commit/date + license for every candidate. Mark each claim REPORTED (source says it),
MEASURED-LOCAL (you ran it) or HYPOTHESIS.

## Owner request (verbatim, 2026-10-19 ~21:5x PDT)
"Where are we on doing these two things, maximally benefiting from state of the art and existing publications and open source
initiatives rather than just rebuilding from your intrinsic knowledge? - Try distillation from a larger teacher model. - Build a
better benchmark than MC600, which it judges too noisy for these deltas." Owner selector: I lead both, upstream-first, "except use
a sonnet medium agent(s) for research".

## Problem
Tensor64 trains tiny English LMs (about 10-80M params; custom 8,192-token tokenizer; 128-token context; custom PyTorch model
`experiments/t64_quality/t64cs_hybrid.py` with looped blocks, MoE and hashed n-gram "Engram" tables). Current quality gates: fixed
validation NLL (n1024, seed 1996) and MC600 (`experiments/t64_quality/factual_likelihood_v1/items_v1.jsonl`, 600 MC items mostly
from ARC-Easy, acc_norm ~0.28-0.31 vs chance ~0.245; paired bootstrap `experiments/t64_quality/mc600_paired_v1.py`). MC600 SE ~0.019,
so decisions like L257 vs L255 (-0.030, 95% CI [-0.060, +0.002]) are unresolved. Prior local audit:
`docs/research_notes/2026-10-15_published_slm_eval_suite_review.md` (read it; do not repeat it). Fable's W4 spec
(`docs/research_notes/2026-10-19_w4_review_fable_v1.md` lines 35-37, 73): >=5k-item answer-span cloze NLL set (answer tokens vs
non-answer tokens vs general val, each >=50k tokens), >=1k-item IF set; acceptance rule: metric seed spread over L255's three seeds
< 1/3 of the delta being judged.

## Find and compare (existing work first; we should adopt, not build)
1. Harnesses that can score a custom PyTorch LM with a custom tokenizer by log-likelihood: EleutherAI lm-evaluation-harness (custom
   LM class API: loglikelihood / loglikelihood_rolling), BabyLM evaluation pipeline (latest edition), others you find (e.g. OLMES,
   LightEval). For each: what the integration costs for our model class, and whether 128-token context truncation is supported.
2. Datasets/tasks that are informative for 10-100M models (not at chance) and resolve small deltas: minimal-pair suites (BLiMP and
   successors, EWoK world-knowledge minimal pairs), factual cloze probes (LAMA/T-REx and causal-LM successors, e.g. BEAR or newer),
   cloze/next-word tasks (LAMBADA-style), stratified perplexity benchmarks (e.g. Paloma), small-model knowledge sets; anything the
   BabyLM / TinyStories / MobileLLM / SmolLM / Pythia-small literature uses at this scale. Report item counts, license, English
   only?, typical scores for ~10-100M published models (with source), and estimated SE at our scale.
3. Noise/variance methodology: published guidance on eval signal-to-noise for small models / early checkpoints (e.g. papers on
   benchmark variance across seeds, "signal and noise" analyses, paired testing). Translate into a concrete acceptance test using
   L255's three seeds.
4. Contamination: how to check candidate items against our training corpus (n-gram overlap), with an existing tool if one exists.

## Deliverable
`docs/research_notes/2026-10-19_eval_instrument_upstream_survey_v1.md`: (a) a ranked shortlist (max 5) of harness + task
combinations with sources, licenses, integration cost and expected SE; (b) a recommended instrument v1 (which existing sets to
adopt as-is, what minimal glue code we need, and what we should NOT build); (c) the seed-noise acceptance test spelled out;
(d) a no-training first use: re-score existing checkpoints L255 (3 seeds) and L257 (list the exact inputs you would need; do not
run GPU). Under 1,500 words plus a source table. Git: `bash scripts/check_upstream_main_only.sh` first; other agents share this
checkout and index: `git add <file>` then `git commit -m "..." -- <file>`; never `git add -A`; push to main.
