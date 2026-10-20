# Sonnet task: eval instrument v1 - per-item NLL/BPB dumper, BLiMP pair scorer, answer-span set, paired stats (2026-10-19 23:0x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Owner (22:0x, selector): "You lead both, first option here, except use a
sonnet medium agent(s) for research" (option: open-book survey; adopt an existing harness/dataset; seed-noise check on L255 x3 <
1/3 of deltas; re-score L255 vs L257, no training; KD run spec to the T64 Lead GPU queue). Survey with the design:
`docs/research_notes/2026-10-19_eval_instrument_upstream_survey_v1.md` section (b). Build what it recommends; nothing else.

Scope: code + host tests on CPU only, on the Mac. No GPU, no WRX80, no training. Do NOT load any model larger than a tiny
randomly initialised test model on this Mac (GLM Full is decoding here; do not disturb it). Files: new
`experiments/t64_quality/eval_instrument_v1/` (+ tests), data under `/Volumes/NVM/Tensor64-Private/working/eval_instrument_v1/`
(never in the repo, never in home or /tmp). Do not edit `val_rescore_v1.py` or `mc600_paired_v1.py`; import from them.

## Build
1. `nll_dump.py`: rebuild a run's model exactly like `experiments/t64_quality/val_rescore_v1.py` does (run_meta args, strict
   final.pt load) and score any item set; write per-item arrays (item id, set, n_tokens, n_bytes UTF-8, summed NLL nats, optional
   answer-span NLL and span bytes) as JSONL + a summary with BPB = total NLL bits / bytes. Fixed 128-token context: left-truncate
   context, score answers given context. Deterministic; record checkpoint sha256 and set sha256.
2. Sets (build once, frozen, sha256 in a manifest):
   - `val_anchor`: the existing fixed val (seed 1996, n1024) via val_rescore's sampler, reported as BPB as well as NLL.
   - `blimp`: BLiMP 67 paradigms x 1000 pairs from the official release (check and record the license; download into the private
     data dir). Score = sentence log-prob comparison per pair; report pooled and per-paradigm accuracy plus mean log-prob margin.
   - `answer_span`: cloze-format "question + gold answer" from the existing sourced items (MC600 gold answers and the English facts
     sets in `experiments/t64_quality/`, e.g. `eval_english_facts_128_v1.jsonl`); answer tokens scored separately. Report item count
     and answer-token count vs the >= 5k items / >= 50k answer tokens target; if short, say so, do not pad with generated items.
   - `stratified`: per-source NLL buckets from the val anchor if its source labels exist; else skip and say so.
3. `paired_stats.py`: paired bootstrap (10k resamples, fixed seed) of per-item differences between two checkpoints on the same
   set, plus seed-spread input (k runs of one recipe) -> the acceptance rule from the survey: a delta counts only if it exceeds
   both the 95% paired CI and 3x the seed SD.
4. Tests: tiny random T64CSHybrid config end to end on CPU (dump, BPB arithmetic on a hand-checked string, BLiMP scoring on 3
   synthetic pairs, bootstrap determinism).
5. Run command doc for the GPU host (I hand it to the T64 Lead): exact commands to score L255, L257 and L256 checkpoints on all sets,
   and the seed-noise protocol (which existing multi-seed runs to use, or what to train). Look up the checkpoint dirs in the ledger
   (`docs/research_notes/ULTRA_DECISION_LEDGER.md`) and recent T64 Lead entries; do not access WRX80 yourself.
6. Git: `bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your files,
   `git commit -m "..." -- <paths>`; push to main. Receipt: `docs/research_notes/2026-10-19_eval_instrument_v1_receipt_v1.md`
   (sets + sizes + sha256, licenses, test output, GPU run commands, what you could not do).
