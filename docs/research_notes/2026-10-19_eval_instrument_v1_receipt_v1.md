# Eval instrument v1 receipt (Sonnet medium, 2026-10-19 PDT)

Task: `2026-10-19_sonnet_task_eval_instrument_v1_build_v1.md`. Host-only, CPU, Mac. No GPU, no WRX80, no training, no model larger than a 32-vocab random test model was loaded.

## Code (`experiments/t64_quality/eval_instrument_v1/`)
- `build_sets.py`: builds the frozen text sets + `manifest.json` (refuses to overwrite).
- `nll_dump.py`: reuses `val_rescore_v1.build_and_score` unchanged (captures its model and sampler by swapping its `validate` call; run_meta args, strict final.pt load, receipt sha check all inherited). Writes `<out>/<label>/<set>.items.jsonl` (first line `_header` with set sha256 + checkpoint sha256) and `summary.json`. 128-token context, `[EOS]` prepended, left-truncation never drops scored tokens. BPB = total NLL bits / UTF-8 bytes.
- `paired_stats.py`: 10k-resample paired bootstrap (fixed seed, numpy), ratio-of-sums metrics (`bpb nll_tok span_bpb span_nll_tok acc margin`), refuses runs whose set sha256 differ, and the acceptance rule: ACCEPT iff 95% paired CI excludes 0 (same direction) versus EVERY baseline seed run AND |D| > 3 x sample SD across the k baseline runs. With k<2 ACCEPT is null (not evaluable).
- `test_eval_instrument_v1.py`: 8 tests pass (`python3 -m pytest -q experiments/t64_quality/eval_instrument_v1` -> `8 passed`): uniform-model BPB hand check (5 bits/byte), 3 synthetic BLiMP pairs (acc 2/3, margin signs), tiny random T64CSHybrid end to end (deterministic, batch 1 vs 2 agree), left truncation, val_anchor with a fake sampler (BPB and stratified), bootstrap determinism + accept/reject rule + mismatched-set refusal, real BLiMP file smoke.

## Sets (private dir `/Volumes/NVM/Tensor64-Private/working/eval_instrument_v1/`, manifest `sets/manifest.json`)
| set | size | sha256 | note |
|---|---|---|---|
| blimp | 67,000 pairs, 67 paradigms | `20c1750163f54bf093e95ddee23f47412f8c30c5f215654b1fa8cd00ceb149aa` | official github.com/alexwarstadt/blimp `data/`; license CC-BY 4.0 (upstream README, copy in `blimp_raw/README_upstream.md`); per-file shas in manifest |
| answer_span | 648 items, 3,388 answer tokens | `38f58e56faa94224ab74f4e06fe4d35993e74223504f7ff074b9704cdb1b93ab` | 600 MC600 gold answers (`factual_likelihood_v1/items_v1.jsonl`) + 48 `eval_english_facts_128_v1.jsonl`. **SHORT of the target (>=5k items, >=50k answer tokens): 13% / 7%. Not padded.** |
| val_anchor | 1024 seqs per mix family, seed 1996 | per-run (header `set_sha256`) | runtime sampler via val_rescore; sha is over the token ids, so a mismatch between runs (e.g. different mix/exclusions) is detected by paired_stats |
| stratified | derived | n/a | only family-level labels exist (general, stories, ...); summarized in the val_anchor summary, nothing finer |

Token counts use `experiments/t64_quality/tokenizer.json` (sha `1e2fcb26...cb66`); I did not confirm it is byte-identical to the frozen8k tokenizer the runs use (dump reads each run's own tokenizer).

## Not done / caveats
- `nll_dump.py` was NOT run against a real run dir (needs a v2-corpus run with final.pt; Mac has none usable and loading real models was out of scope). `--check-train-val`-style validation of the val_anchor NLL against receipt is therefore pending: first GPU step below.
- BLiMP scoring is plain summed log-prob (no length normalisation), standard rule; with MoE, batch composition can alter capacity routing (see nll_dump docstring); `--text-batch 1` removes this at ~30x cost for BLiMP.
- BLiMP is not decontaminated against the training corpus (survey sec. e plans 8-gram check; not built).
- val_anchor n_bytes decodes only unmasked target tokens, so masked positions make bytes a slight undercount for masked families.
- Answer-span "answer" for the 48 facts items is a descriptive phrase, not a short entity; they are in the set but weak cloze items.

## GPU host commands (T64 Lead; WRX80 python venv, repo cwd, `--device cuda:1`; copy `/Volumes/NVM/Tensor64-Private/working/eval_instrument_v1/sets` and `blimp_raw` unneeded, only `sets/` to the host and pass `--data-dir`)
Run dirs are `T:\z-scratch\t64q1\runs\longq_<JOBID>_20261013` per the queue (`run_dir()` in queue_english_facts_long_wrx80_v2.py); L256 was a direct run (`T:\z-scratch\t64q1\direct\...`); use the actual final.pt dir. Job ids: L255 `L255_ev3_2p8b_knowledge_int4_1p5x_wsd`, L257 `L257_ev3_2p8b_knowledge_int4_1p5x_wsd_ffn2048`, L256 `L256_g1_10b_knowledge_int4_1p5x_wsd`. Each dir needs run_meta.json, final.pt, receipt.json (direct runs: receipt written by launcher dc0e940+; L256 per ledger 20:50 entry).
```
python -m pytest -q experiments/t64_quality/eval_instrument_v1
python experiments/t64_quality/eval_instrument_v1/nll_dump.py --run-dir <L255_DIR> --label L255 --data-dir <DATA> --device cuda:1
python experiments/t64_quality/eval_instrument_v1/nll_dump.py --run-dir <L257_DIR> --label L257 --data-dir <DATA> --device cuda:1
python experiments/t64_quality/eval_instrument_v1/nll_dump.py --run-dir <L256_DIR> --label L256 --data-dir <DATA> --device cuda:1
# sanity: summary val_anchor stratified general nll_per_token must match ledger (L255 3.0917, L257 ?, L256 3.039x)
python experiments/t64_quality/eval_instrument_v1/paired_stats.py --baseline <DATA>/dumps/L255/val_anchor.items.jsonl --candidate <DATA>/dumps/L257/val_anchor.items.jsonl --metric bpb
```
Cost: 1024 x 128 val + 134k short BLiMP sequences + 648 spans per model; forward only, order of minutes per model on one GPU (estimate, not measured). Run on a free lane; nothing here trains.

## Seed-noise protocol
Finding from the queue/ledger: **no multi-seed L255 runs exist** (L255 is one run, seed 1996, 2.8B WSD). Existing multi-seed replicates are the 1B cosine recipes: INT4 1x = L240 (s1996), L252 s2027, L252 s2028; 1.5x rows = L241 (s1996), L253 s2027, L253 s2028 (wave25_seeds). Ledger 10-18 08:40 records L252/L253 seeds 2027; I did not verify s2028 finished or that final.pt were retained (check with `ls`).
1. Zero-training version: dump L240+L252(s2027,s2028), run `paired_stats.py --baseline` those three, `--candidate` L241 (or L253s) for each metric (bpb, blimp acc, margin, span_bpb). This gives sd_M for a 1B recipe, usable as a proxy for the 2.8B seed spread (loose: differs in scale/schedule).
2. For L255-specific noise (the survey's design): train 2 more L255-recipe seeds (2.8B tokens, WSD, seed 1997/1998; each about the L255 cost on one 3090) and dump all three. This needs GPU queue admission from the T64 Lead; not requested by me.
3. Report per metric: baseline SD, D, SNR = |D|/SD, ACCEPT per `paired_stats.py`; drop metrics with SNR < 3. Use MC600 as the calibration check (should fail D=0.03).
Note val seeds: seed pairs must be scored with the same `--val-seed 1996` (nll_dump default) so set shas agree.
