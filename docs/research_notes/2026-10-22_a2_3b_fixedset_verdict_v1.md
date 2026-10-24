# A2 matched 3B-token quality verdict: MoE WIN, one seed

2026-10-22 17:19 PDT, t64-codesign. MEASURED-HOST-GPU, WRX80 RTX4090; no physical N64 quality measurement.

Frozen protocol: ledger660a5c0 (2026-10-21 23:3x), with pre-run micro-batch addendum. Both arms CDB3 base, same data/seed1996,
22,888 steps / 2,999,975,936 tokens and their own WSD schedule. MoE shared704 +10×F640 top1, dense FFN1344. Metric: fixed-set
G2-val seed1996, n1024 general NLL after check-train-val PASS. WIN iff MoE−dense <= −0.0079. Adoption requires seed1997 and
N64 gates; GPU speed is reported separately, not an acceptance gate.

| Fixed-set metric | Dense | MoE | MoE−dense |
|---|---:|---:|---:|
| General NLL, primary | 2.8857 | 2.8607 | -0.0250 |
| Simplewiki NLL, secondary | 2.6596 | 2.6255 | -0.0341 |
| Facts NLL, secondary | 0.6404 | 0.6274 | -0.0130 |

**Decision: WIN under the frozen single-seed rule.** The primary delta exceeds the decision margin by about3.16×. No variance
or significance estimate is inferred from that ratio. No claim of universal MoE superiority, distillation improvement, or
instruction-following/factuality gains. Not yet an architecture adoption.

## Provenance and limitation

Rescores finished17:17 PDT; both check and score return codes0. `--check-train-val` with64 sequences reproduces the logged
final validation row exactly for each checkpoint. Original F: run directories lacked receipt.json, so WRX reconstructed
receipts in shadow run directories from the step22888 progress.json rows. Therefore PASS is reproducibility against those
rows, not independent confirmation of an original receipt. Preserve this caveat for training-owner review/adoption.

Checkpoint SHA256 recorded in both check and score JSONs and supplied by WRX:
- Dense: `96544e5e9074e83357956487b2445151e803e5e79a7c986ca03d38508c874859`
- MoE: `5855afc10d727a616fadc18485b389666ac29bb51ff8e1eb8e622c4c587aff83`

WRX reports matching run_meta manifest/locked-eval-fixture/train-index/val-index, seed1996, steps22888 and INT4 QAT. Raw
run_meta was not included in this small export; that comparison remains host-reported. The Lead read the actual check/score
JSONs and frozen rule and computed the deltas, but did not reload3–4GB checkpoints or independently recompute their hashes.

Exact evaluation: `val_rescore_g2_v1.py --val-seed 1996 --val-seqs 1024 --run-dir <shadow-run> --out <O>/g2val.json --out-dir <O>`;
check uses `--val-seqs 64 --check-train-val`. Stack: WRX approved torch_upgrade_20261020 venv, GPU1 PCI_BUS_ID, OMP/MKL4,
PYTHONPATH T:\z-scratch\t64q1\repo; serial. Dense check/score124.9/135.3s, MoE130.5/151.0s. The performance of the scoring
script is not N64 inference or model-training throughput.

Durable raw receipts/checks/logs/argv: `/Volumes/NVM/Tensor64-Private/working/training_panel/evidence_20261022/rescore_a2/`.
The owner requested cancellation after the work had already completed (WRX relay); nothing remains running and no further
scoring/training is started here. U-MoE is an upcycle run, **not KD**: WRX checked kd_record=None and kd_cache=None; default
kd_lambda0.5 is unused. KD smoke success establishes harness operation only.

## Addendum 2026-10-23 22:3x PDT: seed-1997 dense control cancelled by the owner

Owner (relayed by t64-training, ledger 7b72e6c7): "Cancel dense control and do something better with the time. Tell co-design. The console can't run a big dense model anyway." WRX stopped `a2_cdb3_s1997` at 22:24:20 PDT (logs kept). Consequence for the frozen rule (660a5c0 plus the 22:4x addendum): the seed-1997 check needs the dense partner, so it ends UNRESOLVED by owner choice. The verdict above stands unchanged as **MoE WIN, one seed** (general NLL -0.0250 against the -0.0079 rule, seed 1996, n1024). No matched-pair claim is made for seed 1997; a seed-1997 MoE number reported alone is not a pair. I have not re-derived any seed-1997 MoE figure (the ledger entry cites one; the 13:5x scan covered steps 3400-4500 only). Adoption still also requires the N64 gates, which are unaffected.
