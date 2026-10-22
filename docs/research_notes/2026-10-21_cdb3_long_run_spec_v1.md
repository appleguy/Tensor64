# CDB3 long run: 10B-token WSD on G2, one 4090 - spec + pre-registration v1 (2026-10-21 17:2x PDT, t64-codesign)

Frozen before launch. t64-lead launches and owns the GPU lane, the evals and the verdict entry; this note fixes what runs
and how it is judged. Template: the L256 10B spec (`2026-10-19_10b_wsd_run_spec_v1.md`), changed only where listed.

## Owner basis
- 12:5x 10-21: "Should we use 1 4090 card to run a longer, larger training run on our best-believed theoretical model
  architecture to see how much it helps?"
- Selectors 09:4x "After S1 picks size" and 12:3x "Wait for MoE pair first". Both are met: S1 pick = CDB3 (ledger 'CDB3 VERDICT',
  2-seed CONFIRMED 'CDB3 SEED 1997 VERDICT'); MoE pair closed (ledger 'DMA_MOE8 VERDICT', 6b7ff39: 3.1227 > 3.1069).
- 11:4x selector "No, add it later" on distillation: not in this run; it goes into the next run or a continued-training phase.

## Question
How much does training the picked architecture 15.4x longer (650M -> 10.0B tokens) improve held-out quality, measured on the
same instrument as every S1 row?

## Recipe: the CDB3 row, changed only where marked (*)
- Arch: `experiments/t64_quality/codesign_row_backlog_v1.json` row `CDB3_G5_5x2x2_f1344_s1996`, field `arch`, verbatim
  (5 groups x 2 physical layers x 2 loops, d_model 512, GQA 8/2, kv_share_loops, shared FFN 1344, Engram v2 orders [2,3] x 4 heads
  x 64, rows [1179648, 1966080], INT4 tables). 31.41M dense + embed; 837.3M total incl. Engram.
- Optimizer: AdamW lr 2e-3, weight decay default, seed 1996, `--compile model --device-telemetry`, same venv
  (`T:\z-scratch\t64q1\torch_upgrade_20261020\venv`), direct trainer run like CDB3 (the queue hard-codes lr 1e-3).
  NorMuon stays off: PROMISING-SMALL at 650M only, not licensed beyond (ledger 'L18d SEED 1997 VERDICT').
- (*) Steps 76,294 x 131,072 = 10,000,007,168 tokens. Warmup 1,000 (2.8B and 10B precedent).
- Schedule: WSD, cooldown 0.10 -> linear decay from step 68,664 (`lr_schedule.py`: ceil(7,629.4) = 7,630 steps).
- QAT INT4 from qat_start_frac 0.85 -> step 64,849 (`int(76,294 x 0.85)`), padded-tile quantizer as deployed.
- (*) Mix: `general=0.938407,simplewiki=0.016798,facts=0.044795`. Rule (L256 precedent: "repeated facts hurt", per-family
  exposure must not exceed the 2.8B base's): absolute knowledge tokens = the 2.8B wave's (21,360 steps x 0.16 / 0.06):
  facts 447.95M (~3.24 epochs), simplewiki 167.98M (~2.94 epochs), general 9.384B = 0.247 epochs of the 37,995,845,406-token
  G2 train view (receipt `train_general.view_receipt.json`, index sha256 89d0a505...). All inside the trainer's hard caps
  (facts 6.5, simplewiki 6, general 4.0); the trainer prints each family's epochs at start - check them before walking away.
- Data roots and views: exactly the CDB3 row's (`F:\Tensor64\g2\out\g2_root_a`, `g2_view_train`, `g2_view_val`,
  `T:\z-scratch\t64q1\corpora\knowledge_v1\compiled`), `max_exposure 4.0`, `family_max_exposure simplewiki=6,facts=6.5`.
  The run reads F: for ~17 h: the Data Lead must keep those F: copies until it ends (they are KEPT now, per its 10:20 entry).
- (*) Logging: `val_every 1000` (76 in-run val points), persona eval at checkpoints as default.
- (*) Checkpoints: `ckpt_every 5000` (~65 min of training lost at most on a crash; latest.pt is resumable),
  `keep_ckpts 1`, `extra_ckpt_steps 21360,42720,68664` (2.80B, 5.60B, cooldown start; kept by the pruner).
- (*) Save dir NOT on T:. T: has 31.7 GB free (WRX80 read 17:1x) against its 25 GiB floor; this run holds ~25 GB
  (latest.pt with optimizer state ~9-10 GB estimated as 3x the 3.13 GB CDB3 final.pt, plus 1 rolling + 3 kept + final
  model-only files at 3.13 GB each). E: (711 GB free, 20 GiB floor) or F: (2,518 GB free); WRX80 Lead picks.
- GPU: one RTX 4090 (owner: "1 4090 card"), the first one whose current backlog row finishes. No preemption of a running row.
  The other 4090 keeps running backlog rows. No DDP (Gloo scaling 18%, 2026-10-18 receipt).
- Expected wall time: 10.0B / 169,103 tok/s (CDB3s window rate incl. val and checkpoint pauses) = 16.4 h, about 17 h with
  compile and 19 persona evals. MEASURED-HOST-GPU basis; the rate is the CDB3 row's, not re-measured for this mix.

## Run tripwires (pre-registered)
- Any non-finite loss or grad norm, or train loss more than 0.3 above its running minimum for 500+ consecutive steps: stop,
  resume from latest.pt with `--lr 1e-3` (lr is not in the v2 training contract; schedule and data are), report it in the
  verdict. A second trip: stop and tell t64-codesign; no third attempt.
- First log row: tok/s below 150k (0.89 x CDB3) -> check host load before continuing; do not change the recipe.
- A backlog-factor win that lands after launch (DMA_FF rows run on the C4 base) does NOT restart this run; it goes into the
  next run or a continued-training phase.

## Prediction (frozen with this note; ANALYTIC, extrapolated from MEASURED-HOST-GPU rows, no scaling fit beyond 2 points)
- Basis: COMBO_C4 at lr 1e-3, 650M -> 2.8B: 3.1596 -> 2.9927 (2-seed mean), -0.167; L255 -> L256 (11.4M dense, 2.8B -> 10B,
  G0 -> G1 data): -0.052; a power law with exponent 0.3 through the two COMBO_C4 points gives -0.097 for 2.8B -> 10B. CDB3 has
  2.75x L255's dense parameters, so its 2.8B -> 10B gain should sit between -0.05 and -0.10.
- Fixed-set general NLL of final.pt: point 2.86, band [2.81, 2.93] (Delta vs CDB3 650M s1996 3.0990: -0.24, band
  [-0.29, -0.17]). Facts NLL is expected WORSE than CDB3 650M's 0.6365 (650M -> 2.8B on C4 went 0.6512 -> 0.6935 at 3.24
  facts epochs): about 0.67-0.71. Simplewiki: better than 2.7955.

## Verdict rule (t64-lead applies it unchanged)
- Instrument: `val_rescore_g2_v1.py`, fixed G2-val seed 1996 n1024, check-train-val on final.pt first; primary = general NLL.
  Floor f = 0.0079 (wave-40 X0 pair).
- Delta = NLL_general(final) - 3.0990 (CDB3 s1996, same arch, seed and instrument at 650M).
- ADOPT as the Tensor64 base for SFT and N64 export iff (i) Delta <= -2f = -0.0158, (ii) zero non-finite in the run as
  finally completed (a tripwire resume is reported, not disqualifying), (iii) MC600 paired vs CDB3 s1996 (`mc600_paired_v1.py`,
  chat acc_norm) not worse beyond its CI (L256 gate). Else NOT ADOPTED; CDB3 650M stays the base and the numbers are recorded.
- Prediction score: HIT iff the general NLL is inside [2.81, 2.93].
- Reported, not part of the verdict (the owner's "how much it helps"): Delta in nats and %; the same instrument on the kept
  stable-phase checkpoints 21,360 / 42,720 / 68,664 (labelled UNCOOLED, an upper bound at that token count; 68,664 has QAT on,
  the other two off); the in-run val curve; simplewiki / facts NLL vs CDB3 650M and COMBO_C4 2.8B (2.9914 general,
  lr 1e-3, reported only); tokens per dense parameter (318); wall hours and median tok/s; peak GB.

## N64 side (t64-codesign, after the verdict)
Same arch, so the physical cost is unchanged: 952.4 ms/token MEASURED-PHYS hold_steady (x5 v6 g5l2, Engram stand-in) and
951.07 ms with real Engram v2 + libcart sd8_hold (SOL11 / BRAM control, MEASURED-PHYS) = 1.05 tok/s. If ADOPTED I export
final.pt through the g5l2 build path and run the strict bit-exact console check; no new timing prediction is needed.

## Considered, not chosen
- 20B tokens (~33 h): doubles the GPU cost before the 10B point says whether the curve is still steep; WSD lets a later
  continued-training phase extend from the kept 68,664 weights (it would need a decay-branch path, not built).
- Engram rows x1.19 (SD 509.6 MB): nearly free on the N64, but untested on GPU; changing the arch here would confound the
  owner's "how much does length help" answer. Candidate for the next run.
- lr 1e-3 (2.8B / 10B precedent): kept 2e-3 so the only change vs the 650M CDB3 control is length; the tripwire covers
  instability.
