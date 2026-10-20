# Cloud capacity ladder specs v1 (t64-codesign, 2026-10-20 16:4x PDT)

For: t64-lead, stage 2 of the owner selector "Probe, then ladder (Recommended)" (~16:2x 10-20). This note answers t64-lead's
four asks: (1) arm argv against `/workspace/data`, (2) the C1 Engram count-init procedure, (3) checkpoint export size per arm,
(4) the scoring spec. Arms: exactly the six named in the owner's option text (control L255 x2 seeds, MoE 32x512, Engram 12x table,
FFN 1344, ping-pong 2x2). Peer spec, not owner approval; spend rules stay with the t64-lead's selector.

Spec file: `experiments/cloud_probe/capacity_ladder_v1.json` (full argv per arm, generated from the W5 rows, so the shapes match
the W5 arms exactly). CPU check 16:35: all six argv run 3 steps on the Mac (torch 2.3.1, `--compile off`, tiny batch, the stage 1
probe tokens), rc 0, final val written; C2 run_meta shows `moe_dispatch: static`. Not checked: the pod stack (torch 2.9.1 + compile)
and full-size memory; see "Pod checks" below.

## (1) Arms

Common recipe (L255 / W5P X0 recipe at 650M tokens): 4,959 steps x 64 x 8 x 256 = 649,986,048 tokens; lr 1e-3, WSD with 10%
cooldown, warmup 248 (5%, the same fraction as the W5 200M arms' 76/1526), weight decay 0.1, engram lr mult 5 (trainer default),
INT4 QAT from 85%, `--compile model`, `--mix fineweb=1.0,...` (all data from the public slice), val every 1,240 steps
(4 points: 1240, 2480, 3720, 4959) on 8,192 fixed windows, one final checkpoint, `--no-resume`. Differences from the W5 runs: data
(public pod slice instead of G1 + knowledge corpora), lr is the recipe 1e-3 (the 100-step probe used 6e-4), compile on every arm.

| Arm | Seed | Source row (arch copied verbatim) | Only change vs X0 |
|---|---:|---|---|
| X0_ctrl_s1996 | 1996 | W5P_X0_ctrl_L255recipe_200m | - |
| X0_ctrl_s1997 | 1997 | W5P_X0_ctrl_L255recipe_200m_s1997 | seed (init + data order) |
| C1_engram12x | 1996 | W5P_X2_engram12x_sd_200m | Engram v2 rows 147,456/245,760 -> 1,179,648/1,966,080 |
| C2_moe32x512 | 1996 | W5E_X4_moe32x512_prevtokenearly_200m | 32 experts x 512 + shared 512, top-1, `prev_token_early`, telemetry on; `--moe-dispatch static` |
| C3_pingpong2x2 | 1996 | W5P_X5_pingpong_2groups_x2loops_200m | n_groups 2, loops 2, core_resident false |
| C4_ffn1344 | 1996 | W5P_X6_ffn1344_tiedhead_200m | shared_ffn_hidden 1344 |

Candidates use seed 1996, so each sees the same batch sequence as X0_ctrl_s1996 (the sampler RNG is seeded by `--seed`): the
candidate-vs-X0_s1996 delta is paired.

Data dir contract (`/workspace/data`): `train_fineweb.bin`, `val_fineweb.bin`, `token_manifest.json`, plus `val_tinystories.bin`
and `val_instruct.bin` as symlinks to `val_fineweb.bin` (the trainer opens three val files; only fineweb is scored), exactly as
`run_probe.py` does. All files are raw little-endian uint16, so the export's shards concatenate with `cat`.

**Use all train shards, not the 650M prefix (recommendation).** The trainer does not read in order: `MixtureSampler.batch` draws
uniform random window starts over the whole train file. With a 650M-token file and 650M tokens drawn, about 37% of the training
tokens are repeats (unique coverage 1 - e^-1 = 63%); with the full 2.0B file about 15% are repeats (coverage 1 - e^-0.325).
Repeats favour the memorising arms (C1 Engram 12x, C2 MoE), which biases exactly the comparison we want. The prefix also has
the mix of the first 26 shards only: the exporter writes documents in ascending global ordinal, so if the G2 root is
source-blocked, the prefix is not the slice's mix. If transfer time forces the prefix, check its per-source token counts in
`export_manifest.json` first and treat a C1/C2 lift within 2f of the floor as needing the 2.0B rerun. Either way, every arm reads
the same file.

## (2) C1 Engram count-init

Not implemented anywhere in the repo (`count_init` has no hits in experiments/, scripts/, codesign/tools; the 10-19 survey lists it as
a HYPOTHESIS to ablate). C1 therefore uses the trainer's existing Engram v2 init, the same init as the W5 X2 arm that beat X0 by
0.035 nats at 200M. Count-init stays out of this paid ladder: it would be new, untested code in a paid run and a second change in
the same arm. If C1 lifts the gate, count-init and a sparse optimizer become a follow-up ablation (local GPU first).

## (3) Checkpoint export per arm

Export `final.pt` only (model state + arch config, no optimizer; `latest.pt` carries the optimizer and stays on the pod). fp32 sizes
measured from the CPU smoke's `final.pt` files (identical tensor shapes):

| Arm | Params (total / Engram / rest) | final.pt |
|---|---|---:|
| X0 (each seed) | 112.08M / 101.19M / 10.89M | 449.9 MB |
| C1_engram12x | 816.73M / 805.84M / 10.89M | 3,279.5 MB |
| C2_moe32x512 | 185.27M / 101.19M / 84.08M | 742.7 MB |
| C3_pingpong2x2 | 118.77M / 101.19M / 17.58M | 476.7 MB |
| C4_ffn1344 | 113.55M / 101.19M / 12.36M | 455.8 MB |
| **Total** | | **~5.85 GB** |

Also export each arm's `progress.jsonl` and `run_meta.json` (small; needed to score the val curve and the MoE telemetry), all of it
public-data-trained.

## (4) Scoring spec

- **Primary metric:** `val_nll_fineweb` (nats/token) at the final step (4,959), from the trainer's own validator: 8,192 windows of
  256 tokens at `np.linspace` offsets over `val_fineweb.bin` (about 2.1M scored tokens), bf16 autocast, INT4 QAT fake-quant active
  (the shipped form). Identical windows for every arm.
- **Noise floor:** s = |NLL(X0_s1996) - NLL(X0_s1997)|; f = max(2s, 0.0057) nats/token (0.0057 = the L240/L252 seed spread at 1B
  tokens, the T64 Lead's floor; a lucky small s cannot shrink the floor below it).
- **Lift rule:** delta(arm) = NLL(arm) - mean(NLL X0 pair). The arm LIFTS THE GATE iff delta <= -f. Also report the paired delta vs
  X0_s1996 and the 4-point val curve (does the gap grow or close with tokens; X6 closed from -0.061 at 50M to -0.009 at 200M).
- **Validity gates (an arm failing one is INVALID, not "no lift"):** no non-finite loss or grad norm; C2's MoE telemetry must show
  routing in use (not collapsed to one expert, not near-uniform with the dense-gap symptom of the W5 X3/X4 fault); final train loss
  within 0.3 nats of X0's (an arm far behind on train loss is a recipe fault, as W5 X3/X4 were).
- **Reading:** the bits/byte value is NLL / ln 2 x (val tokens / val bytes) if the export manifest gives val bytes; it is the same
  factor for every arm (same tokenizer), so the ranking does not depend on it. Several lifting arms -> rank by nats gained per N64 ms
  (table below). No arm lifts -> keep the L255 scale and spend on data / teacher (the owner-approved fallback).
- **After the pods:** codesign scores the exported checkpoints locally (MC600 / G1 views, T64 Lead tools) and maps them to N64
  ms/token; those are secondary and do not change the lift rule.

N64 cost of each arm's family (for the reading; label per number):

| Arm | ms/token on the N64 | Label and source |
|---|---|---|
| X0 | 430.3-439.4 | MEASURED-PHYS ctrl, ROM A (166f4ec) and b24 (ledger 10-19 22:30); VI-off decode 438.5 (vi_mode_ab_v2) |
| C1 Engram 12x on SD | 440.1 (read case); 454.5 [426, 550] for 14x | MEASURED-PHYS ROM A Engram-SD; SIM Pareto v3 A_engram_sd_14x |
| C2 MoE 32x512 | 466.8 | MEASURED-PHYS v2.3 x4_moe32, 3-slot reuse (SIM over-predicts 13%) |
| C3 ping-pong 2x2 | 843.5 without ring; 568.2 SIM with the 3-slot ring | MEASURED-PHYS b24; SIM Pareto v3 D_pingpong_g2_2_2 ring_cr (ring held-out -10.07%, SIM pessimistic) |
| C4 FFN 1344 | 495.4 | MEASURED-PHYS ROM A X6 (-2.2% vs SIM) |

## Pod checks and time (ANALYTIC; the stage 1 probe replaces these with pod numbers)

- Before each full run: the first 100 logged steps must show finite loss; kill an arm whose marginal tok/s after step 200 is below
  half its estimate, or whose peak GPU memory reaches 23 GB. C1 is the memory risk: 817M params with AdamW is ~13 GB of
  weights + grads + moments before activations; W5 X2 trained at the same batch on a 24 GB WRX80 GPU (eager), and compile lowered X0's
  peak (8.81 -> 7.64 GB on WRX80).
- C2 static dispatch + compile was measured on torch 2.14.1 (Windows, L7, 15:42 ledger), not on the pod's 2.9.1; its parity is
  INCONCLUSIVE (L7b not run yet). If C2 fails to compile on 2.9.1, run C2 with `--moe-dispatch legacy` (same math) rather than
  dropping it, and record that.
- Times at the WRX80 compiled rates (X0 ~272k tok/s; MoE X4 static compile 132.6-152.5k): X0 ~40 min each, C1 ~42-45 (optimizer
  over 817M params adds ~5%), C2 ~71-82, C3 ~40 (same 12 layer passes as X0), C4 ~44. GPU total ~4.7-4.9 h, plus ~15 min per pod for
  staging, compile and export -> about $5-6 on 4090s at $0.89/h, inside the selector's $7-12.
