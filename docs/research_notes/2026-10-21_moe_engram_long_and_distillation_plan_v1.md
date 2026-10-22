# Plan v1: (A) MoE + Engram trained long / with the right techniques, (B) distillation (T64 Training, 2026-10-21 PDT, for t64-codesign review)

Owner priority (2026-10-21, verbatim): "I bet we just haven't learned how to train MoE plus Engrsm long enough and with the right techniques to see the win. Can you prioritize this idea, and distillation, above all other goals?" and "Collaborate with the co-design thread as your senior principal for ideas and reviews in this goal." Evidence class for every number below: MEASURED-HOST-GPU (WRX80 4090, compiled torch 2.14.1) unless stated.

## A. MoE + Engram v2

> CORRECTION 23:3x (principal review, t64-codesign 528b3e3): A0 below compares 3-group MoE rows with the 5-group CDB3, a base confound. Against the same-base control A2 the MoE rows lead by 0.02-0.03 at every logged step (see the ledger pre-registration of the A2 pair). The A2 pair, shape and technique ranking below are superseded by docs/research_notes/2026-10-21_moe_engram_long_training_principal_notes_v1.md and the ledger entry; the N64 constraints there (widths % 64, tied prefetchable routing) decide the shape.

### A0. What 650M tokens already say (free, from progress.jsonl val rows; 64-seq in-run val, noise about +-0.01; raw: tmp/t64-lead/r52/p_*.jsonl)
Gap = MoE val_nll_general minus dense CDB3 s1996 val at the same step (CDB3 = 5 groups x 2 loops, shared FFN 1344, Engram v2; MoE rows swap the FFN for shared 672 + routed experts, active FFN width matched):

| tokens | CDB3 | MOE26T2 | MOE14 | MOE8 |
|---|---|---|---|---|
| 65 M | 3.9346 | -0.088 | -0.080 | -0.076 |
| 130 M | 3.5649 | -0.002 | +0.001 | -0.002 |
| 260 M | 3.3704 | +0.014 | +0.010 | +0.007 |
| 455 M | 3.2411 | +0.017 | +0.028 | +0.021 |
| 650 M | 3.1384 | +0.020 | +0.022 | +0.028 |

READ: MoE is AHEAD early (-0.09 at 65 M), ties at 130-200 M, then falls behind and the gap WIDENS with tokens; at 650 M the gap shrinks monotonically with expert count (8: +0.028, 14: +0.022, 26: +0.020). So "MoE just needs more tokens" is NOT supported by the within-run trend; the competing hypotheses are below. The pre-QAT gap (step 3968, 520 M) is already +0.011..+0.022, so INT4 QAT (starts at 85 %) is not the main cause.

### A1. Hypotheses (each is one arm; all else = MOE26T2 recipe, seed 1996, same data)
- H1 experts undertrained: each expert sees about 2/26 of tokens (about 50 M at 650 M). Test: token scaling (A2) AND fewer/larger experts.
- H2 optimizer/LR not matched to sparse experts (same lr 2e-3 AdamW as dense; router and expert groups share it). Arms: expert-LR multiplier, NorMuon on experts (L18e outcome on CDB3 informs), longer warmup for routed weights.
- H3 router quality: routing from the previous token (prev_token_early, detached) limits specialization; arm: current-token routing (known from W5D to be worse at small scale, retest at length), aux weight/z-loss schedule (router balance is already 0.976, drop 3 %, so likely not the lever).
- H4 init: sparse upcycling of the dense CDB3 checkpoint into experts (copy FFN into every expert + noise, router from scratch). Standard remedy when MoE underperforms at a fixed token budget; needs a checkpoint + conversion script (not in the repo yet).
- H5 capacity: capacity factor 1.5 -> 2.0 or top-3 (active FFN grows, so it must be reported as a different active-parameter point).
- H6 Engram interaction: Engram v2 already supplies memorized n-gram capacity; experts may be redundant with it. Arm: MoE without Engram vs dense without Engram at 650 M (tells whether the MoE/Engram combination, not MoE alone, is what fails).

### A2. Token scaling pair (the owner's exact hypothesis)
MOE26T2 vs CDB3 at 3 B tokens, each with its own WSD schedule (mid-run snapshots of the 10 B run are not decayed, so they are not a control), same seed, same G2 data views, fixed-set rescore (seed 1996, n1024) plus per-interval tok/s. Cost on WRX80: MOE26T2 about 5.6 h at 148k tok/s, CDB3 about 5.1 h at 164k. Decision rule (to be frozen in the ledger before the arm starts): MoE "closes the gap" if fixed-set Delta (MoE - CDB3) at 3 B <= 0 or shrinks by >= 0.01 vs the 650 M gap (+0.0214); "does not" if the gap is >= the 650 M gap. Ladder to 10 B only if the gap shrinks.

### A3. Order of work (GPU 1 free about 00:20 after L18e N_CDB3; GPU 0 free about 11:30 AM after the CDB3 10 B run)
1. Freeze the A2 rule in the ledger (pre-registration), then launch MOE26T2-3B on GPU 1 (about 5.6 h).
2. In parallel on no GPU: write the upcycling script (H4) and check trainer flags for expert LR groups (H2) so the 650 M technique arms (about 75 min each) are ready.
3. When GPU 0 frees: CDB3-3B control, then technique arms at 650 M in the order the principal review ranks them (default order: H4, H2, H6, H3, H5).
4. Cloud only inside the owner's Community selector (4090 <= $0.34/h, $2/pod, $10 total): the same 3 B arms are the natural cloud workload once the watcher has one successful probe.

## B. Distillation (teacher-on-8K transfer, plan 965e735; code experiments/teacher_transfer_v1)
Status (MEASURED-HOST-GPU, results F:\teacher_transfer_v1\results\): Stage 2 baselines DONE for Qwen3.5-0.8B/2B/4B-Base, fineweb_edu_eval_v1, BPB with the teacher's own tokenization (bytes1024 windows): 0.989 / 0.920 / 0.901; BPB on our 8K tokenization (stu128 windows, subset-exact scorer): 1.094 / 1.010 / 1.020; drift check 0.8B: 95.3 % of our vocab exact, 97.7 % of student tokens exact. Stage 3a diagnostic: marginal 5,415 tok/s at micro-batch 4 (peak 10.5 GB), i.e. about 51 h per 1 B tokens: too slow to be the plan as written (the plan assumed about 30 GPU-h).
Open questions for the principal review: (B1) is a transfer (re-embed the teacher onto our 8K vocab, then train) worth 30+ GPU-h versus the cheaper arm, offline top-k logit KD from the UNTOUCHED teacher into our dense CDB3 student on the same data (needs a cross-tokenizer loss: ALM-style or the exact-subset scorer; teacher forward only, so about 20-60 k tok/s on a 4090 for 0.8B-2B)? (B2) what is the decisive pair: CDB3 + KD vs CDB3 plain at 650 M tokens, fixed-set Delta at float resolution, one seed first. (B3) combine with A: distill into the MoE student (teacher signal may fix expert specialization).
Nothing in B spends money; the 30 GPU-h Stage 3 card speed tests still need the owner's confirming selector if they use rented cards.

## Asks of the principal (t64-codesign)
(1) Rank H1-H6 and add what I missed; (2) say whether any MoE shape is non-viable on the N64 side (expert bytes/token already logged: moe_bytes_tok_cache0 3.12 MB, cache2 about 2.1 MB for MOE26T2) so I do not train a shape that cannot ship; (3) choose B1 arm vs transfer; (4) review the A2 rule before I freeze it.
