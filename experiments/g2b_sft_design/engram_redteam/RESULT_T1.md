# Tensor64 Engram red team, T1: checkpoint 81bf07a6

**Verdict:** Engram is fully exercised and materially useful, not an idle 805M-parameter cache. Its learned injection is stronger than the residual at the one injection point. A diagnostic **0.75× post-gate value gain** improves heldout200 NLL by **0.0413** and DCLM DEV NLL by **0.0340** nats/token, but **do not edit the active D640 training run**: the experiment is on the older D512/81bf07a6 checkpoint, and neither a training continuation nor N64 integer-exact export has been qualified. Retain order 3 in the current checkpoint; assess its smaller replacement in a matched *new-run* design, not by deleting it from a trained checkpoint.

## Ground truth, scope and methods

- Checkpoint `base81.pt`, SHA-256 `81bf07a6c02f0086c2978d7c758e6ee64e724da0b8bacd165f2ede053d15d221`; trusted PyTorch checkpoint loaded read-only on Mac Pro CPU with `mmap=True`. Step **21,900**, **2,870,476,800** tokens, **131,072 token positions per optimizer step**, final `qat_enabled=True`, `qat_scale=q15`. This checkpoint has model weights and persisted `engram.touched*` buffers **but no optimizer state**.
- Architecture: D512, 5 groups × 2 physical layers × 2 loops, 10 top-1 experts, shared FFN and MoE, `engram_after_step=0`, 8 independent heads total (4/order); two order-2 and order-3 **sets** of four hashes, respectively **1,179,649** and **1,966,123** prime-sized rows/head, 64 floats/row, INT4 per-row Q15 fake quantization. One learned sigmoid context gate controls their concatenated, key- and value-projected memory. `use_engram=False` in this architecture *does not disable it*: EngramV2 replaces the legacy module.
- Three *different* corpora: (1) 4,096 seeded random documents from immutable P2 TRAIN SQLite, **4,291,149 token positions**, SHA-256 of `train_sample.u16docs` = `ebf1f86ac08be06e07f06acd3d95d37ac12c13e965e42058ab133e3d5af4471b`; (2) 200 sealed held-out Q/A examples, **9,143** prompt+answer token positions, scored on reference *answer* tokens; (3) **240** DCLM-edu-only DEV documents, **192,078** tokens for occupancy, with a deterministic **48-doc/11,886-token** first-window DEV subset for NLL. P2 training comprises about **851.8M unique tokens**, reused **3.370×** in this run.
- `row_probe.py` uses the *exact EngramV2* four-head hash with 32-bit wraparound; PyTorch-vs-NumPy parity passed for **8/8** order/head cases. Every sample document starts with two PAD left-context symbols; unrelated documents never form n-grams together. The training sample is uniformly sampled by document, **not a faithful replay of the 21,900 optimizer batches**.
- NLL, gain and norm experiments use **CPU model.eval() with q15 INT4 fake QAT**, the checkpoint's real tied/shared architecture and a read-only forward hook. Hook vs original full model had **maximum absolute logit delta = 0.0** in the smoke check. Ablating an order zeros all four heads **before both key and value projections, and recomputes the shared gate**; this is a trained-model intervention, not a retrained removal. **Not a packed N64/SC64 integer-exact or generation-coherence test.** Paired bootstrap 95% intervals are over items (5,000 replicates, seed 1996); DEV NLL is on selected first windows only.

## 1. Row usage, hash collisions and training-update estimates

The saved training-time `engram.touched0..7` buffers show **12,583,088/12,583,088 rows (100%) touched** across all eight tables. A touch means a row was fetched during a training forward; it does **not** prove a finite nonzero gradient or tell how many optimizer steps updated that row. A sample-unhit row is **not** training-unhit.

**Actual per-row *sample-hit* histogram.** Columns are counts of rows in that hit-frequency bin, not counts of token events. The seven bins span all possible rows in each head. Occupancy/Gini refer only to the 4.29M-token training sample.

| Order/head | 0 | 1 | 2–3 | 4–15 | 16–63 | 64–255 | ≥256 | Hit % | Gini |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2/H0 | 490,392 | 267,545 | 205,560 | 171,796 | 38,533 | 4,964 | 859 | 58.429 | .8209 |
| 2/H1 | 489,641 | 268,100 | 205,808 | 171,536 | 38,753 | 4,952 | 859 | 58.493 | .8206 |
| 2/H2 | 490,661 | 267,755 | 205,039 | 171,748 | 38,644 | 4,936 | 866 | 58.406 | .8210 |
| 2/H3 | 490,381 | 267,769 | 205,547 | 171,387 | 38,750 | 4,947 | 868 | 58.430 | .8209 |
| 3/H0 | 471,960 | 565,193 | 623,504 | 290,075 | 14,026 | 1,216 | 149 | 75.995 | .5804 |
| 3/H1 | 472,773 | 564,082 | 623,907 | 289,946 | 14,052 | 1,214 | 149 | 75.954 | .5806 |
| 3/H2 | 472,560 | 563,924 | 624,317 | 289,921 | 14,044 | 1,209 | 148 | 75.965 | .5805 |
| 3/H3 | 472,523 | 564,391 | 624,073 | 289,799 | 13,979 | 1,210 | 148 | 75.967 | .5805 |

There are **1,035,975** distinct bigram types and **2,802,303** distinct trigram types in the sample. A single hash head aliases about **33.40–33.49%** of the sample's bigram *types* and **46.68–46.71%** of trigram *types*, with weighted token-event alias fractions roughly **58–60%** and **75–76%**. This is per-head interference even when the representation concatenates four heads. The **complete four-head row tuple had 0 observed collisions** between distinct n-gram types on this sample; do not mistake that for zero single-head interference or a population-wide collision guarantee. Heldout200 covers **0.523–0.524%** of order-2 rows and **0.378%** of order-3 rows/head (Ginis ~.9964/.9969). All 240 DCLM DEV documents cover **8.366–8.377%** and **7.835–7.846%**, respectively (Ginis ~.9524/.9360). Neither held-out set showed a four-head composite alias.

**Estimated effective optimizer updates per row, not exact reconstructed history.** If a sample row has `f` hits among **4,291,149** sampled positions, let `p=f/4,291,149`; approximate expected lifetime token hits as `2,870,476,800 × p`, and optimizer-step presence as `21,900 × [1-(1-p)^131,072]`. The implementation uses `-expm1(-131072 p)` as a stable Poisson approximation. Batches are correlated and P2 documents are repeated, so the following is **conditional extrapolation**, not a measured per-row training count. Sample-zero rows have **unknown** true training updates, not zero.

| Row sample hits `f` | Approx lifetime token hits | Approx distinct optimizer steps touching row |
|--:|--:|--:|
| 1 | 669 | 659 |
| 2 | 1,338 | 1,298 |
| 3 | 2,007 | 1,918 |
| 4 | 2,676 | 2,519 |
| 15 | 10,034 | 8,050 |
| 16 | 10,703 | 8,466 |
| 64 | 42,811 | 18,799 |
| 256 | 171,246 | 21,891 (nearly all 21,900) |

Among **sample-hit** rows, conditional modeled update counts have p10/p50/p90 **659/1,298/6,250** for each bigram head and **659/1,298/3,102** for each trigram head. Under a **uniform** hash-hit null over the *full* 2.870B positions, each order-2 row receives ~**2,433** token events across training/~**2,303** effective update steps, and each order-3 row ~**1,460** events/~**1,412** steps. The observed Ginis demonstrate that the true distribution is far from uniform; the checkpoint's bitmaps do not encode exact updates, and no per-row optimizer trajectory is present. Exact update counts require a replay of the production token/batch sequence with row-level counting (not done here).

## 2. Engram contribution and gate on held-out text

All NLLs below are **mean of per-item reference-answer NLL, nats/token**, not generated-answer quality. `Δ` is NLL increase on removing a contribution; positive means the full model benefited.

| Q15 CPU condition | heldout200 (200 items) | Δ vs full, paired 95% CI | DCLM DEV (48 items) | Δ vs full, paired 95% CI |
|:--|--:|:--|--:|:--|
| Full Engram | **3.6967** | reference | **3.3933** | reference |
| Zero order 2, keep order 3 | 4.1276 | **+0.4308** [.3763, .4860] | 3.7468 | **+0.3535** [.3209, .3838] |
| Zero order 3, keep order 2 | 3.7956 | **+0.0989** [.0521, .1456] | 3.4699 | **+0.0767** [.0381, .1188] |
| Mute all Engram | 4.4375 | **+0.7408** [.6598, .8243] | 4.1520 | **+0.7587** [.6863, .8337] |

Removing bigrams worsens **179/200** heldout items, removing trigrams **127/200**, muting all Engram **182/200**; on DCLM DEV **48/48**, **37/48**, **48/48**, respectively. The effect of removing both is **not** the sum of single-order effects because the two orders and shared gate are co-adapted.

The injection occurs **once after the first effective step**. On heldout200 the injection `||gate·V(Engram)||_2` averages **52.05** vs residual `||h||_2` **49.33**, ratio of average norms **1.055**; mean gate **.756**, ~**31.3%** gates above .9, ~**0.19%** below .1. DCLM DEV injection **51.71** vs residual **50.16**, ratio **1.031**, mean gate **.706**, ~**26.6%** above .9. These are approximately equal-sized or slightly larger **vector norms**, not proof that memory dominates the *direction* of the downstream representation. Norms/gates are batch-aggregated hook telemetry, not population-global statistics.

## 3. Frozen-checkpoint Engram gain sweep

A read-only hook multiplies `gate * V(Engram)` **after Q15 fake-quantized projection** by a constant; it adds no learned gates or rows. Difference below is *new minus 1.00*, so negative is better. Intervals are paired bootstrap 95% CIs over examples.

| Gain | heldout200 mean NLL | Δ vs 1.00 [95% CI] | DCLM DEV mean NLL | Δ vs 1.00 [95% CI] |
|--:|--:|:--|--:|:--|
| 0.50 | 3.7124 | +.0157 [−.0189, +.0483] | 3.4185 | +.0253 [+ .0005, +.0530] |
| **0.75** | **3.6554** | **−.0413 [−.0646, −.0213]** | **3.3592** | **−.0340 [−.0445, −.0240]** |
| 1.00 | 3.6967 | reference | 3.3933 | reference |
| 1.25 | 3.8367 | +.1400 [+ .0879, +.2242] | 3.4704 | +.0771 [+.0674, +.0870] |
| 1.50 | 4.0149 | +.3182 [+.2467, +.4130] | 3.5722 | +.1790 [+.1604, +.1981] |

**Checkpoint bake feasibility:** Scaling only `engram.v_proj.weight *= .75` in a *temporary in-memory CPU model* approximates, but is not bit-identical to, post-QAT gain .75: over eight probes **maximum absolute logit delta .01499**, mean absolute logit delta **.000506**. This is much smaller than the observed mean effect of changing gain, but **does not certify** exact INT4 export, Q15 scaling, inference parity, downstream generation, or live optimizer-state continuation. Do not add a new floating multiply to the N64 runtime; a properly quantized export-time value-projection bake is the lowest-cost hypothesis.

**Live-run decision: NO immediate bake.** D512/81bf07a6 is **not** the currently running D640-from-scratch + mix8k-v2 run (as recorded in the Tensor64 lane/Bead on 2026-11-16). No D640 gain sweep or comparable held-out validation is present. An **immutable shadow checkpoint branch** at the *next planned* boundary is eligible for a **new** D640 calibration, matched quality panels, native exported integer-equivalence checks, and a brief continuation comparison before promotion. Do not rewrite an active `latest.pt`, alter a live optimizer state, change the GPU lease, or interrupt a training session. At export-only time, scaling value projection avoids a new RDRAM tensor, new SD fetch or added runtime multiply **if** it is absorbed into supported packed weights and verified.

## 4. Initialization, optimizer and row health

- Initialization in `engram_v2.py`: each row `N(0, 0.02²)`, expected 64-D L2 norm about **.16**; key projection `N(0, .02²)`; **value projection all zeros** initially, so the new module is an exact identity at initial step; no Engram raw-row RMS normalization; a learned sigmoid key/query context gate is computed in forward, not a separately trained scalar gate parameter.
- Base trainer `param_groups`: **AdamW** β=(.9,.95), eps=1e−8. Engram row tensors alone go to the **weight_decay=0.0, lr_mult=5.0** group. Other decayed matrices receive **weight_decay=.1, lr_mult=1**; biases, norms, input/step embedding group have WD=0. This is verified from code and saved `run_meta.json`, not directly from missing optimizer moments. With WSD peak base LR `.002`, Engram rows peaked at **.010** for the hold; cooldown ended around base **.00020** / Engram **.0010**. Current D640 script instead holds base `.0004` / Engram `.002` with q15 QAT from step zero, on a different checkpoint.
- Weight norms in the *trained* D512 checkpoint: order-2 four heads **6.949–6.962** (43.43–43.51× initial expected norm), order-3 **7.686–7.693** (48.04–48.08× initial); order-2 p05/p95 on H0 **4.51/9.48**, order-3 **6.45/9.04**. Sample-hit-row vs norm Pearson `corr(log1p(sample_hits), norm)`: order-2 **+.488 to +.491**, order-3 **+.196 to +.202**. The bigram H0 **490,392** *sample-zero* rows still have mean norm **6.18**, trigram H0 **471,960** sample-zero rows mean **7.53**: they were not actually untrained, as the saved all-touched bitmaps show.
- **Rare rows cannot decay to zero via AdamW in this baseline** because Engram table WD=0. The observed nonzero row norms reject a blanket zero-row-degeneration story. More relevant suspects are the large **.010** row LR, learned projection scale, and frequent-row gradients. Whether they causally harm coherence requires a controlled continuation branch, not norm inspection.

## 5. Capacity balance, SD cost and order-3 decision

| Resource | Engram order 2 | Engram order 3 | Core + streamed experts |
|:--|--:|--:|--:|
| Trainable parameters | **301,990,144** | **503,327,488** | **126,782,368** (using reported 932.1M total) |
| Fraction of Engram table parameters | 37.50% | **62.50%** | N/A |
| Packed INT4 + 2-byte row-scale table | ~**153 MiB** | ~**255 MiB** | Constrained architecture; not entirely RDRAM-resident |
| SD fetches on 512-byte sector model | 4 sectors/token | 4 sectors/token | Existing runtime's expert streams |
| Ablation marginal Δ NLL, heldout200 | **+.4308** | **+.0989** | Both muted: +.7408 |
| Ablation marginal Δ NLL, DCLM | **+.3535** | **+.0767** | Both muted: +.7587 |

The tables sum to **805,317,632 parameters (86.40% of ~932.1M)**, **408 MiB packed** (per-row scales included), eight row lookups/token, **272 B** payload/token and **4,096 B** of 512-byte-sector fetches/token if not already in cart cache. These are memory/IO sizes, not measured real PI/SD latency. The **126.8M core-plus-expert total** has about **22.64 training tokens/parameter**; Engram has **3.56 training tokens/table parameter** if naively divided, but each row is referenced sparsely/repeatedly. Physical RDRAM is about **8 MiB**, with streamed groups/experts outside it, so **126.8M is not 126.8M resident core parameters**. This is a model with a strongly used external memory and a comparatively small nonlinear reasoning path, not unused Engram tables.

**Is order 3 worth 1.97M rows/head?** **Marginally useful but comparatively inefficient**: 503.3M table parameters and ~255 MiB packed for only +.099 NLL on heldout200 and +.077 on DCLM, against 302.0M/~153 MiB for +.431/+ .354 from order 2. The *observed ablation delta per million params* is about **7.26× smaller** for trigram than bigram on heldout200; the ratio is an indicative efficiency diagnostic, **not** a causal retraining/per-byte performance forecast. Preserve both in this checkpoint, because the complete memory is beneficial and co-adapted. For a *new run*, prioritize matched-token ablation/reallocation candidates: smaller order-3 table (possibly half rows), selective per-order dimension, or the same cart budget invested in the core. No addition to ~8 MiB resident core or non-integer runtime should be presumed acceptable without measuring export and PI stream.

## Ranked red team: expected coherence upside, cost, checkpoint applicability

**Upside labels are hypotheses for coherent generated answers, NOT observed coherence improvements.** Only NLL deltas above are experimentally measured. Entries explicitly distinguish an on-disk checkpoint intervention, a separate training branch, and a from-scratch architectural re-train.

| Rank | Suspected bottleneck / measurement | Cheapest N64-compatible test or fix | Expected coherence upside | Cost / live long-run applicability |
|--:|:--|:--|:--|:--|
| **1** | **Engram-to-residual injection miscalibration:** norm ratio **1.03–1.06**, mean sigmoid gate **.71–.76**; frozen **0.75× wins both panels**. | Shadow-export `v_proj × .75`; matched D640 answer-NLL, answer-generation quality, packed INT4/Q15 equivalence. No new N64 operator if baked into weight format. | **Medium, plausible**, but only **+.034–.041 NLL improvement** is measured and coherence unproven. | **Low CPU probe + export**. **Checkpoint-compatible as reversible export-only hypothesis; NO untested live optimizer mutation.** |
| **2** | **Core relies heavily on Engram:** full mute raises answer NLL **+.741/.759**; memory injection comparable to residual, yet generated responses remain incoherent. | At a checkpoint, run a matched **core-learning-focused** branch, e.g. separate core LR schedule/regularization while retaining Engram, plus coherence/heldout eval. Keep 8 MiB resident architecture unchanged. | **Potentially high; unmeasured.** | **Moderate GPU training branch**, *recipe-only* change can start at checkpoint; cannot diagnose by ablation alone. |
| **3** | **Aggressive Engram LR and row-scale drift:** base peak Engram LR **.010** (5× core), norms **43–48× init**, tables WD=0. | At a checkpoint shadow branch, test row LR multiplier **1–2** vs **5**, possibly projection-only norm control; track per-order norms and gate while checking no training collapse. | **Medium/unknown**, competing hypothesis: strong memory may be useful. | **Low code/config + moderate continuation**; **checkpoint-compatible for prospective optimizer group**, not a blind state edit. Current D640 peak is lower (.002 rows). |
| **4** | **Pretraining distribution mismatch and repeated data:** base P2 was **100% DCLM-edu**, ~**3.37** passes, only **0.8% retro** vs intended **35%**, and little conversational structure. | Keep already-started updated retro/web/P2 + QAT train recipe, evaluate at the planned milestone; add controlled chat/answer-targeted examples without leaked sealed items. | **Potentially high**, but not established by this Engram probe. | **Data/continuation medium**, **checkpoint-compatible** (and **already in progress on D640**). Avoid duplicate intervention. |
| **5** | **Trigram memory's low marginal gain per byte:** order 3 = **62.5%** Engram size, marginal **+.099/.077** vs bigram **+.431/.354**. | Matched new D640/D512 architecture, smaller trigram row budget or reallocation; preserve original as control and exact integer hash/lookup. | **Unknown or medium** if savings fund useful nonlinear capacity; simply deleting trigram harms NLL. | **High**: **new run/training**, changed checkpoint shape/export. **Do not prune live.** |
| **6** | **Single shared scalar gate couples orders:** one gate for both; order-2 helps much more, and dropping order-3 can shift gate itself. | Per-order **static `v_proj` column scaling** in export shadow (no extra runtime operations) or trained per-order gate in a new run. | **Low–medium, unmeasured**. | **Low** for fixed column scaling at checkpoint, **high/new run** for dynamic gates (compute + RDRAM validation). |
| **7** | **Single-head hash aliasing:** ~**33–34%** bigram types and ~**47%** trigram types alias within each head despite no observed four-head full-tuple collisions. | Compare head/row allocations and hash seeds on matched training, not ad hoc hash changes to trained weights. Preserve deterministic 32-bit hash ABI. | **Low–unknown**; collision is present but no causal quality penalty measured. | **High/new run**. Hash re-seeding on existing trained rows is invalid. |
| **8** | **Early, single insertion may be hard to integrate with a small recurrent core:** Engram enters after **step 0 of ~20** rather than adaptively by semantic confidence. | New-run test of better-trained context gate or alternate injection location; profile the extra N64 integer ops and fetch timing, never exceed 8 MiB. | **Unknown**. | **High/new run**, may increase PI/CPU/RSP cost; not checkpoint-compatible without structure change. |
| **9** | **Q15/INT4 export or late-QAT training mismatch:** original run enabled QAT at ~75% of steps; present tests use CPU fake-QAT, not packed N64 exact semantics. | CPU exported-G3 vs fake-QAT paired reference NLL and integer logit parity at next checkpoint, then separate QAT-from-start control if mismatch. | **Unknown until parity**; deployment correctness is required regardless. | **Low–medium CPU export** at checkpoint; QAT schedule re-training requires branch/new run. |

**Decision boundary:** rank 1 is the **first safe reversible adoption experiment**, *not* permission to promote 0.75×. Rank 5 is a **new-run architecture question**, not an in-place optimization. Rank 4 is already being addressed by the current D640 data-mix training; keep its effect separate from checkpoint Engram calibration.

## Scripts, artifacts and exact verification

Only `*.py` scripts and this report should be committed. The 3.5 GiB `base81.pt`, tokenizer, P2 DEV bytes, 8.2 MiB training sample, `prepared.json`, raw JSON metrics and logs are **local analysis inputs/results**, intentionally excluded from Git. The full reproducible numeric receipts stay in `summary.json`, `row_metrics.json`, `contribution_q15.json`, `gain_sweep_q15.json`, and `gain_bake_q15.json`; tests in `tests.log`.

From repository root:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
d=experiments/g2b_sft_design/engram_redteam
py=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-mac-probe/bin/python
tokpy=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning16k-tokenizer/bin/python

# Read-only fixture generation from trusted source files. Do not run on a model GPU.
# The two DCLM DEV inputs and tokenizer.json are copies from WRX80 P2 and are already present locally.
# Source sealed heldout200 is from the existing b-913l3-cond-gap panel.
PYTHONPATH=. "$tokpy" "$d/prepare_eval.py" \
  --heldout /Volumes/NVM/Tensor64-Private/results/b-913l3-cond-gap/heldout200.jsonl \
  --dev-json "$d/dclm_DEV.jsonl" --dev-bin "$d/dclm_DEV.utf8.bin" \
  --tokenizer "$d/tokenizer.json" --output "$d/prepared.json"
# TRAIN sample's reproducibility was verified with:
# ssh wrx80 'python3 -' < "$d/extract_train_sample.py" | shasum -a256
# sha256 of the existing train_sample.u16docs must match ebf1f86a...441b.

# Focused static/semantic checks: four tests passed.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" -m unittest \
  experiments.g2b_sft_design.engram_redteam.test_redteam -v

# To re-run only if desired (already completed, timings below):
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$py" "$d/row_probe.py" \
  --prepared "$d/prepared.json" --train-sample "$d/train_sample.u16docs" \
  --checkpoint "$d/base81.pt" --output "$d/row_metrics.json"
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 "$py" "$d/contribution_probe.py" \
  --checkpoint "$d/base81.pt" --prepared "$d/prepared.json" \
  --output "$d/contribution_q15.json" --heldout-count 200 --dev-count 48 --batch 4 --threads 12 --verify
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 "$py" "$d/gain_sweep.py" \
  --checkpoint "$d/base81.pt" --prepared "$d/prepared.json" \
  --baseline "$d/contribution_q15.json" --output "$d/gain_sweep_q15.json" \
  --heldout-count 200 --dev-count 48 --batch 4 --threads 12
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 "$py" "$d/verify_gain_bake.py" \
  --checkpoint "$d/base81.pt" --prepared "$d/prepared.json" \
  --output "$d/gain_bake_q15.json"
PYTHONPATH=. "$py" "$d/summarize.py" \
  --rows "$d/row_metrics.json" --ablation "$d/contribution_q15.json" \
  --gain "$d/gain_sweep_q15.json" --checkpoint "$d/base81.pt" \
  --output "$d/summary.json"
```

**Measured execution** on the Mac Pro CPU: row scan/row-health **7.12 s**, Q15 NLL/ablation **138.84 s**, gain sweep **136.31 s**, eight-case bake comparison **34.73 s**, four unit tests **0.460 s**. Existing `summary.log`, `tests.log` and structured JSON retain receipts. Exact future reruns should use the SHA-pinned source inputs above; the tools make **no checkpoint writes**. No SC64, console, flash, GPU, training run or VM was touched.

## One next step

**At the next scheduled D640 checkpoint, evaluate an *immutable* 1.00 vs 0.75 export-shadow pair using the D640 tokenizer and architecture on matched held-out answer NLL, generated-answer coherence and exact N64 packed-integer parity; only consider promotion if all pass, with training state left untouched.**
