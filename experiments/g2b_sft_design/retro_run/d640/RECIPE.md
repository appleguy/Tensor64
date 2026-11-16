# D640 Training Recipe

Synthesis of the three parked research lanes (`RECIPE_CURSOR.md`, `RECIPE_MOE.md`, `RECIPE_ENGRAM.md`) checked against live run state on WRX80 (`run_meta.json`, `progress.json` at step 18100, `train_t64cs_d640_perf.py`, `architecture.json`).

Source ID legend: `core:S*` = `RECIPE_CURSOR.md` / `RECIPE_SOURCES.tsv`; `moe:S*` = `RECIPE_MOE.md` / `SOURCES.tsv`; `engram:S*` = `RECIPE_ENGRAM.md` / `docs/research_notes/t64_engram_training_recipe/SOURCES.tsv`.

Owner rule: **one coherent model first** — no side-by-side control arms until D640 is coherent. Changes marked `[SIDE-BY-SIDE]` wait until post-coherence.

---

## 1. Keep / change at next restart

### Recurrent core
| Setting | Current live value | Recommended value | Confidence | Sources |
|---|---|---|---|---|
| Block topology | 5 groups × 2 physical layers × 2 loops (`effective_layers=20`, `d_model=640`, `n_heads=8`, `n_kv_heads=2`, `head_dim=64`) | Keep unchanged | strong | `core:S064, S041, S096` |
| Residual scaling & norm | Pre-RMSNorm (`eps=1e-6`), unit residual adds, learned per-step embeddings, `loop_inject=false` | Keep unchanged; do not apply Loop-μP `1/N` without a shape-matched probe | moderate | `core:S027, S041, S042, S057, S064, S102` |
| KV cache sharing | `kv_share_loops=true` (loop-0 KV reused in loop 1) | Keep unchanged; verify train/eval/decode cache-history parity; terminal-round KV broadcast literature uses stochastic-depth/fixed-point or post-training adaptation, unlike D640 fixed loops | moderate | `core:S019, S063, S121, S283–S285` |
| Backprop through loops | Full BPTT across all 20 effective steps | Keep full BPTT (no truncated BPTT) | moderate | `core:S055, S056, S072` |

### MoE
| Setting | Current live value | Recommended value | Confidence | Sources |
|---|---|---|---|---|
| Expert & routing shape | 10 routed FFNs (`hidden=512`) + shared FFN (`576`), `top_k=1`, `capacity_factor=2.0`, `moe_top1_raw_gate=true`, `moe_top1_st_gate=false` | Keep unchanged (`drop=0.0` at step 18100; do not raise capacity or freeze shared FFN) | strong | `moe:S001–S005, S053, S156` |
| Router sharing across loops | `route_mode="per_layer"` (same router reused across loops) | Keep for coherence; test per-loop router copies post-coherence | moderate | `moe:S050–S057, S078–S080, S106, S144–S146` |
| Execution routing source | `moe_route_source="prev_token_early"`, `moe_route_detach=true`, `moe_prev_passes=3` | Keep for coherence; measure against same-token oracle and early predictor post-coherence | moderate | `moe:S006–S010, S031–S035, S103–S105, S159–S163` |
| Load-balance loss | `aux_coef=0.01` (`aux = balance + 0.1*z`, live `aux=1.0075`, `balance=0.9935`, `z=0.1398`) | Keep `0.01`; do not raise it based on `aux ≈ 1.01` | moderate | `moe:S001–S005, S059–S062, S082–S089, S149–S153` |
| Upcycling / dropout | From scratch; no expert dropout or per-expert LR | Keep from scratch and trainable; no expert freeze/dropout | moderate | `moe:S011–S015, S043, S074–S076, S109–S112` |

### Engram
| Setting | Current live value | Recommended value | Confidence | Sources |
|---|---|---|---|---|
| Activation timing | EngramV2 ON from step 0 (`engram_after_step=0`, `use_engram=false` legacy flag ignored) | Keep joint from step 0; no mid-run insertion or frozen-core stage | strong | `engram:DeepSeek, S120–S121, S138, S139` |
| Table & projection shape | `orders=[2, 3]`, `rows=[1179648, 1966080]`, `heads=4`, `d_head=64` (805.3M params), zero-init output proj, single post-first-block injection | Keep unchanged | moderate | `core:S125`; `engram:DeepSeek` |
| Table optimizer & LR | AdamW, `weight_decay=0.0`, `engram_lr_mult=5.0` | Keep `5.0x` and `WD=0.0`; test `1x` vs `5x` post-coherence | weak | `core:S125`; `engram:DeepSeek, Qwen3.8` |
| Table quantization | `table_bits=4` fake-QAT / STE with FP32 master weights | Keep unchanged; verify N64 packed byte footprint | moderate | `engram:Low-Bit N-Gram, TorchAO` |

### QAT
| Setting | Current live value | Recommended value | Confidence | Sources |
|---|---|---|---|---|
| QAT timing & format | On from step 0 (`qat_start_frac=0.0`, `qat_bits=4`, `qat_scale="q15"`) | Keep on from step 0 for coherence; test step-0 vs delayed QAT post-coherence | weak | `core:S031, S053, S103, S122, S123` |
| High-precision exclusions | Attention, routers, norms, embeddings/head stay high precision; experts/tables fake-quantized | Keep routers/attention/shared path high precision; confirm exact N64 expert format | strong | `moe:S020, S044–S046, S096–S100, S168–S173` |

### Optimizer and schedule
| Setting | Current live value | Recommended value | Confidence | Sources |
|---|---|---|---|---|
| Optimizer | `adamw`, `betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=0.1` (0 on norms/bias/engram), grad clip `1.0` | Keep AdamW; only switch to Muon/SOAP if retuned and faster at equal wall-clock | strong | `core:S006, S044, S078, S108` |
| Batch size | Effective 131,072 tok/step (`batch_size=32`, `seq_len=256`, `grad_accum=16` via `--perf-coalesce 2`) | Keep 131k tokens/step fixed (no batch ramp) | moderate | `core:S024, S043, S076, S115, S116` |
| LR & WSD schedule | `lr=4e-4`, `warmup=100`, `lr_schedule="wsd"`, `wsd_cooldown_frac=0.15`, `min_lr_frac=0.1` (50k steps = 6.55B tok) | Keep `4e-4` WSD; delay cooldown until after final mix transition; test 33% linear vs 15% post-coherence | moderate | `core:S025, S074, S075, S122` |

### Data
| Setting | Current live value | Recommended value | Confidence | Sources |
|---|---|---|---|---|
| Corpus & mix | `/srv/wNVM/AI_Agent_Runtime/t64-mix8k-v2` (swapped at step 15264): `fineweb=0.047,tinystories=0.653,instruct=0.30`, `max_exposure=3.0` | Keep broad heterogeneous mix; audit unique UTF-8 bytes and duplicate distribution before changing epoch cap or ordering; only probe fixed-sample curriculum after evidence of late instability | moderate | `core:S022, S023, S036, S040, S052, S113, S279, S286` |

### Vocab / head
| Setting | Current live value | Recommended value | Confidence | Sources |
|---|---|---|---|---|
| Tokenizer & output head | Frozen BPE `vocab_size=8192`, `max_seq_len=512` (trained at `seq_len=256`), untied `head_rank=128` (`head_tied_input=false`) | Keep frozen 8K vocab and untied rank-128 head | moderate | `core:S049, S084, S097, S098, S111, S112` |

### Diagnostics
| Setting | Current live value | Recommended value | Confidence | Sources |
|---|---|---|---|---|
| Trainer telemetry | Global `grad_norm`, loss, scalar MoE stats (`balance`, `z`, `entropy`, `overflow`, `reuse`), 8-bin Engram gate hist; Engram `touched_frac`/collision all `1.0` | Fix broken Engram coverage/collision metrics; add per-expert route counts, per-loop grad/activation norms, and fixed P2 heldout BPB | strong | `core:S026, S041, S106, S110`; `moe:local`; `engram:S126` |

---

## 2. Ranked changes worth making at the next restart

### Immediate restart changes (single coherent model; no control arms)

1. **Fix restart telemetry (`b-913l.9.1`)** — `moe:local`, `core:S041, S110`, `engram:S126`
   - *Expected effect*: Restores visibility into dead/starved experts (scalar `balance=0.9935` can hide 3x–40x per-expert skew), per-loop gradient starvation or residual drift, and real Engram row utilization (replacing saturated `1.0` metrics).
   - *Risk*: Small logging overhead if computed every step; keep per-expert histograms and Engram delta/cohort stats on the `--log-every 100` cadence.
   - *Cheapest check*: Run 200 steps locally/on GPU and assert `touched_frac < 1.0`, nonzero param-delta row counts < lookup counts, non-flat per-expert count vectors, and logged per-loop grad/activation norms.

2. **Align WSD cooldown with data-mix entry and evaluate on fixed heldout BPB** — `core:S025, S026, S074, S075`
   - *Expected effect*: Prevents decaying LR before the enriched mix (`t64-mix8k-v2` or late quality phase) has settled, avoiding premature lock-in and giving clean byte-normalized comparisons.
   - *Risk*: Too-short cooldown after mix entry under-cools; keep at least the current 15% (`7500` steps at 50k horizon) until tested.
   - *Cheapest check*: Audit unique/repeated UTF-8 bytes in `t64-mix8k-v2` and score existing checkpoints on the fixed P2 DEV partition (reporting BPB + domain slices).

3. **Verify N64 export & shared-KV eval parity on current checkpoint** — `core:S121`, `moe:S020, S168–S173`
   - *Expected effect*: Catches any BF16-vs-fake-QAT-vs-packed-INT4/INT8 mismatch or parallel-train vs autoregressive-decode KV-cache drift before committing another full 50k-step run.
   - *Risk*: Read-only eval cost only; no training change.
   - *Cheapest check*: On a fixed heldout batch, compare BF16 forward, fake-QAT forward, and exact N64 packed inference (paired CE/NLL + route agreement), and compare reused-KV vs full-KV decode loss.

3a. **Train at seq_len 512 before post-training (`b-913l.9.3`)** — `CHECKPOINT_EVALS.md` (7a4b1b18, step 9540): CE is flat to about position 320 and then rises to 5.0 and 5.9 nats at positions 384-511 (+1.16 for 256-511 vs 0-255). Post-training answers run up to 384 tokens plus the prompt, so the 256-token context does not cover them. Lead default: switch to `seq_len=512`, `batch_size=16` (same 131k tok/step) from the cooldown start, a short-then-long length schedule, with no change to the live stable phase. Re-measure the per-position curve on the newest checkpoint first.

### Side-by-side tests (`[SIDE-BY-SIDE: wait until D640 is coherent]`)

4. **MoE router sharing: shared `per_layer` vs per-loop router copies `[SIDE-BY-SIDE]`** — `moe:S050–S057, S078–S080, S106, S144–S146`
   - *Expected effect*: Lets shared experts specialize across recurrent depths if loop-0 and loop-1 hidden states diverge.
   - *Risk*: Doubles router parameters (`64k` → `128k` if per-step) and may complicate prefetch; WideNet/SMELT show shared routers can also work well.
   - *Cheapest check*: Token- and FLOP-matched short canary logging per-loop route IDs, pairwise expert overlap, heldout BPB, and N64 bytes.

5. **MoE execution routing: `prev_token_early` vs same-token oracle & early predictor `[SIDE-BY-SIDE]`** — `moe:S006–S010, S031–S035, S159–S163`
   - *Expected effect*: Quantifies the quality cost of executing the previous token's route; if large, an auxiliary same-token early-layer predictor can preserve prefetch without corrupting execution.
   - *Risk*: Same-token execution may break N64 DMA overlap latency; only change execution if the quality gap is large.
   - *Cheapest check*: Shadow-compute same-token top-1 route IDs on a fixed validation batch (no retraining needed first) to measure route agreement and paired CE delta.

6. **WSD cooldown shape/length: 15% vs 33% linear warmdown `[SIDE-BY-SIDE]`** — `core:S122`
   - *Expected effect*: A 1,345-cell sub-100M QAT study with 8K vocab found 33% linear warmdown beat 10% for INT4 at ≥50M params.
   - *Risk*: Longer cooldown reduces high-LR exploration; study used weight-only Muon + U-Net skips, not D640.
   - *Cheapest check*: Branch from the same pre-cooldown checkpoint on identical data order; compare 15% vs 33% linear decay on fixed P2 DEV BPB.

7. **Engram table LR multiplier: `5.0x` vs `1.0x`, and 4-bit vs 16-bit table `[SIDE-BY-SIDE]`** — `engram:DeepSeek, Qwen3.8, Low-Bit N-Gram`
   - *Expected effect*: Checks whether `5x` table LR is driving the hot-biased gate (`hist7 = 42.6%`, `gate_mean = 0.724`) or helping hashed-row convergence, and bounds 4-bit table quantization loss.
   - *Risk*: `1x` may under-train rarely hit n-gram rows; 16-bit table exceeds cartridge budget and is diagnostic-only.
   - *Cheapest check*: Matched-seed, matched-token short runs comparing `1x` vs `5x` and 4-bit vs 16-bit on P2 DEV BPB and cohort-stratified gate/loss.

8. **QAT onset timing: step-0 fake-QAT vs delayed QAT `[SIDE-BY-SIDE]`** — `core:S031, S053, S122`
   - *Expected effect*: Tests whether FP pretraining + late QAT (e.g., last 10–33%) improves final exported INT4 BPB over step-0 QAT.
   - *Risk*: Late QAT onset can cause a loss spike or fail to recover shared-weight MoE quantization error.
   - *Cheapest check*: Equal-token, same-seed short run comparing step-0 QAT vs late-onset QAT, scored on **exported** N64 INT4/INT8 P2 DEV BPB.

9. **Loop-μP residual scaling (`1/(2√10)` / `1/N`) & dense-to-MoE upcycling `[SIDE-BY-SIDE]`** — `core:S057, S080`; `moe:S043, S074–S076`
   - *Expected effect*: Tests whether explicit depth/recurrence residual scaling stabilizes loop norms and whether warm-starting experts from a dense FFN speeds convergence.
   - *Risk*: Over-damping residuals can hurt shallow effective depth; naive upcycling can slow expert specialization.
   - *Cheapest check*: Matched-token short canaries logging per-loop residual/grad norms and P2 DEV BPB.

---

## 3. Train separately or weighted?

**Train all three components (recurrent core, MoE, Engram) jointly from step 0.** Do not stage or freeze them during pretraining:
- **Core + MoE**: Keep both shared FFN and routed experts trainable from step 0. Literature (`moe:S043, S074–S076`) shows freezing experts or using separate per-expert LRs gives negligible gain after cooldown, and dense-to-MoE upcycling is only an optional post-coherence canary.
- **Engram**: Keep EngramV2 active and co-trained from step 0 (`engram_after_step=0`). Early-freezing hashed tables retains only 32–60% of the gain (`engram:S120–S121`), and frozen-core/table-only training only works when transferring compatible pretrained tables, which D640 does not have (`core:S127`).
- **Per-part LR & weight decay**: Core and MoE share the base LR (`4e-4`, `WD=0.1` on 2D+ weights, `0.0` on norms/biases/embeddings). Engram table uses `engram_lr_mult=5.0` and `WD=0.0` (`engram:DeepSeek`). Keep `5.0x` as the baseline until a post-coherence `1x` vs `5x` canary says otherwise.
- **Loss weights**: Keep `aux_coef=0.01` on `balance + 0.1 * router_z`. Do not add loop-exit KL losses (`core:S105`) or donor-KV consistency losses (`core:S121`) unless eval reveals an actual shared-KV decode gap.

---

## 4. Open questions

1. What is the actual per-expert load distribution (min/max/dead count) hidden behind `router_balance=0.9935`?
2. What is the true Engram `touched_frac`, collision rate, and nonzero-gradient row fraction once the `1.0` telemetry bug is fixed?
3. Does the hot-biased Engram gate (`42.6%` in top bin `hist7`) reflect healthy specialization or premature gate crystallization (`engram:S126`)?
4. How much heldout BPB does `moe_route_source="prev_token_early"` lose compared to a same-token oracle?
5. Does `route_mode="per_layer"` reuse identical expert paths across loops, and do per-loop routers improve quality enough to justify extra router bytes?
6. Is step-0 fake-QAT better or worse than delayed QAT on exported N64 INT4/INT8 P2 DEV BPB?
7. Does a 33% linear WSD cooldown outperform the current 15% cooldown on exact D640?
8. Does `engram_lr_mult=5.0` help or over-drive the 805M-param Engram table relative to `1.0x`?
9. Does `kv_share_loops=true` create a parallel-train vs autoregressive-decode continuation gap?
10. What is the exact duplicate-document and unique-UTF-8-byte profile of `t64-mix8k-v2`?

---

## 5. Draft vs live config conflicts (resolved)

- **Engram activation (`RECIPE_ENGRAM.md` vs live `run_meta.json`)**: `RECIPE_ENGRAM.md` assumed `use_engram=false` might mean Engram was off and wrote "enable the configured Engram at step 0" at restart. **Live is right**: `engram_v2` is populated, `engram_after_step=0`, `engram_lr_mult=5.0`, and `progress.json` logs `engram_v2_gate_mean=0.7237` at step 18100. Recipe: **keep joint from step 0**.
- **Engram gate histogram bins (`RECIPE_ENGRAM.md` vs live `progress.json`)**: `RECIPE_ENGRAM.md` refers to "existing 16 bins". **Live is right**: `progress.json` emits **8 bins** (`engram_v2_gate_hist0`..`hist7`).
- **Engram coverage/collision telemetry (live `progress.json`)**: `engram_v2_touched_frac` and all `o2`/`o3` collision metrics read `1.0` verbatim. Treat as a **broken/saturated metric** (`b-913l.9.1`), not real data.
- **Batch size & grad accum (`run_d640.sh` vs live `run_meta.json`)**: `run_d640.sh` passes `--batch-size 16 --grad-accum 32`, while live `run_meta.json` records `batch_size=32, grad_accum=16`. **Live is right**: `train_t64cs_d640_perf.py --perf-coalesce 2` coalesces two micro-draws into `B=32, grad_accum=16` (same 131,072 tok/step).
- **Data dir & mix (`run_d640.sh` default vs live `run_meta.json`)**: `run_d640.sh` defaults to `mix8k` with `fineweb=0.17,tinystories=0.53,instruct=0.30`. **Live is right**: resumed at step 15264 on `/srv/wNVM/AI_Agent_Runtime/t64-mix8k-v2` with `fineweb=0.047,tinystories=0.653,instruct=0.30`.
- **Step metrics (`RECIPE_MOE.md` vs live `progress.json`)**: `RECIPE_MOE.md` cites step 17200 (`loss=3.1371`); live is at step 18100 (`loss=3.0579`, `aux=1.0075`, `tok_s=58942`).

## Research synthesis 2026-11-16

This section adds the final overall-recipe pass to the lead's integrated recipe. The new literature does not justify changing the current D640 learning-rate, initialization, or weight-decay values: width/depth transfer findings are promising but all tested transformer settings differ from D640's tied recurrent core, MoE, Engram, and mixed QAT path (`core:S273–S278`).

### Settings to keep
- Keep the 5-group × 2-layer × 2-loop architecture, full BPTT, shared KV, and current residual/normalization path; verify train/eval/decode parity and per-loop activation/output/gradient traces (`core:S019, S041, S055–S057, S063–S064, S267–S269, S121`).
- Keep AdamW and current LR/init/WD groups as the reproducible baseline; preserve WSD and align cooldown with the mix/sequence-length transition, not a literature-derived multiplier (`core:S006, S025, S044, S074–S075, S108, S273–S278`).
- Keep joint core/MoE/Engram training, top-1 route source and settings, step-zero fake QAT, 131K tokens/update, seq_len=512 at cooldown using the VRAM-safe coalesce setting, frozen 8K tokenizer and untied rank-128 head (`core:S022–S026, S031, S041, S043, S049, S053, S064, S084, S097–S098, S111–S112, S122, S125–S127; moe:S001–S010, S053, S156; engram:DeepSeek, S120–S121, S138–S139`).
- Keep observability as a first-order restart change: repair Engram touched/collision metrics, add per-expert counts and per-loop grad/activation norms, and evaluate fixed heldout BPB (`core:S026, S041, S106, S110, S286; moe:local; engram:S126`).

### Ranked changes / checks
1. **Switch to seq_len=512 without doubling forward tokens**: latest checkpoint still has +0.641 nats late-vs-early CE and 1.0–1.8 nats excess at positions 384–511; local switch note shows equal tokens/update with `--perf-coalesce 1 --grad-accum 32`, CPU-only brief check and no shape/resume error. Expected effect: train target context; risk: GPU throughput/memory and increased expert drops; cheapest check: verify GPU headroom, resume from full `latest.pt`, then compare fixed P2 BPB/per-position CE and throughput (`CHECKPOINT_EVALS.md`, `SEQ512_SWITCH.md`; `core:S262–S263`).
2. **Repair telemetry and establish a coherent quality/route baseline**: live global balance/aux hides expertwise skew, Engram utilization metrics saturate at 1.0, same-token route swap costs +0.547 nats untrained, and shared-KV decode matches teacher forcing while full-KV is worse by +0.202 nats because it was not trained that way. Expected effect: prevent blind architecture changes and detect drift; risk: modest logging/eval overhead; cheapest check: short read-only run/eval asserting non-saturated Engram row metrics, per-expert vectors, per-loop norms, fake-QAT/packed quality and shared-KV parity (`CHECKPOINT_EVALS.md`, `core:S041, S106, S110, S121, S126`; `moe:local`).
3. **Retain current LR/init/WD; use a mapped proxy for transfer only if tuning is affordable**: Complete(d)P and spectral μP report transfer across modules, width/depth, batch and horizon, with CompleteP-like k≥2 favored over k=1 in GPT-2-style models; another empirical study sees μP transfer in most settings, while an ICLR study argues independent weight decay stabilizes later updates. Expected effect: lower-cost tuning only after validating tensor mapping; risk: false transfer across recurrence/MoE/QAT or confounded WD/warmup; cheapest check: short D640-shaped, equal-token proxy comparing existing AdamW to mapped per-module LR/init plus joint WD/warmup variants, logging per-group update/activation norms, heldout BPB, memory and tokens/sec (`core:S273–S278`).
4. **Hold WSD cooldown at 15% baseline until fixed-BPB comparison**: 33% warmdown evidence is from a distinct QAT/U-Net/Muon setup. Expected effect: avoid premature decay after mix/context switch; risk: longer cooldown spends time at low LR; cheapest check: branch same pre-cooldown checkpoint/data order and compare 15% vs 33% linear fixed P2 BPB (`core:S025, S074–S075, S122`).
5. **Audit unique data and replay distribution before changing mixture or late-quality phase**: expected FineWeb slot exposure is about 2.72 at latest audited point, but random-window draws are not document epochs and unique-byte/duplicate profile is absent. New multi-epoch scaling evidence says replay cost depends on extra epochs per unique tokens/parameter and concentration/order; it does not imply a universal epoch cap (`core:S279`). Expected effect: identify wasted compute or a safe data horizon and calibrate small mixture probes to target repeat rates; risk: source model/dataset differs and token exposure is not document coverage; cheapest check: offline unique UTF-8 byte/token and document/shard repeat profile, then fixed heldout domain BPB (`core:S022–S023, S036, S040, S052, S113, S279`). If diagnostics indicate late instability, then consider a same-sample ordering-only branch, matched for tokens/data, and compare fixed heldout domain BPB, GNS and head spectrum; Pythia curriculum results at 300B tokens are domain-confounded and not a direct D640 adoption (`core:S286`).
   - **Done 2026-11-16 (EXPOSURE_AUDIT.md, 21932c1d; numbers re-derived by tensor64-lead):** zero exact-duplicate documents in all three sources; 64-token-prefix near duplicates are 28 / 30,070 / 4,360 docs (fineweb / tinystories / instruct). Piecewise token exposure at step 42,500 → 50,000: fineweb 2.21 → 2.55, instruct 1.74 → 2.05, tinystories 0.31 → 0.36. All stay under `max_exposure=3.0` and well under the ~4-epoch range where repeat cost grows, so no mix or data-horizon change for the cooldown. Unique UTF-8 byte counts were not computed (tokenizer file lives in the WRX80 run dir); not decision-relevant.

### Rejected for the next restart
- Do not apply `1/N`, Loop-μP, Depth-μP, or Complete(d)P numeric multipliers directly; no source tests this exact tied recurrent MoE/QAT model (`core:S057, S260, S273–S278`).
- Do not replace executed previous-token routing with same-token route IDs based on an untrained swap: live-path same-token replacement is near chance and costs +0.547 nats; test only a trained alternative (`CHECKPOINT_EVALS.md`; `moe:S006–S010, S159–S163`).
- Do not switch to full per-loop KV on the current checkpoint: it adds +0.202 teacher-forced CE versus trained shared-KV, while shared-KV decode matches teacher forcing (`CHECKPOINT_EVALS.md`; `core:S019, S063, S121`).
- Do not increase head rank, tie the embeddings, alter tokenizer, freeze components, introduce mixed-loop-depth conditioning, add a one-pass auxiliary loss, or switch optimizer without an explicit deployment need and exact D640 equal-token/equal-time/price evidence (`core:S043, S049, S084, S097–S098, S111–S112, S264–S266, S273–S278, S280–S281; moe:S043, S074–S076; engram:S120–S121`). ELR and single-pass/looped joint training address different architectures/objectives; neither is evidence to stage the D640 core, MoE, or Engram.
- Do not use aggregate auxiliary loss near 1.0 to increase balance coefficient: it decomposes into balance and z components and does not reveal per-expert load (`moe:S001–S005, S059–S062, S149–S153`).

### Pass 53 cache-sharing evidence
A new CED study reports lossless terminal-round-only KV after stochastic recurrence-depth training reaches a fixed point; this is a different sparse-global encoder/decoder and variable-depth setup, not D640's fixed two-loop homogeneous core. It does not justify changing D640's loop-0 KV reuse. Preserve the parity check across train/eval/decode and compare fixed-heldout BPB before changing cache semantics (`core:S283`).


### Pass 54 fixed-point/KV-sharing evidence
Two additional primary looped-LM studies describe terminal-round KV sharing enabled by stochastic-depth recurrence and, in one case, post-training cache broadcast/adaptation. These concern variable-depth looped models and do not validate D640's fixed two-loop, trained loop-0 KV reuse; maintain the setting, full BPTT, and train/eval/decode parity + heldout BPB checks (`core:S284–S285`).


### Pass 55 data-order and limited-data findings
A Pythia curriculum study (14M–410M; 300B tokens) reports lower GNS for sorted order at 14M–70M and reduced late LM-head singular-entropy spikes through 160M, but order also induces domain schedules and downstream effects vary by task. A BabyLM study finds tied recurrence plus factorized embeddings competitive with dense models at 10M–100M-word budgets, yet those data/objective regimes differ from D640's multi-billion-token MoE/QAT training. Preserve current data and architecture; finish unique-data/replay audit first, and consider a same-sample/order-only, fixed-token probe only if local stability diagnostics warrant it (`core:S286–S287`).
