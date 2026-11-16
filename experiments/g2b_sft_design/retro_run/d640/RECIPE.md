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
| KV cache sharing | `kv_share_loops=true` (loop-0 KV reused in loop 1) | Keep unchanged; verify train/eval/decode cache-history parity | moderate | `core:S019, S063, S121` |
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
| Corpus & mix | `/srv/wNVM/AI_Agent_Runtime/t64-mix8k-v2` (swapped at step 15264): `fineweb=0.047,tinystories=0.653,instruct=0.30`, `max_exposure=3.0` | Keep broad heterogeneous mix; audit unique UTF-8 bytes and duplicate distribution before changing epoch cap | moderate | `core:S022, S023, S036, S040, S052, S113` |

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
