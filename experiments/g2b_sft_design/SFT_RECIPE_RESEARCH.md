# SFT recipe decision research — pass 1

Status: **incomplete; ground-truth pass only.** The evidence below supports a plain, assistant-only chat-SFT first pilot (option A), but does not yet resolve whether the scaling curve saturates, whether decay mixing helps, or whether explicit anti-loop loss adds value. No training was run here; GPU work belongs to t64-tok-sonnet.

## Decision in brief (provisional)

Run the first GPU0 branch as the existing owner-selected all-chat SFT policy, not as a KD or anti-loop-loss experiment: start at the stable pre-SFT `81bf07a6` family hold; use the approved, rights/leakage/admission-bound store only; fresh AdamW, LR `1e-4`, Q15 QAT retained, warmup `min(128, ceil(0.10 × updates))`, WSD with the final 10% decaying to 0.1×; complete explicitly assistant-masked records, batch 32 × accumulation 16, and honor the four-cumulative-use reservation. These are already specified by the active scaled-SFT amendment, not new empirical results of this research.

Treat 1.189567M store-level supervised labels as **available supply, not necessarily admitted/eligible run targets**. Recompute admitted examples, prior exposures, truncation and assistant/EOS counts at the actual stable hold. The existing planner can yield a skip if fewer than 16 full updates remain; the currently open admission/rights and production-canary gates are not silently waived. First branch should test whether SFT corrects the known stop/loop failure; add no unlikelihood or EOS reweighting unless a clean paired pilot shows residual failure after ordinary SFT. This is a provisional decision, to be revisited after primary-source rounds and local receipt audit.

### Proposed label-count checkpoints for the scaling curve

Log actual supervised labels (after role masks; include terminal EOS/EOT separately), valid EOS count, optimizer updates, and cumulative per-record exposures. Compare common-prefix checkpoints at **0.25M, 0.5M, 1.0M labels, then full eligible supply (up to ~1.19M)**; select the earliest point that passes the frozen stop/loop and quality/retention gates, not the lowest training loss. These are proposed measurement points, not claims that quality saturates there. The extant scaled planner operates in packed-window/update units; bind checkpoints to exact realized labels rather than assuming 131,072 targets/update.

### EOS, packing and masking contract

- Preserve the pinned tokenizer/chat serialization and the true terminal marker. A completed assistant answer must supervise exactly the tokenizer-bound EOS; EOT is not EOS, a token cap is not EOS, and general-only sequences need not end in chat EOS.
- Loss mask: assistant answer tokens plus its true terminal EOS only. Mask user/system/template tokens and padding. Never flatten across conversations without explicit boundaries; keep complete turns, packed records and role boundaries; no general-data fill in scaled SFT.
- Record label and EOS counts per update/block. Stop on missing/incorrect terminal IDs, mask mismatch, nonfinite loss/gradient or data/hash/ABI mismatch. Evaluate both model-side EOS likelihood and actual greedy stop behavior; EOS NLL is not itself a stop-rate result.

## Preregistered pilot proposal (not yet sent to training seat)

Use paired training seeds **1996 and 1997**, identical admitted data order, checkpoint, optimizer implementation, evaluation prompts and step/label checkpoints. Keep the already frozen evaluation/test protocol in `PREREG.md`; do not tune against sealed EVAL. Every arm must report paired-seed results and uncertainty, not pool tokens as independent samples.

1. **A0 — ordinary scaled SFT (first; primary):** active amendment above. Must improve primary coherence and tokenizer-bound EOS/greedy stop and reduce severe repetition versus each seed's pre-SFT hold, while keeping general EVAL BPB ≤1.02× its own pre-SFT value. Require both seeds to pass frozen gates.
2. **A1 — short SFT dose curve:** same recipe/data/order with pre-bound checkpoints at 0.25M/0.5M/1.0M/full eligible labels. Must establish the earliest checkpoint meeting A0's gates without later quality regression; compare by paired prompt outcomes and per-seed heldout BPB.
3. **D1 — anti-loop follow-up only if A0 has residual stop/loop failures:** same A recipe plus a single predeclared anti-loop intervention (first choose EOS-target weighting *or* unlikelihood, not both), on the same data/steps/seeds. Must reduce severe-repeat rate and increase true EOS-stop rate with no material coherence/factuality/retention regression. Exact weight/objective needs a separate preregistration before launch; no arbitrary tuning.
4. **B1 — decay-mix follow-up only if scheduled decay branch data and capacity are bound:** matched total chat-label exposure and paired seeds, chat-in-decay fraction sweep versus post-hoc A. Must beat A on frozen quality/stop scorecard at matched total supervised labels and without worse general BPB; otherwise retain A. Do not add this arm to the initial GPU0 pilot until the branch and data-order implementation is ready.

SeqKD (C) is deferred: text-response SFT may be an exploratory future comparison, but the current local teacher-transfer evidence does not credit KD with a quality win, and distillation is not the cheapest discriminator of whether missing SFT caused the current behavior.

## Ground-truth evidence table (pass 1)

| Claim | Evidence/source | Scale / qualification |
|---|---|---|
| Shipped `81bf07a6` received no SFT; the stage skipped for empty chat supply. | `docs/research_notes/2026-11-14_model_quality_focus_plan.md` §root cause (b-913l.2, receipt `fd676915`) | Local 932.1M total / 126.8M core+experts; not the hypothetical dense 100M baseline. |
| Failure is severe but measured on a small fixed panel: 0/32 greedy answers stop, 32/32 loop; EOS NLL ~8 nats vs uniform ~9.7. | same root-cause section | Current shipped checkpoint, panel n=32; causal explanation plausible, not SFT treatment effect. |
| Prior decay chat was 198,912 targets = 4 × 49,728 unique labels (0.046% realized vs 22.5% designed): mixer was supply-limited. | same section; Beads b-913l.3 lead comment | Actual local run. Distinguishes under-supply from a failed mixing algorithm. |
| Current chat-supply receipt counts 1,189,567 supervised labels incl. EOS/EOT and 1,286,900 unique assistant-text-label tokens incl. EOS; store has 23,074 records. | `experiments/g2b_sft_design/chat_supply_receipt_20261114.json` | Receipt says admission verification false; lexical screening only, rights/provenance open, so not equivalent to usable labels. |
| Current owner-selected recipe is scaled all-chat post-hoc SFT, capped at four cumulative uses, LR 1e-4, fresh AdamW, WSD final 10%, batch 32×accumulation 16; <16 updates skips. | `experiments/g2b_sft_design/PREREG_AMENDMENT_sft_chat_scaled.md`; planner `chat_scaled_plan.py` | Local design, not evidence the production SFT ran; actual targets depend on role masks and admitted records. |
| Existing canaries demonstrate synthetic-chat CPU fixture/resume behavior, not a production admitted-chat SFT or GPU result. | `experiments/g2b_sft_design/CPU_FIXTURE_RECEIPT.md` | Tiny CPU fixture; explicitly does not validate production replay or 250K admitted-chat EOS accounting. |
| G2-A sampler is not a substitute for SFT: no arm reached 10/20 coherent; greedy 0/20, repetition-penalty 1.3 reached 7/20 but had factual errors. | `docs/research_notes/g2a_sampler_decision.md` | Older local checkpoint/panel, exploratory relative to current frozen panel. |
| KD evidence has not earned quality credit; old SCO-339 KD−CE BPB delta −0.00075 with CI crossing zero; local teacher screen is one judge/128 prompts. | `docs/research_notes/2026-11-14_model_quality_focus_plan.md`; `experiments/teacher_transfer_v1/tiny_kd_research/SYNTHESIS.md` | Not a direct A-vs-C SFT test at ~100M; supports deferring C, not proving it loses. |
| Independent low-scale precedent exists: SmolLM2 reports a filtered SmolTalk SFT for 135M/360M models; exact local fit still needs source/depth checks. | [COLM 2025 SmolLM2 paper](https://openreview.net/pdf?id=3JiCl2A14H) | 135M/360M; architecture, data, objective and evaluations differ; not yet opened/read in this pass. |

## Unresolved / next pass

1. Obtain and read the t64-chat-supply lane `RESULT.md`, exact `g2b_sft_skipped.json` receipt, and any new GPU0 pilot output; neither the lane result nor skipped JSON was present in this worktree search. The Beads issue currently has a lead comment instructing pilot on admitted chat, but no posted pilot result was returned by `bd comments b-913l.3`.
2. Verify actual eligible labels and EOS rate against admission/rights gates at stable hold; store receipt alone is not an authorization.
3. Primary-source review for 50–200M SFT scale/dose, decay mixing, EOS/loops, sequence KD, masking/packing/hyperparameters. First web discovery found SmolLM2 COLM paper + official recipe as leads; no conclusions imported yet.
4. Confirm no existing launch preregistration already supersedes the proposed arms; the extant production prereg is marked UNCLEAN and has multiple unresolved gates.

Pass ledger and lane RESULT/M1/M2 artifacts still need synchronization; this file is only the first-pass evidence substrate, not a complete research deliverable or integration handoff.


## Pass 2 — primary-source checks and local supply audit

### Corrections to pass-1 notes
The earlier note said the chat-supply RESULT and small-model config were still absent/unread. They have now been located and read; this section supersedes those specific availability statements without changing the historic pass-1 record. The lane result confirms 1,189,567 store labels across 23,074 records but explicitly says `admission_verified=false`, lexical screening only, rights not cleared. Only 492,267 labels are in the strict <=60-word / 1–3 sentence tier; a 1.0M target therefore requires the relaxed tier or more sources. Receipt and per-source table are local lane files; record/source counts are supply, not approved run targets.

The store was inspected read-only via SQLite metadata and aggregate queries: 23,074 records; labels/record min 5, median 45, p75 56, p90 103, max 218; source aggregates sum to the receipt total. This count does not independently validate rights, admission, dedup policy or exact generation behavior. The missing `g2b_sft_skipped.json` and a GPU pilot result remain unlocated.

### Public evidence that changes confidence
- Hugging Face's maintainer `config_smol.yaml` explicitly says its 360M config is used for 135M too: 2 epochs, cosine schedule, 10% warmup, and `learning_rate: 1e-3` with a commented `# 3e-4`; batch 4 × accumulation 4, max sequence 8192. The official SmolLM2 135M SFT-only trainer state records epoch 2/global step 784. This is a real ~135M SFT precedent, but no label-dose curve, EOS-stop rate, loop score, or architecture/QAT equivalence. Treat it as a broad sanity prior, not a reason to replace the local pre-registered LR 1e-4. The config comment conflict and absence of a paired recipe comparison limit hyperparameter inference.
- The SmolTalk official dataset card reports roughly 460k training rows and Apache-2.0; it is a different, curated synthetic corpus, not proof that our 23k-record supply is sufficient or rights-cleared.
- A controlled midtraining paper finds mixture timing/weight interact, with clearest benefits in distant code/math domains. It does not show decay-phase chat mix beats a matched post-hoc chat SFT on a general assistant; B remains unproven.
- DITTO (NeurIPS 2022) uses pseudo-repeated sentences to train against sentence loops and reports improvements on Wikitext-103 and CNN/DailyMail; its analysis includes a 750M LM. Earlier unlikelihood work finds lower repetition after likelihood/UL training and GPT-2 sequence-level finetuning. Both validate anti-repeat objectives as technically plausible, not the requested small chat-SFT treatment effect. Hence retain “no D in first arm”; if A passes all but loop metrics, preregister D1 with a single method and paired controls.
- NVIDIA docs reinforce assistant-only target masks and explicit packing boundaries as implementation contracts; it is large-model documentation, not an outcome study.

### Pass-2 impact
Recommendation stays A for first branch, but LR confidence is reduced: a directly relevant 135M recipe uses a 10× higher nominal LR and 2 epochs, while our local 1e-4 amendment is owner-selected for its own QAT/checkpoint and schedule. Preserve 1e-4 for the first causal test; expose LR only as a later matched arm if stability/underfitting evidence warrants it. The acceptance requires three shard sizes: measure one matched full trajectory at exact 0.25M, 0.5M, 1.0M supervised-label checkpoints, with full eligible supply as an additional endpoint (not four separately resampled shards). If training implementation cannot checkpoint exact label counts, use nested, deterministically frozen eligible shards with identical record order across seeds and declare schedule differences.

The first arm still needs all data gates and all stop/quality outcomes. Never equate lower heldout loss or EOS NLL with successful greedy stopping. Evidence for C (teacher-response SFT) and data-scale saturation is not yet sufficient; next research pass prioritizes local store eligibility details, T5 and matched-size dose studies.
