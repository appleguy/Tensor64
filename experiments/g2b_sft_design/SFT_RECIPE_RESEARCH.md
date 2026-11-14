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
