Done: `f1512ba6` committed the final three-stage rankings, exact flags and verification tools; selected **plain CE (`--kd-weight 0`)**, with the completed 512-token cooldown preserved and post-coherence diagnostics ranked first (`SYNTHESIS.md`).
Verify: `bash /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/retro_run/d640/advanced-training/verify_all.sh` — **26/26 tests passed**, plus both launch profiles and malformed-configuration checks.
Measured: verification **6,721.676 ms at 79.32% of one CPU core**; historical CE/KD median steps **230/320 ms**; paired panel391 answer loss favors CE by **0.012377 nats/token** (95% CI **0.005476–0.019463**, one checkpoint pair).
Integrated: defined eight-topic saturation, **29 closing queries**, and **M1/M2 review complete**; tensor64-lead acknowledged the result (mail `8433`) and **closed `t-train.27`**. Launcher hazards are tracked in `b-9sv2e`.
Next: review Training’s **already-queued fixed95 generated answers for CE `ea44c5f7`** to assess coherence and natural stopping.

Detailed final deliverable: SYNTHESIS.md. Evidence/review closure: SATURATION.md, M1_REVIEW.md, M2_REVIEW.md, INTEGRATION.md and validation/. The first five lines are the final handoff; older rankings below are preserved only as history.

## Historical record before final integration

Incomplete: three concluding search rounds and verified local implementation; independent M1/M2 review, formal saturation, and final 50k coherence acceptance remain pending.

Local evidence reviewed: RECIPE.md/MOE/ENGRAM/RESULT, CHECKPOINT_EVALS, SEQ512_SWITCH, architecture.json, D640_POSTTRAIN.md, trainer, and D640_COHERENCE_CURVE.md. The curve is complete in `/Volumes/NVM/Tensor64-Private/results/b-913l8-retro/D640_COHERENCE_CURVE.md` (status complete; six checkpoint rows, heldout200/fixed95/panel391 BPB and 95-prompt stop counts). Important limitation: the qualitative section shows five matched N64 prompts, with 0/5 exact reference-topic mentions at every D640 checkpoint; 5B stopped 0/95. This is a strong coherence warning, but five prompts are not a broad capability estimate. The D512 continuation uses another tokenizer and does not isolate width.

New evidence: continued-pretraining literature motivates only conditional data/LR coordination; repeated-data harms are non-monotonic, so do not change the live data mixture without byte/exposure audit. Model-soup sources do not justify D640 checkpoint averaging. Current posttrain already implements top-32 token KD + teacher-text CE and CPU smoke; require coherent checkpoint and review scoring before selecting it for launch. Seq512 switch already has CPU resume smoke and exact flags; lead's 2026-11-16 GPU memory note was initially transcribed as `--perf-coalesce 1 --grad-accum 32`; Pass 18 arithmetic correction is coalesce 1 plus grad-accum 16 for 131,072 tokens/update.

The top-ready change was the backward-compatible `run_d640.sh` sequence/coalescing override; tensor64-lead already resumed at seq512 at step 43924 and completed step 50000 with grad_accum32 (262144 tokens/update). This research lane added only a read-only preflight guard and did not restart training or touch GPUs. See Pass 92-94 for the final checkpoint reconciliation and remaining M1/M2 review blocker.

Next-difficulty: 4.0 — evidence supports contrasting coupled resume decisions with gated post-training, and implementation selection must avoid duplicating existing trainer changes.

Current smoke check: `cd /Volumes/NVM/AI_Agent_Runtime/tmp && PYTHONPATH=/Volumes/NVM/AI_Coding_Projects/Tensor64 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/pytest -q /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/test_sft_open_execution.py` → 6 passed. Running from the repo root exposed a source-identity relative-path issue (`_classes.py`); running from the designated NVM tmp with PYTHONPATH avoids it. The dedicated 2026-10-27 venv lacks pytest; no package installed.

## Provisional ranked actions (not saturated)

(a) **1. Apply seq-512 only at cooldown resume, tokens/update unchanged; coalesce 1 for memory safety.** Expected: improve 384–511-token competence; D640 heldout late-minus-early CE was +0.641±0.023 at step 17172, down from +1.156 at 9540. Risk: activation memory/throughput and expert drop; GPU headroom reported by lead was ~1.7 GiB, so avoid coalesce 2. Cheapest check: existing 20-step CPU resume result in `SEQ512_SWITCH.md`, then the next approved resume's finite-loss/drop/VRAM telemetry and fixed 512-window BPB. No new trainer change is needed: seq_len and accumulation are supported; implementation is an existing trainer capability. Exact flags: change `--seq-len 256` to `--seq-len 512`; retain `--batch-size 16`; use `--grad-accum 16` with this wrapper's raw batch 16 and `--perf-coalesce 1` (same 131072 tokens/update; 8192 tokens/forward). Preserve `--lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 100 --steps 50000`; restart the same run command so it auto-resumes `latest.pt`, not model-only numbered checkpoints. The baseline trainer lacks coalescing; the checked-in wrapper supports it, but the deployed WRX80 copy and current run state still require confirmation before any resume.

(a) **2. Repair and sample expert/Engram update telemetry; do not change LR or z-loss from aggregate loss.** Expected: surface starving experts, row reads vs changed parameters, per-loop gradients; risk: sync/log overhead. Cheapest check: deterministic unit batch and 100-step sampled logging. `RECIPE.md` / `RECIPE_ENGRAM.md` plus local metrics evidence; still need implementation readiness check.

(a) **3. Keep data mix/exposure and WSD schedule unchanged until a byte/duplicate audit and fixed heldout slices exist.** Expected: avoid harmful repeated-data or premature annealing; risk: foregoing a beneficial quality late mix. Cheapest: retained unique UTF-8 byte/repeat receipts plus fixed P2 DEV BPB/domain evaluation. Literature S01/S04/S06/S09 is scale/regime-adjacent, not D640 proof.

(b) **1. Existing D640 teacher-text CE + top-32 token KD SFT, only after coherence.** Expected: align answers with teacher while preserving token-level signal; risk: synthetic-answer quality/forgetting and QAT path/export mismatch. Cheapest: existing pair holdout, CPU smoke and D640 review-pack score against coherent base. Current implementation and launch are in `experiments/g2b_sft_design/posttrain/D640_POSTTRAIN.md`; do not train before coherence/teacher completion.

(c) Defer until coherence: matched route replay vs dynamic/loop-indexed routers (now directly supported as a compute-efficiency experiment by S251, still architecture-specific); router z-loss/aux scope and per-expert LR; Engram 1x vs 5x LR / clipping / placement / table budget; QAT vs packed N64; checkpoint averaging only after exact parameter alignment and heldout/export checks. Add LoopMoE redesign (S249) and cross-loop OPD (S252; code pending) as lower-readiness architecture/post-training experiments. Keep cross-loop route replay (S251) separate from MoE RL rollout-route replay (S253); the latter is conditional on adopting rollout-based RL and measuring train/inference route mismatch. Hugging Face documents a family-specific implementation seam (S254), but no Tensor64-compatible replay implementation exists yet; require exact recurrent route semantics before any canary. LoopLM/Ouro sources S255–S256 reinforce compute-matched evaluation and that recurrence can lose to non-loop baselines. Direct recurrent-scaling evidence (S379–S386) raises a c-stage full-BPTT-vs-truncation/loop-budget canary and per-pass/per-token convergence plus exit telemetry: expected effect is to catch hidden recurrence inefficiency or gate collapse; risk is measurement overhead and poor transfer across D640’s 5 groups ×2 loops, MoE, Engram and QAT; cheapest check is a frozen coherent checkpoint with per-pass KL/state deltas and matched-compute heldout loss, with no gradient/update or live-run change. Risk for all: changes confound the one-run coherence objective. Cheapest check per item is the preregistered paired canary after coherent baseline, fixed heldout metrics and N64 bytes/route checks. No numeric D640 quality gain is established for these.

## Pass 2 additions
Recurrent-MoE-specific evidence adds LOOM: each loop should add different computation while recurrent state remains bounded, using residual scaling/input reinjection, per-loop routers, and a looping residual. Reported 100M–1.7B experiments do not imply these architecture changes can be safely applied to D640's existing checkpoint; defer as (c), highest-relevance structural experiment. Low-bit Engram paper reports 4-bit tables preserve most validation-loss gain and reduce memory, but D640 table layout, QAT/export compatibility, and inference implementation are unknown; defer until coherent baseline. Official Engram repo is Apache-2.0 but exposes an illustrative mock demo, not a drop-in trainer. Muon MoE scaling results depend on weight decay and per-parameter update scale, supporting no mid-run optimizer switch.

New primary sources: `sources/S18.md`–`S20.md`; implementation repository `sources/S21.md`. Advanced-training sources S01–S21 (21 pages), still below broad-research depth and no saturation. No safe equivalent code change was found to land: seq512/accumulation is already supported and documented with CPU resume smoke; `--perf-coalesce 1` is missing from this repository trainer and only conditionally recommended by the lead's live-build note. The 6-pass SFT execution-recorder test is not the required full D640 KD path smoke. No live process changed. Scope prevents writes outside Tensor64, so M1/M2 queue, integration Beads item and Agent Mail are still outstanding.

## Pass 3 additions
Six primary recurrent/training papers (S22-S27) refine the c-list: prioritize post-coherence route-diversity and recurrence-stability comparisons; assess variable-loop inference on separate language-modeling/knowledge and reasoning metrics; use matched-FLOP comparisons because raw loss can conceal recurrence's training-side cost. Sparse looped-MoE reports per-loop routing divergence as a scaling mechanism, while recurrence papers report that deeper loops can harm knowledge and truncated BPTT can reduce recurrence-equivalent capacity. RLT offers a new simple residual-feedback stability candidate. These are architecture/retraining experiments, not safe mid-run edits.

Sequence-length curriculum evidence concerns data bucketing and variable batch/sequence sampling, so it does not displace D640's well-supported fixed 512 cooldown switch. A VLM on-policy-distillation study reports teacher completeness/reliability effects; transfer is limited, but it supports checking completion/validity of generated answers rather than trusting only a score. Total sources: 27. Saturation remains unmet; additional query rounds and two consecutive no-change passes are outstanding.

## Pass 4 — applied launch-path support
Changed `experiments/g2b_sft_design/retro_run/d640/run_d640.sh` to expose validated runner-level flags while retaining all prior defaults: `--d640-trainer train_t64cs_d640_perf.py --d640-seq-len 512 --d640-grad-accum 16 --d640-perf-coalesce 1`. `--d640-print-config` now verifies the effective choice without creating files or starting a run. CPU checks: shell syntax/config print/invalid pairing checks passed; `PYTHONPATH=. /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python experiments/t64_quality/train_t64cs_d640_perf.py --perf-self-test` passed 3 Q15-MoE updates, exact sample sequence and checkpoint roundtrip, max loss delta 0.0003143 and parameter delta 0.0023941 (<0.01). Existing 12-step seq512 resume smoke is documented in `SEQ512_SWITCH.md`. The launch command above is for tensor64-lead only at/after step 42500, and only after syncing this committed script to WRX80; no live process was touched.

Correction: checked-in baseline trainer does not recognize `--perf-coalesce`; the separate checked-in `train_t64cs_d640_perf.py` wrapper does. The launcher now selects the wrapper explicitly and rejects coalesce use with baseline. No side-by-side training arm was launched.

## Pass 4 research update
Three new primary sources add confirmation, not conclusion changes: WSD's stable phase and decay branch are complementary in the paper's frame; broad data-filter/mixture effects were not predictable from domain characteristics. These findings strengthen the keep-current-schedule/data-mix decision pending D640-specific exposure receipts and do not change the ranked resume recommendation. Sources S28-S30; total 30 opened pages. Router/Engram learning-rate source gap remains open.

Initial FYI used the wrong launcher basename and accumulation value; both were corrected in Pass 18. Current safe config is recorded below. No live training or GPU was touched.


## Pass 5 additions
S31 materially narrows the Engram optimizer evidence gap: DeepSeek's from-scratch 26.7B Engram-27B setup uses Adam on embedding parameters at 5x base learning rate and zero weight decay, while backbone uses Muon. This is an evidence-backed post-coherence LR/decay ablation candidate, but not evidence to alter D640's current optimizer state or to transplant 5x blindly; the paper does not isolate that multiplier's causal gain in a matching recurrent architecture. S32 reports LNWA can outperform LR-decay baselines for OPT-1.3B PTQ handoff under GPTQ/AWQ, but explicitly describes fragile gains and precision-specific lag/noise tradeoffs. It provides no recurrent/MoE/QAT-D640 checkpoint-averaging result. Thus post-coherence Engram LR study is more actionable, while averaging remains deferred; (a) and (b) rankings unchanged.

Sources S31–S32 and PDFs are saved under `sources/`; total opened source pages: 32. Saturation is unmet: remaining topics need repeated no-conclusion-change passes and three final ≥5-query rounds; M1/M2 and integration are also outstanding.


## Pass 6 additions
The five-query pass opened two MoE primary sources. Grouter (S33) reports a Z-loss coefficient of 0.001 for one baseline and a separate aux-loss-free router setup, but does not isolate a router/backbone learning-rate ratio or provide a D640-matched result. Multi-Head MoE (S34) reports shared task-level optimizer settings and load-balancing coefficients, not distinct expert/router parameter-group learning rates. This is a no-conclusion-change pass on safe transfer: continue to avoid in-run router/z-loss/LR edits absent D640 telemetry and matched canaries. Engram S31's 5x/zero-decay setting is still one from-scratch precedent only; PTQ averaging S32 remains unvalidated for D640's recurrent MoE/QAT. Sources total 34, still incomplete and unsaturated.


## Pass 7 additions
SMELT (S35) adds a recent primary compute-matched MoE-loop scaling result: its end-to-end candidate matches per-token FLOPs, non-embedding parameter count and KV cache, then loops half the layers twice and reports 6.8–18.0% fewer training FLOPs on its compute-optimal frontier. This reinforces matched-budget recurrent/MoE comparisons as the post-coherence experiment protocol; it does not prescribe edits to D640's trained recurrent checkpoint. Training-Free Looped Transformers (S36) reports a damped inference-only wrapper and positive results on selected models, while stating naive reapplication generally degrades; keep as a separate inference canary, not training. DeepSeek-V3 (S37) uses per-expert bias correction and a tiny sequence-wise load loss; no direct D640 coefficient transfer. Official Engram issue #9 (S38) is an unanswered user question about the 5x/no-decay rationale, so S31's optimizer setting is confirmed but its mechanism is not. Sources total 38.


## Pass 8 additions
QAT transition scheduling (S39) reports that latent-weight LR poorly controls quantized effective step changes in its tested conventional networks; a future D640 QAT check should measure quantized transitions/endpoints rather than assume LR decay smooths them. This is not evidence for adopting the paper's method in D640. Official Transformers DeepSeek docs (S40) expose router logits for utilization inspection while bias-balanced models may return no aux loss. DeepSpeed issue #8768 (S41) reports gate normalization differences change MoE output and expert gradients, so preserve exact gate semantics across comparisons and checkpoint processing. LoopLM (S42) adds a recent recipe (warmup, quality mid-training, exit-gate regularization) and a dense-to-loop method, but remains preprint and not D640-recurrent evidence. The immediate cooldown resume and existing post-coherence KD ranks remain unchanged; no live run/GPU touched. Unique sources: 42.


## Pass 9 additions
The community recurrent-depth index (S43) exposes a broad (~160-paper) discovery set, with a caveat that entries may contain errors and are not evidence. Loopie v3 (S45–S46) is a new post-coherence MoE-loop candidate: layer-loop, two recurrent applications, measured same optimizer-step time against a Qwen3-like 30B-A3B baseline, and reported advantage emerges after ~600B tokens. It reinforces matched measured throughput/token budgets and is not a checkpoint-only adaptation for D640. Loopie-linked Megatron/Transformers/vLLM forks show low adoption and no verified Loopie-specific paths yet; HF artifacts referenced in v3 were inaccessible anonymously (401), repo root returned 404, and no real user report was found. Tying-the-Loop repo S44 is Apache-2.0 but small/low adoption. Do not promote either to a D640 recipe. Sources: 49 opened unique pages, one logged 403 excluded; still far from saturation and M1/M2/integration.


## Pass 10 additions
Tying-the-Loop implementation (S51) shows how an implementation can tie expert weights while keeping routers independent, plus the optimizer partition and expert-gradient plumbing needed for grouped 3D tensors. Its LR/weight-decay settings are implementation-specific and not a D640 prescription. The IQuestLab team listing (S50) did not expose Loopie in the inspected rows; anonymous artifact access and independent user reports remain unresolved. No ranking or live-run recommendation changes. Sources S50-S51 saved; cumulative 51 opened pages plus one inaccessible logged URL. Research remains unsaturated; final three search rounds, M1/M2 and integration are pending.


## Pass 11 additions
LoopLM repository and paper (S52/S54) provide an executable dense-loop reimplementation and report that an initial eight-step Ouro stage had loss spikes/gradient oscillations before reducing to four steps. A Reddit first-person B200 profile (S53) reports shared weights did not prevent repeated HBM reads for the full Huginn teaching implementation. These reinforce measuring target-hardware throughput/memory and stability in post-coherence architecture experiments; they do not justify D640 mid-run changes. Cumulative 54 opened pages plus one inaccessible URL. Unsaturated; final search rounds, M1/M2, integration remain pending.


## Pass 12 additions
Three additional pages add post-coherence inference-only options: a Megatron Dory support request (S55), FlashLoop's MIT no-retraining inference framework (S56), and vLLM Dory serving tracker reports (S57). FlashLoop's performance claims and Dory speed/quality reports need independent verification on the target checkpoint/hardware; none changes D640 training or post-train rankings. Cumulative 57 opened pages plus one inaccessible URL. Research unsaturated; final search rounds, M1/M2 and integration remain pending.


## Pass 13 additions
Engram's official repo (S58) is an illustrative demo rather than a full production trainer; DeepEP and vLLM sources (S59-S60) show runtime correctness, lookup-latency, memory-placement and distributed-storage complexity. A small synthetic portability report (S61) finds direct table transfer ineffective without recipient tuning and adapter results wording-sensitive, but is weak self-report evidence. No D640 ranking change. Cumulative 61 opened pages plus one inaccessible URL; unsaturated, M1/M2 and integration pending.


## Pass 14 additions
An independent repository-hosted Engram replication report (S62) claims 22–30% heldout-text perplexity improvements but no downstream change across three benchmarks for 0.5B–4B Qwen variants, including one joint fine-tune. Its limits (self-reported, small scale, narrow benchmarks, unmatched architecture) prevent direct transfer, but it changes the evaluation recommendation: judge D640 with task/capability holdouts and contamination/repetition checks, not BPB alone. Official issue #21 (S63) leaves the Engram table-vocabulary ×5 rationale unanswered; distinct from the LR multiplier. Lngram (S64-S65) is a low-adoption latent-memory alternative with implementation complexity, post-coherence only. No live-run modifications. Cumulative 64 opened pages plus one inaccessible URL.


## Pass 15 additions
Post-training evidence keeps the baseline ranking but sharpens its gate: retain teacher-text CE + top-32 token KD, require teacher-output completeness/faithfulness screening and fixed capability holdouts, and treat on-policy GKD as a higher-cost comparison for later. TRL GKD addresses student/teacher distribution mismatch; a medical-report study found faithfulness-filtered outputs performed better than larger unfiltered data, though domain differs. LoopOPD/D-LoopOPD (S66) uses terminal recurrent depth to distill into intermediate loop rollouts, but remains architecture-specific and awaiting code release; defer to post-coherence. No trainer change/live-run edit.


## Pass 16 additions
S70 adds primary WSD evidence that cooldown shape and AdamW settings matter in studied transformers, reinforcing measurement and avoiding casual parameter transplantation; it does not change the D640 resume ranking. S71 reports better post-SFT adaptability for WSO in 1B/8B models, but this is a different pretraining policy and scale/architecture, not grounds to alter an active D640 WSD run. It reinforces evaluation on downstream capabilities rather than pretraining loss alone. No new checkpoint-averaging/QAT candidate changed the defer decision. Two new opened pages; cumulative 71 unique URLs including one 403 (70 opened). Unsaturated; final search rounds 0/3 and M1/M2/integration pending.

## Runner correction (pass 16 audit)
The earlier note below naming `launch_d640.sh` was inaccurate: the checked-in entrypoint is `run_d640.sh` (commented deployment location: `/srv/wrx-windows/T/Tensor64/b-913l8-retro/run_d640.sh`). Its supported runner-level options are `--d640-trainer`, `--d640-seq-len`, `--d640-grad-accum`, `--d640-perf-coalesce`, and side-effect-free `--d640-print-config`. Repository config-print and CPU perf self-test pass as logged in the implementation note; that verifies this repo copy only, not the remote WRX80 deployment or live launch acceptance. Correct invocation pattern after syncing the reviewed script is `run_d640.sh --d640-trainer train_t64cs_d640_perf.py --d640-seq-len 512 --d640-grad-accum 16 --d640-perf-coalesce 1`; use only at/after the approved step and after tensor64-lead confirms/syncs the remote entrypoint. Do not claim the previous mail's `launch_d640.sh` basename was verified. No live run was started.

Next-difficulty: 4.0 — continue source saturation across topic checklist; verify current runner deployment and integration route before final handoff.


## Pass 17 additions
Curriculum research reinforces co-designing data order and cooldown: S72's dense-model quality curriculum loses advantage under decaying LR unless decay is moderated or checkpoints averaged; S74 reports task-specific WSD gains when target data is ordered late. D640 has no demonstrated quality ordering, and recurrent/MoE checkpoint averaging remains unsafe without alignment evidence, so the active single-run rank does not change. New post-coherence candidate: DRMoET (S73-S76) reweights loss toward vulnerable/high-loss experts for routing robustness, with from-scratch FLAME-MoE results and public MIT research code. But its stack is Megatron/CUDA-specific, early/low-adoption, and not integrated with D640's recurrent core/Engram; reserve for a measured coherent-checkpoint retraining study. Five new pages; 76 unique URLs incl. one inaccessible = 75 opened. Unsaturated; final rounds 0/3, M1/M2/integration pending.

Next-difficulty: 4.0 — continue topic-specific source saturation; prioritize independent DRMoET replication/user evidence, Engram/router training issues, and matched recurrent-MoE checkpoint handling.


## Pass 18 additions and critical correction
S03 v2, S77 and S78 document router robustness/dynamics under distribution shifts and non-stationary data in other MoE architectures; S77's integral feedback controller is a future measured comparator only. D640 needs valid per-expert telemetry before balancing changes. Official issue #20 (S81) gives a user-reported Engram case where lower training loss did not consistently yield downstream gains; alongside S62, keep frozen capability holdouts, not BPB alone. Router-ensemble S82 is small image/tabular work; no transfer or checkpoint-soup inference.

Flag accounting correction: prior `seq_len=512, batch_size=16, grad_accum=32, coalesce=1` claim of 131,072 tokens/update was wrong. The trainer computes `batch_size * seq_len * grad_accum`; coalesce=1 is identity. That combination is 262,144 tokens/update. Correct unchanged-token configuration is `run_d640.sh --d640-trainer train_t64cs_d640_perf.py --d640-seq-len 512 --d640-grad-accum 16 --d640-perf-coalesce 1` = 16×512×16 = 131,072 tokens/update and 8,192 tokens/forward. Runner config preflight is improved to report raw/effective batch and token counts; checks return the exact corrected values. Runner checks: bash syntax passed; default preflight shows 16×256×32=131072; corrected seq512 preflight shows effective batch16, accumulation16, 8192 forward tokens and 131072/update; wrapper default coalesce2 is reflected accurately; invalid non-divisible accumulation is rejected; CPU perf self-test passed (3 steps, exact sampling/checkpoint roundtrip, max loss/parameter abs 0.0003143/0.0023941 <0.01). Earlier FYI to tensor64-lead has been corrected. This remains conditional on remote script sync and current live-run confirmation; no restart performed.

Pass18: six new pages; 82 unique URLs including one inaccessible = 81 opened unique pages. Beads now shows `t-train.27` open P1 (state differs from prior turn). Saturation/final rounds/M1-review/M2/integration remain incomplete.

Next-difficulty: 4.0 — source saturation and milestone integration remain; exact live WRX80 state and writer-safe research review routing still need verification.


## M1 milestone (2026-11-16)
Queued unchanged Extra High brief at `/Volumes/NVM/AI_Agent_Runtime/web-runs/queue/t64/66-t64-recipe-next-draft.md` (SHA-256 matches repo brief); added Beads comment on `t-train.27` and FYI to tensor64-lead with source totals, topic table, top findings and no-reply-needed. M1 is fired, not reviewed; no M1 output/reply has been integrated. Continue research; M2 and final integration remain pending.


## Pass 19 — MoE post-training preservation and recurrent SFT candidates
- Six primary/first-person pages opened and saved as S83-S88; five-query round logged. Corpus now has 88 distinct URL rows, including one inaccessible page (87 opened unique pages); 47 search rounds logged.
- S83 proposes gated always-active condenser experts to preserve rare expert information during MoE SFT, but changes architecture and is only author-reported evidence; (c) post-coherence comparator, not a live D640 knob.
- S84 under-review protein-MoE results show auxiliary balancing can hurt convergence in a non-language domain; reinforces measurement before changing router losses, does not transfer directly.
- S85 first-person MoE report says DPO reduced scores and they discarded that checkpoint; weak, anecdotal corroboration for gated post-train evaluation.
- S86/S87 add released recurrent SFT code and a contemporary recurrent decoder lead; neither establishes drop-in Tensor64 applicability. S88 reinforces router/expert compatibility checks for any future expert edit/merge; not evidence for checkpoint averaging.
- Ranking unchanged: (a) seq512 at an approved cooldown resume remains the ready single-run option, only after checking deployed runner/live state; (b) existing teacher-text CE + top-32 KD remains post-coherence baseline; (c) these new architecture-changing MoE-SFT/merging concepts stay experimental. No live D640 action.

## Pass 20 — restart schedules and router/expert LR evidence
- Opened/saved S89-S93 and logged five distinct query families. Corpus now contains 93 unique URL rows including one inaccessible (92 opened unique pages); 48 search rounds logged.
- S92 finds LR rewarming increases target adaptation but worsens source retention in dense 410M CPT; it supports a multi-domain holdout gate rather than a D640 LR restart recommendation. S03 is large-MoE CPT evidence with different results, underlining regime dependence rather than an actionable universal schedule.
- S90-S91 show z-loss/auxiliary-loss coefficients in small/from-scratch MoE recipes, not late-stage D640 ablations; no coefficient transfer justified. S89/S93 are architecture/domain-changing continual-learning adaptations and stay post-coherence only.
- Ranked options unchanged: (a) seq512 only at approved cooldown resume, checking deployed code/live state; do not rewarm or alter router/Engram LR without telemetry-backed reason. Existing teacher-text CE + top-32 KD remains (b) baseline after coherence.

## Pass 21 — data/LR coupling, cooldown-state and score volatility
- Four new primary pages opened/saved as S94-S97; five distinct queries logged. Corpus now has 97 unique URL rows, one inaccessible (96 opened unique); 49 search rounds logged. A shell attempt to retrieve the first primary PDF returned 403; the web reader supplied the relied-on passages, saved verbatim.
- S94 is conclusion-changing: mid-training study reports the preferred data schedule reverses with LR schedule; therefore any future D640 data annealing decision must be co-designed with its WSD cooldown, not treated as an independent data knob. Still no direct D640 recipe recommendation.
- S95 adds checkpoint-score volatility and reports averaging/ensembling stabilizes downstream outcomes; this strengthens multi-run/capability validation but not raw averaging across recurrent/MoE/Engram/QAT weights. S96 supports exact same-schedule/optimizer-state and disjoint cooldown-data provenance audits. S97's replay+rewarm results remain different regime.

## Pass 22 — merging pipelines and post-training capability retention
- Opened/saved four new URLs as S98-S99 and S101-S102; reopened S36 at its existing URL; five searches logged. Corpus has 101 distinct URL rows including one inaccessible (100 opened unique pages); 50 search rounds logged.
- S99 provides an actual large-scale MoE stage pipeline with midtrain checkpoint averaging, curated SFT annealing, DPO router-loss changes, and multi-teacher OPD; it uses independently trained variants and AMD's large system, so it cannot override the single-run constraint.
- S101 indicates the final pretraining data window can change later preference/RL response despite similar post-SFT checks. S102 recommends measuring sample-wise forgetting/backward transfer and reports merges do not reliably prevent forgetting. Strengthens fixed holdout/paired-item gating before KD/SFT.
- S98 is a useful later merge/router-training tool for compatible separate fine-tunes, not recurrent checkpoint soup. S36 (reopened) is inference-time loop adaptation and explicitly cautions naive loops regress; keep as post-coherence-only.

## Pass 23 — teacher KD and retention-aware post-training
- Four new URLs saved as S103-S106; existing official TRL distillation docs reopened and updated in S68. Five query families logged. Corpus now has 105 unique URL rows including one inaccessible (104 opened unique pages); 51 search rounds.
- S103 suggests generic-data replay can improve target adaptation, but conditions include tiny controlled models or specific 8B tasks; no D640 pretraining intervention. S104 supports sequential retention tests, not just immediate posttrain metrics.
- S105 On-Policy Replay offers a reward-filtered, teacher-free post-SFT retention mechanism; promising only if reliable task rewards and historical prompts exist. S106's GKD options are available upstream, but API compatibility/stability, vocabulary and GPU cost remain constraints. Existing D640 offline CE+top-32 KD remains the safer post-coherence baseline.

## Pass 24 — Engram optimizer rationale and update paths
- Four new pages saved as S107-S110; re-opened official Engram issue #9 and updated S38 (no maintainer rationale; its one linked commit is unrelated). Five searches logged. Corpus now has 109 distinct URL rows, one inaccessible (108 opened unique); 52 search rounds.
- S107/S108 add post-coherence Engram-memory factual-edit approaches, but tests show shared n-gram collision, paraphrase and out-of-age issues; use generation-based tests and unrelated-fact controls. S110 is only an 8-case anecdote.
- S109's iso-parameter collision-free table does not consistently improve loss and reports hot/cold routing-gate phase changes; reinforces monitoring hit-rate strata, but no D640 late-stage change. Engram's 5x LR/zero-decay rationale remains officially unanswered; do not infer a safe LR change.


## Pass 25 — conditional-memory architecture alternatives
- Opened/saved S111-S115 and S117-S119; reopened/updated S66. Eight new unique URLs across papers, repositories, reproduction notes and a curated taxonomy; eight search queries logged. Cumulative 117 distinct URL rows, one inaccessible (116 opened), 53 search rounds.
- Memory Grafting is a post-coherence comparator: its paper reports matched-budget gains, but a small external reproduction did not beat matched Engram. It additionally needs offline teacher-derived banks and compatible recipient layers, so no current D640 patch.
- Lngram v2 reports VLM scaling with independent memory dimensions/routes; Lngram code notes multi-table convergence difficulty. Treat as architecture-level (c) experiment, not late-run recipe.
- EngramEdit / Mnemosyne reports suggest post-coherence fact-edit evaluation should separately measure held-out paraphrases, multi-hop reasoning, locality and sequential edits. No change to top ready item.
- Coverage remains incomplete: topics unsaturated; final rounds 0/3; M1 review/output pending; M2 and integration pending.


## Pass 26 — looped-MoE stability and recurrence evidence
- Opened/saved S120-S127 and refreshed existing S20/S22/S42; 14-query round logged. Cumulative 125 distinct URL rows, one inaccessible (124 opened), 54 search rounds.
- LOOM adds the strongest new post-coherence candidate: residual scaling + input reinjection address recurrent-state drift; per-loop routers + looping residual address expert-selection collapse. Evidence spans 100M–1.7B and is not independently reproduced here. No mid-run D640 change.
- The joint scaling-law paper says optimal recurrence depends on MoE sparsity; the broad survey warns that loop gate collapse may be invisible in LM loss and that residual-scaling rules are architecture-dependent.
- Add post-coherence instrumentation before any loop-depth/router experiment: recurrent hidden-state norm, inter-loop expert overlap, per-loop loss/exit distribution, matched optimizer updates/FLOPs, and realized latency. New community reports are anecdotal and show latency/observability concerns.
- Topics unsaturated; final rounds 0/3; M1 review pending; M2 and integration pending.


Pass 27 update: official xLLM-Loop, TaH2 and RLT package evidence added. A recent preprint's matched-parameter/FLOP comparisons further support not retrofitting recurrence into D640 without matched controls; no rank change or live action. Current source corpus: 131 unique URLs (130 opened, one inaccessible). Saturation, final Web rounds, M2 and integration remain open.


Pass 28 update: post-coherence gates now include safety across loop depths, whether recurrence uses hidden state versus input injection, depth generalization, and measured serving speed with quality guardrails. No live D640 change; resume candidate unchanged. Corpus: 137 unique URLs (135 opened, two inaccessible). Saturation, final rounds, M2 and integration remain open.


Pass 29 update: further separated recurrence from addressable-memory editability; Engram should be assessed for propagation/locality separately from recurrence and LM loss. Novel shared-KV loop designs remain post-coherence architecture experiments. No live D640 change. Corpus: 142 unique URLs (138 opened, four inaccessible). Saturation, final rounds, Web milestones and integration remain open.


Pass 30 update: implementation searches found no opened source demonstrating the combined recurrent-core + MoE + Engram configuration at D640-like scale. Keep that combination as an explicit evidence gap; evaluate component effects independently before integration. Corpus: 146 unique URL rows (141 opened, five inaccessible). Saturation, final rounds, M2 and integration remain incomplete.


Pass 31 update: public tiny-scale checkpoint artifacts isolate depth curriculum order, but do not alter the D640 schedule recommendation. Newly opened corpus reaches 150 unique URLs (145 opened, five inaccessible). Topic saturation, final Web rounds, M1 review, M2 and integration remain incomplete.


## Pass 32-33 additions
- Pass 32 logged Engram/intersection searches and saved S149-S151 (survey corpus map, controlled negative/qualified study, speculative user discussion); no direct Engram+looped-MoE proof.
- Pass 33 saved S152-S157. LoopMoE and Sparse Layers report positive matched-budget recurrent-MoE results in other models; MoRE is adjacent expert sharing, while the scaling-law source is abstract-level pending method/reproduction validation. The code repos are exploratory; license, release and user-report depth remain open.
- Corpus through pass 33: 159 unique source URLs, 154 opened, five inaccessible; SEARCHES.tsv has 61 logged rounds. Final ≥5-query rounds 0/3; no topic saturated.
- Ranked live action and CPU smoke are unchanged: seq512 at next approved cooldown resume, preserving 131,072 tokens/update with grad-accum 16 and perf-coalesce 1. No live run/GPU touched. M1 result/review pending; M2 and integration bead/mail remain outstanding.


## Pass 34 additions
- S158 full text + PDF saved locally. LoopLM reports exit-gate collapse can be invisible to LM loss and mitigates it with warmup/KL; dense-to-loop conversion uses original-embedding injection and smoothed per-loop loss. D640 architecture is fixed two-loop with no learned exit gate, so these do not apply as a live change.
- S159-S162 establish small code/community leads only (MoRE Apache-2.0, 5 commits/1 star and Transformers 5.1.0 patching; small port 4 commits/6 stars; speculative Dory thread; 235-paper index). No user-verified D640-like integration.
- Corpus: 164 unique URLs, 159 opened, five inaccessible; 62 logged search rounds. No final-round saturation evidence. M1 review/result, M2 and integration still open.


## Pass 35 additions
- S163's ELR supports late mixed-depth continuation without optimizer/LR restart and reports 11.7% faster updates from route replay in 30B-A3B. It requires elastic loop support, a different architecture and route-quality validation; D640 remains fixed two-loop, so c-stage only.
- ARLoop source S164 supports continuous LR across data-mixture stages but is architectural, not evidence for D640 schedule changes. Small curriculum report S165 and data-limited BabyLM S166 do not transfer to D640.
- Corpus now 168 URLs (163 opened, five inaccessible), 63 search rounds. Topics unsaturated; final rounds 0/3.


## Pass 36 additions
- Dory primary paper S167 shows late k=1..4 continuation retaining optimizer state, mixed-depth SFT and difficulty-aware RLVR (Terminal-Bench 14.0%→21.4% in one ablation); its nGPT 4B architecture is materially unlike D640.
- S169 is a preliminary non-peer-reviewed independent evaluation alleging no-CoT capability growth and CoT obfuscation under recurrent monitor-trained RL; require depth-wise safety/monitorability checks for post-coherence, not a blanket conclusion.
- Corpus 173 unique URLs (168 opened, five inaccessible), 64 search rounds; no saturation or final rounds. No change to the ready resume action.


## Pass 37 update — on-policy self-distillation
- (b) Keep current teacher-text CE + top-32 token KD as the simplest existing baseline. Add LoopOPD/D-LoopOPD and LoOPSD as post-coherence alternatives: the former gives intermediate loops terminal-loop teacher scores on student rollouts and periodically refreshes teacher; the latter searches repeated layer execution paths, then distills their predictions. Their reported gains are preprint/model/task specific; neither is ready for D640 without code, architecture mapping, compute-matched validation, and fixed capability holdouts.
- TRL SDFT is an upstream general implementation to evaluate before building bespoke demonstration-conditioned self-distillation: student samples from plain prompts and the same model teacher scores with privileged demonstrations; top-k-logit objective fits the shape of Tensor64's existing KD concept. It is in experimental docs and recurrent compatibility is not established.
- MELT is c-only: two-phase chunk transition and attention-aligned distillation accompany shared recurrent KV/cache architecture. Not a safe training flag or resume setting for current D640.
- Sources: S172-S176 and full primary HTML/PDFs in `sources/`. These findings do not alter ready (a) seq512 cooldown/resume action. Corpus totals: 178 unique URL rows, 173 opened, five inaccessible; 65 search rounds. Saturation and final Web/M2/integration gates remain open.


## Pass 38 update — implementation state
- LoopOPD author project page gives author-reported results (e.g. Ouro-2.6B AIME Avg@16 62.08%→71.67%) but marks code and models “Coming soon”; not actionable until artifacts are released and independently validated.
- TRL's SDFT experimental trainer/config is confirmed landed by a maintainer response and linked runnable example (S178). This makes it a credible upstream component to smoke-test after coherence; it is not recurrent/Engram compatibility evidence and does not displace current top-KD path.
- No changes to the resume/cooldown selection or live run. Corpus 180 rows (175 opened, five inaccessible), 66 search rounds; saturation remains unmet.


## Pass 39 update — averaging and memory-table quality gates
- Checkpoint integration remains (c)/deferred for live D640. EMNLP Findings evidence reports neighboring-checkpoint averaging can stabilize downstream metrics; WSM treats checkpoint merging as an alternative decay schedule. Neither verifies recurrent/MoE/Engram/QAT merge validity, expert permutation/alignment, optimizer state or final downstream gains. Cheapest safe check after coherence: snapshot a small set of same-run checkpoints, verify layer/expert/table identity and quantization metadata, compare heldout metrics of each plus a candidate average; do not replace production weights without review.
- Final-window training material may affect later safety/post-training despite near-identical SFT behavior. Preserve window provenance and include post-alignment safety/capability comparisons.
- Engram row-only editing anecdote is not a D640 recipe, but is useful negative control design: table-off/base, paraphrases not covered by exact n-grams, multifact recall, neutral-text KL, hit coverage, and expert routing variation. Reported 0.841 exact answer vs 0.005 base in a fictional single-model setup coexists with 0.0131 mean neutral-text KL and weak two-fact composition; no independent reproduction or baseline comparison.
- New sources S179-S183, full paper artifacts in `sources/`. Top ready action unchanged. Totals 185 URL rows (180 opened, five inaccessible), 67 searches.


## Pass 40 update — router diagnostic, not router retuning
- Add a post-coherence/low-cost offline diagnostic: on heldout hard tokens, freeze experts and evaluate selected top-k route vs sampled equal-compute alternatives by target-token likelihood; log whether benefit is concentrated by recurrent visit and preserve base route/control. A recent multi-family MoE preprint reports meaningful route misallocation on fragile reasoning tokens and router-only reasoning shifts, but does not validate D640 recurrence or Engram. This is an evaluation experiment, not an optimizer/auxiliary-loss adjustment.
- Data-shift controller and load-stability precedents were reopened (S04/S78); they cannot safely justify a new D640 router choice without matched on-run telemetry and a data shift. DeepSeek Engram 5x-LR result is also only from-scratch. No rank shift, no live run touched.
- New source S184 and full text in `sources/`; total 186 URLs (181 opened, five inaccessible), 68 query rounds.


## Pass 41 update — sequence curriculum and resume flags rechecked
- Sequence-length evidence: long-context adaptation benefits from a mix of long sources and good short context, and DCLM's 2K→8K program used 120B tokens/four variable-length cycles/RoPE adaptation. Those are not direct evidence for D640. For D640 keep the exact local 256–511 heldout CE gap as rationale to try 512 at the next authorized cooldown; keep total/update tokens constant and compare matched heldout per-position loss, expert drop, and latency.
- Launcher shell syntax and no-side-effect config flags pass as above; exactly reproduced primary command `run_d640.sh --d640-trainer train_t64cs_d640_perf.py --d640-seq-len 512 --d640-grad-accum 16 --d640-perf-coalesce 1`, token arithmetic 131,072/update and 8,192/forward. This is not remote sync/live authorization; don't run it until lead confirms and at approved checkpoint/cooldown.
- New sources S185-S186; corpus 188 rows (183 opened, five inaccessible), 69 search rounds.


## Pass 42 update
- Future teacher-data gate: measure completion/correctness and termination/clipping, assess learner-generated-state coverage if trying on-policy KD, and include retention holdouts. These are research-backed candidate safeguards, not a tested D640 change. Current CE + top-32 KD remains post-coherence only.
- No live run, GPU, or external spend touched. Topic saturation, final search rounds, M1/M2 review and integration remain open.


## Pass 43 update
- Resume operational gate: preserve and verify model, optimizer, scheduler, progress, data position and RNG as supported; validate post-resume finite behavior and metrics rather than assuming bitwise identity across changed runtime/kernel state. No evidence justifies live schedule or data change.


## Pass 44 update
- Add global- vs micro-batch router-balance scope to post-coherence matched ablations; late scope changes can shift convergence and are not a live D640 change. Recurrence-depth schedule results concern model conversion, not this fixed-depth run.


## Pass 45 update
- Post-coherence Engram work should evaluate conditional adaptation and low-bit precision only with matched table-on baseline, strict complete-answer transfer, locality/interference, OOD KL/retention and D640-native table/QAT implementation checks. No same-run action follows.


## Pass 46 update
- Engram Adapter remains research-only absent released implementation or independent reproduction. Reported small memory-transfer experiments are wording-sensitive. This strengthens the c-stage held-out paraphrase and strict-answer gates; no same-run change.


## Pass 47 update
- Averaging is not justified during the low-LR cooldown; reported benefit decays as parameter diversity falls. Any post-coherence test should quantify diversity and compare an average against the selected raw checkpoint, with quantized recurrent/MoE/Engram validation.


## Pass 55 update
S249–S252 add direct looped-MoE recipe, recurrence collapse observability, elastic-depth route replay and cross-loop OPD evidence. They do not displace the safe seq512 cooldown as (a) top-ready: all require loop-aware architecture or unverified D640 telemetry. S250 specifically supports direct measurement of recurrence/exit behavior rather than relying on aggregate LM loss; first confirm D640 exposes a comparable diagnostic. S251's 11.7% update-time reduction is compute-only evidence in its setup, not a claimed D640 quality gain. S252 code is not yet released.

Updated totals: 252 unique source URLs (245 opened, seven inaccessible), 84 logged search rounds. Search round 84 surfaced material new c-stage/diagnostic evidence, so it is not one of the final saturation rounds. Two consecutive no-conclusion-changing topic passes, three final ≥5-query rounds, M1/M2 Web review, and integration are still required.


## Pass 56 update
S253 distinguishes MoE RL rollout-route replay from S251 recurrent cross-loop route reuse; neither is applicable to the current D640 single-run cooldown. S23/S25 reinforce that loop-count performance must separate reasoning and knowledge and compare matched compute, and that validation loss can conceal recurrence undertraining. No new safe (a) change; exact seq512 cooldown remains highest readiness.

Updated totals: 253 unique source URLs (246 opened, seven inaccessible), 85 logged search rounds. No final search saturation; M1/M2/integration remain open.


## Pass 57 update
Official implementation and first-person negative evidence do not create a new D640-ready change. S254 route replay is architecture-specific and separate from recurrence loop reuse; S257 notes incompatible optimizer layout requires optimizer reinitialization. Therefore preserve current checkpoint/optimizer structure, keeping seq512 with coalesce1 as top-ready. LoopLM data/LR stages and results are not portable to this run.

Updated totals: 257 unique URLs (250 opened; seven inaccessible), 86 logged search rounds. Query saturation and M1/M2/integration remain open.


Milestone clarification: M1 was already fired and queued on 2026-11-16 (see the M1 milestone block between passes 18 and 19; Beads t-train.27 comment); no duplicate draft was queued. Web output/review remains pending.


## Pass 58 update
S258–S261 refine the posttraining guardrails but do not displace the existing D640 teacher-text CE + top-32 KD path: teacher/student overlap is a preflight for choosing an OPD variant, and teacher text must be audited for correctness and evidence faithfulness. Dataset regime and teacher strength matter. No new (a) launch change.

Updated totals: 261 unique URLs (254 opened; seven inaccessible), 87 logged search rounds. Search is not saturated; M1 output/review, M2 and integration remain outstanding.


## Pass 59 update
S262–S263 newly clarify that QAT should be planned jointly with LR schedule and can change optimizer preference; neither justifies switching the live FP D640 checkpoint to QAT or changing optimizer state at cooldown. S264 shows a supported external QAT workflow but only Llama3-specific results. S265's MoE streaming mode is family-gated and trades memory for I/O/time and different numerical bases, so not a D640 candidate. No rank change: the only ready (a) action remains the seq512/coalesce1 same-token cooldown resume; post-coherence QAT would require a separate deliberate schedule and parity/quality check.

Pass 59 sources: 265 unique URLs, 258 opened, seven inaccessible; 88 search rounds. New evidence found, so final saturation rounds have not started. M1 result/review, M2 and integration remain pending.


## Pass 60 update
ExpertQuant and two-bit n-gram compression add deployment-only (c) options: router top-k/rank matching is a likely PTQ gate, and conditional-table compression should be assessed by retrieval KL/contextual access rather than training loss. Neither is a safe live-run change. Soup literature is mixed; candidate checkpoints must be aligned, preserve capability-specific evals, and account for optimizer-state absence and merge cost. No rank change; total corpus 271 URLs, 264 opened, seven inaccessible, 89 search rounds; saturation and Web milestones remain open.


## Pass 61 update
vLLM documents FP8/MXFP4 Engram serving, but only for DeepSeek V4.1 and Qwen4Exp-family metadata/kernels. MoE PTQ candidates now include ExpertQuant/EAQuant/VSRAQ/ProQuant/MoEQuant; their common adoption gate is router rank/top-k parity plus representative expert calibration, while ProQuant cautions against direct router fine-tuning and calibration-only overfit. These are deployment-only post-coherence options. No live run or GPU touched. Totals: 279 URLs, 272 opened, seven inaccessible, 90 query rounds; saturation/M1 review/M2/integration remain open.


## Pass 62 update
GateRQ now ranks among post-coherence inference candidates for D640's Engram: compare gate-conditioned precision against FP8/2-bit baselines on heldout long-tail retrieval, model KL and throughput, and validate the actual table-kernel path. It does not justify changing current Engram weights/optimizer. MoE PTQ should preserve router/high-value top-k behavior and use task-matched calibration; available EAQuant/ModelOpt paths are promising but D640-specific support is unverified. Current only ready action remains the seq512/coalesce1 cooldown resume. Corpus: 287 URLs, 280 opened, seven inaccessible, 91 rounds; incomplete.


## Pass 63 update
GateRQ is an author vLLM 0.30 patch native only for DeepSeek; its other model result is emulated, so D640 must treat it as a small post-coherence reproduction, not drop-in support. ModelOpt issue reports show expert coverage gaps and MoE export/fold defects can occur; an exact-version, tiny-checkpoint end-to-end format roundtrip is a mandatory cheap gate before any D640 PTQ. No new live-run candidate. Totals: 295 unique URLs, 286 opened, nine inaccessible, 92 rounds; unsaturated and M1/M2/integration incomplete.

## Pass 64 update
MESH (S298) is a new post-coherence optimizer candidate but not a safe live optimizer-state switch; long-context MoE scheduling (S299) is systems-only. CE-guided/counterfactual routing (S303/S187) remain post-coherence experiments. GPTQModel primary docs (S300/S302) confirm calibration routing bypass/override semantics and model-specific limits; require expert coverage, route parity and version-pinned artifact checks. No ranking change: seq512 cooldown remains the sole ready (a) item; no live run/GPU touched.
Totals: 280 unique URLs, 271 opened, nine inaccessible; 305 ledger rows including duplicate URLs; 94 query rounds. Rounds 93–94 found new candidates; M1 review, M2, saturation, and integration remain open.

## Pass 65 update
MoE optimizer shortlist expanded: Sonar-MoE (S308) reports 19–22% lower peak memory but needs exact gradient-clipping equivalence; SkewAdam (S310/S312) tiers state with author-reported results; ExpertMuon-Compass (S311) is Muon-specific; TAOT (S309) is distributed-only. These are post-coherence experiments, not live AdamW resume changes. Seq512 cooldown remains sole ready (a) action.
Code commit: `5d9f8fc2` (`run_d640.sh` only); `bash -n` and exact config preflight passed. Totals: 286 unique URLs, 277 opened, nine inaccessible; 311 ledger rows including duplicates; 95 rounds. New methods surfaced; saturation/M1 review/M2/integration remain open.

## Pass 66 update
SkewAdam is MIT but a small, single-run/shallow-model prototype (S310/S312/S315-S316/S324-S325); Sonar-MoE remains code/user-report unverified and depends on clipping semantics (S308/S318/S322). φ-balancing (S320) and long-tail condenser-expert SFT (S84) are future controlled/post-coherence choices, not live D640 interventions. Router-history evidence is downgraded: predictive history did not translate into a useful route-cache policy in XEC-P0 (S314, S319, S327-S329). Seq512 remains the sole ready (a) action.
Totals: 302 unique URLs, 292 opened, 10 inaccessible; 327 ledger rows including duplicates; 97 rounds. Passes 95–97 surfaced candidates; final saturation rounds/M1 review/M2/integration remain incomplete.

## Pass 67 research update

- New evidence: official ICML 2026 φ-balancing proceedings record (S332) verifies the population-routing/EMA method; still only a post-coherence router-objective experiment because it changes the live objective.
- ExpertCondenser (S84, S333–S335) now has code-path depth: official Apache-2.0 patches target DeepSeek V2, OLMoE and Qwen2-MoE, not D640. It preserves long-tail information via condenser experts, but needs architecture/router changes; rank in (c), not a current D640 SFT patch.
- Engram evaluation caveat strengthened by a public independent replication (S63) and a builder/user thread (S339): PPL gains alone may not transfer; require downstream heldouts, lookup-zeroed inference and lookup hit-rate diagnostics before attributing capability to the table. This is an audit/measurement gate, not a live change.
- Optimizer alternative research remains c-only: the official pretraining benchmark includes reproducible 520M-MoE runs, while its AdEMAMix issue #2 documents a user reproduction mismatch (S330–S331,S336–S338,S340). It raises reproduction-risk awareness, not a reason to replace D640 AdamW.
- No change to highest-ready (a): exact sequence-512 cooldown resume with `--d640-grad-accum 16 --d640-perf-coalesce 1`, after tensor64-lead validates checkpoint, wrapper and live process. No restart or GPU use by this lane.
- Pass 67 adds three 5-query search rounds (99 total rounds recorded); they are not final saturation rounds because they found new implementation details and evaluation/reproduction evidence.

## Pass 68 research update

- (c) TN-gram shares n-gram embeddings via CP factors and reports a modest validation-loss improvement with fewer parameters; current reference implementation adds unoptimized structured work, so it is not a live Engram replacement. Official ACL DSE paper confirms DeepSeek’s 27B results but is not independent D640-scale evidence.
- (c) xLLM-Loop supplies maintained open Apache-2.0 recurrent/Huginn recipes, 49 checkpoints and a distilled-prefill student. The distillation optimizes hidden state and teacher-coda output to accelerate prefill; it does not validate reasoning gains from teacher-text KD or cross-loop OPD and is architecture/toolchain-mismatched.
- (c) Cross-Loop Query Handoff offers replayable CPU diagnostics but its synthetic rescue effect weakens on natural QA; no training intervention or transferable D640 result.
- (b) A NeurIPS 2026 pretraining study finds distillation quality is not monotonic in teacher strength and depends on the LM/KD mix; don't infer a post-training KD coefficient from it.
- One five-query round added new candidates; not a final saturation round. Highest-ready (a) remains exact seq512 cooldown resume; live state validation remains with tensor64-lead.


## Pass 69 research update

- Recurrent loop evidence requires matched optimizer updates separately from matched block passes; the opened 54k-symbolic-task report is not a scaled-LM result.
- MoE token/sequence routing ablations and PyTorch’s dense Llama QAT experience do not justify changing D640 router semantics or QAT timing. ICLR MCDC MoE merging routes across separately fine-tuned experts; it is not checkpoint averaging. Keep averaging deferred until recurrent/MoE/QAT state alignment is explicitly validated.
- Search/source trail: `CURSOR.md` Pass 69; `SEARCHES.tsv` rounds 102–103; `SOURCES.tsv` / `sources/S355.md`–`S358.md`. Reused article/paper pages are not new unique URLs. The pass adds no evidence changing the ranking.
- Incomplete: topic saturation, three final search rounds, M1 review/M2, and integration to tensor64-lead / `t-train.27` remain outstanding.


## Pass 70 research update

- Data-schedule evidence says data mixture and LR decay can reverse relative ranking depending on schedule; do not add an unverified late-data anneal to D640. Router-CPT robustness at larger MoE scales and paper-specific z-loss settings do not justify router/LR/objective changes in this recurrent+Engram model.
- No new unique URLs/candidates in this pass; source revisits S359–S362 are linked to S03/S29/S33/S95. Ranking unchanged: seq512 cooldown is the only ready single-run action.
- Next: measure D640 data exposure, router health and checkpoint/optimizer compatibility from owner-authorized receipts; continue independent source/user-report search before any saturation claim.


## Pass 71 research update

- Router LR is not safely “smaller is better”: MoE-Bench reports reduced router LR hurt load balance during its OLMoE/DeepSeek fine-tuning; this does not transfer to D640 pretraining. Engram replications’ 5x and 50x learning-rate ratios are different, uncontrolled, unquantized setups; do not change D640’s Engram optimizer group.
- Newly opened source S363 and revisits S364–S366; see source notes and search round 105. Rank unchanged.


## Pass 72 research update

- Router LR evidence is contradictory and regime dependent: fine-tuning MoE-Bench sees worse load balance when lowering router LR, whereas an ultra-sparse-MoE self-report sees improvements in some layers but persistent collapse and no validation-loss gain. No transferable D640 setting.
- MoE-Bench is an early Apache-2.0 route-profile tool (16 stars, 0 forks/issues; last push 2026-10-21); one first-person user confirms routing entropy gains with statistically unclear downstream MMLU (+0.3pp on 12 subjects). Consider only as post-coherence metric inspiration, not L_div training intervention.
- New sources S367–S378 and search rounds 106–107; the 3-query follow-up is logged but does not qualify as a ≥5-query final round.


## Pass 73 research update

- Direct loop-scaling evidence now favors full BPTT through fewer loops over truncating gradients at matched compute; two full loops are favored among looped configs when model size is free. Preserve the D640 recurrence gradient path; do not change architecture mid-run.
- For later evaluation, measure per-pass/per-token state or output convergence and exit/router statistics; LM loss alone may hide recurrent gate collapse. A single 135M fixed-point result’s depth savings are a FLOP proxy, not a realized speedup, and it is single-scale/seed. Iso-depth scaling shows recurrence gives sublinear effective-parameter gain.
- Source notes S379–S386, complete primary HTML in `sources/`; search round 108. Top ready action remains seq512 cooldown resume.


## Pass 74 research update

- Official recurrent repos provide usable research references: MIT `Truncate-or-Not` exposes forward/backward loop controls and matched-compute eval; MIT depth-recurrent-convergence publishes per-token diagnostics and experiment logs. Both are low-adoption, recent/small, with zero open issue reports; no independent user/reproduction report found. Neither is a D640 drop-in.
- Recurrent c-stage gates remain full-BPTT vs truncation under matched compute plus per-pass/per-token convergence/exit telemetry; no live edit or GPU run.
- Source notes S387–S390; source URLs and activity/license checks recorded in ledger; search round 109.


Pass 75 — recurrent retrofit and implementation evidence
- Project Newt's archived primary artifact reports seven retrofit training arms across FrogNano-4B/Qwen3.5-0.8B failed compute-matched one-pass LoRA; every arm used <=5% recurrent signal. A 204-config inference-only gain was reproduced by matched-norm noise. This is a reported, low-budget code-task counterexample, not a direct D640-from-scratch result. Source notes S391-S399.
- Implication: keep recurrence changes in post-coherence bucket; any claim requires fixed data, compute-matched one-pass control, per-loop contribution/state diagnostics, and a noise-controlled heldout measure. No rank change to the seq512 cooldown resume.
- New search opens and no-code evidence are in SEARCHES.tsv; corpus currently {len(rows)} access rows / {unique} unique URLs. Saturation, M1 review/M2, final three search rounds, and tensor64-lead integration remain incomplete.


Pass 76 — data/LR schedules, curriculum and replay
- S406's >250-run study includes 2.99B 64-expert MoE continued training: abrupt PT→MT switches cause transient routing-balance spikes, while gradual mix avoids comparable peaks; final-loss preference still reverses with LR, horizon and recipe, and many primary comparisons are single-run. This reinforces “audit and monitor, do not alter active run.”
- S402/S408 place curriculum warmup (reported up to 3.5% sustained gain) in future offline pipeline work; S401/S410 LARE fixed-exposure domain loss reweighting is a promising dense-model post-coherence candidate, not validated for D640. S403/S407/S411 Replay-on-Demand's replay coverage/reference and 2x candidate-scoring costs make it non-ready; S404/S412 show repeat tolerance is scale/data-budget dependent.
- New source notes/PDFs/HTML are under `experiments/g2b_sft_design/retro_run/d640/advanced-training/sources/` (S400–S412). Corpus now has 412 access rows / 375 unique URLs. No live change or rank reversal; M1 review/M2, final search rounds and tensor64-lead integration remain incomplete.


Pass 77 — checkpoint averaging, MoE symmetry and QAT optimizer compatibility
- Independent MoE checkpoints have expert/router permutation symmetries; the NeurIPS 2025 LMC paper aligns experts and hidden units before interpolation. Its repo is low-adoption, unlicensed, and not D640-ready. Thus no raw branch averaging; same-run D640 trajectory still needs checkpoint interpolation/barrier, QAT, routing and capability checks.
- Same-run dense LAWA evidence is conditional on high LR/trajectory connectivity; QAT-specific optimizer paper warns FP rankings do not transfer. These strengthen the “defer weight averaging or optimizer swap” decision.
- Opened/saved source notes S413–S428; corpus has 428 source rows / 387 unique URLs. No live run touched. Saturation, M1 review/M2, final searches and integration remain incomplete.


## Pass 78 — completed coherence curve and generation-evaluation validity

- Re-read TASK.md and CURSOR.md. Corrected a stale local-state claim: the private D640 coherence curve is complete, not pending. It scores six checkpoint rows on heldout200, fixed95 and panel391 BPB plus 95-prompt natural-stop counts. Across the five displayed matched N64 prompts, exact reference-topic mention is 0/5 at every checkpoint; 5B has 0/95 natural stops. This supports “not yet demonstrated coherent,” not a broad population-level capability estimate. The D512 continuation has a different tokenizer and is not a controlled width comparison. Source/local artifact: `/Volumes/NVM/Tensor64-Private/results/b-913l8-retro/D640_COHERENCE_CURVE.md` (status complete; 11,979 bytes; mtime 2026-11-16 local).
- A new five-query round investigated generation-evaluation validity. Opened/saved S429–S434. NIST’s January 2026 draft recommends defining the estimand, reporting uncertainty by source, noting prompt/task variation and using paired tests. NeurIPS work shows sequence likelihood/perplexity is not generally predictive of open-ended answer correctness. HELM motivates scenario/metric breadth and publishing raw generations; benchmark-prompt correlation studies warn that small/clustered or nonrepresentative prompts can shift apparent rankings. Checklist judging may improve consistency, but must be locally validated and is not a substitute for a human-checked capability set.
- This strengthens the current gate: treat BPB as text-distribution fit, natural-stop rate as a coarse behavior signal, and five N64 outputs as illustrative failure samples only. Before claiming coherence, review the full fixed95 generations with a preregistered rubric (on-topic, factual/correct, coherent, format-following), stratify prompt families, use paired checkpoint comparisons and uncertainty intervals, and keep heldout data separated from training. Do not infer a training intervention from this evaluation alone.
- Ranking and live action unchanged: sequence-512 at the approved cooldown remains the sole ready (a) action; no live run/GPU touched. The curve being “complete” closes a data-availability gap but does not satisfy the broader coherence gate, so teacher KD/SFT remains gated.
- Ledger audit: 434 source rows, 393 unique URLs, 113 logged five-query search rounds. This pass adds evidence to evaluation/coherence; no topic saturated. M1 draft was already fired (see milestone below); Web review, M2, final three search rounds and integration remain open.


## Pass 79 — Engram temporal validity and MoE-router transfer boundary

- Re-read TASK.md and CURSOR.md. One five-query round covered Engram optimizer/ablation evidence, router z-loss/auxiliary loss, and MoE continued-pretraining stability. Opened/saved S435–S440.
- Engram primary paper S435 reinforces that gains come from a coupled architecture and long training recipe (12-layer 3B MoE ablations/100B tokens; larger scaling studies), not a direct license to tune its table LR during D640 continuation. Engram-injection study S436 gives a targeted counterexample: low-scale adapters can store facts yet fail to select temporally valid facts under an excluded-age test. For any future memory-specific evaluation, require separate retrieval/retention, update-selection and paraphrase/generalization checks; heldout BPB alone does not test these. It is an adapter/synthetic task and not an Engram-pretraining reproduction.
- MoE router CPT study S437 finds robust distribution-shift continuation under two established balancing regimes in four models (>2B models to 600B tokens), including no-replay cases. This is reassuring for the general idea of continued training but not D640-specific and does not justify changing D640’s existing z-loss/router settings. ICLR 2026 ERC S438 adds a new router/expert coupling objective; classify as (c) architecture/retraining candidate because it changes the objective and lacks D640 validation. The small upcycling schedule comparison S439 reports similar WSD/cosine loss only at 0.1B/8x44M; it cannot decide D640 cooldown shape. TinyEngram tuning report S440 is low-confidence and task-specific.
- Ranking unchanged: seq512 cooldown remains only ready single-run (a) adjustment. Do not tune Engram LR/router LR/z-loss, add ERC, or change schedule mid-run. Preserve telemetry and capability evaluation gates; the completed curve still warns but five prompts alone do not establish population-level coherence.
- Ledger audit: 440 source rows, 397 unique URLs, 114 five-query search rounds. This pass surfaced new direct and adjacent evidence and is not saturation. M1 review, M2, final search rounds and integration remain open.


## Pass 80 — teacher-scored data quality and on-policy distillation boundaries

- Re-read TASK.md and CURSOR.md. Five-query round examined teacher data filtering, teacher/student exposure mismatch and on-policy distillation (OPD); opened/saved S441–S446 and logged the failed PMC read as S447.
- New OPD evidence strengthens the conservative (b) gate, not a change to it. Recent papers report OPD/OPSD sensitivity to teacher choice, local student-prefix distribution mismatch, top-K gradient instability, tokenizer/special-token mismatch, and degradation when a frozen privileged teacher drifts from an evolving student. Some propose top-K local-support matching or a two-stage fresh-student transfer, but these are math/code/task-specific preprints and not directly compatible with D640’s current offline teacher-text CE + top-32 KD. Do not infer method equivalence from top-K naming.
- For the existing posttrain path, retain teacher provenance/heldout scoring and explicit completeness, factuality and refusal checks. ACL evidence supports pseudo-targets/student-generated contexts for exposure-bias control in task-specific NLG; a critic-filtered symbolic-KD study supports human-validated filtering in its domain. Neither provides a generic quality filter validated for D640. Teacher selection should be capability-delta and tokenizer-aware, and the baseline must be judged on heldout capabilities, not teacher imitation score alone.
- Ranking unchanged: (b) remains gated until coherent D640 and teacher text review; (a) seq512 cooldown remains only ready action. No training/live run touched.
- Ledger audit: 447 source rows, 404 unique URLs, 115 logged five-query rounds. New sources change the evaluation checklist but not the ranking; no saturation. M1 review, M2, final 3×5-query rounds and integration remain open.


## Pass 81 — synthetic-data provenance, fidelity and active generation

- Re-read TASK.md and CURSOR.md. Five-query round covered recursive synthetic-data risks, task fidelity and student-guided generation. Opened/saved S449–S453; two Nature primary pages were inaccessible through cookie-auth redirects and logged without relying on their snippets (S448, S454).
- Evidence qualifies rather than reverses the teacher-text KD view: synthetic-only replacement across recursive pretraining generations can drift/collapse, but accumulating synthetic with real data avoids collapse in the tested setup (S449). An EMNLP study finds data quality and semantic diversity mitigate recursive shifts, with dataset/domain-dependent effects (S451). These results are not single-pass D640 SFT and should not be used to reject all teacher-generated text. They strengthen source provenance, quality/coverage checks and retaining real-text anchors/heldouts.
- PbT (S450) shows student-aligned paired data can beat much larger broad teacher-generated corpora on specific NLG benchmarks; active synthetic generation (S452) reports 1.3–2× efficiency on math/logical tasks, but OOD uncertainty scoring can underperform random. This suggests a future data-efficiency canary only for an established post-coherence task gap; neither is a general-pretraining or current-D640 action. A synthetic-data audit survey (S453) supports evaluating trustworthiness as well as downstream score, but is not itself a validated scoring method.
- Ranking unchanged: (b) current teacher-text CE + top-32 KD remains gated until coherent base and reviewed, high-quality targets. Preserve provenance, source-domain mix, completeness/factuality and a real-text anchor; do not assume generic model collapse from one distillation pass. (a) seq512 cooldown remains sole ready option. No live training change.
- Ledger audit: 454 source rows, 411 unique URLs, 116 five-query rounds. New adjacent evidence; no topic saturated. M1 review, M2, final three search rounds and integration pending.


## Pass 82 — recurrent training efficiency and adaptive depth

- Re-read TASK.md and CURSOR.md. One five-query round searched looped-model compute matching, recurrent BPTT/truncation, convergence depth, and adaptive recurrence. Opened/saved S455–S460.
- S456 adds a large, direct matched-compute study (nearly 600 runs, 60M–1B): full BPTT through fewer loops beat truncation at equal compute in their tested grid. S457 independently frames recurrence value via iso-depth scaling and reports that truncation weakened the loop-equivalence coefficient there. These materially reinforce a **future c-stage diagnostic**: measure per-loop state/output deltas or KL and compare trained loop contribution at fixed compute. They do not justify changing D640 loop count/BPTT during the current one-model run; architectures, scales and data differ.
- S455/458 report promising controlled LoopLM/ELR results at 1.4B/4B, while S459 presents adaptive depth via lookahead-supervised post-training. Different recipes/tasks and results need code, user/reproduction and compute-normalized audit; no post-coherence adaptation is ready now. S460 reinforces that answer correctness alone cannot prove recurrence is doing useful iterative work, but its diagnostic transfer is conceptual.
- Update to (c): preserve a simple frozen-checkpoint loop-progress test (per-loop state/output delta/KL + fixed heldout quality and matched inference FLOPs), with competence/correctness and stop behavior reported separately. This tests the live model without modifying it and should precede any loop-count, exit-gate or architecture experiment.
- Ranking unchanged: seq512 cooldown remains sole ready (a) action. Do not change recurrence depth, truncation, or gates in the live run. No GPU/live run touched.
- Ledger audit: 460 source rows, 413 unique URLs, 117 five-query rounds. Recurrent topic advanced, not saturated; M1 review, M2, final 3 rounds and integration remain open.

## Pass 83 — recurrent readout and reproducibility implications
- New result: S461/S462 add a primary recurrent-norm failure mechanism in small looped LMs, but local D640 is terminal-CE-only, so this does not motivate intermediate-loss or norm-penalty intervention. Add per-loop norm/state-delta tracking to the frozen post-coherence diagnostic and keep it distinct from coherence/correctness.
- LoopLM evidence confidence lowered: independent review S466 reports a 4x training-FLOP comparison and single-seed conversion; verify matched compute and uncertainty before promoting its efficacy claims. DeepLoop, Parcae and iso-depth repository code are research artifacts, not transplantable live changes.
- Ranked ready action remains seq512 at approved cooldown, preserving 131,072 effective tokens/update. Launch flags unchanged: `run_d640.sh --d640-trainer train_t64cs_d640_perf.py --d640-seq-len 512 --d640-grad-accum 16 --d640-perf-coalesce 1`; lead checks receipt/checkpoint/runner before use. No run restarted.
- Sources S461–S466 under `sources/`; all seven new search queries in `SEARCHES.tsv`. This pass adds no trainer change or smoke test because no newer intervention was justified. M1 review/M2 and integration still pending.
- Shortlisted recurrent-code issue checks (S467–S469) did not yield independent user reports.


## Pass 84 — sequence curriculum and launch arithmetic verification
- New evidence: Dataset Decomposition is a complex 1B/8k bucketed training pipeline, not a ready D640 512-token switch (S470–S472). ProLong supports mixing short/high-quality data with longer contexts and evaluating after SFT, but its 8B 64K–512K regime is only directional for D640 (S473–S475). A real ProLong reproduction issue reports answer-format/harness failures, so any teacher SFT/KD evaluation must validate exact output format and scorer behavior (S479).
- Top ready (a) remains seq512 only at a lead-approved cooldown; variable-length data curriculum and WSD reshaping are not supported as live edits.
- Verified with `run_d640.sh --d640-print-config`: `--d640-seq-len 512 --d640-grad-accum 16 --d640-perf-coalesce 1` yields 8,192 tokens/forward, 131,072/update. `grad-accum 32` yields 262,144/update, contradicting the previous lead-decision note. Backed up and appended a correction in `SEQ512_SWITCH.md`; no training started.
- S470–S479 and ten queries recorded. Ledger now has 479 source rows / 432 unique URLs / 135 query rows; saturation/M2/integration remain incomplete.

## Pass 90 — final ranked verdicts and integration handoff (M2 pending)

Per the owner's FINALIZE stop instruction, no new research topic was opened. Current decision, based on the local corpus and D640-specific implementation/evaluation artifacts:

1. **Single-run resume/cooldown — ready, conditional on owner-approved resume and WRX80 state verification:** use the already implemented seq512 switch with `--d640-seq-len 512 --d640-grad-accum 16 --d640-perf-coalesce 1`. This is 8,192 tokens/forward and 131,072 tokens/update; accum32 doubles the update to 262,144 tokens. Keep the existing WSD/cooldown and data mixture; do not change z-loss/aux coefficients, router/Engram LR, or checkpoint averaging based on non-transferable literature. Expected benefit is improved 384–511 token coverage; principal risk is activation memory/throughput and expert-drop behavior. Cheapest discriminators are verified deployed binary/run state, VRAM/throughput, finite loss and expert/Engram update telemetry, then fixed 512-window BPB. This is the only ready (a) action; no live training/GPU was touched.
2. **Post-training (b) — gated:** existing teacher-text CE + top-32 token KD is the leading post-coherence option, not a present launch recommendation. First establish coherence on fixed prompts and review-pack generations; validate tokenizer/special-token alignment, teacher provenance, heldout task/capability quality, answer format, forgetting and QAT/export behavior. Cheapest check is existing CPU smoke plus a small paired heldout scoring comparison after a coherent base checkpoint.
3. **Post-coherence (c) — defer:** prioritize diagnostic-only recurrence/state convergence and expert/route telemetry before intervention. Later matched-compute pilots may compare full BPTT/truncation or loop budget, route replay/router variants, Engram LR/clipping/placement, optimizer families, QAT and checkpoint averaging. Risks include architecture/optimizer incompatibility, symmetry/routing shifts and confounded capability changes; require fixed heldout outputs, BPB, per-expert load/near-tie and quantized deployment checks. No numeric D640 gain is established for these candidates.

Evidence gap: the completed local coherence curve is concerning (0/5 exact reference-topic mentions across displayed N64 prompts; 0/95 natural stops at 5B) but too small/aggregate to establish capability or justify KD. Review full fixed95 generations with a preregistered rubric and stratified paired comparisons before claiming coherence. M1 draft was queued but no M1 run/reply was found. The final Pro brief is queued unchanged at `/Volumes/NVM/AI_Agent_Runtime/web-runs/queue/t64/67-t64-recipe-next-final.md`; latest quota status is exhausted (24/10 estimate; reset window begins 2026-11-18 UTC). M2 has **not run**, so no saturation claim is made. Resume by allowing the queued Pro round after quota reset, read its synthesis and incorporate any applicable corrections; do not expand topic scope.

Integration item: `b-75xmk` (label `integrate`, assigned `tensor64-lead`, related to `t-train.27`). Read this RESULT and verify the wrapper/deployed build and active run-state before any approved resume. Corpus ledger at Pass 89: 502 access rows, 452 unique URLs, 160 logged search rows. Saturation evidence: none claimed; the broad research coverage bar remains unfulfilled. Read first: this decision, `SEQ512_SWITCH.md`, `D640_COHERENCE_CURVE.md`, then the queued M2 output when available.

## Pass 91 — resumed finalization state check

At 2026-11-17T02:18Z, the final Pro brief remains queued and unsent; live fleet quota remains exhausted (used 24, estimated limit 10, reset window 2026-11-18T08:00Z–21:23Z). No M2 output exists, so no saturation or final-Web completion is claimed. No new sources/topics opened. Resume action: after quota reset, let the existing queued brief run, read its returned synthesis, fold in applicable corrections here and in the lane result, then finish the integration handoff. Integration bead `b-75xmk` remains assigned to `tensor64-lead`; exact seq512 flags and CPU smoke evidence remain as recorded above. This pass is a quota wait, not completion.

Blocker: fleet ChatGPT Pro quota exhausted; final M2 Web round cannot run now. Resume: after the reported 2026-11-18 UTC reset, recheck `chatgpt-beta-run pro-quota status` and process the already queued final brief; do not create a replacement or open new topics.

Next-difficulty: 4.0 — only final Web synthesis and evidence integration remain; no additional research topic is authorized.


## Pass 92-94 final search rounds and synthesis

**Release and review scope.** Three final search rounds of five queries each were logged in SEARCHES.tsv, opening six new pages and saving source notes S503-S508 (now 508 source records, 175 queries). The ranked decision was stable across those rounds, but evidence about biased top-K KD (S503), seed collapse (S504), data-repeat mismatch (S505), QAT compute allocation (S506), Engram PPL transfer (S507, unreviewed) and offline-KD efficiency (S508) adds checks, not D640-measured gains. The research lane's stricter all-topic rule of two consecutive no-conclusion-changing source passes has **not been independently certified**. The separate M1 Extra High review and M2 final Pro review have not arrived; read-only quota status at 2026-11-17T09:56Z was exhausted, 24 used, 0 remaining, reset no earlier than 2026-11-18T08:00Z. Do not resend the queued brief, call this external review completed, or mark t-train.27 closed.

### Measured D640 evidence; 512 continuation already happened

The lead resumed the single run on WRX80 at step 43924 with sequence 512, raw batch 16, grad_accum 32, perf_coalesce 1, **262,144 tokens/optimizer update**, 8,192 tokens/forward. The older 131,072 claim was an arithmetic error. The run reached step 50000, final.pt, 7,349,993,472 tokens (CHECKPOINT_EVALS_50000.md). Since step 43924, 6,076 updates consumed 1,592,786,944 tokens, exactly 262,144 per step. There is no pending second 512 resume.

Historical step 44200 GPU2: 46,529 tokens/s, 22,943 of 24,576 MiB used (**93.36% VRAM allocation**, 1,633 MiB free), expert drop=0.0021; pre-switch step 43900: 59,044 tokens/s with GPU at 100% utilization and 22,903 MiB VRAM. The sampled -21.20% throughput difference is *not* a matched speed A/B across steps or schedules. No GPU jobs were run by this lane.

CPU P2 DEV: 240 documents, 419 fixed 512-token windows, 214,528 evaluated target tokens. Trained-path QAT CE improved from 3.7598 (step9540) to 3.1704 (step38160) to 2.8099 (step50000). Late-minus-early position CE changed +1.156 +/-0.027 to +0.360 +/-0.022 to **-0.170 +/-0.022 nats**. This is not a causal seq512-only effect because more training and doubled token batch intervene. At final 50k, swapping to an *untrained* same-token router increases CE by +0.952 +/-0.012 nats and is not a valid trained-router comparison. Float CE 2.8144 vs fake-QAT 2.8099 does not prove packed N64 export parity.

The *completed* private D640_COHERENCE_CURVE.md covers D640 **through 5B**, not the latest final 7.35B checkpoint. At 5B, heldout200 BPB=1.6380, fixed95 BPB=2.0503, natural stops=0/95, and five printed N64 question samples show 0/5 exact reference-topic mentions. The five prompts and stop count do not estimate broad competence. D512 comparisons use a different tokenizer, so are not width-isolated. **No post-training launch should precede a final-50k generated fixed95 review and packed N64 comparison.**

### Ranked (a): single-run resume and cooldown

| Rank and status | Expected effect | Risk and cheapest discriminating check | Evidence |
|---|---|---|---|
| 1. Sequence 512 at approved cooldown, **selected and already executed** | Reduce CE at previously unseen positions 384-511 without disrupting recurrent/MoE/Engram/QAT parameter contract. | Activation memory, compilation, drops, and larger real accumulated batch confound causality. Cheap check: heldout 512 positional CE plus final fixed95 correct-answer/stop review and GPU peak/drop receipts. | SEQ512_SWITCH.md; CHECKPOINT_EVALS_38160.md and CHECKPOINT_EVALS_50000.md; S473. |
| 2. Read-only expert/Engram **telemetry audit**, not coefficient changes | Expose starved experts, recurrent loop collapse, table row updates vs saturated cumulative row-touch counters. | Sync/overhead from per-step logging. Cheap check: use existing 100-step per-expert telemetry and a frozen checkpoint with windowed row deltas. | RECIPE.md, RECIPE_ENGRAM.md, RECIPE_MOE.md, S379/S461/S500. |
| 3. **Keep** WSD 4e-4, 15% cooldown, mixed data, full BPTT, aux=.01, Engram LR x5 WD0 and QAT from step 0 | Preserve tested run trajectory; avoid ungrounded mid-run surgery. | Miss possible gains from altered mix/LR. Cheapest check: source exposure and duplicate audit, fixed-domain heldout BPB and exported quantized parity before a new run. | RECIPE.md, EXPOSURE_AUDIT.md, S31/S491/S501/S505. |
| 4. **Reject now** checkpoint soup, router reroute, 5x->1x LR mid-run, aux/z-loss retune, QAT timing reversal | No demonstrated D640 gain; avoids non-equivalent checkpoints and optimizer-state faults. | Opportunity cost. Cheapest check: parameter/permutation, STE and packed export receipt on future isolated branches only. | S32/S88/S413-S428/S496/S500/S506. |

**Selected implementation and exact config-only flags (do not launch the completed training run):**
- Historical deployed: bash experiments/g2b_sft_design/retro_run/d640/run_d640.sh --d640-trainer train_t64cs_d640_perf.py --d640-seq-len 512 --d640-grad-accum 32 --d640-perf-coalesce 1 --d640-print-config ; expects tokens_per_forward=8192, tokens_per_update=262144.
- Future *constant-131072-token* comparative profile (not executed): same command with --d640-grad-accum 16 ; expects tokens_per_forward=8192, tokens_per_update=131072.
- Without --d640-print-config the launcher would actually train, requires lead-held lease and the complete latest.pt optimizer/scheduler checkpoint. **Do not execute it now**.
- Launcher read-only audit found hardcoded step*131072 in its review milestone watcher, stale for the real doubled-update continuation. Requires lead review before any later scheduled review; outside this lane's edit scope.

### Ranked (b): post-training after the coherence gate

| Rank | Expected effect | Risk and cheapest discriminating check | Evidence |
|---|---|---|---|
| 1. Existing **teacher-text CE + top-32 sparse projected-token KD** (selected existing path, not launched) | Improve answer format/stop, instruction following and teacher-aligned responses. | Incomplete/unfaithful teacher answers, cross-tokenizer projection/tail mass, overfit and seed-specific failures. First require final50k fixed95 rubric; then audit teacher provenance, EOS, factual correctness, exact/captured/unprojected/tail masses and matched CE-vs-CE+KD validation. | posttrain/D640_POSTTRAIN.md, posttrain/build_records.py, posttrain/sparse_kd_loss.py, S503/S504/S508. |
| 2. CE-only with same teacher-text records | Isolate contribution of sparse KD while retaining a baseline. | May underperform on instructions. Cheapest check: same data split, seed and learning schedule, matched heldout and task rubric. | test_sparse_kd_loss.py confirms KD off is pure CE; S503. |
| 3. Student-prefix OPD / task-specific synthetic pairs | Reduce test-time exposure mismatch after a coherent base. | Student errors, answer truncation, recursive drift. Cheapest check: small seeded pair canary and complete answer, task and repeat reports, not broad synthetic replacement. | S441-S453, S486, S504-S505. |

Existing posttrain launch **only after approval**: D640_MODE=1 POSTTRAIN_HOST=wrx80 HOST_PROFILE=wrx80-d640 EPOCHS=2 LR=1e-4 KD_WEIGHT=0.5 BATCH=4 MICRO=1 WARMUP=8 HOLDOUT_FRAC=0.05 COMPILE=1 PROFILE=1 bash experiments/g2b_sft_design/posttrain/posttrain.sh with documented D640_CKPT, PT_IN, TEACHER, SUPPLY, LABEL, OUT. Prior CPU smoke processed 19 teacher rows (11 valid, 8 invalid UTF-8), 3,254 aligned KD records, four finite updates; these are functional, **not** an accepted final-50k posttrain improvement.

### Ranked (c): matched experiments after verified coherence

| Rank | Concept and possible effect | Risk / cheapest discrimination | Evidence |
|---|---|---|---|
| 1. **Frozen-state recurrence diagnostics**, per-loop norm/delta, per-token output KL and MoE route overlap | Find ineffective/marginal 20-step compute without retraining. Risk: convergence proxy confused with competence. Cheapest: no-gradient frozen checkpoint and fixed N64 prompts, matched FLOPs and bytes. | S379/S456/S457/S461/S462, RECIPE.md. |
| 2. Per-loop router copies / same-token-trained route vs first-loop route replay, and prefetch-only predictor | Better specialization or dispatch, but extra router bytes and N64 DMA misses. Cheap: same frozen-route CE/counter diagnostic, then equal-token equal-compute retrain, **not** swap current trained routes and claim a result. | S251/S249, RECIPE_MOE.md, CHECKPOINT_EVALS_50000.md. |
| 3. Engram 5x vs 1x group LR, row clipping, 4-bit vs 16-bit table or placement | Better rare-row training / memory utilization. Risk: ROM/RAM growth, QAT mismatch, PPL-only gain. Cheap: fixed row-update/gate cohorts then small exposure-matched pilot scored on generated tasks. | S31/S435/S480, S507 (low-strength author report). |
| 4. Delayed/combined QAT cooldown, packed INT4 parity, router/aux/optimizer alternatives | Potential better deployed BPB. Risk: wrong quantized kernel or LR transfer. Cheap: fake QAT vs exact **packed N64** vs float on fixed heldout before matched retrain. | S39/S491/S496/S500-S502/S506. |
| 5. Same-run checkpoint averaging, expert alignment, adaptive loop/full-BPTT vs truncation | Possible compute/quality benefits; expert permutation and unstable seeds may nullify. Cheap: tensor-permutation, FLOP, hash and golden export receipts, then a controlled pilot. | S32/S413-S428/S456/S463-S466. |

### Selected local implementation and exact verification

Added **only in this research directory** verify_launch_config.sh. It uses the existing run_d640.sh configuration-only pathway and asserts both 512 profiles, and rejects invalid baseline/coalescing and non-divisible accumulation. No trainer or launch script was rewritten. Shell guard: **four checks passed, rc=0**, measured Mac Pro wall **45.73 ms** at **86.1% one-CPU-core-equivalent utilization**, and no GPU use. Posttraining focused pytest: **12 passed in 3.70 s, rc=0**. Existing D640 perf coalescing self-test: **3 updates, rc=0**, exact sampling and checkpoint roundtrip, maximum loss absolute delta 0.0003142356872558594 and parameter delta 0.002394053153693676, both under 0.01. No model servers, SC64 console/cartridge, training restarts or GPU allocations were touched.

Exact verification commands:
- bash -n experiments/g2b_sft_design/retro_run/d640/advanced-training/verify_launch_config.sh && bash experiments/g2b_sft_design/retro_run/d640/advanced-training/verify_launch_config.sh
- cd /Volumes/NVM/AI_Agent_Runtime/tmp && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Volumes/NVM/AI_Coding_Projects/Tensor64:/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/posttrain OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python -m pytest -q /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/posttrain/test_sparse_kd_loss.py /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/g2b_sft_design/test_sft_open_execution.py
- cd /Volumes/NVM/AI_Agent_Runtime/tmp && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Volumes/NVM/AI_Coding_Projects/Tensor64 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/train_t64cs_d640_perf.py --perf-self-test
- git -C /Volumes/NVM/AI_Coding_Projects/Tensor64 diff --check -- experiments/g2b_sft_design/retro_run/d640/advanced-training

**Integration state:** local synthesis ready for Agent Mail to tensor64-lead and Beads t-train.27, but no independent M1/M2 review, no formal eight-topic saturation certification and no final 50k coherence evaluation, so status **Incomplete**, not an accepted training outcome.

**Single next technical step:** tensor64-lead runs the already completed 7.35B final.pt through the unchanged fixed95/heldout200 generated-answer rubric and exact packed N64 comparison, scores stops/correctness, then decides whether KD/SFT can proceed.

### Five-line handoff

1. Changed: six source notes, 15 final queries, ranked (a)/(b)/(c) synthesis, read-only launch-math guard; no training restart.
2. Verify: verify_launch_config.sh; 12 focused pytest and 3-update perf self-test, exact commands in this RESULT.md.
3. Measured: guard 45.73 ms at 86.1% CPU core, tests 12/12 in 3.70 s; historical GPU2 93.36% VRAM, 46,529 tok/s, 262,144 tokens/update.
4. Integration: Agent Mail to tensor64-lead, Beads t-train.27; independent M1/M2 and formal saturation remain blocked by fleet quota.
5. Next: score final 7.35B fixed95 generations and packed N64 parity before any posttraining or new training experiment.
