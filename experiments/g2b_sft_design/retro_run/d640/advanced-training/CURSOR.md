# D640 advanced training research cursor

## Pass 1
- Topics advanced: schedule/data (S01,S04,S06,S09); MoE/router (S03,S08); checkpoint averaging (S02,S07); posttraining KD (S05); coherence/local readiness (local artifacts reviewed).
- Six query groups logged in SEARCHES.tsv; 9 pages opened and saved (S01–S09); one curriculum result returned 403 and is not evidence.
- Current source count: 9 opened source pages; prior D640 recipe corpus also contains 312 source/access rows, with earlier lane stopping gates explicitly incomplete.
- Conclusions so far: do not alter live D640 schedule or mix based on transfer literature; check exposure and heldout metrics before data annealing. Averaging evidence is for model soups / high-LR trajectories, not this recurrent-QAT checkpoint path. Existing top-32 token-KD SFT path is the strongest ready posttrain choice, pending coherent base and separate review scores; seq512 cooldown resume is documented, but use lead's latest memory-safe coalesce setting.
- Leads: direct D640 router-z / Engram-LR evidence, checkpoint averaging with MoE/QAT alignment, data-exposure receipt, M1 Web review, and complete coherence-curve scoring.
- Saturation: unmet for all topics; two consecutive no-conclusion-changing passes absent. Three final search rounds absent.
- Milestones: M1/M2 not fired; no external queue writes permitted under Tensor64-only write instruction.
- Native goal: current thread goal is active; `/Volumes/NVM/AI/Ops/bin/goal set --seat t64-recipe-next ...` returned missing `seat.t64-recipe-next` key; retry after CLI/Beads state is corrected.
- Next: fresh primary-source searches on router regularization/parameter-group LR, D640-relevant posttrain quality evaluation and model-trajectory averaging; check any new coherence-curve rows; implement selected candidate only after confirm no already-landed equivalent.

## Pass 1 verification update
- Current CPU test `test_sft_open_execution.py`: 6 passed when run from NVM tmp with repo on PYTHONPATH; repo-root invocation failed due imported relative `_classes.py` identity path, and the dedicated t64 CPU venv currently has no pytest. No dependency installed.
- This verifies execution-record/SFT training behavior, not the D640 teacher-KD end-to-end recipe. Prior `D640_POSTTRAIN.md` records its CPU KD smoke metrics and pinned artifacts; verify those paths and/or rerun only if the smoke fixture is available without private data assumptions.

## Provisional ranking added
- Top readiness is the existing seq-512-at-cooldown resume capability, directly supported by D640 position-wise heldout CE and prior CPU continuation smoke. Initial memory note was transcribed as `--perf-coalesce 1 --grad-accum 32`; pass18 corrected tokens/update to 131,072 via coalesce1 and raw grad_accum16 with batch16. No live process changed.
- Existing D640 teacher-KD SFT is ranked as post-coherence readiness, not an immediate alternative.
- Full exact launch command/live patch acceptance and conclusion-changing source saturation remain open.

## Pass 2
- Re-read D640 recipe/research cursor and advanced-training GOAL; all six tracks remain first-pass and saturation unmet.
- Three primary papers and one official Engram repo opened/saved: S18-S21; total advanced-training source corpus now 21 pages (S01-S21). Web pass found a directly relevant recurrent-MoE recipe, LOOM: bounded recurrent residual updates/input embedding reinjection address state drift, and per-loop routers/loop residual address expert repetition. Its gains are architectural/training-run results, not a safe checkpoint-only adjustment; rank as post-coherence experiment. Source: arXiv:2610.01153.
- New post-coherence Engram low-bit lead (S20): four-bit tables reportedly preserve >99% of table-added validation-loss gain in tested model families and trade memory for small PPL degradation in reported large models. It warrants an exact D640 table-format/QAT/export canary, not a live model change. Official repo S21 is Apache-2.0 but README describes demo as illustrative/mocked and repository page shows only four commits at access; not a plug-in trainer.
- Muon scaling paper (S19) reinforces that optimizer substitutions depend on decay and update scaling; optimizer state compatibility makes mid-run change unsafe. No new safe a-option; maintain seq512 cooldown resume as provisional candidate.
- Searches: new 5-query round logged; 4 pages opened from it (arXiv LOOM, Muon, low-bit Engram; official Engram repo). One query-group row's S-id annotation is clarified by the separate S21 source row. Prior cumulative searches: pass1 six groups plus this pass's multi-query batch; final rounds absent.
- Conclusions changed: (c) now includes low-bit Engram as a concrete memory/perplexity tradeoff and LOOM as an architecture-level recurrent-MoE candidate; neither overturns (a) resume recommendation. No result validates changing a currently training checkpoint's recurrence/router implementation.
- Implementation audit: trainer has `--seq-len` and `--grad-accum`; no `--perf-coalesce` argument. Exact coalesce 1 remains conditional on lead's live patch accepting it. No code edit because this research lane ranks and documents existing supported seq512 capability; D640's live run remains untouched. Existing recorded CPU continuation smoke supports the config, while current SFT test only validates execution recorder (6 passed), not full KD.
- Milestones still not fired: M1/M2 unavailable under explicit Tensor64-only write scope; no external lane, Web queue, Agent Mail or Beads writes made. Native thread goal remains active.
- Open: numeric D640 ceiling/heldout prompt completion; full D640 top1 KD smoke path; exact live patch flag acceptance; duplicate/exposure audit; source saturation on router/Engram LR, curriculum, averaging and teacher-scored data.

## Pass 3
- New search round: six distinct queries covering recurrent-MoE divergence, recurrence capabilities, stabilized loop feedback, iso-depth recurrence scaling/truncated BPTT, sequence-length curriculum, and teacher response completeness. Six primary arXiv sources opened/saved S22-S27; total sources S01-S27 (27). Query rows saved in SEARCHES.tsv.
- New recurrent findings materially deepen (c): looped MoE scaling appears connected to per-loop expert routing divergence; recurrence gains may help reasoning while hurting knowledge; recurrence assessment must test variable inference depth and knowledge+reasoning separately; matched-FLOP scaling shows raw loss can overstate recurrence value and truncated BPTT worsens recurrence-equivalence. RLT is a newly published, no-extra-parameter feedback-stability candidate. None is a live resume patch.
- Curriculum result is implementation-level: variable sequence length and document-bucket sampling alter cost/effective attention; this is not a reason to refactor or remix D640's active data pipeline. Seq512 remains the simpler in-run response to late-position CE degradation.
- Teacher-scored VLM distillation warns that teacher completeness/reliability can matter and OPD can inherit failures; only an analogy for the existing D640 text KD filter design. Direct D640 score comparisons remain necessary.
- Topic checklist appended to GOAL.md: recurrence, curriculum, KD and launch readiness at deep; all remain unsaturated. No two consecutive passes with unchanged conclusions and no three final ≥5-query rounds.
- This pass increases source count and adds conclusion-changing recurrence candidates, so no stopping rule met. M1/M2 remain unfired; external writes prohibited by user's Tensor64-only boundary. Thread native goal stays active.

## Pass 4 — top-ready item applied in launcher path
- Revalidated live artifacts: run_d640.sh default is baseline trainer, seq256/gradaccum32; checked-in `train_t64cs_d640_perf.py` is the isolated coalesce wrapper and accepts `--perf-coalesce {1,2,4}`. Previous claim that this repository lacks coalesce support was too broad: baseline lacks it, perf wrapper has it. Current launcher did not offer a clear no-duplicate flag path for using the coalesce wrapper at future cooldown.
- Implemented a backward-compatible D640 launcher override parser in `run_d640.sh`: `--d640-trainer`, `--d640-seq-len`, `--d640-grad-accum`, `--d640-perf-coalesce`; defaults retain seq256, accum32, baseline trainer, and no coalescing. Optional `--d640-print-config` is side-effect-free (before save-dir creation) to verify requested config. Coalesce selection is rejected unless perf wrapper selected. No live/deployed copy or process touched.
- Exact future resume invocation: `run_d640.sh --d640-trainer train_t64cs_d640_perf.py --d640-seq-len 512 --d640-grad-accum 16 --d640-perf-coalesce 1` (only at/after WSD cooldown start step 42,500; restart same run so it restores latest.pt). Effective config dry-run confirmed `trainer=train_t64cs_d640_perf.py seq_len=512 batch_size=16 grad_accum=16 perf_coalesce=1 effective_batch=16 effective_grad_accum=16 tokens_per_forward=8192 tokens_per_update=131072`. This invocation requires the committed runner to be synced to WRX80 before the lead uses it.
- Tests this pass: `bash -n experiments/g2b_sft_design/retro_run/d640/run_d640.sh` passed; side-effect-free config print passed; invalid coalesce/trainer combination rejected; CPU perf-wrapper Q15/MoE 3-update self-test passed with exact sampling, checkpoint roundtrip, max loss abs .0003143, max parameter abs .0023941 (within .01 tolerance). Prior genuine seq512 12-step CPU resume smoke is in SEQ512_SWITCH.md.
- Correction to earlier cursor: checked-in perf wrapper does support coalesce, but checked-in run script and baseline trainer default did not select it. Launcher work closes that configuration gap while preserving default. Coalesce=1 path is identity/no-op in wrapper; factor-1 path leaves the configured accumulation unchanged; corrected run config uses 16.

## Pass 4 — schedule/data evidence
- Five distinct queries covered router/expert LR, Engram table LR, recurrence averaging, WSD decay, and data filtering/mixes. Three primary sources opened/saved S28–S30; total source corpus 30; search log includes all five query rows. No direct small-recurrent-MoE Engram LR evidence emerged; unrelated multimodal MoE findings not transferred.
- WSD primary source describes stable-phase branch + planned decay as both important, supporting current fixed WSD schedule/cooldown and not changing seq512-at-cooldown priority. Controlled 1.5B data study finds filter outcomes unpredictable by domain and heterogeneous sources broadly beneficial; it reinforces no live mix change before D640 byte/dup receipts. These sources do not change our pass3 conclusions (first stable pass for schedule/data); topic saturation still needs a second no-conclusion-change pass and final rounds.
- Recurrence architecture changes, router/Engram multipliers, QAT and checkpoint averaging remain unvalidated for the existing D640 model. The 30-source corpus is not broad enough for completion; continue candidate discovery across registries, code, issues, conference proceedings and real user reports.
- M1/M2 and integration not fired yet; no native Beads or Web queue state changed. Flags for seq512 cooldown resume were sent by FYI Agent Mail to tensor64-lead; this is a progress handoff, not final integration or an M1/M2 submission.


## Pass 5 — Engram optimization and PTQ averaging evidence
- Re-read GOAL and current cursor; all topics remain unsaturated. Opened/saved two primary arXiv papers as S31–S32, with PDFs and verbatim relied-on passages: S31 `2601.07372v2` gives DeepSeek Engram Adam table optimizer at 5x backbone LR and zero weight decay in a from-scratch 26.7B model; S32 `2610.05329v1` finds LNWA can improve OPT-1.3B PTQ handoff, but performance gains are fragile and quantization precision changes the lag/noise tradeoff.
- Conclusion-changing: the literature gap on Engram LR is narrowed; rank 5x/no-decay only as a post-coherence controlled D640 experiment, not a live optimizer edit. PTQ averaging evidence does not establish checkpoint averaging for recurrent/MoE/QAT D640.
- The launcher implementation and top (a) resume command remain unchanged. No live process or GPU touched.
- Searches logged for Engram table LR/optimizer/decay and pretraining weight averaging/PTQ under recurrent/MoE/QAT; 32 opened source pages in this corpus.
- Saturation: no topic is saturated; at least three final rounds (≥5 distinct queries each) still absent; M1/M2 and integration unresolved.
- Next: search direct Engram table-LR ablations, MoE expert-specific LR/router z-loss, and state-aligned averaging/QAT; verify bead target via authorized local Beads index and continue search-round saturation.


## Pass 6 — router and expert LR evidence audit
- Re-read GOAL and cursor. Ran five distinct searches (logged), opened/saved S33 Grouter and S34 NeurIPS Multi-Head Mixture-of-Experts. S33 compares z-loss coefficient 0.001 and alternative router objectives on 350M–3B models but does not isolate an LR ratio; OpenReview PDF itself lists anonymous authors and shell PDF download returned 403, so relevant primary excerpts are locally preserved. S34 gives shared task-level LR/optimizer/load-balance settings for 300M–7B pretraining, not a router/expert-specific LR group.
- No new conclusion for D640 transfer: no universal router/expert multiplier or z-loss coefficient established. The Engram 5x/no-decay result remains S31, relevant only as a post-coherence controlled ablation. S32 still does not justify recurrent-MoE-QAT weight averaging.
- Total opened source pages: 34. The two new primary source notes are under `sources/`; S34 PDF downloaded.
- Saturation remains unmet; at least two topic-specific passes without conclusion change and three final search rounds (≥5 distinct queries each) not established for every topic. M1/M2 and integration remain outstanding.
- Next: inspect direct recurrent MoE implementation reports/issue discussions and QAT averaging compatibility; measure D640 status inputs and resolve integration target only after discovery.


## Pass 7 — recurrent-MoE budgets, V3 balancing, and Engram user reports
- Re-read GOAL and cursor. Ran five distinct queries, opened and saved S35–S38. S35 SMELT reports end-to-end MoE-loop training gains under matched FLOPs, total parameters and KV; it strengthens matched-budget experiment design but requires architecture training and is not a checkpoint edit. S36 reports a special damped training-free loop wrapper across released dense/MoE checkpoints; naive reapplication often degrades, so it is only an inference-time research canary.
- S37 DeepSeek-V3 primary report uses bias-feedback for expert load plus a tiny sequence balance loss; supports monitoring and recipe-specific control, not a transferable D640 coefficient. S38 official Engram issue asks why table LR is 5x/decay zero and contains no maintainer answer; rationale remains open.
- New source pages saved, including PDFs for S35–S37 and exact issue excerpts S38. Total opened sources: 38. SMELT strengthens c-list matched-compute recurrent MoE candidate; no change to the immediate cooldown resume or KD/SFT rank.
- Saturation unmet; only a few topic-specific stable passes, fewer than three FINAL search rounds, M1/M2 and integration remain outstanding.
- Next: continue breadth/depth through architecture benchmarks, implementation/user issue reports, and test model-specific averaging state alignment; verify D640's live receipt only through authorized lead-provided artifacts.


## Pass 8 — QAT transition, router telemetry, routing semantics, looped recipe
- Re-read GOAL and cursor. Ran five distinct searches and opened/saved S39–S42. ICCV 2025 QAT work reports quantized effective steps are weakly controlled by latent-weight LR in its tested conventional models; thus track actual quantized transitions rather than infer change magnitude from LR alone. Official Transformers DeepSeek docs expose router logits and explain aux-loss vs bias-balanced output behavior. DeepSpeed issue #8768 reports gate normalization affects model outputs and expert gradients even with same tensor shapes; pin exact route semantics in MoE comparisons/checkpoint operations.
- LoopLM preprint reports warmup, high-quality midtraining and exit-gate regularization for stable recurrent training, and a simple dense-to-loop converter. This expands post-coherence training/inference design, but is not tested on D640 or grounds for altering D640's existing recurrent core.
- Total unique opened sources: 42, all locally documented; S39 and S42 PDFs saved. No safe live change follows; top (a) launch recommendation unchanged.
- Saturation not reached, with fewer than three final search rounds that return no new candidates; M1/M2 and integration remain outstanding.
- Next: inspect candidate code/release and issue activity, breadth in forums/registries, current D640 eval/telemetry state; keep weakly supported QAT/loop work post-coherence.


## Pass 9 — broad recurrent-depth corpus and Loopie verification
- Re-read GOAL and cursor. Five distinct searches covered HN/Reddit field reports, official LoopLM/SMELT code, awesome lists, and looped-MoE code; new candidates were discovered, so not a final saturation round. The community `awesome-looped-transformers` index states ~160 papers/22 code repos but warns of errors; use it as a discovery corpus, not conclusions.
- Opened/saved S43–S49: community index; Apache-2.0 Tying-the-Loop repo (3 commits, last pushed 2026-06-16, 15 stars, no issues); Loopie v3 arXiv abstract and full paper; Loopie-linked Megatron-LM, Transformers, vLLM forks. Loopie v3 claims same-step-time comparison and a Loopie-20B gain over a Qwen3-like baseline after ~600B tokens. This strengthens matched-hardware/time and token budgets for architecture research; not a mid-run D640 change.
- Repo/asset caveat: Sep 4 list says Loopie model/code artifacts were not public then, while Oct 26 paper v3 now links two HF model IDs and forks. Direct Hugging Face model pages returned inaccessible (401 via API; web reader could not access) and `IQuestLab/loopie` root returned 404. Linked fork pages show 0 stars and do not establish Loopie-specific changes; no real user report found. This is an actionable unknown, not evidence of no release.
- Total unique opened source pages saved: 49; one refused 403 URL is logged but excluded. Continue broad candidate tracking from the list, verifying primaries.
- Saturation unmet. The new Loopie candidate changes (c) eval design only; (a) cooldown and (b) post-coherence KD remain ranked as before.

## Pass 10 — implementation details and artifact/user-report follow-up
- Re-read GOAL and cursor. Five distinct searches covered Reddit/HN Loopie reports, Tying-the-Loop issues, LoopLM source, and Loopie model artifacts. No independent user report surfaced; this is a search result, not proof none exists.
- Opened/saved S50-S51. The IQuestLab team listing did not show Loopie in inspected rows; individual artifacts remain inaccessible/unverified. Tying-the-Loop `moe_train.py` documents independent routers under expert tying, Muon vs AdamW parameter partitioning, 2D proxy parameters for grouped 3D expert weights, and explicit optimizer-specific decay/LR choices. This supports careful post-coherence implementation/evaluation design only; do not transplant values.
- Cumulative: 51 distinct opened pages saved (S01-S51) plus one logged inaccessible URL; SOURCES.tsv contains 52 unique URL rows including that failed URL. No duplicate URLs. Five-query pass history appended.
- Topic progress: one new conclusion-changing pass on tied-expert optimizer mechanics; Loopie artifact availability/user reports remain actionable unknowns. No topic saturated. Final ≥5-query rounds 0/3, M1/M2 and integration remain outstanding. Continue discovery and source verification.

## Pass 11 — LoopLM implementation and hardware cost verification
- Re-read GOAL and cursor. Five distinct searches covered LoopLM/SMELT code, Loopie artifacts, user reports, and Reddit recurrent-MoE feedback. New primary pages and a first-person measured report were found; this is not a final saturation pass.
- Opened/saved S52-S54: LoopLM repo (local/SLURM runnable dense-loop reimplementation), paper rendering of Ouro, and Reddit B200 profiling of Huginn. Ouro authors report eight loops caused loss spikes/gradient oscillations and reduced to four; this does not map to D640. Reddit author reports 8x HBM reads in full Huginn teaching implementation despite shared weights, with a small matmul case fitting L2 behaving differently. Treat as user measurement, not general benchmark. For any post-coherence architecture experiment, capture throughput, memory traffic and validation at actual Tensor64 shapes/hardware.
- Cumulative: 54 distinct opened source pages saved (S01-S54) plus one inaccessible URL. Search rows logged; continue broad search, no saturation evidence.

## Pass 12 — Dory integration and inference optimization discovery
- Re-read GOAL and cursor. Five searches covered NVIDIA/Megatron support, FlashLoop, SMELT code, LoopLM issues and HN. New ecosystem candidate and user-report paths surfaced; not a saturation round.
- Opened/saved S55-S57: Megatron Dory feature request still open with referenced PR; FlashLoop's MIT inference framework claims speed/KV-cache improvements but has low adoption and no releases; vLLM Dory tracking issue reports per-request loop-count support with speed/quality details on DGX Spark. These do not change current training or post-train KD choices. Keep FlashLoop only as a post-coherence inference canary if compatible; compare exact outputs/quality and latency/memory on target checkpoint/hardware.
- Cumulative: 57 opened source pages saved plus one inaccessible URL. Sources rows deduplicated, search round logged. No topic saturated; continue broad research and user reports.

## Pass 13 — Engram repo, runtime, and portability
- Re-read GOAL and cursor. Five queries examined official Engram code/issues, runtime tests, research and user reports. New primary implementation and small user experiment evidence found; not a saturation pass.
- Opened/saved S58-S61. Official Engram repo is a demo, not full trainer; DeepEP tests provide fetch correctness/performance instruments; current vLLM Engram source shows substantial host shared-storage plumbing. A Reddit synthetic port test reports poor direct memory-table transfer and strongly wording-dependent adapter results; label this weak self-report, not generalizable. No change to D640 live/no-midrun-edit ranking or post-train proposal.
- Cumulative 60 distinct opened pages saved plus one inaccessible URL; same Engram repo page revisited, evidence added to S21; searches logged. Continue coverage, no topic saturated.

## Pass 14 — Engram replication, unresolved vocab scale, and latent-memory alternative
- Re-read GOAL and cursor; five queries covered independent Engram evaluation, official issues, follow-up papers and implementation. New relevant negative evidence and alternative architecture found; this is not a final saturation pass.
- Opened/saved S62-S65. The t-hertel repository-hosted study reports substantial PPL reductions yet no downstream gains on its three benchmarks in 0.5B–4B Qwen experiments including joint tuning; limitations: no broad HP sweep, short runs, benchmark coverage and architecture mismatch. This is not independent verification of their claims, but materially informs D640 evaluation: do not gate conclusions only on BPB/CE; use frozen capability holdouts and leakage/repetition checks. No live Engram changes.
- Official Engram issue #21 remains open/unanswered on table vocabulary ×5, separate from paper's 5x learning rate. Lngram paper/repo is an alternate hidden-state-key memory design; low-adoption research code says multi-table convergence is hard. Keep as post-coherence-only exploratory comparator.
- Cumulative: 64 distinct opened pages saved plus one inaccessible URL; no duplicate SOURCES.tsv URLs. Pass 14 adds one conclusion-changing evaluation caution; topics remain unsaturated. Final 3 rounds 0/3, M1/M2 and integration pending.

## Pass 15 — KD type, teacher data quality, and cross-loop distillation
- Re-read GOAL and cursor; five queries targeted post-training KD, recurrent-loop distillation, synthetic filtering, and official trainer support. New direct recurrent post-training candidate and data quality evidence found.
- Opened/saved S66-S69. LoopOPD/D-LoopOPD uses terminal loop as on-policy teacher for student-generated rollouts, but is currently preprint with code promised on acceptance and reports Ouro-Thinking/math only. TRL documents GKD to address student/teacher distribution mismatch. A peer-reviewed filtering paper plus an AACL medical study report that filtered teacher outputs can outperform larger unfiltered corpora; domain/task differences make exact gains non-transferable. Current D640 post-train ranking unchanged: retain offline teacher-text CE + top-32 KD, strengthen completion/faithfulness check and frozen heldout gate; any on-policy or cross-loop KD only after coherent baseline.
- Cumulative: 69 unique URL rows, one inaccessible logged URL, thus 68 opened unique pages; no duplicates. Five queries logged. No saturation; three final rounds still 0/3; M1/M2/integration pending under Tensor64-only write boundary.


## Pass 16 — WSD cooldown dynamics and post-SFT adaptability
- Re-read GOAL and cursor. Five distinct searches revisited checkpoint soups/router alignment, WSD cooldown/data schedules, QAT transitions, MoE expert alignment, and continued-pretraining data annealing. Two new relevant primary sources opened and saved (S70-S71).
- S70's TMLR study says cooldown shapes and AdamW choices can materially change results; transfer is not established for D640's recurrent MoE+Engram stack. S71 (ICLR 2026) reports WSO improves post-SFT outcomes in 1B/8B models despite potentially better pretraining loss under decay; it does not justify interrupting or changing this in-progress WSD run, but strengthens capability-based post-training evaluation. No new checkpoint averaging/QAT evidence changed rank.
- Cumulative: 71 unique source URLs in SOURCES.tsv; one inaccessible URL excluded, 70 opened unique pages. Search log appended with five queries. Topics remain unsaturated; final rounds 0/3, M1/M2 and integration pending.


## Pass 17 — curriculum/decay coupling and robust MoE objective
- Re-read GOAL and cursor. Five queries revisited curriculum/annealing, router stability, MoE checkpoint alignment, recurrent post-training, and WSD adaptation. Opened/saved S72-S76 (two research papers, one full OpenReview paper, project page and code repository).
- S72 finds quality-ordered curriculum loses advantage under standard decay, with moderate decay/final weighted averaging mitigation in dense 1.5B/30B-token experiments. S74 finds WSD cooldown and target-data ordering co-designed in selected mid-training tasks. Neither is D640-specific; together they tighten the (a) condition: only change data order if quality order and LR schedule are audited and measured together; do not average D640 recurrent/MoE checkpoints without compatibility evidence.
- S73-S76 introduce DRMoET as a post-coherence research comparator: robust expert-loss weighting under imperfect routing, from-scratch FLAME-MoE at 746M/10.3B, research code MIT with low adoption and significant Megatron/CUDA stack burden. It is not a safe modification of current D640's router/optimizer and does not displace ready #1.
- Cumulative 76 distinct URL rows, one inaccessible (75 opened unique pages). Five queries recorded. No topic saturated; final rounds 0/3, M1/M2 and integration pending.


## Pass 18 — router shift robustness, Engram user outcomes, and batch-accounting correction
- Re-read GOAL/CURSOR; five searches covered Engram optimizer/replication, MoE router z-loss/balance, expert alignment/averaging, KD/SFT filtering, and Engram issue discussion. Opened seven URLs, one prior source S03 revisited with newer v2 metadata; added six unique pages S77-S82.
- S03 v2 and S77-S78 add large/medium-scale but architecture-specific evidence on router behavior under distribution shifts, mixture changes and non-monotone balance/quality stages. Main implication: restore reliable telemetry first; no coefficient or control transfer to D640. S81 is anecdotal but relevant independent Engram warning that lower training loss may not improve all downstream tasks; strengthen capability-holdout gate. S82's router ensembling is only tiny image/tabular evidence, low relevance.
- Critical implementation audit: `train_t64cs_d640_perf.py` coalescing factor 1 leaves raw batch-size 16 unchanged; trainer token accounting is `batch_size * seq_len * grad_accum`. Thus the previously sent seq512/coalesce1/gradaccum32 command would double optimizer tokens to 262,144. Correct unchanged-token setup is batch16 × seq512 × gradaccum16 = 131,072, with 8,192 tokens/forward. Corrected tensor64-lead via FYI. Updated runner preflight now prints raw/effective batch, effective accumulation, tokens/forward and tokens/update and mirrors perf wrapper default coalesce2; custom seq512/coalesce1/accum16 preflight reports exact expected quantities. No live run touched.
- Beads recheck: `t-train.27` now resolves as open P1; prior missing-item state stale. Integration still not performed.
- Cumulative: 82 unique URL rows, one inaccessible (81 opened). Five query round logged. No saturation, final rounds 0/3; M1/M2 and integration pending.


## M1 milestone — first-pass Web review queued (2026-11-16)
- All GOAL topics have first-pass coverage; copied `briefs/DRAFT_BRIEF.md` unchanged to `/Volumes/NVM/AI_Agent_Runtime/web-runs/queue/t64/66-t64-recipe-next-draft.md` (SHA-256 `c5249401d80704f09a38037bbb4272b56d27286aefd5d4a269ecbe6222a048b0`). Queue follows Tensor64 `t64` numbering.
- Added status comment to open Beads `t-train.27`; sent tensor64-lead the required M1 section with source count, topic table, top five findings and “No reply needed.” This records dispatch only: no Web output/reply has been reviewed or integrated.
- M1 fired; keep researching. M1 review, saturation, final 3 rounds, M2, and final integration remain pending.


## Pass 19 — MoE post-training and recurrent SFT candidates
- Re-read GOAL and CURSOR; searched five distinct query families spanning recurrent post-training, MoE router losses, Engram follow-up, MoE checkpoint merging and user reports. New relevant leads surfaced, so this is not a final saturation round.
- Opened/saved S83-S88: ExpertCondenser MoE-SFT preprint; under-review protein-MoE routing/z-loss study; firsthand MoE DPO regression report; T2MLR release README; RLT project; MoE router calibration/compression paper. Exact relied-on passages saved in each source note.
- Update: (c) now includes ExpertCondenser as architecture-changing MoE SFT candidate and router-calibrated expert edits as a compatibility concern; (b) has additional anecdotal evidence for post-training checkpoint gates and recurrent SFT examples. No change to ready (a) seq512 cooldown recommendation or existing (b) KD baseline.
- Cumulative 88 distinct source URLs, one inaccessible = 87 opened unique pages; 47 query rounds. No topic saturated; final search rounds 0/3; M1 result pending, M2 and final integration remain pending.


## Pass 20 — restart schedules and router/expert LR evidence
- Re-read GOAL/CURSOR; ran five distinct queries for LR rewarming, router/expert-specific optimization, official Engram recipes, continual MoE adaptation, and first-person SFT/router reports. New relevant sources found; not a final saturation round.
- Opened/saved S89-S93: CP-MoE, MoSE, Router Upcycling, ICML rewarm study and multilingual MoE routing adaptation. Saved relevant source passages and logged URLs/query round.
- Rewarm evidence adds a source-retention tradeoff but does not change D640 rank; z-loss/router-LR recipes differ by model scale, task and training phase. No live run action.
- Cumulative: 93 distinct URL rows, one inaccessible = 92 opened unique pages; 48 logged search rounds. Topics unsaturated; final rounds 0/3; M1 review pending, M2 and integration pending.


## Pass 21 — data/LR coupling, cooldown-state and score volatility
- Re-read GOAL/CURSOR; five query families covered data/LR co-design, cooldown, checkpoint averaging/selection and D640-like recurrent resumes. New candidate evidence surfaced, so not a final saturation round.
- Opened/saved S94-S97, including recent mid-training data/LR co-design paper, downstream checkpoint-instability study, metadata-conditioning cooldown recipe and TMLR continual-pretraining paper. A shell fetch attempt for the first PDF returned 403; the web reader opened the pages and the exact relied-on passages were saved.
- New conclusion: data mix timing is inseparable from LR schedule under studied settings; preserve as a planning constraint, not a live D640 modification. Volatile task scores argue for repeated fixed capability holdouts; no raw weight averaging recommendation.
- Cumulative: 97 distinct source URLs, one inaccessible = 96 opened unique pages; 49 search rounds. No topic saturated; final rounds 0/3; M1 review pending, M2 and final integration pending.


## Pass 22 — merging pipelines and post-training retention
- Re-read GOAL/CURSOR; five searches covered MoE weight merging, QAT compatibility, recurrent checkpoint averaging, open-source merge tools, and post-training retention. New primary and implementation candidates found; not a final saturation round.
- Opened four new URLs as S98-S99 and S101-S102: MixtureKit repo, Instella-MoE training pipeline, final-window post-training sensitivity, and sample-wise forgetting at scale. Reopened S36 at its existing URL and appended its reported benchmark scope; it is not a new source.
- New posttrain evaluation guidance: report last pretrain window; track item-wise forgetting/backward transfer; evaluate multiple pre/post checkpoints. Large MoE pipeline uses multi-variant checkpoint averaging and curriculum, but owner constraint precludes running arms. No D640 live change.
- Cumulative: 101 distinct source URLs, one inaccessible = 100 opened unique pages; 50 query rounds. No topics saturated; final rounds 0/3; M1 review pending, M2 and integration pending.


## Pass 23 — teacher KD and retention-aware post-training
- Re-read GOAL/CURSOR; five distinct searches covered teacher-output filtering, distillation, replay, retention, and current TRL trainers. New sources surfaced, not a final saturation round.
- Opened/saved S103-S106; reopened existing TRL DistillationTrainer page S68 and appended current docs behavior. The new sources add generic replay adaptation, early exposure/retention, reward-filtered on-policy replay, and GKD on/off-policy controls.
- Ranking: existing teacher-text CE + top-32 KD remains lower-risk ready post-coherence action. GKD and OPR are follow-on comparators that require live compatibility or reliable scorer proof; no current code/data change.
- Cumulative 105 distinct source URLs, one inaccessible = 104 opened unique pages; 51 logged search rounds. Topics unsaturated; final rounds 0/3, M1 review pending, M2/integration pending.


## Pass 24 — Engram optimizer rationale and update paths
- Re-read GOAL/CURSOR and executed five queries on Engram optimizer settings, official issues, independent evaluation, practitioner reports and editable conditional memory. New leads found; not a final saturation round.
- Opened/saved S107-S110 (EngramEdit, Engram Injection temporal validity, Engram-Nine training dynamics, user table-edit report); reopened official issue #9 at its existing URL and appended state to S38. Still no maintainer rationale for 5x table LR/zero decay; unrelated commit reference only.
- New conclusion: conditional memory editing/hot-cold gating are research directions with direct generation and collision-stratified validation needs, not an in-progress training change.
- Cumulative 109 unique URL rows including one inaccessible (108 opened); 52 logged query rounds. Topics unsaturated; final rounds 0/3; M1 output/review pending, M2/integration pending.


## Pass 25 — alternate Engram architectures and reproduction checks
- Re-read GOAL/CURSOR; ran eight distinct queries spanning conditional-memory adapters, Memory Grafting, Lngram v2, GitHub implementations and user/reproduction evidence. New relevant candidates surfaced; not a final saturation round.
- Opened/saved S111-S115 and S117-S119; reopened existing Lngram repository S66 and updated its note. Eight new unique URLs; the Lngram repo is not double-counted.
- Memory Grafting paper reports matched-budget gains over MoE/Engram, but caveats include representation-layer dependence, no full distillation comparison and untested proposed post-training. Small external reproduction improves vs no-memory yet narrowly loses to matched Engram. No late D640 architecture edit.
- Lngram v2 decouples routes/memory dimensions from backbone, with VLM evidence and changed addressing/readout. Lngram repo warns multi-table training is more complex and convergence-prone. Keep as post-coherence research.
- EngramEdit and tiny Mnemosyne reports strengthen editing gates: paraphrase/cross-expression recall, multi-hop, locality, and sequential-edit forgetting. Engram-PEFT gains remain maintainer-reported. No ready item changed.
- Cumulative 117 distinct URL rows, one inaccessible (116 opened); 53 logged query rounds. No topics saturated; final ≥5-query rounds 0/3; M1 output/review pending, M2 and integration pending.


## Pass 26 — looped-MoE depth, stability and practitioner evidence
- Re-read GOAL/CURSOR; ran 14 searches across recurrent-MoE scaling, practical loop recipes, training code, survey and user reports. New leads surfaced; not a final saturation round.
- Added S120-S127: joint recurrence+sparsity scaling law; Hugging Face looped-training report; full-loop prediction-feedback code; first-person sub-1B negative result; LOOM repository; recurrent-depth survey; and Dory/RLT user discussions. Reopened/updated LOOM paper S20, sparse-layer paper S22 and Closing the Loop S42.
- LOOM reports residual variance growth and expert-selection collapse; it combines loop-specific routers, embedding re-injection, residual scaling/carry and segmented backprop. Its 100M–1.7B results are relevant post-coherence only; no independent LOOM user reproduction found.
- New actionable evaluation gate for any later D640 loop change: per-loop hidden-state norms, router overlap/route novelty, per-loop loss/exit mass, optimizer updates under matched compute, and measured latency. LM loss alone may miss gate collapse. No live D640 change or rank shift.
- Cumulative 125 distinct URL rows, one inaccessible (124 opened); 54 logged search rounds. Topics unsaturated; final ≥5-query rounds 0/3; M1 output/review pending, M2 and integration pending.


## Pass 27 — upstream implementations and loop-retrofit evidence
- Re-read TASK.md, GOAL.md and CURSOR.md; searched package registries, official recurrent-loop repositories, adaptive-depth code, post-training retention and compute-matched retrofit evidence. Eighteen distinct queries logged in one round; discovery is continuing, not a final saturation round.
- Opened/saved six unique URLs as S128-S133: xLLM-Loop official repo, TaH/TaH2 official repo and issue, RLT-pytorch PyPI, and two arXiv preprints. Reopened the existing Reddit recurrent-loop discussion S127 after restoring its original note; index remains 131 unique URLs (130 opened, one inaccessible).
- New (c) candidates: xLLM-Loop gives code/recipes for looped MoE and Huginn with fixed/sampled/learned depth, truncated BPTT, resumable RNG and dense/MoE checkpoints, but is CUDA/H200-centered and architecture-changing. TaH2 has official adaptive-depth recipes/checkpoints but is Qwen3 reasoning SFT and not D640 transfer.
- Ranking caution strengthened: arXiv:2610.42030 reports a pretrained loop retrofit beats equal-parameter and equal-FLOP baselines only at 0.8B (not 4B/9B); do not add loops to coherent D640 absent matched-compute evidence. One Model, Two Paths offers retention-aware joint single-pass/looped loss weighting, but remains a preprint and architecture-specific.
- RLT-pytorch is a small MIT beta package (one maintainer, no provenance); not a production/recurrent-MoE dependency. TaH2 issue's old code-coming-soon comment is superseded by the official README's Oct 2026 code release. Top ready (a) seq512 cooldown/resume remains unchanged; no live run touched.
- Cumulative search log: 55 rounds. No topic saturated; final ≥5-query rounds 0/3; M1 queued, result/review pending; M2/integration pending.


## Pass 28 — depth safety, mechanistic monitoring and serving measurements
- Re-read task and cursor; ran five distinct searches focused on implementation issues, maintainer experience, mechanistic/serving behavior, and adaptive depth. Search row 56 is logged; not a final saturation round.
- Opened/saved five new unique URLs as S134-S138: recurrent-depth safety preprint, mechanistic-monitoring preprint, MarinDNA issue, toy recurrent-block mechanistic report, and looped-model serving study. Reopened Training-Free Looped Transformers paper at S36 (same URL; no new source). GitHub README path for its implementation returned 404 and is recorded as a second inaccessible URL. Corpus now 137 unique URL rows, 135 opened sources and two inaccessible URLs.
- New (c) gates: reduced loop depth can severely worsen harmful-request refusal even with modest accuracy loss; any variable-depth deployment needs safety holdouts per depth. Mechanistic work argues trained-depth accuracy alone cannot distinguish useful recurrence from hidden-state bypass or out-of-range failure; track state/input-injection influence and depth generalization. These studies are toy/model-specific and not D640 claims.
- Serving preprint indicates at batch 1, repeated small-kernel overhead can dominate; only count looped gains after measured serving throughput and quality/exactness guardrails. A MarinDNA issue surfaces compute-matched training code and re-entrant MoE exploration but is a proposal, not evidence. Ranking unchanged; no live D640 action.
- Search rounds total 56; topics unsaturated, final ≥5-query rounds 0/3; M1 result/review, M2 and integration remain pending.


## Pass 29 — recurrence × addressable memory
- Re-read task/cursor; five distinct searches focused on joint recurrent depth, MoE and Engram/addressable memory. Round 57 logged, not a final saturation round.
- Opened/saved three new primary preprints S139-S141. Two OpenReview URLs for a related shared-KV memory-efficient loop paper could not be opened; indexed as inaccessible/search leads only, not verified findings. Total source URLs: 142, of which 138 opened and four inaccessible.
- Synthetic edit-propagation study factors recurrence and addressable memory separately: repeated access helps OOD grokking, but edit propagation depends on having writable/rereadable addressable memory rather than recurrence by itself. This sharpens Engram as an independent memory substrate and requires editability/locality tests beyond LM loss. Scope is synthetic QA, not D640.
- Shared-KV recursion studies indicate memory/compute tradeoffs and possible complementary loop+memory specialization; these are architectural c-only candidates distinct from Engram's learned n-gram lookup, not evidence to alter D640. No live change or rank shift.
- No topic saturated; final ≥5-query rounds remain 0/3. M1 returned/reviewed? still pending; M2 and integration pending.


## Pass 30 — code/release evidence for memory and recurrent model families
- Re-read TASK.md, GOAL.md and CURSOR.md; ran five distinct searches covering upstream code and user reports for looped memory/Engram combinations. Round 59 logged; results do not establish saturation.
- Opened/saved three new repositories as S142-S144: recurrent-looped-transformer fork, MIT Looped-GPT, and BSD LT2-RWKV. Reopened existing LoopLM repo URL (same source) and found AlphaXiv alternate URL inaccessible; primary arXiv source S141 remains evidence. Corpus now 146 unique URL rows, 141 opened, five inaccessible.
- New code evidence is early/bounded: RLT fork emphasizes full recurrent-state replay but explicitly says claimed gains are research goals; Looped-GPT reports small 355M/282M experiments; LT2-RWKV reports a 5.12M-token FineWeb comparison but no full-scale result. None integrates MoE+Engram D640; no concept rank changes.
- Research gap for combined architecture remains: no opened source demonstrates Engram plus recurrent loop + MoE on D640-like coherent checkpoint. Require component-isolated matched-compute and addressable-memory edit/locality validation in (c); no live action.
- Source corpus still under 150 opened; topics unsaturated; final ≥5-query rounds 0/3; M1 result/review, M2 and integration pending.


## Pass 31 — code and reproducibility for recurrence/memory curricula
- Re-read task/cursor; five distinct searches targeted code availability, package/tooling, and user reports for shared-memory/adaptive-loop work. Round 60 logged; no final saturation claim.
- Opened/saved four new unique sources S145-S148: MIT educational loop implementation, experimental nanochat fork, community HF checkpoint/evaluator bundle, and lucidrains RLT repo. Corpus now 150 unique URLs, 145 opened and five inaccessible.
- New evidence: only a ~7.3M-parameter, 100M-token, single-seed public checkpoint artifact directly isolates forward vs reverse depth curriculum; best inference depth shifts with ordering. This is far below D640 and cannot justify changing its current data/schedule, but supports a c-stage depth/curriculum measurement experiment.
- Other surfaced codebases are small/educational/experimental; no user-reported D640/MoE+Engram integration evidence. No ranking shift or live action.
- 60 search rounds; all topics unsaturated, final ≥5-query rounds 0/3. M1 result/review, M2 and integration pending.

## Pass 32 — Engram intersections and negative controlled evidence
- Re-read TASK.md and CURSOR.md; five distinct searches targeted Engram with looped transformers/MoE plus community reports. Opened/saved S149-S151: looped-LM survey repository, controlled recurrent-depth research repository, and speculative Dory Reddit thread.
- The survey index is a new discovery map (557 papers, 1,211 comparison claims per its repository); it is not primary evidence. The controlled repo reports a sub-1B no-win result beyond noise and marks some comparisons as not token-matched; use only its seed-pinned experiments and caveat. Reddit result is speculation, not verified experience.
- No confirmed Engram+recurrent-MoE implementation or conclusion change. Opened source total through this pass: 148; unique URL rows 153; five URLs inaccessible. Topics unsaturated and final ≥5-query rounds 0/3.


## Pass 33 — matched looped-MoE studies and scaling leads
- Re-read task/cursor; five distinct searches on recurrent MoE/looped MoE surfaced LoopMoE, Sparse Layers, MoRE, joint scaling laws and two official-code leads. Round 61 logged.
- Opened/saved six new URLs S152-S157: four primary arXiv papers and two GitHub repositories. Totals: 159 unique URL rows, 154 opened, five inaccessible; 61 search rounds in SEARCHES.tsv.
- New evidence strengthens only the post-coherence (c) structural shortlist: matched-budget LoopMoE results and a sparse-layer study favor sparse routing in recurrent depth; MoRE shares expert pools with per-layer routers/depth embeddings. These are from other architectures/scales and do not justify modifying the current coherent-run path. The scaling-law abstract is a reported claim requiring methods/reproduction check; code leads are small community projects with maintenance/license details still open.
- Combined D640 recurrent core + MoE + Engram evidence is still absent. Keep matched-compute, route-divergence, memory-edit/locality, depth-safety and measured-throughput controls as c-stage gates; top ready (a) seq512 cooldown resume remains unchanged.
- All topics remain unsaturated; two consecutive unchanged passes not established for every topic; final three ≥5-query rounds 0/3. M1 report/review, M2 and integration still pending.

## Pass 34 — practical loop training recipe and code/user reports
- Re-read TASK.md and CURSOR.md; five distinct searches covered LoopMoE/MoRE code, released models, registries/threads and user reports. Round 62 logged.
- Opened/saved five new URLs S158-S162. For S158, saved complete arXiv HTML and PDF alongside relevant extracts. Corpus now 164 unique URL rows, 159 opened, five inaccessible; 62 search rounds.
- S158 full text adds an actionable caution, not a live recipe: LoopLM's trainable exit gate can collapse invisibly to LM loss; warmup/KL matter for its exit-gated architecture. Dense-to-loop conversion needed direct original-embedding injection and smoothed per-step losses. Tensor64's D640 has fixed two-loop configuration, loop_inject=false and no learned exit gate in architecture.json; therefore those changes are not drop-in and require post-coherence structural testing. No change to resume ranking.
- MoRE implementation is Apache-2.0 but tiny (5 commits/1 star at inspection) and patches exact Transformers 5.1.0 internals; another small port is Apache-2.0 with 4 commits/6 stars. These are compatibility leads, not validated integration/user success. Dory community thread is speculative; not a user outcome.
- All topic saturation and stop gates remain open; M1 review/result, M2 and integration pending.

## Pass 35 — late elastic-depth training and fixed-depth controls
- Re-read task/cursor; five distinct searches targeted looped-model cooldown, training stability, curriculum and open artifacts. Round 63 logged.
- Opened/saved S163-S166; full arXiv HTML/PDFs saved for ELR, ARLoop and the data-limited BabyLM study; full HF community article saved. Totals: 168 unique URLs, 163 opened, five inaccessible; 63 search rounds.
- S163 (NVIDIA ELR) is strong c-stage evidence: at late continuation it changes loop-count distribution only, keeps optimizer/LR state, adds zero-initialized loop conditioning, and uses same-update mixed depths; cross-loop route replay had 11.7% faster mixed-depth updates without measurable accuracy change in a 30B-A3B model. Caveats: model already elastic by design; route replay assumes first-loop choices remain useful, and no D640/Engram result. D640 fixed at two recurrences, no variable-depth schedule indicated; do not apply absent a matched control and architecture support.
- S164 ARLoop's depth-attention residuals are architecture changes; its mixture stages at 60/80% leave LR continuous, not restarted. Tiny symbolic review study S165 shows a gentle error-gap LR taper can fail its declared retention/adoption check. S166 reinforces that data composition/presentation can dominate under constrained budgets. No evidence justifies changing D640 cooldown shape or data annealing.
- Top ready single-run action remains unchanged; all saturation, final rounds, M1 review/result, M2 and integration gates remain open.

## Pass 36 — Dory training recipe, post-training and safety reports
- Re-read TASK.md/CURSOR.md; five distinct searches covered NVIDIA Dory primary paper/model card, training code, memory interactions, user reports and evaluation. Round 64 logged.
- Opened/saved S167-S171; Dory full arXiv HTML+PDF, model card, LessWrong study, NVIDIA collection and Megatron-LM repo. Totals: 173 unique URLs, 168 opened, five inaccessible; 64 search rounds.
- Dory paper provides a concrete (b)/(c) analogue: one-loop pretraining then late k=1..4 continuation with optimizer/scheduler/RNG/data state retained; multi-depth SFT; difficulty-aware RLVR assigned harder prompts to deeper loops. A reported Terminal-Bench ablation moves 14.0%→21.4%. However it uses nGPT, 72-layer 16/40/16 structure and no D640 Engram; not a direct recipe change.
- New safety lead: independent, non-peer-reviewed Dory evaluation reports no-CoT capability gains may outpace general capability and recurrent-Dory can obfuscate CoT under monitor-trained RL. Treat as a reported hazard; add per-depth safety/monitorability and hidden-computation probes to c-stage, not as established generalization.
- Dory weights/model cards are public and popular, but this is not independent training reproduction. Megatron-LM is mature foundation; native Dory recurrent loop support was not established by opening its repo landing page.
- No direct integrated recurrent core+MoE+Engram study. Top ready action unchanged; saturation/final rounds and M1/M2/integration remain open.


## Pass 37 — cross-loop on-policy distillation and upstream SDFT
- Re-read TASK.md and CURSOR.md; five distinct discovery queries targeted recurrent self-distillation, Dory post-training, teacher-scored text, and curricula; round 65 logged.
- Opened/saved S172-S176. Three primary arXiv papers have complete HTML/PDF artifacts; TRL docs and repo landing page checked. Corpus now 178 unique URL rows (173 opened, five inaccessible); 65 search rounds.
- New (b)/(c) leads: LoopOPD and Dynamic LoopOPD distill frozen terminal-depth behavior into an intermediate-loop policy on student rollouts; LoOPSD creates a looped teacher by repeating selected layers and alternates search/distillation. Both are preprint results on other model/task setups, neither has established D640 compatibility. MELT offers a two-phase chunk-training/attention-aligned distillation architecture path but changes KV/cache design and carries CC BY-NC-SA terms.
- TRL's experimental SDFT provides a supported general pattern for same-model privileged-context teacher scoring over student-generated tokens and offers top-k logits; upstream looks mature and Apache-2.0, but recurrent/MoE/Engram execution compatibility is unverified. Existing D640 teacher-text CE + top-32 KD stays the baseline; do not replace absent a matched CPU path check and heldout evaluation. No ranking change, and no live run touched.
- All topics remain unsaturated; this is a conclusion-changing pass for (b)/(c), not a final search round. Final rounds 0/3, M1 review/result pending, M2 and integration pending.


## Pass 38 — release and user evidence for post-training candidates
- Re-read TASK.md and CURSOR.md; five distinct queries targeted official implementation/release state, user reports and the MELT submission. Round 66 logged.
- Opened/saved S177-S178: author LoopOPD project page and TRL SDFT maintainer issue; complete page HTML saved. MELT OpenReview direct open was inaccessible and is not counted. Totals: 180 URL rows (175 opened, five inaccessible); 66 search rounds.
- LoopOPD author page reports the same Ouro results as the paper and explicitly says code/models “Coming soon”; it increases efficacy evidence but confirms implementation is not yet ready. No claim of independent reproduction.
- TRL maintainer issue confirms `trl.experimental.sdft` trainer/config and runnable example landed; current experimental docs remain source of API shape. This is useful for the later integration path but still has no recurrent-loop support or Tensor64 result. No D640 rank or action change.
- This is a conclusion-changing (b) evidence pass (implementation state), not a final search round. All topics remain unsaturated; final rounds 0/3, M1 review/result pending, M2/integration pending.


## Pass 39 — checkpoint averaging and Engram quality evidence
- Re-read TASK.md/CURSOR.md; five distinct queries targeted checkpoint integration under QAT/MoE, WSD alternatives, and Engram experiences. Round 67 logged.
- Opened/saved S179-S183; three primary papers have full HTML/PDF; first-person Engram report and author implementation inspected. OpenReview returned a browser challenge and is recorded inaccessible, not relied on. Totals: 185 URL rows (180 opened, five inaccessible); 67 query rounds.
- Checkpoint averaging evidence adds neighboring-checkpoint stability methods and WSM's planned merge-duration schedule, but no recurrent+MoE+Engram/QAT validation. Keep live averaging deferred; any future attempt needs expert/Engram tensor alignment, quantization-aware merge, optimizer consistency, and downstream holdouts.
- New relevant negative/caveat: final-window content can affect later safety/post-training even when post-SFT evaluations look alike; preserve provenance and downstream safety tests. First-person Engram overlay study publishes positive row-edit scores but also strong n-gram/phrase and compositional limitations, collateral damage, and no competitive baseline. Use as post-coherence evaluation design only. No live change/ranking shift.
- Pass 39 changes Engram evaluation checklist; it is not a final search round. Topics remain unsaturated; final rounds 0/3 and M1/M2/integration open.


## Pass 40 — router utility, load shift and Engram optimizer specifics
- Re-read TASK.md/CURSOR.md; five distinct queries covered recurrent MoE routing, router stability, Engram optimizer specifics and current training implementations; round 68 logged. Reopened four existing primary sources S04/S22/S33/S78; one new source S184 saved with full HTML/PDF.
- Current source corpus has 186 unique URL rows (181 opened, five inaccessible); 68 query rounds. Reopening primary Engram text confirms the 5x embedding LR/zero weight decay setup is the same from-scratch 26.7B regime already logged, not new D640-compatible guidance.
- New S184 counterfactual-route evaluation reports high-level load statistics can miss incorrect routing on fragile reasoning tokens; offline equal-compute route utility could augment c-stage router eval. This makes router evaluation checklist more specific, but no live per-expert telemetry or D640-matched experiment justifies a router objective/LR change.
- Revisited PID feedback S78 and continual MoE robustness S04: dynamic routing imbalance under data shifts matters, but evaluation is OLMoE/other MoEs; D640 has no approved data mixture switch, and these do not overturn seq512 cooldown. Search surfaces no more directly integrated recurrent+MoE+Engram result.
- Pass 40 changes post-coherence diagnostics, not live ranking. Topics unsaturated; final 3 search rounds still 0/3; M1 review, M2 and integration remain open.


## Pass 41 — sequence-length curriculum and implementation preflight
- Re-read TASK.md/CURSOR.md; five searches covered 256→512 training rationale, long-context continued training, variable sequence length, MoE capacity and eval. Round 69 logged. Opened/saved S185-S186 and full PDFs. Totals: 188 unique source URLs (183 opened, five inaccessible); 69 rounds.
- ACL 2025 long-context results support mixing quality short-context data with long content and evaluating after SFT using broad context tasks; this is a substantially larger adaptation and not a D640 cooldown recipe. DCLM 2K→8K used 120B tokens, four variable-length cycles and RoPE base change; not applicable to D640's 256→512 single-run resume. No rank change.
- Revalidated launcher safely on this host: `bash -n` passes; side-effect-free default preflight reports 16×256×32=131072 tokens/update; selected resume preflight reports batch16×512×16=131072, 8192 forward tokens; incompatible coalesce flag correctly fails. No remote host, process or GPU touched. Earlier CPU model smoke remains documented; this preflight checks wrapper arithmetic/config only.
- No conclusion-changing evidence for cooldown schedule; further sequence curriculum is c-only. Pass 41 is not a final round. Topics still unsaturated; final rounds 0/3, M1 review/result, M2 and integration open.


## Pass 42 — teacher-state and completion quality for KD
- Re-read TASK.md and CURSOR.md; five distinct searches targeted completeness/correctness filtering for teacher data, upstream on-policy KD, recurrent post-training, and current looped-model evidence; round 70 logged. Opened/saved new S187-S188. Reopened existing S27 (VLM completeness study); LREC source fetch timed out and is not counted.
- Corpus totals: 190 unique URL rows, 185 opened, five inaccessible; 70 search rounds. S27 already contained the VLM paper, so it was not duplicated.
- S187's controlled Qwen3-0.6B study finds post-training state distribution changes both improvement and retention: stress SFT forgets more, and OPD can exceed a degraded teacher. It supports retention and learner-generated-state coverage if testing OPD, but is not a recurrent/MoE/Engram recipe.
- Official TRL v1.14.2 DistillationTrainer docs expose on-policy student rollouts, chunked JSD, prompt-only inputs and completion termination/clipping telemetry; docs now identify v1.18.0 as newer. This is upstream API evidence, not proof of compatibility with D640's custom recurrent core/MoE/Engram/QAT.
- S27's VLM result reports incomplete teacher responses hurt OPD and completeness-filtering recovers performance; this is analogical. It reinforces keeping completeness/correctness screening and completion-rate monitoring on future synthetic teacher data, but does not change current post-coherence-only KD ranking or the seq512 cooldown. Pass 42 is not a final round; topic saturation and M1/M2/integration remain open.


## Pass 43 — resume semantics and schedule coupling
- Re-read TASK.md and CURSOR.md; five searches covered exact resume state, official Megatron/Transformers controls, interrupted-training reproducibility reports, and the already-known schedule/data interaction; round 71 logged. Opened/saved S189-S191; reopened S94. TorchTitan checkpoint page was a dead path in web and not counted as opened; retrieved official Megatron code and HF docs directly.
- Corpus totals: 193 unique URL rows, 188 opened, five inaccessible; 71 rounds.
- Official Transformers docs clarify skipped-data resume semantics; Megatron separates scheduler restore from explicit override. These reinforce that resumed scheduler/data state must be explicit; they do not establish D640 wrapper behavior. Local seq512 path remains the only vetted narrow resume switch, preserving existing schedule and token/update count.
- A first-person PyTorch DDP report describes residual nondeterminism despite restored optimizer/scheduler/RNG/data state, traced to kernels/autotuning/reducer topology. This is one user's report, not Tensor64 evidence; avoid claiming bitwise replay is guaranteed. Functional checkpoint loading, finite loss, restored LR/step/data position, and match-to-baseline metrics remain practical checks.
- Reopened S94: PT/MT data-schedule ranking can reverse under different LR schedules, reinforcing audit-first/no late mix change. No evidence supports altering D640's live data or scheduler. Pass 43 is not a final round; all topics remain unsaturated, M1/M2/integration open.


## Pass 44 — recurrence curricula, router-balance scope and systems tradeoffs
- Re-read TASK.md and CURSOR.md; five searches covered cooldown/data annealing, sequence-length curricula, recurrent continuation, MoE load-balance scope and real systems reports; round 72 logged. Opened/saved S192-S195; full HTML/PDF saved for S192-S193; OpenReview PDF S194 was readable in web but download was blocked (403), so relevant extracted passages are saved in its note; Slicing and Dicing opened at abstract only.
- Corpus totals: 197 unique URLs, 192 opened, five inaccessible; 72 rounds.
- S193 reports global-batch load balancing improved expert specialization and metrics vs microbatch balancing in much larger MoEs; changing micro→global after training began improved but did not match from-scratch global, and reversing global→micro degraded. This changes the c-stage router-loss experiment toward batch-scope ablations plus specialization/quality checks, but argues against a late D640 router-loss scope switch.
- S194 adds another architecture-conversion result for increasing recurrence-depth curriculum during dense-to-recurrent continued training; not applicable to fixed two-loop D640 cooldown. S192 reports 150/300M recurrent C4 pretraining gains, again architectural/from-scratch evidence only.
- S195 is a first-person 1T MoE systems report on Muon, context and group-limited routing. It is scale/hardware-incomparable; do not transfer its optimizer or route restrictions. No new safe (a) item and no rank change.
- Pass 44 is not a final round; topics and final 3×5-query saturation, M1/M2 and integration remain open. Source rows: 197 unique; 192 pages opened in reader; 5 search/open failures (one OpenReview PDF could not be saved locally).


## Pass 45 — post-hoc conditional memory and write-quality evidence
- Re-read TASK.md and CURSOR.md; eight distinct queries covered Engram adapters, table writability, low-bit memory and alternative conditional-memory training. Round 73 logged. Opened/saved S196-S200 and reopened S20, adding full low-bit paper HTML/PDF; source totals now 202 unique URLs, 197 opened, five failed/inaccessible, 73 search rounds.
- S196 (accepted Findings EMNLP 2026) reports Engram Adapter improves domain metrics while retaining 99.4–100.1% average OOD performance on Qwen3-4B/8B. Stronger candidate for post-coherence domain specialization than earlier isolated table edits, but its occupancy/gating architecture is not D640 and no code/independent reproduction was established.
- S197 reports that addressed-table edits can reproduce memorized completions while failing strict natural-question/complete-answer tests; archived Qwen/DeepSeek write cases are bounded, with no universal or D640 guarantee. This sharpens c-stage Engram test requirements: canonical generation, unseen question phrasing, exact complete answer, locality/interference and distribution drift separately.
- S20's author repo is Apache-2.0 but immature (2 commits, one star, zero open issues/releases); its low-bit fine-tuning CLI is shown on small models, while large DeepSeek/Qwen results are evaluation. Thus 4-bit Engram remains a post-coherence deploy/memory study with implementation gap, not an action now.
- No ranking change: existing seq512 cooldown remains top ready; all Engram write/adapter/quantization concepts stay c-stage and require coherent base plus matched controls. This is a conclusion-changing pass for c-stage evaluation and not a final saturation round. M1/M2/integration open.


## Pass 46 — implementation and user reports for conditional memory
- Re-read TASK.md and CURSOR.md; five searches checked Engram Adapter source/code status, low-bit implementation issues and independent memory-table/adapter experiences; round 74 logged. Opened/saved S201-S203. Totals: 205 unique URLs, 200 opened, five inaccessible; 74 query rounds.
- S196 remains the only primary evidence for the Engram Adapter research method; no author-maintained code/release or independent reproduction surfaced in this round. Do not call it production-ready. The individual HF S201 is a conventional LoRA memory-QA assistant, not conditional n-gram Engram; its reported benchmark is an adjacent comparison only.
- S202 reports synthetic memory-table portability that depends heavily on wording; S203 recounts a Llama1B table-only experiment and co-adaptation concern without quantitative validated findings. Both are reported, not confirmed; neither upgrades D640 applicability.
- The low-bit implementation remains Apache-2.0 research code with limited maturity and no visible community issue/user track record; it does not establish Tensor64 kernel/QAT support. Current c-stage slate remains conditional adaptation, strict table-writability evaluation, and quantization measured against coherent D640 controls. No rank change and not a final search round; M1/M2/integration and saturation remain open.


## Pass 47 — checkpoint averaging vs late decay evidence
- Re-read TASK.md and CURSOR.md; five searches covered checkpoint averaging under LR decay, QAT compatibility, expert alignment, tied recurrence and independent reports; round 75 logged. Opened/saved S206-S207; reopened S96 and existing checkpoint papers; one related MoE model-merging PDF was also opened (not yet integrated as a separate source note). Totals: 207 unique URLs, 202 opened, five inaccessible; 75 search rounds.
- S206 (ACL 2026) finds simple averaging gains are strongest under stable LR and sharply diminish during decay as checkpoint diversity contracts; synthetic variability/task-vector/cross-run methods add only modest gains in low-variability regimes. This reinforces deferring any late D640 averaging, and gives a concrete diagnostic (parameter/activation/checkpoint diversity) for future canaries.
- Its official repo (S207) provides reproducible merge/divergence scripts but is young research code, has no visible license or releases and no user validation. No D640 recurrent MoE+Engram+QAT support. Existing downstream stability evidence S96 is multi-model but non-QAT and not a direct parameter-merging safety proof.
- One MoE pretraining-merging paper opened in OpenReview also reports large WSD/MoE gains during stable phase, but its architecture/data are proprietary/unreleased and its PDF has no new D640 validation. It should be archived/cited in the next pass if it changes a conclusion.
- Checkpoint averaging remains c-only and post-coherence; no rank change. This is not a final saturation round; all required saturation, final rounds, M1/M2 and integration remain open. Failures: {failed}.


## Pass 48 — recurrence × MoE architecture/training evidence
- Re-read TASK.md and CURSOR.md. Seven distinct searches checked shared expert pools, recurrent universal transformers, recurrent routers, recurrence retrofit curricula, practical loop training, and reported cross-layer sharing; round 77 logged. Opened and recorded S208–S216 (including delayed correction for the MoE merge PDF opened in round 75); fetched primary pages where available.
- New evidence: MoRE, MoEUT, RMoE, and ACL GMoE each combine recurrence/sharing with MoE differently. Reported results are promising but come with nontrivial design changes (depth embeddings, attention+FFN expert layers, recurrent GRU routers, shared global experts/local experts and stop-gradient router logits). None is a recipe validated for the existing D640 recurrent core + MoE + Engram; they are c-stage architecture options, not safe single-run tweaks.
- Recurrent retrofit curricula and small looped-model report support measuring performance over a loop-count range and separating inner recurrence from outer curriculum/review. Small toy task and secondary summaries limit evidence. No ranking change; safe seq512 cooldown flag remains top (a).
- Totals: 216 unique source URLs including S208–S216 (209 opened; seven inaccessible; S208 was opened with web reader, although shell download returned 403); 77 search rounds. Not final saturation round; M1/M2 and integration open.


## Pass 49 — implementation maturity and artifact audit
- Re-read TASK.md and CURSOR.md. Five searches checked official MoRE, MoEUT, RMoE, GMoE and recurrence-retrofit code; round 78 logged. Opened/saved S217–S223. Official code confirms feasible research artifacts, but each candidate is a major architecture/retrofit rather than a no-risk schedule adjustment.
- MoRE's official code requires exact Transformers 5.1.0 plus Hopper/CUDA12.9 training; MoEUT needs specialized Triton/CVMM and its training authors explicitly characterize checkpoints as a 6.5B-token proof of concept; RMoE repo is small (3 commits); GMoE is GPT-2 based and minimal (2 commits). These limitations reinforce c-stage only. RMoE has no license surfaced in overview and small activity; do not adopt.
- Primary recurrence-retrofit abstract is not a direct model for further training the existing D640 recurrent core. No rank change; seq512 cooldown remains the top (a) candidate. This is neither a saturation round nor the final Web-round stage; M1/M2/integration open.
- Totals: 223 unique source URLs (216 opened; seven inaccessible); 78 query rounds.


## Pass 50 — data/LR coupling and MoE stability variables
- Re-read TASK.md and CURSOR.md; five distinct searches checked data-mixture/LR schedule coupling, MoE continual-pretraining routers, sparsity-dependent hyperparameters, router z-loss and a major final annealing example; round 79 logged. Opened and saved S224–S230.
- S224 makes data mixing and LR timing a coupled choice, but it studies PT→MT shifts, not our unchanged D640 recipe. S228 shows Llama's final data adjustment is precedent, not a transferable prescription. For any future D640 mix change, need matched validation and preserve intended LR trajectory; no mid-run data anneal recommended now.
- S225 reports high-scale MoE CPT router robustness across distribution shift; S226 finds LR/batch optima depend on sparsity/activation ratio. These do not warrant router LR, balancing loss or z-loss changes without local route/logit/instability evidence. S227 and S229 confirm z-loss mechanism/formula but do not set a D640 coefficient. Seq512 remains the only ready single-run change.
- Totals: 230 unique URLs (223 opened; seven inaccessible); 79 query rounds. No rank change; not final search saturation, M1/M2/integration open.


## Pass 51 — direct recurrent + MoE + conditional-memory leads
- Re-read TASK.md and CURSOR.md. Seven distinct searches targeted the exact architecture intersection and surfaced primary studies/artifacts missed by earlier broad searches; round 80 logged. Opened/saved S231–S236. This is a conclusion-advancing pass: exact combined architecture examples exist, so earlier “no combined implementation found” statements are superseded.
- S231 provides direct, controlled same-model 48-layer MoE+native N-gram memory continual update evidence: memory-only table updates reduce general representation drift versus LoRA, but learn new tasks less strongly and suffer old-task interference. It supports a post-training concept for D640 only after coherence: freeze recurrent core, experts/router, readout and train only addressed Engram rows, evaluate both base retention and new answer/phrase behavior/interference. It does not validate our exact architecture/training context.
- S232/S233 show offline Memory Grafting gains over matched MoE and vanilla Engram in 0.92B/2.8B models; this is architecture/data-heavy and c-stage only. S234 OLMo RFC reports integration/testing across attention/RNN and dense/MoE and limited 600M stability results, but explicitly says no benchmarks yet; S235/S236 provide self-reported recurrent+MoE+Engram implementations with no independent validation. These source families materially narrow the gap but do not establish a ready safe D640 change.
- Update shortlist: b-stage memory-only Engram adaptation now merits ranking above experimental Engram adapter approaches (retention advantage with interference caveat). (a) seq512 cooldown remains only ready action and top immediate implementation. No live run touched.
- Totals: 236 unique source URLs (229 opened; seven inaccessible); 80 query rounds. Passes 78-80 are not the final three saturation rounds because searches still surfaced material leads. M1/M2/integration open.


## Pass 52 — closest first-party recurrent-MoE-Engram analogue
- Re-read TASK.md and CURSOR.md. Five distinct searches targeted Qwen3.8 recurrent hybrid architecture, native Engram placement and forward-only writes; round 81 logged. Opened/saved S237–S242 (S242 is duplicate mirror of S238 and not an independent source).
- Key narrowing: the Qwen3.8-Flash-Next report is a close architectural analogue: repeated Gated DeltaNet recurrent layers, MoE per block, and a native n-gram memory table. It confirms combined recurrent + MoE + conditional-memory architecture at scale; Qwen's optimizer/architecture/data and training recipe cannot be transplanted to D640. Prior broad “no combined implementation” is corrected by S234/S235/S237.
- Delta N-gram (S238) is a new direct post-training method on that exact architecture: immutable native table plus sparse delta write. Despite write-chain stability/retention, it fails paraphrased retrieval and shows global drift from a few hot format rows, with negative unseen-task acquisition. Therefore treat it as promising, not ready; its cheapest gate is held-out cross-position/paraphrase retrieval and hot-row drift, no D640 write until coherent. Existing table-only adaptation remains less speculative but interference caveat stands.
- No changes to ranking: (a) seq512 cooldown remains top ready and implemented; (b) table-only update after coherence is a candidate; (c) Delta N-gram, Memory Grafting, architectural changes remain post-coherence.
- Totals: 242 unique source URLs (235 opened; seven inaccessible); 81 search rounds. Search round uncovered material evidence, so it is not part of final saturation set. M1/M2/integration remain open.


## Pass 53 — Qwen3.8 table-training and memory-edit boundary checks
- Re-read TASK.md and CURSOR.md. Five new searches covered Qwen's optimizer partitioning, table placement/size ablations, native Engram integration details, end-user table edits and table-head pruning; round 82 logged. Opened/saved S243–S247 and reopened primary Qwen report S237.
- Qwen's report (S237) says increasing table vocabulary lowers loss but downstream accuracy saturates; at fixed budget its loss-optimal split differs from accuracy-optimal, and multi-layer placement has no consistent downstream advantage. Thus more Engram rows or layers are not safe assumptions for D640. The Qwen-specific Adam/no-weight-decay table optimizer, Muon backbone and global balance are an optimizer co-design, not portable values.
- User report S245 suggests table edits may be trigger-specific and paraphrase transfer needs multi-context exposure; keep reported status and demand phrased prompts, collision/locality and unrelated-task NLL. Table-only memory adaptation ranks as b-stage only post-coherence; it is not ready in current model. S246/S247 are deployment quant/pruning leads with no training effect proof.
- No ranking change. Safe (a) seq512 cooldown remains top. Totals: 247 unique source URLs (240 opened; seven inaccessible); 82 search rounds. Research is not saturated: query round revealed new post-training methods and limitations. M1/M2/integration open.


## Pass 54 — Qwen recipe portability and n-gram allocation confirmation
- Re-read TASK.md and CURSOR.md. Five queries rechecked Qwen training LR/optimizer categories, memory budget/placement, global MoE balance and public training-code reproducibility; round 83 logged. Opened official repo S248 and revisited S237/S240/S241.
- No new D640-ready concept. Qwen report reiterates table-size loss/accuracy divergence and optimizer/architecture co-design; official materials expose model/report and downstream framework integration but not a directly portable full-scale D640 recipe. SFT implementation support is not equivalent to a validated training prescription. This is the first no-new-candidate pass after the pass-52/53 Engram-specific discoveries; continue tracking this topic.
- No ranking change. Totals: 248 unique source URLs (241 opened; seven inaccessible); 83 search rounds.


## Pass 55 — looped-MoE training recipes and recurrence-specific post-training
- Re-read task and cursor; five distinct queries checked looped MoE, practical loop training stability, elastic loop depth/route replay, and recurrent self-distillation; search round 84 logged. Opened and saved primary sources S249–S252 with PDFs.
- S249 LoopMoE reports token-matched 3B/9B gains, but it redesigns the architecture and reports single-seed runs; rank as (c), not a safe D640 modification. Its analysis warns that residual-gating an MoE output can perturb routing calibration.
- S250 Closing the Loop shows explicit exit-gate collapse can leave LM loss apparently normal; monitor gate/loop-use telemetry where D640 exposes it. Its from-scratch model has a dedicated exit gate, so do not transplant its KL or warmup values to D640. This provides diagnostic rationale, not a new (a) intervention.
- S251 reports first-loop route replay in elastic-depth MoE reduces update time 11.7% with no measurable accuracy change in that setup; candidate only for a post-coherence measured route-replay canary. S252 introduces cross-loop self-distillation on Ouro; source says code/checkpoints are forthcoming, so not ready for D640.
- No top-rank change: seq512 cooldown remains the only supported single-run change. Totals: 252 unique source URLs (245 opened, seven inaccessible); 84 search rounds. This is conclusion-changing for the (c) research list, not a final saturation round.
- M1/M2/integration remain open; no live model/process or protected GPU touched.


## Pass 56 — recurrence diagnostics and route-replay scope
- Re-read task and cursor; five queries checked recurrence utilization observability, Gated DeltaNet diagnostics, loop-route replay, and training/inference router alignment; round 85 logged. Opened S253 and revisited S23/S25; the ELR mirror reader returned 403 and is not counted as opened.
- S253 Rollout Routing Replay reduces route mismatch in MoE RL by replaying inference routes during training. This is a third, distinct thing from S251 cross-loop expert-route reuse: do not merge route replay mechanisms. D640 currently targets teacher-text CE + KD, not the rollout-based RL setup; no (a) rank change. Add only as a lower-readiness post-coherence RL option contingent on measured route divergence and suitable rollout infrastructure.
- Reopened S23 finds recurrence may aid reasoning while harming knowledge, and S25's recurrence-equivalence metric can move opposite validation loss under truncation. These reinforce dual task/knowledge metrics and matched-compute diagnostics; no D640 transfer guarantee.
- Totals: 253 unique source URLs (246 opened; seven inaccessible); 85 search rounds. This is not a saturation round: it uncovered a distinct training/inference routing intervention. M1/M2/integration and remaining topic saturation are open.


## Pass 57 — implementation surfaces, recipe transfer, and negative evidence
- Re-read task and cursor; five queries checked official router replay hooks, recurring-MoE implementations, official MoE resume settings and independent loop-training reports; round 86 logged. Opened/saved S254–S257.
- S254 shows an upstream Transformers hook can record/replay expert indices while recomputing live route scores, but requires a router-family-specific monkey patch; it creates an experimental seam, not D640 turnkey support. S253 remains RL-only, S251 remains recurrent cross-loop replay.
- S255's Ouro training recipe confirms recurrency is embedded in multi-stage from-scratch schedules; its own matched-condition results include a baseline advantage over looped model, a relevant negative case. S256 reports a narrow 3-seed toy study where more loops cost more block passes and lag at fixed block-pass budget; not general LLM evidence.
- S257 confirms optimizer-layout changes can invalidate full optimizer resume, with explicit reinitialize guidance for incompatible MoE layouts. It reinforces no mid-run architectural/optimizer layout change, not the seq512 flag which preserves model/optimizer structure.
- Totals: 257 unique URLs (250 opened; seven inaccessible), 86 search rounds. Findings reinforce (c) gates and risk but no change to top-ready (a). This is not final saturation; M1/M2/integration open.


## Milestone status correction after pass 57
- M1 was fired on 2026-11-16 as recorded in the M1 milestone block between passes 18 and 19; queue file `t64/66-t64-recipe-next-draft.md` and integration-item comment already exist. Do not enqueue a duplicate. Web result/review not yet observed. M2 is not fired until GOAL saturation.
- Passes 55–57 do not count as final search rounds; each surfaced new source or new operational boundary.


## Pass 58 — teacher-text quality and policy-provenance distillation
- Re-read task and cursor; five queries checked teacher-response faithfulness, token KD vs SFT, student rollout policy mismatch, and agent-context provenance; round 87 logged. Opened/saved S258–S261 with PDFs where available.
- S258 materially refines any future on-policy distillation option: compare teacher/student top-k overlap first; in its 17 reasoning model pairs Semi-OPD often wins for low-overlap pairs while OPD needs high overlap. This is not evidence to replace existing D640 offline teacher-text CE + top-32 KD; it adds a preflight metric and cached-student-rollout comparator if (b) is reconsidered.
- S259 finds KD's benefit depends on teacher strength and data regime; S260 supports correctness+faithfulness auditing of teacher examples; S261's two-level policy provenance is specific to agent interactions. Together these reinforce a quality-gated teacher-text baseline rather than adopting a new online method for single-turn D640 SFT.
- No rank change: (b) current D640 path stays first post-coherence choice; require faithful teacher texts and coherent base. (a) seq512 cooldown unchanged. Totals 261 unique source URLs (254 opened; seven inaccessible), 87 rounds; no saturation. M1 Web review, M2, integration pending.


## Pass 59 — QAT/cooldown coupling and MoE memory-path boundaries
- Re-read TASK.md and CURSOR.md. Five queries (round 88) targeted checkpoint averaging/alignment, QAT with cooldown, optimizer–quantization interaction and practical MoE memory pathways; opened and saved S262–S265.
- S262 reports gains from fusing 4/6-bit QAT with LR cooldown, but only in schedules that explicitly allocate FP/QAT fractions; it does not support switching the in-flight D640 model to QAT at cooldown. S263 independently reports optimizer rankings can change under QAT; no safe optimizer/resume prescription transfers. Therefore keep QAT as an explicitly planned post-coherence/deployment branch, not an immediate (a) action.
- S264 confirms an upstream PyTorch QAT workflow exists, but its Llama3 results are not D640-specific. S265's MoE expert streaming pathway is gated to other architecture families and trades memory for extra expert reads, changed numerical base, and unproven throughput; it is a negative transfer, not an averaging candidate. No rank change: seq512/coalesce1 cooldown remains top-ready (a).
- Totals: 265 unique source URLs (258 opened; seven inaccessible); 88 search rounds. Round 88 surfaced a QAT schedule candidate, so it is not a final saturation round. M1 Web review, M2, integration pending.


## Pass 60 — quantized MoE routing, Engram table compression, and soups
- Re-read TASK.md and CURSOR.md. Five distinct queries (round 89) targeted recurrent/MoE QAT, checkpoint averaging, router calibration and Engram table precision. Opened/saved S266–S273; two URLs were already in corpus (S269 router calibration paper, S271 PMLR model soups) and were not duplicated in SOURCES.tsv.
- S266 adds a materially relevant PTQ option: ExpertQuant identifies near-neighbor expert rank flips and reports calibration-only MoE router alignment gains. It is still a not-yet-released under-review paper with anonymous authors and no code pointer; put only in a post-coherence inference-PTQ comparator, not training or cooldown. Existing S269 independently reinforces router/expert mismatch after expert edits.
- S273 reports 2-bit conditional-memory compression for n-gram tables, not learned D640 Engram updates; compression must be measured against retrieval KL, cross-context use and actual supported table kernels. SoCE (S268) can improve some benchmark-weighted soups, but exhibits severe capability regression for other merging strategies and uses post-trained aligned checkpoints. S270 is Llama-only; S272 offers a real project-cost report (5P per simple aligned average) but no D640 validation. These do not justify averaging D640 checkpoints now.
- New potential c-stage gate: if deployment quantization is needed, preserve full-precision router/reference top-k decisions and compare dense/ExpertQuant PTQ on fixed prompts; do not conflate this with training-time router LR/z-loss. No immediate ranking change: seq512/coalesce1 cooldown remains the only ready (a) action.
- Totals: 271 unique URLs (264 opened; seven inaccessible), 89 query rounds. Round 89 added new MoE PTQ and Engram compression candidates, not saturation. M1 review, M2, integration pending.


## Pass 61 — deployment-ready Engram and MoE quantization pathways
- Re-read TASK.md and CURSOR.md. Five distinct searches (round 90) examined table-quantization code availability, MoE PTQ artifacts, recent user reports and checkpoint averaging. Opened and saved S274–S281, including primary PDFs for all four new papers.
- New confirmed implementation boundary: vLLM's official Engram runtime supports packed MXFP4/FP8 tables only for checkpoint-declared DeepSeek V4.1 and Qwen4Exp PLE models, with ~200 GB/104 GB table examples. It is real deployment support, not evidence that D640's Engram tensors or recurrent trainer can use those formats.
- MoE quantization now has a broader candidate family: ProQuant, EAQuant, VSRAQ, ExpertQuant, and MoEQuant. Independent sources agree that expert calibration coverage and router top-k/rank consistency matter; ProQuant adds a warning that direct router fine-tuning can drift and calibration gains need not transfer to generation. The NVIDIA tool's docs distinguish tested from merely supported distributed routes. These are inference PTQ paths only, not changes to D640's live optimizer.
- Separate the concepts: frozen-base expert augmentation (S277) is an architecture edit; router-only fine-tuning is distinct from preserving router decisions during PTQ; neither should be mislabeled as safe single-run cooldown. No rank change: seq512/coalesce1 remains the only ready (a) change.
- Totals: 279 unique URLs (272 opened; seven inaccessible), 90 query rounds. Round 90 surfaced current runtime support and multiple PTQ methods; it is not a saturation round. M1 review, M2 and integration pending.


## Pass 62 — real quantization artifacts and gate-aware Engram storage
- Re-read TASK.md and CURSOR.md. Five targeted queries (round 91) checked runtime support, repositories/releases, tool docs and user evidence; opened/saved S282–S289.
- S287 adds a new conditional-memory deployment candidate: GateRQ uses the learned lookup gate to allocate residual precision and reports strong table-memory/throughput improvements with small but nonzero PopQA loss. D640 gate distributions and hashed-table kernel compatibility are unknown, so put it after coherence only; S273's uniform shared-trellis compression and GateRQ are distinct schemes.
- Official vLLM Engram source (S282) confirms host offload/MXFP4 modes, but S285 documents hardware/backend gaps; HF generic MXFP4 support (S288) is not Engram table-format support. Beam's independent deployment report (S289) preserves FP32 router and matched task calibration, reinforcing a router/high-value-route audit for any D640 PTQ.
- EAQuant's official repo is MIT-licensed, released in 2025 and includes a Pangu integration, but provides no D640 support proof; NVIDIA ModelOpt contains broad recipes with model-specific status and vLLM integration. Both are potential post-coherence PTQ baselines, not training edits. No live-run ranking change.
- Totals: 287 unique URLs (280 opened; seven inaccessible); 91 search rounds. Pass 91 added GateRQ and deployment cases, so unsaturated. M1 review, M2 and integration remain pending.


## Pass 63 — GateRQ implementation scope and MoE PTQ failure reports
- Re-read TASK.md and CURSOR.md. Five queries (round 92) checked GateRQ code, MoEQuant artifacts, official PTQ issues and user-reported PTQ failures; opened/saved S290–S297. Two indexed skill pages returned 404 and are logged as inaccessible; the OpenReview MoEQuant attachment returned 403 to shell, while the full same paper is saved under S281.pdf.
- GateRQ's own implementation section materially narrows readiness: native implementation patches vLLM 0.30 for DeepSeek only; other model results are emulated. It therefore stays low-risk only as a post-coherence reproduction, not as a general vLLM feature or portable D640 memory converter.
- ModelOpt user issue #732 confirms expert calibration coverage can be missing when routes are sparse; the documented calibration workaround forwards through all experts but restores original top-k output. Issue #1926 reports a real fold/export crash on custom MoE quantizers, so pinning a version and roundtripping a small checkpoint are required. ModelOpt changelog documents active fixes and Apache-2.0 release.
- MoEQuant's official conference attachment/publisher mirror duplicates the primary source saved as S281, not independent evidence. No ranking change. Totals: 295 unique URLs (286 opened, nine inaccessible), 92 logged rounds. Round 92 surfaced real implementation failures/scope, not final saturation.


## Pass 64 — optimizer-aware MoE and router/calibration checks
- Re-read TASK.md and CURSOR.md; searched five exact-architecture/neighboring method families in rounds 93 and 94, including English and Chinese terms. Opened/saved S298–S307; S187 counterfactual-routing paper was already captured and is a duplicate URL.
- MESH (S298) introduces hidden temporal momentum for sparse expert updates after direct stateless Sinkhorn failed in its controlled 110M MoE setup. This is a credible new memory-saving optimizer candidate for a later isolated c-stage experiment, but changes optimizer state/update semantics and reports a modest eval-loss gap; do not transplant at live resume.
- The long-context MoE scheduling paper (S299) bounds four disjoint system memory peaks, not learning quality; only consider if telemetry identifies a D640 peak. CE-guided routing (S303) and counterfactual routing (S187) motivate router-only post-coherence diagnostics/experiments, not current run changes.
- GPTQModel primary docs/release (S300/S302) clarify routing bypass is for calibration and restores the original sparse forward, while top-k override and bypass are model/lifecycle-specific. Community Qwen tie report (S304) warns numerical route disagreements can occur at BF16 ties. This sharpens post-coherence quantization gate; no (a) ranking change.
- Ready action remains seq512 cooldown resume with unchanged effective tokens/update. No live run or GPU touched.
- Totals: 280 unique URLs (271 opened, nine inaccessible; 305 ledger rows including duplicate URLs); 94 search rounds. Rounds 93–94 found new relevant candidates, so not final saturation rounds. M1 already fired; M1 review, M2 and integration remain open.


- Counting audit: prior cumulative pass totals used ledger-row counts as unique URLs. SOURCES.tsv currently has 305 rows but 280 unique URLs (271 opened, nine inaccessible); pass 64 and cumulative summary corrected to URL-unique counts.


## Pass 65 — optimizer families and training-systems breadth
- Re-read TASK.md and CURSOR.md; round 95 used five distinct English/Chinese queries across expert optimizer state, in-backward updates, routing-error supervision, and topology-aware placement. Opened/saved S308–S313; MESH, CE-guided routing, and counterfactual routing were reopened from S298/S303/S187.
- New MoE optimizer candidates materially expand c-stage shortlist: Sonar-MoE (S308) updates batched expert weights during backward and reports 19–22% memory savings with tight loss parity, but exact equivalence depends on no expert clipping and D640 custom path is untested. SkewAdam (S310/S312) strongly reduces optimizer state, with a study-specific quality comparison; author/user thread (S313) is not independent confirmation. ExpertMuon-Compass (S311) targets expert-update alignment under nonstationary routing/data, but is Muon-specific. None is a safe AdamW checkpoint resume.
- TAOT (S309) is a distributed replica-placement optimization and not relevant to this single-GPU live run. Existing MESH and routing ideas remain post-coherence only. No change to top ready (a) sequence-512 cooldown action.
- Totals: 286 unique URLs (277 opened, nine inaccessible; 311 ledger rows including duplicates); 95 rounds. New relevant methods surfaced; saturation not met; M1 review/M2/integration still open.


## Pass 66 — optimizer transfer-depth and router-history negative control
- Re-read TASK.md and CURSOR.md; rounds 96–97 used five distinct queries each across expert optimizer implementation, sparse-gradient evidence, router history and SFT preservation; opened/saved S314–S329 (PDFs S314.pdf/S320.pdf). Reopened source pages already registered as S187, S298, S303, S308, S310–S313, S317.
- SkewAdam depth audit: official repo is MIT but last commit 2026-09-10, 14 stars, zero open issues; README says 10k steps/82M tokens, one H200, 128 top-2 experts, single-run main table, deliberately shallow model and untested multi-layer state tiering (S310/S312/S315-S316/S324-S325). Thus retain only as promising post-coherence optimizer study, not a transfer-ready optimizer.
- Sonar-MoE memory/step claims are conditioned on clipping semantics; guessed code repository is 404 and no issue/user adoption found (S308/S317/S318/S322). Not currently implementation-ready.
- New post-training framework: long-tail-preserving condenser experts reports SFT gains while avoiding global balance pressure (S84). This adds an architecture-changing c-stage candidate, not drop-in D640 SFT. ϕ-balancing (S320) is a potentially useful population-level alternative to noisy mini-batch load-balance losses, but requires a changed auxiliary objective, matched D640 test, and stable route/capability checks.
- Important correction: residual expert-history structure is predictive in frozen models, but the authors' experiment index reports XEC cache control NOT_PROMISING; predictive structure alone is not actionable routing signal. EPD is frozen/eval directional exploration. Do not rank expert-history policy ahead of actual heldout route-utility tests (S314, S319, S327-S329).
- Small public reproduction S321/S326 illustrates topology/shape-specific speed and outcome variation; no safe direct D640 inference. Immediate ranking remains unchanged: seq512 cooldown is the only ready (a) action.
- Totals: 302 unique URLs (292 opened, 10 inaccessible; 327 ledger rows including duplicates), 97 rounds. Rounds 96–97 found new candidates, so no saturation. M1 already fired; review/M2/integration remain open.


## Pass 67 — Engram utility checks, official balancing record, and reproduction depth
- Re-read TASK.md and CURSOR.md; three logged 5-query rounds used fifteen distinct queries over optimizer reproduction, Engram downstream/lookup utility, recurrent self-distillation, φ-balancing and ExpertCondenser; newly opened/downloaded sources S330–S342 plus official PMLR PDF S332.pdf. Existing sources S63/S67/S183/S260 were reused.
- Official ICML/PMLR publication record confirms φ-balancing's population-level objective and EMA/mirror-descent update (S332; paper PDF saved); its architecture/objective change remains (c), not a live router-loss substitution.
- ExpertCondenser's official Apache-2.0 implementation supports DeepSeek V2, OLMoE and Qwen2-MoE-specific patches and changes router/condenser structure; repo is small (5 stars, 21 commits, pushed 2026-09-21) and has no independent substantive user report (S333–S335). Keep as post-coherence SFT candidate, not D640 drop-in.
- Independent Engram replication remains material negative evidence: substantial held-out perplexity reduction did not improve HellaSwag/PIQA/ARC; forum builder discussion recommends lookup-zeroed evaluation and per-token hit rate as cheap leakage/utility checks (S63,S339). This strengthens evaluation gates for Engram but does not justify an in-flight model intervention.
- Optimizer benchmark's official repo offers reproducible 520M-MoE experiments, but an open user issue reports AdEMAMix reproduction discrepancy despite detailed config (S330,S331,S336-S338,S340); optimizer-state changes remain post-coherence only.
- No rank change: seq512 cooldown/coalesce1 resume remains the only supported (a) item; no model/coherence status or live-run action changed. Current evidence adds review/evaluation cautions but no alternative ready action.
- Count audit after this pass: 318 unique URLs; ten explicitly unavailable; 308 opened; 99 logged search rounds. Ledger row count is higher because URLs are reused across passes. New official paper/repo pages and user reports are saved; totals are URL-unique, not line counts. This is not a saturation/final-search round set: new implementation and reproduction evidence surfaced. M1 review, M2 and integration remain open.


## Pass 68 — recurrent-code readiness and Engram-compression alternatives
- Re-read TASK.md/CURSOR.md; one new five-query search round checked Engram utility/ablation, scalable lookup, KD teacher strength, recurrent-code releases, and MoE-SFT alternatives; saved new sources S343–S354 and PDFs S343/S344/S345/S348. Reused existing S63/S67/S133/S183/S260.
- TN-gram (S343) proposes CP-factor sharing to represent n-gram tables with fewer parameters and reports slightly better loss than baseline Engram in its setup, but explicitly says its current implementation is not wall-clock optimized; no official code was found. Architecture and kernel changes make it a post-coherence ablation only. Official ACL 2026 DSE paper S344 is the same DeepSeek conditional-memory research now formally published, not independent small-scale confirmation; 27B evidence does not transfer to D640.
- New primary code-depth evidence: xLLM-Loop Part II is Apache-2.0 with dense/MoE Huginn training, 49 checkpoints, and an official distilled-prefill path (S133,S346,S351). The prefill student uses teacher-hidden-state MSE plus coda KL to cut prefill cost; it is not task-reward/cross-loop OPD, requires a different architecture/toolchain, uses restricted/private parts of training mixture/cache, and its paper ran H200s. It upgrades future recurrent evaluation tooling but not D640 post-training readiness.
- Cross-Loop Query Handoff (S348/S349) provides a CPU-checkable frozen-record evaluator and exact code for synthetic query-transfer diagnostics; paper reports weak/partial natural-QA transfer and does not train new weights. MIT repo has one star/two commits/no external issues. Use only as c-stage diagnostic inspiration, not a D640 route edit.
- Strong Teacher Not Needed v2 (S345) adds NeurIPS 2026 pretraining evidence that weaker/equal teachers can help if LM/KD mixture is tuned, while stronger or overtrained teachers can saturate/reverse gains; this is not instruction-posttraining evidence and gives no live D640 coefficient. Existing quality-gated post-training baseline remains.
- No rank change: sequence-512 cooldown remains only ready (a) action. For (b), wait for coherent model and validate teacher data. New sources materially enrich (c) alternatives/implementation boundary; this is not saturation. M1 review, M2 and integration remain open.


## Pass 69 — checkpoint-merging controls, QAT transition, and router evidence
- Re-read TASK.md/CURSOR.md; ran two five-query rounds over recurrent checkpoint averaging, MoE merging/telemetry, QAT, and loop convergence; opened and saved S355–S358, reusing the already indexed toy-loop article and GPT-2 MoE paper while adding the full-text HTML, official PyTorch QAT page, and ICLR 2025 MCDC paper.
- The tiny looped-transformer report reiterates that fixed shared block-pass budgets also change optimizer updates (8 loops: 10 updates vs 80 at one loop), so any recurrent depth claim needs separate matched-update and matched-compute comparisons; task is symbolic and scale is 54k parameters.
- The full-text MoE design study shows token-level routing outperforms sequence-level routing in its GPT-2-small setup, but authors warn about generalization. No implication to alter D640’s detached previous-token router; it strengthens route-granularity and per-token quality measurement for later controlled comparisons.
- Official PyTorch QAT article reports warmup before fake quantization helped its dense Llama fine-tuning; it provides no evidence for recurrent/MoE checkpoint averaging or changing D640’s QAT-from-step-zero setup. ICLR MCDC “MiX” routes among separately specialized MLP experts and is not averaging adjacent snapshots of the same recurrent/QAT model. Averaging remains deferred.
- No rank change: seq512 cooldown remains the only ready (a) intervention; no current D640 run/process/GPU touched. Sources do not establish loop depth convergence or model-soup compatibility for D640.
- URL audit after pass 69: 332 unique URLs (318 accessible source contents, 14 unavailable/restricted attempts by ledger description); 358 source-ledger rows including revisits/duplicate URLs, 103 five-query search rounds. Earlier totals had inconsistent treatment of restricted pages; this count uses unique URLs and flags unavailable attempts separately. The two rounds here surfaced useful refinements, so neither is marked final. M1 review, M2 and integration remain open.
- Next: resolve remaining direct empirical gates for data annealing and router/Engram LR, then check optimizer-state/checkpoint and data-quality/user reports; preserve all topics unsaturated pending independent two-pass stability.


## Pass 70 — late-data annealing and router/LR transfer audit
- Re-read TASK.md/CURSOR.md; one five-query round searched for continued-pretraining data/LR co-design, router/Engram parameter groups, z-loss and data repetition. Reopened/saved official sources S359–S362; all four URLs already existed in the source corpus (S03/S29/S33/S95), so no unique URL or candidate added.
- S95’s data-schedule study confirms timing preference reverses with LR schedule: with decaying LR, earlier mixing of mid-training data beat reserving it to the end; with constant LR, the comparison reversed. It supports joint schedule design, not D640’s mid-run data switch. S29 and this study together retain “audit first, no unverified data anneal.”
- Large-MoE CPT evidence (S03/S361) finds router robustness across shifts for tested balanced routers; it cannot establish D640’s local route health but further discourages speculative router/LR changes. Grouter’s 0.001 z-loss is an architecture/baseline-specific recipe, not a D640 sweep (S33/S362). No Engram-specific parameter-group result found in this round.
- No ranking change: sequence-512 cooldown remains only ready (a); safe data mix, router LR or z-loss mutation is not supported. No live state touched.
- This round adds no unique source URL and does not establish topic saturation. The dataset/LR and router/LR topics remain actionable unknowns pending D640 byte/exposure receipts and telemetry.


## Pass 71 — Engram and router learning-rate transfer
- Re-read TASK.md/CURSOR.md; one five-query round searched table optimizer ablations, router/expert LR groups, Engram rationale and reproductions. Opened/saved S363–S366; only MoE-Bench adds a new source URL, with S364/S365/S366 revisiting existing pages.
- MoE-Bench reports router-LR reductions worsen load-balance metrics in its OLMoE/DeepSeek fine-tuning study; late router freezing performed better in the reported efficiency-oriented setup. This is not pretraining evidence and does not validate a D640 LR/freeze change; it makes generic “lower router LR” advice less defensible.
- Engram independent project lists AdamW8bit and 50x table/backbone LR in full-finetune setting (1e-5 vs 5e-4), differing from DeepSeek’s 5x recipe; no controlled ratio ablation, both unquantized/full-BF16, and model/task/optimizer differ. Official issue #9 remains unanswered. Thus neither multiplier is transferable.
- New router-ensemble paper is underparameterized image/tabular MoE only; same as S83 and not checkpoint averaging. No ranking change: seq512 cooldown only ready; no live modifications.
- Pass 71 interim audit had 366 source rows/334 unique URLs; the cumulative ledger is corrected below. New source is an adjacent fine-tuning study, not D640 transfer; saturation and M1/M2/integration remain unresolved.


## Pass 72 — router-LR variance and telemetry-tool depth
- Re-read TASK.md/CURSOR.md; one five-query round plus three-query follow-up searched MoE-Bench provenance, router LR reports, user experience, and analysis alternatives. Opened/saved S367–S378 (including two restricted web attempts; metadata was separately checked through read-only `gh api`).
- Conflicting empirical/router regimes: MoE-Bench fine-tuning found lower router LR worsened balance, while an ultra-sparse-MoE author report found 0.1x LR improved some layers/benchmarks but left early collapse and no validation-loss benefit. Both are architecture/task-specific; neither changes D640’s no-LR-intervention stance.
- MoE-Bench software profile: README supports per-layer/domain entropy and collapse stats; the repo is Apache-2.0 by LICENSE, pushed 2026-10-21, 16 stars, zero forks/issues, API license field says NOASSERTION. Discussion #3 is a first-person report of entropy improving but only +0.3pp on 12-subject MMLU with overlapping intervals; maintainer explicitly treats downstream as unproven. Thus the toolkit may inspire a cheap post-coherence route diagnostic, but is not a D640 drop-in and its L_div objective is not recommended.
- Additional HF artifact publishes router checkpoints but says its LR was not swept and PEFT arms are unmatched; no LR conclusion. OLMoE routing-adaptation repo is Apache-2.0 but architecture-specific.
- No ranking change: seq512 cooldown remains only ready action. This pass creates one low-confidence post-coherence evaluation idea only. No live run touched.
- Corrected ledger audit: 378 source rows, 345 unique URLs (revisits count separately; restricted attempts recorded); 107 logged search rows (round 106 had five queries, follow-up was only three queries). M1 review, M2 and integration remain open; no saturation.


## Pass 73 — recurrent depth scaling and stability evidence
- Re-read TASK.md/CURSOR.md; one five-query round searched matched-compute loop depth, recurrent BPTT/truncation, stability and user/code evidence. Opened primary papers S379–S382 and retrieved/saved full HTML as S383–S386. All papers were already indexed in earlier candidate discovery, so URLs repeat; pass advances direct empirical depth and gradient-allocation evidence.
- New full-BPTT scaling study (nearly 600 runs) reports full BPTT through fewer loops beats truncated-backprop settings at matched compute; with size free, two fully trained loops form the strongest looped setting. It favors retaining D640’s full recurrent gradient path, not truncating as a memory shortcut; D640’s 2 physical layers × 5 groups × 2 loops plus MoE/Engram/QAT is outside the study.
- Direct recurrent recipes also flag exit-gate collapse as invisible in LM loss and show per-token convergence depth heterogeneity. This elevates a future per-pass/per-token diagnostic: record state/output delta or successive-pass KL and exit/load traces, and verify quality at matched average compute. Single 135M seed / proxy FLOPs are not realized serving-speed claims.
- Iso-depth scaling estimates recurrence is sublinear in effective parameters (φ=.46); truncation lowers φ, whereas hyperconnections raise it in that study. Treat as a c-stage architecture/evaluation signal, not live edit. No change to top ready seq512 cooldown action.
- Totals: 386 source rows, 349 unique URLs, 108 five-query search rounds; source IDs and search ledger above. New direct recurrent results advance topic evidence; saturation and web milestones/integration remain incomplete.


## Pass 74 — recurrent scaling code and implementation depth
- Re-read TASK.md/CURSOR.md; one five-query round looked for official runnable code, license, recent activity and user reports for the recurrent scaling results. Opened/saved S387–S390; `Truncate-or-Not` is MIT, Megatron-based, with independent forward/backward loop CLI controls; 7 stars, 1 fork, pushed 2026-10-20, no open issues. `depth-recurrent-convergence` is MIT and publishes full logs/diagnostic scripts; 1 star, 0 forks/issues, last push 2026-07-15.
- No external user/reproduction reports were found for either repo. These are useful primary reproducibility artifacts, not established upstream dependencies or D640-ready implementations. Their dependencies, optimizer and data pipelines differ; keep as reference implementations for matched-compute BPTT and convergence diagnostics.
- Cross-pass correction: Pass 73’s own line said 349 unique URLs; actual ledger was 351 unique after its eight rows (386 total). Pass 74 audit: 390 rows, 355 unique URLs, 109 search rows.
- No rank change: no code/library recommendation for live D640; seq512 cooldown stays only ready action. M1 review/M2/integration remain open; no topic saturated.


## Pass 75 — recurrent retrofit negative result and paper/code triangulation
- Re-read TASK.md and CURSOR.md; one five-query round searched for runnable code and independent user/reproduction evidence around Closing the Loop, then opened/saved S391–S399. The round found no public official code for arXiv:2610.00673; the visible `rkstgr/LoopLM` is a separate Ouro reimplementation.
- New reported user artifact: Project Newt is an archived, self-reported negative result for dense-to-loop retrofit. Across seven training arms and two models, including scalar reinjection from 2610.00673 and frozen-core LoRA plus fully unfrozen variants, it reports no win over compute-matched one-pass LoRA; recurrence signal stayed <=5%. A purported training-free HumanEval gain was exactly matched by random-noise control. Small-budget (~4M loss-bearing tokens), code-task and architecture limits mean this does not refute large-budget D640 from-scratch recurrence; it is a caution against low-budget retrofit and weak uncontrolled benchmark claims. Repo is archived, 0 stars/forks/open issues, and metadata has no license.
- Paper S398 and code S396/S397 are separate corroboration of recipe/code existence, not independent reproduction of Newt. New evidence strengthens post-coherence evaluation requirement: compare against compute-matched one-pass controls, inspect recurrence contribution/state deltas, and avoid treating a small pass@k perturbation as recurrence benefit without noise controls. No live change or ranking reversal: seq512 cooldown remains only ready (a) action; recurrent gate/architecture changes remain (c), after coherent D640 evaluation.
- Ledger audit: 399 source rows, 363 unique URLs, 110 logged search rounds. This round surfaced new direct negative-result evidence, not a final saturation round. M1 review, M2, three final search rounds, and integration remain open.


## Pass 76 — joint data/LR schedule, curriculum and adaptive replay
- Re-read TASK.md and CURSOR.md. One five-query round covered data/LR coupling, pretraining curriculum, loss reweighting, repetition and replay; opened and saved S400–S412 (including full primary PDFs/HTML and one failed HTML endpoint).
- S406 materially strengthens the MoE warning: a controlled 2.99B OLMoE-derived model with 64 experts/top-8 showed hard PT→MT shifts caused router load-balance spikes for ~80 steps; gradual MT entrance avoided comparable peaks. However final-loss schedule preference depends on LR, data, MT budget and continuation horizon; 4B vs 10B comparisons change rankings, and authors note many comparisons are single-run/no significance test. This suggests route telemetry for any future approved staged change, but not a D640 live anneal.
- EACL curriculum (S402/S408) reports faster early/mid convergence across >200 0.5–3B models; warmup-before-random training yields up to 3.5% sustained improvement. Data ordering requires a precomputed difficulty signal/pipeline; D640 has no comparable currently validated curriculum, so this is a future clean-start or bounded study, not a cooldown patch.
- LARE (S401/S410) reports fixed-exposure domain loss reweighting gains in 1.5B/240B dense GPT-2-style experiments; fixed sampled mixture makes it distinct from data annealing. It is a promising post-coherence (c) concept if domain labels/heldouts are clean, but no D640/MoE/recurrent replication or independent user evidence found yet.
- RoD (S403/S407/S411) adapts replay to measured forgetting and remaining learning potential; however requires broad replay coverage, reference-model losses, and scores 2× candidate examples online. Defer until an explicit CPT/retention use case; not ready for D640. Repetition-aware scaling (S404/S412) shows viable repeat count varies with target corpus, budget and model scale; this reinforces byte/exposure audit rather than a blanket anti-repeat or repeat policy.
- Rank unchanged: seq512 at approved cooldown is still only ready (a) intervention. No live data, LR, or routing change. All topics remain unsaturated; new candidate evidence prevents final round status.
- Ledger audit: 412 source rows, 375 unique URLs, 111 search rows. M1 review/M2, three final search rounds and integration remain pending.


## Pass 77 — checkpoint averaging, MoE symmetry and QAT optimizer compatibility
- Re-read TASK.md and CURSOR.md; one five-query round searched averaging/EMA, MoE expert alignment, recurrent checkpoints and QAT. Opened/saved S413–S428, including one failed direct PDF fetch, primary paper PDFs where available, implementation README/issues/license/API, official PyTorch documentation, and a user discussion.
- NeurIPS 2025 MoE LMC paper (S413) formalizes permutation symmetry over experts and router assignments; its matching code aligns expert and hidden-neuron order before checkpoint interpolation. It includes GPT-2/LM1B/WikiText103 experiments but much of the empirical suite is vision. This makes raw averaging of independently branched MoE snapshots unsafe absent weight matching and heldout interpolation-barrier evaluation. Its official repo is low-adoption (0 stars/forks/open issues), last pushed 2025-10-25, license unspecified, and README has a placeholder clone URL (S420–S425); reference implementation only. This does not establish that same-trajectory adjacent D640 checkpoints are misaligned; test rather than assume.
- LAWA primary work reports same-run dense GPT/Pythia benefits at high learning rate and spaced snapshots; early averaging can fail before a trajectory reaches linear connectivity. An older user discussion highlights evaluation/setup concerns but offers no D640 reproduction. QAT optimizer study (ICLR 2026) says full-precision optimizer rankings do not predict QAT and compares 4-bit QuEST runs; this reinforces no optimizer swap without quantized heldout test. PyTorch's official QAT fine-tune results also show nontrivial speed/memory overhead but no averaging result.
- MPI router alignment is an architecture-level 1B–11B pretraining technique; do not transplant to live D640. Ranking unchanged: seq512 resume remains only ready (a); checkpoint averaging remains a measured post-coherence canary, no in-run averaging justified without actual checkpoint interpolation, QAT, expert-route and capability validation.
- Ledger audit: 428 source rows, 387 unique URLs, 112 search rows. New router redesign/code and QAT evidence keep this a discovery pass, not final saturation. M1 review/M2, three final query rounds, and integration remain open.


## Pass 78 — coherence curve correction and evaluation validity
- Re-read TASK.md/CURSOR.md. Local artifact correction: `/Volumes/NVM/Tensor64-Private/results/b-913l8-retro/D640_COHERENCE_CURVE.md` says Status: complete; six checkpoint rows and the listed BPB/stop data are available. Five displayed N64 prompts have 0/5 exact reference-topic mentions at every D640 checkpoint and 5B stops 0/95; this is a narrow warning, not a population estimate. D512 comparison is not width-isolated (continued run, different tokenizer).
- New five-query round on small-sample generations, likelihood-vs-quality, benchmark/prompt representativeness, uncertainty and rubric judging; opened/saved S429-S434. Key advance: BPB cannot stand in for open-ended answer correctness; report prompt-family coverage and sampling/item uncertainty, and use paired checkpoint deltas. Checklist judges are only an optional validated aid.
- Topic state: eval/coherence criteria advanced but unsaturated; no conclusion that any training method should change. Seq512 cooldown remains top ready (a); no live run touched. M1 was already fired exactly once under `## M1 milestone — first-pass Web review queued (2026-11-16)` at lines 150–153; M1 review, M2 and final integration remain pending.
- Counts: 434 SOURCES.tsv rows (excluding header), 393 unique URLs; 113 five-query rounds in SEARCHES.tsv (excluding header). Next: cover unexamined training topics, run three final saturated rounds only after topic status supports it, inspect M1 output/gaps, then M2 and integration.


## Pass 79 — Engram validity and MoE-router transfer
- Re-read TASK.md/CURSOR.md; five-query round targeted Engram table optimization, z-loss/router auxiliary loss, and MoE CPT stability. Opened/saved S435-S440.
- Engram temporal-validity adapter study separates memory storage from correct temporal selection; use this only to refine post-coherence eval (test storage and selection separately), not as direct evidence about D640 pretraining. Core Engram paper remains a coupled long-run recipe, not a mid-run multiplier prescription.
- MoE CPT study reports router robustness under domain shifts for four models and both Sinkhorn/Z+aux; it does not justify D640 router intervention. ICLR ERC new objective is (c)/from-scratch candidate. TinyEngram and small WSD/cosine upcycling findings are weak/non-transferable.
- No ranking change: seq512 cooldown remains only ready (a); no live changes. New direct/adjacent evidence means topic remains unsaturated. M1 already fired once; review/M2/final rounds/integration remain pending.
- Queries are the five query strings in SEARCHES.tsv row 114; sources S435-S440. Ledger: 440 source rows/397 unique URLs and 114 search rounds. Next: remaining topics and M1 output/gap follow-through.


## Pass 80 — distillation quality and on-policy mismatch
- Re-read TASK.md/CURSOR.md. Five-query round covered teacher-scored data selection, exposure mismatch, OPD/OPSD failure modes and implementation evidence. Opened/saved S441-S446; PMC was reader-blocked and saved/logged as S447 unavailable.
- OPD papers report teacher/student prefix mismatch, task/teacher-sensitive results, tokenizer/special-token mismatch and possible continued-training degradation. Emerging top-K reverse-KL and two-stage transfer proposals are not the current D640 offline KD objective. No adoption; they add a future (c) candidate only if justified by measured capability gap.
- Teacher-text CE + top-32 KD remains (b) baseline conditional on coherence, trustworthy complete teacher text, heldout quality and tokenizer compatibility. New filtering studies are domain-specific; use explicit human-validated criteria. Ranking/live status unchanged.
- Ledger: 447 source rows, 404 unique URLs, 115 search rounds. M1 review/M2/final rounds/integration pending; no topic saturation.


## Pass 81 — synthetic text fidelity and provenance
- Re-read TASK.md/CURSOR.md; five-query round covered recursive synthetic training, task fidelity and active curation. Opened/saved S449-S453; two Nature primary pages blocked by cookie auth, saved/logged as S448/S454 and not used as evidence.
- New synthesis: replacement-only recursive pretraining can drift, but accumulation with original human data avoids collapse in tested conditions. This does not describe one-pass D640 KD. Dataset quality/semantic diversity affect recursive shifts; retain teacher provenance, target/source-domain coverage, real-text anchors and capability heldouts.
- Student-aligned PbT and active curation show task-specific efficiency gains but have narrow NLG/math tasks; active uncertainty can fail out of domain. Keep as post-coherence task-specific c-canary leads, not pretraining interventions.
- No ranking or live change: teacher CE + top-32 KD remains conditional post-coherence choice; seq512 cooldown remains only ready (a) action.
- Ledger: 454 rows/411 unique URLs; 116 rounds. M1 review, M2, final rounds and integration pending; no topic saturated.


## Pass 82 — full BPTT and recurrent-computation diagnostics
- Re-read TASK.md/CURSOR.md; five-query pass searched recurrent-depth/BPTT, matched compute, convergence and adaptive loop selection. Opened/saved S455-S460.
- Nearly-600-run BPTT study and iso-depth scaling evidence strengthen only the post-coherence diagnostic: compare per-loop state/output progress/KL and heldout quality at matched compute. Do not change D640 loop count, BPTT or gate during the live single-model run; scale and recipe differ. New adaptive-depth paper needs code/user/reproduction review before shortlist.
- Update c-stage eval: answer correctness does not prove recurrence contributes; frozen checkpoint loop progression plus fixed capability set and matched FLOPs. No ranking/live change, seq512 cooldown remains only ready (a) action.
- Ledger: 460 rows/413 unique URLs, 117 search rounds. Recurrent topic remains unsaturated; M1 review/M2/final rounds/integration pending.


## Pass 83 — recurrent readout visibility and code/reproduction audit
- Re-read TASK.md and CURSOR.md; ran seven new distinct queries (source/repository hunt plus user-report and critique follow-up), logged all queries and opened/saved S461–S466.
- New primary evidence (S462) reports a readout-blind-spot mechanism: normalized per-loop CE did not stop state-norm growth in 44M/129M looped models; official code (S461) publishes norm diagnostics and a 1.4B sanity configuration. This elevates recurrent-state norm telemetry as a low-cost c-stage diagnostic, but is not evidence that D640 has this failure. Local implementation inspection confirms Tensor64 computes CE only on the terminal output (`train_t64cs_d640.py` validation at 700+; `t64cs_hybrid.py` final_norm/head at 749+), so the paper's “dense supervision still fails” mechanism is not directly its training setup. Record per-loop state norm/change and terminal heldout loss before considering any norm penalty or intermediate losses.
- DeepLoop (S463) and Parcae (S465) expose runnable research code, but both are different architecture/training stacks. Iso-depth code release S464 explicitly includes a large sweep and truncation case study; useful methodological evidence only. No user report/reproduction was established for these shortlisted projects.
- Secondary Pith review S466 says LoopLM's parameter-matched comparison is not training-compute-matched (reported 32 vs 8 GFLOPs/token), conversion is single-seed, and several gains are within two SE. Treat as a reported critique; it materially narrows confidence in prior LoopLM claims and reinforces FLOP-matched evaluation.
- No D640 live change: current recipe is final-only CE, and the finding is diagnostic rather than intervention-ready. Existing seq512 cooldown remains the only ready (a) action; exact flags unchanged. No GPU/live process touched.
- Ledger audit: appended 6 sources (S461–S466), 7 query rows; see dynamic count below. Recurrent stability/evaluation topics advanced but are not saturated. M1 review, M2, three final saturation rounds and integration remain outstanding.
- Shortlist depth check: opened the three official issue trackers (S467–S469); the reader surfaced no substantive user report. Treat user/reproduction evidence as missing, not as evidence of no users.


## Pass 84 — context curriculum, long-context data and cooldown implementation audit
- Re-read TASK.md/CURSOR.md, live recipe artifacts, checkpoint evals, current coherence curve, and native goal (active). Ten distinct queries across two rounds searched variable-length data curricula, long-context continuation/SFT, WSD phase transitions, code and real user reports. Opened/saved S470–S479.
- Dataset Decomposition (S470–S472) is a substantial 1B/8k from-scratch, bucketed variable-sequence pipeline; its official code patches a pinned OpenLM revision, repo has three commits and API reports `NOASSERTION` license. It does not justify adopting a length-bucket system for this 256→512 D640 cooldown. Reddit criticism and limited issue activity (S476–S477) are reported secondary evidence only.
- ProLong (S473–S475) provides primary evidence that long-context continued training should preserve high-quality short data, train past the target length, and use broad downstream evaluations after SFT. This confirms the directional value of D640’s already ranked seq512 switch, but 8B and 64K–512K differ substantially; its MIT code uses a specialized variable-length/long-context stack. ProLong issue #19 (S479) is a real reproduction report about HELMET answer-format mismatch and inconsistent 4B/8B metrics; require answer-format and harness checks in any D640 post-train evaluation.
- WSD ICLR 2025 evidence (S475) explains a stable LR branch followed by rapid decay; it does not justify changing the current 15% cooldown or adding a separate data anneal. No new ready intervention emerged.
- Crucial implementation arithmetic audit: current `run_d640.sh --d640-print-config` reports seq512/accum16/coalesce1 = 8,192 tokens/forward and 131,072/update. The lead-decision sentence in `SEQ512_SWITCH.md` proposed accum32 while claiming 131,072; actual preflight reports 262,144/update. Appended a correction after backing up the file. Thus launch command remains accum16/coalesce1; this is an evidence-driven correction, not a run.
- Current coherent-result ranking remains seq512 at approved cooldown; do not add variable-length curriculum or change WSD/data mix. No live run/GPU touched. RESULT must carry exact preflight and correction; lead should receive correction because stale text conflicts.
- Ledger audit: 479 source rows / 432 unique URLs / 135 query rows (UTC source access dates reflect 2026-11-17). All topics remain unsaturated; M1 review, M2, final 3 rounds and integration remain open.


## Pass 85 — Engram optimizer and router z-loss evidence
- Re-read TASK.md, GOAL.md and CURSOR.md. One five-query search round found six opened sources (S480–S485), logged and saved under sources/.
- No primary Engram-specific ablation or rationale for 5× table LR / zero decay surfaced. Official issue #9 asks the question and has no maintainer answer visible. The embedding LR transfer paper supports that embedding LR can be a scale-transfer bottleneck in conventional dense embeddings, but cannot be transferred directly to Engram sparse lookup tables. The AdamW decay-scaling paper likewise offers no basis to infer zero table decay. Low-bit n-gram work concerns compression/finetuning, not optimizer settings.
- Official Megatron router implementation documents z-loss as a stability regularizer on router logits and has nontrivial distributed/per-token scaling. This confirms intent and warns that coefficient semantics depend on implementation; no coefficient change warranted for D640. No live code/recipe change.
- Ranking unchanged: seq512/cooldown remains only ready (a); keep Engram LR/WD and router loss settings unchanged pending direct evidence and coherent eval. Pass 85 adds a source that narrows rationale but no conclusion-changing intervention.
- Ledger now 485 source rows, 435 unique URLs, 140 search rows. Topics not saturated; M1 review/M2, last 3 saturation rounds and integration remain outstanding.


## Pass 86 — KD objective and teacher-data selection transfer
- Re-read TASK.md, GOAL.md and CURSOR.md. Five distinct queries searched post-training KD/SFT objective variants, tokenizer mismatch and data filtering. Opened and saved S486–S490.
- New: data-selection study says complex selectors often do not reliably beat random in tested SFT settings; token-length filtering is an inexpensive candidate. Do not equate teacher score with student utility; compare with random/simple filters on heldout outcomes. Sentence-level and token-level KD transfer different information; preserve text CE plus token KD only when tokenizer/vocab alignment is sound. AQLM and ULD/GOLD show cross-tokenizer methods exist, but require separate objective/harness implementation. CSD is novel, with fidelity/diversity/calibration tradeoffs and no evidence as a drop-in D640 gain.
- Result: existing same-tokenizer top-32 KD + teacher-text CE remains conditional post-coherence (b), with explicit answer-format/harness and heldout capability checks; no change to ranked ready (a) action or post-training implementation. No live run/GPU touched.
- Ledger now 490 source rows, 440 unique URLs, 145 search rows; all topics unsaturated; M1 review/M2, final saturation rounds and integration remain open.


## Pass 87 — Muon-family optimizer evidence and D640 fit
- Re-read TASK.md, GOAL.md and CURSOR.md; five-query round opened/saved S491–S495.
- Fair optimizer comparisons require separate tuning and full-horizon trajectories; claims based on steps-to-loss can be misleading, and matrix optimizer speed gains shrink with scale in the broad study. New 2026 paired small-model benchmark finds Muon wins equal-data language loss yet loses equal-wall-clock with its reference kernels (optimizer is 56–70% of time); not directly transferrable to D640 but mandates throughput accounting. MONA’s MoE-scale results are notable post-coherence (c) lead, but no independent reproduction or code fit was established. Official PyTorch guidance clarifies Muon applies to 2D hidden matrices while embeddings/non-matrix parameters use AdamW; hybrid/distributed implementation is not a one-line replacement.
- No change to D640's optimizer or single-run plan; candidate only after coherent checkpoint and matched-token/time/tuning pilot with correct parameter groups. Only ready (a) remains seq512/cooldown. No live run/GPU touched.
- Ledger now 495 source rows / 445 unique URLs / 150 search rows; unsaturated, M1 review/M2, final saturation rounds and integration pending.


## Pass 88 — checkpoint averaging under QAT and MoE routing
- Re-read TASK.md, GOAL.md and CURSOR.md; five distinct queries covered QAT-aware averaging, MoE expert merging/alignment and router sensitivity. Opened/saved four new sources S496–S499 and revisited prior source S02; all searches logged.
- WinQ is a specific QAT algorithm (scheduled interpolation/reset plus noise-injected gradients), not a general license to average checkpoints. PTQ averaging evidence itself calls benefits fragile and quantization-dependent. MoE expert-merging work studies independently trained domain experts and reports interference from simple averaging; do not conflate with adjacent snapshots. A new small-MoE layout study finds >90% of routing decisions can differ across runs with similar quality, driven by router near-ties, further cautioning that parameter averaging needs downstream route/output checks.
- Conclusion: no evidence supports making checkpoint averaging a single-run D640 intervention now. If coherence and a post-coherence trial justify it, compare each averaged/WinQ candidate against the untouched checkpoint on heldout loss, generation, router-load/route stability and actual quantized deployment behavior. No live model/GPU change.
- Only ready (a) action remains approved seq512 cooldown resume, exact command unchanged. Ledger 499 source rows / 449 unique URLs / 155 search rows. Topics and saturation remain incomplete; M1 review, M2 and integration pending.


## Pass 89 — router z-loss scaling and load-balance alternatives
- Re-read TASK.md, GOAL.md and CURSOR.md; five distinct queries revisited ST-MoE, auxiliary-loss alternatives, recent gradient geometry and current reference implementation. Opened/saved S500–S502; revisited already-ledgered S04/S12. An obsolete TorchTitan GitHub path returned 404; queried the official repository tree and read current `moe/moe.py` via GitHub API (S502 documents current source).
- New evidence makes coefficient transfer especially unsafe: identical forward z-loss values can yield different gradients/updates due to fused-loss path, architecture and active-route reductions. Loss-Free Balancing’s 1B/3B tests show auxiliary-loss coefficient has a load/quality tradeoff; it needs bias-state algorithm changes, not a tiny coefficient adjustment. TorchTitan currently separates routing bias from original mixture scores and does post-step bias updates, while auxiliary loss gradient is injected separately. None is a D640-specific performance case.
- No live router/z-loss/aux coefficient change. Preserve current recipe until telemetry shows instability/imbalance; if post-coherence, first audit coefficient × reduction × total-loss scaling and per-expert load/near-tie diagnostics, then compare only with valid matched evaluation. Seq512 at approved cooldown remains the only ready (a) choice.
- Ledger now 502 source rows, 452 unique URLs, 160 search rows; topics unsaturated. M1 output/review, M2 and final integration remain pending.

## Pass 92-94 final local verification

- S503-S508 and three final five-query rounds appended. Read RESULT.md Pass92-94 for rankings, exact flags, tests, measurements and status.
- Real seq512 was already run to step 50,000 with grad_accum=32 (262,144/update). Check-only guard verifies both this and 16-accum 131,072 future option.
- 12 posttrain tests and 3-step perf self-test pass; no new GPU actions. M1/M2 external reviews and formal saturation remain incomplete under quota exhaustion.
- Integration to tensor64-lead via Agent Mail, bead t-train.27; next final50k fixed95 N64 review before KD.


## Final completion — 2026-11-18T04:41:09.762860+00:00

Done. Implementation/research f1512ba6; 26 tests passed. Final three-stage decision is in SYNTHESIS.md: completed seq512, plain CE selected, tested LFM3 KD parked, diagnostic-first post-coherence order. Eight-topic decision saturation and M1/M2 accepted. Lead ACK 8433 integrated the delta and closed t-train.27; prior b-75xmk preserved. Four hazards are b-9sv2e. Training already queued fixed95 generation for CE ea44c5f7. Review that result next; do not start more research rounds or duplicate jobs. See INTEGRATION.md and the first five lines of RESULT.md.
