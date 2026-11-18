# D640 advanced training concepts research

Current status: Done. Defined eight-topic decision saturation and M1/M2 review are complete; implementation f1512ba6 passed 26 focused CPU tests. Tensor64-lead acknowledged delta integration in mail 8433 and closed t-train.27. Plain CE is selected; the tested LFM3 KD configuration stays parked. Read SYNTHESIS.md, SATURATION.md and INTEGRATION.md. All earlier unsaturated/pending statuses below are historical and superseded. No further research rounds or duplicate evaluation dispatches are needed.

Decision: rank actionable training changes for the recurrent core + MoE + Engram D640 run across (a) single-run resume/cooldown, (b) post-training, and (c) post-coherence; identify and implement the highest-readiness supported item without touching the live run.

Topics: core schedule/data (first-pass); router/z-loss/LR and Engram LR (first-pass); checkpoint averaging/curriculum (first-pass); teacher-scored KD/SFT (first-pass); post-coherence experiments (first-pass); implementation/launch readiness (first-pass).

Saturation: each topic requires two consecutive evidence passes that add no source changing its conclusion; also satisfy the research lane's three final search rounds and M1/M2 web review. Integration target: tensor64-lead, Beads t-train.27.

## Topic status update (pass 3, all still unsaturated)
- Recurrent stability / loop-depth MoE: deep; LOOM + sparse looped-MoE + RLT + recurrence scaling show architecture-level differences and tradeoffs; two no-change passes still required.
- Sequence curriculum / context: deep; 512 cooldown remains the actionable in-run switch; corpus bucketing curriculum is infrastructure-level and does not justify repacking live data.
- KD/SFT quality: deep; current token KD plus teacher CE remains strongest pre-existing path; separate VLM evidence suggests completeness filtering is important but is not direct D640 evidence.
- Router/Engram optimizer and data/LR schedules: first-pass; Engram now has one direct from-scratch 26.7B optimizer source (S31), but still no D640 receipt or safe mid-run validation.
- Averaging/curriculum/checkpoint changes: first-pass; must assess QAT/recurrent/MoE state alignment and matched-FLOP evidence.
- Implementation/launch readiness: deep; seq-len and grad-accum exist; coalesce flag not in checked-in trainer; no new patch justified; live patch acceptance unresolved.

## Pass 4 topic audit
- Sequence/context and WSD schedule: one consecutive evidence pass without conclusion change (S28 reinforces but does not alter resume plan); not saturated.
- Data mix/filter/annealing: one consecutive evidence pass without conclusion change (S29 reinforces audit-first); not saturated.
- Recurrence/MoE stability/routing: last conclusion-changing pass 3 (S22-S25); no new direct recurrent+Engram architecture result in pass 5; fewer than two no-change passes.
- Teacher-scored KD/SFT: pass 3 completeness warning was analogical; no direct text-D640 comparison; not saturated.
- Engram optimizer/table LR: S31 is a direct large-scale from-scratch precedent (Adam, 5x LR, no weight decay), but not a D640 resume prescription; router LR/z-loss still lacks direct matched evidence. Checkpoint averaging gained S32 PTQ evidence but not recurrent/MoE/QAT validation; all unsaturated.
- Runner implementation: exact seq512/coalesce1 flags now selectable by a backward-compatible runner override; default invocation remains unchanged. Config smoke plus CPU coalesced Q15-MoE test pass; prior seq512 CPU resume smoke remains in SEQ512_SWITCH.md.
- Final three ≥5-query rounds: 0/3. M1/M2 and final integration: not fired; target bead alias `t-train.27` is absent from the local Beads index (`bd show ... --short` returned not found), so validate/resolve target before adding integration state.

## Pass 5 evidence update
- S31 gives direct DeepSeek Engram table optimizer settings: Adam, 5x backbone LR, zero weight decay. This changes Engram LR from an evidence gap to a post-coherence paired-experiment candidate; it does not justify switching D640 optimizer groups mid-run.
- S32 reports LNWA can beat LR-decay PTQ handoff baselines in OPT-1.3B, while explicitly noting fragile gains and precision-dependent lag/noise tradeoffs; no recurrent, MoE, or D640 QAT evaluation, so no checkpoint-averaging recommendation changes.
- S31 and S32 PDFs and relied-on passages are saved in `sources/`; total opened advanced-training source pages: 32.
- Search coverage is not saturated: fewer than three final ≥5-query rounds, topic-specific second stable passes absent, M1/M2 and integration still outstanding.

## Pass 6 topic audit
- Engram table LR: no new direct Engram multiplier ablation found; S31 remains the sole direct large-scale precedent, insufficient to justify live optimizer changes.
- Router/z-loss/LR: S33 and S34 are not D640-matched and do not establish a universal router/expert LR ratio; one no-conclusion-change pass for transfer recommendations. Router coefficient/route-method choices remain architecture-specific.
- Averaging: S32 remains PTQ-specific OPT evidence with no recurrent/MoE/QAT checkpoint validation; no change to defer status.
- The five-query pass opened/saved S33–S34 (34 source pages cumulative); final saturation rounds, M1/M2 and integration remain incomplete.


## Pass 7 topic audit
- Post-coherence recurrent/MoE experiment design: S35 adds direct compute/parameter/KV-matched MoE-loop evidence; this changes the implementation/evaluation prescription toward matched-budget comparisons, not D640 live settings. One conclusion-changing pass; not saturated.
- Inference-depth path: S36 offers special damped training-free looping, but naive block repetition degrades and training-time recurrence remains coupled to weights; exploratory inference-only canary after coherent checkpoints, not current default.
- Router balancing: S37 adds large-scale DeepSeek V3's bias feedback plus tiny sequence loss, but it is architecture-specific and does not justify transfer.
- Engram 5x LR: S38 is an unanswered official-repo issue about rationale; S31 remains the reported actual setup, mechanism unresolved. No mid-run adjustment.
- Total sources S01-S38 (38 opened pages); remaining search rounds and no-change topic passes, M1/M2, and integration are outstanding.


## Pass 8 topic audit
- QAT/checkpoint comparison: S39 says quantized effective step sizes are weakly controlled by latent LR in tested non-LLM systems; S41 shows changing gate normalization changes MoE outputs/gradients. Add quantized transition and route-semantic receipts to post-coherence comparisons, not live edits.
- Router telemetry: S40 confirms an official implementation API exposes router logits and distinguishes bias-balanced models from auxiliary-loss models; local D640 behavior remains to verify.
- Recurrent structure: S42 adds warmup/midtraining/exit-regularization and a minimal dense-to-loop preprint; no live D640 change.
- New sources S39-S42 bring unique opened pages to 42 (one query result source, S33, was unable to download but remains web-opened). Topics remain unsaturated; final search and web rounds/integration outstanding.


## Pass 9 — open-source recurrent MoE landscape
- A GitHub awesome-list surfaced a broader corpus (~160 papers, 22 code repos), including Loopie, LoopMoE, and tied experts; list is community curated, error-prone and dated 2026-09-04.
- New primary Loopie v3 evidence (S45–S46) claims layer-loop MoE with matched measured step-time and a compute-matched advantage only after ~600B tokens. This alters post-coherence comparison design and candidate tracking, not the D640 run. Its v3 links code/weights, while the September list predates those links; anonymous HF model access returned 401 and the advertised repo root returned 404, so usable artifacts remain unverified.
- S44 is an Apache-2.0 tied-expert MoE implementation; S47–S49 are linked Loopie forks with low adoption and unclear exact Loopie patch surfaces. Candidate adoption not recommended without code/test/user evidence.
- Total saved source pages/URLs: 49 opened unique pages; one separate curriculum page in the TSV was refused with HTTP 403 and is explicitly excluded. No saturation; continue.

## Pass 10 topic audit
- Looping implementation and optimizer details: S51 confirms tied experts can retain independent routers and shows explicit per-parameter optimizer splitting / expert-gradient proxy logic. This is useful implementation evidence for post-coherence experiments, but its LR/decay values are a third-party implementation and are not transferable to D640. One conclusion-changing pass for experiment design; not saturated.
- Loopie artifact and user reports: S50's team listing does not surface Loopie in inspected rows, but absence is not established; model endpoints and independent Reddit/HN user reports remain unresolved. Continue checking primary artifacts and alternatives.
- Five-query round 10 opened two new distinct pages (S50-S51); cumulative opened pages 51, plus one logged but inaccessible URL. All topics remain unsaturated; final search rounds 0/3, M1/M2 and integration pending.

## Pass 11 topic audit
- Recurrent depth and stability: S52-S54 provide an executable LoopLM reimplementation, its Ouro paper's reported 8-to-4 loop reduction after instability, and a user B200 profiling report. Together they reinforce measured target-hardware cost and staged stability validation; none justifies changing D640's current recurrence/cooldown. One additional conclusion-relevant pass, not saturated.
- LoopLM discovery now has primary repo, paper, and a first-person performance report; exact large-scale reimplementation fidelity and independent benchmark quality still need investigation. SMELT remains a separately shortlisted MoE candidate.
- Five-query round 11 opened three new pages; cumulative 54 distinct opened pages saved plus one inaccessible URL. No topic saturated; final rounds 0/3, M1/M2 and integration pending.

## Pass 12 topic audit
- Post-coherence inference tools / ecosystem: S55-S57 add an open Megatron Dory-support request, MIT FlashLoop training-free inference project, and vLLM Dory serving tracker with reported per-request loop support and speed/quality caveats. This expands post-coherence inference candidates, but does not affect training or KD rankings. One conclusion-changing discovery pass; not saturated.
- FlashLoop is a low-adoption inference candidate with substantial claimed speed/KV gains, requiring independent reproduction and target hardware/checkpoint verification. Dory/vLLM results are serving reports, not D640 training results.
- Five-query round 12 opened three pages; cumulative 57 opened pages saved plus one inaccessible URL. No saturation; final rounds 0/3; M1/M2 and integration pending.

## Pass 13 topic audit
- Engram maturity/implementation: S58 confirms the official Apache-2.0 repository is a demonstration, not a full trainer; S59-S60 show substantial runtime correctness, fetch, placement, host-memory and distributed machinery in DeepEP/vLLM. No evidence changes the D640 live recipe; follow current Engram-trained checkpoint/telemetry only.
- Portability: S61 is a tiny self-reported synthetic experiment where table transfer without recipient tuning failed and adapter results were wording-sensitive. Weak, non-independent evidence; it reinforces not assuming memory-table interchangeability but does not establish general behavior.
- Five-query pass 13 opened four new pages; cumulative 60 distinct opened pages saved plus one inaccessible URL; the Engram repo was revisited and appended to S21. Still unsaturated, final rounds 0/3; M1/M2 and integration outstanding.

## Pass 14 topic audit
- Engram quality evidence: S62 is a repository-hosted independent replication report across 0.5B–4B Qwen variants; it claims 22–30% heldout-text PPL gains but no change on three downstream benchmarks even with joint tuning. This changes evaluation emphasis: BPB/CE gains alone do not establish capability gains; D640 coherence/post-train review must include task/capability holdouts and repetition/leakage checks. The report is self-reported, limited and architecturally different, not grounds to modify the live D640 run.
- Engram config: S63 official issue #21 asks about ×5 table-vocab multiplier and is unanswered; this is separate from the Engram LR multiplier. Keep values untouched live.
- Alternative memory: S64-S65 describe Lngram, an MIT low-adoption research implementation with stated multi-table convergence complexity; post-coherence-only candidate if a D640 ablation is justified.
- Five-query pass 14 opened four unique pages; cumulative 64 distinct opened pages saved plus one inaccessible URL. Engram downstream evaluation conclusion changed; no topic saturated, final rounds 0/3; M1/M2/integration pending.

## Pass 15 topic audit
- (b) teacher-scored text/SFT: S67 provides supported GKD/on-policy alternatives addressing student-output mismatch but requires generated rollouts; S69 reports domain-specific medical evidence that teacher-data faithfulness filtering can beat larger unfiltered datasets. This strengthens existing recommendation to keep teacher-text CE + top-32 KD as baseline but require completeness/faithfulness screening and fixed holdouts; don't replace without matched D640 comparison.
- (c) loop-specific post-training: S66 adds LoopOPD/D-LoopOPD, recurrent-depth self-distillation on Ouro-Thinking math. Code not released in this version and architecture/task differ; post-coherence experiment only.
- Synthetic-data selection: S68 reports data-parameter filtering but extra fine-tuning feature cost and artifact not verified; low readiness. No live-run change.
- Five-query pass 15 opened four pages; cumulative 68 unique URLs, one inaccessible URL excluded = 67 unique accessible opened pages. A no-change pass for current (b) ranking, but expands candidates; no topic saturated, final rounds 0/3, M1/M2/integration still pending.


## Pass 16 topic update
- WSD/cooldown: S70 is a primary TMLR cooldown study finding cooldown shape and AdamW settings materially affect studied transformer performance; it supports careful coupled cooldown evaluation but provides no D640-specific safe parameter change. WSO study S71 reports post-SFT adaptability gains in 1B/8B dense models, not a prescription for a live D640 WSD run.
- Checkpoint averaging/QAT: this search round found no new candidate changing the current defer decision; QAT transition evidence remains indirect and checkpoint alignment unresolved.
- Pass16: 2 new opened sources; cumulative 71 unique URL rows including one inaccessible URL = 70 unique opened sources. Topics remain unsaturated; final 3 search rounds 0/3; M1/M2 and integration pending.


## Pass 17 topic update
- Curriculum/data annealing and cooldown: S72 reports that ascending-quality curriculum benefits diminish under LR decay unless the decay is moderated or final checkpoints averaged, in 1.5B dense-model experiments. S74 similarly finds target-data ordering interacts with WSD cooldown in domain mid-training. These strengthen audit-first co-design; D640 has no verified quality-sorted curriculum and MoE/recurrent averaging is unvalidated, so they do not justify a live-run change.
- MoE/post-coherence: S73-S76 surface DRMoET, a NeurIPS 2026 robustness objective with public MIT research code that reweights training toward higher-loss routed experts. Reported 10.3B/67B-token result is FLAME-MoE from scratch; repository is early (1 star, 0 forks, one commit/no releases visible) and lacks D640 path or verified user report. Candidate for an eventual matched post-coherence/retraining study only, not ready to apply.
- Pass17: five new source pages opened and saved; cumulative 76 unique URLs, one inaccessible URL = 75 opened pages. Topics remain unsaturated; final search rounds 0/3; M1/M2/integration pending.


## Pass 18 topic update
- Routing/data shifts: S03 v2 describes a 600B-token CPT study across dense and >2B-total MoEs with robustness under distribution shifts; S77 proposes integral feedback balancing for OLMoE through mixture changes/CPT; S78 observes non-monotonic balance-versus-quality phases in OLMoE/OpenMoE. This increases the value of longitudinal per-expert load/quality telemetry, but no method transfers directly to recurrent+Engram+QAT D640. Since local Engram/router observability is currently saturated/broken, telemetry repair outranks objective/LR changes.
- Engram outcomes: official issue #20 (S81) is a first-person Llama2 dense report where training-loss improvements did not translate consistently to downstream tasks even after extended training. It is anecdotal and architecture-mismatched, but converges with S62's self-reported replication: keep fixed capability holdouts and do not use BPB/loss alone. Issue #9 optimizer rationale remains unanswered; no live LR update.
- Router ensemble S82 uses image/tabular models and has compute cost; c-only low-priority, not evidence for checkpoint averaging. S80 inspected lead is unrelated and excluded from substantive conclusions.
- Integration state rechecked: local Beads now resolves `t-train.27` as open P1 task; prior not-found result has gone stale. No integration item/comment created yet.
- Pass18 adds 6 distinct opened URLs; S03 was reopened/updated. Corpus now has 82 unique URL rows including one inaccessible URL =81 opened unique pages.


## Milestone state after pass 18
M1 Extra High draft queued 2026-11-16; result not yet returned/reviewed. M2 not fired; final search rounds 0/3. Beads `t-train.27` exists and has the M1 status comment; final integrate item/handoff still pending.


## Pass 25 topic audit
- Engram/conditional-memory architecture alternatives advanced with S111-S115 and S117-S119; existing Lngram source S66 was reopened/updated, not counted twice.
- Memory Grafting's paper claims matched-budget gains, but a small external reproduction does not beat Engram; no D640 retrofit. Lngram v2 is VLM-oriented and architecture-changing. Keep both in (c), not (a).
- Editing leads strengthen post-coherence gates (cross-expression, multi-hop, locality, sequential edits); repository performance claims remain early/self-reported. No ranked item changes. All topics remain unsaturated.


## Pass 26 topic audit
- Recurrence/MoE stability advanced using LOOM and a joint recurrence+sparsity scaling law (S120; S20 updated). Recurrent loop depth and expert diversity are coupled; beyond two passes, residual-state growth and repeated routing may waste compute.
- New pretraining recipes/survey recommend inspecting exit/loop signals directly because LM loss can hide gate collapse, while residual-scaling prescriptions remain architecture-dependent and mostly sub-0.5B. No late D640 structural change is supported.
- Independent reports reinforce the need for matched optimizer updates, checkpoint/noise-band comparisons, and realized latency; all results remain bounded to other tasks/scales. Top ready item unchanged.


## Pass 27 evidence update
- (c) Official implementation evidence now includes xLLM-Loop, TaH2, and RLT-pytorch; add their compatibility/maintenance gaps to the checklist before saturation.
- Evaluate recurrent depth only with equal-parameter and equal-inference-FLOP controls, and single-pass retention if model weights are shared. This adds a compute/retention gate; it does not supersede the current single-run resume choice.
- These tracks remain deep, not saturated: remaining work includes more independent user experience and current implementation/API checks; two consecutive no-conclusion-changing passes and final three ≥5-query rounds remain unmet.


## Pass 28 evidence update
- Add safety-by-depth, depth-generalization, internal state/input-injection usage, and measured serving throughput to post-coherence evaluation. Lowering recurrence depth is not assumed safe merely because task accuracy remains acceptable.
- Explore the MarinDNA re-entrant MoE branch only as a research-code lead; no completed result or D640-ready integration established. Topics remain unsaturated; final search rounds and M1/M2/integration are pending.


## Pass 29 evidence update
- For Engram/conditional memory, separate language modeling gain, factual edit propagation, locality/interference, and recurrence effects. Addressable writable memory and recurrent computation are not interchangeable in controlled synthetic evidence.
- Shared recurrent KV memory remains architecture-level/c-only; no D640 retrofit. Topics unsaturated; final rounds and required M1/M2/integration remain pending.


## Pass 30 evidence update
- Combined loop+MoE+Engram direct evidence remains absent in the opened corpus. Treat the intersection as an explicit gap; evaluate isolated components first with compute-matched controls and edit/locality tests.
- Small and early implementations are code references only, not independent user validation or D640 transfer. All topic saturation and final integration gates remain open.


## Pass 31 evidence update
- Depth/curriculum ordering is a testable c-only hypothesis; available checkpoint evidence is ~7.3M and single-seed, therefore not transferable to live D640.
- Code implementation leads remain research/educational rather than mature production foundations. Research saturation and final Web/integration gates unmet.


## Pass 32-33 checklist update
- recurrence × Engram and memory combination: deep, unsaturated; survey corpus leads to verify against primary papers.
- recurrent-MoE matched compute/scaling and code: deep, unsaturated; primary findings strengthen c-stage experiments only; inspect methods, releases/licenses and real user reports.
- schedule/data, expert telemetry, KD/SFT and coherence readiness: deep, unsaturated; top ready action remains seq512 at approved cooldown, no live run change.
- Stopping rule unchanged: every topic requires two consecutive passes with no conclusion-changing source, plus final three ≥5-distinct-query rounds with no new relevant candidate, M1+M2 and integration.


## Pass 34 checklist update
- Fixed-loop stability/monitoring: deep, unsaturated. Gate-collapse study is relevant only to architectures with learned exit gates; D640 has fixed two-loop execution, so do not import exit-gate KL/warmup.
- Dense-to-loop adaptation, MoRE and sparse recurrent experts: deep, unsaturated and c-only; retain primary source verification, compute matching, implementation-maintenance and independent report requirements.
- Next: inspect remaining survey-derived training recipe/loop training sources, look for real reproductions and candidate issue discussions; no D640 resume change.


## Pass 35 checklist update
- Late recurrent-depth curriculum and LR/data transitions: deep; ELR opens a high-priority c-stage matched experiment (delayed mixed-depth with carried optimizer/LR, route replay separate). D640 fixed two-loop architecture means not ready for live application.
- Evaluate route replay only after inspecting D640 router state divergence, auxiliary-loss scaling, token drop and quality at fixed depth; do not assume a claimed 11.7% transfers.
- Data annealing/cooldown remains unchanged until D640 heldout/exposure and coherence gates justify it; no conclusion-changing D640 evidence this pass.


## Pass 36 checklist update
- Dory-like variable-depth continuation and difficulty-aware post-training: deep, unsaturated; promising (b)/(c) after coherence but requires loop-distribution support and matched depth evaluation.
- Add safety/monitorability-by-depth, hidden-computation and CoT controllability checks to c-stage because of preliminary independent Dory reports; separate reported from confirmed.
- D640-specific evidence remains absent for integrating Engram with loop-depth curriculum or route replay; keep all such changes out of the current run.


## Pass 37 checklist update
- KD/SFT: add recurrent cross-loop on-policy distillation (LoopOPD/D-LoopOPD), looped-teacher self-distillation (LoOPSD), and upstream experimental TRL SDFT to deep shortlist; all are transfer candidates, not D640-proven replacements for teacher-text CE + top-k KD. Two unchanged passes and final rounds remain absent.
- Post-coherence: MELT adds a KV-sharing architecture and transition/distillation path; investigate license/serving and matched memory-quality costs before any adaptation.
- Core schedule/router/Engram, checkpoint average/curriculum, and implementation gates remain unsaturated. Goal stopping rule not met.


## Pass 38 implementation availability
- SDFT is upstream in TRL experimental API, with maintainer-linked runnable example (S178), but recurrent-model compatibility remains untested; keep only as a future low-cost evaluator.
- LoopOPD efficacy is author-reported, but author project page says code/models coming soon (S177); implementation readiness downgraded accordingly.
- No change to current (a)/(b) ready selection. All stopping gates remain unmet.


## Pass 39 checkpoint / Engram update
- Neighboring checkpoint averaging is supported for downstream metric stability in a dense non-QAT context; WSM is a schedule-level alternative. Neither validates averaging D640 recurrent/MoE/Engram checkpoints. Continue to defer any live averaging.
- Add Engram-specific post-coherence checks for exact n-gram activation coverage, paraphrase mismatch, multi-fact composition, neutral-text collateral KL, table-off/base controls, routing changed vs pinned, and independent comparisons against retrieval/LoRA. Current evidence is one Qwen user-reported study with open limitations.
- Final-window/pretraining provenance and post-training safety holds are important; no current schedule edit justified. Checklist still unsaturated.


## Pass 40 router assessment
- Add offline route-utility checks on hard/fragile tokens, comparing selected routes to equal-compute alternatives while freezing experts; separately monitor per-loop route diversity/load and latency. This supplements, not replaces, load-balance/route entropy metrics. Evidence is cross-family non-recurrent MoE (S184), not D640 validation.
- Existing 5× Engram table LR from S33 is exact DeepSeek from-scratch precedent only; not a safe optimizer group modification at resume. No new (a) action.
- Remains unsaturated pending evidence passes, final search rounds, M2 and integration.


## Pass 41 sequence-context evidence
- ACL long-context work supports high-quality short data alongside long sources and robust post-SFT eval; DCLM context extension is a distinct 2K→8K, 120B-token recipe. These do not supersede D640's local late-position CE evidence or justify altering its selected single run.
- Current safe launch math independently rechecked; default config remains backward-compatible, seq512 path keeps token/update budget fixed and reduces per-forward tokens under coalesce=1. No live operation.

## Pass 42 topic audit
- KD/SFT gains a more explicit future-data gate: screen teacher responses for completion/correctness and track termination/clipping plus retention; do not activate OPD or alter the existing CE+top32 path before coherence and matched evaluation. Two consecutive stable passes still required.

## Pass 43 topic audit
- Resume safety: official APIs demonstrate scheduler/data-position restoration controls and one user report shows exact bitwise resumption can still fail due runtime topology. Keep current resume plan explicit and avoid promising bitwise identity. No conclusion changing action; stable-pass count still below saturation requirement.

## Pass 44 topic audit
- Router/LBL: global-vs-microbatch balance is a meaningful post-coherence ablation; late switching can alter convergence and should not be applied to D640 without implementation-specific controlled evidence. Recurrence-depth curriculum remains architecture-conversion evidence, not a fixed-depth live option. No new ready action; topic stable-pass requirement unmet.

## Pass 45 topic audit
- Engram c-stage updated: include conditional adapter/domain-retention experiment; distinguish canonical write from natural-question transfer and complete-answer accuracy; low-bit tables may trade memory for measurable PPL/downstream drift. None is D640-ready; preserve table-on/base and strict retention controls. Still need two stable passes.

## Pass 46 topic audit
- No mature code/independent confirmation for Engram Adapter; adjacent LoRA memory and table-write anecdotes mostly emphasize wording dependence. Keep only as c-stage candidates with held-out phrasing and strict answer/retention checks. No ready action; topic saturation unmet.

## Pass 47 topic audit
- Checkpoint averaging: new ACL results reinforce the stable-LR/diverse-checkpoint prerequisite and weaken late-decay averaging; continue to defer for D640. Use diversity and quantized end-to-end behavior as gates after coherence. Two consecutive topic-specific stable passes still need explicit tracking.


Pass 48: recurrent-core × MoE design evidence advanced; all four architecture families remain unsaturated pending code/release and D640 compatibility checks. No action changed; top ready stays seq512 cooldown.

Pass 49: official candidate code maturity and artifact audit done; recurrence/MoE architectural candidates remain c-stage only; current top safe action unchanged.

Pass 50: data/LR schedule interaction and MoE router stability evidence checked; no safe objective/data change justified; seq512 stays top.

Pass 51: exact recurrent/MoE/Engram combinations found. Update previous absence claim: existence confirmed at research/prototype level, while D640 efficacy remains unknown. Add b-stage table-only Engram adaptation as a post-coherence candidate; interference is an explicit gate.

Pass 52: Confirmed Qwen3.8 as high-scale recurrent-GDN+MoE+Engram analogue; Delta N-gram has key cross-position retrieval/hot-row limitations. No D640 action change.

Pass 53: Confirmed Qwen N-gram capacity/data evidence; table size, placement, update and transfer questions remain important c-stage gates. User table-edit result is anecdotal.

Pass 54: Qwen report/repo recipe-portability check did not change candidate ranking; one no-new-candidate pass for this subtopic.


## Topic audit after pass 57
| Topic | Current state | Remaining actionable unknowns |
|---|---|---|
| Core schedule / context / data | Deep; seq512 at cooldown remains sole ready (a); existing recipe and local resume smoke support it. Passes 55–57 add no schedule change. | Confirm exact live latest checkpoint/VRAM/deployed wrapper only at lead-approved resume; data exposure audit before any mix change. |
| Router / z-loss / Engram optimizer | Deep, not saturated. Loop-specific and RL route replay candidates are now clearly distinct; no evidence supports changing D640's LR, z-loss or Engram table optimizer. | Matched D640 route/logit/expert/Engram telemetry; direct ablation evidence and current optimizer-state safety. |
| Checkpoint averaging / curriculum | Deep, not saturated. No recurrent+MoE+QAT checkpoint-alignment proof; no local evidence to alter data ordering. | Preserve candidate search around recurrent MoE QAT alignment and data/LR coupling; fixed heldout and tokenizer/exposure receipts. |
| Teacher-scored KD/SFT | Deep; existing CE + top-32 KD path is baseline post-coherence; latest passes did not change this ranking. | D640 teacher completeness/faithfulness and coherent-checkpoint guard, matched holdouts, verify exact implementation smoke remains reproducible. |
| Post-coherence | Deep and actively changing; recent LoopMoE, route-replay, table-update, and cross-loop OPD evidence are architecture-specific or code-pending. | Seek independent artifacts/user reports and test gates; distinguish capability vs loss, route semantics, table interference, matched compute. |
| Implementation / launch readiness | Deep; wrapper override and exact 512/accum16/coalesce1 preflight verified locally; no live run restarted. | Confirm target WRX80 wrapper revision/launch checkpoint only under lead's approved resume; no GPU access by this lane. |

Saturation rule remains two consecutive topic-specific no-conclusion-change passes, plus three final search rounds and M2; none of the lane-wide completion gates are declared met here. M1 is already fired and queued in the M1 milestone block between passes 18 and 19; its Web result/review remains pending.


## Pass 61 topic update
- MoE/Engram quantization advanced: official vLLM supports MXFP4/FP8 Engram table inference for DeepSeek V4.1/Qwen4Exp only; multiple MoE PTQ methods preserve router top-k/rank and expert calibration coverage. These do not support D640's live training path; add only as post-coherence inference candidates.
- Checkpoint averaging remains unready: recent dense/post-trained soups and expert-merge implementation reports are not evidence for recurrent D640 optimizer-state or same-run averaging.
- All checklist topics remain deep/unsaturated; pass 61 revealed new relevant candidates. No final search round established.


## Pass 64 topic update
- Optimizer topic deepened: MESH is a post-coherence memory-saving MoE optimizer candidate; temporal momentum is necessary in its sparse-expert study, so direct optimizer swap at live resume is rejected.
- Router/post-coherence topic gains CE-guided token-error alignment and counterfactual equal-compute route utility; both require controlled router-only evaluation and D640 transfer evidence.
- PTQ route coverage needs explicit expert coverage, route parity, tie-rate and exact-version artifact roundtrip; calibration bypass is not a permanent routing change.
- All topics remain unsaturated; no final-round/M2/integration completion.


## Pass 65 topic update
- Optimizer/implementation shortlist now includes MESH, SkewAdam, Sonar-MoE and ExpertMuon-Compass, with distinct assumptions (hidden momentum, tiered state, in-backward update, Muon alignment). Evaluate separately only after coherence; inspect clipping, optimizer-state/resume semantics and D640 architecture fit.
- TAOT is distributed topology/expert-replica scheduling and excluded from current single-run choice.
- No final saturation round; topic checks remain open.


## Pass 66 topic update
- Router-topic: distinguish route-history predictability (confirmed) from route-control value (not supported in XEC-P0); a post-coherence cache/route-policy experiment is demoted pending a frozen-token route-utility and matched-noise control.
- Router regularization: add ϕ-balancing as a future objective alternative; no live auxiliary-loss coefficient change.
- KD/SFT and c-stage: long-tail condenser experts require architectural change and only qualify after coherent-base eval; not a D640 path now.
- Optimizers: SkewAdam and Sonar-MoE maturity/transfer gates now include repo release/license, user adoption, clipping semantics, model depth and multiple-seed replication. No current recommendation changes.


## Topic status update (pass 67; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; dynamic cross-loop KD exists but primary implementation remains unavailable/architecture- and math-specific; continue checking directly transferable code and user results.
- Sequence curriculum / context: deep; seq512 cooldown still only ready resume choice; new evidence did not validate data annealing or a schedule change.
- KD/SFT quality: deep; posttraining KD evidence is regime- and teacher-dependent; ExpertCondenser is router-architecture-specific, preserving a c-stage candidate not a D640 drop-in.
- Router / z-loss / Engram optimizer and schedules: deep; φ-balancing strengthens the research shortlist but cannot be transplanted safely mid-run.
- Averaging / curriculum / checkpoint changes: deep; no new support for averaging while recurrent/MoE/QAT state compatibility remains unverified.
- Implementation/launch readiness: deep; seq512/coalesce1 CLI smoke is ready, but live checkpoint/wrapper/process validation belongs to tensor64-lead.
- Saturation remains unmet: require two consecutive no-conclusion-change passes per topic and three final ≥5-query rounds; M1 review, M2 and integration remain open.


## Topic status update (pass 68; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; open reference code now covers recurrent/Huginn training and prefill distillation, but architecture and objective differ. Maintain cross-loop handoff/OPD only for after-coherence diagnostics.
- Sequence curriculum / context: deep; no new evidence changes seq512 cooldown choice.
- KD/SFT quality: deep; teacher strength has non-monotonic effects in pretraining and Tulu3 KD depends on data regime; current D640 post-training path still needs coherent base and teacher/text audits.
- Router / Engram memory and optimizer: deep; TN-gram and ACL DSE expand (c) conditional-memory design space, with wall-clock and scale-transfer gaps.
- Averaging / curriculum / checkpoint changes: deep; no source changes safe-resume conclusion.
- Implementation/launch readiness: deep; D640 wrapper flags tested but live validation not yet delegated/completed.
- Saturation unmet: require two stable passes per topic, final 3 rounds, M1 review, M2 and integration.


## Topic status update (pass 69; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; toy budget controls and MoE router-granularity evidence sharpen future matched-compute/update checks, but do not validate D640 loop convergence.
- Sequence curriculum / context: deep; no evidence changes the seq512 cooldown action.
- KD/SFT quality: deep; no QAT or merge evidence changes the wait-for-coherence and teacher-data-gating decision.
- Router / z-loss / Engram memory and optimizer: deep; token-level-vs-sequence-level results are scale-limited and do not justify altering D640 router or Engram optimizer.
- Averaging / curriculum / checkpoint changes: deep; routing among separately specialized models is not adjacent-snapshot averaging; no validated recurrent-MoE-QAT averaging method.
- Implementation/launch readiness: deep; code smoke is ready, but launch validation remains tensor64-lead’s responsibility.
- Stop rule remains unmet: need two consecutive no-conclusion-change passes per topic, three final ≥5-query rounds, M1 review/M2, and integration.


## Topic status update (pass 70; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; router CPT robustness and loop evidence remain scale/architecture limited.
- Sequence curriculum / context: deep; no change to seq512 cooldown; dataset/LR effects are coupled.
- KD/SFT quality: deep; no new teacher or SFT evidence this pass.
- Router / z-loss / Engram memory and optimizer: deep; no transfer-ready router/z-loss coefficient or Engram LR group result; require local telemetry and exact objective match.
- Averaging / curriculum / checkpoint changes: deep; data/LR co-design supports the current “no unverified data anneal” position.
- Implementation/launch readiness: deep; code remains smoke-tested; execution remains lead-gated.
- Stop rule unmet: no topics saturated and final rounds, M1 review/M2, and integration are pending.


## Topic status update (pass 71; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; no new recurrent training evidence this pass.
- Sequence curriculum / context: deep; no change to seq512 cooldown.
- KD/SFT quality: deep; no new result.
- Router / z-loss / Engram memory and optimizer: deep; new fine-tuning LR evidence counsels against generic LR prescriptions; Engram multipliers remain uncontrolled and incomparable.
- Averaging / curriculum / checkpoint changes: deep; router ensemble work is unrelated to same-trajectory checkpoint averaging.
- Implementation/launch readiness: deep; launch verification remains tensor64-lead gated.
- Stop rule unmet; all topics unsaturated, final search rounds and web review/integration pending.


## Topic status update (pass 72; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; no change.
- Sequence curriculum / context: deep; no change to seq512 cooldown.
- KD/SFT quality: deep; no new results.
- Router / z-loss / Engram memory and optimizer: deep; direct router-LR results conflict across regimes, so local D640 telemetry remains necessary; no LR edit.
- Averaging / curriculum / checkpoint changes: deep; partial router snapshots are not adjacent recurrent/QAT checkpoints.
- Implementation/launch readiness: deep; optional route-profile toolkit is not validated on D640 architecture.
- Stop rule unmet: keep all unsaturated; three final search rounds, M1 review/M2 and integration remain.


## Topic status update (pass 73; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; full-BPTT vs truncation, fixed-point telemetry and iso-depth scaling add strong direct recurrent evidence, but are not D640 combined-model tests.
- Sequence curriculum / context: deep; no change to seq512 cooldown.
- KD/SFT quality: deep; no new KD result.
- Router / z-loss / Engram memory and optimizer: deep; recurrent findings reinforce holding current objective and tracking direct route/exit telemetry.
- Averaging / curriculum / checkpoint changes: deep; full recurrent gradient/checkpoint behavior remains architecture-specific, no checkpoint soup result.
- Implementation/launch readiness: deep; no new execution readiness; lead validates live setup.
- Stop rule unmet: no topic saturated; continue remaining two-pass tests, final query rounds, M1 review/M2, integration.


## Topic status update (pass 74; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; direct scaling papers and MIT reference repos now support matched-compute/full-BPTT and convergence diagnostics, but no D640 composite validation or independent user adoption.
- Sequence curriculum / context: deep; unchanged seq512 action.
- KD/SFT quality: deep; no new evidence.
- Router / z-loss / Engram memory and optimizer: deep; no change.
- Averaging / curriculum / checkpoint changes: deep; no adjacent-checkpoint averaging evidence.
- Implementation/launch readiness: deep; recurrence code candidates are references only, not launch-ready for D640.
- Stop rule unmet: all topics unsaturated; M1 review/M2, three final query rounds and integration pending.


## Topic status update (pass 75; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; Newt adds a reported negative low-budget dense-to-loop retrofit with compute-matched one-pass and random-noise controls; the budget/architecture differs from D640 from-scratch recurrence, so matched-compute recurrence diagnostics remain important.
- Sequence curriculum / context: deep; no change to seq512 cooldown.
- KD/SFT quality: deep; no new evidence.
- Router / z-loss / Engram memory and optimizer: deep; no new direct optimizer result.
- Averaging / curriculum / checkpoint changes: deep; no new evidence.
- Implementation/launch readiness: deep; LoopLM is separate reference code, Newt is archived/unlicensed and neither is a D640 dependency.
- Stop rule unmet: all topics unsaturated; M1 review/M2, three final query rounds and integration pending.


## Topic status update (pass 76; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; new MoE CPT evidence shows abrupt shifts create transient route imbalance and gradual transitions can avoid the spike, but no D640 recipe transfer or stable final-loss preference.
- Sequence curriculum / context: deep; EACL curriculum warmup is an offline data-pipeline concept, no change to seq512 cooldown.
- KD/SFT quality: deep; no new evidence.
- Router / z-loss / Engram memory and optimizer: deep; new 64-expert MoE evidence makes route telemetry more important during shifts, but does not prescribe D640 router loss/LR.
- Averaging / curriculum / checkpoint changes: deep; LARE, curriculum warmup and adaptive replay are future clean-start/CPT candidates, with unresolved D640 transfer and data-pipeline cost.
- Implementation/launch readiness: deep; none of the concepts are supported by a D640 receipt/CPU test to replace the already-landed seq512 launch override.
- Stop rule unmet: all topics unsaturated; M1 review/M2, three final query rounds and integration pending.


## Topic status update (pass 77; all unsaturated)
- Recurrent stability / loop-depth MoE: deep; MoE expert permutation symmetry means branched checkpoint interpolation must align experts/router/neuron permutations; not directly tested on same-trajectory D640.
- Sequence curriculum / context: deep; unchanged.
- KD/SFT quality: deep; unchanged.
- Router / z-loss / Engram memory and optimizer: deep; MPI is architecture redesign only; ICLR QAT evidence reinforces quantized heldout measurement before optimizer edits.
- Averaging / curriculum / checkpoint changes: deep; LAWA supports same-run averaging in dense models under specific LR/trajectory conditions, while MoE expert matching required for independent checkpoints; QAT/recurrent D640 compatibility remains untested.
- Implementation/launch readiness: deep; LMC repo is low-adoption/unlicensed and non-drop-in.
- Stop rule unmet: all topics unsaturated; M1 review/M2, three final query rounds and integration pending.

## Topic checklist update (through pass 81; all still unsaturated)
| Topic | State | Latest relevant pass/evidence | Next question |
|---|---|---|---|
| Recurrent stability / loop-depth MoE | deep | P73–75 recurrence scaling, full-BPTT code, retrofit negative results; P77 MoE symmetry; P78 generated quality does not yet establish coherence | matched-compute D640 full-BPTT/loop-depth diagnostics and exit behavior; assess additional direct user/reproduction evidence |
| Sequence/context and WSD cooldown | deep | local seq512 CPU resume smoke/flag implementation; P76 PT/MT data+LR coupling; P77 LAWA trajectory caveat; P79 small upcycling WSD/cosine similarity is scale-limited | confirm runner/live state only through lead; more direct cooldown shape evidence and checkpoint progression |
| Data mix/exposure, curriculum, replay | deep | P76 controlled MoE data-transition routing and curriculum evidence; P81 recursive synthetic-data findings show data quality/semantic breadth and real-data accumulation matter in recursive regime | distinguish D640 single-pass teacher SFT from recursive replacement; seek D640-specific exposure receipts and task-aligned data studies |
| Router/z-loss/LR and Engram table optimization | deep | P77 expert permutation/symmetry; P79 MoE CPT robustness and ERC new loss; Engram temporal validity separates storage from selection | direct Engram LR or router interventions at comparable scale, checked implementation/community reports, update telemetry |
| Checkpoint averaging, QAT and curriculum interactions | deep | P77 LAWA early-trajectory caveat, MoE alignment and QAT optimizer evidence; P76/79 schedule and data interactions | MoE/recurrent/QAT-compatible interpolation evidence and concrete evaluation/implementation reports |
| Teacher-scored KD/SFT | deep | P78 BPB vs generation quality; P80 OPD failure mechanisms; P81 task-specific student-aligned data/active generation and recursive synthetic-data qualification | direct D640 teacher-text completeness/factuality audits, heldout transfer, student-teacher capability delta and cost/reproduction evidence |
| Post-coherence experiments / evaluation | deep | P78 completed coherence curve (5 N64 prompts illustrative only); P79 temporal memory validity; P80 judge/data provenance; P81 synthetic-data fidelity | broad fixed95 manual/rubric review with item uncertainty, task-family coverage, N64/heldout checks; direct evidence for c-stage shortlist |
| Implementation / launch readiness | deep | runner supports seq512/coalesce/accum override; existing CPU smoke and flags validated; P78–81 no changes | lead must check checkpoint/live state at next approved resume; no live action by this lane |

Saturation remains: every listed topic needs two consecutive evidence passes adding no source that changes its conclusion. None is declared saturated; final three five-query rounds remain 0/3, and M1 review/M2/integration remain open.


## Pass 82 topic update
- Recurrent stability/loop-depth advanced: S456/S457 strengthen full-BPTT and useful-loop-computation diagnostics, but no D640-direct training intervention. Add frozen checkpoint per-loop progress/KL and matched-compute quality as c-stage check. Remains deep/unsaturated.
- Post-coherence evaluation advanced (S459/S460 adaptive depth and recurrence frontier), but requires code/reproduction and broad D640 evaluation.
- All other topic states unchanged; no topic saturated, final rounds 0/3, M1 review/M2/integration open.


## Pass 83 update
- Recurrent stability / loop-depth: deep; primary readout-scale blind spot plus runnable code add a norm-diagnostic candidate, but local D640 is terminal-CE-only and no direct D640 failure is shown.
- Post-coherence evaluation: deep; require per-loop recurrent-state norm and delta alongside terminal heldout quality; do not interpret them as capability scores.
- Implementation / live readiness: unchanged; only seq512 cooldown action is ready, with lead-controlled resume.
- LoopLM confidence is qualified by reported FLOP mismatch/single-seed critique; require matched training compute and variance before carrying claims forward. All topics unsaturated; three final rounds 0/3; M1 review/M2/integration open.
- Candidate depth check: official issue trackers for readout-blind-spot, DeepLoop, and Parcae opened; no user report surfaced, status = unverified rather than negative.


## Pass 84 update
- Sequence/context: deep; direct long-context studies reinforce training past target length and short+long quality mix, while dataset-decomposition code is costly/nonportable. D640’s seq512 cooldown remains ranked first; no 512 curriculum change.
- Data/WSD: deep; WSD literature supports stable branch + cooldown, not a new cooldown fraction/mix switch.
- KD/SFT/evaluation: ProLong reproduction report elevates scorer/answer-format validation alongside quality checks.
- Implementation: exact run preflight corrects stale `grad_accum=32` recommendation; preserve 131,072/update with `grad_accum=16, coalesce=1`.
- All topics unsaturated, final rounds 0/3, M1 review/M2/integration open.

## Pass 92-94 decision stability

- Three concluding 5-query rounds logged, S503-S508 saved, rankings unchanged; new KD/repetition/QAT transfer risks strengthen checks.
- Top single-run 512 switch already completed at step 50,000 with 262,144 tokens/update, not the original 131,072. Research guard and focused tests pass; no additional live change.
- Topic saturation not certified across all eight topics. Independent M1/M2 still unavailable due exhausted Pro fleet quota. Leave t-train.27 open until lead-owned review and coherence acceptance.
