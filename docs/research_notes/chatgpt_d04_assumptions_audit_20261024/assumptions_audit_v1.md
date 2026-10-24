# Tensor64 distillation assumption audit v1

**2026-10-24, lane M / deep review, READ-ONLY repository audit.** No repository edits, commits, downloads, weights, inference, GPUs, WRX access, private corpus, or physical console access. Test drafts and this report live exclusively in the z-agent task directory. **Verdict: NO-GO on a new soft-label cache or a confirmatory KD winner until the protocol repairs below pass.** This is not a veto on the separately authorized Q16 CE-only work, subject to its own freeze and GPU admission.

## Executive finding

The v3 teacher-selection report has already corrected several historical errors: 9B is no longer the control, 481 scored positions/s and median top-32 >=0.90 are no longer hard gates, and BPB/AA rankings do not establish student transfer. The Q16 packet is deliberately **NOT FROZEN**. The remaining weak assumptions concentrate in four dependency chains: (1) teacher probability has the right *conditioning, positions, vocabulary and probability mass*; (2) candidate students are sufficiently trained and compared with unbiased statistics; (3) source data, selection and confirmation genuinely do not overlap; (4) savings in tokens and factorised heads survive an actual N64 implementation. A beautiful GPU-hour Pareto frontier drawn over invalid soft labels is still invalid.

**Stop-the-line ordering:** before admitting an expensive teacher cache, require a CPU projection/context audit and an unbiased fixture; before student arms, require true train/eval disjointness and a small CE learning-curve/optimizer feasibility run; before any teacher winner, compare matched CE/KD student checkpoints with paired seeds and real, all-in GPU hours. The existing owner pause on KD remains binding.

### Source ledger and evidence taxonomy

Short path labels used in the table (all rooted at `/Volumes/NVM/AI_Coding_Projects/Tensor64/`):

- **V3** = `docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md`; **Q16** = `docs/research_notes/2026-10-24_q16_trial_prereg_freeze_packet_v1.md`.
- **F23** = `docs/research_notes/2026-10-23_teacher_selection_factors_and_engram_moe_plan_v1.md`; **C23** = `docs/research_notes/2026-10-23_kd_teacher_conditioning_v1.md`.
- **H23** = `docs/research_notes/2026-10-23_kd_row_b2_50_q9b_prereg_draft_v1.md` (HISTORICAL only); **AX** = `docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md`.
- **KDC** = `experiments/teacher_transfer_v1/kd_cache_v1.py`; **P1** = `experiments/teacher_transfer_v1/teacher_p1_map.py`; **MARG** = `experiments/teacher_transfer_v1/marginalization_fixture.py`; **PACK** = `experiments/teacher_transfer_v1/teacher_cache_packet.py`; **HF** = `experiments/teacher_transfer_v1/t64_cache_hf.py`; **LOSS** = `experiments/t64_quality/kd_loss_v1.py`; **ALM** = `experiments/teacher_transfer_v1/alm_loss.py`.

**Measured here** means reading source, executing standalone CPU fixtures with toy text/logits, not trained-model validation. **Previously recorded repo measurement** means a claim in those notes whose original environment/raw private material was *not* independently rerun. **Primary publication** means a paper's own evaluation of its own different students, not Tensor64 transfer. **Proposed gate** means unimplemented or unfrozen. The scores below are audit priority = **impact (1..5) × uncertainty (1..5)**, not statistical probabilities.

## Assumptions and cheapest falsifiers

| ID / impact×uncertainty | Where (exact file:line) | Evidence **for** / **against** or unknown | Cheapest falsifier (CPU first) | Exact freeze/manifest protection |
|---|---|---|---|---|
| **A01 25/25: KD should improve CE at ~90M student** | V3:208-229, F23:1-4, H23:5-7 | FOR: distillation can improve smaller students in published controlled settings [P1,P2]. AGAINST: no **new teacher-to-Tensor64 student** outcome exists (F23:3); severe capacity-gap studies show better teachers need not yield better small students [P2,P3]. | Check current CE baseline and matched freeze manifests; then a **predeclared tiny matched** CE/KD negative-control pilot, not teacher selection by BPB alone. | `primary_control=CE_only`; `decision=KD_minus_CE`; `null=KD_does_not_help`; never assume a positive KD coefficient. |
| **A02 25/25: 41.6–50M student tokens suffice to identify useful KD** | V3:215-217, H23:3-6; Q16:9,15-20 | FOR: a cheap protocol can diagnose integration. AGAINST: 50M is a chosen **screen**, not a converged quality budget; Q16 estimates 200M bytes = only ~763 updates and suggests 800M extension. An undertrained student may learn an easy teacher signal without retaining knowledge. [P1] models data/compute dependence but cannot certify this geometry. | Plot CE-only validation/learning-curve slopes at 20/50/100/200/800M **bytes**, plus update counts; predeclared fit/power simulation from pilot variance. | `stage=feasibility` until learning-curve plateau/stability; explicitly separate screening from confirmation; freeze extensions before scoring. |
| **A03 25/25: P1 first-piece projection is harmless** | KDC:68-88, MARG:2-13, V3:196-205; AX:12-37 | FOR: first piece provides a cheap boundary approximation; the repository explicitly labels it approximation. AGAINST: MARG:8-10 drops END mass, which requires another teacher evaluation. I constructed a **0.20 TV** synthetic counterexample for one inner-token prefix: true next-piece distribution 0.3/0.7 versus approximation 0.5/0.5. ICLR 2026 gives an exact/approx recursive alternative [P4]. | `test_p1_marginal.py` plus finite-state exhaustive tiny-vocabulary oracle, sweeping teacher END mass, partial UTF-8 pieces, ambiguous segmentations. | `projection_method=P1_APPROX`; separate `boundary_exact_rate`, `approx_TV`, `END_mass`, `unscorable_mask`; forbid “exact KD” labels until reference equality. |
| **A04 25/25: teacher/student conditioning identical because decoded bytes agree** | C23:5-18,24-36; KDC:4-8,55-65; PACK:43-90 | FOR: byte round-trip is a necessary validation. AGAINST: C23 records **0/1,920 exact canonical sequences** for every nonidentity student tokenizer, with ~21.5% more teacher pieces in one case; canonical byte boundaries cover just 81.59% (frozen 8K), 90.77% (Qwen-mix 16K, AX:17-23). Same bytes are not same model hidden state/context. | Use canonical tokenizer on small public toy windows; compare exact prompt ID vectors, BOS/EOS/left context, predicted next-byte span, label masks and context hash; reject mismatches even when decoded text agrees. | `teacher_conditioning={canonical_prefix,piecewise_expansion}` as distinct arms/cache keys; add byte-prefix/context-equivalence receipt and eligibility count. |
| **A05 25/25: top-32 + stored tail contains enough information for KD** | V3:134-151,195-206; H23:9-16; HF:30,59-83,97-108; LOSS:59-69 | FOR: using a tail bucket is better than discarding it. AGAINST: the bucket loses how student mass is distributed within tail; k=32 is hard-coded in HF:30, and H23's 0.90 median is only a *historical* gate. Very poor early context coverage reported in H23:17-19. | Replay identical synthetic/full-softmax rows for k=16/32/64/128, compare full-vocab cross-entropy gradients and argmax, by position and domain; test high-entropy/multimodal tails and collisions. | `k_sweep=[16,32,64,128]`, `k_selection_by_student_delta`; raw and conditional tail recorded, never only median. |
| **A06 25/25: projectable mass, excluded mass, conditional tail are interchangeable** | C23:38-47; P1:39-77; HF:59-83,97-108 | FOR: newer HF route returns projectable mass `M` separately. AGAINST: old KDC:8-10 prose says dropped specials, but C23 measured **21/21 declared teacher specials mapped** by legacy projection, including 20 mapped to ordinary token `<`. Probability normalization can hide invalid excluded mass. | `test_projected_mass_quantization.py`: AST-exec the exact NumPy reference projector, assert `M+X=1`, `sum(q_top)+T=1`, `X != T` for constructed logits; inject specials collisions. | Explicit `M_projectable`, `X_excluded`, `T_conditional_tail`, `mapping_special_policy_sha`; fail if excluded specials map to ordinary student IDs or if any identity is implicit. |
| **A07 25/25: BOS/EOS control IDs are semantically validated across teachers** | PACK:43-90,217-219; P1:8-11,49-61; AX:36-43; H23:7-10 | FOR: P1 verifies explicitly paired EOS IDs are added tokens; PACK does canonical re-encode with a logical separator. AGAINST: direct `PACK.plan_window` accepts any supplied `eos_t` integer: toy test passes BOS as EOS without error. An unreviewed Nemotron EOS pairing was noted (AX:40). | `test_bos_eos_canonical.py` produces **one expected failing guard** for wrongly paired EOS; checks legitimate translation and rejection of student pad. | `bos_id/name`, `eos_id/name`, `student_eos_to_teacher_eos`, `allowed_specials` with semantic cross-check against tokenizer config and replay; no arbitrary integer overrides. |
| **A08 20/25: Q4/NF4 teacher distribution is close enough to bf16** | V3:185-189,198-204,250-260; H23:8-12; HF:178-209 | FOR: quantization can make 24GB residency possible; HF's float32 output-head recomputation reduces bf16 logit rounding, and NumPy reference independently verifies *its own quantized logits*. AGAINST: those checks do **not** compare quantized and native teacher models. F23 reports previous NF4+paged bf16-expert scores, not clean 24GB reference. | CPU quantize **frozen synthetic logits** as a sensitivity red flag, then a very small admitted BF16/Q4 paired teacher subset; compare per-doc BPB, KL/TV, rank switches, early-position `M,T`, not just top-1. | `quant_reference` + frozen per-domain drift thresholds; label unmeasured precision drift **UNKNOWN**, not PASS. |
| **A09 20/25: teacher base BPB ranks student-transfer benefit** | V3:91-105,208-229; F23:6-20,74-93; H23:3,20 | FOR: lower teacher cross-entropy often helps in compute-scaling studies [P1]. AGAINST: capacity gap/relevance breaks monotonicity [P2,P3]; 48-window near tie ~0.0019 BPB is not decisive, and Tensor64 has no paired KD student result. | Regress heldout `Δstudent_BPB` against teacher BPB/entropy/cost after pilot, keeping teacher ID blinded until analysis; CPU power/variance code can specify the rule now. | `teacher_BPB_role=screen_only`; teacher winner requires an independent student CE/KD endpoint. |
| **A10 20/25: Q16 dense 16K, factorized 16K, and 8K comparisons isolate a head effect** | Q16:11,16,30-36; V3:208-217; AX:45-56 | FOR: Q16 fixes one compact trunk width/context and matches bytes, seed/order/optimizer; A0' is retrained. AGAINST: 8K and 16K differ in token count, embedding topology, update events and effective receptive field; Q16 itself calls out 7.14% fewer 16K tokens for identical bytes. Stage-1 head-vocab change is **not** teacher-transfer evidence. | CPU construct equal-byte and equal-token replay ledgers (positions, EOS, batches, sequence lengths, optimizer step count); variance/cost counterfactual under both denominators. | Separate `experiment_block={tokenizer,head,trunk}`; only compare teacher *within* a frozen student tokenizer/geometry; treat cross-tokenizer Q16 as a system tradeoff. |
| **A11 20/25: equal student training steps = equal exposure/compute** | V3:213-217,230; Q16:16,21-26 | FOR: equal steps is a useful controlled optimization view when tokenization matches. AGAINST: byte- versus token-normalization changes gradient count and the 8K stream has more tokens; even equal 262,144 bytes/update can yield different number of predicted tokens and FLOPs; geometry varies. | Replay first 20 batches without training, emit exact bytes, real tokens, pad/loss positions, per-arm theoretical FLOPs, optimizer steps. | Predeclare two estimands: `equal_source_bytes_and_updates` (causal head) and `equal_total_measured_GPUh` (system); report actual exposures independently. |
| **A12 20/25: 2 or 3 seeds suffice and paired document bootstrap captures all variance** | Q16:31-34; V3:35-39,169,213-227 | FOR: paired seeds and documents reduce noise, and v3 suggests >=5 finalist seeds. AGAINST: only two Q16 seeds; clustered evaluation documents re-used across seeds are *not independent experimental replicates*. The 0.010 BPB Q16 rank tolerance is not power-justified; final outcome may be INCONCLUSIVE. | CPU seeded nested bootstrap/permutation simulation with seed, source cluster and domain factors; compute power curves from CE-only variance without looking at treatments. | `analysis_unit=training_seed`, document/source clustered uncertainty **nested**, simultaneous CIs for multiple arms; reserve “underpowered/inconclusive” as valid verdict. |
| **A13 20/25: disjointness can be assumed from separate filenames or random splits** | V3:103-105,152-170,181-190,250-260; Q16:27-34 | FOR: Q16 lists `q16_disjointness_gate.py` as a prerequisite; v3 correctly insists on author/site/source and near-duplicates. AGAINST: Q16 explicitly says present receipt is **G1-view-only**; v2 has **no verified post-cutoff** recent-text set. Teacher pretraining contamination is unobservable without additional evidence. | CPU hash exact source IDs, Unicode-normalized text, minhash/shingles and source-cluster overlap across **all** manifest partitions; inject one near-duplicate and one same-author variant and require FAIL. | `train/selection/confirm/test/teacher_screen` split receipts pinned before peeks; `source_id`, `author_id`, `time_cutoff`, `overlap_report_sha`; unknown teacher exposure stays `UNKNOWN`. |
| **A14 20/25: original UTF-8 BPB completely equalizes tokenizers** | V3:165-169; Q16:33; F23:21-28 | FOR: original byte denominator permits sensible model comparisons of text likelihood across different token counts, a substantial improvement over token PPL [P5]. AGAINST: tokenization, normalization, special policies and prefix conditioning still alter the probability distribution, explicitly acknowledged in V3:167. Averaging per-doc BPB differs from total NLL/total bytes. | `test_q16_bpb_cluster.py` demonstrates a 10-byte and 1000-byte document with very different mean-per-doc versus total-byte BPB; add Unicode NFC/NFD and EOS fixtures. | `score=total_nll_bits/total_original_nfc_utf8_bytes` within each domain; report document-macro also, never swap them; fix BOS/EOS/scored span. |
| **A15 20/25: teacher and student context windows are interchangeable** | V3:183-204,208-217; C23:24-36; F23:66-73 (left-context finding) | FOR: stage replay fixes window-reset protocol; target context 256 is documented in Q16:11. AGAINST: F23 records up to two `left_ctx` student tokens unseen by teacher; window resets and recurrent state alter first-token logits. Teacher native 8K/16K tests have little bearing on 256-token student use. | CPU compare eligibility and context hashes for window reset, 256-token truncated, real EOS and left-context toggles; demand exact logit predecessor index including first position. | Freeze `context_window_tokens`, `reset_policy`, `left_ctx_mode`, `recurrent_state_policy`; unconditioned first-two labels pure CE unless teacher prompt matches. |
| **A16 20/25: alpha=0.5, T=1, fixed schedule are near-optimal** | H23:7; V3:203-206,216-229; LOSS:76-94 | FOR: the values are explicit and reproducible, the adopted `per-position` loss correctly keeps CE-only on unaligned positions (C23:36; LOSS:76-94). AGAINST: no Tensor64 alpha/temperature curve; teacher entropy and student capacity matter [P6]; teacher posterior calibration may change with quantization. | CPU finite-difference and gradient-norm fixtures on toy logits for `lambda in {0,.25,.5,.75}`, `T in {.7,1,2}`, alignment rates and extreme tails; cheap one-seed debugs only to choose a fixed small grid. | Predeclare alpha/T alternatives, proper `T^2` convention for scaled-logit KL, domain+entropy strata and rules; no post-hoc tuning on confirm data. |
| **A17 20/25: off-policy fixed-text soft labels dominate hard or sampled-continuation KD** | V3:197-206,208-222; F23:29-37 | FOR: gold-text teacher-forcing is cheap to cache and fully aligned with CE. AGAINST: on-policy distillation samples states the student visits; error correction may matter more than dense labels on unseen teacher states [P6,P7]. Sparse top-k labels are an approximation, not automatically superior to generated text. | CPU-only replay quality fixtures to verify gold labels, synthetic samples and student-token masks can share scoring; preregister **one** cheap hard/sampled arm on independent eligible texts before large cache. | `control_arms=[CE,teacher_hard_or_sampled,soft_KD]` where budget admits; `on_policy` an exploratory separate block, never silently merged with off-policy. |
| **A18 20/25: student architecture and Engram/MoE are irrelevant to KD benefit** | F23:29-37 and §7, V3:208-224, Q16:35 | FOR: a dense student isolates initial teacher transfer. AGAINST: Q16 first tests **compact 12-18M width-512** trunk (Q16:11), historical CDB3 is ~35.6M trunk and v3's rough ~90M is yet another regime; no evidence that rankings transfer across parameterization or Engram/MoE load balancing. | CPU compare topology manifests and resource cost; after a positive dense KD effect, run one predeclared 2×2 Engram-on/off interaction using a *single valid cache* with same student tokenizer/context. | `architecture_block_sha`, `head_sha`, `transfer_generalization_status=UNTESTED`; do not copy rank decisions across 12–18M, ~35M, ~90M students. |
| **A19 16/25: Stage A 512 and Stage B 2500 independent docs are adequately powered** | V3:152-170,169,226 | FOR: two-stage data-blind design with source-cluster bootstrap addresses earlier 48-window noise. AGAINST: precision depends on effective number of *source clusters*, document lengths, paired SD, and multiple candidates. Predeclared domain minimum 500 does not guarantee target-specific statistical power. | CPU pilot-only bootstrap sample-size curves by domain and site; permutation of treatment labels to validate familywise false-positive rate; simulate Stage A winner selection bias. | Freeze `effective_N_clusters`, per-domain precision targets, Stage A elimination only for verified large-effect domination; Stage B remains untouched from screening. |
| **A20 16/25: unchanged held-out tasks imply no teacher contamination** | V3:152-179,181-190; Q16:27,33; H23:7 | FOR: new student train/val disjointness and publication cutoff checks are proposed. AGAINST: model training corpus exposure is not documented at individual-text level; public benchmark overlap and answer contamination cannot be ruled out by student-only hashes. | CPU metadata provenance: exact source time, mirrored text and known benchmark templates; hold out temporally newer writing **when legitimately verified**; do not invent. | Separate `student_split_disjointness=PASS/FAIL` from `teacher_pretraining_contamination=UNKNOWN/ESTIMATED`; hard negatives with novel paraphrases. |
| **A21 16/25: one resident 24GB route represents model score/throughput across contexts** | V3:107-133,184-189,195-205,232-249; AX:57-65 | FOR: v3 demands no paging, peak VRAM, quant/checksum and full pipeline timings, not decoder-only t/s. AGAINST: published 3090/4090 PP and decode aren't probability-cache write; recurrent state, attention masks, output head and batch size can change peak and rate. AX later cites a newer 1,320 t/s Qwen Q4 cache receipt: the v3 report's earlier MISSING is timestamped, not eternally missing. | CPU parse existing timing receipts for exact build/config and compute end-to-end throughput confidence ranges; GPU validation belongs admitted host only. | `route_sha`, exact checkpoint+quant + context lengths + batch + logits path, `cache_positions_s_p10_p50_p90`, warmed and cold overhead, offload=forbidden. |
| **A22 16/25: GPU-hour Pareto is determined by teacher cache time plus one student run** | V3:182-190,232-249; Q16:15-26 | FOR: V3 already asks to count quant verification, retries, scoring, student training, QA, amortization. AGAINST: Q16's 2–22 minute analytic FLOP estimate uses MFU from a different larger network; tiny-kernel launch and scoring/dataload can dominate. Cache reuse across multiple seeds makes amortization decisive; budget comparisons with different arms alter data quantity. | CPU spreadsheet-like enumeration of observed timing components including scorer, cache IO, spill, failures and amortization over 1/3/5/10 seeds; explicit sensitivity sweep for uncertain rates. | `total_GPUh = route_eval + quant_check + cache_build/N_reuse + CE_KD_students + all_validation + retry`; report both *marginal* and *program total* curves. |
| **A23 16/25: factorised Q16 head's simulated speed/memory implies shippable quality** | Q16:30-36; AX:45-56; F23:168-185 (console head probe); V3:220-228 | FOR: physical synthetic-weight 8K/16K probe and Tick calibration constrain hardware cost; AX records factorised 16K ~1.09MB head estimate, memory fit. AGAINST: **no trained rank-128 Q16 quality evidence**, no end-to-end new 16K decoder on hardware and fast PI isn't production default. Q16 quality tolerance could still reject the head. | CPU shape/ABI/INT4 packing and head quant saturation tests; do not label model quality measured. Physical final N64 gate stays separately scheduled. | `quality`, `ROM_bytes`, `RDRAM_KV_peak`, `physical_tok_s` independent gates; no N64 WIN from synthetic microbenchmark or Tick alone. |
| **A24 16/25: near-tied teacher families truly share comparable data tasks and prompts** | V3:25-39,72-105,152-179; AX:6-43 | FOR: v3 separates AA assistant capability from Base BPB and insists on native tokenizer/candidate SHA. AGAINST: published assistant indices concern served post-trained variants, F23's historical 48 windows are wiki/web starts, not N64 short dialogue; Gemma base stage previously ambiguous, tokenizer families differ. | CPU compare per-document prompt hashes, template/rendered text, EOS, source/domain labels, stage IDs and raw token counts; alert for any mismatch. | `teacher_track={base_nll,posttrained_behavior}`; preserve exact stage/revision and domain-stratified target-usage evaluation. |
| **A25 16/25: shorter text output is an unambiguous quality gain for the N64** | V3:207-231; AX:45-56 | FOR: N64 latency per turn and tokens/byte matter more than tokens/s alone. AGAINST: answer-length bias can improve time-to-completion while reducing completeness; deterministic IFEval-like constraints need accepted content, not token count alone. | CPU score fixed toy turns against task-specific required facts/format/length; compare byte-normalized latency on identical answer content, not arbitrary length. | `primary_quality` fixed; report `latency_to_valid_answer`, completeness, repetition, correctness, refusal behavior and budget; do not post-hoc reward truncation. |

### Immediate discrepancies and explicit non-findings

1. **The Q16 head trial and v3 KD trial are not the same experiment.** Q16 packet: A2/A3/A9/A0' at **12–18M non-head trunk, width 512, context 256**, two seeds, 200M NFC bytes (optional 800M) and 1,024 heldout documents. V3 teacher trial is a *proposal* for teacher/CE arms at 41.6M or 50M training positions with three paired seeds. Neither trial validates claims about a separate ~90M student without an explicit architecture block.
2. **Known good safeguards should be kept.** `teacher_p1_map.py:39-77` already excludes non-shared added tokens; `teacher_cache_packet.py:43-90` performs canonical byte-stream equality and pad rejection; `t64_cache_hf.py:59-83` uses float64 full-softmax P1 projection, stable tie sort and independent NumPy reference; `kd_loss_v1.py:76-94` implements correct *per-position* CE-only masks. These protect their narrow contracts, not the correctness of P1 as a next-byte probability oracle or BF16-equivalent quantized teacher logits.
3. **Do not upgrade reported HOST/ANALYTIC to local measured.** The 48-window BPB ranking, Q16 token density, tokenizer coverage and N64 head probes are historical repository observations/claims read from source notes. This audit did not inspect their private primary measurement assets or any model checkpoint.
4. **Cache schema versioning is not cosmetic.** Current HF path `TOPK=32` in `t64_cache_hf.py:30` and `top_k=TOPK` in its write schema cannot implement v3's k=16/32/64/128 just by editing the manifest. A new schema/implementation, reviewed and frozen *before* producing chunks, is necessary.
5. **EOS safety is one testable gap, not proof of live corruption.** The toy `plan_window` invocation with wrong `eos_t` is accepted, but the tool's CLI has external setup steps. We did not demonstrate a bad real frozen chunk. Add a semantic validator and run the precise real-tokenizer fixture with approved inputs before declaring a cache valid.

## The five assumptions most likely to waste GPU-hours

**Rank 1: A03/A04 projection and conditioning are faithful.** Failure invalidates *every labelled soft target* from a large cache; if a 41.6M-position cache cost 6–30 GPU-h and gets reused by 3–5 seed arms, the wasted program cost multiplies. **Retire first with CPU-only** exact-oracle/marginal fixtures, per-token byte context IDs and loss-mass conservation. A passing first-piece top-32 mass check is not enough. **Go/no-go:** the pipeline must label approximation and quantify error; unvalidated exact-KL comparison means BLOCK.

**Rank 2: A01/A09 an apparently stronger base teacher actually improves a tiny student relative to CE.** This is the economic central risk: a top BPB teacher may yield zero or negative student gains, even when its scoring is immaculate. **Retire second** by small, *already-valid* teacher cache, tiny matched CE/KD student feasibility, then predeclared 50M/200M exposure with 3 paired seeds. Do not run five expensive caches simultaneously before one teacher demonstrates value; small hard-target continuation can be a discriminating control.

**Rank 3: A13/A20 evaluation and training sets are source-disjoint.** A leaked evaluation makes comparisons uninterpretable and can mislead every later GPU experiment, regardless of precision. **Retire before all model selection** with cheap SHA/content/near-duplicate/source-cluster manifests. Student train/heldout PASS does not prove teacher pretraining cleanliness; the latter remains UNKNOWN.

**Rank 4: A08 quantized teacher logits preserve the intended signal.** A resident quantized forward path can be mathematically self-consistent while substantially different from its original teacher. **Retire before cache enlargement** with deterministic CPU synthetic sensitivity, then only with an admitted GPU: a small paired exact checkpoint reference comparing BF16/FP32-head vs Q4/Q5 on the same native contexts. A 32/33 tie exception does not excuse biased entropy or early-position probability drift.

**Rank 5: A02/A10/A11 the student has enough training exposure and an unbiased optimizer/tokenizer comparison.** If Q16's 200M bytes/763 steps leave the 12–18M trunk undertrained, apparent no-difference or “rank failure” can waste subsequent teacher comparisons. **Retire with CE-only anchor learning-rate probe and checkpoint progression**, independent tuning set, 20M/80M/200M and predeclared 800M extension. Make tokenizer/head effects an orthogonal block and measure bytes, tokens, steps and FLOPs separately.

*Costs above are illustrative ranges, not measured or budget estimates for the current run. They show the waste mechanism, not the cost of a particular model. Source V3:134-151 and 232-249 presents a rate-based formula but no verified common cache rate; Q16:15-26 presents an analytic head trial estimate on another model's MFU.*

## Order of experiments that retires risk earliest

| Order / resource | Frozen question | Required output and hard stop | Downstream GPU spend protected |
|---|---|---|---|
| **0: CPU, minutes; no private text** | Does the proposed cache represent the right bytes, BOS/EOS, predecessor context, probability partition, k ties and END mass? | Execute scripts in this task directory, add short *real-tokenizer* fixtures by owners, prove stable cache keys, report approximations; any semantic EOS mismatch **BLOCK**. | All caches |
| **1: CPU, before any new labels** | Is train/selection/confirmation/test independently source-disjoint? | Hash/cluster receipts across all requested partitions; any source overlap or missing rights **BLOCK**. | All selection and transfer |
| **2: CPU then authorized tiny GPU** | Which numeric precision/routing makes an honest teacher? | Test quant drift on fixed 128–1024 example subset, native teacher conditional vs quant; verify 24GB residency and no offload, end-to-end *cache* p10/p50/p90. No big cache unless both pass. | Most cache-generation hours |
| **3: Authorized CE-only anchor first** | Is the Q16/student optimizer healthy with enough unique exposure? | Stage 0.5 LR check on tune split; report all checkpoints and learning-curve slope, training tokens/bytes/updates; if still descending quickly at 200M, mark **INCONCLUSIVE**, extend only as predeclared. | Every full paired KD arm |
| **4: One valid mini-cache + matched students** | Does KD *at all* beat fresh CE for a candidate-faithful student? | 1–2M diagnostic only (no winner), then at most a few preregistered teachers with 3 paired seeds, hard/sampled alternative if affordable. If no positive signal do not go to 650M. | Entire teacher-search expansion |
| **5: GPU budgeted confirm, then N64** | Which treatment is Pareto viable for shipping? | 5+ seeds **only if** preregistered precision conditions demand it, new student-test split, matched bytes and hours estimands; then physical ROM/RDRAM/tok/s/quality gate under hardware lane admission. | Product decision |

**Critical order refinement:** the cheapest **CPU** parts of row 1 precede GPU row 2. An orphaned Q16 8K anchor or a failed Q16 disjointness receipt is an immediate INCONCLUSIVE, not a reason to start student arms. Teacher KD is still paused, so passing these gates does **not** authorize its resumption. Q16 CE-only work has a narrower owner-approved scope, and any wrx-lead admission remains independent.

## Proposed exact pre-registration edits (patch-style; handoff to t64-codesign / t64-training)

These are **proposed deltas**, not patches applied to the repository. Preserve the old frozen B2-50-Q9B row, its history and immutable receipts. Apply to a new versioned v3/ Q16-freeze draft with owner approval, then freeze hashes before exposure. Owners: **C** = t64-codesign, **T** = t64-training, **D** = t64-data, **W** = wrx-lead, **H** = hardware lane.

### C: v3 teacher protocol additions

```diff
+ stage_0_cpu:
+   source_partition_receipts: [train, selection_A, confirm_B, student_test, q16_tune]
+   disjoint_keys: [raw_document_sha256, nfc_document_sha256, source_id, author_id, near_duplicate_cluster]
+   teacher_native_context_hash: required
+   cache_context_hash: sha256(teacher_revision, tokenizer_sha,
+       rendered_prefix_ids, BOS, EOS, reset_policy, recurrent_state_policy,
+       student_tokenizer_sha, student_position_byte_end, projection_policy_sha)
+   stage_a_selection_only: true
+   stage_b_never_used_for_tuning: true
+   teacher_pretraining_contamination: UNKNOWN unless independently evidenced
+   fail_on_missing_essential_receipt: true
+
+ projection:
+   method: ["canonical_byte_boundary_exact_or_declared_approximation"]
+   P1_first_piece: EXPLORATORY_APPROX_NOT_EXACT_KL
+   report: [exact_byte_boundary_coverage, aligned_labelled_mask,
+     M_projectable, X_excluded, T_conditional_tail,
+     top16_conditional, top32_conditional, top64_conditional, top128_conditional,
+     END_mass, per_row_distribution_sum_error, projected_entropy]
+   invariants: ["M+X~=1", "sum(q_topK)+T~=1", "no_negative_mass",
+                "all_special_token_policy_checked",
+                "numeric_teacher_ids_preserved", "student_ids_in_range"]
+   topk: choose_by_predeclared_student_ablation_not_median_0_9
+   reference: CPU_exact_or_bounded_full_distribution_fixture
+   temperature: [explicit_T, scaled_loss_convention, post_T_mass_validation]
+   serialization: [dtype, row_checksum, renormalization_error_tolerance]
+
+ teacher_controls:
+   bos: {id: pinned, tokenizer_content: pinned, intended_role: verified}
+   eos: {id: pinned, tokenizer_content: pinned, intended_role: verified}
+   eos_pair: must_pass_tokenizer_semantic_fixture
+   non_shared_added_tokens: EXCLUDE_EXCEPT_EXPLICITLY_REVIEWED
+   padded_logit_rows: EXCLUDE
+   left_context: match_exactly_or_CE_only
+   special_policy_sha: required
+
+ precision_gates:
+   reference_route: exact_teacher_revision_and_high_precision_dtype
+   candidate_route: exact_quant_artifact_sha_and_GPU_backend_commit
+   qa_positions: preregistered_paired_subset
+   measurements: [delta_BPB, delta_entropy, TV, KL_on_valid_support,
+       top1_flip, topk_mass_drift, M_X_T_drift, early_position_strata]
+   thresholds: MUST_BE_FROZEN_FROM_TUNING_BEFORE_UNBLINDING
+   fail_closed_if_reference_unavailable: mark_UNQUALIFIED_no_precision_claim
+
+ trial:
+   control: fresh_matched_CE_only_student
+   independent_families: [equal_source_bytes_and_steps, equal_total_GPU_hours]
+   unit: document_source_cluster_and_training_seed_are_distinct_levels
+   paired_seed_list: preregister_3_for_pilot
+   confirmation_seeds: adaptive_only_under_predeclared_variance_rule
+   fixed_student: [architecture_sha, tokenizer_sha, head_sha, optimizer,
+      schedule, init_seed_per_pair, sequence_context, decoding]
+   exploratory: [hard_or_sampled_continuation, on_policy, alpha_T_grid]
+   winner_condition: improved_student_primary_metric_with_simultaneous_CI
+   outcomes: [delta_student_BPB, objective_dialog_pass, response_length,
+      complete_valid_answer_latency, ROM, RDRAM, cold_warm_physical_speed]
+   default_if_underpowered: INCONCLUSIVE
+   source_selection: teachers_screened_without_student_test_peek
```

**Mass semantics:** for a full original teacher distribution `p_t` and projection `f`, let `M=sum_{t:f(t)>=0}p_t(t)`, `X=1-M`, `q_s(i)=sum_{t:f(t)=i}p_t(t)/M`, and `T_K=1-sum_{i in topK}q_s(i)`. The **original teacher-space mass** represented by cached top K is `M*(1-T_K)`; unrepresented original mass is `X+M*T_K`. Crucially `T_K` is **conditional on projectable support**, while `X` is excluded teacher mass, and `END` is an *additional temporal/segmentation ambiguity* not interchangeable with either. A single scalar “coverage” cannot substitute for the tuple.

**Loss semantics:** existing `LOSS:76-94` correctly implements per-labelled-position `(1-lambda*m) CE + lambda*m KD` for a binary aligned validity mask `m`; keep it. Before a new cache, test whether mapped tail CE uses a correct **partition bucket**, not a uniform distribution over omitted student IDs. No arbitrary teacher ID substitution is valid across tokenizer families.

### T: Q16 head trial freeze additions

```diff
+ q16_status: FREEZE_PENDING
+ inherit_from_v3_teacher_selection: NONE_UNLESS_EXPLICITLY_LISTED
+ student_topology: {width: 512, ctx: 256, non_head_params: 12_to_18M,
+   exact_architecture_sha: REQUIRED}
+ baseline_A0prime:
+   must_be_retrained_on_identical_bytes: true
+   if_absent: ALL_A0_COMPARISONS_INCONCLUSIVE
+ checkpoints:
+   cumulative_original_nfc_utf8_bytes: [20000000,80000000,200000000]
+   optional_extension_predeclared: 800000000
+   no_fresh_restart_between_checkpoints: true
+ record_per_checkpoint: [unique_source_bytes, tokens_for_each_tokenizer,
+   labelled_tokens, optimiser_updates, data_reuse_count, actual_GPUh,
+   val_BPB_by_domain, train_val_gap, LR, grad_norm, QAT_saturation]
+ optimizer_selection:
+   common_arm_independent_LR_policy: tune_on_disjoint_split
+   use_Q16_stated_3e-4_vs_repo_2e-3_anchors: yes
+   never_tune_using_1024_doc_locked_scorer: true
+ inference:
+   sealed_scalar_batched_parity_with_frozen_numeric_tolerance: REQUIRED
+ uncertainty:
+   one_sided_noninferiority_convention: PREDECLARE
+   multiarm_simultaneous_CI: REQUIRED
+   seed_count: [1996,1997]
+   seed_power_status: MAY_BE_UNDERPOWERED
+   source_cluster_bootstrap: REQUIRED
+   threshold_power_justification: UNKNOWN_until_tune_estimate
+ decision:
+   at_200M: [PASS,FAIL,INCONCLUSIVE]
+   if_learning_unsettled: INCONCLUSIVE_then_predeclared_800M_if_admitted
+   stage_2_KD_status: OWNER_PAUSED
+   physical_gate_is_separate: true
```

**Important statistical qualifier:** Q16 is a *noninferiority-style* head screen: showing `ΔBPB <= +0.010` on upper CI is very different from demonstrating superiority. Q16:34 defines the comparison and one of the upper-confidence rules correctly but **does not yet justify the tolerance or power**. Keep the predeclared tolerances as engineering policy only, never interpret PASS as “same quality proven” without a precision statement. If using several head/stratum/tail conditions, declare multiplicity family and bootstrap the source level without treating repeated training seeds as extra independent documents.

### D / W / H: execution and economics additions

```diff
+ disjointness_receipt: fail_closed_on_train_vs_tune_vs_eval_or_source_overlap
+ document_score: sum_NLL_bits_over_scored_original_NFC_bytes
+ domain_weighted_score: sum_pinned_weight_d * domain_byte_weighted_BPB_d
+ retain_per_document_BPB: for_paired_analysis_not_naive_unweighted_primary
+ measured_cache_rate: [p10,p50,p90,device,context,batch,topk,disk,quant]
+ cache_cost: separate_one_time_build_from_amortized_per_seed
+ observed_program_GPUh: full_quant_qualification+teacher_cache+
+   CE_students+KD_students+scoring+validation+failures+retries
+ time_budget_rule: quality_gain_curve_vs_cumulative_measured_GPUh
+ hardware_gate: [N64_ROM_bytes,RDRAM_peak,KV_peak,actual_console_tokens,
+   cold_warm_tok_per_s,per_turn_latency,objective_answer_quality]
+ hardware_measurement_provenance: REAL_CONSOLE_not_simulator
```

**Owner routing:** C reviews source/byte/projection/manifest semantics and applies to *drafts only*; T owns freeze and quality statistics and must not authorize paused KD; D owns source split receipts; W owns 4090 admission, precision/reference and cache timing; H owns N64 locked physical verification. Any missing prerequisite should produce an explicit INCONCLUSIVE/BLOCK instead of “best effort” GPU consumption.

## CPU fixture deliverables and observed results

All drafts are under this task directory, import/extract repo CPU code without writing to the checkout, use no private data or teacher weights, and run with `/Volumes/NVM/AI_Coding_Projects/Tensor64/.venv/bin/python -B`. The pinned environment contains NumPy and tokenizers but **not PyTorch**. Accordingly the numeric projector draft AST-executes the *unchanged* repository `Projector.reference_row` NumPy oracle rather than claiming to exercise the live torch CUDA projection path.

| Draft | Guards and actual result | Limit |
|---|---|---|
| `test_bos_eos_canonical.py` | **3 tests: 2 pass, 1 expected failure.** Uses real repo `teacher_cache_packet.plan_window` with toy ByteLevel BPE. Exposes missing semantic EOS validation (BOS mistakenly accepted as EOS); normal EOS mapping and pad rejection pass. | Synthetic tokenizers, not the pinned Gemma/Nemotron files; CLI may validate IDs elsewhere. |
| `test_p1_marginal.py` | **2 pass.** Calls repository `marginal_next` and `position_metrics`; constructs END=0.40 and next-piece TV≈0.20, plus top-1 target coverage loss. | Shows approximation can fail, not failure magnitude on real students or real teacher logits. |
| `test_projected_mass_quantization.py` | **4 pass.** AST-executes original CPU `Projector.reference_row`; tests collision sum, lowest-ID tie choice, excluded vs conditional-tail conservation, rounded-logit drift and fp16 serialization. | Rounding is a synthetic perturbation, **not** Q4/NF4 benchmark; does not run torch kernel. |
| `test_q16_bpb_cluster.py` | **3 pass.** Reads the Q16 packet and exposes byte-micro vs doc-macro BPB and pseudo-independence of documents sharing a source. | Methodology fixture, not actual Q16 train/eval contamination audit. |

**Run status: 12 test cases total, 11 ordinary PASS, 1 EXPECTED FAILURE, zero unexpected errors after fixing a draft-harness missing `TOPK=32` constant.** The first attempt of `test_projected_mass_quantization.py` had 4 `NameError: TOPK` harness errors, fixed only in this task-directory draft; source repository untouched. The intentional expected failure is valuable: the desired semantic validator does not exist at `plan_window` call scope. Preserve that result in the handoff rather than hiding it.

## External primary publications and limits

The papers below are **primary author studies**, not measurements of Tensor64, ~12–18M Q16 students or the final N64 runtime:

- **[P1]** Busbridge et al., *Distillation Scaling Laws*, ICML 2025, https://machinelearning.apple.com/research/distillation-scaling-laws . Distillation returns depend on teacher/student quality, compute and use count; does not certify a 50M-token pilot.
- **[P2]** Zhang et al., *Towards the Law of Capacity Gap in Distilling Language Models*, ACL 2025, https://aclanthology.org/2025.acl-long.1097/ . Direct monotonic teacher-size assumption can fail; extrapolation to a ~90M student remains unvalidated.
- **[P3]** Yim et al., *Beyond One-Step Distillation*, EACL 2026, https://aclanthology.org/2026.eacl-srw.13/ . Multi-step can help when the student-teacher gap is excessive, shown for GPT-2/OPT-sized systems, not N64.
- **[P4]** Phan, Khisti and Ullrich, *Cross-Tokenizer Likelihood Scoring Algorithms for Language Model Distillation*, ICLR 2026, https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html . Exact subset-vocab scoring and rigorous/approx arbitrary-vocab methods are alternatives to P1 assumptions; read full algorithm and test its assumptions before importing.
- **[P5]** Singh et al., *Cross-Tokenizer LLM Distillation through a Byte-Level Interface*, ACL 2026, https://aclanthology.org/2026.customnlp4u-1.9/ . Byte-interface baselines can compete with complex alignment, with mixed results; their 1B–8B task scale does not prove a winner for 90M or 12–18M.
- **[P6]** Jin et al., *Entropy-Aware On-Policy Distillation of Language Models*, ICML 2026, https://proceedings.mlr.press/v306/jin26e.html . Reverse-KL on-policy training can suppress diversity under high-entropy teacher distributions; their math-reasoning results do not establish optimal alpha/T on conversational Tensor64.
- **[P7]** Li et al., *Rethinking On-Policy Distillation*, April 2026, https://arxiv.org/abs/2604.13016 . Compatible thinking patterns and genuinely new teacher capabilities are important; preprint findings are hypothesis generators, not local transfer measurements.
- **[P8]** On et al., *Knowledge Distillation for Large Language Models through Residual Learning*, ICLR 2026, https://proceedings.iclr.cc/paper_files/paper/2026/hash/608fe7e32f7b773545cc1d656a0fdc98-Abstract-Conference.html . Teacher knowledge can mislead small-student generalization, suggesting CE hybrid controls and teacher-feature alternatives; not proof such complexity is needed here.

**What remains unknown:** No actual new 4090 quant-vs-bf16 teacher logit pair, top-k cache signal sufficiency measurement, independent v3 training/selection/test disjointness receipt, full student CE/KD comparison, meaningful teacher-rank correlation, or Q16 INT4 final quality trial was run in this read-only audit. These are conditional next steps, not silently satisfied gates.

## Recommendation and handoff

**C (codesign):** incorporate special semantic validation, explicit conditional/raw mass accounting and the exact-versus-approximation label into its draft review; require an oracle for P1 or designate it an ablation. **T (training):** freeze source partitions and statistical unit policy before allocating cache hours; run CE-only head anchors first, then pair true CE and KD at the same student topology. **W (runtime):** certify quantized teacher routes by *per-position logits/cache* metrics and reference drift, not published prefill speeds. Preserve paused KD ownership. Only after a demonstrated quality improvement should anyone plan hundreds of millions of teacher positions.

**Bottom line:** The selection plan is directionally much stronger than its v2 predecessor, but the immediate research opportunity is not another leaderboard sweep. It is eliminating invalid gradient targets and biased freeze decisions while experiments are still cheap.

STATUS: DONE
