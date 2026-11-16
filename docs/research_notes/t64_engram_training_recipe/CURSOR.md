# Engram training recipe cursor

## Topic status

| Topic | Status | Evidence / next question |
|---|---|---|
| Insert timing, gate and LR | deep | DeepSeek primary: joint pretraining, zero-output convolution, table LR×5/WD0; Qwen3.8 instead reports Adam/no decay/no multiplier. No controlled mid-run insertion. D640 V projection is zero-init. Paired 1×/5× probe; no gate warmup evidence. |
| Separate/frozen training and sparse updates | deep | DeepSeek co-trains; Memory Grafting and Qwen PLE transfer train a target-side reader against a compatible pretrained frozen table; no source supports freezing a random D640 table or pre-filling it against this core. PyTorch SparseAdam requires sparse-layout gradients; local V2 lookup currently uses F.embedding default path. No source supports global row-frequency gradient scaling for Engram. |
| Size and 4-bit retention | deep | Low-Bit N-Gram supports 4-bit under a different QAT; Qwen3.8 reports loss-only gains from larger tables while downstream saturates/diverges. D640 fake-QAT differs; no direct stochastic-rounding evidence. Keep configured size/bits pending paired test. |
| MoE and recurrent placement | deep | DeepSeek/Qwen single shallow placement evidence; Qwen reports depth results differ but single layer sufficient. D640 injects once after a full physical block, not before attention and not per loop. Keep step 0; location probe only. |
| Measurements | deep | Local telemetry has gate bins/touched rows but not gradient-nonzero/actual deltas. Upstream issue and independent replication show train loss/perplexity can diverge from downstream outcomes. Complete DEV BPB plus task/domain metrics; memory-off is a stress test. |

## Pass 1

Read prior Engram synthesis (181-source corpus) before discovery; do not duplicate its generic literature survey. This focused pass targets insertion and low-bit/stage evidence.

Search rounds: (1) `DeepSeek Engram 2601.07372 gate initialization training warmup optimizer table`; `DeepSeek Engram model training recipe engram_after_step gate K projection zero initialization`; `n-gram memory language model add memory mid-training gate zero initialization table warmup paper`; `quantization aware training n-gram embedding tables 4-bit stochastic rounding language model`. (2) `site:arxiv.org/abs/2601.07372 DeepSeek Engram conditional memory allocation layer placement training appendix`; `DeepSeek Engram paper frozen backbone separately training memory tables alternating updates gate initialization`; `n-gram embedding table sparsity gradient frequency scaling optimizer sparse rows language model paper`; `FactorEngram insertion layer ablation 340M 1B paper`.

Opened primary/implementation pages: Engram implementation README, Low-Bit N-Gram arXiv, NVIDIA NeMo Engram docs, NGM arXiv, TRIME ACL Anthology PDF, DeepSeek Engram arXiv paper. DeepSeek appendix confirms table Adam, LR multiplier ×5, zero decay, convolution zero-init and layer IDs [2,15]. It inserts the branch before standard attention/MoE and reports layer 2 is best for a single module while two smaller modules at layers 2 and 6 improve further; these are 30-layer non-recurrent models, not evidence to repeat injection on every D640 group/loop. DeepSeek trains jointly (no table-only or mid-run insertion comparison disclosed). Existing D640 `EngramV2` initializes V projection to zero (identity) and table/K projections normal(0,.02); forward adds gated residual, exposes mean gate plus 16-bin gate and touched-row telemetry. Config `engram_after_step=0` corresponds to first executed block: module inserts at exactly one effective step, not every repeated loop. Low-Bit N-Gram finds 4-bit preserves >99% of table validation-loss gain in three scratch-trained families; DeepSeek/Qwen compression is post-training, so no direct N64 QAT result.

Searches found additional candidate leads: FactorEngram, Engram small-model frozen-base experiment, memory grafting, SCONE scaling embeddings, newer low-bit per-lookup quantization and sparse-row scaling. Not saturated. Opened source count: 6.

## Pass 2

Six new discovery queries cover frozen-core training, FactorEngram placement, sparse-table updates, plus two official PyTorch API pages; six new opened URLs added this pass (S7-S12). FactorEngram's tested effective insertion is before attention in middle layers, but it trains from scratch at 340M/1B—not mid-run insertion. Memory Grafting is genuine offline frozen hidden-state memory but importantly trains the recipient's gate/projections and retains a trainable Engram fallback; this is not warm-starting ordinary hash rows. SCONE's 2M vocabulary GPT-2 result (7.3% of rows >100 updates after 100M tokens) is a cautionary tail result, not a direct Engram-row histogram. PyTorch SparseAdam docs clarify sparse gradients must be sparse-layout; only sparsely visited rows don't by themselves mean SparseAdam semantics. Low-bit paper specifies BF16 master rows quantized on forward, not stochastic rounding; its 4-bit gains are strong but method differs from N64's per-row fake quant.

Open leads: inspect exact Tensor64 trainer optimizer/state schedule, table params/byte calculation and eval-with-memory-off tooling; inspect FactorEngram PDF and sparse Engram small-model code for any credible late insertion or core-frozen training. No saturation rounds completed. Opened source count after pass 2: 12 URLs.

## Milestones

M1/M2 not fired. Fire M1 only after all five topics have evidence (first-pass); M2 only after saturation. Final-web: Pro (cross-source decision on stage timing, optimizer and recurrent/MoE placement).


## Pass 3

Ran four additional search queries spanning conditional-memory sparse-update training, warm insertion, low-bit QAT and D640 local implementation; three new primary/official URLs opened (S13-S15), bringing opened-page count to 15. GateRQ is a post-training, gate-aware inference compressor: it shows why access frequency alone may be a poor proxy for quantization error, but it does not establish training-gradient scaling policy. Conditional Program is another compressed lookup representation; its abstract is not enough to recommend integration. The official lowbit-ngram repository was opened but code/license/release not yet audited.

New local finding: D640 EngramV2's 4-bit path is symmetric per-row absmax quantization with round-to-nearest plus straight-through estimator; its row tables are `nn.Parameter`s looked up using default dense-gradient `F.embedding`. Consequently touched-row telemetry is not update count, and SparseAdam is not a drop-in until sparse gradients are implemented. Existing training script selects AdamW groups through shared `param_groups` and `engram_lr_mult`; inspect that helper and schedule behavior next.

Open: verify local optimizer grouping and warmup/scheduler for effective from-scratch training recipe; audit Conditional Program and FactorEngram full text/code; establish held-out bits/byte protocol and Engram-off ablation without a GPU run. Continue at least five distinct queries per round. No saturation rounds completed.


## Pass 4

Six additional distinct queries (across two batched discovery calls) found three new relevant sources (S16-S18) plus a corroborating discussion (S19), total opened sources 19. This is a conclusion-changing refinement: an independent small-model Engram replication reports frozen-base training is implementable but large token-level perplexity gains did not consistently transfer to three downstream benchmarks. A neighboring preregistered OE study reports early freezing at update 100/300 retained only 0.32/0.60 of gain, while 10× lower LR retained 0.98 (one seed); another study reports a custom moment-free update close to Adam even with 18–32% row visitation, but limited to OE and specific schedules. These challenge extrapolating DeepSeek's LR×5 as mandatory/optimal while reinforcing no early-freeze default.

Local implementation confirmed through `experiments/t64_quality/train_t64cs.py`: Engram table parameters get their own group with weight decay 0 and `lr_mult=engram_lr_mult` (production config 5.0); other parameters split decay/no-decay. Main trainer uses AdamW by default; step scheduler applies shared LR times per-group multiplier. D640 currently has `use_engram=false`, so do not touch active run. `EngramV2.fake_quant_rows` uses symmetric per-row absmax scale, round-to-nearest and STE; unlike paper's learned Lloyd-Max scales/BF16 master method, D640 quantizer should be tested as implemented.

Update recommendation: keep co-training from step 0 through the full WSD schedule at planned restart, baseline table group LR×5 and WD0 (DeepSeek match), preserve V-projection zero init. Add short, paired 3-arm LR probe (0.5×, 1×, 5×) with all else held constant; do not freeze memory early or insert into already-running model late absent fresh full-horizon run. A frozen core+trainable Engram is optional diagnostic, not primary, because no D640-scale evidence and perplexity can mislead downstream. Inference/eval must report fixed held-out BPB (and byte-normalized BPB for model-size comparisons), Engram-off delta, gate histogram/touched rows, and per-table gradient norm/update counts if available.

M1 attempt: required ChatGPT Web runner returned backoff (`conversation would not load`), no prompt sent. No new request made. Resume the exact runner path after its cooldown; not counted as fired. No saturation rounds completed. Next audit: probe the D640 held-out evaluator and baseline protocol; query exact count/table warm-start options and 2026 Engram variants.


## Pass 5

Five distinct searches over factorized memories, tokenizer portability, Qwen PLE, fresh Engram variants and frozen-base reports, plus full-text reads, added five new opened URLs (S20-S24; total 24). FactorEngram full text reinforces joint scratch training and pre-attention/middle insertion at 340M/1B; TN-gram and tokenizer-agnostic Engram are representation/hash changes, not training recipes. Conditional Program is confirmed post-training storage compression and cannot inform D640 QAT training. Low-Bit N-Gram full text clarifies its shared codebooks + BF16 per-row scales and post-training setup; 4-bit remains a credible target but D640 uses different symmetric fake-QAT. No evidence supports a mid-run standard-Engram insertion or frozen core as better than joint pretraining.

New implication: the paper's consistent pre-attention placement and local code's insertion after whole block output are not equivalent. Need verify exact hook and decide between step 0 vs a subsequent effective step only through a cheap code-controlled placement comparison, not by translating DeepSeek's physical-layer index literally. One single injection overall is still the conservative default versus repeated insertion each group/loop.

The focused search has new candidates but no saturation. M1 remains unsent due browser cooldown. Next: examine official Qwen3.8 architecture training description for PLE LR/initialization, and map the local D640 block execution insertion point with line-cited code; get five-plus fresh queries and inspect full papers on warm-start/counterexamples.


## Pass 6

Five fresh searches across Qwen PLE recipes, late insertion, official Engram optimization, held-out BPB, and SFT offload surfaced two new sources (S25-S26), raising opened source pages to 26. The primary Qwen3.8 report's fixed-parameter location sweep finds the 2nd layer a good single location and no consistent benefit from distributing the same parameter budget across layers; larger tables reduce LM loss while downstream metrics saturate/diverge. This triangulates DeepSeek's single shallow layer / second branch and reinforces the no-repeated-loop recommendation, while still not directly mapping to D640's post-block insertion semantics. Official Swift docs note CPU-offloaded PLE freezes under SFT and silently stops receiving full-parameter gradients; this is an offload limitation, not evidence for planned frozen-table training.

Saturation remains unmet: new evidence changes one placement nuance and the frozen-vs-joint interpretation; no two consecutive source-stable passes yet. Lead M1 still not sent pending browser cooldown. Next: precise Qwen training section on whether n-gram table is trained jointly at pretrain, open official DeepSeek paper schedule/release metadata, and measure D640 row exposure analytically from local hashing on existing data metadata only (no GPU or data mutation).

## Pass 7

Five new discovery queries and three opened primary/official pages (Qwen3.8 report, NVIDIA NeMo implementation docs, DeepSeek Engram paper) added one new URL (S27; total 27 pages). This opens a useful contrast: official Swift docs warn that Qwen PLE CPU offload can freeze rows during SFT, while NVIDIA NeMo's separate owner-sharded implementation reports a full-parameter SFT path with autograd routed to table-row owners and explicitly says only the indexers are frozen. These are mode-specific implementations, not contradictory experimental findings. D640 must verify actual table gradient and parameter updates, not infer from config flags or offload terminology.

Qwen3.8 paper assigns n-gram embeddings to AdamW (linear projections to Muon); no special table LR multiplier or distinct Engram warmup disclosed in the opened optimization section. This is an alternative precedent, not a direct setting for Tensor64. Qwen primary results support single location and loss/task divergence; its large architecture and optimizer differ substantially.

Code inspection: D640's hook is after the whole physical block, including attention and MoE/FFN, at engram_after_step. t increments once for each executed physical layer across groups/loops. Thus step 0 injects after the first physical block only; later-step ablation can be made by changing engram_after_step while keeping architecture fixed. No evidence warrants repeated injection per recurrent traversal.

Saturation remains unmet (new relevant implementation source and distinction). Opened count: 27 pages. Next: finish source-by-source placement/optimizer caveats; inspect report's exact PLE layer/optimizer section; look for direct joint-vs-frozen training evidence beyond the small-model secondary report; build held-out diagnostics recipe from actual validation API. M1 remains unsent, browser cooldown was the reason at last attempt.

## Pass 8

Five new, non-duplicate queries targeted joint-vs-frozen schedules, sparse row optimization, LR/warmup, and quantized training. Two genuinely new opened pages (S28-S29; total 29): the independent small-model Engram repo root and a peer-reviewed general stochastic-rounding paper. S28's limited four-run, 0.5B–4B frozen/full-FT study reports PPL gains without consistent downstream gains; it rules out “frozen base ignores Engram” as a sufficient explanation, but does not test step-0 vs mid-run insertion or D640 pretraining. S29 shows direct stochastic-rounded low-precision dense LLM training exists, but is not sparse n-gram table QAT evidence; retain existing local round-to-nearest STE rather than importing it.

No new direct cold-row/embedding LR or stochastic-rounding primary study changed the training recommendation. Existing local/rStation Over-Encoding evidence is adjacent and narrow: frozen-at-k loses gain in those tested runs; 0.1x table LR was within-band on one seed; it supports paired LR ablations, not direct D640 optimality. Do not generalize as universal sparse-table law.

Two-pass topic saturation is not yet met: this pass added directly relevant independent study and thus changes confidence around evaluation (loss vs task outcome), while other topics still have open questions. Opened source count: 29. Next: inspect actual report source code/release status and its training details; check official optimizer configurations; query one-time vs repeated recurrent placement, validate holdout/no leakage controls, and prepare initial recipe section for review.

## Pass 9

Five distinct queries covered official PyTorch optimizer/embedding semantics and table update exposure; two new official source URLs opened (S30-S31; total 31 pages). PyTorch specifies `nn.Embedding` dense gradients by default; `sparse=True` is required for sparse layout and only a subset of optimizers support it. Its AdamW algorithm updates moments/parameters per step; stable optimizer documentation distinguishes zero gradient (takes a zero-gradient step, retaining momentum effects) from `None` (skips the parameter). Local D640 uses F.embedding with nn.Parameter and AdamW, zero WD, so `touched rows`/hash visitation is not identical to actual row movement. This materially tightens diagnostics: count nonzero row gradients and parameter-delta rows separately, and avoid describing never-looked-up rows as frozen under dense Adam.

No case to switch optimizers: SparseAdam is not compatible with the current dense-gradient path, and the adjacent Engram-like report's masked lazy update saves no measured time or memory. Keep default AdamW for baseline; actual row-update telemetry is a small instrumentation follow-up if restart probe makes it affordable.

Still not saturated: new code/API fact changes row-diagnostics interpretation; optimizer topic needs two source-stable passes. Opened source pages: 31. Next: inspect official PyTorch current/stable docs/API semantics with exact version pinned to Tensor64 environment, validate D640 split plus live read-only constraints, and examine loss/BPB tokenization denominator and disable-memory evaluator.

## Pass 10

Five fresh queries checked PyTorch docs at a pinned release and asked for actual memory-off evaluation evidence. Two new opened URLs (S32-S33; total 33 pages) are versioned PyTorch 2.15 docs, which explicitly distinguish zero-grad from None-grad behavior and document `Embedding.sparse=False` by default. This corroborates S30-S31; it does not establish the repo's runtime PyTorch version, which must be checked before making version-specific claims in the recipe. Local code establishes the functional lookup path separately.

No conclusion-changing source on actual Engram memory-off ablation or BPB denominator beyond already recorded source/code facts. Exact-eval diagnosis next: validate the evaluator's P2 DEV bytes denominator, fixed partition and whether `engram_muted` mode can be toggled safely without mutating model state. Do not run any GPU/live job.

Saturation not met: even this corroborating pass identifies a remaining version unknown and does not count as two consecutive fully source-stable passes across all topics. Opened sources: 33. No final saturation rounds yet.

## Pass 11

Five distinct queries targeted official table-off ablations, Qwen optimizer detail, local BPB protocol, and whether any real late table-only schedule exists. Opened the primary DeepSeek full HTML and a first-party Whittle-Qwen model card (S34-S35; total 35 URLs). Material refinement: Whittle reports a late memory-only phase after a complete teacher-distillation stage, with frozen body and table initialized from exact Qwen3.8 row sets; another subsequent phase froze memory. This is a real staged schedule, but not random D640 mid-run insertion: it requires a compatible pretrained table, body and objective are specialized, and there is no controlled head-to-head with joint schedule. Update status: freezing-core/table-only training exists in a distinct transduction/transplant setting; D640 step-0 joint remains conservative baseline, and late training is a possible separate experiment only if transferable initialized rows/data exist.

DeepSeek v2 full paper adds useful interpretation boundary: its output-off inference ablation retains only 29-44% factual knowledge performance, 81-93% reading comprehension; authors explicitly warn post-hoc suppression is train/inference inconsistent. D640 muted evaluation is therefore a stress-test of reliance, not a clean causal performance decomposition. Its location sweep tests 12-layer non-recurrent layer positions and inserts before Attention/MoE; D640's after-whole-block placement remains a different semantics.

Saturation not met: two new relevant findings alter staged-training landscape and off-mode interpretation. Opened source pages total 35. Next: examine Whittle repo for reproducibility and whether row copying is actually described in code; query training schedule in official DeepSeek full text for optimizer stages/warmup; finalize recommendations/probe cost and exact D640 test matrix.

## Pass 12

Five distinct searches on late-stage schedule, LR, optimizer and actual update data yielded one new source page (S36; total 36): the Whittle README gives substantially more detail than the model card. It reports a 30-minute table-first warm-up (only memory projections/rows), subsequent joint training with dependence loss and LoRA, later table-only training with body frozen, then another body update with memory frozen. It uses exact Qwen table-row transfer into changed hash geometry and teacher-derived traces; the on/off dependence objective explicitly rewards learned reliance. This makes stage-only methods real precedents but tightly task/initialization-specific; it supports a separate warm-start ablation only, not fresh D640 random table insertion.

The report also shows domain-specific memory gains can move differently (e.g. code/general rise while science/chat contribution weakens under its Phase-2 mixture). This informs measurements: held-out corpus/domain partitions, memory-on/off NLL and downstream outcomes with context about post-hoc mismatch. Do not optimize the delta off-minus-on alone; measure `on` quality too. Treat all Whittle evidence as reported one-family results, not a controlled causal recipe for Tensor64.

Opened page count: 36. Saturation still unmet because a new schedule materially changes option space. Next: inspect available code/config files for Whittle training to establish row-transfer mechanism and optimizer settings; inspect prior synthesis on table-initialization requirements; refine cheapest test matrix and retrieve active D640 run status read-only.

## Pass 13

Five queries focused on reproducing the staged Qwen/Whittle schedule, code and cross-model frozen-table adaptation. One new primary source (S37; 37 total) explicitly separates addressing, stored table, and target reader: a pretrained Engram table is frozen and only target reader trained after canonicalized addressing, with gains in cross-model experiments. This is distinct from freezing a random D640 table; without a compatible pre-trained table, no target signal is available. It refines the option taxonomy: random D640 table → joint train by default; source-trained compatible table → optionally freeze memory and fit reader; transplanted table plus specialized objective → table-first/joint/table-only phases as reported by Whittle.

Whittle result reproducibility remains limited to a single independent model lineage, but its detailed model card supplies stage-level protocol, evaluation caveats and checkpoints. Search found no D640-similar small recurrent student experiment. Next: investigate current activity/maturity of related model repos and package ecosystems per coverage standard, then compare the local no-change D640 restart baseline with the proposed paired probes.

## Pass 14

Five new discovery queries targeted upstream training implementations/issues, package availability, Reddit/HN and awesome-list discovery. Four pages opened (S38-S40; three new opened URLs after a duplicate/noisy result; total 40 URLs). Reddit includes a reported 245M scratch-trained experiment: the author says n-grams chiefly improve phrase completion and can free backbone capacity, while scale differs by orders of magnitude; treat as qualitative user report, not recipe evidence. Official DeepSeek DeepInfer deployment docs reinforce that host-memory/RDMA Engram support is hardware-path-specific and not training guidance. Lngram presents genuine joint and post-hoc memory-only training, but learns latent keys and is a distinct module; it does not validate freezing a random token-hash table.

Coverage note: this round surfaced no relevant training package in registries and no HN hit; search results were dominated by unrelated agent-memory “Engram” projects. GitHub topics/awesome-list and candidate issue/discussion coverage remain to be checked explicitly. No saturation rounds completed. Opened source count: 40. Next: verify exact code-level D640 parameter scale and diagnostics interfaces; check source repositories/releases/issues for relevant Engram and Qwen implementations; run fresh independent search rounds toward saturation.

## Pass 15

Five additional searches explicitly covered official issue trackers, GitHub n-gram topic discovery, Hugging Face PLE handling, npm package results, and community discussion. Five pages opened, three new URLs (S41-S43; total 43). DeepSeek's issue tracker has direct unresolved threads on the 5× LR/zero-decay rationale, unavailable training code, and a report of lower training loss but worse evaluation; these are open questions, not resolved evidence. GitHub topic discovery is mostly classical/statistical projects, no mature learned hashed-table training library apparent. Transformers issue #48350 is a reported FP8 PLE scale/dtype inference-loading failure; reinforces deployment metadata caution, not a QAT training change. Qwen repository issue results did not show a training-specific issue. Package search surfaced no relevant maintained package.

Saturation remains unmet. Next: read the three DeepSeek issues themselves and related PR/discussions; inspect candidate code/release/license and one real report; perform further distinct rounds across papers/repos/forums/vendor docs. Search history count now 15 rounds, opened sources: 43.

## Pass 16

Four issue pages opened (S44-S47; total 47 URLs): the upstream 5× LR/zero-decay question is unanswered; a request for training code is unanswered; a user-reported Llama2-1.3B dense Engram experiment had training-loss gains but weak/inconsistent benchmark gains even after 250k steps; and a post-hoc table-write thread is an adjacent editing path, not random-table training precedent. This materially reinforces a recipe acceptance criterion that pairs full held-out BPB with domain/task metrics, and cautions against assuming lower training loss or longer training guarantees transfer. Reports are uncontrolled community experiments, not proof of general failure.

No saturation rounds completed. Topic evidence now includes primary DeepSeek paper/local code and peer/implementation cross-checks, but source-stability passes and final web rounds remain. Opened source count: 47. Next: create practical recipe artifact, then continue discovery with fresh searches; inspect candidate repositories and PRs/releases for training, license, maintenance and real user reports.

## Pass 17

Five new queries checked official repo maturity, Qwen PLE code, row-update studies, FactorEngram, and quantization code. Four opened URLs (S48-S51; total 51). Official DeepSeek repo is Apache-2.0 but only four commits/no releases; README explicitly describes a demonstration mocking standard components, not a complete training codebase. Upstream issue #16 is still unanswered. A preregistered 26M/86M Over-Encoding report finds moment-free updates close to Adam with a small BPB cost and row-expansion at fixed training bytes; authors explicitly leave transfer to Engram untested. It is now a low-state optimizer follow-up candidate only if D640's optimizer-state bytes matter, not a baseline change. Independent Engram replication reports full joint tuning best for held-out PPL but no consistent downstream benchmark benefit at 0.5B–4B.

This source strengthens eval caution but not the recommended stage. A search false positive used “AI Engram” for an unrelated PMLR memory-trace work; excluded. Coverage checklist still calls for direct GitHub candidate code/license/release and user report; revisit Qwen and FactorEngram source sites. Search rounds logged: 17; opened page count 51. No final saturation rounds or Web milestones completed.

## Pass 18

Five new queries checked FactorEngram and low-bit source code, the Qwen release/report, and gate/optimizer reproducibility. Four pages opened (S52-S55; total 55). Qwen's primary architecture report materially refines size and LR interpretation: larger n-gram vocab monotonically lowers loss but downstream quality saturates/fluctuates; at fixed total parameter budget it reports no clear downstream gain. The report assigns n-gram tables to Adam with weight decay disabled (not a special 5× LR), whereas local D640 uses AdamW and DeepSeek's Engram uses 5×. Keep the current local LR×5 as a cited baseline but elevate a 1× vs 5× paired arm; never grow table size solely for loss. Qwen official release has no public training implementation, so its report is the usable upstream evidence.

A gate-credit-assignment PDF self-identifies as automated research-system generated; despite detailed 333M experiment claims, do not rely on it or add its costly counterfactual gate loss. Official Qwen discussions checked yielded no verified training-alternative answer. Search round count: 18; pages opened: 55. No saturation rounds completed.


## Pass 19

Five fresh queries covered recurrent insertion, frozen-core/table-only schedules (including Chinese-language terms), table sizing/placement, sparse updates and Qwen. Five pages opened; four new unique URLs (S56-S59; total 59), with the small-model replication repo reopened as an existing source. NVIDIA's official NeMo Qwen3.8 implementation confirms an owner-sharded full-parameter SFT path: table row gradients are routed to owner shards, and QSA indexers—not the Engram table—are frozen. Thus the earlier Swift CPU-offload freeze concern is path-specific. D640 should measure true gradients/updates directly.

A detailed independent Qwen PLE transfer report and code repository show frozen source-trained table + frozen recipient backbone + trainable reader/gate can lower validation NLL with controls; later reader tokens and fixed late injection showed domain tradeoffs. This is a viable separate experiment only when rows/addressing are transferred compatibly. It does not support training D640's fresh random table frozen. Secondary coverage was opened as a lead but not used for conclusions. No direct D640 evidence. Search rounds: 19; opened unique URLs: 59.

## Pass 20

Five new queries targeted low-bit training/code, table quantization and stochastic-rounding evidence. Five URLs opened in the query round (S60-S64), plus the candidate repository README and issue tracker (S65-S66): 66 opened URLs total. The newly surfaced two-bit Conditional Program paper is about post-training row reconstruction/compression: its abstract reports lower output KL than 2-bit round-to-nearest on trained memories, but it does not change the D640 training recipe without compatible random-access runtime support. An adjacent Over-Encoding report claims int4 preserves most gain while int2 degrades, but is small-model reported evidence, not a direct Engram result. ENGRAFT describes specialized post-hoc pretrained-row overlays and is not scratch training. Low-Bit N-Gram repo is Apache-2.0 and contains explicit low-bit training/fine-tuning code, but has only two commits, one star, no releases, and no issue/user report; useful reproducibility reference, not mature dependency. No direct evidence changed baseline 4-bit fake-QAT recommendation; it makes 4-vs-16 paired validation more important.

SOURCES.tsv now indexes 66 opened URLs; local source notes S1-S66. This pass advanced quantization/training and separate-table transfer evidence but introduced relevant adjacent candidates; no topic reaches two-pass source stability. Search history: 20 query rounds, zero final saturation rounds. Next: inspect code paths in the low-bit implementation and two-bit compression paper for forward/backward compatibility and actual metadata/kernel assumptions; keep searching for QAT and sparse table row optimizer comparisons. M1/M2 and external integration remain outstanding; M1 runner retry was gated by cooldown, not fired.

## Pass 21

Five distinct queries on low-bit implementation, stochastic rounding, sparse table optimizers and conditional memory found five opened sources (S67-S71; 71 total). The official low-bit-ngram runbook exposes matched controls and scratch/fine-tune recipes but no stochastic-rounding result; its quantizer source page was not extractable, so implementation internals remain a named unknown pending shell/raw inspection. The two-bit CP paper explicitly concerns compression of already-trained frozen tables with no retraining and notes model/task coverage limits; no training-stage change. A PMLR study verifies stochastic rounding for direct low-precision whole-model LLaMA-structured training, but that does not establish an Engram-table QAT win and updates quantized weights without STE. FBTT sparse embedding library is archived and recommendation-focused, so not a suitable D640 dependency. Findings reinforce current fake-QAT baseline and keep stochastic rounding as conditional diagnostic experiment, not default. No new direct Engram recipe evidence; this is only one stability pass. Search rounds: 21, all 5-query rounds; opened URLs: 71. Next: raw-read low-bit code/docs and CP system artifact; continue alternate-language and package/issue breadth for sparsity-aware table optimizers and gate/LR warmups. Three final saturation rounds, M1/M2 and integration still uncompleted.
