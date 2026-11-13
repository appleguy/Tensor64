# Cursor

Pass 1: broad primary-source scan; synthesis and experiment proposal drafted. Topic status: API/source contracts=first-pass; implementation/data constraints=first-pass; negative cases/domain limits=first-pass; integration/experiment=first-pass. No topic saturated.

Queries (round 1): “Distilling step-by-step small language models sequence-level knowledge distillation student paper code”; “TinyStories language models 10M 100M overfitting training dataset paper”; “knowledge distillation small language models soft targets sequence level data contamination held out evaluation seeds”; “language model evaluation bootstrap confidence intervals clustered prompts seeds”. Only 4 distinct queries: saturation round requirements unmet.

Actual opened sources: 6 unique URLs in SOURCES.tsv; no failed opens recorded. Orientation read: tokenizer choice design/literature and local loop-quality findings; these are not new web sources. Next: inspect primary paper code/settings for GKD and tiny recurrent/routed/quantized KD; investigate EOS/template source contracts and leakage; broaden searches to minimum 3 rounds × 5+ queries.

## Milestones
M1 not queued; M2 not queued. No Web admission/completion claimed.

## Pass 2

Advanced all topics to deep (not saturated). Opened 20 new normalized URLs (total unique actual opens: 26; SOURCES.tsv normalized by URL; no failed opens recorded). New evidence changed details: explicit SeqKD pseudo-target settings / multi-target variants; 44M/58M BabyLM small models; 2026 multi-seed collapse report; repetition/generalization tradeoff; Qwen EOT vs EOS and Nemotron template caveat. No direct study found for the exact <=100M quantized recurrent/routed answer-SFT regime.

Search rounds this pass (5 distinct queries each):
1. sequence-level KD small recurrent/quantization, low-resource sequence KD, QAT recurrent, tiny capacity KD, GKD code;
2. recurrent quantization KD, capacity gap negative, EOS/template mismatch, small-data replay overfit, contamination heldout;
3. cross-tokenizer KD, official Qwen template/EOS, official Nemotron template, SeqKD decoding diversity, seed variance evaluation.
Round 3 was quiet on the exact target regime but surfaced materially relevant cross-tokenizer papers and tokenizer templates; therefore not a true globally quiet round. Need at least three genuinely quiet rounds after topic-depth work.

Next: inspect paper appendices/code and exact current Qwen/Nemotron artifact provenance; resolve lane integration/M1 queue through existing mechanics only after lead notes and durable deliverable are ready. M1/M2 not fired; no queue admission asserted.

## Pass 3

Advanced source-contract and contamination topics with 5 new primary opens (normalized unique corpus grows from 26 to 30; no failures in this pass). New primary evidence: ICLR 2026 formalizes cross-tokenizer input/output probability-space mismatch; controlled contamination work shows repetition count and clean-data forgetting interact; 44M BabyLM confirms small-scale KD feasibility only on a different pretraining/language benchmark; 2026 reasoning-truncation study motivates length/truncation diagnostics without transferring its math result to answer SFT. No direct <=100M quantized recurrent/routed QA result. This is substantive progress, not a quiet pass.

Search round (five distinct queries): “site:aclanthology.org knowledge distillation small language model recurrent student sequence distillation quantization paper code”; “tiny language model distillation 100M recurrent routed student teacher answer SFT soft logits experiment”; “cross tokenizer distillation language models EOS special tokens tokenizer mismatch primary study”; “language model distillation small data repeated examples overfitting replay exposure held out contamination experiment”; “small language model evaluation multiple seeds clustered bootstrap equivalence confidence interval practical significance”. New candidates surfaced; not quiet.

Next leads: paper/code experimental details for cross-tokenizer scoring and Byte-Level Distillation; exact local teacher tokenizer/template provenance if available without exposing private payload; better-replicated answer quality and equivalence analysis. Continue distinct search rounds and primary-source inspection; no saturation.

M1 milestone: [queued 2026-11-13] `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-t64-tiny-kd-research-draft-20261113/` (send receipt confirms sent=true, submitted; no reply observed, admission/final completion not claimed). Bead t-train.10.6 commented; tensor64-lead INBOX has M1 topic table/findings. Research continues.

## Pass 4

Advanced replay/overfit and teacher-ranking topics with 6 additional primary opens (unique opened URL total: 36). Evidence establishes opposing repeat outcomes: pretraining repeats can degrade (NeurIPS 2023), while repeated subsets help on three synthetic algorithmic tasks (OpenReview 2024); neither transfers directly to our answer-SFT recipe. Capacity-gap studies and practical CoT reassessment warn that stronger teachers may not improve a small student and that distillation can regress versus the pre-distillation student; common-correct-example filtering narrows claims. Seed variability evidence from hundreds of BERT runs supports paired multi-seed reporting, but is not a power calculation for 95 QA prompts. Search round (5 queries): “primary paper few seeds statistical power benchmark machine learning cluster bootstrap seeds language models evaluation variance”; “language model evaluation equivalence testing noninferiority margin confidence intervals preregistered experiment primary paper”; “small language model multi seed performance variance finetuning instruction tuning seed instability primary study”; “teacher sequence distillation student capacity gap small language models negative results paper code”; “language model overfitting repeated examples small dataset instruction tuning replay exposure empirical study”. Candidates emerged; not quiet.

Topic status: API/source contracts=deep, not saturated; implementation/data-layout=deep, not saturated; negative cases/domain limits=deep, not saturated; integration/experiment=deep, not saturated. Next: inspect source code/settings of selected methods, official local teacher artifact config read-only, and uncertainty/panel inference alternatives; keep searching until two no-conclusion-change passes per topic and three distinct quiet rounds.

## Pass 5

Implementation/API evidence advanced: 6 primary docs/repos opened (unique normalized URL corpus now 42). Official TRL code distinguishes GKD knobs and sequence KD from on-policy logits; NVIDIA's official distillation tutorial requires matched vocabulary/template; ICLR cross-tokenizer scoring supplies a nontrivial alternative but only at 1.5B/Qwen2.5 and benchmark tasks; official Nemotron SFT docs specify role masks/packing yet disclose no Lightning SFT data recipe. SeqKD reproduction code shows decoding diversity settings are empirical choices in MT. Search round (5 queries): “site:github.com Hugging Face TRL GKD trainer seq_kd lmbda beta code”; “official code sequence-level knowledge distillation pseudo target beam sampling student NLL paper WMT 2023”; “official implementation babyLM 44M knowledge distillation contrastive adversarial model training details”; “primary code tokenized language models cross tokenizer scoring algorithm ICLR 2026 implementation”; “teacher student tokenizer EOS chat template official Qwen3 tokenizer_config Nemo Nemotron Lightning”. New primary implementation leads surfaced; not quiet.

Next: follow official code links for GKD/cross-tokenizer/BabyLM and inspect artifact lineage (not private answer payload); improve inferential plan around 5 seed clusters/95 fixed questions and confirm scorer limits. No status is saturated.

## Pass 6

Opened 5 more primary/implementation sources (unique corpus 47). New concrete limits: TRL production-style logit trainer validates same vocabulary; issue discussion illustrates why text re-tokenization fixes inputs but not tokenwise KL; official benchmark guidance recommends 10 seed replications (remote-sensing domain); paired-BCa method says 3 seeds often cannot support small improvements; KDFlow documents alternative mapping APIs only with 3B-class sample commands. The 4 paired controls / existing 5-seed interval cannot establish a definitive equivalence or superiority claim—treat as screen, retain unresolved decision unless prescribed entire-loop CI genuinely satisfies ±5pp.

Search round (five queries): “site:github.com/huggingface/trl/issues GKD distillation tokenizer mismatch student teacher”; “GitHub cross-tokenizer-scoring issues distillation open source code likelihood scoring”; “BabyLM DistilledGPT-44M code repository license release last commit”; “cross tokenizer knowledge distillation soft targets student tokenizer compatibility issue official code”; “evaluation paired bootstrap confidence intervals prompt clusters multiple training seeds NLP recommendations paper”. New candidate/method and issue leads found, not quiet. Continue breadth/depth before saturation.

## Pass 7

Advanced contamination / heldout limits with 5 primary source opens (unique URL count now 52). Rephrased-contamination, generative MATH contamination, direct small-LM SFT-contamination (270M–4B), and recent soft-contamination studies jointly establish that zero exact overlap is not semantic/pretraining independence; their sizes/domains do not prove our evalq95 is tainted. This adds an actionable distinction: preserve exact overlap audit but do not claim generalization; source-audit item lineage and report uncertainty for N=95. The audit lane's active TASK.md also confirms the stored 40-heldout F1's human-reference provenance is unverified: no valid quality metric until provenance/scorer is authenticated; don't replace placeholder mean_f1=0 with guessed references or an unsupported judge.

Search round (five queries): equivalence testing / noninferiority primary NLP; TOST practical-margin model evaluation; hierarchical prompt/seed resampling; exact and semantic overlap contamination; teacher-answer SFT regression small student. Search results included contamination sources that materially sharpened heldout qualification, so not quiet.

M1 truth correction: queue file 63 moved into sent; actual run directory `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-t64-tiny-kd-research-draft-20261113/`, `send.json` says `sent:true`, state `submitted`, with ChatGPT conversation URL. No reply.md yet, so no Web findings/admission completion inferred. M1 entry and Bead comment originally said admission pending; added correction comment and inbox note.

M1 queue submission verified: [queued 2026-11-13] `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-tiny-kd-research-draft-20261113/` (`send.json` sent=true, state=submitted; reply absent, no admission/reply claimed).

Historical integration note: initial b-tox.2 comment covered scorer provenance, overlap and seed uncertainty; audit INBOX availability was later found and actual peer-mail handoff sent (see Pass 8 correction). Earlier M1 status lines record contemporaneous observations; later correction above is authoritative.


## Pass 8

Advanced implementation and small-student transfer with primary artifact contracts: official Nemotron Lightning SFT docs specify role-based loss masking, template rendering, chunk/tokenization, packing and turn splitting, while explicitly not publishing exact SFT data/hyperparameters; Qwen3's official usage renders a template with `apply_chat_template(..., tokenize=False, add_generation_prompt=True)`. Neither establishes local checkpoint revision, actual serialized answers or EOS mapping; require artifact-level inspection before comparing. BabyLM 44M/58M confirms feasible distillation in a 10M-word restricted-language benchmark only; not evidence for quantized routed QA. Two opened example repositories illustrate soft logits require shared tokenizer support (GPT-2 shared tokenizer; 1.5B teacher/0.5B student DBpedia recipe), not candidate adoption. A user report on 0.6B / 49 grouped business documents is reported anecdote, not primary evidence.

Search round (5 queries): GitHub knowledge-distillation topic; PyPI small-LM distillation package; Reddit heldout/overfit distillation reports; HN tiny-LM KD; Chinese-language small-data distillation. Candidate list had mainly generic packages and one narrow user report; not a quiet round because new relevant implementation/example and domain evidence surfaced. Second round (5 queries): official Qwen tokenizer/template code, Nemotron SFT code, recurrent tiny-student KD, quantized tiny KD, answer-SFT negative evidence. New concrete implementation contracts and BabyLM source emerged; not quiet.

Actual opened sources so far this pass: 13 new unique URLs (topic page, two example repos, Reddit report, ACL BabyLM paper, Qwen official repo; Nemotron source page is a distinct URL from its prior docs URL). Failed open separately recorded in FAILED_OPENS.tsv (PyPI anti-bot challenge); it is not counted as an opened source. Unique normalized opened corpus count: 63; no URL duplicates added. All source-ledger access dates normalized to actual current UTC date verified by clock; this reflects the day's actual opens.

Progress across topics: source/API & shared token support deep; implementation contracts deep with local artifact provenance still open; transfer/negative cases deep with exact target regime absent; integration experiment deep. No topic has yet completed two consecutive substantive no-conclusion-change passes; no saturation. Primary fixed-panel estimand correction: paired training-seed-cluster bootstrap over the fixed 95 prompts; prompt-population/hierarchical resampling is separately optional future work, not current gate. M1 genuinely submitted, no reply observed; M2 not fired.


Additional primary implementation/counterexample searches (round 3, five queries): BabyLlama/DistrilledGPT code and recipe; ACL small-LM sequence KD settings; tiny recurrent KD implementations; quantized recurrent KD; low-data instruction overfit with primary empirical papers. These surfaced the 2026 BabyLM 58M correction study with a negative overall result and its code, plus a 7B instruction-data study; not quiet. Opened the primary ACL paper and linked repo and the NeurIPS paper PDF; logged exact scale/domain qualifications. BabyLM README and GitHub API now inspected: 58.34M random-init Llama, 16k BPE, ~9–10M words, 5 epochs, seed42, no packing; latest commit 2026-09-14; no declared license. It is not a direct QA transfer candidate. Continue code details / other user reports and tests.


Local metadata pass (no raw prompt/answer content read): inventoried existing Nemotron post artifact and found EOS IDs `[2,11]` map to `</s>` and `<|im_end|>`, while tokenizer pad string `<|im_end|>` conflicts with generation pad ID 0; template has reasoning branches. This artifact is not linked by evidence to current candidate outputs. No exact current Qwen lineage found. A separate historical KD manifest has `accepted_for_training=false` and expected model hash unverified despite top-k artifacts; do not treat it as current teacher logits. This materially sharpens artifact-provenance requests; preserve private payloads outside git.


Search round 4 (five distinct queries): low-resource sequence-KD student sizes; SFT data repetition under fixed compute; recurrent/quantized KD; teacher-generated data vs baseline/domain generalization; seed-cluster bootstrap/equivalence. Newly opened primary papers show 7B long-CoT repetition can outperform data scaling at fixed updates, 220M T5 MCKD uses cross-partition pseudo-labeling due near-perfect fit, and multilingual task-specific transfer sets can beat generic transfer. These counterbalance blanket replay avoidance but do not change the scoped recommendation because tasks/scales/architectures differ. Not quiet.

Pass8 new opened source count now 17 (13 from prior primary code/metadata plus 3 papers above), total unique normalized URLs 67. Source/date/failed-open checks remain current; exact Qwen output lineage remains open.


Primary code verification: opened official Nemotron Lightning data-prep source; config names `lightning35`, role mask, 4096-token packing and selectable packing algorithms. This confirms real code-level training data contracts but remains the Base model recipe, not necessarily exact teacher answer generation pipeline. No claim of local output equivalence.

## Independent review checkpoint: 2026-11-13

Opened primary original GKD ICLR 2024 paper and inspected Figure 1: 77M T5-small is a real <=100M on-policy KD control (not a <=100M *quantized recurrent/routed* QA study). Opened ICML DistiLLM abstract and official code README; opened Qwen3.5 public tokenizer and Nemotron Lightning generation configs; reviewed MiniLLM, GOLD/ULD, X-Token plus implementation guide and MNN-Pocket 0.3B abstract. On-policy stop-error preprint was accessible as abstract/search text only; full arXiv direct open failed and is not claimed to be inspected. Updated SYNTHESIS with domain limits, fixed-seed bootstrap/metric-direction correction, strict ±5pp gate and exact integration requests. M1 send file says sent/submitted with no reply.md; M2 not verified, no Web admission inferred.

Distinct discovery query rounds after prior listed passes (not globally quiet):
1. "DistiLLM paper experiment student model 125M 350M GPT2 model size code github"; "Generalized Knowledge Distillation 77M T5-small original paper 2024 GKD"; "tokenizer eos Qwen3.5 official token im_end Nemotron 3.5 Lightning eos_token_id 2 11"; "site:arxiv.org/abs/2609.37326 on policy distillation reasoning stop"; "ICML DistiLLM adaptive off policy source repo scripts". New: GKD 77M exception, DistiLLM code.
2. "cross-tokenizer KD ULD GOLD official TRL gold trainer implementation"; "X-Token sparse teacher student projection logits mismatch failure digits"; "Nemotron 3.5 lightning generation config eos list official"; "Qwen 3.5 tokenizer config eos pad token official"; "MNN Pocket 0.3B multi teacher on policy QAT". New: concrete live-candidate boundary and EOS artifact differences.

These are evidence-changing passes, **not** saturation rounds. No GPU/model server/console access. Local 10 unit tests ran and passed, 0.584 s wall time; not a GPU utilization or inference-latency measurement. See SYNTHESIS independent review section and SOURCES.tsv for actual primary URL identities.


## Pass 9

Advanced the direct small-recurrent transfer question. Round (5 queries): teacher-generated SeqKD to recurrent student; LSTM language-model KD; quantized recurrent KD; sub-100M model KD; Chinese-language recurrent distillation. New relevant primary candidates: ImitKD (classic SeqKD and online teacher feedback with 8.6M–34.2M recurrent seq2seq students), subquadratic teacher-to-student KD at 350M scale, and GPT-2 syntax logit KD. Opened paper and official code/issues for ImitKD. Main result changes wording: sub-100M recurrent SeqKD precedent does exist for machine translation/summarization, but no direct evidence found for <=100M quantized recurrent/routed short-answer QA. ImitKD's dynamic teacher-on-student-prefix method differs from cached answer SFT and requires online teacher access.

ImitKD repo depth: official GitHub landing page has no releases and GitHub API shows last commit 2020-11-24, no declared license; issue #2 asks for processed CNN/DM data and issue #3 asks how to run without Flambe; both show no maintainer response. Code's configs/README establish 8.6M–34.2M SRU outcomes on MT/summarization; not suitable to port/adopt for this lane. Exact-source negative: SeqKD produces severe PPL regressions in some reported IWSLT SRU configurations even when BLEU improves, while student-state ImitKD improves more consistently.

Pass 9 actual newly opened URLs: 7 (paper PDF+preprint, subquadratic paper, syntax paper, official repo, two issues). Independent-review sources were also added to the same corpus, so current SOURCES.tsv has 86 distinct normalized URLs; no duplicates and no UTC placeholders. One PyPI open failed and is separately logged. Failed opens remain separately in FAILED_OPENS.tsv. Topic transfer advanced materially; no saturation.


## Pass 9 integration/stop condition

Read latest task/goal/cursor before this pass. Native goal tool confirms status `active`; it is preserved, not marked complete. Integrated tensor64-lead's current local forensics: 40 historical refs/960 scores recovered, exact current 95 loop refs absent and checkpoints deleted/unpinned; E0SciQdev 285-candidate panel is already-used dev, not lockbox. Added a precise artifact-lineage/EOS/template/replay checklist to SYNTHESIS.md and peer-mailed the actual t64-answer-audit INBOX plus tensor64-lead; Beads t-train.10.6 and b-tox.2 updated. No inference or training actions taken.

Current corpus: 86 normalized unique opened URLs; 1 failed PyPI open separately recorded. New recurrent sequence evidence narrows (but does not eliminate) target gap: sub-100M SRU SeqKD/ImitKD for translation/summarization, no quantized recurrent/routed QA evidence. Further generic search is unlikely to resolve the blocking local artifacts, and M2 cannot truthfully fire because M1 has no reply and topics/searches are not saturated. Stop this pass as **Incomplete** at the named missing-artifact boundary; resume only if the exact 95 references/scorer, pinned Qwen/Nemo answer-generation provenance/replay manifest, or a useful primary-source lead becomes available. No native goal completion requested; keep active.


Forensic integration from tensor64-lead: 40 historical model-written references and 960 scores recovered; exact 95 loop references remain missing, associated checkpoints deleted/unpinned. E0SciQdev 285-candidate panel is previously used development data, never the lockbox. Added exact actionable unknowns and no-substitution rule to synthesis. Audit integration includes these facts; no human scorer or reference provenance assumed.


## Pass 10 — audit-receipt cross-check (local primary artifacts)

Cross-checked the current answer-audit lane's committed LINEAGE.md, README, and lineage_receipt.json rather than reopening broad web searches. The audit receipt supports a sharper distinction: all 40 references are model-authored, explicitly not independently human-verified; replayed legacy F1 agrees for 960 historical rows with zero mismatches, while the original executed scorer/checkpoints remain unauthenticated. Its receipt lists 95 missing evalq reference scores and 305 missing trainq row-F1 values. This validates arithmetic/lineage consistency only, not correctness, coherence, independent references, or split/pretraining cleanliness. Added this qualification to SYNTHESIS; no raw/private text copied.

M1 status rechecked from `send.json`: submitted, reply file absent. This local cross-check does not advance web-topic saturation, does not justify M2, and leaves recommendation/seed-cluster gate unchanged.


## Pass 11 — local teacher-output path negative check

Inspected the checked-in `kd_answers_v1` generator/token extraction/storage code to test whether a local implementation resolves current Qwen/Nemo lineage. It is explicitly a separate `IQ4_XS` llama-server generator; it records rendered-prompt hash, answer-token IDs/top-32 distributions and stop type in immutable shards, but its own note marks outputs `accepted_for_training=false`. Thus it supplies a concrete instrumentation template, not provenance or logits approval for current Qwen3.8-AWQ-INT4 / Nemotron Lightning IQ4_NL answers. Updated synthesis to state this distinction and the no-conflation rule. No data payloads or private output rows read; no training, serving or GPU actions.

This advances the implementation-contract evidence but leaves local teacher identity/stop/template and replay exposures unresolved. M1 still has no reply; no topic saturation or M2 claim.


## Pass 12 — distinguish nearby quality-scoring scripts from target generation

Inspected `kd_engine_v1/252-nemotron-answer-quality.ps1` and `254-qwen-answer-quality.ps1`: they invoke a separate `e3-mellum-v1/answer-bpb-panel.jsonl` scoring task using Nemotron Lightning IQ4_XS and Qwen3.6-35B. These are not provenance for the Qwen3.8-AWQ-INT4/Nemotron IQ4_NL 1,593 common-train + 3,000 replay targets. Added this concrete near-miss/no-inference warning to SYNTHESIS. Current target generation/selection manifest remains unavailable in inspected local paths; no raw answer data read.

This exhausts useful adjacent local implementation evidence without generic search churn. Recommendation stays text-target SFT only as the implementable comparison, no teacher default; fixed 95-prompt/seed-cluster gate unresolved. M1 remains submitted/no reply and M2 not fired.

## Pass 13 — narrow quantized-recurrent and teacher-memorization boundary

Checked the remaining relevant transfer gap rather than repeating generic discovery. Primary-source evidence corrects any categorical “no sub-100M recurrent/quantized KD” claim: 2018 quantization-aware recurrent LSTM SeqKD reports 57.2M–81.6M 4-bit MT students (with a 2-bit degradation case), and 2021 pQRNN reports 2M 8-bit task-specific semantic-parsing distillation. Both are genuine small/quantized recurrent precedents, but neither tests causal/routed QA or the fixed local answer/replay regimen; the pQRNN augmentation ablation is language-dependent and harms Thai. The linked 2018 code is legacy PyTorch/OpenNMT, not a plug-in. Primary SeqKD and LM studies also report teacher-memorization transfer despite student data lacking the original sequences; this makes teacher pretraining/selection exposure an unknown, not proof evalq95 is contaminated. Full 2026 multi-seed routing paper adds scale/domain-qualified examples of seed spread, collapse/truncation and split reversal. Logged six new normalized unique URLs (92 total, 0 duplicates); one earlier failed open remains separately recorded.

Actionable boundary: retain student-tokenized teacher-answer SFT as the implementable text arm; do not default to a teacher, freeze vocabulary, claim matched-regime superiority or repurpose legacy code. Existing public/current-family metadata and nearby quality jobs do not answer exact target producer, checkpoint/export SHA, tokenizer/template render, assistant mask, EOS/stop reason, row selection or replay multiplicity. Audit lane still lacks exact evalq95 references/scorer, while recovered 40 historical refs are model-written and not independently human-verified; E0SciQdev285 is prior-used dev, not lockbox. Therefore no valid new coherence/correctness claim or teacher winner is available. Existing synthesis already specifies per-artifact lineage/EOS/template/truncation and per-record replay/exposure questions; this pass added that precise negative boundary for audit/lead. M1 send receipt is submitted=true; reply absent; no admission or M2 claim. No topic is saturated: artifact evidence is missing and final 3 quiet search rounds were not earned. Stop broad discovery here pending those artifacts/reply rather than manufacture saturation.

## Pass 14 — M1 reply and registry-to-artifact distinction

M1's run directory now contains `reply.md` (previously absent). Read it: it restates the existing e7bea2b5 synthesis, 10/10 test result and unresolved fixed-95 loop CI, and instructs continuing saturation work. It supplies no new primary-source citation or local teacher/replay artifact; record a reply received, not new evidence, saturation or M2. Independently ran the specified focused check: `python3 -B -m unittest discover -s experiments/teacher_transfer_v1/loop_quality_20261113 -p 'test_*.py' -v` — 10 tests passed.

Targeted local implementation check of `teacher_registry_v1/TEACHER_MODELS.json` adds a useful negative boundary: the registry labels post-trained Nemotron IQ4_NL quality/fidelity unaccepted and its gate unresolved; Qwen3.8-27B is retired as too slow with four historical sample answers and 11/16 partial full-logit rows before reset. This registry snapshot is not tied to the current 1,593+3,000 output records, so it cannot identify their producer or prove which teacher generated them. Added explicit no-reactivation/no-lineage-inference wording to SYNTHESIS. No new web URLs this pass; corpus remains 92 normalized unique URLs, one failed open, with zero duplicates. M1 response exists; no M2 or saturation. Exact answer-generation manifests and evalq95 refs/scorer remain the actionable unknowns; no broad search round was counted.

## Pass 15 — metadata-only EOS/token-ID comparison for cached candidate checkpoints

Targeted private metadata audit (no prompts, weights, request payloads or generated answers read) located cached Qwen3.8-27B and Nemotron post-trained tokenizer/generation configs. The Qwen copy maps `<|im_end|>` to 248046 and generation EOS `[248046,248044]`, with PAD/BOS ID 248044; its model config reports Qwen3.5-family architecture. The separately cached Nemotron post artifact maps `</s>`→2 and `<|im_end|>`→11, generation EOS `[2,11]`, tokenizer pad string `<|im_end|>` but generation PAD ID 0, with a separate template file. These mappings sharpen integration checks but are not evidence either exact conversion/export or serving configuration generated current Qwen3.8-AWQ-INT4/Nemotron IQ4_NL target rows. No token IDs or renderings should be reconciled by family-name assumptions; require output-manifest linkage to model/export, tokenizer/template, runtime stop IDs/reasons and student target serialization. Added this candidate-vs-target distinction to SYNTHESIS. No new web URLs; source corpus remains 92 normalized unique opened URLs, 1 failed open; no quiet search round counted. M1 reply remains present/read; M2 unavailable until actual topic saturation.
