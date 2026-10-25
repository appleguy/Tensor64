> BANNER (t64-codesign, 2026-10-25 03:2x AM PDT): ChatGPT thread 20261025-031239-ddce (blind grade of the teacher benchmark v2 documents against the v3 methodology), report copied unmodified below this banner; JSON beside it in `chatgpt_teacher_v2_v3_grades_20261025/`. A proposal until re-read: my checks are rows T9-1..T9-5 of `2026-10-25_chatgpt_queue_c_disposition_v1.md`. All 108 quotes sit on their cited lines and the counts match; two small disagreements (R31 combined rule, R33 too harsh). Both graded documents were written before the owner adopted v3, so 'v2 does not implement v3' is expected; use the table as the acceptance checklist for the v3 benchmark manifest. Not a redesign.

# Blind grading: teacher benchmark v2 against v3 methodology

Document conformance only; no redesign, GPU or physical measurements.

Joint grades: MET 3, PARTIAL 17, MISSING 16 of 36.

Sources: V3=/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md; S=/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_teacher_benchmark_v2_spec.md; E=/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_teacher_eval_design_v2_refine.md. Numeric design thresholds are HYPOTHESIS; the v2 power table is ANALYTIC; L is a source line locator.

| ID | v3 requirement and methodology quotation | S: grade and quoted evidence | E: grade and quoted evidence | Combined |
|:--|:--|:--|:--|:--|
| R01 | Base checkpoints ranked separately from post-trained checkpoints; V3:L34 "distinct base/text-likelihood and post-trained/behavior tracks" | MET; S:L8 "Base checkpoints only" | MET; E:L23 "Base checkpoints ranked" | **MET** |
| R02 | Shortlist includes big base models and LFM2.5/OLMo challengers; V3:L10 "independently benchmark two fast/small base candidates" | PARTIAL; S:L8 "Base checkpoints only" | PARTIAL; E:L22 "other teachers that fit a 24 GB card" | **PARTIAL** |
| R03 | No default 9B control or mandatory superiority threshold; V3:L8 "**not** the default teacher, baseline, control, or mandatory comparator" | MISSING; S:L14 "measurably better than the 9B" | MISSING; E:L14 "gap to the 9B" | **MISSING** |
| R04 | Separate frozen v2 replication from fresh v3 panels; V3:L154 "existing v2 sample intact as a reproducibility/replication panel" | MISSING; S:L4 "1,750 windows" | MISSING; E:L22 "all 1,848 windows" | **MISSING** |
| R05 | Stage A screen: 512 independent source documents, no interim peeks; V3:L156 "512 **independent source documents**" | MISSING; S:L4 "windows of ~1 KB" | MISSING; E:L22 "all 1,848 windows" | **MISSING** |
| R06 | Stage B: 2500 fresh documents and 500/domain or explicit limits; V3:L158 "2,500 distinct held-out documents" | MISSING; S:L4 "250 per domain, 7 domains" | MISSING; E:L17 "Wikipedia 48 of 250" | **MISSING** |
| R07 | Five weighted conversation/prose/facts/instruction/memory target domains; V3:L159 "ordinary multi-turn **English conversation**" | MISSING; S:L4 "web-edu, Wikipedia, code, math text" | MISSING; E:L9 "books / code / math / dialogue" | **MISSING** |
| R08 | Truthful missing post-cutoff domain, no older substitutions; V3:L165 "Do not fabricate a post-cutoff domain" | MET; S:L4 "else the domain is reported as missing" | MET; E:L18 "No older text substituted" | **MET** |
| R09 | Source rights and source/author/dedup disjointness checks; V3:L177 "source/author/document disjointness" | PARTIAL; S:L5 "held out from every student training view" | PARTIAL; E:L19 "result pending" | **PARTIAL** |
| R10 | Native-token BPB on same UTF8 bytes, roundtrip/BOS/EOS/offsets; V3:L167 "verify round-trip for each tokenizer" | PARTIAL; S:L5 "BOS + canonical ids" | PARTIAL; E:L22 "sha16, bytes, bits" | **PARTIAL** |
| R11 | Domain-weighted document bootstrap, clustering, multiplicity controls; V3:L169 "cluster at author/site/source collection" | PARTIAL; S:L6 "paired bootstrap over DOCUMENTS" | PARTIAL; E:L22 "Paired bootstrap over documents" | **PARTIAL** |
| R12 | Freeze v3 manifests, examples, domain weights, and no-peek policy; V3:L165 "Freeze domain weights, task templates, example IDs" | PARTIAL; S:L8 "version/commit and task YAML pinned" | PARTIAL; E:L26 "sha256 f547ea8e7effca" | **PARTIAL** |
| R13 | Fixed base likelihood harness and exemplar/dataset revisions; V3:L172 "Pin task YAML, few-shot exemplars, datasets" | PARTIAL; S:L8 "mmlu_pro (5-shot)" | PARTIAL; E:L23 "mmlu_pro, arc_challenge, lambada_openai" | **PARTIAL** |
| R14 | Objective separate post-trained behavior evaluation; V3:L173 "objective IFEval and IFBench constraints" | PARTIAL; S:L16 "IFEval/IFBench/MixEval are optional extras" | MISSING; E:L23 "post-trained labelled and not ranked against bases" | **PARTIAL** |
| R15 | Compare quantization to high-precision reference and drift; V3:L198 "compare Q4, better Q4-family, Q5" | MISSING; S:L9 "Same quant and route as the GPU-fit run" | MISSING; E:L22 "Qwen3.5-35B-A3B-Base Q4_K_M" | **MISSING** |
| R16 | Correct cross-tokenizer byte/sequence alignment; never raw-ID KL; V3:L175 "never compute KL between mismatched token IDs" | PARTIAL; S:L11 "mapped through the P1 projection" | PARTIAL; E:L24 "Qwen-family only today" | **PARTIAL** |
| R17 | Topk 16/32/64/128, projectable/unalignable/residual coverage; V3:L150 "k=16,32,64,128" | PARTIAL; S:L11 "top-32/top-64 mass" | PARTIAL; E:L24 "top-32/64 mass" | **PARTIAL** |
| R18 | Student-capacity/entropy/gradient/temperature stability diagnostics; V3:L176 "measure gradient/student prediction agreement" | PARTIAL; S:L11 "mean token entropy" | PARTIAL; E:L24 "entropy, top-32/64 mass" | **PARTIAL** |
| R19 | Instrument actual full-resident 24GB VRAM all experts/state, 8K/16K; V3:L33 "Measured peak VRAM" | PARTIAL; S:L14 "all weights resident on one 24 GB card" | PARTIAL; E:L22 "that fit a 24 GB card" | **PARTIAL** |
| R20 | Measure distinct PP/TG and full per-position logits+topk+cache IO; V3:L199 "full logit materialization, top-k" | MISSING; S:L14 "481 tok/s" | MISSING; E:L22 "T1 on all 1,848 windows" | **MISSING** |
| R21 | No arbitrary hard 481 tok/s or 0.90 top32 exclusion; V3:L31 "Pre-registered **end-to-end GPU-hour/quality Pareto**" | MISSING; S:L14 "median top-32 mass >= 0.90" | MISSING; E:L14 "ties go to tok/s" | **MISSING** |
| R22 | Fresh matched CE-only student instead of incumbent KD baseline; V3:L210 "fresh CE-only Tensor64 student" | PARTIAL; S:L12 "identical-student 50 M-token KD vs CE" | PARTIAL; E:L14 "50 M-token KD pair stays the only real test" | **PARTIAL** |
| R23 | Debug-only small transfer subset, up to three pilot teachers + CE; V3:L214 "one seed for **debugging only**" | MISSING; S:L12 "shortlist (<= 2 teachers)" | MISSING; E:L14 "50 M-token KD pair" | **MISSING** |
| R24 | Three paired pilot seeds, >=5 finalist seeds if needed, equal-step/equal-hour families; V3:L216 "3 paired seeds" | PARTIAL; S:L12 "two seeds" | PARTIAL; E:L14 "50 M-token KD pair" | **PARTIAL** |
| R25 | Fresh untouched student confirmation with behavior and multiplicity; V3:L220 "new, untouched student-test set" | MISSING; S:L16 "T2 does not measure assistant behaviour" | MISSING; E:L14 "T1 cannot separate teachers inside the top tier" | **MISSING** |
| R26 | Sequence-level teacher text, soft labels and hybrid KD arms; V3:L203 "teacher sampled/hard-target synthetic continuation" | MISSING; S:L12 "50 M-token KD vs CE" | MISSING; E:L14 "the 50 M-token KD pair" | **MISSING** |
| R27 | Student quality per measured end-to-end GPU-hour Pareto including overhead; V3:L248 "student quality/behavior, measured end-to-end GPU-hours" | MISSING; S:L14 "lowest T1 bits/byte" | MISSING; E:L14 "ties go to tok/s" | **MISSING** |
| R28 | Physical N64 ROM/memory/text quality/warm-cold latency acceptance; V3:L222 "final ROM size and cartridge packaging" | MISSING; S:L14 "all weights resident on one 24 GB card" | MISSING; E:L22 "that fit a 24 GB card" | **MISSING** |
| R29 | Full checkpoint/quant/runtime/dataset/performance/cost manifest; V3:L184 "full `revision_sha`" | PARTIAL; S:L8 "version/commit and task YAML pinned" | PARTIAL; E:L26 "Window file:" | **PARTIAL** |
| R30 | Cache correctness: context ID, residual mass, checksums and reload; V3:L206 "cache reload reproduces reference loss" | MISSING; S:L11 "full-vocabulary tail mass" | MISSING; E:L24 "aligned KL needs the P1 map" | **MISSING** |
| R31 | Owner pause/admission before costly GPU runs; V3:L275 "do not initiate heavy teacher inference/training" | MISSING; S:L12 "Real test for the shortlist" | MET; E:L2 "Distillation runs are PAUSED by the owner" | **MET** |
| R32 | No paid or external model judge for objective evaluation; V3:L173 "no external LLM judge" | PARTIAL; S:L7 "no paid judge" | MISSING; E:L23 "T2 lm-eval suite" | **PARTIAL** |
| R33 | Predeclare meaningful student gain and seed uncertainty; V3:L226 "predeclared minimum meaningful gain" | MISSING; S:L12 "band +-0.0079" | MISSING; E:L14 "anything under ~0.007 is a tie" | **MISSING** |
| R34 | Held-out student BPB KD-minus-CE endpoint, common student/init; V3:L224 "held-out student BPB" | PARTIAL; S:L12 "identical-student 50 M-token KD vs CE" | PARTIAL; E:L14 "50 M-token KD pair" | **PARTIAL** |
| R35 | Student quality-versus-token budget/sample efficiency curves; V3:L230 "sample efficiency curves" | MISSING; S:L12 "50 M-token KD" | MISSING; E:L14 "50 M-token KD pair" | **MISSING** |
| R36 | Conditional >=5 paired finalist seeds and preregistered sequential/familywise control; V3:L220 "5 paired training seeds if pilot variance shows it necessary" | PARTIAL; S:L12 "two seeds" | PARTIAL; E:L14 "50 M-token KD pair" | **PARTIAL** |

## Three highest-risk gaps

1. **Decision estimand and incumbent (R03/R21/R22/R24/R27/R34):** S:L14 selects on 9B-relative teacher BPB, a 481-tok/s gate and a fixed top-k threshold, rather than v3's matched CE-controlled student gain per end-to-end GPU-hour (V3:L8-10, L208-230, L248).
2. **Target-domain and confirmation separation (R04-R07/R09-R12/R25):** E:L17-19 records domain shortfalls and unverified disjointness. The v2 generic panel is not v3's fresh target-domain selection and untouched confirmation (V3:L154-169).
3. **Route/transfer validity (R15-R20/R29-R30):** S:L11 and E:L24 do not establish byte-exact token projection, reference quant drift, measured logits-to-cache throughput or integrity/reload checks (V3:L175-177, L193-206).

## RESULT

**Built:** quote-verified Markdown and identical JSON grade rows; no repo edits, commits or hardware use.

**Evidence paths:** /Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_teacher_benchmark_v2_spec.md; /Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_teacher_eval_design_v2_refine.md; /Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-10-24_teacher_selection_v3_fresh_eval_report.md.

**UNKNOWN:** leakage-free target source inventory; resident routes and real cache-write rate; quant/reference drift; valid tokenizer mapping; causal multi-seed student KD-vs-CE; physical N64 text/latency/ROM compliance.

**Decision recommendation:** Do not treat the frozen v2 spec as an implementation of v3 or request GPU time for it on that basis. Respect the existing pause; retain v2 as historical replication.

STATUS: DONE
