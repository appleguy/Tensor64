# Manual deep-research comparison: Google Gemini (Deep Research) vs ChatGPT GPT-6 Sol (deep research), round R2

Date: 2026-10-20 (PDT). Comparison is UNBLINDED (engine known). Prepared by a helper agent for t64-codesign; not owner approval of anything.

Reports compared (all in this folder):

| Topic | Gemini | GPT-6 Sol |
|---|---|---|
| KD (web_brief_kd.md) | manual_gemini_kd.md (Drive 1SxgCuft31aOHZrHju2r9OjqbYYHTPDq9HkzxgI_9Jl8, "Small LM Distillation Research") | manual_gpt6sol_kd.md |
| Eval (web_brief_eval.md) | manual_gemini_eval.md (Drive 1k-FRfOGUvl9uP3erA1FBZcT_OTrpSZEhWh1mqDeSXD4, "Small LM Evaluation Instrument Research", modified 2026-10-20T07:50:08Z; byte-identical duplicate 1ZmEE4H4gnC70A64SbzEl24Rl40D2wwoppKUb3aFDcEY) | manual_gpt6sol_eval.md |
| Teacher (web_brief_teacher.md) | manual_gemini_teacher.md (Drive 1NZJIMH8aQbCrclEQdKJd0a-qCTyP5pWjGnDpeainadY, "Teacher Tokenizer Transfer and KD", modified 2026-10-20T08:01:28Z; no duplicates found) | manual_gpt6sol_teacher.md |
| Engram | not yet received | manual_gpt6sol_engram.md exists; Gemini not yet received; not compared here |

Scoring: 1 (poor) to 5 (excellent). Spot-checks were done 2026-10-20 with WebFetch/WebSearch; many were abstract-level (the fetch tool returns a summary of the page), a few reached paper bodies. "Verified" below means the page was reached and the specific claim matched; see the log for the level of each check.

## Score table

| Criterion | Gemini KD | GPT-6 Sol KD | Gemini Eval | GPT-6 Sol Eval | Gemini Teacher | GPT-6 Sol Teacher |
|---|---:|---:|---:|---:|---:|---:|
| (a) Coverage of brief's questions/sections | 4 | 4 | 5 | 4 | 4 | 5 |
| (b) Source quality (incl. spot-checks) | 3 | 4 | 3 | 4 | 3 | 4 |
| (c) Factual errors vs brief's stated facts | 4 | 5 | 4 | 5 | 4 | 5 |
| (d) Actionability at 10-100M | 4 | 4 | 5 | 4 | 4 | 5 |
| (e) Concision | 2 | 4 | 2 | 4 | 2 | 4 |
| Mean | 3.4 | 4.2 | 3.8 | 4.2 | 3.4 | 4.6 |

Three-topic mean: Gemini 3.5, GPT-6 Sol 4.3.

Size and citation stats (counted from the saved files; "primary sources" = distinct arXiv ids + GitHub repos appearing in the text):

| | Gemini KD | Sol KD | Gemini Eval | Sol Eval | Gemini Teacher | Sol Teacher |
|---|---:|---:|---:|---:|---:|---:|
| Words, whole file | 9,325 | 4,381 | 8,252 | 3,317 | 7,340 | 4,320 |
| Words before source table (brief asked ~3,000 plus tables/appendix) | 7,532 | 3,581 | 5,919 | 2,599 | 5,694 | 3,696 |
| Distinct arXiv ids / GitHub repos cited in text | 24 / 5 | 11 / 6 (plus papers cited only by name) | 22 / 12 | 16 / 10 | 9 / 11 (many sources are proceedings/OpenReview/blog/gist links) | 0 / 0 (no URLs or ids anywhere; sources cited by name only) |
| Export artifacts | 14 stray span tags, raw LaTeX, one-line tables, garbled search log | about 100 unresolved private-use citation tokens, so many inline claims have no readable locator; 17 URLs | 24 span tags, same damage | about 105 unresolved citation tokens; 31 URLs | 184 span tags, raw LaTeX, one-line tables, garbled search log | 117 unresolved citation tokens; zero URLs, so the source table cannot be followed without searching |
| Claim labels (REPORTED/ANALYTIC/HYPOTHESIS) | 88/42/22 | 61/19/38 | 43/61/4 | 16/4/20 | 38/65/7 | 33/14/41 |

## Topic 1: Knowledge distillation (KD)

Verdict: GPT-6 Sol is better (4.2 vs 3.4). Gemini has the more detailed run plan, but two of its load-bearing "REPORTED" sources are from other modalities and it never cites the central scaling-law paper.

Why Sol wins:
1. Every Sol claim I could reach held up, to the number: TAID Table 6 (70M student, 410M teacher TAID 20.82 vs skew-KL 18.65; 6.9B teacher 22.01 vs 18.20), Distillation Scaling Laws (143M-12.6B students, tau=1 best, pure KD about equal to optimal mixing, teacher cross-entropy as the quantity that matters, broken-power-law capacity gap), TRL v1.16.0 of 2026-10-15, DistillKit 59573b8 dated 2026-05-12, Apertus top-256 cache over 1.7T tokens. Gemini's Q2 (scaling laws and capacity gap, the brief's 100-200x teacher question) rests on arXiv:2609.34489, which is a CIFAR-100 ResNet image-classification paper (no LM experiments), presented as an LM "law" with a derived "0.8B is right-sized, 4B too sharp" conclusion. It never cites Busbridge et al. (Distillation Scaling Laws), TAID, or Distilled Pretraining.
2. Calibration. Sol's recommendation 1 is a 100M-token teacher-size x loss pilot (0.8B/2B/4B; CE vs ALM vs hybrid exact-span+ALM) with a paired-bootstrap acceptance test that refuses to gate on MC600, and it tells the project to take student GPU-hours from measured throughput. It says plainly where evidence is missing (SmolLM/Qwen3.5 logit-KD unknown; flagship results start at 0.5-2B). Gemini attaches point estimates to its own guesses (for example "-0.06 to -0.12 val NLL", "3.4 GPU-h heal") labeled HYPOTHESIS but used as plan inputs.
3. Concision and readability: 3.6k vs 7.5k words before the sources; Gemini's export is damaged (LaTeX, one-line tables, span tags, unreadable search log).

What Gemini does better (worth keeping):
- Gemma 2 report evidence at 200M/400M/1B students with a 7B teacher (Table 7: perplexity 23->21, 19->17, 17->15) is the closest flagship small-student KD result; Sol omits it.
- X-Token (arXiv:2605.21699) numbers are accurate and directly relevant to the 95.3% exact-vocab overlap: when the exact-match partition is sound, keep direct KL on it (H-KL) rather than scalar ALM. Caveat Gemini omits: those results are for a Llama-3.2-1B student. Sol reaches a similar design via TRL GOLD's hybrid idea, without the X-Token evidence.
- Fully specified recipe: copy 7,807 exact rows + FVT 385, heal teacher, cache top-16 + tail bucket, per-architecture loss weights, GPU-hour estimates, control arms.
- Compute caution for both: Gemini's teacher scoring (2.69 h per 1B tokens on a 4090) assumes 165 TFLOPS "sustained at 50% MFU"; to my knowledge 165 TFLOPS is already the dense FP16 (FP32-accumulate) peak of a 4090, so this looks 2x or more optimistic (not verified against a spec sheet this session). Sol assumes 15-25 TFLOP/s and gives 91-190 GPU-h for all of G1 with 0.8B (about 21-44 GPU-h per 1B tokens), which is probably conservative. Truth is likely between; Sol's advice to time the existing teacher-bpb harness on 10M tokens first is the right control.

Where the two agree (higher confidence): start with Qwen3.5-0.8B; do not train a native teacher now; never cache dense logits (about 70 TB for G1); use sparse top-k cache of unique G1 (Gemini top-16 about 268 GiB; Sol top-64/100 about 1.1-1.85 TB); QAT self-distillation from the full-precision student; final-logit KD as the baseline for MoE/Engram before architecture-specific teacher signals.

## Topic 2: Evaluation instrument (better than MC600)

Verdict: GPT-6 Sol narrowly (4.2 vs 3.8), on trustworthiness; Gemini is broader and more executable but several load-bearing numbers are wrong, stale or misattributed. Best use is to combine them: take Gemini's v2 component spec, then re-derive its numbers.

Why Sol wins:
1. Spot-checks held: lm-eval v0.4.13 at commit ddd6722 (tag target, 2026-08-31, MIT); Signal and Noise (arXiv:2508.13144; DataDecide 60M-1.3B per Sec. 2.2, 20 repeated 1B runs, +2.6 MMLU and +5 AutoBencher from the high-SNR subset, Sec. 5.1); BabyLM-2025 issue #34 (tie-breaking/precision bug: 88%/99.8% to about chance); arXiv:2609.20530 seed ranges (BLiMP 1.03, EWoK 1.43 points, larger than recipe gaps 0.06/0.51); IRT reliability study (arXiv:2607.15190, 18,000 simulation runs); BabyLlama table (arXiv:2410.21254 Table 7: 69.8/73.1 BLiMP, 63.3/69.0 EWoK, correctly flagged as word budgets, not parameter counts); BEAR data license CC-BY-SA-4.0.
2. Honest statistics: states that a single-seed baseline makes any gate "an engineering acceptance gate, not a frequentist claim", proposes hierarchical bootstrap, Holm correction, early-to-final Kendall tau >= 0.7, and a seed-floor test tied to the replicated 1B runs. It also notes IRT is premature for a tiny candidate pool.
3. Shorter (2.6k words before sources) with no invented effect sizes.

Why Gemini loses points (all verified in the spot-check log):
- It uses the same arXiv:2609.20530 numbers to say EWoK "resolves +1.77 pp" deltas; the paper itself says the seed range (EWoK 1.43, BLiMP 1.03) exceeds those gaps. Sol quotes the paper correctly.
- Its acceptance-test constant "sigma_seed about 0.0012-0.0018 NLL" is attributed to arXiv:2609.22005, which does not report that value (it reports 3-seed standard errors of +-0.0006 to +-0.0030 at 124M and a 10M seed SD of about 0.010). Anchoring on 124M makes the minimum detectable delta (0.0051 NLL) look about 5x too good for 11M-class students. Its formula Z = delta / sqrt(SE_item^2 + 2 sigma_seed^2) is sound, but its stated sigma is not.
- "Capacity-gated ARC / BLiMP ceiling at 70.53% (16M), 73.77% (32M)" comes from a hobbyist Hugging Face model card (SlayerLab/gollem-v5-ckpts, commit 1cd1e4d) and uses the pre-fix numbers that the very commit replaces (70.08 and 73.48 after a harness fix); the "8M" size does not exist there (16M/32M/64M/149M).
- arXiv:2610.21227 (cited for the revision-risk 2.00% -> 11.67-25.67% result) is a Korean benchmark-suite paper that contains no such numbers; the MDPI Applied Sciences 16(19):9857 paper behind several claims could not be found or fetched (HTTP 403; two searches found nothing).
- Licenses: lm-evaluation-harness is MIT (report says Apache-2.0); BEAR data is CC-BY-SA-4.0 (report says CC-BY-4.0). olmo-eval issue #365 is called an "active" bug; the issue calls it latent (only with strip_thinking).
- "EWoK 52.5-58.5%" via arXiv:2510.08470 Table 1: that table's EWoK values are 49.74-52.7. EWoK is near chance for BabyLM 10M-word models in the 2025 pipeline, which weakens Gemini's case for it as a sensitive 10-80M gate (Sol's 63-69% BabyLlama numbers come from the 2024 pipeline; the two pipelines are not comparable, and neither report says so).

What Gemini does better (worth keeping):
- The only report that fully answers Q1 (harness-by-harness: custom-LM subclass, 128-token left-truncation semantics, acc_norm is character-length not byte-length per lm-eval issue #3278, with later PR #3811 adding acc_bytes) and Q4 (n-gram thresholds for short items; frequency-bucketed contamination counts).
- A complete v2 layout with item counts, paired SEs and per-tier eval time (Fluency-1M, MinimalPairs-13k, BEAR-7.7k with G1-frequency buckets, Cloze-5.6k), the BLiMP local/non-local split (arXiv:2606.30815 Sec. 4.2 and Appendix D Table 7, verified), and the "FVT-385 token slice" bpb idea tied to Stage 0.
- Madaan et al. (arXiv:2406.10229) is correctly used: continuous metrics and cloze have higher SNR/monotonicity, IRT increases comparison variance (section is 5, not 3.2).

Sol weaknesses: Recommendation A is distillation (scope drift from an eval brief); no explicit Question 2/5 headings; few published 10-100M scores (it says so); no paired SE tables; no frequency-bucketed contamination idea; omits Gemini's lm-eval char-vs-byte finding.

## Topic 3: Teacher selection, tokenizer transfer proof, 8K vs 12K vs 16K

Verdict: GPT-6 Sol is clearly better (4.6 vs 3.4). Gemini adds several useful, verified ideas, but its candidate set is stale, its numeric thresholds are mostly unsourced, and two repository licenses are wrong.

Why Sol wins:
1. Currency and coverage of Q1 ("verify current releases including late-2026 small Qwen and others"). Sol covers seven candidates (Qwen3.5-0.8B/2B/4B, SmolLM3-3B, Granite-4.1-3B, OLMo-3-7B, Ministral-3-3B) and checks the Qwen chronology: the Qwen3.5 small set is March 2026, Qwen3.6 is 27B/35B-A3B, Qwen3.8 is 2.4T-A95B and 27B, so no unnoticed small late-2026 Qwen exists (web search corroborates these dates from secondary sources). Gemini says it covers late-2026 releases but its candidates are Qwen2.5, Qwen3.5, SmolLM2-1.7B and Llama-3.2; it recommends SmolLM2 as an "exceptional" dense teacher without mentioning its successor SmolLM3-3B, and has no Granite/OLMo/Ministral entries.
2. Proof thresholds anchored in published numbers, as the brief required. Sol's gates (strong pass at most 2% BPB degradation; at least 97% of source behaviour) are tied to ALM's 58.6/59.3 (98.8%) and 69.2/71.2 (97.2%) and ZeTT's 74.9/76.9 (97.4%), all of which I verified. Gemini's tables give per-method expected BPB deltas ("+0.18 to +0.35", "at most +0.008 to +0.012") with no source, and justify its +0.015 BPB gate by saying ALM "retains at least 98.2% of native likelihood on subword-to-subword and subword-to-byte transfers (Table 1)"; Table 1 reports task-average accuracy (59.3 to 58.6), not likelihood.
3. Cleaner on facts that matter for tooling: Gemini states tokenkit is MIT (it is Apache-2.0, and Gemini's own KD report said Apache-2.0) and that truongbuu/cross-tokenizer-scoring is MIT (the repo declares no license). It also uses very different GPU throughput in its two reports (165 TFLOPS "sustained" for a 4090 in KD, 75 TFLOPS here). Sol's 35-55 effective TFLOP/s is labeled an assumption, with a plan to replace it by a microbenchmark.
4. Size: 3.7k vs 5.7k words before sources; Gemini's export has 184 span-tag artifacts.

What Gemini does better (worth keeping):
- Phan et al. (arXiv:2512.14954) is real and on point: exact next-token likelihood conversion when the student vocabulary is a subset of the teacher's, with Qwen2.5-1.5B results (12% memory, up to 4% task gain). Sol never mentions it. Gemini's "Cover-Sum" output-row initialization and its argument that copying 95.3% of rows is not 95.3% of quality (subword shattering of the 4.7% deleted vocabulary and lookahead bias) are good, though the predicted BPB numbers are not sourced.
- N64-specific analysis Sol lacks: with a resident looped body of about 4 MiB plus working buffers, a tied INT4 head fits RDRAM at 8K (2.25 MiB) but overflows at 12K (3.38 MiB) and 16K (4.5 MiB), so the penalty would be PI streaming on top of linear head time (its estimate: 16K net slower despite 7% more bytes/token). This is an ANALYTIC model built on unmeasured memory-budget assumptions; it should be checked against the actual RDRAM map before it decides anything, but it is the kind of cliff the brief's "linear head time" shorthand would miss.
- Engram interaction with a verified source: the vLLM Engram doc describes NFKC/lowercase/whitespace canonical token compression (`engram_compressed_vocab_size`); Gemini proposes this for the hash index instead of enlarging the vocabulary.
- Practical points: Windows/Triton friction for flash-linear-attention (run under WSL2), Qwen3.5 carries a vision tower and 1 MTP layer to strip (confirmed in config), Qwen2.5-3B is under the non-commercial Qwen Research License (confirmed), exact full-vocabulary log-sum-exp plus tail-bucket (K+1)-way KL for the offline cache.

Where they agree (higher confidence): move the teacher to 8K (not three transfers); subset-copy plus FVT then ALM LoRA self-distillation; no native teacher, no ZeTT hypernetwork; offline top-64 plus tail/LSE cache at about 258 B/token; 12K as the challenger and 16K a boundary case; teacher proof gates before the KD pilot with a CE control at 1B tokens. Compute estimates are within about 1.2-1.8x of each other (Gemini ALM+CE 500M tokens: 2B 35 GPU-h, 4B 71.5; Sol 200M tokens: 2B 16-25 h, 4B 32-51 h, so about 40-63 and 80-128 scaled to 500M). They differ on the first teacher: Sol Qwen3.5-2B then 4B; Gemini SmolLM2-1.7B vs Qwen3.5-2B head to head.

Sol weaknesses: its source table has no URLs or arXiv ids and the text carries 117 unresolved citation tokens, so every claim needed a search to verify; Over-Tokenized Transformer (arXiv:2501.16975) is cited for "large output vocabularies hurt small models", which the abstract does not state (body not read); the SmolLM3 "ARC-Challenge 65.61" is the card's ARC-CF average.

## Overall

GPT-6 Sol is better on all three topics compared (three-topic mean 4.3 vs 3.5; KD 4.2 vs 3.4, Eval 4.2 vs 3.8, Teacher 4.6 vs 3.4), mostly on reliability, currency and calibration. Strongest reasons:
1. Verifiability: all roughly 25 Sol claims I spot-checked across the three topics matched their sources (with two label slips and one unconfirmed abstract-level claim); about half of the Gemini items I checked had a defect, including two sources used outside their modality (CIFAR-100 for LM teacher choice, text-to-image diffusion for looped-LM supervision), stale or misattributed numbers feeding its acceptance test, and wrong repository licenses.
2. Calibration and sourcing of thresholds: Sol labels hypotheses, anchors its gates to published retention numbers, and reports caveats that cut against its own recommendations (BabyLM seed ranges larger than recipe gaps); Gemini presents tight thresholds and predicted effect sizes with unsupported noise constants and unsourced BPB deltas.
3. Currency: on the Teacher topic only Sol actually verified the late-2026 model landscape.
4. Concision: roughly half the length (Gemini 5.7-7.5k words before sources vs Sol 2.6-3.7k), with a less damaged export. Sol's own weakness is traceability: about 100 unresolved citation tokens per report and, for Teacher, no URLs at all; if the owner reruns Sol, ask for plain-text links.

Gemini's edge is breadth and ready-to-execute specificity (full eval v2 spec, harness details, Gemma-2 small-student ablation, X-Token hybrid loss, BPE-cover scoring, the N64 RDRAM-residency argument, Engram canonical compression). No fabricated sources were found in either service (every cited arXiv id I opened is a real paper); the problems are misapplication, stale or misattributed figures, wrong licenses, venue claims I could not confirm, and one unverifiable citation (MDPI 16(19):9857). Suggested use: treat Sol as the decision backbone and mine Gemini for components, re-verifying any Gemini number before it enters a gate.

Caveats: single comparison per topic, unblinded, one reviewer; I did not run the independent-researcher blind grading used for the Sonnet/Luna runs. Engram has a Sol report but no Gemini report yet, so it is not compared. The ChatGPT/Gemini UIs may have shown sources the exports dropped.

## Spot-check log

Level: A = abstract/metadata page; B = paper or repo body reached; API = GitHub API.

### Gemini KD (7 items)

| # | Claim in report | URL | Result |
|---|---|---|---|
| 1 | "Capacity-Budget Crossover Law" (arXiv:2609.34489): oversized teacher flattens runner-up structure; 79.71% vs 67.44%; 63.3x teacher; used to size Qwen3.5 teachers for LM students | https://arxiv.org/abs/2609.34489 , https://arxiv.org/html/2609.34489v1 (A+B) | Paper exists ("When Less Data Favors Smaller Teachers", Sep 2026); heading "Capacity-Budget crossover" is Sec. 2.1; numbers 79.71/67.44 and 63.3x present. But experiments are CIFAR-100 (ResNet-34 teachers, ResNet-18 student), Tiny-ImageNet, ImageNet; no LM experiments. Misapplied as LM evidence. |
| 2 | Looped-DiT (arXiv:2609.40305): per-loop deep supervision and "XSA" show recurrent-depth models need them | https://arxiv.org/abs/2609.40305 (A) | Exists; text-to-image diffusion transformer. Deep supervision across loops is in the abstract; "XSA" label not (abstract says self-modulating attention). Real but cross-modality, stated as established for looped LMs. |
| 3 | "Don't Ignore the Tail" (arXiv:2602.20816) top-K decoupling | https://arxiv.org/abs/2602.20816 (A) | Verified (ICML 2026). Inline text cites an aggregator page for another arXiv id instead, but the works-cited entry is right. |
| 4 | Gemma 2: 200M/400M/1B students with 7B teacher beat from-scratch; 2B on 2T and 9B on 8T tokens; soft-cap 30/50 | https://arxiv.org/html/2408.00118v1 (B) | Verified: Table 7 perplexity 23->21, 19->17, 17->15 (7B teacher); 2T/8T and 30/50 confirmed. The 500B-token figure is Table 6 (a 2B model), not Table 7. |
| 5 | X-Token numbers: GOLD 35.03, ULD 36.77, P-KL 38.85, GSM8K 2.56->15.54; Phi-4-mini GOLD 38.66, ULD 38.31, H-KL 39.16 | https://arxiv.org/html/2605.21699v1 (B) | Verified except H-KL is 39.18 (+0.52 over GOLD). Student is Llama-3.2-1B (report omits). |
| 6 | DistillKit commit 59573b8 dated 2025-05-12 | https://api.github.com/repos/arcee-ai/DistillKit/commits/59573b8 (API) | Wrong year: commit is 2026-05-12 ("fix: use pydantic le constraint for element_bits (#43)"). Error repeats through the report. |
| 7 | TRL GOLD "v0.25.0+" docs | https://api.github.com/repos/huggingface/trl/releases/latest (API) | Latest is v1.16.0 (2026-10-15); report uses roughly 11-month-old docs. |

Omission check (grep of the saved report): no mention of Distillation Scaling Laws (arXiv:2502.08606), TAID (2501.16937), Distilled Pretraining (2509.01649), Apertus (2605.29128) or Gemma 3's 256-sampled-logits method.

### GPT-6 Sol KD (8 items)

| # | Claim in report | URL | Result |
|---|---|---|---|
| 1 | TAID Table 6, 70M student: 410M->6.9B teacher, TAID 20.82->22.01, skew-KL 18.65->18.20 | https://arxiv.org/html/2501.16937 (B) | Verified exactly (Table 6, caption "TAID and Skew KL across different teacher sizes"); Sec. 6.3.2 is the LAMBADA, 70M Pythia study. |
| 2 | Distillation Scaling Laws: 143M-12.6B; tau=1 best; pure KD about equal to optimum; teacher cross-entropy; capacity-gap power law | https://arxiv.org/html/2502.08606 (B) | Verified (Intro, Sec. 4.1, G.1/G.2, Sec. 4.3 Eq. 8). |
| 3 | TRL v1.16.0, 2026-10-15 | https://api.github.com/repos/huggingface/trl/releases/latest (API) | Verified. |
| 4 | DistillKit 59573b8, 2026-05-12 | https://api.github.com/repos/arcee-ai/DistillKit/commits/59573b8 (API) | Verified. |
| 5 | Distilled Pretraining (arXiv:2509.01649): distillation weakens in-context/induction behaviour | https://arxiv.org/abs/2509.01649 (A) | Verified; the 1B student / 8B teacher setup is not in the abstract (unchecked). |
| 6 | Apertus family expansion: top-256 logit cache, 8B teacher, 1.7T tokens, 90% KD / 10% CE | https://arxiv.org/pdf/2605.29128 (search snippets) | Top-256, 8B teacher, 1.7T tokens confirmed; the 90/10 split not confirmed. |
| 7 | MELT (arXiv:2605.07721) "KD on all loops"; LT2 (arXiv:2605.20670) "converting/distilling a looped transformer, about 1B tokens" | https://arxiv.org/abs/2605.07721 , https://arxiv.org/abs/2605.20670 (A) | Both real. MELT is "Memory-Efficient Looped Transformer" with attention-aligned distillation (not "all loops" per abstract); LT2 is "Linear-Time Looped Transformers", about 1B tokens to convert a pretrained looped model (Ouro) to a hybrid. Loose paraphrase; Sol itself says neither settles deep supervision. |
| 8 | ALM / tokenkit | https://arxiv.org/abs/2503.20083 (A) | Verified (NeurIPS 2025 noted). |

### Gemini Eval (15 items)

| # | Claim in report | URL | Result |
|---|---|---|---|
| 1 | Capacity-gated ARC and BLiMP ceilings (8M/16M/32M/149M; BLiMP 70.53/73.77/76.99; ARC 40.87/44.44/49.66) | https://huggingface.co/SlayerLab/gollem-v5-ckpts/commit/1cd1e4d4e532faae09b5989d8a1a49cfc995da42 (B) | Commit exists, but 70.53/73.77/40.87 are removed (superseded) lines; after the harness fix the card gives 70.08 and 73.48 (16M/32M). No 8M model (16M/32M/64M/149M). Self-published model card. |
| 2 | lm-eval issue #3278: acc_norm uses character count, not bytes, omits leading space | https://github.com/EleutherAI/lm-evaluation-harness/issues/3278 (B) | Real (jmichaelov, 2025-09-02); characters vs bytes confirmed; "leading space" not in the issue; a later PR #3811 documents char-normalization and adds acc_bytes. |
| 3 | arXiv:2610.21227 for length-normalization family and revision risk 2.00% -> 11.67-25.67% | https://arxiv.org/abs/2610.21227 , https://arxiv.org/html/2610.21227v1 (A+B) | Real but it is "KBS: A Korean Benchmark Suite"; Table 4 compares acc/acc_norm on Korean tasks; no NLL/L^alpha family, no "revision risk", none of the quoted percentages. Misattributed. |
| 4 | MDPI Applied Sciences 16(19):9857 "Question Selection and Answer Scoring Shape Revision Risk in ..." (three load-bearing claims) | https://www.mdpi.com/2076-3417/16/19/9857 | UNVERIFIED: HTTP 403 for fetch; two web searches found no matching article. Not confirmed fabricated. |
| 5 | arXiv:2609.22005: seed noise sigma about 0.0012-0.0018 NLL at 124M | https://arxiv.org/html/2609.22005 (B) | Paper ("Two Missing Primitives of Softmax Attention") reports 3-seed standard errors +-0.0006 to +-0.0030 at 124M and a 10M seed SD of about 0.010; no sigma_seed of 0.0012-0.0018. Not supported; likely optimistic for 11M students. |
| 6 | arXiv:2609.20530: Muon/LambW gains (BLiMP +1.73, BLiMP-S +1.15, EWoK +1.77, entity tracking +1.99, COMPS +1.02) "resolve" at 10M-100M words | https://arxiv.org/html/2609.20530v1 (B) | Numbers present (Limitations). Same paper states seed ranges BLiMP 1.03 and EWoK 1.43 exceed the recipe gaps; the report omits that caveat. (Paper title "Relational Attention for Data-Efficient Language Modeling"; Table 7 not fully read.) |
| 7 | arXiv:2606.30815: BLiMP local/non-local split by 5-gram accuracy >= 80% (Sec. 4, App. D Table 7) | https://arxiv.org/html/2606.30815v1 (B) | Verified. |
| 8 | arXiv:2610.09835: forgetting in rare-token output embeddings; Adam epsilon fix | https://arxiv.org/abs/2610.09835 , https://arxiv.org/html/2610.09835v1 (A+B) | Verified: 31-51% (freezing, five stable settings) and 39.4-67.9% (epsilon fix, eight settings); the report blurs the two. |
| 9 | arXiv:2406.10229: continuous metrics/cloze raise SNR; IRT increases comparison variance | https://arxiv.org/html/2406.10229v1 (B) | Verified; IRT section is Sec. 5 (Table 3: ARC-C seed variance 0.80 vs 1.80/1.86), not 3.2. |
| 10 | arXiv:2608.31068: 2-parameter answer-slot calibration, 66.1-91.8% accuracy, applicable at 10-80M | https://arxiv.org/abs/2608.31068 (A) | Real ("Wrong Prediction, Right Answer: Recovering Evidence from Collapsed LLM Sequence Scores"); abstract: two-parameter correction recovers 9-34 points on Qwen3.5 models, also OLMo-2-1B and Llama-3.1-8B. Specific percentages not confirmed; no evidence at 10-80M (the "Instruct-500" use is the report's extrapolation, labeled ANALYTIC). |
| 11 | olmo-eval issue #365: active BPB/acc_per_char normalization bug | https://github.com/allenai/olmo-eval/issues/365 (B) | Real (2026-09-10) but described as latent (arises only when strip_thinking removes a trace; BPB/MC tasks never carry one). Overstated. |
| 12 | EWoK 52.5-58.5% at 17M-100M via arXiv:2510.08470 Table 1 | https://arxiv.org/html/2510.08470v1 (B) | That table's EWoK values are 49.74-52.7. Range not supported. |
| 13 | Licenses: lm-evaluation-harness Apache-2.0; BEAR data CC-BY-4.0 | https://api.github.com/repos/EleutherAI/lm-evaluation-harness (API); https://github.com/lm-pub-quiz/BEAR | lm-eval is MIT; BEAR repo shows CC-BY-SA-4.0. Both wrong. |
| 14 | Paloma 546 domains | https://arxiv.org/abs/2312.10523 (A) | Verified (abstract says 546; Sol's "585" came from an lm-eval README and was not checked; likely a version difference). |
| 15 | lm-eval issue #2398 as basis for 128-token left-truncation behavior | https://github.com/EleutherAI/lm-evaluation-harness/issues/2398 (B) | Exists; maintainer says inputs over max_length are left-truncated; says nothing specific about protecting continuations (claim relies on code not read here). |

### GPT-6 Sol Eval (9 items)

| # | Claim in report | URL | Result |
|---|---|---|---|
| 1 | lm-eval v0.4.13, commit ddd6722, 2026-08-31, MIT | https://api.github.com/repos/EleutherAI/lm-evaluation-harness/releases/latest ; /commits/ddd6722 ; /git/tags/eb4678c... (API) | Verified: tag object points at ddd67220430a... ("chore(version): 0.4.13 (#4071)", 2026-08-31 20:38 UTC); license MIT. |
| 2 | Signal and Noise (arXiv:2508.13144): 60M-1.3B models, repeated 1B runs, +2.6 MMLU, +5 AutoBencher | https://arxiv.org/html/2508.13144v1 (B) | Verified (Sec. 2.2 DataDecide 60M-1.3B; 20 repeated 1B models, 10 data-order and 10 seed; Sec. 5.1 +2.6% and +5%). Abstract's separate set is 375 models, 60M-32B. |
| 3 | babylm/evaluation-pipeline-2025 issue #34 | https://github.com/babylm/evaluation-pipeline-2025/issues/34 (B) | Verified (tie-breaking, bf16/TF32 precision, length bias; a model at 88%/99.8% drops to about 50%). |
| 4 | arXiv:2609.20530 seed ranges 1.03 BLiMP / 1.43 EWoK vs gaps 0.06 / 0.51 | https://arxiv.org/html/2609.20530v1 (B) | Verified (79.81/79.20/78.78 and 56.66/55.23/55.35). |
| 5 | IRT reliability study (arXiv:2607.15190) | https://arxiv.org/abs/2607.15190 (A) | Verified ("Can We Trust Item Response Theory for AI Evaluation?", 18,000 simulation runs; report says "conditions"). |
| 6 | BabyLlama BLiMP 69.8/73.1, EWoK 63.3/69.0 (word budgets) | https://arxiv.org/html/2410.21254v1 (B) | Verified (Table 7; columns are 10M/100M word budgets). |
| 7 | BEAR data CC-BY-SA-4.0 | https://github.com/lm-pub-quiz/BEAR (A) | Verified. |
| 8 | BLD (arXiv:2604.07466): 1B-8B scope, CTD gains not uniform | https://arxiv.org/html/2604.07466v1 (B) | Verified. |
| 9 | Paloma "585 domains" (lm-eval README) | https://arxiv.org/abs/2312.10523 (A) | Arxiv abstract says 546; lm-eval README not opened. Unresolved, minor. |

### Gemini Teacher (8 items)

| # | Claim in report | URL | Result |
|---|---|---|---|
| 1 | Phan et al., "Cross-Tokenizer Likelihood Scoring Algorithms for LM Distillation" (arXiv:2512.14954, "ICLR 2026"): O(1) conversion in the subset regime, Qwen2.5-1.5B 12% memory / +4% | https://arxiv.org/abs/2512.14954 (A) | Verified content (subset case O(1) evaluations; 12% and up to 4%). Page shows an arXiv preprint (v1 2025-12-16, v2 2026-05-06) with no venue; "ICLR 2026" not confirmed here. |
| 2 | Code truongbuu/cross-tokenizer-scoring is MIT | https://api.github.com/repos/truongbuu/cross-tokenizer-scoring (API) | Repo exists (2 stars, pushed 2026-06-15) but declares no license (license field null). |
| 3 | bminixhofer/tokenkit is MIT, "release 2025-04-23" | https://api.github.com/repos/bminixhofer/tokenkit (API) | Apache-2.0 (also contradicts Gemini's own KD report); created 2025-03-25, last push 2025-07-06; release date not confirmed. |
| 4 | Gated DeltaNet-2, Hatamizadeh/Choi/Kautz, NeurIPS 2026, NVIDIA (arXiv:2605.22791) | https://arxiv.org/abs/2605.22791 (A) | Real paper, authors and title match (2026-05-21); NeurIPS and NVIDIA affiliation not on the page. |
| 5 | TN-gram (arXiv:2606.08347), ICML 2026, BPB 1.251 -> 1.208 at 9 layers, N=5 | https://arxiv.org/abs/2606.08347 (A) | Real ("Tensorizing Engram", 2026-06-06); abstract has no numbers and no venue, so ICML 2026 and the BPB figures are unverified. |
| 6 | vLLM Engram docs: NFKC/lowercase/whitespace canonical token compression | https://docs.vllm.ai/en/latest/features/engram/ (A) | Verified, including `engram_compressed_vocab_size`. |
| 7 | Qwen3.5 architecture (vocab 248,320, 3:1 Gated DeltaNet to attention, tied embeddings, MTP); Qwen2.5-3B under Qwen Research License | https://huggingface.co/Qwen/Qwen3.5-2B-Base/raw/main/config.json (B); https://huggingface.co/Qwen/Qwen2.5-3B (A) | Both verified (2B: hidden 2048, 24 layers, full_attention_interval 4, 1 MTP layer; Qwen2.5-3B license "qwen-research"). |
| 8 | Gate justified as "ALM retains at least 98.2% of native likelihood on subword-to-subword and subword-to-byte (Table 1)" | https://arxiv.org/html/2503.20083v4 (B) | Table 1 is downstream average accuracy for Llama-3.2-3B IT to the Qwen2 tokenizer (59.3 to 58.6, 98.8%), not likelihood; byte-transfer retention not checked. Mischaracterized. |

Coverage check (grep of the saved report and web checks): candidate list is Qwen2.5-0.5B/1.5B/7B, Qwen3.5-0.8B/2B/4B, SmolLM2-1.7B, Llama-3.2-3B. Not covered: SmolLM3-3B-Base (exists, Apache-2.0), Granite-4.1-3B-Base (exists, 2026-04-29, Apache-2.0), OLMo-3, Ministral-3, and Qwen3.6/3.8 chronology. Internal inconsistency: GPU throughput assumed 4090 = 165 TFLOPS in the KD report and 75 TFLOPS here.

### GPT-6 Sol Teacher (8 items)

| # | Claim in report | URL | Result |
|---|---|---|---|
| 1 | ALM: Llama-3.2-3B to Qwen2 tokenizer 58.6 vs 59.3 (SFT 55.7); Gemma-3-12B to Qwen2 69.2 vs 71.2; about 0.655B tokens; larger regimes unexplored | https://arxiv.org/html/2503.20083v4 (B) | Verified (Table 1, Table 5; limitations: "about 0.6B", larger regimes unclear; 0.655B is a calculation from Appendix B settings, as Sol effectively treats it). |
| 2 | ZeTT Mistral-7B to GPT-2 tokenizer 73.0 vs 76.9; 74.9 after 800M tokens; word-level 71.6 | https://arxiv.org/html/2405.07883 (B) | Verified (Table 2; word-level result in Table 7). |
| 3 | Vocabulary-scaling compression fit f(V)=0.0064 log^2 V - 0.1581 log V + 1.2047 (1K-1024K); +5.7% bytes/token at 12K, +9.7% at 16K | https://arxiv.org/html/2407.13623 (B) | Coefficients and range verified (Eq. 3, Sec. 2.2). My arithmetic with natural log reproduces +5.7% and +9.7% vs 8K. |
| 4 | Late-2026 Qwen chronology: Qwen3.5 small set March 2026; Qwen3.6 27B/35B-A3B; Qwen3.8 only 27B and 2.4T-A95B | https://github.com/QwenLM/Qwen3.8 (existence, search); web search of secondary sources | Corroborated (Qwen3.5 0.8B-9B on 2026-03-02; Qwen3.6-35B-A3B 2026-04-16, 27B 2026-04-22; Qwen3.8 2.4T-A95B about 2026-08-12, 27B about 2026-08-14). The QwenLM/Qwen3 README does not list them; Sol cites a different official repo (not opened). |
| 5 | Qwen3.5-2B-Base: hidden 2048, 24 layers, vocab 248,320, tied embeddings, hybrid DeltaNet | https://huggingface.co/Qwen/Qwen3.5-2B-Base/raw/main/config.json (B) | Verified. |
| 6 | SmolLM3-3B-Base HellaSwag 76.15, ARC-Challenge 65.61; Granite-4.1-3B-Base MMLU 66.47, vocab 100,352 | https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base ; https://huggingface.co/ibm-granite/granite-4.1-3b-base (A) | HellaSwag and MMLU verified; 65.61 is the card's "ARC-CF (Average)" (label slip); Granite exists (2026-04-29, Apache-2.0); vocab not on page. |
| 7 | tokenkit Apache-2.0, no formal releases, last pushed 2025-07-06 | https://api.github.com/repos/bminixhofer/tokenkit (API) | Verified (license and push date). |
| 8 | Over-Tokenized Transformer: large output vocabularies can hurt small underfit models | https://arxiv.org/abs/2501.16975 (A) | Not confirmed at abstract level: abstract says larger input vocabularies help at every size and is silent on output vocabulary; body not read. |

Not checked in either service (KD/Eval): BLiMP license (nyu-mll/blimp API returned 404), EWoK terms of use, FreqBLiMP, MiniPLM's speed-up multiplier (Gemini 2.2x, Sol 2.4x; the abstract states neither), Apertus 90/10 loss split, Gemini's per-tier eval-time and GPU-hour arithmetic.
