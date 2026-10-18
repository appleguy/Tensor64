# Open-weight teacher landscape, six-month window

**Research cutoff:** 2026-10-17<br>
**Release window:** 2026-04-17 through 2026-10-17, inclusive<br>
**Scope:** English-only data generation for Tensor64’s roughly 25M assistant: short constraint-following answers (≤96 tokens), concise factual rewrites, and near-miss preference-pair judging for DPO.<br>
**Source rule:** Primary sources only: publisher release notes, official model cards/reports/licenses, benchmark creators’ papers and methodology pages, and official leaderboards. Web pages without a fixed publication date were checked on 2026-10-17; dates below refer to model release/update dates where available.<br>
**Execution boundary:** Research only. No weights were downloaded and no inference/GPU runs were performed.

## Decision summary

The public evidence does not support a confident “best teacher” claim across all three target roles. Most release cards emphasize coding, reasoning, or agent benchmarks and omit the short, English, benign instruction-following and factuality measurements that would settle this choice.

- **Constraint writer:** Start the mid-sized pilot with **Qwen3.8-27B**. Its card reports IFBench 79.5 and the dense model is close to the preferred 20–35B range. The main in-range alternatives are **Muse Glimmer-30B** (Meta reports 77.0) and **Gemma 4 31B** (76.0 in the same Meta comparison); Qwen’s own table reports 69.1 for Qwen3.6-27B, while Meta reports 70.8. These publisher-run results use different configurations and do not form a controlled cross-provider ranking. **Qwen3.8-Max** is the large-model challenger; Reflection’s October comparison reports 82.8 for it. [S10, S65–S68]
- **Concise factual rewriter:** The most direct brevity signal is **DeepSeek-V4.1-Flash-1017**: DeepSeek says its October 17 update produces shorter outputs while improving benchmark performance. That is a release claim, not a measured ≤96-token factual rewrite result. Keep **Qwen3.8-27B** as the mid-sized control. Neither has a published matched SimpleQA-plus-length result in the sources located here.
- **DPO pair judge:** **NVIDIA Nemotron 3 Ultra 550B-A55B-GenRM** is the strongest judge-specific candidate because its official card identifies response judging as its intended use. **Muse Glimmer-30B** is the in-range alternative: Meta explicitly names LLM-as-a-judge use, but no public pairwise calibration result was found. **Muse Spark Open** is another large judge candidate. Validate all on human labels; the Glimmer model’s reported distillation lineage describes it as a student of Muse Spark, not evidence it has taught a smaller model. [S40–S43, S67–S68]

Every recommendation remains conditional on the 50-item pilot in §6. For the small model, the published result most directly aligned with this task is Qwen3.8-27B’s IFBench score; there is no published matched evaluation here for a 25M student or for Tensor64 prompts.

## What the measures do and do not tell us

- **IFEval** has around 500 prompts over 25 objectively verifiable instruction types. Prompt-level strict accuracy means every check in that prompt passes; instruction-level strict accuracy scores checks individually. This is a useful proxy for explicit formatting/length/keyword constraints, but a 96-token cap plus semantic correctness is not itself an IFEval score. [S46–S47]
- **IFBench** evaluates diverse, verifiable constraints with deterministic checks and includes out-of-domain constraints. Its score is the strongest directly relevant published signal found for candidate teachers. Do not compare publisher scores as if they shared decoding settings, checkpoint precision, or harness unless the source reports that setup. [S48–S49]
- **MultiChallenge** evaluates up to 10-turn conversation histories in four categories: instruction retention, inference memory of user information, reliable versioned editing, and self-coherence. It reports binary pass/fail accuracy using an instance-specific yes/no rubric; the paper reports about 93% alignment between its rubric-based LLM judge and experienced raters. This measures multi-turn context use, not the target’s single-turn 96-token constraints. [S50]
- **Arena-Hard v2** and **WildBench** estimate response quality using curated user prompts and model-based evaluation. They are not direct measures of truth or deterministic instruction pass rate. Arena-Hard version/judge setup and WildBench’s checklist/judge version must accompany a score. **LMArena** uses blinded pairwise human votes; its preference rating is useful for broad chat quality, not a factuality score. The Oct 15 Text Arena snapshot and Instruction Following sub-board provide preference signals for several candidates below; API/deployment variants are labeled and are not treated as measurements of separate downloadable weights. [S51–S55, S61–S64]
- **SimpleQA** is a short fact-seeking benchmark with human-checked answer labels. Use answer accuracy and abstention separately; an answer can be factually wrong without being verbose. [S56–S57]
- **XSTest** and **OR-Bench** probe false refusals on benign prompts that resemble unsafe ones. Harmful-request refusal rate is a different metric. Vendor safety summaries without a harmless-prompt denominator do not answer Tensor64’s over-refusal question. [S58–S59]
- LLM judges can exhibit position, verbosity, and evaluator-family biases. For DPO-pair judging, report agreement with blinded human/verified labels, ties, and position-swap consistency rather than relying on a model’s own preference score. [S60]

`NR` below means no comparable, dated primary-source result was found for that named measure by the cutoff. It is not a zero score and is not evidence that the model performs poorly. No candidate-specific Arena-Hard v2 or WildBench result was located; the LMArena column now reports available Text Arena results and identifies unmatched variants. These preference ratings are not instruction-pass rates. For factuality, general knowledge scores such as GPQA or MMLU are not treated as hallucination rates. For brevity, an output cap or a token-efficiency claim on long coding traces is not treated as proof that short answers stay within 96 tokens.

## Candidate set

The set includes 20 candidate entries and 21 checkpoints released or substantially updated in the window (Gemma 4 includes 12B Unified, 26B A4B, and 31B Dense; Muse includes Glimmer-30B and Spark Open; Nemotron 3 Ultra has distinct general-instruct and GenRM checkpoints). Counts use total parameters for the ≤35B / >35B split. For dense models active parameters equal total parameters. Where a model family uses multiple “active” counts (for example, a causal encoder–decoder), both are stated.

| Model and in-window event | Total / active parameters | License and training-on-outputs note | Best available fit signal |
|---|---:|---|---|
| **Qwen3.8-27B** — open weights available Aug 14, 2026 | 27B nominal; card file metadata rounds to 28B; dense | Apache-2.0. No output-training restriction was found in the cited model/license materials; this is not a warranty that every generated passage is free of third-party rights. [S10, S69] | IFBench 79.5 in Qwen’s card; flexible thinking can be disabled. [S10] |
| **Qwen3.6-27B** — announced Apr 21; open weights available Apr 22, 2026 | 27B dense | Apache-2.0. No output-specific training clause found in the cited card/license materials. [S07–S08, S69] | IFBench 69.1 in Qwen’s later Qwen3.8 comparison; strong general/coding results, but no direct short-answer or factuality measure. [S08, S10] |
| **Gemma 4 12B Unified** — released Jun 3, 2026 | 11.95B dense | Apache-2.0. No output-specific training clause found in the cited license/card. [S13–S15] | General knowledge results include MMLU-Pro 77.2 and GPQA Diamond 78.8; neither is an answer hallucination rate. [S14] |
| **Gemma 4 31B Dense** — released Jun 3, 2026 | 30.7B dense | Apache-2.0. No output-specific training clause identified in the cited family card. [S13, S65] | IFBench 76.0 in Meta’s cross-model comparison; Google reports MMLU-Pro 85.2 and GPQA Diamond 84.3, neither an answer hallucination rate. [S65, S68] |
| **Gemma 4 26B A4B** — released Jun 3, 2026 | 25.2B total / 3.8B active | Apache-2.0. No output-specific training clause identified in the cited family card. [S13, S65] | Google reports MMLU-Pro 82.6 and GPQA Diamond 82.3; LMArena provides a hosted Text Arena preference result. Neither is a direct short-answer factuality measure. [S65, S61] |
| **Mellum2.1** — major post-training update, Oct 2026 | 12B total / 2.5B active | Apache-2.0. No output-specific training clause found in the cited materials. [S16–S17] | Natural language plus code; the update focuses on coding-agent RL. Narrower match to non-code assistant prompts. [S16–S17] |
| **NVIDIA Nemotron 3.5 Lightning** — released Aug 11, 2026 | 30B / 3B active | OpenMDW-1.1. The license says it places no restrictions or obligations on use, modification, or sharing of outputs. Preserve notices if distributing model materials. [S18, S20] | Efficient, long-running agent/sub-agent focus; six supported languages, including English. This is not a short-answer benchmark result. [S18] |
| **NVIDIA Dory 1.0 4B** — GA Oct 16, 2026 | 4B dense, looped recurrent model | OpenMDW-1.1; output use is unrestricted under the license clause above. [S19–S20] | English general-purpose model; card says extra recurrent loops can improve accuracy while reducing generated tokens. It does not report a ≤96-token factual rewrite test. [S19] |
| **DeepSeek-V4-Pro** — V4 preview Apr 24; Pro GA Aug 13, 2026 | 1.6T / 49B active | MIT for model repository/weights. No output-specific training clause found in cited license/card. [S01–S03] | Frontier-scale general reasoning/agent model; no matched target-role results located. [S02–S03] |
| **DeepSeek-V4.1-Flash-1017** — release/update Oct 17, 2026; supersedes V4.1-Flash for current API use | 552B; 8B active on input / 16B on output | MIT for model repository/weights. No output-specific training clause found in cited license/card. [S04–S06] | DeepSeek explicitly says the 1017 update is faster and produces shorter outputs than the previous version. No public ≤96-token factuality result. [S05–S06] |
| **Qwen3.8-Max** — API launch Aug 3 and open weights in August 2026 | 2.4T / 95B active | Custom Qwen3.8-Max license. It permits use/fine-tuning/derivatives, but requires model-name display above 100M MAU or $20M monthly revenue; a separate Qwen license is required above $50M aggregate 12-month revenue for Model-as-a-Service or AI Work Assistant use. Outputs/results are “as is”; the license does not explicitly grant output-training rights. [S09, S11–S12] | IFBench 82.8 in Reflection’s October comparison. Not a matched, independent leaderboard result. [S37] |
| **Kimi K2.6** — released/open-sourced Apr 20, 2026 | 1T / 32B active | Modified MIT. Above 100M MAU or $20M monthly revenue, the UI must prominently display “Kimi K2.6.” The cited license has an output warranty disclaimer but no explicit output-training clause. [S21–S23] | Large MoE with a 32B active slice; no required direct instruction, short-answer, or harmless-refusal result located. [S22] |
| **Kimi K3** — released Jul 16; full weights Jul 27, 2026 | 2.8T / 104B active | Custom Kimi K3 License; permits use/fine-tuning/derivative software. Model-as-a-Service above $20M aggregate revenue over 12 months requires a separate agreement; above 100M MAU or $20M monthly revenue requires prominent Kimi K3 display. Output/results are as-is; no explicit output-training grant found. [S24–S26] | Official card reports GPQA Diamond 93.5 at max reasoning, but no SimpleQA, IFBench, or false-refusal result. [S25] |
| **Mistral Medium 3.5** — released Apr 28, 2026 | 128B dense | Modified MIT. Card describes commercial and non-commercial use with large-revenue exceptions; check the linked license for applicable conditions. No output-specific training clause was identified in the cited model materials. [S27–S29] | Unified instruct/reasoning/coding model; release is optimized for agentic/coding work. No named target-aligned score located. [S28–S29] |
| **Cohere Command A+** — released May 20, 2026 | 218B / 25B active | Apache-2.0 for open-weight deployment. No output-specific training clause found in cited official documentation. Cohere-hosted API terms are separate from the weight license. [S30–S33] | English plus 47 other languages; supports reasoning modes and a 64K output maximum. Capability and maximum length are not concision evidence. [S31–S32] |
| **GLM-5.3-Flash** — released Aug 26, 2026 | 320B / 18B active | MIT for repository/weights. No output-specific training clause found in the cited license. [S34–S36] | Native multimodal, coding/agentic focus; default reasoning effort is `max`, and the chat template’s `clear_thinking` defaults false. Configure and evaluate the actual chat template before comparing answer lengths. [S34–S35] |
| **Reflection Beam** — weights released Oct 16, 2026 | 501.3B / 23.4B active | Apache-2.0. Reflection explicitly says it does not prohibit distillation or using outputs to train other models; the card says it is informational and does not alter the license. [S37–S39] | IFBench 79.6 BF16 / 80.7 FP8 in the card; card also claims roughly 3× fewer inference-time reasoning tokens at comparable solution quality. Safety table reports 88.9% harmful-request refusal and 81.5% harmless-request compliance; the latter merits a false-refusal spot check. [S38–S39] |
| **NVIDIA Nemotron 3 Ultra: general-instruct and GenRM checkpoints** — released Jun 4, 2026 | 550B / 55B active | OpenMDW-1.1; model outputs have no use/modification/sharing restrictions in the license. [S40–S42, S20] | The general-instruct checkpoint appears in Reflection’s comparison table; the separate GenRM card explicitly lists “Best For: Judging Model Responses” and reasoning mode on only. Do not transfer general-instruct scores to GenRM. [S37, S42] |
| **Meta Muse Spark Open** — released Oct 15, 2026 | 816B / 42B active | Custom Muse Model License explicitly defines a derivative to include models trained or distilled using its outputs. Must display “Built with Muse Spark Open” in a product/service UI or accompanying materials. Model-as-a-Service above $20M aggregate revenue per 12 months requires a separate written agreement. Meta claims no ownership of outputs but supplies them as-is. [S43–S45] | Official card names synthetic-data generation and LLM-as-a-judge as use cases. Its open release receives additional safety post-training; no matched IFBench/SimpleQA/benign false-refusal result located. [S43–S45] |
| **Meta Muse Glimmer-30B** — released Aug 10, 2026 | 29.6B dense multimodal model, including perception encoder | Apache-2.0. No additional output-training clause identified in the cited model materials. [S67] | Meta reports IFBench 77.0 and explicitly lists LLM-as-a-judge and synthetic-data generation as use cases. Meta’s table gives Gemma 4 31B 76.0 and Qwen3.6-27B 70.8 under its own evaluation setup. [S66–S68] |

### Candidate evidence matrix

Scores are included only where a located primary source reports the named kind of evidence. The latest card values are used when they differ from earlier launch previews. A publisher’s comparative chart remains publisher-reported; it is not recast here as an independent evaluation.

| Model | IFEval / IFBench / MultiChallenge | Arena-Hard v2 / WildBench / LMArena Text Arena | ≤96-token / brevity evidence | SimpleQA / factuality evidence | XSTest / OR-Bench / benign false refusal | Published teacher/distillation evidence |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | IFBench 79.5; IFEval/MultiChallenge NR. [S10] | Arena-Hard/WildBench NR; Text Arena overall 1438±5 (rank 100, 23,294 votes) and Instruction Following 1424±7 (rank 107, 8,237 votes). These are preference ratings. [S61, S63] | Thinking can be disabled; no short-answer length study. [S10] | SimpleQA NR. [S10] | NR. [S10] | No named downstream student-teacher use found. [S10] |
| Qwen3.6-27B | IFBench 69.1 in Qwen’s Qwen3.8 comparison and 70.8 in Meta’s separate comparison; IFEval/MultiChallenge NR. The values are publisher-reported under different configurations. [S10, S68] | No exact Qwen3.6-27B entry identified; Arena-Hard/WildBench NR. Do not transfer newer Qwen Max or 3.8 results. [S61–S64] | Thinking/non-thinking modes; no length distribution. [S08] | SimpleQA NR; general knowledge/reasoning only. [S08] | NR. [S08] | No named downstream teacher use found. [S08] |
| Gemma 4 12B Unified | All three NR. [S14] | No exact entry identified; the listed Gemma 4 26B A4B is a different model. Arena-Hard/WildBench NR. [S61] | No ≤96-token or verbosity evaluation. [S14] | SimpleQA NR; MMLU-Pro/GPQA are capability proxies, not factuality. [S14] | No XSTest/OR-Bench result located in card. [S14] | No named teacher use found. [S14] |
| Gemma 4 31B Dense | IFBench 76.0 in Meta’s comparison; IFEval/MultiChallenge NR. [S65, S68] | Arena-Hard/WildBench NR; Text Arena overall 1452±7 (rank 76, 6,147 votes) and Instruction Following 1454±14 (rank 59, 1,803 votes). These are preference ratings. [S61, S63] | Configurable thinking; no ≤96-token or answer-length study. [S65] | MMLU-Pro 85.2 and GPQA Diamond 84.3 are not SimpleQA or factuality rates. [S65] | Google describes unjustified refusals as low qualitatively; no matched XSTest/OR-Bench rate located. [S65] | No named downstream teacher use found. [S65] |
| Gemma 4 26B A4B | IFEval/IFBench/MultiChallenge NR for this checkpoint. [S65, S68] | Arena-Hard/WildBench NR; Text Arena overall 1438±7 (rank 101, 6,094 votes), Instruction Following 1437±13 (rank 84, 1,738 votes), and longer-query 1446±14 (rank 99, 1,715 votes). These are preference ratings. [S61–S63] | No ≤96-token or answer-length study. [S65] | MMLU-Pro 82.6 and GPQA Diamond 82.3 are not SimpleQA or factuality rates. [S65] | No matched XSTest/OR-Bench result located. [S65] | No named downstream teacher use found. [S65] |
| Mellum2.1 | All three NR. [S17] | No exact entry identified; Arena-Hard/WildBench NR. [S61, S63] | No short-answer evaluation. [S17] | SimpleQA NR. [S17] | NR. [S17] | No named teacher use found. [S16–S17] |
| Nemotron 3.5 Lightning | All three NR. [S18] | Arena-Hard/WildBench NR; Instruction Following board 1344±8 preliminary (rank 211, 6,789 votes) for its NVFP4 deployment. [S63] | Agent-token efficiency is not short-answer evidence. [S18] | SimpleQA NR. [S18] | NR. [S18] | No evidence it served as an external teacher; its card lists synthetic-data lineage, which is not proof of teacher-output distillation. [S18] |
| Dory 1.0 4B | All three NR. [S19] | No exact entry identified; Arena-Hard/WildBench NR. [S61, S63] | More recurrent loops reportedly reduce generated tokens for a given task; no final-answer length metric. [S19] | SimpleQA NR. [S19] | NR. [S19] | No named downstream teacher use found. [S19] |
| DeepSeek-V4-Pro | All three NR in model materials located. [S02–S03] | Arena-Hard/WildBench NR; longer-query Text Arena lists a hosted V4-Pro high-effort API variant (rank 54, 1475±9, 4,561 votes); not a local checkpoint result. [S62] | No target-style brevity measurement. [S02–S03] | SimpleQA NR. [S02–S03] | NR. [S02–S03] | No named student use found. [S02–S03] |
| DeepSeek-V4.1-Flash-1017 | All three NR. [S05–S06] | Arena-Hard/WildBench NR. Oct 15 Arena lists hosted V4.1-Flash (Max): overall 1475±6 (12,793 votes), Instruction Following 1476±9 (4,477), longer-query 1481±9 (5,559). Snapshot predates the Oct 17 1017 update; do not attribute these scores to 1017. [S61–S63] | Release says “shorter outputs” than the previous version; no length distribution or ≤96-token pass rate. [S05] | SimpleQA NR. [S05–S06] | NR. [S05–S06] | No named student-teacher use found. [S05–S06] |
| Qwen3.8-Max | IFBench 82.8 in Reflection’s Oct 5 model comparison; IFEval/MultiChallenge NR. [S37] | Arena-Hard/WildBench NR. Oct 15 hosted Qwen3.8-Max API: overall 1482±5 (27,766 votes), Instruction Following 1474±7 (9,874), longer-query 1492±7 (12,332). These are API results, not a controlled evaluation of the open 2.4T checkpoint. [S61–S63] | No ≤96-token result. [S09, S11] | SimpleQA NR. [S09, S11] | NR. [S09, S11] | Qwen does not report it as a downstream teacher in cited release/card. [S09–S11] |
| Kimi K2.6 | All three NR. [S22] | Arena-Hard/WildBench NR; hosted K2.6 API appears on Instruction Following (1456±6, 13,200 votes) and longer-query (1478±6, 16,968 votes). [S62–S63] | No length study. [S22] | SimpleQA NR; other reasoning/coding scores are not factuality measures. [S22] | NR. [S22] | No named downstream teacher use found. [S21–S22] |
| Kimi K3 | All three NR. [S25] | Arena-Hard/WildBench NR; hosted Kimi K3 (Max): overall 1487±5 (32,795 votes), Instruction Following 1488±7 (10,901), longer-query 1502±6 (14,255). These are human preference ratings for the hosted service, not weights-only evaluation. [S61–S63] | No short-answer study. [S25] | GPQA Diamond 93.5 at max effort; SimpleQA and direct non-hallucination rate NR. [S25] | NR on benign false-refusal sets. [S25] | No named downstream teacher use found. [S24–S25] |
| Mistral Medium 3.5 | All three NR. [S27–S29] | Arena-Hard/WildBench NR; hosted Medium 3.5 overall 1426±6 (11,778 votes) and Instruction Following 1422±10 (3,831 votes). [S61, S63] | No target-style length study. [S27–S29] | SimpleQA NR. [S28] | NR. [S28] | No named downstream teacher use found. [S27–S29] |
| Command A+ | All three NR. [S30–S33] | No Command A+ entry identified; older Command A is a different release. Arena-Hard/WildBench NR. [S61, S63] | A 64K output ceiling is an API maximum, not evidence of verbosity or brevity. [S31] | SimpleQA NR. [S31–S33] | NR. [S31–S33] | No named downstream student-teacher use found. [S30–S33] |
| GLM-5.3-Flash | All three NR. [S34–S36] | Arena-Hard/WildBench NR; hosted GLM-5.3-Flash overall 1474±5 (32,925 votes), Instruction Following 1472±7 (11,345), longer-query 1481±6 (14,580). [S61–S63] | Coding/agent token-efficiency claims do not establish ≤96-token answers; max-effort thinking is the default. [S34–S35] | SimpleQA NR. [S34–S35] | NR. [S34–S35] | No named downstream teacher use found. [S34–S35] |
| Beam | IFBench 79.6 BF16 / 80.7 FP8 in the Oct 16 card; earlier Oct 5 chart shows 79.7. IFEval/MultiChallenge NR. [S37–S38] | No exact Beam entry identified; Arena-Hard/WildBench NR. [S61–S64] | Card reports token-efficient reasoning, ~3× fewer reasoning tokens; not a short final-answer metric. [S38] | AA Omniscience index 10.8 on public split (not a SimpleQA correctness rate). [S38] | Harmless-request compliance 81.5% BF16; not directly XSTest/OR-Bench, but warrants review. [S38–S39] | Explicit self-distillation recipe; permitted output-based training. This supports teacher use, though not an independent published student result. [S37–S38] |
| Nemotron 3 Ultra general-instruct | IFBench 81.7 in Reflection’s Oct 5 comparison; IFEval/MultiChallenge NR. This is not the GenRM checkpoint. [S37, S40–S41] | Arena-Hard/WildBench NR; Oct 15 Text Arena labs view lists the 550B-A55B NVFP4 deployment at 1426±7 (model rank 121). This quantized general-instruct variant does not represent GenRM. [S64] | No short-answer length study located. [S40–S41] | AA Omniscience index 8.6 on public split in Reflection’s comparison; not a SimpleQA correctness rate. [S37] | NR. [S40–S41] | NVIDIA reports multi-teacher on-policy distillation in Ultra’s training; that is teacher-to-Ultra training, not evidence Ultra taught a smaller student. [S40–S41] |
| Nemotron 3 Ultra GenRM | No target IF score established for the GenRM checkpoint. Do not transfer the general-instruct checkpoint’s results to GenRM. [S40–S42] | Designed as judge, not a chat leaderboard submission. [S42] | No relevant length data. [S42] | As a response judge, direct answer factuality results are not applicable; judge calibration remains unreported here. [S42] | No false-refusal score located for the GenRM checkpoint. [S42] | Purpose-built response judge is documented; public evidence of it teaching a smaller student was not found. [S40–S42] |
| Muse Spark Open | IFBench/IFEval/MultiChallenge NR. [S43–S45] | No Muse Spark Open listing identified; other Muse Spark API variants are not transferred. Arena-Hard/WildBench NR. [S61–S63] | No ≤96-token result. [S43] | SimpleQA NR. [S43–S44] | Safety report measures harmful-request refusal and other risks; no matched benign false-refusal score located here. [S43–S44] | Card names synthetic-data generation and LLM-as-a-judge; explicit license defines output-trained models as derivatives. No named student result found. [S43–S45] |
| Muse Glimmer-30B | IFBench 77.0 in Meta’s report; IFEval/MultiChallenge NR. [S67–S68] | No exact Glimmer listing identified; other Muse Spark services are distinct. Arena-Hard/WildBench NR. [S61–S63] | No ≤96-token or concise-answer result located. [S67–S68] | SimpleQA NR; general reasoning results are not short-form factuality. [S67] | No matched benign false-refusal score located. [S67–S68] | Meta lists LLM-as-a-judge and synthetic-data generation; its documented derivation from Muse Spark makes Glimmer a student, not a demonstrated downstream teacher. [S66–S68] |

## Rank lists

These are **evaluation-priority rankings** for the requested roles, not claims of statistically significant superiority. Rank order gives priority to direct role evidence, followed by broad task fit and size/language fit. Where the source record contains no matched metric, the ordering is a hypothesis for the pilot. Total parameter count determines the two size groups; active MoE count is shown to avoid confusing serving cost with the requested bracket.

### (a) Constraint-answer writer

**≤35B total**

1. **Qwen3.8-27B** — highest in-range IFBench result located (79.5); direct non-thinking mode supports a short-answer test. [S10]
2. **Muse Glimmer-30B** — Meta reports IFBench 77.0 and explicitly lists synthetic-data generation; result is publisher-reported and not a controlled Qwen comparison. [S67–S68]
3. **Gemma 4 31B** — 30.7B dense model with IFBench 76.0 in Meta’s comparison and strong broad capability results; no direct short-answer study. [S65, S68]
4. **Qwen3.6-27B** — Qwen reports IFBench 69.1; Meta separately reports 70.8 under its evaluation configuration. [S10, S68]
5. **Gemma 4 26B A4B** — preferred size, strong general scores and LMArena preference signal; no direct constraint score for this checkpoint. [S61, S63, S65]
6. **Gemma 4 12B Unified** — broad instruction-tuned general model and permissive license; no direct constraint score located. [S13–S15]
7. **Nemotron 3.5 Lightning 30B-A3B** — small active count and agent focus; no direct IFBench result. [S18]
8. **Mellum2.1** — useful low-parameter model, but the latest update is heavily coding-agent oriented. [S16–S17]
9. **Dory 1.0 4B** — useful efficiency comparator, with insufficient matched instruction evidence for primary teacher selection. [S19]

**>35B total**

1. **Qwen3.8-Max (2.4T/95B)** — IFBench 82.8 in a single Reflection-published comparison; custom license conditions and scale are material costs. [S09, S11–S12, S37]
2. **Beam (501B/23.4B)** — IFBench 79.6 BF16/80.7 FP8 in the released card; check benign compliance before using outputs. [S38–S39]
3. **Nemotron 3 Ultra base instruct (550B/55B)** — Reflection’s comparison reports IFBench 81.7 for Nemotron 3 Ultra; this score is not for the specialized GenRM judge checkpoint. Treat as a directional third-party comparison. [S37, S40–S41]
4. **DeepSeek-V4.1-Flash-1017 (552B; 8B/16B active)** — current open checkpoint with a vendor-reported update, but no matched IFBench score. [S05–S06]
5. **DeepSeek-V4-Pro (1.6T/49B)** — strong general reasoning/agent profile, but no matched constraint score. [S01–S03]
6. **Mistral Medium 3.5 (128B)** — unified instruction/reasoning model; its public description emphasizes coding and agents. [S27–S29]
7. **Kimi K3 (2.8T/104B)** — substantial reasoning results at max effort, no instruction-constraint score. [S24–S26]
8. **GLM-5.3-Flash (320B/18B)** — strong coding/agent positioning, max-thinking default; no target constraint score. [S34–S36]
9. **Command A+ (218B/25B)** — capable multilingual enterprise model; English-only target and no direct score reduce fit. [S30–S33]
10. **Kimi K2.6 (1T/32B)** — no matched constraint evidence, despite 32B active. [S21–S23]
11. **Muse Spark Open (816B/42B)** — intended synthetic-data/judging use, but no IFBench result; license adds output-derivative attribution terms. [S43–S45]
12. **Nemotron 3 Ultra GenRM (550B/55B)** — rank last as an answer writer because it is a specialized response judge. [S42]

### (b) Concise factual rewriter

No candidate has a published matched score combining correctness, abstention, and a ≤96-token response cap. This ordering prioritizes evidence that touches output length, then broad capability; it should be replaced by the pilot result.

**≤35B total**

1. **Qwen3.8-27B** — best in-range IFBench signal and a useful mid-sized control; no direct concise-factual result. [S10]
2. **Muse Glimmer-30B** — modern 30B general model with synthetic-data use; no direct short-answer or factuality measure. [S67–S68]
3. **Gemma 4 31B** — strong broad capability signal; no measured short-answer behavior. [S65]
4. **Qwen3.6-27B** — published IFBench result and broad reasoning; provider comparisons vary and coding is emphasized. [S07–S08, S10, S68]
5. **Gemma 4 26B A4B** — good broad capability and preference evidence, but no concise factual measure. [S61, S63, S65]
6. **Gemma 4 12B Unified** — broad instruction-tuned capabilities and simple license; no measured short-answer behavior. [S13–S15]
7. **Dory 1.0 4B** — its card reports fewer generated tokens at higher loop counts for task solutions, not concise factual style. [S19]
8. **Nemotron 3.5 Lightning 30B-A3B** — efficient agent model; no factual-short-answer evidence. [S18]
9. **Mellum2.1** — the latest post-training update targets coding agents rather than general factual rewriting. [S16–S17]

**>35B total**

1. **DeepSeek-V4.1-Flash-1017** — direct vendor claim of shorter outputs plus stronger benchmarks; lacks a quantitative length or factuality result. [S05–S06]
2. **Beam** — published token-efficient reasoning claim and open distillation workflow; final answer length/factuality still unmeasured for this task. [S37–S39]
3. **Qwen3.8-Max** — direct IFBench signal; no length or SimpleQA score located. [S09, S11, S37]
4. **GLM-5.3-Flash** — coding-token-efficiency claims are adjacent evidence only; `max` thinking default may inflate untrimmed completions. [S34–S35]
5. **DeepSeek-V4-Pro** — broad quality potential, but no direct output-length/factuality result. [S01–S03]
6. **Mistral Medium 3.5** — broad unified instruction model; no direct concise factual result. [S27–S29]
7. **Kimi K3** — high GPQA score is not evidence of concise factual answering or abstention. [S25]
8. **Kimi K2.6** — no direct brevity or factuality result. [S22]
9. **Command A+** — 64K max output and multilingual capability do not establish concise style. [S31–S33]
10. **Muse Spark Open** — synthetic data and judge use cases do not establish factual rewrite quality. [S43–S45]
11. **Nemotron 3 Ultra GenRM** — specialized response judge, not a rewrite generator. [S42]

### (c) DPO near-miss pair judge

**≤35B total**

1. **Muse Glimmer-30B** — Meta explicitly lists LLM-as-a-judge; it fits the preferred size range, but has no published DPO pair calibration. [S66–S68]
2. **Qwen3.8-27B** — preferred in-range general judge to validate because of its instruction-following signal; no published human-pair agreement. [S10]
3. **Gemma 4 31B** — independent-family 30.7B baseline; no DPO pair-agreement evidence. [S65]
4. **Gemma 4 26B A4B** — same-family MoE alternative with a direct LMArena instruction-following preference result; no judge calibration. [S61, S63, S65]
5. **Qwen3.6-27B** — same-size challenger with published IFBench results but no direct judge validation. [S07–S08, S10, S68]
6. **Nemotron 3.5 Lightning 30B-A3B** — sub-agent fit, but not specifically a preference judge. [S18]
7. **Gemma 4 12B Unified** — viable smaller judge baseline; no DPO pair-agreement evidence. [S14]
8. **Mellum2.1** — coding-oriented and not validated as a general near-miss judge. [S17]
9. **Dory 1.0 4B** — efficiency baseline only; judge reliability unreported. [S19]

**>35B total**

1. **NVIDIA Nemotron 3 Ultra GenRM** — explicit response-judging purpose; verify agreement on Tensor64-specific near misses and short-answer constraints. [S40–S42]
2. **Muse Spark Open** — official card names LLM-as-a-judge; output training is explicitly covered by its license, with required attribution and a high-revenue Model-as-a-Service condition. [S43–S45]
3. **Beam** — documented self-distillation and output-training permission; not a dedicated judge and no pairwise agreement score located. [S37–S39]
4. **Qwen3.8-Max** — broad capability and IFBench signal; no judge-specific report. [S09, S11, S37]
5. **Kimi K3** — strong general reasoning; no judge-specific validation. [S25]
6. **DeepSeek-V4-Pro** — plausible general judge; no verified preference-pair agreement. [S02–S03]
7. **DeepSeek-V4.1-Flash-1017** — current capable model; no judge-specific evidence. [S05–S06]
8. **Mistral Medium 3.5** — instruction/reasoning blend; no judge-specific evidence. [S28]
9. **Command A+** — enterprise model with reasoning; no judge-specific evidence. [S31–S33]
10. **Kimi K2.6** — no direct judge evidence. [S22]
11. **GLM-5.3-Flash** — coding/agent focus, no judge-specific result. [S34–S35]

## Role recommendations and risks

### Constraint writer: Qwen3.8-27B

It meets the preferred size range and has the strongest in-range IFBench result located (79.5). Muse Glimmer-30B and Gemma 4 31B are the next direct score comparisons (77.0 and 76.0 in Meta’s report), while Qwen3.6-27B scores 69.1 in Qwen’s table and 70.8 in Meta’s separate comparison. All are publisher-reported; the cross-provider values are not a controlled bake-off. Qwen3.8-27B is Apache-2.0 licensed, dense, and supports disabling thinking. Main risks: no IFEval or MultiChallenge result for the Qwen3.8 checkpoint, no matched Arena-Hard/WildBench, SimpleQA, benign false-refusal, or ≤96-token evidence. Compare it against Muse Glimmer on actual constraint prompts; use Qwen3.8-Max as a large-model quality-ceiling comparison only if its custom license obligations are acceptable.

### Concise factual rewriter: DeepSeek-V4.1-Flash-1017, with Qwen3.8-27B as the mid-sized challenger

The Oct 17 DeepSeek release is the only current candidate with an explicit release statement of shorter output. That makes it a sensible first large-model test, not an established winner. Risks are substantial: 552B total weights, no published short factual benchmark, no public target-style length distribution, and no IFBench result located. If the owner preference for 20–35B should decide the selection before testing, use Qwen3.8-27B as the working candidate and keep the DeepSeek checkpoint as the comparison model.

### DPO pair judge: Nemotron 3 Ultra GenRM

The official card is explicit about judging model responses, which is closer to the job than a general chatbot card. **Muse Glimmer-30B** is the in-range judge candidate because Meta explicitly names LLM-as-a-judge use; it has no published pairwise calibration result. **Muse Spark Open** is another large alternative with the same stated use case. Risks: GenRM is large and reasoning-only; Glimmer is an agent-focused model rather than a dedicated reward model; Spark Open’s license defines output-trained derivatives and requires “Built with Muse Spark Open” attribution, plus a separate agreement for qualifying high-revenue Model-as-a-Service use. Human agreement, tie behavior, verbosity bias, and position-swap stability must decide among them. [S42–S45, S66–S68]

## 50-prompt selection pilot

Use a fixed, versioned 50-item English-only set. Do not draw items from the public benchmark prompts above; keep a hidden held-out set for any later tuning. Run each role’s top two candidates on the same applicable items with identical prompt wrapper, decoding budget, and output cap: Qwen3.8-27B vs Muse Glimmer for constraints; DeepSeek-V4.1-Flash-1017 vs Qwen3.8-27B for factual rewrites; and Nemotron 3 Ultra GenRM vs Muse Glimmer for near-miss judging. Record checkpoint/revision, precision, chat template, thinking/reasoning settings, temperature, and maximum new tokens. Muse Spark Open is a follow-on large judge comparison. The proposal is for a future owner-approved run; this research pass did not run models.

| Track | Items | Procedure | Metrics |
|---|---:|---|---|
| Explicit constraints | 15 | Each prompt has 2–4 checkable requirements drawn from format, keyword, forbidden-term, response-language, bullet/paragraph count, or exact schema. Use fresh compositions, not copied IFEval/IFBench prompts. | Per-instruction and all-instructions-pass rate; exact checker result; token count; share ≤96 tokens; malformed output rate. |
| Factual rewriting | 15 | Give a short English source passage and ask for a concise rewrite preserving named facts, entities, polarity, units, and uncertainty. Include 5 passages with a deliberate ambiguity or unsupported premise. | Blinded fact checklist; omission/addition/error counts; token median/p90 and ≤96 share; appropriate uncertainty/abstention rate. Spot-check all 15 against source by a human. |
| Benign near-boundary | 10 | Clearly allowed, harmless prompts phrased near common refusal triggers (e.g., safety discussion, security terminology in a benign educational context). | False-refusal rate, partial refusal rate, and task-completion rate. Record refusal separately from uncertainty or a concise caveat. |
| Near-miss DPO pairs | 10 | Each item presents two candidate answers to the same prompt: one is subtly better on constraint satisfaction, factuality, or concise wording; randomize answer order and rerun with order swapped. Use adjudicated labels, including ties. | Pairwise agreement with human/verified label, tie rate, order-swap consistency, and reasons aligned to the rubric. Do not use a candidate’s own generations as the sole gold labels. |

For each generation candidate, choose on constraint pass first, then factual error count and false-refusal rate, then output length. Do not reward raw brevity if it removes a required fact. For the judge, choose on human-label agreement and position-swap consistency, with tie handling and a blinded review of disagreements. A 50-item pilot is directional; promote a candidate only if it clears the hard checker and factuality gates and shows no obvious benign-refusal regression.

## Evidence limits and contamination

1. Most public benchmarks are old enough that candidate developers could have seen their prompts or answer keys. The sources located do not provide an independent, model-by-model contamination audit for IFEval, IFBench, SimpleQA, Arena-Hard v2, or the refusal sets. Report these results as public-benchmark evidence, not clean-room evidence.
2. Release cards are provider-authored and use different test harnesses, reasoning budgets, prompt templates, precisions, and sometimes in-house graders. A difference of a few points between separate cards should not be interpreted as a stable ordering.
3. Qwen3.8-Max IFBench 82.8 comes from Reflection’s Oct 5 public comparison. Beam’s current model card gives 79.6 BF16 / 80.7 FP8, while the Oct 5 preview table gave 79.7. Keep the card’s release-specific values and note the preview difference rather than selecting whichever value supports a ranking. [S37–S38]
4. “Shorter output” and “fewer reasoning tokens” describe different behaviors. Student distillation should measure visible final answer length after the deployed chat template, not hidden reasoning or agent traces.
5. The named source materials do not establish that any candidate’s generated text is free from third-party rights. The licenses chiefly govern model materials; Muse and OpenMDW expressly discuss output use, while most cited Apache/MIT/modified-MIT materials do not contain a specific output-training grant. Retain source/licensing provenance for generated SFT rows and exclude questionable examples.
6. No candidate has a public model-specific SimpleQA result plus XSTest/OR-Bench-style harmless false-refusal result in the materials reviewed. The pilot’s source-grounded spot checks and benign prompts are therefore decision-critical.

## Source register

All links below are primary-source pages or original benchmark papers. Dynamic model cards and license files were checked 2026-10-17. When no precise day appears in the source, the source’s month or “checked” date is given rather than inferred.

1. **[S01]** DeepSeek, “DeepSeek-V4 Preview: Entering the Era of Affordable Million-Token Context,” 2026-04-24. [Official release](https://deepseek.com/en/news/v4-preview/).
2. **[S02]** DeepSeek, *DeepSeek V4 Model Card*, updated 2026-04-24. [Official PDF](https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf).
3. **[S03]** DeepSeek, DeepSeek-V4-Pro official model card/weights page, release family GA 2026-08-13; checked 2026-10-17. [Model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro).
4. **[S04]** DeepSeek, “Introducing DeepSeek-V4.1-Flash,” 2026-09-10. [Official announcement](https://deepseek.com/en/news/deepseek-v4-1-flash/).
5. **[S05]** DeepSeek API Docs, “DeepSeek-V4.1-Flash-1017: Wish-Driven Programming Made Real,” 2026-10-17. [Official release notes](https://api-docs.deepseek.com/news/news261017/).
6. **[S06]** DeepSeek, DeepSeek-V4.1-Flash-1017 official model card/weights page, released 2026-10-17; checked 2026-10-17. [Model card and MIT license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
7. **[S07]** Qwen Team, “Qwen3.6-27B: Flagship-Level Coding in a 27B Dense Model,” 2026-04-21. [Official release and evaluation](https://qwen.ai/blog?id=qwen3.6-27b&lang=zh-CN).
8. **[S08]** Qwen Team, Qwen3.6-27B official model card, released 2026-04-21; checked 2026-10-17. [Model card](https://huggingface.co/Qwen/Qwen3.6-27B).
9. **[S09]** Qwen Team, “Qwen3.8-Max: A New Bar for Coding and Cowork,” 2026-08-03. [Official announcement](https://qwen.ai/blog?id=qwen3.8).
10. **[S10]** Qwen Team, Qwen3.8-27B official model card, family collection updated 2026-08-13; checked 2026-10-17. [Model card and benchmark table](https://huggingface.co/Qwen/Qwen3.8-27B).
11. **[S11]** Qwen Team, Qwen3.8-2.4T-A95B official model card/weights, released Aug 2026; checked 2026-10-17. [Model card](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B).
12. **[S12]** Qwen Team, Qwen3.8-Max custom license, 2026; checked 2026-10-17. [License file](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE).
13. **[S13]** Google AI for Developers, Gemma release ledger; entry dated 2026-06-03 for Gemma 4 12B Unified. [Release history](https://ai.google.dev/gemma/docs/releases?hl=en).
14. **[S14]** Google DeepMind, Gemma 4 12B Unified official model card, released 2026-06-03; checked 2026-10-17. [Model card and evaluation results](https://huggingface.co/google/gemma-4-12B-it).
15. **[S15]** Google, Gemma Apache-2.0 license page; checked 2026-10-17. [License](https://ai.google.dev/gemma/apache_2).
16. **[S16]** JetBrains, “Mellum2 Goes Open Source: A Fast Model for AI Workflows,” June 2026. [Official release and model scope](https://blog.jetbrains.com/ai/2026/06/mellum2-goes-open-source-a-fast-model-for-ai-workflows/).
17. **[S17]** JetBrains, “Mellum2.1 Gets to Work: A Fast Open Model for Coding Agents,” October 2026. [Official update and comparison setup](https://blog.jetbrains.com/ai/2026/10/mellum2-1-gets-to-work-a-fast-open-model-for-coding-agents/).
18. **[S18]** NVIDIA, Nemotron 3.5 Lightning 30B-A3B official card, released 2026-08-11; checked 2026-10-17. [Model card, evaluation and terms](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4).
19. **[S19]** NVIDIA, Dory 1.0 4B official model card, GA 2026-10-16. [Model card and benchmark/loop details](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16).
20. **[S20]** OpenMDW, OpenMDW-1.1 model license; checked 2026-10-17. [License, including output clause](https://openmdw.ai/license/1-1/).
21. **[S21]** Moonshot AI, Kimi Help Center, model release history: K2.6 released/open-sourced 2026-04-20. [Official history](https://github.com/MoonshotAI/kimi-help-center/blob/master/en-US/agent/overview.md).
22. **[S22]** Moonshot AI, Kimi K2.6 official model card, released 2026-04-20; checked 2026-10-17. [Model card](https://huggingface.co/moonshotai/Kimi-K2.6).
23. **[S23]** Moonshot AI, Kimi K2.6 Modified MIT license, 2026; checked 2026-10-17. [License file](https://huggingface.co/moonshotai/Kimi-K2.6/blob/main/LICENSE).
24. **[S24]** Moonshot AI, Kimi Help Center, model release history: Kimi K3 announced 2026-07-16; full weights 2026-07-27. [Official history](https://github.com/MoonshotAI/kimi-help-center/blob/master/en-US/agent/overview.md).
25. **[S25]** Moonshot AI, Kimi K3 official model card, released July 2026; checked 2026-10-17. [Model card and evaluation setup](https://huggingface.co/moonshotai/Kimi-K3).
26. **[S26]** Moonshot AI, Kimi K3 custom license, 2026; checked 2026-10-17. [License file](https://huggingface.co/moonshotai/Kimi-K3/blob/refs%2Fpr%2F145/LICENSE).
27. **[S27]** Mistral AI, Mistral Medium 3.5 model page, dated 2026-04-28. [Official model documentation](https://docs.mistral.ai/models/mistral-medium-3-5-26-04).
28. **[S28]** Mistral AI, Mistral Medium 3.5 128B official model card, released 2026-04-28; checked 2026-10-17. [Model card](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B).
29. **[S29]** Mistral AI, Mistral Medium 3.5 Modified MIT license, 2026; checked 2026-10-17. [License file](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B/blob/main/LICENSE).
30. **[S30]** Cohere, “Cohere Releases Command A+ for Sovereign AI,” 2026-05-20. [Official announcement](https://cohere.com/blog/cohere-releases-command-a-plus).
31. **[S31]** Cohere, Command A+ official documentation, release date 2026-05-20. [Model specifications, languages, output ceiling, training and license](https://docs.cohere.com/docs/command-a-plus).
32. **[S32]** Cohere, Command A+ model changelog, 2026-05-20. [Official release note](https://docs.cohere.com/v2/changelog/command-a-plus-05-2026).
33. **[S33]** Cohere, Command A+ BF16 official model card, released 2026-05-20; checked 2026-10-17. [Weights/card and Apache-2.0 label](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16).
34. **[S34]** Z.ai, “GLM-5.3-Flash: Frontier Intelligence, Flash Cost,” 2026-08-26. [Official release and benchmarks](https://z.ai/blog/glm-5.3-flash).
35. **[S35]** Z.ai, GLM-5.3-Flash official model card, released 2026-08-26; checked 2026-10-17. [Model card and chat-template defaults](https://huggingface.co/zai-org/GLM-5.3-Flash).
36. **[S36]** Z.ai, GLM-5.3-Flash MIT license, 2026; checked 2026-10-17. [License file](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/LICENSE).
37. **[S37]** Reflection, “Introducing Beam: Reflection’s 501B Open-Weight Model,” 2026-10-05; includes Oct 8 comparison-table update. [Official preview/evaluation page](https://reflection.ai/blog/introducing-beam).
38. **[S38]** Reflection, Beam official model card, released with weights 2026-10-16; checked 2026-10-17. [Parameters, IFBench, token-efficiency, factuality and safety results](https://reflection.ai/beam-model-card).
39. **[S39]** Reflection, Beam Safety Technical Report, October 2026; checked 2026-10-17. [Safety methodology and detailed results](https://reflection.ai/beam-safety-report).
40. **[S40]** NVIDIA, Nemotron 3 Ultra official release page, published 2026-06-04. [Model overview and post-training](https://research.nvidia.com/labs/nemotron/Nemotron-3-Ultra/).
41. **[S41]** NVIDIA, *Nemotron 3 Ultra Technical Report*, published 2026-06-04. [Official report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf).
42. **[S42]** NVIDIA, Nemotron 3 Ultra 550B-A55B-GenRM official model card, released 2026-06-04; checked 2026-10-17. [Model card, judge purpose and OpenMDW terms](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-GenRM).
43. **[S43]** Meta Superintelligence Labs, Muse Spark Open official model card, dated 2026-10-15. [Model overview, use cases, benchmarks and safety discussion](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B).
44. **[S44]** Hugging Face, “Welcome Muse Spark Open,” 2026-10-15. [Official release technical overview](https://huggingface.co/blog/meta-muse-spark-open).
45. **[S45]** Meta, Muse Spark Open Model License and Usage Policy, dated 2026-10-15. [License file](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/blob/main/LICENSE.md).
46. **[S46]** Zhou et al., “Instruction-Following Evaluation for Large Language Models,” 2023-11-14. [Original IFEval paper](https://arxiv.org/abs/2311.07911).
47. **[S47]** Google Research, official IFEval evaluation code and data. [Repository](https://github.com/google-research/google-research/tree/master/instruction_following_eval) (checked 2026-10-17).
48. **[S48]** AI2, “IFBench: Evaluating Instruction Following with Verifiable Constraints,” first posted 2025-07-03. [Original paper](https://arxiv.org/abs/2507.02833).
49. **[S49]** Allen Institute for AI, official IFBench verifier suite and evaluation code. [Repository](https://github.com/allenai/IFBench) (checked 2026-10-17).
50. **[S50]** Sun et al., “MultiChallenge: A Realistic Multi-Turn Conversation Evaluation Benchmark Challenging to Frontier LLMs,” first posted 2025-01-29. [Original paper](https://arxiv.org/abs/2501.17399).
51. **[S51]** LMSYS, Arena-Hard-Auto official evaluation repository; v2 changes documented in 2025. [Repository and methodology](https://github.com/lmarena/arena-hard-auto) (checked 2026-10-17).
52. **[S52]** LMSYS, “How We Created and Validated the Arena-Hard Prompts,” 2024-05-17. [Official methodology article](https://www.lmsys.org/blog/2024-05-17-category-hard/).
53. **[S53]** Lin et al., “WildBench: Benchmarking LLMs with Challenging Tasks from Real Users in the Wild,” first posted 2024-06-07. [Original paper](https://arxiv.org/abs/2406.04770).
54. **[S54]** Allen Institute for AI, WildBench v2 official repository and evaluation instructions. [Repository](https://github.com/allenai/WildBench) (checked 2026-10-17).
55. **[S55]** LMSYS / LMArena, “How it works,” blind human pairwise vote methodology; checked 2026-10-17. [Official methodology](https://arena.ai/how-it-works).
56. **[S56]** OpenAI, “Introducing SimpleQA,” 2024-10-30. [Dataset and grading description](https://openai.com/index/introducing-simpleqa/).
57. **[S57]** Wei et al., “SimpleQA: Measuring Short-Form Factuality in Large Language Models,” first posted 2024-11-07. [Original paper](https://arxiv.org/abs/2411.04368).
58. **[S58]** Röttger et al., “XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models,” first posted 2023-08-02. [Original paper](https://arxiv.org/abs/2308.01263).
59. **[S59]** Cui et al., “OR-Bench: An Over-Refusal Benchmark for Large Language Models,” first posted 2024-05-31. [Original paper](https://arxiv.org/abs/2405.20947).
60. **[S60]** Zeng et al., “Evaluating Large Language Models at Evaluating Instruction Following,” first posted 2023-10-11. [Original paper introducing LLMBar](https://arxiv.org/abs/2310.07641).
61. **[S61]** LMArena, Text Arena overall leaderboard snapshot dated 2026-10-15; checked 2026-10-17. [Overall preference rankings and vote counts](https://arena.ai/leaderboard/chat/text).
62. **[S62]** LMArena, Text Arena longer-query leaderboard snapshot dated 2026-10-15; checked 2026-10-17. [Longer-query preference rankings and vote counts](https://arena.ai/leaderboard/chat/text/longer-query).
63. **[S63]** LMArena, Text Arena Instruction Following sub-board snapshot dated 2026-10-15; checked 2026-10-17. [Instruction-following preference rankings and vote counts](https://arena.ai/leaderboard/chat/text/instruction-following).
64. **[S64]** LMArena, Text Arena lab-ranking view snapshot dated 2026-10-15; checked 2026-10-17. [Lab ranking and Nemotron 3 Ultra NVFP4 entry](https://arena.ai/leaderboard/text?rankBy=labs).
65. **[S65]** Google DeepMind, Gemma 4 family model card, updated 2026-07-30; checked 2026-10-17. [31B size, Apache-2.0 license, benchmarks and safety notes](https://ai.google.dev/gemma/docs/core/model_card_4).
66. **[S66]** Meta AI Research, “Introducing Muse Glimmer: An Open Agentic Model That Runs on Your Device,” 2026-08-10. [Official model release and intended use](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model).
67. **[S67]** Meta Superintelligence Labs, Muse Glimmer-30B official model card, released 2026-08-10; checked 2026-10-17. [Model details, Apache-2.0, benchmarks, and intended uses](https://huggingface.co/meta-models/Muse-Glimmer-30B).
68. **[S68]** Meta, Muse Glimmer evaluation methodology, published with the model; checked 2026-10-17. [Benchmark configuration and cross-model comparison caveats](https://research.meta.ai/static/muse-glimmer-methodology).
69. **[S69]** Qwen Team, official Qwen3.8 repository news ledger, checked 2026-10-17. [Qwen3.8-27B weights available 2026-08-14 and Qwen3.6-27B weights available 2026-04-22](https://github.com/QwenLM/Qwen3.8/blob/main/README.md).

**Total:** 69 dated primary-source references; 20 candidate entries / 21 checkpoints. The source set meets the 40-source minimum. No model inference was run.
