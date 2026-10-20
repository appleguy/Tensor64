# R2-TEACHER — Proving a Teacher Can Move to the Tensor64 Tokenizer, and Choosing 8K vs 12K vs 16K

## Decision

**HYPOTHESIS —** The best first production path is **Qwen3.5-2B-Base → Tensor64 8K**, initialized by the already-built exact-token subset copy plus FVT for the missing 4.7%, then adapted with **ALM self-distillation**. Qwen3.5-4B-Base should be the quality-ceiling follow-up, not the first run. The 2B model is the sweet spot because the target-vocabulary overlap is exceptionally favorable, the model is materially stronger than a sub-billion teacher should be, and an original-teacher + LoRA-transfer student should be practical in 24 GB with checkpointing. The 4B run has roughly twice the compute and much tighter memory. The current Stage 0 work is therefore pointed in the right direction.

**REPORTED —** There is now strong published evidence that preserving a pretrained model while replacing its tokenizer is feasible. ALM moved Llama-3.2-3B to the Qwen2 tokenizer and retained **58.6 vs 59.3** average downstream score, versus 55.7 for ordinary continued training; Gemma-3-12B→Qwen2 retained **69.2 vs 71.2**. ZeTT moved Mistral-7B to GPT-2 tokenization at 73.0 vs 76.9 zero-shot and **74.9 after only 800M continuation tokens**. More radically, Bolmo converted OLMo-family models all the way to bytes; its 1B aggregate was **58.2 vs 58.3** for the token model, albeit using a substantially heavier conversion recipe. citeturn7view0turn7view2turn7view3turn5view2

**HYPOTHESIS —** That is an existence proof, but **not yet a direct proof for 248K→8K**. None of those experiments exactly matches Qwen3.5→Tensor64 8K. The project-specific fact that **95.3% of Tensor64's token strings have exact Qwen3.5 counterparts** makes this case unusually favorable, but string overlap is not probability-mass overlap and does not guarantee identical boundary semantics. The proposed proof protocol below is therefore the part that turns “the literature says this is plausible” into “we have proved it for this teacher.”

**REPORTED —** The late-2026 model check changes one assumption in a useful way: as of October 20, 2026, Qwen's official release chronology lists Qwen3.8 only at 27B and 2.4T-A95B, and Qwen3.6 at 27B/35B-A3B; the last Qwen family with models below roughly 8B is still **Qwen3.5**, whose 0.8B/2B/4B/9B set was announced in March 2026. So the already-pinned Qwen3.5 small bases are not obsolete because of an unnoticed late-2026 small Qwen release. citeturn21view8

**Labels used throughout:** **REPORTED** means directly sourced; **ANALYTIC** means arithmetic from cited or project-stated facts; **HYPOTHESIS** means a proposed engineering choice or acceptance criterion.

## Answers to the five questions

**Q1 — Candidate teachers**

| Candidate | Size / vocabulary / license | English-quality evidence | Tooling and hardware verdict |
|---|---|---|---|
| **Qwen3.5-0.8B-Base** | **REPORTED:** 0.8B-class dense LM, **248,320 vocab**, Apache-2.0; 24 layers with a repeating hybrid of Gated DeltaNet and gated attention, tied output embedding. citeturn2view0turn18search2 | **REPORTED:** the base card is aimed at pretraining/fine-tuning research but does not provide a clean base-only English benchmark table comparable to the alternatives. citeturn18search2 | **HYPOTHESIS:** excellent smoke-test teacher, probably too weak for the final KD ceiling. Easiest 24-GB transfer. DeltaNet training kernels are the principal Windows/Metal tooling risk. |
| **Qwen3.5-2B-Base** | **REPORTED:** 2B-class, **248,320 vocab**, Apache-2.0; hidden size 2048, 24-layer hybrid DeltaNet/attention architecture with tied output embedding. citeturn2view1 | **HYPOTHESIS:** external base quality is insufficiently documented to choose it by benchmark reputation alone; the project's own fixed-text BPB/BLiMP/cloze evaluation should decide that. | **HYPOTHESIS:** **best first teacher**. Two BF16 2B-class language backbones are ≈8 GB of raw weights before vision/activations, so frozen teacher + LoRA student + trainable 8K embedding/head is plausible in 24 GB. |
| **Qwen3.5-4B-Base** | **REPORTED:** 4B-class, **248,320 vocab**, Apache-2.0; 32 layers, hidden size 2560, hybrid DeltaNet/attention; official artifacts support Transformers/vLLM/SGLang. citeturn19search0turn19search1 | **REPORTED:** again, the base card does not expose a directly comparable base-only English evaluation table. citeturn19search0 | **HYPOTHESIS:** quality-ceiling choice after 2B works. ≈16 GB just for two 4B BF16 backbones means a single 24-GB card is uncomfortable once activations enter; use both GPUs or the large-memory Mac. |
| **SmolLM3-3B-Base** | **REPORTED:** 3B decoder LM, Apache-2.0, ≈128K vocabulary; 11.2T-token pretraining and open training/data tooling. citeturn21view9turn12view1 | **REPORTED:** its own base comparison reports HellaSwag 76.15 and ARC-Challenge 65.61; it trails Qwen3-4B on its MMLU/MMLU-Pro and code measurements, so quality is mixed rather than uniformly superior. citeturn12view0 | **HYPOTHESIS:** best conventional-transformer fallback if Qwen's DeltaNet training path is troublesome. |
| **Granite-4.1-3B-Base** | **REPORTED:** ≈3B dense Transformer, **100,352 vocab**, Apache-2.0. citeturn21view10 | **REPORTED:** IBM reports MMLU 66.47 among its base-model evaluations, though protocol differences prevent ranking it directly against every table above. citeturn11view1 | **HYPOTHESIS:** attractive tooling-control candidate: much less exotic than hybrid recurrent architectures. |
| **OLMo-3-1025-7B** | **REPORTED:** 7B, **100,278 vocab**, Apache-2.0, English model; 4096 hidden size and repeating three sliding-attention layers plus one full-attention layer. citeturn21view12turn22search0 | **REPORTED:** Ai2 publishes a broad English base evaluation suite and, unusually, intermediate checkpoints/training recipes. citeturn22search0 | **HYPOTHESIS:** excellent independent family/quality-ceiling control, but not economical as the first transfer; two BF16 copies alone are ≈28 GB. |
| **Ministral-3-3B-Base-2512** | **REPORTED:** 3.4B language model + 0.4B vision encoder, Apache-2.0; 256K context. citeturn16view5 | **REPORTED:** official base results give MMLU **70.7**, MMLU-Redux 73.5, TriviaQA 59.2; it is competitive with Qwen3-4B in that table. citeturn17view0 | **REPORTED/HYPOTHESIS:** the card says it fits within 16 GB BF16 for inference, but its multimodal wrapper, `mistral-common`, and Transformers-5-era stack add transfer-tooling work. citeturn16view5turn17view0 |

**REPORTED —** Granite-4.0-H-Tiny-Base is a cautionary comparison rather than a preferred teacher: it mixes Mamba-2, attention and MoE machinery. That creates exactly the sort of kernel/toolchain surface area that is unnecessary for this experiment. citeturn21view11

**HYPOTHESIS —** On the 24-GB cards, treat 0.8B as easy, 2B as the preferred single-GPU transfer size, 3–4B as “LoRA/checkpointing or two GPUs,” and 7B as large-memory-Mac/two-GPU territory. The large-memory Mac solves capacity more readily than it solves kernel maturity; Qwen's DeltaNet is therefore something to microbenchmark before committing a long Mac run.

**Q2 — Transfer methods**

**REPORTED — ALM is the strongest direct match to the problem.** It aligns teacher/student chunks representing the same underlying text and matches their likelihoods, including a debiasing correction for tokenizer-induced exclusions. Its authors explicitly demonstrate tokenizer self-distillation, subword→subword, subword→byte and large→small-model KD. For one target tokenizer they describe direct ALM as preferable to training a reusable tokenizer hypernetwork. citeturn5view0turn6view0turn6view1turn7view1

**REPORTED — ZeTT is strong initialization evidence, not the first choice here.** On Mistral-7B, ZeTT retained 73.0/76.9 average score immediately after swapping to GPT-2 tokenization and 74.9/76.9 after 800M tokens; even its more radical word-level tokenizer retained 71.6 zero-shot. Its current `tokenkit` implementation exposes ZeTT through FVT, while hypernetwork training is explicitly still listed as work in progress. citeturn7view3turn7view4turn21view1

**REPORTED — FOCUS and WECHSEL are useful baselines but solve a harder, somewhat different problem.** WECHSEL uses multilingual static embeddings to initialize semantically corresponding subwords and reported up to 64× less training effort than scratch in cross-language transfer; FOCUS builds new embeddings as sparse combinations of overlapping-token anchors and beat random/prior initializers in its multilingual experiments. citeturn21view2turn16view3

**HYPOTHESIS — For Tensor64, exact subset-copy should outrank both.** With 95.3% exact target strings already present in Qwen3.5, copy the input row and—where semantics/tied-head conventions permit—the output row for every byte-identical, boundary-compatible token; use the already-built FVT initializer only for the remaining 4.7%. Then let ALM repair contextual and output-distribution mismatch. Semantic embedding reconstruction is most valuable where an exact source row does not exist.

**HYPOTHESIS — Plain re-init + continued pretraining belongs only as the control.** It throws away the information that ZeTT/FOCUS/WECHSEL exist to preserve and, more importantly, does not directly optimize preservation of the original teacher's behavior.

**REPORTED — The small-vocabulary failure mode is principally sequence expansion and adaptation shock, not merely “fewer classes.”** Vocabulary-scaling work shows that larger vocabularies reduce token count per fixed amount of text, while recent small-model work finds that a large **output** vocabulary can actually burden small underfit models even when richer input vocabulary is useful. citeturn17view1turn17view2 Bolmo and ALM's byte experiments show that radical shrinking is survivable, but the inexpensive ALM byte conversions retain materially less performance than their easier subword transfers; Bolmo closes much more of that gap with substantially more conversion training and architecture changes. citeturn7view0turn5view2

**Q3 — Proof protocol**

**HYPOTHESIS —** Do not declare success from token-level NLL. Use the existing fixed-text instrument and make the following gates preregistered:

| Test | Measurement | Acceptance gate |
|---|---|---|
| **Fixed-text BPB** | **REPORTED:** score identical UTF-8 byte strings and divide total negative log₂ likelihood by byte count; character/byte-normalized loss is specifically recommended as vocabulary-insensitive in vocabulary-scaling work. citeturn17view1 | **HYPOTHESIS:** **strong pass ≤2% BPB degradation**, bootstrap 95% upper bound ≤3%; 2–4% is conditional, >4% fails. |
| **Behavior preservation** | Existing BLiMP 67K + 648 cloze, plus a stable lm-eval base-LM set (ARC/PIQA/HellaSwag/LAMBADA), identical raw prompts and answer strings. | **HYPOTHESIS:** aggregate ≥97% of source score and no broad category >3 absolute points down. **REPORTED:** ALM retained 98.8% of Llama's subword-transfer aggregate (58.6/59.3), Gemma3 about 97.2% (69.2/71.2), and ZeTT+CPT about 97.4% (74.9/76.9). citeturn7view0turn7view2turn7view3 |
| **Byte/chunk agreement** | ALM-style aligned raw-byte chunks: compare source vs transferred `log p(chunk|prefix)` in nats/byte; report mean bias, MAE, Pearson/Spearman and worst decile. citeturn6view0turn6view1 | **HYPOTHESIS:** correlation ≥0.98 and no systematic length/frequency bucket showing >2× the global BPB loss. Diagnostic thresholds, not literature standards. |
| **Overlap mass before transfer** | For each original-Qwen context, sum probability of source token IDs whose decoded byte strings are valid target-8K exact matches. | **HYPOTHESIS:** median ≥0.95 and p10 ≥0.85. This is much more informative than “95.3% of token strings overlap.” |
| **Calibration** | Cloze/MC Brier score, NLL and ECE from normalized answer probabilities. | **HYPOTHESIS:** ECE increase ≤0.01 absolute and Brier degradation ≤2%. |
| **KD usability** | On the transferred 8K teacher, measure cumulative teacher mass captured by top-16/32/64. | **HYPOTHESIS:** choose the smallest `k` with ≥95% median and ≥90% p10 mass; retain a tail bucket rather than silently renormalizing away the remainder. |

**REPORTED —** The thresholds are intentionally stricter than byte-transfer results and close to published subword-transfer retention because Tensor64 is English→English and already has 95.3% string overlap. ALM's published training budget was only about 0.655B tokens in its main transfer experiments, and the authors explicitly identify larger training regimes as an open question. citeturn6view4turn7view2

**ANALYTIC — GPU-hours.** For planning, approximate an ALM self-transfer step as teacher forward ≈2NT FLOPs plus student training ≈6NT, or ≈8NT. At an explicitly assumed **35–55 effective TFLOP/s** on the 4090, not peak spec, 200M transfer tokens give:

| Language backbone | ALM 200M | ALM 600M | Plain CPT 200M | 24-GB transfer |
|---|---:|---:|---:|---|
| Qwen3.5 0.8B | **6.5–10 h** | 19–30 h | 4.8–7.6 h | **H:** easy |
| Qwen3.5 2B | **16–25 h** | 49–76 h | 12–19 h | **H:** recommended; LoRA + checkpointing |
| SmolLM3 / Granite ~3B | 24–38 h | 73–114 h | 18–29 h | **H:** feasible but tighter |
| Ministral 3.4B LM | 28–43 h | 82–130 h | 21–32 h | **H:** tight; vision wrapper adds overhead |
| Qwen3.5 4B | **32–51 h** | 97–152 h | 24–38 h | **H:** dual GPU/Mac preferred |
| OLMo3 7B | 57–89 h | 170–267 h | 42–67 h | **H:** not one 24-GB GPU |

**ANALYTIC —** Those are **4090-equivalent planning hours, not measured throughput**. A 50M-token feasibility run is one quarter of the 200M column; for Qwen2B that is roughly **4–6 GPU-hours**. Actual DeltaNet kernel efficiency must replace this estimate after the first microbenchmark. ALM's own subword experiments used 32 TPU-v4 devices and took roughly 5–10 hours; its byte runs were roughly 12–24 hours, which also argues against pretending desktop throughput can be inferred directly from the paper. citeturn6view4

**Q4 — KD pilot after the teacher passes**

**HYPOTHESIS —** Use **offline teacher-forced logits first**. Once the teacher itself speaks Tensor64 8K, there is no cross-tokenizer problem left in student KD: every teacher and student logit has exactly the same semantic index. This is the whole payoff of transferring the teacher before distillation.

**ANALYTIC —** Store each top-k entry as `uint16 id + fp16 logit = 4 bytes`, plus roughly four bytes/position for log-normalizer or residual-tail information. A **1B-token cache** costs approximately **68 GB at k=16, 132 GB at k=32, or 260 GB at k=64**. Even the k=64 version is comfortable relative to the stated 4.4-TB free disk. A full 8192-way FP16 cache would instead be about **16.4 TB per billion positions**, so full offline logits are a nonstarter.

**HYPOTHESIS —** First cache 250M tokens to choose `k` and temperature (≈17/33/65 GB for k=16/32/64). Once k is fixed, build a 1B-token cache so the controlled student experiment matches the project's existing 1B-token comparison scale.

**HYPOTHESIS —** The primary KD objective should initially remain boring:

\[
L=(1-\lambda)L_{\rm CE}+\lambda T^2D_{\rm KL}(p_T^{(T)}\|p_S^{(T)})
\]

with `T=1` first, a retained “other” tail bucket, and **λ=0.5** as the primary arm. A second experimental arm can anneal λ from 0.75→0.25. Avoid a large hyperparameter matrix until ordinary same-vocabulary KD proves useful.

**HYPOTHESIS —** Run identical 1B-token arms: **CE-only control**, **fixed-λ KD**, and **annealed-KD**. Keep student initialization, raw examples/order, optimizer schedule, QAT regime, token budget and eval checkpoints identical. Report both student GPU-hours and teacher preprocessing GPU-hours; do not hide teacher compute inside “free offline logits.”

**REPORTED —** “Online logits” on the same ground-truth batches are still teacher-forced distillation, merely computed live. The genuinely different 2026 development is **on-policy distillation on student-generated trajectories**. Cross-family OPD, SimCT and later event-completion approaches now solve heterogeneous-tokenizer supervision, but they introduce substantially more machinery than is needed after the teacher has been converted to 8K. citeturn21view3turn20academia24turn20academia25

**REPORTED —** An especially relevant October 2026 result cuts against overengineering this: a fresh cross-tokenizer OPD study reports that, on its tested pairs, strict shared-token positions already retained nearly all teacher/student mass and **student-selected top-16 supervision performed comparably to full shared-vocabulary OPD**, while extra span supervision could hurt. It is new preprint evidence rather than settled law, but directionally it strengthens the case for making the tokenizer identical first and then using compact top-k KD. citeturn21view5

**Q5 — 8K vs 12K vs 16K**

**ANALYTIC —** From the measured 34.4 ms 8192×512 Tensor64 output head and the stated approximately linear scaling:

| Student vocab | Head time | Δ vs 8K | INT4 512-wide head | Head weight count | 128-token raw-text coverage |
|---|---:|---:|---:|---:|---:|
| **8,192** | **34.4 ms** | — | **2 MiB** | 4.19M | **495 B measured-average proxy** (`128×3.87`) |
| **12,288** | **51.6 ms** | +17.2 ms | 3 MiB | 6.29M | **≈524 B** scaling-law proxy |
| **16,384** | **68.8 ms** | +34.4 ms | 4 MiB | 8.39M | **≈544 B** scaling-law proxy |

**ANALYTIC —** At the target 1.0–1.5 tok/s, 12K consumes an additional **1.7–2.6% of the entire decode-time budget** and 16K an additional **3.4–5.2%**, solely in the output head. The storage arithmetic assumes one INT4 output matrix; tying does not remove the output GEMV.

**ANALYTIC —** The context estimates use the vocabulary-scaling paper's empirical BPE compression fit \(f(V)=0.0064\log^2V-0.1581\log V+1.2047\), which was fit over vocabularies from 1K to 1024K. Relative to 8K, it predicts about **5.7% more bytes/token at 12K** and **9.7% at 16K**. These numbers are only a prior: the actual Tensor64 tokenizer builds must be measured on FineWeb-Edu/G1. citeturn17view1

**REPORTED —** Bigger English vocabularies are not automatically better in the relevant regime. One controlled study trained 1T-token models and found English average scores of **47.8 at 5K, 47.5 at 10K, 48.6 at 50K**; its broad trend favored larger vocabularies, but there was no magic improvement between 5K and 10K. citeturn17view3 More importantly for Tensor64's tiny backbone, the Over-Tokenized Transformer study reports that larger output vocabularies can **hurt smaller underfit models**, even while richer input representations help. citeturn17view2

**HYPOTHESIS —** Build 12K and 16K as **supersets**, not independent tokenizers: preserve normalization/pretokenization, all special IDs and the first 8192 token→byte mappings. For BPE, freeze existing token IDs/merge ordering and append new merges; for another tokenizer family, preserve canonical 8K token byte strings/IDs while allowing the larger model to choose new segmentation. This lets checkpoints, exact-copy mapping and diagnostics remain comparable.

**HYPOTHESIS —** Compare vocabularies at **fixed raw bytes/FLOPs as well as fixed tokens**. Fixed-token training unfairly gives the larger tokenizer more source text because it compresses more aggressively. Primary score: held-out BPB; secondaries: BLiMP/cloze, actual bytes/token, 128-token byte coverage, training throughput, output-head time, and Engram statistics.

**ANALYTIC/HYPOTHESIS —** N-gram memory is a second reason not to jump to 16K. In a uniform upper-bound thought experiment, increasing V from 8K→12K grows the nominal 3-gram state space by \(1.5^3=3.375×\), and 8K→16K by \(2^3=8×\), while the compression proxy reduces token positions only about 5% and 9%. Natural language is vastly non-uniform, so those are **not** predictions of actual table occupancy; they explain why the experiment should count distinct 2/3/4/5-grams, singleton fraction, hash collisions and hits per occupied Engram slot on the same corpus bytes.

**HYPOTHESIS —** **Transfer the teacher to 8K now.** Treat **12K as the serious challenger** and 16K as a boundary experiment. Do not pay for three teacher transfers. First run cheap matched student/tokenizer experiments; only if 12K clearly and reproducibly improves BPB/downstream scores enough to justify +17.2 ms/token should it displace 8K. Current evidence and the N64's measured head bottleneck make **8K the prior winner**.

## Ranked recommendations

| Rank | Teacher and method | Open code / data | Compute and hardware | Control and acceptance |
|---|---|---|---|---|
| **A** | **HYPOTHESIS:** Qwen3.5-2B-Base → 8K; exact subset-copy + existing FVT → ALM LoRA/self-distillation; train 8K embedding/head explicitly. | **REPORTED:** `tokenkit` implements ALM and FVT/ZeTT; Apache-2.0; no formal GitHub Releases; repository last pushed 2025-07-06. citeturn21view1 fileciteturn1file0L1-L12 fileciteturn2file0L1-L12 Use G1 natural text. | **ANALYTIC:** 50M ≈4–6 h; 200M **16–25 h**; 600M 49–76 4090-equivalent hours. Single 4090 first. | CE-CPT from same initialization. Pass teacher gates above; then require KD student to beat CE control in BPB with paired CI excluding zero and no BLiMP/cloze regression. |
| **B** | **HYPOTHESIS:** Qwen3.5-4B-Base → 8K, same recipe, only after A succeeds. | Same Apache-2.0 `tokenkit` path; Qwen model Apache-2.0. citeturn19search1turn21view1 | **ANALYTIC:** 200M **32–51 h**; 600M 97–152. Use 4090+3090 or large-memory Mac; first benchmark DeltaNet kernels. | Same control; proceed only if original 4B teacher materially beats original 2B on project BPB/evals and its transferred copy passes the same retention gate. |
| **C** | **HYPOTHESIS:** SmolLM3-3B-Base → 8K via FVT/subset mapping + ALM as the conventional-transformer family control. | **REPORTED:** Apache-2.0/open training artifacts. citeturn21view9turn12view1 | **ANALYTIC:** 200M ≈24–38 h; 600M ≈73–114 h. 24 GB with LoRA/checkpointing or dual GPU. | Compare original teacher BPB first; do not transfer it merely for diversity if Qwen2B is already clearly stronger. |
| **D** | **HYPOTHESIS:** OLMo3-7B → 8K only as an independent high-ceiling validation. | **REPORTED:** Apache-2.0, open checkpoints/recipes/eval infrastructure; OLMo lineage has the strongest published radical-tokenizer proof via Bolmo. citeturn22search0turn22search1 | **ANALYTIC:** 200M ≈57–89 h; 600M ≈170–267 h. Large-memory Mac or distributed GPUs. | Only worth running if the 2B/4B result leaves genuine uncertainty about teacher quality rather than transfer feasibility. |

**HYPOTHESIS —** Ministral-3-3B and Granite-4.1-3B remain good reserve candidates, but running every plausible 3B teacher is lower value than proving Qwen2B, establishing the 4B ceiling, and spending the saved compute on the student KD control.

## What not to build

**HYPOTHESIS — Do not train a teacher from scratch.** The project's teacher need is probability supervision, not architectural identity with the N64 student. Published tokenizer transfer already preserves roughly 97–99% of aggregate capability in favorable subword settings, so recreating billions of parameters from scratch is attacking the wrong bottleneck. citeturn7view0turn7view2turn7view3

**HYPOTHESIS — Do not train a ZeTT hypernetwork for this one tokenizer.** ZeTT is compelling research, but current `tokenkit` explicitly has FVT support while hypernetwork training is still marked as in development; ALM's authors also call direct self-distillation the efficient choice for a single target tokenizer. citeturn21view1turn7view1

**HYPOTHESIS — Do not byteify the teacher.** Bolmo is excellent proof that pretrained knowledge can survive an even more violent representation change, not a recipe Tensor64 should copy. Bolmo's two-stage conversion used about 9.8B source tokens with the global model frozen followed by about 39.3B more in full-model training; Tensor64 already has a usable 8K vocabulary and a 95.3%-overlap shortcut. citeturn5view2

**HYPOTHESIS — Do not transfer teachers separately to 8K/12K/16K before selecting the student tokenizer.** Build/evaluate compatible tokenizer supersets cheaply first. Every avoided 4B ALM run saves tens to more than a hundred 4090-equivalent hours.

**HYPOTHESIS — Do not begin the KD program with 2026 cross-tokenizer OPD machinery.** ALM/SimCT/ESCD are valuable evidence, but once the teacher is 8K, ordinary same-vocabulary KL is simpler, denser, easier to cache and easier to audit. Recent evidence even warns that adding imperfect span supervision can conflict with reliable shared-position gradients. citeturn20academia24turn20academia25turn21view5

## What changed in 2025–2026, and the remaining questions

**REPORTED —** The core change since the older WECHSEL/FOCUS era is that tokenizer replacement is no longer just an embedding-initialization problem. **ALM (2025)** directly matches sequence/chunk likelihoods across incompatible tokenizations and demonstrated pure cross-tokenizer self-distillation; **Bolmo (2025/26)** showed that even byte conversion can preserve most capability; and **2026 work moved cross-tokenizer KD on-policy**, including adaptive chunk alignment, SimCT and event-completion supervision. citeturn20search4turn22search1turn21view3turn20academia24turn20academia25

**REPORTED —** The newest result is also a useful correction to the “maximize alignment everywhere” instinct: the October 2026 reliability study finds that compact, high-confidence strict-position supervision can beat broader but conflicting alignment supervision. That result is only days old and should be treated as provisional, but it supports this project's simpler objective: **make the teacher natively 8K first**. citeturn21view5

**HYPOTHESIS —** The five unresolved empirical questions are now narrow and answerable: whether Qwen3.5-2B-Base actually beats Smol/Granite/Ministral on the project's English distribution; how much Qwen probability mass—not just vocabulary strings—falls in the exact 8K overlap; whether 200M ALM tokens already reach the retention plateau or 600M is needed; whether an 11M student gets measurable benefit from dense teacher probabilities despite its demonstrated capacity ceiling; and whether a 12K tokenizer buys enough BPB/context to overcome its N64-head and Engram costs.

**HYPOTHESIS —** The decisive sequence is therefore: **prove 2B→8K at 50M, extend to 200M, run the teacher-retention gate, run the fixed-budget KD control, and independently test 8K/12K/16K on students.** Escalate to 4B only when either the original 4B teacher or the 2B-distilled student results show that extra teacher capacity is worth paying for.

## Source table and search log

| Primary source | Version/date; license where relevant | Material read / locator |
|---|---|---|
| ALM / Universal Cross-Tokenizer Distillation citeturn20search4turn7view0 | v4, 2025-10-24 | §3 aligned chunks/debiasing; Table 1 tokenizer self-transfer; large→small section; efficiency/limitations |
| Zero-Shot Tokenizer Transfer citeturn5view1turn7view3turn7view4 | v2, 2025-10-28 | Hypernetwork/FVT method; Mistral Table 2; word-level ablation |
| Bolmo: Byteifying the Next Generation citeturn22search1turn5view2 | v2, 2026 | Two-stage conversion; training budget; 1B/7B task tables |
| `tokenkit` official repository citeturn21view1 | main; Apache-2.0; no formal Releases fileciteturn1file0L1-L12 fileciteturn2file0L1-L12 | README lines 297–310: ALM, DSKD, ULD, MinED, FVT/ZeTT; repo metadata |
| WECHSEL citeturn21view2 | NAACL 2022 | Abstract/method; embedding replacement; reported ≤64× training-effort result |
| FOCUS citeturn16view3turn16view4 | EMNLP 2023; code MIT | Method/overlap anchors; official repository/license |
| Large Vocabulary Size Improves LLMs citeturn17view3 | 2024/2025 revision | Tables 1–6: vocab sizes, token counts, English/Japanese results |
| Scaling Laws with Vocabulary citeturn17view1 | v3, 2024-11 | Eq. 3 compression fit; Eq. 5 compute model; BPC discussion |
| Over-Tokenized Transformer citeturn17view2 | v1, 2025-01 | §3: large input vs output vocabulary behavior for small models |
| Distilling Token-Trained Models into Byte-Level Models citeturn21view6 | 2026-02 | Conversion/distillation architecture and byte routing |
| Breaking the Tokenizer Barrier / cross-family OPD citeturn21view3 | 2026-06 | Cross-tokenizer on-policy alignment/objective and baselines |
| SimCT citeturn20academia24 | 2026-05 | Multi-token continuation supervision for OPD |
| Event-Set Completion Distillation citeturn20academia25turn21view4 | 2026-09 | Byte-compatible completion sets; coverage analysis |
| Cross-tokenizer OPD reliability study citeturn21view5 | 2026-10 | Strict alignment, top-16 result, conflicting span gradients |
| Projection-Guided Cross-Tokenizer KD citeturn20search10 | 2026-05 | Logit-distribution transfer framing and limitations of prior mappings |
| Qwen official release repository citeturn21view8 | checked 2026-10-20 | 2025–26 release timeline; current Qwen3.5/3.6/3.8 sizes |
| Qwen3.5-0.8B/Base card/config citeturn2view0turn18search2 | 2026-03; Apache-2.0 | Architecture, vocabulary, context, intended use |
| Qwen3.5-2B-Base card/config citeturn2view1 | 2026-03; Apache-2.0 | Architecture, vocabulary, dimensions |
| Qwen3.5-4B-Base card/config citeturn19search0turn19search2 | 2026-03; Apache-2.0 | Architecture/tool support/config |
| SmolLM3-3B-Base citeturn21view9turn12view0 | 2025; Apache-2.0 | Training description and base benchmark table |
| Granite-4.1-3B-Base citeturn21view10 | 2026-04; Apache-2.0 | Model card, architecture and reported evaluations |
| Granite-4.0-H-Tiny-Base citeturn21view11 | 2025; Apache-2.0 | Mamba-2/attention/MoE architecture and benchmarks |
| OLMo-3-1025-7B citeturn22search0turn21view12 | 2025-10 checkpoint; Apache-2.0 | Model card/evaluation suite; config lines 193–226 |
| Ministral-3-3B-Base-2512 citeturn17view0turn16view5 | 2025-12/2026 publication; Apache-2.0 | Base benchmark table; LM/vision sizes; runtime/tool requirements |
| Ministral-3-8B-Base-2512 citeturn16view6 | 2025-12/2026 publication; Apache-2.0 | 8B base benchmark table, BF16 24-GB inference claim |
| Compositional Tokenization for Efficient LMs citeturn15search7 | 2026-10 | Contemporary tokenizer compression/context discussion |

**ANALYTIC — Search log.** The research pass used **at least 35 explicit search-query strings**, screened **more than 100 returned results**, opened/read **more than 25 distinct primary-source papers, repositories, model cards or configs**, and cited **26 primary sources** above. PDFs were avoided where an HTML/full-text primary version was available; key papers were read at method/results/ablation level rather than from abstracts alone.

**ANALYTIC — Query families run, including exact or near-exact variants:** `Qwen3.5 0.8B 2B 4B Base config vocab`; `Qwen3.5 small models March 2026 official`; `Qwen3.8 small model release`; `Qwen3.5 Gated DeltaNet`; `SmolLM3-3B-Base config vocab`; `Granite 4.1 3B base MMLU vocab`; `Granite 4.0 H Tiny Mamba2`; `OLMo-3-1025-7B benchmarks/config`; `Ministral-3-3B-Base-2512`; `Ministral-3-8B-Base-2512`; `Zero-Shot Tokenizer Transfer ZeTT`; `tokenkit ZeTT FVT`; `Approximate Likelihood Matching cross tokenizer`; `FOCUS embedding initialization`; `WECHSEL tokenizer replacement`; `Bolmo Byteifying`; `Distilling Token-Trained Models into Byte-Level Models`; `cross-tokenizer distillation 2026`; `on-policy distillation across model families`; `SimCT cross-tokenizer`; `event completion cross-tokenizer`; `cross-tokenizer supervision reliability`; `Projection-Guided Cross-Tokenizer KD`; `large vocabulary size improves language models`; `scaling laws with vocabulary`; `small vocabulary language model performance`; `Over-Tokenized Transformer`; `tokenizer vocabulary 8K 16K performance`; and late-2026 tokenizer/byte-model work.