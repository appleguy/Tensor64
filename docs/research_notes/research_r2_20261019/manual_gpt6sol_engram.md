# R2-ENGRAM: Learning Hashed N‑Gram Memory and Teacher-Tokenizer Choices for an N64-Sized LM

## Executive verdict

**ANALYTIC.** **Keep the 8,192-token student vocabulary.** The N64 output head makes this unusually clear. Assuming the measured 34.4 ms for an \(8192\times512\) INT4 head scales linearly with vocabulary, a 12K head costs **51.6 ms**, 16K costs **68.8 ms**, and Qwen3.5's 248,320-way head would cost about **1.043 s/token** by itself. The tied INT4 matrix grows from **2 MiB at 8K** to **3 MiB at 12K**, **4 MiB at 16K**, and **60.625 MiB at 248,320**. At the project's current 1.0–1.5 tok/s total latency, Qwen's full vocabulary would push throughput to roughly **0.50–0.60 tok/s before any additional memory-pressure penalty**. The teacher tokenizer is therefore a good *teacher-side representation* and a terrible N64 output interface.

**HYPOTHESIS.** The highest-return path is instead: **keep the 8K output vocabulary; transfer a strong teacher onto it; distill normally; and spend the saved storage/compute budget on increasingly good input-side conditional memory.** This lines up strikingly well with the 2025–2026 literature: SCONE scales input n-gram capacity while leaving the output vocabulary unchanged; DeepSeek Engram makes deterministic hashed lookup contextual and prefetchable; Memory Grafting and COUNT show that memories need not start as random parameters; FactorEngram compresses memory values; and recent work gets n-gram tables down to roughly two bits per parameter. citeturn22search1turn22search0turn22search2turn22search3

**REPORTED.** There is **no published evidence I found directly demonstrating an 8K target tokenizer transfer of a modern 0.5–4B LM**, so the last mile remains an experiment. The closest strong evidence is ALM cross-tokenizer distillation, ZeTT's transfer to substantially different tokenizers, FVT/FOCUS/WECHSEL initialization, and newer 2026 cross-tokenizer KD methods. ALM is especially relevant because it is designed for teachers and students with different tokenizations rather than merely initializing embeddings. citeturn21view9turn21view10turn2view5turn2view7

## Answers to the research questions

**1. Learning hashed n-gram / memory tables better**

**REPORTED.** SCONE's important result is not merely “bigger embeddings help.” It avoids the brutal sparse-learning problem of directly training millions of rare n-gram rows: a separate contextualized n-gram model shares statistical strength during training, after which frequent n-gram embeddings are materialized for inference. Increasing its cache from 512K toward 100M entries continued improving perplexity; n-gram order gains largely saturated after order four, and a 1B backbone augmented with sufficiently scaled SCONE approached or beat a 1.9B dense model at roughly half the inference accelerator compute. SCONE explicitly keeps this table off accelerator. citeturn22search1turn20view0turn20view1

**REPORTED.** DeepSeek Engram modernizes the direct-table alternative with several details worth stealing almost verbatim: normalized token sequences, **multiple independent hash heads**, prime-sized tables, hashed suffix n-grams, and a **context-dependent sigmoid gate** that lets the network suppress collisions or inappropriate lexical senses. Its addresses depend only on token IDs, not a learned nearest-neighbor query, so the table read can begin before the downstream representation is available. The paper's scaling experiments show continued benefit from larger memories and, at much larger model scale, an optimum allocating roughly 20–25% of parameters to conditional memory under its tested iso-budget setting. Its Engram rows use **5× the backbone learning rate and no weight decay**. citeturn22search0turn5view2turn5view5

**REPORTED.** The “large LR for sparse values” pattern predates Engram. Product-Key Memory used about **4×** the main learning rate for memory values, while another large-memory implementation used PyTorch sparse embeddings/SparseAdam and a **10×** sparse-value LR. PKM also found memory utilization mattered enormously: mechanisms that spread accesses across the table materially improved perplexity. citeturn14view3turn14view4

**HYPOTHESIS.** For Tensor64, the cheap first sweep is therefore **table LR = 2×/5×/10× dense LR, zero weight decay on table rows, 2–4 independent hashes, and a tiny context gate**, holding total table bytes fixed. This is perhaps a dozen lines around the existing custom PyTorch Engram rather than a new architecture. Track bucket access entropy, fraction of never/rarely updated rows, hot-bucket collision rate, and gradient/update norm separately from the dense backbone.

**REPORTED.** There is now unusually direct evidence that random initialization is not necessary. COUNT computes an n-gram representation from corpus next-token counts by weighting the model's **own unembedding vectors**; its 1B experiments report validation-loss gains comparable to increasing baseline compute by 57%, while keeping the large count store on host memory. Memory Grafting goes further: it runs a pretrained “grafting model” offline on frequent n-grams, stores its hidden representations, retrieves them through longest-suffix matching, and uses hashed Engram as fallback; at 2.8B scale its reported average was **53.86 versus 52.43 for vanilla Engram and 51.95 for MoE**. citeturn22search3turn22search2

**HYPOTHESIS.** Those two ideas suggest an especially cheap N64-specific initializer:

\[
m(g)=P\left[\sum_y p(y\mid g)\,E_{\text{out}}(y)\right]
\]

for frequent exact n-grams \(g\), with \(P\) mapping into the Engram dimension. For a hashed bucket, initialize by a frequency-weighted mixture of its member n-grams. A second arm replaces or blends this with projected Qwen3.5 hidden states / transferred-teacher distributions for hot n-grams. Then fine-tune normally. That tests whether much of the current Engram advantage can be obtained **earlier and with fewer table updates** rather than demanding billions of sparse SGD opportunities.

**REPORTED.** FactorEngram, released in September 2026, attacks table width instead of row count: the lookup stores coefficients over a shared basis rather than a full dense vector, with contextual gating of basis components. Its published experiments are at 340M/1B scale, so transfer to an 11M backbone is unproven. citeturn21view8turn21view28

**ANALYTIC.** This is almost comically attractive for N64 storage. In 64 MiB:

| Memory representation | Bytes/row | Theoretical rows |
|---|---:|---:|
| d512 INT4 | 256 | 262,144 |
| d128 INT4 | 64 | 1,048,576 |
| rank-32 INT4 coefficients | 16 | 4,194,304 |
| d512 INT2 | 128 | 524,288 |

These omit indexing, gains, hash metadata and any shared basis. A rank-32 basis reconstruction costs only \(512\times32=16,384\) MACs versus \(8192\times512=4,194,304\) MACs in the output head; at identical GEMV efficiency that is about **0.13 ms**, although that last conversion is only an upper-level latency approximation.

**REPORTED.** Post-training two-bit n-gram-memory compression is now demonstrated as well: the October 2026 “N-Gram Memories at Two Bits” paper compresses large learned n-gram tables to about two bits/parameter using a code plus shared decoding structure, with very small aggregate benchmark loss in its tested models. It also finds highly skewed access frequencies but warns that naïve frequency-based mixed precision does not reliably improve aggregate quality. citeturn15view1turn15view5

**HYPOTHESIS.** For this project, **INT4 QAT remains the right baseline**. Two-bit coding is a second-stage storage experiment only after its N64 decode cost is measured. Likewise, there is no defensible universal table-to-backbone ratio at 11M parameters: sweep physical tiers—say 16, 32, 64 MiB cart and progressively larger SD-backed stores—and fit the empirical NLL-versus-bytes curve. DeepSeek's 20–25% result should not be extrapolated downward by faith.

**2. Large memory on slow storage**

**REPORTED.** Off-accelerator tables are no longer hypothetical. SCONE explicitly benchmarks CPU/SSD-resident lookup; its LMDB representation becomes very large—tens to hundreds of GB as the cache reaches 10M–1B n-grams—but reported single-example lookup latency remained millisecond-scale. DeepSeek Engram demonstrates host-memory deployment of very large tables and reports only low-single-digit throughput loss at its server scale because deterministic addresses permit prefetch. TF-Engram explicitly treats a GPU→DRAM→SSD hierarchy and adds predictive prefetch plus data layout to mitigate SSD random latency. CXL-Engram similarly demonstrates memory pooling outside accelerator HBM. citeturn20view1turn22search0turn21view26turn21view6

**ANALYTIC.** Tensor64's storage ratios are actually friendly because generation itself is slow. A d512 INT4 row is 256 B. At the measured **14.76 MB/s** cartridge bandwidth, fetching 4, 8 or 16 rows consumes only about **0.07, 0.14 or 0.28 ms of raw transfer time**. On SD, if every lookup really incurs the measured **0.9 ms random-read latency serially**, 4/8/16 independent reads cost **3.6/7.2/14.4 ms**, merely ~0.4–2.2% of a 667–1000 ms generation budget.

**ANALYTIC.** More importantly, an n-gram ending at newly sampled token \(x_t\) has its address known immediately after \(x_t\) is selected. Its memory for the computation of \(x_{t+1}\) can therefore be requested while other work is happening. A **contextual gate may wait for hidden state; the memory address does not**. Product-key/nearest-neighbor memories lose this property because the key search depends on a computed query.

**HYPOTHESIS.** The physical design to test is therefore: **flat fixed-width arrays, no LMDB/string keys on console; hot rows in 64 MiB cart SDRAM; cold rows on SD; a tiny RDRAM cache; sorted/coalesced requests; and prefetch immediately after token selection.** The key unknown is not average bandwidth but SummerCart's achievable asynchronous overlap, read granularity, and p99 latency under 4–16 outstanding/noncontiguous reads. That needs a physical-N64 microbenchmark before choosing the SD table topology.

**3. Transfer the teacher onto OUR 8K tokenizer**

**REPORTED.** The project's current **FVT initialization + ALM transfer** is well aligned with the literature. FVT initializes a target token by composing source embeddings corresponding to its source-token decomposition. FOCUS and WECHSEL use shared/anchor vocabulary and auxiliary semantic spaces, primarily motivated by multilingual transfer. ZeTT learns a hypernetwork capable of generating embeddings for unseen tokenizers and substantially outperformed simpler zero-shot transfer in its experiments; for Mistral→GPT-2-tokenizer transfer, its reported zero-shot average was close to the original model and clearly above FOCUS. citeturn21view11turn2view5turn2view7turn20view2turn20view3

**REPORTED.** ALM is more directly on target because it transfers **model behavior across different token boundaries** rather than treating the problem as embedding initialization alone. Its experiments transfer Gemma/Llama-family behavior onto another tokenizer and outperform ordinary supervised fine-tuning and simpler alignment baselines; its published training recipe uses LoRA and 20,000 steps at batch 64 × sequence 512. Its reported transfer overhead is modest relative to ordinary fine-tuning. citeturn21view9turn21view30

**ANALYTIC.** That recipe corresponds to at most **655.36M token positions**. On your project measurement that **95.3% of the 8,192 target token strings already occur exactly in Qwen3.5's vocabulary**, about **7,807 rows are exact-string candidates and only ~385 require synthesis**. That makes *embedding initialization* unusually easy. It does **not** eliminate the harder segmentation-distribution mismatch: Qwen may normally express the same raw text using a very different sequence of much larger-vocabulary tokens.

**REPORTED.** Newer 2025–2026 alternatives include sequence-aware optimal-transport alignment, byte-level distillation interfaces, DWA-KD and ACTD. Their existence makes a fallback path credible, but none supplies a compelling reason to abandon an ALM implementation that is already underway. One 2026 comparison explicitly notes that some contextual matching approaches become operationally unattractive because CPU-side sequence/string alignment is expensive. citeturn21view12turn21view13turn21view14turn21view15

**HYPOTHESIS.** Use **Qwen3.5-2B-Base as the default teacher**, with 0.8B as the cheap floor and 4B as the quality ceiling, then pick by *teacher raw-text BPB after 8K transfer*, not by leaderboard reputation. The official Qwen3.5-2B model specification lists a **248,320-entry token embedding/output vocabulary**. The official Qwen3.8 releases surfaced in this research did not include a 0.5–4B model; the smallest Qwen3.8 entry found was 27B, so it is outside the requested teacher envelope. citeturn21view24turn21view25

**ANALYTIC / HYPOTHESIS.** Raw BF16 weights are only about **1.6/4/8 GB** for nominal 0.8/2/4B models, so parameter-efficient tokenizer transfer is comfortably plausible on a 24 GB GPU even though full-optimizer training need not be. As planning—not published benchmark—budget roughly **3–6 / 6–12 / 12–24 RTX-4090 GPU-hours** for an ALM-scale ~650M-position transfer of 0.8/2/4B, and begin with a 50M-position pilot. Actual Qwen3.5 throughput from the existing harness should replace these estimates before a full run.

**4. Change OUR tokenizer instead?**

**ANALYTIC.** No, not to the teacher vocabulary. A modest 12K/16K experiment remains conceivable, but the break-even is tight:

| Vocab | Head latency | INT4 tied matrix | Extra latency | Minimum B/token needed to offset latency* |
|---:|---:|---:|---:|---:|
| 8,192 | 34.4 ms | 2 MiB | — | 3.87 baseline |
| 12,288 | 51.6 ms | 3 MiB | 17.2 ms | **3.94–3.97** |
| 16,384 | 68.8 ms | 4 MiB | 34.4 ms | **4.00–4.07** |
| 248,320 | ~1,042.8 ms | 60.625 MiB | ~1,008 ms | **~7.77–9.72** |

\*At baseline total latency 1000–667 ms/token, holding all other work fixed.

The 12K tokenizer must improve the current 3.87 B/token by roughly **1.7–2.6%**, and 16K by **3.4–5.2%**, merely to break even on byte throughput; neither calculation prices the reduced RDRAM available to everything else.

**REPORTED.** Recent tokenizer papers do demonstrate meaningful token-efficiency improvements, but not the specific proposition “doubling an already tuned English 8K vocabulary to 16K yields >5% fewer tokens.” Length-MAX reports sizeable reductions at matched vocabulary sizes through a different tokenizer construction, while 2026 very-large-vocabulary work obtains much larger compression only in radically different vocabulary regimes. Those papers justify *measuring candidate tokenizers*, not assuming the break-even threshold is met. citeturn21view17turn21view18

**REPORTED / HYPOTHESIS.** Over-Tokenized Transformer is the more relevant architectural lesson: **input-side lexical capacity can be enlarged without enlarging the expensive output vocabulary.** For N64 that is exactly what Engram is already doing. Factorized/adaptive output heads could weaken the linear-vocabulary penalty, but they would alter sampling, quantization and console kernels; they are worth revisiting only if a 12K/16K tokenizer first demonstrates a substantial raw-text compression advantage. citeturn21view16

## Ranked recommendations

| Rank | Type | Method | Open code / data / compute | Control and acceptance test |
|---:|---|---|---|---|
| **1** | **HYPOTHESIS** | **Improve the existing Engram learner:** 2–4 hashes, tiny context gate, table LR 2×/5×/10×, no table WD; sweep width vs row count. | DeepSeek Engram, Apache-2.0; repo created Jan 2026. fileciteturn1file0L2-L10 Start 1B-token G1 runs; expected trainer overhead small relative to existing Engram. | Current 78.5M Engram architecture. Advance if val-NLL improves **≥0.01**, paired BPB bootstrap favors treatment, no meaningful BLiMP/cloze loss, and utilization/collision metrics improve. |
| **2** | **HYPOTHESIS** | **Offline-initialize/distill memory:** COUNT-style next-token-statistics vectors for all hot n-grams; teacher-hidden/logit grafting for a smaller hot subset; hash fallback. | COUNT repo Apache-2.0, first published Oct 2026. fileciteturn4file0L2-L10 G1 counts on CPU; initially teacher-process 50–100M representative tokens. | Identically sized random table. Require faster early convergence **and** better final BPB/NLL; knowledge-cloze improvement is the key secondary signal. |
| **3** | **HYPOTHESIS** | **Finish the already-built Stage-0 path:** FVT → ALM teacher transfer onto 8K → ordinary same-token logit KD. Do not redesign it yet. | `tokenkit`, Apache-2.0. fileciteturn3file0L2-L10 Pilot Qwen3.5-2B at 50M positions; expand only if teacher BPB remains strong. | No-KD student plus transferred-teacher BPB. Require statistically clear student BPB/NLL gain and improved cloze; select 0.8/2/4B teacher by transferred BPB per GPU-hour. |
| **4** | **HYPOTHESIS** | **Storage-scaled Engram:** flat cart-hot/SD-cold table; compare d128 rows against rank-16/32 FactorEngram-like coefficients; INT4 first, two-bit later. | Engram code Apache-2.0; FactorEngram method from 2026. citeturn21view28 | Current cart-resident INT4 table. On real N64 require **≥1.0 tok/s**, p99 lookup comfortably below ~15 ms, quantization ΔNLL <0.01, and SD-expanded table measurably outperform same-size cart-only control. |

## What not to build

**ANALYTIC.** **Do not adopt Qwen's ~248K tokenizer/output head.** Its 60.625 MiB INT4 tied matrix alone nearly consumes the entire 64 MiB cartridge tier and exceeds usable RDRAM many times over; linearized head latency is ~1.043 s. Streaming that whole matrix once per token at 14.76 MB/s would itself take roughly **4.3 s**, so any design that cannot keep/restructure it is dead on arrival.

**HYPOTHESIS.** **Do not make Product-Key Memory / learned nearest-neighbor memory the next experiment.** PKM is a legitimate capacity technique and scaled well in conventional hardware, but the query-dependent search destroys Engram's strongest N64 property—knowing the address from past tokens early enough to prefetch—and adds a nearest-neighbor/search kernel. citeturn14view3

**HYPOTHESIS.** **Do not train a ZeTT hypernetwork from scratch for this one English tokenizer.** ZeTT is impressive precisely when arbitrary tokenizer support is needed; here 95.3% string overlap plus existing FVT/ALM machinery makes the additional infrastructure hard to justify. citeturn21view29

**HYPOTHESIS.** **Do not reproduce SCONE's LMDB/string-key serving layout or its full auxiliary generator first.** SCONE validates the idea, but its reported disk footprint shows how badly generic key-value-store overhead can dominate gigantic tables. Tensor64 wants fixed-width integer-addressed arrays. A tiny SCONE-like amortized n-gram encoder becomes interesting only if direct sparse training remains the bottleneck. citeturn20view1

## What changed in 2025–2026

**REPORTED.** The field moved rather dramatically in exactly Tensor64's direction. In 2025, SCONE and Over-Tokenized Transformer established that lexical/input capacity can scale independently of the output softmax, while ALM made cross-tokenizer behavioral transfer substantially more practical. citeturn22search1turn21view16turn21view9

**REPORTED.** In 2026, DeepSeek Engram supplied a clean conditional-memory primitive with deterministic addressing, collision-aware contextual gating and host-memory prefetch; Memory Grafting showed pretrained teachers can construct those memories offline; TF-Engram addressed SSD-tier memory; COUNT showed useful memory can be constructed from n-gram statistics rather than learned rows; FactorEngram attacked row width; and two-bit work attacked representation precision. citeturn22search0turn22search2turn21view26turn22search3turn21view28turn15view5

**HYPOTHESIS.** So the interesting question is no longer “does an n-gram hash table help a tiny LM?”—your own 1B-token result already answers that. It is now **how much semantic information can be packed into each fetched byte, and how much of that information can be learned offline instead of through sparse end-to-end SGD?** That is the research axis most likely to turn the existing 3.1695 Engram result into a materially stronger system.

## Open questions

**ANALYTIC.** The first gate is trivial and decisive: train candidate 12K and 16K tokenizers *without training LMs* and measure bytes/token on G1 validation. Reject 12K below roughly **3.94–3.97 B/token** and 16K below **4.00–4.07 B/token**; realistically demand additional margin for RDRAM and cache effects.

**HYPOTHESIS.** The central Engram experiment is a three-way decomposition: **more rows vs wider rows vs better initialization** at identical storage and approximately identical inference latency. That will tell you whether the current model is collision-limited, representational-width-limited, or sparse-optimization-limited.

**HYPOTHESIS.** Measure physical SummerCart I/O before designing the final SD layout: 1/4/8/16 random reads, clustered versus random offsets, multiple block sizes, p50/p95/p99, and overlap with RSP/CPU work. Published SSD systems establish feasibility but cannot substitute for this console-specific measurement. citeturn21view26

**REPORTED / OPEN.** Published tokenizer-transfer work does **not** settle how much capability a 248K-token modern teacher retains after contraction to an 8K English tokenizer. The project's transferred-teacher BPB harness is therefore unusually important: it should be treated as the go/no-go measurement before spending serious GPU time on student KD. citeturn21view9turn21view29

## Sources and search log

**REPORTED.** The source set below prioritizes papers, official model cards, and official code. “Read” denotes the substantive method/results areas inspected; for tabular PDF evidence such as SCONE and ZeTT, the relevant pages/tables were also visually inspected.

| Primary source | Version/date | Locator read | Code / license |
|---|---|---|---|
| SCONE, `https://arxiv.org/abs/2502.01637` citeturn22search1 | 2025, updated 2025 | §§3–4.3; Fig.4; Tables 1–2; appendix | `github.com/llmsresearch/scone`; MIT; last push 2026-02-02 fileciteturn2file0L2-L10 |
| DeepSeek Engram, `https://arxiv.org/abs/2601.07372` citeturn22search0 | v2, 2026-07-12 | hashing/gating, scaling, systems/host-memory sections and tables | `github.com/deepseek-ai/Engram`; Apache-2.0 fileciteturn1file0L2-L10 |
| Memory Layers at Scale, `https://arxiv.org/abs/2412.09764` citeturn14view2 | updated 2026-08 | §§3–4; Tables 1–2 | `facebookresearch/memory`; repository license NOASSERTION/custom fileciteturn5file0L2-L10 |
| Product-Key Memory, `https://arxiv.org/abs/1907.05242` citeturn14view3 | v2, 2019 | §4.3–4.5; utilization/size ablations | research code |
| Large-memory CNN, `https://arxiv.org/abs/2101.11685` citeturn14view4 | 2021 | optimizer/training section | sparse-embedding precedent |
| Byte Latent Transformer, `https://arxiv.org/abs/2412.09871` citeturn21view19 | 2024 | hashed n-gram input feature section | open paper/code |
| N-Gram Memories at Two Bits, `https://arxiv.org/abs/2610.21810` citeturn15view5 | 2026-10 | compression method; Tables 1, 13; access-frequency appendices | paper |
| TF-Engram, `https://arxiv.org/abs/2607.07388` citeturn21view26 | 2026-07-08 | SSD hierarchy, layout, predictive prefetch | paper |
| CXL-Engram, `https://arxiv.org/abs/2603.10087` citeturn21view6 | 2026-03-10 | memory-pooling architecture/evaluation | paper |
| Memory Grafting, `https://arxiv.org/abs/2605.20948` citeturn22search2 | 2026-05-20 | offline memory construction; results tables | paper |
| FactorEngram, `https://arxiv.org/abs/2609.35578` citeturn21view28 | 2026-09-28 | factorized memory method; Table 1 | paper |
| COUNT, `https://arxiv.org/abs/2610.20456` citeturn22search3 | 2026-10-14 | count construction, scaling, host-memory/domain results | `github.com/IanMagnusson/COUNT`; Apache-2.0 fileciteturn4file0L2-L10 |
| Over-Tokenized Transformer, `https://arxiv.org/abs/2501.16975` citeturn21view16 | 2025-01 | decoupled input/output vocabulary; scaling | paper/code |
| ALM, `https://arxiv.org/abs/2503.20083` citeturn21view9 | v4, 2025-10-24 | method; tokenizer-transfer experiments; training; Table 4 | `github.com/bminixhofer/tokenkit`; Apache-2.0 fileciteturn3file0L2-L10 |
| ZeTT, `https://arxiv.org/abs/2405.07883` citeturn21view29 | NeurIPS 2024 / updated 2025 | Tables 1, 2, 7; tokenizer hypernetwork method | paper/code |
| FVT, `https://arxiv.org/abs/2402.09977` citeturn21view11 | arXiv 2024 | initialization method/results | paper/code |
| FOCUS, `https://arxiv.org/abs/2305.14481` citeturn2view5 | 2023 | anchors/semantic initialization/results | paper/code |
| WECHSEL, `https://arxiv.org/abs/2112.06598` citeturn2view7 | ACL 2022 | cross-lingual vocabulary transfer method/results | paper/code |
| MultiLevelOT, `https://arxiv.org/abs/2412.14528` citeturn21view14 | v2, 2025-01 | token/sequence OT method and results | paper |
| DWA-KD, `https://arxiv.org/abs/2602.21669` citeturn21view12 | 2026-02 | tokenizer-mismatched KD; baseline/practicality discussion | paper |
| Byte-level-interface KD, `https://arxiv.org/abs/2604.07466` citeturn21view13 | v2, 2026-04 | byte alignment and tokenizer-transfer sections | paper |
| ACTD, `https://arxiv.org/abs/2608.29662` citeturn21view15 | 2026-08-30 | anchor cross-token distillation/results | paper |
| Efficient Tokenizer Adaptation, `https://arxiv.org/abs/2512.03989` citeturn20search4 | v2, 2026-03 | initialization comparisons | paper |
| Length-MAX Tokenizer, `https://arxiv.org/abs/2511.20849` citeturn21view17 | 2025-11 | efficiency experiments | paper |
| CNF-MCE Tokenization, `https://arxiv.org/abs/2610.01127` citeturn21view18 | 2026-10-01 | large-vocabulary efficiency/model results | paper |
| Qwen3.5 Base 0.8B / 2B / 4B official cards citeturn21view0turn21view1turn21view2 | checked 2026-10-20 | architecture, tokenizer/vocabulary, license/model metadata | Apache-2.0 model releases |
| Qwen3.8 official model listing citeturn21view25 | checked 2026-10-20 | available sizes / current release set | official Qwen listing |

**REPORTED — search log.** The retained research trace contains **30+ primary papers/model cards/repositories opened**, with **27 primary-source groups listed above** and **25+ contributing directly to conclusions**. Search-result screens exceeded 100 records across primary-source and discovery searches; the search interface does not expose a reliable deduplicated “sources searched” counter, so presenting a faux-exact unique count would be misleading.

Representative queries included: `SCONE scaling embedding f-gram`; `DeepSeek Engram optimizer host prefetch`; `conditional memory hashed n-gram collision`; `product key memory sparse optimizer learning rate`; `memory layers at scale`; `n-gram memory 2 bit quantization`; `TF-Engram SSD prefetch`; `CXL Engram`; `Memory Grafting conditional memory`; `FactorEngram`; `COUNT n-gram host memory`; `kNN-LM ngram statistics initialization`; `infini-gram language model`; `ZeTT tokenizer transfer`; `FOCUS WECHSEL FVT tokenizer transfer`; `ALM cross tokenizer distillation`; `cross-tokenizer KD 2026`; `byte-level distillation tokenizer`; `MultiLevelOT tokenizer`; `Qwen3.5 0.8B 2B 4B Base vocab`; `Qwen3.8 smallest model`; `tokenizer vocabulary size efficiency 2025 2026`; `over-tokenized transformer`; `adaptive softmax vocabulary`; and `SSD offloaded embedding table language model`.

**Bottom-line HYPOTHESIS.** The unusually good opportunity here is to treat the N64's slow compute and comparatively capacious external storage as an architectural feature, not merely a constraint: **8K output softmax + tiny dense recurrent backbone + millions of predictably addressed, aggressively compressed lexical-memory rows + a much larger teacher used only during offline construction/distillation.** The 2026 literature has, almost accidentally, assembled nearly every piece needed for that design.