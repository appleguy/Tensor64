# Hashed N-gram Conditional Memory at Tiny LM Scale

## Executive conclusion

The literature points to a pretty coherent answer here: **the useful scaling variable is not raw table size; it is table capacity *relative to exposure*, combined with aggressive sparse-value optimization and a well-conditioned retrieval/gating path**. DeepSeek Engram, Product-Key Memory (PKM), OverEncoding, SCONE, and Meta’s large memory layers all arrive at versions of that result from rather different architectures. citeturn4view1turn12view0turn16view4turn30search19turn25view0

That makes your present observations—**4× rows slightly hurting at 1B tokens, larger tables pushing the gate mean upward, and longer training making the larger table look better**—much more consistent with an **exposure/conditioning problem** than with “hashed memory stops working at this size.” OverEncoding explicitly reports that larger input memories have a slower start and need more training; on OLMo-1B its loss advantage grows from roughly **0.12 at 400B tokens to roughly 0.14 at 1T tokens**. SCONE provides an especially revealing direct-learning result: after **100M training tokens, 97.6% of rows in a 32,768-entry embedding had received more than 100 updates, versus only 7.3% at 2,097,152 entries**, and direct embedding scaling started to degrade beyond roughly **512K entries** in that experiment. DeepSeek likewise says its expanded Engram was not saturated after **262B tokens**: the training-loss gap was still widening. citeturn16view4turn17view5turn5view3

The single most actionable training result is almost weirdly consistent across otherwise unrelated memory systems. PKM trains memory values with **Adam at \(10^{-3}\)** while the rest of the network uses **\(2.5\times10^{-4}\)**—a **4× memory LR**. DeepSeek Engram trains its embedding-memory parameters with **Adam at 5× the base LR and zero weight decay**. citeturn12view0turn4view1turn4view2 There is **no comparable primary-source LM result establishing SparseAdam, Adagrad, or a special per-row adaptive LR as superior**; those remain plausible engineering experiments rather than the literature-backed default.

For your **1–3B-token, 10–25M dense-parameter regime**, my recommended center point is:

**[INFERENCE]** **orders 2+3; 4 independent heads × 64 dimensions; ~44–46 MiB deployed INT4 table including one FP16 row scale; ~1.36–1.42M aggregate 64-d row-vectors; eight reads/token; independent hashes; normalized context-conditioned gating; near-no-op memory-branch initialization; table LR around 4× dense LR; zero table weight decay; ordinary 8,192-way token embedding/output head left tied; memory table untied.**

For only **1B training tokens**, I would shrink that to about **35–40 MiB** rather than spend the entire 55 MiB budget. For **2.5–3B**, I would use approximately **44–50 MiB** and only push toward **55 MiB** after the learning curves and low-percentile row-exposure statistics say the extra rows are actually being trained. This sizing recommendation is an extrapolation, but the direction is strongly supported by Engram, OverEncoding, and SCONE. citeturn6view2turn16view4turn17view5

One major caveat matters throughout: **the natural-language models in the literature are much larger and vastly more trained than yours**. Hash Layers is unusually relevant because its Pushshift experiment used **context 128 and an 8,008-token BPE vocabulary**, almost exactly your context/vocabulary geometry, but its dense baseline was still **222M parameters**. citeturn19view1turn19view4 Meta’s smallest base was **134M parameters trained for 1T tokens**. citeturn25view0turn26view0 SCONE’s GPT-2-scale experiments were around **128M total parameters and 80B training tokens**. citeturn17view0turn18view0 DeepSeek’s “small” Engram ablation was a **3B-total-parameter MoE with about 0.56B activated parameters trained for 100B tokens**. citeturn5view0turn6view2 So below, **[MEASURED]** means directly reported; **[INFERENCE]** means extrapolated to Tensor64’s scale; **[UNREPORTED]** means the primary literature does not establish the requested result.

## What the primary literature actually establishes

| Work | Table scale and training exposure | Hashing / collision behavior | Gate, normalization, optimizer, initialization | Most relevant reported gain |
|---|---|---|---|---|
| **DeepSeek Engram / Conditional Memory via Scalable Lookup** | **[MEASURED]** A 12-layer **3B-total MoE (~0.56B activated), 100B-token** ablation adds **1.6B Engram parameters** at layers 2 and 6. Main Engram-27B has **5.7B memory parameters** and Engram-40B about **18.5B**, trained for **262B tokens**. citeturn5view0turn4view2 | Canonicalized n-grams; separate table per order/head; distinct deterministic multiplicative/XOR-like hashes; **prime slot counts**; collisions alias rather than being explicitly resolved. Main configuration uses **2- and 3-grams** and **8 heads**. citeturn4view0turn4view2 | RMS-normalized query/key, scalar sigmoid gate, gated value followed by causal depthwise convolution; convolution is **zero-initialized**. Memory embeddings use **Adam, 5× LR, zero WD**. citeturn4view0turn4view1 | The 100B-token small ablation goes **1.808 → 1.768 validation loss**, Δ **−0.040**. At 262B, MoE-27B → Engram-27B gives Pile loss **1.960 → 1.950**, MMLU **57.4 → 60.4**, BBH **50.9 → 55.9**. citeturn5view0turn5view2 |
| **Memory Layers at Scale — Meta** | **[MEASURED]** Bases of **134M, 373M, 720M, 1.3B**, all trained for **1T tokens**. Standard memory has \(2^{20}\)=**1,048,576 values**. At 1.3B base, memory is swept through **1M, 4M, 16M, 64M values**. citeturn25view0turn26view0 | Learned product-key retrieval, not fixed n-gram hashing. Memory+ shares values across several memory layers, letting the same value bank receive signal at several depths. citeturn25view0turn25view2 | Memory+ uses a SwiLU/SwiGLU-like gated projection. The paper reports instability for very large memories, particularly with smaller bases, and applies q/k normalization where needed. citeturn25view0turn25view1 | At **134M/1T**, dense → Memory+ gives NQ **0.91 → 3.16** and TriviaQA **7.70 → 18.77**; Memory+ totals about **937M parameters**. At **1.3B/1T**, TriviaQA rises **42.89 → 51.18 → 58.67 → 62.14** as values grow **1M → 4M → 16M → 64M**. citeturn26view0 |
| **Product-Key Memory — Lample et al.** | **[MEASURED]** Trained on roughly **28B English-news words**. Standard memory is **512² = 262,144 values**, with **4 heads** and **top-k=32**. citeturn12view0turn12view1 | Two learned sub-key spaces form Cartesian-product keys. There is no fixed-hash collision in the Engram sense; the corresponding pathology is poor key/value utilization. citeturn12view0turn12view2 | Query BatchNorm is important at large memory sizes. Sparse values use **Adam \(10^{-3}\)**, while ordinary parameters use **\(2.5\times10^{-4}\)**. citeturn12view0turn12view2 | d_model=1024, 12 layers: **17.7 PPL dense**, **15.6** with one memory, **14.8** with two, **14.5** with three. In the 1M-slot six-layer ablation, BN changes PPL **19.8 → 18.0** and utilization **25.8% → 80.3%**. citeturn12view1turn12view2 |
| **PEER / Mixture of a Million Experts** | **[MEASURED]** Main PEER uses **1,024² ≈ 1.05M singleton experts**, **8 heads**, **k=16**, at compute budgets of **\(6\times10^{18}\)** and **\(2\times10^{19}\) FLOPs**. citeturn20view0turn24view0 | Learned product-key router; each selected “expert” is essentially a singleton MLP neuron. Retrieval complexity is sublinear in the million-expert pool. citeturn20view0turn23view0 | Query BatchNorm is used and improves large-N utilization/unevenness. No special LM row-wise Adagrad/SparseAdam recipe is a reported contribution. citeturn24view0 | At **\(6\times10^{18}\) FLOPs**, C4 PPL is **23.84 dense / 21.41 MoE / 21.92 PKM / 20.63 PEER**; The Pile is **24.55 / 23.26 / 20.49 / 19.01**. citeturn24view0 |
| **Hash Layers for Large Sparse Models** | **[MEASURED]** Pushshift setup: **1.5B training examples**, **128-token context**, **8,008-token BPE**, **222M dense** baseline; one 64-expert hash model has **751M stored parameters**. citeturn19view1turn19view4 | Fixed token→expert hash. Random and offline frequency-balanced assignments are nearly tied; clustered routing is worse. Reusing one hash across multiple sparse layers is worse than using different hashes. citeturn19view2turn19view3 | No learned router is required. The contribution is fixed sparse routing rather than a special embedding optimizer. citeturn19view1 | Test PPL: **24.96** for 222M dense, **23.23** for 751M hash, **23.73** for same-scale Switch—but a **755M deeper dense** model reaches **22.78**. citeturn19view4 |
| **OverEncoding / Over-Tokenized Transformer** | **[MEASURED]** Natural-LM studies include **151M/400M models trained 400B tokens** and **1B trained 1T**. OLMoE-1.3B at **500B tokens** expands embedding parameters from **51M to 13.1B** for the **12.8M-entry** input vocabulary. citeturn16view0turn16view4 | N-gram sequence is mapped to an integer and reduced modulo table size; collisions are accepted. Sliced variants use several narrower embeddings with slightly different table sizes/moduli, creating independent-ish collision views. citeturn15view1turn16view1 | Extra n-gram embeddings are input-side. The ordinary 1-gram embedding can preserve the original tied input/output design. No table-specific sparse LR or INT4 recipe is reported. citeturn15view1turn16view0 | OLMoE-1.3B/500B improves loss **2.554 → 2.472** and downstream average **0.510 → 0.524**. In a fixed embedding-budget ablation, hierarchical/sliced 2+3 reaches **2.870 eval loss** versus **2.887** for a single full-width 3.2M-row 2-gram table. citeturn16view2turn16view3 |
| **SCONE / Scaling Embedding Layers in Language Models** | **[MEASURED]** GPT-2 family experiments train for **80B tokens**. OLMo experiments scale cached frequent f-grams from millions to **1B entries**; the large matched-training comparison gives base OLMo **1T tokens** and SCONE **500B** because its separate f-gram encoder consumes extra train FLOPs. citeturn17view0turn18view0turn30search19 | Stores exact frequent f-grams rather than hashing them into a collision table. A shared parametric f-gram model learns representations; inference caches its outputs. citeturn30search3turn30search19 | This sidesteps independent sparse-row learning: the final cached rows are outputs of a shared model rather than millions/billions of independently optimized free vectors. citeturn30search19 | In a **200B-token** comparison, OLMo-1B average PPL **16.082 → 15.125** with 10M f-grams and a 1.8B f-gram encoder; **1B f-grams** reaches **14.581**, versus **14.598** for the 1.9B dense baseline. citeturn18view3 |

Several cross-paper results matter more than any one architecture.

**Capacity is exposure-limited.** DeepSeek’s fixed **3B MoE / 100B-token** “infinite memory” experiment scales Engram slots from about **\(2.58\times10^5\) to \(10^7\)**—up to roughly **13B memory parameters**—and observes roughly log-linear validation improvement over that range. citeturn6view2 Yet when DeepSeek expands the full model from **5.7B to 18.5B Engram parameters**, the larger memory does not dominate every benchmark at **262B tokens**, and the authors explicitly attribute this to incomplete saturation: its training-loss advantage is still opening at the end. citeturn5view2turn5view3 That is strikingly compatible with your 1B-versus-2.5B observation.

**Multiple views are usually more valuable than one monolithic lookup space.** At matched embedding budget, OverEncoding reports eval losses **2.887** for a full-width 3.2M-entry 2-gram table, **2.882** from doubling rows while halving width, **2.877** with sliced embeddings, and **2.870** with a hierarchical 2+3 sliced construction. citeturn16view2turn16view3 PKM similarly finds multi-head retrieval useful, and Engram deliberately gives each n-gram order multiple independently hashed memories. citeturn12view2turn4view0 For your table, that argues against collapsing 4×64 into one giant 256-dimensional row even if the byte count were identical.

**Normalization is not cosmetic.** PKM’s million-slot utilization jump from **25.8% to 80.3%** under query BN is enormous, and its PPL simultaneously improves **19.8 → 18.0**. citeturn12view2 Meta reports large-memory instability, especially with smaller backbones, and deploys q/k normalization as the stabilizer. citeturn25view0turn25view1 Engram independently normalizes both sides of its gate computation. citeturn4view0 Given your gate mean changing systematically with row count, this is one of the most important pieces of evidence in the whole survey.

**Associative memory and MoE computation are complementary.** DeepSeek’s sparse-budget allocation experiments at about **\(2\times10^{20}\)** and **\(6\times10^{20}\) FLOPs** find an optimum with roughly **20–25% of sparse parameters moved from MoE experts into Engram**, rather than using either alone. In the roughly 10B-total-parameter regime, validation loss improves from **1.7248** for pure MoE to **1.7109** near an **80:20 MoE:Engram** allocation. citeturn6view3 So “memory versus computation” is not an either/or scaling law.

## What this implies at 10–25M parameters

**Table sizing.** With two n-gram orders and four heads/order, your architecture performs **eight row reads per token**. If \(R\) is the aggregate number of physical 64-d row-vectors and \(T\) is training tokens, mean physical-row exposure is simply

\[
\bar u = \frac{8T}{R}.
\]

That is a calculation from your architecture rather than a literature result. Importantly, it is only a mean: the useful diagnostic is the **distribution** of row traffic and collision mass.

A 64-d INT4 row contains **32 payload bytes**. With one FP16 scale per row it is about **34 bytes**; with FP16 scale+bias it is about **36 bytes**, before alignment. These are calculated storage costs. I use **MiB = \(2^{20}\) bytes** in the table below; if your “MB” budget means decimal \(10^6\) bytes, row counts are about **4.6% lower**.

| Deployed table | Aggregate 64-d rows at 34 B/row | Average rows/head over 8 tables | Mean touches/row at 1B tokens | Mean touches/row at 3B |
|---:|---:|---:|---:|---:|
| 35 MiB | ~1.079M | ~134.9K | ~7,411 | ~22,234 |
| 40 MiB | ~1.234M | ~154.2K | ~6,485 | ~19,456 |
| 44 MiB | ~1.357M | ~169.6K | ~5,895 | ~17,686 |
| 46 MiB | ~1.419M | ~177.3K | ~5,639 | ~16,917 |
| 50 MiB | ~1.542M | ~192.8K | ~5,188 | ~15,563 |
| 55 MiB | ~1.696M | ~212.0K | ~4,716 | ~14,149 |

Those averages look comfortably high, but SCONE demonstrates exactly why they can mislead: as an exact embedding space becomes large, its tail can remain almost untouched even while the corpus contains many nominal updates. citeturn17view5 Fixed hashing helps spread logical types onto physical rows, but it buys exposure by **mixing unrelated n-grams**, so the failure mode turns from “untouched row” into “poorly estimated mixture / destructive collision.” **[INFERENCE]**

For that reason, I would make **35–40 MiB the 1B-token operating region** and **44–50 MiB the 2.5–3B region**. **[INFERENCE]** Your empirical 4× result is already a much better tiny-scale measurement than anything in these papers.

**N-gram order.** The safest default is **2+3 only**. Engram’s main design uses exactly 2- and 3-grams. citeturn4view0turn4view2 OverEncoding finds benefits from hierarchical multi-order representations, while SCONE finds diminishing returns rather than an indefinitely improving trend as f-gram length increases. citeturn16view3turn18view1 At only 1–3B English tokens, a 4-gram memory gives you a much larger logical type space without more update events/token, so its marginal rows are especially likely to be exposure-starved or merely collision-shared. **[INFERENCE]** Keep order 4 as an ablation, not the cartridge default.

**Heads.** I would stay with **4×64**. This is **[INFERENCE]**, not a measured optimum at 512-dimensional/20M-scale. PKM says multi-head retrieval improves utilization and quality; OverEncoding says several narrower collision views can beat a single wider embedding at fixed total parameters. citeturn12view2turn16view2 Moving to **2×128** reduces independent collision views; moving to **8×32** gives more views but doubles physical lookups for orders 2+3. In an architecture explicitly constrained by random cartridge accesses, four is a very defensible middle point.

**Hashes.** Use an independent hash for every (order, head) pair. Engram does this explicitly; OverEncoding deliberately varies mappings across slices; Hash Layers finds that different hashes across repeated sparse layers beat repeatedly applying one mapping. citeturn4view0turn15view1turn19view3 I would *not* add runtime collision resolution by default: second probes, chains, or exact dictionaries work against your eight-read budget.

A cheap alternative is **offline hash-seed selection**: sample many candidate independent seeds, hash corpus counts through each, and choose seeds minimizing frequency-weighted bucket mass variance or max hot-bucket load. **[INFERENCE]** Hash Layers provides the closest precedent: its frequency-balanced fixed assignment gives test PPL **23.23**, versus **23.27** for random assignment—small, but real enough to show that balance can be manipulated without a learned router. citeturn19view2 The tiny difference also says not to expect magic from this unless your present hashes are unusually pathological.

**Gate design.** Your gate drift makes this a bigger issue than it would otherwise be. Engram computes its gate from a normalized hidden-state query and normalized retrieved key, then uses a sigmoid scalar to modulate the value. citeturn4view0 Meta’s instability at small-backbone/large-memory ratios and PKM’s BN utilization result both reinforce the same point. citeturn25view0turn12view2 So normalize the quantities *entering the gate*, not merely the post-gate residual.

The rising gate mean with row count can mean at least two things: fewer harmful collisions make larger-memory vectors genuinely more trustworthy, or the branch statistics are changing and the gate compensates for scale. **[INFERENCE]** To tell those apart, record gate distributions by **order, head, n-gram frequency bucket, and training fraction**, not only a global mean.

**Initialization.** Engram zero-initializes its post-memory causal-convolution branch, making the added path initially close to a no-op. citeturn4view1 If your N64-friendly implementation omits that convolution, zero-initializing the final memory output projection—or otherwise making its initial residual contribution very small—is the nearest analogue. **[INFERENCE]** I would not zero the actual table vectors: you want row gradients to have a useful signal immediately; make the *branch contribution* small instead.

**Optimization.** This is where I would change your training first. PKM’s 4× sparse-value LR and Engram’s 5× memory LR are unusually aligned. citeturn12view0turn4view1 My tiny-scale default would be **Adam-family optimizer, 4× dense LR for table rows, zero table weight decay**. The 4× rather than 5× choice is **[INFERENCE]** and simply errs slightly conservative given your much shorter training.

Do not switch optimizer families and LR multiplier simultaneously. The core LM-memory papers do **not** demonstrate SparseAdam/Adagrad superiority over ordinary Adam on these memories. Meta’s released implementation likewise supports a fixed learning rate for memory values rather than introducing a novel per-row optimizer. fileciteturn2file0L2-L2 A sparse implementation of the *same* Adam update can reduce trainer cost; that is different from assuming sparse Adagrad improves quality.

**Regularization.** Engram uses **zero weight decay** on its embedding-memory parameters. citeturn4view1turn4view2 I would copy that. **[INFERENCE]** With infrequent rows, ordinary continuous WD can erase information between useful updates. There is also no strong result in these papers saying table-value dropout solves undertraining, so I would leave table dropout off until LR and gate conditioning are settled.

**INT4.** Here the literature is much thinner than it may look. Engram, Memory Layers, PKM, PEER, OverEncoding, and SCONE do **not report a controlled INT4-versus-INT8 language-memory-table experiment**. The closest direct embedding evidence is Guan et al.’s post-training quantization work in recommender systems: row-wise 4-bit quantization reduced model storage to roughly **13.3–25.0% of FP32** with negligible measured quality change in their models, and one production ranking model was about **13.89% of FP32 size** with neutral reported quality. citeturn29view0turn29view1turn29view2 That strongly supports *row-wise quantization as an engineering strategy*, but not the stronger claim that Engram-like LM rows are lossless at INT4.

So I would **train a higher-precision master table and post-quantize each row**, rather than trying to make native INT4 table learning the baseline. **[INFERENCE]** Start with one FP16 symmetric scale/row; only pay for an affine scale+bias if your INT4 sweep shows it matters. Guan et al. specifically find row-wise treatment important. citeturn29view0turn29view3

**Tied embeddings.** Keep your normal 8,192-token embedding/output matrix tied if that is already the model design, but keep the n-gram memory **separate and input-side**. OverEncoding explicitly preserves the ordinary 1-gram tied-weight setup while adding separate n-gram input capacity, and SCONE likewise expands input-side contextualized embeddings without expanding the output softmax. citeturn15view1turn30search3

**Placement.** For Engram-style lexical memory, I would bias early. In DeepSeek’s 12-layer ablation, an early memory at **layer 2** is strongest among the single-placement candidates, and the two-memory configuration uses **layers 2 and 6**. citeturn5view0 Meta’s learned FFN-replacement memories tend to favor centered placement, but that is a different mechanism doing more computation-like work. citeturn25view2 **[INFERENCE]** For your direct n-gram residual memory, start around the first quarter to first third of depth, and only add another injection point if a single early injection has clearly saturated.

## Decision table

| Design knob | Evidence | Recommended setting at your scale | Verdict |
|---|---|---|---|
| **Rows / capacity** | Engram and OverEncoding improve with scale but show slower saturation; SCONE directly exposes sparse update starvation. citeturn5view3turn16view4turn17view5 | **35–40 MiB @1B tokens; 44–50 MiB @2.5–3B.** **[INFERENCE]** | **Exposure-limited. Do not maximize rows blindly.** |
| **Orders** | Engram uses **2+3**; hierarchical multi-order OE beats isolated tables; SCONE shows diminishing returns with longer f-grams. citeturn4view0turn16view3turn18view1 | **2+3** default; order 4 diagnostic only. | **Strong.** |
| **Heads × width** | PKM benefits from multi-head retrieval; OE slicing beats monolithic fixed-budget tables. citeturn12view2turn16view2 | **4×64. [INFERENCE]** | **Best compromise for eight-read budget.** |
| **Independent hashes** | Engram separates hashes by head/order; OE varies collision maps; Hash Layers benefits from distinct mappings. citeturn4view0turn15view1turn19view3 | Independent seed/mapping for every order/head. | **High-confidence yes.** |
| **Collision resolution** | Engram/OE tolerate aliases; Hash Layers balanced vs random differs only slightly. citeturn4view0turn15view1turn19view2 | No extra runtime probe; instead try offline load-aware seed choice. **[INFERENCE]** | **Preserve lookup budget.** |
| **Gate** | Engram uses context-conditioned sigmoid gating; Meta Memory+ uses gated values. citeturn4view0turn25view0 | Keep context-conditioned gate. | **Yes.** |
| **Gate normalization** | PKM 1M-slot BN: utilization **25.8→80.3%**, PPL **19.8→18.0**; Meta/Engram also normalize q/k. citeturn12view2turn25view0turn4view0 | RMSNorm-equivalent q/k normalization before gate. | **Very high priority.** |
| **Branch initialization** | Engram zero-initializes its post-memory conv. citeturn4view1 | Near-zero initial residual contribution. **[INFERENCE]** | **Cheap stability win.** |
| **Table LR** | PKM **4×**; Engram **5×**. citeturn12view0turn4view1 | **4× default**, sweep around it. | **Highest-value missing knob.** |
| **Sparse optimizer family** | Core literature predominantly demonstrates Adam-family optimization, not Adagrad/SparseAdam quality superiority. citeturn12view0turn4view1 | Adam/AdamW-equivalent table group. | **Do not change family before LR is solved.** |
| **Table weight decay** | Engram: **0**. citeturn4view2 | **0**. | **Strong default.** |
| **Table dropout** | No strong positive result in the core cited memory papers. | **0 initially. [INFERENCE]** | **Low priority.** |
| **INT4** | No core LM-table INT4 ablation; recommender embeddings support row-wise 4-bit PTQ. citeturn29view0turn29view2 | Higher-precision training → row-wise INT4 deployment. **[INFERENCE]** | **Plausible, but your sweep is the real evidence.** |
| **Tied token embeddings** | OE and SCONE expand input-side memory without requiring output-vocab expansion. citeturn15view1turn30search3 | Base token input/output tied; n-gram memory untied. | **High confidence.** |
| **Placement** | Engram early layer strongest in its small placement ablation. citeturn5view0 | First quarter/third of depth. **[INFERENCE]** | **Prefer early lexical injection.** |
| **Same bytes: table vs dense** | Hash: 755M deeper dense **22.78 PPL** beats 751M hash **23.23**, though hash beats 222M active-compute baseline **24.96**. citeturn19view4 | Use table to buy cheap *inactive/off-core* capacity, not because sparse parameters are inherently better per stored byte. | **Lookup wins primarily on compute/storage asymmetry.** |
| **Capacity stopping rule** | Larger memories often converge more slowly. citeturn5view3turn16view4turn30search19 | Size from late-run marginal gain + exposure percentiles, not row count alone. **[INFERENCE]** | **Essential.** |

The **same-bytes question deserves a hard distinction**. No primary result I found performs the exact experiment you need—say, **45 MiB of deployed INT4 hashed rows versus exactly 45 MiB of extra dense INT4 weights in a 10–25M decoder**. Hash Layers actually warns against claiming lookup memory is automatically more parameter-efficient: at essentially matched stored parameter count, its **755M dense model reaches 22.78 PPL while the 751M hash model gets 23.23**. citeturn19view4 What sparse memory buys is a different resource trade: the 751M hash model still beats the **222M dense active-compute baseline at 24.96**, because almost all of those stored parameters are inactive on any one token. citeturn19view4

PKM gives a similar compute-oriented result: its **16-layer, \(d=1600\)** memory model reaches **13.2 PPL**, better than a **24-layer dense** model at **14.0**, without paying dense FFN compute for all of the extra memory. citeturn12view1 SCONE’s strongest result is even closer conceptually to cartridge memory: OLMo-1B plus **1B cached f-grams** reaches average PPL **14.581**, narrowly ahead of its **1.9B dense baseline at 14.598**, while the authors report roughly **48% lower inference FLOPs and accelerator-memory use** for the memory-augmented design. citeturn18view3turn17view0

So for Tensor64, the correct hypothesis is not “lookup bytes are worth more than dense bytes.” It is: **[INFERENCE] cartridge bytes are unusually cheap relative to dense MACs and resident-model capacity, so a lookup table can add lexical/factual capacity without forcing those bytes through every token’s compute graph.** That is exactly the regime where the literature says sparse memory is interesting.

## The three highest-value additional sweep arms

**The highest-value missing arm is table learning rate and decay.** Run the same 1× table and same hashes with, ideally, **table-LR multipliers {2×, 4×, 6×}**, all with **zero table WD**, while leaving the dense optimizer untouched. A {2×,4×,8×} logarithmic sweep is also defensible. **[INFERENCE]** PKM anchors the optimum neighborhood at **4×**, Engram at **5×**. citeturn12view0turn4view1 This is unusually attractive because it changes **zero inference bytes, zero cartridge reads, and zero runtime arithmetic**.

For that sweep, record update-to-weight RMS ratio by row-frequency decile in addition to validation loss. **[INFERENCE]** A too-small table LR should produce a branch whose gate learns faster than its values; a too-large LR should produce noisy hot rows, unstable table norm, or a bigger FP→INT4 quality gap. That diagnostic is particularly relevant to your larger-table gate drift.

**Second: normalize the gate path and start the memory branch near a no-op.** Compare your current branch with an Engram-like version that normalizes the hidden query and retrieved key before computing the gate and initializes the final memory contribution close to zero. Engram directly does both normalization and zero initialization of its post-memory operation; PKM and Meta independently show that normalization becomes more important as memory gets large. citeturn4view0turn4view1turn12view2turn25view0

Make this a *clean binary arm*, not a redesign: same table, hashes, LR, orders, and training data. Track gate p10/p50/p90 by order and head. Your reported mean-gate trend is exactly the sort of signal that can distinguish “capacity is becoming more useful” from “the residual branch is rescaling itself.” **[INFERENCE]**

**Third: collision-load control with identical runtime lookup count.** Compare your normal independent hashes against hashes chosen offline from many random candidates to minimize corpus-frequency-weighted bucket imbalance. **[INFERENCE]** That leaves the N64 execution path identical: same eight addresses, same row count, same dimensions. The primary evidence is indirect but nicely aligned—Hash Layers tests frequency-balanced fixed routing, Engram uses independent heads, OverEncoding gains from different collision views, and SCONE avoids collisions for its high-frequency stored f-grams altogether. citeturn19view2turn4view0turn16view2turn30search19

A stronger version of that third arm, after the cheap seed test, is a **small reserved exact/high-frequency tier plus hashed tail**. That is **[INFERENCE]** from SCONE rather than something Engram itself reports. SCONE’s central anti-undertraining move is precisely to avoid allocating independently learned free rows to arbitrarily rare sequences; it chooses frequent f-grams and learns them through a shared model. citeturn30search19turn17view5 You do not need its huge f-gram transformer to borrow the basic idea that frequent and rare associations need not use the same storage policy.

I would put **progressive table growth**—train smaller, then expand/split buckets later—just behind those three. It directly addresses slow-start capacity, but I found no primary LM-memory paper establishing a reliable row-splitting/transfer recipe, so it carries more implementation ambiguity than LR, normalization, or fixed-cost hash balancing.

## Recommended cartridge configuration

For the **main 2.5–3B-token model**, this is the configuration I would actually build around:

| Component | Recommended configuration |
|---|---|
| Memory semantics | Hashed **2-gram + 3-gram** conditional memory |
| Heads | **4/order** |
| Width | **64 dimensions/head** |
| Random reads | **8/token** |
| Aggregate deployed size | **~44–46 MiB** including one FP16 scale/row |
| Aggregate physical rows | **~1.36–1.42M 64-d row-vectors** [calculated] |
| Equal-allocation starting point | **~170K–177K rows per (order,head) table** [calculated] |
| Hashes | Eight independent mappings; optional offline frequency-load seed selection |
| Training precision | FP16/BF16/FP32 master values as appropriate to trainer |
| Deployment precision | **Row-wise INT4**; one FP16 scale if symmetric error is acceptable |
| Orders | **2 and 3 only** |
| Gate | Normalized context-conditioned scalar sigmoid |
| Memory branch init | Near-zero output contribution |
| Placement | One early injection, around first **25–35% of depth** **[INFERENCE]** |
| Table optimizer | Adam-family separate parameter group |
| Table LR | **4× dense LR** default; confirm with dedicated sweep |
| Table WD | **0** |
| Base embedding/head | Preserve existing tie |
| N-gram table | Untied, input/residual-side only |

The **44–46 MiB** target is deliberately below the maximum. At **46 MiB** and **34 bytes/row**, there are about **1.419M aggregate rows**; eight accesses/token imply mean physical-row exposure of about **5,639 touches at 1B tokens**, **14,098 at 2.5B**, and **16,917 at 3B**. Those are calculated means, not predictions of useful learning.

For a **1B-token** training run, use the same design at roughly **35–40 MiB**, or about **1.08–1.23M aggregate rows** with a two-byte row scale. The main reason is not the arithmetic mean exposure; it is the combination of your measured result, OverEncoding’s slow-start effect, and SCONE’s direct evidence that the tail of large direct embeddings trains dramatically more slowly than headline token counts suggest. citeturn16view4turn17view5

I would **not allocate extra rows to 3-grams by default** despite their much larger logical type space. Equal physical capacity per (order,head) makes the first experiment easier to interpret and gives each table the same mean physical-row update count. **[INFERENCE]** After you have collision/load telemetry, reallocate based on *measured bucket mass and marginal validation contribution*, not combinatorial n-gram cardinality.

The telemetry needed to decide whether **50–55 MiB** is justified is more important than another coarse table-size arm. At minimum, collect:

- physical-row touch-count **p1/p5/p50/p95/p99** separately by order/head;
- bucket **token-mass** p95/p99/max, not merely unique n-gram count;
- memory-vector RMS and update/weight RMS by exposure decile;
- gate mean, p10/p50/p90 by order/head and n-gram frequency;
- FP master versus INT4 memory-only validation delta;
- a checkpointed **memory-on minus memory-muted** validation delta.

Those diagnostics are **[INFERENCE]**, but they turn the literature’s qualitative “larger memories take longer” result into something you can actually optimize at 1–3B tokens.

That last metric is especially useful. If the **memory-on versus memory-muted gap keeps widening late in training**, the table is still acquiring useful information and more exposure/capacity may pay. If the **gate keeps rising but that causal memory benefit stalls**, the branch is probably changing scale or compensating for noisy rows rather than storing more useful associations. **[INFERENCE]**

The practical anti-undertraining recipe, then, is not a magical sparse optimizer. It is a stack:

**limit row count to the training budget; learn sparse values about 4–5× faster; apply zero table weight decay; normalize the gate/retrieval statistics; create several independent collision views; and stop giving new free rows to the tail once exposure stops supporting them.** The first four pieces have direct primary-source support across PKM and Engram, with the normalization story reinforced by Meta; the exposure/capacity conclusion is reinforced by OverEncoding and SCONE. citeturn12view0turn12view2turn4view0turn4view1turn25view0turn16view4turn17view5

And, yeah—your **4×-rows-hurts-at-1B / longer-training-recovers** observation is pretty much the smoking gun here. It is not a weird outlier relative to the papers. At your scale, it may actually be a cleaner demonstration of their capacity/exposure effect than the huge-model results are.

## References and artifact status

The primary works used here are **Cheng et al., _Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models_ (Engram, 2026)**; **Berges et al., _Memory Layers at Scale_ (2024)**; **Lample et al., _Large Memory Layers with Product Keys_ (NeurIPS 2019)**; **He et al., _Mixture of A Million Experts_ (PEER, 2024)**; **Roller et al., _Hash Layers for Large Sparse Models_ (2021)**; **Huang et al., _Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling_ (2025)**; and **Yu et al., _Scaling Embedding Layers in Language Models_ (SCONE, 2025)**. citeturn30search2turn30search3turn11search0turn1search7 The INT4 discussion additionally uses **Guan et al., _Post-Training 4-bit Quantization on Embedding Tables_**, strictly as supporting embedding-quantization evidence rather than an LM-memory result. citeturn29view0turn29view4

The requested destination was verified to exist on the connected Mac:

\`/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-17_dr_hashed_ngram_memory_chatgpt_v1.md\`

The remote filesystem interface exposed in this session permits reads but not file creation, so I could not truthfully claim to have written directly into that volume. I generated the complete Markdown artifact with the requested filename instead:

[Download \`2026-10-17_dr_hashed_ngram_memory_chatgpt_v1.md\`](sandbox:/mnt/data/2026-10-17_dr_hashed_ngram_memory_chatgpt_v1.md)
