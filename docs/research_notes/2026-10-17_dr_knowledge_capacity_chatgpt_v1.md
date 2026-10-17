# Knowledge Capacity and Factual-Retrieval Strategy for a Tiny INT4 Decoder LM with Hashed N-Gram Memory

**Research date:** October 17, 2026  
**Target:** approximately 20M unique dense parameters for the estimates below, `d_model=512`, four shared recurrent/looped passes, 8,192-token vocabulary, INT4 QAT, plus approximately 67M INT4 hashed n-gram lookup parameters.  
**Observed regime:** approximately 30% factual multiple-choice accuracy versus 24.5% chance after 3.5B tokens; increasing table rows 4× did not help at 1B tokens, whereas more training on the original table did.

**Evidence labels:** **Measured** = a reported primary-source result. **Derived** = arithmetic from measured results or the supplied Tensor64 configuration. **Inference** = an architectural interpretation. **Recommendation** = a proposed experiment/design choice rather than a published result.

**Artifact:** I could not write directly to `/Volumes/NVM/AI Coding Projects/Tensor64/docs/research_notes/2026-10-17_dr_knowledge_capacity_chatgpt_v1.md` because the connected Mac exposes filesystem-reading but not file-writing or terminal actions in this session. The complete Markdown report was therefore created as a downloadable file here: [2026-10-17_dr_knowledge_capacity_chatgpt_v1.md](sandbox:/mnt/data/2026-10-17_dr_knowledge_capacity_chatgpt_v1.md).

## Executive answer

The best-supported estimate is surprisingly concrete for the **dense core** and much less concrete for the **hashed table**.

**Measured:** Allen-Zhu and Li find an approximately **2 bits of extractable factual knowledge per trainable parameter** scaling law after enough training across GPT-2-style decoder models, model/data sizes, and several architectural variants. Reaching that regime requires roughly **1,000 exposures per knowledge item**; at roughly **100 exposures**, their GPT-2-style models fall to around **1 bit/parameter**. Their notion of knowledge is not verbatim continuation memorization: the information can be recovered in QA and used downstream. citeturn13view1

Your INT4 deployment changes the estimate. Allen-Zhu and Li's original quantization experiment was **post-training quantization**: INT8 retained approximately the 2-bit/parameter capacity, while INT4 fell to roughly **0.7 bit/parameter**. A much closer 2026 experiment, *Linger and Lose*, actually trains low-bit GPT-2-style models with QAT. At **25M parameters**, 1,000-exposure full-load runs ended at **0.982 and 1.016 bits/parameter for INT4 under cosine**, versus **1.722 for FP16**; changing the INT4 training schedule to WSD with a **10% cooldown** produced **1.215 bits/parameter**. citeturn20view3

So, for a **20M-parameter INT4 QAT core**, I would budget approximately:

> **20–24 million learned factual bits**, corresponding to roughly **1.0–1.2 learned bits per unique dense parameter**.

That is a **capacity estimate**, not a guaranteed QA accuracy.

A “fact” is also not merely two bits because your evaluation happens to be four-choice. The model has to store an entity/relation→value mapping *before* test distractors are presented. Allen-Zhu and Li's synthetic biography worlds deliberately include value spaces such as **100 majors, 200 cities, 300 universities, 263 employers, and 67,200 possible dates**; conditioned on knowing the entity and relation, those correspond to approximately **6.64, 7.64, 8.23, 8.04, and 16.04 bits** respectively. citeturn4view0

That makes **8–20 bits per independent entity–attribute fact** a useful planning range for compact factual knowledge. On that range:

- **20M learned bits → about 1.0–2.5M facts**.
- **24.3M learned bits → about 1.2–3.0M facts**.

Those are the strongest numbers in this report because they rely on a close-size, INT4-QAT-controlled result rather than extrapolating from billion-parameter LLMs. The 2025–2026 Morris et al. follow-up finds approximately **3.5–3.6 bits/parameter** for pure memorization of random data when generalization is explicitly removed, across **500K–1.5B-parameter** transformers, which demonstrates that Allen-Zhu's 2-bit law is not a hard information-theoretic ceiling. But that higher number measures a different kind of memorization and should not be substituted for reliably queryable factual knowledge. citeturn20view4

For the **67M-parameter INT4 n-gram table**, there is no defensible primary-source conversion from “table parameters” to “independent retrievable facts.” A 67M-entry-equivalent pool of INT4 parameters contains **268M raw physical bits**, but learned lookup embeddings are shared representations reached through surface-form hashes, not individually addressed Boolean storage cells. Memory-layer and Engram results prove that sparse memory can raise factual performance per active FLOP; they do **not** prove that a hashed n-gram parameter carries the same factual bits/parameter as a dense transformer weight. citeturn14view2turn19view5

A useful pair of bounds is therefore:

| Capacity view | Total learned bits | Approximate facts at 8 bits/fact | at 12 bits/fact | at 16 bits/fact | at 20 bits/fact |
|---|---:|---:|---:|---:|---:|
| **Core-only conservative** | 20–24.3M | 2.50–3.04M | 1.67–2.03M | 1.25–1.52M | 1.00–1.22M |
| **Core + table, assuming table reaches dense-equivalent 1.0–1.2 learned bpp** | 87–104.7M | 10.88–13.09M | 7.25–8.73M | 5.44–6.54M | 4.35–5.24M |

The second row is explicitly **an optimistic engineering heuristic, not a published measurement**.

My practical capacity target would therefore be:

> **Plan around 1–2 million high-priority facts initially. Treat roughly 3 million as a core-only stretch target. Treat 4–13 million as possible only after an ablation demonstrates that the hashed table actually moves held-out factual-retention capacity outward.**

And, mm, your existing ablation is pretty informative here: **4× more rows not helping at 1B tokens while more training on the same rows does help is exactly what an update/exposure-limited lookup system would look like.** Scone independently observes that naively enlarged embedding vocabularies begin degrading above roughly **512K entries**, which its authors attribute to sparse updates per token. citeturn19view3 That does not prove the same mechanism in Tensor64, but it makes “more rows” a pretty weak next bet.

## What the capacity laws really imply for a twenty-million-parameter model

Allen-Zhu and Li's Part 3.3 is unusually applicable because it measures information stored in controlled factual worlds instead of trying to infer capacity from downstream benchmark scores. Across GPT-2 configurations and multiple synthetic/semi-synthetic datasets, sufficiently trained models approach approximately **2 bits/parameter**. They report this across widths, depths, fact-set sizes, fact structures, and even architectures with dramatically altered or absent MLP components. citeturn13view1

Exposure count is not a minor training detail; it is part of the capacity law. **Measured:** around **1,000 exposures per knowledge item** are needed to approach 2 bits/parameter, while **100 exposures** yield about 1 bit/parameter. At 1,000 exposures, GPT-2, LLaMA, Mistral, and MLP-reduced variants cluster near the same scaling law; at 100 exposures, LLaMA/Mistral are approximately **1.3× below GPT-2** in the reported experiments, with gated MLPs implicated in follow-up controls. citeturn13view1

The experiments actually extend into the size regime relevant here. Part 3.3 reports that most decoder architectures continue to follow the approximately 2-bit law at 1,000 exposures, while **tiny models at or below about 10M parameters** show some architecture sensitivity and can gain capacity from tying weights. citeturn20view1 Your proposed 20M core is just above that explicitly noted “tiny” breakpoint, so using the basic law as a first approximation is considerably more defensible than applying it to, say, a 500K network or assuming a 7B result transfers unchanged.

The four shared loops do **not** multiply this storage capacity. A later LoopLM study recreated the controlled factual-capacity experiment with GPT-2-style models from **1M through 40M unique parameters** and found looped and non-looped models around the same approximately **2 bits/parameter** capacity at 1,000 exposures. Recurrence improved manipulation and multi-hop reasoning but did not increase raw knowledge storage. citeturn20view5

So for your architecture:

**Measured principle:** capacity scales primarily with **unique trainable parameters**, not effective repeated depth. citeturn20view5  
**Inference:** the four recurrent passes may make a stored fact easier to *use* or combine but should not be counted as 4× factual storage.

There is a second, brutal result in Part 3.3 that matters almost more than the headline 2 bits/parameter: **junk data interacts catastrophically with low exposure**. In a controlled useful:junk mixture of roughly **1:7**, the useful facts at 100 exposures lost about **20×** effective capacity. Raising useful exposures to **300, 600, and 1,000** reduced that degradation to roughly **3×, 1.5×, and 1.3×**, respectively. Prefixing useful data with a special domain token changed the roughly 20× degradation at 100 exposures to only around **2×**. citeturn4view0

That is extremely relevant to a 10–25M model trained on billions of generic tokens. The question is not only “Did fact X occur?” It is:

> **How many useful gradient-bearing presentations of fact X occurred relative to everything else competing for those parameters?**

This also changes how to interpret your 3.5B-token run. Three and a half billion total tokens sounds enormous relative to 20M parameters, but it does **not** mean individual facts received enough training. If, for example, several million distinct facts appear sparsely in a long-tailed corpus, many can remain in the 1–20-exposure tail despite enormous total token count. Kandpal et al. empirically find that factual QA success relates strongly to how many relevant pretraining documents support a question, with both correlational and causal evidence across datasets and model sizes up to **176B parameters**. citeturn16search0turn17view6

The most recent capacity-aware follow-up goes even further. *Cram Less to Fit More* argues that when independent facts exceed parameter capacity, ordinary power-law training wastes memory on a bad allocation of repetitions. In synthetic power-law data, selecting a capacity-sized “head” of facts and flattening excess repetition gets close to the **2-bit/parameter** capacity limit. On a **3B-token Wikipedia corpus containing about 59.67M annotated training facts**, its loss-based selection raises a **110M GPT-2** model's entity-fact accuracy by **1.3×** and approximately matches the fact accuracy of a **1.3B** model trained on the full data. citeturn19view0turn19view1turn19view2

For a 20M cartridge model, that is kind of a giant neon sign: **you almost certainly do not want to teach all available English facts uniformly.**

Quantization then tightens the budget further. Allen-Zhu and Li's original PTQ study found roughly full capacity at INT8 and approximately **0.7 bit/parameter at INT4**. citeturn4view0 The newer QAT work is somewhat better news. At 25M parameters its INT4 cosine runs end around **1 bit/parameter**, and WSD's short cooldown raises that to **1.215 bits/parameter**. The same paper reports that capacity can peak and then collapse during low-bit training and that ordinary loss can substantially understate the damage. citeturn20view3

That means your factual checkpoint criterion should not be validation perplexity alone. A low-bit model can look fine by loss while having quietly forgotten a lot of independent associations.

## Exposure, paraphrase diversity, and what “retrievable” actually means

Part 3.1 gives perhaps the most important result for your current 30% MC accuracy: **storage and extraction are separable bottlenecks**.

Allen-Zhu and Li train synthetic biographies containing six facts/person. With fixed wording/order, the language model can attain **greater than 99% next-token accuracy on the biography facts**, yet later QA extraction generalizes very poorly. In the reported `bioS single` condition, QA extraction is only about **9.7%**. Merely generating **five differently worded biographies per person (`multi5`)** raises that to about **41%**. Combining five variants with random sentence permutation (`multi5+permute`) produces **over 96.6% mean extraction accuracy** in the corresponding controlled experiment. citeturn14view0turn21view0

That is a huge clue for hashed n-gram memory. A fact can be well learned as a local continuation—exactly the kind of association an n-gram table should excel at—without being accessible when the question changes the word order or relation phrasing.

The result does **not** mean “five paraphrases is universally optimal.” The synthetic `bioS` generator draws individual fact sentences from roughly **50 templates per attribute**, and the realistic `bioR` family uses independent LLaMA rewrites. citeturn13view0 Part 3.3 also studies a realistic setup with **40 generated rewrites per person**. citeturn4view0 What is well supported is the qualitative requirement: **a fact should be attached to the entity across multiple syntactic paths and positions.**

Part 3.2 then shows that even perfect extraction is not the same as arbitrary factual reasoning. In its controlled setup, models can retrieve stored facts nearly perfectly yet fail simple classifications/comparisons without explicit intermediate reasoning; inverse lookup is effectively **0%** unless reverse-direction knowledge is itself included in training. The paper gives examples where a model can retrieve a complete date yet fail to directly retrieve only its later year token, or retrieve “company then city” reliably but fail when asked for “city then company.” citeturn21view0

This gives you a useful decomposition of MC errors:

**Storage failure:** the model never retained `(entity, relation) → value`.

**Addressing/extraction failure:** it retained the association but the evaluation paraphrase does not activate the representation/table rows that training used.

**Manipulation failure:** it retrieves the underlying fact but cannot map it through a comparison, negation, composition, or answer-choice transformation.

Your benchmark should diagnose these separately. A model scoring 30% on factual MC might actually know substantially more than 30% of the raw facts if the question style is out of distribution.

For a 10–25M model, there is **no primary result establishing an exact required paraphrase count**. That deserves a very explicit flag. The closest controlled evidence says five independent rewrites plus order variation can be dramatically better than one fixed representation, while the broader 2-bit law remains valid into small-model territory when exposures are sufficient. citeturn20view1turn21view0

My recommendation for your scale is therefore deliberately conservative:

> **Use about 8–12 reusable surface families per selected fact, not hundreds of unique rewrites.**

That is a **recommendation**, not a measured threshold. A good bundle would be approximately four to six declarative rewrites, two or three direct QA forms, one compact canonical fact sentence, and one or two inverse/contrast formulations when the relation benefits from them. Randomize neighboring fact order.

Why reusable families instead of endless generation? A tiny model and a sparse table need enough diversity to detach facts from one template, but they also need **repeated hits on the same useful lexical keys**. Endless paraphrases can make every n-gram rare—the exact opposite of what your table wants.

The exposure target should be much firmer because the primary evidence is firmer:

| Target exposure per selected fact | Interpretation |
|---:|---|
| **~100** | **Measured anchor:** roughly 1 bit/param dense capacity; adequate for partial storage, not saturation. citeturn13view1 |
| **~300** | **Measured junk-study anchor:** substantial recovery versus the 100-exposure low-data regime. citeturn4view0 |
| **~600** | **Measured junk-study anchor:** degradation approaches roughly 1.5× relative to clean capacity. citeturn4view0 |
| **~1,000** | **Measured anchor:** approximately 2 bits/param in FP-style dense models and the load used in the close-size low-bit experiments. citeturn13view1turn20view3 |

For Tensor64, I would treat **300–600 as the first economically interesting region and 1,000 as the target for cartridge-critical head facts**. That does not mean a fact needs to occur in 1,000 distinct documents. An “exposure” in these controlled studies means another training presentation of the underlying knowledge.

There is also a neat tiny-model trick hiding in Part 3.3's junk experiment: a **single domain marker** can tell the network “this stream matters.” At useful:junk 1:7 and 100 useful exposures, that simple marker reduced the reported useful-capacity penalty from roughly **20× to 2×**. citeturn4view0 A reserved `<|fact|>` token is therefore an unusually attractive ablation for your 8,192-token vocabulary.

## What the lookup table can store—and where hashing bites

The sparse-memory literature is very strong on **capacity per active FLOP**.

*Memory Layers at Scale* replaces one or more feed-forward layers with a shared learned key/value memory. Its smallest reported scaling-law backbone is **134M parameters**. With approximately **1M memory values**, the 134M dense baseline scores **0.91 on NaturalQuestions and 7.7 on TriviaQA**, while Memory+ scores **3.16 and 18.77**, respectively. At a 1.3B backbone, dense reaches **7.76/32.64** and Memory+ **13.68/42.89**. Scaling that memory to **64M keys / 128B memory parameters** reaches **20.78 NaturalQuestions and 62.14 TriviaQA**, approaching the paper's Llama-2-7B comparison at **25.10/64.00**, despite substantially lower active compute. citeturn14view2turn14view3

That is excellent evidence that **associative memory parameters can buy factual capacity more efficiently than dense compute**.

Product-Key Memory demonstrated the same basic principle earlier: up to **1B extra memory parameters** with negligible computational overhead; on a corpus of up to **30B words**, a 12-layer memory model outperformed a 24-layer transformer baseline while being approximately **2× faster at inference**. citeturn19view6

But both of those systems use **learned addressing**. That distinction matters enormously.

DeepSeek Engram is much closer to your architecture because it uses deterministic n-gram lookup. Engram hashes local token n-grams through multiple hash heads, retrieves static embeddings, and contextually gates the result. At 27B total parameters, its reported iso-parameter/iso-FLOP comparison improves **MMLU by 3.4 points, CMMLU by 4.0, MMLU-Pro by 1.8, BBH by 5.0, ARC-Challenge by 3.7, HumanEval by 3.0, MATH by 2.4, GSM8K by 2.2**, and Multi-Query NIAH from **84.2 to 97.0**. citeturn19view5

This is real evidence that deterministic local lookup can carry useful static knowledge. But Engram's mechanism also tells us what kind.

**Inference:** a hashed n-gram table naturally represents **local lexical/entity associations**, not arbitrary semantic `(entity, relation) → value` records. If “Marie Curie” or “capital of France” maps to stable n-gram rows, those rows can learn useful vectors. But “Which nation has Paris as its seat of government?” can touch entirely different hashes. Unless the dense core maps the novel formulation into a representation that exploits the same table information downstream, the table cannot simply perform a semantic database lookup.

That makes a hashed table exceptionally good for:

- entity-name and alias features;
- common multi-token phrases;
- local entity–relation fragments;
- morphology and lexical continuations;
- canonical fact phrasings repeated sufficiently often.

It is weaker as a direct store for:

- arbitrary paraphrased keys;
- inverse queries not represented in training;
- multi-hop associations;
- facts whose entity and relation are separated beyond the hashed n-gram window.

The distinction is architectural, not philosophical: the **address itself** is derived from local token identities.

Hash collisions add another efficiency tax. Multiple unrelated n-grams necessarily map to the same row when the logical key space exceeds row count. Multiple independent hash heads can reduce that problem, as Engram does, but they do not make the table semantically keyed. citeturn19view5

Scone independently explores how to scale n-gram embeddings and is especially relevant to your negative row-scaling result. A naïve GPT-2 embedding experiment increases vocabulary from **32K toward 2M** and begins degrading once vocabulary exceeds roughly **512K**; the authors attribute this to increasingly sparse parameter updates. citeturn19view3 Scone fixes that by selecting frequent n-grams, learning their embeddings through a separate model, and caching the resulting table. Increasing cached f-grams from **512K to 100M** then continues improving validation perplexity; maximum useful n-gram length improves through about **4** and then plateaus. citeturn19view3

At larger scale, Scone's **1B accelerator-resident** configuration with cached embeddings outperforms a **1.9B** baseline while using approximately half the accelerator FLOPs and memory. citeturn19view4

The Over-Tokenized Transformer provides a related result: an **OLMo2-style 400M model** with a **12.8M input vocabulary** matches the loss of a **1B baseline** after 400B training tokens; the authors also explicitly note that large tokenizers create more difficulty for smaller models. citeturn14view5

Together, these papers support a fairly crisp diagnosis of your experiment:

> **Inference:** quadrupling Tensor64's rows at only 1B tokens probably lowered useful updates per row faster than it increased addressable capacity.

If total lookup updates per token are fixed, increasing rows 4× makes the mean row hit count approximately 4× smaller under an otherwise comparable hash distribution. That is simple arithmetic; Scone's observed sparse-update failure gives the mechanism independent empirical support. citeturn19view3

So I would **freeze table size now**. The next table experiment should not be “more rows”; it should be “more effective hits per important row.”

A good table-specific instrumentation layer would log, for every target fact:

1. the n-gram keys generated by its canonical entity/relation forms;
2. the physical rows touched;
3. row hit counts during training;
4. collision occupancy;
5. gradient/update count per row;
6. accuracy with the table enabled versus zeroed.

That would immediately tell you whether a missed fact is **unseen**, **under-updated**, **collision-damaged**, or **stored but not addressable from the eval wording**.

On INT4 specifically, there is no primary paper establishing a factual bits/parameter law for **INT4 hashed n-gram values**. The safest conclusions are architectural. **Inference:** because hashing itself is integer/exact, quantizing the *value vectors* does not corrupt the key; it reduces how precisely each shared row can encode its retrieved feature. QAT should therefore be used on the table values, with scale choice treated as a capacity variable. The recent low-bit result also makes the **output projection/head** worth special attention: the authors observe quantized-head rounding states changing even when underlying latent weights barely move. citeturn20view3

A very cheap diagnostic is therefore to evaluate the same INT4 checkpoint with the final projection temporarily at FP16/INT8. If factual accuracy jumps, the apparent “memory problem” is partly an output-resolution problem.

## Synthetic augmentation and choosing which facts deserve cartridge space

There are two very different ways to synthesize factual training data:

**shallow restatement** and **new relational/query views**.

WRAP (*Rephrasing the Web*) uses an instruction-tuned generator to turn C4 documents into styles such as Wikipedia-like prose and question-answer format. The reported result is roughly **3× faster pretraining**, more than **50% average perplexity improvement** across evaluated Pile subsets at matched compute, and more than **2 percentage points average zero-shot QA improvement across 13 tasks**. citeturn18view0

That is strong evidence that presentation style matters—but not direct evidence for a 20M factual store.

*Synthetic Continued Pretraining*/EntiGraph gives a more revealing comparison. Starting from about **1.3M source tokens**, the authors generate a **600M-token** entity/relation-centric corpus and continue pretraining Llama 3 8B for **two epochs**. On four-choice QuALITY closed-book QA, the unmodified base scores **39.49%**, raw continued pretraining **38.15%**, ordinary four-style rephrasing **43.08%**, and EntiGraph **56.42%**. citeturn12view0turn17view1

And here is the interesting part: their four-style paraphrase set produces around **0.9M tokens**; running the same process again to **1.8M tokens** gives nearly identical performance. citeturn17view0turn17view1

So merely making additional rewrites saturates. Entity/relation-centric synthesis keeps creating **new useful views of the knowledge**.

KELM gives an older knowledge-graph-to-text version. It turns Wikidata into approximately **286M words** of natural-language text and augments REALM's retrieval corpus. Relative to Wikipedia-only retrieval, the augmented corpus gains **2.63 absolute points on NaturalQuestions and 3.10 on WebQuestions**, plus **12.94, 0.95, 3.61, and 0.47 points** on the Google-RE, T-REx, SQuAD, and ConceptNet portions of LAMA. citeturn17view3 This is a retrieval model, so it does not establish parametric capacity, but it directly validates natural-language verbalization of canonical KG facts.

The combined lesson for Tensor64 is:

> **Do not spend synthetic-data budget generating 50 cosmetically different copies of the same sentence. Generate a modest number of syntactic variants plus genuinely different retrieval directions and QA views.**

For each fact `(entity, relation, value)`, I would build a canonical fact bundle such as:

**Declarative:** “Marie Curie was born in Warsaw.”  
**Paraphrase:** “Warsaw was Marie Curie's birthplace.”  
**QA:** “Where was Marie Curie born? Warsaw.”  
**Cloze:** “Marie Curie was born in [Warsaw].”  
**Canonical compact:** “Marie Curie | birthplace | Warsaw.”  
**Reverse, when useful:** “Who among the target entities was born in Warsaw? Marie Curie.”

For MC training, include answer text rather than only `"C"` so the parameter memory learns the underlying mapping instead of an option-position shortcut.

The much harder question is **which facts get those 300–1,000 exposures**.

The conventional web distribution is the wrong answer under a severe memory budget. Kandpal et al. show factual accuracy rising with the number of relevant pretraining documents and demonstrate a causal relationship, not merely a correlation. citeturn16search0 Mallen et al.'s **14K-question PopQA** likewise finds that parametric LMs are much weaker on facts involving less-popular entities; retrieval augmentation helps especially in that long tail. citeturn16search5

*Cram Less to Fit More* turns those observations into a capacity-allocation strategy. Its **LossH** method prefers lower-loss/head facts; **LossHF** additionally down-samples the extremely frequent ones so the retained head is closer to uniform. Crucially, this is the opposite of selecting hard/high-loss examples: the goal is **memorizing the largest useful set of independent facts under finite capacity**, not maximizing generic learning difficulty. citeturn19view2

For a Nintendo 64 model, I would explicitly score candidate facts on:

**query value × stability × entity popularity × relation usefulness ÷ estimated storage entropy.**

That pushes cartridge capacity toward things such as geography, historical dates, canonical authorship, scientific constants/categories, famous people, common taxonomy, broad culture, and stable definitions. Fast-changing facts—prices, current officeholders, sports standings, live company metrics—are terrible uses of a fixed ROM-like parametric store unless the application specifically demands them.

There is also a neat diversity/importance compromise:

> Select a **capacity-sized head** of facts, then flatten training exposures *inside that head*.

So Einstein does not need 50,000 repetitions while a useful but less famous chemist gets three. Once an entity/fact has reached the intended 600–1,000 exposure band, use subsequent budget on the next fact.

## Capacity estimate and retention benchmark for Tensor64

Here is the capacity accounting I would actually use when planning the cartridge.

| Component or scenario | Information-efficiency assumption | Information budget | Equivalent independent facts | Confidence |
|---|---:|---:|---:|---|
| 20M INT4 core, cosine-like QAT | ≈1.0 learned bit/param | ≈20M bits | ≈1.0–2.5M at 20–8 bits/fact | **High-ish extrapolation from 25M controlled QAT** citeturn20view3 |
| 20M INT4 core, WSD-like QAT | 1.215 learned bits/param | ≈24.3M bits | ≈1.22–3.04M | **Closest measured analogue** citeturn20view3 |
| 20M hypothetical FP/well-trained core | ≈2 bits/param | ≈40M bits | ≈2–5M | **Measured dense scaling law, but not your deployed precision** citeturn13view1 |
| 67M INT4 table, physical state only | 4 raw bits/param | 268M raw bits | Not inferable as semantic facts | **Exact physical arithmetic, not learned capacity** |
| 20M core + table, no independent table fact contribution | Core only | 20–24.3M learned bits | ≈1.0–3.04M | **Conservative system bound** |
| Core + table at hypothetical dense-equivalent INT4 efficiency | table ≈1.0–1.2 learned bpp | ≈87–104.7M learned bits total | ≈4.35–13.09M | **Speculative stretch case** |
| All 87M INT4 values treated as raw bits | 4 raw bits/param | 348M raw bits | 17.4–43.5M at 20–8 bits/fact | **Physical ceiling only; not a learning prediction** |

A couple of hardware arithmetic notes are useful. **Derived:** 67M four-bit values themselves consume approximately **31.95 MiB**. All 87M core+table INT4 values consume approximately **41.5 MiB** before scales, metadata, code, tokenizer structures, buffers, and alignment. So the stated 64 MiB cartridge envelope is not inherently inconsistent with 67M table parameters.

The central unknown is the table's **semantic efficiency**.

The right experiment for establishing it is to measure a capacity curve rather than an ordinary benchmark curve:

Choose independent facts with controlled entropy. Train a fixed 20M core at several fact-set sizes. Do this once without the table and once with the 67M table, at matched total training tokens and matched exposures/fact. Evaluate on **held-out paraphrases never seen during training**. The horizontal displacement between those two curves is your table's actual factual capacity contribution.

For example, if core-only accuracy starts collapsing above 1.5M facts but the table model stays high until 4M, you have direct evidence of roughly 2.5M additional reliably retrievable facts under that fact entropy and training recipe. That is vastly more informative than perplexity.

I would use four complementary retention metrics.

**Closed-book exact-answer QA.** This is the cleanest “does the fact come out?” measurement and is the standard mode used in factual-memory work. *Memory Layers at Scale*, for example, evaluates NaturalQuestions and TriviaQA directly as factual QA. citeturn14view2

**Held-out-paraphrase multiple choice.** Keep your current benchmark, but score the likelihood of each answer label or canonical answer and report both raw accuracy and chance-adjusted gain. Never let the training formulation reuse the exact eval wording.

**Retrieval margin.** Record

\[
\Delta=\log p(a_{\text{correct}}\mid q)-\max_{a\neq a_{\text{correct}}}\log p(a\mid q)
\]

so you can see a fact strengthening before top-1 accuracy flips. This is particularly useful around 25–40% MC accuracy, where raw accuracy is noisy.

**Representation probing.** Part 3.1 uses P-probing/Q-probing to determine whether knowledge is attached to an entity representation even when downstream QA cannot extract it. citeturn14view1 You do not need their exact probe machinery; even a lightweight linear probe on the entity-position hidden state can tell “stored but inaccessible” from “never encoded.”

Every metric should be sliced by **actual exposure count**, **entity popularity**, **relation**, **answer entropy**, **n-gram row hit count**, and **hash-collision bucket**. This is where you will probably find the answer to the current 30% result.

Also evaluate throughout QAT, not merely at the final checkpoint. The 2026 low-bit experiments show capacity can rise and then fall late in the schedule; extending one collapsed 25M setup from 1,000 to **4,000 exposures** did not prevent the schedule-linked collapse. citeturn20view3 So “train longer” is good only while the optimizer/quantizer remains in a capacity-preserving regime.

## Decision table, highest-value experiments, and training recipe

Using your stated throughput of approximately **180K tokens/s**, **Derived:** 1B tokens is about **1.54 wall-hours**, and 3.5B tokens about **5.40 wall-hours**, if 180K tokens/s is aggregate throughput. At that same aggregate rate, 1B tokens costs about **1.54 GPU-hours on one 4090 or 3.09 GPU-hours on two**. If 180K tokens/s is *per GPU* and two GPUs scale ideally, two-GPU wall time halves while aggregate GPU-hours stay roughly constant.

| Technique | Primary evidence | Fit for Tensor64 | Cost at your throughput | Verdict |
|---|---|---|---|---|
| **More exposures on the existing fact set/table** | ~100 exposures ≈1 bpp; ~1,000 ≈2 bpp in dense controlled facts. citeturn13view1 | Excellent; directly matches your longer-training success | 1B-token continuation ≈1.54 wall-h | **Highest priority** |
| **Increase fact-rich sampling while holding total tokens fixed** | Junk at 1:7 can devastate low-exposure capacity; 300–1,000 exposures progressively recover it. citeturn4view0 | Excellent | Essentially no extra FLOP if replacing generic tokens | **Do now** |
| **Stable `<|fact|>` or domain routing token** | Controlled 100-exposure 1:7 case improves from ~20× capacity loss to ~2×. citeturn4view0 | Excellent and extremely cheap | One token/example; requires train/continuation | **Do now** |
| **Five-plus paraphrases + shuffled order** | 9.7% single →41% multi5 →>96.6% multi5+permute extraction. citeturn14view0turn21view0 | Very high if current fact corpus is templated | Synthesis cost; training need not increase if occurrences are replaced | **High priority** |
| **QA-ization / relational synthesis** | WRAP >2-point zero-shot QA gain; EntiGraph 39.49→56.42 vs 43.08 shallow rephrase. citeturn18view0turn12view0 | Strong match to factual MC | Mostly offline data-generation cost | **Use selectively** |
| **Capacity-aware head selection + flattening** | 110M model gets 1.3× Wikipedia fact accuracy, roughly matching 1.3B full-data model. citeturn19view1 | Extremely strong fit to hard memory budget | Requires fact annotation or loss pass | **Strategically important** |
| **Four times more hash rows** | Large naïve embeddings become update-starved in Scone; your own result is already negative | Poor right now | Higher memory, lower hits/row | **Stop scaling rows** |
| **Engram-style multi-head hashed n-grams + contextual gating** | Engram-27B +3.4 MMLU and broad iso-FLOP gains. citeturn19view5 | Architecturally close | Modest active FLOP, more implementation | **Keep developing** |
| **Product-key / learned semantic memory** | Memory Layers and PKM strongly improve factual/LM performance at low active compute. citeturn14view2turn19view6 | Better semantic addressing, less N64-friendly | Search/top-k complexity and bandwidth | **Research branch** |
| **WSD with a 10% cooldown for INT4 QAT** | 25M INT4 ≈0.982–1.016 bpp cosine →1.215 WSD. citeturn20view3 | Exceptionally close size/precision match | No extra tokens; requires a new schedule run | **High priority** |
| **INT8/FP head diagnostic** | Quantized output-head rounding-state failures observed directly. citeturn20view3 | Cheap diagnostic | Tiny evaluation/training-memory delta | **Definitely test** |

**Top single-variable experiment by expected factual gain per GPU-hour: increase target-fact sampling frequency, with table size frozen.**

Keep model, optimizer, quantizer, table, surface forms, and token count fixed. Change only the fact-corpus sampling weight. Ideally create exposure bands around **100, 300, 600, and 1,000** for a known subset, because those align with the controlled capacity results. citeturn13view1turn4view0 A clean first run could simply replace enough generic data in a 0.5–1B-token continuation to triple median fact exposure. Your own “longer same table helps” result raises the prior on this considerably.

**Why first:** it tests the most likely current bottleneck and does not require changing the cartridge architecture.

**Second: add exactly one fact/domain routing token, everything else unchanged.**

Prefix every curated factual record with one reserved token, keeping data, occurrence count, table size, and optimizer otherwise identical. The controlled 1:7-junk result—from an approximately **20×** useful-capacity penalty to around **2×**—is so large that even a small fraction of that transfer would be valuable. citeturn4view0

**Why second:** virtually no runtime cost, one clean variable, and especially plausible in a system whose table benefits from stable local keys.

If your existing factual corpus is highly templated, I would swap this experiment with the paraphrase experiment below; Part 3.1's extraction gain is enormous. citeturn14view0

**Third: cosine QAT versus WSD with a 10% cooldown.**

Keep initialization, data sequence, quantizer, fact exposure, batch size, and total tokens fixed; alter only the learning-rate schedule. The closest published experiment moves 25M INT4 capacity from approximately **0.999 bpp averaged over the two reported cosine seeds** to **1.215 bpp**, roughly a **22% increase in learned factual information per parameter**. citeturn20view3

A full 3.5B-token rerun at your stated aggregate rate is approximately **5.4 wall-hours**, so this is unusually affordable relative to the plausibility of the gain.

The **next experiment** should be diversity at fixed fact occurrence count: replace repeated identical instances with five or more independently paraphrased/order-shuffled versions, while keeping **total fact exposures constant**. This is important because `multi5` experiments otherwise conflate more diversity with more data. The fixed-exposure design would tell you whether Tensor64's problem is actually extraction geometry.

The corpus I would build after those ablations is:

**Choose the facts first.** Start with approximately **1–2M independent high-value facts**. That sits safely inside the dense-core-only information estimate for 12–20-bit mappings while leaving parameter capacity for language, relations, entity representations, and retrieval machinery. Expand toward 3M only after the first set reaches high held-out-paraphrase retention. Use popularity/query value as a prior, but deliberately include the domain facts your application cares about. The long-tail literature and 2026 selection results both argue against sprinkling a few exposures over an unbounded fact universe. citeturn16search0turn16search5turn19view1

**Keep a structured source of truth.** Store `(entity, relation, value, aliases, stability)` outside the LM-training text. Generate all variants from that record. This gives exact exposure counts and prevents synthetic rewriting from silently changing the answer.

**Give each fact roughly 8–12 reusable textual views.** This is my engineering recommendation, not a published optimum. Use four to six declarative paraphrases, two to three direct QA variants, one compact canonical rendering, and one or two inverse/contrast forms where useful. Part 3.1's measured anchor is that five independent descriptions plus order permutation can turn an essentially inaccessible memorized representation into **>96.6%** QA extraction. citeturn21view0

**Randomize order aggressively.** Do not let birthplace always be the first fact, employer always precede work city, and so on. Part 3.1/3.2 show positional/causal order becoming embedded in retrieval behavior. citeturn13view0turn21view0

**Expose selected facts 300–600 times first; reserve approximately 1,000 exposures for the must-know head.** The 100/1,000 anchors have controlled capacity measurements; 300 and 600 are useful intermediate points from the junk-data experiment. citeturn13view1turn4view0 Rotate the 8–12 views rather than generating 1,000 unique paraphrases, so your n-gram memory also gets repeated local-key hits.

**Use an explicit fact-domain token.** The controlled evidence is unusually compelling and the implementation cost is basically nil. citeturn4view0

**Use QA-shaped data as a minority, not the entire factual corpus.** I would start around **20–30% of factual presentations** as QA/cloze/MC-like examples; that percentage is a recommendation, not a reported optimum. The evidence for matching retrieval format comes from Part 3.1, WRAP, and EntiGraph. citeturn13view0turn18view0turn17view1 Keep the remaining data natural/declarative so the model does not become a brittle quiz machine.

**Use graph-to-text rather than raw triples for most language-model exposures.** KELM's augmentation results favor generated natural sentences over raw triple documents when combined with natural-language retrieval corpora. citeturn17view3 A small fraction of canonical triples can still be useful as low-entropy anchors.

**Teach inverses explicitly when you care about them.** Part 3.2's inverse-search failure says not to assume forward facts automatically become bidirectional database entries. citeturn21view0

**Engineer around the table rather than merely filling it.** Keep canonical entity names and compact relation cues near enough to fall within the hashed n-gram window. Prefer frequent/high-value n-grams. Track row hit counts. Multiple independent hash heads are more useful than indiscriminately multiplying a single giant row space, because the former can reduce collision dependence while maintaining update density; Engram uses this kind of multi-hash strategy. citeturn19view5

**Make the final curriculum capacity-aware.** Once a fact has enough exposure and low loss, stop pouring unlimited repetitions into it; spread training over the selected head. But when choosing the head itself, favor facts already demonstrably learnable/useful rather than spending most capacity chasing ultra-rare high-loss items. That counterintuitive low-loss/head-selection strategy is exactly what *Cram Less to Fit More* finds near-optimal for independent-fact memorization. citeturn19view2

**Quantize during training and measure factual capacity during training.** The low-bit paper's capacity-collapse behavior makes final perplexity inadequate. citeturn20view3 Save checkpoints through the LR decay and plot held-out factual bits/accuracy, especially around the start of cooldown.

The single most important success criterion for the cartridge table is this:

> **At fixed 20M core, fixed total training tokens, matched fact exposures, and unseen evaluation paraphrases, adding the 67M table must shift the number of independently retained facts upward.**

Until you observe that shift, the scientifically conservative interpretation is that the table is buying **better lexical/local modeling and perhaps easier retrieval**, not 67M parameters' worth of independent semantic facts.

And the current evidence, including your own ablation, says the next gains are much more likely to come from **teaching fewer facts much better—hundreds of times, in several forms, with explicit routing—than from making the hash table bigger.** That is the fun part here, honestly: the 64 MiB limit looks less like the immediate wall than the **training distribution's ability to actually fill the memory you already have**.