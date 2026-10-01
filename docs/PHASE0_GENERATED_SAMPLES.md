# Tensor64 miniature model samples

**Date:** 2026-09-30

**Purpose:** Qualitative examples from the matched miniature checkpoints. These are base-model text continuations, not instruction-following or N64 runtime results.

Both checkpoints below are width-128, six-layer models trained for 10,000,384 tokens on the same raw WikiText-103 setup. Each output was sampled from the final seed-42 checkpoint with temperature 0.8, top-k 40, and 100 generated tokens. The complete records, including per-prompt sampling seeds, are in the local ignored artifact `eval_outputs/miniature/full/generated-samples-seed42.jsonl`.

Each prompt uses the same sampling seed for both variants: 10,600, 10,601, and 10,602 respectively. This makes the stochastic comparison more controlled while the model-specific probability distributions still determine each continuation.

| Prompt length | Prompt | Tokenizer tokens | Prompt + 100 output tokens |
|---:|---|---:|---:|
| 3 words | `In 1945 Japan` | 4 | 104 |
| 8 words | `During the early years of the twentieth century,` | 13 | 113 |
| 16 words | `The main reason for the change was the growing cost of maintaining equipment across the region` | 18 | 118 |

All three sequences fit within the miniature's 128-token context. The tokenizer token counts are specific to this byte-level BPE.

- Dense GQA checkpoint SHA-256: `fdc73fbf047715b414b84fda14f083a01b73381e6d1f7d0e18f19c304c903f68`
- Short-convolution + periodic-GQA checkpoint SHA-256: `85944315fb2b750ae868a07af7fb3648f9461f4b0b65327f18933f05f27477eb`
- Tokenizer SHA-256: `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`

## 3-word prompt — In 1945 Japan

**Dense GQA**

```text
In 1945 Japan , while the ERA was forced to compete against the team .

 In 2006 , the HGLNB was selected as the club 's all @-@ team and the LCRU to be transferred to the FBI . The following month , the All @-@ Star Flying Cemetery , was the second of the league , where he was a final league . During the season against the A @-@ 1 was also the best ever ever ever made by his league matches on the Southwest
```

**Short-convolution + periodic GQA**

```text
In 1945 Japan State ( US 27 ) . During the same year , the Baptist Service ( US $ 103 @,@ 000 ) had a total of $ 15 @,@ 000 vehicles ( 6 @.@ 8 / 13 @.@ 07 m ) . The roadway was a state @-@ owned , with the US 3041Hb / 6 @.@ 0 .


 = = = AFL @-@ year = = =


 The first highway was also formed from the US 5rd Division since the year and
```

## 8-word prompt — During the early years of the twentieth century,

**Dense GQA**

```text
During the early years of the twentieth century,th anniversary of the ITS government of the National Region of Hubeland . According to the Dodgeon @-@ Covenant , the PCJI was created in the NBS and then in late 1990 . On October 20 , 2012 , the UAMs had also been recorded in North Carolina to have been in a high time , which was the only to be replaced by the North American Falat Days .



 = NAS
```

**Short-convolution + periodic GQA**

```text
During the early years of the twentieth century,077 , a navy can be seen in an attempt to move a new name , which has no exchanged fault and cockpit .

 The happens between the other species and in the cylinder , the upper boots are mostly dimorphic . A number of stomachs have long in the till of the brick of M. orphromet and their mesop of the tagins . An
```

## 16-word prompt — The main reason for the change was the growing cost of maintaining equipment across the region

**Dense GQA**

```text
The main reason for the change was the growing cost of maintaining equipment across the region . On December 11 , 2008 , the company took place to the NASCA 's National Park ( California National Park ) .

 After the World War II and USAF Air Force , the C @-@ 475 was held by the United States Military Development of the Year in March . The AHUC estimated that it was a result of its official airline , which was the second part of three major U.S. in this period . The B @-@ 3RSNA
```

**Short-convolution + periodic GQA**

```text
The main reason for the change was the growing cost of maintaining equipment across the region . The state was the largest to be a population of approximately 4 million for the year , and the construction was built . On 17 March 1867 , the city took over the end of the early morning , and was a position in the United States .


 = = Major intersections = =



 = = = Plyphone = = =


 The building consists of an average of four high school in the United States . The first time . A
```

The outputs have article-like fragments, repetition, broken entities, and WikiText markup such as `@-@`. That is expected for these approximately 2M-parameter base models after 10M training tokens; it is not evidence of useful chat behavior. The three-seed loss comparison in [the miniature results report](PHASE0_MINIATURE_RESULTS.md) is the quantitative architecture evidence. These samples are illustrative from one seed and should not be used to rank the architectures.

## First end-to-end milestone

Use the existing short-convolution + periodic-GQA checkpoint as the provisional integration path, with dense GQA retained as the comparison control. The current scalar INT8 decoder runs on a 4 MiB Ares memory map; the 3-word fixture also runs on 8 MiB. Ares shows a synthetic INT4 SwiGLU block taking 2.18× the widened-INT8 time, while these checkpoints have only been checked for quantization quality on MLX.

The fixed pretokenized 3-, 8-, and 16-word fixtures now each generate 100 tokens under Ares and match every host-reference token ID. The 3-word prompt ran on both 4 MiB and 8 MiB maps; all three prompt lengths ran on 4 MiB. Selected full vectors compare all 8,192 logits at output ordinals 0, 49, and 99: across four captures the maximum observed absolute error is 3.82e-6, and all selected top-two IDs match. The [selected full-logit reports](../benchmarks/n64/README.md#selected-full-logit-comparisons) record the details. These are observed errors, not a predeclared numerical tolerance. A same-runtime A→B→A capture also passes replay and context-boundary checks on fixed token IDs. The reports separate prompt prefill from incremental `decoder_step` calls, which exclude greedy selection and application-loop work; they are not full token throughput. Arbitrary prompt tokenizer/UI support and physical N64 calibration remain open. At the approximate target of 10 seconds per token, 100 output tokens take about 1,000 seconds (16 minutes 40 seconds), plus prompt prefill. Treat this as a working budget to evaluate, not a measured result: Ares is not physical N64 calibration.

This first slice is for learning whether one trained path can run end to end. It does not select a final architecture, tokenizer, model size, or precision. Once it runs, decide from measured memory, latency, and visible output whether the next investment should be better training, a smaller vocabulary/model, or runtime optimization. Add smaller/faster and larger/slower variants only after this path provides a working reference.
