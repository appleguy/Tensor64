# Tensor64 miniature model samples

**Date:** 2026-09-30

**Purpose:** Qualitative examples from the matched miniature checkpoints. These are base-model text continuations, not instruction-following or N64 runtime results.

Both checkpoints below are width-128, six-layer models trained for 10,000,384 tokens on the same raw WikiText-103 setup. Each output was sampled from the final seed-42 checkpoint with temperature 0.8, top-k 40, and 64 generated tokens. The complete records, including per-prompt sampling seeds, are in the local ignored artifact `eval_outputs/miniature/full/generated-samples-seed42.jsonl`.

Each prompt uses the same sampling seed for both variants: 10,600, 10,601, and 10,602 respectively. This makes the stochastic comparison more controlled while the model-specific probability distributions still determine each continuation.

- Dense GQA checkpoint SHA-256: `fdc73fbf047715b414b84fda14f083a01b73381e6d1f7d0e18f19c304c903f68`
- Short-convolution + periodic-GQA checkpoint SHA-256: `85944315fb2b750ae868a07af7fb3648f9461f4b0b65327f18933f05f27477eb`
- Tokenizer SHA-256: `572a0afc69bd3c24c9dbe58740a4b41c1a72e07b614c1adc9f340ee24057cb6c`

## Encyclopedia-style opening

**Prompt:** `The term is used to describe`

**Dense GQA**

> The term is used to describe the system 's own and its most divers , as the development of the B @-@ CF .
>
> The Klu 's version of the International ICE , on the site of the F @-@ Padar , are considered an effective effect from the development of the system as the first in the

**Short-convolution + periodic GQA**

> The term is used to describe the mass @-@ structure to the bacteria , and also have it a greater impact on the use of the wake , and the spirithed between 5 and 9 @.@ 2 mm . The plug is one of the most common @-@ like pentric and dimensional for example .
>
> In

## Historical narrative

**Prompt:** `During the early years of the twentieth century,`

**Dense GQA**

> During the early years of the twentieth century,th anniversary of the ITS government of the National Region of Hubeland . According to the Dodgeon @-@ Covenant , the PCJI was created in the NBS and then in late 1990 . On October 20 , 2012 , the UAMs had also been recorded

**Short-convolution + periodic GQA**

> During the early years of the twentieth century,077 , a navy can be seen in an attempt to move a new name , which has no exchanged fault and cockpit .
>
> The happens between the other species and in the cylinder , the upper boots are mostly dimorphic .

## Causal explanation

**Prompt:** `The main reason for the change was`

**Dense GQA**

> The main reason for the change was that the game would be a possible @-@ selling game that would be given a new track . The game was a major player with the player at the bottom of the game , with the teammate from the game . It was one of the team 's highest player , and the game had a first @-@ player , while the

**Short-convolution + periodic GQA**

> The main reason for the change was to be the best of the final and the episode was the first time on March 18 , 2014 . The film received a positive review of the album , which were released to promote the album in an episode " I 'm not to be an " video game . " Botting the " Pack You " was released

The outputs have article-like fragments, repetition, broken entities, and WikiText markup such as `@-@`. That is expected for these approximately 2M-parameter base models after 10M training tokens; it is not evidence of useful chat behavior. The three-seed loss comparison in [the miniature results report](PHASE0_MINIATURE_RESULTS.md) is the quantitative architecture evidence. These samples are illustrative from one seed and should not be used to rank the architectures.

## First end-to-end milestone

Use the existing short-convolution + periodic-GQA checkpoint as the provisional integration path, with dense GQA retained as the comparison control. Start with INT8 on an 8 MiB N64 memory configuration if the measured full application footprint fits: Ares currently shows a synthetic INT4 SwiGLU block taking 2.18× the widened-INT8 time, while these checkpoints have only been checked for quantization quality on MLX.

The next concrete milestone is a complete N64 application that accepts a prompt and generates 16 tokens from the trained hybrid checkpoint in Ares. Record each token's guest ticks, peak memory, and output; compare intermediate values with the corresponding host quantized reference. Treat the user's roughly 10-seconds-per-token target as a working budget to evaluate, not a measured result: Ares is not physical N64 calibration, and no complete decoder has run yet.

This first slice is for learning whether one trained path can run end to end. It does not select a final architecture, tokenizer, model size, or precision. Once it runs, decide from measured memory, latency, and visible output whether the next investment should be better training, a smaller vocabulary/model, or runtime optimization. Add smaller/faster and larger/slower variants only after this path provides a working reference.
