# LFM 24B original tokenizer identity and source-group diagnostic results

**2026-11-02, executed Mac Pro CPU, pinned original public source files, private text retained in place. HOST/UNCLEAN, no model inference, GPU, training, source-role promotion or checkpoint changes.** Explicitly supplements Tensor64 SCO-396 / SCO-413 existing teacher adaptation program.

## 1. Primary new source identity results

Downloaded **only** original `tokenizer.json` from these official repositories, at exact resolved commits. All downloads passed their committed SHA256 checks, with original bytes kept in a new private, research-only folder:

| Model | Official exact repo revision | Exact source tokenizer SHA256 | Identity versus LFM2.5-8B post-trained |
| --- | --- | --- | --- |
| LFM2.5-24B-A2B post-trained | `3fcfdbfa1a1b6d8166846a6323e69f1e1254440d` | `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41` | **Entire tokenizer JSON byte-identical**, including BPE, pretokenizer, decoder, specials |
| LFM2.5-24B-A2B Base | `9156f24f4a227a259b09011f4e0295aa8f57db01` | `c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689` | **Same ordinary 124,893-piece BPE, merges, decoder and 124 special token IDs**; different `pre_tokenizer` regex |
| Older LFM2-24B-A2B | `14a1452eefd62aa7f11e479513873a30462a5fd3` | `2221c71b5dce048a8abae62843b92bd7deec13cc153f95fa6e3327a47b79a7da` | **Different ordinary vocabulary (64,400 pieces), merge list, decoder and 509 added tokens** |
| Original LFM2.5-8B post-trained | Existing pinned local | `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41` | Reference |

**Synthetic pretokenizer-stress result:** The original Base and posttrained 24B files were tested against **4,096 deterministic synthetic ASCII strings**, stratified into 1,024 whitespace/line-ending, 1,024 contraction, 1,024 code/URL/JSON, and 1,024 mixed-grammar examples. Both source tokenizers passed 4,096/4,096 strict decode and produced **zero different token-ID sequences, zero piece-sequence differences, and zero token-count differences** across those fixtures. This is a stronger sampled equivalence observation than identical aggregate C_s, but it does **not** prove equality for arbitrary Unicode or unseen text. The synthetic-only original data are reproducible from `compare_pretokenizers_stress.py` (committed source before execution) with generator SHA `fde6b0f44aa8e0994b5250b61b4a41652d6616e48f18af68582f3b3ad9c9b5d6`. Result SHA `48c167aa5a5ec26aa777be29691d646aeacd361d24bbec588fbe35935579d524`, independent verifier `verify_base_post_stress.py` printed `LFM25_BASE_POST_SYNTHETIC_READBACK_OK`.

**Base pretokenizer difference:** 8B/24B post-trained use the regex starting `(?i:'s|'t|'re|'ve|'m|'ll|'d)` and include the longer `\\s*[\\r\\n]+` / `\\s+` paths. 24B Base's regex starts `'(?i:[sdmt]|ll|ve|re)`, and its final alternatives are shorter `\\s*[\\r\\n]` and `\\s`. The values are not byte-identical, although both produced the same token-boundary counts on all retained diagnostic documents. This is not a universal equivalence proof for arbitrary source inputs or prompts.

The old LFM2-24B's different 64,400-entry vocabulary rules out blindly reusing LFM2.5's first-hop Ultra map, EOS ID, or full output-head projector. It should have its own original-tokenizer bridge.

**That independent first-hop adapter is now implemented and source-verified:** frozen plan `PLAN_OLDER_LFM2_FIRSTHOP.md`; `old_lfm2_to_ultra_firsthop.py` executed on Mac CPU and was checked by a separately written longest-prefix oracle `verify_old_lfm2_firsthop.py` (`OLDER_LFM2_FIRSTHOP_INDEPENDENT_OK`). On all **65,536** source head IDs, **16,231** ordinary teacher pieces matched student bytes exactly; **47,662** were longer and mapped to the longest Ultra ByteLevel prefix; **508** added specials (including native PAD0/BOS1), **1,134** output-head orphans made **1,642** explicit residual IDs. Teacher EOS7 maps only Ultra EOS0; **zero** teacher IDs map student PAD1; **123** Ultra ordinary IDs have zero first-hop incoming token. On the private 713 strict ASCII texts, 147,072 original source emitted tokens decoded and mapped losslessly, of which 137,003 matched one Ultra piece exactly. The exact original map SHA `ebcf4772daf340c6f1715fdd2fa6804625d4ab4a913b233c68ab474fe12a2ec4` stays in the **private** `OLDER_LFM2_FIRSTHOP_V1/` directory; aggregate-only SHA `d19c4fa91a36212e868b90141cbebf00ea051790ef19e64230e11dbf8cda7bab` may be indexed. **No weights loaded, no full probabilities and no canonical multi-token likelihood yet**. This is a correct *static first-hop* transfer map, not measured KD effectiveness.

**New exact official older-LFM2 config qualification:** at the same pinned `14a1452e...` revision, the published model config and generation config both specify a **65,536-logit output head, EOS ID 7, BOS ID 1 and PAD ID 0**, with 128,000 maximum positions. Official `tokenizer_config.json` identifies EOS as `<|im_end|>`. These were downloaded as **public metadata only**, no weights. Exact config SHA `9dd2d0901af58983e5576674a25105caf1e10e6701ad552bb40a7cbe50eb8694`, generation config `0ec7d228c4de7e3453e98bf6910c7eb7841e87fede63ea11c0f75a5c64e1c3c3`, tokenizer config `bce3afe39f9aa99a7fc37fac8eab9d074860108820f667b1e03f6d3e444994b5`. Manifest `befd22d9680fa9d660a4f8457f31a09a19aa57fe2d105683dcadb3e2061ccc09`, private source `OLDER_LFM2_METADATA_V1/`. A raw 65,536-way float32 head costs 262,144 bytes/position before postprocessing, versus 512,000 bytes for LFM2.5-8B's 128,000-way head. This reduces scorer-output overhead, **not necessarily overall inference time**, because the 24B model is larger. Explicit source EOS7-to-Ultra EOS0 translation and source PAD0 rejection are required.

Source provenance: public original tokenizer receipt `f7f77f17bfcd2e592d59a24bd0b6f23aa35aed63dc3b7c2cd432f3c88f19c14c`; independent component identity receipt `6ac01734af9fe67b8a45aa985bb0c47ec6644feff7af285d78c278c30fa41481`. Zero model weights downloaded; existing public source files preserved in the private research cache through at least 2026-11-30.

## 2. Actual measured Ultra16K structural matches

All teacher original tokenizers were measured against **the identical frozen Ultra16K decoder and source text** using byte-exact encode/decode and actual teacher/student emitted byte offsets. Three panels: 713 previously studied ASCII train-role excerpts; 1,670 web-domain-blocked held-aside research excerpts; 2,500 Wikipedia-family diagnostic excerpts. The older LFM2 tokenizer had four incompatible examples: 3 web-domain, 1 Wikipedia. To avoid denominator shifts, **all teachers were compared on the same 4,879 matched documents**. Fifteen ASCII fixtures passed for each of eight original tokenizer inputs.

| Teacher tokenizer family | C_s on 713 legacy | C_s on 1,667 web diagnostic | C_s on 2,499 Wikipedia |
| --- | ---: | ---: | ---: |
| Nemotron3.5 Lightning | **91.7845%** | **91.1332%** | **88.9557%** |
| Older LFM2-24B | **90.8715%** | **89.9502%** | **87.0112%** |
| LFM2.5-8B / 24B Post / 24B Base | **90.3705%** | **89.3584%** | **86.4627%** |
| Qwen3.6 / Groot / Qwen3.8 ordinary | **90.1695%** | **89.3145%** | **87.4877%** |
| Ling3.0-tiny | **89.7096%** | **89.0002%** | **87.3956%** |

**Older LFM2-24B vs LFM2.5 post-trained:** +0.5010 pp on 713 excerpts, paired bootstrap 95% CI **[+0.4483,+0.5555] pp**; +0.5918 pp on web domains, **[+0.5546,+0.6316] pp**; +0.5485 pp on Wikipedia, **[+0.5194,+0.5794] pp**. All intervals strictly positive **on these matched source cohorts**. 5,000 paired document resamples with seed 20261102, not a population guarantee.

On the larger source-family diagnostics, Nemotron remains the best existing-Ultra structural match. On Wikipedia, **Qwen/Groot and Ling both exceed LFM2.5's native boundary alignment**, so extrapolating the 713 ranking uniformly to every domain would be incorrect. Reuse the same BPE family for Qwen3.6/Groot/Qwen3.8 ordinary tokens, but separate model quality, normalization and specials.

## 3. Limitations and implications for the actual distillation choice

1. **Tokenizer geometry is not model quality.** No LFM2-24 or LFM2.5-24 model weights were run. This study does not prove the larger LFM teacher's knowledge, its reasoning mode, useful labels/sec, BF16 quantization parity, GPU1+CPU-experts throughput, or a better student checkpoint.
2. **Post-trained LFM2.5 models can use the same original-tokenizer projection geometry.** Model probability outputs differ; source EOS/special handling still must be checked on each context, and the LFM8 projection implementation remains approximate for multi-token completion.
3. **24B Base has a different pretokenizer**, albeit no observed score difference on qualified diagnostic panels. Preserve it separately, and do not silently interpret a different Base string encoding as the post-trained output head.
4. **Older LFM2-24B is a justified reasoning-free challenger.** Train Ultra on teacher-generated, source-qualified English answers through ordinary sequence CE first; its distinct tokenizer needs a separate byte-prefix/full-head adapter for KD. Its ~0.5pp structural improvement is not itself evidence for spending on a 24B model teacher.
5. **Source integrity:** "source-group-disjoint" means recorded grouping, not complete semantic disjointness. All texts are originally from private-research-only or train-role excerpts; no lockbox or student-training eligibility is established here. Original source rights flags remain unchanged.
6. **ASCII policy:** these are original teacher tokenizers and retain source-native international pieces. Any proposed **new student** still needs exactly 256 base byte symbols and 16,126 *ASCII-only learned merges* with EOS0/PAD1.

**Reproducibility:** `evaluate_family_ascii.py` (committed pre-outcome), `metadata_identity.py`, and `verify_family_results.py` under this directory. Private source-pinned original assets: `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lfm24_teacher_public_tokenizers_v1/`. Private aggregate report SHA256 `648ff86c9e2aba8235b328a408b9325bdf9325daccb3168d0a961f20bf704a30`; independent verifier returned `INDEPENDENT_LFM24_RESULT_OK` with source cohort counts 713/1,667/2,499, measured C_s, and exact matching post-trained original BPE behavior. Aggregate-only results may be indexed; do not publish private raw text. Retain through at least November 30, 2026.

**Action priority:** Keep original frozen Ultra student. Use current LFM2.5-8B as the practical full-head benchmark, Nemotron as geometry leader, Qwen3.8 as next sequence and scorer qualifier, and older LFM2-24B as a separately confirmed geometry and reasoning-free teacher candidate. The next decisive tests compare teacher-generated answer quality and accepted label throughput on matched source-qualified prompts; don't start a new student-tokenizer training run based only on these percentages.
