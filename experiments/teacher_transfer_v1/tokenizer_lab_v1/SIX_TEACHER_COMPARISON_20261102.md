# Six teacher-specific ASCII16K tokenizer comparison and next adapter methods

**As of November 2, 2026; source PINNED, CPU research; existing SCO-396 / Mission f40a7b19-c5de-42db-b44f-091e60b48e08.** All six active teacher families have separately optimized and independently verified new student BPE artifacts. Groot-19B is explicitly investigated/PARKED, original historical work preserved; retired Qwen3.8 and parked LFM2.5 excluded. Original teacher tokenizers, weights and output heads unchanged. No student embedding/output heads trained, no real teacher posterior accepted, no teacher inference admitted, no physical N64 evaluation on these six.

## Apples-to-apples source panels, not an apples-to-apples model-quality ranking

The same 1,670 web and 2,500 Wikipedia-family private ASCII research-only documents were scored for every selected student/native-teacher pair. The panels had been exposed during method design, therefore this is **exploratory**, not fresh source-/publisher-/semantic-disjoint acceptance. `C_s` is student token-ending coincidence with native teacher endings, not expected transfer quality. Teacher native segmentation differs, so comparing raw C_s across different teachers is descriptive. `S/T web` is student tokens divided by that teacher's native tokens on the same web text; higher implies more student decoding steps for the same raw bytes, but no model throughput is measured.

| Active teacher | Current selected student method | Native full head width | Web C_s | Wikipedia C_s | S/T web | Zero static first-hop student IDs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Xing4.0-29B-A4B** | Separately native-emitted-piece-trained ASCII16K BPE | 131,072 | **90.54%** | **87.71%** | **1.0958** | 382 |
| **Qwen3.6-35B-A3B** | Source-web-weighted dependency-closed original teacher merges | 248,320 | **90.17%** | **87.44%** | **1.1079** | **0** |
| **Nemotron3.5 Lightning** | Teacher native-emitted-piece BPE, v2 | 131,072 | **89.87%** | **86.49%** | **1.1006** | 313 |
| **Ling-3.0-tiny** | Source-weighted dependency-closed original teacher merges | 157,184 | **89.38%** | **86.68%** | **1.1183** | **0** |
| **Mellum2-12B-A2.5B-Instruct** | Separately native-emitted-piece-trained ASCII16K BPE | 98,304 | **88.38%** | **85.69%** | **1.1030** | 537 |
| **Gemma4-26B-A4B** | Separately native-emitted-piece-trained ASCII16K BPE | 262,144 | **87.50%** | **83.81%** | **1.1375** | 360 |

**Inference-readiness:** Mellum publisher Q8_0 original GGUF **12.925GB**, WRX file bytes/SHA verified, no GPU load; Ling official FP8 ~11GB, no staged runtime qualification; Gemma existing WRX Q4_K_S **15.46GB**, no source/fidelity/residency acceptance; Nemotron **Base** quant Q4_1 and IQ4_XS previously fully one-card proven but not post-trained original full-logit quality; Qwen3.6 Q4-class ~20–22GB tight/unstaged; Xing publisher IQ4-class ~18–20GB not staged. Every actual teacher load needs full, single physical 24GiB card, measured positive headroom, qualified EOS/true no-thinking and separate queue admission. Preserve DeepSeek/GLM slots, all genuine safeguards, no paid inference.

## Two MORE fully executed Mellum optimizer alternatives, original selected student UNCHANGED

The new Tensor64 tokenizer_lab_v1 makes research candidate definitions reusable, source-native vs separate BPE, raw-byte/merge-validator, explicit posterior residual and source-native context correction. All methods use original group-blocked design TRAIN/TUNE, not authorized for student language-model weights.

| Mellum2 source-conditioned BPE | Design-tune teacher boundary C_s | Student tokens vs current Mellum V2 | Documents student shorter than teacher | Maximum raw token length | Zero static first-hop |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Previously selected source-piece V2** SHA cd8250ba... | 89.24070% | baseline | 16/2,331 | 48 bytes | 537 |
| **New max-length 16 challenger** SHA a55c7afa... | 89.21339% | **+0.02925%** | **15/2,331** | **15 bytes** | not yet independently measured for this alternate |
| **New frequency-weighted teacher-native merge subset** SHA 6e89bdf7... | **89.92212%** | +1.56117% | **0/2,331** | 48 bytes | **0** |
| Native source rank-first closure control | 86.98903% | +5.03972% | 0/2,331 | not retained | not measured |
| Native length-weighted closure control | 89.28058% | +2.28534% | 0/2,331 | not retained | not measured |

Native-merge hypothesis preregistered and committed as **4432c4b7** before runs; three frozen profiles evaluated on WRX80 native Windows CPU with strict original Mellum tokenizer and 20,499 source-group TRAIN/2,331 TUNE, source-family priors, original-native BPE merge graph/ancestry and EOS0/PAD1 all 256 base bytes+16,126 ASCII-only merges. **Independent native-WRX verification passed**, exact source-original merge order/pretokenizer, all 16,384 IDs, SHA and matched full 2,331-document byte count. New source-native merge student SHA **6e89bdf726ef7582a728ed9df938c29533f26b0ba62bb74c9cf8cf3c2b46c5a7**, private original F:\Tensor64\teacher_candidates\t64-mellum-native-merge-challenger-20261102-run01\Mellum2_NATIVE_MERGE_ASCII16K_UNTRAINED.tokenizer.json. **Not automatically promoted.** Structural gate passed, not real teacher posterior or student quality.

**Post-selection, previously viewed diagnostics (not reused for choosing profile):** Native-frequency-merge challenger vs original Mellum V2: web **89.09749% vs 88.38045%** C_s (+0.71704 pp) at +1.70838% student tokens; Wikipedia **86.65058% vs 85.68863%** (+0.96195 pp) at +2.07685% student tokens. Student-shorter-than-teacher documents on those diagnostics drop from **5 to 0** web and **3 to 0** Wikipedia. Independent full 98,304 native-ID source first-hop counts show **537→0** missing student inbound; original source residual classes remain 29 and all teacher EOS/unknown controls stay residual. Zero first-hop gaps is attractive geometry, **not proof of exact source likelihood or best trained student**.

Committed aggregate receipts under tokenizer_lab_v1 (canonicalized text line endings, semantic equality to original private Windows JSON):
- MELLUM_MERGE_CHALLENGER_AGGREGATE.json SHA **7ba84b7b512f333414d2fa95978a5cdbb707680f0f9d3054af1487fb6fcca613**; private original SHA 21e2bcae2e54a6f38d84b06eadde87c258c1dae3f132d6fb37abc49b84160ed7.
- MELLUM_MERGE_CHALLENGER_DIAGNOSTICS.json SHA **6d9f9f2cb38fe5efbb1fac95e3b8ed240cf2f7afb0f398f18868b8d079dccf1f**; private original SHA 2a8e3d7d7edb0d3a395fb02a192b1f9d0beca1b2a2ecf7afb252d6b673d00be6.
- MELLUM_MERGE_CHALLENGER_FIRSTHOP.json SHA **565ca0a227f330555e70a09bc6e1e7c14a64c1dafaedda24a93a7947f21ad931**; private original SHA 8c0afad7a3fae675a357650fb590f7b5420e4953bf45a3a2ef895a3ef6d22b09.

## Later source-native Mellum hybrid findings: capped merges and fast segmentation

Independent source-byte/runtime checks on WRX native Windows after the first merge-closure study produced **two further untrained variants**, preserving all earlier selected BPEs and original teacher model unchanged:

| New Mellum variant | Source-native BPE ancestry | Max raw token bytes | Design TUNE source boundary C_s | Extra tokens vs uncapped native merges | Source first-hop missing IDs |
| --- | --- | ---: | ---: | ---: | ---: |
| Original uncapped source-merge frequency closure SHA 6e89bdf7 | Yes | 48 | 89.92212% | baseline | 0 |
| **Native-merge frequency closure, max16** SHA **898ef18e** | Yes | **16** | **89.92062%** | **+0.002045%** | **0** |
| **Same cap16 source merges, fast ByteLevel(no_regex) input** SHA **b86adec9** | Yes, identical ID/merge bytes to cap16 | **16** | **89.86619%** | **about +0.025%** | **0** |

Both were preregistered before outcomes as Git e0f2f649 and 16f74d01 respectively. The capped merge option passed independent 2,331-document byte/closure/topology and native full-head coverage checks, including 29 unchanged original source residual classes. The fast pretokenizer variant also passed independent all-ID/merge exactness and source-group tuning checks; the only serialized tokenizer change was the pretokenizer, which does change standalone text segmentation. Paired WRX native host CPU profiling showed **1.8247×** higher encoding throughput for fast versus source-native pretokenizer at **+0.02284%** student token count and **−0.05443 percentage points** C_s compared with cap16, not N64 runtime. No candidate's language-model weights or full normalized teacher posterior were scored.

The nine separate 16K student decoder-only vocabulary tables generated and independently read back on WRX use big-endian u32 raw-byte offsets, with sizes **163,824–169,634 bytes** per student including a 64KB offset index. The source label and stop IDs are retained, but the table does not implement any input BPE encoder, EOS handling beyond recording IDs, compiled N64 code or physical console throughput. See tokenizer_lab_v1/RESULTS.md for exact SHA receipts.

**Research verdict:** Native merge dependency closure and efficient pretokenization appear complementary, so Mellum's final selected student should remain open. The newly optimized variants are *exploratory Pareto candidates only*, not a reason to discard the original V2 or skip a fresh source-clean CE/KD and physical N64 comparison.

## Technology choices and what **still needs experimentation**

| Priority | Adaptation method | Implementation status | Why it matters |
| --- | --- | --- | --- |
| A | Source-BPE dependency-closed merge selection/leaf pruning, source-piece BPE, raw-length capped BPE | **Implemented and verified on relevant source families;** Mellum native-merge variant is a newly measured improvement | Preserve native teacher boundaries and reduce static mapping gaps while controlling N64 student token inflation |
| A | Exact general-case BPE cross-tokenizer likelihood / recursive continuation, against full-source-head BPM residual | Existing SCO-413 synthetic conditional oracle and new complete structural maps; **actual per-context source full-logit acceptance pending** | Direct first-hop map is not exact probability if student spans several native teacher tokens; no top-K-only renormalization |
| A | Next-byte / token-ending (EOT) 257-way auxiliary KD, and byte-level distillation (BLD) | Research controls documented; **not trained against six current teacher models** | Canonical byte interface can avoid incorrectly correlating mismatched source and student token boundaries |
| B | Teacher-posterior-aware vocabulary reallocation / Pareto leaf pruning | **Not implemented with real native teacher logits yet** | Replace a frequency/alignment-only objective by probability mass, source uncertainty, N64 head memory/latency and token inflation |
| B | Token Distillation / attention-aware input-row initialization; independent new trained output head | Only exact-byte input-donor recipes for original four and not yet for three new; **no new LM weights trained** | New student token IDs require actual input/output representation learning, not relabeling old Ultra head |
| C | E-SCOT, SeDi, GOLD alignment baselines and multi-teacher consensus | Secondary untrained research controls | Robustness if direct byte-based matching exhibits negative transfer; no universal guarantee of better BPB |

References:
- Published *AdaptBPE* (ACL 2026): https://aclanthology.org/2026.eacl-long.119/
- Published leaf pruning/continued BPE (EACL 2026): https://aclanthology.org/2026.findings-eacl.341/
- Cross-Tokenizer Likelihood Scoring (ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html
- BPM on-policy byte-prefix marginalization (July 2026): https://arxiv.org/abs/2607.22334
- Cross-Tokenizer Distillation via Byte-Level Interface (ACL 2026): https://aclanthology.org/2026.customnlp4u-1.9/
- Token Distillation attention-aware input embeddings (ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/hash/e3cd4c3748274cfde024873d4ae91600-Abstract-Conference.html

**Recommendation:** Preserve *both* valid Mellum alternatives, do not select a final tokenizer based on source-boundary geometry alone. On fresh source-rights-qualified TRAIN and fresh semantic-/publisher-disjoint evaluation roles, train equal-byte and equal-compute CE-only students with independently initialized heads and compare BPB, fact correctness, EOS/repetition and committed N64 tokens per raw byte; only then add true source-native full-softmax KD and exact/byte-EOT objectives. Ling is a practical one-card first teacher once separately admitted, while Qwen currently has best static alignment/zero first-hop among original six prototypes; Xing leads absolute boundary alignment but has original SentencePiece dummy-prefix controls. The owner veto on Groot remains in force.

**GPU status:** Native WRX GPU2 CUDA test never launched, blocked by unreviewed 24-hour nvlddmkm Event153 Level2 Windows IDs 1310305 and 1307116. Nine synthetic full-head mass correctness checks passed on native WRX CPU. Do not override driver/lease/queue safeguards or pretend CPU evidence is GPU/teacher-model quality. No paid inference, standing model reservation or training of student LM weights.
