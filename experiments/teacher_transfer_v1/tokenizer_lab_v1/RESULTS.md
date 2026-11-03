# Tensor64 Tokenizer Lab v1: executed checkpoint, November 2, 2026

**Status:** Source-only tokenizer design stack and full native-head structural mapping BUILT. New Mellum2 maximum-token-length challenger executed on **native WRX80 Windows CPU** and independently verified. The guarded GPU2 CUDA test was NOT admitted due to genuine unreviewed driver events. No teacher model or student weights were loaded/trained. Existing Mission f40a7b19-c5de-42db-b44f-091e60b48e08 and SCO-396 remain the sole work roots.

## Latest WRX native tokenizer optimization and BE N64 vocabulary data: verified

**New source-native Mellum frequency-closure with max-16 raw bytes**, preregistered in Git e0f2f649. SHA **898ef18e1244be519b6e270239e342189ebd0cc30756da4e0fef6a1968068490**, private, independently accepted on all 2,331 original groupblocked DESIGN TUNE examples. Versus original unbounded native-merge candidate SHA 6e89bdf7..., cap **48 → 16 bytes**, source-boundary C_s **89.92212% → 89.92062%** (−0.00150 pp), student count **+0.002045%**, original source-head direct firsthop gaps still **0**, native source residual 29. All original teacher merges remain dependency-closed and in original order. Result is exploratory, no trained student.

**Fast pretokenizer ablation** preregistered in Git 16f74d01: changing only this hybrid's input pretokenizer from Mellum's native Digits + ByteLevel regex to a simple ByteLevel(no_regex) gave new SHA **b86adec9f44c0ecbe830afeed189010fb9e43daf7af58971100d4f1f5dafabfb**. The complete vocab token-ID→raw-bytes mapping, original teacher BPE merges, ByteLevel decoder, EOS/PAD and max 16 bytes are unchanged. Paired source-only native WRX encoding: **1.82469× median host throughput**, **+0.022836%** student tokens, **−0.05443 pp** source-boundary C_s. Independent verifier passed all 2,331 source-tune rows and Unicode roundtrip. Research gates passed. No real teacher-logit scoring, student model training, or physical N64 demonstration. Do not auto-promote either hybrid.

**Nine student vocabulary-only big-endian decoder tables** generated on WRX and independently verified against all 16,382 ordinary source ID-to-byte mappings per tokenizer (six active students plus three Mellum alternatives). Output is big-endian 4-byte offsets and packed raw byte vocabulary, not an input tokenizer encoder nor linked/booted N64 ROM. Private binary directory `F:\Tensor64\teacher_candidates\t64-ascii16k-decoder-rom-20261102-run01`, safe aggregate `N64_BE_DECODER_ROM_AGGREGATE.json` SHA **49eb896cd63205ee531e59895c0db6dcb5ac9485d885003bef0cf2a3b6ad5906**, independent audit SHA **381bbf7299d7594f0dd600f13e9f39973a7349a57b5255a903c2ecbbbdf42f93**. All nine tables **163,824–169,634 bytes** total, including the ~64KB offset index. This bounds a decoder table footprint, NOT the encoder, native model head, or physical N64 speed.

Native WRX four-way Mellum encoder profile over 2,331 reused groupblocked research examples: original Mellum V2 **2.908 MiB/s**, new-piece max-16 **3.057 MiB/s**, native-merge unbounded **1.667 MiB/s**, native-merge capped **1.654 MiB/s** median source raw-byte encoding through the Python/Rust host binding. This is host performance only; fast no-regex ablation's separate paired 1.825× result suggests a practical pretokenizer optimization. Source-only result `WRX_MELLUM_ENCODER_HOST_PROFILE.json` SHA **f755a45e424a2abe8f35239ce6ebe6098365f0a9f63eddd7bfbb9f53ecc059d6**.

The original selected Mellum V2 SHA cd8250ba... and every other selected teacher-specific student remain unchanged; these are additional candidates. Source data rights do not authorize LM weights. No GPU ran: the unreviewed two nvlddmkm Event153 Level2 records continue to block CUDA admission; GPU0 DeepSeek and all original sessions/leases are preserved.

## New native-teacher Mellum merge-closure challenger, fully executed on WRX80

**Preregistered and committed before outcomes:** Git **4432c4b7**, MELLUM_MERGE_CHALLENGER_PREREG.md SHA **ed2c4e6b1619c2cfb31960b0d17b659a86afbe144ad1117521f6a6b51e8f0a66**. Native original 98,013 teacher BPE merges included 90,841 reachable raw-ASCII merges; three predeclared original native-merge selection profiles were tested against the selected native-piece-trained Mellum V2. The best was **source-emission-weighted dependency-closed merge selection**, chosen on original 2,331 group-blocked design-tune examples, not web/Wikipedia. It retains original teacher pretokenizer and exact original-source merge ancestry/rank order, with its own 16,384-ID ASCII student vocabulary.

| Native-merge variant | Design-tune teacher boundary C_s | Student tokens vs previous selected Mellum V2 | Student-shorter-than-teacher docs | Gate |
| --- | ---: | ---: | ---: | --- |
| Rank-order source-merge prefix control | 86.9890% | +5.0397% | 0 | Fail |
| Length-weighted dependency closure | 89.2806% | +2.2853% | 0 | Pass |
| **Frequency-weighted dependency closure (selected challenger)** | **89.9221%** | **+1.5612%** | **0** | **Pass** |
| Earlier Mellum V2 new-piece student | 89.2407% | baseline | 16 | Reference |

New candidate SHA **6e89bdf726ef7582a728ed9df938c29533f26b0ba62bb74c9cf8cf3c2b46c5a7**. The full JSON is private write-once at WRX F drive, not in Git. Independent WRX native verifier **INDEPENDENT_NATIVE_MERGE_CHALLENGER_OK** confirmed original teacher merge/subgraph exactness, EOS/PAD, all 256 bases, all 16,126 raw-ASCII merges, byte roundtrip and every design-tune count. A separate 98,304-original-output-ID structural map showed **0 missing first-hop student IDs, versus 537 in the current V2**; 29 original source residual classes unchanged. Post-frozen and previously exposed source panels show web alignment **88.3804→89.0975%** (+0.7170 pp), Wikipedia **85.6886→86.6506%** (+0.9619 pp) at **+1.708% / +2.077% student tokens** respectively. This is stronger structural evidence, not trained transfer quality. The original selected V2 is **not replaced or deleted**.

See [complete six-teacher comparison and methods](SIX_TEACHER_COMPARISON_20261102.md), with the three new aggregate safe receipts and independent source/first-hop checks under MELLUM_MERGE_CHALLENGER_*.json. No GPU or paid inference was launched for this experiment; original source research-only rights apply and earlier web/wiki are not fresh lockboxes.

## Three new full native-output-head byte-prefix maps

| Source teacher | Native classes checked | Native residual classes | New student IDs lacking direct first-hop | Map SHA256 prefix |
| --- | ---: | ---: | ---: | --- |
| Mellum2-12B-A2.5B-Instruct | 98,304 | 29 | 537 | b49ef9aa8cb2 |
| Gemma4-26B-A4B | 262,144 | 24 | 360 | 6354e24e6de0 |
| Xing4.0-29B-A4B | 131,072 | 24 | 382 | 1fef31bcb2b4 |

Total **491,520 native output classes** partitioned into own student ordinary IDs and explicit analysis residual 16384. Student EOS0/PAD1 have zero native incoming assignments pending true source stop policy. All source ID maps are original private research-only artifacts, not Git/Paperclip deliverables. Safe aggregate GEOMETRY_AGGREGATE.json SHA256 **654609ccf514797c72010b821cac8deb7936df82c2d4ce56fda38ee16f7741d5**.

**Independent full-ID audit:** INDEPENDENT_AUDIT.json SHA256 **27ab70fe5a91536882c0aeb6a5f4393756c319ccb970f06a2dd7734db93bf35a**, independent raw-prefix dictionary oracle over all 491,520 source output IDs, plus 713 original research-only ASCII emitted-document checks. Mellum and Gemma had **zero** actual emitted piece/prefix mismatches; Xing had **713 mismatches among 150,642 emitted source tokens**. All 713 were independently explained as the SentencePiece **single synthetic leading space at document start** with zero other context normalization discrepancies on that sample. Context oracle receipt XING_CONTEXT_AUDIT.json SHA256 **74237009e4b8aec68d16da9958698959ef485e0c6c2bb9021dd23985c46bfbb5**. This narrow corpus finding does NOT establish general BOS, end-of-turn or full context correctness.

**Scientific qualification:** Source-byte prefix maps are structural one-hop approximations. They do not give exact arbitrary student token probabilities, do not account for multiple native continuation steps and must not be used as real KD targets before post-trained source tokenizer/normalizer, EOS/EOT and real normalized full-logit scoring are qualified. Native source normalization controls have deliberately NOT been mapped to student EOS0 or PAD1.

## WRX-native tokenizer optimization result: Mellum2 max-16

New hypothesis preregistered **before training results** in STUDIO_PREREG.md (Git d86487e1, SHA256 afca851649ff9c6ec27de5e09cba536feecab11c5f999dcac150c808e3546f2c). Original independently optimized Mellum student SHA cd8250ba... was preserved. Ran Rust Hugging Face Tokenizers 0.22.2 on WRX Windows CPU in private isolated Python3.12 venv with Rayon<=6 and BelowNormal priority, over **6,848 sampled source training documents / 1,564,512 replicated native-piece examples**, drawn only from frozen source-role-blocked 20,499 design TRAIN. Tuning uses original separate 2,331 design TUNE, NOT independent fresh acceptance.

| Metric | Original selected Mellum student | New max-16 challenger |
| --- | ---: | ---: |
| Maximum ordinary raw byte-token length | 48 | **15** |
| Teacher-boundary C_s (design tuning) | 89.24070% | **89.21339%** |
| Total student tokens on matched design tuning | Baseline | **+0.02925%** |
| Documents student used fewer tokens than teacher | 16 / 2,331 | **15 / 2,331** |

New student full tokenizer SHA256 **a55c7afac9a28db93621c76bc223cbbfea68c9921e8f747a90298fc7c4dd0c49**. Private create-only file on WRX at F:\Tensor64\teacher_candidates\t64-tokenizer-studio-max16-20261102-run01\Mellum2_MAX16_ASCII16K_STUDENT_UNTRAINED.tokenizer.json. Original WRX private aggregate SHA256 **e1f1b319d08959d91e79624f50ddaa6143984f0ab45ca07654a04bad90882c62**; the committed line-ending-normalized MELLUM_MAX16_WRX_AGGREGATE.json is semantically JSON-identical with SHA256 **e68011ead566aca77640e3a5ea10615b7a73175dd988bc3d10323cbfb02c6c2d**. Independent WRX verifier returned **INDEPENDENT_WRX_TOKENIZER_STUDIO_OK**, confirming exact source-group frozen tuning counts, original new/student SHA, all 16,384 student IDs, ASCII learned-only merge contract and raw-byte reconstruction. The preregistered structural gate passed; **no trained student quality winner or new default selection is established**. Max-16 is a promising, cheap Pareto option for future CE/KD testing, not a replacement of the original selected Mellum unless source-clean confirmation earns it.

## GPU and fallback numerical test

**GPU2 expected device:** WRX RTX3090, GPU-67dee5f9-d668-a5de-60c4-44fc348051f3. Physical occupancy 0MiB, idle, and canonical GPU2 lease free at preflight, Tensor64 queue empty and PAUSE_ALL absent. However, before CUDA initialization the safety gate rejected two **unreviewed nvlddmkm Event 153 level 2 records:** Windows record IDs **1310305 at 2026-11-02T18:11:58Z**, and **1307116 at 2026-11-02T05:31:36Z**. These are not covered by the supervisor's existing narrowly approved event-record exclusions. No CUDA test, model load, lease acquisition, paid inference or policy override occurred. The separately reviewed hardware-event disposition is a real prerequisite, not a code issue to suppress.

**Useful fallback completed on WRX CPU:** mass_reference.py tested **9** independent nonuniform synthetic full-native-head distributions across Mellum/Gemma/Xing and 3 temperatures. Every full source probability was either placed in a student ordinary ID or explicit residual; total mass 1 within tolerance, zero unqualified student EOS/PAD, finite nonzero residual. Original WRX private CPU aggregate SHA256 **5d92cd06fbd19b8d60f191a1e19f44e53456944073bbbf3f599950eaaeb4b587**; committed normalized WRX_CPU_FULL_HEAD_MASS.json semantic-equivalent SHA256 **131811421fea9bd6f8f13eef885080f1b71398c85811b5437bc7cc6c475d23ab**. This is synthetic CPU full-head correctness, **NOT CUDA performance or real teacher posterior evidence**. gpu_projection.py is ready for a new, admitted one-shot after the driver-event review; do not auto-retry blindly.

## Next owner/agent action

Use the current six-teacher registry, with Groot parked. Keep all source-tokenizer and student JSON artifacts private through >=November 30. Data Lead establishes a rights-qualified, publisher/semantic-disjoint TRAIN and fresh lockbox; model admission owner separately reviews the two Event153 GPU2 records and qualifies exact teacher native source/no-thinking/EOS/fidelity and full 24GiB residency. After that: one-shot GPU exact full-head synthetic pass, actual normalized teacher posterior at source-clean positions, exact or bounded multi-native continuation/EOT, compare original Mellum versus max-16 on equal-byte/equal-FLOP CE/KD student training, and finally physical N64 committed tokens/s. No frozen-Ultra-only recommendation, standing teacher inference reservation or new Mission.
