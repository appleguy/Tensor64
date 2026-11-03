# Three additional teacher-specific optimized ASCII16K students, executed 2026-11-02

**Existing Tensor64 SCO-396 Mission. Research-only, CPU tokenizer design.** Active research teachers now Nemotron3.5, Qwen3.6, LingTiny, plus NEW Mellum2 Instruct, Gemma4 26B A4B and Xing4.0 29B A4B. Groot remains parked and its original completed artifacts unchanged.

## Original teacher-native tokenizer signatures, downloaded privately

| Original teacher | Native classes | Native format | Original native tokenizer SHA256 |
| --- | ---: | --- | --- |
| JetBrains Mellum2-12B-A2.5B-Instruct | 98,304 | ByteLevel BPE with digit pretokenizer and trimmed offsets, EOS28 | 58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a |
| Google Gemma4-26B-A4B | 262,144 | BPE with U+2581 normalization and ByteFallback, not ordinary HF ByteLevel | 12bac982b793c44b03d52a250a9f0d0b666813da566b910c24a6da0695fd11e6 |
| Xing4.0-29B-A4B | 131,072 | SentencePiece BPE with identity/dummy-prefix, user-defined textual digit/newline pieces and EOS2 | fdcbbfdf8655a2e8b8a9fe478de0e9347e857c9b043f9752d04ed660286c3ac5 |

Original native source probed on existing 713 strict ASCII research-only documents, all whole-text decodes exact: Mellum 148,914 teacher tokens, Gemma 145,479, Xing 150,642. Mellum trimmed token offsets omit some whitespace yet per-token decoded bytes exactly reconstruct all 713. Xing USER_DEFINED digits/newline are ordinary textual content, not forbidden control pieces. Source SHA-pinned probe SOURCE_PROBE.json SHA256 6955d103a464c22edf4cb58eb4590eda62839e1284ae362cb0640e390fb74bea.

## Three distinct NEW student BPE vocabularies

Preregistered PLAN.md committed as 16b6964d before outcomes. Exactly 20,499 source-group-blocked design TRAIN and 2,331 design TUNE. Separate model-specific native-teacher-emitted-piece training per teacher, two fixed ByteLevel regex/no-regex profiles, with separate source-family weights. All three chose **no_regex** by design-tune objective. Every new student has exactly 16,384 contiguous IDs: EOS0, PAD1, 256 ByteLevel base bytes, 16,126 ordered learned raw-ASCII-only merges. Reconstructs Unicode exactly with byte bases, while every learned multi-byte piece forbids byte >=0x80 (including CJK, emoji and accented learned sequences). Native source weights, tokenization and output IDs unchanged; student language-model heads/embeddings untrained.

| New optimized student | SHA256 of private full tokenizer | Design-tune teacher-boundary C_s | Student/teacher tokens | Documents student shorter |
| --- | --- | ---: | ---: | ---: |
| Mellum2 | cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582 | 89.2407% | 1.09441x | 16 / 2,331 |
| Gemma4 | 993688f8b6d53832e2e81df5c2dd7f3c5976ecdf7736a977f2f14e3eb6235f83 | 88.7346% | 1.12268x | 0 / 2,331 |
| Xing4 | 1a9c8a3cdeca1e20388ad1b205fe06f8e2ba7963dddfa9536b7f16d2c18553c2 | 91.2496% | 1.08852x | 1 / 2,270 source-exact texts (61 excluded) |

Reused/exploratory web diagnostic C_s Mellum **88.3804%**, Gemma **87.4957%**, Xing **90.5356%**. Reused/exploratory Wikipedia C_s Mellum **85.6886%**, Gemma **83.8084%**, Xing **87.7101%**. Web student/teacher token ratios: Mellum 1.103, Gemma 1.138, Xing 1.096. These web/Wikipedia source families were ALREADY VIEWED in previous tokenizer development, not fresh lockbox proof, and C_s measures boundary overlap, NOT full source model posterior probability or trained student quality.

**Independent verification actually executed:** THREE_NEW_ASCII16K_STUDENTS_INDEPENDENT_OK. Separate verify_students.py independently rechecked student SHA, 16K IDs, ByteLevel alphabet and dependency closure, forbidden raw non-ASCII merged pieces, Unicode fixtures, and native/student token totals for original 713 research texts. Xing independently qualified 698/713 with 15 excluded for native-piece span fidelity, exactly matching original optimizer. CPU source-only, no GPU or inference. Safe aggregate RESULTS.json SHA256 **86dd9d06c1313ccbba7ee43b1a20bcbe420f5925a390ab891b29ff3ad4c6f311**; full new BPE JSONs and original models remain privately create-only under /Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_expansion_20261102/selected_optimized_ascii16k_v1_run01.

## Token-count monotonicity hypothesis

No, customizing a student vocabulary alone does not guarantee N_student(text) >= N_teacher(text) on ALL texts. Whole-document token averages greater than 1 do not prove per-document inequalities. A refinement-constrained *encoder* that first runs the teacher's own original tokenizer and encodes each exact native output piece separately with the selected student BPE guarantees N_student >= N_teacher on accepted source texts. Our source-only experiment did this: zero refinement-encoding violations; additional student token cost on design TUNE against standalone student: Mellum **1.65%**, Gemma **0.11%**, Xing **0.15%**. This is a diagnostic/oracle, NOT standalone N64 deployment, because it retains original teacher source tokenizer/runtime. Native Gemma and Xing preprocessing differ significantly from ByteLevel, so a generic teacher merge-subset by itself does NOT ensure universal monotonicity, exact native EOT or EOS parity. The inequality alone does NOT guarantee every student ID has a one-step incoming teacher native token (suffix/multi-token and longest-prefix shadow issues).

## Candidate weights, source data and next steps

- **Mellum publisher Q8_0 GGUF downloaded AND SHA verified WRX** at F:\Tensor64\teacher_candidates\mellum2_12b_instruct_q8_v1\Mellum2-12B-A2.5B-Instruct-Q8_0.gguf. Publisher repo revision ca884a3b27edd688fd942c982e6b622e76cc3514, file size **12,925,416,096 bytes**, exact SHA256 **273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2**. Reported quant KL ~0.016 BF16 on Wikitext-2 is publisher-only, not independently accepted. No teacher inference or VRAM resident trial.
- **Gemma** existing WRX Q4_K_S 15,464,808,448 bytes, under F:\Tensor64\teachers_bakeoff_20261023\gguf\gemma-4-26B-A4B.Q4_K_S.gguf; no new model or quant fidelity run. Published Gemma Q5_K_M ~19.2 GB requires fresh full-residency gate.
- **Xing** official publisher IQ4_NL ~20.1GB and IQ4_XS ~18.3GB options identified, neither staged or model runtime qualified; source SentencePiece file only. Xing has agent-oriented emphasis, and Mellum code/software-engineering emphasis; both should be judged by GENERAL language teacher quality because Groot was parked for agent-focus.
- **Mellum data:** JetBrains public report and May 2026 training-content summary describe ~10.65T pretraining tokens, ~117B long context and ~47B Instruct SFT, plus ~260,500 RLVR prompts and large publicly accessible upstream data families. **No complete, exact downloadable replica of Mellum original 10.65T dataset or its complete membership has been verified.** Source descriptions/recipe and some upstream datasets are available, subject to independent rights and source-role checks.
- **Next:** build three entirely separate original native head -> their own new student 16K byte/stop/residual adapters (98,304 / 262,144 / 131,072); source-native EOS and no-thinking validation before real scoring; test exact or bounded multi-token continuation plus EOT 257-event, posterior-aware vocabulary optimization and monotone/refinement oracle; use fresh source-family/semantic-disjoint rights-qualified evaluation before any student head training.
- **Tooling:** Hugging Face tokenizers BpeTrainer, pre_tokenizers.ByteLevel, source-piece training, dependency-closed original-merge graph optimization and ByteLevel inverse raw-byte classification; native SentencePiece for Xing; Hugging Face original Gemma tokenizer and its normalization; optional tiktoken for compatible byte-level experimentation only. Preserve exact original special IDs and remaining EOS/multistep mass. No trained student quality / N64 physical throughput claim.

These results are exploratory research only. Never copy full student tokenizer JSON, private text, per-ID maps or logits to Git/Paperclip. Preserve originals through at least November 30, 2026. Standing local inference slots remain limited to separately admitted GLM/DeepSeek; all new teacher loads require original owner/GPU admission, no offload or paid services.
