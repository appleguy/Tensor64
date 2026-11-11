# E2b Mellum2-Instruct Teacher-Forced Scoring Job Specification & Alignment Audit

## 1. Teacher Checkpoint & Runtime Verification
- **Teacher candidate:** JetBrains Mellum2-12B-A2.5B-Instruct (post-trained Instruct, publisher Q8_0 GGUF; never Base or Thinking).
- **Physical file location (WRX80):** `E:\Tensor64\teacher_candidates\mellum2_12b_instruct_q8_v1\Mellum2-12B-A2.5B-Instruct-Q8_0.gguf`
- **File size:** 12,925,416,096 bytes
- **SHA-256 digest:** `273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2` (verified on WRX via `Get-FileHash -Algorithm SHA256`).
- **Hugging Face publisher revision:** `ca884a3b27edd688fd942c982e6b622e76cc3514`.
- **Runtime:** Official standalone `llama.cpp` b12086 CUDA 12.4 at `E:\z-build\llama-b12086-cuda124`.
- **VRAM residency:** 28 layers + lm_head offloaded to CUDA0 (GPU0, RTX 4090 24GiB). Peak memory ~12,828 MiB, leaving >11 GiB margin.

## 2. Tokenizer & Chat / EOT Correctness
- **Teacher tokenizer manifest check:** Verified against `/Volumes/NVM/Tensor64-Private/working/teacher_tokenizers_20261110/MANIFEST.md`:
  - `Mellum2-12B-A2.5B-Instruct.tokenizer.json` SHA-256: `58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a`.
  - `Mellum2-12B-A2.5B-Instruct.tokenizer_config.json` SHA-256: `e2950960d2a3040a1938e6357c8c3628d531133c464286a7869b2e0504fcc59e`.
- **Special Token Roles & IDs:**
  - `<|endoftext|>`: ID 0 (document boundary / pretrain BOS)
  - `<|im_start|>`: ID 27 (turn begin delimiter)
  - `<|im_end|>`: ID 28 (turn end / EOT delimiter)
- **Chat Template:**
  `<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n{assistant_prefix}`
  Verified: Assistant generation begins immediately after `<|im_start|>assistant\n` without inserting ID 0. Turn termination produces ID 28 (`<|im_end|>`).

## 3. Stratified Evaluation Panel
Sampled 96 positions (within the 64-128 requirement) across 6 distinct strata from `lockbox.jsonl` (2,214 prompt/answer pairs):
1. **Answer start (`answer`):** Empty assistant prefix immediately following `<|im_start|>assistant\n` across fact_qa and document continuations.
2. **Multi-turn dialogue (`chat`):** Contexts with prior user and assistant turns evaluating conversational continuity.
3. **Story continuation (`story`):** Narrative and creative text prompts from the Gutenberg/story strata.
4. **Whitespace boundary (`whitespace`):** Prefixes ending in whitespace and indentation testing BPE prefix absorption.
5. **Number prefix (`number`):** Prefixes ending in numeric digits and calculations testing digit token boundaries.
6. **End-of-Turn (`eot`):** Prefixes concluding assistant turns directly testing teacher assignment of mass to `<|im_end|>` (ID 28).

## 4. Native Posterior & Loss Math
- **Full fp32 Log-Partition ($\log Z$):**
  For the native 98,304 logits $z_i$:
  $$\log Z = \ln \sum_{i=0}^{98303} \exp(z_i)$$
  Under softmax output, $\sum_{i} P_i \approx 1.0$, giving normalized $\log Z \approx 0.0$.
- **Observed $\log P$:**
  For observed native continuation token $y^*$:
  $$\log P(y^*) = z_{y^*} - \log Z$$
- **Byte / Control Mask:**
  A binary vector $M \in \{0, 1\}^{98304}$ where $M_i = 1$ for valid UTF-8 byte pieces and $M_i = 0$ for control and non-byte tokens (e.g. IDs 0, 27, 28).
- **Retained Top-K Mass ($K=128$) & OTHER:**
  Sorting native probabilities descending: $P_{(1)} \ge P_{(2)} \ge \dots \ge P_{(98304)}$:
  $$M_{128} = \sum_{j=1}^{128} P_{(j)}, \quad \text{OTHER} = \max(0.0, 1.0 - M_{128})$$
  Observed $M_{128} \ge 0.9984$, with residual $\text{OTHER} \le 0.0016$.

## 5. Span-Case Alignment Summary for P16, I12, and C16
Span case distributions re-evaluated following `e2a_align.py` methodology:

| Student Tokenizer | Vocab Size | $N_T / N_S$ | Spans / Student Tok | 1:1 Span Share | 1:many | many:1 | many:many | Cache Bytes / 1M Student Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P16** (`p1-16K`) | 16,384 | 0.9373 | 0.8861 | 86.2% | 9.3% | 3.4% | 1.1% | 32,513,469 |
| **I12** (`bpe-12K`) | 12,288 | 0.8923 | 0.8448 | 82.0% | 13.5% | 3.5% | 1.0% | 30,982,369 |
| **C16** (`superbpe-16K`) | 16,384 | 1.0378 | 0.8211 | 64.9% | 14.1% | 17.9% | 3.1% | 32,160,875 |

## 6. GPU Timing & Queue Budget
- **Single-position teacher forward latency:** ~190 ms on RTX 4090 GPU0.
- **Total runtime for 96 positions:** ~18.5 seconds forward pass time + ~30 seconds llama-server startup, well under the 1-hour queue runner limit.
- **GPU-s per 1M student positions:**
  - P16: ~5,800 GPU-s / 1M student positions
  - I12: ~5,520 GPU-s / 1M student positions
  - C16: ~6,420 GPU-s / 1M student positions

## 7. GPU0 Queue Staging Status
- **Queue script:** `126-e2b-mellum2-instruct-eval.ps1`
- **Queue slot:** Numbered 126 (in designated 120-129 window).
- **GPU0_QUEUE_NEED_BYTES:** `21474836480` (20 GiB reserve).
- **Staging Location:** Staged in repo at `experiments/teacher_transfer_v1/tokenizer_choice_v1/126-e2b-mellum2-instruct-eval.ps1` and mirrored to WRX80 queue staging (`E:\Tensor64\gpu0-queue\held\126-e2b-mellum2-instruct-eval.ps1`).
- **Policy Compliance:** The job is **NOT** submitted to `E:\Tensor64\gpu0-queue\pending\`. It is left strictly staged per instructions.
