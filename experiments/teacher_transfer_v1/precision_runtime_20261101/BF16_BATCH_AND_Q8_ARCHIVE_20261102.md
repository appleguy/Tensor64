# Source-pinned LFM2.5 post-trained BF16 batching and Q8 parity: immutable research archive

**Independent 2026-11-02 reconciliation of existing November 1 experiments.** This is an offline readback of original GPU2 RTX3090 artifacts, not a new GPU run, model load, training sample, inference permission or source-clean claim. The **November 2 active teacher registry parks LFM2.5-8B**; retain this evidence solely as a scientific control. Authoritative active teacher selection is in `teacher_registry_v1/TEACHER_MODELS.json`.

## Original source lineage

- Official post-trained LFM2.5-8B-A1B original BF16 safetensors SHA256: `c9b9e3c4b3be50b576e6da8c02de1b4223614ffe131d812abf92bb84421f6217`.
- Original 26-context, 660-row C1 request SHA256: `ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9`.
- Original 660 × 128,000 full native BF16 reference `BF16_FULL_NATIVE_128K_LOGP.bin` SHA256: `0fcbd78a8ac1757e94161fae8ba4bf5f662cefac8bec797b0931a0745bdf44aa`.
- Original BF16 model used 2 CPU threads, below-normal process priority and GPU2 RTX3090 UUID `GPU-67dee5f9-d668-a5de-60c4-44fc348051f3`. Its managed supervisor reported exit 0 and canonical GPU2 lease release; the original run is complete, not currently running.
- **Input role:** C1 teacher-scoring-only source panel, HOST / UNCLEAN. No independent global source-family/all-turn disjointness certification. Do not use for student training or lockbox.

## Measured GPU batching experiment

Same 660 full native 128K rows and reference for all methods. Numbers are the **original completed native receipts**, not new measurements.

| Score geometry | Batch | GPU forward calls | 660-row throughput, positions/s | Speedup vs same experiment's batch 1 | Worst full-logp error vs BF16 original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Right-padded batch geometry | 1 | 26 | 208.7604 | 1.000 | 0 |
| Right-padded batch geometry | 2 | see receipt | 275.4028 | 1.319 | **6.5664 nats** |
| Right-padded batch geometry | 4 | see receipt | 348.0717 | 1.667 | **6.3340 nats** |
| **Exact same-length grouping** | 1 | 26 | 183.0587 | 1.000 | 0 |
| **Exact same-length grouping** | 2 | 20 | 201.6159 | 1.101 | **3.728973 nats** |
| **Exact same-length grouping** | 4 | 20 | 204.1953 | 1.115 | **3.728973 nats** |

The exact-length worker groups source contexts **only when original native input lengths match**; it still passes an all-ones attention mask. Thus the ~3.73-nat deviation survived removal of inter-sequence padding. This **rules out a simple padding-only explanation for these observed failures**, but does not identify the underlying model/backend cause. The benchmark rows are from matched source IDs; differences remain too large for authoritative KD targets. Both batch-2 and batch-4 must remain **rejected**. The differing batch-1 throughput baselines are from separate runs and must not be pooled as a controlled speed comparison.

Exact-length original WRX artifact root:
`F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\BF16-EXACTLEN-BATCH-20261101-02`.

- Original result: `SCORING_OUTPUT/BATCH_RECEIPT.json`, SHA256 `b909fc121f38a904df5a1d9cbd5b4103c6940137dcfd5e6583a2d86aec563690`.
- Original supervisor exit: `SUPERVISOR_END.json`, exit 0, leased GPU2 released; no replay occurred here.
- Original source file SHA256: `a40bfb3333b3df03a38d97714b3c879d00f99f56b22d784fa839b4b886179680`. **Exact byte-for-byte executed source** is in this repository as `BF16-EXACTLEN-BATCH-20261101-02_WRX_EXECUTED_V2.py` (retrieved over the existing authenticated host SFTP transport; no original file overwritten). The earlier Mac preparatory copy has a different SHA and is not represented as the executed source.

## Correctness-preserving vector transfer optimization

The previously completed **26 context-level GPU-to-CPU transfers** (rather than 660 per-position transfers) preserved all original full native BF16 log-probability values, with 1.01613× end-to-end measured scoring-loop speedup (approximately **1.6%**) in repeated source-matched trials. This is the only throughput change in this archive that retained exact output equivalence.

Source aggregate `BF16-PERF-20261101-01_SCORING_OUTPUT_PROFILE_RECEIPT.json` SHA256 `ae55e32dacc42013f7b5ce170e518a3ec2b723546f42b5008a4b3e45301b3082`.

Prior padded-batch aggregate `BF16-BATCH-20261101-01_SCORING_OUTPUT_BATCH_RECEIPT.json` SHA256 `571e910a20e88b9201a4319e04baba122733b620c508110df7943071cbd18c9b`.

## Official post-trained Q8 source compatibility

The independent Unsloth post-trained `LFM2.5-8B-A1B-UD-Q8_K_XL.gguf` source pin was SHA256 `3e3df81ea436475a727905f01968069f0d2b4bc361b831f10d9137b004c3c395`, with **26 of 26 native C1 context token-ID sequences matching** the official post-trained HF tokenizer (SHA `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41`). This establishes tokenization geometry, not teacher quality or model permission. The source receipt contains per-context private hashed IDs and intentionally remains **untracked** at `COMMUNITY_Q8_XL_POSTTRAINED_PARITY_001_RECEIPT.json`. Its original SHA256 is `3c4fad49ff05c8ef0f2c6aedea48d1d3cfe9b53d410df18cabe7023230fb5913`.

## Follow-up and retention

1. For any future source-authorized BF16 teacher scorer, use **batch 1 or the independently exact vectorized transfer**, not the rejected batched outputs.
2. When diagnosing LFM2.5 inference numerics, isolate operator/backend/causal masking differences with independently retained full distributions. The later SCO-414 CPU eager-vs-SDPA results are exploratory, confounded by implementation/device, and cannot retrospectively certify these batches.
3. The current active teacher registry supersedes the LFM2.5 shortlist; no new LFM loads, no previously retired Qwen, no <Q8 teacher launches, no cross-GPU model splitting or CPU expert offload without a newer explicit owner direction.
4. Keep the original private source receipts, historical scripts and external score binaries intact at least through November 30, 2026. The tracked sources here include no original C1 prompt text, per-context IDs, teacher logits or student model weights.

**Evidence scope:** Historical BF16/Q8 experiments independently checked from existing artifacts on 2026-11-02. No new inference, no GPU lease and no model service modification.
