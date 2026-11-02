# Synthetic PyTorch SDPA causal-suffix control (WRX80 CPU)

November 2, 2026. This is a **SYNTHETIC CPU control**, not a real model run, C1 score, student-quality test, or proof of correctness of either native/HF inference backend.

## Question

HF LFM2.5 posttrained BF16 CPU eagerly scored two post-hoc C1 cases identically under full and exact-prefix inputs (L1 0, 0). HF CPU SDPA changed full versus prefix for one case (L1 **0.091853**) and changed eager versus SDPA for both (L1 **0.269077 / 0.101320**). Native Q8 also showed shape-dependent output. Are those differences a direct failure of PyTorch's causal SDPA primitive, or must we inspect model-specific dispatch/precision/expert grouping?

## Method

The actual pinned installed PyTorch CPU SDPA primitive (torch 2.11.0+cu128) was probed with **24 synthetic cases**: 8 deterministic Gaussian BF16 seeds × full sequence lengths 64/128/256, with LFM-sized 32 query heads and head dimension 64. Every case used the same 25-token target prefix, a changed-content suffix of identical length, and an exact-prefix-only input. Tests compared `is_causal=True` with an explicit lower-triangular mask and a separate FP32 manual causal oracle. A noncausal comparison against the changed suffix was the positive control. The output is a *hidden-state attention vector*, not 128K teacher probabilities or logits.

| Primitive-level comparison | Observed maximum absolute target-element difference |
| --- | ---: |
| CPU causal SDPA full vs exact prefix | **0.00390625** |
| CPU causal SDPA same-shape changed suffix vs original | **0** |
| CPU SDPA causal flag vs explicit triangular mask | **0** |
| CPU SDPA vs FP32 manual causal softmax (cast BF16) | **0.0078125** |
| Noncausal changed-suffix positive control | **minimum 0.51171875** |

All 24 positive controls passed. The causal primitive did **not** show a changed-future-content effect in these synthetic tests. There was a small shape-dependent BF16 numerical difference. This narrows but does not settle the real full-model result: the model includes local causal convolutions, multi-layer MoE expert routing/batching, LFM attention-mask dispatch and 128K-class head. If full-weight SDPA's same-shape suffix changes its earlier target, investigate model-level causality; if not, investigate shape-dependent BF16 expert batching/accumulation and attention kernel dispatch.

## Original failures and final success

- Initial attempt stopped on the intended noncausal positive control because it *permuted K and V together*. Unrestricted attention is invariant to a matched permutation of key/value pairs; that is a faulty fixture, not a model failure.
- Second attempt used actual changed suffix values, but generated a JSON file and then rejected its own tuple-to-array serialization readback. Its output was retained unmodified as `...CPU_SDPA_SYNTHETIC_20261102_02.json` and is not accepted.
- Corrected code used **negated suffix K/V tensors** and explicitly serializable arrays. The create-only v3 output passed positive controls and byte-exact JSON readback.

**Accepted synthetic V3 receipt:** `CPU_SDPA_SYNTHETIC_V3_RESULT.json` SHA-256 **`4bb3f87797e64e371d0542b867cc4d02a2b54dc3cb7322370d84c69c10327c8c`**, copied unchanged from WRX80 `F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\CPU_SDPA_SYNTHETIC_20261102_03.json`. No model weights, GPU lease or private text touched. Keep the full original failed run evidence and accepted result until at least November 30, 2026.

## Suggested next model-specific acceptance

The frozen CPU BF16 suffix-content experiment on real LFM weights should:
- Reuse source-pinned original two C1 cases, unchanged prefix IDs and checkpoint, and verify old eager/SDPA controls;
- Compare within **same full length**: original versus changed post-target token content, with at least one negative noncausal control;
- Log actual CPU SDPA invocation and optional per-layer target hidden-state changes; distinguish same-length changed-content dependence from full-vs-prefix numerical shape dependence;
- Recheck physical free RAM before loading the 16.9 GB BF16 model and require **at least 64 GiB remain available after allocation**, not just before; do not displace live DeepSeek or shared agents;
- Record result as POST HOC C1 SCORING ONLY/UNCLEAN, not exact cross-tokenizer likelihood, training eligibility or GPU correctness.

Physical WRX80 memory at one intervening check was ~67 GiB free while DeepSeek actively used GPU0, so a fresh full-model CPU job could breach the existing 64 GiB floor. The small synthetic control was deliberately used instead.

Paperclip ownership: SCO-414 Training owns model-specific source-guarded scoring, SCO-396 Lead integrates. Nothing here clears the prior Q8 branch acceptance gate or changes original model/output data.
