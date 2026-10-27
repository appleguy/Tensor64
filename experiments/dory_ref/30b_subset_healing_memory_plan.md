# Nemotron-H 30B subset-healing memory plan

## Decision and scope

**Current decision:** begin with T1 head-only healing over cached student-tokenized final post-norm states. Do not start embedding or LoRA healing until the single-block forward/input-gradient path is qualified on the target Windows/PyTorch stack. This is the S2 recommendation in [the co-design plan](../../docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md#5-retraining-the-checkpoint-for-the-16k-tokenizer-goal-thread-3/5c-sol-s2-proposal-desk-analysis-state-t64-lanes-night-20261027-sol-s2answer-md-can-the-30b-be-healed-on-two-24-gb-cards).

## Model facts

The local model index reports 31,577,937,344 parameters and 65,842,365,568 tensor bytes. The architecture has 23 Mamba-2 blocks, 23 MoE blocks, 6 attention blocks, hidden width 2,688, 128 routed experts per MoE, top-6 routing, and expert width 1,856. The routed expert stacks contain:

```text
23 × 128 × 2 × 2,688 × 1,856 = 29,374,808,064 parameters
```

At BF16 this is 54.715 GiB. Transformers represents these routed weights as raw 3-D parameters; standard bitsandbytes replacement of `nn.Linear` does not quantize them. They must be exposed as individual `Linear4bit` projections before a 4-bit two-card run can fit.

## Cached-state and target storage

The final hidden state for each student-tokenized row is 2,688 × 2 = **5,376 bytes per token** in FP16: 5.376 GB per million student rows (5.007 GiB). The cache writer processes UTF-8 byte windows and writes bounded shards; it stores token ids and alignment metadata, not raw document text.

P1 preserves the full teacher softmax, scatters teacher probability to the first student piece, and normalizes conditional on mapped mass. To retain the full KL target without top-k truncation, the cache also stores one FP16 student-vocabulary row (16,384 × 2 = 32,768 bytes) for each aligned student row. The checked-in 1024-byte-window classifier measured 85,418 aligned rows out of 99,879 (85.52%); the cited lane result was 85.69% (14.31% unaligned), a 0.17 percentage-point difference that remains to reconcile. The corresponding `teacher_rows_with_student_boundary / teacher_rows` measure is 99.68%, matching the separate teacher-boundary coverage statistic. Use the generated row mask for training, and retain both denominators in result reports.

At 85.52% alignment, dense P1 targets add about 28.0 GB per million student rows; hidden states plus targets are about 33.4 GB per million rows before small metadata. Unaligned rows have no stored P1 target. The Stage A panel is about 99,879 student rows, so this dense-target cache is about 3.34 GB before shard/container overhead.

This is a deliberate disk-for-recompute trade: exact full-vocabulary P1 targets are available during head training without loading the teacher again. `max_rows_per_shard` bounds resident cache construction and training memory; it does not reduce total cache size.

## Trainable parameter memory

The 16K output matrix contains:

```text
16,384 × 2,688 = 44,040,192 parameters
```

The head trainer uses FP32 parameters, gradients, and Adam moments: approximately 16 bytes per parameter, or **0.65625 GiB per matrix**, plus small per-output-channel scale/bias state. T1 updates only the output matrix and per-output-channel scale/bias. It reads cached FP16 final states, so it performs no backward pass through the frozen backbone and needs no backbone activation checkpointing.

T2 additionally updates the input embedding matrix. If the output head remains fixed at the T1 checkpoint, add roughly another 0.656 GiB for embedding weights, gradients, and Adam state. If T2 also trains the head, budget about 1.3125 GiB for both matrices. T2 backpropagates through the frozen backbone to obtain input gradients; `no_grad` is invalid for this path. Enable activation checkpointing where the model implementation supports it. The tiny-block qualification script only establishes per-block forward/input-gradient behavior; it does not qualify full-model memory or throughput.

## Frozen-backbone planning envelope

For quantized parameter count `Pq`, higher-precision frozen count `Pf`, and quantization scale/metadata bytes `s` per group of `g` weights:

```text
W = Pq × (0.5 + s/g) + 2 × Pf bytes
```

Using 0.52–0.56 bytes per quantized parameter gives roughly 15–17 GiB for about 31B parameters before higher-precision exceptions. The planning allocation is 9–11 GiB of frozen weights per card for a balanced split. Replace this estimate with a real per-module inventory before the 30B run.

The S2 analytic checkpointed peak model is:

```text
peak_i = (9–11) + 0.656 + 2 + 0.1333B + 0.5B GiB
```

Here `B` is microbatch size. The terms are frozen weights, one trainable head matrix, an assumed 2 GiB runtime/workspace allowance, checkpoint boundary states, and an assumed current-block scratch allowance. GPU1 includes one FP32 logit tensor.

| Microbatch | GPU0 estimate | GPU1 estimate including logits |
|---:|---:|---:|
| 1 | 12.29–14.29 GiB | 12.35–14.35 GiB |
| 2 | 12.92–14.92 GiB | 13.05–15.05 GiB |
| 4 | 14.19–16.19 GiB | 14.44–16.44 GiB |
| 8 | 16.72–18.72 GiB | 17.22–19.22 GiB |

These are **analytic estimates, not measured peaks or a readiness certificate**. The 2 GiB workspace and `0.5B` scratch terms are assumptions. Keep 1.5 GiB spare: 23,040 MiB usable minus the spare gives a 21 GiB working ceiling. Uneven placement, extra LoRA state, full attention score materialization, or whole-bank dequantization can invalidate the envelope.

The pure-PyTorch Mamba-2 path can materialize FP32 tensors of shape `[B, 64, L, 128]`; each such tensor is 0.03125B GiB per Mamba block for `L=1024`, with several intermediates possible. SDPA can avoid explicit full attention scores. Do not promise batch-8 safety from the formula alone.

## Execution sequence and evidence boundary

1. Run `qualify_nemotron_h_blocks.py --device cpu` on the Windows environment to check pure-PyTorch Mamba, MoE, and attention input gradients.
2. Run its CUDA `--nf4-experts` option on the 4090 to check the NF4 `Linear4bit` expert adapter. Record package versions and the JSON report.
3. Write the student-tokenized cache, then train T1 and screen `T1 - native <= 0.030` bits/byte on the same Stage A windows.
4. Run paired continuation from the same T1 checkpoint: A = CE + aligned P1 KL; B = A + healed-head KD on unaligned rows. Compare paired global bits/byte.
5. Only after the block qualification, run T2. A full 30B backward/peak-memory check remains a separate qualification.

The 14.31% unaligned fraction and 0.26 bits per unaligned row cited in the lane steering are from the earlier Stage A host tokenization analysis. The current implementation measures 14.48% unaligned; with 3.73 bytes/student token, a 0.010 global bits/byte gain still requires about 0.258 bits per unaligned row. These are tokenization/derived quantities, not model-quality results. No 30B training throughput or GPU peak is claimed here.
