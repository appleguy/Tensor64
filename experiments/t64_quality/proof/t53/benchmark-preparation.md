# T-53 QAT GPU benchmark preparation

HOST / UNCLEAN. This receipt records preparation, not GPU measurements.

`bench_step.py` now accepts `--qat-scale`, `--arch-file`, `--out` and
`--samples-jsonl`. Scale selection happens before optimization patches. Saved
receipts include the full architecture, seed, torch/CUDA version, GPU name and
compute capability. Per-step progress excludes file writes from the timed region.
The median averages the middle two observations for an even sample count.
Default FP32 quantization arithmetic is unchanged.

The comparison uses the exact candidate G2-B 16K/r128 architecture in
`experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json`,
seed 1996, batch 32, sequence 256, accumulation 16, BF16 autocast, static MoE
dispatch, AdamW, QAT enabled, three warmup optimizer updates and 50 measured
optimizer updates per arm. Inputs are deterministic synthetic token IDs; no
TRAIN, DEV, EVAL or lockbox files are opened. This is a training cost experiment,
not model quality or physical-console evidence.

Both A and B must use `--flags qat_fast --compile off`. With current validation,
`qat_fast` cannot be combined with `--compile model` or `--compile block` because
it also enables per-microbatch QAT loop caches. Using the candidate prereg's
compiled helper against eager Triton would confound the requested comparison.
This eager A/B does not establish the compiled recipe's final throughput.

Run one process per arm, with the same admitted environment and source snapshot:

```text
python experiments/t64_quality/bench_step.py
  --arch-file experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json
  --device cuda:0 --batch-size 32 --seq-len 256 --grad-accum 16
  --seed 1996 --warmup 3 --steps 50 --qat --flags qat_fast --compile off
  --qat-scale fp32 --out <private>/A-fp32.json --samples-jsonl <private>/A-fp32.jsonl
```

For B change only the scale to `q15` and the output paths to `B-q15-helper`.
Correction from execution-source review: the invocation above does not enable
stats deferral. The model's default `collect_stats=True` therefore collects
telemetry on every microbatch in both arms. Final-microbatch-only collection
requires the optional deferral/device-telemetry path, absent from these arms.
Record that cadence with results; the candidate trainer can log less often.
Verify CUDA visibility resolves to physical GPU0 and
that Triton is installed before launch. Take fresh admission and the shared
exclusive lease from Tensor64 Training; a stale free lease row is insufficient.
Keep the combined measurement within approximately 15 minutes of GPU0 time.
Do not use another GPU, interrupt live training, or spend on Runpod.

| Arm | Median optimizer update | Measured updates | Current result |
| --- | ---: | ---: | --- |
| A: FP32 + Triton qat_fast | unmeasured | 0 | Waiting on Training's GPU0 slot |
| B: Q15 shared PyTorch helper + same flags | unmeasured | 0 | Same resource dependency |
| C: qualified Q15 Triton | not applicable yet | 0 | Conditional on B/A > 1.10 |

Only if B's median / A's median exceeds 1.10, implement stored-scale Triton
support, prove exact helper parity on the T-49 frozen fixture and random,
near-zero and clamp-edge tiles with identity STE, then measure C. No Q15 Triton
kernel has been added before this decision.

Preparation verification: the benchmark integration test exercises both scale
modes with a tiny CPU model, a real architecture file, optimization patches,
warmup exclusion and saved sample/median receipts. It and all eight existing
Q15 scale tests passed (9 tests total), including the local and cloud trainer
Q15 smoke paths. Command:

```text
env TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp OMP_NUM_THREADS=2
  /Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python
  -m unittest experiments.t64_quality.test_bench_step_q15
  experiments.t64_quality.test_qat_scales -q
```

Resource evidence at preparation: `wrx snap` returned GPU0 23,722 MiB allocated,
32% utilization, 29 C; GPU1 23,774 MiB allocated / 94%; GPU2 22,129 MiB / 97%;
host free memory 713 MiB. This snapshot is not a lease grant. The shared
`/Volumes/NVM/AI_Agent_Runtime/state/wrx80/gpu-lease.tsv` claimed GPU0 free from
an older run. T-54 (reserve a short GPU0 QAT benchmark slot), assigned to
Tensor64 Training under T-53, owns resolving current admission and the slot.

Inherited data residuals remain UNCLEAN: 178 train / 4 validation legacy locked
evaluation hits unresolved; 297 train / 2 selection lexical candidates excluded
without independent disposition; semantic, near-duplicate, source-family and
SFT all-turn scans incomplete. This synthetic benchmark evaluates none of those
claims. No GPU/console action or paid resource was used in preparation.
