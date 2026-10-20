# GPU run sheet: teacher-transfer Stage 2 (baseline BPB) and Stage 3 (#1 transfer of Qwen3.5-0.8B-Base) (2026-10-19 PDT)

For the T64 Lead (queue owner). Prepared by the Stage 0 Sonnet worker for `t64-codesign`. No GPU/WRX80 access was used to write it. Labels: ANALYTIC = arithmetic from the plan (`2026-10-19_teacher_transfer_workstream_plan_v1.md`), UNVERIFIED = not run anywhere yet.

## Inputs (all pinned; Mac paths, copy to WRX80 before queueing)

| Item | Pin | Mac location |
|---|---|---|
| Qwen3.5-0.8B-Base | `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, Apache-2.0, weights downloaded | `/Volumes/NVM/Tensor64-Private/working/hf_cache/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/dc7c…/` |
| Qwen3.5-2B-Base | `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` | same hub, tokenizer+config only; weights NOT downloaded (4.5 GB) |
| Qwen3.5-4B-Base | `1001bb4d826a52d1f399e183466143f4da7b741b` | config only; weights NOT downloaded (9.3 GB) |
| Our tokenizer | sha256 `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66` | `experiments/t64_quality/tokenizer.json` |
| Eval sets | `fineweb_edu_eval_v1.jsonl` sha `f04da5c5740f…`, `wikitext103_test_v1.jsonl` sha `1b8dca896565…` (full hashes in `sets_manifest_v1.json`) | `/Volumes/NVM/Tensor64-Private/working/teacher_transfer_v1/sets/` |
| 8K slice init (0.8B) | sha256 `7f2c13d298007792c625925e83d2c9b46110deaa2c8996a3a904bd290229a1c5` | `…/teacher_transfer_v1/qwen35_0p8b_slice8k_v1.safetensors` (16 MB) |
| `val_rescore_v1` text | NOT BUILT (needs G1 shards on WRX80) | run `build_sets.py --val-text-jsonl <file>` once it exists |

Download 2B/4B weights on the GPU host with `HF_HOME` set to a visible NVM/T: path: `huggingface-cli download Qwen/Qwen3.5-2B-Base --revision b1485b2f… ` (same for 4B).

## Step 0: smoke test (10 minutes, any GPU or CPU) - MUST pass before the rest

1. Environment: needs a `transformers` release that has `qwen3_5` (the Mac's 4.50.3 does not; UNVERIFIED which version is the minimum), `torch` CUDA, and for speed `flash-linear-attention` (Triton) + `causal-conv1d`. Without them the DeltaNet layers fall back to a slow torch path (UNVERIFIED how slow). WRX80 is Windows-native, where Triton is shaky: if `fla` does not import, run Stage 2 on the Mac Pro or use the Olmo-3-7B fallback (plain attention, config checked, weights not downloaded).
2. `python experiments/teacher_transfer_v1/teacher_bpb.py --model-dir <0.8B snapshot> --set sets/fineweb_edu_eval_v1.jsonl --max-docs 4 --mode bytes1024 --device cuda --dtype bf16 --batch-size 8 --out smoke.json` and again with `--batch-size 1 --dtype fp32`. The two BPBs should agree to ~1e-2 (bf16 noise); a finite BPB around 0.8-1.1 is plausible for a base LM on FineWeb-Edu (HYPOTHESIS; if it is > 2 the loader or tokenizer is wrong).

## Stage 2: baseline BPB of the ORIGINAL 0.8B / 2B / 4B (forward only)

For M in {0.8B, 2B, 4B} and MODE in {bytes1024, stu128}, one process per model:

```
python experiments/teacher_transfer_v1/teacher_bpb.py --model-dir <snapshot of M> \
  --set sets/fineweb_edu_eval_v1.jsonl --set sets/wikitext103_test_v1.jsonl [--set sets/val_rescore_v1_text.jsonl] \
  --mode MODE --device cuda --dtype bf16 --batch-size 16 --out results/baseline_M_MODE.json
```

Add `--student-tokenizer experiments/t64_quality/tokenizer.json` only if it is not at the default relative path. Also run the non-canonical drift check on the 0.8B once (CPU-able but faster on GPU):

```
python experiments/teacher_transfer_v1/subset_exact_scorer.py --model-dir <0.8B snapshot> \
  --set sets/fineweb_edu_eval_v1.jsonl --max-docs 200 --device cuda --dtype bf16 --out results/drift_0p8b.json
```

| | 0.8B | 2B | 4B |
|---|---|---|---|
| bf16 weights (ANALYTIC) | 1.75 GB | 4.5 GB | 9.3 GB |
| peak GPU memory, batch 16 x ~260 tokens (ANALYTIC, logits fp32 `[16,260,248320]` ~ 4.1 GB dominates) | ~7 GB | ~10 GB | ~15 GB |
| tokens scored per mode (3.3 M B / 4.5 B per token, both sets) | ~0.72 M | same | same |
| forward FLOPs 2N x tokens (ANALYTIC) | 1e15 | 3e15 | 7e15 |

Hours: pure compute is minutes (< 10 min per model at 45 TFLOP/s); the plan's budget of ~2 GPU h total covers weight loading, DeltaNet kernel inefficiency (unmeasured, treat as +/-2x) and adding the 1,024-window `val_rescore_v1` text. Both 4090s are not needed; one 24 GB card fits all three models. Outputs: `baseline_M_MODE.json` with `bpb`, `per_doc_bpb`, `total_bits`, `total_bytes`, set sha256, tokenizer sha256, seconds. Acceptance for the stage: all six files exist, `total_bytes` identical across models for a set+mode (checks identical byte strings).

## Stage 3: transfer #1 (Qwen3.5-0.8B-Base -> our 8K vocab) and protocol

Status: Stage 0 delivered the init (`transfer_init.py`, 387 FVT rows, 7,804 copied, 1 special) and the scorers. The training step (ALM chunk-likelihood matching, PyTorch reimplementation) is NOT written yet; the command below is the intended shape, marked UNVERIFIED, and needs a separate task before it can run.

```
python experiments/teacher_transfer_v1/transfer_init.py --model-dir <0.8B snapshot> --out qwen35_0p8b_slice8k_v1.safetensors   # done on Mac
python <alm_self_distill_trainer.py TBD> --teacher <0.8B snapshot> --init qwen35_0p8b_slice8k_v1.safetensors \
  --student-tokenizer experiments/t64_quality/tokenizer.json --tokens 1e9 --lora-r 64 --train-embeddings --bf16
```

Plan figures (ANALYTIC, plan A.3 row 1): 1 B tokens, ~30 GPU-hours on one 4090 (8 N D with N ~ 0.63 B non-embedding params, 45 TFLOP/s), memory < 16 GB; real DeltaNet utilisation unmeasured, +/-2x. Protocol after training: `teacher_bpb.py` on the transferred model with the 8K tokenizer as `--tokenizer` (add a student-vocab mode when the trainer exists) on both sets and both modes, then the Part A.4 table (retention <= 1.05, margin <= 0.75, ...). Outputs: transferred checkpoint, BPB jsons, drift json. Do not start the 2B transfer until the 0.8B passes and the 8K-vs-16K decision is made (plan, Part B).

## Failure and stop rules

- If Step 0 fails on WRX80 (no `qwen3_5`, no Triton), report and stop; do not substitute a different teacher without the Lead.
- GPU queue admission and the 20 GiB E: reserve floor apply; write only to T:/F:.
