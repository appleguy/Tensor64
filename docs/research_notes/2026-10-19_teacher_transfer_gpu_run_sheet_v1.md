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

## Stage 3: transfer #1 (Qwen3.5-0.8B-Base -> our 8K vocab), trainer written 2026-10-19 23:5x PDT

Status: init done on the Mac (`transfer_init.py`, 387 FVT rows, 7,804 copied, 1 special). Trainer `experiments/teacher_transfer_v1/alm_self_distill.py` + loss `alm_loss.py` are written and pass 14 CPU tests on a tiny random model (loss drops, resume reproduces the step-21 loss, byte coverage exact). **Everything below that touches the real Qwen3.5 is UNVERIFIED**: not run on a GPU, no Qwen weights loaded by the trainer, `transformers` with `qwen3_5` not importable on the Mac. Receipt: `2026-10-19_teacher_transfer_alm_trainer_receipt_v1.md`.

Prerequisites (host): Step 0 above passed; `pip install` nothing new for the trainer (torch, transformers with qwen3_5, safetensors, tokenizers); the 8K init file (sha in the Inputs table) and the pinned 0.8B snapshot copied to the host; a **train-docs JSONL** (`{"text": ...}` per line, FineWeb-Edu train docs; never `fineweb_edu_eval_v1`). The Stage 0 FineWeb sample is only 3,800 docs / ~4.6 M tokens, so a 1 B-token run would repeat it ~200 epochs: the Lead must supply ~4 GB of train text (open question in the receipt).

### 3a. Smoke run (100 steps, ~10-20 min; MUST pass before 3b)

```
python experiments/teacher_transfer_v1/alm_self_distill.py --teacher <0.8B snapshot> \
  --init qwen35_0p8b_slice8k_v1.safetensors --student-tokenizer experiments/t64_quality/tokenizer.json \
  --data <train_docs.jsonl> --out runs/alm_smoke --train-embeddings --bf16 \
  --max-steps 100 --batch-windows 64 --micro-batch 8 --ckpt-every 50 --log-every 5
```

Read `runs/alm_smoke/receipt.json`: `student_tokens_per_s_this_session` and `peak_mem_gb` (report both to the Lead before 3b), `loss_curve` (finite, not NaN; falling over 100 steps is expected but is not a quality result), `counters.skipped_misaligned` (expect ~0; CPU check on 100 real FineWeb-Edu windows with the real tokenizers: 0 skipped, shortest chunks 4.8 B = 1.03 teacher tokens = 1.22 student tokens), `unaligned_bytes / bytes` (the `gamma = 0.1` merge drops each window's trailing run; expect a few %). Then kill and rerun with `--resume auto` for 5 more steps to confirm resume on the real stack. If it OOMs: `--micro-batch 4`, then `--grad-ckpt`, then `--student-dtype bf16`. If the loss is NaN: rerun without `--bf16` on 10 steps to separate DeltaNet-kernel numerics from the loss. If `LoRA` fails to attach on DeltaNet projections the log prints `lora_modules` in the receipt (expected 24 x 3 MLP + 18 x 3 DeltaNet + 6 x 4 full-attention = 150; in_proj_a/b are skipped, rank 64 > their 16 outputs; UNVERIFIED names `in_proj_qkv/in_proj_z/out_proj`).

### 3b. Full run (arm #1)

```
python experiments/teacher_transfer_v1/alm_self_distill.py --teacher <0.8B snapshot> \
  --init qwen35_0p8b_slice8k_v1.safetensors --student-tokenizer experiments/t64_quality/tokenizer.json \
  --data <train_docs.jsonl> --out runs/alm_0p8b_8k_v1 --train-embeddings --bf16 \
  --tokens 1e9 --lora-r 64 --lora-alpha 64 --lr 1e-5 --tau 100 --gamma 0.1 \
  --batch-windows 64 --micro-batch 8 --window-tokens 512 --ckpt-every 500 --resume auto \
  --export runs/alm_0p8b_8k_v1/merged
```

1 B student tokens = 30,518 optimizer steps of 64 x 512 tokens (the paper used 20 k steps = 0.66 B). Checkpoints (trainable tensors + optimizer + data cursor, ~0.6 GB each, last 2 kept) every 500 steps; a killed job restarts with the same command. Peak LR 1e-5 with LoRA + 10 % warmup + linear decay is the paper's setting, NOT tuned for a 248K -> 8K vocabulary change: if the 3a loss is flat, try `--embed-lr 1e-4` before changing anything else (embedding rows start as FVT/copies and may need a larger LR than the LoRA).

### 3c. Protocol after training

`--export` merges LoRA and writes an HF directory plus our `tokenizer.json`. Score it with the existing harness, student vocab:

```
python experiments/teacher_transfer_v1/teacher_bpb.py --model-dir runs/alm_0p8b_8k_v1/merged \
  --tokenizer experiments/t64_quality/tokenizer.json --set sets/fineweb_edu_eval_v1.jsonl --set sets/wikitext103_test_v1.jsonl \
  --mode bytes1024 --device cuda --dtype fp32 --batch-size 16 --out results/transferred_0p8b_bytes1024_fp32.json   # primary; repeat with --dtype bf16 as secondary, and likewise --mode stu128
```

Use the fp32 export score as the primary BPB result and record bf16 as a secondary row. If the two BPBs differ by more than 0.005, downstream evaluation and use must load the teacher/export in fp32.

(`teacher_bpb.py` takes the tokenizer from `--tokenizer`, so no code change was needed; `<|endoftext|>` exists in the 8K tokenizer as id 0.) Then Part A.4 table (retention <= 1.05, margin <= 0.75, ...). UNVERIFIED that the merged directory loads in `AutoModelForCausalLM` (embedding rows 8,192 with `config.vocab_size` patched; tied head): check on 4 docs first.

### Cost (ANALYTIC; weights from the safetensors header: body 498.1 M, 248K embedding 254.3 M, student 506.5 M, LoRA r64 on all block linears 40.9 M, trainable 49.3 M)

| | value | basis |
|---|---|---|
| FLOPs, 1 B student tokens | 3.3e18 (student 2.0e18: fwd 2N + activation-grad 2N, no weight grads, + head/embedding 6E; teacher 1.3e18: fwd over body AND the 248K head, 0.845 B teacher tokens at 4.68 B/token vs 3.96 B/student token) | the plan's 8ND with N = 0.63 B gave 31 h; the header-measured N is 0.498 B and the frozen-weight backward is cheaper, but the teacher's 248K logits cost as much as the body |
| hours at 45 / 30 / 22 TFLOP/s | 20 / 31 / 42 h | 4090 plan assumption / 3090 / pessimistic DeltaNet fallback kernels. Real utilisation unmeasured: the 3a tokens/s replaces this row (hours = 1e9 / tokens_per_s / 3600) |
| params in GPU memory | student fp32 1.9 GB (or 0.9 GB with `--student-dtype bf16`), teacher bf16 1.4 GB (+0.2 GB if the loader keeps the vision tower), trainable grads + AdamW 0.55 GB | |
| activations, micro-batch 8 x 513 student / 440 teacher tokens | teacher logits bf16 1.6 GB + 1 GB fp32 transient per 128-position slice; student activations roughly 6-8 GB | rough, UNVERIFIED; plan target < 16 GB on one 4090 |

Outputs: `runs/alm_0p8b_8k_v1/receipt.json` (tokens, steps, loss curve, GPU, wall time, peak memory, input shas, skip counters), checkpoints, `merged/`, then the BPB jsons and drift json. Do not start the 2B transfer until the 0.8B passes and the 8K-vs-16K decision is made (plan, Part B).

## Failure and stop rules

- If Step 0 fails on WRX80 (no `qwen3_5`, no Triton), report and stop; do not substitute a different teacher without the Lead.
- GPU queue admission and the 20 GiB E: reserve floor apply; write only to T:/F:.
