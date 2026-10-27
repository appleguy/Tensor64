# Subset-vocabulary healing package

This package implements subset-vocabulary healing for a student vocabulary that is an exact subset of a native teacher vocabulary. T1 and A/B optimize the output head over frozen cached T0 states; T2 is a separate input-gradient path. The cache has an enforced `train` or `eval` split: T1/A/B can read only training-mix caches, and evaluation can read only held-out caches. Official Stage A/B/panel64 IDs are rejected from training caches.

The workflow is:

1. classify student-token rows as aligned or unaligned for each UTF-8 byte window and split student NLL by class;
2. cache frozen T0 final states and full-softmax P1 targets in bounded shards;
3. train T1 head-only healing on training-mix text, then screen the gap to native at 0.030 bits/byte on held-out Stage A only;
4. continue paired A/B arms on the same training-mix cache from one T1 checkpoint, then compare both on the held-out cache; B adds healed-head KD on unaligned rows;
5. defer T2 embedding healing until the Windows block qualification passes.

The 30B recommendation is head-only on student-tokenized cached post-norm states (5,376 bytes per FP16 row). See [the memory plan](30b_subset_healing_memory_plan.md).

## Contents

- `subset_vocab_healing.py`: tokenizer alignment, exact-subset maps, P1 projection, cache/shard writer, T1/A/B trainer, T2 input-gradient trainer, and common-window evaluator.
- `classify_alignment.py`: per-window aligned/unaligned counts; with a state cache, split T0 or a selected head checkpoint's NLL contribution by class.
- `build_state_cache.py`: split-pinned cache builder. A train cache requires a source-selection receipt and rejects official eval IDs; an eval cache must be a subset of the official ID manifest. Use `--backend factory` for a loaded teacher adapter; `--backend dory` is a small-model reference route.
- `train_head.py`, `write_healed_targets.py`: T1 and manual A/B setup.
- `run_paired_ab.py`: matched A/B runs from one T1 checkpoint, per-document paired BPB, aligned/unaligned contributions, and a document-bootstrap interval.
- `train_embeddings.py`: deferred T2 input embedding trainer. Requires a passing block qualification JSON.
- `evaluate_healing.py`: native/T0/T1/T2 shared-byte evaluation with aligned/unaligned student-row NLL splits.
- `qualify_nemotron_h_blocks.py`: random tiny Nemotron-H Mamba-2, MoE, and attention forward/input-gradient qualification. CPU is the default. `--nf4-experts --device cuda` exposes the routed 3-D expert projections as NF4 `Linear4bit` modules for the 4090 check. `qualification_cpu.json` is this seat's macOS CPU report; rerun on Windows for a T2 qualification report.
- `smoke_dory_cpu.py`: one-load Dory host-CPU mechanics smoke. It requires separate training-mix and held-out inputs plus the official eval-ID manifest. It is not the Stage A quality screen or WRX qualification.
- `test_subset_vocab_healing.py`: tiny tokenizer/model CPU tests for alignment, cache streaming, T1 resume, T2 input gradients, A/B pairing, and evaluation.

## Dory host smoke evidence

The historical [HOST report](dory_cpu_smoke.json) used official Stage A documents for both T1 training and evaluation. Its split is invalid for held-out evaluation. The file preserves the original mechanics and measurements with `split_purity: invalid_for_held_out_evaluation`; none of its T1 or A/B metrics are quality evidence. Future smoke runs require separate training-mix documents, a separate official eval selection, and a source receipt.

The cache writer checks training IDs and content hashes against the official eval manifest and binds cache rows to per-document text hashes. Checkpoints store and compare source IDs, source hashes, source-file hashes, and split labels on resume. Cache manifests, initial tables, healed targets, reports, checkpoints, and paired outputs refuse existing paths.

## Windows environment

Use the Windows PyTorch build that matches the installed NVIDIA driver/CUDA runtime. The current bitsandbytes installation guide lists Windows x86-64 CUDA wheels and NF4/FP4 support, and requires Python 3.10+ and PyTorch 2.4+; check the [official install matrix](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/installation.mdx) for the matching wheel. The [Linear4bit reference](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/reference/nn/linear4bit.mdx) documents NF4 and `Params4bit`.

Typical PowerShell setup (select the PyTorch CUDA wheel for the host before installing the remaining packages):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch transformers tokenizers pytest bitsandbytes
```

No Mamba CUDA kernel is required for the CPU fallback qualification. The script reports which version was imported and fails if output or input gradients are invalid.

## Qualification

Run the CPU path on the Windows software environment:

```powershell
python .\experiments\dory_ref\qualify_nemotron_h_blocks.py --device cpu --out E:\runs\healing\qualification-cpu.json
```

Before model evaluation, write the per-window alignment report. Add `--cache` after cache creation to include T0 NLL split by class; add `--head-checkpoint` to inspect T1.

```powershell
python .\experiments\dory_ref\classify_alignment.py `
  --docs-jsonl E:\data\stageA_clean\docs.jsonl `
  --panel-ids E:\data\panel64_ids.json `
  --student-tokenizer E:\data\rebuilt16k_lightning.json `
  --teacher-tokenizer E:\models\Nemotron-H-30B\tokenizer.json `
  --out E:\runs\healing\alignment.json
```

Then exercise the NF4 expert wrapper on the 4090:

```powershell
python .\experiments\dory_ref\qualify_nemotron_h_blocks.py --device cuda --dtype bfloat16 --nf4-experts --out E:\runs\healing\qualification-nf4-cuda.json
```

These commands use random tiny blocks; they do not load the 30B checkpoint. A passing block report does not prove full-model throughput, peak memory, or end-to-end backward correctness. T2 requires a Windows report by default; pass `--require-nf4-experts` for the 30B NF4 route. The `--allow-nonwindows-report` override is for small-model experiments only.

## Cache and training commands

`build_state_cache.py --backend factory` calls a Python `module:function` with its parsed arguments. The factory must return an object with `device`, `hidden(ids)`, `hidden_from_embeddings(embeddings)`, `logits(hidden)`, `input_weight()`, `output_weight()`, and `output_scale()`; `output_bias()` is optional. `HFBackboneAdapter` wraps an already loaded Hugging Face causal LM. `hf_adapter_factory.py:load_teacher` is a generic convenience for models that already load with the supplied `--device-map`.

For a production 30B 4-bit load, provide a deployment-specific adapter factory. Nemotron-H routed experts are stored as stacked 3-D tensors, which ordinary `nn.Linear` quantization does not convert. Do not treat `hf_adapter_factory.py` or the tiny NF4 wrapper as a complete 30B checkpoint loader.

Build the training cache from the Q16 training-mix selection or the private imatrix text receipt and its selected training IDs. `official_eval_ids.json` is the combined, locked Stage A/B/panel64 ID manifest. Pass the selection receipt as `--source-receipt`; the cache summary pins SHA-256 hashes for the selected docs source, selection, official evaluation manifest, receipt, and both tokenizers. Do not use Stage A, Stage B, or panel64 documents to train T1.

Example command shape; replace paths and factory with the WRX machine's actual checkpoint loader:

```powershell
python .\experiments\dory_ref\build_state_cache.py `
  --backend factory `
  --adapter-factory wrx_teacher:load_teacher `
  --model-path E:\models\Nemotron-H-30B `
  --teacher-tokenizer E:\models\Nemotron-H-30B\tokenizer.json `
  --student-tokenizer E:\data\rebuilt16k_lightning.json `
  --docs-jsonl E:\data\train_mix\docs.jsonl `
  --panel-ids E:\data\train_mix\q16_selected_doc_ids.json `
  --split-label train `
  --official-eval-ids E:\data\official_eval_ids.json `
  --source-receipt E:\data\train_mix\q16_selection_receipt.json `
  --model-label nemotron-h-30b `
  --out E:\runs\healing\train-cache
```

Create the held-out cache from Stage A. Use the identical official-ID manifest so the train and eval caches are linked to the same locked evaluation set:

```powershell
python .\experiments\dory_ref\build_state_cache.py `
  --backend factory `
  --adapter-factory wrx_teacher:load_teacher `
  --model-path E:\models\Nemotron-H-30B `
  --teacher-tokenizer E:\models\Nemotron-H-30B\tokenizer.json `
  --student-tokenizer E:\data\rebuilt16k_lightning.json `
  --docs-jsonl E:\data\stageA_clean\docs.jsonl `
  --panel-ids E:\data\panel64_ids.json `
  --split-label eval `
  --official-eval-ids E:\data\official_eval_ids.json `
  --model-label nemotron-h-30b `
  --out E:\runs\healing\stageA-eval-cache
```

The default token mapping pairs student EOS id 0 with teacher EOS id 2; student pad has no P1 mass. Set `--teacher-bos-id` if the checkpoint uses another BOS row. The cache stores no document text. It does store token ids, byte offsets, alignment flags, final states, mapped-mass values, native NLL, and exact dense P1 distributions for aligned rows.

Train T1 only on the training-mix cache. Evaluate the T1 checkpoint on Stage A, then run the paired continuation harness with the same train/eval caches. It materializes T1-derived unaligned targets and starts A/B from the same T1 checkpoint. The harness rejects ID or content-hash overlap and writes per-document held-out scores plus a document-bootstrap interval:

```powershell
python .\experiments\dory_ref\train_head.py --cache E:\runs\healing\train-cache --out E:\runs\healing\T1 --mode T1 --device cuda:0 --max-steps 1000
python .\experiments\dory_ref\evaluate_healing.py --cache E:\runs\healing\stageA-eval-cache --t1-checkpoint E:\runs\healing\T1\checkpoint_00001000.pt --out E:\runs\healing\stageA-t1-screen.json
python .\experiments\dory_ref\run_paired_ab.py --cache E:\runs\healing\train-cache --eval-cache E:\runs\healing\stageA-eval-cache --t1-checkpoint E:\runs\healing\T1\checkpoint_00001000.pt --out E:\runs\healing\paired-ab --device cuda:0 --max-steps 500
```

T1/A/B use deterministic shard and record order. `--resume auto` resumes the latest checkpoint in the selected output directory; `--pause-file` checkpoints and stops when that file exists, and Ctrl-C/SIGTERM also requests a checkpoint.

T2 is deferred. The adapter factory must support differentiable `hidden_from_embeddings` while keeping backbone weights frozen. Use `--gradient-checkpointing` where the factory/model supports it. Example:

```powershell
python .\experiments\dory_ref\train_embeddings.py `
  --cache E:\runs\healing\train-cache `
  --t1-checkpoint E:\runs\healing\T1\checkpoint_00001000.pt `
  --adapter-factory wrx_teacher:load_teacher `
  --qualification-report E:\runs\healing\qualification-nf4-cuda.json `
  --require-nf4-experts `
  --gradient-checkpointing `
  --out E:\runs\healing\T2 `
  --device cuda:0
```

The T1 screen command above writes a Stage A report from an `eval` cache and a checkpoint trained on the disjoint `train` cache. Reports are created exclusively and fail if the destination already exists.

Add `--t2-checkpoint` and `--adapter-factory` to include T2. The JSON contains native/T0/T1/T2 totals, per-window reports, aligned and unaligned student NLL contributions, and the T1-to-native screen.

Run the small CPU tests on any supported local PyTorch environment:

```powershell
python -m pytest -q .\experiments\dory_ref\test_subset_vocab_healing.py
```

## Evidence boundaries

The cache/trainer/evaluator tests use random tiny CPU weights and validate mechanics only. The block qualification used Transformers 5.20.2 and PyTorch 2.16.0.dev on CPU; its Mamba-2 implementation fell back to pure PyTorch because `causal_conv1d` and `mamba_ssm` were absent. This package change did not run the NF4/CUDA branch, the 30B model, or another Dory smoke. The historical Dory smoke is retained only as invalid-split mechanics evidence; no quality claim is inferred from it.
