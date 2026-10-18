# Two RTX 4090 DDP training receipt

**Date:** 2026-10-18 PDT

**Status:** DDP implementation and Mac CPU correctness checks complete. WRX80 and its GPUs were not accessed; Windows Gloo throughput remains unmeasured and needs the Lead's allocated window.

## Implementation

`experiments/t64_quality/train_t64cs.py` now enters stock PyTorch DDP only when `torchrun` sets `WORLD_SIZE > 1`. Backend `auto` selects Gloo on native Windows, NCCL for CUDA on other systems when available, and Gloo otherwise. Each process selects its `LOCAL_RANK` CUDA device. No custom gradient collectives were added; a startup barrier only coordinates rank-0 creation of shared run files.

DDP requires `batch_size * seq_len * grad_accum * world_size == --global-batch-tokens` (default 131,072 positions per optimizer step). The LR schedule remains step-based. Progress token counts and `tok_s` use the global batch; the logged training loss is explicitly labeled as rank 0's local final microbatch. Gradient synchronization is suppressed with `DDP.no_sync()` on accumulated microbatches except the last.

The legacy and v2 samplers receive deterministic `(seed, rank, step, microbatch)` seeds. Their DDP start-position sets are partitioned by rank residue, so two ranks cannot draw the same indexed start in a microbatch; sampling remains with replacement across steps. The seed and step reconstruct the sampler stream after resume. DDP checkpoints record and enforce world size, global batch, local batch, sequence length, accumulation, seed, sampler schema, and compression mode. Single-process checkpoints retain their legacy fields and load behavior.

New DDP training rejects a positive `persona` mix, following the active owner data policy. The legacy single-process default remains untouched for byte-identical output compatibility.

Run metadata, progress files, validation, persona evaluation, and checkpoints are written by rank 0 only. The v2 contract and synthesized persona corpus are also created by rank 0. Each GPU keeps a full model and optimizer replica; DDP does not shard the roughly 100M-parameter Engram table. The 25 MiB bucket cap is configurable and follows PyTorch's default; an individual large parameter may exceed the cap. `gradient_as_bucket_view` is enabled by default in DDP to avoid a second gradient-sized copy after the first iteration.

BF16 gradient compression is opt-in for NCCL only. PyTorch 2.9 marks `bf16_compress_hook` experimental and NCCL-dependent, so the native Windows Gloo path rejects it. It should not be enabled on WRX80 Gloo without a separately verified supported implementation. See [PyTorch 2.9 distributed backend guidance](https://docs.pytorch.org/docs/2.9/distributed.html), [DDP bucket/view options](https://docs.pytorch.org/docs/2.9/generated/torch.nn.parallel.DistributedDataParallel.html), [DDP reducer notes](https://docs.pytorch.org/docs/2.9/notes/ddp.html), and [DDP communication hooks](https://docs.pytorch.org/docs/2.9/ddp_comm_hooks.html).

## Mac verification

Using the Mac's existing Python 3.11 / PyTorch 2.1.1 CPU build with Gloo:

- Two Gloo ranks trained a tiny real T64-CS model for 20 optimizer steps with two accumulated microbatches. Mean rank loss matched single-process global-batch loss at `atol=2e-5, rtol=2e-5`; parameters matched at `atol=5e-5, rtol=5e-5`.
- A step-10 DDP checkpoint resumed to step 20 with bit-identical final parameters versus uninterrupted DDP training.
- Both regular and v2 samplers produced repeatable rank-partitioned batches with no shared start positions.
- The `train_t64cs.py` entrypoint ran with two Gloo ranks on a three-step synthetic CPU run. The 131,072-position check was overridden to 32 for the fixture; progress recorded 32 global positions per step, and the latest checkpoint resumed without duplicate progress output.
- A synthetic two-step run compared pre-change `train_t64cs.py` at `8a5b2eb` against the new single-process path with a frozen clock. `run_meta.json`, `latest.pt`, `final.pt`, `progress.jsonl`, and `progress.json` were byte-identical. SHA-256 respectively: `fbf54b0e402f256dc58e5924c6f409485ca6a036f5e35de27937b933f5da5624`, `b097a1a75182141ec1c985ab347e9829fbe936e2533ef6b37a53b45aaa14346a`, `bac852fbdd5cd9557baa2cd2c25091f1aef29764b5bc7b37a8761250e7297cfe`, `a48cdf5c01cbe7ebc6d1a2ed6b9422ece0732c3701b35fa8cf6561d7b872f110`, and `ee067f1c282e654d47dcd74a14f3b7702bd895d2c1e57a3f14fa2e95fc44f3fe`.
- `py_compile` passed. Sixteen focused trainer, DDP, throughput-audit, and locked-exclusion tests passed.

The Mac result validates the DDP averaging, rank sharding, and resume path. It does not validate CUDA Gloo support or speed on Windows.

## WRX80 smoke plan (maximum 15 minutes)

Use the exact architecture, tokenizer, eligible corpus, seed, LR schedule, and precision from the recorded approximately 175K tok/s single-GPU run, with `persona=0` as required for new training. If the 175K reference used a retired or otherwise ineligible data mix, treat it as context and use the first single-GPU leg as the matched reference for the selected approved corpus. Keep the global step batch at 131,072. For its existing `batch=64, seq=256, accum=8` recipe, use local batch 32 per GPU under two-rank DDP.

1. Run a 3-minute single-GPU reference on `cuda:0` with the existing recipe and a new, create-only output directory.
2. Run at most 10 minutes with native Windows `torchrun --standalone --nproc_per_node=2`, `--ddp-backend gloo`, `--batch-size 32 --seq-len 256 --grad-accum 8 --global-batch-tokens 131072`, `--ddp-bucket-cap-mb 25`, compression `none`, and the same architecture/data settings. Use a unique output directory, `--no-resume`, `--no-persona-eval`, `--val-every 2147483647`, `--log-every 10`, and `--ckpt-every 50`; stop after the latest checkpoint is complete. Reserve two minutes for launch, teardown, and review. Do not run concurrent training jobs.
3. Analyze both progress directories with `experiments/t64_quality/training_speed_audit.py`. Compare median steady interval aggregate tok/s and p10/p90 against 175K; exclude checkpoint-ending intervals. Confirm both CUDA devices were active and record per-GPU memory, utilization, step time, checkpoint time, and whether the run completed without hangs. Treat these as host-training throughput, not N64 inference performance.

PyTorch 2.9 documents Windows distributed support as prototype, with Gloo but no NCCL, and says Gloo runs slower than NCCL for GPUs. The source docs therefore support a performance risk, not a WRX80 throughput prediction. If measured Gloo aggregate throughput is below the single-GPU reference or does not justify the extra GPU, WSL2+NCCL is an option for the WRX80 Lead to evaluate; no WSL installation or host configuration change was made here.
