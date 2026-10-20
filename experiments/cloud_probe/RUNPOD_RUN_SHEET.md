# Capped RunPod Secure Cloud probe run sheet

This sheet prepares, but does not launch, the six registered 100-step runs. No account, API key, pod or volume is created by this package. Re-quote all prices and billing terms in the account immediately before launch.

## Pre-launch stop gate

- [ ] Confirm RunPod **Secure Cloud** is selected; do not use Community Cloud.
- [ ] Confirm RTX 4090, RTX 5090, and H100 PCIe are each selectable in a compatible Secure Cloud region. Record region, GPU SKU, and exact hourly price for each. If a class is unavailable, do not silently substitute another GPU.
- [ ] Confirm each selected Pod is billed per second in the UI/account and that the estimate includes GPU, container disk, attached volume, network transfer/egress, tax if charged, and boot/setup time.
- [ ] Check the account's minimum prepay/top-up requirement. If it exceeds the remaining $30 cap, stop. The key belongs in `/Volumes/NVM/AI Agent Runtime/state/runpod/`; do not put credentials in this repository, task file, shell history, or logs.
- [ ] Quote three Pods, each used for two identical runs, up to 60 billed minutes per GPU class including boot, install, both runs, result transfer, and teardown. The estimate below is only a catalog snapshot; launch quote is authoritative.
- [ ] Confirm total all-in estimate is at most $30. Stop if per-second billing cannot be enforced, if a full estimate cannot be obtained, or if availability changes the total above $30.
- [ ] Set a spend alarm at $25 estimated accrued spend. Stop new runs at $25; delete active Pods and volumes if the estimate reaches $25. Hard cap is $30.

## Catalog snapshot and cost model

RunPod's public Pods catalog (snapshot updated 2026-10-08; select Secure Cloud and per-second at launch) displayed these hourly rates. One pod per class runs the two repeats sequentially. The 30–60 minutes per class include boot, package verification, two compiles/steps, result transfer, and teardown; the repeat timing is a planning envelope, not a measured cloud runtime.

| GPU class | Public Secure Cloud price | Estimated billed pod minutes, low–high | GPU cost, low–high |
|---|---:|---:|---:|
| RTX 4090 | $0.89/hour | 30–60 | $0.45–$0.89 |
| RTX 5090 | $1.19/hour | 30–60 | $0.60–$1.19 |
| H100 PCIe | $2.89/hour | 30–60 | $1.45–$2.89 |
| **Three classes / six runs** | — | **90–180 total pod-minutes** | **$2.50–$4.97** |

Add up to $0.01 for three 10 GB network volumes at the cataloged $0.07/GB-month standard network-volume rate for one hour (hourly billing), $0.50 transfer/egress allowance, and $1.00 fee/tax/rounding contingency. Estimated all-in: **$2.75–$6.48**, with **$23.52** margin to the $30 cap in the high case. Quote current region-specific GPU, storage, transfer and tax terms in the account before launch; if the exact estimate, required prepay, or billing granularity cannot be established under the cap, do not launch.

## Registered run design

- Three sequential Secure Cloud Pods: two repetitions on each of RTX 4090, RTX 5090, and H100 PCIe. Same committed source SHA, tokenizer bytes, token bins, seed 1996 and arguments on all runs; each initializes from scratch.
- Per run expected allowance: 10 minutes. Stop that run at 15 minutes (1.5x). A class has 60 minutes total including pod startup, package checks, both runs, metrics download and teardown; stop that class if it cannot finish within this cap.
- Probe command on the pod after staging inputs:

  ```sh
  cd /workspace/probe/repo
  python -m experiments.cloud_probe.run_probe \
    --data-dir /workspace/probe/tokens \
    --tokenizer /workspace/probe/tokenizer \
    --output-json /workspace/probe/results/run.json
  ```

- The runner uses 100 optimizer steps, batch 64, grad-accum 8, sequence length 256, 131,072 tokens/step, L255 WSD with 20 warmup steps and 10% cooldown, QAT INT4 from 85% (steps 86–100), AdamW defaults from the trainer (betas 0.9/0.95, eps 1e-8, weight decay 0.1), learning rate 0.0006, seed 1996, fresh initialization, `--compile model`, and a 100% public FineWeb-Edu sample stream. No private corpora or checkpoint is used.
- `train_t64cs.py` and `t64cs_hybrid.py` under this directory are complete copies of `experiments/t64_quality/` patched with the checked-in torch-compile trainer patch. Only the copied trainer's model import points to the copied model. The copy adds lazy compile timing, actual per-step wall timing, reserved-memory logging and the `--compile` flag; main's trainer/model files are not edited. The data adapter uses the trainer's legacy `MixtureSampler` over `train_fineweb.bin`/`val_fineweb.bin`, adds two validation aliases because that sampler eagerly opens three val files, and limits the copied validator to the single FineWeb-Edu val stream. It does not replace model, optimizer, or training math.

## Pinned software and OS differences

- Use RunPod's stock PyTorch 2.9.1 / CUDA 12.8 image. Confirm at launch: `python -c 'import torch; print(torch.__version__, torch.version.cuda)'` must report torch 2.9.1 and CUDA 12.8. Do not replace its CUDA-enabled torch build with a PyPI CPU wheel.
- Install only the data/runtime packages not already present: `python -m pip install --no-cache-dir numpy==2.2.6 tokenizers==0.22.1`. Verify `python -c 'import numpy,tokenizers; print(numpy.__version__,tokenizers.__version__)'` returns 2.2.6 and 0.22.1.
- Verify the image's bundled Linux Triton before running: `python -c 'import triton; print(triton.__version__)'`; PyTorch 2.9.1 uses the matching Linux Triton 3.5.1 stack. Do not install `triton-windows` on Linux. The local adopted Windows stack is PyTorch 2.14.1 with `triton-windows`; Windows Inductor cache files are not portable to Linux. Use a fresh per-pod `TORCHINDUCTOR_CACHE_DIR=/workspace/probe/inductor-cache`, and do not transfer cache files between operating systems or runs.
- Use one pod for both repeats of the same GPU class so the second repeat can reuse its compiled cache. The runner's isolated cache is deleted with its temporary training directory; keep no cache in the exported metrics.

## Stage only approved inputs

1. Record the repository SHA used for the trial. Package tracked files only with `git archive <SHA> | tar -x -C /workspace/probe/repo`; do not copy an uncommitted working tree.
2. Copy only the frozen `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json` directory (SHA recorded in the receipt), plus `train_fineweb.bin`, `val_fineweb.bin`, and their non-sensitive `token_manifest.json` from `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_probe/`.
3. Do not copy private corpora, eval sets, exclusion lists, checkpoints, training logs, local venvs, or caches. Verify input SHA-256 values against the receipt before running. Keep all six runs and temporary checkpoints on the pod's attached storage; only `results/run.json` may leave the pod.
4. Export only each run's small JSON to the Mac. Recompute its SHA-256 locally and store it with the result. Do not download terminal output, `progress.jsonl`, checkpoints, compiler cache, or data.

## Per-class lifecycle and teardown

- Create one 10 GB network volume in the selected class's region and attach it to that class's Secure Cloud Pod. Mount it at `/workspace/probe`. Use the same volume for the two repeats, then delete the Pod before deleting the volume.
- Record each Pod ID and volume ID in the private launch log (not Git). Do not place the API key or a credential-bearing command in the log.
- After collecting the JSON, destroy the pod and its attached volume; repeat explicitly for all three classes:

  ```sh
  runpodctl pod delete "$POD_4090"
  runpodctl network-volume delete "$VOLUME_4090"
  runpodctl pod delete "$POD_5090"
  runpodctl network-volume delete "$VOLUME_5090"
  runpodctl pod delete "$POD_H100_PCIE"
  runpodctl network-volume delete "$VOLUME_H100_PCIE"
  runpodctl pod list --all
  runpodctl network-volume list
  ```

- Confirm no probe Pods remain in any state and the three probe volumes no longer appear in the volume list. If an ID is uncertain, inspect it before deleting anything. Record the empty-list confirmation. Do not leave a stopped pod or detached volume running/billable.

## Launch-time references

- Public Pod catalog snapshot, updated 2026-10-08: https://www.runpod.io/pricing (Secure Cloud / per-second view; prices and availability can change).
- Pod CLI create/list/delete reference: https://docs.runpod.io/runpodctl/reference/runpodctl-remove-pods
- Billing/storage rates: https://github.com/runpod/docs/blob/main/accounts-billing/billing.mdx
- RunPod CLI image example for torch 2.9.1 / CUDA 12.8.1: `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`, in https://docs.runpod.io/runpodctl/reference/runpodctl-remove-pods
- FineWeb-Edu dataset card and provenance: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
