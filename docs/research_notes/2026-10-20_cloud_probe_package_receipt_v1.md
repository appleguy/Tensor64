# Capped cloud GPU probe package receipt (2026-10-20)

Task: prepare only. **No RunPod account, key, provider API/console contact, pod, volume, or spend was used.** The prepared package is for a later separately briefed launch task. Current repo source SHA before this receipt/commit: `a00109da169eb410c9e5853c116ca482da4f2c8d`.

## Artifacts

- `experiments/cloud_probe/build_public_tokens.py` downloads fixed public rows and writes exact-size `uint16` training and validation bins plus a provenance manifest. SHA-256: `6da1b37a25ee1ba56732996c7e0f62a070814b133b150805495c42f16bf7b0c6`.
- `experiments/cloud_probe/run_probe.py` verifies 8K token bounds, adapts the files to the copied trainer, launches the fixed 100-step run, captures only step timing and ten-step loss/grad-norm records plus GPU telemetry, writes one metrics JSON, and removes temporary checkpoints and logs. SHA-256: `33f929061df0320b8996808b35f06adb837b5a04692797054bae7f77f0ce1f0c`.
- `experiments/cloud_probe/train_t64cs.py` and `t64cs_hybrid.py` are isolated copies of the current trainer and model, adapted with the compile flag from `2026-10-20_torch_compile_trainer_flag_v1.patch`. They add actual lazy Inductor backend compile timing, synchronized per-step wall-time tok/s, and allocated/reserved CUDA memory capture; the copied trainer imports the copied model. SHA-256s: trainer `aea5bf62f2662283c1bbebf9c124b2fef10bb6e27eebca4ab4f9d2160d215837`; model `c3386926b401a2bb885f3511040b9135c1fa2a541f88a7c2525968cf72903705`.
- The thin data adapter uses the trainer's legacy `MixtureSampler`: `fineweb=1.0`, all other training mix weights zero; two val aliases are made because that sampler eagerly opens three validation files; the copied validator scores only `fineweb`. No `v2_corpus_root`, local queue path, private data, persona source, checkpoint, or locked-eval fixture is read. `--no-persona-eval` avoids persona/eval inputs.
- `experiments/cloud_probe/RUNPOD_RUN_SHEET.md` contains the prelaunch checklist, pinned image/package plan, one-pod/two-repeat lifecycle for each GPU class, cost table, timeouts, export limit and deletion/final-empty checks. SHA-256: `7b2d5792804044ed1b82af79e02d577a2a7b0b5b1f3bb7239dd14872ba352130`.

## Public-only data and tokenizer

Public source: [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), config `sample-10BT`, public `train` split. The dataset card identifies **Open Data Commons Attribution License v1.0 (ODC-By)**. The [Hugging Face dataset viewer rows endpoint](https://huggingface.co/docs/dataset-viewer/rows) returned public rows without credentials; this package retains the dataset name, license, endpoint, fixed row ranges, source URLs and hashes in `token_manifest.json` for attribution and transfer review. This is the public source/permission evidence for sending only these bins to the later cloud probe.

The script fetched 61,057,566 bytes of public API responses (under the 200,000,000-byte cap) and used disjoint source row ranges: training rows `0–10,799`; validation rows `9,000,000–9,000,999`. It produced exactly 13,107,200 training tokens (100 × 64 × 256 × 8) and 1,048,576 validation tokens, both `uint16`. EOS ID is 0; maximum observed ID is 8,191, so every token is in the 8,192-entry vocabulary. Independent `zhash` verification matches the manifest:

| Asset (under `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_probe/`) | SHA-256 |
|---|---|
| `tokenizer_frozen8k/tokenizer.json` | `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66` |
| `tokenizer_frozen8k/tokenizer_config.json` | `a8c67991ef1dda122ba644127ce6697cdc0e59beb3b0ca13b7f2aa5300cda3ae` |
| `tokenizer_frozen8k/special_tokens_map.json` | `c44d3b4015a6e0c552e9408996c8e75c37a45707749b4aa798056fcf396cfdf5` |
| `tokens/train_fineweb.bin` (13,107,200 tokens) | `ba46687243402525bab68a0bbc805077c91321bdf8a32491801339e29f772bcb` |
| `tokens/val_fineweb.bin` (1,048,576 tokens) | `23c9e406e1d3c6200140d833fd7d9ef15efe84617985a1b7ede429f30d73077a` |
| `tokens/token_manifest.json` | `5689df315bfd7725ff389894d1b9e59df67c4b353e7a58753685e81a671ffb5f` |

The tokenizer was copied over read-only SSH/scp from `E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1`; its directory and files have no write permission. No other WRX80 access or data copy was performed.

## CPU validation

On the Mac, with PyTorch 2.9.1, NumPy 2.2.6 and tokenizers 0.22.1 in task-scoped temporary storage, `run_probe.py --smoke --device cpu` completed 3 steps at batch 1 × grad-accum 1 × sequence 16. The runner captured 3 per-step timings and 3 loss/grad-norm records, including the QAT-enabled final smoke step; it wrote a 6,480-byte JSON at `/Volumes/NVM/AI Agent Runtime/tmp/t64-lead/cloud_probe/results/local_cpu_smoke.json` and removed the temporary training directory. The smoke used `--compile off` on CPU by design; the registered cloud invocation uses `--compile model`.

Independent checks: exact memmap counts `13,107,200` and `1,048,576`; max ID `8,191`; both bin SHA-256s verified with `zhash`; trainer/model/build/runner pass `python3 -m py_compile`.

## Public catalog cost estimate

RunPod's public Pod pricing page showed these Secure Cloud hourly prices in the 2026-10-08 catalog snapshot. Estimate one pod per class, two repeats per pod, 30–60 billed minutes per class including boot/setup, volume, both runs, transfer and teardown. Requote in the owner-created account before launch.

| GPU class | Snapshot hourly rate | Pod minutes for two runs | GPU cost range |
|---|---:|---:|---:|
| RTX 4090 | $0.89 | 30–60 | $0.45–$0.89 |
| RTX 5090 | $1.19 | 30–60 | $0.60–$1.19 |
| H100 PCIe | $2.89 | 30–60 | $1.45–$2.89 |
| **Six runs / three classes** | — | **90–180** | **$2.50–$4.97** |

All-in estimate adds up to $0.01 for three 10 GB hourly-billed network volumes, $0.50 transfer allowance and $1.00 fee/tax/rounding contingency: **$2.75–$6.48**, leaving **$23.52** under the $30 cap in the high case. The current account's actual minimum top-up, region/GPU availability, per-second billing, storage/egress and taxes still require a live prelaunch quote. Stop if those cannot be enforced below the cap. Sources: [RunPod public GPU prices](https://www.runpod.io/pricing), [RunPod billing/storage rates](https://github.com/runpod/docs/blob/main/accounts-billing/billing.mdx).

## Open items before a separately authorized launch

- Owner creates the RunPod account and supplies the API key under `/Volumes/NVM/AI Agent Runtime/state/runpod/`; no sign-up, payment details, credential handling, or launch occurs here.
- At launch, confirm Secure Cloud availability for all three requested GPU classes, per-second Pod billing, minimum prepay, exact current all-in estimate, and $25 stop / $30 hard-cap enforcement. Requote prices; catalog figures are snapshots.
- Use only the committed repo archive at its resulting commit SHA, the tokenizer directory and the two public token bins. Export only each run's metrics JSON; destroy each Pod and network volume, then confirm no probe resource remains.
