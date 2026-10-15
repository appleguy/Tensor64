# Open SLM reproduction and practical WRX80 pilots (2026-10-15)

**Owner lane:** M, Models & Quality. **Status:** upstream audited; small upstream config files acquired; two Ultra-native matched experiments STAGED, NOT RUNNING. This is a handoff for the principal/training coordinator, not a new queue owner. No existing GPU job, console, production process, or unrelated checkout files were altered.

## Release audit: original-training reproducibility

| Family / checkpoint | Original data availability | Upstream training implementation / configs | Intermediate states | Rights / constraint |
| --- | --- | --- | --- | --- |
| EleutherAI Pythia 14M/31M/70M | Released tokenized Pile and deduped-Pile idxmaps preserving ordering (very large, Pile component rights vary) | [pythia](https://github.com/EleutherAI/pythia) configs and GPT-NeoX v1.0 reproduction commands | 154 weight checkpoints/model at step0, early logarithmic steps, then every 1000 steps; optimizer state not universally hosted | Model/code Apache-2.0; Pile source-level licensing must be checked; avoid bulk download for a tiny test |
| Ai2 OLMo-2-0425-1B; 20M tiny example | OLMo-mix-1124 and Dolmino-mix-1124 published; CSV manifests describe stages; large streaming dataset | [OLMo](https://github.com/allenai/OLMo) has stage-1, stage-2, tiny OLMo-20M config and reproducibility. Latest development points to [OLMo-core](https://github.com/allenai/OLMo-core) | OLMo2 1B checkpoint series with every ~1000 steps, stage boundaries and alternate phase-2 seeds | Code/model Apache-2.0; dataset cards currently ODC-BY; observe constituent-data terms |
| HuggingFaceTB SmolLM2-135M | Public FineWeb-Edu, DCLM, code, specialized datasets, mixing rationale; 2T-token original training requires substantial cluster | [smollm/pre-training](https://github.com/huggingface/smollm/tree/main/pre-training), Nanotron configs and data-centric paper | **Actual 135M final and pre-decay Nanotron checkpoints INCLUDING optimizer state** at [SmolLM2-nanotron-ckpt](https://huggingface.co/HuggingFaceTB/SmolLM2-nanotron-ckpt); not a dense historical trajectory | Code/model Apache-2.0; individual datasets differ (SmolLM-Corpus card ODC-BY). Python-Edu dataset shard includes blob metadata, NOT code content |
| Meta MobileLLM-R1-140M | Source names and quantified phase 1/2 pretrain/midtrain/SFT mixtures; exact original dataset snapshot/order not fully delivered | [MobileLLM-R1](https://github.com/facebookresearch/MobileLLM-R1) example scripts for pretrain, midtrain and SFT, with training settings | Stage-boundary model refs; repository still says fine-grained intermediate checkpoints **Coming Soon** | **FAIR-NC noncommercial**, not Apache; treat output and derivatives separately; HF pinned config/tokenizer files returned 401 in this audit |
| TII Falcon-H1-Tiny-90M-Base | Data strategy, studies and recipe ideas described in technical blog; exact original token corpus/order not verified downloadable | Architecture config and inference implementation available; technical report/blog, not full exact training reproduction package | Base/fine-tuned checkpoints, no demonstrated full step series or public original optimizer states | **Falcon-LLM License**, not Apache; review before reuse/release |
| IBM Granite-4.0-H-350M-Base | Open + proprietary mixture, disclosed 10T/2T/2T/0.5T stages, **cannot exactly reproduce original data** | HF architecture config and [Granite 4.0 Nano](https://github.com/ibm-granite/granite-4.0-nano-language-models); architecture imitation with public data feasible | Base and task variants, not verified original optimizer/step series | Model Apache-2.0; proprietary data unavailable |

**Interpretation:** model license does not authorize each underlying training text. Reproduction ratings describe source availability, not an independently demonstrated byte-identical replay. Pythia is the best deterministic learning-dynamics oracle, SmolLM2 the best small optimizer-resume example, MobileLLM the best published phased mixture, and Granite/Falcon good distinct architecture controls. Full production-training compute for any of these is outside this small WRX80 pilot.

## Acquired: actual immutable upstream configuration artifacts

Acquisition tool: `scripts/research/acquire_open_slm_repro_metadata.py`. The actual local inventory is `/Volumes/NVM/Tensor64-Private/working/t64-open-slm-repro-20261015/acquisition_manifest.json` (not public Git). It records full commit, license string, pinned upstream URL, SHA-256, size, and any HTTP failures.

| Source | Pinned HF revision |
| --- | --- |
| Pythia 70M | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` |
| OLMo2 1B | `a1847dff35000b4271fa70afc5db10fd29fedbdf` |
| SmolLM2 135M | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| MobileLLM-R1 140M base | `27cb0e3b88e117559000732d26d3b08d0339cf7e` |
| Falcon-H1 Tiny 90M base | `7994372e93b62822ae25f8bfb19f653649cea3a3` |
| Granite hybrid 350M base | `dc555b6939c863bb96034d1eae7601da36bd42e4` |
| SmolLM2 Nanotron checkpoint catalog | `1d4b5389c70476e372ebe3666a3040cdc20bbeb0` |

**26 config/card/checkpoint-metadata files acquired** (not heavy weights), including six separate Nanotron 135M final/pre-decay YAML/metadata/configs. Additionally, **six pinned upstream training-recipe files** were downloaded and SHA-verified at `upstream_training_code/`: Pythia 14M/31M/70M GPT-NeoX YAMLs (GitHub `a19eecb807ec2c79a39ebf18108816e6ffffc1d5`), OLMo-20M tiny YAML (`090253dac6688f2532509daa7aa2eb5fae50e956`), SmolLM2-135M Nanotron YAML (`438be18dae658a638f3a6976fdf5190bb6d68619`), and MobileLLM-R1 pretraining launch script (`f518dc7e402876fc694a827385ed25de31242905`). These are original-recipe references, not validated one-GPU drop-in executables. Public HF datasets inventoried at pinned revisions: Pythia idxmaps `28537de46cfab0e347a892f1c68df35cd179cc08`, SmolLM corpus `3ba9d605774198c5868892d7a8deda78031a781f`, OLMo mix `99ee6aaace88779d1ef099d36251b91101c1679b`, Dolmino mix `a319f19eef1e257417b11ea8c30da266ae175557`. OLMo very large index retrieved as selective metadata only. Mobile config/tokenizer returned **HTTP 401**; README was captured; do not claim those config downloads succeeded. No model weights, full Pythia idxmaps, or fresh raw training data were downloaded in this audit.

## Already downloaded corpus: reuse, don't duplicate

See `docs/research_notes/2026-10-13_ultra_verified_dataset_acquisition_execution_v3.md`. Existing Mac private source corpus has **8,198,583,319 bytes SHA-verified**; seven usable data shards have **7,876,649,844 bytes** in the E: raw cache, and `compiled_pilot_10k_v2` has **48,513,272 measured tokens**. The compiled dataset is a mixed Ultra corpus with frozen 8K tokenizer; it is **NOT** the Pythia or SmolLM2 original training stream. The Python-Edu shard is metadata only, unusable as raw code text. Do not count SFT tokens as pretraining or double count overlapping corpus variants.

## Staged WRX80 recipe tests

`experiments/t64_quality/open_slm_repro_pilot_specs_v1.json` defines a **matched two-arm 1,048,576-token each** native-Windows CUDA experiment, identical resident Ultra L30 topology, 8K tokenizer, document-disjoint English/facts v2 source, seed 1996, 128 steps, microbatch 16, gradient accumulation 4, context 128, LR 6e-4 and validations every 32 steps.

- R0 `general=0.92,reasoning=0.08`: control matching the existing queue mix.
- R1 `general=0.70,reasoning=0.30`: deliberately altered curriculum inspired by MobileLLM/SmolLM2 data-centric results, not an attempt to reproduce their training.

**Admission: currently BLOCKED from GPU launch.** WRX80 English/facts long serial queue still has queued jobs; owner rule is one CUDA job. GPU may be idle between jobs, but this is not admission. E: had 26,915,393,536 free bytes when inspected; below the older 40 GiB acquisition sync floor, though above the long-queue's currently configured 20 GiB minimum. Never write new data there without checking current queue requirements and free-space policy. Do not launch pilots independently; the coordinator must admit them *after* earlier jobs and check fresh free VRAM, disk, run identity and source SHA. Do not enqueue duplicate jobs or displace current inference. Use the current `train_t64cs.py` and existing evaluation pipeline rather than standing up a new trainer/daemon.

**Acceptance:** complete checkpoint receipt + SHA, independent heldout NLL, fixed common 48x128 continuations, optimizer-step and tokens/sec logs, peak VRAM, and deployment size/latency prediction before interpreting the curriculum delta. This experiment tests dataset composition only, not comparative architectural superiority.

## Coordinator handoff / next bounded increments

1. Read this note and existing `docs/research_notes/2026-10-15_wrx80_engram_training_recommendation.md`; do not override the principal hold or English long queue.
2. After queue release, check both source and tokenizer manifests by SHA, E: free-space policy, Windows-native CUDA availability and absence of conflicting heavyweight jobs.
3. Admit tiny two-arm recipe by reusing the existing serial queue interface. Do not manually run a second concurrent trainer; only then compare loss and 48x128 generations.
4. Separately do a *cheap checkpoint-resume verification*: compare SmolLM2 135M pre-decay optimizer state against final checkpoint YAML metadata before fetching weights; consider a **small** optimizer snapshot only when disk admission allows.
5. Later build a Pythia 14M/31M `step0, step1, step2, step4` regression using exact tokenizer/position ordering. Do not download the full 825 GiB Pile or instantiate a multi-GPU training setup merely to run a tiny calibration.

References: upstream model/dataset and code URLs in the table; local acquisition manifest and existing v3 corpus receipts contain exact SHA/revisions. Preserve model/architecture/data rights separately.
