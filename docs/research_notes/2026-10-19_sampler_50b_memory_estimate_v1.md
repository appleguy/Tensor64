# Document sampler capacity estimate for 50B-token roots

**Measured:** 2026-10-19, 4:05 PM PDT
**Lane:** M — Models & Quality (trainer/data support)
**Task:** `20261019-155612-fc6d`

## Owner ask

> “I think it makes sense to keep some training running, but most important of all, put the pedal to the metal for maximizing the size and quality of our training data set. That work seems to have been moving much too slowly. How can you make that go as fast as possible?”

The selected response was **Parallel Luna workers + early fetch**. This task measures the sampler capacity risk in that workstream.

## Result

The directory `g1_root_20261018` is already a `t64-document-superset-root-v1` root: its manifest sets `pretrain_only: true`, its span and metadata arrays are fixed-width NPY files, and it has no assistant-mask or JSON span file. The sampler's current binary/mask-free path loaded a 3.89M-document train view in **0.111 s warm-cache time** at **542,392,320 B peak RSS (517 MiB)**.

Extrapolating the measured mapped arrays and the measured fixed process overhead gives about **4.20 GB RSS per rank at 50M documents** and **12.16 GB at 150M**. The projection remains below the 20 GB per-rank trigger, even at 150M. Read-only maps create **no private per-rank copy of the index arrays**; each process maps the same files, and file-backed pages can be shared through the OS page cache. RSS can count those shared pages in each rank.

The old JSON-plus-mask path exceeds the threshold well before 50M. The optimization is already present in main from `843b907` (`Scale document sampler and add deterministic corpus views`), with existing JSON-versus-binary stream-equivalence and mmap-scale tests. No further sampler source change was needed; this task adds the measured estimate.

The trainer already exposes the new root as an opt-in through `--general-root`, `--general-view-train`, and `--general-view-val`; all default to `None` and must be supplied together. Existing trainer callers therefore keep their current data path.

## Root and measurement

The read-only root at `/Volumes/NVM/Tensor64-Private/working/t64-corpus/g1_root_20261018` contains **4,001,411 documents** and **4,594,601,985 uint16 tokens**. Its manifest declares the mask-free pretraining contract. The path name says “g1”, but the on-disk root uses the superset binary-index schema, not the legacy G1 JSON-plus-mask layout.

Using `document_corpus_view_v1.py`, I built and retained a deterministic train view under `/Volumes/NVM/AI Agent Runtime/state/zd/20261019-155612-fc6d/measurements/g1_all_train_view`. The spec selected all four registered sources, set a 10B token budget and seed 1996, and included persona-marked documents. The builder applied the root's train/locked-eval rules and selected **3,886,240 documents**, **4,465,974,104 tokens**, and **4,462,087,864 sample starts**; 24 locked-eval hits were excluded. The view build took **1.19 s** and peaked at **449,560,576 B RSS**.

The first wrapper raised `KeyError: selected_document_count` while formatting the builder result; the view had completed. The builder returns `document_count`, so the measurement was resumed with that field and the existing view was kept. No root count mismatch occurred.

The sampler measurement used the actual root and view, a 256-token sequence length, and one 32-row CPU batch. The constructor took **0.111 s** with the OS file cache warm from view creation, and `time -l` reported **542,392,320 B peak RSS**. The batch returned shapes `[32,256]`, `[32,256]`, `[32,2]` and 6,464 valid targets. All measurement processes were run with `nice -n 10` and `taskpolicy -a -c utility`; no GPU or training run was started.

### Capacity calculation

The current view loader touches 24 bytes per root document for start, length, and cumulative-start arrays, 40 bytes per root document for metadata, and 16 bytes per selected view document for view ordinals and view cumulative starts. The measured view selected 97.12% of root rows. At 4,001,411 rows, those mappings total **318,270,144 B**. Subtracting that from measured peak RSS leaves **224,122,176 B** for the interpreter, PyTorch, and fixed working overhead. The projections hold that residual constant and scale the mapped arrays by document count and the measured view ratio.

| Root documents | Binary/mask-free sampler load | Estimated per-rank RSS | Private copies of static index data per rank |
|---:|---:|---:|---:|
| 4,001,411 | **0.111 s measured**, warm cache | **0.542 GB measured** (517 MiB) | **0 B**; read-only mappings |
| 50,000,000 | **1.39 s projected**, warm cache | **4.20 GB** (3.91 GiB) | **0 B**; read-only mappings |
| 150,000,000 | **4.16 s projected**, warm cache | **12.16 GB** (11.32 GiB) | **0 B**; read-only mappings |

The time projection scales the measured constructor time by root document count. It is a warm-cache estimate; it does not predict cold storage latency or system-wide page-cache pressure. At 150M rows, the shared file-backed index pages are about 11.93 GB for a view with the measured selection ratio; each rank adds the small fixed process/working overhead reflected in its RSS estimate.

## Legacy JSON-plus-mask comparison

The full measured root cannot exercise the old loader directly: it has neither legacy JSON spans nor an assistant mask. To measure that code path without writing to the root, I made a temporary 100,000-document compatibility view from the first 100,000 ordinals of the actual train view. It uses the root's actual token spans and SHA-256 sidecar values, the five legacy JSON fields (`start`, `end`, `sha256`, `assistant_target_tokens`, `all_tokens`), and an all-one mask to represent the mask-free pretraining labels.

The legacy JSON path loaded those 100,000 rows in **0.226 s** with **450,117,632 B peak RSS**. Its 140,288,431-byte mask was memory-mapped and scanned; the process baseline was 185,696,256 B. Subtracting the baseline and resident mask from peak RSS leaves about **1,241 B per document** for the legacy JSON/Python span structures at peak. This is a linear estimate from a 100k view, not a full 4M legacy-root run.

Using the measured root average of 1,148.25 tokens per document, and one mask byte per token, gives the following counterfactual per-rank RSS estimates for the legacy path. The mask remains file-backed and can be physically shared between ranks, but each rank's RSS includes the pages it scans; each rank also builds its own private JSON objects.

| Documents | Legacy assistant-mask pages | Legacy JSON/Python peak estimate | Total legacy RSS estimate per rank |
|---:|---:|---:|---:|
| 4,001,411 | 4.59 GB | 4.97 GB | **9.75 GB** |
| 50,000,000 | 57.41 GB | 62.07 GB | **119.66 GB** |
| 150,000,000 | 172.24 GB | 186.20 GB | **358.62 GB** |

This estimate supports the mmap and mask-free superset path already in main. Existing callers with legacy split-specific JSON-plus-mask roots retain that path and behavior; binary superset roots opt into the new format through their manifest/index contract and require an explicit view index.

## Verification

- `python -m unittest experiments.t64_quality.test_document_masked_sampler_scale_v1`: **10 tests passed**. Coverage includes byte-identical JSON-versus-binary batches, mask-free pretraining, and a one-million-document mmap/RAM check.
- On the temporary 100k-document view derived from the actual root, JSON and binary loaders produced **16 byte-identical CPU batches** of 32 rows with seed 982, including inputs, labels, left context, and valid-target counts.
- A direct CPU batch from the full 3.89M-document view completed successfully.

Raw measurement outputs and the retained full train view are under `/Volumes/NVM/AI Agent Runtime/state/zd/20261019-155612-fc6d/measurements/`; no private corpus files were copied into the repository.
