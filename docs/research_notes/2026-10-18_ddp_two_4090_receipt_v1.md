# Two RTX 4090 DDP training receipt

**Date:** 2026-10-18 PDT

**Status:** DDP implementation and Mac CPU correctness checks complete. The WRX80 two-4090 smoke ran under the Lead's allocated window on 2026-10-18; measured results are below.

## Implementation

`experiments/t64_quality/train_t64cs.py` now enters stock PyTorch DDP only when `torchrun` sets `WORLD_SIZE > 1`. Backend `auto` selects Gloo on native Windows, NCCL for CUDA on other systems when available, and Gloo otherwise. Each process selects its `LOCAL_RANK` CUDA device. No custom gradient collectives were added; a startup barrier only coordinates rank-0 creation of shared run files.

DDP requires `batch_size * seq_len * grad_accum * world_size == --global-batch-tokens` (default 131,072 positions per optimizer step). The LR schedule remains step-based. Progress token counts and `tok_s` use the global batch; the logged training loss is explicitly labeled as rank 0's local final microbatch. Gradient synchronization is suppressed with `DDP.no_sync()` on accumulated microbatches except the last.

The legacy and v2 samplers receive deterministic `(seed, rank, step, microbatch)` seeds. Their DDP start-position sets are partitioned by rank residue, so two ranks cannot draw the same indexed start in a microbatch; sampling remains with replacement across steps. The seed and step reconstruct the sampler stream after resume. DDP checkpoints record and enforce world size, global batch, local batch, sequence length, accumulation, seed, sampler schema, and compression mode. Single-process checkpoints retain their legacy fields and load behavior.

The current DDP entrypoint still requires `persona=0` because its separate synthesized persona stream does not use bit-2-marked superset views. The new corpus view sampler supports explicit persona-marker inclusion or exclusion; wiring that view format through the trainer CLI remains a follow-up. The legacy single-process default remains untouched for byte-identical output compatibility.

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

Use the exact architecture, tokenizer, eligible corpus, seed, LR schedule, and precision from the recorded approximately 175K tok/s single-GPU run. Use `persona=0` for this smoke because the current DDP entrypoint cannot consume bit-2-controlled superset views. If the 175K reference used a retired or otherwise ineligible data mix, treat it as context and use the first single-GPU leg as the matched reference for the selected approved corpus. Keep the global step batch at 131,072. For its existing `batch=64, seq=256, accum=8` recipe, use local batch 32 per GPU under two-rank DDP.

1. Run a 3-minute single-GPU reference on `cuda:0` with the existing recipe and a new, create-only output directory.
2. Run at most 10 minutes with native Windows `torchrun --standalone --nproc_per_node=2`, `--ddp-backend gloo`, `--batch-size 32 --seq-len 256 --grad-accum 8 --global-batch-tokens 131072`, `--ddp-bucket-cap-mb 25`, compression `none`, and the same architecture/data settings. Use a unique output directory, `--no-resume`, `--no-persona-eval`, `--val-every 2147483647`, `--log-every 10`, and `--ckpt-every 50`; stop after the latest checkpoint is complete. Reserve two minutes for launch, teardown, and review. Do not run concurrent training jobs.
3. Analyze both progress directories with `experiments/t64_quality/training_speed_audit.py`. Compare median steady interval aggregate tok/s and p10/p90 against 175K; exclude checkpoint-ending intervals. Confirm both CUDA devices were active and record per-GPU memory, utilization, step time, checkpoint time, and whether the run completed without hangs. Treat these as host-training throughput, not N64 inference performance.

PyTorch 2.9 documents Windows distributed support as prototype, with Gloo but no NCCL, and says Gloo runs slower than NCCL for GPUs. The source docs therefore support a performance risk, not a WRX80 throughput prediction. If measured Gloo aggregate throughput is below the single-GPU reference or does not justify the extra GPU, WSL2+NCCL is an option for the WRX80 Lead to evaluate; no WSL installation or host configuration change was made here.

## Large-corpus root format and deterministic views

Agreed with the T64 Data Lead on 2026-10-18. G1 remains on its existing mask plus JSON `doc_spans` format. G2 roots use the following fixed-width representation; no converter should invent metadata for old G1 rows whose screening provenance is absent.

### Root and binary index

The root `build_manifest.json` uses schema `t64-document-superset-root-v1`, sets `pretrain_only: true`, declares the frozen tokenizer (`vocab_size: 8192`, `dtype: uint16`, tokenizer SHA), and contains:

```json
{
  "schema": "t64-document-superset-root-v1",
  "pretrain_only": true,
  "tokenizer": {"vocab_size": 8192, "dtype": "uint16", "sha256": "<64 hex chars>"},
  "document_index": {"schema": "t64-document-binary-index-v1"},
  "files": {"<root-relative-file>": {"sha256": "<64 hex chars>", "bytes": 123}},
  "registries": {
    "sources": [{"source_id": 0, "name": "fineweb_edu_dedup", "license": "...", "revision": "..."}],
    "shards": [{"shard_id": 0, "source_id": 0, "filename": "...parquet", "lfs_sha256": "<64 hex chars>"}],
    "policy_screens": [{"policy_screen_version": 1, "rule_module_sha256": "<64 hex chars>", "marker_list_sha256": "<64 hex chars>"}],
    "source_groups": {"path": "groups.tsv", "sha256": "<64 hex chars>"}
  }
}
```

Source IDs are `0=fineweb_edu_dedup`, `1=dclm_edu`, `2=cosmopedia_v2`, `3=wikipedia_en`; source records include license and pinned revision. Shard IDs are uint32 and map one parquet file to source ID, filename, and LFS SHA-256. Policy ID 1 is `policy-screen-pretrain-v1`, with both the rule-module and G1/G2 marker-list SHA-256 recorded in the policy registry. Other numeric registries are append-only.

The G2 superset has one `<family>.bin` token stream and one global index: `<family>.doc_spans.start.npy`, `.length.npy`, `.cumulative_starts.npy`, and `.metadata.npy`. Train and validation are views over this same family file, chosen by `holdout_flag`; the document ordinal is the global row in this family index. The first three are little-endian int64 NPY arrays opened with `mmap_mode="r"`, `allow_pickle=False`. Starts are contiguous token offsets, lengths include EOS, and `metadata.token_count == length`. The cumulative array is the prefix sum of `max(length - 1, 0)` for mask-free pretraining. It is required for roots above one million rows so sampler startup never constructs a full in-memory prefix array. A mask-free pretraining root has no assistant-mask file and requires the manifest's exact `pretrain_only: true` declaration. Existing split-specific G1 files keep their current names and behavior.

`metadata.npy` is a packed 40-byte NumPy structured row with this exact field order and dtype:

| Field | NumPy dtype | Meaning |
|---|---|---|
| `source_id` | `<u4` | Source registry ID |
| `shard_id` | `<u4` | Parquet shard registry ID |
| `source_group_id` | `<u4` | 0 unknown; otherwise stable group registry ID |
| `quality_score` | `<f4` | Source-normalized score; NaN unknown |
| `quality_int` | `u1` | Quantized source score; 255 unknown |
| `policy_screen_version` | `<u2` | Policy registry ID |
| `near_dup_cluster_id` | `<u8` | 0 means no duplicate found; otherwise canonical ordinal + 1 |
| `token_count` | `<u4` | Span length including EOS |
| `holdout_flag` | `u1` | Bitfield below |
| `fasttext_score` | `<f4` | Optional per-source auxiliary score; NaN unknown |
| `language_score` | `<f4` | Optional per-source auxiliary score; NaN unknown |

The DCLM-Edu mapping copies `edu_score` / `edu_int_score` to `quality_score` / `quality_int`; other agreed sources write NaN / 255 where no such score exists. Per-source quality thresholds therefore never compare scores across different source scales. `source_group_id` maps through a separate UTF-8 `groups.tsv` with header `source_group_id<TAB>group_string`; the manifest pins its SHA-256. ID 0 means unknown; nonzero IDs are assigned in first-appearance order and are never renumbered. `docmeta.jsonl` (or Parquet) holds URL, original ID, shard/row, and title keyed by global `doc_ordinal`, not in the numeric index.

`holdout_flag` bits are: bit 0 = validation member (source-group hash, `val_ppm=30000`, salt `t64-v2-1996`); bit 1 = locked-eval hit (always excluded); bit 2 = persona marker (view spec explicitly includes or excludes); remaining bits reserved. The optional `.sha256.bin` is raw row-aligned 32-byte SHA-256 values. Its absence does not weaken view sampling: bit 1 remains mandatory, and the locked-eval wrapper checks the view's split-specific bit-1 count against the pinned exclusion set before accepting a view.

After the superset build, `g2_locked_eval_v1.py` marks bit 1 and regenerates every root-file hash before writing the manifest last. Its `locked_eval` object uses schema `t64-locked-eval-scan-v1`; it contains `exclusion_set_sha256`, `split_hit_counts` (`train` = bit 1 set and bit 0 clear; `val` = both bits set), `total_hit_count`, scanner and fixture/tokenizer identities, prompt and token-variant counts, exact/cross-document counts, a result, and `hits_file: "locked_eval_hits.json"`. The exclusion SHA is over newline-joined sorted unique hit document SHA-256 hex strings. The hit sidecar stores sorted `doc_ordinals` and the unique `doc_sha256` list. The scanner checks 48 locked prompts through 288 frozen-tokenizer variants using exact token subsequences; it ignores matches that cross document boundaries and does not claim semantic or paraphrase disjointness.

The view builder requires this contract, verifies the hit-sidecar hash and exclusion-set digest, checks that the sidecar ordinals exactly match bit 1 in the mmap metadata, and verifies both split counts and the total. It records the requested split's count in the view receipt. The root counts describe all locked hits by split, independent of source, quality, persona, or token budget. When the optional raw SHA sidecar is present, the locked-eval sampler checks the hit SHA set against the pinned split-specific set; without it, mandatory bit-1 exclusion and count validation remain active.

The builder appends documents in deterministic screening order, emits uint16 tokens with EOS, int64 start/length/prefix arrays, and one metadata row per document ordinal. It writes all files to temporary paths, flushes and renames them, then writes `build_manifest.json` last with SHA-256 values for every root file. It must not renumber old documents when extending a pool. Group-disjoint train/validation assignment is made before token-stream compilation and recorded in bit 0. G1's existing JSON fields remain `start`, `end`, `sha256`, `assistant_target_tokens`, and `all_tokens`; adding a binary offset index to a legacy root may stream-convert those offsets, but must retain JSON and cannot fabricate the new metadata columns.

### View specification and output

`experiments/t64_quality/document_corpus_view_v1.py` takes one JSON spec and streams metadata in bounded chunks. For example:

```json
{
  "schema": "t64-document-view-spec-v1",
  "split": "train",
  "sources": [
    {"source_id": 0, "weight": 0.5, "min_policy_screen_version": 1},
    {"source_id": 1, "weight": 0.5, "min_policy_screen_version": 1}
  ],
  "quality_thresholds": {"1": {"min_score": 0.7, "min_int": 3}},
  "token_budget": 5000000000,
  "seed": 1996,
  "persona_marker": "exclude",
  "exclusions": {
    "source_group_ids": [42],
    "near_dup_cluster_ids": [],
    "document_sha256": []
  }
}
```

Weights are target token shares. The selector water-fills the budget across sources with available eligible token mass, then uses a stable SplitMix64 priority from seed, source ID, and global document ordinal for probability-proportional-to-token-mass selection. Whole documents only are emitted; it never exceeds the token budget and can underfill because documents are indivisible and selection is sampled. A shortest eligible document is reserved per source when it fits that source's quota. Training excludes bit 0; validation selects bit 0; both always exclude bit 1; `persona_marker` explicitly controls bit 2. Per-source quality thresholds fail closed on unknown NaN/255 values. Source-scoped minimum policy-screen versions are part of each source entry. Explicit exclusions cover source-group IDs, near-duplicate cluster IDs, and optional document SHA values.

Output is a sorted little-endian int64 `.view_doc_ordinals.npy` of global rows plus `.view_cumulative_starts.npy`; the sampler accepts these through `view_indices={family: path}`. `.view_receipt.json` records canonical-spec SHA-256, root-manifest SHA-256, selected-index SHA-256, selected document/token/start counts, per-source counts, quota, the split-specific `locked_eval_hit_count`, and the mandatory holdout behavior. The spec hash is SHA-256 of canonical UTF-8 JSON (sorted keys, compact separators, one trailing newline); the index hash covers the complete NPY artifact. Output order is ascending global document ordinal, independent of chunk size. No strings or token data are copied into a view.

CPU verification on 2026-10-18: 20 focused sampler, view, locked-eval, boundary, and DDP tests passed after the scanner-manifest checks. Coverage includes JSON-versus-binary byte identity, mask-free pretraining, missing-mask rejection, a one-million-row mmap/RAM check with less than 64 MiB of traced Python allocation, deterministic filtered view output, scanner-manifest and sidecar validation, train/validation holdout semantics over one global family file, exact locked-eval SHA validation with and without the optional raw SHA sidecar, sampler use of view ordinals, and repeatable disjoint DDP rank sampling. The Data Lead separately reported a six-document synthetic scanner run with both matching docs flagged (`train=2`, `val=0`).

### Upstream format check

NumPy's current I/O API directly supports memory-mapped `.npy` arrays with `numpy.load(mmap_mode="r", allow_pickle=False)`, matching the existing runtime dependency and fixed-width index access pattern ([NumPy `load`](https://numpy.org/doc/stable/reference/generated/numpy.load.html), [NumPy file I/O guide](https://numpy.org/doc/stable/user/how-to-io.html)). Apache Arrow also supports memory-mapped Arrow IPC files, but its Parquet documentation explains that compressed Parquet cannot be directly memory-mapped as an array ([Arrow memory maps](https://arrow.apache.org/docs/python/generated/pyarrow.MemoryMappedFile.html), [Arrow Parquet](https://arrow.apache.org/docs/python/parquet/parquet.html)). Decision: keep source parquet decoding in the data builder and use NPY for the compiled numeric index; adding a second runtime index dependency gives no useful benefit for this fixed-width sampler.

## WRX80 smoke results (2026-10-18 PDT)

The run used the read-only L254 recipe from `T:\z-scratch\t64q1\runs\longq_L254_ev3_2p8b_knowledge_int4_1p5x_20261013\run_meta.json`, deployed code at `c6a2523`, the queue Python environment (`E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe`, PyTorch `2.3.1+cu121`, NumPy `1.26.4`), and the same L254 tokenizer, refined-v2 corpus, knowledge root, policy exclusion, model shape, data mix, seed, and optimizer settings. Persona evaluation was disabled as required. Both legs kept global batch at 131,072 tokens/step, warmup at 1,000 steps, and `qat_start_frac=1.0` so this short smoke stayed outside QAT in both legs. The single-GPU leg used 150 steps at batch 64; DDP used 50 steps at batch 32/rank, sequence length 256, accumulation 8, two ranks, Gloo, a 25 MiB bucket cap, gradient-as-bucket-view, and no compression. The successful DDP leg used stock `python -m torch.distributed.run` with its static rendezvous mode because the venv did not contain the advertised `torchrun.exe` and `--standalone` crashed in Windows c10d rendezvous before launching workers.

| Run | Steps / tokens | Steady aggregate throughput | Device observations |
|---|---:|---:|---|
| Single `cuda:0` (`ddp_smoke_single_20261018_1449_l254`) | 150 / 19.66M | median **187,245.7** tok/s; p10 **163,840.0**; p90 **187,245.7** (11 steady intervals). Final logged cumulative rate: 169,472 tok/s. | `nvidia-smi` sample: 9,816 MiB, 93% utilization. Trainer-reported peak: 8.77 GiB. |
| Two-GPU Gloo (`ddp_smoke_pair_static_20261018_1452_l254`) | 50 / 6.55M | aggregate median **33,608.2** tok/s; p10 **33,608.2**; p90 **34,492.6** (3 steady intervals). Final logged cumulative rate: 32,280 tok/s. | `nvidia-smi` samples: `cuda:0` 7,018 MiB and `cuda:1` 6,829 MiB; active utilization samples ranged 80–85% on `cuda:0` and 8–82% on `cuda:1`. Trainer-reported rank peak: 5.75 GiB. |

Rates and percentiles come from `training_speed_audit.py` in `T:\z-scratch\t64q1\runs\ddp_smoke_pair_static_20261018_1452_l254\speed_audit.json`; checkpoint-ending intervals were excluded. The 3- and 11-interval sample sizes are short-run estimates. The two-GPU median is about **18%** of the matched one-GPU median, so native Windows Gloo is not a useful production-throughput path for this workload. WSL2+NCCL is a candidate for the WRX80 Lead to evaluate; no WSL install or host configuration change was made.

The `--standalone` attempt exited with a Windows access violation in `c10d_rendezvous_backend` before worker startup. Static rendezvous started both Gloo ranks and made progress, with transient socket warnings for the `WRX80` host name. After the complete step-50 checkpoint, Ctrl+C stopped the run; the launcher reported an unsupported-signal `ValueError` during shutdown, but its worker PIDs exited and both allocated GPUs were verified idle at 14:56 PDT (`cuda:0` 0 MiB/0%, `cuda:1` 149 MiB/0%). No training or queue process remained, the 3090 was not queried or used, and all new run/audit output was under `T:\z-scratch\t64q1\runs\ddp_smoke_*`.
