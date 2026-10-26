# Qwen teacher score — owner retry

**Status:** MEASURED-WRX80-GPU; result is **UNCLEAN** for ranking because the item-level training/evaluation disjointness receipt is missing and the General training index has 178 locked-evaluation hits. The scorer's per-document receipt is present and verified; it is distinct from the missing disjointness receipt.

## Result

Candidate: Qwen3.5-35B-A3B-Base Q4_K_M, GGUF SHA-256 `312b8fad2b5ff8c941e7fa8efd013d67b426ad46279e592de615e57b865ce0c8`; tokenizer SHA-256 `fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927`. Run used llama.cpp on WRX80 GPU1 (RTX 4090), one card, all model layers on GPU, maximum 1,024 UTF-8 bytes per score window. GGUF metadata identifies the artifact as Base, but a conversion record tying this Q4_K_M hash to the HF base snapshot is not available.

| Panel | Documents | UTF-8 bytes | BPB, lower is better | Status |
|---|---:|---:|---:|---|
| Stage A clean | 499 | 2,588,362 | 0.839243058963 | UNCLEAN for item-level disjointness |
| Stage B full | 2,499 | 8,661,677 | 0.818059832311 | UNCLEAN; includes 79 flagged documents |
| Stage B unflagged | 2,420 | 8,290,724 | 0.818206050628 | UNCLEAN; excludes the 79 flagged documents |

The five-domain rows below retain each panel's raw-byte weight. These weights describe the evaluation panels only; they do not assert a crosswalk to the training strata.

| Panel | Domain | Documents | Bytes | Panel byte share | BPB |
|---|---|---:|---:|---:|---:|
| Stage A clean | books | 103 | 790,463 | 30.5391% | 0.924848335655 |
| Stage A clean | QA | 101 | 287,759 | 11.1174% | 0.977049398765 |
| Stage A clean | recent encyclopedic | 93 | 566,399 | 21.8825% | 0.793663747724 |
| Stage A clean | science | 100 | 513,949 | 19.8561% | 0.719316054358 |
| Stage A clean | web-edu | 102 | 429,792 | 16.6048% | 0.793010513990 |
| Stage B full | books | 500 | 2,254,723 | 26.0310% | 0.902365526710 |
| Stage B full | QA | 500 | 1,545,257 | 17.8402% | 0.912469283675 |
| Stage B full | recent encyclopedic | 500 | 1,594,498 | 18.4087% | 0.746975472916 |
| Stage B full | science | 500 | 1,486,297 | 17.1595% | 0.723547577528 |
| Stage B full | web-edu | 499 | 1,780,902 | 20.5607% | 0.771928319096 |
| Stage B unflagged | books | 429 | 1,920,185 | 23.1606% | 0.916891650835 |
| Stage B unflagged | QA | 499 | 1,540,324 | 18.5789% | 0.912109821801 |
| Stage B unflagged | recent encyclopedic | 500 | 1,594,498 | 19.2323% | 0.746975472916 |
| Stage B unflagged | science | 493 | 1,454,815 | 17.5475% | 0.723249837416 |
| Stage B unflagged | web-edu | 499 | 1,780,902 | 21.4807% | 0.771928319096 |

## Data integrity and run health

- Input manifests: Stage A `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee`; Stage B `0ffd757a2170dbe634921a34635517103ae0e7f3e853b240ba5e0946d569b360`; Stage B flag sidecar `f98545b19a9f18cd6a34826908337cbe8bb2003f6bbac6ff5c284761f9eaa933`. The sidecar's `matched >= 80` rule selects 79 unique IDs; each matches a Stage B manifest ID and domain.
- Per-document receipt has 2,998 unique rows: 499 Stage A and 2,499 Stage B, including 79 flagged and 2,420 unflagged rows. Aggregate totals and BPB values reproduce from those rows. Artifact hashes are listed in `qwen_owner_retry_manifest.json`.
- Scoring receipt SHA-256: `f2078eb7c26fbcd66f343cd32aefa5a9428954a4cd2e2a06108d4a6e1466977a`; per-document JSONL SHA-256: `39477b5240ee054c86605e78859276da01dcce0fd7dc21af7f82ae0e515e57f9`; health SHA-256: `d3015858158c4ea3de068ec763d3a9c9fedf6826fea4f4ef23cee4be204d68be`; run manifest SHA-256: `52055134e36008433f7c644928c8deecd055b3a8bdec7d2b43bb90fb297ccf75`.
- The scoring run finished 2026-10-25 11:39:02 PDT with process exit 0 and finite scores. It had zero nonfinite signals, zero retries, no guard stop, no uncorrected/fatal WHEA and no driver reset. Corrected PCIe Event 17 totaled 56 during the run (GPU1 bus 0x02: 17; GPU2 bus 0x70: 39) versus run-start 15-minute baseline 6 (2 and 4 respectively); under the owner ruling these corrected events are informational.
- The separate item-level receipt proving training/selection/confirmation/lockbox disjointness is missing. The available General train/validation index audit reports 178/4 locked-eval hits. Do not describe this result as clean.

## Ranking disposition

This is a Qwen score report, not a teacher winner decision. The owner confirmed `100% p_mix + 0% p_AA`: pairwise 10,000-replicate document/source-cluster bootstrap win probability on five-domain raw-byte DW-BPB; AA v4.3.2 remains `PUBLIC MEASUREMENT` and is reported alongside with zero weight. This Qwen-only report cannot determine the pairwise `p_mix`; the shared Nemotron Lightning attempt aborted before producing scores or receipts. Gemma remains eligible but unscored until lineage to HF base revision `24548b62` is verified or the owner directs otherwise. No shortlist freeze is allowed. After required score reporting, freeze the v3 manifest and ledger its SHA. General, SimpleWiki, and Facts remain unmapped training strata; no crosswalk is claimed. All affected scores and any composite remain `UNCLEAN` because the item-level disjointness receipt is missing and the General training-index audit found 178 locked-evaluation hits.

## Related GPU0 profile status

The follow-on GPU0 L6/L7 100-step profile had an admitted first launch at 11:43:23 PDT, but the trainer exited rc=1 before training because the launcher created a nonempty save directory. It used no GPU steps or trace and remains preserved under `F:\z-tmp\s1\profile_logonly_gpu0_20261025_run1_failed_nonempty_savedir\`; it is not a profile measurement.

The corrected GPU0 run2 completed 100 steps from 11:46:24 to 11:50:44 PDT, exit 0, with `nonfinite_total=0`, final loss 6.3731, 13,107,200 tokens seen, logged throughput 79,269 tokens/s, peak 8.65 GB, and final checkpoint save time 1.98 s. Its aggregate throughput including compile/startup, the profiled update, checkpoint and validation is 50,357.302 tokens/s (13,107,200 / 260.284 s); this includes substantial fixed work and must not be compared directly with the progress logger's interval `tok_s`. The validation NLLs are General 6.5681, SimpleWiki 6.5069, and Facts 5.5153.

The zero-based step-20 profiler capture (`trace_step20.json`, 116,019,236 bytes, SHA-256 `41e5170830f34534414f9c666ca35f9ae4795b50a118f57938605341561f6e2b`) measured 5.9114871 s wall time and 2.5013034 s CUDA-kernel time, a 0.4231259 kernel-active fraction. About 57.7% of that instrumented update's wall time was outside CUDA kernels. Removing all such gaps would give a purely mathematical 2.36x ceiling for this captured update, not an attainable throughput forecast: no roofline, SM occupancy, or theoretical GPU ceiling was measured. The trace was captured during the 1,000-step LR warmup with profiler overhead; compile-limit warnings appeared for `post` and `_route`, but there was no retry or failure. Trace summary: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/s3/profile_gpu0_run2/torch_trace/summary_step20.json` (SHA-256 `de3f6fbad07a9d682a475bc036a1a7b2ae6023e48d56374f589ded3a651b6a8e`); full host receipt: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/s3/profile_gpu0_run2_receipt.json` (SHA-256 `f8da08edc1cf3ebd431f7fc8149bf81434ca914ed79856c06e5a16d9a0a3fed9`).

The run window had three corrected Event 17 events (one on GPU1 bus 0x02 and two on upstream switch bus 0x61; zero on GPU0 bus 0x01), versus 18 in the preceding 15 minutes. There were no other WHEA event IDs, fatal or uncorrected WHEA, Display 4101, or `nvlddmkm` reset. Under the owner ruling corrected Event 17 is informational. WRX completed the actual G2 shard inventory afterward: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/s3/g2_hash_inventory_20261025.json`, SHA-256 `7c4be057793489fec3a1a536290030107621358c41d6b82c71ddd060029deb35`; all 21 listed G2/SimpleWiki/Facts outputs match their manifests, and the general.bin 86 GB content hash was computed after the profile.
