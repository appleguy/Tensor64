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

This is a Qwen score report, not a teacher winner decision. The owner-selected composite remains (0.80p_{mix} + 0.20p_{AA}), with pairwise five-domain DW-BPB bootstrap probability and AA v4.3.2 **PUBLIC MEASUREMENT**. Gemma remains eligible but unscored until lineage to HF base revision `24548b62` is verified or the owner directs otherwise. With Gemma unscored, no two-candidate composite or shortlist is produced and no v3 training manifest is frozen. General, SimpleWiki, and Facts remain unmapped training strata; no crosswalk is claimed.

## Related GPU0 profile status

The follow-on GPU0 L6/L7 100-step profile had an admitted first launch at 11:43:23 PDT, but the trainer exited rc=1 before training because the launcher created a nonempty save directory. WRX reports zero training steps, zero trace, and no GPU residency; the failed startup is preserved under `F:\z-tmp\s1\profile_logonly_gpu0_20261025_run1_failed_nonempty_savedir\`. The corrected run2 started at 11:46:24 PDT: launcher PID 111768, trainer Python PIDs 115924/118536; save directory is `F:\z-tmp\s1\profile_logonly_gpu0_20261025_run2\save`, with log and trace outside it at `F:\z-tmp\s1\profile_logonly_gpu0_20261025_run2\profile.log` and `...\torch_trace`. At 11:48:37 PDT WRX reported step-20 trace present (116,019,236 bytes), trainer still live after `profiler_stop`, 9,358 MiB allocated, 0% sampled utilization, compile recompilation warnings, and no failure/nonfinite signal. At logged step 50 (11:49:28 PDT), `nonfinite_total=0`, loss 7.4735, tokens_seen 6,553,600, logged 67,507 tok/s, and peak memory 8.49 GB; step-20 trace summary reports 5.911 s wall time, 2.501 s CUDA kernel time, and 0.423 busy fraction. Run2 uses the same 100-step args and `--torch-profile-step 20`; await its final finite/WHEA/throughput receipt. Run1 is not a profile measurement.
