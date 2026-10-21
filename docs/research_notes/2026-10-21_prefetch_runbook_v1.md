# Mac NVM to WRX80 read-path probe and prefetch runbook

This kit measures the N: Mac NVM path against the existing F: root, then offers standalone cache warming, staging, and deterministic sampler read-ahead. It does not change trainer code or running jobs. Probe results are host measurements, not physical N64 measurements.

## Run the N: versus F: probe

Make the committed `experiments/t64_quality/prefetch/` files available in the WRX80 checkout at `F:\Tensor64`, then ask the Data Lead to run this from the Mac:

```sh
ssh wrx80 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "F:\Tensor64\experiments\t64_quality\prefetch\run_n_drive_probe_interactive.ps1"'
```

The launcher creates and runs a one-shot interactive scheduled task with `schtasks /create /sc once /it /ru <interactive user> ...` and `schtasks /run`. It uses the current Windows domain and user by default; if the interactive desktop uses a different account, pass `-InteractiveUser 'DOMAIN\user'`. The task is necessary because N: is visible to the interactive logon session, not to the SSH session. The probe itself writes JSON, stdout, and stderr under `F:\Tensor64\g2\logs\`.

The default probe reads 256 MiB per sequential case in 8 MiB blocks at 1, 4, and 8 threads; performs 1,000 random reads each at 2.6 KiB, 64 KiB, and 1 MiB; and replays 100,000 general-view sample windows at seed 1996. Replay defaults to sampler batch size 1; pass `-ReplayBatchSize` from the run's per-GPU sampler batch size if exact batch-grouped RNG ordering is needed. It compares the Mac `linktest.bin`, N:\ `general.bin`, and F:\ `general.bin`; replay reads the same N: view index against the N: and F: roots. The probe records setup time separately from timed replay. It does not flush the OS page cache, so read the reported cache state and the run's ordering with the result.

If a shorter first pass is useful, the launcher's limits can be reduced, for example:

```powershell
& 'F:\Tensor64\experiments\t64_quality\prefetch\run_n_drive_probe_interactive.ps1' -SequentialMiB 64 -OpsPerSize 200 -ReplayReads 20000
```

## Read the result

- Confirm `general_n` and `general_f` replay `token_checksum` values match. A mismatch means the two roots or the view binding differ; do not interpret the timing comparison until that is resolved.
- Use `sampler_replays[].effective_mib_per_second` and `tokens_per_second` as the access-pattern result. Setup time is index/receipt validation and is excluded from replay throughput.
- Use `files[].random['2.6KiB'].p99_us` for each `general.bin` path. The other random sizes and sequential throughput help diagnose the path, but do not replace sampler replay.
- Results are from one probe process. For a decision covering multiple active GPUs, multiply the required aggregate data rate by the number of GPUs expected to read concurrently.

Treat N: as adequate for the measured training input when the general-root replay sustains at least **2.5 MB/s per active GPU** (five times the approximate 0.5 MB/s per-GPU requirement) and N: 2.6 KiB random-read p99 stays below **20 ms**. The replay output uses MiB/s, so 2.5 MB/s is about 2.4 MiB/s. The same five-times margin is about 1.2 million sampled tokens/s per GPU at two bytes per token.

If either threshold fails, keep the current F: training read path and stage or warm data locally before considering another path. Any trainer path change still requires T64 Lead pre-registration; this probe does not authorize redirecting wave41 jobs. If the thresholds pass, the result supports N: for this read pattern and current cache state; it is not a guarantee under simultaneous peak load.

## Optional standalone prefetch modes

Run these from the WRX80 interactive desktop when N: access is required. `t64_prefetch.py` lowers its own Windows priority to BelowNormal. Each mode emits a JSON summary; `--output` places it under the F: logs directory.

Warm `general.bin` and all root/view `.npy` indexes by sequential 8 MiB reads. This reads the full 80+ GB root and is useful only when a full cache warm is intended:

```powershell
& 'F:\Tensor64\tools\g2_venv\Scripts\python.exe' 'F:\Tensor64\experiments\t64_quality\prefetch\t64_prefetch.py' warm --root 'N:\Tensor64-Data\g2\out\g2_root_a' --view 'N:\Tensor64-Data\g2\out\g2_view_train' --output 'F:\Tensor64\g2\logs\g2_n_warm.json'
```

Stage selected root index shards to a separate local cache. Copy traffic is capped at 200 decimal MB/s by default, copies resume from verified partial bytes, and the finished file is SHA-256 checked. The current F: root already has `general.bin`; avoid creating a redundant 80 GB copy unless a separately pre-registered experiment needs it:

```powershell
& 'F:\Tensor64\tools\g2_venv\Scripts\python.exe' 'F:\Tensor64\experiments\t64_quality\prefetch\t64_prefetch.py' stage --root 'N:\Tensor64-Data\g2\out\g2_root_a' --cache-dir 'F:\Tensor64\g2\cache\g2_root_a_indexes' --include 'build_manifest.json' --include 'general.doc_spans.*.npy' --max-mbps 200 --output 'F:\Tensor64\g2\logs\g2_stage_indexes.json'
```

Warm 1,000 deterministic sample windows from steps 0–999 with a background worker touching up to 16 windows ahead. The step range is mapped to sample ordinals using `batch-size`; it uses a continuous fixed-seed sampler stream and runs independently of the trainer:

```powershell
& 'F:\Tensor64\tools\g2_venv\Scripts\python.exe' 'F:\Tensor64\experiments\t64_quality\prefetch\t64_prefetch.py' read-ahead --root 'N:\Tensor64-Data\g2\out\g2_root_a' --view 'N:\Tensor64-Data\g2\out\g2_view_train\train_general.view_doc_ordinals.npy' --seed 1996 --start-step 0 --steps 1000 --batch-size 1 --seq-len 256 --lookahead-docs 16 --output 'F:\Tensor64\g2\logs\g2_readahead.json'
```

The helper does not attach to the live trainer or change its read path. Compare its warm/stage/readahead measurements before proposing any trainer or queue changes.
