# 10B integration receipt v1 — 2026-10-19 04:21 AM PDT

- Integration code: `1424d83`; test-only EOS-padding correction: `d3a9668`; G1 exclusion-routing review fix: `308c1c2`.
- Part A assertion root cause: a selected validation document can be shorter than `seq_len`, so the sampler right-pads with EOS `0`. The test now permits `60` or EOS and requires at least one G1 validation token `60` per row; sampler behavior is unchanged.
- Lead review fix in `308c1c2`: when `--general-root` is set, the trainer explicitly clears only the V2 audit's `general` SHA set; other audit groups are preserved. The exclusion builder preserves audit groups for any named family root. The G1 manifest's `locked_eval.eval_fixture_sha256` must equal the V2 audit's pinned fixture SHA `d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5`; `run_meta.json` records it as `general_root_locked_eval_fixture_sha256`.
- Part A tests: touched set 7 modules, 51 passed with `nice -n 10 /opt/anaconda3/bin/python3 -m pytest -q ...`; no `-I`.
- Additional broad sweep: 19 modules, 120 passed, 2 failed in `test_train_moe32_english_facts_qat_cuda_v1.py` because its pinned `t64cs_hybrid.py` hash (`bc0aaa...`) differs from current bytes (`b5b7d5...`); that file was not changed.

| Family | Train tokens | L255 allocated tokens | L256 tokens | L256 share | Exposure / cap |
|---|---:|---:|---:|---:|---:|
| simplewiki | 57,176,903 | 167,903,232 | 167,903,232 | 0.016790 | 2.937 / 6.0 epochs |
| facts | 138,112,783 | 447,532,544 | 447,532,544 | 0.044754 | 3.240 / 6.5 epochs |
| general | 4,261,668,118 | 2,184,262,144 | 9,384,489,472 | 0.938456 | 2.202 / 4.0 epochs |

- Part B source: `knowledge_v1` manifest and L255 `run_meta.json`/`progress.jsonl` on T:. L255 family counts were deterministically replayed from seed 1996 and the recorded mix in its Python 3.12 / NumPy 1.26.4 environment; 10,936,320 sampled rows × 256 tokens = 2,799,697,920. The progress log has no per-family counters. Simplewiki/facts caps did not bind.
- Part C target: `E:\Tensor64\corpus-cache\g1\`; source `zhash -c SHA256SUMS.txt` passed 10/10 entries; copied root passed 10/10; train/val view files passed 6/6. E: had 1,134,829,654,016 bytes free before copy.
- Part D checkout: WRX80 fast-forwarded cleanly `ac02ee1` → `308c1c2`. The `L256_smoke_20261019_041757` launcher imported the queue module, built argv through `command()` from the temporary train row and L255 recipe, used the queue Python, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=0`, and ran `subprocess.run(argv, shell=False, cwd=repo, ...)` with both streams in `launcher.log`.
- L255 baseline tok/s at steps 50/100/150/200: 173,978 / 175,532 / 175,946 / 176,191; mean 175,412. Smoke stopped before step 1 at `train_t64cs.py:602`: `FileExistsError: refusing v2 training in a nonempty unpinned save directory`. The required `launcher.log` already existed inside the `--save-dir`, so training did not start. Smoke steps 0/200; smoke tok/s, loss at steps 1/100/200, and G1 validation NLL unavailable.
- Smoke directory retained at `T:\z-scratch\t64q1\smoke\L256_smoke_20261019_041757` (`launcher.py` 3,047 bytes; `launcher.log` 2,791 bytes). Earlier PowerShell `--arch` attempt remains at `T:\z-scratch\t64q1\smoke\L256_smoke_20261019_040316` and failed before step 1 with JSON quoting loss. No retries after the nonempty-save-dir failure.
- GPU 0 (RTX 4090) was idle before and after the launcher (0 MiB, 0% utilization, no compute processes reported). GPU 1 and GPU 2 were not accessed. Queue jobs appended: 0.
