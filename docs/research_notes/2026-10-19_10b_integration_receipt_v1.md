# 10B integration receipt v1 — 2026-10-19 04:08 AM PDT

- Integration code commit: `1424d83`; test-only correction: `d3a9668`.
- Part A fix: `test_general_superset_view_v1.py` now allows EOS `0` right-padding when a sampled window reaches the end of a short selected validation document; it still requires every row to contain G1 val token `60`. This corrects the assertion; sampler code was unchanged.
- Part A tests: touched set 7 modules, 52 passed with `nice -n 10 /opt/anaconda3/bin/python3 -m pytest -q ...`; no `-I`.
- Additional broad sweep: 19 modules, 120 passed, 2 failed in `test_train_moe32_english_facts_qat_cuda_v1.py` because its pinned `t64cs_hybrid.py` hash (`bc0aaa...`) differs from current bytes (`b5b7d5...`); that file was not changed.

| Family | Train tokens | L255 allocated tokens | L256 tokens | L256 share | Exposure / cap |
|---|---:|---:|---:|---:|---:|
| simplewiki | 57,176,903 | 167,903,232 | 167,903,232 | 0.016790 | 2.937 / 6.0 epochs |
| facts | 138,112,783 | 447,532,544 | 447,532,544 | 0.044754 | 3.240 / 6.5 epochs |
| general | 4,261,668,118 | 2,184,262,144 | 9,384,489,472 | 0.938456 | 2.202 / 4.0 epochs |

- Part B source: `knowledge_v1` manifest and L255 `run_meta.json`/`progress.jsonl` on T:. L255 family counts were deterministically replayed from seed 1996 and the recorded mix in its Python 3.12 / NumPy 1.26.4 environment; 10,936,320 sampled rows x 256 tokens = 2,799,697,920. The progress log has no per-family counters. Simplewiki/facts caps did not bind.
- Part C target: `E:\Tensor64\corpus-cache\g1\`; source `zhash -c SHA256SUMS.txt` passed 10/10 entries; copied root passed 10/10; train/val view files passed 6/6. E: had 1,134,829,654,016 bytes free before copy.
- Part D: WRX80 repo fast-forwarded cleanly `45b4591` → `ac02ee1`. L255 logged tok/s at steps 50/100/150/200: 173,978 / 175,532 / 175,946 / 176,191 (mean 175,412). Smoke command stopped before step 1: PowerShell native-argument parsing removed JSON key quotes from `--arch`; `train_t64cs.py:603` raised `JSONDecodeError`. Smoke steps 0/200; smoke tok/s and G1 val NLL unavailable; loss at steps 1/100/200 unavailable. Output dir `T:\z-scratch\t64q1\smoke\L256_smoke_20261019_040316` contains only `v2_training_contract.json` (893 bytes). GPU 0 returned to 0 MiB used with no compute process.
- Queue jobs appended: 0. Smoke dir retained. No GPU 1 or GPU 2 access.
