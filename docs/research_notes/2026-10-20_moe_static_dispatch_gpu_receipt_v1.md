# MoE static dispatch GPU receipt (2026-10-20)

## Verdict: sanity gate failed; comparison stopped

The required X3 legacy eager sanity arm measured **97,457 tok/s** over steps 20–80. The matching W5E X3 real-run reference is **75,800 tok/s** (median 75,794 over logged steps 100–950), a **28.6%** difference, outside the allowed 10%. The gate stopped before X4 or any static/compiled comparison arm. No static-dispatch speedup or parity conclusion is available.

## Sanity arm

| Arm | Steady tok/s (steps 20–80) | Difference vs real run | Peak GB | First-step s | Loss@100 | Grad norm@100 |
|---|---:|---:|---:|---:|---:|---:|
| X3 legacy eager, retry | 97,457 | +28.6% | 10.63 | 2.82 | 5.6425 | 0.322 |

Real W5E references from `progress.jsonl`: X3 75,794 tok/s median over steps 100–950; X4 102,327 tok/s median over steps 100–450. The X4 sanity arm was not run because the X3 gate failed.

The completed X3 retry had `expert_drop_frac=0`, `router_balance=1.0021`, `router_z=0.2167`, `moe_entropy_mean=0.9924`, and `moe_overflow_mean=0`. These are baseline-only step-100 values; there is no static comparison.

## Comparison results

| Model | Dispatch | Execution | Steady tok/s | Ratio vs X3 legacy eager | Peak GB | First-step s | Graph breaks | Recompiles | Loss@100 | Grad norm@100 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X3 8x512 | legacy | eager | 97,457 (sanity run only) | 1.00 | 10.63 | 2.82 | n/a | n/a | 5.6425 | 0.322 |
| X3 8x512 | static | eager | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| X3 8x512 | legacy | `--compile model` | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| X3 8x512 | static | `--compile model` | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| X3 8x512 | legacy | eager repeat | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| X3 8x512 | static | `--compile model --defer-stats` | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| X4 32x512 | legacy | eager | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| X4 32x512 | static | eager | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| X4 32x512 | legacy | `--compile model` | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| X4 32x512 | static | `--compile model` | Not run | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

No eager or compiled parity pairs were run. GPU graph-break and recompile counts are unavailable because neither compiled arm started.

## Difference investigation

- **Data and recipe:** the task run used the same training data, corpus, tokenizer, mixture, seed, architecture geometry, batch size, sequence length, gradient accumulation, optimizer, QAT fraction, and policy-exclusion inputs recorded in the real W5E run metadata. The task-prescribed changes were steps 100, warmup 20, log interval 10, validation interval 50, checkpoint interval 100, and a fresh save directory.
- **Code and stack:** the scratch trainer was built from Mac commit `2690c6316a9ba170915ef2b4dde0ab8223aba000`, with the compile-only trainer patch applied to the scratch copy. The real W5E `run_meta.json` does not record its source commit or PyTorch version, so code and stack identity cannot be confirmed. The retry used the specified WRX80 torch 2.14.1 venv.
- **Background load:** GPU 1 was at 0% utilization and 138 MiB used before the two-minute gate, then was pinned as the only visible GPU for the run. Gate opening reported 152.8 GiB free RAM and 0.0 MB/s T: drive I/O. GPU 0 was occupied by another worker; any host CPU contention from that job was not measured. The run process was BelowNormal with eight OMP and MKL threads.
- **Attribution:** the observed mismatch is real for this protocol, but the missing source/stack provenance on the original run and unmeasured host CPU contention prevent assigning a cause. Per the task gate, no other arm was launched.

## Failed first attempt

First attempt (2:32 PM PDT): launcher put `command.json` inside `--save-dir`; trainer refused the nonempty unpinned directory with `FileExistsError` before training; no GPU step ran.

## Provenance

- Host label: **MEASURED-HOST-GPU**, WRX80 RTX 4090, physical GPU 1, torch 2.14.1.
- Retry command metadata and log: `T:\z-scratch\t64q1\moe_speed_20261020\logs\x3_legacy_eager_sanity_retry.command.json` and `T:\z-scratch\t64q1\moe_speed_20261020\logs\x3_legacy_eager_sanity_retry.log`.
- Retry progress: `T:\z-scratch\t64q1\moe_speed_20261020\runs\x3_legacy_eager_sanity_retry\progress.jsonl`.
- First-attempt log: `T:\z-scratch\t64q1\moe_speed_20261020\logs\x3_legacy_eager_sanity.log`.
- Gate exit: `T:\z-scratch\t64q1\moe_speed_20261020\gate_runner_exit.txt` (`gate_runner_exit=5`, sanity delta over 10%).
- Lane release marker was written at the sanity stop. No Mac trainer source was changed.
