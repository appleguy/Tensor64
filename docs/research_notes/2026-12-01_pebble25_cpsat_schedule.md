# Pebble-25M per-token schedule on N64: CP-SAT (2026-12-01)

Status: **partial**. The run was cut short by a quota wrap-up order. The leave-one-out lever runs were not finished, and the low/high runs and the full-run JSON outputs were not collected. Every number below comes from completed solver runs, and each is tagged with its run.

Script: `scripts/pebble_cpsat_token_schedule.py` (OR-Tools 10.0.0 CP-SAT). It ran on mac.local in `~/T64-build/cpsat-pebble-20261201` under `nice -n 10`.

## Headline

| Case | s/token | tok/s | CP-SAT lower bound | gap | run |
|---|---|---|---|---|---|
| As-is: no pipelining, CPU fp16 scan, 256 KiB stage, strict 7,597,480 B budget | **1.3827** | 0.723 | 1.3827 | 0 % (OPTIMAL) | quick2 |
| B contract-opt: pipelining, free buffer, free pins, per-layer CPU fp16/fp32 scan | **0.8904** | 1.123 | 0.8777 | 1.43 % | quick2 |
| C full-opt: B plus RSP INT16 scan and RSP attention allowed | 0.8944 (best known for this superset = 0.8904) | 1.118 | 0.8792 | 1.70 % | quick2 |
| Ledger PI floor (`ULTRA_DECISION_LEDGER`) | 0.7613 | 1.314 | n/a | n/a | analytic, reproduced |

The best evidenced schedule is **0.890 s/token (1.12 tok/s)**. Its proven lower bound is 0.878 s at central costs and the strict budget. C is a superset of B, so its true optimum is at most 0.8904. Its incumbent is slightly worse only because the 180 s search did not finish.

These are all central-cost results; the low/high sensitivity runs were not completed. The full runs used 2× parallel solving on a shared host, and their contended incumbents were worse: A_asis_strict 1.3965 (bound 1.2036), A_asis_ledger_choices 1.3640 (bound 1.3362). The OPTIMAL 1.3827 above supersedes them. An earlier quick run (b4w4) gave B 0.9147 and C 1.1774 with bound 0.8505, which shows that run-to-run search variance is large at 180 s.

## Optimal schedule (B, 0.8904 s)

- Pinned matrices: wo (attention block 3) and wte. Stream buffer 1,533,952 B. PI chunk size 128 KiB.
- Scan: CPU fp32 in L0 and L1, CPU fp16 in the other 4 Mamba layers. Both attention layers run on the CPU.
- Utilization: PI 0.988, RSP 0.721 (compute 0.720, waiting on PI 0.001), CPU 0.602, SP-DMA 0.144.
- **Critical path:** PI-bound. The cart stream is saturated and almost no RSP time is spent waiting on it. The serial chain (CPU ≈ 0.25 s exposed plus RSP GEMV 0.641 s) is nearly balanced with PI, so removing PI bytes alone soon hits the chain limit. **Binding constraint: RAM.** Every byte given to the stream buffer, which keeps the PI running through CPU phases and pinned-GEMV phases, is a byte that cannot be pinned.

## Levers (Δ s/token)

1. **Steady-state pipelining plus a large stream buffer (replacing the 256 KiB stage) plus re-chosen pins: −0.49 s** (1.3827 → 0.8904). Class: SIM-CPSAT. Its inputs are the MEASURED-PHYS PI rate, the measured-calibrated RSP GEMV prediction, and ANALYTIC CPU terms. This combines several changes; the leave-one-out split (C-no_pipelining, C-stage256K) did not finish.
2. **Pinning, i.e. removing PI bytes: about −51 ms per MiB pinned** while PI-bound (1 / 19.47 MB/s). Class: ANALYTIC on a MEASURED-PHYS rate. The 8 MiB budget versus the strict budget is worth −0.019 s in the as-is configuration (1.3827 → 1.3640, SIM-CPSAT, gap 2 %). C_budget+512K got 0.9214 at a 7.7 % gap under contention, so it is inconclusive and does not refute this.
3. **RSP INT16 scan and RSP attention: ≈ 0 at central costs** (C is no better than B within the gap). Class: SIM-CPSAT with ANALYTIC RSP kernel costs. This becomes a lever only if the CPU scan is at the high end of its range (747 ms/token versus 401 central); that @high run did not finish. Quality risk: INT16 state for Pebble is unmeasured.

## Comparison with the ledger figure of 0.761 s

- The ledger is a PI-only floor. It leaves out CPU work (about 0.55 s/token serial at central cost) and RSP GEMV (0.641 s), and it leaves out their dependency chain with the stream.
- It assumes the 8 MiB budget with a 256 KiB stage. The strict 7,597,480 B budget removes about 791 KB of pin capacity.
- It charges KV and conv bytes to the PI (+19.6 ms), which is a convention, not a physical cost.
- With the tile layout, the streamed bytes include the scales (18,361,720 B in total, or 0.943 s if all of it streams).
- **Net effect:** compute is mostly hidden only once pipelining and a large buffer are in place, and the remaining gap (0.890 versus 0.761) is RAM. The pins the ledger assumed do not fit alongside the buffer needed to keep the PI busy.

## Inputs and evidence

Every term is defined in the `TERMS` table in the script, with file:line citations. The main ones:

- **MEASURED-PHYS:** the PI rate 19,467,979 B/s (ledger), and the RSP GEMV cycle model (`rsp_gemv_prediction.real.json`, 76.875/101.875/100.875 cycles per row-group for 4/5/6-bit).
- **Measured CPU calibrations:** `cpu_whole_numerics_calibration.json`, `sampler_calibration.json`, `softmax_weight_calibration.json`, `cpu_numerics_stream_calibration.json`.
- **ANALYTIC (with ± ranges in the script):** CPU scan cycles per element, conv, Q10, ISR, RSP scan and attention kernels, and the cost of the pipelining sync mechanism.
- **Not priced:** consumer-side pipelining.

The input checks passed before the ~12:29 wipe of mac.local `~/T64-build`, which was another lane's `rm -rf` on an empty variable: manifest sums, RSP total cycles, and the reconstruction of the ledger's fixed RAM.

## CP-SAT formulation (summary)

- Three unrolled token copies at period T, with one NoOverlap per resource: CPU, RSP, PI and SP-DMA.
- A cumulative stream buffer whose capacity is a variable, under a joint RAM knapsack: pins + buffer + KV/state/scratch ≤ budget.
- Optional intervals for each pin and for CPU-versus-RSP placement. PI chunk windows lie in [−T, end of the GEMV], and the RSP GEMV can stretch while it waits on chunks.
- Redundant busy ≤ T bounds per resource.
- Details are in the `solve()` docstring and code.

## Reproduction

```
rsync scripts/pebble_cpsat_token_schedule.py mac.local:~/T64-build/cpsat-pebble-20261201/
ssh mac.local 'cd ~/T64-build/cpsat-pebble-20261201 && nice -n 10 venv/bin/python -u pebble_cpsat_token_schedule.py \
  --manifest pack.gptq.manifest.json --rsp-json rsp_gemv_prediction.real.json --time-limit 180 --workers 11 --out out.json'
```

Use `--only NAME` for one variant. Run variants one at a time: parallel runs on the shared host degraded the incumbents.

## Open items

- The leave-one-out lever runs (no_pipelining, stage256K, ledger/no pins, chunk size, budget) need a single-run rerun.
- The @low/@high sensitivity runs need rerunning.
- The quality of the RSP INT16 scan needs measuring.
