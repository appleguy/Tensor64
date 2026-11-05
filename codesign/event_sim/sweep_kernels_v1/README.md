# T-20 G3-A kernel/layout sweep

`generate.py` creates a deterministic 200-row covering sample; `run_sweep.py`
executes every row through `codesign.event_sim.resource_dag.schedule_tasks`
and invokes `t64calc ledger` once per row. The T-23 verified w1 `ScaledGemv_Batch`
inner-loop schedule is a fixed input at 803 Ares cycles per 2,048-MAC tile.
Swept axes are outer RSP tile batching, PI chunk size and long-transfer-rate
profile, prefetch depth, serial/overlapped issue, RDRAM region order and
alignment, bank-layout hypotheses, and output-buffer duplication.

## Reading the results

- `variants.csv` contains all executed variants, generator-input SHA-256s,
  Tick known-work service subtotals, and each `t64calc ledger` receipt. Stretch
  failures remain in the file with their byte overage.
- `frontier.md` records the calibrated Pareto frontier. It is empty because
  the accuracy card marks `rsp_gemv_i4` and `engram_read` uncalibrated for this
  workload, and the card's rankable e2e rows do not provide a G3-A absolute
  latency band. The rows are unrankable, not ties.
- `next_physical.json` uses the `hil_manifest_v1` envelope, but has no A/B/A
  arms because there are no calibrated non-tie candidates to send to T-16.
- `run_manifest.json` records invocation counts and input SHAs.

The displayed `known_work_ms` is a resource-DAG subtotal, not a whole-token
`ms/token` prediction. It prices the RSP inner body from the T-23 Ares result
and PI transfer chunks using long-transfer rate assumptions. It omits the
unknown Engram-v2 read/arbitration, MoE routing and dispatch, attention
score/softmax, runtime synchronization, and CPU/head work. `shape_generator.py`
only supplies a structural trace template, while `sweep_capacity.py` provides
capacity screening; neither supplies a calibrated G3-A MoE plus Engram-v2
Tick trace. The G3-A ledger anchor is therefore used for analytical allocation
geometry, with context, prefetch-buffer count, output-buffer copies, region
order, and alignment varied explicitly. Bank policies are labels only because
the current Tick resource DAG has no RDRAM bank-conflict model.

Reproduce on the canonical Tensor64 checkout by building `tools/t64calc` for
the detected host CPU, then running `python3
codesign/event_sim/sweep_kernels_v1/run_sweep.py --t64calc <binary> --out
codesign/event_sim/sweep_kernels_v1`. No device, GPU, SC64, or WRX80 access is
used.
