# T-20 G3-A kernel/layout frontier

Executed variants: **200**. Stretch-tier ledger passes: **183/200**; failures remain in `variants.csv`.

## Calibrated Pareto frontier

**Empty.** No candidate has a whole-token G3-A `ms/token` prediction with an applicable accuracy-card band, so there is no calibrated latency axis to rank against the analytical RDRAM ledger high-water. All uncalibrated families are excluded. `next_physical.json` therefore contains no A/B/A comparisons.

The accuracy card marks `rsp_gemv_i4` as `uncalibrated` and `engram_read` as `uncalibrated`. Its rankable e2e delta threshold is 0.325429333 ms/token for the named held-out A/B/C comparisons only; it does not define a G3-A absolute band. PI deltas are also workload-scoped. No minimum resolvable delta is assigned to these variants, so they are **unrankable**, not ties.

## Known-work schedule diagnostic

These values are `tick.resource-dag.v1` service subtotals using the fixed T-23 w1 schedule and long-transfer PI rate assumptions. They omit unknown Engram-v2 read/arbitration, MoE router/dispatch, context attention score/softmax, head/input CPU work, and runtime synchronization. They are not whole-token predictions or a Pareto front.

- Subtotal range: 1646.163114667–2212.417024000 ms.
- Lowest subtotal diagnostic: `K105` at 1646.163114667 ms; ledger high-water estimate 5815760 B.
- Highest subtotal diagnostic: `K184` at 2212.417024000 ms.
- `rdram_hwm_estimate_bytes` is an ANALYTIC layout sum with explicit alignment padding; bank conflict effects are not modeled.

## Inputs

`codesign/event_sim/RESULT.md` `e1ec755d7c46`, `codesign/event_sim/accuracy_card_v1/card.json` `9081bf15e614`, `codesign/event_sim/arm_pricing_v1.py` `cabe144e87ae`, `codesign/event_sim/freeze_shape.py` `1a65ae59f964`, `codesign/event_sim/resource_dag.py` `eedb5113422c`, `codesign/event_sim/rsp_pipe_rank.py` `a68064c17d05`, `codesign/event_sim/shape_generator.py` `6119f92e3760`, `codesign/event_sim/sweep_capacity.py` `6847b2c3d5ea`, `codesign/event_sim/sweep_kernels_v1/generate.py` `c794e3a5df1d`, `codesign/event_sim/sweep_kernels_v1/run_sweep.py` `ca028f64ce06`, `codesign/event_sim/sweep_kernels_v1/shape_spec.json` `fbf47a8e5a14`, `codesign/event_sim/sweep_models_v1/fit_checks.jsonl` `a113672b3a05`, `codesign/event_sim/sweep_models_v1/generate.go` `7397c8d6d8d5`, `codesign/rsp_superopt/search/frontier.md` `2abaa432d6cb`, `codesign/rsp_superopt/search/spotcheck.json` `491029d2aedd`, `codesign/rsp_superopt/search/winners/w1.json` `93199124352d`, `tools/t64calc/layout.go` `4634703f3b75`, `tools/t64calc/main.go` `930359f0ca9e`
