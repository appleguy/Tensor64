# MoE static dispatch receipt (2026-10-20)

## Change

Added opt-in fixed-shape dispatch for `StreamedExpertPool` through the plain runtime attribute `dispatch_mode`, propagated by `T64CSHybrid.moe_dispatch`. The trainer exposes `--moe-dispatch {legacy,static}` and defaults to `legacy`. The switch is not a config field or parameter, so `asdict(cfg)` and state-dict keys remain unchanged (verified; 15 keys in the small MoE model).

Static dispatch assigns overflow rows to a single extra dummy row, masks their input and output contributions with multiplication, and uses fixed-shape `index_add_` calls without boolean-mask indexing. Expert positions retain flattened token-major first-come order. CPU microbenchmarks selected int32 one-hot cumsum for E=8 and stable argsort plus per-expert offsets for E=32. MoE scalar telemetry is only converted to Python floats and inserted into `last_stats` when `collect_stats` is true, matching the existing Engram gate statistic behavior. The trainer logger uses `model.last_stats.items()` and rounds each value, so omitting those keys on non-logging micro-batches is compatible.

Capacity padding remains unchanged: `capacity_factor=1.5` pads expert batch compute to 1.5 times the real top-k rows.

## Verification

- New CPU suite: `6 passed` (`experiments/t64_quality/test_moe_static_dispatch_v1.py`). It checks exact output/drop equality, exact gradients for input and both expert weight tensors, first-come positions, QAT on/off, k=1/2, E=8/32, N=7/19/4096, and capacity-one overflow.
- Existing MoE suites: `17 passed` (`test_t64cs_hybrid.py`, `test_moe_top1_router_grad_v1.py`, `test_moe_routing_diagnostics_v1.py`).
- `torch._dynamo.explain`: legacy `6` graph breaks; static `0`. Static `torch.compile(..., backend="aot_eager", fullgraph=True)` passes on CPU. A C++ compiler/Inductor was not needed.
- Config round-trip and state-dict-key check: unchanged.
- Python: `/opt/anaconda3/bin/python` (PyTorch CPU).

## CPU dispatch microbenchmark

Host-only result; no GPU was used. N=16,384, d=512, hidden=512, k=2, 8 CPU threads, capacity `ceil(1.5*N*k/E)`, inference mode, one warmup then mean of three calls. Seconds per forward:

| Experts | Capacity | Legacy | Static |
|---:|---:|---:|---:|
| 8 | 6,144 | 0.063873 | 0.088146 |
| 32 | 1,536 | 0.095620 | 0.096976 |

Position-only CPU microbenchmark at N*k=32,768 (8 threads, mean of eight calls) compared int32 one-hot cumsum, int64 one-hot cumsum, and stable sort. For E=8 the times were 1.607, 1.184, and 2.148 ms; for E=32 they were 5.849, 4.768, and 2.572 ms. Thus the selected static algorithms were int32 one-hot cumsum for E=8 and stable sort for E=32. These are CPU numbers and do not establish a GPU speedup; static dispatch is an opt-in compilation path, and the measured CPU forward was slower than legacy for E=8 and near parity for E=32.

## Commit

Implementation commit: `2690c6316a9ba170915ef2b4dde0ab8223aba000`.
