# Comparing N1 training throughput

Use the shared training profile and its MLflow hook on both arms. Keep the same package, data, seed, optimizer, update schedule, card and model. Use one process per resolved arm. The trainer replaces inherited `T64_*` variables with the arm environment at import.

1. In the diagnostic launcher environment set `T64S_PAIR_STATE=1`. Keep `zhash` on PATH. Use the standard `tools/profile_training.py --out DIR --skip W --clean C --events E --trace T -- ...` interface and the trainer output directory `DIR/run`. Allow warmup for compilation. The profile uses two additional updates for memory attribution.
2. Keep compiled visits, tuned ragged kernels and the BF16 expert cache enabled on both sides. Change one candidate setting in the resolved arm. Use the actual gate-capable model when measuring a gated arm. Retain the canonical FP32 model and optimizer state dictionaries. Training storage is separate from console packing.
3. Run `python tools/trainspeed/compare_updates.py CONTROL_DIR CANDIDATE_DIR`. The JSON links both MLflow runs. A positive throughput change means more useful targets per wall second. Read loss and gradient differences, final model and optimizer equality, phase times and peak memory alongside speed. A short window does not measure convergence.

The primary timer spans all clean updates and inter-step work, excluding warmup, state capture, events and tracing. The trainer median excludes inter-step work. Pairing uses the actual loader geometry, ordered batch fingerprints, rate schedule and starting tensors, including optimizer slots. A null checkpoint means a fresh start. Compare each card and shape separately. A different final fingerprint warrants inspecting numerical drift even if the printed losses agree.

## Independent candidates

| Resolved arm setting | Work changed | What to compare |
|---|---|---|
| Defaults | Adopted device tiles with `T64_RAGGED_TUNE=1` and `T64_EXPERT_BF16_CACHE=1` | One matched control per GPU and shape |
| `T64_RAGGED_LAYOUT=compact` | Store the shared activation once per token and write the shared gradient in route order | Time and peak allocation, including the extra gathers |
| `T64_RAGGED_LAYOUT=transpose` | Cache transposed BF16 gate and private up weights for backward | Time including refresh, extra cache bytes and gradient parity |
| `T64_MUON_FUSED_FP32=1` | Triangular FP32 products in eligible fast Muon expert buckets | Optimizer time and state, loss and gradient drift |

For an isolated layout diagnostic, `ragged_bench.py --layouts 0,compact,transpose` uses the trainer's device settings and cached weights. Select the actual `--tokens` (micro rows × 512) and `--experts 64 --hidden 256 --shared-up 128 --topk 8` or `--experts 128 --hidden 128 --shared-up 64 --topk 16`. The benchmark checks forward and all gradients against the first layout. Hot kernel times exclude routing, optimizer work and weight changes. Extra transpose refresh time and cache bytes are per expert stack. Whole-update time includes all stacks and cache misses. For tile-only runs, `--modes adopted` reads the loaded device entry. The historical eight-warp `tune` is now `legacy-8w`.

For three visits per stack and 64 rows per update, `--calls-per-refresh 24` at micro 8 or `--calls-per-refresh 6` at micro 32 adds the amortized extra refresh to the hot timing as an estimate. The real profile includes refresh automatically.

Run `python -m unittest tools.trainspeed.test_compare_updates` from the checkout with Torch and zhash available. The separate layout test uses `TRITON_INTERPRET=1` and emulates BF16 dot and conversion in Torch. It checks indexing and updates. Only native device comparisons can establish GPU parity and throughput.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
