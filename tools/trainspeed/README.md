# Comparing N1 training throughput

Use the shared training profile and its MLflow hook on both arms. Keep the same package, data, seed, optimizer, update schedule, card and model. Use one process per resolved arm. The trainer replaces inherited `T64_*` variables with the arm environment at import.

1. In the diagnostic launcher environment set `T64S_PAIR_STATE=1`. Keep `zhash` on PATH. Use the standard `tools/profile_training.py --out DIR --skip W --clean C --events E --trace T -- ...` interface and the trainer output directory `DIR/run`. Allow warmup for compilation. The profile uses two additional updates for memory attribution.
2. Keep compiled visits, tuned ragged kernels and the BF16 expert cache enabled on both sides. Change one candidate setting in the resolved arm. Use the actual gate-capable model when measuring a gated arm. Retain the canonical FP32 model and optimizer state dictionaries. Training storage is separate from console packing.
3. Run `python tools/trainspeed/compare_updates.py CONTROL_DIR CANDIDATE_DIR`. The JSON links both MLflow runs. A positive throughput change means more useful targets per wall second. Read loss and gradient differences, final model and optimizer equality, phase times and peak memory alongside speed. A short window does not measure convergence.

The primary timer spans all clean updates and inter-step work, excluding warmup, state capture, events and tracing. The trainer median excludes inter-step work. Pairing uses the actual loader geometry, ordered batch fingerprints, rate schedule and starting tensors, including optimizer slots. A null checkpoint means a fresh start. Compare each card and shape separately. A different final fingerprint warrants inspecting numerical drift even if the printed losses agree.

For an isolated layout diagnostic, `ragged_bench.py --layouts 0,compact` uses identical device tiles and cached weights. Pass the actual `--tokens`, `--experts`, `--hidden`, `--shared-up` and `--topk`. For tile-only runs, `--modes adopted` reads the trainer's device entry. Historical eight-warp `tune` is now `legacy-8w`. The kernel timer excludes routing, optimizer and cache refresh across updates. Use the whole-update profile for selection.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
