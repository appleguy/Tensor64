# Comparing N1 training throughput

Use [the study workflow](../../trainer_longrun_qk/pkg-launch/workflow/study.smk) for repeat comparisons. One pinned checkout contains the tools, the trainer and both model shapes. Use a fresh output directory per card and revision. The host wrapper owns the allocation, GPU lock, device visibility, caches, data layer and MLflow URI.

Use the coordinator in `pkg-launch/requirements-coord.txt` and point `python` to the separate Linux trainer in `pkg-launch/requirements-profile-linux.txt` with the existing Megatron-Core data layer. The graph project lock belongs to its own environment. Keep `zhash` on PATH.

Example local JSON configuration, using absolute paths and the staged Git revision

```json
{
  "base": "ADOPTED_CURRENT_ARM_DIRECTORY",
  "python": "TRAINER_PYTHON",
  "card": "3070",
  "revision": "CHECKOUT_COMMIT",
  "shapes": ["wide", "cur"],
  "candidates": ["compact", "transpose", "muon"],
  "kernels": false
}
```

The base is a matching current training control with `resolved.json`, `model.keras.json`, the existing 64 × 512 data binding and adopted settings for that card. The resolver retains its schedule, data, compiled visits, tuned ragged tiles, fast Muon and BF16 cache. It selects micro 8, order-three bits 20 and compact RowAdam for `3070`, or micro 32 and 22 bits for `4090`. Wide uses a fresh attention head gate. Current is ungated. Choose only the shapes and candidate names needed. The DAG shares one control per shape and issues the run ID after all overrides.

```sh
snakemake --cores 1 -s "$PKG/workflow/study.smk" --directory "$OUT" --configfile "$STUDY" -n
snakemake prepare --cores 1 -s "$PKG/workflow/study.smk" --directory "$OUT" --configfile "$STUDY"
snakemake --cores 1 -s "$PKG/workflow/study.smk" --directory "$OUT" --configfile "$STUDY"
```

On arm64 macOS, add `--scheduler greedy` if the bundled solver is incompatible. For the separate wide-only route experiment, use `"shapes": ["wide"], "candidates": ["retain"]`. The second command only prepares recipes. The third runs inside the existing allocation. A fresh trainer process per arm uses the real Lightning module and diagnostic hook. Optional `kernels` adds isolated parity and timing. Read `pairs/SHAPE/MODE.json` or the candidate’s MLflow `profile/paired.json`. Both include control and candidate run IDs. The same comparison can be read locally without logging with `python tools/trainspeed/compare_updates.py CONTROL_DIR CANDIDATE_DIR`, pointing at directories containing `summary.json`. Retain the canonical FP32 model and optimizer state dictionaries. GPU layouts stay separate from console packing.

The primary timer spans all clean updates and inter-step work, excluding warmup, state capture, events and tracing. The trainer median excludes inter-step work. Pairing uses the actual loader geometry, ordered batch fingerprints, rate schedule and starting tensors, including optimizer slots. A null checkpoint means a fresh start. Compare each card and shape separately. A different final fingerprint warrants inspecting numerical drift even if the printed losses agree.

## Independent candidates

| Resolved arm setting | Work changed | What to compare |
|---|---|---|
| Defaults | Adopted device tiles with `T64_RAGGED_TUNE=1` and `T64_EXPERT_BF16_CACHE=1` | One matched control per GPU and shape |
| `T64_RAGGED_LAYOUT=compact` | Store the shared activation once per token and write the shared gradient in route order | Time and peak allocation, including the extra gathers |
| `T64_RAGGED_LAYOUT=transpose` | Cache transposed BF16 gate and private up weights for backward | Time including refresh, extra cache bytes and gradient parity |
| `T64_RAGGED_LAYOUT=retain` | Wide only. Reuse BF16 forward route values in the compiled FP32 mix gradient | Extra retained bytes, gradient drift and whole-update rate |
| `T64_MUON_FUSED_FP32=1` | Triangular FP32 products in eligible fast Muon expert buckets | Optimizer time and state, loss and gradient drift |
| `T64_RAGGED_WG_SPLIT=1` | On tuned SM89 compact 128×128 top-16, give two CTAs disjoint output-channel stripes for each gate/down weight gradient | Compare the same M1-3P arm with `"card": "4090", "shapes": ["cur"], "candidates": ["wg-split"]` |

For `wg-split`, point `base` at the existing fresh M1-3P compact arm. The resolver preserves its architecture, seed, data geometry and learning-rate horizon. Use `"kernels": false` for the paired whole-update run. The report requires a traced weight-gradient launch and reports the effective stripe count for both arms. Check model and optimizer fingerprints and loss and gradient-norm equality before evaluating throughput.

For an isolated layout diagnostic, `ragged_bench.py --layouts 0,compact,transpose` uses the trainer's device settings and cached weights. Select the actual `--tokens` (micro rows × 512) and `--experts 64 --hidden 256 --shared-up 128 --topk 8` or `--experts 128 --hidden 128 --shared-up 64 --topk 16`. The benchmark checks forward and all gradients against the first layout. Hot kernel times exclude routing, optimizer work and weight changes. Extra transpose refresh time and cache bytes are per expert stack. Whole-update time includes all stacks and cache misses. For tile-only runs, `--modes adopted` reads the loaded device entry. The historical eight-warp `tune` is now `legacy-8w`.

For three visits per stack and 64 rows per update, `--calls-per-refresh 24` at micro 8 or `--calls-per-refresh 6` at micro 32 adds the amortized extra refresh to the hot timing as an estimate. The real profile includes refresh automatically.

Run `python -m unittest tools.trainspeed.test_compare_updates` from the checkout with Torch and zhash available. The separate layout test uses `TRITON_INTERPRET=1` and emulates BF16 dot and conversion in Torch. It checks indexing and updates. Only native device comparisons can establish GPU parity and throughput.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
