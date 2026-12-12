# Tensor64 unified trainer

## Choose an experiment

Install the matching PyTorch build on the training host. The CLI adds one typed configuration dependency. Existing worker entry points still work.

```sh
python -m pip install -r trainer_core/requirements-cli.txt
python -m trainer_core --help
python -m trainer_core l1 --data data/english --manifest-sha256 "$MANIFEST_SHA256" \
    --run runs/f128 --steps 4096 --dry-run
python -m trainer_core c2k --model c2k117m --profile 4090 \
    --mix-json mix.json --val-bin val.bin --out-dir runs/c2k --dry-run
python -m trainer_core benchmark --model c2k117m --profile 4090 \
    --mix-json mix.json --out-dir runs/comparison --dry-run
```

A dry run emits the resolved command, configuration digest and L1 batch geometry. Remove `--dry-run` to execute. Launch once on the machine. The L1 launcher starts its own local ranks. Workers accept the same command via `python -m trainer_core.l1.train_dual` under torchrun. Keep one output directory per independent experiment.

## One logical R1, separate execution plans

`l1/architecture.py` describes the supported F64 and F128 programs with only the Python standard library. A visit has a weight owner, its own history slot, an attention read count and optional routing and adapter indices. E writes once per pass and then rereads that history with a new query before routing. The 15 sites share five sets of expert weights. Export and Tick obtain the same canonical SHA-256 as the launcher.

```sh
python -m trainer_core.l1.architecture --refinement 128 > r1.json
python -m trainer_core l1 --model-json r1.json --data data/english \
    --manifest-sha256 "$MANIFEST_SHA256" --run runs/graph --steps 4096 --dry-run
```

The launcher verifies the whole document against implemented programs. The equivalent `--refinement 128` is a shorthand. Only the validated choice crosses the worker boundary. A new run writes `model.json` alongside `run-meta.json`. Checkpoint identity covers the program and execution choices separately. Export validates identities and dimensions before packing. Older checkpoints can be exported with checks on available fields and parameter shapes. New training implementations use an explicit fork.

The export sidecar carries the logical document in `architecture` and a matching hash in `config`. Run `codesign.event_sim.l1_r1.simulate_document(meta["architecture"], identity=meta["config"])` to replay the warm R1 schedule with that model. Precision, bank allocation, timing assumptions and tuned GPU kernels sit outside the architecture digest. See [the L1 simulator](../codesign/event_sim/l1_tick.md) for limits.

For a persisted FP32 graph, [export R1 to ONNX and verify its binding to Tick](l1/interchange-20261212.md). The graph comes from the same forward, with portable inference operators for data-dependent routing. The optional ONNX runtime stays outside training.

To add a new architecture, implement its semantics and declare its supported variants in the model module. Add independent tests of history lifetimes, storage, operation counts and the lowered schedule. A handwritten change to a JSON field cannot create unimplemented behavior.

## L1 on one or two cards

`l1/recipe.py` defines the typed arguments. `experiment.py` builds the launch plan. `l1/runtime.py` checks input identity, handles per-rank random state and controls optional profiling. Both local and distributed training call `ranked_step` in `l1/distributed.py`.

* One target checkpoint on two 4090s uses the defaults. Each rank sees 128 of the 256 global rows. For two concurrent experiments use `--ranks 1` once per card with disjoint device visibility and output directories. Each then accumulates two microbatches.
* All paths divide by the global valid-target count. The DDP hook sums dense gradients. Sparse Engram updates use the coalesced union of touched rows. Ranks agree on the empty-microbatch fallback before entering collectives.
* `--backend ada-tiled` changes the reduction order. Record it as a separate trajectory. `--backend ddp` uses the PyTorch path. For CPU tests use `--device cpu --backend ddp --writer native` and small row counts.
* Use `--trace-wait 3 --trace-steps 4` to record native profiler traces in an isolated run. Include writer drain in unprofiled timing.
* `--resume` requires the same implementation, numerical settings, input identities, RNGs and next global batch. `--steps` is an absolute stopping step. A new kernel, dataset or rank layout requires a recorded fork.

## C2K workers

One trainer, one config per model, one profile per card, one kernel registry.
Runs on CPU (parity/smoke) and CUDA (training); MLX is a host for the same
registry, not a second trainer.

```
python -m trainer_core.train     --model c2k117m --profile 3090 \
    --mix-json mix.json --val-bin val.bin --out-dir runs/x [--resume] [--pin op=variant]
python -m trainer_core.benchmark --model c2k117m --profile 3090 \
    --mix-json mix.json --warmup-steps 10 --steps 20 [--ops ...] [--variants op=variant]
python -m pytest trainer_core/tests -q          # CPU only, ~6 s
```

Layout:

| path | what it is |
|---|---|
| `config.py` | loads model/profile JSON, derives effective batch → `accum`, config hashes, shape key, winner path |
| `model.py` | builds `T64CSHybrid`, attaches the plan (no monkeypatching), dense state save/load |
| `registry.py` | named ops, `Needs` (device/top_k/torch/backend), pin → winner → reference with the reason recorded |
| `kernels/*.py` | one module per op: `reference` + fast variants + `register()` |
| `train.py` | `Engine`: sampler, Muon/AdamW split, Engram table Adam, QAT/loops schedule, save/resume (fail-closed new format) |
| `benchmark.py` | one JSONL row per choice, saves a winner per (shape, card, torch) |
| `configs/` | `model_*.json` (architecture + recipe), `profile_*.json` (card + compile + clocks as data) |
| `tests/` | CPU parity per fast variant vs reference, plan-bounds, resume |

## Add a model

Copy `configs/model_tiny.json` to `configs/model_<name>.json`, set `arch` to a
`T64Config` field set and `recipe` to learning rates/token budget/schedule.
Nothing else changes: shapes flow into `Resolved`, the shape key, and the
winner filename. Old checkpoints load if `arch` matches the saved dense keys
(`model`, `opt`, `muon`, `engram.pt`, `engram-adam.pt` under `latest.pt`).

## Add a kernel

In `trainer_core/kernels/<op>.py` write `reference(...)`, then a fast variant
with the same signature, then register both with what it needs:

```python
reg.add(Variant("expert_dispatch", "reference", reference, Needs(), "buffers + index_add"))
reg.add(Variant("expert_dispatch", "fast", fast, Needs(top_k=1), "sorted unique slots"))
```

A variant whose `Needs.check` fails falls back to `reference` and the reason
lands in `run_meta.json`. `needs` can require a device, `top_k`, a minimum
torch, or `compile=True/False` (the chunked CE declares `compile=False`). Add a parity test to `tests/` (loss and gradients vs
the reference, with and without q15 QAT, an overflow case, ≥2 shapes).
Benchmark it: `--variants expert_dispatch=fast`. Never patch the model at
import time.

## Add a card

Copy `configs/profile_cpu.json` to `configs/profile_<card>.json`: `device`,
`microbatch`, `compile`/`compile_mode`, `engram_device`, `val_batch`, and the
clocks/power the host actually enforces — those are *data*, recorded in
`run_meta.json` and every benchmark row, not applied by the trainer.
`benchmark.py` writes the paired rows and a candidate winners file under
`--out-dir`. Use `--baseline-pin expert_dispatch=nocap` when benchmarking
attention over the uncapped dispatch path. Review the per-step loss check and
verify gradient and checkpoint parity before adopting a choice.
`train.py` never benchmarks at launch. A published winner is used only for
ops the model recipe lists in `adopt_kernels` (or `--adopt`/`--pin`): Muon,
grouped-query SDPA and cross-entropy are staged options, so they stay on the
reference until a matched test adopts them. A new card or torch
version is a new key, so an old winner never leaks across an upgrade.

## Resume contract

New checkpoints carry `format: trainer_core-1` in `latest.pt` plus the sampler
identity (kind, mix names/weights/file sizes, ctx, microbatch, seed), the
per-source positions and the sampler RNG state. Loading fails closed when
`latest.pt`, `engram.pt` and `engram-adam.pt` disagree on the step, when a
required sampler field is missing or changed, or when the arch differs. Files
without the marker are the legacy format and load permissively; a legacy
resume is not an exact-stream claim (the old Flux format never saved PCG64).
