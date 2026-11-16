---
pretty_name: 'Predicting Experts for MoE: Coverage-First Routing Benchmark'
license: mit
language:
- en
size_categories:
- 100K<n<1M
task_categories:
- other
tags:
- mixture-of-experts
- expert-routing
- coverage-prediction
- time-series
- code
- sparse-models
- glm-5.2
- set-prediction
- expert-prefetching
- benchmark
- target-cross-gating
configs:
- config_name: token_cube
  default: true
  data_files:
  - split: train
    path: data/token_cube/train/*.parquet
  - split: validation
    path: data/token_cube/validation/*.parquet
  - split: test
    path: data/token_cube/test/*.parquet
- config_name: causal_history
  data_files:
  - split: train
    path: data/causal_history/train/*.parquet
  - split: validation
    path: data/causal_history/validation/*.parquet
  - split: test
    path: data/causal_history/test/*.parquet
- config_name: router_probes
  data_files:
  - split: train
    path: data/router_probes/train/*.parquet
  - split: validation
    path: data/router_probes/validation/*.parquet
  - split: test
    path: data/router_probes/test/*.parquet
- config_name: tasks
  data_files:
  - split: train
    path: data/tasks/train/*.parquet
  - split: validation
    path: data/tasks/validation/*.parquet
  - split: test
    path: data/tasks/test/*.parquet
- config_name: target_cross_gate
  data_files:
  - split: train
    path: data/target_cross_gate/train/*.parquet
  - split: validation
    path: data/target_cross_gate/validation/*.parquet
- config_name: target_cross_gate_correction
  data_files:
  - split: train
    path: data/target_cross_gate_correction/train/*.parquet
  - split: validation
    path: data/target_cross_gate_correction/validation/*.parquet
---

# Predicting Experts for MoE: A Coverage-First Routing Benchmark

> **Goal:** predict the **complete set of experts** that a future
> Mixture-of-Experts layer will activate, using only information that is
> causally available before that layer executes.

This dataset turns expert prefetch prediction into a standalone machine-learning
problem. It contains **98,292 routed generated tokens** and **7,371,900 ordered
expert-route labels** from 12 synthetic, realistic coding tasks evaluated with
`GLM-5.2-UD-IQ2_XXS GGUF`.

It is deliberately independent of llama.cpp and of any particular cache,
scheduler, accelerator, or transfer implementation. The purpose is to let
researchers focus on a single question:

> **How accurately can a small causal predictor forecast all eight experts—not
> merely most of them?**

## Why this problem matters

A sparse MoE layer has many possible experts but activates only a small subset
for each token. In this model, every routed layer chooses **8 experts from 256**.
If all expert weights cannot remain on the fastest device, a predictor could
identify future experts early enough to preload them.

That is only useful when the predicted candidate set is sufficiently complete.
For systems whose fast path requires the whole active set, missing one expert
can still force a fallback, a late transfer, or synchronization. This makes
ordinary average recall an incomplete objective.

The dataset therefore emphasizes **Coverage@N**: whether the top-N candidates
contain all eight target experts.

For a single route, finding seven experts is close in recall but still not a
complete prediction:

```text
Target experts:       8
Experts found at N:   7
Recall@N:             87.5%
Coverage@N:           0  ← one missing expert still fails full coverage
```

More importantly, two predictors can have **identical average recall** and very
different coverage:

| Predictor behavior | Average Recall@24 | Coverage@24 |
|---|---:|---:|
| Finds 6 of 8 experts on every route | 75% | **0%** |
| Finds 8 of 8 on half the routes and 4 of 8 on the rest | 75% | **50%** |

Only the second predictor creates fully covered layers. This is why improving
average recall alone is not the benchmark goal.

> **Primary objective:** maximize **Coverage@24** under a fixed 24-candidate
> budget. Coverage@32/48/64, Recall@N, the fraction with at least seven hits,
> calibration, model size, and prediction latency are secondary guardrails.

## Why it is an interesting prediction task

This is more than next-step classification:

- **Causal forecasting:** the target layer's current hidden state and router
  output are unavailable at prediction time.
- **Structured set prediction:** eight labels must be recovered jointly from a
  256-expert vocabulary.
- **Layer-local identities:** expert ID `17` at one layer is unrelated to expert
  ID `17` at another layer, so copying source rankings is not enough.
- **Sequential dynamics:** routes, reuse, token semantics, code structure, and
  task-local repetition evolve over a long generation.
- **Heterogeneous signals:** categorical token IDs, byte pieces, route sets,
  recency counts, confidence values, router distributions, and hidden probes all
  have different statistical structure.
- **Distribution shift:** a useful predictor should transfer across tasks while
  still benefiting from causal online adaptation within a long task.
- **Tiny-model constraint:** a production predictor must be much cheaper than
  the MoE work it hopes to avoid.

This makes the corpus suitable for GRUs, temporal convolutions, compact
Transformers, DeepSets, candidate-expert scorers, tiny MoEs, structured coverage
losses, calibrated probability models, retrieval/backoff systems, and causal
online learners.

## Dataset at a glance

| Item | Value |
|---|---:|
| Routed generated tokens | **98,292** |
| Ordered token-layer route labels | **7,371,900** |
| MoE layers | **75** (`3..77`) |
| Experts per layer | **256** |
| Active experts per route | **8** |
| Synthetic coding tasks | **12** |
| Sparse router/hidden probes | **4,224** |

## Suggested benchmark tracks

### Track A — same-token `J → J+2`

After source layer `J` completes for token `t`, predict the eight experts used by
layer `J+2` for the same token. This is the primary early-prefetch horizon.

```text
(token t, completed layer J) → (token t, target layer J+2)
```

### Track B — multi-source `J−2, J−1, J → J+2`

Use several completed source layers to predict one later target layer. In the
materializer this is represented by target-relative offsets `4,3,2`.

```text
J−2 ─┐
J−1 ─┼─→ one 256-expert ranking for J+2
J   ─┘
```

### Track C — causal online adaptation

Score a token before observing its target route, then update after the label is
available. Report both the frozen starting point and the prequential online
curve. Updating on future labels or scoring after updating is target leakage.

### Track D — sparse teacher/ceiling models

Use `router_probes` to study how much information survives in hidden projections
and full router distributions, or to distill a stronger sparse teacher into a
cheap route/token student. The probes are sparse and are not throughput-neutral
runtime inputs.

## Coverage-first evaluation protocol

For comparable results:

1. Train only on the task-disjoint `train` split.
2. Select architecture, top-N, losses, and calibration only on `validation`.
3. Report the final frozen choice once on `test`.
4. Use only signals available at the declared causal frontier.
5. For online learning, **score before update** and train on each label only
   after it becomes observable.
6. Report model parameters, predictor latency, and memory in addition to
   accuracy.

Recommended metrics:

```text
Primary:
    Coverage@24

Secondary:
    Recall@8/16/24/32
    Coverage@8/16/32/48/64
    fraction with at least 7 of 8 experts
    per-layer and per-task results
    predictor parameters, memory, and service time
```

The repository includes `evaluate_coverage_predictions.py`, so predictions can
be compared without sharing model code. A submission needs only:

```text
example_id
expert_ranking  # a permutation/ranking of expert IDs 0..255
```

## Quick start

```python
from datasets import load_dataset

repo = "mistrjirka/Predicting-Experts-for-MOE-Suite"

cube = load_dataset(repo, "token_cube")
history = load_dataset(repo, "causal_history")
probes = load_dataset(repo, "router_probes")
tasks = load_dataset(repo, "tasks")
```

The default `token_cube` can also be loaded without naming the configuration:

```python
from datasets import load_dataset
cube = load_dataset("mistrjirka/Predicting-Experts-for-MOE-Suite")
```

## Materializing a coverage task

The release is horizon-neutral. `materialize_coverage_examples.py` converts it
into conventional one-row-per-prediction Parquet files.

For `J−2, J−1, J → J+2`:

```bash
python materialize_coverage_examples.py \
  --dataset-root . \
  --split validation \
  --source-offsets 4,3,2 \
  --token-ahead 0 \
  --output ./validation-jm2-jm1-j-to-jp2
```

For the simpler `J → J+2` track:

```bash
python materialize_coverage_examples.py \
  --dataset-root . \
  --split validation \
  --source-offsets 2 \
  --token-ahead 0 \
  --output ./validation-j-to-jp2
```

Score a prediction file:

```bash
python evaluate_coverage_predictions.py \
  --labels "./validation-jm2-jm1-j-to-jp2/validation/*.parquet" \
  --predictions "./predictions/*.parquet" \
  --widths 8,16,24,32,48,64 \
  --output ./coverage-results.json
```

## Public splits

| Split | Tasks | Routed tokens |
|---|---:|---:|
| train | 8 | 65,528 |
| validation | 2 | 16,382 |
| test | 2 | 16,382 |
| **total** | **12** | **98,292** |

Splits are task-disjoint. The original private validation/test tasks are not
included. A real-repository prompt used during internal development is also
excluded; every included task uses a synthetic repository fixture.

## Model shape

```text
75 MoE layers: IDs 3..77
256 experts per layer
8 ordered active experts per token/layer
```

Expert IDs are layer-local. Expert `17` at one layer is not the same
parameterized expert as expert `17` at another layer.

## Dataset configurations

### `token_cube` (default)

One row per routed generated token. Important columns include:

- exact token ID and lossless piece hex;
- UTF-8 piece when valid, plus safe lossy display text;
- token-ID lags 1/2/4/8 and stable n-gram hashes 2/3/4;
- lexical/control flags and C-like code-state heuristics;
- selected-token logit/rank, top-8 language-model candidates, entropy, and
  confidence;
- `route_selected`: `[75][8]` ordered expert labels;
- sparse-probe layer IDs for joining to `router_probes`.

### `causal_history`

Joins one-to-one to `token_cube` by `example_id`. It contains:

- complete ordered route lags 1/2/4/8;
- route overlap at every layer;
- selected-expert age, previous rank, and prior counts over 8/32 tokens;
- 256-bit recent-use masks for every layer and 8/32-token windows;
- previous target-layer route state;
- a precomputed same-token `J → J+2` compatibility view.

All history fields describe state **before** observing the current token's route.

### `router_probes`

Sparse ceiling/teacher observations. Each row contains:

- a 32-bucket signed hidden-state projection;
- hidden-state mean, standard deviation, RMS, and maximum absolute value;
- all 256 router logits;
- eight selected router weights;
- native top-8 IDs and the full 256-expert order;
- top-32 IDs/logits, entropy, probability mass, and margin summaries.

These probes are sparse and must not be interpreted as full-frequency runtime
inputs.

### `tasks`

Task title/category, synthetic prompt text, prompt tokenization, fixture
provenance, source hashes, model identity, and probe schedule.

## Causal frontier

For an observation `(token=t, highest completed layer=J)`:

```text
available:
    all routes from tokens before t
    current-token routes through layer J
    current sampled token ID, piece, position, and confidence

unavailable:
    current-token routes after layer J
    future token metadata
    current/future target routes before execution
```

A same-token target must use a target layer strictly after the frontier. Future
metadata in a materialized example is a label, never an input.

## Metric definitions

For the eight true target experts and a top-N candidate ranking:

```text
Recall@N   = number of target experts in top N / 8
Coverage@N = 1 if all eight target experts are in top N, otherwise 0
```

Dataset-level Coverage@N is the mean of that binary value over examples.
Coverage is intentionally strict: finding seven experts does not count as a
covered route.

## Cheap signals included

- current token ID, bytes, lexical flags, and language-model uncertainty;
- token lags and n-grams;
- code indentation, delimiter, string, and comment state;
- complete ordered route history;
- expert recency, previous rank, recent support, and route overlap;
- previous target-layer route state;
- task/language identity and prompt history;
- sparse full router distributions and hidden projections for teacher/ceiling
  studies.

Full-frequency hidden states and full-frequency 256-way router vectors are not
included because device readback can introduce synchronization. The sparse probe
configuration provides ceiling/teacher data without claiming throughput
neutrality.

## What is intentionally excluded

- cache residency and slot maps;
- GPU/CPU placement;
- scheduler and graph-split state;
- route-decision or wall-clock timestamps;
- transfer deadlines and queue state;
- implementation paths, binaries, and runtime-library hashes.

This separation is intentional: prediction quality can be studied independently
from cache admission, transfer scheduling, and execution policy.

## Research directions

Interesting open directions include:

- losses that optimize complete-set coverage rather than independent labels;
- candidate-expert scoring and structured top-N selection;
- compact GRU, TCN, Transformer, DeepSets, and tiny-MoE predictors;
- heterogeneous encoders for token, route, confidence, and temporal signals;
- causal online adaptation without catastrophic forgetting;
- sparse router/hidden teacher distillation;
- calibration and probability-of-coverage estimation;
- accuracy versus model-size and service-latency Pareto frontiers;
- multi-horizon models shared across `J+1`, `J+2`, `J+3`, and future-token
  targets.

Results, baselines, and reproducible predictor implementations are welcome in
the dataset's Community tab. The central challenge is simple to state:

> **How close can a compact causal predictor get to complete expert-set
> coverage?**

## Limitations

- Routes were produced by a very low-bit quantized GLM-5.2 variant and may differ
  from full-precision routing.
- Coding tasks are English and synthetic; this is not a general-language corpus.
- Expert IDs are meaningful only inside their layer and model checkpoint.
- Public test labels are visible, so final system claims should retain a separate
  private holdout.
- Sparse probes are not representative of full-frequency predictor latency.
- The public eight-task training split misses four layer/expert pairs:
  `(33,231)`, `(43,65)`, `(46,139)`, and `(75,57)`. The larger original
  13-chat private training union misses only `(43,65)` and `(46,139)`.

## License

Dataset license: **MIT License** (`mit`). See `LICENSE` and
`THIRD_PARTY_NOTICES.md`. The upstream GLM-5.2 model license is documented
separately from this dataset license.

## Reproducibility

- `dataset_manifest.json` records every shard hash and row count.
- `validate_hf_moe_coverage_release.py` checks hashes, schemas, joins, route
  shapes, probe parity, local-path stripping, and private-task exclusion.
- `validation/TRAINING_DATA_VALIDATION_2026-08-07.md` records the independent
  source-backed, all-row training-data audit and known coverage limitations.
- `materialize_coverage_examples.py` produces deterministic horizon-specific
  examples.
- `evaluate_coverage_predictions.py` provides a model-independent metric path.
- Parquet shards use Zstandard, page indexes, and content-defined chunking for
  Hugging Face/Xet compatibility.

<!-- BEGIN TARGET_CROSS_GATE_UPDATE -->
## New in revision 2: target-cross-gate signal

The first release intentionally emphasized route, token, reuse, and sparse
router signals. A subsequent on-device experiment identified the dominant
missing causal signal: the exact normalized gate input `g_J`, represented in the
future target router's basis as `W_T g_J`.

Revision 2 adds **184,320 target-cross-gate rows** and **18,688
rich correction rows** without changing the original four configurations.

### `target_cross_gate`

One row per token/source-layer/horizon counterfactual router decision:

```text
g_J = RMSNorm(post-attention state at source layer J)
score for target T = native target router W_T g_J
```

| Split | Tasks | Rows |
|---|---:|---:|
| train | 3 | 110,592 |
| validation | 1 | 73,728 |

It contains horizons 0, +1, +2, and +3. Horizon zero is a correctness control and
reproduces the model's native route exactly. Future rows contain the native
256-expert ordering, optional raw-logit ordering, top eight, same-run native
target labels, frozen canonical labels, source route, and previous target route.
Numeric cross-gate logits/scores are available in the rich correction config.

The same-run native label is exposed as `target_experts` and is authoritative for
the diagnostic graph. `canonical_target_experts` is retained to quantify trace
perturbation against the frozen original corpus.

Qualified zero-training results across C++, Rust, TypeScript, and Go:

| Horizon | Recall@24 | Coverage@24 | >=7 hits@24 | Coverage@64 |
|---:|---:|---:|---:|---:|
| `J -> J+1` | 93.93% | **69.20%** | 89.31% | 90.72% |
| `J -> J+2` | 87.77% | **46.29%** | 74.31% | 79.76% |
| `J -> J+3` | 82.06% | **32.67%** | 60.52% | 68.93% |

The canonical consolidated interpretation, exact same-row signal attribution,
learned-signal ablations, and claim boundary are in
`benchmarks/target_cross_gate/CROSS_GATE_SIGNAL_DIAGNOSIS_2026-08-07.md`.
Earlier reports in that folder are retained as experiment provenance.

### `target_cross_gate_correction`

A smaller rich configuration for learning residual corrections over the +2
cross-gate ranking. It contains a fixed 256-D signed projection of the exact
normalized source gate input, exact hidden-state summaries, cross-gate
scores/order, and previous-token target state.

Columns beginning with `teacher_target_` and `target_experts` are detached
training teachers. They are unavailable to a causal predictor at inference and
must never be included as input features.

This configuration has one public training task (Rust) and one validation task
(C++), totaling **18,688 rows**. It is an architecture-development
set, not an official universal benchmark and has no public test split.

The cross-gate update is deliberately labeled as development evidence. It has
only four trajectories, and the original corpus has only 16 independent
trajectories with substantial within-trajectory token repetition. The benchmark
folder includes a corpus-independence audit; universal learned-model claims
should use many more natural trajectories and a private repository-family test.

### Loading

```python
from datasets import load_dataset

cross_gate = load_dataset(
    "mistrjirka/Predicting-Experts-for-MOE-Suite",
    "target_cross_gate",
)
correction = load_dataset(
    "mistrjirka/Predicting-Experts-for-MOE-Suite",
    "target_cross_gate_correction",
)
```

The original `token_cube`, `causal_history`, `router_probes`, and `tasks`
configurations remain backward compatible.

Reproduce the zero-training metrics from a local checkout with:

```bash
python evaluate_target_cross_gate.py \
  --data "data/target_cross_gate/train/*.parquet" \
  --data "data/target_cross_gate/validation/*.parquet" \
  --labels same-run --horizons 1,2,3 \
  --output target-cross-gate-results.json
```

### ELI5

Each layer asks its own 256 questions about a detailed 6,144-value picture.
Previously we saved only layer J's answers and then tried to guess layer J+2's
different answers. Revision 2 keeps the picture long enough to ask layer J+2's
own questions directly. That is why it improves accuracy without training.
<!-- END TARGET_CROSS_GATE_UPDATE -->
