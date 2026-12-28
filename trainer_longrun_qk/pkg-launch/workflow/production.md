# Fresh long runs in an existing allocation

The training checkpoint keeps its original context.
[Console exports and comparisons](console_pack.md) use 128 tokens total
for the formatted prompt and generation. Label evaluations at other
context sizes PC only.

Use the coordinator's Snakemake and supply an absolute trainer Python path.
Keep the full package and sibling work tree together. A fresh directory contains
one recipe and one series of looks. Without a recipe the existing production
workflow and its targets are unchanged.

```sh
snakemake prepare -s "$PKG/workflow/production.smk" --cores 1 --directory "$OUT" \
    --config recipe="$NEXT" base="$BASE_ARM" python="$TRAIN_PYTHON"
snakemake -n -s "$PKG/workflow/production.smk" --cores 1 --directory "$OUT" \
    --config recipe="$NEXT" base="$BASE_ARM" python="$TRAIN_PYTHON"
```

For a fresh run from the Slurm coordinator, use the native
[Snakemake Slurm executor](https://snakemake.github.io/snakemake-plugin-catalog/plugins/executor/slurm.html)
and the shared 4090 profile. The trainer entry point remains `production.smk`.
Preparation and review run on the coordinator. Only training consumes a GPU.
Use the experiment name that the trainer will log to. The site's task prolog
accepts that name through the exported environment.

```sh
export T64_MLFLOW_EXPERIMENT="Tensor64 N1 continuation"
snakemake -n -s "$PKG/workflow/production.smk" --directory "$OUT" \
    --profile "$PKG/workflow/profiles/slurm-4090" \
    --default-resources "runtime=${LOOK_MINUTES}m" \
    --config recipe="$NEXT" base="$BASE_ARM" python="$TRAIN_PYTHON"
```

`LOOK_MINUTES` is the wall time for the slowest training interval in this
run, including startup and checkpoint publication. Each workflow keeps its
own run directory. Use a coordinator environment with Snakemake 9.16.3,
`snakemake-executor-plugin-slurm==2.8.0` and
`snakemake-executor-plugin-slurm-jobstep==0.6.2`, the versions used for the
offline profile check. Use separate approved
workflow invocations for independent runs. Do not start a coordinator inside
a GPU allocation with this profile.

For jobs that already use a batch entry, the operator runs the workflow
inside one Slurm allocation per run directory.
Submit compatible independent allocations directly to Slurm. Request the actual
GPU type, without a device index, and give backfill an estimate of the time the
job needs. The existing batch entry that runs Snakemake in the allocation owns
the frozen trainer, recovery roots and host setup. It honors the GPU assignment
from Slurm.

```sh
sbatch --test-only --partition="$PARTITION" --gres="gpu:$GPU_TYPE:1" \
    --cpus-per-task="$TRAIN_CPUS" --mem="$REQUESTED_MEM" --time="$WALLTIME" \
    --comment="t64-mlflow:$MLFLOW_EXPERIMENT" "$BATCH_ENTRY" "$OUT"
```

Use the experiment name that the trainer will log to. The command above is
Slurm's submission estimate. For authorized execution the operator removes
`--test-only`. A dependent job that consumes another job's output can use
`--dependency=afterok:<job-id>`. An explicit hold uses `--hold` and its
normal release decision. Unrelated work needs neither a predecessor nor a
waiter for a particular card. Keep the per-run duplicate-writer lock. The
production DAG still waits on checkpoint receipts and any required reviews.
Use the same command and directory to resume the same recipe.

The direct batch route also applies to installations that require the
MLflow declaration in the Slurm comment. See
[Slurm GPU resources](https://slurm.schedmd.com/gres.html) and
[Slurm backfill settings](https://slurm.schedmd.com/sched_config.html).

`base` names an arm directory containing the graph and resolved config. The
recipe JSON uses `parent_step: null`, `env` overrides (null removes a switch)
and increasing `looks`. Optional fields are `stop`, `updates`, `checkpoint_every`,
`finish` (directory containing splice.json), `role`, `comparison` and
`control_arm_id`. A legacy 64-character `control_run_id` is a logical arm ID.
The logger links a unique completed MLflow run at each matching step.
A 32-character explicit run ID is appropriate only for a single matched step.

Preparation emits next.json, next.sha256 and arm/{resolved.json,model.keras.json}.
It inherits data, optimizer, schedule and declared model revision from the base.
The final ID includes the resolved environment, looks, checkpoint interval and
finish splice. Training checks the actual dataset and overlay through training.fit.
The shared logger records source digests separately from inherited revision labels.
Use another directory if the recipe or implementation changes.

Each look depends on its predecessor's files.sha256. The trainer receives the
previous Lightning checkpoint and trace and owns rolling recovery. A completed
receipt with incomplete tracking replays publication before the node finishes.
This path resumes within a fresh series. Converting an existing parent, changing
data sources and branching mid-series remain separate operations.

## M1 from scratch

Use the same base arm, seed, data, optimizer, update horizon and look steps for
the N1 control and M1-3P. Keep the chosen early-routing and expert-sharing
settings. Use a fresh output directory per arm with `parent_step: null`.
Set these overrides in the existing recipe's `env` object.

| Arm | `T64_M1` | `T64_PASSES` |
| --- | --- | --- |
| N1 control | `null` | `"3"` |
| M1-3P | `"1"` | `"3"` |
| M1-2P | `"1"` | `"2"` |

Use pass-major order and one Engram lookup. The M1 variants have their own
pass embeddings. The inherited graph remains the recipe binding, and Lightning
records the native M1 forward and the actual model and optimizer source digests.
M1 stage resumes use checkpoints from the same arm and trained depth.

For graph ingestion, export the 128-expert, top-16, half-shared M1 topology
from the package directory with the trainer environment.

```sh
KERAS_BACKEND=torch python -B -m n1stack.m1_graph --passes 2 "$OUT/m1-2p.keras.json"
KERAS_BACKEND=torch python -B -m n1stack.m1_graph --passes 3 "$OUT/m1-3p.keras.json"
```

These are weight-free Keras Functional graphs with native block call
boundaries. The five core layers have separate calls for each visit. The
post-lookup dense output feeds every anchor mix, and the gather and readout
share a layer. Native parameter references and visit indices are in the
layer configs and call arguments. Use these exports for topology inspection.
The training recipe uses its own graph binding.

## P1 from scratch

Set `T64_P1="1"` and clear `T64_M1`. P1 runs ten distinct blocks with no
recurrent adapters. Its two reads share one product-key value bank, with
separate keys, queries, gates and readout projections before blocks four and
eight. Configure `T64_PKM`
and set `T64_PKM_BN="0"` so every query depends only on its causal state.
The native fit entry records the model, optimizer and memory source digests.
Use a fresh recipe with `parent_step: null`. Review native predictions
using the same fixed prompts, decoding policy and held exclusions as the
comparison reference.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a

## Distillation for causal students

For a causal model with n-gram memory, keep the native Lightning student and its
next-token objective. Use upstream [DistillKit and vLLM prompt scoring](https://github.com/arcee-ai/DistillKit/tree/59573b8bfe3e3800bf7f92ae803fbf7971cd07ec)
for offline teacher capture. Archive predictions on original document prefixes
in teacher token coordinates. Pin the capture implementation and tokenizer and
record omitted probability mass. Match a prediction to the next token after
the prefix, respecting document and padding masks. Read the archive back before
treating it as a training input.

For a teacher and student with identical token IDs, `python -m training.fit --kd`
accepts a `compass-kd1` teacher cache through the existing adapter. It binds the
cache to the resolved arm and adds PyTorch KL on the top-k plus tail partition
at temperature one. Direct fit supports this config. The production stage
launcher currently supplies no `--kd` argument.

For different tokenizers, align by exact causal byte prefix, including positions
inside a teacher piece. [ByteSampler](https://github.com/SewoongLab/byte-sampler)
is a reference for the conditioning step. Sparse archives can lack compatible
continuations for some student prefixes. Measure usable coverage and retain hard
labels at unsupported sites. Use PyTorch soft-target cross-entropy for a shared
event objective with explicit masks and normalization, and preserve the
unsupported teacher mass without redistributing it. PyTorch accepts the supplied
targets without validating their normalization, so use this behavior deliberately
for the supported-event sum. [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

The cross-tokenizer research adapter and its event cache require an explicit
production binding. The existing Compass adapter expects student token IDs.
DistillKit's sparse training loss uses different tail and normalization semantics
from the shared event objective. The first cross-tokenizer N1 treatment regressed
against matched hard-label training. Any successor needs a distinct objective and
a matched hard-label arm, with held-out bits per byte, factual transfer and clean
endings used to judge the result.
