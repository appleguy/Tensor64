# Fresh long runs in an existing allocation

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

The operator removes `-n` only inside a single allocation. The wrapper still owns
device selection, locking, cache and recovery roots, trainer dependencies, tracking
environment, space, keep-step copies, retry policy and scheduling. No child job
is submitted. Use the same command and directory to resume the same recipe.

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

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
