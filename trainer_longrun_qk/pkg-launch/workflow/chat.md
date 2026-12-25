# N1 chat study

Use `workflow/chat.smk` with one working directory per study. The only workflow option is the stage. The scheduler, Python environments and console tools belong to the installation. No arm supplies commands or a trainer directory.

## Training

For Slurm sites using the Tensor64 MLflow task prolog, include `--comment=t64-mlflow:Tensor64-n1-chat` on the GPU `sbatch` submission. This declares the shared hook’s `Tensor64 n1-chat` experiment before the job starts. Run Snakemake inside that allocation.

Place a `study.json` in the working directory. The seven fields are

| Field | Input |
|---|---|
| parent_arm | Directory containing the selected arm's resolved.json and model.keras.json |
| parent_stage | Corresponding receipt.json and export/model.pt directory |
| control_run_id | MLflow run ID of that unchanged save |
| pack | Existing shuffled planes.npy, kind.npy and manifest.json directory |
| panel | The fixed held/items.json including partner indices |
| lr | Positive constant learning rate |
| mode | rehearsal or full |

Paths are absolute or relative to the working directory. Install the complete trainer snapshot including the adjacent `work/trainer_core/l1`. Use the coordinator's Snakemake and set `N1_TRAIN_PYTHON` to the trainer Python. The trainer needs the existing Lightning, Keras Torch backend, Megatron scheduler, shared MLflow setup and zhash on PATH.

```sh
snakemake -s "$PACKAGE/workflow/chat.smk" --directory "$STUDY" --cores 1 --config stage=pass2
```

Add `-n` for a dry run. Targeting pass2 includes pass1. Use pass1 alone for the first save. Rehearsal reads two successive batches, one per invocation. Full mode reads every row twice across the two invocations. Its single pack must include 42 identity rows shown 50 times each. Padding has no live positions or loss. The trainer reads the original case and punctuation in `Question: …\nAnswer: …`. It supervises reply tokens, the newline before the next question, final EOS and ordinary statement targets. No pretraining prompt weights carry over.

The chat graph binds the original five banks over three passes and uses tensor attention masks. The supported finishes use 128 experts and 16 picks. The graph library also knows the eight-pick shape. The gated wide fork needs a gate-aware trainer before it can supply chat weights.

Pass one imports weights and buffers only. Pass two restores Lightning state, optimizer state, the next row and step history from pass one. Each directory retains its own checkpoint, export, receipt and MLflow run. Rerunning a finished stage reuses its receipt and recovers any pending MLflow finish. Rehearsal is tagged diagnostic. A different study uses a fresh directory.

## Console and answers

Use a separate directory per existing parent or chat save. Copy its receipt.json and export/model.pt into that directory. Set `N1_ANSWERS` to the shared answers directory with the original held panel, manifest, prompt rows and long.sh. Set `N1_PACK_HOME` to the installation on the pack host, containing pkg-launch, venv, calibration tree named tree, exporter checkout named head and its revision in export-revision. The host needs its shared console_gap.sh. The coordinator uses fleet-ssh and scp.

```sh
snakemake -s "$PACKAGE/workflow/chat.smk" --directory "$SAVE" --cores 1 --config stage=publish
```

For an already packed save, supply model.npz and model.npz.json with receipt.json and use `stage=score`. Both paths run the shared held scorer with `NAME=held` and the fixed everyday score through `answers.sh` with `NAME` unset. `held.json` and `everyday.json` link to the reports and training run. The everyday suite reuses matching linked console scores when available. Compare the same question and partner across saves. Report the untaught set separately. Review everyday hits, 40-piece endings and wrong bare names before deciding whether to run pass two.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
