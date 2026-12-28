# N1 chat study

Use `workflow/chat.smk` with one working directory per study. The only workflow option is the stage. The scheduler, Python environments and console tools belong to the installation. No arm supplies commands or a trainer directory.

## Training

For Slurm sites using the Tensor64 MLflow task prolog, include `--comment=t64-mlflow:Tensor64-n1-chat` on the GPU `sbatch` submission. This declares the shared hook’s `Tensor64 n1-chat` experiment before the job starts. Run Snakemake inside that allocation.

Place a `study.json` in the working directory.

| Field | Input |
|---|---|
| parent_arm | Directory containing the selected arm's resolved.json and model.keras.json |
| parent_stage | Corresponding receipt.json and export/model.pt directory |
| control_run_id | MLflow run ID of that unchanged save |
| pack | Existing shuffled planes.npy, kind.npy and manifest.json directory |
| panel | The fixed held/items.json including partner indices |
| lr | Positive constant learning rate |
| mode | rehearsal or full |
| parent_step, parent_export_sha256 | Optional pair that pins the selected step and export digest |

Paths are absolute or relative to the working directory. Install the complete trainer snapshot including the adjacent `work/trainer_core/l1`. Use the coordinator's Snakemake and set `N1_TRAIN_PYTHON` to the trainer Python. The trainer needs the existing Lightning, Keras Torch backend, Megatron scheduler, shared MLflow setup and zhash on PATH.

```sh
snakemake -s "$PACKAGE/workflow/chat.smk" --directory "$STUDY" --cores 1 --config stage=pass2
```

Add `-n` for a dry run. Targeting pass2 includes pass1. Use pass1 alone for the first save. Rehearsal reads two successive batches, one per invocation. Full mode reads every row twice across the two invocations. Its single pack must include 42 identity rows shown 50 times each. Padding has no live positions or loss. The trainer reads the original case and punctuation in `Question: …\nAnswer: …`. It supervises reply tokens, the newline before the next question, final EOS and ordinary statement targets. No pretraining prompt weights carry over.

The reader counts structural replies in `turns`. Within a reply, only a newline followed by `Question:` starts another turn. Other newlines and quoted `Answer:` markers remain reply text. When the pack manifest counts an embedded marker as an answer, the reader checks the manifest against all markers and records that count separately as `packed_answer_markers`.

The chat graph binds the original five banks over three passes and uses tensor attention masks. The supported finishes use 128 experts and 16 picks. The graph library also knows the eight-pick shape. The gated wide fork needs a gate-aware trainer before it can supply chat weights.

Pass one imports weights and buffers only. Pass two restores Lightning state, optimizer state, the next row and step history from pass one. Each directory retains its own checkpoint, export, receipt and MLflow run. Rerunning a finished stage reuses its receipt and recovers any pending MLflow finish. Rehearsal is tagged diagnostic. A different study uses a fresh directory.

## Console and answers

Use the [128-token console budget](console_pack.md) for every on-console
test and deployment. Count the formatted conversation and reply together.
The 512-position training rows and host scores with longer contexts are PC
only. A 40-piece answer cap by itself sets no limit on prompt length.

Use the save directory on the shared mount, with the original `receipt.json` and `export/model.pt`. If training writes locally, the operator moves the finished export and receipt onto the mount and puts symlinks at the trainer paths. The model path must resolve inside `N1_SHARED_ROOT`, with the same absolute spelling on the coordinator and pack host. The pack host reads the weights in place, writes `model.npz` and `model.npz.json` beside the save, and uses `$N1_SHARED_ROOT/pack-home/packs` for calibration output.

Set `N1_ANSWERS` to the shared answers installation with the original held panel, manifest, prompt rows, `long.sh` and `answers.sh`. Set `N1_PACK_HOME` to the absolute installation path on the pack host, containing `pkg-launch`, `venv`, calibration tree `tree`, exporter checkout `head` and its revision in `export-revision`. The pack host needs its installed `console_gap.sh`. The coordinator invokes the pack host through `fleet-ssh`.

```sh
export N1_SHARED_ROOT=/path/to/shared/score-root
export CONSOLE_SHARED_ROOT="$N1_SHARED_ROOT"
export ANSWERS_OUTPUT_ROOT="$N1_SHARED_ROOT/scores"
export N1_ANSWERS=/path/to/answers
export N1_PACK_HOME=/path/on/pack-host/pack-installation
SAVE="$N1_SHARED_ROOT/chat/pass1"
snakemake -s "$PACKAGE/workflow/chat.smk" --directory "$SAVE" --cores 1 --config stage=publish
```

For a fixed-panel review directly from the canonical pass-one NPZ and its sidecar, use the checkpoint MLflow ID from the pass-one receipt and the CPU set released by the operator. The fixed-panel runner can reuse completed stages linked to the same NPZ and run.

```sh
ANSWER_LABEL=pass1
CONSOLE_CPUSET="$RELEASED_CPUSET" ANSWERS_RUN_ID="$PASS1_MLFLOW_RUN_ID" FIXED_HELD=1 \
  bash "$N1_ANSWERS/answers.sh" "$SAVE/model.npz" "$ANSWER_LABEL"
```

For an already packed save, use `stage=score` in the directory with the matching `model.npz`, `model.npz.json` and `receipt.json`. Both paths run the shared held scorer with `NAME=held` and the fixed everyday score through `answers.sh` with `NAME` unset. `CONSOLE_SHARED_ROOT` lets the console runner use shared inputs and write shards in place. Reports go under `ANSWERS_OUTPUT_ROOT`; `held.json` and `everyday.json` stay with the save and link to the reports and training run. The everyday suite reuses matching linked scores when available. For the pass-one review, use the selected parent's linked fixed panels as the control. Compare the same question and partner across saves. Report the untaught set separately. Review everyday hits, 40-piece endings and wrong bare names before deciding whether to run pass two.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a
