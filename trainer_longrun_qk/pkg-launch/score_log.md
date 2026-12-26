# Log an existing score

From `pkg-launch`, use the scorer environment with NumPy, MLflow (or
`mlflow-skinny` from the training dependency group), and `zhash` on `PATH`.
Set `MLFLOW_TRACKING_URI` to the intended store before invoking the logger.

```sh
python -m training.score_log --set doc128 --ckpt export.pt --npz document.npz
python -m training.score_log --set calibration --export-sha "$EXPORT_SHA" \
  --tag "tensor64.calibration.npz_sha256=$NPZ_SHA" \
  --metric "gain=$GAIN" --artifact summary.json
```

Callers that pass a Python interpreter and script filename can use the
package's `training/score_log.py` as the script. Use letters, digits, dots,
underscores or hyphens in a score set name. Repeat `--metric`, `--tag` and
`--artifact` as needed.

`--export-sha` accepts a supplied SHA-256 and takes precedence over
`--ckpt`. A summary can supply an archive digest with
`--tag tensor64.<set>.npz_sha256=…`. With `--npz`, the logger computes the
archive digest and document metrics, then uploads the archive and any other
artifacts under `score/<set>`. The logger uses the training receipt step for
linked metrics. It looks up the receipt export digest first, with a fallback
to the legacy export tag. A calibration variant can carry its reference with
`--tag tensor64.variant_of_ckpt=…` and its own lookup key with
`--tag tensor64.export_sha256=…`.

The stdout receipt is `score_log: <set> -> run <id> (linked) {…}` or
`score_log: <set> -> run <id> (UNLINKED) {…}`. Check the linkage before using a
score that must belong to a specific training run. A tracking failure returns
exit 3. Replay the same arguments with the saved results once tracking is
available. An existing offline MLflow file store can be selected explicitly
through `MLFLOW_TRACKING_URI` with MLflow's `MLFLOW_ALLOW_FILE_STORE=true`.
For a training run that will be synced to another store, replay the saved
score against the destination after the training receipt is available there.

## Publishing artifacts from another machine

Use [MLflow artifact serving](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)
for new experiments. Existing file-backed experiments retain their original
artifact location. When the same absolute path points to separate disks, set
`T64_MLFLOW_ARTIFACT_HOST` to the storage host and `T64_MLFLOW_ARTIFACT_ROOT`
to that absolute artifact root on the client. The package needs rsync with
`--mkpath` support and access to the storage host. The host and root belong
in the deployment environment. Leave both unset for shared storage.

Training, profiles, comparisons and score uploads use the same publisher.
It transfers selected paths under the existing run ID, preserves newer
destination files and leaves other artifacts alone. Set `MLFLOW_TRACKING_URI`
to the original tracking server. To recover a missing file from the client
store, run `python -m training.artifact_publish RUN_ID profile/paired.json`.
Additional run-relative paths can follow. Use `python -m training.mlflow_hook OUTPUT`
for incomplete training or profile tracking. The pair rule also recovers
incomplete profile uploads before comparing. For incomplete scores replay
the score command with the saved files. Keep `artifact_publish.py` beside
`score_log.py` for direct script invocation.

Author · codex-01a2ae8c-5f17-7222-aa16-1b7a8294d224 (Codex GPT-6) · thread 01a2ae8c-5f17-7222-aa16-1b7a8294d224

## Standalone evaluations with more than one model

Give each planned model and protocol a stable work ID. Use the same score set,
work ID, model tag and export digest in all three calls. The digest identifies
the actual scored weights. This interface creates standalone evaluation runs.
Checkpoint-linked scoring keeps the existing export lookup.

1. Before evaluation starts, call `python -m training.score_log --begin` with
   the common arguments and one `--expect NAME` for each artifact basename.
   Reserve each planned model before starting a multi-model job. Use one writer
   per work ID. A repeated reservation checks the original identity and list.
2. As each model finishes, call the scorer with the common arguments and saved
   `--artifact FILE` and `--metric KEY=VALUE` arguments. Use the declared basenames.
   Run completion follows tracking-service readback of every artifact and its
   byte size. Preserve the product files so a retry can use the same run ID
   and metric timestamp, including after a failed publication.
3. On the terminal job record, call `python -m training.score_log --check` with
   the same common arguments. Wire its nonzero exit into the existing operator
   notification path. Check all planned models even after cancellation. Inspect
   the saved outputs and replay only completed models. This also detects a job
   that was canceled before its launch script could reserve a run.

On HTTP(S) tracking, the shared scorer reads the server's standard artifact
listing even when logging used a local file URI. Use
`python -m training.artifact_publish --verify-only RUN_ID ARTIFACT_PATH ...`
for read-only inspection of historical runs. For configured server-local
artifact roots, the existing selective replay takes the same paths without
`--verify-only`. A writer's local file is insufficient to mark a score complete.

Training reserves the stage before its first update. The stage marker preserves
its manifest paths for retry. A publication error keeps the training receipt
and leaves the tracking marker actionable. Recover with
`python -m training.mlflow_hook STAGE_OUTPUT` from the matching package.
