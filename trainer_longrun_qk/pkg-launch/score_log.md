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

Author · codex-01a2ae8c-5f17-7222-aa16-1b7a8294d224 (Codex GPT-6) · thread 01a2ae8c-5f17-7222-aa16-1b7a8294d224
