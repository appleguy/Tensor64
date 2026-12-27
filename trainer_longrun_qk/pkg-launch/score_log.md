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

## Reserve and verify evaluations

Give each planned model and protocol a stable work ID. Use the same score set,
work ID, model tag and export digest in all three calls. The digest identifies
the actual scored weights. Public model evaluations create standalone runs.
For a checkpoint, add `--training-run-id "$RUN_ID"` to the common arguments.
Use the finished MLflow training run whose receipt matches the export.
The reservation belongs to that run and score set. Training status, name,
step and other scores are preserved through failures and retries.

1. Before evaluation starts, call `python -m training.score_log --begin` with
   the common arguments and one `--expect NAME` for each artifact basename.
   Reserve each planned model before starting a multi-model job. Use one writer
   per work ID. A repeated reservation checks the original identity and list.
2. As each model finishes, call the scorer with the common arguments and saved
   `--artifact FILE` and `--metric KEY=VALUE` arguments. Use the declared basenames.
   The first publication attempt records the file digests in
   `tensor64.score.<set>.artifact_sha256`. The logger checks the server's
   bytes against those digests before logging metrics and marking the score
   complete. Keep the original outputs for recovery on the same run ID.
3. On the terminal job record, call `python -m training.score_log --check` with
   the same common arguments. Wire its nonzero exit into the existing operator
   notification path. Check all planned models even after cancellation. Inspect
   the saved outputs and replay only completed models. This also detects a job
   that was canceled before its launch script could reserve a run.

On HTTP(S) tracking, the scorer checks the artifact listing and streams
each file from the server through `zhash`, even for a local file URI.
Use the same package for the publisher and terminal checker on each new
reservation. The checker and a retry both verify the server contents.
A size-only historical record lacks the digests for this check. Preserve
its original verification history.

For an incomplete score, replay the original `training.score_log` command
with the saved outputs. Matching files stay in place. A conflicting file
on either side stops recovery. Preserve it and compare the run, set,
source and destination digests before deciding how to recover.

For a file-level check, use
`python -m training.artifact_publish --verify-only RUN_ID score/SET/FILE`.
This checks the tracking service's bytes against the original digest.
Without `--verify-only`, the command can restore a missing file from the
configured writer store, preserving existing files and verifying the result.
It leaves run status and metrics unchanged. Use individual files for scores.
Both modes require the original digest and an HTTP(S) tracking server.
For ordinary training and profile paths, `--verify-only` checks visibility.

Training reserves the stage before its first update. The stage marker preserves
its manifest paths for retry. A publication error keeps the training receipt
and leaves the tracking marker actionable. Recover with
`python -m training.mlflow_hook STAGE_OUTPUT` from the matching package.

## Shared submission for reserved scores

Use the coordinator from `pkg-launch`. A JSON plan is an array of objects
with `set`, `work_id`, `export_sha`, `model` and `artifacts` (a list of
basenames). Use the same identifiers when publishing completed model outputs.
Choose a publication deadline that includes expected queue and evaluation time.

For a training checkpoint include `training_run_id` in each item. This is
the 32-character MLflow run ID. For example, a native ARC item looks like

```json
{
  "set": "slm_lmeval_arc",
  "work_id": "example.32768.arc",
  "model": "example",
  "training_run_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "export_sha": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "artifacts": ["full.json"]
}
```

Wrap one or more items in a JSON array. Replace the example IDs with the
receipt run and actual export digest. Each set on a checkpoint gets its own
checker. Reusing a published set for different work is rejected. Dispatch
after the export exists, including when a subsequent workflow review held
training. Inspect the saved receipt independently in that case.

```sh
python -m training.score_submit --plan scores.json --check-by "$DEADLINE_EPOCH" \
  --check-partition "$CPU_PARTITION" --checker /path/to/score_check.sh \
  -- --partition="$GPU_PARTITION" --gres="gpu:$GPU_TYPE:1" eval.sh
```

The coordinator reserves every model, submits the parent held and uses one
native Slurm afterany check per reservation. Only after every checker job ID
is recorded does it release the evaluation. If setup fails, inspect the held
job and already-bound checks before retrying. Use one submitter per work ID.
Run the coordinator on the submit host with the same visible Python, package
and checker paths as the checker allocation.

Publish each completed model **inside the evaluation job** before it exits.
Native publishers using `--ckpt` and `--set` can consume a reservation when
the export identifies one receipt and all declared basenames match. Use
the explicit common arguments above when multiple runs share an export.
For a generation job that only writes a file, publish that file with the
same set, model, work ID, run ID and digest before returning. Use
`--check` with those arguments to verify recovery from a saved output.
For reserved checkpoints the score tags, including precision, live under
`tensor64.score.<set>`. A finished training run can have pending scores.

For existing off-Slurm runners, use the same entry point with
`--reserve-only` and no Slurm arguments. It writes the expected-publication
deadline before the operator starts the existing runner. It does not start or
schedule a job.

The independent operator detector must check any passed
`tensor64.score.<set>.check_by_unix` without a
`tensor64.score.<set>.checked_unix` at or after the terminal check. The latter
tag is emitted only after a successful independent server check. Where
`eval_job_id` and `check_job_id` exist, use Slurm accounting to identify a
failed, canceled or absent checker and alert without waiting for its own
notification. For off-Slurm work, the detector can run the same readback over
the reserved run at the deadline and alert for missing evidence. Coordinator
deployment does not enable the detector. Keep that coverage explicit.

Only evaluations submitted through this entry receive the terminal checks.
Legacy unreserved publishers and native production review retain their
existing paths.

Author · Tensor64 training lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-20b.2 and trial-dlq.12.37.3
