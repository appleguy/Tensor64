"""Record explicitly owned N1 stage attempts in MLflow.

The workflow must serialize starts for a given (resolved run_id, stage, attempt).
MLflow search/create is not atomic. This adapter never submits jobs or allocates
attempt numbers. It records artifact paths as metadata and uploads no files.
"""

import argparse
from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import time

_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}")
_SENSITIVE = re.compile(r"password|secret|credential|api[_.-]?key|access[_.-]?token|auth[_.-]?token",
                        re.IGNORECASE)
_TAG = "tensor64."
_ARTIFACT_EXTENSIONS = {".json", ".jsonl", ".csv", ".npz", ".log", ".txt"}
_PRIVATE_ARTIFACT = re.compile(r"weight|checkpoint|password|secret|credential|private",
                               re.IGNORECASE)


def _name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value) or _SENSITIVE.search(value):
        raise ValueError("Use a short non-sensitive identifier")
    return value


def _matches_identity(run, expected):
    if not isinstance(expected, Mapping):
        return False
    tags = run.data.tags
    attempt = expected.get("attempt")
    return (type(attempt) is int and attempt > 0 and str(attempt) == tags[_TAG + "attempt"]
            and expected.get("run_id") == tags[_TAG + "run_id"]
            and expected.get("stage") == tags[_TAG + "stage"])


def _identity(path):
    identity = json.loads(Path(path).read_bytes())
    if not isinstance(identity, dict):
        raise ValueError("Expected an object in resolved.json")
    run_id = identity.pop("run_id", None)
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if run_id != hashlib.sha256(canonical.encode()).hexdigest():
        raise ValueError("Resolved run ID does not match its canonical configuration")
    return run_id, identity


def _numeric_params(params):
    for key, value in params.items():
        _name(key)
        if type(value) not in (bool, int, float) or (type(value) is float and not math.isfinite(value)):
            raise ValueError("Extra parameters must be scalar numbers or booleans")
    return params


def _artifacts(paths):
    tags = {}
    for label, value in paths.items():
        _name(label)
        if not isinstance(value, str):
            raise ValueError("Artifact paths must be relative metadata paths")
        path = PurePosixPath(value)
        if (not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != value
                or path.suffix not in _ARTIFACT_EXTENSIONS
                or any(_PRIVATE_ARTIFACT.search(part) for part in path.parts)):
            raise ValueError("Artifact paths must be relative metadata paths without weights or secrets")
        for part in path.parts:
            _name(part)
        tags[_TAG + "artifact." + label] = value
    return tags


class Tracker:
    """Track attempts using an explicitly configured MLflow tracking URI."""

    def __init__(self, uri, experiment):
        if not uri:
            raise ValueError("Set MLFLOW_TRACKING_URI or pass a tracking URI explicitly")
        if not isinstance(experiment, str) or not experiment or "\x00" in experiment:
            raise ValueError("An experiment name is required")
        self.uri = uri
        self.experiment = experiment
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from mlflow.tracking import MlflowClient
            self._client = MlflowClient(tracking_uri=self.uri)
        return self._client

    def _experiment_id(self):
        experiment = self.client.get_experiment_by_name(self.experiment)
        return (experiment.experiment_id if experiment
                else self.client.create_experiment(self.experiment))

    def start(self, resolved_path, stage, attempt, *, slurm_job_id=None, params=None, execution_sha256=None):
        """Open or reuse the explicit attempt. A terminal attempt stays closed."""
        run_id, config = _identity(resolved_path)
        stage = _name(stage)
        if type(attempt) is not int or attempt < 1:
            raise ValueError("Attempt must be a positive integer")
        tags = {_TAG + "run_id": run_id, _TAG + "stage": stage, _TAG + "attempt": str(attempt)}
        fields = {}
        for key in ("arm", "study", "variant", "graph_id", "seed", "updates", "commit", "graph_sha", "data_sha"):
            if key in config:
                fields[key] = _name(str(config[key]))
        values = _numeric_params(params or {})
        if fields.keys() & values.keys():
            raise ValueError("Extra parameters must not override resolved parameters")
        fields.update(values)
        if slurm_job_id is not None:
            job = str(slurm_job_id)
            if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", job):
                raise ValueError("Slurm job ID must be a job number or job_arrayTask")
        experiment = self._experiment_id()
        query = " and ".join(f"tags.`{key}` = '{value}'" for key, value in tags.items())
        matches = self.client.search_runs([experiment], filter_string=query, max_results=2)
        if len(matches) > 1:
            raise ValueError("Duplicate MLflow attempts. Reconcile tracking records before starting")
        if execution_sha256 is not None:
            if not isinstance(execution_sha256, str) or not re.fullmatch("[0-9a-f]{64}", execution_sha256):
                raise ValueError("Invalid execution digest")
            tags[_TAG + "execution_sha256"] = execution_sha256
        if matches:
            run = matches[0]
            if run.data.tags.get(_TAG + "execution_sha256") != execution_sha256:
                raise ValueError("Attempt belongs to a different execution")
            if run.info.status != "RUNNING":
                raise ValueError("This attempt is terminal. Use an explicit new attempt to retry")
        else:
            name = f"{run_id[:12]}-{stage}-{attempt}"
            run = self.client.create_run(experiment, tags=tags, run_name=name)
        if slurm_job_id is not None:
            key = _TAG + "slurm_job_id"
            previous = run.data.tags.get(key)
            if previous is not None and previous != job:
                raise ValueError("Attempt already belongs to a different Slurm job")
            tags[key] = job
        self._batch(run, params=fields, tags={k: v for k, v in tags.items() if k not in run.data.tags})
        return run.info.run_id

    def _batch(self, run, *, params=None, metrics=None, tags=None, step=0):
        from mlflow.entities import Metric, Param, RunTag

        p = []
        for key, value in (params or {}).items():
            previous = run.data.params.get(key)
            value = str(value)
            if previous is not None and previous != value:
                raise ValueError(f"Attempt parameter changed: {key}")
            if previous is None:
                p.append(Param(key, value))
        t = [RunTag(key, value) for key, value in (tags or {}).items()]
        timestamp = time.time_ns() // 1_000_000
        m = [Metric(key, value, timestamp, step) for key, value in (metrics or {}).items()]
        if p or t or m:
            self.client.log_batch(run.info.run_id, params=p, tags=t, metrics=m, synchronous=True)

    def _attempt(self, mlflow_id):
        run = self.client.get_run(mlflow_id)
        tags = run.data.tags
        if not all(_TAG + key in tags for key in ("run_id", "stage", "attempt")):
            raise ValueError("The MLflow run is not a Tensor64 stage attempt")
        experiment = self.client.get_experiment_by_name(self.experiment)
        if experiment is None or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("The MLflow attempt belongs to a different experiment")
        return run

    def log(self, mlflow_id, *, metrics=None, step=0, artifacts=None):
        """Record scalar metrics or relative artifact paths on a running attempt."""
        if type(step) is not int or step < 0:
            raise ValueError("Metric step must be a nonnegative integer")
        values = {}
        for key, value in (metrics or {}).items():
            _name(key)
            if type(value) not in (int, float):
                raise ValueError("Metrics must be finite scalar numbers")
            try:
                values[key] = float(value)
            except OverflowError:
                raise ValueError("Metrics must be finite scalar numbers") from None
            if not math.isfinite(values[key]):
                raise ValueError("Metrics must be finite scalar numbers")
        paths = _artifacts(artifacts or {})
        run = self._attempt(mlflow_id)
        if run.info.status != "RUNNING":
            raise ValueError("Cannot log to a terminal attempt")
        new_paths = {}
        for key, value in paths.items():
            previous = run.data.tags.get(key)
            if previous is not None and previous != value:
                raise ValueError("Artifact path already recorded for this label")
            if previous is None:
                new_paths[key] = value
        missing = {}
        for key, value in values.items():
            history = self.client.get_metric_history(mlflow_id, key)
            at_step = [item.value for item in history if item.step == step]
            if any(previous != value for previous in at_step):
                raise ValueError(f"Metric {key} differs from the recorded value at step {step}")
            if not at_step:
                missing[key] = value
        self._batch(run, metrics=missing, step=step, tags=new_paths)

    def finish(self, mlflow_id, receipt_path):
        """Finish only with a success receipt matching the run, stage and attempt."""
        raw = Path(receipt_path).read_bytes()
        receipt = json.loads(raw)
        run = self._attempt(mlflow_id)
        tags = run.data.tags
        if (not isinstance(receipt, dict) or receipt.get("status") != "success"
                or not _matches_identity(run, receipt)):
            raise ValueError("Expected a matching explicit success receipt")
        key = _TAG + "receipt_sha256"
        digest = hashlib.sha256(raw).hexdigest()
        previous = tags.get(key)
        if run.info.status == "FINISHED" and previous == digest:
            return
        if run.info.status != "RUNNING" or (previous is not None and previous != digest):
            raise ValueError("Cannot replace the terminal status or success receipt")
        self._batch(run, tags={key: digest})
        self.client.set_terminated(mlflow_id, status="FINISHED")

    def fail(self, mlflow_id, *, expected=None):
        """Mark a failed attempt, optionally verifying its recorded identity first."""
        run = self._attempt(mlflow_id)
        if expected is not None and not _matches_identity(run, expected):
            raise ValueError("Expected failure identity does not match the MLflow attempt")
        if run.info.status == "FAILED":
            return
        if run.info.status != "RUNNING" or _TAG + "receipt_sha256" in run.data.tags:
            raise ValueError("Cannot replace the terminal status or success receipt")
        self.client.set_terminated(mlflow_id, status="FAILED")


def _mapping(path):
    value = json.loads(path.read_bytes()) if path else {}
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--experiment", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("resolved", type=Path)
    start.add_argument("--stage", required=True)
    start.add_argument("--attempt", type=int, required=True)
    start.add_argument("--slurm-job-id")
    start.add_argument("--params", type=Path)
    log = commands.add_parser("log")
    log.add_argument("mlflow_id")
    log.add_argument("--metrics", type=Path)
    log.add_argument("--artifacts", type=Path)
    log.add_argument("--step", type=int, default=0)
    finish = commands.add_parser("finish")
    finish.add_argument("mlflow_id")
    finish.add_argument("receipt", type=Path)
    fail = commands.add_parser("fail")
    fail.add_argument("mlflow_id")
    args = parser.parse_args(argv)
    try:
        tracker = Tracker(args.uri, args.experiment)
        if args.command == "start":
            print(tracker.start(args.resolved, args.stage, args.attempt,
                                slurm_job_id=args.slurm_job_id, params=_mapping(args.params)))
        elif args.command == "log":
            tracker.log(args.mlflow_id, metrics=_mapping(args.metrics),
                        artifacts=_mapping(args.artifacts), step=args.step)
        elif args.command == "finish":
            tracker.finish(args.mlflow_id, args.receipt)
        else:
            tracker.fail(args.mlflow_id)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"Tracking failed: {exc}\n")
    except Exception as exc:
        # Backend exceptions can include configured URLs or credentials.
        parser.exit(1, f"MLflow tracking failed ({type(exc).__name__})\n")


if __name__ == "__main__":
    main()
