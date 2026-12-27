"""Publish an existing score or probe result to its Tensor64 MLflow run."""

import argparse
from contextlib import suppress
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from zipfile import BadZipFile


if __package__:
    from .artifact_publish import PublicationError, file_digest, local_matches, publish, verify
else:  # Keep direct script invocation for existing scoring workflows.
    from artifact_publish import PublicationError, file_digest, local_matches, publish, verify


UNLINKED_EXPERIMENT = "Tensor64 scores (unlinked)"
RECEIPT_EXPORT = "tensor64.receipt_export_sha256"
LEGACY_EXPORT = "tensor64.export_sha256"


def assignments(values, convert):
    result = {}
    for value in values:
        key, sep, raw = value.partition("=")
        if not sep or not key:
            raise ValueError("metrics and tags must be KEY=VALUE")
        result[key] = convert(raw)
    return result


def digest(value):
    if not re.fullmatch(r"[a-fA-F0-9]{64}", value):
        raise ValueError("expected a 64-character SHA-256 digest")
    return value.lower()


def read_npz(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as arrays:
        nll = float(arrays["nll"].sum())
        targets = float(arrays["targets"].sum())
        eos_nll = float(arrays["eos_nll"].sum())
        eos_targets = float(arrays["eos_targets"].sum())
        windows = float(len(arrays["nll"]))
        meta = json.loads(arrays["meta"].item()) if "meta" in arrays.files else {}

    if "mean_nll_no_eos" in meta:
        # These scorers include EOS in nll/targets. Earlier arrays store it separately.
        full = nll / targets
        bare = (nll - eos_nll) / (targets - eos_targets)
        if not (abs(full - meta["mean_nll"]) < 1e-9 and
                abs(bare - meta["mean_nll_no_eos"]) < 1e-9):
            raise ValueError("npz sums disagree with meta")
    else:
        full = (nll + eos_nll) / (targets + eos_targets)
        bare = nll / targets
    return dict(mean_nll=full, mean_nll_no_eos=bare, targets=targets, windows=windows), meta


def search_pages(search, **kwargs):
    page = search(**kwargs)
    yield from page
    while page.token:
        page = search(page_token=page.token, **kwargs)
        yield from page


def select_run(client, experiments, export_sha):
    if not export_sha or not experiments:
        return None, [], []
    matches = list(search_pages(client.search_runs, experiment_ids=experiments,
                                filter_string=f"tags.`{RECEIPT_EXPORT}` = '{export_sha}'"))
    if not matches:
        matches = list(search_pages(client.search_runs, experiment_ids=experiments,
                                    filter_string=f"tags.`{LEGACY_EXPORT}` = '{export_sha}'"))
    rejected = [run.info.run_id for run in matches if run.info.status in {"FAILED", "KILLED"}]
    eligible = [run for run in matches if run.info.run_id not in rejected]
    if len(eligible) == 1:
        return eligible[0], [], rejected
    finished = [run for run in eligible if run.info.status == "FINISHED"]
    if len(finished) == 1:
        return finished[0], [], rejected
    return None, [run.info.run_id for run in eligible], rejected


def unlinked_run(client, experiments, score_set, export_sha, npz_sha, collision, *, model=None,
                 binding=None):
    from mlflow.exceptions import MlflowException

    if npz_sha and experiments:
        query = (
            "tags.`tensor64.unlinked` = '1' AND "
            f"tags.`tensor64.score.{score_set}.npz_sha256` = '{npz_sha}' AND "
            f"tags.`tensor64.ckpt_sha256` = '{export_sha or ''}' AND "
            "attributes.status = 'FINISHED'"
        )
        if collision:
            query += f" AND tags.`tensor64.score_collision_with` = '{collision}'"
        prior = client.search_runs(experiments, query, max_results=1)
        if prior:
            return prior[0].info.run_id, False

    experiment = client.get_experiment_by_name(UNLINKED_EXPERIMENT)
    if experiment is None:
        try:
            experiment_id = client.create_experiment(UNLINKED_EXPERIMENT)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            experiment = client.get_experiment_by_name(UNLINKED_EXPERIMENT)
            if experiment is None:
                raise
            experiment_id = experiment.experiment_id
    else:
        experiment_id = experiment.experiment_id
    digest = (export_sha or "nosha")[:12]
    name = f"{score_set}-{digest}"
    if model:
        repo, _, rev = model.strip().partition("@")
        label = repo.rsplit("/", 1)[-1][:120]
        if label:
            name = f"{label} · {score_set} · {rev[:12] or digest}"
    run = client.create_run(
        experiment_id,
        run_name=name,
        tags={"tensor64.unlinked": "1", "tensor64.ckpt_sha256": export_sha or "",
              "tensor64.role": "analysis", **(binding or {})},
    )
    return run.info.run_id, True


def training_receipt(run, export_sha):
    tags = run.data.tags
    if (run.info.status != "FINISHED" or run.info.lifecycle_stage != "active"
            or not export_sha or tags.get(RECEIPT_EXPORT) != export_sha
            or int(tags.get("tensor64.receipt_step", 0)) <= 0):
        raise ValueError("Expected an active, finished training run with the exact checkpoint receipt")


def bound_score(client, args, export_sha, tags, artifacts):
    """Reserve a score set on a checkpoint or a standalone evaluation run."""
    prefix = f"tensor64.score.{args.score_set}"
    work_tag = f"{prefix}.work_id"
    expected_tag = f"{prefix}.expected_artifacts"
    if args.training_run_id:
        run = client.get_run(args.training_run_id)
        training_receipt(run, export_sha)
    else:
        exp = client.get_experiment_by_name(UNLINKED_EXPERIMENT)
        runs = client.search_runs([exp.experiment_id], f"tags.`{work_tag}` = '{args.work_id}'",
                                  max_results=2) if exp else []
        if len(runs) > 1:
            raise ValueError(f"Multiple runs for {args.work_id}. Resolve the binding before replay.")
        run = runs[0] if runs else None
    if run is None or work_tag not in run.data.tags:
        if not args.begin:
            raise ValueError(f"No reserved run for {args.work_id}. Use --begin before evaluation.")
        expected = sorted(set(args.expect))
        binding = {work_tag: args.work_id, expected_tag: json.dumps(expected),
                   f"{prefix}.status": "pending", f"{prefix}.model": tags["model"],
                   f"{prefix}.slurm_job_id": os.environ.get("SLURM_JOB_ID") or "none"}
        if run is None:
            rid, _ = unlinked_run(client, [], args.score_set, export_sha, None, None,
                                  model=tags["model"], binding=binding)
        else:
            from mlflow.entities import RunTag

            if (f"{prefix}.status" in run.data.tags or f"tensor64.scored.{args.score_set}" in run.data.tags
                    or any(k.startswith(f"score.{args.score_set}.") for k in run.data.metrics)):
                raise ValueError("This checkpoint already has results for the requested score set")
            rid = run.info.run_id
            binding[f"{prefix}.reserved_at_ms"] = str(time.time_ns() // 1_000_000)
            binding[f"{prefix}.export_sha256"] = export_sha
            client.log_batch(rid, tags=[RunTag(k, v) for k, v in binding.items()], synchronous=True)
        return client.get_run(rid)
    held = run.data.tags
    export_tag = f"{prefix}.export_sha256" if args.training_run_id else "tensor64.ckpt_sha256"
    if (held[work_tag] != args.work_id or held.get(export_tag) != export_sha
            or held.get(f"{prefix}.model") != tags["model"]):
        raise ValueError(f"Work, model or export digest differs for {args.work_id}")
    expected = json.loads(held[expected_tag])
    if args.begin and expected != sorted(set(args.expect)):
        raise ValueError(f"Expected artifacts differ for {args.work_id}")
    if args.check:
        if run.info.status != "FINISHED" or held.get(f"{prefix}.status") != "complete":
            raise PublicationError(f"Work {args.work_id} / {run.info.run_id} is incomplete. "
                                   "Replay completed model outputs, or inspect the canceled/failed job.")
        paths = [f"score/{args.score_set}/{name}" for name in expected]
        sizes = json.loads(held.get(f"{prefix}.artifact_sizes", "{}"))
        if (not isinstance(sizes, dict) or sorted(sizes) != sorted(paths)
                or any(type(size) is not int or size < 0 for size in sizes.values())):
            raise PublicationError("The reserved artifact list does not match the published sizes")
        digests = json.loads(held.get(f"{prefix}.artifact_sha256", "{}"))
        if not isinstance(digests, dict) or not digests:
            raise PublicationError("Missing artifact digests. Check the saved original score outputs.")
        verify(client, run.info.run_id, paths, sizes=sizes, digests=digests)
        if f"{prefix}.check_by_unix" in held:
            client.set_tag(run.info.run_id, f"{prefix}.checked_unix", str(int(time.time())))
    elif not args.begin and expected != sorted(Path(path).name for path in artifacts):
        raise ValueError(f"Expected score artifacts for {args.work_id}: {', '.join(expected)}")
    return run


def log_score(client, score_set, export_sha, npz_sha, metrics, tags, meta, artifacts, *, bound=None):
    from mlflow.entities import Metric, RunTag

    prefix = f"tensor64.score.{score_set}"
    sources = {f"score/{score_set}/{Path(a).name}": a for a in artifacts}
    if len(sources) != len(artifacts):
        raise ValueError("Score artifact names must be unique")
    sizes = {name: Path(a).stat().st_size for name, a in sources.items()}
    digests = {name: file_digest(a) for name, a in sources.items()}
    experiments = [] if bound else [experiment.experiment_id for experiment in search_pages(client.search_experiments)]
    run, ambiguous, rejected = select_run(client, experiments, export_sha)
    if bound and RECEIPT_EXPORT in bound.data.tags:
        run = bound
    if run and f"{prefix}.work_id" in run.data.tags:
        # A native scorer using the existing --ckpt/--set entry can consume a
        # reservation only when the export resolves to this exact receipt.
        training_receipt(run, export_sha)
        held = run.data.tags
        if (held.get(f"{prefix}.export_sha256") != export_sha
                or tags.get("model", held[f"{prefix}.model"]) != held[f"{prefix}.model"]
                or sorted(Path(a).name for a in artifacts) != json.loads(held[f"{prefix}.expected_artifacts"])):
            raise ValueError("Score publication does not match the checkpoint reservation")
        if any(run.data.metrics.get(f"score.{score_set}.{k}", v) != v for k, v in metrics.items()):
            raise ValueError("Score metrics differ from the previous publication")
        bound = run
    collision = None
    if run and npz_sha:
        held = (run.data.tags.get(f"{prefix}.npz_sha256") or
                run.data.tags.get(f"tensor64.{score_set}.npz_sha256"))
        if held and held != npz_sha:
            if bound:
                raise ValueError("NPZ digest differs from the reserved checkpoint score")
            collision, run = run.info.run_id, None

    if run:
        run_id, created = run.info.run_id, False
    elif bound:
        run_id, created = bound.info.run_id, True
    else:
        run_id, created = unlinked_run(client, experiments, score_set, export_sha, npz_sha, collision,
                                       model=tags.get("model"))

    held = (run or bound or client.get_run(run_id)).data.tags
    digest_tag = f"{prefix}.artifact_sha256"
    if digest_tag in held and digests != json.loads(held[digest_tag]):
        raise PublicationError(f"Artifact content differs from the original score for {run_id}")
    if bound and f"{prefix}.checked_unix" in held:
        # A completed check is durable. A retry must not reopen it or replace its files.
        if digest_tag not in held or sizes != json.loads(held[f"{prefix}.artifact_sizes"]):
            raise PublicationError("Checked publication has missing digests or different sizes")
        verify(client, run_id, sizes, sizes=sizes, digests=digests)
        return run_id, run is not None

    try:
        client.set_tag(run_id, f"{prefix}.status", "incomplete")
        if sources:
            # Bind the first attempt before any transfer. A retry may supply a
            # missing file but must never replace a conflicting one.
            if digest_tag not in held:
                client.set_tag(run_id, digest_tag, json.dumps(digests, sort_keys=True))
            remote = client.tracking_uri.startswith(("http://", "https://"))
            existing = verify(client, run_id, sources, sizes=sizes, digests=digests,
                              allow_missing=True) if remote else set()
            pending = {name: sha for name, sha in digests.items() if name not in existing}
            staged = local_matches(client, run_id, pending) if pending else set()
            for name in pending:
                if name not in staged:
                    client.log_artifact(run_id, sources[name], f"score/{score_set}")
            publish(client, run_id, list(sources), sizes=sizes, digests=digests, existing=existing)
        score_tags = {}
        if ambiguous:
            score_tags["tensor64.link_ambiguous"] = " ".join(ambiguous)[:5000]
            print(f"score_log: AMBIGUOUS link, not attached to any of {ambiguous}", file=sys.stderr)
        if rejected:
            score_tags["tensor64.link_rejected_failed"] = " ".join(rejected)[:5000]
        if collision:
            score_tags["tensor64.score_collision_with"] = collision
            print(f"score_log: {score_set} already holds another export on {collision}; "
                  "using a separate run", file=sys.stderr)
        if npz_sha:
            score_tags[f"{prefix}.npz_sha256"] = npz_sha
        for tag, key in (("panel_sha256", "set_sha256"), ("scorer_sha256", "scorer"),
                         ("model_py_sha256", "model_py"), ("ckpt_sha256", "ckpt_sha256")):
            if meta.get(key):
                score_tags[f"{prefix}.{tag}"] = meta[key]
        if run and bound:
            # Keep model, scheduler and precision annotations local to this score.
            score_tags.update({k if k.startswith(prefix + ".") else f"{prefix}.{k}": v
                               for k, v in tags.items()})
        else:
            score_tags.update(tags)
        for field in ("status", "work_id", "expected_artifacts", "artifact_sizes", "artifact_sha256", "model",
                      "reserved_at_ms", "export_sha256", "check_by_unix", "checked_unix",
                      "dispatch_host", "eval_job_id", "check_job_id"):
            score_tags.pop(f"{prefix}.{field}", None)
        score_tags[f"{prefix}.slurm_job_id"] = os.environ.get("SLURM_JOB_ID") or "none"
        step = int(run.data.tags.get("tensor64.receipt_step", 0)) if run else 0
        timestamp = (int(bound.data.tags.get(f"{prefix}.reserved_at_ms", bound.info.start_time))
                     if bound else time.time_ns() // 1_000_000)
        points = [Metric(f"score.{score_set}.{key}", value, timestamp, step)
                  for key, value in metrics.items()]
        client.log_batch(run_id, metrics=points,
                         tags=[RunTag(key, value) for key, value in score_tags.items()],
                         synchronous=True)
        if bound:
            client.set_tag(run_id, f"{prefix}.artifact_sizes", json.dumps(sizes, sort_keys=True))
        client.set_tag(run_id, f"tensor64.scored.{score_set}", "1")
        client.set_tag(run_id, f"{prefix}.status", "complete")
        if created:
            client.set_terminated(run_id, status="FINISHED")
    except BaseException:
        if created:
            with suppress(Exception):
                client.set_terminated(run_id, status="FAILED")
        raise

    if export_sha and metrics:
        client.set_tag(run_id, f"tensor64.score_done_export.{export_sha}", "1")
    return run_id, run is not None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True, dest="score_set")
    parser.add_argument("--ckpt", help="export file to hash with zhash")
    parser.add_argument("--export-sha", help="export digest, takes precedence over --ckpt")
    parser.add_argument("--npz", help="saved document score arrays to summarize and upload")
    parser.add_argument("--metric", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--artifact", action="append", default=[], metavar="FILE")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--begin", action="store_true", help="Reserve the model's run before scoring")
    mode.add_argument("--check", action="store_true", help="Check reserved work after job exit")
    parser.add_argument("--work-id", help="Stable ID for one model/protocol evaluation")
    parser.add_argument("--training-run-id", help="Reserve this score on the finished training receipt")
    parser.add_argument("--expect", action="append", default=[], metavar="BASENAME")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.score_set) or args.score_set in {".", ".."}:
        parser.error("--set must be a score name using letters, digits, dots, underscores or hyphens")
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        parser.error("set MLFLOW_TRACKING_URI to the intended tracking store")

    try:
        export_sha = digest(args.export_sha) if args.export_sha else None
        if export_sha is None and args.ckpt:
            export_sha = file_digest(args.ckpt)
        metrics = assignments(args.metric, float)
        tags = assignments(args.tag, str)
        if args.work_id:
            if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", args.work_id) or not export_sha or not tags.get("model"):
                raise ValueError("--work-id requires a stable ID, model tag and checkpoint digest")
        if args.training_run_id is not None and (
                not args.work_id or not re.fullmatch(r"[a-f0-9]{32}", args.training_run_id)):
            raise ValueError("--training-run-id requires an MLflow run ID and --work-id")
        if (args.begin or args.check) and not args.work_id:
            raise ValueError("--begin and --check require --work-id")
        if args.begin and (not args.expect or any(not re.fullmatch(r"[\w][\w.-]*", p) for p in args.expect)):
            raise ValueError("--begin requires --expect for every run artifact basename")
        if args.expect and not args.begin:
            raise ValueError("--expect is only used with --begin")
        meta = {}
        artifacts = args.artifact
        if args.npz:
            derived, meta = read_npz(args.npz)
            metrics.update(derived)
            npz_sha = file_digest(args.npz)
            artifacts = [args.npz, *artifacts]
        else:
            supplied_npz = tags.get(f"tensor64.{args.score_set}.npz_sha256")
            npz_sha = digest(supplied_npz) if supplied_npz else None
        if meta.get("ckpt_sha256") and export_sha and meta["ckpt_sha256"] != export_sha:
            raise ValueError("npz was scored on a different checkpoint; nothing logged")
    except (ValueError, OSError, KeyError, TypeError, ZeroDivisionError, BadZipFile, PublicationError,
            subprocess.CalledProcessError) as exc:
        print(f"score_log: {exc}", file=sys.stderr)
        return 1

    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    try:
        # Serialize lookup and writes on this host, as in the original scorer.
        with (Path(tempfile.gettempdir()) / "score_log.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            client = MlflowClient(tracking_uri=uri)
            bound = bound_score(client, args, export_sha, tags, artifacts) if args.work_id else None
            if args.begin or args.check:
                print(bound.info.run_id)
                return 0
            run_id, linked = log_score(client, args.score_set, export_sha, npz_sha, metrics, tags, meta,
                                       artifacts, bound=bound)
    except PublicationError as exc:
        print(f"score_log: {exc}. Reuse the saved score inputs.", file=sys.stderr)
        return 3
    except MlflowException as exc:
        print(f"score_log: MLflow logging failed ({exc.error_code}); replay using the saved results",
              file=sys.stderr)
        return 3
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"score_log: {exc}", file=sys.stderr)
        return 3
    print(f"score_log: {args.score_set} -> run {run_id} ({'linked' if linked else 'UNLINKED'}) {metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
