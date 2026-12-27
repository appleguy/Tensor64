"""Reserve score runs and wire terminal verification before dispatch."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from . import score_log


def reserve(plan):
    if not isinstance(plan, list) or not plan:
        raise ValueError("Expected a nonempty JSON array of score reservations")
    entries = []
    seen = set()
    linked = set()
    for item in plan:
        name, work, model = (item[key] for key in ("set", "work_id", "model"))
        expected = item["artifacts"]
        if (not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}
                or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", work)
                or not model or not isinstance(expected, list) or not expected
                or any(not re.fullmatch(r"[\w][\w.-]*", p) for p in expected)
                or (name, work) in seen):
            raise ValueError("Expected distinct work IDs, model tags and artifact basenames")
        seen.add((name, work))
        common = ["--set", name, "--work-id", work, "--tag", f"model={model}",
                  "--export-sha", score_log.digest(item["export_sha"])]
        if "training_run_id" in item:
            rid = item["training_run_id"]
            if (not isinstance(rid, str) or not re.fullmatch(r"[a-f0-9]{32}", rid)
                    or (rid, name) in linked):
                raise ValueError("Expected a distinct training run and score set")
            linked.add((rid, name))
            common.extend(["--training-run-id", rid])
        flags = [part for path in expected for part in ("--expect", path)]
        entries.append((name, common, flags, item.get("training_run_id")))
    reservations = []
    for name, common, flags, training_id in entries:
        command = [sys.executable, "-B", "-m", "training.score_log", "--begin", *common, *flags]
        run_id = subprocess.check_output(command, text=True).strip()
        if not re.fullmatch(r"[a-f0-9]{32}", run_id):
            raise RuntimeError("Reservation did not return one MLflow run ID")
        if training_id is not None and training_id != run_id:
            raise RuntimeError("Reservation returned a different training run")
        reservations.append((name, run_id, common))
    return reservations


def job_id(command, env=None):
    result = subprocess.check_output(command, env=env, text=True).strip()
    job, _, _ = result.partition(";")
    if not job.isdecimal():
        raise RuntimeError(f"Expected a Slurm job ID, got {result!r}")
    return job


def dispatch(client, reservations, check_by, *, command=(), checker=None, partition=None):
    linked = set()
    for name, run_id, _ in reservations:
        run = client.get_run(run_id)
        prefix = f"tensor64.score.{name}"
        export = run.data.tags.get(f"{prefix}.export_sha256")
        if export:
            score_log.training_receipt(run, export)
            linked.add((name, run_id))
        done = run.data.tags.get(f"{prefix}.status") != "pending" if export else run.info.status == "FINISHED"
        if done or f"{prefix}.check_by_unix" in run.data.tags:
            raise ValueError(f"Run {run_id} is already bound. Inspect its existing dispatch before retrying.")
    # An independent observer can flag overdue work even if its checker never starts.
    for name, run_id, _ in reservations:
        client.set_tag(run_id, f"tensor64.score.{name}.check_by_unix", str(check_by))
        client.set_tag(run_id, f"tensor64.score.{name}.dispatch_host", os.uname().nodename)
    if not command:
        return {"runs": [run_id for _, run_id, _ in reservations]}

    job = job_id(["sbatch", "--parsable", "--hold", *command])
    checks = {}
    # A shared submitter can be symlinked into a newer publisher package.
    env = dict(os.environ, PYTHON=sys.executable, T64_PKG=str(Path(__file__).absolute().parents[1]))
    try:
        for name, run_id, common in reservations:
            prefix = f"tensor64.score.{name}"
            client.set_tag(run_id, f"{prefix}.eval_job_id", job)
            check = job_id(["sbatch", "--parsable", "--partition", partition, "--cpus-per-task=1",
                            "--time=5", "--job-name=score-check", "--comment=t64-mlflow:Tensor64-scores",
                            f"--dependency=afterany:{job}",
                            str(checker), *common], env)
            checks[f"{run_id}:{name}" if (name, run_id) in linked else run_id] = check
            client.set_tag(run_id, f"{prefix}.check_job_id", check)
        subprocess.run(["scontrol", "release", job], check=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
        print(f"Evaluation {job} did not complete the submission handoff. Inspect hold and checker IDs {checks}.",
              file=sys.stderr)
        raise
    return {"eval_job": job, "checks": checks}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--check-by", required=True, type=int, help="Publication check deadline, Unix seconds")
    parser.add_argument("--reserve-only", action="store_true", help="Use the existing off-Slurm runner")
    parser.add_argument("--checker", type=Path)
    parser.add_argument("--check-partition")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="After --, normal sbatch arguments and script")
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if args.check_by <= time.time():
        parser.error("--check-by must be in the future")
    if args.reserve_only:
        if command or args.checker or args.check_partition:
            parser.error("--reserve-only takes no Slurm options")
    elif (not command or not args.checker or not args.checker.is_file() or not args.check_partition
          or any(arg in {"-H", "--hold", "--test-only", "--parsable"} for arg in command)):
        parser.error("Provide --checker, --check-partition and the unheld eval sbatch arguments")
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    reservations = reserve(json.loads(args.plan.read_text()))
    print(json.dumps(dispatch(client, reservations, args.check_by, command=command,
                              checker=args.checker.resolve() if args.checker else None,
                              partition=args.check_partition)))


if __name__ == "__main__":
    main()
