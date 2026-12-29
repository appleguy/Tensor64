"""Publish saved paired training reports from the artifact host, without a new run."""
import argparse
import json
from pathlib import Path


def metric_key(name):
    """Match the MLflow spelling used for 1145 without changing report labels."""
    return name.replace("+", "_plus_")


def collect_metrics(points):
    expected = {}
    for point, value in points:
        if point in expected:
            raise ValueError(f"Duplicate metric at {point}")
        expected[point] = value
    return expected


def scalars(obj, prefix):
    for key, value in obj.items():
        name = f"{prefix}.{key}"
        if isinstance(value, dict):
            yield from scalars(value, name)
        elif isinstance(value, (int, float)):
            yield metric_key(name), float(value)


def measurements(report):
    for arm, rows in report.items():
        if not isinstance(rows, list) or not rows or "held" not in rows[-1]:
            continue
        for row in rows:
            step = row["step"]
            if row["arm"] != arm:
                raise ValueError("Mismatched arm")
            for key, value in scalars(row, arm):
                yield (key.replace(".held.", ".held").replace(".by_domain.", ".domain."), step), value
        frozen = report.get("frozen", {}).get(arm)
        if frozen:
            context = frozen["native"]["context"]
            if frozen["native"]["ce"] != rows[-1]["held"][str(context)]["ce"]:
                raise ValueError("Frozen read differs from the saved endpoint")
            for key, value in scalars(frozen, f"{arm}.frozen{context}"):
                yield (key, step), value


def association_metrics(report):
    for arm, result in report["arms"].items():
        for form, values in result["summary"].items():
            for key, value in values.items():
                number = len(value) if isinstance(value, list) else float(value)
                yield (metric_key(f"association.{arm}.{form}.{key}"), report["step"]), number


def publish(client, run_id, job, root, end_ms, write, association_fd=None):
    from mlflow.entities import Metric
    run = client.get_run(run_id)
    if run.data.tags.get("tensor64.slurm_job_id") != job or run.info.status not in ("RUNNING", "FINISHED"):
        raise ValueError("Unexpected job or run status")
    dest = Path(run.info.artifact_uri)
    if not dest.is_absolute():
        raise ValueError("Run this on the local artifact host")
    if association_fd is None:
        files = [root / "result.json", root / "metrics.jsonl"]
        report = json.loads(files[0].read_bytes())
        expected = collect_metrics(measurements(report))
        source_bytes = {p.name: p.read_bytes() for p in files}
    else:
        import subprocess
        with open(association_fd, "rb") as stream:
            raw = stream.read()
        report = json.loads(raw)
        digest = subprocess.check_output(["zhash", str(dest / "result.json")]).decode().split()[0]
        if str(report["job"]) != job or digest != report["source_result"]:
            raise ValueError("Association does not belong to this training run")
        expected = collect_metrics(association_metrics(report))
        source_bytes = {"association.json": raw}
    if not expected:
        raise ValueError("Missing paired metrics")
    todo = []
    histories = {}
    for (key, step), value in expected.items():
        if key in run.data.metrics and key not in histories:
            points = client.get_metric_history(run_id, key)
            histories[key] = {m.step: m.value for m in points}
            if len(histories[key]) != len(points):
                raise ValueError(f"Duplicate steps already present for {key}")
        seen = histories.get(key, {})
        if step not in seen:
            todo.append(Metric(key, value, end_ms, step))
        elif seen[step] != value:
            raise ValueError(f"Conflicting measurement at {key} step {step}")
    missing = []
    for name, data in source_bytes.items():
        target = dest / name
        if not target.exists():
            missing.append(name)
        elif data != target.read_bytes():
            raise ValueError(f"Different existing artifact {target.name}")
    print(len(expected), "points,", len(todo), "new,", len(missing), "new artifacts")
    if not write:
        return
    for name in missing:
        if association_fd is None:
            client.log_artifact(run_id, str(root / name))
        else:
            client.log_text(run_id, source_bytes[name].decode(), name)
    for start in range(0, len(todo), 500):
        client.log_batch(run_id, metrics=todo[start:start + 500], synchronous=True)
    latest = client.get_run(run_id).data.metrics
    sizes = {a.path: a.file_size for a in client.list_artifacts(run_id)}
    if not all(sizes.get(k) == len(v) and (dest / k).read_bytes() == v for k, v in source_bytes.items()):
        raise RuntimeError("Incomplete artifact publication")
    if not all(k in latest for k, _ in expected):
        raise RuntimeError("Incomplete metric publication")
    if run.info.status == "RUNNING" and association_fd is None:
        client.set_terminated(run_id, status="FINISHED", end_time=end_ms)
    print(client.get_run(run_id).info.status, len(latest), "series", sizes)


if __name__ == "__main__":
    from mlflow import MlflowClient
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("job")
    parser.add_argument("root", type=Path)
    parser.add_argument("end_ms", type=int, help="Slurm completion time in epoch milliseconds")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--association-fd", type=int, help="Add a saved score to the parent run")
    publish(MlflowClient(), **vars(parser.parse_args()))
