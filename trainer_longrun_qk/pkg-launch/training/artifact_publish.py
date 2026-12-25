"""Publish selected artifacts for existing MLflow experiments on separate local disks."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import socket
import subprocess
from urllib.parse import unquote, urlsplit


class PublicationError(RuntimeError):
    pass


def publish(client, run_id, paths, *, replay=False):
    """Native MLflow handles shared/proxied stores. Only configured clients need rsync."""
    host = os.environ.get("T64_MLFLOW_ARTIFACT_HOST")
    root = os.environ.get("T64_MLFLOW_ARTIFACT_ROOT")
    if not paths:
        return
    if os.environ.get("T64_MLFLOW_OFFLINE") == "1" or not (host or root):
        if replay:
            raise PublicationError("Replay needs an online client with artifact host and root configured")
        return
    if not host or not root or not Path(root).is_absolute():
        raise PublicationError("Set both T64_MLFLOW_ARTIFACT_HOST and absolute T64_MLFLOW_ARTIFACT_ROOT")
    if host.split(".")[0].lower() == socket.gethostname().split(".")[0].lower():
        return
    uri = urlsplit(client.get_run(run_id).info.artifact_uri)
    if uri.scheme not in ("", "file") or uri.netloc not in ("", "localhost"):
        return
    local = Path(unquote(uri.path) if uri.scheme else uri.path)
    folder = local.resolve()
    if (not local.is_absolute() or not folder.is_relative_to(Path(root).resolve())
            or run_id not in folder.relative_to(Path(root).resolve()).parts):
        raise PublicationError(f"Run {run_id} has no local artifact directory under the configured root")
    names = []
    for name in paths:
        rel = Path(name)
        item = folder / rel
        if rel.is_absolute() or ".." in rel.parts or not rel.parts or item.resolve() != item:
            raise PublicationError(f"Expected a run-relative artifact path for {run_id}")
        if not item.exists():
            raise PublicationError(f"Missing saved artifact {rel} for run {run_id}")
        names.append(os.fsencode(rel) + b"\0")
    try:
        # --update preserves newer server files. Never delete or mirror unrelated stages.
        subprocess.run(["rsync", "-rtu", "--mkpath", "--protect-args", "--from0",
                        "--files-from=-", "--", f"{folder}/", f"{host}:{local}/"],
                       input=b"".join(names), check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PublicationError(f"Artifact publication failed for {run_id}. Replay saved artifacts "
                               f"with python -m training.artifact_publish {run_id} "
                               + shlex.join(list(map(str, paths)))) from exc


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_id")
    cli.add_argument("paths", nargs="+", help="Run-relative files or directories")
    args = cli.parse_args()
    from .mlflow_hook import _import
    client = _import().tracking.MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    publish(client, args.run_id, args.paths, replay=True)


if __name__ == "__main__":
    main()
