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


def verify(client, run_id, paths, *, sizes=None):
    """Check the tracking service's artifact view, independently of the writer disk."""
    from mlflow.utils.credentials import get_default_host_creds
    from mlflow.utils.rest_utils import http_request_safe

    uri = client.tracking_uri
    if urlsplit(uri).scheme not in {"http", "https"}:
        return
    parents = {}
    for name in paths:
        parent = Path(name).parent.as_posix()
        parents.setdefault("" if parent == "." else parent, set()).add(str(name))
    for parent, expected in parents.items():
        params = {"run_id": run_id, "path": parent}
        while expected:
            response = http_request_safe(get_default_host_creds(uri),
                                         "/api/2.0/mlflow/artifacts/list", "GET",
                                         params=params, timeout=15, max_retries=1).json()
            for item in response.get("files", []):
                name = item["path"]
                size = (sizes or {}).get(name)
                if size is None or (not item["is_dir"] and item.get("file_size") == size):
                    expected.discard(name)
            token = response.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        if expected:
            raise PublicationError(f"Tracking service is missing expected artifacts or sizes for {run_id}: "
                                   + ", ".join(sorted(expected)))


def publish(client, run_id, paths, *, replay=False, sizes=None):
    _transfer(client, run_id, paths, replay=replay)
    if paths:
        verify(client, run_id, paths, sizes=sizes)


def _transfer(client, run_id, paths, *, replay=False):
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
    cli.add_argument("--verify-only", action="store_true", help="Check visibility without transferring files")
    args = cli.parse_args()
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    if args.verify_only:
        if urlsplit(client.tracking_uri).scheme not in {"http", "https"}:
            cli.error("--verify-only requires an HTTP(S) tracking service")
        verify(client, args.run_id, args.paths)
    else:
        publish(client, args.run_id, args.paths, replay=True)


if __name__ == "__main__":
    main()
