"""Publish selected artifacts for existing MLflow experiments on separate local disks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
from urllib.parse import unquote, urlsplit


class PublicationError(RuntimeError):
    pass


def _digest(output):
    value = output.partition(b" ")[0].strip()
    if not re.fullmatch(rb"[0-9a-f]{64}", value):
        raise PublicationError("zhash returned no valid artifact digest")
    return value.decode("ascii")


def file_digest(path):
    # The Linux workers and Studio all support stdin, which always reads the bytes.
    with Path(path).open("rb") as source:
        return _digest(subprocess.check_output(["zhash", "-"], stdin=source))


def _server_digest(creds, run_id, name):
    # A file: URI may refer to two different disks. Stream the tracking server's
    # actual bytes, without MLflow's local artifact repository or a second file.
    from mlflow.utils.rest_utils import http_request

    with http_request(creds, "/get-artifact", "GET", params={"run_uuid": run_id, "path": name},
                      stream=True, timeout=30, max_retries=1) as response:
        if response.status_code != 200:
            raise PublicationError(f"Cannot read {run_id}/{name} (HTTP {response.status_code})")
        with subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            with proc.stdin:
                proc.stdin.writelines(response.iter_content(chunk_size=1024 * 1024))
            output = proc.stdout.read()
            if proc.wait():
                raise PublicationError(f"Cannot hash {run_id}/{name}")
            return _digest(output)


def local_matches(client, run_id, digests):
    """Protect existing writer-side files, including an interrupted split-store upload."""
    uri = urlsplit(client.get_run(run_id).info.artifact_uri)
    if uri.scheme not in ("", "file") or uri.netloc not in ("", "localhost"):
        return set()
    root = Path(unquote(uri.path) if uri.scheme else uri.path)
    present = set()
    for name, expected in digests.items():
        item = root / name
        if item.exists():
            if not item.is_file() or file_digest(item) != expected:
                raise PublicationError(f"Existing artifact content differs for {run_id}/{name}")
            present.add(name)
    return present


def verify(client, run_id, paths, *, sizes=None, digests=None, allow_missing=False):
    """Check the tracking service's artifact view, independently of the writer disk."""
    from mlflow.utils.credentials import get_default_host_creds
    from mlflow.utils.rest_utils import http_request_safe

    paths = set(map(str, paths))
    if digests is not None and (not isinstance(digests, dict) or paths != digests.keys()):
        raise PublicationError(f"Artifact digest list does not match the expected files for {run_id}")
    uri = client.tracking_uri
    if urlsplit(uri).scheme not in {"http", "https"}:
        if digests is None:
            return set()
        present = local_matches(client, run_id, digests)
        if not allow_missing and present != paths:
            raise PublicationError(f"Missing local artifacts for {run_id}: {sorted(paths - present)}")
        return present
    creds = get_default_host_creds(uri)
    present = set()
    parents = {}
    for name in paths:
        parent = Path(name).parent.as_posix()
        parents.setdefault("" if parent == "." else parent, set()).add(str(name))
    for parent, expected in parents.items():
        params = {"run_id": run_id, "path": parent}
        while expected:
            response = http_request_safe(creds,
                                         "/api/2.0/mlflow/artifacts/list", "GET",
                                         params=params, timeout=15, max_retries=1).json()
            for item in response.get("files", []):
                name = item["path"]
                if name not in expected:
                    continue
                size = (sizes or {}).get(name)
                if size is not None and (item["is_dir"] or item.get("file_size") != size):
                    raise PublicationError(f"Artifact size differs for {run_id}/{name}")
                if digests is not None and _server_digest(creds, run_id, name) != digests[name]:
                    raise PublicationError(f"Tracking service artifact content differs for {run_id}/{name}")
                expected.remove(name)
                present.add(name)
            token = response.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        if expected and not allow_missing:
            raise PublicationError(f"Tracking service is missing expected artifacts or sizes for {run_id}: "
                                   + ", ".join(sorted(expected)))
    return present


def publish(client, run_id, paths, *, replay=False, sizes=None, digests=None, existing=()):
    _transfer(client, run_id, [p for p in paths if p not in existing],
              replay=replay, protect=digests is not None)
    if paths:
        verify(client, run_id, paths, sizes=sizes, digests=digests)


def _transfer(client, run_id, paths, *, replay=False, protect=False):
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
        if rel.parts[0] == "score" and not protect:
            raise PublicationError("Replay score files with the original training.score_log command")
        if not item.exists():
            raise PublicationError(f"Missing saved artifact {rel} for run {run_id}")
        names.append(os.fsencode(rel) + b"\0")
    try:
        # Scores are immutable even if another writer wins the race after preflight.
        extra = ["--ignore-existing"] if protect else []
        subprocess.run(["rsync", "-rtu", *extra, "--mkpath", "--protect-args", "--from0",
                        "--files-from=-", "--", f"{folder}/", f"{host}:{local}/"],
                       input=b"".join(names), check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        if protect:
            raise PublicationError(f"Score transfer failed for {run_id}. Replay the original "
                                   "training.score_log command with the saved outputs.") from exc
        raise PublicationError(f"Artifact publication failed for {run_id}. Replay saved artifacts "
                               f"with python -m training.artifact_publish {run_id} "
                               + shlex.join(list(map(str, paths)))) from exc


def _score_files(client, run_id, paths, *, verify_only):
    """Recover individual score files without adopting a new digest or changing run state."""
    tags = client.get_run(run_id).data.tags
    digests = {}
    for name in paths:
        parts = Path(name).parts
        if len(parts) != 3 or ".." in parts:
            raise PublicationError("Specify score/<set>/<file> or replay the original training.score_log command")
        try:
            bound = json.loads(tags[f"tensor64.score.{parts[1]}.artifact_sha256"])
            digest = bound[name]
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError
        except (KeyError, ValueError, TypeError) as exc:
            raise PublicationError(f"No valid original artifact digest for {run_id}/{name}") from exc
        digests[name] = digest
    if urlsplit(client.tracking_uri).scheme not in {"http", "https"}:
        raise PublicationError("Score recovery requires HTTP(S) tracking for independent readback")
    existing = verify(client, run_id, paths, digests=digests, allow_missing=not verify_only)
    if verify_only:
        return
    staged = local_matches(client, run_id, digests)
    missing = digests.keys() - existing
    if missing:
        if not missing.issubset(staged):
            raise PublicationError(f"Missing saved score files for {run_id}. Replay training.score_log.")
        publish(client, run_id, paths, replay=True, digests=digests, existing=existing)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_id")
    cli.add_argument("paths", nargs="+", help="Run-relative files or directories")
    cli.add_argument("--verify-only", action="store_true",
                     help="Check visibility and score digests without transferring files")
    args = cli.parse_args()
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    scores, other = [], []
    for name in args.paths:
        rel = Path(name)
        if rel.parts[:1] == ("score",):
            scores.append(rel.as_posix())
        else:
            other.append(name)
    if scores:
        _score_files(client, args.run_id, scores, verify_only=args.verify_only)
    if not other:
        return
    if args.verify_only:
        if urlsplit(client.tracking_uri).scheme not in {"http", "https"}:
            cli.error("--verify-only requires an HTTP(S) tracking service")
        verify(client, args.run_id, other)
    else:
        publish(client, args.run_id, other, replay=True)


if __name__ == "__main__":
    main()
