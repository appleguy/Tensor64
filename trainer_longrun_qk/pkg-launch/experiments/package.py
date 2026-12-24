"""Assemble a deterministic N1 deploy tar from a verified release and clean Git inputs."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile

from experiments.control_reference import CONTROL_FILE, CONTROL_SHA
from experiments.qualify import BASELINES
from n1stack.release import ARMS, no_links, read_file, reject_constant, strict_object
from n1stack.release import verify as verify_release
from n1stack.study import resolve
from training.identity import run_id_of

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path("evidence/benchmarks/79/tile1-micro16.jsonl")
ROOT_FILES = {"study.toml", "compass.toml", "screens.toml", "long.toml", "pyproject.toml",
              "uv.lock", ".python-version", "Makefile", "requirements-mcore-linux.txt"}
DIRECTORIES = {"n1stack": ".py", "n1data": ".py", "training": ".py", "experiments": ".py", "workflow": ".smk"}
_SCOPE = tuple(sorted(ROOT_FILES | set(DIRECTORIES)))
_PRIVATE_NAME = re.compile(r"credential|password|secret|private_key", re.IGNORECASE)
_CREDENTIAL = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|https?://[^\s/\"'@]+:[^\s/\"'@]+@",
                         re.IGNORECASE)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(body):
    return hashlib.sha256(body).hexdigest()


def _json(body):
    return json.loads(body, object_pairs_hook=strict_object, parse_constant=reject_constant)


def _admitted(name):
    path = PurePosixPath(name)
    if name in ROOT_FILES:
        return True
    if len(path.parts) != 2 or path.parts[0] not in DIRECTORIES:
        return False
    return (path.suffix == DIRECTORIES[path.parts[0]]
            and not (path.parts[0] == "experiments"
                     and (path.stem.startswith("test_") or path.stem.endswith("_test")
                          or path.stem == "conftest")))


def _git(root, *args):
    result = subprocess.run(["git", "--no-optional-locks", "-C", str(root), *args],
                            capture_output=True, check=True)
    return result.stdout


def _tracked(root):
    """Read admitted committed bytes and reject worktree/index drift or source links."""
    commit = _git(root, "rev-parse", "--verify", "HEAD").decode().strip()
    graph_commit = _git(root, "log", "-1", "--format=%H", commit, "--", "n1stack").decode().strip()
    _require(bool(graph_commit), "No committed graph package found")
    for status in _git(root, "status", "--porcelain=v1", "-z", "--no-renames",
                       "--untracked-files=all", "--", *_SCOPE).split(b"\0"):
        if status and _admitted(os.fsdecode(status[3:])):
            raise ValueError("Commit admitted source changes before packaging")
    files = {}
    for entry in _git(root, "ls-tree", "-r", "-z", commit, "--", *_SCOPE).split(b"\0"):
        if not entry:
            continue
        head, name = entry.split(b"\t", 1)
        name = name.decode()
        if not _admitted(name):
            continue
        mode, kind, oid = head.split()
        _require(kind == b"blob" and mode in {b"100644", b"100755"},
                 "Admitted Git sources must be regular files")
        _require(all(re.fullmatch(r"[A-Za-z0-9_.-]+", part)
                     for part in PurePosixPath(name).parts)
                 and not _PRIVATE_NAME.search(name), "Unsafe admitted source name")
        path = root / name
        no_links(path)
        blob = _git(root, "cat-file", "blob", oid.decode())
        _require(read_file(path) == blob, "Admitted worktree source differs from committed bytes")
        _require(not _CREDENTIAL.search(blob), "Credential marker in admitted source")
        files[name] = blob
    _require(ROOT_FILES <= files.keys(), "Missing required tracked root files")
    _require(_git(root, "rev-parse", "--verify", "HEAD").decode().strip() == commit,
             "Git revision changed while reading package sources")
    return commit, graph_commit, files


def _input(root, path):
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    _require(".." not in path.parts and root in path.parents,
             "Deploy input must be inside the stack checkout")
    no_links(path)
    return path


def _inputs(root, source, release, graph_commit):
    source, release = _input(root, source), _input(root, release)
    verified = verify_release(release)
    report_raw = read_file(_input(root, source / "report.json"))
    _require(report_raw == verified["report.json"], "Source report differs from verified release")
    report = _json(report_raw)
    files = {"inputs/report.json": report_raw}
    for arm in ARMS:
        graph = read_file(_input(root, source / arm / "model.keras.json"))
        raw = read_file(_input(root, source / arm / "resolved.json"))
        row = report["arms"][arm]
        _require(graph == verified[f"{arm}.keras.json"] and _sha(graph) == row["graph_sha"],
                 f"Source graph for {arm} differs from verified release")
        _require(row["commit"] == graph_commit, "Release graph revision differs from Git")
        settings = resolve(root / "study.toml", arm, commit=graph_commit,
                           graph_sha=_sha(graph), data_sha=row["data_sha"])
        parsed = _json(raw)
        _require(parsed == settings and run_id_of(parsed) == row["run_id"]
                 and settings["model"]["commit"] == row["declared_trainer_commit"],
                 f"Resolved binding for {arm} differs from the verified release or tracked study")
        files[f"inputs/{arm}/model.keras.json"] = graph
        files[f"inputs/{arm}/resolved.json"] = raw
    baseline = read_file(_input(root, BASELINE))
    _require(BASELINES.get(_sha(baseline)) == "79", "Archived job 79 baseline digest mismatch")
    files["inputs/job79.jsonl"] = baseline
    reference = read_file(_input(root, CONTROL_FILE))
    _require(_sha(reference) == CONTROL_SHA, "Archived job 42 projection digest mismatch")
    files["inputs/job42.jsonl"] = reference
    return files


def _tar(destination, files):
    with tarfile.open(fileobj=destination, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o644
            archive.addfile(item, io.BytesIO(data))


def create(source, release, out, *, root=ROOT):
    """Publish an immutable archive. Return False if identical bytes already exist."""
    root = Path(root).absolute()
    no_links(root)
    out = Path(out)
    if not out.is_absolute():
        out = root / out
    no_links(out)
    _require(out.suffix == ".tar" and ".." not in out.parts and out.parent.is_dir(),
             "Output must be a .tar file in an existing directory")
    commit, graph_commit, committed = _tracked(root)
    files = committed | _inputs(root, source, release, graph_commit)
    _require(read_file(root / "study.toml") == files["study.toml"], "Study changed during packaging")
    hashes = {name: _sha(body) for name, body in files.items()}
    deploy = {"format": 1, "source_commit": commit, "graph_revision": graph_commit,
              "artifacts": hashes}
    files["deploy.json"] = (json.dumps(deploy, indent=2, sort_keys=True) + "\n").encode()
    hashes["deploy.json"] = _sha(files["deploy.json"])
    files["SHA256SUMS"] = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)).encode()

    with tempfile.NamedTemporaryFile(prefix=".n1-deploy-", dir=out.parent, delete=False) as staged:
        temporary = Path(staged.name)
        try:
            _tar(staged, files)
            staged.flush()
            os.fsync(staged.fileno())
            staged.close()
            try:
                os.link(temporary, out)
            except FileExistsError:
                _require(read_file(out) == read_file(temporary),
                         "Existing deploy archive differs. Refusing replacement")
                return False
        finally:
            temporary.unlink(missing_ok=True)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "release", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        created = create(args.source, args.release, args.out)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Packaging failed: {exc}\n")
    print("Created deploy archive" if created else "Verified identical deploy archive")


if __name__ == "__main__":
    main()
