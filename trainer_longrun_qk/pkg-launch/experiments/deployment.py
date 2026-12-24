"""Verify an installed N1 deploy package and its local machine profile."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tomllib

from experiments.control_reference import CONTROL_SHA
from experiments.package import ROOT_FILES, _admitted
from experiments.qualify import BASELINES
from experiments.score import PANELS
from n1stack.manifest import COMPASS_IMPORTS as _COMPASS_IMPORTS, verify_manifest, verify_sources
from n1stack.release import ARMS, no_links, read_file, reject_constant, strict_object, validate
from n1stack.study import resolve
from training.identity import check_arm

_INPUTS = {"inputs/report.json", "inputs/job79.jsonl", "inputs/job42.jsonl"}
_INPUTS.update(f"inputs/{arm}/{name}" for arm in ARMS for name in ("model.keras.json", "resolved.json"))
_RUNTIME = {"n1stack/__init__.py", "n1stack/graph.py", "training/fit.py",
            "training/identity.py", "training/module.py", "experiments/deployment.py",
            "experiments/score.py", "experiments/production.py", "experiments/tracking.py",
            "experiments/qualify.py", "experiments/compare.py", "workflow/production.smk",
            "experiments/control_reference.py", "n1data/__init__.py", "n1data/corpus.py",
            "n1data/documents.py", "experiments/compass.py", "experiments/matched.py",
            "training/kd_identity.py", "training/kd_adapter.py", "training/kd_loss.py",
            "training/kd_cache.py", "training/kd_packing.py", "workflow/compass.smk",
            "experiments/teacher.py"}
_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _verify_compass_imports(library):
    for name, digest in _COMPASS_IMPORTS.items():
        no_links(library / name)
        _require(_sha(read_file(library / name)) == digest, f"Changed Compass library file {name}")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return json.loads(data, object_pairs_hook=strict_object, parse_constant=reject_constant)


def _safe_name(name):
    path = PurePosixPath(name)
    return (bool(path.parts) and not path.is_absolute() and ".." not in path.parts
            and path.as_posix() == name
            and all(re.fullmatch(r"[a-zA-Z0-9_.-]+", part) for part in path.parts)
            and (name in _INPUTS or _admitted(name)))


def _root(path):
    path = Path(path).absolute()
    _require(".." not in path.parts, "Parent traversals are not allowed")
    no_links(path)
    _require(path.is_dir(), "Expected an installed directory")
    return path


def _package(root):
    raw = read_file(root / "deploy.json")
    manifest = _json(raw)
    _require(isinstance(manifest, dict)
             and set(manifest) == {"format", "source_commit", "graph_revision", "artifacts"}
             and type(manifest["format"]) is int and manifest["format"] == 1,
             "Unexpected deploy manifest schema")
    for field in ("source_commit", "graph_revision"):
        _require(isinstance(manifest[field], str) and _COMMIT.fullmatch(manifest[field]),
                 f"Invalid deploy {field}")
    hashes = manifest["artifacts"]
    _require(isinstance(hashes, dict) and (_INPUTS | ROOT_FILES | _RUNTIME) <= hashes.keys(),
             "Missing required deploy artifacts")
    _require(all(_safe_name(name) and isinstance(digest, str) and _DIGEST.fullmatch(digest)
                 for name, digest in hashes.items()), "Unsafe deploy artifact name or digest")
    indexed = {**hashes, "deploy.json": _sha(raw)}
    checksums = "".join(f"{indexed[name]}  {name}\n" for name in sorted(indexed)).encode("ascii")
    _require(read_file(root / "SHA256SUMS") == checksums, "SHA256SUMS differs from deploy manifest")

    expected_files = set(indexed) | {"SHA256SUMS"}
    expected_dirs = {parent.as_posix() for name in expected_files
                     for parent in PurePosixPath(name).parents if parent.parts}
    actual_files = set()
    for base, dirs, files in os.walk(root, followlinks=False):
        parent = Path(base)
        for name in dirs:
            path = parent / name
            _require(not path.is_symlink() and path.relative_to(root).as_posix() in expected_dirs,
                     "Unexpected directory or link in package")
        actual_files.update((parent / name).relative_to(root).as_posix() for name in files)
    _require(actual_files == expected_files, "Missing or unexpected deployed files")
    payloads = {}
    for name, digest in hashes.items():
        body = read_file(root / name)
        _require(_sha(body) == digest, f"Deployed artifact digest differs: {name}")
        if name in _INPUTS:
            payloads[name] = body
    _require(BASELINES.get(hashes["inputs/job79.jsonl"]) == "79", "Wrong archived job 79 baseline")
    _require(hashes["inputs/job42.jsonl"] == CONTROL_SHA, "Wrong job 42 control reference")
    return manifest, payloads


def _arms(root, manifest, payloads):
    report = payloads["inputs/report.json"]
    release = {"report.json": report}
    release.update({f"{arm}.keras.json": payloads[f"inputs/{arm}/model.keras.json"] for arm in ARMS})
    validate(release)
    report = _json(report)
    checked = {}
    for arm in ARMS:
        state = check_arm(root / "inputs" / arm)
        row = report["arms"][arm]
        settings = resolve(root / "study.toml", arm, commit=manifest["graph_revision"],
                           graph_sha=state["graph_sha"], data_sha=row["data_sha"])
        _require(state["resolved"] == settings and state["arm"] == arm
                 and state["graph"] == release[f"{arm}.keras.json"]
                 and state["resolved_sha"] == _sha(payloads[f"inputs/{arm}/resolved.json"])
                 and state["run_id"] == row["run_id"] and state["graph_sha"] == row["graph_sha"]
                 and settings["commit"] == row["commit"]
                 and state["revision"]["trainer_commit"] == row["declared_trainer_commit"],
                 f"Deployed {arm} binding differs from the release, study or graph revision")
        checked[arm] = state
    return checked


def _profile_path(value, name):
    _require(isinstance(value, str) and value and "\x00" not in value, f"Invalid profile {name}")
    path = Path(value)
    _require(path.is_absolute() and ".." not in path.parts and path.as_posix() == value,
             f"Invalid profile {name}")
    return path


def _interpreter(table, key, expected):
    path = _profile_path(table[key], key)
    # Venv Python entry points are expected to be executable symlinks.
    _require(path == expected and path.is_file() and os.access(path, os.X_OK),
             f"Profile {key} is absent, non-executable, or outside its expected venv")


def _machine(root, home, resolved, *, compass=False):
    home = _root(home)
    config_path = home / "config" / "machine.toml"
    no_links(config_path)
    config = tomllib.loads(read_file(config_path).decode())
    matches = [role for role in ("wrx80", "flux")
               if _profile_path(config["pkg"][role], "package directory") == home / "pkg"]
    _require(len(matches) == 1 and (root == home / "pkg" or home / "pkg" in root.parents),
             "Installed root differs from the local package directory in machine config")
    role = matches[0]
    hosts = config["hosts"]
    pins = config["trainer_pins"]
    selected = resolved["arm"]
    trainer = resolved["model"]["commit"]
    _require(pins["ctrl" if selected == "ctrl" else "passbias_keep8"] == trainer,
             "Trainer commit differs from machine config")
    library = home / "l1" / trainer / "work-n1q" / "trainer_core" / "l1"
    no_links(library)
    for name in ("model.py", "recipe_flags.py", "tiled.py"):
        no_links(library / name)
    verify_sources(library)
    if compass:
        _verify_compass_imports(library)

    panels = config["panels"]
    _require(all(panels[f"doc{width}"] == digest for width, (digest, _, _) in PANELS.items()),
             "Frozen panel pins differ from machine config")
    if role == "wrx80":
        _require(config["slurm"]["submit_from"] == role, "Wrong workflow coordinator in machine config")
        _interpreter(hosts[role], "coord_python", home / "venv-coord/bin/python")
        _interpreter(hosts[role], "train_python", home / "venv-train/bin/python")
        for name in ("n1s-train", "n1s-score", "n1s.py"):
            wrapper = home / "bin" / name
            no_links(wrapper)
            _require(wrapper.is_file() and os.access(wrapper, os.R_OK if name.endswith(".py") else os.X_OK),
                     f"Local workflow wrapper is missing or unusable: {name}")
        if compass:
            # The pair resolver checks the data manifest, array and teacher.
            # No need to restore historical Job 42 rows on a fresh deployment.
            base = _profile_path(config["compass"]["root"], "Compass artifact root")
            no_links(base)
            _require(base.is_dir() and base != Path(base.anchor), "Compass root missing or unsafe")
            return
        data = _profile_path(config["data"]["train"], "training data directory")
        _require(data == Path(resolved["data"]["path"]), "Training data path differs from the resolved study")
        _require((data / "train.npy").is_file(), "Packed training array is missing")
        verify_manifest(data / "manifest.json", resolved["data_sha"])
    else:
        _require(_profile_path(hosts[role]["n1_root"], "scoring root") == home,
                 "Scoring root differs from machine config")
        _interpreter(hosts[role], "score_python", home / "venv-score/bin/python")
        panel_dir = _profile_path(hosts[role]["panel_dir"], "score panel directory")
        for width, (digest, _, _) in PANELS.items():
            verify_manifest(panel_dir / f"doc{width}.npy", digest)


def verify_install(root: Path, home: Path | None, arm="ctrl", *, compass=False) -> dict:
    """Verify a deployed package and, if supplied, its local machine profile."""
    _require(arm in ARMS, "Unknown selected arm")
    root = _root(root)
    manifest, payloads = _package(root)
    state = _arms(root, manifest, payloads)[arm]
    # The logical graph keeps the same identity when only an execution
    # adapter changes. Bind attempts separately to the actual deployed bytes.
    runtime = {"package": _sha(read_file(root / "deploy.json"))}
    if home is not None:
        _machine(root, home, state["resolved"], compass=compass)
        runtime["profile"] = _sha(read_file(home / "config/machine.toml"))
        for name in ("n1s-train", "n1s-score", "n1s.py"):
            path = home / "bin" / name
            if path.is_file():
                runtime[name] = _sha(read_file(path))
    return {"source_commit": manifest["source_commit"], "graph_revision": manifest["graph_revision"],
            "execution_sha256": _sha(json.dumps(runtime, sort_keys=True).encode()),
            "run_id": state["run_id"], "arm": arm, "binding_sha": state["binding_sha"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--home", type=Path, help="Verify the local machine profile and its installed prerequisites")
    parser.add_argument("--arm", choices=ARMS, default="ctrl")
    parser.add_argument("--compass", action="store_true")
    args = parser.parse_args(argv)
    try:
        receipt = verify_install(args.root, args.home, args.arm, compass=args.compass)
    except OSError as exc:
        parser.exit(1, f"Deployment preflight failed reading local inputs ({type(exc).__name__})\n")
    except (KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Deployment preflight failed: {exc}\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
