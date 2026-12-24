"""Check the local N1 study inputs and runtimes without executing the workflow."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from .manifest import verify_manifest, verify_sources

DEFAULT_STUDY = Path("study.toml")
DEFAULT_MANIFEST = Path("proof/run/prior/manifest.json")
DEFAULT_L1 = Path("proof/run/prior/l1")
DEFAULT_PLANNER = Path("../../cycle-12b-20261212/integrated-20261214/unified-planner-20261217")
DEFAULT_PLANNER_PYTHON = sys.executable
PLANNER_SOLVER_RELATIVE = Path("n1-redteam-astra-20261217/astra-work/solver")
_REFERENCE_STEM = "k32x3keep0-r51.5-console19-m32"
PLANNER_REFERENCE_FILES = tuple(
    Path("display320-20261218/run-m19/out") / (_REFERENCE_STEM + suffix)
    for suffix in (".json", ".addr.json")
)
ROOT = Path(__file__).resolve().parents[1]
_PATH_DEFAULTS = {"manifest": DEFAULT_MANIFEST, "l1": DEFAULT_L1,
                  "study": DEFAULT_STUDY, "planner": DEFAULT_PLANNER}
_CONFIG_KEYS = {*_PATH_DEFAULTS, "planner_python", "out"}


def load_config(path: Path) -> dict[str, str]:
    """Read a flat workflow YAML map without constructing arbitrary YAML objects."""
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("PyYAML is required for --config. Use the study environment") from exc
    try:
        document = yaml.compose(path.read_text(), Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid workflow config YAML") from exc
    tag = "tag:yaml.org,2002:"
    if not isinstance(document, yaml.MappingNode) or document.tag != tag + "map":
        raise ValueError("Workflow config must be a flat mapping")
    settings = {}
    for key, value in document.value:
        if not isinstance(key, yaml.ScalarNode) or key.tag != tag + "str" or key.value not in _CONFIG_KEYS:
            raise ValueError("Workflow config keys must be study, l1, manifest, planner, planner_python or out")
        if key.value in settings:
            raise ValueError(f"Duplicate workflow config key: {key.value}")
        if (not isinstance(value, yaml.ScalarNode) or value.tag != tag + "str"
                or not value.value.strip() or "\x00" in value.value):
            raise ValueError(f"Workflow config {key.value} must be a nonempty string path")
        settings[key.value] = value.value
    return settings


def _revision():
    def git(*args):
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(ROOT), *args],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()

    try:
        if git("status", "--porcelain", "--untracked-files=all", "--", "n1stack"):
            raise ValueError("Commit changes under n1stack before running preflight")
        commit = git("log", "-1", "--format=%H", "--", "n1stack")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("Run preflight from a Git checkout with git available") from exc
    if not commit:
        raise ValueError("No committed n1stack revision found")
    return commit


def _planner_files(planner):
    for relative in ("problem.py", "check.py", *PLANNER_REFERENCE_FILES):
        if not (planner / relative).is_file():
            raise ValueError(f"Planner input is missing: {relative}. Set --planner to the M19 checkout")
    if not (planner.parent / PLANNER_SOLVER_RELATIVE).is_dir():
        raise ValueError("M19 solver package is missing beside the planner checkout")


_RUNTIME_PROBE = """
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

def check(label, operation):
    try:
        return operation()
    except Exception as exc:
        # Import errors can contain machine-local environment details.
        print(json.dumps({"error": f"{label} failed ({type(exc).__name__})"}))
        sys.exit(1)

def package(distribution, module=None):
    check(f"Import {module or distribution}", lambda: importlib.import_module(module or distribution))
    return check(f"Read {distribution} version", lambda: importlib.metadata.version(distribution))

mode = sys.argv[1]
result = {"python": platform.python_version()}
if mode == "local":
    for name in ("torch", "keras", "snakemake"):
        result[name] = package(name)
    import keras
    result["keras_backend"] = keras.backend.backend()
    if result["keras_backend"] != "torch":
        print(json.dumps({"error": "Keras must use the torch backend"}))
        sys.exit(1)
    from n1stack.bundle import resolve_graph
    from n1stack.graph import render
    study, manifest, l1, commit, *arms = sys.argv[2:]
    settings = {}
    for arm in arms:
        settings[arm] = check(f"Validate graph and packed-data geometry for {arm}",
                             lambda: resolve_graph(Path(study), Path(manifest), arm, render(arm).encode(), commit))
    for name in tuple(os.environ):
        if name.startswith("T64_"):
            del os.environ[name]
    os.environ.update(settings["ctrl"]["env"])
    source = Path(l1).resolve()
    sys.path.insert(0, str(source.parent))
    for name in ("n1stack.bind", "n1stack.blocks", "l1.model"):
        check(f"Import {name}", lambda: importlib.import_module(name))
    if Path(sys.modules["l1.model"].__file__).resolve() != source / "model.py":
        print(json.dumps({"error": "Trainer import did not use the pinned l1 package"}))
        sys.exit(1)
else:
    result["ortools"] = package("ortools", "ortools.sat.python.cp_model")
    from n1stack.planning import planner_modules

    def import_planner():
        with planner_modules(Path(sys.argv[2]).resolve()):
            importlib.import_module("check")

    check("Import M19 problem and check modules", import_planner)
print(json.dumps(result))
"""


def _runtime(python, mode, *args):
    try:
        result = subprocess.run(
            [python, "-B", "-c", _RUNTIME_PROBE, mode, *map(str, args)],
            capture_output=True, text=True, timeout=90,
            env=os.environ | {"KERAS_BACKEND": "torch", "CUDA_VISIBLE_DEVICES": ""},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Cannot run the {mode} Python probe. Check the interpreter and environment") from exc
    try:
        data = json.loads(result.stdout.splitlines()[-1])
    except (IndexError, ValueError):
        raise ValueError(f"The {mode} Python probe did not return a report. Check the interpreter") from None
    if result.returncode:
        raise ValueError(f"{mode}: {data.get('error', 'Python probe failed')}. Check the configured runtime and inputs")
    return data


def verify(*, manifest=DEFAULT_MANIFEST, l1=DEFAULT_L1, study=DEFAULT_STUDY,
           planner=DEFAULT_PLANNER, planner_python=DEFAULT_PLANNER_PYTHON):
    """Return local and planner runtime receipts once every input passes."""
    if os.environ.get("KERAS_BACKEND", "torch") != "torch":
        raise ValueError("Set KERAS_BACKEND=torch or unset KERAS_BACKEND")
    try:
        spec = tomllib.loads(study.read_text())
        digest = verify_manifest(manifest, spec["data"]["historical_manifest_sha256"])
        sources = verify_sources(l1)
    except (KeyError, TypeError) as exc:
        raise ValueError("Study TOML is missing a valid data manifest pin") from exc
    if l1.name != "l1" or not (l1 / "__init__.py").is_file():
        raise ValueError("Set --l1 to the pinned l1 Python package")
    _planner_files(planner)
    commit = _revision()
    # Resolve fixed arm names so missing or extra entries are rejected by the study validator.
    local = _runtime(sys.executable, "local", study, manifest, l1, commit, "ctrl", "passbias", "keep8")
    planning = _runtime(planner_python, "planner", planner)
    return {"commit": commit, "manifest_sha256": digest, "sources": sources,
            "local_runtime": local, "planner_runtime": planning,
            "arms": ["ctrl", "passbias", "keep8"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Read path defaults from a flat workflow YAML file")
    for name in _PATH_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--planner-python")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config) if args.config else {}
        paths = {name: getattr(args, name) or Path(config.get(name, default))
                 for name, default in _PATH_DEFAULTS.items()}
        planner_python = args.planner_python or config.get("planner_python", DEFAULT_PLANNER_PYTHON)
        receipt = verify(**paths, planner_python=planner_python)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Preflight failed: {exc}\n")
    print(json.dumps(receipt, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
