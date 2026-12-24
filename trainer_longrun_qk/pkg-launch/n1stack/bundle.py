"""Build a checked N1 handoff. The planner entry point does not import a training backend."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
import subprocess
import tempfile
import tomllib

from . import CONTRACT_VERSION
from .graph import arm_of, render
from .manifest import verify_manifest, verify_sources
from .study import resolve


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def encode(data) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def write(dest: Path, payload: bytes):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp.write(payload)
    try:
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def revision() -> str:
    """Only the graph package revision affects model identity. Reports may be edited."""
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all", "--", "n1stack"):
        raise ValueError("Commit changes to n1stack before issuing a run ID")
    return git("log", "-1", "--format=%H", "--", "n1stack")


def resolve_graph(study: Path, manifest: Path, arm: str, raw: bytes, commit: str) -> dict:
    if arm != arm_of(raw.decode()):
        raise ValueError("Requested arm disagrees with graph")
    data = tomllib.loads(study.read_text())["data"]
    pin = verify_manifest(manifest, data["historical_manifest_sha256"])
    settings = resolve(study, arm, commit=commit, graph_sha=digest(raw), data_sha=pin)
    packed = json.loads(manifest.read_bytes())
    if (packed["context"] != data["context"] or packed["rows_per_step"] != data["global_rows"]
            or packed["steps"] < settings["updates"]):
        raise ValueError("Packed input geometry or length differs from requested study")
    return settings


def author(study: Path, manifest: Path, l1: Path, arm: str, out: Path):
    commit = revision()
    verify_sources(l1)
    os.environ["KERAS_BACKEND"] = "torch"
    raw = render(arm).encode()
    config = resolve_graph(study, manifest, arm, raw, commit)
    write(out / "model.keras.json", raw)
    write(out / "resolved.json", encode(config))
    return config


def consume(folder: Path, study: Path, manifest: Path, arm: str):
    """Recompute the binding before passing a graph to a consumer."""
    raw = (folder / "model.keras.json").read_bytes()
    config = resolve_graph(study, manifest, arm, raw, revision())
    if (folder / "resolved.json").read_bytes() != encode(config):
        raise ValueError("Stale or inconsistent graph, revision, manifest or arm settings")
    return raw.decode(), config


def plan(folder: Path, study: Path, manifest: Path, arm: str, planner: Path):
    from .planning import lower

    raw, config = consume(folder, study, manifest, arm)
    problem, summary = lower(raw, planner)
    # This byte encoding also defines the planner's problem fingerprint.
    body = json.dumps(problem, sort_keys=True, allow_nan=False).encode()
    if digest(body) != summary["problem_sha"]:
        raise ValueError("Serialized problem differs from lowering receipt")
    write(folder / "problem.json", body)
    write(folder / "planner.json", encode(dict(summary, run_id=config["run_id"],
          graph_sha=config["graph_sha"], python=platform.python_version(), ortools=version("ortools"))))
    return summary


def forward(folder: Path, study: Path, manifest: Path, arm: str, l1: Path, *, all_live=False):
    from .reference import compare, compare_all_live

    os.environ.update(KERAS_BACKEND="torch", TORCH_COMPILE_DISABLE="1")
    raw, config = consume(folder, study, manifest, arm)
    result = (compare_all_live(study, raw, l1) if all_live
              else compare(study, raw, l1, gradients=True))
    if result["graph_sha"] != config["graph_sha"]:
        raise ValueError("Forward used a different graph")
    filename = "all-live.json" if all_live else "forward.json"
    write(folder / filename, encode(dict(result, run_id=config["run_id"],
          python=platform.python_version(), keras=version("keras"))))
    return result


def report(root: Path, study: Path, manifest: Path, l1: Path, *, check=False) -> dict:
    sources = verify_sources(l1)
    rows = {}
    for arm in tomllib.loads(study.read_text())["arms"]:
        folder = root / arm
        _, config = consume(folder, study, manifest, arm)
        plan_result = json.loads((folder / "planner.json").read_bytes())
        matched = json.loads((folder / "forward.json").read_bytes())
        full = json.loads((folder / "all-live.json").read_bytes())
        for artifact in (plan_result, matched, full):
            if any(artifact[key] != config[key] for key in ("arm", "run_id", "graph_sha")):
                raise ValueError(f"Mixed results for {arm}")
        problem = (folder / "problem.json").read_bytes()
        if digest(problem) != plan_result["problem_sha"]:
            raise ValueError(f"Changed planner input for {arm}")
        layout = json.loads(problem)
        expected_status = {"ctrl": "exact_m19_replay", "passbias": "pass_bias_unpriced",
                           "keep8": "keep_candidate"}
        if (plan_result["timing_qualified"] is not False
                or plan_result["status"] != expected_status[arm]
                or len(plan_result["visit_map"]) != 15
                or plan_result["blocks"] != len(layout["blocks"])
                or plan_result["operations"] != len(layout["ops"])):
            raise ValueError(f"Inconsistent planning summary for {arm}")
        if (matched["reference"] != sources or matched["sites"] != 15 or matched["routes"] != 59040
                or matched["parameters"] != 388797440 + (2560 if arm == "passbias" else 0)
                or matched["engines"] != ["reference", "fx", "keras"]
                or set(matched["equal_hashes"]) != {"logits", "counts", "ordered_experts",
                                                  "retained_mass", "entropy", "margin"}):
            raise ValueError(f"Incomplete forward receipt for {arm}")
        grad = matched.get("backward")
        if (not grad or grad["targets"] != 121 or grad["touched_rows"] <= 0
                or grad["parameters"] != 113 + int(arm == "passbias")
                or len(grad["gradient_sha"]) != 64):
            raise ValueError(f"Incomplete backward receipt for {arm}")
        if (full["case"] != "all_live" or full["mask"] != [128, 0]
                or full["routes"] != 61440 or full["live_tokens"] != 128
                or full["target_count"] != 127 or full["backward"]["targets"] != 127
                or full["backward"]["parameters"] != grad["parameters"]
                or full["backward"]["touched_rows"] <= 0
                or len(full["backward"]["gradient_sha"]) != 64
                or set(full["equal_hashes"]) != set(matched["equal_hashes"])
                or any(full[key] != matched[key] for key in
                       ("reference", "parameters", "sites", "engines", "tile", "python", "torch", "keras"))):
            raise ValueError(f"Incomplete all-live receipt for {arm}")
        matched["all_live"] = full
        rows[arm] = dict(commit=config["commit"], declared_trainer_commit=config["model"]["commit"],
                         data_sha=config["data_sha"], graph_sha=config["graph_sha"],
                         run_id=config["run_id"], planner=plan_result, forward=matched)
    for field in ("run_id", "graph_sha"):
        if len({r[field] for r in rows.values()}) != len(rows):
            raise ValueError(f"Duplicate {field}")
    result = dict(contract=CONTRACT_VERSION, arms=rows,
                  scope="Full-size CPU forward, backward and M19 planner handoff. No optimizer, score or device qualification.")
    if check:
        if (root / "report.json").read_bytes() != encode(result):
            raise ValueError("Report no longer matches the current inputs and receipts")
    else:
        write(root / "report.json", encode(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("author", "plan", "forward", "all-live", "report"))
    parser.add_argument("--arm", choices=("ctrl", "passbias", "keep8"))
    parser.add_argument("--study", type=Path, default=Path("study.toml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Parent directory for all three arms")
    parser.add_argument("--l1", type=Path, help="Trusted trainer_core/l1 package")
    parser.add_argument("--planner", type=Path, help="Trusted M19 planner checkout")
    args = parser.parse_args()
    if args.action != "plan" and not args.l1:
        parser.error("--l1 is required for this step")
    if args.action == "report":
        if args.arm:
            parser.error("report covers the entire study")
        return report(args.out, args.study, args.manifest, args.l1)
    if not args.arm:
        parser.error("--arm is required")
    folder = args.out / args.arm
    if args.action == "author":
        author(args.study, args.manifest, args.l1, args.arm, folder)
    elif args.action == "plan":
        if not args.planner:
            parser.error("--planner is required")
        plan(folder, args.study, args.manifest, args.arm, args.planner)
    else:
        forward(folder, args.study, args.manifest, args.arm, args.l1, all_live=args.action == "all-live")


if __name__ == "__main__":
    main()
