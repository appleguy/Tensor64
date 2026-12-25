"""Resolve an existing base and a fresh long-run recipe. No trainer imports on the coordinator."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess

from . import progress_review
from .trace import bind as bind_trace
from .identity import atomic_json, atomic_write, check_arm, run_id_of, sha256_file
from .lineage import splice_digest, validate_splice_spec
from .recovery import validate_terminal_receipt

PACKAGE = Path(__file__).resolve().parents[1]
L1 = PACKAGE.parent / "work/trainer_core/l1"


@dataclass(frozen=True)
class Recipe:
    env: dict[str, str | int | float | None]
    looks: list[int]
    parent_step: int | None
    updates: int | None = None
    stop: int | None = None
    checkpoint_every: int = 2048
    finish: str | None = None
    role: str | None = None
    comparison: str | None = None
    control_arm_id: str | None = None
    control_run_id: str | None = None
    review: dict | None = None

    def __post_init__(self):
        if self.parent_step is not None:
            raise ValueError("Fresh runs require parent_step=null. Keep branch conversions on their existing path.")
        if (not self.looks or any(type(n) is not int or n <= 0 for n in self.looks)
                or self.looks != sorted(set(self.looks)) or not 0 < self.checkpoint_every <= self.looks[-1]):
            raise ValueError("Expected increasing look steps and a positive checkpoint interval within the run")

        if self.review is not None or self.looks[-1] > 8192:
            progress_review.validate_plan(self.review, self.looks)
            if self.checkpoint_every != 2048:
                raise ValueError("Reviewed runs require 2048-step recovery")

    def previous(self, step):
        index = self.looks.index(step)
        return self.looks[index - 1] if index else None

    def resolve(self, base):
        arm = check_arm(base)
        result = arm["resolved"]
        result.pop("lineage", None)
        updates = result["updates"] if self.updates is None else self.updates
        if self.looks[-1] != (updates if self.stop is None else self.stop) or self.looks[-1] > updates:
            raise ValueError("Last look must match the requested stop within the schedule")
        result.update(looks=self.looks, updates=updates)
        result["execution"]["checkpoint_every"] = self.checkpoint_every
        env, data = result["env"], result["data"]
        for key, value in self.env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = str(value)
        if data["context"] != 512 or env.get("T64_CONTEXT") != "512":
            raise ValueError("Long runs use 512 positions")
        if "T64_ENGRAM_O3_BITS" not in env or env.get("T64_MICRO_ROWS", str(data["micro_rows"])) != str(data["micro_rows"]):
            raise ValueError("Set the order-three bank size and use the loader's micro_rows")
        data.pop("splice", None)
        if self.finish:
            spec = validate_splice_spec(json.loads((Path(self.finish) / "splice.json").read_text()))
            if spec["base"] != data["path"] or spec["base_manifest_sha"] != result["data_sha"]:
                raise ValueError("Finish overlay belongs to different base data")
            if spec["start_row"] not in {n * data["global_rows"] for n in self.looks}:
                raise ValueError("Include the finish boundary in looks")
            data["splice"] = spec  # fit.check_data checks the actual overlay and its contents.
        result["run_id"] = run_id_of(result)
        return result, arm["graph"]

    def environment(self):
        env = os.environ.copy()
        for name in ("TORCH_COMPILE_DISABLE", "TENSOR64_ROLE", "TENSOR64_COMPARISON",
                     "TENSOR64_CONTROL_ARM_ID", "TENSOR64_CONTROL_RUN_ID"):
            env.pop(name, None)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PACKAGE), env.get("PYTHONPATH"))))
        env.setdefault("T64_MLFLOW_EXPERIMENT", "Tensor64 N1 continuation")
        env["PREFETCH"] = "1"
        if self.role:
            env["TENSOR64_ROLE"] = self.role
        if self.comparison:
            env["TENSOR64_COMPARISON"] = self.comparison
        # Older recipes used control_run_id for the logical 64-character arm ID.
        control = self.control_arm_id or self.control_run_id
        if control:
            env["TENSOR64_CONTROL_ARM_ID" if len(control) == 64 else "TENSOR64_CONTROL_RUN_ID"] = control
        return env


def prepare(base: Path, recipe: Path, root: Path):
    raw = recipe.read_bytes()
    result, graph = Recipe(**json.loads(raw)).resolve(base)
    if recipe.resolve() != (root / "next.json").resolve():
        atomic_write(root / "next.json", raw)
    atomic_write(root / "arm/model.keras.json", graph)
    atomic_json(root / "arm/resolved.json", result)
    atomic_write(root / "next.sha256", f"{sha256_file(recipe)}  next.json\n".encode())


def checkpoint(step):
    return Path("checkpoints") / f"step-{step:08d}.ckpt"


def stage(root: Path, python: str, step: int, base: Path):
    """One Snakemake node in an existing allocation. Keep receipts outside disposable rule outputs."""
    spec = root / "next.json"
    if sha256_file(spec) != (root / "next.sha256").read_text().split()[0]:
        raise ValueError("Changed recipe. Use a fresh output directory.")
    recipe = Recipe(**json.loads(spec.read_text()))
    arm = check_arm(root / "arm")
    resolved = arm["resolved"]
    data = resolved["data"]
    expected, _ = recipe.resolve(base)
    if expected["run_id"] != arm["run_id"]:
        raise ValueError("Prepared arm no longer matches the base, recipe or finish overlay")
    env = recipe.environment()
    out = root / "run" / f"train{step}"
    out.mkdir(parents=True, exist_ok=True)
    previous = recipe.previous(step)
    if not (out / "receipt.json").exists():
        if previous and recipe.review is not None:
            progress_review.check(root, previous, step)
        args = [python, "-B", "-m", "training.fit", "--world", "1", "--arm-dir", str(root / "arm"),
                "--output", str(out), "--l1", str(L1), "--data", data["path"], "--stop-after", str(step)]
        if previous:
            parent = out.parent / f"train{previous}"
            if not (out / "steps.jsonl").exists():
                bind_trace(out / "steps.jsonl", parent / "steps.jsonl", previous)
            args.extend(["--resume", str(parent / checkpoint(previous))])
        subprocess.run(args, env=env, check=True)
    digest = splice_digest(data["splice"]) if "splice" in data else resolved["data_sha"]
    if validate_terminal_receipt(out, step=step, run_id=arm["run_id"], resolved_sha=arm["resolved_sha"],
                                 data_digest=digest) is None:
        raise RuntimeError(f"Invalid training receipt in {out}. Existing files preserved.")
    if (out / "tracking-incomplete.json").exists():
        subprocess.run([python, "-B", "-m", "training.mlflow_hook", str(out)], env=env, check=True)
    files = [checkpoint(step), "steps.jsonl"]
    if (out / "steps.parent.json").exists():
        files.append("steps.parent.json")
    hashes = "".join(f"{sha256_file(out / name)}  {name}\n" for name in files)
    atomic_write(out / "files.sha256", hashes.encode())
