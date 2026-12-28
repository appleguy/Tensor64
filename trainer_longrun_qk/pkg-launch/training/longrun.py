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
from .lineage import load_overlay, splice_digest, validate_overlay, validate_splice_spec
from .recovery import validate_terminal_receipt

# The launcher can be a shared symlink while fit.py and the reader belong to this deployment.
PACKAGE = Path(__file__).parents[1].resolve()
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
    parent_stage: str | None = None
    decay_updates: int | None = None
    micro_rows: int | None = None
    l1: str | None = None
    matched: dict | None = None
    educational_mix: dict | None = None
    kd: dict | None = None

    def __post_init__(self):
        if self.educational_mix is not None and (not self.parent_step or self.matched is not None
                or self.finish is not None or self.kd is not None):
            raise ValueError("Educational swaps require an independent Compass cooldown")
        if self.kd is not None:
            # Reuse the control's entire resolved recipe, including its WSD
            # horizon. Only the prefix, objective and run identity change.
            if (self.looks != [256] or self.stop != 256 or self.parent_step is not None
                    or self.updates is not None or self.env or self.micro_rows is not None
                    or self.matched or self.finish or not Path(self.kd["path"]).is_absolute()):
                raise ValueError("Matched KD starts from the clean control recipe at row zero")
        if self.matched is not None and (self.finish or self.decay_updates is not None):
            raise ValueError("Matched S1 uses base CE with the unchanged schedule")
        if self.parent_step is not None:
            if (not self.parent_stage or not Path(self.parent_stage).is_absolute()
                    or type(self.parent_step) is not int or self.parent_step <= 0
                    or len(self.looks) != 2 or self.looks[0] != self.parent_step
                    or (self.matched is None and (type(self.decay_updates) is not int
                        or self.decay_updates <= 0 or self.looks[-1] != self.parent_step + self.decay_updates))
                    or self.stop != self.looks[-1] or self.env or self.updates is not None
                    or (self.l1 is not None and not Path(self.l1).is_absolute())
                    or self.micro_rows is not None):
                raise ValueError("parent_step requires an isolated decay or matched stage on the unchanged parent")
        elif self.parent_stage is not None or self.decay_updates is not None or self.l1 is not None:
            raise ValueError("A decay stage needs a declared parent_step")
        if (not self.looks or any(type(n) is not int or n <= 0 for n in self.looks)
                or self.looks != sorted(set(self.looks)) or self.checkpoint_every <= 0
                or (self.kd is None and self.checkpoint_every > self.looks[-1])):
            raise ValueError("Expected increasing look steps and a positive checkpoint interval within the run")

        if self.review is not None or self.parent_step or self.looks[-1] > 8192:
            progress_review.validate_plan(self.review, self.looks, self.parent_step or 0)
            if self.checkpoint_every != 2048:
                raise ValueError("Reviewed runs require 2048-step recovery")

    def previous(self, step):
        index = self.looks.index(step)
        return self.looks[index - 1] if index else None

    def _attach_finish(self, result):
        folder = Path(self.finish)
        data = result["data"]
        rows = data["global_rows"]
        spec = validate_splice_spec(json.loads((folder / "splice.json").read_bytes()))
        if spec["base"] != data["path"] or spec["base_manifest_sha"] != result["data_sha"]:
            raise ValueError("Finish overlay belongs to different base data")
        if self.parent_step:
            start = self.parent_step * rows
            if data.get("splice") or spec["start_row"] != start or Path(spec["overlay"]) != folder.resolve():
                raise ValueError("A reply finish must start on the unspliced parent cursor")
            manifest = folder / "overlay.json"
            record = json.loads(manifest.read_bytes())
            stats = record.get("sources", {}).get("qa", {}).get("whole", {})
            source_sha = stats.get("manifest_sha256")
            if "openthink" in stats:
                from n1data.corpus import TOKENIZER_SHA
                if stats.get("tokenizer_sha256") != TOKENIZER_SHA:
                    raise ValueError("OpenThink tokenizer mismatch")
                source_sha = stats.get("jsonl_sha256")
            if (not source_sha or record["tail_updates"] != self.decay_updates
                    or record.get("splice_sha256") != sha256_file(folder / "splice.json")):
                raise ValueError("Expected the one-pass Question/Answer overlay for this decay")
            planes, positions = load_overlay(spec)
            # The terminal WSD step can have zero learning rate. Give every reply
            # a positive-rate update, after the checkpoint's fixed next batch.
            validate_overlay(planes, positions, start, (self.stop - 1) * rows)
            if not len(positions) or positions[0] < start + rows or record["rows"] != {"qa": len(positions)}:
                raise ValueError("Reply rows must preserve the parent's next batch and fit the decay")
            data["qa_overlay_sha256"] = sha256_file(manifest)
        elif spec["start_row"] not in {n * rows for n in self.looks}:
            raise ValueError("Include the finish boundary in looks")
        data["splice"] = spec

    def resolve(self, base):
        arm = check_arm(base)
        result = arm["resolved"]
        if self.kd is not None:
            from n1data.matched import VOCABS, vocabulary
            if (arm["run_id"] != self.control_arm_id or result.get("variant") != "ce"
                    or result.get("lineage") or result.get("distillation") or result["looks"][0] != 256
                    or vocabulary(result) != VOCABS["klm4k"]
                    or result["execution"]["checkpoint_every"] != self.checkpoint_every):
                raise ValueError("Expected the identical fresh KLM control with a 256-step save")
            result.update(variant="klm-kd", looks=self.looks,
                          distillation=dict(config_sha256=self.kd["config_sha256"],
                                            control_arm_id=arm["run_id"]))
            result["run_id"] = run_id_of(result)
            return result, arm["graph"]
        if self.parent_step:
            stage = Path(self.parent_stage)
            receipt = validate_terminal_receipt(stage, step=self.parent_step,
                run_id=arm["run_id"], resolved_sha=arm["resolved_sha"])
            if (not receipt or receipt["export_sha256"] != self.review["control_export_sha256"]
                    or self.parent_step not in result["looks"] or self.stop > result["updates"]
                    or result["execution"]["checkpoint_every"] != self.checkpoint_every
                    or result["optimizer"]["schedule"] != "wsd"
                    or Path(receipt["lightning_ckpt"]) != stage / checkpoint(self.parent_step)):
                raise ValueError("Expected a matching WSD parent stage and control export")
            data = result["data"]
            splice = data.get("splice")
            if splice and self.parent_step < splice["start_row"]/data["global_rows"] < self.stop:
                raise ValueError("A decay probe cannot cross a data change")
            if self.finish is not None:
                self._attach_finish(result)
            if self.educational_mix is not None:
                from n1data.educational import substitutions
                if (data["packing"] != "megatron-core-gpt-v1" or data["global_rows"] != 64
                        or splice or "educational_mix" in data):
                    raise ValueError("Expected the original native Compass stream")
                start, stop = self.parent_step * 64, self.stop * 64
                substitutions(self.educational_mix, base_sha=result["data_sha"], start=start,
                              stop=stop, rows=result["updates"] * 64)
                data["educational_mix"] = dict(self.educational_mix, start=start, stop=stop)
            lineage = dict(parent_step=self.parent_step, parent_run_id=arm["run_id"],
                parent_resolved_sha=arm["resolved_sha"], parent_trainer_commit=result["model"]["commit"],
                parent_checkpoint_sha256=sha256_file(stage / checkpoint(self.parent_step)))
            result["looks"] = self.looks
            if result.get("variant") == "klm-kd":
                # End the pilot on its original pack. Removing the teacher and
                # restoring the looks must reproduce the entire clean recipe.
                dist = result.pop("distillation")
                if (self.looks != [256, 8192]
                        or self.matched != dict(tokenizer="klm4k", path=data["path"],
                                                manifest_sha256=result["data_sha"])
                        or self.control_arm_id != dist["control_arm_id"]
                        or receipt.get("kd", {}).get("config_sha256") != dist["config_sha256"]):
                    raise ValueError("Expected the KLM pilot and its unchanged matched pack")
                result["variant"] = "ce"
                if run_id_of(result) != self.control_arm_id:
                    raise ValueError("KD continuation differs from the original CE control")
                lineage["parent_kd_config_sha256"] = dist["config_sha256"]
            elif self.matched is not None:
                from n1data.matched import bind
                bind(result, self.matched, self.parent_step)
            else:
                lineage["schedule_tail"] = dict(kind="wsd-linear", decay_start=self.parent_step,
                                                decay_updates=self.decay_updates)
            result["lineage"] = lineage
            result["run_id"] = run_id_of(result)
            return result, arm["graph"]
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
        if self.micro_rows is not None:
            if type(self.micro_rows) is not int or self.micro_rows <= 0 or data["global_rows"] % self.micro_rows:
                raise ValueError("micro_rows must divide the global batch")
            data["micro_rows"] = self.micro_rows
            if "T64_MICRO_ROWS" in self.env and env.get("T64_MICRO_ROWS") != str(self.micro_rows):
                raise ValueError("T64_MICRO_ROWS conflicts with the recipe micro_rows")
            env["T64_MICRO_ROWS"] = str(self.micro_rows)
        if data["context"] != 512 or env.get("T64_CONTEXT") != "512":
            raise ValueError("Long runs use 512 positions")
        if "T64_ENGRAM_O3_BITS" not in env or env.get("T64_MICRO_ROWS", str(data["micro_rows"])) != str(data["micro_rows"]):
            raise ValueError("Set the order-three bank size and use the loader's micro_rows")
        data.pop("splice", None)
        data.pop("qa_overlay_sha256", None)
        if self.matched is not None:
            from n1data.matched import bind
            bind(result, self.matched)
        if self.finish:
            self._attach_finish(result)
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
    if step == recipe.parent_step:
        raise ValueError("A pinned parent is read only")
    previous = recipe.previous(step)
    if not (out / "receipt.json").exists():
        if previous and recipe.review is not None:
            progress_review.check(root, previous, step)
        args = [python, "-B", "-m", "training.fit", "--world", "1", "--arm-dir", str(root / "arm"),
                "--output", str(out), "--l1", recipe.l1 or str(L1), "--data", data["path"], "--stop-after", str(step)]
        if recipe.kd is not None:
            args.extend(["--kd", recipe.kd["path"]])
        if previous:
            parent = progress_review.stage_path(root, previous, recipe.parent_step)
            if previous == recipe.parent_step:
                args.append("--pinned-parent")
            if not (out / "steps.jsonl").exists():
                bind_trace(out / "steps.jsonl", parent / "steps.jsonl", previous)
            args.extend(["--resume", str(parent / checkpoint(previous))])
        subprocess.run(args, env=env, check=True)
    digest = splice_digest(data["splice"]) if "splice" in data else resolved["data_sha"]
    if "educational_mix" in data:
        digest = data["educational_mix"]["manifest_sha256"]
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
