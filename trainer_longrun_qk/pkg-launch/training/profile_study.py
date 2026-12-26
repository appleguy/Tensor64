"""Resolve a layout study from one adopted control. Coordinator imports no trainer."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from typing import Literal

from .identity import atomic_json, atomic_write, check_arm, run_id_of, sha256_file

PACKAGE = Path(__file__).resolve().parents[1]
L1 = PACKAGE.parent / "work/trainer_core/l1"
TOOLS = PACKAGE.parents[1] / "tools"


@dataclass(frozen=True)
class Window:
    micro: int
    o3_bits: int
    skip: int
    clean: int
    events: int
    trace: int
    stop: int


CARDS = {"3070": Window(8, 20, 6, 12, 3, 2, 2048),
         "4090": Window(32, 22, 16, 32, 8, 3, 8192)}


@dataclass(frozen=True)
class Shape:
    experts: int
    hidden: int
    topk: int
    gain: str
    gate: bool


SHAPES = {"wide": Shape(64, 256, 8, "2.828", True),
          "cur": Shape(128, 128, 16, "5.657", False)}
MODES = {"ctl": {}, "compact": {"T64_RAGGED_LAYOUT": "compact"},
         "transpose": {"T64_RAGGED_LAYOUT": "transpose"}, "retain": {"T64_RAGGED_LAYOUT": "retain"},
         "muon": {"T64_MUON_FUSED_FP32": "1"},
         "compact-tiles": {"T64_RAGGED_LAYOUT": "compact", "T64_RAGGED_COMPACT_TILES": "1"},
         "fused-silu": {"T64_RAGGED_FUSED_SILU": "1"},
         "wg-split": {"T64_RAGGED_WG_SPLIT": "1"}}


@dataclass(frozen=True)
class Study:
    card: Literal["3070", "4090"]
    base: str
    python: str
    revision: str
    candidates: list[str]
    shapes: list[str]
    kernels: bool = False
    fused_first: bool = False
    parent_checkpoint: str | None = None
    parent_trace: str | None = None
    parent_step: int | None = None
    l1: str | None = None

    def __post_init__(self):
        if self.card not in CARDS or not self.shapes or not set(self.shapes) <= SHAPES.keys():
            raise ValueError("Expected card 3070 or 4090 and shapes wide or cur")
        if not self.candidates or not set(self.candidates) <= MODES.keys() - {"ctl"}:
            raise ValueError("Choose compact, transpose, retain or muon. Control is automatic.")
        if "compact-tiles" in self.candidates and (self.card != "3070" or self.shapes != ["wide"] or self.candidates != ["compact-tiles"]):
            raise ValueError("compact-tiles uses the wide 3070 matched compact study")
        if "fused-silu" in self.candidates and (len(self.shapes) != 1 or self.candidates != ["fused-silu"] or self.kernels):
            raise ValueError("fused-silu uses one matched shape and no kernel sweep")
        if "retain" in self.candidates and self.shapes != ["wide"]:
            raise ValueError("Use shapes=['wide'] for the top-8 retain experiment")
        if "wg-split" in self.candidates and (self.candidates != ["wg-split"] or self.shapes != ["cur"]
                                             or self.card != "4090" or self.kernels):
            raise ValueError("wg-split uses one current compact M1-3P pair on 4090")
        if not isinstance(self.kernels, bool):
            raise ValueError("kernels must be a boolean")
        if not isinstance(self.fused_first, bool) or (self.fused_first and self.candidates != ["fused-silu"]):
            raise ValueError("fused_first requires the fused-silu study")
        parent = (self.parent_checkpoint, self.parent_trace, self.parent_step, self.l1)
        if any(value is not None for value in parent):
            if (not all(value is not None for value in parent) or self.card != "4090"
                    or self.shapes != ["cur"] or self.candidates != ["compact"]
                    or self.kernels or self.fused_first
                    or type(self.parent_step) is not int or self.parent_step <= 0):
                raise ValueError("A parent profile needs checkpoint, trace, step and l1 for the current 4090 compact pair")

    def prepare(self, shape, mode, folder):
        arm = check_arm(Path(self.base))
        recipe = arm["resolved"]
        w = CARDS[self.card]
        if self.parent_checkpoint is not None:
            return self.prepare_parent(arm, shape, mode, folder)
        env = recipe["env"]
        if self.candidates == ["wg-split"]:
            expected = dict(T64_M1="1", T64_PASSES="3", T64_EXPERTS="128", T64_EXPERT_HIDDEN="128",
                            T64_HYBRID_SHARED="64", T64_TOPK="16", T64_TILE="1", T64_RAGGED_LAYOUT="compact",
                            T64_RAGGED_TUNE="1", T64_EXPERT_BF16_CACHE="1", T64_COMPILE_VISIT="1")
            if (any(env.get(key) != value for key, value in expected.items())
                    or [recipe["data"][key] for key in ("global_rows", "context", "micro_rows")] != [64, 512, 32]
                    or recipe.get("lineage") or env.get("T64_RAGGED_WG_SPLIT", "0") != "0"):
                raise ValueError("wg-split requires the unmodified fresh M1-3P compact control")
        else:
            self.set_shape(recipe, w, shape, mode)
        env.update(MODES[mode])
        return self.write_fresh(arm, shape, mode, folder, w)

    def set_shape(self, recipe, w, shape, mode):
        s = SHAPES[shape]
        env = recipe["env"]
        for key in ("T64_ATTN_GATE", "T64_ATTN_GATE_START", "T64_RAGGED_LAYOUT", "T64_RAGGED_WG_SPLIT",
                    "T64_MUON_FUSED_FP32", "T64_ROWADAM_COMPACT", "T64_RAGGED_COMPACT_TILES",
                    "T64_RAGGED_FUSED_SILU"):
            env.pop(key, None)
        env.update(T64_EXPERTS=str(s.experts), T64_EXPERT_HIDDEN=str(s.hidden),
                   T64_HYBRID_SHARED=str(s.hidden // 2), T64_TOPK=str(s.topk),
                   T64_EXPERT_GAIN=s.gain, T64_MICRO_ROWS=str(w.micro),
                   T64_ENGRAM_O3_BITS=str(w.o3_bits))
        if w.micro == 8:
            env["T64_ROWADAM_COMPACT"] = "1"
        if s.gate:
            env.update(T64_ATTN_GATE="head", T64_ATTN_GATE_START="fresh")
        if self.candidates == ["compact-tiles"] and mode == "ctl":
            env["T64_RAGGED_LAYOUT"] = "compact"
        if self.candidates == ["fused-silu"]:
            env.update(T64_RAGGED_LAYOUT="compact", T64_COMPILE_VISIT="1")
            if self.card == "3070" and shape == "wide":
                env["T64_RAGGED_COMPACT_TILES"] = "1"
            recipe["seed"] = 73
        recipe["data"]["micro_rows"] = w.micro

    def write_fresh(self, arm, shape, mode, folder, w):
        recipe = arm["resolved"]
        # Profiling starts fresh, including on a base whose first look was later.
        stop = min(w.stop, recipe["updates"])
        window = w.skip + w.clean + w.events + w.trace + 2  # final two memory samples
        if stop <= window:
            raise ValueError("Base schedule ends inside the measurement window")
        recipe["looks"] = [stop]
        every = recipe["execution"]["checkpoint_every"]
        if every <= window or every > stop:
            recipe["execution"]["checkpoint_every"] = stop
        recipe.pop("lineage", None)
        recipe["model"].update(commit=self.revision, tag="profile")
        recipe.update(commit=self.revision, profile=dict(card=self.card, shape=shape, mode=mode,
                                                       base_run_id=arm["run_id"],
                                                       declared_revision=self.revision,
                                                       profiler_sha256=sha256_file(TOOLS / "profile_training.py")))
        recipe["run_id"] = run_id_of(recipe)
        atomic_write(folder / "model.keras.json", arm["graph"])
        atomic_json(folder / "resolved.json", recipe)
        return recipe

    def prepare_parent(self, arm, shape, mode, folder):
        """Issue a diagnostic child without changing the parent's training recipe."""
        recipe = arm["resolved"]
        info, env = recipe["data"], recipe["env"]
        if (shape != "cur" or mode not in ("ctl", "compact") or recipe["seed"] != 73
                or info["global_rows"] != 64 or info["micro_rows"] != 32 or info["context"] != 512
                or env.get("T64_COMPILE_VISIT") != "1"
                or self.parent_step not in recipe["looks"]):
            raise ValueError("Parent recipe differs from the current 4090 profile")
        expected = dict(T64_EXPERTS="128", T64_EXPERT_HIDDEN="128", T64_TOPK="16",
                        T64_HYBRID_SHARED="64", T64_COMPILE_ROUTE="1",
                        T64_ROUTE_ALL="1", T64_RAGGED_TUNE="1", T64_EXPERT_BF16_CACHE="1")
        for name, value in expected.items():
            if env.get(name) != value:
                raise ValueError(f"Parent recipe {name} is {env.get(name)!r}, expected {value!r}")
        if env.get("T64_ATTN_GATE", "0") not in ("0", "none"):
            raise ValueError("Parent recipe has an attention gate")
        index = recipe["looks"].index(self.parent_step)
        if index + 1 >= len(recipe["looks"]):
            raise ValueError("Parent has no following stage")
        stop = recipe["looks"][index + 1]
        w = CARDS[self.card]
        if stop <= self.parent_step + w.skip + w.clean + w.events + w.trace + 2:
            raise ValueError("Profile window reaches the parent stage stop")
        old_lineage = recipe.get("lineage") or {}
        lineage = dict(parent_run_id=arm["run_id"], parent_resolved_sha=arm["resolved_sha"],
                       parent_step=self.parent_step, parent_checkpoint_sha256=sha256_file(Path(self.parent_checkpoint)),
                       parent_trainer_commit=recipe["model"]["commit"])
        if "schedule_tail" in old_lineage:
            lineage["schedule_tail"] = old_lineage["schedule_tail"]
        recipe["lineage"] = lineage
        env.pop("T64_RAGGED_LAYOUT", None)
        env.update(MODES[mode])
        recipe["profile"] = dict(card=self.card, shape=shape, mode=mode, base_run_id=arm["run_id"],
                                 declared_revision=self.revision,
                                 profiler_sha256=sha256_file(TOOLS / "profile_training.py"))
        recipe["run_id"] = run_id_of(recipe)
        atomic_write(folder / "model.keras.json", arm["graph"])
        atomic_json(folder / "resolved.json", recipe)
        return recipe

    def invoke(self, *args, **settings):
        env = os.environ.copy()
        env.pop("TENSOR64_CONTROL_RUN_ID", None)
        env.pop("TENSOR64_CONTROL_ARM_ID", None)
        env.update(settings)
        env.setdefault("KERAS_BACKEND", "torch")
        env.setdefault("T64_MLFLOW_EXPERIMENT", "Tensor64 N1 continuation")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PACKAGE), str(TOOLS.parent),
                                                        env.get("PYTHONPATH"))))
        subprocess.run([self.python, "-B", *map(str, args)], env=env, check=True)

    def profile(self, shape, mode, folder, control):
        w = CARDS[self.card]
        arm = folder / "arm"
        recipe = check_arm(arm)["resolved"]
        parent = json.loads(control.read_text())["mlflow_run_id"] if control else ""
        extra = []
        if self.parent_checkpoint is not None:
            from .trace import bind
            out = folder / "run"
            # Snakemake creates the directory for steps.jsonl and identity.json
            # before entering the rule. Only an empty, local directory is fresh.
            if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
                raise RuntimeError("Use a fresh profile output after an interrupted diagnostic")
            out.mkdir(parents=True, exist_ok=True)
            bind(out / "steps.jsonl", Path(self.parent_trace), self.parent_step)
            extra = ["--resume", self.parent_checkpoint, "--pinned-parent"]
        stop = (recipe["looks"][recipe["looks"].index(self.parent_step) + 1]
                if self.parent_checkpoint is not None else recipe["looks"][0])
        self.invoke(TOOLS / "profile_training.py", "--out", folder,
                    "--skip", w.skip, "--clean", w.clean, "--events", w.events, "--trace", w.trace,
                    "--", "--arm-dir", arm, "--output", folder / "run", "--l1", self.l1 or L1,
                    "--data", recipe["data"]["path"], "--stop-after", stop, *extra,
                    T64S_PAIR_STATE="1", TENSOR64_ROLE="diagnostic", TENSOR64_CONTROL_RUN_ID=parent,
                    TENSOR64_COMPARISON=f"layout {self.card}/{shape}/{mode} {self.revision}",
                    RECOVERY_ROOT=str(folder / "recovery"))

    def bench(self, shape, dest):
        w, s = CARDS[self.card], SHAPES[shape]
        if self.candidates == ["compact-tiles"]:
            self.invoke(TOOLS / "trainspeed/ragged_bench.py", "--l1", L1, "--out", dest,
                        "--experts", s.experts, "--hidden", s.hidden, "--shared-up", s.hidden // 2,
                        "--topk", s.topk, "--tokens", 512 * w.micro, "--calls-per-refresh", 3 * 64 // w.micro,
                        "--compact-combined")
            return
        layouts = ["0", *(m for m in self.candidates if "T64_RAGGED_LAYOUT" in MODES[m])]
        self.invoke(TOOLS / "trainspeed/ragged_bench.py", "--l1", L1, "--out", dest,
                    "--experts", s.experts, "--hidden", s.hidden, "--shared-up", s.hidden // 2,
                    "--topk", s.topk, "--tokens", 512 * w.micro, "--calls-per-refresh", 3 * 64 // w.micro,
                    "--layouts", ",".join(layouts))


def compare(control, candidate, output, kernel=None):
    """Publish against the measured treatment. Replaying this step needs no GPU."""
    from tools.trainspeed.compare_updates import compare as paired
    from . import mlflow_hook

    for folder in (control, candidate):
        out = folder / "run"
        if (out / mlflow_hook.MARKER).exists() and not mlflow_hook.recover(out):
            raise RuntimeError(f"Replay tracking from {out} before pairing")
    result = paired(control, candidate)
    mlflow_hook.log_profile_pair(candidate / "run", result, kernel)
    atomic_json(output, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Attach paired diagnostics to the measured MLflow run")
    cli.add_argument("control", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("kernel", type=Path, nargs="?")
    compare(**vars(cli.parse_args()))
