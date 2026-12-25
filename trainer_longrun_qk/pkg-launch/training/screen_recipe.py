"""Prepare fresh matched RTX 3070 screen arms and operator inputs without training."""
from __future__ import annotations

import copy
from pathlib import PurePosixPath
import json
from pathlib import Path
import re

from .identity import atomic_json, atomic_write, check_arm, run_id_of, sha256_file
from .profile_study import CARDS, SHAPES

CARD = "3070"
LOOKS = [2048, 4096]
STOP = 4096
_GRID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_REVISION = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_ARM_ID = re.compile(r"[0-9a-f]{64}")
_CLEARED = ("T64_ATTN_GATE", "T64_ATTN_GATE_START", "T64_RAGGED_LAYOUT",
            "T64_MUON_FUSED_FP32", "T64_ROWADAM_COMPACT", "T64_RAGGED_COMPACT_TILES", "T64_RAGGED_FUSED_SILU")
# Profile records, lineage and old screen declarations are not part of a fresh screen recipe.
_DROPPED = {"profile", "lineage", "continuation", "study", "role", "comparison",
            "control_run_id", "control_arm_id", "looks", "stop", "diagnostic", "diagnostics"}


def _relative(value, where):
    if (not isinstance(value, str) or not value or re.search(r"[\s\\\x00-\x1f\x7f]", value)):
        raise ValueError(f"{where} must be a non-empty relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or value.startswith("//") or path.as_posix() != value:
        raise ValueError(f"{where} must be a canonical relative POSIX path")
    return value


def resolve_arm(base, shape, revision):
    """Return preserved graph bytes and a fresh recipe derived from an adopted 3070 arm."""
    if shape not in SHAPES:
        raise ValueError("Expected shape wide or cur")
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise ValueError("revision must be a full lowercase Git object ID")
    arm = check_arm(Path(base))
    source = arm["resolved"]
    w, s = CARDS[CARD], SHAPES[shape]
    recipe = copy.deepcopy(source)
    for key in _DROPPED:
        recipe.pop(key, None)
    for key in [key for key in recipe if key.startswith("parent_")]:
        recipe.pop(key)
    if not isinstance(recipe.get("model"), dict):
        raise ValueError("Base arm has no model record")
    recipe["model"]["commit"] = revision
    if recipe["model"].get("tag") == "profile":
        recipe["model"]["tag"] = "screen"
    recipe["commit"] = revision
    recipe["arm"] = arm["arm"]
    recipe["graph_sha"] = arm["graph_sha"]
    env = dict(recipe["env"])
    for key in [key for key in env if key.startswith(("T64S_", "TENSOR64_"))]:
        env.pop(key)
    for key in _CLEARED:
        env.pop(key, None)
    env.update(
        T64_EXPERTS=str(s.experts), T64_EXPERT_HIDDEN=str(s.hidden),
        T64_HYBRID_SHARED=str(s.hidden // 2), T64_TOPK=str(s.topk),
        T64_EXPERT_GAIN=s.gain, T64_MICRO_ROWS=str(w.micro),
        T64_ENGRAM_O3_BITS=str(w.o3_bits), T64_RAGGED_LAYOUT="compact",
        T64_RAGGED_FUSED_SILU="1", T64_COMPILE_VISIT="1",
        T64_COMPILE_ROUTE="1", T64_ROUTE_ALL="1",
    )
    if w.micro == 8:
        env["T64_ROWADAM_COMPACT"] = "1"
    if s.gate:
        env.update(T64_ATTN_GATE="head", T64_ATTN_GATE_START="fresh", T64_RAGGED_COMPACT_TILES="1")
    recipe["env"] = env
    recipe["data"] = dict(recipe["data"], micro_rows=w.micro)
    if type(recipe.get("updates")) is not int or recipe["updates"] < STOP:
        raise ValueError(f"Base arm update horizon is shorter than {STOP}")
    recipe["run_id"] = run_id_of(recipe)
    return arm["graph"], recipe


class Screens:
    """Declarative screen set. Paths are relative to the Snakemake working directory."""

    def __init__(self, base, revision, screens, code_dir=None):
        if not isinstance(base, str) or not base:
            raise ValueError("base must be a path to the adopted 3070 arm folder")
        if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
            raise ValueError("revision must be a full lowercase Git object ID")
        if not isinstance(screens, dict) or not screens:
            raise ValueError("screens must declare at least one screen")
        self.base = base
        self.revision = revision
        default_code = _relative(code_dir, "code_dir") if code_dir is not None else None
        self.screens = {}
        for name, spec in screens.items():
            if not isinstance(name, str) or not _GRID.fullmatch(name):
                raise ValueError(f"Invalid screen name {name!r}")
            if not isinstance(spec, dict):
                raise ValueError(f"{name}: screen entry must be a mapping")
            unknown = set(spec) - {"shape", "role", "comparison", "code_dir", "control", "control_arm_id"}
            if unknown:
                raise ValueError(f"{name}: unknown keys {sorted(unknown)}")
            shape = spec.get("shape")
            if shape not in SHAPES:
                raise ValueError(f"{name}: shape must be wide or cur")
            role = spec.get("role")
            if role not in ("control", "treatment"):
                raise ValueError(f"{name}: role must be control or treatment")
            comparison = spec.get("comparison")
            if not isinstance(comparison, str) or not comparison.strip() or "\n" in comparison:
                raise ValueError(f"{name}: comparison must be a non-empty line")
            screen_code = spec.get("code_dir", default_code)
            if screen_code is None:
                raise ValueError(f"{name}: code_dir is required")
            screen_code = _relative(screen_code, f"{name}.code_dir")
            control = spec.get("control")
            if control is not None and (not isinstance(control, str) or not control):
                raise ValueError(f"{name}: control must name a declared control screen")
            control_arm_id = spec.get("control_arm_id")
            if control_arm_id is not None and (
                    not isinstance(control_arm_id, str) or not _ARM_ID.fullmatch(control_arm_id)):
                raise ValueError(f"{name}: control_arm_id must be a 64-character recipe run_id")
            if role == "control":
                if control is not None or control_arm_id is not None:
                    raise ValueError(f"{name}: a control does not name a control")
            elif control is None and control_arm_id is None:
                raise ValueError(f"{name}: a treatment needs control or control_arm_id")
            self.screens[name] = dict(shape=shape, role=role, comparison=comparison,
                                      code_dir=screen_code, control=control,
                                      control_arm_id=control_arm_id)
        for name, spec in self.screens.items():
            control = spec["control"]
            if control is not None and (control not in self.screens or self.screens[control]["role"] != "control"):
                raise ValueError(f"{name}: unknown control screen {control!r}")

    @property
    def outputs(self):
        files = ("arm/resolved.json", "arm/model.keras.json", "next.json", "next.sha256", "run_id", "code-dir")
        return [f"{name}/{kind}" for name in sorted(self.screens) for kind in files]

    def prepare(self, root):
        """Write only new screen outputs under root and return each screen's recipe run_id."""
        root = Path(root)
        resolved = {}
        graphs = {}
        for name in sorted(self.screens):
            graph, recipe = resolve_arm(self.base, self.screens[name]["shape"], self.revision)
            graphs[name], resolved[name] = graph, recipe
        run_ids = {}
        for name, spec in self.screens.items():
            arm_id = spec["control_arm_id"]
            if spec["control"] is not None:
                matched = resolved[spec["control"]]["run_id"]
                if arm_id is not None and arm_id != matched:
                    raise ValueError(f"{name}: control_arm_id differs from prepared control {spec['control']!r}")
                arm_id = matched
            run_ids[name] = arm_id
        for name in sorted(self.screens):
            spec = self.screens[name]
            recipe = resolved[name]
            folder = root / name
            arm_dir = folder / "arm"
            atomic_write(arm_dir / "model.keras.json", graphs[name])
            atomic_json(arm_dir / "resolved.json", recipe)
            check_arm(arm_dir, recipe["run_id"])
            next_doc = dict(env=recipe["env"], looks=list(LOOKS), stop=STOP, parent_step=None,
                            role=spec["role"], comparison=spec["comparison"])
            if spec["role"] == "treatment":
                next_doc["control_arm_id"] = run_ids[name]
            atomic_json(folder / "next.json", next_doc)
            digest = sha256_file(folder / "next.json")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("zhash returned an invalid digest for next.json")
            atomic_write(folder / "next.sha256", f"{digest}  next.json\n".encode())
            atomic_write(folder / "run_id", (recipe["run_id"] + "\n").encode())
            atomic_write(folder / "code-dir", (spec["code_dir"] + "\n").encode())
        return {name: resolved[name]["run_id"] for name in sorted(self.screens)}
