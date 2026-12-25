"""Tiny CPU fixtures for the 3070 screen recipe. No training, data or tracking."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from training.identity import atomic_json, check_arm, run_id_of
from training.profile_study import PACKAGE, SHAPES
from training.screen_recipe import Screens, resolve_arm

BASE = PACKAGE / "inputs/ctrl"
REV = "e" * 40


def fixture_base(tmp_path, mutate=True):
    base = tmp_path / "base"
    base.mkdir()
    shutil.copyfile(BASE / "model.keras.json", base / "model.keras.json")
    data = json.loads((BASE / "resolved.json").read_bytes())
    if mutate:
        data["env"].update(
            T64_RAGGED_TUNE="1", T64_EXPERT_BF16_CACHE="1", T64_DATA_PREFETCH="1",
            T64_FLEX_ATTN="1", T64_COMPILE_VISIT="0", T64_MUON_FAST="1",
            T64_RAGGED_LAYOUT="transpose", T64_MUON_FUSED_FP32="1", T64_RAGGED_COMPACT_TILES="1", T64_RAGGED_FUSED_SILU="0",
            T64_ATTN_GATE="head", T64_ATTN_GATE_START="graft",
            T64_ROWADAM_COMPACT="0", T64S_PAIR_STATE="1",
        )
        data["profile"] = {"shape": "old"}
        data["lineage"] = {"parent_run_id": "old", "parent_step": 4}
        data["role"] = "diagnostic"
        data["comparison"] = "old"
        data["control_run_id"] = "a" * 32
        data["control_arm_id"] = "b" * 64
        data["looks"] = [1, 2]
        data["stop"] = 2
        data["parent_run_id"] = "old"
        data["model"]["tag"] = "profile"
        data["run_id"] = run_id_of(data)
    atomic_json(base / "resolved.json", data)
    check_arm(base)
    return base


def config(base):
    return dict(
        base=str(base), revision=REV,
        screens={
            "ctl64": dict(shape="cur", role="control", comparison="wide-gate-4096",
                          code_dir="code-cur"),
            "w64x256-gate": dict(shape="wide", role="treatment", comparison="wide-gate-4096",
                                 code_dir="code-wide", control="ctl64"),
        },
    )


def test_prepare_matched_pair(tmp_path):
    base = fixture_base(tmp_path)
    source = json.loads((base / "resolved.json").read_bytes())
    graph = (base / "model.keras.json").read_bytes()
    root = tmp_path / "out"
    ids = Screens(**config(base)).prepare(root)
    assert set(ids) == {"ctl64", "w64x256-gate"} and len(set(ids.values())) == 2
    for name, shape in (("ctl64", "cur"), ("w64x256-gate", "wide")):
        folder = root / name
        arm = check_arm(folder / "arm", ids[name])
        recipe = arm["resolved"]
        env = recipe["env"]
        spec = SHAPES[shape]
        assert arm["graph"] == graph
        assert recipe["run_id"] == ids[name] == run_id_of(recipe)
        assert recipe["commit"] == recipe["model"]["commit"] == REV
        assert recipe["model"]["tag"] != "profile"
        assert "profile" not in recipe and "lineage" not in recipe
        for key in ("role", "comparison", "control_run_id", "control_arm_id", "looks", "stop", "parent_run_id"):
            assert key not in recipe
        assert int(env["T64_MICRO_ROWS"]) == recipe["data"]["micro_rows"] == 8
        assert env["T64_ENGRAM_O3_BITS"] == "20"
        assert env["T64_ROWADAM_COMPACT"] == "1"
        assert env["T64_RAGGED_LAYOUT"] == "compact"
        assert env["T64_EXPERTS"] == str(spec.experts)
        assert env["T64_EXPERT_HIDDEN"] == str(spec.hidden)
        assert env["T64_HYBRID_SHARED"] == str(spec.hidden // 2)
        assert env["T64_TOPK"] == str(spec.topk)
        assert env["T64_EXPERT_GAIN"] == spec.gain
        assert (env.get("T64_RAGGED_COMPACT_TILES") == "1") == spec.gate
        assert env["T64_RAGGED_FUSED_SILU"] == "1"
        assert (env.get("T64_ATTN_GATE") == "head") == spec.gate
        assert (env.get("T64_ATTN_GATE_START") == "fresh") == spec.gate
        for key in ("T64_RAGGED_TUNE", "T64_EXPERT_BF16_CACHE", "T64_DATA_PREFETCH",
                    "T64_FLEX_ATTN", "T64_COMPILE_VISIT", "T64_COMPILE_ROUTE",
                    "T64_ROUTE_ALL", "T64_MUON_FAST"):
            assert env[key] == "1"
        for key in ("T64_MUON_FUSED_FP32", "T64S_PAIR_STATE"):
            assert key not in env
        assert recipe["data"] == dict(source["data"], micro_rows=8)
        for key in ("optimizer", "execution", "outputs", "seed", "updates", "data_sha", "graph_sha", "arm"):
            assert recipe[key] == source[key]
        next_doc = json.loads((folder / "next.json").read_bytes())
        assert next_doc == dict(
            env=env, looks=[2048, 4096], stop=4096, parent_step=None,
            role="control" if name == "ctl64" else "treatment",
            comparison="wide-gate-4096",
            **({"control_arm_id": ids["ctl64"]} if name == "w64x256-gate" else {}))
        assert "control_run_id" not in next_doc
        digest = subprocess.check_output(["zhash", str(folder / "next.json")], text=True).split()[0]
        assert (folder / "next.sha256").read_text() == f"{digest}  next.json\n"
        assert (folder / "run_id").read_text() == ids[name] + "\n"
        assert (folder / "code-dir").read_text() == ("code-cur" if name == "ctl64" else "code-wide") + "\n"
    again = Screens(**config(base)).prepare(tmp_path / "again")
    assert again == ids
    for name in ids:
        for relative in ("arm/resolved.json", "arm/model.keras.json", "next.json",
                         "next.sha256", "run_id", "code-dir"):
            assert (root / name / relative).read_bytes() == (tmp_path / "again" / name / relative).read_bytes()


def test_explicit_control_and_validation(tmp_path):
    base = fixture_base(tmp_path)
    explicit = "c" * 64
    screens = Screens(
        base=str(base), revision=REV, code_dir="code",
        screens={"w": dict(shape="wide", role="treatment", comparison="cmp",
                           control_arm_id=explicit)})
    ids = screens.prepare(tmp_path / "explicit")
    next_doc = json.loads((tmp_path / "explicit/w/next.json").read_bytes())
    assert next_doc["control_arm_id"] == explicit != ids["w"]
    assert next_doc["looks"] == [2048, 4096] and next_doc["stop"] == 4096
    assert "control_run_id" not in next_doc

    _, recipe = resolve_arm(base, "wide", REV)
    assert recipe["env"]["T64_ATTN_GATE"] == "head"
    for bad in (
        dict(base=str(base), revision=REV, screens={}),
        dict(base=str(base), revision="e" * 39, screens={"a": dict(shape="cur", role="control", comparison="c", code_dir="code")}),
        dict(base=str(base), revision=REV, screens={"a": dict(shape="big", role="control", comparison="c", code_dir="code")}),
        dict(base=str(base), revision=REV, screens={"a": dict(shape="cur", role="treatment", comparison="c", code_dir="code")}),
        dict(base=str(base), revision=REV, screens={"a": dict(shape="cur", role="control", comparison="c", code_dir="code", control_arm_id="d" * 64)}),
        dict(base=str(base), revision=REV, screens={"a": dict(shape="cur", role="control", comparison="c", code_dir="../code")}),
        dict(base=str(base), revision=REV, screens={"a": dict(shape="cur", role="control", comparison="c", code_dir="code"),
                                                    "b": dict(shape="wide", role="treatment", comparison="c", control_arm_id="d" * 32)}),
        dict(base=str(base), revision=REV, screens={"a": dict(shape="cur", role="treatment", comparison="c", code_dir="code", control="b"),
                                                    "b": dict(shape="wide", role="treatment", comparison="c", code_dir="code", control_arm_id="d" * 64)}),
    ):
        with pytest.raises(ValueError):
            Screens(**bad)
    mismatch = Screens(
        base=str(base), revision=REV,
        screens={"a": dict(shape="cur", role="control", comparison="c", code_dir="code"),
                 "b": dict(shape="wide", role="treatment", comparison="c", code_dir="code",
                           control="a", control_arm_id="d" * 64)})
    with pytest.raises(ValueError):
        mismatch.prepare(tmp_path / "mismatch")
    with pytest.raises(ValueError):
        resolve_arm(base, "wide", "short")
