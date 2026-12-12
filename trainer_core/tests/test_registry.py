from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

import experiments.t64_quality.t64cs_hybrid as H
from trainer_core import registry as R
from trainer_core.tests._tiny import tiny_res


def test_reference_registered_for_every_op():
    R._load_kernels()
    for op in R.OPS:
        names = [v.name for v in R.REGISTRY.variants(op)]
        assert "reference" in names, (op, names)


def test_import_does_not_patch_the_model():
    import importlib
    import trainer_core.model as M
    before_pool = H.StreamedExpertPool.forward
    before_attn = H.attention
    importlib.reload(M)
    assert H.StreamedExpertPool.forward is before_pool
    assert H.attention is before_attn
    model = M.build_model(dict(__import__("trainer_core.tests._tiny", fromlist=["TINY_ARCH"]).TINY_ARCH),
                          vocab=128)
    assert not hasattr(model.blocks[0].attn, "_opt_attention")
    assert model.engram.lookup is not None


def test_pin_and_fallback_reasons():
    R._load_kernels()
    shape = {"device": "cpu", "top_k": 1}
    v, why = R.REGISTRY.choose("expert_dispatch", shape, pin="fast", torch_version="2.14")
    assert v.name == "fast" and why.startswith("pinned")
    v, why = R.REGISTRY.choose("expert_dispatch", dict(shape, top_k=2), pin="fast", torch_version="2.14")
    assert v.name == "reference" and "does not apply" in why
    v, why = R.REGISTRY.choose("expert_dispatch", shape, pin="nope", torch_version="2.14")
    assert v.name == "reference" and "not registered" in why


def test_saved_winner_is_used_and_bad_winner_falls_back():
    R._load_kernels()
    res = tiny_res()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"{res.shape_key}-cpu-torch2.14.json"
        p.write_text(json.dumps({"ops": {"sparse_adam": {"choice": "stacked"}}}))
        plan = R.resolve_plan(res, winner_dir=Path(td), torch_version="2.14",
                              adopt=["sparse_adam"])
        assert plan["sparse_adam"]["name"] == "stacked"
        # attention is a staged op: its winner is ignored unless adopted.
        p.write_text(json.dumps({"ops": {"attention": {"choice": "sdpa_gqa"}}}))
        plan = R.resolve_plan(res, winner_dir=Path(td), torch_version="2.14")
        assert plan["attention"]["name"] == "reference"
        assert "opt-in" in plan["attention"]["reason"]
        plan = R.resolve_plan(res, winner_dir=Path(td), torch_version="2.14",
                              adopt=["attention"])
        assert plan["attention"]["name"] == "sdpa_gqa"
        p.write_text(json.dumps({"ops": {"attention": {"choice": "nope"}}}))
        plan = R.resolve_plan(res, winner_dir=Path(td), torch_version="2.14",
                              adopt=["attention"])
        assert plan["attention"]["name"] == "reference"


def test_chunked_ce_falls_back_under_compile():
    """Sol's check: the chunked linear CE is not an automatic win under compile."""
    R._load_kernels()
    res = tiny_res(compile=True)
    winner = {"ops": {"cross_entropy": {"choice": "chunked"}}}
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / f"{res.shape_key}-cpu-torch2.14.json").write_text(json.dumps(winner))
        plan = R.resolve_plan(res, winner_dir=Path(td), torch_version="2.14",
                              adopt=["cross_entropy"])
        assert plan["cross_entropy"]["name"] == "reference"
        assert "compile=False" in plan["cross_entropy"]["reason"]
    res = tiny_res(compile=False)
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / f"{res.shape_key}-cpu-torch2.14.json").write_text(json.dumps(winner))
        plan = R.resolve_plan(res, winner_dir=Path(td), torch_version="2.14",
                              adopt=["cross_entropy"])
        assert plan["cross_entropy"]["name"] == "chunked"


def test_uncapped_dispatch_is_default_and_capped_stays_selectable():
    """Owner order: no capacity cap by default; capped fast/reference remain
    selectable for comparison, and a stale capped winner cannot revert it."""
    R._load_kernels()
    res = tiny_res()
    plan = R.resolve_plan(res)
    assert plan["expert_dispatch"]["name"] == "nocap"
    assert "uncapped" in plan["expert_dispatch"]["reason"]
    for name in ("fast", "reference"):
        plan = R.resolve_plan(res, pins={"expert_dispatch": name})
        assert plan["expert_dispatch"]["name"] == name
    # recipe override for a comparison run
    res.recipe["kernel_defaults"] = {"expert_dispatch": "fast"}
    assert R.resolve_plan(res)["expert_dispatch"]["name"] == "fast"
    # top-k > 1 is outside the uncapped chunk plan: reference
    res = tiny_res()
    res.arch["top_k"] = 2
    assert R.resolve_plan(res)["expert_dispatch"]["name"] == "reference"


def test_stale_capped_winner_does_not_revert_the_uncapped_default():
    R._load_kernels()
    res = tiny_res()
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / f"{res.shape_key}-cpu-torch2.14.json").write_text(
            json.dumps({"ops": {"expert_dispatch": {"choice": "fast"}}}))
        plan = R.resolve_plan(res, winner_dir=Path(td), torch_version="2.14",
                              adopt=["expert_dispatch"])
        assert plan["expert_dispatch"]["name"] == "nocap"
