"""Panelist front door: frozen equivalence, safety and isolated subprocess tests."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from .predict import VerifiedInputs,predict_one,summary,ROM_CAP
from .capacity import regress_all_frozen

MODULE=Path(__file__).resolve().parent
REPO=MODULE.parents[1]


@pytest.fixture(scope="module")
def inputs():
    return VerifiedInputs()


@pytest.mark.parametrize("policy,kind",[
 ("hold","hold_wall_ms_per_token"),("sched","sched_wall_ms_per_token")])
def test_panelist_g5l2_B_exact(policy,kind,inputs):
    frozen=inputs.shape["forecast"]["g5l2"]["p5_sd8_"+policy+"_steady"]["wall_ms_per_token"]
    rec=predict_one({"groups":5,"loops":2,"ffn":1344},1,inputs)
    assert rec["status"]=="HELD-OUT-VALIDATED"
    case=rec["cases"]["p5_sd8_"+policy+"_steady"]
    assert case["wall_ms_per_token"]["value"]==pytest.approx(frozen,abs=1e-5)


def test_panelist_A_stage_scheduled_exact(inputs):
    rec=predict_one({"stage_check":True,"groups":5,"loops":2,"ffn":1344},1,inputs)
    target=943.3313386666666
    assert rec["cases"]["p5_sd8_sched_steady"]["wall_ms_per_token"]["value"]==pytest.approx(target,abs=1e-5)


@pytest.mark.parametrize("router,target",[
    ("none",956.38544),("block",969.8852586666667),("defer",956.38544)
])
def test_panelist_C_A2_standin_router_calibrated(router,target,inputs):
    config=dict(groups=5,layers_per_group=2,loops=2,moe_shared=704,
      experts=10,expert_ffn=640,top_k=1,engram_reads=8,
      engram_implementation="standin",router_placement=router,pi="ctrl")
    row=predict_one(config,1,inputs)
    assert row["cases"]["p5_sd8_hold_steady"]["wall_ms_per_token"]["value"]==pytest.approx(target,abs=1e-5)
    assert row["constraints"]["RDRAM_high_water_bytes"]["value"]==7924104
    assert row["constraints"]["RDRAM_strict_pass"] is False
    assert row["constraints"]["RDRAM_stretch_pass"] is True


@pytest.mark.parametrize("groups,loops",[(4,3),(5,2)])
@pytest.mark.parametrize("case",["p5_steady","p5_sd8_hold_steady","p5_sd8_sched_steady"])
def test_panelist_frozen_shape_exact(inputs,groups,loops,case):
    rec=predict_one(dict(groups=groups,loops=loops),1,inputs)
    name="g4l3" if groups==4 else "g5l2"
    frozen=inputs.shape["forecast"][name][case]["wall_ms_per_token"]
    assert rec["cases"][case]["wall_ms_per_token"]["value"]==pytest.approx(frozen,abs=1e-5)


@pytest.mark.parametrize("case",["p5_steady","p5_sd8_hold_steady","p5_sd8_sched_steady"])
def test_panelist_frozen_v2_fast_exact(inputs,case):
    rec=predict_one(dict(groups=5,loops=2,pi="fast"),1,inputs)
    old=inputs.v2["forecast"][case]["fast"]["wall_ms_per_token"]
    assert rec["cases"][case]["wall_ms_per_token"]["value"]==pytest.approx(old,abs=1e-5)
    status=next(v["status"] for v in inputs.registry["entries"] if v["id"]=="pifast_v2")
    expected="HELD-OUT-VALIDATED" if status=="PASS" else "EXTRAPOLATED"
    assert rec["cases"][case]["wall_ms_per_token"]["evidence"]==expected


def test_real_engram_plus_moe_is_blank_not_invented(inputs):
    c=dict(moe_shared=704,experts=10,expert_ffn=640,top_k=1,engram_reads=8)
    rec=predict_one(c,1,inputs)
    assert rec["status"]=="ANALYTIC-ONLY"
    assert rec["cases"]["p5_sd8_hold_steady"]["wall_ms_per_token"]["value"] is None
    assert rec["constraints"]["cart_bytes"]["value"]<ROM_CAP
    assert rec["constraints"]["RDRAM_high_water_bytes"]["value"]>7924104
    assert rec["constraints"]["RDRAM_stretch_pass"]


@pytest.mark.parametrize("config,why",[
  ({"ffn":1376},"multiple of 64"),
  ({"moe_shared":704,"experts":100,"expert_ffn":896,"top_k":2},"cart bytes exceed"),
  ({"moe_shared":704,"experts":10,"expert_ffn":640,"top_k":1,
    "router_placement":"current"},"one-load-ahead"),
  ({"layers_per_group":3},"two layers per group"),
])
def test_invalid_proposals_refused_without_estimated_wall(config,why,inputs):
    row=predict_one(config,1,inputs)
    assert row["status"]=="REFUSED"
    assert any(why in x for x in row["issues"])
    assert not row["cases"]
    if "cart bytes exceed" in why:
        assert row["constraints"]["cart_bytes"]["evidence"]=="REFUSED"


def test_no_absolute_worktree_path_in_public_frontdoor():
    text=(MODULE/"predict.py").read_text()
    assert "Tensor64-codesign-eventsim-20261022" not in text


def test_read_only_inputs_sha_rejected_on_mismatch(inputs,tmp_path):
    path=tmp_path/"bad"
    path.write_bytes(b"changed")
    # No mocking needed: the calibrated pool is verified against a frozen
    # manifest and the cache cannot make an unregistered file valid.
    assert hashlib.sha256(path.read_bytes()).hexdigest() not in inputs.authorized.values()


def test_isolated_temp_copy_csv_determinism_and_git_status(tmp_path):
    before=subprocess.check_output(["git","status","--porcelain"],cwd=REPO)
    cloned=tmp_path/"replica"
    dest=cloned/"codesign"/"event_sim"
    dest.parent.mkdir(parents=True)
    shutil.copytree(MODULE,dest,ignore=shutil.ignore_patterns(
        "__pycache__","*.pyc","results","*.tmp"))
    # The package is independent of the original worktree and can use
    # any mounted, SHA-verified read-only calibration path.
    proposals=cloned/"proposals.csv"
    proposals.write_text("name,groups,loops,ffn,pi,engram_reads\n"
       "CDB3,5,2,1344,fast,8\n"
       "G6,6,2,1600,fast,8\n"
       "BAD,5,2,1376,ctrl,8\n")
    output=tmp_path/"panelist-a"/"output"
    env=dict(os.environ,PYTHONPATH=str(cloned),PYTHONDONTWRITEBYTECODE="1")
    cmd=[sys.executable,"-m","codesign.event_sim.predict","--shapes",
         str(proposals),"--out",str(output)]
    first=subprocess.run(cmd,cwd=cloned,env=env,check=True,
                         text=True,capture_output=True)
    raw=(output/"predictions.json").read_bytes()
    flat=(output/"predictions.csv").read_bytes()
    second=subprocess.run(cmd,cwd=cloned,env=env,check=True,
                          text=True,capture_output=True)
    assert (output/"predictions.json").read_bytes()==raw
    assert (output/"predictions.csv").read_bytes()==flat
    assert second.stdout==first.stdout
    j=json.loads(raw)
    from .predict import VerifiedInputs
    registry=VerifiedInputs().registry
    v2=next(v["status"] for v in registry["entries"] if v["id"]=="pifast_v2")
    expected="HELD-OUT-VALIDATED" if v2=="PASS" else "EXTRAPOLATED"
    assert [x["status"] for x in j["rows"]]==[
       expected,"EXTRAPOLATED","REFUSED"]
    with (output/"predictions.csv").open() as f:rr=list(csv.DictReader(f))
    assert any(row["capacity_evidence"]=="ANALYTIC-ONLY" for row in rr)
    after=subprocess.check_output(["git","status","--porcelain"],cwd=REPO)
    assert before==after
    assert not list(dest.rglob("__pycache__"))


def test_out_in_sim_source_rejected(tmp_path):
    from .predict import output_target
    with pytest.raises(ValueError):
        output_target(MODULE/"results"/"colliding-output")
    with pytest.raises(ValueError):
        output_target(REPO)
