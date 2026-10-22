"""Increment 9 panelist accounting, registry and source composition gates."""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from .engram_capacity import layout
from .predict import VerifiedInputs,predict_one

ROOT=Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def inp():
    return VerifiedInputs()


def test_sol11_sd_layout_last_lba_and_engrams(inp):
    rec=predict_one({},1,inp)
    c=rec["constraints"]
    assert c["SD_table_image_bytes"]["value"]==134227968
    assert c["SD_prefix_reserve_bytes"]["value"]==4194304
    assert c["SD_required_bytes"]["value"]==138422272
    assert c["SD_bytes_read_per_token"]["value"]==4096
    assert c["engram_parameters"]["value"]==67112448
    assert c["unique_parameters"]["value"]==c["trunk_unique_parameters"]["value"]+67112448
    assert c["active_parameters_per_token"]["value"]==c["trunk_active_parameters"]["value"]+512
    assert layout(rec["configuration"])["physical_last_lba_inclusive"]==270355
    assert c["SD_required_bytes"]["value"]<c["SD_limit_bytes"]["value"]


def test_row_only_changes_capacity_and_params_not_timing(inp):
    default=predict_one({},1,inp)
    changed=predict_one({"engram_rows":"110000,180000"},1,inp)
    assert changed["status"]=="HELD-OUT-VALIDATED"
    assert changed["constraints"]["engram_parameters"]["value"]>default["constraints"]["engram_parameters"]["value"]
    assert changed["constraints"]["SD_table_image_bytes"]["value"]>default["constraints"]["SD_table_image_bytes"]["value"]
    for case in default["cases"]:
        assert changed["cases"][case]["wall_ms_per_token"]["value"]==default["cases"][case]["wall_ms_per_token"]["value"]
        assert "capacity ANALYTIC-ONLY" in changed["cases"][case]["wall_ms_per_token"]["source_or_reason"]


def test_sd_capacity_exceeded_refused(inp):
    rec=predict_one({"engram_rows":"1000000,1000000"},1,inp)
    assert rec["status"]=="REFUSED"
    assert any("Engram SD tables" in x for x in rec["issues"])
    assert rec["constraints"]["SD_required_bytes"]["evidence"]=="REFUSED"
    assert not rec["cases"]


def test_nonstandard_row_encoding_timing_blank(inp):
    c={"engram_orders":"2","engram_rows":"100000","engram_heads":8,"engram_dhead":64,"engram_bits":4}
    rec=predict_one(c,1,inp)
    assert rec["status"]=="ANALYTIC-ONLY"
    assert rec["cases"]["p5_sd8_hold_steady"]["wall_ms_per_token"]["value"] is None
    assert rec["constraints"]["engram_parameters"]["value"]==51200000


def test_no_engram_has_zero_sd_capacity_and_params(inp):
    rec=predict_one({"engram_reads":0},1,inp)
    c=rec["constraints"]
    assert c["engram_parameters"]["value"]==0
    assert c["SD_required_bytes"]["value"]==0
    assert c["SD_bytes_read_per_token"]["value"]==0
    assert c["trunk_unique_parameters"]["value"]==c["unique_parameters"]["value"]


@pytest.mark.parametrize("case,ctrl,fast",[
 ("p5_steady",936.1453973333333,895.099488),
 ("p5_sd8_hold_steady",956.38544,911.127648),
])
def test_A2_fast_PI_exact_main_frozen_composition(inp,case,ctrl,fast):
    args=dict(groups=5,layers_per_group=2,loops=2,
      moe_shared=704,experts=10,expert_ffn=640,top_k=1,
      engram_implementation="standin",router_placement="defer",engram_reads=8)
    ref=predict_one({**args,"pi":"ctrl"},1,inp)
    new=predict_one({**args,"pi":"fast"},1,inp)
    assert ref["cases"][case]["wall_ms_per_token"]["value"]==pytest.approx(ctrl,abs=1e-6)
    assert new["cases"][case]["wall_ms_per_token"]["value"]==pytest.approx(fast,abs=1e-6)
    assert new["cases"][case]["wall_ms_per_token"]["evidence"]=="EXTRAPOLATED"
    assert new["status"]=="EXTRAPOLATED"


def test_registry_PASS_upgrades_matching_domain_without_code_change(inp):
    conf=dict(groups=5,loops=2,pi="fast",engram_reads=8)
    entry=next(z for z in inp.registry["entries"] if z["id"]=="pifast_v2")
    status=entry["status"]
    try:
        # The owner can promote PENDING to PASS; the committed registry is
        # now already PASS n=3, so test both transitions in memory.
        entry["status"]="PENDING"
        before=predict_one(conf,1,inp)
        assert before["status"]=="EXTRAPOLATED"
        entry["status"]="PASS"
        after=predict_one(conf,1,inp)
        assert after["status"]=="HELD-OUT-VALIDATED"
        assert after["cases"]["p5_steady"]["wall_ms_per_token"]["evidence"]=="HELD-OUT-VALIDATED"
    finally:
        entry["status"]=status


def test_fast_A2_registry_PASS_upgrades_only_matching_moe(inp):
    c=dict(moe_shared=704,experts=10,expert_ffn=640,top_k=1,
           pi="fast",engram_implementation="standin")
    a=next(z for z in inp.registry["entries"] if z["id"]=="a2_pifast_v1")
    before=predict_one(c,1,inp)
    assert before["status"]=="EXTRAPOLATED"
    previous_status=a["status"]
    previous_case_verdicts=a.get("case_verdicts")
    try:
        # Even artificially changing the parent to PASS MUST NOT promote
        # either the scored p5 failure or provisional hold case.
        a["status"]="PASS"
        still=predict_one(c,1,inp)
        assert still["status"]=="EXTRAPOLATED"
        assert still["cases"]["p5_steady"]["heldout_verdict"]["case_status"]=="FAIL"
        assert still["cases"]["p5_sd8_hold_steady"]["heldout_verdict"]["provisional"]
        # Only an independent fully verified re-score of both cases can
        # promote; this is an in-memory registry state-machine test.
        a["case_verdicts"]={
            key:{**value,"status":"PASS","provisional":False}
            for key,value in previous_case_verdicts.items()}
        assert predict_one(c,1,inp)["status"]=="HELD-OUT-VALIDATED"
        assert predict_one({**c,"engram_implementation":"real"},1,inp)["status"]=="ANALYTIC-ONLY"
    finally:
        a["status"]=previous_status
        a["case_verdicts"]=previous_case_verdicts


def test_csv_hyphen_underscore_equivalence_and_export(tmp_path):
    prior=subprocess.check_output(["git","status","--porcelain"],cwd=ROOT)
    root=tmp_path/"proposals.csv"
    root.write_text(
       "name,groups,layers-per-group,loops,ffn,pi,engram-rows,engram_orders,engram-heads,engram-dhead,engram-bits\n"
       "DENSE,5,2,2,1344,fast,\"98317,163841\",\"2,3\",4,64,4\n"
       "CUSTOM,5,2,2,1344,ctrl,\"110000,180000\",\"2,3\",4,64,4\n")
    out=tmp_path/"out"
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
    cmd=[sys.executable,"-m","codesign.event_sim.predict","--shapes",str(root),"--out",str(out)]
    subprocess.run(cmd,env=env,cwd=ROOT,check=True,capture_output=True,text=True)
    rows=json.loads((out/"predictions.json").read_text())["rows"]
    assert len(rows)==2
    assert rows[0]["configuration"]["engram_rows"]==[98317,163841] or tuple(rows[0]["configuration"]["engram_rows"])==(98317,163841)
    assert rows[1]["status"]=="HELD-OUT-VALIDATED"
    assert rows[1]["constraints"]["SD_table_image_bytes"]["value"]>rows[0]["constraints"]["SD_table_image_bytes"]["value"]
    with (out/"predictions.csv").open() as f:csvrows=list(csv.DictReader(f))
    assert "SD_required_bytes" in csvrows[0]
    assert "engram_params" in csvrows[0]
    assert "trunk_params" in csvrows[0]
    assert subprocess.check_output(["git","status","--porcelain"],cwd=ROOT)==prior
