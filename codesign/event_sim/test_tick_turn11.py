"""Tick turn 11: G6 source-domain guards and mixed held-out case evidence.

No Sum output writing, no console access and no additional physical scoring.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from .capacity import ROM_CAP, STRICT, STRETCH, dense_geometry, run_dense
from .predict import VerifiedInputs, predict_one, summary
from .shape_generator import generate

PACKAGE=Path(__file__).resolve().parent
SHA_PREEXISTING={
 "heldout_a_stage_sched_prediction.json":"a7a81fe07c5545dcb93b4d0368d1625e4033f8492792b85827690c5a89146f99",
 "heldout_b_g5l2_sched_prediction.json":"f5ebce13eca085fe9e5ec7a6a3868a8080ca7d564702cc288c215897d212287d",
 "heldout_c_a2_router_prediction.json":"2bf8510edcc6fc3b7703f7f266c5b8e66ab0a8eb82461584fb54d02d47b2a86c",
 "heldout_shape_g4l3_vs_g5l2_prediction.json":"ec9d0d89e8cb626cf8da954ae22a4ceefa425e4391832340d9063f8f3420cc5f",
 "heldout_pifast_v2_g5l2_prediction.json":"5d450d4baa3557e809849e0c6d879bfc3399e579e81a7c7bd9f0237629da5fda",
 "heldout_overlap_g5l2_fast_v1_prediction.json":"cb26f2f388597baf3ff09573c234d6fe85d8ac9e96cd658575cc0eded408670b",
}

@pytest.fixture(scope="module")
def inputs():
    return VerifiedInputs()

def test_registry_shape_n3_domains_not_provisional(inputs):
    ent=next(z for z in inputs.registry["entries"] if z["id"]=="shape")
    assert ent["status"]=="PASS"
    assert "n=3" in ent["score_note"]
    assert "provisional" not in ent["score_note"].lower()
    assert ent["score_path"].endswith("score_v1_r1r3.json")
    r=predict_one({"groups":4,"loops":3,"pi":"ctrl"},1,inputs)
    assert r["status"]=="HELD-OUT-VALIDATED"
    for case in ("p5_steady","p5_sd8_hold_steady"):
        assert r["cases"][case]["wall_ms_per_token"]["evidence"]=="HELD-OUT-VALIDATED"
    assert r["cases"]["p5_sd8_sched_steady"]["wall_ms_per_token"]["evidence"]=="EXTRAPOLATED"

def test_a2_fast_case_specific_mixed_score_no_promotion(inputs):
    ent=next(z for z in inputs.registry["entries"] if z["id"]=="a2_pifast_v1")
    assert ent["status"]=="FAIL"
    assert ent["case_verdicts"]["p5_steady"]["status"]=="FAIL"
    assert ent["case_verdicts"]["p5_sd8_hold_steady"]["status"]=="PASS"
    assert all(x["n"]==2 and x["provisional"] for x in ent["case_verdicts"].values())
    c=dict(moe_shared=704,experts=10,expert_ffn=640,top_k=1,
           engram_implementation="standin",pi="fast",router_placement="defer")
    r=predict_one(c,1,inputs)
    assert r["status"]=="EXTRAPOLATED"
    p5=r["cases"]["p5_steady"]
    hold=r["cases"]["p5_sd8_hold_steady"]
    assert p5["wall_ms_per_token"]["value"]==pytest.approx(895.099488,abs=1e-6)
    assert hold["wall_ms_per_token"]["value"]==pytest.approx(911.127648,abs=1e-6)
    assert p5["heldout_verdict"]["case_status"]=="FAIL"
    assert hold["heldout_verdict"]["case_status"]=="PASS"
    assert hold["heldout_verdict"]["provisional"]
    assert all(x["wall_ms_per_token"]["evidence"]=="EXTRAPOLATED" for x in (p5,hold))
    assert "20.31%" in p5["wall_ms_per_token"]["source_or_reason"]
    assert "6.22%" in hold["wall_ms_per_token"]["source_or_reason"]
    stdout=summary(r)
    assert "MoE Fs704 E10 Fe640 top-1" in stdout
    assert "FAIL n=2 provisional" in stdout
    assert "PASS n=2 provisional" in stdout
    assert r["cases"]["p5_sd8_sched_steady"]["wall_ms_per_token"]["value"] is None

def test_overlap_reverification_keeps_registry_pending_and_cli_unpromoted(inputs):
    ovl=next(x for x in inputs.registry["entries"] if x["id"]=="overlap_v1")
    assert ovl["status"]=="PENDING"
    assert "strict PASS n=1" in ovl["score_note"]
    assert "fixture" in ovl["score_note"]
    assert ovl["score_path"].endswith("reanalysis_replay_layout_v1/strict.json")
    assert ovl["freeze"] in (PACKAGE/"frozen/SHA256SUMS").read_text()
    dense=predict_one({"groups":5,"loops":2,"pi":"fast"},1,inputs)
    # This is the *non-overlap* v3 PASS and must not be attributed to overlap.
    assert dense["status"]=="HELD-OUT-VALIDATED"
    assert dense["cases"]["p5_sd8_hold_steady"]["heldout_verdict"]["freeze_id"]=="pifast_v2"

def test_g6_unbuilt_width_is_explicit_extrapolation_with_consistent_geometry(inputs):
    cfg=dict(groups=6,layers_per_group=2,loops=2,ffn=1600,pi="fast")
    rec=predict_one(cfg,1,inputs)
    assert rec["status"]=="EXTRAPOLATED"
    assert rec["constraints"]["cart_bytes"]["value"]==dense_geometry(6,2,1600)["sdram_estimate_bytes"]
    assert rec["constraints"]["RDRAM_high_water_bytes"]["value"]==8139760
    assert rec["constraints"]["RDRAM_strict_pass"] is False
    assert rec["constraints"]["RDRAM_stretch_pass"] is True
    assert rec["constraints"]["RDRAM_estimate_kind"]=="high_water_estimate"
    assert rec["constraints"]["unique_parameters"]["value"]==rec["constraints"]["trunk_unique_parameters"]["value"]+rec["constraints"]["engram_parameters"]["value"]
    for case in ("p5_steady","p5_sd8_hold_steady","p5_sd8_sched_steady"):
        assert rec["cases"][case]["wall_ms_per_token"]["evidence"]=="EXTRAPOLATED"
        why=rec["cases"][case]["wall_ms_per_token"]["source_or_reason"]
        assert "groups 6" in why and "FFN width 1600" in why
    rate=inputs.v2["PI_ratio_source"]["empirical_fast_to_ctrl"]
    expected=run_dense(6,2,1600,rate,"p5_sd8_hold_steady")["wall_ms"]
    assert rec["cases"]["p5_sd8_hold_steady"]["wall_ms_per_token"]["value"]==pytest.approx(expected,abs=1e-6)
    sim=generate(inputs.get("p5_steady"),6,2)
    assert sum(i.kind=="PASS_BEG" for i in sim.program)==4*24
    assert sum(i.kind=="FENCE_BEG" for i in sim.program)==4*12

def test_g6_stretch_violation_is_current_runtime_refusal(inputs):
    r=predict_one({"groups":6,"loops":2,"ffn":1792,"pi":"fast"},1,inputs)
    assert r["status"]=="REFUSED" and not r["cases"]
    assert r["constraints"]["RDRAM_high_water_bytes"]["value"]>STRETCH
    assert r["constraints"]["RDRAM_high_water_bytes"]["evidence"]=="REFUSED"
    assert any("not an immutable N64 memory limit" in msg for msg in r["issues"])

def test_general_moe_topk_capacity_lower_bound_and_blank_time(inputs):
    base=dict(moe_shared=704,experts=10,expert_ffn=640,engram_implementation="standin",pi="ctrl")
    top1=predict_one({**base,"top_k":1},1,inputs)
    top2=predict_one({**base,"top_k":2},1,inputs)
    assert top1["status"]=="HELD-OUT-VALIDATED"
    assert top2["status"]=="ANALYTIC-ONLY"
    assert top2["constraints"]["RDRAM_estimate_kind"]=="lower_bound_top1_slots_only"
    assert top2["constraints"]["RDRAM_stretch_pass"] is None
    assert top2["constraints"]["RDRAM_strict_pass"] is None
    assert top2["constraints"]["unique_parameters"]["value"]==top1["constraints"]["unique_parameters"]["value"]
    assert top2["constraints"]["active_parameters_per_token"]["value"]>top1["constraints"]["active_parameters_per_token"]["value"]
    assert all(row["wall_ms_per_token"]["value"] is None for row in top2["cases"].values())
    assert "RDRAM LOWER BOUND" in summary(top2)

@pytest.mark.parametrize("overrides",[
 {"experts":8,"top_k":1},
 {"experts":8,"expert_ffn":768,"top_k":1},
 {"moe_shared":768,"top_k":1},
 {"top_k":2},
 {"engram_implementation":"real"},
])
def test_non_A2_moe_shapes_never_invent_wall(overrides,inputs):
    base=dict(moe_shared=704,experts=10,expert_ffn=640,top_k=1,
              engram_implementation="standin",pi="ctrl")
    rec=predict_one({**base,**overrides},1,inputs)
    assert rec["status"]=="ANALYTIC-ONLY"
    assert rec["cases"]["p5_sd8_hold_steady"]["wall_ms_per_token"]["value"] is None
    assert rec["constraints"]["trunk_unique_parameters"]["evidence"]=="ANALYTIC-ONLY"
    assert rec["constraints"]["engram_parameters"]["evidence"]=="ANALYTIC-ONLY"

def test_real_dense_standin_does_not_inherit_B_heldout(inputs):
    rec=predict_one({"engram_implementation":"standin"},1,inputs)
    assert rec["status"]=="ANALYTIC-ONLY"
    assert all(x["wall_ms_per_token"]["value"] is None for x in rec["cases"].values())

@pytest.mark.parametrize("proposal,reason",[
 ({"layers_per_group":3},"generator"),
 ({"ffn":1376},"current Tick"),
 ({"moe_shared":704,"experts":10,"expert_ffn":640,"top_k":1,"router_placement":"current"},"one-load-ahead"),
 ({"moe_shared":704,"experts":10,"expert_ffn":640,"top_k":1,"ffn":1600},"MoE capacity model"),
])
def test_implementation_coverage_refusal_not_hardware_law(inputs,proposal,reason):
    r=predict_one(proposal,1,inputs)
    assert r["status"]=="REFUSED" and not r["cases"]
    assert any(reason in issue for issue in r["issues"])

def test_original_sum_freezes_immutable():
    folder=PACKAGE/"frozen"
    sha_file=(folder/"SHA256SUMS").read_text()
    for file,digest in SHA_PREEXISTING.items():
        assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==digest
        assert f"{digest}  {file}" in sha_file

def test_git_free_export_cli_mixed_evidence_and_only_out_writes(tmp_path):
    export=tmp_path/"tick-pinned-export"
    target=export/"codesign/event_sim"
    target.parent.mkdir(parents=True)
    shutil.copytree(PACKAGE,target,ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.tmp"))
    assert not (export/".git").exists()
    files_before={str(p.relative_to(export)):hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in export.rglob("*") if p.is_file()}
    csv_file=tmp_path/"proposals.csv"
    csv_file.write_text(
        'name,groups,loops,ffn,pi,moe-shared,experts,expert-ffn,top-k,engram-implementation\n'
        'G6,6,2,1600,fast,,,,,\n'
        'A2FAST,5,2,1344,fast,704,10,640,1,standin\n'
        'TOP2,5,2,1344,ctrl,704,10,640,2,standin\n')
    out=tmp_path/"agent-A"/"out"
    env={**os.environ,"PYTHONPATH":str(export),"PYTHONDONTWRITEBYTECODE":"1"}
    call=[sys.executable,"-m","codesign.event_sim.predict","--shapes",str(csv_file),"--out",str(out)]
    run=subprocess.run(call,cwd=export,env=env,check=True,capture_output=True,text=True)
    results=json.loads((out/"predictions.json").read_text())["rows"]
    assert [row["status"] for row in results]==["EXTRAPOLATED","EXTRAPOLATED","ANALYTIC-ONLY"]
    assert results[1]["cases"]["p5_steady"]["heldout_verdict"]["case_status"]=="FAIL"
    assert results[1]["cases"]["p5_sd8_hold_steady"]["heldout_verdict"]["case_status"]=="PASS"
    assert results[2]["cases"]["p5_sd8_hold_steady"]["wall_ms_per_token"]["value"] is None
    assert (out/"predictions.csv").exists()
    assert "FAIL n=2 provisional" in run.stdout
    files_after={str(p.relative_to(export)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in export.rglob("*") if p.is_file()}
    assert files_before==files_after
