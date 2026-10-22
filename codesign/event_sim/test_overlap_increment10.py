"""Increment 10: overlap freeze integrity, FIFO, per-pass costs, packed15."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from statistics import median

import pytest

from .predict import VerifiedInputs,predict_one
from .engram_capacity import layout
from .overlap_model import attach_model
from .resim import TokenSim

FROZEN=Path(__file__).parent/"frozen/heldout_overlap_g5l2_fast_v1_prediction.json"
SHA="cb26f2f388597baf3ff09573c234d6fe85d8ac9e96cd658575cc0eded408670b"

@pytest.fixture(scope="module")
def evidence():
    return VerifiedInputs()

def test_pre_console_overlap_freeze_immutable_and_source_geometry():
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest()==SHA
    j=json.loads(FROZEN.read_text())
    assert j["ROM"]["rom_sha256"].startswith("c58671da")
    assert j["prediction_evidence"].startswith("SIM, UNVALIDATED")
    assert j["forecast"]["p5_steady"]["OVL_attention_stages"]==80
    assert j["forecast"]["p5_sd8_hold_steady"]["OVL_FFN_stages"]==80
    assert j["forecast"]["p5_steady"]["RSP_command_count"]==2724
    assert j["baseline_MEASURED_PHYS_fast_v3"]["p5_steady"]==pytest.approx(821.8799573333333)
    assert j["baseline_MEASURED_PHYS_fast_v3"]["p5_sd8_hold_steady"]==pytest.approx(835.497088)

@pytest.mark.parametrize("case,policy",[
    ("p5_steady","none"),
    ("p5_sd8_hold_steady","hold"),
    ("p5_sd8_sched_steady","sched"),
])
def test_overlap_fifo_and_frozen_wall_reproduce(case,policy,evidence):
    j=json.loads(FROZEN.read_text())
    src=evidence.get("p5_steady" if policy=="none" else "p5_sd8_hold_steady")
    c,specs=attach_model(src,evidence.v2["PI_ratio_source"]["empirical_fast_to_ctrl"])
    assert len(specs)==160
    kinds=[s.kind for s in specs.values()]
    assert kinds.count("attention")==80 and kinds.count("ffn")==80
    assert all(len(s.ids)==(16 if s.kind=="attention" else 14) for s in specs.values())
    assert all(len(s.cpu_chunks)==(8 if s.kind=="attention" else 7) for s in specs.values())
    run=TokenSim(c,policy,stage_check=False,overlap_specs=specs).run()
    want=j["forecast"][case]
    assert run.ms()==pytest.approx(want["wall_ms_per_token"],abs=1e-6)
    assert want["band_ms_per_token"][0]<run.ms()<want["band_ms_per_token"][1]
    assert want["CPU_RSP_concurrent_ms_per_token"]>0
    assert want["exposed_RSP_wait_ms_per_token"]>=0
    rsp=sorted((a,b) for kind,a,b,_ in run.operation_spans if kind=="rsp")
    assert all(a<=b for a,b in rsp)
    assert all(rsp[i][1]<=rsp[i+1][0] for i in range(len(rsp)-1)), "one FIFO RSP must not overlap itself"

def test_12x_packed15_exact_and_slot128_refused(evidence):
    request={"engram_rows":"1179648,1966080"}
    slot=predict_one(request,1,evidence)
    packed=predict_one({**request,"engram_layout":"packed15"},1,evidence)
    assert slot["status"]=="REFUSED"
    assert slot["constraints"]["SD_required_bytes"]["value"]==1614807040
    assert packed["status"]=="EXTRAPOLATED"
    assert packed["constraints"]["SD_table_image_bytes"]["value"]==429498368
    assert packed["constraints"]["SD_prefix_reserve_bytes"]["value"]==4194304
    assert packed["constraints"]["SD_required_bytes"]["value"]==433692672
    assert packed["constraints"]["SD_bytes_read_per_token"]["value"]==4096
    assert packed["constraints"]["SD_required_bytes"]["value"]<536870912
    assert packed["constraints"]["engram_parameters"]["value"]==805306368
    assert packed["constraints"]["SD_required_bytes"]["evidence"]=="ANALYTIC-ONLY"
    assert layout(packed["configuration"])["physical_last_lba_inclusive"]==847055
    original=predict_one({},1,evidence)
    for case in original["cases"]:
        assert packed["cases"][case]["wall_ms_per_token"]["value"]==original["cases"][case]["wall_ms_per_token"]["value"]
        assert packed["cases"][case]["wall_ms_per_token"]["evidence"]=="EXTRAPOLATED"
        assert "unaligned CPU row extract" in packed["cases"][case]["wall_ms_per_token"]["source_or_reason"]

def test_packed15_different_bits_refused_if_15_rows_no_fit(evidence):
    row=predict_one({"engram_layout":"packed15","engram_bits":8},1,evidence)
    assert row["status"]=="REFUSED"
    assert any("15 entries" in m for m in row["issues"])

def test_default_slot128_unchanged(evidence):
    r=predict_one({},1,evidence)
    assert r["configuration"]["engram_layout"]=="slot128"
    assert r["constraints"]["SD_required_bytes"]["value"]==138422272
    assert r["constraints"]["engram_parameters"]["value"]==67112448

def test_all_frozen_checksums_unchanged_except_seventh_new_entry():
    folder=FROZEN.parent
    checks=dict(line.strip().split(maxsplit=1)[::-1]
                for line in (folder/"SHA256SUMS").read_text().splitlines())
    assert len(checks)==7
    for name,sha in checks.items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha
    assert checks[FROZEN.name]==SHA
