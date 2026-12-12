"""Generator acceptance gates for g5l2 and older order-only stand-in shapes.

Timing exclusively calibrated from the allowlisted SOL10 real captures.
Older g3l3/g4l2 captures are used ONLY for event identity/order.
"""
import csv
import hashlib
import os
from pathlib import Path
import pytest

from .calibration import calibrate
from .resim import TokenSim
from .shape_generator import generate, signature, expected_pi_loads

CONTROL=Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_g5l2_real")
SESSIONS=("20261022T104303Z_g5l2_real_s1",
          "20261022T105934Z_g5l2_real_s3",
          "20261022T110609Z_g5l2_real_s4")
# Separate from timing calibration. These are structure-only observations.
OLD=Path(os.environ.get("T64_STRUCTURE_ROOT", "/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/captures"))
STRUCTURE = {
    "g3l3": "645682151e857bc8b46fec1408e2c4d34251aad935034200a265b232ce907285",
    "g4l2": "c442211c1d5fcfdfc280176c5b435ce4f390bd5a381b238709c4b3e79695f7cd",
}


@pytest.mark.parametrize("case,policy",[
    ("p5_steady","none"),
    ("p5_sd8_hold_steady","hold"),
    ("p5_sd8_hold_steady","sched"),
])
def test_shape5x2_generated_program_is_exact_and_resim_matches_B(case,policy):
    cal=calibrate(case,capture_root=CONTROL,sessions=SESSIONS)
    new=generate(cal,5,2)
    assert signature(cal.program)==signature(new.program)
    assert cal.rsp_ticks==new.rsp_ticks
    old_sim=TokenSim(cal,policy,stage_check=False).run()
    new_sim=TokenSim(new,policy,stage_check=False,groups=5,loops=2).run()
    assert abs(new_sim.ms()-old_sim.ms())/old_sim.ms()<0.001
    if policy=="hold":assert abs(new_sim.ms()-951.1025066666666)<1e-6
    if policy=="sched":assert abs(new_sim.ms()-950.6453653333333)<1e-6

@pytest.mark.parametrize("shape,groups,loops,count,pi_count", [
    ("g3l3",3,3,8884,21),("g4l2",4,2,8332,29),
])
def test_standin_structure_and_pi_order_only(shape,groups,loops,count,pi_count):
    cal=calibrate("p5_steady",capture_root=CONTROL,sessions=SESSIONS)
    gen=generate(cal,groups,loops)
    path=list(OLD.glob("20261021-*_s1_"+shape+"/trace/p5_steady.csv"))
    assert len(path)==1
    if os.environ.get("T64_STRUCTURE_ROOT"):
        assert hashlib.sha256(path[0].read_bytes()).hexdigest() == STRUCTURE[shape]
    with path[0].open(newline="") as f:
        rows=list(csv.DictReader(f))
    actual=[(x["type"],int(x["arg"]),x["detail"]) for x in rows
            if x["engine_src"]=="main" and x["type"] not in ("PI_ISSUE","PI_COMPLETE","SLOT")]
    assert len(actual)==count
    assert len(gen.program)==count
    assert signature(gen.program)==actual
    measured_issue=[int(x["arg"]) for x in rows if x["type"]=="PI_ISSUE"]
    pred=TokenSim(gen,"none",stage_check=False,groups=groups,loops=loops).run()
    generated_issue=[int(msg.rsplit(":",1)[-1]) for _,msg in pred.timeline if msg.startswith("pi:issue:")]
    assert len(measured_issue)==pi_count
    assert measured_issue==generated_issue==expected_pi_loads(groups)
    assert pred.counters["cache_fence_ready"]==4*groups*2
    assert pred.counters["rsp_submits"]>0
