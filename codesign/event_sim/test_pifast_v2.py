"""PI-fast boundary mechanism and no-leak hardware schedule regression."""
from pathlib import Path
import hashlib
import json
from .calibration import calibrate
from .freeze_pifast import PI_RATIO,scaled
from .freeze_shape import BROOT,BSESSIONS
from .resim import TokenSim
from .capacity import regress_all_frozen

def test_fast_pi_sd_early_token_start_without_artificial_wait():
    c=calibrate("p5_sd8_hold_steady",capture_root=BROOT,sessions=BSESSIONS)
    c=scaled(c,PI_RATIO)
    for policy in ("hold","sched"):
        m=TokenSim(c,policy,stage_check=False)
        result=m.run()
        jobs=[x for x in m.sd_service_records if x["token"] in (1,2)]
        assert [x["job_reason_code"] for x in jobs]==[3,3]
        assert all(0<=x["start_tick"]-result.token_starts[x["token"]]<1000 for x in jobs)
        assert m.waits["sd_pi_wait"]==0
        assert 834<result.ms()<838

def test_control_pi_sd_deadline_and_old_freeze_stable():
    c=calibrate("p5_sd8_hold_steady",capture_root=BROOT,sessions=BSESSIONS)
    for policy in ("hold","sched"):
        ctrl=TokenSim(c,policy,stage_check=False)
        p=ctrl.run()
        codes=[v["job_reason_code"] for v in ctrl.sd_service_records if v["token"] in (1,2)]
        assert codes==([2,2] if policy=="hold" else [1,1])
        want=951.1025066666666 if policy=="hold" else 950.6453653333333
        assert abs(p.ms()-want)<1e-6
        old=TokenSim(scaled(c,PI_RATIO),policy,stage_check=False,
                     legacy_sd_boundary=True)
        pp=old.run()
        assert 863<pp.ms()<864
        assert old.waits["sd_pi_wait"]>2*25*46875

def test_all_previous_hardware_freezes_unchanged():
    assert max(regress_all_frozen().values())==0.
    d=Path(__file__).parent/"frozen"
    checks=(d/"SHA256SUMS").read_text().splitlines()
    assert len(checks)==5
    for record in checks:
        sh,name=record.split()
        assert hashlib.sha256((d/name).read_bytes()).hexdigest()==sh
