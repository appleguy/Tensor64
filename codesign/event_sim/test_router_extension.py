"""A2 router mechanics: only P1G/P2G calibration files, no P3/P3p capture reads."""
from pathlib import Path

from .calibration import calibrate
from .resim import TokenSim
from .router_extension import CHUNKS_PER_JOB, RouterPlacement,router_calibration

ROOT=Path('/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures')
P1=('20261022T162608Z_P1gap_r1','20261022T164259Z_P1gap_r2',
    '20261022T165018Z_P1gap_r3','20261022T173131Z_P1gap_r4',
    '20261022T180050Z_P1gap_r5')
P2=('20261022T161845Z_P2gap_r1','20261022T163536Z_P2gap_r2',
    '20261022T165736Z_P2gap_r3')

def test_router_block_calibration_and_strict_p1_hold_gate():
    p1=calibrate("p5_sd8_hold_steady",capture_root=ROOT,sessions=P1)
    p2=calibrate("p5_sd8_hold_steady",capture_root=ROOT,sessions=P2)
    cal=router_calibration(p1,p2)
    assert len(cal["anchor_indices"])==4
    assert all(400_000<v<900_000 for v in cal["per_token_extra_ticks"])
    assert cal["chunk_count"]==CHUNKS_PER_JOB==400
    assert all("P3" not in f for f in p1.input_paths+p2.input_paths)
    a=TokenSim(p1,"hold",stage_check=False).run()
    assert all(abs(a.steady_ticks-v)/v<.005 for v in p1.observed_periods)
    extblock=RouterPlacement(cal,"block")
    b=TokenSim(p1,"hold",stage_check=False,extension=extblock).run()
    extdefer=RouterPlacement(cal,"defer")
    c=TokenSim(p1,"hold",stage_check=False,extension=extdefer).run()
    assert b.steady_ticks>a.steady_ticks
    assert c.steady_ticks<=b.steady_ticks
    assert len(extdefer.chunk_spans)==4*400
    assert sum(extdefer.wait_chunks.values())+sum(extdefer.forced_chunks.values())==4*400
    assert all(extdefer.done[i]==400 for i in range(1,5))
    assert all(p.counters["cpu_finished"]==1 for p in (a,b,c))
