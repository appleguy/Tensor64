"""Post-hoc: PI DMA span offsets (ms from token start) SIM vs measured, per case, tokens 1-2.
Run from the repo root: PYTHONPATH=. python3 this.py CAPTURE_DIR [token_end|pass_end]"""
import importlib.util, json, csv, sys
from pathlib import Path
FORCED_AT = sys.argv[2] if len(sys.argv) > 2 else "token_end"
FZ = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/event_sim_freezes/a2_pifast_v1/freeze.py")
spec = importlib.util.spec_from_file_location("a2freeze", FZ); fz = importlib.util.module_from_spec(spec); spec.loader.exec_module(fz)
from codesign.event_sim.calibration import calibrate
from codesign.event_sim.resim import TokenSim
from codesign.event_sim.router_extension import RouterPlacement, router_calibration
from codesign.event_sim.freeze_pifast import scaled
ratio = json.load(open(FZ.parent / "heldout_a2_pifast_v1_prediction.json"))["frozen_v2_rate_source"]["empirical_fast_to_ctrl"]
CAP = Path(sys.argv[1]) / "trace"
N = 8
for case, policy in fz.CASES.items():
    c1 = calibrate(case, capture_root=fz.CROOT, sessions=fz.P1); c2 = calibrate(case, capture_root=fz.CROOT, sessions=fz.P2)
    router = router_calibration(c1, c2)
    c = scaled(c1, ratio); ext = RouterPlacement(router, "defer", forced_at=FORCED_AT); m = TokenSim(c, policy, stage_check=False, extension=ext); r = m.run()
    st = r.token_starts
    rows = list(csv.DictReader(open(CAP / f"{case}.csv")))
    b = [int(x["t_ticks"]) for x in rows if x["type"] == "TOKEN_BEG"]
    meas, cur = [], None
    for x in rows:
        if x["type"] == "PI_ISSUE": cur = int(x["t_ticks"])
        elif x["type"] == "PI_COMPLETE" and cur is not None: meas.append((cur, int(x["t_ticks"]))); cur = None
    for t in (1, 2):
        sim = sorted((s, e) for k, s, e, _ in r.operation_spans if k == "pi" and e > st[t] - 1 and s < st[t + 1])
        mm = [(i, cc) for i, cc in meas if cc > b[t] and i < b[t + 1]]
        f = lambda lst, t0: [(round((s - t0) / 46875, 1), round((e - s) / 46875, 1)) for s, e in lst]
        print(f"{case} token {t}->{t+1}: SIM n={len(sim)} first {N}: {f(sim, st[t])[:N]}  last: {f(sim, st[t])[-2:]}")
        print(f"{case} token {t}->{t+1}: MEAS n={len(mm)} first {N}: {f(mm, b[t])[:N]}  last: {f(mm, b[t])[-2:]}")
