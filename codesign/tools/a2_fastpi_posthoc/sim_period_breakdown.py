"""Post-hoc SIM-TICK diagnostic (t64-codesign 2026-10-23): re-run the A2 fast-PI freeze model (same inputs) and print per-period
wall / PI busy / fence per token period. Does NOT write any freeze. Run from the repo root: PYTHONPATH=. python3 this.py [token_end|pass_end]
(default token_end = the v1 freeze behaviour, reproduces 895.099 / 911.128 fast means)."""
import importlib.util, json, sys
from pathlib import Path
FORCED_AT = sys.argv[1] if len(sys.argv) > 1 else "token_end"
FZ = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/event_sim_freezes/a2_pifast_v1/freeze.py")
spec = importlib.util.spec_from_file_location("a2freeze", FZ); fz = importlib.util.module_from_spec(spec); spec.loader.exec_module(fz)
from codesign.event_sim.calibration import calibrate
from codesign.event_sim.resim import TokenSim
from codesign.event_sim.router_extension import RouterPlacement, router_calibration
from codesign.event_sim.freeze_pifast import scaled
ratio = json.load(open("/Volumes/NVM/AI_Coding_Projects/Tensor64/codesign/event_sim_freezes/a2_pifast_v1/heldout_a2_pifast_v1_prediction.json"))["frozen_v2_rate_source"]["empirical_fast_to_ctrl"]
for case, policy in fz.CASES.items():
    c1 = calibrate(case, capture_root=fz.CROOT, sessions=fz.P1); c2 = calibrate(case, capture_root=fz.CROOT, sessions=fz.P2)
    router = router_calibration(c1, c2)
    for tag, rr in (("ctrl", 1.0), ("fast", ratio)):
        c = scaled(c1, rr) if rr != 1.0 else c1
        ext = RouterPlacement(router, "defer", forced_at=FORCED_AT); m = TokenSim(c, policy, stage_check=False, extension=ext); r = m.run()
        st = r.token_starts
        for t in range(len(st) - 1):
            a, b = st[t], st[t + 1]
            pi = sum(max(0, min(e, b) - max(s, a)) for k, s, e, _ in r.operation_spans if k == "pi")
            fe = sum(max(0, min(e, b) - max(s, a)) for k, s, e, _ in r.operation_spans if k == "pi_fence")
            print(f"SIM {case} {tag} period {t}->{t+1} wall={(b-a)/46875:.3f} pi_busy={pi/46875:.3f} fence={fe/46875:.3f} pi_idle={(b-a-pi)/46875:.3f}")
        print(f"SIM {case} {tag} mean_ms={r.ms():.3f}")
