"""Post-hoc: one Perfetto trace with the Tick A2 fast-PI prediction (SIM-TICK) beside a measured capture (MEAS-PHYS).
Run from the repo root: PYTHONPATH=. python3 this.py CAPTURE_DIR CASE OUT.json [token_end|pass_end] [TOKEN_POSITION]
Inputs are the v1 freeze's calibration sessions and rate ratio (no refit); the capture is read only for its own trace."""
import importlib.util, json, sys
from pathlib import Path

from codesign.event_sim.calibration import calibrate
from codesign.event_sim.freeze_pifast import scaled
from codesign.event_sim.perfetto_sim_vs_phys import combine, lanes_busy_ms, write
from codesign.event_sim.resim import TokenSim
from codesign.event_sim.router_extension import RouterPlacement, router_calibration

cap, case, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
forced_at = sys.argv[4] if len(sys.argv) > 4 else "pass_end"
token = int(sys.argv[5]) if len(sys.argv) > 5 else 1
FZ = Path(__file__).resolve().parents[2] / "event_sim_freezes/a2_pifast_v1/freeze.py"
spec = importlib.util.spec_from_file_location("a2freeze", FZ); fz = importlib.util.module_from_spec(spec); spec.loader.exec_module(fz)
ratio = json.load(open(FZ.parent / "heldout_a2_pifast_v1_prediction.json"))["frozen_v2_rate_source"]["empirical_fast_to_ctrl"]
policy = fz.CASES[case]
c1 = calibrate(case, capture_root=fz.CROOT, sessions=fz.P1); c2 = calibrate(case, capture_root=fz.CROOT, sessions=fz.P2)
router = router_calibration(c1, c2)
model = TokenSim(scaled(c1, ratio), policy, stage_check=False, extension=RouterPlacement(router, "defer", forced_at=forced_at))
pred = model.run()
doc = combine(pred, json.load(open(cap / "trace" / f"{case}.json")), token=token,
              sim_label=f"A2 fast-PI v1 inputs, forced_at={forced_at}, {case}", meas_label=f"{cap.name} {case}")
write(out, doc)
m = doc["metadata"]
print(f"{case} token pos {token}: SIM {m['sim_period_ms']:.2f} ms  MEAS-PHYS {m['meas_period_ms']:.2f} ms  SIM-MEAS {m['sim_minus_meas_ms']:+.2f} ms")
for pid, tag in ((1, "SIM-TICK"), (2, "MEAS-PHYS")):
    print(tag, {k: round(v, 1) for k, v in sorted(lanes_busy_ms(doc, pid).items())})
print("wrote", out)
