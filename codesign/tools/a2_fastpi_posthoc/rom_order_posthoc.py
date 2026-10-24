"""Post-hoc SIM-TICK diagnostic (t64-codesign 2026-10-24): what do the ROM call-order options M1-M8 do to the A2 fast-PI
prediction? Same inputs as freeze a2_pifast_v2_passend (P1G r1-r5, P2G r1-r3, frozen PI ratio). Writes NO freeze, fits NOTHING:
every option comes from the ROM source (note 2026-10-24_tick_hook_order_audit_v1.md), MEAS-PHYS numbers are only printed beside.
Run from the repo root: PYTHONPATH=. python3 codesign/tools/a2_fastpi_posthoc/rom_order_posthoc.py [token_end|pass_end]
M2-M5 only act under policy sched; the two A2 cases are none/hold, so they are exact no-ops here and are shown only in 'all'."""
import json, sys
from pathlib import Path
from codesign.event_sim.calibration import calibrate
from codesign.event_sim.resim import TokenSim
from codesign.event_sim.router_extension import RouterPlacement, router_calibration
from codesign.event_sim.freeze_pifast import scaled
from codesign.event_sim.freeze_c import P1, P2, CROOT

FORCED_AT = sys.argv[1] if len(sys.argv) > 1 else "pass_end"
RATE = Path(__file__).resolve().parents[2] / "event_sim/frozen/heldout_pifast_v2_g5l2_prediction.json"
ratio = json.loads(RATE.read_text())["PI_ratio_source"]["empirical_fast_to_ctrl"]
CASES = {"p5_steady": "none", "p5_sd8_hold_steady": "hold"}
# MEAS-PHYS paired means, n=3 (note 2026-10-24_a2_fastpi_heldout_n3_result_v1.md); printed for comparison only.
MEAS = {"p5_steady": (936.766, 885.294), "p5_sd8_hold_steady": (956.457, 913.856)}
SETS = [(), ("M1",), ("M6",), ("M8",), ("M1", "M6"), ("M6", "M8"), ("M1", "M8"), ("M1", "M6", "M8"), "all"]


def wall(c, policy, router, rate, rom):
    cc = scaled(c, rate) if rate != 1.0 else c
    ext = RouterPlacement(router, "defer", forced_at=FORCED_AT)
    return TokenSim(cc, policy, stage_check=False, extension=ext, rom_order=rom).run().ms()


for case, policy in CASES.items():
    c1 = calibrate(case, capture_root=CROOT, sessions=P1)
    router = router_calibration(c1, calibrate(case, capture_root=CROOT, sessions=P2))
    mc, mf = MEAS[case]
    print(f"== {case} ({policy}) router forced_at={FORCED_AT}  MEAS-PHYS ctrl {mc:.3f} fast {mf:.3f} delta {mf-mc:+.3f}")
    for rom in SETS:
        a, b = wall(c1, policy, router, 1.0, rom), wall(c1, policy, router, ratio, rom)
        tag = "+".join(rom) if rom != "all" and rom else (rom or "legacy")
        print(f"  SIM-TICK {tag:12s} ctrl {a:8.3f} ({a-mc:+7.3f})  fast {b:8.3f} ({b-mf:+7.3f})  delta {b-a:+8.3f} (err {b-a-(mf-mc):+7.3f})")
