#!/usr/bin/env python3
"""Self-test for sim_receipt_check.py: proves it accepts a valid receipt and rejects the
three failure modes that actually matter (a modeled number presented as measured, an
arithmetic claim that does not match its own expression, and an unadmitted PHYSICAL claim).
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.join(HERE, "sim_receipt_check.py")


def base():
    return {
        "receipt": "t64.slm.sim-receipt.v1",
        "lane": "Co-design C",
        "created_utc": "2026-11-21T06:45Z",
        "evidence_class": "SIM-ANALYTIC",
        "simulator": {"name": "t", "sha256": "a" * 64, "model": "x"},
        "claims": [{"metric": "m", "value": 1, "unit": "bytes", "basis": "modeled"}],
        "arithmetic": [{"expr": "256*682", "claimed": 174592}],
        "resources": {"host": "mac-pro"},
        "tests": [{"name": "t1", "cmd": "python3 t1.py", "status": "pass"}],
    }


def run(objs):
    tmp = tempfile.mkdtemp(prefix="simsel-")
    paths = []
    for i, o in enumerate(objs):
        p = os.path.join(tmp, f"r{i}.json")
        with open(p, "w") as fh:
            json.dump(o, fh)
        paths.append(p)
    r = subprocess.run([sys.executable, CHECK, *paths], capture_output=True, text=True)
    return r.returncode, r.stdout


def main():
    cases = []

    ok = base()
    cases.append(("valid SIM-ANALYTIC", [ok], 0, None))

    fake_measured = base()
    fake_measured["claims"][0]["basis"] = "measured"
    cases.append(("modeled-as-measured", [fake_measured], 1, "simulator numbers are 'modeled'"))

    bad_math = base()
    bad_math["arithmetic"] = [{"expr": "256*683", "claimed": 174592}]
    cases.append(("arithmetic mismatch", [bad_math], 1, "receipt claims"))

    unadmitted_phys = base()
    unadmitted_phys["evidence_class"] = "PHYSICAL"
    unadmitted_phys["claims"][0]["basis"] = "measured"
    cases.append(("unadmitted PHYSICAL", [unadmitted_phys], 1, "console has one owner"))

    uncal = base()
    uncal["evidence_class"] = "SIM-CALIBRATED"
    cases.append(("calibrated without source", [uncal], 1, "calibration.source_receipt"))

    failing_test = base()
    failing_test["tests"][0]["status"] = "fail"
    cases.append(("failing test", [failing_test], 1, "status='fail'"))

    fails = 0
    for name, objs, want_rc, want_text in cases:
        rc, out = run(objs)
        good = (rc == want_rc) and (want_text is None or want_text in out)
        fails += 0 if good else 1
        print(f"{'PASS' if good else 'FAIL'}  {name:<28} exit={rc} (want {want_rc})")
        if not good:
            print("   " + out.replace("\n", "\n   ")[:600])
    print(f"\n{len(cases)-fails}/{len(cases)} self-tests passed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
