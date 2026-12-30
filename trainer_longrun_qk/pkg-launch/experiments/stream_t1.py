"""Emit a standalone stdin program from the pinned shared experiments. No staging."""
import argparse
from pathlib import Path
import subprocess

PINS = {
    "t1_one_turn": "5a9fcc1601cfc10ed74dad4c725b535865a0bd42432327c041c91866f635d092",
    "native_lm_eval": "dee63ba5cb421fd4674de6086ebc282971b518e766a465123144d2679ed774d6",
    "t1_arc_free": "9e7320e63b3cacf12d53ae6e9472ea8b578ecc80be5457c780f5f2b73821c778",
    "t1_likelihood": "d8b231ccbc45cbb4e5cea6d4ed1eaa5510b2e1abb24198c1d17ee1f61a44dd0e",
    "v6_throughput": "05367a9b33d7b11d573de7694b66abc797bdb1c529664215fba9c4afa5c8000f",
    "test_t1_likelihood": "3d30d8b503ca54b28287cef3565f224749c8e48818c8605fb3d6e6d52a6997a8",
    "t1_arithmark": "0ce2557a71e986ef6333cede1778358e4e31f4a575da4c699ca4adcb4f58764f",
}

BOOT = """
import subprocess, sys, types
pkg = sys.modules['experiments'] = types.ModuleType('experiments')
pkg.__path__ = []
for name, (raw, pin) in payload.items():
    if subprocess.check_output(['zhash', '-'], input=raw).decode().split()[0] != pin:
        raise ValueError('Unexpected source: ' + name)
    key = 'experiments.' + name
    module = sys.modules[key] = types.ModuleType(key)
    setattr(pkg, name, module)
    exec(compile(raw, key, 'exec'), module.__dict__)
if 'test_t1_likelihood' in payload:
    import unittest
    unittest.main(module=pkg.test_t1_likelihood, verbosity=2)
elif 't1_arithmark' in payload:
    pkg.t1_arithmark.main(pkg.v6_throughput)
elif 't1_one_turn' in payload:
    pkg.t1_one_turn.main(pkg.v6_throughput)
else:
    pkg.t1_likelihood.main(pkg.v6_throughput)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--arithmark", action="store_true")
    mode.add_argument("--one-turn", action="store_true")
    args = parser.parse_args()
    payload = {}
    for name, pin in PINS.items():
        if name == "t1_one_turn" and not args.one_turn:
            continue
        if name == "t1_arithmark" and not args.arithmark:
            continue
        if name == ("v6_throughput" if args.test else "test_t1_likelihood"):
            continue
        root = Path(__file__).parent if name.endswith("t1_likelihood") else args.experiments
        raw = (root / (name + ".py")).read_bytes()
        if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != pin:
            raise ValueError("Unexpected source: " + name)
        payload[name] = raw, pin
    print("payload =", repr(payload))
    print(BOOT)


if __name__ == "__main__":
    main()
