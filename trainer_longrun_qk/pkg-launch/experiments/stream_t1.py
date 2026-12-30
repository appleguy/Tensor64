"""Emit a standalone stdin program from the pinned shared experiments. No staging."""
import argparse
from pathlib import Path
import subprocess

PINS = {
    "t1_one_turn": "587f821f98eb09e7939db2903e84ceeaeb9733e98b30c26cb371229da5f72aed",
    "native_lm_eval": "dee63ba5cb421fd4674de6086ebc282971b518e766a465123144d2679ed774d6",
    "t1_arc_free": "0f44a4b544f10b65cd465711d7b0db7fb097731629aab40170fffa37ff85e865",
    "t1_likelihood": "952a9901ee8c8553e2008b1e98b47b83875fe760d603ec2cabc3b198755c7fc5",
    "t2_model": "3411e9c0cb96633ab74183a772fe48c90e1ff379d5ed4ad310529c41d9e13930",
    "t2_likelihood": "ea1aed65fb65561d5d13dae2e046126a8808d56f588b4f6174174c979d07f9b2",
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
elif 't2_likelihood' in payload:
    pkg.t2_likelihood.main()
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
    mode.add_argument("--t2", action="store_true")
    args = parser.parse_args()
    payload = {}
    for name, pin in PINS.items():
        if name in ("t2_model", "t2_likelihood") and not args.t2:
            continue
        if name == "v6_throughput" and args.t2:
            continue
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
