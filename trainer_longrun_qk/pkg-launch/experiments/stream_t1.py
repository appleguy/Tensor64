"""Emit a standalone stdin program from the pinned shared experiments. No staging."""
import argparse
from pathlib import Path
import subprocess

PINS = {
    "native_lm_eval": "dee63ba5cb421fd4674de6086ebc282971b518e766a465123144d2679ed774d6",
    "t1_arc_free": "77b3f844741c16c25c0864b11313e57ad77d554fb614805a1b4e412eb1bbb047",
    "t1_likelihood": "c51d6c58b2385dd0814762740feb0ffe96d40254780ecb11cfc79b5c8c75e305",
    "v6_throughput": "05367a9b33d7b11d573de7694b66abc797bdb1c529664215fba9c4afa5c8000f",
    "test_t1_likelihood": "4609f82c270ec2e13208dfe45feda13f2dca2d548a3ad69392eafd9255286b50",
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
else:
    pkg.t1_likelihood.main(pkg.v6_throughput)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    payload = {}
    for name, pin in PINS.items():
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
