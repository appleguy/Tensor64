"""Rebuild CPU bridge and length profiles from two physically checked GQAX boots.

A bridge observation holds everything but CPU arithmetic and the PI burst
constant. A prefix observation is indexed by length, with only one fixture
and two boots per cell. These are service envelopes, not CPU busy counters.
"""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

SOURCE = "l1-panel-records-gqi1-gqi2-20261212.json"
DIGEST = "4b00bc0d0deafc278389aa6d71126183bc584ab32f1ed797f8fa8410e4d28202"
ROM = "7a36c87779b94b302121228d40d5692a717b74fb1b2c4f295f557d3ad0dd6e82"
PATHS = ("scalar", "scale64", "exp2", "both")
LIVE = ("prefix_fixed", "prefix_trim")
FIELDS = ("send", "wait", "bridge", "finish")


def service(row):
    total = sum(row[k] for k in FIELDS)
    if (total != row["total"] - row["drain"] - row["issue"] or
            row["pi_status"] & 7 or row["launches"] != 6 or total <= 0):
        raise ValueError("GQAX service window")
    return total


def derive(directory):
    raw = (Path(directory) / SOURCE).read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("GQAX bridge capture identity")
    boots = json.loads(raw)["inputs"]
    if sorted(boots) != ["gqi1", "gqi2"]:
        raise ValueError("missing physical boot")
    result = dict(source=SOURCE, digest=DIGEST, rom=ROM, hz=46875000, phase="000f0305",
                  logs=[], unit="Count per four-head group", cases={}, prefixes={})
    rows, writes, prefixes = [], [], {}
    verify = {}
    for name in sorted(boots):
        p = boots[name]["check"]
        if (p["evidence"], p["protocol"], p["rom_sha"], p["phase"], p["checks"],
                p["bridge_pi_bytes"], p["live_pi_bytes"]) != (
                "PHYS", "GQAX1", ROM, result["phase"], 384, 128*66048, 256*66048):
            raise ValueError("GQAX envelope")
        result["logs"].append(p["log_sha"])
        if any(status & 7 for status in p["boot"]):
            raise ValueError("PI boot")
        writes.extend(row for row in p["writes"] if row["mode"] == 3)
        seen = set()
        for r in p["bridge"]:
            service(r)
            seen.add((r["mode"], r["trial"], r["group"]))
            if r["group"] != 3:  # stress data are correctness checks only here
                rows.append(r)
        if len(p["bridge"]) != 256 or seen != {
                (m,t,g) for m in range(8) for t in range(8) for g in range(4)}:
            raise ValueError("bridge coverage")
        seen = set()
        for r in p["live"]:
            key = r["arm"], r["length"]
            seen.add(key)
            if r["group"] != (key[1]-1) % 4 or verify.setdefault(key[1],r["output"]) != r["output"]:
                raise ValueError("length identity")
            prefixes.setdefault(key, []).append(service(r))
        if len(p["live"]) != 512 or seen != {(m,l) for m in range(4) for l in range(1,129)}:
            raise ValueError("length coverage")
    if len(writes) != 8 or any(r["pi_status"] & 7 for r in writes):
        raise ValueError("uncached append")
    result["uncached"] = {k: median(r[k]/r["positions"] for r in writes)
                          for k in ("keys", "values", "scales")}
    for m in range(8):
        sample = [r for r in rows if r["mode"] == m]
        name = PATHS[m & 3] + ("_burst" if m & 4 else "")
        result["cases"][name] = dict(launches=6, samples=len(sample),
            service=median(map(service, sample)), **{k:median(r[k] for r in sample) for k in FIELDS})
    for m in range(4):
        name = LIVE[m & 1] + ("_burst" if m & 2 else "")
        result["prefixes"][name] = [median(prefixes[m,l]) for l in range(1,129)]
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(derive(sys.argv[1]), sort_keys=True, indent=2))
