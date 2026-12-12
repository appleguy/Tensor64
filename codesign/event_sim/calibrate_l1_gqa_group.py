"""Reduce the GQAX four-KV group probe independently of the single-pair fit."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

SOURCE = "l1-panel-records-gqg1-gqg2-20261212.json"
DIGEST = "9ce1f101a8b0a94bb5cfec0d6a5430aea6252731dd4f47144a5751fa2e27526e"
ROM = "ebb3760eb532215a90414cfb0097071c10ed11e726b9e63d9daf586d452a40c9"
PATHS = ("serial", "single", "double")


def derive(directory):
    raw = (Path(directory)/SOURCE).read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("GQA group capture identity")
    boots = json.loads(raw)["inputs"]
    if sorted(boots) != ["gqg1", "gqg2"]:
        raise ValueError("group boots")
    result = dict(source=SOURCE, digest=DIGEST, rom=ROM, hz=46875000,
                  phase="000f0305", logs=[], unit="Count per four-head group", cases={})
    reads, stores = [], []
    for name in sorted(boots):
        p = boots[name]["check"]
        if (p["evidence"], p["protocol"], p["rom_sha"], p["phase"], p["chain_pi_bytes"]) != (
                "PHYS", "GQAX1", ROM, "000f0305", 72*66048):
            raise ValueError("GQA physical envelope")
        result["logs"].append(p["log_sha"])
        reads.extend(r for r in p["chain"] if r["group"] < 3)
        stores.extend(r for r in p["writes"] if r["mode"] == 3)
    if len(stores) != 8 or any(r["pi_status"] & 7 for r in stores):
        raise ValueError("GQA append")
    result["uncached"] = {k: median(r[k]/r["positions"] for r in stores)
                          for k in ("keys", "values", "scales")}
    for m in range(6):
        rows = [r for r in reads if r["mode"] == m]
        launches = 6 if m % 3 == 2 else 8
        if len(rows) != 36 or any(r["launches"] != launches or r["pi_status"] & 7 for r in rows):
            raise ValueError("incomplete physical sample")
        # Exclude the measured PI submission and drain. The parent graph already owns PI.
        key = PATHS[m % 3] + ("_burst" if m >= 3 else "")
        result["cases"][key] = dict(launches=launches, samples=len(rows),
            service=median(r["total"]-r["issue"]-r["drain"] for r in rows),
            send=median(r["send"] for r in rows), wait=median(r["wait"] for r in rows),
            bridge=median(r["bridge"] for r in rows), finish=median(r["finish"] for r in rows))
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(derive(sys.argv[1]),sort_keys=True,indent=2))
