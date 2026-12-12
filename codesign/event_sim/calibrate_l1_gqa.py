"""Reduce two physical boots of the C128 paired attention and append probe."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

SOURCE = "l1-panel-records-gqf1-gqf2-20261212.json"
DIGEST = "d447cabb461ead50ce525caa6a6b8e4f85a49817fbd2d5dd20548f96c78ca0cb"
ROM = "d85eee0796a19e135469e35c73dec6a8aae796d1d5ee4258c07b097541e8cb3e"
PHASE = "000f0305"
READ = ("qk", "bridge", "av", "finish")


def derive(directory):
    raw = (Path(directory) / SOURCE).read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("GQA evidence identity")
    capture = json.loads(raw)
    inputs = capture["inputs"]
    if sorted(inputs) != ["gqf1", "gqf2"]:
        raise ValueError("GQA boots")
    result = dict(source=SOURCE, digest=DIGEST, rom=ROM, phase=PHASE, hz=46875000,
                  reads={}, writes={}, logs=[], unit="Count per query pair or four-head append")
    readings = capture["rows"]
    writes = []
    for tag, info in sorted(inputs.items()):
        p = info["check"]
        if (p["protocol"], p["evidence"], p["rom_sha"], p["phase"], p["checks"]) != (
                "GQAX1", "PHYS", ROM, PHASE, 384):
            raise ValueError("GQA panel")
        result["logs"].append(p["log_sha"])
        writes.extend(p["writes"])
    for layout, code in [("reference", 1), ("blocked", 3), ("strided", 4)]:
        # 12 model pairs x 3 trials x two boots. Exclude synthetic stress rows.
        rows = [r for r in readings if r["mode"] == code and r["id"] < 12]
        if (len(rows) != 72 or any(r["pi_status"] & 7 for r in rows)
                or len({(r["capture"], r["trial"], r["id"]) for r in rows}) != 72):
            raise ValueError("read sample")
        # Matched pair medians include rsp_run_async, waiting and result cache ops.
        # Exclude only PI envelope instrumentation at the ends.
        result["reads"][layout] = {k: median(r[k] for r in rows) for k in READ}
    for kind, code in [("cached", 0), ("contiguous", 1), ("cde", 2), ("uncached", 3)]:
        rows = [r for r in writes if r["mode"] == code]
        if len(rows) != 8 or any(r["pi_status"] & 7 for r in rows):
            raise ValueError("write sample")
        result["writes"][kind] = {
            k: median(r[k]/r["positions"] for r in rows) for k in ("keys", "values", "scales")}
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(derive(sys.argv[1]), sort_keys=True, indent=2))
