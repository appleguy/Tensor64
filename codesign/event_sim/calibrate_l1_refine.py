"""Pin component service times from the two-boot V10 F128 fixture.

Use wl1 only for cost. Keep wl2 for a same-device repeat, not a cross-console
validation. No paired total or wait duration is a fitting target.
"""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json

ROM = "72154809d2ee22a36e04b4877714b3824d334bb8950059fa8bd6fd639ea77faa"
REFINE = "43d3dd222c957ae4284c30aa6eb98ea52efa8d123db9ce2790cc90691c2503b7"
ORDERS = ("recorded","front","under_up")
KEYS = ("trial","mode","fast","id")


def validate(doc):
    if (doc["evidence"]!="PHYS" or doc["count_hz"]!=46875000 or
            set(doc["inputs"])!={"wl1","wl2"} or len(doc["rows"])!=576):
        raise ValueError("need two V10 console boots")
    keys = {(t,m,f,i) for t in range(3) for m in range(6) for f in range(2) for i in range(8)}
    for tag,r in doc["inputs"].items():
        p=r["check"]
        if (r["rom"]!=ROM or p["rom_sha"]!=ROM or p["refine"]!=REFINE or p["phase"]!="000f0305"
                or p["evidence"]!="PHYS" or p["checks"]!=3600 or p["checked_i32"]!=884736
                or p["refine_i32"]!=294912 or p["refine_f32"]!=196608 or p["refine_bytes"]!=99072
                or p["refine_macs"]!=393216 or p["proof"]!=7 or p["checked_float_chain"]!=442368):
            raise ValueError("ROM, phase or coverage")
        if {tuple(v[k] for k in KEYS) for v in doc["rows"] if v["capture"]==tag}!=keys:
            raise ValueError("unbalanced capture")
    signatures={}
    for d in doc["rows"]:
        key=d["fast"],d["id"]
        m=d["mode"]
        if (d["hash"]!=signatures.setdefault(key,d["hash"]) or d["order"]!=ORDERS[m%3]
                or d["phase"]!=0xf0305 or d["restore"]!=d["boot"] or d["status_or"]&4
                or d["pi_start"] or d["length"]!=792576 or d["tiles"]!=96 or d["banks"]!=2
                or d["requests"]!=12+int(m>=3) or d["wait"]+d["ready"]!=d["total"]
                or not (min(d["u1"],d["u2"])>0 if m%3 else d["u1"]==d["u2"]==0)
                or d["ready"]<=sum(d[x] for x in ("u1","u2","active","pack","mix_ticks","setup"))):
            raise ValueError("broken order or physical record")


def derive(console,prior):
    path=console/"l1-panel-records-wl1-wl2-20261212.json"
    raw=path.read_bytes()
    doc=json.loads(raw)
    validate(doc)
    source=dict(file=path.name,sha256=sha256(raw).hexdigest(),rom=ROM,refinement=REFINE,
                boots={k:v["id"] for k,v in doc["inputs"].items()})
    cal=dict(hz=46875000,profile="e3fix",phase="000f0305",training=["wl1"],repeat="wl2",
             source=source,split_from=prior["sources"][1]["sha256"],cells={})
    for f,name in enumerate(("exact","fold16")):
        ref=prior["cells"][name]
        cells={}
        for order in ORDERS:
            data=[r for r in doc["rows"] if r["capture"]=="wl1" and r["fast"]==f and r["order"]==order]
            def service(k):return median(r[k] for r in data)
            # The control totals distinguish stripe from launch cost in V9.
            # Retain the V9 setup slope. Estimate only a new 96-stripe level.
            stripe=median((v["active"]-v["requests"]*ref["launch"])/96 for v in data)
            # No individual gate/down timers in this build. Retain the prior
            # split and attribute the changed input conversion to the gates.
            normal=(service("pack")-2*ref["down_pack"])/4
            control=median((v["ready"]-v["active"]-v["pack"]-v["mix_ticks"]-v["u1"]-v["u2"])
                           /v["requests"] for v in data)
            cell=dict(launch=ref["launch"],stripe=round(stripe),normal_pack=round(normal),
                      down_pack=ref["down_pack"],control=round(control),mix=round(service("mix_ticks")),
                      u1=round(service("u1")),u2=round(service("u2")))
            if not min(cell["stripe"],cell["normal_pack"],cell["control"]-300)>0:
                raise ValueError("invalid cost")
            cells[order]=cell
        cal["cells"][name]=cells
    return cal


if __name__=="__main__":
    import sys
    prior=json.loads(Path(__file__).with_name("l1_chain_20261212.json").read_bytes())
    print(json.dumps(derive(Path(sys.argv[1]),prior),indent=2,sort_keys=True))
