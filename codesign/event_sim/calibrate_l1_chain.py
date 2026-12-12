"""Derive an R1 expert-pair timing model from unmodified console score records.

Fit on the first V8 and V9 boots. Cross-check on the second V9 boot.
Input records are private and were scored against the exact Ares ROM.
"""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json


def source(path, tags, version):
    raw = path.read_bytes()
    r = json.loads(raw)
    if (r["evidence"]!="PHYS" or r["count_hz"]!=46875000 or
            set(r["inputs"])!=set(tags) or len(r["rows"])!=576):
        raise ValueError("need two complete console boots")
    for tag,record in r["inputs"].items():
        if record["rom"] != {8:"2afe3e55020ecad9b6d12d726bf32c33ede2c6ae77d1dc2b60aaa5eabd345b6c",
                             9:"48af2366400d7684ce7e06bd29a7029671d0d7fd87576acd361ba52da359c7dc"}[version]:
            raise ValueError(f"wrong build in {tag}")
        if len({(v["trial"],v["mode"],v["fast"],v["id"]) for v in r["rows"]
                if v["capture"]==tag})!=288:
            raise ValueError("duplicate or missing input")
    for v in r['rows']:
        if (v['phase'] != 0xf0305 or v['restore']!=v['boot'] or v['status_or']&4 or
                v['length']!=792576 or v["wait"]+v["ready"]!=v["total"] or
                ('mix_ticks' in v)!=(version==9)):
            raise ValueError("invalid physical observation")
    return (dict(file=path.name,sha256=sha256(raw).hexdigest(),
                 boots={k:v['id'] for k,v in r['inputs'].items()},rom=record['rom']), r['rows'])


def derive(console):
    wi, independent=source(console/'l1-panel-records-wi1-wi2-20261212.json',('wi1','wi2'),8)
    wj, live=source(console/'l1-panel-records-wj1-wj2-20261212.json',('wj1','wj2'),9)
    cal=dict(sensor="VR4300 Count",hz=46875000,profile="e3fix",phase="000f0305",
             training=["wi1","wj1"],holdout="wj2",sources=[wi,wj],cells={})
    for fast,mode in enumerate(("exact","fold16")):
        def rows(runs,tag,sub):
            data=[d for d in runs if d['capture']==tag and d['mode'] in sub and d['fast']==fast]
            if len(data)!=len(sub)*24:
                raise ValueError("unbalanced order")
            return data
        def metric(arms,key):
            return median(v[key] for v in rows(live,"wj1",arms))
        # Mode 2 and 4 cover the same 96 stripes at 12 versus 18 launches.
        # No claim that setup or stall distributions are independent.
        single=(metric([4],"active")-metric([2],"active"))/6
        stripe=(metric([2],"active")-12*single)/96
        subset=[2,4]
        packed=metric(subset,'pack')
        normal=median(v['pack'] for v in rows(independent,"wi1",subset))/6
        tail=median((v['ready']-v['active']-v['pack']-v['mix_ticks'])/v['requests']
                    for v in rows(live,"wj1",subset))
        ints=dict(launch=round(single),stripe=round(stripe),normal_pack=round(normal),
                  down_pack=round((packed-4*normal)/2),control=round(tail),mix=round(metric(subset,'mix_ticks')))
        if min(ints.values())<=0:
            raise ValueError("negative service")
        cal['cells'][mode]=ints
    return cal


if __name__=='__main__':
    import sys
    print(json.dumps(derive(Path(sys.argv[1])), indent=2, sort_keys=True))
