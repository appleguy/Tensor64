"""Verify Tick's stored physical tables against original private probe summaries."""
import argparse
import json
from pathlib import Path
from sweep import vw, sha

def run(out):
    root=Path("/Volumes/NVM/Tensor64-Private/working/factorised_head_probe")
    sources={}
    result=[]
    for run_name in ("run_20261023_2128","run_20261023_2138"):
        p=root/run_name/"fact_probe_summary.json"
        records=json.loads(p.read_text())
        sources[str(p)]={"sha256":sha(p),"blocks":len(records),"reps_per_block":[r["n_reps"] for r in records]}
        seen=set()
        for r in records:
            key=(r["mode"],r["rows"])
            if key in seen:
                continue
            seen.add(key)
            if run_name.endswith("2128"):
                fields=("a_ms_median","requant_ms_median","b_ms_median",
                        "unpack_ms_median","invalidate_ms_median","epilogue_ms_median")
                got=tuple(r[f] for f in fields);want=vw.PROBE_MS[key]
            else:
                got=(r["cinv_ms_median"],r["cunpack_ms_median"]);want=vw.PROBE_E2E_READ_MS[key]
            if got!=want:
                raise AssertionError((run_name,key,got,want))
            result.append({"run":run_name,"block":r["block"],"mode":r["mode"],"vocab":r["rows"],
                           "recorded_ms":got,"tick_table_exact":True})
        if run_name.endswith("2138") and not all(r["cached_crc_matches_uncached"] for r in records):
            raise AssertionError("cached/uncached CRC source mismatch")
    data={"evidence":"PHYS historical-source audit; HOST exact table checks; no new console execution",
          "sources":sources,"table_checks":result,"warning":"Probe absolute RSP timings differ from e2e dispatch; only scaling ratios transfer."}
    with out.open("x") as f:
        f.write(json.dumps(data,indent=2)+"\n")
    print(json.dumps({"checks":len(result),"sources":len(sources),"sha256":sha(out),"pass":True}))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
