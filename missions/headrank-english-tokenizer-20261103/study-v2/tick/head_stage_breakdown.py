"""Derived stage service subtotal, explicitly distinct from timeline wall latency."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from sweep import vw, capacity, execution_transform, sha, PI_RATIO

def run(tick,out):
    cal=vw.calibrate("p5_sd8_hold_steady",capture_root=vw.BROOT,sessions=vw.BSESSIONS)
    base=capacity.scale_dense_calibration(cal,5,2,1344,PI_RATIO)
    rows=[]
    for t in csv.DictReader(tick.open()):
        v,r=int(t["vocab"]),int(t["rank"])
        derived=execution_transform(v,r)(base)
        mask=vw._tail_mask(derived.program)
        stage=None
        head_rsp=[]
        for active,ins in zip(mask,derived.program):
            if active:
                if ins.kind=="STAGE_BEG":stage=ins.detail
                if stage=="head" and ins.kind=="RSP_SUBMIT" and ins.arg>>12==0:
                    head_rsp.append(derived.rsp_ticks[ins.arg]/46875)
                if ins.kind=="STAGE_END":stage=None
        rsp=median(head_rsp)
        cpu=vw._stage_delays_ms(derived,"head","STAGE_END")
        inv=vw._stage_delays_ms(derived,"head","CACHE_END","invalidate")
        epilogue=vw._stage_delays_ms(derived,"epilogue","STAGE_END")
        subtotal=rsp+cpu+inv+epilogue
        rows.append({"vocab":v,"rank":r,"head_rsp_ms":rsp,"head_cpu_ms":cpu,
            "invalidate_ms":inv,"epilogue_ms":epilogue,"service_subtotal_ms":subtotal,
            "service_subtotal_div_token_wall":subtotal/float(t["padded_tick_ms"]),
            "evidence":"SIM derived service subtotal; not a new PHYS stage trace or additive wall guarantee"})
    data={"schema":"tensor64-head-stage-services-v2","tick_sha256":sha(tick),"code_sha256":sha(__file__),
          "warning":"Per-static-instruction median service subtotal, not overlap-aware marginal stage latency.",
          "rows":rows}
    with out.open("x") as fh:fh.write(json.dumps(data,indent=2)+"\n")
    print(json.dumps({"sha256":sha(out),"rows":len(rows)}))
    for row in rows:
        if row["vocab"]==16384 and row["rank"] in (128,192,256,512):print(json.dumps(row))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tick",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.tick,a.out)
