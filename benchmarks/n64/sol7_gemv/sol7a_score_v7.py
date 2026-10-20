#!/usr/bin/env python3
"""SOL7 vs SOL5 v7 scoring. Requires >=3 MEASURED-PHYS SOL7 sessions.

Never accepts Ares/host rates as physical. Frozen SOL7-A forecasts must be
quoted unchanged from commit 2f9bac5. Outputs deterministic score JSON only.
"""
from pathlib import Path
import argparse,json,math,statistics
SOL5_CALL={(512,512):116.07,(1024,512):119.25,
           (512,1024):120.03,(8192,128):80.29}
SOL5_RSP={(512,512):131.72,(1024,512):132.47,
          (512,1024):125.65,(8192,128):121.17}
FROZEN={
 (512,512):(135.0,112.0,157.0),
 (1024,512):(136.2,113.0,158.0),
 (512,1024):(132.8,110.0,155.0),
 (8192,128):(137.9,114.0,159.0)
}
BODY=((512,512),(1024,512),(512,1024))
def score(receipts):
    if len(receipts)<3:raise ValueError(">=3 independent physical timing sessions required")
    sessions=[]
    for p in receipts:
        data=json.loads(Path(p).read_text())
        if data.get("status")!="MEASURED-PHYS PASS" or not data.get("physical_measurement_taken"):
            raise ValueError(f"Not a valid physical result: {p}")
        if data.get("kind")!="timing" or data.get("frozen_prediction_commit")!="2f9bac5":
            raise ValueError(f"Wrong experiment/freeze identity: {p}")
        matches={(r["rows"],r["cols"]):r for r in data["shapes"]}
        if not set(SOL5_CALL).issubset(matches):raise ValueError(f"Missing shapes: {p}")
        sessions.append(matches)
    out=[]
    for shape in SOL5_CALL:
        call=statistics.median(s[shape]["mmac_call"] for s in sessions)
        rsp=statistics.median(s[shape]["mmac_rsp"] for s in sessions)
        point,lo,hi=FROZEN[shape]
        out.append({
            "shape":f"{shape[0]}x{shape[1]}",
            "sol7_mmac_call":round(call,3),
            "sol5_v7_mmac_call":SOL5_CALL[shape],
            "ratio_call":round(call/SOL5_CALL[shape],5),
            "sol7_mmac_rsp":round(rsp,3),
            "sol5_v7_mmac_rsp":SOL5_RSP[shape],
            "ratio_rsp":round(rsp/SOL5_RSP[shape],5),
            "frozen_point":point,"frozen_interval":[lo,hi],
            "frozen_range_hit":lo<=call<=hi
        })
    # IMPORTANT: stop rule uses BODY per-call only, not head nor RSP-only.
    body_ratio=math.exp(sum(math.log(next(x["ratio_call"] for x in out
                          if x["shape"]==f"{s[0]}x{s[1]}")) for s in BODY)/len(BODY))
    change=100*(body_ratio-1)
    decision=("STOP GEMV kernel work" if change<5 else
              "ONE MORE TURN targeting measured gap" if change<10 else
              "CONTINUE")
    return {"source":"MEASURED-PHYS only",
            "original_prediction_commit":"2f9bac5",
            "physical_session_count":len(sessions),
            "per_shape":out,
            "body_geomean_ratio":round(body_ratio,5),
            "body_geomean_improvement_pct":round(change,3),
            "owner_stop_rule":decision}
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",nargs="+")
    a=p.parse_args()
    print(json.dumps(score(a.receipts),indent=2))
