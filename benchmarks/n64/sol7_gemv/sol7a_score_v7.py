#!/usr/bin/env python3
"""SOL7 vs SOL5 v7 scoring. Requires >=3 MEASURED-PHYS SOL7 sessions.

Never accepts Ares/host rates as physical. Frozen SOL7-A forecasts must be
quoted unchanged from commit 2f9bac5. Outputs deterministic score JSON only.
"""
from pathlib import Path
import argparse,json,math,statistics
from datetime import datetime
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/sol7_gemv")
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
def score(receipts,controls=()):
    if len(receipts)<3:raise ValueError(">=3 independent physical timing sessions required")
    if len({str(Path(p).resolve()) for p in receipts})!=len(receipts):
        raise ValueError("Duplicate SOL7 timing receipt path")
    if len({str(Path(p).resolve()) for p in controls})!=len(controls):
        raise ValueError("Duplicate SOL5 control receipt path")
    sessions=[]
    chrono=[]
    for p in receipts:
        data=json.loads(Path(p).read_text())
        if data.get("status")!="MEASURED-PHYS PASS" or not data.get("physical_measurement_taken"):
            raise ValueError(f"Not a valid physical result: {p}")
        if data.get("kind")!="timing" or data.get("frozen_prediction_commit")!="2f9bac5":
            raise ValueError(f"Wrong experiment/freeze identity: {p}")
        matches={(r["rows"],r["cols"]):r for r in data["shapes"]}
        if not set(SOL5_CALL).issubset(matches):raise ValueError(f"Missing shapes: {p}")
        sessions.append(matches)
        chrono.append(("sol7",data["started_utc"],data["ended_utc"]))
    controls_by_shape={}
    if controls:
        if len(controls)<2:
            raise ValueError(">=2 alternating independently measured SOL5 v7 controls required")
        cs=[]
        for p in controls:
            data=json.loads(Path(p).read_text())
            if (data.get("status")!="MEASURED-PHYS PASS" or
                not data.get("physical_measurement_taken") or
                data.get("kind")!="control_sol5_v7" or
                data.get("rom_sha256")!="ee56669ada6040e713ef5675e4e20507d2ca514f444acba10bb2e811bf38f2e1"):
                raise ValueError(f"Invalid SOL5 v7 physical control: {p}")
            rows={(v["rows"],v["cols"]):v for v in data["shapes"]}
            if not set(SOL5_CALL).issubset(rows):
                raise ValueError(f"Missing control shapes: {p}")
            cs.append(rows)
            chrono.append(("sol5",data["started_utc"],data["ended_utc"]))
        # Treat control sessions as a genuine matched alternating experiment;
        # reject duplicate timestamps, missing controls or short gap.
        chronological=sorted(chrono,key=lambda x:x[1])
        # A physically executed but unselected SOL7 canary, full-matrix gate,
        # or failed upload can invalidate the global cooldown between matched
        # control sessions. Reject any additional uploaded session in the
        # selected interval, even if all five selected receipts independently
        # say PASS. Keep old captures untouched.
        selected={str(Path(p).resolve()) for p in [*receipts,*controls]}
        begin=datetime.fromisoformat(chronological[0][1])
        end=datetime.fromisoformat(chronological[-1][2])
        for extra in PRIVATE.glob("physical-*/receipt.json"):
            if str(extra.resolve()) in selected:
                continue
            try:
                x=json.loads(extra.read_text())
            except (OSError,ValueError):
                raise ValueError(f"Unreadable interleaving receipt: {extra}")
            if not x.get("physical_upload_performed"):
                continue
            if not x.get("started_utc") or not x.get("ended_utc"):
                raise ValueError(f"Untimestamped physical upload: {extra}")
            at=datetime.fromisoformat(x["started_utc"])
            until=datetime.fromisoformat(x["ended_utc"])
            if at<=end and until>=begin:
                raise ValueError(
                    f"An unselected physical SC64 session interrupts alternating "
                    f"controls and may violate global gap: {extra}")
        needed=["sol7" if i%2==0 else "sol5"
                for i in range(2*len(receipts)-1)]
        if [x[0] for x in chronological]!=needed:
            raise ValueError("Expected SOL7/SOL5 alternating sessions with SOL7 endpoints")
        if len({x[1] for x in chronological})!=len(chronological):
            raise ValueError("Duplicate session timestamps")
        for left,right in zip(chronological,chronological[1:]):
            if (datetime.fromisoformat(right[1])-datetime.fromisoformat(left[2])).total_seconds()<60:
                raise ValueError("Session gap shorter than 60 seconds")
        for shape in SOL5_CALL:
            controls_by_shape[shape]={
                "call":statistics.median(c[shape]["mmac_call"] for c in cs),
                "rsp":statistics.median(shape[0]*shape[1]*46.875/c[shape]["rsp_ticks_med"] for c in cs)}
    out=[]
    for shape in SOL5_CALL:
        call=statistics.median(s[shape]["mmac_call"] for s in sessions)
        rsp=statistics.median(s[shape]["mmac_rsp"] for s in sessions)
        point,lo,hi=FROZEN[shape]
        control=controls_by_shape.get(shape)
        reference_call=control["call"] if control else SOL5_CALL[shape]
        reference_rsp=control["rsp"] if control else SOL5_RSP[shape]
        out.append({
            "shape":f"{shape[0]}x{shape[1]}",
            "sol7_mmac_call":round(call,3),
            "sol5_v7_mmac_call":SOL5_CALL[shape],
            "ratio_call":round(call/reference_call,5),
            "sol5_reference_call":round(reference_call,3),
            "sol7_mmac_rsp":round(rsp,3),
            "sol5_v7_mmac_rsp":SOL5_RSP[shape],
            "ratio_rsp":round(rsp/reference_rsp,5),
            "sol5_reference_rsp":round(reference_rsp,3),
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
            "physical_control_count":len(controls),
            "stop_rule_comparator":"alternating fresh SOL5 v7 controls" if controls else "historical SOL5 v7 five-session medians",
            "per_shape":out,
            "body_geomean_ratio":round(body_ratio,5),
            "body_geomean_improvement_pct":round(change,3),
            "owner_stop_rule":decision}
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipts",nargs="+")
    p.add_argument("--control",action="append",default=[],
                   help="Original SOL5 v7 control receipt, repeat at least twice")
    a=p.parse_args()
    print(json.dumps(score(a.receipts,a.control),indent=2))
