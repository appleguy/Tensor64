#!/usr/bin/env python3
"""Independent complete-head synthetic mass reference for blocked CUDA tests.

Pure stdlib, Windows native. Reads PRIVATE full per-original-output-ID maps.
Keeps all source control classes in a 16385th residual analysis bucket.
Never renormalizes top-K or feeds synthetic probabilities to students.
"""
from __future__ import annotations
import argparse,hashlib,json,math,time
from pathlib import Path
WIDTHS={"Mellum2":98304,"Gemma4":262144,"Xing4":131072}
RESIDUAL=16384

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def single(values,name,temperature):
    start=time.perf_counter()
    width=len(values)
    # Source logits are deterministic, finite and nonuniform, but not real
    # teacher logits. Two independent normalization / reduction orders.
    logits=[math.sin((i+3)*0.000197)+0.38*math.cos((i+17)*0.000313)
            +2.15*math.sin((i+1)*0.0011) for i in range(width)]
    scaled=[v/temperature for v in logits]
    ma=max(scaled)
    unnormalized=[math.exp(x-ma) for x in scaled]
    denom=math.fsum(unnormalized)
    p=[x/denom for x in unnormalized]
    q=[0.0]*(RESIDUAL+1)
    for idx,prob in enumerate(p):q[values[idx]]+=prob
    total=math.fsum(q)
    residual=sum(prob for idx,prob in enumerate(p) if values[idx]==RESIDUAL)
    if abs(total-1)>5e-12 or q[0]!=0 or q[1]!=0 or abs(q[RESIDUAL]-residual)>5e-12:
        raise RuntimeError("Native full-head mass/PAD/EOS/residual proof failed")
    return {"name":name,"width":width,"temperature":temperature,
        "total_mass":total,"residual_mass":q[RESIDUAL],
        "eos0_unqualified":q[0],"pad1":q[1],
        "student_inbound_nonzero":sum(x>0 for x in q[2:RESIDUAL]),
        "cpu_wall_ms":round(1000*(time.perf_counter()-start),3)}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--maps",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError("Write-once CPU reference output already present")
    agg=json.loads((args.maps/"AGGREGATE.json").read_text(encoding="utf-8"))
    if set(agg["models"])!=set(WIDTHS) or agg["real_teacher_logits_used"]:
        raise ValueError("Expected untrained three-source structural geometry")
    cases=[]
    for name,width in WIDTHS.items():
        map_file=args.maps/(name+"_PRIVATE_FULL_NATIVE_HEAD_MAP_V1.json")
        if sha(map_file)!=agg["models"][name]["mapping_sha256"]:
            raise RuntimeError("Source full-map SHA changed")
        doc=json.loads(map_file.read_text(encoding="utf-8"))
        ids=doc["native_to_student_or_residual"]
        if len(ids)!=width or any(not (2<=k<=RESIDUAL) for k in ids):
            raise ValueError("Full-native source classes invalid or student PAD/EOS injected")
        for t in (0.7,1.0,2.0):
            case=single(ids,name,t)
            cases.append(case)
            print("CPU_REFERENCE_OK",json.dumps({"name":name,
                "temperature":t,"residual":round(case["residual_mass"],9),
                "nonzero_student_ids":case["student_inbound_nonzero"]},sort_keys=True),flush=True)
    result={"schema":"t64-native-full-head-synthetic-cpu-mass-v1",
       "host":"WRX80 native Windows CPU",
       "source_map_shas":{k:v["mapping_sha256"] for k,v in agg["models"].items()},
       "student_ordinary_width":16382,"eos0":0,"pad1":1,
       "residual_analytic_bucket":16384,
       "cases":cases,"cases_passed":len(cases),"gpu_used":False,
       "actual_teacher_logits_used":False,"student_trained":False,
       "hardware_gate_ruling":"GPU2 CUDA run separately withheld for unreviewed 24h nvlddmkm fatal records; this is not GPU evidence."}
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("FULL_HEAD_CPU_REFERENCE_COMPLETE",json.dumps({
      "cases":len(cases),"sha256":sha(args.output)},sort_keys=True))
if __name__=="__main__":
    main()
