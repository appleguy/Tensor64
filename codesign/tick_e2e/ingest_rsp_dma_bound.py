"""Ingest sparse RSP DP-clock call-bound evidence for input/output SP DMA.

The active probe brackets the *existing* DMAIn/DMAOut calls in RSP code.
Without proof of actual SP_DMA_BUSY transitions, this times the synchronous
wrapper call, not an exclusive SP bus occupancy. Reject incomplete/overlapping
or ambiguous DP clock evidence and leave Tick device prices UNKNOWN.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import json
from statistics import mean

from .ingest_tick_evidence import fields, int_field, verify_physical_result
from .ingest_rsp_command_stamp import MOD, TOKENS, MAGIC

# Source: rsp_attention_kv_sched.S and sp_attention.expand_half.
BYTES={"input":{"K":128,"V":256},"output":{"K":512,"V":256}}
SAMPLE_PER_KIND=16


def parse(log: Path, *, physical_result: Path, expected_t75: Path,
          dp_clock_hz:float, expected_phase:str) -> dict:
    if expected_phase not in BYTES:
        raise ValueError("choose input/output phase")
    if dp_clock_hz != 62_500_000:
        raise ValueError("RSP physical DPC clock-rate must match independently verified 62.5MHz")
    meta=[];rows=[];errors=[]
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("T64RSPDMA,META,"):meta.append(fields(line))
        if line.startswith("T64RSPDMA,SAMPLE,"):rows.append(fields(line))
        if line.startswith("T64RSPDMA,ERROR,"):errors.append(fields(line))
    if errors:raise ValueError(f"RSP DMA bound capture contains error records: {errors[:2]}")
    if len(meta)!=1 or len(rows)!=32:
        raise ValueError("RSP DMA sample capture not exactly one META and 32 records")
    m=meta[0]
    for key,expected in (("schema",1),("samples",16),("commands_per_sample",2),
                         ("ring_depth",1),("ring_record_bytes",16),
                         ("mailbox_bytes",128),("lost",0)):
        if int_field(m,key)!=expected:
            raise ValueError(f"RSP DMA bound metadata missing {key}={expected}")
    if (m.get("phase")!=expected_phase or m.get("clock")!="dp24" or
        m.get("scope")!="call_wall_upper_bound"):
        raise ValueError("RSP DMA bound meta has wrong phase, clock, or service scope")
    gate=verify_physical_result(physical_result,expected_t75)
    if not gate["fully_verified"]:
        raise ValueError("RSP DMA physical T75/guard not verified")
    got=set()
    by=defaultdict(list)
    output=[]
    for x in rows:
        tok=int_field(x,"tok");kind=x.get("kind")
        if tok not in TOKENS or kind not in MAGIC or (tok,kind) in got:
            raise ValueError("invalid/missing RSP DMA bound command ID")
        got.add((tok,kind))
        if (x.get("clock")!="dp24" or x.get("phase")!=expected_phase or
            x.get("scope")!="call_wall_upper_bound" or
            int_field(x,"device_exclusive")!=0):
            raise ValueError("RSP DMA sample cannot claim exclusive device service")
        start,end,delta=(int_field(x,k) for k in ("begin","end","delta"))
        if (any(y<0 or y>=MOD for y in (start,end,delta)) or
            (end-start)%MOD!=delta or delta>=MOD//2):
            raise ValueError("ambiguous RSP DMA DP-clock wrap/delta")
        sample=tok//8
        if (int_field(x,"half") != sample%2 or
            int_field(x,"head") != (sample//2)%8 or
            int_field(x,"layer") != sample%10):
            raise ValueError("RSP DMA sample geometry disagrees with sparse selector")
        ms=1000*delta/dp_clock_hz
        by[kind].append(ms)
        output.append({
            "token":tok,"kind":kind,"bytes":BYTES[expected_phase][kind],
            "dp24_delta":delta,"inclusive_call_ms":round(ms,9),
            "sp_dma_bus_exclusive_ms":None,
        })
    if len(got)!=32 or any(len(by[k])!=SAMPLE_PER_KIND for k in MAGIC):
        raise ValueError("lost or duplicated sparse SP DMA records")
    return {
        "schema":"tick-rsp-sp-dma-call-bound-v1",
        "status":"RSP_DMA_CALL_WALL_OBSERVED_EXCLUSIVE_SP_BUS_UNKNOWN",
        "capture":str(log),"phase":expected_phase,
        "geometry_bytes":BYTES[expected_phase],
        "samples_by_kind":{k:len(by[k]) for k in MAGIC},
        "clock":"RSP-DP24","dp_hz":dp_clock_hz,
        "mean_call_ms":{k:round(mean(by[k]),9) for k in MAGIC},
        "max_call_ms":{k:round(max(by[k]),9) for k in MAGIC},
        "samples":sorted(output,key=lambda r:(r["token"],r["kind"])),
        "verification":gate,
        "rsp_command_exclusive_ms":None,"sp_dma_device_exclusive_ms":None,
        "cpu_irq_exclusive_ms":None,"certificate_valid":False,
        "limitation":"RSP synchronous wrapper call wall, possible DMA wait and issue; "
          "no physical SP_DMA_BUSY/IDLE edge, interleaving or PI arbitration proof.",
    }


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("guest_usb",type=Path)
    ap.add_argument("--physical-result",type=Path,required=True)
    ap.add_argument("--expected-t75",type=Path,required=True)
    ap.add_argument("--dp-clock-hz",type=float,required=True)
    ap.add_argument("--phase",choices=("input","output"),required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    r=parse(a.guest_usb,physical_result=a.physical_result,
            expected_t75=a.expected_t75,dp_clock_hz=a.dp_clock_hz,
            expected_phase=a.phase)
    a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:r[k] for k in ("status","phase","mean_call_ms","certificate_valid")},sort_keys=True))


if __name__=="__main__":main()
