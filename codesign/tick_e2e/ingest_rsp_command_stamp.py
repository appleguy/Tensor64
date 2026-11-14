#!/usr/bin/env python3
"""Validate the opt-in sparse RSP DPC_CLOCK command bracket.

These are inclusive command execution walls (RSP compute + SP DMA waits,
interruptions and extra telemetry DMA after the recorded bracket).
No *exclusive* RSP or SP-DMA occupancy may be asserted. DP clock frequency
must be independently measured on console, never inferred from CPU Count.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from .ingest_tick_evidence import fields, int_field, verify_physical_result

MOD=1<<24
TOKENS=tuple(range(0,128,8))
MAGIC={"K":"T64K","V":"T64V"}


def parse(log:Path, *, dp_clock_hz:float, result:Path | None=None, expected_t75:Path | None=None)->dict:
    if not 0 < dp_clock_hz < 1_000_000_000:
        raise ValueError("provide validated physical DP clock rate, positive <1 GHz")
    metas=[];sample=[];errors=[]
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("T64RSPCMD,META,"):metas.append(fields(line))
        elif line.startswith("T64RSPCMD,SAMPLE,"):sample.append(fields(line))
        elif line.startswith("T64RSPCMD,ERROR,"):errors.append(line)
    if errors:raise ValueError(f"RSP stamp missing or overwritten: {errors[:2]}")
    if len(metas)!=1:raise ValueError("expected one RSP command sample META")
    m=metas[0]
    if any((int_field(m,k)!=v for k,v in {
        "schema":1,"samples":16,"commands_per_sample":2,
        "ring_depth":1,"ring_record_bytes":16,"mailbox_bytes":128,"lost":0}.items())):
        raise ValueError("RSP command stamp version/shape/loss not verified")
    if m.get("clock")!="dp24" or len(sample)!=32:
        raise ValueError("RSP DP clock sample count or type invalid")
    samples=[];seen=set();bykind=defaultdict(list)
    for r in sample:
        tok=int_field(r,"tok");kind=r.get("kind")
        key=(tok,kind)
        if tok not in TOKENS or kind not in MAGIC or key in seen:
            raise ValueError(f"duplicated/unknown command sample {key}")
        seen.add(key)
        if r.get("clock")!="dp24" or int_field(r,"device_exclusive")!=0:
            raise ValueError("RSP command scope is inclusive, not exclusive")
        begin,end,delta=[int_field(r,k) for k in ("begin","end","delta")]
        if not all(0<=x<MOD for x in (begin,end,delta)) or ((end-begin)%MOD)!=delta or delta>=MOD//2:
            raise ValueError("RSP DP clock ambiguous wrap or invalid delta")
        # This example is token-index deterministic; a captured short run must
        # preserve which layer/head/half was sampled.
        sample_idx=tok//8
        expected_half=sample_idx%2
        if int_field(r,"half")!=expected_half or int_field(r,"head")!=(sample_idx//2)%8:
            raise ValueError("RSP sample source geometry drift")
        ms=1000.0*delta/dp_clock_hz
        row={"token":tok,"kind":kind,"delta_dp24":delta,
             "duration_ms_inclusive":round(ms,9),"source":"RSP DPC_CLOCK (CP0 reg11)"}
        samples.append(row);bykind[kind].append(ms)
    if len(seen)!=32:raise ValueError("missing token/kind pair")
    if result is None or expected_t75 is None:
        gate={"fully_verified":False,"reason":"no paired guarded full-T75 physical result"}
    else:
        gate=verify_physical_result(result,expected_t75)
    return {"schema":"g3-rsp-command-stamp-candidate-v1",
            "status":"RSP_INCLUSIVE_COMMAND_DURATION_ONLY_NOT_DEVICE_EXCLUSIVE",
            "clock":"dp24","dp_hz":dp_clock_hz,
            "dp_clock_hz_is_operator_supplied_not_independently_verified":True,
            "samples":sorted(samples,key=lambda x:(x["token"],x["kind"])),
            "means_ms_inclusive":{kind:round(mean(values),9) for kind,values in sorted(bykind.items())},
            "verification":gate,
            "rsp_exclusive_ms":None,"sp_dma_exclusive_ms":None,
            "pi_exclusive_ms":None,"certified":False,
            "warning":"RSP start/end include SP DMA and stalls; DMAOut of telemetry occurs after captured end, but perturbs following work. Null-clock control and independent SP DMA bounds required."}


def main()->None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("guest_usb",type=Path)
    ap.add_argument("--dp-clock-hz",type=float,required=True,
                    help="measured physical DP clock rate, NOT nominal RSP Hz")
    ap.add_argument("--physical-result",type=Path,required=True)
    ap.add_argument("--expected-t75",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    d=parse(a.guest_usb,dp_clock_hz=a.dp_clock_hz,
            result=a.physical_result,expected_t75=a.expected_t75)
    a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:d[k] for k in ("status","means_ms_inclusive","certified")},sort_keys=True))


if __name__=="__main__":main()
