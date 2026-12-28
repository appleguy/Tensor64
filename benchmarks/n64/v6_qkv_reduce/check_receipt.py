"""Validate both diagnostic schedules using the concurrent guest's checker."""
import argparse
import json
from pathlib import Path

from emit import ARMS, donor, once, pinned


def checker():
    scope={"__name__":"concurrent_check","ARM_ORDER":ARMS,"layer":donor.layer,
           "once":once,"pinned_layer":donor.pinned_layer}
    src=once(pinned("check_receipt.py"),"from emit import ARM_ORDER, layer, once, pinned_layer","")
    src=src.replace("V6QC,","V6QR,").replace("v6qc28","v6qr28")
    src=once(src,"def validate(lines,mode):","def validate(lines,mode,case_id):")
    src=once(src,'diagnosis=parsed["cases"][9]','diagnosis=parsed["cases"][case_id]')
    src=once(src,'line.startswith("V6QR,CASE,id=9,")','line.startswith(f"V6QR,CASE,id={case_id},")')
    src=once(src,'if line.startswith(extra[1])','if line.startswith(f"{extra[1]}id={case_id},")')
    src=once(src,'[(9,b) for b in range(16)]','[(case_id,b) for b in range(16)]')
    exec(src,scope)
    return scope["validate"]


def validate(lines,mode):
    inspect=checker()
    control=inspect(lines,mode,8)
    reduction=inspect(lines,mode,9)
    if sum(line.startswith("V6QR,ASYNC,") for line in lines)!=32:
        raise ValueError("unexpected ASYNC rows")
    keys=("band","seg","head_groups")
    jobs=lambda run:[tuple(row[k] for k in keys) for row in run["async_jobs"]]
    if jobs(control)!=jobs(reduction):
        raise ValueError("changed issue or work schedule")
    result={k:v for k,v in control.items() if k!="async_jobs"}
    result["async_jobs"]={run["cases"][i]["arm"]:run["async_jobs"]
                          for i,run in ((8,control),(9,reduction))}
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--mode",choices=("fallback","image_c"),default="fallback")
    args=cli.parse_args()
    print(json.dumps(validate(args.receipt.read_text(errors="replace").splitlines(),args.mode),indent=2))
