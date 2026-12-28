"""Offline V6QX diagnostic replay with V6QL's original ownership checks."""
import argparse
import json
from pathlib import Path

from emit import CASES, DONOR, LAYER, LIVES, PLAN, layer, module, once


def parse(lines, mode="fallback"):
    # Derive the c/t chronology independently of set_case, then reuse the
    # same 37-command readiness and retirement checks as the .238 comparator.
    forward=[("t",int(n)) for n in LIVES.split("/")]
    forward.insert(4,("c",34))
    visits=(forward+forward[::-1])*2+[("t",34),("t",65)]
    assert len(visits)==CASES
    source=layer.pinned(LAYER,DONOR.name,"check_receipt.py")
    source=source[source.index("def parse("):source.index('if __name__')]
    source=source.replace("V6QL,","V6QX,").replace("v6ql28","v6qx28")
    source=source.replace("cases=10","cases=CASES")
    source=once(source,layer.window(source,'    read("PLAN",','    lease=read("LEASE"'),
                '    read("PLAN",**dict(kv.split("=") for kv in PLAN.split(",")))\n')
    source=once(source,'    l0,l1,l2=', '''    vi,frame,heap=(n(lease,k) for k in ("vi","frame","heap"))
    if not (vi>0 and frame==81920 and vi+frame<=heap<=0xb93e0):
        raise ValueError("surface or heap overlaps guarded upper block")
    l0,l1,l2=''')
    source=once(source,"1 if i>=8 else i//4","int(i>=22)").replace("i>=8","i>=44")
    source=once(source,'        cases.append(item)', '''        if (case["reader"],n(case,"live"))!=visits[i]:
            raise ValueError("wrong reader or live length")
        item.update(live=visits[i][1],reader=visits[i][0],
                    reader_count=stamps["attention_end"]-stamps["attention"])
        cases.append(item)''')
    env=dict(vars(module("check_receipt",layer)),ARMS="r"*CASES,CASES=CASES,PLAN=PLAN,visits=visits)
    exec(source,env)
    return env["parse"](lines,mode)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("--mode",choices=("fallback","image_c"),default="fallback")
    args=cli.parse_args()
    print(json.dumps(parse(args.receipt.read_text(errors="replace").splitlines(),args.mode),indent=2))
