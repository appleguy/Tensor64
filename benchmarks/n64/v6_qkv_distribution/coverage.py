"""Compare live reader branch counts to the archived ordered controls.

Instrument only the CPU-host version of the paired reader, on a second path
from the guest's untimed scalar census. The hardware decoder is independent.
"""
import argparse
import inspect
import json
from pathlib import Path
import sys

from emit import CASES,HERE,LIVES,compose,once
sys.path.insert(0,str(HERE.parent/"tinybrain"))
from v6_context_branch import compile_probe,fixtures,observe,run

SEQUENCE=[(v,d) for v in map(int,LIVES.split("/")) for d in "qr"]
VISITS=(SEQUENCE+SEQUENCE[::-1])*2+[(v,d) for v in (34,65) for d in "qr"]
KEYS=("n","skip","zero","far","wide")
EXTENDED=KEYS+("reduce","tiny","exp","near")


def collect():
    src=once(observe(compose("host"),2),"    if (control34) {",
             "    branch_layer=3;\n    if (control34) {")
    src=once(src,"    if (float_bad(q,q_ref,D)",
             "    branch_finish(live_rows);\n    if (float_bad(q,q_ref,D)")
    code="import os,sys,subprocess\n"+inspect.getsource(compile_probe)+inspect.getsource(fixtures)
    head,rows=run(code+f"\nfixtures({{'qd':{src!r}}})\n")
    if len(rows)!=CASES or len(head)!=1 or "ok=1" not in head[0]:
        raise ValueError((head,len(rows)))
    cells={"q":{},"r":{}}
    for i,((v,d),row) in enumerate(zip(VISITS,rows,strict=True)):
        if (row["live"]!=v or row["layer"]!=3 or row!=cells[d].setdefault(v,row)
                or row["zero"]!=12 or (d=="r" and row["skip"])):
            raise ValueError((i,v,d,row))
    return cells


def totals(rows):
    rows=tuple(rows)
    counts={k:sum(row[k] for row in rows) for k in EXTENDED}
    if counts["exp"]+counts["skip"]!=counts["n"] or counts["zero"]!=12*len(rows):
        raise ValueError("incomplete threshold census")
    return counts


def compare(cells,folder):
    fixture=json.loads((folder/"fixtures.json").read_text())
    actual=json.loads((folder/"body.json").read_text())
    if cells["q"]!={r["live"]:r for r in fixture["qx"]}:
        raise ValueError("control not identical to V6QX")
    subset={r["live"]:r for r in actual["l3"] if r["live"] in cells["r"]}
    if not actual["identical_route"] or list(subset)!=[34,48,64,65,96]:
        raise ValueError("b01 L3 overlap changed")
    return dict(cells=cells,overlap=subset,
                common={**{k:totals(cells[k][v] for v in subset) for k in "qr"},
                        "b01_l3":totals(subset.values())},
                full={k:totals(cells[k].values()) for k in "qr"},
                b01_all_decode=actual["decode"],b01_l3=actual["by_layer"][3])


def check(rows,cells):
    # Keep this check on coverage, order and off-clock oracle equivalence.
    # The registered decoder also validates the full transfer lifecycle.
    rows=[s.split(",") for s in rows if s.startswith("V6QD,")]
    records=[(fields[1],dict(item.split("=",1) for item in fields[2:])) for fields in rows]
    cases=[r for kind,r in records if kind=="CASE"]
    branch=[r for kind,r in records if kind=="BRANCH"]
    count=[r for kind,r in records if kind=="CHECK" and r["ok"]=="1"]
    pi=[r for kind,r in records if kind=="PI"]
    if (len(cases)!=CASES or len(branch)!=CASES or len(count)!=CASES or len(pi)!=4*37 or
        records[-1]!=("END",dict(mode="fallback",cases=str(CASES),errors="0",restored="1"))):
        raise ValueError("incomplete Ares coverage")
    for i,((v,d),c,b) in enumerate(zip(VISITS,cases,branch,strict=True)):
        ref=cells[d][v]
        if (c["id"]!=str(i) or c["reader"]!="t" or c["dist"]!=d or c["live"]!=str(v) or
                c["diag"]!=str(int(i>=80)) or b["id"]!=str(i) or
                any(ref[k]!=int(b["terms" if k=="n" else k]) for k in KEYS)):
            raise ValueError((i,v,d,c,b,ref))
    return dict(records=len(rows),matches=len(branch),pi=len(pi),checks=len(count),
                lean=80,diagnostic=4,mode="fallback",timing_usable=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch",type=Path)
    parser.add_argument("--ares",type=Path)
    args=parser.parse_args()
    result=compare(collect(),args.branch)
    if args.ares:
        result["ares"]=check(args.ares.read_text(errors="replace").splitlines(),result["cells"])
    print(json.dumps(result,indent=2))
