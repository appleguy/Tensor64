"""Replay a one-time failure and the first unretired suffix on the original Image C."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path

from .coalesce import plans
from .ledger import check, run_layer

# (command, zero-based sector within that command, injected failure)
CRC, RESPONSE, DATA = range(3)


def trials(root):
    layers = {i:(original,merged) for mode,i,merged,original,_,_ in plans(root) if mode=="matched"}
    for i in (1,7):
        split, joined = layers[i]
        check([d[1] for d in split.descriptors[8:10]]==[25,139] and
              joined.descriptors[8][:3]==(split.descriptors[8][0],164,split.descriptors[8][2]),
              "wrong first rank")
        if i==7:
            check((split.cursor+9)%64==0,"expected a wrap before the second command")
        for label,layer in (("split",split),("merged",joined)):
            yield f"{label}_ok",layer,None
            for index in ((24,25,54,163) if i==1 else (25,)):
                second=label=="split" and index>=25
                yield f"{label}_crc{index}",layer,(8+second,index-25*second,CRC)
            if i==1:
                yield f"{label}_nodata",layer,(9,0,DATA) if label=="split" else (8,25,DATA)
        if i==1:
            yield "split_response",split,(9,0,RESPONSE)
            check(split.descriptors[5][1]==244 and
                  split.descriptors[5][2]+244==split.descriptors[8][2],"wrong final staged page")
            yield "split_early",split,(5,243,CRC)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--tags",nargs="+",help="run only these named fault stimuli")
    args=parser.parse_args()
    cases=[case for case in trials(args.root.resolve()) if not args.tags or case[0] in args.tags]
    check(cases and (not args.tags or set(args.tags)=={x[0] for x in cases}),"unknown fault stimulus")
    def run(case):
        tag,layer,fault=case
        return run_layer(args.build.resolve(),"repair_"+tag,layer,"off",fault=fault)
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok=list(pool.map(run,cases))
    check(all(ok),"failed recovery case")


if __name__=="__main__":
    cli()
