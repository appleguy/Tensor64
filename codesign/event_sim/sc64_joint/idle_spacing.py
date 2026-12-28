"""Shorten only the nominal demand idle wait in the matched b01 V6AD ledgers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .activation import cases
from .ledger import check, run_layer, ticks

ARMS = ("hot611","probe611")
DELAYS = (50,25,0)


def reduction(us):
    # Same integer truncation as TICKS_FROM_US on the 46.875 MHz donor.
    # Only take the difference. Preserve the measured baseline and its rounding.
    check(us in DELAYS,"unknown idle alternative")
    return ticks(50*375//8-us*375//8)


def shorter(layer,us):
    diff = reduction(us)
    if not diff:
        return layer
    width,interval = layer.period
    check(layer.early_period and interval>diff,"missing idle period")
    actions=[]
    first=True
    for a in layer.actions:
        if a[0]==2:
            if first:
                check(a[4]==layer.early,"missing early HEAD fence")
                first=False
            else:
                check(a[4]>layer.early and a[2]-diff>=a[6],"idle cut touches required compute")
                a=(*a[:2],a[2]-diff,*a[3:])
        actions.append(a)
    check(not first,"missing early list")
    # Reference remains the input schedule, so a slip still compares against
    # the same time. The chip controls how many reads are actually executed.
    return replace(layer,actions=tuple(actions),period=(width,interval-diff))


def available(root):
    for tag,i,name,layer,native,origin in cases(root):
        if tag in ARMS:
            yield tag,i,name,layer,native,origin


def job(build,name,layer,us):
    return build,f"idle{us}_{name}",shorter(layer,us),"off"


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    available_layers=list(available(args.root.resolve()))
    work=[job(args.build.resolve(),tag,layer,us)
          for us in DELAYS[1:] for tag,_,name,layer,_,_ in available_layers if name==tag]
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok=list(pool.map(lambda a:run_layer(*a),work))
    check(all(ok),"idle replay failed")


if __name__=="__main__":
    cli()
