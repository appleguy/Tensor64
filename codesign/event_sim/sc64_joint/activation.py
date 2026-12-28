"""Run matched V6AD clocks on the stock chip at the posted611 list and PI addresses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .prep import native_cases, e, check, run_layer, job


PAIRED = ("hot611","carry611","probe611","cautious611")
ISOLATED = ("hot611","probe611","probe4only611","probe6only611")


def cases(root,policies=PAIRED):
    seen = {}
    for tag,i,layer,native,origin,*_ in native_cases(root,policies):
        key = (i,layer.render())
        name = seen.setdefault(key,tag)
        if tag=="carry611":
            check(name=="hot611","no-check activation differs from hot on b01")
        yield tag,i,name,layer,native,origin


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("build",type=Path)
    args = parser.parse_args()
    work = [job(args.build.resolve(),tag,layer) for tag,_,name,layer,_,_
            in cases(args.root.resolve()) if name==tag]
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok = list(pool.map(lambda a: run_layer(*a),work))
    check(all(ok),"invalid activation replay")


if __name__=="__main__":
    cli()
