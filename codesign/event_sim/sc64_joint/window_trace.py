"""Run the Q4-only A12 b01 workload with equal observer writes and PI trace readback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .ledger import check,run_layer
from .prep import native_cases

TAG = "probe4only611"
ARMS = (("stock",0),("stock",11),("state14",11),("state12",11))


def job(build,layer,mode):
    return build,f"trace{mode}_{TAG}",layer,"off"


def run(item):
    build,layer,mode=item
    return run_layer(*job(build,layer,mode),capture=mode)


def arguments(description,reduce=False):
    parser=argparse.ArgumentParser(description=description)
    for name in ("root","stock","state14","state12"):
        parser.add_argument(name,type=Path)
    if reduce:
        parser.add_argument("out",type=Path)
    args=parser.parse_args()
    builds={key:getattr(args,key).resolve() for key in ("stock","state14","state12")}
    check(len(set(builds.values()))==3,"need distinct release and capacity fixtures")
    return args,builds


def cli():
    args,builds=arguments(__doc__)
    work=[(builds[profile],layer,mode)
          for _,_,layer,*_ in native_cases(args.root.resolve(),(TAG,)) for profile,mode in ARMS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        ok=list(pool.map(run,work))
    check(all(ok),"recorder comparison failed")


if __name__=="__main__":
    cli()
