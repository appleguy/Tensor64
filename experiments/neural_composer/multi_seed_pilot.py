"""Reproducible CPU-only event GRU multi-seed/data diversity evaluation.

All data and detailed results are private. Consistent evaluation windows and
eligible source splits across arms; training runs are independent starts.
"""
import argparse
import hashlib
import json
from pathlib import Path
from .cohort import _first, _windows
from .neural_events import train, evaluate


def run(manifest, out, seeds=(1996,2003,2010), cohorts=(32,128), steps=192):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Same 16 long-form eligible validation songs for every arm.
    valid = _first(manifest, "valid", 16, 769)
    train_max = _first(manifest, "train", max(cohorts), 769)
    windows2 = list(_windows(valid,48,1997))
    from .long_form_pilot import long_windows
    windows8 = list(long_windows(valid,384,1998))
    windows16 = list(long_windows(valid,768,1999))
    report = {
        "schema": "t64composer-multiseed-v1",
        "evidence": "HOST_CPU_TRAINING",
        "training_budget": steps,
        "train_sizes": list(cohorts),
        "train_ids_sha256": {
            str(size): hashlib.sha256("\n".join(
                ident for ident,_ in train_max[:size]).encode()).hexdigest()
            for size in cohorts
        },
        "valid_ids_sha256": hashlib.sha256("\n".join(
            ident for ident,_ in valid).encode()).hexdigest(),
        "seeds": list(seeds),
        "window_sha256": {
            k: hashlib.sha256(b"".join(bytes(n for row in rows for n in row)
                                      for _,rows in wins)).hexdigest()
            for k,wins in (("2s",windows2),("8bars",windows8),("16bars",windows16))
        },
        "results": []
    }
    for size in cohorts:
        for seed in seeds:
            net,r = train(train_max[:size], windows2, hidden=64,
                          steps=steps, sequence=48, batch_size=4, seed=seed)
            report["results"].append({
                "train_songs":size, "seed":seed, "2s":r,
                "8bars":evaluate(net, windows8),
                "16bars":evaluate(net, windows16),
            })
            (out/"results.partial.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    (out/"results.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=192)
    p.add_argument("--seeds",type=int,nargs="+",default=[1996,2003,2010])
    p.add_argument("--cohorts",type=int,nargs="+",default=[32,128])
    args=p.parse_args()
    result=run(args.manifest,args.out,steps=args.steps,
               seeds=tuple(args.seeds),cohorts=tuple(args.cohorts))
    print(json.dumps(result["results"],indent=2))
