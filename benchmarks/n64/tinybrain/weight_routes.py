"""Price whole-expert reuse on the observed V6 Q8 and V8 CPU routes.

An isolated PI payload comparison. Use the joined simulator for elapsed time.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess


def route_inputs(arms, saved):
    if set(arms) != {(b,m) for b in (4,8) for m in ("free","matched")}:
        raise ValueError("expected V8 and Q8 free and matched traces")
    base = arms[8,"matched"]
    metrics = Counter()
    for (bits,mode), folds in arms.items():
        if list(folds) != list(base):
            raise ValueError("prompt identities or order differ")
        label = "v8" if bits == 4 else "q8"
        for name, predictions in folds.items():
            prompt = saved[name]["prompt"]
            if (predictions[0].input_id != prompt[-1] or predictions[0].n_input != len(prompt)
                    or len(predictions)+len(prompt)>128):
                raise ValueError("bad prompt or over budget")
            if mode == "free":
                if [s.next_id for s in predictions] != saved[name]["arms"][label.upper()]["ids"]:
                    raise ValueError("router capture changed a saved free reply")
            else:
                if [s.input_id for s in predictions] != [s.input_id for s in base[name]]:
                    raise ValueError("different forced inputs")
            metrics[f"{label}_{mode}_decode"] += len(predictions)-1
    for name, left in base.items():
        right = arms[4,"matched"][name]
        for a,b in zip(left[1:],right[1:],strict=True):
            metrics["next_changed"] += a.next_id != b.next_id
            for x,y in zip(a.layers,b.layers,strict=True):
                metrics["groups"] += 1
                metrics["rank_changed"] += x != y
                metrics["members_changed"] += set(x) != set(y)
                metrics["replaced"] += len(set(x)-set(y))
    return metrics


def compare_cache(cache, folds, geometry, pool):
    # Leave the whole prompt out of placement. Keep the same number of bytes
    # available on every prompt. A dynamic slot can accept the largest bundle.
    shapes = geometry["layers"]
    sizes = [(s["gate"]+s["up"])*512+s["down"]*768 for s in shapes]
    band = geometry["tied"]*128
    slots = pool//max(sizes)
    sequences = {n:[s.layers for s in steps[1:]] for n,steps in folds.items()}
    metrics = Counter()
    metrics.update(slots=slots,head_bands=pool//band)
    for hold, rows in sequences.items():
        train = [v for n,v in sequences.items() if n!=hold]
        pins = cache.layout(cache.frequencies(train,12),slots)
        split = cache.fit(train,12,slots)[slots]
        trials = {"pins":(pins,cache.replay(rows,pins)),
                  "hybrid":(split,cache.replay(rows,split)),
                  "lru":((),cache.global_lru(rows,slots))}
        for policy,(plan,misses) in trials.items():
            fill = sum(len(p)*s for (p,_),s in zip(plan,sizes))
            # No initial dynamic contents. An admission retains an expert
            # already fetched for this token. No RDRAM copy latency credited.
            gain = sum((4-count)*size for vec in misses
                       for count,size in zip(vec,sizes,strict=True))
            metrics[policy+"_net"] += gain-fill
            metrics[policy+"_gross"] += gain
            metrics[policy+"_fill"] += fill
            metrics[policy+"_dynamic_slots"] += sum(d for _,d in plan)
        metrics["head_net"] += (len(rows)-1)*(pool//band)*band
        metrics["steps"] += len(rows)
    return dict(metrics)


def analyze(lines, layouts, saved):
    arms,_ = read_trace(lines)
    metrics = route_inputs(arms,saved)
    for (bits,mode),folds in arms.items():
        label = "v8" if bits == 4 else "q8"
        geometry = layouts["Q4+V" if bits==4 else "Q8"]
        for pool in (1<<20,2<<20,3<<20):
            result = compare_cache(cache,folds,geometry,pool)
            for name,value in result.items():
                metrics[f"{label}_{mode}_{pool>>20}m_{name}"] = value
    return dict(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes",type=Path)
    parser.add_argument("layouts",type=Path)
    parser.add_argument("sweep",type=Path)
    args = parser.parse_args()
    # Execute the checkout's exact route reader and planner in memory on Flux.
    src = Path(__file__).resolve()
    code = src.parents[3]/"codesign"
    data = json.loads(args.sweep.read_text())["rows"]
    panel = {k:dict(prompt=v["prompt"],arms={arm:{"ids":v["arms"][arm]["ids"]}
                    for arm in ("V8","Q8")}) for k,v in data.items()}
    program = ("import types\ncache=types.ModuleType('route_cache')\n"
               f"exec({(code/'planner/route_cache.py').read_text()!r},cache.__dict__)\n"
               + (code/'event_sim/v6_trace.py').read_text() + "\n"
               + src.read_text().split('\nif __name__ == "__main__":',1)[0]
               + f"\nprint(json.dumps(analyze({args.routes.read_text().splitlines()!r},"
               f"{json.loads(args.layouts.read_text())!r},{panel!r}),indent=2))\n")
    subprocess.run(["fleet-ssh","flux","python3","-B","-"],input=program.encode(),check=True)
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.20.6
