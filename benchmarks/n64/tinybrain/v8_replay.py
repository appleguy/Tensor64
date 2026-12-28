"""Recover ordered expert requests on a saved V8 affine token tape without resampling."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from weight_affine import launch


def panel(source, lengths):
    tapes = {"PROMPT": {}, "OUT": {}}
    for line in source.splitlines():
        fields = line.split("\t")
        if fields[0] in tapes:
            dst = tapes[fields[0]]
            name = fields[1]
            if name in dst:
                raise ValueError("duplicate saved record " + name)
            dst[name] = tuple(map(int, fields[2].split(",")))
    names = {r["id"] for r in lengths}
    if not lengths or len(lengths) != len(names) or any(t.keys() != names for t in tapes.values()):
        raise ValueError("missing, duplicate or unexpected tape")
    result = {}
    for row in sorted(lengths, key=lambda r:r["id"]):
        key = row["id"]
        prompt, reply = (t[key] for t in tapes.values())
        n, m = len(prompt), len(reply)
        if (n != row["prompt"] or m != row["generated"] or n+m > 128
                or not prompt or not reply or any(i in (1,7) for i in reply[:-1])
                or any(i < 0 or i >= 32000 for i in (*prompt,*reply))):
            raise ValueError("invalid recorded positions " + key)
        if reply[-1] not in (1,7) and n+m != 128:
            raise ValueError("short unterminated reply " + key)
        result["R"+key] = (prompt, reply)
    return result


def traces(raw, inputs):
    """STEP zero contains all prompt routes. Every later step is one actual live token."""
    output = defaultdict(list)
    for line in raw.splitlines():
        if not line.startswith("STEP\t"):
            continue
        _, key, step, prediction, experts = line.split("\t")
        prompt, reply = inputs[key]
        i = len(output[key])
        routes = list(map(int, experts.split(",")))
        if (int(step) != i or int(prediction) != reply[i]
                or len(routes) != 48*(len(prompt) if not i else 1)
                or min(routes)<0 or max(routes)>=24
                or any(len(set(routes[j:j+4]))!=4 for j in range(0,len(routes),4))):
            raise ValueError(f"V8 replay differs at {key} step {step}")
        token = prompt[-1] if not i else reply[i-1]
        output[key].append(f"STEP\t{key[1:]}\t4\tfree\t{i}\t{token}\t{prediction}\t{experts}")
    if output.keys() != inputs.keys() or any(len(output[k]) != len(v[1]) for k,v in inputs.items()):
        raise ValueError("incomplete replay")
    return "\n".join(row for key in inputs for row in output[key])+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tape", type=Path)
    cli.add_argument("lengths", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1,5), default=3)
    args = cli.parse_args()
    batch = panel(args.tape.read_text(), json.loads(args.lengths.read_bytes())["v6"])
    # The affine driver emits STEP for names beginning with R. A nonempty guide
    # fixes all consumed tokens and the last prediction remains checked above.
    sys.stdout.write(traces(launch("fixed",batch,args.workers),batch))

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.2
