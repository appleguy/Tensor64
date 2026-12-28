"""Compare the direct-reader control and cached CPU decoder on the same GGUF.

Runs on the host already holding the pinned file, without staging another model.
The two prompts run in a single process in menu order. Only immutable bands
survive the transition from one prompt to the next.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from active_experts import BLOB, MODEL, compile_probe, source


def execute(code):
    fd = compile_probe(code)
    try:
        result = subprocess.run(["nice", "-n", "10", f"/proc/self/fd/{fd}",
                                 str(MODEL), "both", "128"], pass_fds=(fd,),
                                check=True, capture_output=True)
    finally:
        os.close(fd)
    samples = {key: {"prompt": [], "step": []} for key in ("sky", "mirror")}
    for line in result.stderr.decode().splitlines():
        kind, name, index, *values = line.split()
        rows = samples[name][kind]
        if int(index) != len(rows):
            raise ValueError(line)
        rows.append(list(map(int, values)))
    return samples, result.stdout


def compare(control, cached):
    output = {}
    for key in ("sky", "mirror"):
        a, b = control[key], cached[key]
        prompt = [x[0] for x in a["prompt"]]
        ids = [x[0] for x in a["step"]]
        if (a["prompt"] != b["prompt"] or ids != [x[0] for x in b["step"]] or
                not ids or ids[-1] not in (1, 7) or len(prompt) + len(ids) > 128):
            raise ValueError(f"sequence changed or invalid on {key}")
        rows = []
        for i, (left, right) in enumerate(zip(a["step"], b["step"], strict=True)):
            amount = 36 if i else (0 if key == "sky" else 30)
            delta = [x - y for x, y in zip(left[1:], right[1:], strict=True)]
            if delta != [amount * 104448, amount, amount * 104448, amount]:
                raise ValueError((key, i, delta))
            rows.append(dict(step=i, control=left[1:], cached=right[1:]))
        output[key] = dict(prompt=prompt, ids=ids, steps=rows)
    return output


def run(build):
    if MODEL.resolve().name != BLOB or MODEL.stat().st_size != 408867040:
        raise ValueError("unexpected GGUF snapshot")
    control, text = execute(build)
    cached, other = execute("#define TB_HEAD_CACHE\n" + build)
    if text != other:
        raise ValueError("generated reply bytes changed")
    rows = compare(control, cached)
    checked = sum(len(row["ids"]) for row in rows.values())
    print(json.dumps(dict(scope="PC file-backed sectors, native Q8_0, FP16 KV",
                          columns=["requested_bytes", "reader_calls", "sector_bytes",
                                   "sector_reads"], prompts=rows,
                          metrics=dict(matched_ids=checked, matched_text_bytes=len(text),
                                       warm_sector_bytes_saved=36*104448,
                                       second_prompt_first_bytes_saved=30*104448,
                                       cold_read_delta=0)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", help="Git revision for all C sources")
    args = parser.parse_args()
    build = "".join(source(name, args.ref) for name in ("tinybrain.c", "vocab.c", "host.c"))
    # Use the existing in-memory host compiler. No runtime source tree or build copy.
    payload = ("import os, json, subprocess\nfrom pathlib import Path\n"
               f"MODEL=Path({str(MODEL)!r})\nBLOB={BLOB!r}\n"
               + "".join(inspect.getsource(fn) for fn in (compile_probe, execute, compare, run))
               + f"run({build!r})\n")
    subprocess.run(["fleet-ssh", "flux", "python3", "-B", "-"],
                   input=payload.encode(), stdout=sys.stdout, check=True)
