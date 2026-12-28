"""Compare serial, grouped and tiled V8 on a transient mix of the two publisher files."""
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from active_experts import BLOB, MODEL, compile_probe, source
from weight_mix import LAYOUTS, mixed_models
from weight_pair import Q4
from export_v8 import IMAGE_BYTES, VALUES, v8_image


def samples(code, path, handles, *, serial=False, reject=()):
    exe = compile_probe(code, sanitize=True)
    try:
        def invoke(model, *args):
            return subprocess.run(["nice","-n","10",f"/proc/self/fd/{exe}",str(model),*args],
                                  pass_fds=(exe,*handles), capture_output=True)
        for wrong in reject:
            failed = invoke(wrong,"sky","1")
            if failed.returncode == 0 or b"Expected" not in failed.stderr:
                raise ValueError(f"wrong image did not fail at bind: {failed.stderr[-180:]}")
        proc = invoke(path,"both","128",*(["serial"] if serial else []))
        if proc.returncode != 0:
            raise ValueError(proc.stderr[-500:])
    finally:
        os.close(exe)
    rows = {name:dict(prompt=[],step=[],limit=False) for name in ("sky","mirror")}
    for line in proc.stderr.decode().splitlines():
        kind,name,i,*rest = line.split()
        r = rows[name]
        if kind == "limit":
            r["limit"] = True
            continue
        if int(i) != len(r[kind]):
            raise ValueError(line)
        r[kind].append(list(map(int,rest)))
    return rows,proc.stdout


def check(reader):
    originals = dict(Q8=MODEL, Q4=MODEL.with_name(MODEL.name.replace("Q8_0","Q4_K_M")))
    item = {}
    with v8_image(originals["Q4"],originals["Q8"],metadata=item) as (image,fd):
        handles = (fd,)
        if item["bytes"] != 239386336 or item["swaps"] != [f"blk.{i}.attn_v.weight" for i in range(12)]:
            raise ValueError("unexpected V8 mix")
        rows,rendered = samples(reader,image,handles,reject=originals.values())
        scalar,text = samples("#define TB_SCALAR_ATTENTION\n"+reader,image,handles,serial=True)
        if text != rendered:
            raise ValueError("rendered mismatch")
        result = dict(mix=item, metrics=dict(plain_images_rejected=2), prompts={})
        for name,r in rows.items():
            steps = r["step"]
            ids = [v[0] for v in steps]
            count = len(r["prompt"])
            if (not 0 < len(ids) <= 128-count or ids != [v[0] for v in scalar[name]["step"]]
                    or r["prompt"] != scalar[name]["prompt"] or r["limit"] != scalar[name]["limit"]
                    or r["limit"] != (ids[-1] not in (1,7)) or r["limit"] and count+len(ids) != 128):
                raise ValueError(f"serial/grouped mismatch {name}")
            result["metrics"].update({name+"_prompt": count, name+"_predicted": len(ids),
                                      name+"_prefill_serial_bytes": scalar[name]["step"][0][1],
                                      name+"_prefill_tiled_bytes": steps[0][1],
                                      name+"_decode_bytes": steps[1][1] if len(steps)>1 else 0})
            result["prompts"][name] = dict(prompt_ids=[v[0] for v in r["prompt"]], ids=ids,
                                           capped=r["limit"],counts=steps)
        print(json.dumps(result))


if __name__ == "__main__":
    build = ("#define TB_V8\n"+source("tinybrain.c",None)
             +"\n#define initialized vocab_initialized\n"+source("vocab.c",None)
             +"\n#undef initialized\n"+source("host.c",None))
    body = ("import json,os,struct,subprocess,sys\nfrom pathlib import Path\n"
            + "from contextlib import contextmanager\n"
            + f"IMAGE_BYTES={IMAGE_BYTES}\nVALUES={VALUES!r}\n"
            + f"MODEL=Path({str(MODEL)!r})\nBLOB={BLOB!r}\nQ4={Q4!r}\nLAYOUTS={LAYOUTS!r}\n"
            + "\n".join(inspect.getsource(f) for f in (compile_probe,mixed_models,v8_image,samples,check))
            + f"\ncheck({build!r})\n")
    subprocess.run(["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"],
                   input=body, text=True, check=True)

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.23
