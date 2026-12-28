"""Check whether the V6C positive-normal scale decoder covers pinned V8 tensors."""
import inspect
import json
from pathlib import Path
import subprocess
import sys

from active_experts import MODEL
from weight_pair import Q4


def scale_stats(raw, width, offset):
    import numpy as np
    if len(raw) % width or not 0 <= offset <= width-2:
        raise ValueError("bad scale offset")
    words = np.ndarray((len(raw)//width,), dtype="<u2", buffer=raw, offset=offset, strides=(width,))
    magnitude = words & 0x7fff
    exponent = magnitude >> 10
    values = words.view("<f2").astype(np.float64)
    with np.errstate(invalid="ignore",over="ignore"):
        fixed = np.ldexp(values,24)
        safe = np.isfinite(fixed) & (fixed >= -32768) & (fixed <= 32767)
        exact = safe & (fixed == np.rint(fixed)) & (words != 0x8000)
    examples={}
    for category,index in (("small",np.argmin(magnitude)),("large",np.argmax(magnitude)),
                           ("min",np.argmin(values)),("max",np.argmax(values))):
        examples[category] = int(words[index])
    return dict(blocks=int(words.size), negative=int((words >> 15).sum()),
                max_abs_bits=int(magnitude.max()), match_fixed=int(exact.sum()), examples=examples,
                zero=int((magnitude==0).sum()), nonfinite=int((exponent==31).sum()),
                subnormal=int(((exponent==0) & (magnitude>0)).sum()),
                unsupported=int(((words < 0x400) | (words >= 0x7c00)).sum()),
                min_bits=int(words.min()), max_bits=int(words.max()))


def census():
    sys.path.insert(0,str(Path.home()/"llama.cpp/gguf-py"))
    from gguf import GGUFReader
    source=MODEL.with_name(MODEL.name.replace("Q8_0","Q4_K_M"))
    if subprocess.check_output(["zhash",str(source)],text=True).split()[0]!=Q4:
        raise ValueError("not the pinned publisher Q4_K_M")
    reader=GGUFReader(str(source))
    rows={}
    for t in reader.tensors:
        if t.name != "token_embd.weight" and "_exps." not in t.name:
            continue
        kind=t.tensor_type.name
        b=memoryview(reader.data)[t.data_offset:t.data_offset+t.n_bytes]
        if kind=="Q6_K":
            rows[t.name]={"q6":scale_stats(b,210,208)}
        elif kind=="Q4_K":
            rows[t.name]={"q4":scale_stats(b,144,0),"q4_min":scale_stats(b,144,2)}
        else:
            raise ValueError((kind,t.name))
    expected={"token_embd.weight"} | {f"blk.{i}.ffn_down_exps.weight" for i in (0,3,6,9,10,11)}
    if {t for t,v in rows.items() if "q6" in v}!=expected or len(rows)!=37:
        raise ValueError("V8 packet selection changed")
    metrics={}
    for set_name,kind in (("q6_head","q6"),("q6_down","q6"),("q4","q4"),("q4_min","q4_min")):
        items=[v[kind] for t,v in rows.items() if kind in v and
               (t=="token_embd.weight")== (set_name=="q6_head")]
        for field in ("blocks","negative","zero","subnormal","nonfinite","unsupported","match_fixed"):
            metrics[set_name+"_"+field]=sum(row[field] for row in items)
    print(json.dumps(dict(zhash=Q4,metrics=metrics,tensors=rows),indent=2))


if __name__=="__main__":
    body=("from pathlib import Path\nimport json, subprocess, sys\n"
          +f"MODEL=Path({str(MODEL)!r})\nQ4={Q4!r}\n"
          +inspect.getsource(scale_stats)+inspect.getsource(census)+"\ncensus()\n")
    subprocess.run(["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"],
                   input=body,text=True,check=True)

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.23
