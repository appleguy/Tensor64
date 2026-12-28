"""Free greedy host comparison on the exact 64 Broad64 input ID arrays.

The optional full-row observer captures all prompt routes. Each arm also
runs the ordinary last-query-only reader to verify the prefill state.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import inspect
import json
import struct
import subprocess
import sys

from v6_packet_parity import (BLOB,HERE,IMAGE_BYTES,LAYOUTS,MODEL,Q4,READER,SCALE,VALUES,
                              build,compile_probe,mixed_models,panel,v8_image)
from visitor_review import affine


def decode(name,prompt,ordinary,raw):
    p=len(prompt)
    cursor=4*32000 + p*12*2*256*2
    if len(ordinary)!=cursor or raw[:cursor]!=ordinary:
        raise ValueError("full prefill observer changed logits or FP16 cache")
    pieces,ids,steps=[],[],[]
    token=prompt[-1]
    for i in range(128-p):
        prediction,size=struct.unpack_from("<ii",raw,cursor)
        if not 0<=prediction<32000 or not 0<=size<=95:
            raise ValueError("invalid prediction or piece size")
        cursor+=8
        pieces.append(raw[cursor:cursor+size])
        cursor+=size
        count=48*(1 if i else p)
        routes=struct.unpack_from(f"<{count}i",raw,cursor)
        cursor+=4*count
        ids.append(prediction)
        steps.append(f"STEP\t{name}\t4\tfree\t{i}\t{token}\t{prediction}\t"+",".join(map(str,routes)))
        if prediction in (1,7):
            break
        token=prediction
    if cursor!=len(raw):
        raise ValueError("trailing route records")
    # Reuse the exact Broad64 treatment of a closed or unfinished reasoning
    # span, including token boundary accounting. Never persist the text.
    text=(f"PROMPT\t{name}\t"+",".join(map(str,prompt))+f"\nOUT\t{name}\t"+",".join(map(str,ids))
          +"\t"+b"".join(pieces).hex()+f"\nBYTES\t{name}\t"+"\t".join(str(len(x)) for x in pieces))
    info=affine(SimpleNamespace(read_text=lambda:text))[name]
    lengths=dict(id=name,prompt=p,generated=len(ids),reasoning=info["reasoning"],header=0,
                 reason="eos" if info["stop"] else "cap")
    return lengths,"\n".join(steps)+"\n"


def evaluate(default,full,prompts,body=None):
    from concurrent.futures import ThreadPoolExecutor
    q4=MODEL.with_name(MODEL.name.replace("Q8_0","Q4_K_M"))
    with v8_image(q4,MODEL) as (image,fd):
        a,b=compile_probe(default),compile_probe(full)
        descriptor=() if body is None else (body(image),)
        arms=(("packet",1),("native",0)) if body is None else (("body",1),)
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for arm,flag in arms:
                    def worker(entry):
                        name,prompt=entry
                        data=" ".join(map(str,[len(prompt),*prompt])).encode()
                        def invoke(exe):
                            return subprocess.check_output(
                                ["nice","-n","10",f"/proc/self/fd/{exe}",str(image),str(flag),*map(str,descriptor)],
                                input=data,pass_fds=(exe,fd,*descriptor))
                        return decode(name,prompt,invoke(a),invoke(b))
                    rows=list(pool.map(worker,prompts.items()))
                    print(json.dumps([arm,rows]),flush=True)
        finally:
            os.close(a)
            os.close(b)
            for d in descriptor:
                os.close(d)


def wire(prompts,transform=None,extra=""):
    def program(full):
        code=build(free=True,full=full)
        return code if transform is None else transform(code)
    body="None" if transform is None else "pack_body"
    return ("import json,os,struct,subprocess,sys\nfrom pathlib import Path\n"
            "from contextlib import contextmanager\nfrom itertools import accumulate\n"
            "from types import SimpleNamespace\n"
            +f"IMAGE_BYTES={IMAGE_BYTES}\nVALUES={VALUES!r}\nMODEL=Path({str(MODEL)!r})\n"
            +f"BLOB={BLOB!r}\nQ4={Q4!r}\nLAYOUTS={LAYOUTS!r}\n"
            +"\n".join(inspect.getsource(f) for f in (compile_probe,mixed_models,v8_image,affine,decode,evaluate))
            +f"\n{extra}\nevaluate({program(False)!r},{program(True)!r},{prompts!r},{body})\n")


def check(rows,prompts):
    tape="".join(trace for _,trace in rows)
    return tape,validate(tape,[r for r,_ in rows],prompts)


def validate(tape,lengths,prompts):
    from codesign.event_sim.v6_trace import read_trace
    routed=read_trace(tape.splitlines())[0][4,"free"]
    if list(routed)!=list(prompts) or [r["id"] for r in lengths]!=list(prompts):
        raise ValueError("prompt identity mismatch")
    for row in lengths:
        seq=routed[row["id"]]
        prompt=prompts[row["id"]]
        n,p=len(seq),len(prompt)
        stop=seq[-1].next_id in (1,7)
        if (n!=row["generated"] or row["prompt"]!=p or seq[0].input_id!=prompt[-1]
            or seq[0].n_input!=p or p+n>128 or (not stop and p+n!=128)
            or stop!=(row["reason"]=="eos") or not 0<=row["reasoning"]<=n-stop):
            raise ValueError("inconsistent trajectory")
    return routed


def describe(rows):
    lengths=[r for r,_ in rows]
    return dict(records=len(rows),prefill_checks=len(rows),
                prompt=sum(r["prompt"] for r in lengths),generated=sum(r["generated"] for r in lengths),
                decode=sum(r["generated"]-1 for r in lengths),
                reasoning=sum(r["reasoning"] for r in lengths),
                reasons=dict(Counter(r["reason"] for r in lengths)))


def alignment(left,right):
    """Only compare decisions and expert keys until the first different winner."""
    if left.keys()!=right.keys():
        raise ValueError("different arm membership")
    c=Counter()
    for name,a in left.items():
        b=right[name]
        c["records"]+=1
        for step,(x,y) in enumerate(zip(a,b)):
            if x.input_id!=y.input_id:
                raise ValueError("nonmatching consumed IDs before divergence")
            c["matched_positions"]+=1
            for u,v in zip(x.layers,y.layers,strict=True):
                c["matched_decision_layers"]+=1
                c["ordered_changed"]+=u!=v
                c["sets_changed"]+=set(u)!=set(v)
            if x.next_id!=y.next_id:
                c["sequences_changed"]+=1
                c["changed_first"]+=step==0
                break
        else:
            if len(a)!=len(b):
                raise ValueError("one valid sequence cannot prefix another")
            c["identical"]+=1
    return dict(c)


def run(broad,output):
    sys.path.insert(0,str(HERE.parents[2]))
    lengths=json.loads((broad/"lengths.json").read_text())["v6"]
    records=panel((broad/"v6.tsv").read_text(),lengths)
    if len(records)!=64:
        raise ValueError("expected all 64 prompts")
    prompts={k[1:]:x[0] for k,x in records.items()}
    score=dict(evidence="Free host arithmetic only",q4=Q4,q8=BLOB,reader=READER,scale=SCALE,
               context=128,kv="FP16",sampling="greedy, first maximum, stops 1 or 7, no suppression")
    routes={}
    command=["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"]
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as child:
        child.stdin.write(wire(prompts))
        child.stdin.close()
        for line in child.stdout:
            arm,rows=json.loads(line)
            if arm not in ("native","packet") or arm in routes:
                raise ValueError("unexpected or duplicate output")
            tape,routes[arm]=check(rows,prompts)
            prefix="" if arm=="packet" else "native-"
            output.mkdir(parents=True,exist_ok=True)
            (output/(prefix+"routes.tsv")).write_text(tape)
            (output/(prefix+"lengths.json")).write_text(json.dumps(dict(v6=[r for r,_ in rows]),indent=2)+"\n")
            score[arm]=describe(rows)
            print(arm,score[arm],flush=True)
        if child.wait():
            raise ValueError("Flux child failed")
    score["native_vs_packet"]=alignment(routes["native"],routes["packet"])
    (output/"free.json").write_text(json.dumps(score,indent=2)+"\n")
    return score


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("broad",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    print(run(args.broad,args.output)["native_vs_packet"])


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2
