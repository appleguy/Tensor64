"""Matched, fixed-ID V8 comparison. Only aggregate differences leave Flux.

The regular mixed reader and Q6 scale helper are pinned. The optional host
harness observes the actual selected routes, attended vectors and FP16 cache.
It does not change the reader, the input tape, or the canonical mixed image.
"""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys

from active_experts import BLOB, MODEL, compile_probe, source
from export_v8 import IMAGE_BYTES, VALUES, v8_image
from v8_replay import panel
from weight_mix import LAYOUTS, mixed_models
from weight_pair import Q4

READER = "47c2b0cf2fec640a37727143a5a9f2f576feb8d3"
SCALE = "2953325041a116e5c6c738cdfc412540225fc879"
HERE = Path(__file__).resolve().parent


def build(*,free=False,full=False):
    codec,driver = (HERE/"v6_packet_parity.c").read_text().split("/* PARITY_DRIVER */")
    header = subprocess.check_output(
        ["git","show",SCALE+":benchmarks/n64/common/t64_q6_scale.h"],cwd=HERE,text=True)
    reader = source("tinybrain.c",READER)
    # Using TB_ROUTE changes prompt execution by disabling TB_LAST_ONLY.
    # Observe just after the selected rows are known, inside the original loop.
    def replace(needle,replacement):
        nonlocal reader
        if reader.count(needle)!=1:
            raise ValueError("reader observation point changed: "+needle)
        reader = reader.replace(needle,replacement)
    anchor = "static int project_as("
    replace(anchor,header+"\n"+codec+"\n"+anchor)
    replace("y = tb_v8_dot_q6(row, jobs[t].in, cols);",
            "y = observed_q6(row,jobs[t].in,cols,t,base+j);")
    replace("attend(layer, i);","""attend(layer, i);
        memcpy(observed_attn[position+i][layer],tile[i].attn.attended,D*sizeof(float));""")
    replace("if (mix(i, n-first))","route_base = position + first; if (mix(i, n-first))")
    replace("route(&tile[t]);","""route(&tile[t]);
        memcpy(observed_routes[route_base+t][layer],tile[t].ffn.ids,SELECTED*sizeof(int));""")
    prefix="#define TB_V8\n"
    if free:
        prefix+="#define TB_PACKET_FREE\n#define TB_CAPTURE_LOGIT(i,v) (head[0][i]=(v))\n"
    if full:
        prefix+="#define TB_ALL_PROMPT_ROWS\n"
    guard="#ifdef TB_LAST_ONLY" if full else "#ifndef TB_LAST_ONLY"
    return (prefix+reader+"\n#define initialized vocab_initialized\n"
            +source("vocab.c",READER)+"\n#undef initialized\n#define main original_main\n"
            +source("host.c",READER)+"\n#undef main\n"+guard+"\n#error wrong execution\n#endif\n"
            +driver)


def inputs(short,broad,route_path):
    sys.path.insert(0,str(HERE.parents[2]))
    from codesign.event_sim.v6_trace import read_trace
    saved=json.loads(short.read_bytes())["prompts"]
    cases=[(k,saved[k]["prompt_ids"],saved[k]["ids"],None) for k in ("sky","mirror")]
    tapes=panel((broad/"v6.tsv").read_text(),json.loads((broad/"lengths.json").read_bytes())["v6"])
    with route_path.open() as f:
        routes=read_trace(f)[0][4,"free"]
    if len(tapes)!=64 or set(routes)!={k[1:] for k in tapes}:
        raise ValueError("expected complete Broad64")
    # Preselect by record order, before looking at any reader prediction.
    for i,(key, (prompt,answer)) in enumerate(list(tapes.items())[:4]):
        trace=routes[key[1:]]
        if (len(trace)!=len(answer) or tuple(row.next_id for row in trace)!=answer
                or trace[0].input_id!=prompt[-1] or trace[0].n_input!=len(prompt)):
            raise ValueError("reference routes do not match their own saved history")
        cases.append((f"broad_{i}",prompt,answer[:8],[r.layers for r in trace[:8]]))
    for _,prompt,answer,_ in cases:
        if not prompt or not answer or len(prompt)+len(answer)>128 or any(
                not 0<=k<32000 for k in (*prompt,*answer)):
            raise ValueError("bad input panel")
    return cases


def unpack(raw,p,n):
    import numpy as np
    m = p+n-1
    cursor = 0
    def take(kind,*shape):
        nonlocal cursor
        a = np.frombuffer(raw,kind,int(np.prod(shape)),cursor).reshape(shape)
        cursor += a.nbytes
        return a
    records=take("<i4",n,1+4*32000)
    logits=records[:,1:].view("<f4").reshape(n,4,32000)
    routes=take("<i4",m,12,4)
    attention=take("<f4",m,12,768)
    cache=take("<u2",12,4,2,m,64)
    down=take("<f8",6)
    checks=take("<u8",3)
    if cursor!=len(raw) or not np.isfinite(logits).all() or not np.isfinite(attention).all():
        raise ValueError("truncated panel or invalid floats")
    if not np.array_equal(records[:,0],logits[:,0].argmax(axis=1)):
        raise ValueError("reader selection mismatch")
    valid=np.ones((m,12),bool)
    valid[:p-1,11]=False
    if (not np.all(routes[~valid]==-1) or np.any(routes[valid]<0) or np.any(routes[valid]>=24)
            or np.any(np.diff(np.sort(routes[valid],axis=-1),axis=-1)==0)):
        raise ValueError("invalid last-query routes")
    if down[0]!=((5*m+n)*4*768) or checks[0]!=2*(2*int(down[0])+3*32000*n):
        raise ValueError("missing Q6 down or head slabs")
    return dict(logits=logits,routes=routes,attention=attention,cache=cache,
                down=down,checks=checks,valid=valid)


def decision(base,trial):
    """All rows are matched on consumed history, including post-divergence rows."""
    import numpy as np
    changed=base.argmax(axis=1)!=trial.argmax(axis=1)
    err=np.abs(base.astype(np.float64)-trial)
    return dict(n=len(base),top1=int(changed.sum()),prefill_top1=int(changed[0]),
                first_changed=int(changed.argmax()) if changed.any() else None,
                logits=int(err.size),bits=int((base.view("<u4")!=trial.view("<u4")).sum()),
                mae=float(err.mean()),maximum=float(err.max()))


def compare(ref,arm):
    import numpy as np
    base=ref["logits"][:,0]
    full,rounded,code,two=arm["logits"].transpose(1,0,2)
    r0,r1=ref["routes"],arm["routes"]
    changed=(r0!=r1).any(axis=2)
    sets=(np.sort(r0,axis=2)!=np.sort(r1,axis=2)).any(axis=2)
    att=ref["attention"].view("<u4")!=arm["attention"].view("<u4")
    cache=ref["cache"]!=arm["cache"]
    # Exact host rescoring of the selected candidates at this arm's own state.
    # Stable ordering preserves the first vocabulary id on a tied logit.
    choices=np.argsort(-code,kind="stable",axis=1)[:,:8]
    winners=base.argmax(axis=1)
    rescore={}
    for k in (2,4,8):
        ids=np.sort(choices[:,:k],axis=1)
        top=np.take_along_axis(full,ids,axis=1).argmax(axis=1)
        best=ids[np.arange(len(top)),top]
        rescore[k]=dict(vs_reference=int((best!=winners).sum()),
                        vs_local_fp=int((best!=full.argmax(axis=1)).sum()))
    d=arm["down"]
    by_layer=lambda a:[int(v) for v in a]
    return dict(
        vs_reference={k:decision(base,v) for k,v in
                      (("fp",full),("rounded_fp",rounded),("packet",code),("two_pass",two))},
        local_order=decision(rounded,code),local_quant=decision(full,rounded),rerank=rescore,
        routes=dict(total=int(ref["valid"].sum()),ordered=int(changed.sum()),sets=int(sets.sum()),
                    ordered_by_layer=by_layer(changed.sum(axis=0)),sets_by_layer=by_layer(sets.sum(axis=0))),
        attention=dict(total=int(ref["valid"].sum())*768,bits=int(att.sum()),
                       by_layer=by_layer(att.sum(axis=(0,2)))),
        kv=dict(total=int(cache.size),k=int(cache[:,:,0].sum()),v=int(cache[:,:,1].sum()),
                by_layer=by_layer(cache.sum(axis=(1,2,3,4)))),
        local_down=dict(rows=int(d[0]),packet_mae=float(d[1]/d[0]),order_mae=float(d[2]/d[0]),
                        two_pass_mae=float(d[3]/d[0]),changed=int(d[4]),order_changed=int(d[5])),
        signed_checks=dict(zip(("total","negative","subnormal"),by_layer(arm["checks"]))))


def saved_differences(arm,p,answer,routes):
    import numpy as np
    x=arm["logits"].argmax(axis=2)
    out=dict(top1_fp=int((x[:,0]!=answer).sum()),top1_packet=int((x[:,2]!=answer).sum()))
    if routes is not None:
        a=arm["routes"][p-1:]
        b=np.asarray(routes)
        if b.shape!=a.shape or np.any(a<0):
            raise ValueError("incomplete saved route positions")
        out.update(layers=len(b)*12,ordered=int((a!=b).any(axis=2).sum()),
                   sets=int((np.sort(a,axis=2)!=np.sort(b,axis=2)).any(axis=2).sum()))
    return out


def evaluate(code,cases):
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    q4=MODEL.with_name(MODEL.name.replace("Q8_0","Q4_K_M"))
    meta={}
    with v8_image(q4,MODEL,metadata=meta) as (image,fd):
        exe=compile_probe(code)
        def worker(case):
            name,prompt,answers,routes=case
            p,n=len(prompt),len(answers)
            payload=" ".join(map(str,[p,n,*prompt,*answers[:-1]])).encode()
            def run(variant):
                stdout=subprocess.check_output(
                    ["nice","-n","10",f"/proc/self/fd/{exe}",str(image),str(variant)],
                    input=payload,pass_fds=(exe,fd))
                return unpack(stdout,p,n)
            ref=run(0)
            out=dict(prompt=p,steps=n,saved_top1=int((ref["logits"][:,0].argmax(axis=1)!=answers).sum()))
            if not name.startswith("broad_") and out["saved_top1"]:
                raise ValueError("fixed default differs from saved verify_v8")
            for i,variant in enumerate(("fp","packet","two_pass","rounded_fp")):
                arm=ref if i==0 else run(i)
                stats=compare(ref,arm)
                stats["vs_saved"]=saved_differences(arm,p,answers,routes)
                if i==1:
                    packet_arm=arm
                elif i==3:
                    out["order_only"]=compare(arm,packet_arm)
                if stats["attention"]["by_layer"][0] or stats["kv"]["by_layer"][0] or stats["routes"]["ordered_by_layer"][0]:
                    raise ValueError("Q6 change observed before first Q6 down")
                out[variant]=stats
            return name,out
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                rows=dict(pool.map(worker,cases))
        finally:
            os.close(exe)
    return dict(evidence="Host arithmetic on fixed inputs only",mix=meta,reader=READER,scale=SCALE,
                q4=Q4,q8=BLOB,cases=rows)


def aggregate(cases):
    """Separate the reader control tapes from the saved PC route excerpts."""
    out={}
    for group in ("short","broad"):
        records=[r for name,r in cases.items() if name.startswith("broad_")==(group=="broad")]
        if not records:
            continue
        n=sum(r["steps"] for r in records)
        scores=out[group]=dict(records=len(records),steps=n)
        for mode in ("fp","packet","two_pass","rounded_fp","order_only"):
            variants=[r[mode] for r in records]
            def total(*path):
                def value(record):
                    for key in path:
                        record=record[key]
                    return record
                return sum(value(record) for record in variants)
            dots=total("local_down","rows")
            score=scores[mode]=dict(
                head={k:dict(top1=total("vs_reference",k,"top1"),
                             prefill=total("vs_reference",k,"prefill_top1"),
                             bits=total("vs_reference",k,"bits"),logits=total("vs_reference",k,"logits"),
                             mae=sum(r["vs_reference"][k]["mae"]*r["vs_reference"][k]["n"]
                                     for r in variants)/n,
                             maximum=max(r["vs_reference"][k]["maximum"] for r in variants))
                      for k in ("fp","rounded_fp","packet","two_pass")},
                rerank={k:total("rerank",k,"vs_reference") for k in ("2","4","8")},
                routes={k:total("routes",k) for k in ("ordered","sets","total")},
                kv={k:total("kv",k) for k in ("k","v","total")},
                attention={k:total("attention",k) for k in ("bits","total")},
                signed_checks=total("signed_checks","total"),
                down_mae={k:sum(r["local_down"][k]*r["local_down"]["rows"] for r in variants)/dots
                          for k in ("packet_mae","two_pass_mae","order_mae")},
                local_order_top1=total("local_order","top1"))
            if "vs_saved" in variants[0]:
                score["vs_saved"]={k:total("vs_saved",k) for k in variants[0]["vs_saved"]}
    return out


def run(cases):
    body=("import json,os,struct,subprocess,sys\nfrom pathlib import Path\n"
          "from contextlib import contextmanager\n"
          +f"IMAGE_BYTES={IMAGE_BYTES}\nVALUES={VALUES!r}\nREADER={READER!r}\nSCALE={SCALE!r}\n"
          +f"MODEL=Path({str(MODEL)!r})\nBLOB={BLOB!r}\nQ4={Q4!r}\nLAYOUTS={LAYOUTS!r}\n"
          +"\n".join(inspect.getsource(f) for f in
                    (compile_probe,mixed_models,v8_image,unpack,decision,compare,saved_differences,evaluate))
          +f"\nprint(json.dumps(evaluate({build()!r},{cases!r}),allow_nan=False))\n")
    return json.loads(subprocess.check_output(
        ["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"],input=body,text=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short",type=Path)
    parser.add_argument("broad",type=Path)
    parser.add_argument("routes",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    data=run(inputs(args.short,args.broad,args.routes))
    data["aggregate"]=aggregate(data["cases"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,indent=2)+"\n")
    for name,r in data["cases"].items():
        print(name,r["steps"],"saved",r["saved_top1"],"vs fp",r["packet"]["vs_reference"]["packet"]["top1"])


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2
