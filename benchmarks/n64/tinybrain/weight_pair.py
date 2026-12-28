"""Paired V6 greedy evaluation and optional multi-precision PC comparison on Flux."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

Q4 = "10077c9f1f4789994420912a97f6e219a57cf0d0f377828c8e50dee146429675"

def review(path, key=False):
    """Show final answers with randomized left/right order, or reveal the key."""
    rng=random.Random(8128)
    for name,row in json.loads(path.read_text())["rows"].items():
        sides=["8","4"]
        rng.shuffle(sides)
        if key:
            print(name,*sides)
            continue
        print(name,row["question"])
        for label,side in zip("AB",sides):
            reply=row["text"+side]
            text=reply.rsplit("</think>",1)[-1].strip()
            if "<think>" in text:
                text="[no final answer]"
            end="stop" if row["q"+side][-1] in (1,7) else "limit"
            print(label,end,repr(text))


def execute(source_text, paths, data, workers, extra_fds=(), cxx_flags=()):
    """Compile once on the CPU host, then partition independent questions across workers."""
    from concurrent.futures import ThreadPoolExecutor
    llama = Path.home() / "llama.cpp"
    lib = llama / "build/bin"
    obj,exe = os.memfd_create("pair.o"),os.memfd_create("pair")
    op,ep = f"/proc/self/fd/{obj}",f"/proc/self/fd/{exe}"
    try:
        subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wno-deprecated-declarations",
                        "-pipe",f"-I{llama}/include",f"-I{llama}/ggml/include",*cxx_flags,
                        "-x","c++","-","-c","-o",op],pass_fds=(obj,),
                       input=source_text.encode(),check=True)
        subprocess.run(["g++",op,f"-L{lib}",f"-Wl,-rpath,{lib}","-lllama","-lggml","-lggml-base",
                        "-o",ep],pass_fds=(obj,exe),check=True)
        env = dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4",LD_LIBRARY_PATH=str(lib))
        def shard(i):
            rows = data.splitlines(keepends=True)[i::workers]
            return subprocess.check_output(["nice","-n","10",ep,*paths],input="".join(rows),
                                           text=True,pass_fds=(exe,*extra_fds),env=env)
        with ThreadPoolExecutor(workers) as pool:
            return "".join(pool.map(shard,range(workers)))
    finally:
        os.close(obj)
        os.close(exe)


def sweep_inputs(paths, mixes, prefill):
    """Keep the original paired sweep unless continuing one layout from a fixed cue."""
    if prefill is None:
        return paths, ["--sweep", *paths.values()]
    if len(mixes) != 1 or not prefill.strip() or "\x00" in prefill:
        raise ValueError("A nonempty prefill requires a single mixed layout")
    name, = mixes
    return {name: paths[name]}, ["--mixed-prefill", prefill, paths[name]]


def run_sweep(src, panel, workers, mixes=(), routes=False, prefill=None):
    folder=Path("/mnt/d/t64/v6-weight-c128-20261227")
    paths={"Q8":MODEL, "Q4":MODEL.with_name(MODEL.name.replace("Q8_0","Q4_K_M")),
           "Q5":folder/"Q5_K_M.gguf","Q6":folder/"Q6_K.gguf",
           "F16":MODEL.with_name(MODEL.name.replace("Q8_0","F16"))}
    hashes={k:subprocess.check_output(["zhash",p],text=True).split()[0] for k,p in paths.items()}
    assert hashes==dict(Q8=BLOB,Q4=Q4,
        F16="560fefef1957b50e65232a82e7d275c84137bfe0904d6952bfd5a303689c4954",
        Q5="7eb1d93d02e58a7edf8645df8380d0b5e99730cd9e9e8d11df177c3f267b5f95",
        Q6="05c62de362ab35860f8eb9f340cdf67707401f4415374dfca4205adbee20770d"),hashes
    assert [p.stat().st_size for p in paths.values()]==[408867040,238510816,276113984,316065344,768106720]
    version=subprocess.check_output(["git","-C",Path.home()/"llama.cpp","rev-parse","HEAD"],text=True).strip()
    data="".join(f"{key}\t{question}\n" for key,question in panel.items())
    details,handles={},[]
    try:
        if mixes:
            paths,details,handles=mixed_models(paths,mixes)
        if routes:
            prompts, saved = accepted()
            assert list(paths)==["Q8","V8"] and len(details["V8"]["swaps"])==12
            data=""
            for name in BASE:
                prompt=prompts[name]["prompt_ids"]
                steps=saved[name][:128-len(prompt)]
                gold=[int(row[6]) for row in steps]
                assert [int(row[5]) for row in steps]==[prompt[-1],*gold[:-1]]
                data+=" ".join(map(str,[name,len(prompt),len(gold),*prompt,*gold]))+"\n"
            raw=execute(src,["--routes",*paths.values()],data,workers,handles)
            rows=raw.splitlines()
            order={name:i for i,name in enumerate(BASE)}
            assert {(r[1], r[2], r[3]) for r in map(str.split,rows)} == {
                (name,b,m) for name in BASE for b in ("8","4") for m in ("matched","free")
            }
            for row in sorted(rows,key=lambda line:order[line.split("\t")[1]]):
                _,name,bits,mode,i,token,pred,keys=row.split("\t")
                if mode=="matched":
                    assert token==saved[name][int(i)][5]
                print(row)
            return
        paths,argv = sweep_inputs(paths, mixes, prefill)
        raw=execute(src,argv,data,workers,handles)
    finally:
        for fd in handles:
            os.close(fd)
    rows={}
    def ids(s): return list(map(int,s.split(",")))
    for line in raw.splitlines():
        key,prefix,*parts=line.split("\t")
        assert key in panel and key not in rows and len(parts)==4*len(paths)
        prompt=ids(prefix)
        arms={}
        for i,k in enumerate(paths):
            d,x,y,t=parts[4*i:4*i+4]
            fixed,reply=ids(x),ids(y)
            assert len(prompt)+len(reply)<=128 and not any(v in STOP for v in reply[:-1])
            assert reply[-1] in STOP or len(prompt)+len(reply)==128
            control=arms["Q8"]["ids"] if i else reply
            assert len(fixed)==len(control)
            changes=[j for j,(a,b) in enumerate(zip(control,fixed)) if a!=b]
            assert (fixed==control)==(reply==control)
            if changes: assert reply[:changes[0]+1]==fixed[:changes[0]+1]
            arms[k]=dict(ids=reply,forced=fixed,changed=changes,kl_sum=float(d),stop=reply[-1] in STOP,
                         text=bytes.fromhex(t).decode("utf8","replace"))
        rows[key]=dict(question=panel[key],prompt=prompt,arms=arms)
    assert rows.keys()==panel.keys()
    result=dict(llama=version,revision=REVISION,cache="f16/f16",cap=128,
                hashes=hashes,files={k:p.name if not details else k for k,p in paths.items()},
                layouts=details,rows={k:rows[k] for k in panel})
    if prefill is not None:
        result["assistant_prefill"] = prefill
    print(json.dumps(result))


def run_pair(source_text, questions, check):
    llama = Path.home() / "llama.cpp"
    version = subprocess.check_output(["git","-C",llama,"rev-parse","HEAD"],text=True).strip()
    alt = MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))
    if alt.resolve(strict=True).name != Q4 or alt.stat().st_size != 238510816:
        raise ValueError("wrong Q4_K_M revision")
    original,_ = accepted()
    panel = {name: (original[name]["prompt_ids"], original[name]["question"]) for name in BASE}
    for line in (DIRECTORY/"heldout-v359.ids").read_text().splitlines():
        key,*ids = line.split()
        panel[key] = list(map(int,ids)), questions[key]
    assert len(panel) == 23
    if check:
        panel = {key:panel[key] for key in ("S01","S03")}
    data = "".join(f"{key} {len(ids)} "+ " ".join(map(str,ids))+"\n"
                   for key,(ids,_) in panel.items())
    raw=execute(source_text,[MODEL,MODEL if check else alt],data,1)
    rows = {}
    for line in raw.splitlines():
        key,kl,peak,x,y,z,left,right = line.split("\t")
        a,b,c = [list(map(int,s.split(","))) for s in (x,y,z)]
        ids,question = panel[key]
        assert key not in rows and len(a)==len(b)
        assert all(len(t)+len(ids)<=128 and
                   (len(t)+len(ids)==128 or t[-1] in STOP) and
                   not any(i in STOP for i in t[:-1]) for t in (a,c))
        changes = [i for i,(u,v) in enumerate(zip(a,b)) if u!=v]
        assert bool(changes)==(a!=c)
        if changes:
            assert b[:changes[0]+1]==c[:changes[0]+1]
        if check:
            assert not changes and float(kl)<1e-8 and left==right
        rows[key]=dict(prompt=ids,question=question,q8=a,q4_forced=b,q4=c,changed=changes,
                       kl_sum=float(kl),kl_max=float(peak),
                       text8=bytes.fromhex(left).decode("utf8","replace"),
                       text4=bytes.fromhex(right).decode("utf8","replace"))
    assert rows.keys()==panel.keys()
    n = sum(len(v["q8"]) for v in rows.values())
    metrics = dict(prompts=len(rows),steps=n,changed=sum(len(v["changed"]) for v in rows.values()),
                   kl_nats=sum(v["kl_sum"] for v in rows.values())/n,
                   exact=sum(v["q8"]==v["q4"] for v in rows.values()),
                   stopped8=sum(v["q8"][-1] in STOP for v in rows.values()),
                   stopped4=sum(v["q4"][-1] in STOP for v in rows.values()),
                   stopped_answer_exact=sum(v["q8"][-1] in STOP and v["q4"][-1] in STOP
                       and v["text8"].rsplit("</think>",1)[-1]==v["text4"].rsplit("</think>",1)[-1]
                       for v in rows.values()))
    print(json.dumps(dict(llama=version,revision=REVISION,control=BLOB,
                     candidate=BLOB if check else Q4,cache="f16/f16",metrics=metrics,rows=rows)))


if __name__ == "__main__":
    import active_experts as shared
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true",help="compare Q8 with itself")
    parser.add_argument("--routes", action="store_true", help="emit Q8 and V8 top-four routes on the capped native panel, matched and free")
    parser.add_argument("--sweep",type=Path,help="key, question, gold TSV for Q8/Q4/Q5/Q6/F16")
    parser.add_argument("--mix",nargs="+",help="mixed weight layouts from weight_mix.py (requires --sweep)")
    parser.add_argument("--mixed-prefill",help="Supply an assistant prefix for one --mix layout only. "
                        "Prompt IDs include the prefix. Reply IDs and text contain just the continuation.")
    parser.add_argument("--workers",type=int,choices=range(1,6),default=3)
    parser.add_argument("--review",type=Path,help="show blinded final answers from a saved run")
    parser.add_argument("--key",action="store_true",help="unblind arm order after review")
    args=parser.parse_args()
    if args.mixed_prefill is not None and (not args.sweep or len(args.mix or []) != 1
                                          or args.routes or args.review or args.self_test
                                          or not args.mixed_prefill.strip()):
        parser.error("--mixed-prefill needs a nonempty cue, --sweep and exactly one --mix layout")
    if args.review:
        review(args.review,args.key)
        sys.exit()
    def driver(file):
        return Path(file).read_text().rsplit('\nif __name__ == "__main__":',1)[0]
    root=Path(__file__).parent
    prompts=dict(line.split("\t",1) for line in (root/"head_heldout.tsv").read_text().splitlines())
    src=(root/"weight_pair.cpp").read_text()
    payload=driver(shared.__file__)+"\n"+driver(__file__)+f"\nrun_pair({src!r},{prompts!r},{args.self_test})\n"
    if args.routes:
        if args.sweep or args.mix or args.self_test: parser.error("--routes uses a fixed panel and comparison")
        payload=driver(shared.__file__)+"\n"+driver(__file__)+"\n"+driver(root/"weight_mix.py")
        payload+=f"\nrun_sweep({src!r},{{}},{args.workers},['V8'],routes=True)\n"
    elif args.sweep:
        lines=args.sweep.read_text().splitlines()
        panel={key:q for key,q,_ in (line.split("\t",2) for line in lines)}
        assert len(panel)==len(lines) and len(lines)>=args.workers
        payload=driver(shared.__file__)+"\n"+driver(__file__)
        if args.mix:
            payload+="\n"+driver(root/"weight_mix.py")
        payload+=f"\nrun_sweep({src!r},{panel!r},{args.workers},{args.mix!r},prefill={args.mixed_prefill!r})\n"
    elif args.mix:
        parser.error("use --mix with --sweep")
    py="/mnt/d/t64/lmeval-20261226/venv/bin/python" if args.mix or args.routes else "python3"
    subprocess.run(["fleet-ssh","flux",py,"-B","-"],check=True,input=payload.encode())
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.21
