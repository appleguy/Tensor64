"""Paired V6 Q8_0 and Q4_K_M greedy evaluation. Reuse active_experts inputs on Flux."""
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


def run_pair(source_text, questions, check):
    llama = Path.home() / "llama.cpp"
    lib = llama / "build/bin"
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
    obj,exe = os.memfd_create("pair.o"),os.memfd_create("pair")
    op,ep = f"/proc/self/fd/{obj}",f"/proc/self/fd/{exe}"
    try:
        subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wno-deprecated-declarations",
                        "-pipe",f"-I{llama}/include",f"-I{llama}/ggml/include",
                        "-x","c++","-","-c","-o",op],pass_fds=(obj,),
                       input=source_text.encode(),check=True)
        subprocess.run(["g++",op,f"-L{lib}",f"-Wl,-rpath,{lib}","-lllama","-lggml","-lggml-base",
                        "-o",ep],pass_fds=(obj,exe),check=True)
        env = dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4",LD_LIBRARY_PATH=str(lib))
        raw = subprocess.check_output(["nice","-n","10",ep,MODEL,MODEL if check else alt],
                                    input=data,text=True,pass_fds=(exe,),env=env)
    finally:
        os.close(obj)
        os.close(exe)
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
    parser.add_argument("--review",type=Path,help="show blinded final answers from a saved run")
    parser.add_argument("--key",action="store_true",help="unblind arm order after review")
    args=parser.parse_args()
    if args.review:
        review(args.review,args.key)
        sys.exit()
    def driver(file):
        return Path(file).read_text().rsplit('\nif __name__ == "__main__":',1)[0]
    root=Path(__file__).parent
    prompts=dict(line.split("\t",1) for line in (root/"head_heldout.tsv").read_text().splitlines())
    src=(root/"weight_pair.cpp").read_text()
    payload=driver(shared.__file__)+"\n"+driver(__file__)+f"\nrun_pair({src!r},{prompts!r},{args.self_test})\n"
    subprocess.run(["fleet-ssh","flux","python3","-B","-"],check=True,input=payload.encode())
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.21
