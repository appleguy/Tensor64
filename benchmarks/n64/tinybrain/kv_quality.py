"""Causal c128 V6 KV pilot on Flux. Reuse the signed Q8 GGUF and frozen prompt IDs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ARMS = ("native", "byte", "narrow", "wide", "key_only", "value_only",
        "half32", "half64", "full16", "group16")
CACHE_KIB = (1536,816,816,816,1176,1176,816,792,816,864)


def remote_kv(build, workers, test, selected):
    exe = compile_probe(build, sanitize=test)
    cmd = ["nice","-n","10",f"/proc/self/fd/{exe}"]
    try:
        subprocess.run(cmd,pass_fds=(exe,),check=True)
        if test:
            return
        inputs, saved = accepted()
        cases = {name: inputs[name]["prompt_ids"] for name in BASE}
        for line in (DIRECTORY/"heldout-v359.ids").read_text().splitlines():
            name,*ids=line.split()
            assert name not in cases
            cases[name]=list(map(int,ids))
        if len(cases)!=23:
            raise ValueError("Unexpected prompt count")
        if selected:
            cases={name:cases[name] for name in selected}

        def one(name):
            prompt=cases[name]
            data=" ".join(map(str,[len(prompt),*prompt]))+"\n"
            raw=subprocess.check_output([*cmd,str(MODEL),*map(str,range(len(ARMS)))],
                    text=True,input=data,pass_fds=(exe,))
            results={}
            for mode, line in enumerate(raw.splitlines()):
                index,steps,changed,first,total,worst,forced,free,text=line.split("\t")
                matched=list(map(int,forced.split(',')))
                generated=list(map(int,free.split(',')))
                if mode==0:
                    gold=generated
                    assert len(gold)==128-len(prompt) or gold[-1] in STOP
                    if name in saved:
                        assert gold==[int(s[6]) for s in saved[name]][:128-len(prompt)]
                assert int(index)==mode and len(gold)==len(matched)==int(steps)
                assert len(generated)==128-len(prompt) or generated[-1] in STOP
                diffs=[j for j,(a,b) in enumerate(zip(matched,gold)) if a!=b]
                assert len(diffs)==int(changed) and (diffs or [-1])[0]==int(first)
                assert (generated==gold)==(not diffs)
                results[ARMS[mode]]=dict(changed_steps=diffs,forced=matched,free=generated,
                        kl_sum=float(total),kl_max=float(worst),stop=generated[-1] in STOP,
                        reply=bytes.fromhex(text).decode('utf-8','replace'),piece_hex=text)
            assert len(results)==len(ARMS)
            print("Scored",name,len(gold),"native decisions",file=sys.stderr,flush=True)
            return dict(prompt=prompt,arms=results)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, result in zip(cases,pool.map(one,cases)):
                print(json.dumps(dict(name=name,**result),separators=(',',':')),flush=True)
    finally:
        os.close(exe)


def summarize_kv(path, replacement=None):
    panel=[json.loads(line) for line in path.read_text().splitlines()]
    assert len({r["name"] for r in panel})==len(panel)==23
    if replacement:
        new={r["name"]:r for r in map(json.loads,replacement.read_text().splitlines())}
        for i,old in enumerate(panel):
            room=128-len(old["prompt"])
            if any(len(a["free"])>room for a in old["arms"].values()):
                row=new.pop(old["name"])
                assert row["prompt"]==old["prompt"]
                for name,a in old["arms"].items():
                    for key in ("forced","free"):
                        assert a[key][:room]==row["arms"][name][key]
                panel[i]=row
        assert not new
    assert all(len(r["prompt"])+max(len(a["free"]),len(a["forced"]))<=128
               for r in panel for a in r["arms"].values())
    out={}
    for key,subset in [('original',panel[:7]),('other',panel[7:]),('all',panel)]:
        base=[r['arms']['native'] for r in subset]
        n=sum(len(x['free']) for x in base)
        out[key]={}
        for i,arm in enumerate(ARMS):
            rows=[r['arms'][arm] for r in subset]
            exact=sum(a["free"]==b["free"] for a,b in zip(rows,base))
            answer=sum(a["stop"] and b["stop"] and
                a["reply"].rsplit('</think>',1)[-1]==b["reply"].rsplit('</think>',1)[-1]
                for a,b in zip(rows,base))
            changed=sum(len(r['changed_steps']) for r in rows)
            out[key][arm]=dict(cache_kib=CACHE_KIB[i],prompts=len(rows),steps=n,changed=changed,
               agreement=1-changed/n,kl_nats=sum(r['kl_sum'] for r in rows)/n,
               max_kl=max(r['kl_max'] for r in rows),exact=exact,stopped_answer_exact=answer,
               stopped=sum(r['stop'] for r in rows))
    print(json.dumps(out,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--summary',type=Path)
    p.add_argument('--cases',nargs='+',help="score only these named prompts")
    p.add_argument('--replacement',type=Path,help="strict reruns of any rows over the combined limit")
    args=p.parse_args()
    if args.summary:
        return summarize_kv(args.summary,args.replacement)
    import active_experts as shared
    build='#define TB_CONTEXT 128\n'+shared.source('kv_probe.c',args.ref)+shared.source('vocab.c',args.ref)
    def driver(filename):
        return Path(filename).read_text().rsplit('\nif __name__ == "__main__":',1)[0]
    payload=driver(shared.__file__)+'\n'+driver(__file__)+f'\nremote_kv({build!r},{args.workers},{args.self_test},{args.cases!r})\n'
    subprocess.run(["fleet-ssh","flux","python3","-B","-"],input=payload.encode(),check=True)


if __name__ == "__main__":
    main()
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.19
