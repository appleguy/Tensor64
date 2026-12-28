"""Evaluate just the proposed Q4_K expert reduction against existing V8 traces on Flux."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

LLAMA_PIN = "79513e8fbb9d1d668b5d5f085789576aa077b061"


def read_requests(source):
    """Send only the unformatted user text. Rubrics never reach the model host."""
    rows = {}
    for line in source.splitlines():
        key, prompt, _rubric = line.split("\t")
        if key in rows or len(key.split()) != 1 or key.strip() != key or not prompt.strip():
            raise ValueError("Expected a unique single-word ID and a nonempty prompt")
        rows[key] = prompt
    if not rows:
        raise ValueError("Empty request set")
    return rows


def run_affine(src, job, panel, workers):
    """Uses the same llama.cpp build, GGUF layout and in-memory launcher as weight_pair."""
    llama = Path.home() / "llama.cpp"
    version = subprocess.check_output(["git","-C",llama,"rev-parse","HEAD"], text=True).strip()
    assert version == LLAMA_PIN
    paths = {"Q8": MODEL, "Q4": MODEL.with_name(MODEL.name.replace("Q8_0","Q4_K_M"))}
    for key, expected in (("Q8", BLOB), ("Q4", Q4)):
        assert subprocess.check_output(["zhash", paths[key]],text=True).split()[0] == expected
    if job in ("probe","routes","observe"):
        prompts, saved = accepted()
        for name in BASE[:1] if job=="probe" else BASE:
            ids = prompts[name]["prompt_ids"]
            gold = [int(row[6]) for row in saved[name][:128-len(ids)]]
            panel["Rm-"+name] = (ids,gold)
            if job!="probe":
                panel["Rf-"+name] = (ids,[])
    if job in ("requests", "direct"):
        data = "".join(f"{key}\t{prompt}\n" for key, prompt in panel.items())
    else:
        data = "".join(" ".join(map(str,[key,len(ids),len(guide),*ids,*guide]))+"\n"
                       for key,(ids,guide) in panel.items())
    paths, layouts, handles = mixed_models(paths, ["V8"])
    try:
        assert layouts["V8"]["swaps"] == [f"blk.{i}.attn_v.weight" for i in range(12)]
        raw = execute(src, [paths["V8"],job], data, min(workers,len(panel)), handles,
                      ["-march=native","-ffp-contract=off",f"-I{llama}/ggml/src"])
    finally:
        for fd in handles:
            os.close(fd)
    print(raw,end="")


def launch(job, panel, workers):
    base=Path(__file__).parent
    def code(filename):
        return (base/filename).read_text().rsplit('\nif __name__ == "__main__":',1)[0]
    payload="\n".join(code(name) for name in ("active_experts.py","weight_pair.py","weight_mix.py",
                                              "weight_affine.py"))
    src=code("weight_affine.cpp").replace('#include "weight_pair.cpp"',code("weight_pair.cpp"))
    payload+=f"\nrun_affine({src!r},{job!r},{panel!r},{workers})\n"
    return subprocess.check_output(["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python",
                                    "-B","-"], input=payload,text=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",choices=("probe","routes","observe","answers","check","requests","direct"))
    parser.add_argument("--panel",type=Path,help="Headerless TSV with ID, prompt and rubric")
    parser.add_argument("--original",type=Path,help="Free replies from requests, to select affected prompts")
    parser.add_argument("--workers",type=int,choices=range(1,5),default=3)
    parser.add_argument("--sweep",type=Path,help="Existing sweep.json with saved V8 outputs")
    parser.add_argument("--omit-seven",action="store_true",help="Reuse the free generations from routes")
    parser.add_argument("--changes",type=Path,help="Observe only changed completions in an answers TSV")
    args=parser.parse_args()
    if (args.job in ("answers","check")) != bool(args.sweep):
        parser.error("The answer comparison requires a source sweep")
    if (args.job=="check") != bool(args.changes) or (args.omit_seven and not args.sweep):
        parser.error("Use --changes with check, --omit-seven with a sweep")
    if (args.job in ("requests","direct")) != bool(args.panel):
        parser.error("Use --panel with requests or direct")
    if (args.job=="direct") != bool(args.original):
        parser.error("Use --original with direct")
    panel=read_requests(args.panel.read_text(encoding="utf-8")) if args.panel else {}
    if args.original:
        from visitor_review import affine
        saved = affine(args.original)
        if saved.keys() != panel.keys():
            parser.error("Mismatched original question IDs")
        panel = {key:q for key,q in panel.items() if saved[key]["first"]==13}
        if not panel:
            parser.error("No affected prompts")
    if args.sweep:
        from active_experts import BASE, BLOB
        from weight_pair import Q4
        saved=json.loads(args.sweep.read_bytes())
        assert saved["llama"]==LLAMA_PIN and saved["cap"]==128 and saved["cache"]=="f16/f16"
        assert saved["hashes"]["Q4"]==Q4 and saved["hashes"]["Q8"]==BLOB
        assert saved["layouts"]["V8"]["override"]=={"attn_v":"Q8"}
        if args.omit_seven:
            assert set(BASE) <= saved["rows"].keys()
        if args.changes:
            altered = {name:list(map(int,ids.split(","))) for line in args.changes.read_text().splitlines()
                       if line.startswith("OUT\tA-") for _,name,ids,_ in [line.split("\t")]}
        for key,row in saved["rows"].items():
            assert "V8" in row["arms"]
            if (args.omit_seven and key in BASE) or (
                    args.changes and altered["A-"+key]==row["arms"]["V8"]["ids"]):
                continue
            panel["A-"+key]=(row["prompt"],[])
        if not panel:
            parser.error("No questions selected")
    print(launch(args.job,panel,args.workers),end="")
# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.45.21.8
