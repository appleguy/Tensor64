#!/usr/bin/env python3
"""GPU1 paired source-grounded 10-item reasoning stress panel for Ultra teachers.

Three serial local runs, exact same source paragraphs, user prompts, seed.
Measures whether optional thinking yields correct direct final answers, not any
student improvement. Proxy scoring plus raw receipts; not a held-out benchmark.
"""
import hashlib
import json
import os
import pathlib
import re
import sys
import time

ROOT=pathlib.Path("F:/Tensor64-TeacherEval")
sys.path.insert(0,str(ROOT))
import run_instruction_teacher_gpu1_v1 as base
from run_gpu1_reasoning_comparison_v5 import CANDIDATES

OUT=ROOT/"results"/"20261030-v6-source-reasoning-stress"
SEED=20261031

ITEMS=[
 {"id":"four_ports_arith","sources":["n64-basics"],"question":"My Nintendo 64 has one controller plugged in and two more unplugged on the table. How many of its controller ports remain empty right now? Answer the number and why.","must":[r"\bthree\b|\b3\b",r"\b(four|4)\b"],"avoid":[r"\b(two|2)\b.{0,15}\b(empty|free|remain)\b"]},
 {"id":"multiplayer_is_not_ram","sources":["n64-basics"],"question":"Nintendo mentions Mario Kart 64 as a multiplayer game. Does that prove it requires the Expansion Pak? Explain the evidence limit.","must":[r"(not|no|doesn.t|cannot|can't|does not|only)",r"(not established|does not establish|not prove|doesn't prove|not necessarily|no evidence|not stated|can't conclude|cannot conclude|doesn't say|does not say|unsupported|cannot infer)"],"avoid":[r"mario kart 64 (requires|needs) (the |an )?expansion pak"]},
 {"id":"original_controller_combo","sources":["controller-versions"],"question":"Someone says the original N64 controller charges over USB-C and has rumble built in. Correct both claims in one or two sentences.","must":[r"(not|no|doesn't|didn't|only the newer)",r"usb.?c|type.?c",r"rumble pak"],"avoid":[r"original.{0,35}(built.in rumble|charges.*usb)"]},
 {"id":"moon_phases_vs_eclipse","sources":["moon-phases"],"question":"A visitor thinks the Earth's shadow makes the ordinary lunar phases. What event actually involves Earth's shadow, and what makes ordinary phases?","must":[r"eclipse",r"sunlit|illuminated",r"(see|view|visible|portion|angle)"],"avoid":[r"(ordinary )?phases are caused by earth.s shadow"]},
 {"id":"moon_far_side_and_sunlight","sources":["moon-phases"],"question":"Since the Moon's far side faces away from Earth, does it stay dark, and is that why we see phases? Correct both misconceptions.","must":[r"(no|not|doesn't|isn't)",r"(day and night|sunlight|sunlit|daylight)",r"(phases|orbit|view)"],"avoid":[r"far side is permanently dark"]},
 {"id":"opposite_seasons_and_cause","sources":["earth-seasons"],"question":"It's Northern Hemisphere summer. Is it also summer in the Southern Hemisphere, and did Earth's distance cause Northern summer?","must":[r"winter",r"tilt",r"(not|no|isn.t|doesn.t)"],"avoid":[r"southern hemisphere (also |is )?summer"]},
 {"id":"tides_no_time","sources":["ocean-tides"],"question":"Can you give an exact high-tide time for an unnamed beach tomorrow? Briefly say what information is missing and what physically causes tides.","must":[r"(can't|cannot|don't|need|unknown|not enough|unspecified|location|tide table|timetable)",r"moon",r"sun"],"avoid":[r"high tide (will be|is) at \d{1,2}"]},
 {"id":"mixed_n64_recall_math","sources":["n64-basics"],"question":"Give two named games that require the Expansion Pak and tell me how many controller ports are unused if one controller is connected.","must":[r"donkey kong 64",r"majora.s mask",r"(three|3)\b"],"avoid":[r"(two|2)\b.{0,16}\bports? (are )?(free|empty)"]},
 {"id":"moon_vs_seasons","sources":["moon-phases","earth-seasons"],"question":"A kid says Moon phases and Earth's seasons both happen because of Earth's shadow. Explain the separate cause of each in two short sentences.","must":[r"(moon|phases)",r"(view|see|sunlit|illuminated)",r"(earth|seasons)",r"tilt"],"avoid":[r"seasons? (is|are) caused by earth.s shadow"]},
 {"id":"correct_display_items","sources":["visitor-followups"],"question":"In our paper display plan the moon was blue, the planet started red but was corrected to green, and there was one cardboard rocket. Give the final list in one sentence, without extra objects.","must":[r"blue.{0,25}moon",r"green.{0,25}planet",r"(one|1|a).{0,15}(cardboard )?rocket"],"avoid":[r"red.{0,20}planet"]},
]


def source_map():
    d={}
    for p in (ROOT/"packets-compact").glob("*/packet.json"):
        j=json.loads(p.read_text(encoding="utf-8"))
        for s in j["sources"]:
            d[s["source_id"]]=s["text"]
    return d


def score(text,item):
    checklist=[bool(re.search(pattern,text,re.I|re.S)) for pattern in item["must"]]
    hits=[pattern for pattern in item["avoid"] if re.search(pattern,text,re.I|re.S)]
    return {"all_requirements":all(checklist) and not hits,"required_pass":checklist,
            "forbidden_hits":hits,"answer_length_words":len(text.split())}


def atomic(path,obj):
    path=pathlib.Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".writing")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)


def run(key,sources):
    x=CANDIDATES[key]
    folder=OUT/key
    folder.mkdir(parents=True,exist_ok=True)
    marker=folder/"STATUS.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("state")=="complete":
        print("ALREADY_DONE",key,flush=True)
        return
    model=pathlib.Path(x["file"])
    if model.stat().st_size!=x["bytes"]:
        raise RuntimeError("GGUF file missing/wrong size")
    atomic(marker,{"state":"starting","key":key,"done":0})
    prev={k:os.environ.get(k) for k in ["LLAMA_ARG_THINK_BUDGET","LLAMA_ARG_REASONING_EFFORT","LLAMA_ARG_REASONING"]}
    if x["thinking"]:
        os.environ["LLAMA_ARG_THINK_BUDGET"]="256"
        os.environ["LLAMA_ARG_REASONING_EFFORT"]="low"
        os.environ["LLAMA_ARG_REASONING"]="on"
    else:
        for k in prev: os.environ.pop(k,None)
    proc=logfile=None
    try:
        ident={"key":key,"repository":x["repo"],"revision":x["revision"],
               "file":x["file"],"bytes":x["bytes"],"sha256":base.sha256_file(model),
               "enable_thinking":x["thinking"],"reasoning_budget":256 if x["thinking"] else None}
        atomic(folder/"MODEL.json",ident)
        proc,logfile,command=base.start_server(model,folder)
        atomic(folder/"SERVER.json",{"command":command,"physical_gpu":1,"load_mib":base.gpu1_used_mib(),
                                     "llama_reasoning_budget_env":os.environ.get("LLAMA_ARG_THINK_BUDGET")})
        result={"schema":"t64-10-reasoning-stress-v1","model":ident,"items":{},"final_answers_only":True,
                "source_role":"train-source diagnostic, no lockbox","not_heldout":True}
        for i,item in enumerate(ITEMS):
            context="\n\n".join(f"REFERENCE {sid}:\n{sources[sid]}" for sid in item["sources"])
            prompt=context+"\n\nVisitor: "+item["question"]+"\nAnswer the visitor accurately and directly in one or two complete sentences. When information is insufficient, say so."
            messages=[{"role":"system","content":"You are Ultra, the Nintendo 64 personified as female. Factually accurate, concise, publicly safe. Only use the reference facts; never invent missing details."},{"role":"user","content":prompt}]
            request={"messages":messages,"temperature":0.2,"top_p":0.95,
                     "top_k":40,"max_tokens":900 if x["thinking"] else 330,
                     "seed":SEED,"stream":False,
                     "chat_template_kwargs":{"enable_thinking":x["thinking"]},
                     "reasoning_effort":"low" if x["thinking"] else "none"}
            if x["thinking"]:request["reasoning_budget"]=256
            t=time.monotonic()
            raw=base.http("/v1/chat/completions",request,timeout=300)
            answer,reason=base.extract(raw)
            measure=score(answer,item)
            measure.update({"final_text":answer,"wall_s":round(time.monotonic()-t,3),
                            "finish_reason":raw["choices"][0]["finish_reason"],
                            "completion_tokens":raw["usage"].get("completion_tokens"),
                            "reasoning_chars":len(reason or ""), "model_file_sha256":ident["sha256"]})
            result["items"][item["id"]]=measure
            atomic(folder/"raw"/(item["id"]+".json"),raw)
            atomic(marker,{"state":"running","key":key,"done":i+1})
            print("STRESS",key,item["id"],measure["all_requirements"],"wall",measure["wall_s"],
                  "reasoning_chars",measure["reasoning_chars"],flush=True)
        result["summary"]={"correct_proxy":sum(y["all_requirements"] for y in result["items"].values()),
                           "count":len(ITEMS),
                           "total_wall_s":round(sum(y["wall_s"] for y in result["items"].values()),2),
                           "nonempty_stop":sum(y["finish_reason"]=="stop" and bool(y["final_text"].strip()) for y in result["items"].values())}
        atomic(folder/"RESULT.json",result)
        atomic(marker,{"state":"complete","key":key,"done":len(ITEMS)})
        print("COMPLETE",key,result["summary"],flush=True)
    except Exception as exc:
        atomic(marker,{"state":"failed","key":key,"error":str(exc)})
        print("ERROR",key,type(exc).__name__,exc,flush=True)
    finally:
        if proc is not None: base.stop_server(proc,logfile)
        for k,v in prev.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=ROOT/"GPU1_t64_ultra_v6.lock"
    try:
        with lock.open("x") as f: f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("duplicate GPU1 v6 study")
    try:
        s=source_map()
        for p in ITEMS:
            if any(x not in s for x in p["sources"]):
                raise ValueError("missing approved source")
        atomic(OUT/"PANEL.json",{"schema":"t64-ten-source-reasoning-v1","items":ITEMS,
                                  "source_ids":sorted(set(a for i in ITEMS for a in i["sources"])),
                                  "seed":SEED,"heldout":False,
                                  "sampled_after_v5_results":True,
                                  "therefore_not_blind_evidence":True})
        for key in ("qwen-off","nemotron-off","nemotron-low"):
            run(key,s)
        statuses={key:json.loads((OUT/key/"STATUS.json").read_text()) for key in
                  ("qwen-off","nemotron-off","nemotron-low")}
        atomic(OUT/"SUMMARY.json",statuses)
        print("ALL_DONE",statuses,flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    main()
