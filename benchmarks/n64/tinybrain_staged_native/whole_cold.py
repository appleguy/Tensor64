"""Derive cold retained packet admission from the same checked placement and wave ABI."""
from collections import defaultdict
from pathlib import Path
import json
import sys
from whole_v6 import wp, jr, v, save


def compile_cut(band,cart,ram):
    # Unit costs are ordering constraints. Prefix duration is charged once at
    # the enclosing policy. Do not add these ordinals to the service objective.
    key = band.id
    use = key+".all_users"
    req = jr.Request(key,band,"route",(use,),v.ticks(1),v.ticks(1),v.ticks(1))
    model = v.workload("cold."+key,(req,),{use:v.ticks(1)},{})
    wave = v.Wave(model,(req,),{"cart":v.grant([(cart,cart+band.sd_bytes)]),
                                "rdram":v.grant([ram])},(),
                  jr.Policy(mode="fixed",keep=(("cart",key),)),frozenset(),{key:v.ticks(1)})
    return wp.record(wave,early=False)


def build(policy,doc):
    groups = defaultdict(list)
    slots = policy["placement"]
    table = {g["id"]:g for g in policy["groups"]}
    if slots["packed_image"] != doc["image"]:
        raise ValueError("stale placement")
    ram = tuple(policy["selection"]["rows"][policy["selection"]["index"]]["windows"][0])
    def append(layer, ordinal, packet, base=None, offset=0, index=0):
        role = packet["role"]
        group = f"cold.{layer}.{role}"
        name = f"{group}.{ordinal}"
        if base is not None:
            matrix = doc["expert_layers"][layer]["roles"][role]
            band = v.desc.matrix_band(doc,matrix,layer,role,0,index,name)
            cart = base+offset
        else:
            cart = packet["cart"]
            band = jr.Band(name,doc["image"],max(layer,0),None,role,packet["row"],
                           (packet["lba"]-doc["image_lba"])*doc["sector_bytes"],
                           packet["lba"],packet["sectors"],packet["pi_bytes"],packet["valid_bytes"])
        p = compile_cut(band,cart,ram)
        req, = p["requests"]
        if any(req[k]!=packet[k] for k in ("role","row","sectors","valid_bytes","pi_bytes")):
            raise ValueError("shape mismatch")
        if base is not None:
            req.update(lba=None,cart=None)
        req.update(id=name,ordinal=ordinal,offset=offset,ram=None,actions=p["actions"],
                   cart_ack="PI_JOIN_RESTORE", publish_after="KEEP", chooser="fixed_compound")
        groups[layer,role].append(req)
    for g in policy["groups"]:
        if g["kind"]=="dense":
            for j,p in enumerate(g["requests"]):
                append(-1 if g["role"]=="head" else g["layer"],j,p)
    for l in slots["layers"]:
        i = l["layer"]
        if not l["slots"]:
            continue
        base = slots["slots"][l["slots"][0]]["payload"][0]
        hit = table[f"experts.{i}.gate"]["requests"]+table[f"experts.{i}.down"]["requests"]
        for j,(p,m) in enumerate(zip(hit,doc["expert_layers"][i]["packets"],strict=True)):
            if p["offset"] != m["offset"]:
                raise ValueError("stale slot offset")
            append(i,j,p,base,m["offset"],m["index"])
    return dict(schema="tick-whole-v1",image=doc["image"],landing=ram,
                groups=[dict(kind="cold",role=r,layer=i,id=f"cold.{i}.{r}",mode="fill",requests=q)
                        for (i,r),q in groups.items()],
                borrow=[dict(layer=l["layer"],group=f'experts.{l["layer"]}.bypass') for l in slots["layers"]])


def run(folder,old,score):
    doc = v.desc.load_description(old/"description_v8.json")
    policy = json.loads((folder/"policy.json").read_text())
    result = build(policy,doc)
    cap, = json.loads(score.read_text())["baseline"]["captures"].values()
    phase = cap["result"]["phases"][1]
    n = 0
    volume = 0
    for group in result["groups"]:
        mult = (len(policy["placement"]["layers"][group["layer"]]["slots"])
                if group["role"] in ("gate","up","down") else 1)
        for req in group["requests"]:
            n += mult
            volume += mult*req["pi_bytes"]
    by_layer = {g["layer"]:g for g in policy["groups"] if g["mode"]=="miss"}
    posted = bypass = 0
    for i,mask in enumerate(phase["resident_expert"]["used"]):
        missed = mask & ~phase["resident_expert"]["pin"][i]
        posted += missed.bit_count()*len(by_layer[i]["requests"])
        bypass += missed.bit_count()*sum(p["pi_bytes"] for p in by_layer[i]["requests"])
    if ((posted,bypass)!=(phase["ring"]["posted"],phase["ring"]["bytes"]) or
            (n+posted,volume+bypass)!=(phase["direct_calls"],phase["direct_bytes"])):
        raise ValueError("cold packed coverage")
    # The prefill prompt is unavailable to the offline selector. Here the observed
    # embedding sector total is only an accounting check, never an address.
    native = [g for g in policy["groups"] if g["kind"]=="native" and g["role"]!="embed"]
    embed = phase["operators"]["embed"]
    calls = sum(len(g["requests"]) for g in native)+embed["reads"]
    size = sum(p["pi_bytes"] for g in native for p in g["requests"])+embed["sectors"]*doc["sector_bytes"]
    if (calls!=phase["copies"] or size+volume+bypass!=phase["pi_bytes"] or
            phase["pi_bytes"]!=phase["sd_bytes"]):
        raise ValueError("cold native coverage")
    print("fills",n,volume,"borrow",posted,bypass,"native",calls,size)
    save(folder/"whole_cold.json",result)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
