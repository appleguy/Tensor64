"""Price dense cold packets against admitted V6 geometry and emit chunk-local JG rows."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import sys
import cloudpickle
from decision_remote import remote
from head_pi_v8 import distribute
from whole_v6 import TokenInputs, dense_waves, jr, v, calibrated, save
from codesign.tick_e2e import whole_split as split
from v6_tile_geometry import tile_capacity


def check_prompt_length(length):
    if type(length) is not int or not 1 <= length <= tile_capacity():
        raise ValueError("prefill requires one prompt tile")
    return length


def captured_prompt_length(phase, groups, layers):
    # The measured attention job count includes one matvec per packet per
    # position, with final-layer Q and O each running just one position.
    jobs = phase.get("projection", {}).get("ajobs")
    if jobs is None:
        return 1  # Legacy capture without projection counters.
    full = last_only = 0
    for group in groups:
        role = group["role"]
        if role not in v.desc.ATTENTION:
            continue
        count = len(group["requests"])
        if group["layer"] == layers - 1 and role in ("q", "o"):
            last_only += count
        else:
            full += count
    if not full or jobs < full + last_only or (jobs - last_only) % full:
        raise ValueError("attention job count differs from the packet geometry")
    return check_prompt_length((jobs - last_only) // full)


def tasks(timed,old,folder,score,limit,*,prompt_length=None,inputs=None,predict=True):
    """Price one prompt tile against the admitted packet geometry."""
    if type(predict) is not bool:
        raise ValueError("predict must be a boolean")
    if prompt_length is not None:
        check_prompt_length(prompt_length)
    if not 1<=limit<=255:
        raise ValueError("invalid guest cursor width")
    cold = json.loads((folder/"whole_cold.json").read_text())
    decision = json.loads((folder/"decision.json").read_text())
    inp = TokenInputs.deployed(timed,old,routes=()) if inputs is None else inputs
    if (cold["image"]!=inp.description["image"] or cold["landing"]!=decision["layout"][0]
            or cold["image"]!=decision["image"]):
        raise ValueError("cold link mismatch")
    data,=json.loads(score.read_text())["baseline"]["captures"].values()
    phase = data["result"]["phases"][1]
    groups = [g for g in cold["groups"] if g["role"] in (*v.desc.ATTENTION,"head")]
    layers = inp.description["layers"]
    if prompt_length is None:
        prompt_length = captured_prompt_length(phase, groups, layers)
    prices = {}
    for key in ("attention","head"):
        op = phase["operators"][key]
        reqs = [r for g in groups if (g["role"]=="head")==(key=="head") for r in g["requests"]]
        sizes = [r["pi_bytes"] for r in reqs]
        if len(reqs)!=op["reads"] or sum(sizes)!=op["sectors"]*inp.description["sector_bytes"]:
            raise ValueError("pricing domain differs")
        other = op["reader"]-op["sd"]-op["pi"]
        submit = round(phase["singleton"]["select"]/phase["singleton"]["calls"])
        for r,sd,pi,cpu in zip(reqs,distribute(op["sd"],sizes),distribute(op["pi"],sizes),
                               distribute(other,[1]*len(reqs)),strict=True):
            if cpu<=submit:
                raise ValueError("control exceeds residual")
            prices[r["id"]] = (submit,sd,pi,cpu-submit)
    tasks = []
    ram = v.grant([tuple(cold["landing"])])
    waves = dense_waves(inp,(tuple(cold["landing"]),),calibrated(timed)[1],timed)
    for group,source in zip(groups,waves,strict=True):
        # TB_LAST_ONLY prunes final Q/O. K and V still project all positions
        # for the KV cache, and the head projects only the predicted position.
        if not predict and (group["role"] == "head" or
                            (group["layer"] == layers - 1 and group["role"] in ("q", "o"))):
            continue
        calls = (1 if group["role"] == "head" or
                 (group["layer"] == layers - 1 and group["role"] in ("q", "o"))
                 else prompt_length)
        packets = group["requests"]
        from dense_cart import bind_wave
        aperture = inp.head_cart if group["role"] == "head" else inp.attention_cart
        source = bind_wave(source,packets,aperture)
        bands = []
        if group["kind"]!="cold" or group["mode"]!="fill":
            raise ValueError("not a retained fill")
        for i,(packet,req,incoming) in enumerate(zip(packets,source.requests,source.carry,strict=True)):
            b = req.band
            if (incoming.band!=b or (packet["ordinal"],packet["cart"],packet["lba"],packet["sectors"],
                    packet["valid_bytes"],packet["pi_bytes"],packet["role"],packet["row"])!=
                    (i,incoming.address,b.lba,b.sd_sectors,b.valid_bytes,b.pi_bytes,b.role,b.row)
                    or group["layer"]!=(-1 if b.role=="head" else b.layer)
                    or group["id"]!=f'cold.{group["layer"]}.{b.role}'):
                raise ValueError("cold request does not match catalog")
            bands.append((packet,b,source.model.event_prices[req.consumers[0]]))
        for first in range(0,len(bands),limit):
            chunk = bands[first:first+limit]
            requests,windows,homes = [],[],[]
            setup,uses,bindings = {},{},{}
            for r,b,use in chunk:
                launch,sd,pi,join = map(v.ticks,prices[r["id"]])
                user = b.id+".consumer"
                requests.append(jr.Request(b.id,b,"route",(user,),sd,pi,join))
                setup[b.id],uses[user] = launch,replace(use,value=use.value*calls)
                bindings[user] = dict(packet=r["id"],source=r["cart"],lba=b.lba)
                windows.append((r["cart"],r["cart"]+b.sd_bytes))
                homes.append(("cart",b.id,r["cart"]))
            keys = tuple(x.id for x in requests)
            policy = jr.Policy(mode="fixed",keep=tuple(("cart",k) for k in keys),
                               fixed_addresses=tuple(homes),groups=(keys,))
            model = v.workload(f'{group["id"]}.chunk{first}',requests,uses,bindings)
            w = v.Wave(model,tuple(requests),{"rdram":ram,"cart":v.grant(windows)},(),policy,
                       frozenset(keys[1:]),setup)
            tasks.append((group["id"],first,w))
    return dict(schema="tick-split-v1",image=cold["image"],landing=cold["landing"]),tasks


def _binding(w):
    # Exact, JSON-safe comparison across the remote pricing call. Ordinals and
    # wall times do not identify a grant, source address or consumer lifetime.
    return json.dumps(asdict(w), sort_keys=True, default=sorted, separators=(",", ":"))


def check_chunks(tasks, chunks, costs, capacity):
    """Only zero-surcharge chunks can enter the cross-chunk optimization."""
    for (name, first, w), c, p in zip(tasks, chunks, costs, strict=True):
        n = len(w.requests)
        if (p.get("binding") != _binding(w) or p["id"] != name or p["first"] != first
                or (c["id"], c["first"], c["count"]) != (name, first, n)
                or n > capacity or c["backend"] not in ("compound", "split")
                or (c["backend"] == "compound" and c["actions"])
                or (split.check(c["actions"], n) if c["backend"] == "split" else 0) != p["early"]):
            raise ValueError("stale or invalid cold chunk")


def compile_rows(tasks,states,extra,seconds,bind=True):
    chunks,summary = [],[]
    for name,first,w in tasks:
        actions,audit = split.select(w,split_capable=True,cart_states=states,extra_post=extra,
                                     seconds=seconds)
        selected = audit["rows"][audit["index"]]
        chunks.append(dict(id=name,first=first,count=len(w.requests),
                           backend=selected["backend"],actions=actions))
        summary.append(dict(id=name,first=first,control=audit["rows"][0]["wall"],
                            selected=selected["wall"],early=selected["posts"],status=audit["status"],
                            recovered_ticks=audit["recovered_ticks"]))
        if bind and extra == 0 and len(w.requests) <= states:
            summary[-1]["binding"] = _binding(w)
    return chunks,summary


def run(timed,old,folder,score,limit=8):
    base,work = tasks(timed,old,folder,score,limit)
    cloudpickle.register_pickle_by_value(split)
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    for suffix,states in (("",limit),("_compound",1)):
        chunks,summary = remote(compile_rows,work,states,0,.1,False)
        save(folder/("whole_split"+suffix+".json"),dict(base,chunks=chunks))
        save(folder/("split_prices"+suffix+".json"),summary)
        print(states,len(chunks),sum(x["count"] for x in chunks),
              {k:sum(x[k] for x in summary) for k in ("early","control","selected")})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
