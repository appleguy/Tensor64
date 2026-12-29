"""Compile a prompt-independent V8 layout. Route identities bind only at prefill."""
import json
from pathlib import Path
import sys

def compile_admitted(argv):
    """New path. Input geometry and service are independent of the old controls."""
    import argparse
    from description_v8 import load_description
    from shape_cases import read, emit, prices, v6_model
    from codesign.tick_e2e.shape_placement import compile_slots
    parser = argparse.ArgumentParser()
    for arg in ("model", "binding", "grant", "history", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--incumbent", type=Path)
    parser.add_argument("--pin", action="store_true")
    args = parser.parse_args(argv)
    if args.pin and not args.incumbent:
        parser.error("--pin requires --incumbent")
    model = v6_model(load_description(args.model), read(args.binding))
    cap, = read(args.history)["captures"].values()
    plan, audit = compile_slots(model, read(args.grant), prices(model, cap["result"]),
                                incumbent=read(args.incumbent) if args.incumbent else None,
                                pin=args.pin)
    emit(args.out.parent, args.out.stem, plan)
    print(audit)


if __name__ == "__main__" and "--model" in sys.argv:
    compile_admitted(sys.argv[1:])
    raise SystemExit(0)

from multi_compile import catalog, HALF
from multi_resident_build import geometry, QUOTAS, EXCLUSIONS as LINKED
from planned_resident_build import PACKED_HASH, CART
from codesign.tick_e2e.joint_placement import Pool, solve, verify

EXCLUSIONS = [(CART+a,CART+b) for a,b in
              [(0x800000,0x1b40000),(0x2000000,0x2020000),(0x2200000,0x2e00000)]] + list(LINKED)


def capture(path):
    record, = json.loads(path.read_text())["captures"].values()
    return record["result"]


def calibrate(tb):
    # Only aggregate historical exposed SD counts and bytes. No route fields.
    phases = tb["phases"][2:]
    gate_bytes = sum(p["joint"]["sd"]//28*16*28672 for p in phases)
    down_bytes = sum(p["resident_expert"]["bypass_bytes"] for p in phases)-gate_bytes
    return tuple(sum(p["operators"][op]["sd"] for p in phases)/size
                 for op,size in (("gate",gate_bytes),("down",down_bytes)))


def values(size,prices):
    return round(prices[0]*458752+prices[1]*(size-458752))


def export(pools,counts,addr,windows,exclusions):
    verify(pools,counts,windows,exclusions,addr)
    layers,slots = [],[]
    for layer,(pool,n) in enumerate(zip(pools,counts)):
        ids = []
        for rank in range(n):
            start = addr[f"{pool.name}s{rank}"]
            end = start+pool.size
            ids.append(len(slots))
            slots.append(dict(id=len(slots),group="HALF" if pool.size==HALF else "Q4",
                              payload=[start,end],guard_before=start-pool.before,guard_after=end))
        layers.append(dict(layer=layer,slots=ids))
    return dict(schema="tick-placement-v1",address_space="cart_pi_absolute",packed_image=PACKED_HASH,
                publication="prefill_once_through_stop",windows=[[w["start"],w["end"]] for w in windows],
                exclusions=exclusions,slots=slots,layers=layers)


def compile_layouts(sizes,prices,out):
    fixed = geometry()
    windows = fixed["windows"]
    seed = QUOTAS,fixed["assignments"]
    plans = {}
    for name,factor in (("placement",1),("placement_alt",2)):
        # Diagnostic price shock to a single Q4 layer. Rank weights are
        # an explicit decreasing prior, independent of the evaluation masks.
        pools = tuple(Pool(f"l{i}",size,2048,4,4,
                           tuple(round(values(size,prices)*weight*(factor if i==4 else 1)/10)
                                 for weight in (4,3,2,1)))
                      for i,size in sizes.items())
        q,a,audit = solve(pools,seed,windows,EXCLUSIONS,fixed_mix=(factor!=1))
        if name=="placement":
            chosen = (q,a,audit)
            q,a = seed
        doc = export(pools,q,a,windows,EXCLUSIONS)
        print(name,"output",q,"solver choice",chosen[0] if name=="placement" else q,audit)
        plans[name] = pools,q,a,audit
        target = out/(name+".json")
        if target.exists():
            if json.loads(target.read_text()) != json.loads(json.dumps(doc)):
                raise ValueError("changed placement artifact "+name)
        else:
            target.write_text(json.dumps(doc,indent=2)+"\n")
    q,a,audit = chosen
    pools = plans["placement"][0]
    plans["placement_best"] = pools,q,a,audit
    target = out/"placement_best.json"
    text = json.dumps(export(pools,q,a,windows,EXCLUSIONS),indent=2)+"\n"
    if target.exists():
        if target.read_text()!=text:
            raise ValueError("different search result, choose fresh output")
    else:
        target.write_text(text)
    return plans


if __name__=="__main__":
    _,sizes = catalog()
    compile_layouts(sizes,calibrate(capture(Path(sys.argv[1])/"fixed-slots/JOINT-GUEST-SCORE.json")),
                    Path(sys.argv[2]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
