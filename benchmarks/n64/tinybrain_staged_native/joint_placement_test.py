"""Replay released b18 and b10 demand through matched emitted placement guests."""

import argparse
import json
from pathlib import Path

import joint_guest_build as guest
from joint_guest_test import emitted_sd
from joint_placement_v8 import load
from planned_resident_build import PACKED_HASH
from multi_resident_build import HALF
import ahead_resident_test as ahead


def grouped(rows, physical, phase):
    waves = [[] for _ in range(12)]
    for row in rows:
        experts = row["experts"]
        assert len(set(experts)) == 4 and min(experts) >= 0 and max(experts) < 24
        waves[row["layer"]].append(experts)
    for layer, wave in enumerate(waves):
        actual = sum(1 << expert for expert in {e for row in wave for e in row})
        mask = physical["resident_expert"]["used"][layer]
        if actual != mask:
            assert phase > 1 and len(wave) == 1 and mask.bit_count() == 4
            print("b10 measured membership substituted for host rank", phase, layer)
            waves[layer] = [[expert for expert in range(24) if mask & (1 << expert)]]
    return waves


def b10(routes, score):
    archive = json.loads(routes.read_text())
    assert archive["packed_zhash"] == PACKED_HASH
    doc = archive["cases"]["b10"]
    result = next(iter(json.loads(score.read_text())["captures"].values()))["result"]
    assert result["physical"] and doc["stop_id"] == 7
    phases, outputs, ids = doc["phases"][1:], doc["output_ids"], result["ids"]
    assert ids["stop"] and outputs == [ids["prefill"]] + [ids[f"t{i}"] for i in range(1,ids["steps"]+1)]
    waves = [grouped(p["routes"], actual, i)
             for i, (p, actual) in enumerate(zip(phases, result["phases"][1:], strict=True), 1)]
    assert all(len(wave)==(25 if not phase and layer<11 else 1)
               for phase, layers in enumerate(waves) for layer, wave in enumerate(layers))
    counts = [[len(wave) for wave in layers] for layers in waves]
    def initializer(data):
        return "{" + ",".join(initializer(row) if isinstance(row, list) else str(row) for row in data) + "}"
    return (f"static const uint8_t trace_count[{len(phases)}][12]={initializer(counts)};\n"
            f"static const uint8_t trace_route[{len(phases)}][12][32][4]={initializer(waves)};\n"), len(phases)


def replay(cfg, path, feed, phases, *, fault=False):
    cfg = {**cfg, "placement": load(path), "replay_phases": phases}
    native = guest.build.HERE/"native.c"
    return emitted_sd(guest.variant(native, guest.build.source(native), **cfg), feed, phases, fault=fault)


def lines(log, tag):
    return [row for row in log.splitlines() if row.startswith(tag)]


def numbers(log, tag):
    return [tuple(map(int, row.split(",")[1:])) for row in lines(log, tag)]


def waves(log):
    rows = []
    for row in lines(log, "TBJP,WAVE,"):
        fields = dict(field.split("=") for field in row.split(",")[2:])
        rows.append((int(fields["i"]), int(fields["l"]), int(fields["q"]),
                     fields["prior"], fields["next"], fields["fan"]))
    return rows


def check(log, placement, phases):
    slots, starts = placement
    placements = []
    for row in lines(log, "HOST,PLACE,"):
        fields = dict(field.split("=") for field in row.split(",")[2:])
        assert fields["ok"] == "1"
        layer, slot = int(fields["l"]), int(fields["s"])
        addr, lo, hi = (int(fields[k], 16) for k in ("base", "lo", "hi"))
        size = int(fields["bytes"])
        assert int(fields["rank"]) == slot and (lo,hi) == (addr-4,addr+size)
        placements.append((layer, slot, addr, size))
    assert placements == [(l, local, *slots[i]) for l in range(12)
                          for local, i in enumerate(range(starts[l], starts[l+1]))]
    # The reader must emit actual SD and PI at the selected slot base. A
    # nonempty prefill assignment must appear as both physical operations.
    records = waves(log)
    assert len(records) == phases*12
    observed_sd = {int(row.split(",")[2],16) for row in lines(log,"SD,")}
    observed_pi = {int(row.split(",")[2],16) for row in lines(log,"PI,")}
    carry = {}
    hits = [0]*phases
    hit_bytes = [0]*phases
    digits = "0123456789abcdefghijklmnopqrstuvw"
    for phase, l, q, prior, after, fan in records:
        assert q == starts[l+1]-starts[l]
        order = sorted((e for e in range(24) if fan[e] != "0"), key=lambda e: (-digits.index(fan[e]),e))
        if phase == 1:
            expected = ("".join(digits[e] for e in order[:q])+"o"*len(after))[:len(after)]
            assert set(prior) == {"o"} and after == expected
            carry[l] = after
            for local, mark in enumerate(after[:q]):
                base, _ = slots[starts[l]+local]
                assert (base in observed_sd and base in observed_pi) == (mark != "o")
        else:
            assert prior == after == carry[l]
            selected = sum(e != "o" and fan[digits.index(e)] != "0" for e in after[:q])
            hits[phase-1] += 28*selected
            hit_bytes[phase-1] += (784384 if l in HALF else 686080)*selected
    io = numbers(log,"IO,")
    assert len(io)==phases and [row[7] for row in io]==hits and [row[8] for row in io]==hit_bytes
    return io, records


def compare(name, cfg, control, candidate, feed, phases):
    old = replay(cfg,control,feed,phases,fault=name=="b18")
    new = replay(cfg,candidate,feed,phases,fault=name=="b18")
    if name == "b18":
        native = guest.build.HERE/"native.c"
        bare = emitted_sd(guest.variant(native, guest.build.source(native), **{**cfg,"placement":None}), feed)
        assert all("joint SD fault kept pending and current consumer" in x for x in (old,new,bare))
        baseline = bare.split("SD_SUCCESS",1)[0]
        for key in ("SD,", "PI,", "IO,"):
            assert lines(baseline,key) == lines(old.split("SD_SUCCESS",1)[0],key)
        assert [row[5:] for row in lines(baseline,"TBJG,WAVE,")] == [
            row[5:] for row in lines(old,"TBJP,WAVE,")]
        print("b18 fixed producer plan matches unmodified TBJG keys, addresses and waves; both plans retain a fault")
    old = old.split("SD_SUCCESS",1)[0]
    new = new.split("SD_SUCCESS",1)[0]
    a, wa = check(old,load(control),phases)
    b, wb = check(new,load(candidate),phases)
    assert [(p,l,fan) for p,l,q,prior,after,fan in wa] == [(p,l,fan) for p,l,q,prior,after,fan in wb]
    def identities(log):
        return [(fields[1], fields[3]) for row in lines(log,"PI,") if (fields:=row.split(","))]
    assert identities(old)==identities(new)
    for label, x, y in zip(range(1, phases+1),a,b,strict=True):
        print(name, "phase",label,"fixed",x,"candidate",y)
    for x,y in zip(lines(old,"PI,"),lines(new,"PI,"),strict=True):
        if x != y:
            print(name,"first changed executable PI source",x,"->",y)
            break
    else:
        raise AssertionError("counterfactual must change a real reader address")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    for name in ("candidate", "b18-routes", "b18-score", "b10-routes", "b10-score"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    cfg=guest.configuration(args)
    if not args.placement:
        parser.error("supply the fixed producer plan with --placement")
    compare("b18",cfg,args.placement,args.candidate,ahead.feed(args.b18_routes,args.b18_score)[1],4)
    compare("b10",cfg,args.placement,args.candidate,*b10(args.b10_routes,args.b10_score))


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
