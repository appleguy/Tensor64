"""Recover ownership and Count intervals from V6S observer and guest receipts."""
from collections import Counter, deque
import json
from pathlib import Path
import sys

TRACE, CONTROL, PHYSICAL = map(Path, sys.argv[1:4])
ROM = "41e21f55b7a88e78daa11bc0d5d13ff1b3412c764286727e08358c9b69887a25"
IDS = (2,3,10,11)
STAMPS = ("start","prime_end","tail_start","end")


def fields(line):
    return {k:int(v,0) if v.isdecimal() or v.startswith("0x") else v
            for k,v in (f.split("=") for f in line.split(",")[2:])}


def rows(path):
    result = [line for line in path.read_text().splitlines() if line.startswith("V6S,")]
    assert result[-1] == "V6S,END,cases=20,errors=0"
    assert sum(",CHECK," in line and line.endswith("errors=0,ok=1") for line in result) == 20
    return result


def receipt(path):
    lines = rows(path)
    cases = {r["id"]:r for r in map(fields,(x for x in lines if x.startswith("V6S,CASE,")))}
    for line in lines:
        if line.startswith("V6S,STAMP,"):
            r = fields(line)
            cases[r["id"]]["stamp"] = r
    return cases


def source_events():
    events = {i:[] for i in IDS}
    for line in TRACE.read_text().splitlines():
        if not line.startswith("V6TRACE,"):
            continue
        _, ident, name, time, *rest, extra, delivery = line.split(",")
        pc,a,b,c,d = (int(x,16) for x in rest)
        events[int(ident)].append(dict(kind=name, tick=int(time), pc=pc, a=a,b=b,c=c,d=d,
                                        extra=int(extra), delivery=int(delivery), ordinal=len(events[int(ident)])))
    return events


def interval(a,b):
    assert a <= b, (a,b)
    return [a,b]


def occupancy(x, y):
    return max(0,min(x[1],y[1])-max(x[0],y[0]))


def intersects(a,b,c,d):
    return a < d and c < b


def exact(ident, case, events, disabled, physical):
    counts = Counter(e["kind"] for e in events)
    assert all(counts[s] == 1 for s in STAMPS), counts
    endpoints = {s: next(e for e in events if e["kind"] == s) for s in STAMPS}
    origin = endpoints["start"]["tick"]
    raw = case["stamp"]
    assert all(endpoints[s]["a"] == raw[s] for s in STAMPS)
    phases = [i for i in range(4) if all((endpoints[s]["tick"]-origin+i)//4 ==
              (raw[s]-raw["start"]) % 2**32 for s in STAMPS)]
    assert phases, (ident, endpoints, raw)
    for event in events:
        event["tick"] -= origin
        event["delivery"] -= origin
        if event["kind"] in ("reduce_block","wait_block"):
            event["extra"] -= origin

    requests = []
    pending = deque()
    open_dma = None
    tiles = []
    config = {}
    status = []
    wait = None
    waits = []
    reductions = []
    rcs = Counter()
    for e in events:
        name,t,a,b,c,d,extra = (e[k] for k in ("kind","tick","a","b","c","d","extra"))
        if name == "dma_len":
            assert len(pending) == 0 and not d
            req = dict(issue=t, issue_ordinal=e["ordinal"], cpu_issue_pc=hex(e["pc"]), busy_at_issue=bool(c), len_word=b,
                       direction="rdram_to_sp" if a == 2 else "sp_to_rdram")
            pending.append(req)
            requests.append(req)
        elif name == "dma_start":
            assert open_dma is None and len(pending) == 1
            assert 0 <= a < 4096 and (a|b|c) & 7 == 0
            open_dma = pending.popleft()
            assert d == (open_dma["direction"] == "sp_to_rdram")
            assert c == (open_dma["len_word"] & 0xff8)+8 and extra == 3*c//8
            open_dma.update(start=t, start_delivery=e["delivery"], start_ordinal=e["ordinal"],
                            dmem=a,rdram=b,size=c,model_service_ticks=extra)
        elif name == "dma_complete":
            assert open_dma is not None and c == open_dma["size"]
            assert a == open_dma["dmem"]+c and b == open_dma["rdram"]+c
            assert d == (open_dma["direction"] == "sp_to_rdram")
            open_dma.update(complete=t, complete_delivery=e["delivery"],
                            complete_ordinal=e["ordinal"], model_due=t-extra)
            assert open_dma["issue_ordinal"] <= open_dma["start_ordinal"] < e["ordinal"]
            open_dma = None
        elif name == "config":
            config[a] = b
        elif name == "launch":
            assert set(config) == {0xfc0,0xfc4,0xfc8,0xfcc} and config[0xfcc] == 8
            tiles.append(dict(tile=len(tiles), launch=t, launch_ordinal=e["ordinal"],
                              launch_pc=hex(e["pc"]), entry=b,
                              act=config[0xfc0], weights=config[0xfc4], output=config[0xfc8]))
            config.clear()
        elif name in ("rsp_enter","rsp_break","rsp_exit"):
            assert name not in tiles[-1]
            tiles[-1][name] = t
            tiles[-1][name+"_delivery"] = e["delivery"]
            tiles[-1][name+"_ordinal"] = e["ordinal"]
        elif name == "status":
            status.append([t,hex(e["pc"]),a])
        elif name == "wait_enter":
            assert wait is None
            wait = dict(start=t,mask=a,target=b,return_pc=hex(c),blocks=0)
        elif name == "wait_block":
            assert wait is not None
            wait["blocks"] += 1
            if not 0x8000fb20 <= a < 0x8000fbb4:
                waits.append(dict(wait,end=extra))
                wait = None
        elif name == "reduce_block":
            reductions.append([t,extra,hex(e["pc"])])
            rcs[e["pc"]] += 1
    n = case["tiles"]
    assert not pending and open_dma is None and wait is None
    assert len(tiles) == n and len(requests) == 2*n + case["acts"]
    by_kind = {}
    for q in requests:
        ram = q["rdram"]
        size = q["size"]
        base,stride,kind = {
            528:(0x31920,528,"activation"),
            1152:(0x31f50,1184,"weight"),
            64:(0x303d0,96,"output"),
        }[size]
        assert (ram-base) % stride == 0
        i = (ram-base)//stride
        assert 0 <= i < (case["acts"] if kind == "activation" else n)
        assert (kind,i) not in by_kind
        q.update(resource=kind, slab_or_tile=i)
        by_kind[kind,i] = q

    for tile in tiles:
        i = tile["tile"]
        t = tile["launch"]
        execution = interval(tile["rsp_enter"],tile["rsp_exit"])
        assert execution[0] <= tile["rsp_break"] <= execution[1]
        assert tile["launch_ordinal"] < tile["rsp_enter_ordinal"] < tile["rsp_exit_ordinal"]
        assert by_kind["weight",i]["dmem"] == tile["weights"]
        assert by_kind["activation",i//8]["dmem"] == tile["act"]
        assert by_kind["output",i]["dmem"] == tile["output"]
        assert by_kind["weight",i]["complete_ordinal"] < tile["launch_ordinal"]
        assert by_kind["activation",i//8]["complete_ordinal"] < tile["launch_ordinal"]
        assert by_kind["output",i]["start_ordinal"] > tile["rsp_exit_ordinal"]
        spans = [(tile[a],size) for a,size in (("act",528),("weights",1152),("output",64))]
        overlap = []
        for j,q in enumerate(requests):
            if (q["start_ordinal"] < tile["rsp_exit_ordinal"] and
                    tile["rsp_enter_ordinal"] < q["complete_ordinal"]):
                amount = occupancy(execution,interval(q["start"],q["complete"]))
                assert all(not intersects(q["dmem"],q["dmem"]+q["size"],a,a+size)
                           for a,size in spans), (ident,i,q,spans)
                overlap.append([j,amount])
        tile["overlap_sp_dma"] = overlap
        tile["execution_ticks"] = execution[1]-execution[0]
        tile["launch_to_enter_ticks"] = execution[0]-t

    assert sum(r["size"] for r in requests if r["direction"] == "rdram_to_sp") == case["in"]
    assert sum(r["size"] for r in requests if r["direction"] == "sp_to_rdram") == case["out"]
    last = endpoints["end"]["tick"]
    assert all(0 <= w["start"] <= w["end"] <= last for w in waits)
    wait_ticks = Counter()
    for w in waits:
        wait_ticks[str(w["mask"])] += w["end"]-w["start"]
    return dict(id=ident,shape=case["shape"],arm=case["arm"],endpoint_master_ticks={
                    s:e["tick"] for s,e in endpoints.items()}, count_phases=phases,raw_count=raw,
                calibration=dict(emulated={k:case[k] for k in ("prime","body","tail","wall")},
                                 observer_off={k:disabled[k] for k in ("prime","body","tail","wall")},
                                 physical={k:physical[k] for k in ("prime","body","tail","wall")}),
                tiles=tiles,dma=requests,wait_calls=waits,status_reads=status,cpu_reduce_blocks=reductions,
                summary=dict(steady_tile=5, dma_jobs=len(requests),
                             queued_while_busy=sum(q["busy_at_issue"] for q in requests),
                             rsp_master_ticks=sum(t["execution_ticks"] for t in tiles),
                             dma_master_ticks=sum(q["complete"]-q["start"] for q in requests),
                             rsp_dma_overlap_master_ticks=sum(a for t in tiles for _,a in t["overlap_sp_dma"]),
                             rsp_enter_before_cpu_launch_tick=sum(t["launch_to_enter_ticks"] < 0 for t in tiles),
                             wait_master_ticks_by_mask=dict(wait_ticks),
                             reduce_master_ticks=sum(b-a for a,b,_ in reductions)))


assert rows(TRACE) == rows(CONTROL), "observer changed guest receipt"
traced, disabled = receipt(TRACE), receipt(CONTROL)
phys = json.loads(PHYSICAL.read_text())
assert phys["rom_zhash"] == ROM
physical = {c["id"]:c for s in phys["details"].values() for c in s["cases"]}
cases = [exact(i,traced[i],e,disabled[i],physical[i]) for i,e in source_events().items()]
print(json.dumps(dict(version=1,evidence="EMULATED_OBSERVER",
                      rom_zhash=ROM,ares_source="b21f53493c531418e5c1909b38fbb1038b302de5",
                      clock=dict(unit="Ares N64 master tick",ticks_per_count=4,
                                 origin="observed guest start per case",sub_count_resolution="model only",
                                 ordering="dispatch ordinal is causal; RSP projected ticks may lead or lag CPU delivery"),
                      linked=dict(donor="3b199b971ffd6a2e25cef732400bac8a380ecebc",
                                  stamps={"start":"0x8000fd00","prime_end":"0x8000fde8",
                                          "tail_start":"0x8000fe84","end":"0x8000ff34"},
                                  reduce4=["0x8000f280","0x8000f6d4"],
                                  wait_slow=["0x8000fb20","0x8000fbb4"],
                                  sp_mmio=["0xa4040000","0xa4040010"],
                                  packed="0x80031f50",acts4="0x80031920",returned="0x800303c0"),
                      observer_receipt_identical=True,
                      support=dict(sp_mmio="direct emulated register callback",
                                   rsp_dma="direct emulated start/copy/queue plus model due",
                                   rsp_execute="direct emulated first dispatch and halt after instruction block",
                                   cpu_wait="linked wait_slow JIT/interpreter intervals, inline checks in status_reads",
                                   cpu_useful="direct reduce4 blocks, excludes its wrapper/cache management",
                                   cpu_other="unclassified",
                                   dmem="observed config and DMA plus source-derived buffer extents",
                                   pi="guest PI idle check and no issued PI operations in V6S sweep; no PI bus trace",
                                   rdram="physical contention and per-beat transfers unknown",
                                   vi="unpriced and untraced"),cases=cases),indent=2))
