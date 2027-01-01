"""Prepare and score bounded expert windows. Run the SystemC half on x570."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import struct
import sys

from cache_window import build as build_cache, compact_edges
from r7 import compact
from r8 import compact as compact_abc
from window import Window, errors, measured_model, planner_edges, read, run

PROJECT = Path(__file__).resolve().parents[2].parent
GROUND = PROJECT / "work/grounding"
STUDY = PROJECT / "codesign/l1-20261211/cycle-12b-20261212/specialists"
SIM = STUDY / "redteam/sim-20261230"
LAYOUT = PROJECT / "work/sd-layout"
PLANNER = PROJECT / "repo/codesign/planner"
EVENTS = GROUND / "events"


def write(path, data):
    with gzip.open(path, "wt", compresslevel=1) as stream:
        json.dump(data, stream, separators=(",", ":"))


def stores():
    b = compact_abc(GROUND/"probes/observer-r8.log")
    status = {key: (b[f"a_{key}_obs"]["cpu"][1] - b["a_fill"]["cpu"][1])/1024
              for key in ("pi", "sp", "both")}
    probe = compact(read(GROUND/"probes/r7-standard.observation.json"))
    calibration = read(GROUND/"arb-runs/task21/occupancy/requested/occupancy-check.json")
    return probe, calibration, status


def new(name):
    p, c, s = stores()
    return Window(measured_model(p, c, s), name, c["profile"])


def raw_expert():
    from cache_model import CachePart, Symbols
    from cache_replay import rows
    from prices import BuildPrices

    price = BuildPrices(dict(build="prompt-fixed-queue", sd_clock_mhz=100, stages=[]), read(SIM/"machine.json"))
    size_prices = read(LAYOUT/"prices.json")
    source = EVENTS/"cache-flowan-s02-cold.bin.gz"
    trace = EVENTS/"cache-offload/run-on-out/run.3JRGiU5G/requested"
    donor = trace/"flowan-s02-1.events.gz"
    matched = trace/"flowan-s02-cold-1.events.gz"
    with gzip.open(source, "rb") as file:
        begin = struct.unpack("<8I", file.read(32))[-1]
        file.seek(0)
        with gzip.open(matched, "rt") as whole:
            start = json.loads(next(whole))[1]
        relative = (begin-start) % 2**32
        data, observed, counts = build_cache(
            new("expert-cold-call"), file, rows, Symbols.read(EVENTS/"cache-offload/flowan-s02-cold.nm"),
            CachePart, compact_edges(donor, 0, 11_000_000),
            list(compact_edges(matched, relative-60_000, relative+63_000, relative)),
            price.pi["default"], 25.4 * 1e12/46_875_000, 442_000, 248_000)
    # Today's first-token replay's packet-kind pricing, on a single use.
    # It has no per-launch, DMA or IRQ edges inside the block.
    baseline = [
        dict(id="compute", resource="RSP", work_us=size_prices["q6_down_us_per_position"]),
        dict(id="host", resource="CPU", work_us=size_prices["expert_cpu_us"], after=["compute"]),
    ]
    elapsed, _, _ = planner_edges(baseline, price.pi.__getitem__, price.sd.__getitem__)
    return dict(input=data, observed=observed, replay={"call": (0, elapsed)}, counts=counts,
                origin="call", ref_kind="Ares",
                sources=[str(p.relative_to(PROJECT)) for p in (source, donor, matched)],
                scope="exact-address call; prior PI start is the supplied cut state")


def placed_layer(name, plan, answer, last, linked):
    from layer_window import prefix
    from prices import CardPrice, TransferPrice

    jobs, replay, pi, sd, compute, card = prefix(plan, answer, last, linked=linked)
    win = new(name)
    win.program(jobs, lambda key: TransferPrice(**pi[key]), lambda key: CardPrice(**sd[key]),
                plan.PRICE.source + "; CPU/RSP work from described stages")
    for k in range(last+1):
        name = f"stage{k}"
        win.edges[name] = win.edges[name+"/start"][1], win.edges[name+"/end"][1]
    return win, replay, compute, card


def table_layer():
    import plan
    from task9_run import CHOICE, descriptor
    from v6_phases import phase

    desc, machine = descriptor()
    import queue_events
    path = SIM/"console-table-ev.log"
    header, events = queue_events.decode(path.read_text(errors="replace"))
    per = 1e6/header["hz"]
    switches = [(t,v[0]) for t,kind,v in events if kind=="OP"]
    gate = next(t for t,op in switches if op==5)
    routed = next(t for t,kind,_ in events if kind=="ROUTED")
    next_att = next(t for t,op in switches if op == 3 and t > gate)
    end = max(t for (_,p),(t,op) in zip(switches,switches[1:]) if gate < t <= next_att and
              phase(f"op {p}") == "expert" and phase(f"op {op}") == "dense")
    last = next(i for i,s in enumerate(desc["stages"]) if s.get("phase") == "expert" and s["blocks"])
    sizes = [b["bytes"] for b in desc["stages"][last]["blocks"]]
    append = [(t,v[0]) for t,kind,v in events if kind=="PI_APPEND"]
    # The page reserves sectors, while the PI command can have a shorter
    # byte count. Match the full packet pattern independently of the times
    # to obtain the command IDs, including a prefetched expert.
    def fits(commands):
        return len(sizes)==len(commands) and all(t<end and z<=size and
                  (z+511)//512==(size+511)//512 for size,(t,z) in zip(sizes,commands))

    anchors = [i for i in range(len(append)) if fits(append[i:i+len(sizes)])]
    if len(anchors)!=1:
        raise ValueError(f"expert PI command pattern is ambiguous: {anchors}")
    first = anchors[0]
    for item,(_,wire) in zip(desc["stages"][last]["blocks"],append[first:first+len(sizes)],strict=True):
        item["bytes"] = wire
    desc["score_once"] = True
    plan.configure(desc, machine)
    choice = plan.run(CHOICE, emit=True)
    win, replay, compute, card = placed_layer("table-48-layer0", plan, choice, last, True)
    expert_end = f"stage{last}"
    obs = {expert_end: (routed*per, end*per)}
    takes = [(t, kind) for t,kind,_ in events if gate <= t < end and kind in ("TAKE","RESIDENT")]
    population = [(i,b,w) for i,(k,b,w) in compute.items() if k==last]
    if len(population)!=len(takes):
        raise ValueError(f"expert block counts differ: {len(population)} vs {len(takes)}")
    started = [t for t,kind,_ in events if kind=="PI_START"]
    ended = [t for t,kind,_ in events if kind=="PI_END"]
    if len(append) != len(started) or len(started) != len(ended):
        raise ValueError("unbalanced console PI events")
    block_markers = [(t-v[0],t-v[1]) for t,kind,v in events if kind == "BLOCK" and gate <= t < end]
    gives = [t for t,kind,_ in events if kind=="GIVE" and gate <= t < end]
    if len(gives) != sum(kind == "TAKE" for _,kind in takes):
        raise ValueError("unbalanced expert landing leases")
    give_iter = iter(gives)
    n_match, n_mismatch = 0, 0
    for ordinal,((i,b,has_pi),(take,kind)) in enumerate(zip(population,takes,strict=True)):
        obs[f"take{i}"] = take*per, None
        if kind == "TAKE":
            k = first + ordinal
            give = next(give_iter)
            if has_pi and append[k][1]==b["bytes"] and append[k][0]<=started[k]<=ended[k]:
                obs[f"pi{i}"] = started[k]*per, ended[k]*per
                n_match += 1
            else:
                n_mismatch += 1
        else:
            give = takes[i-population[0][0]+1][0] if i < population[-1][0] else end
        candidates = [a for a in block_markers if take <= a[0] <= a[1] <= give]
        if len(candidates)==1:
            obs[f"rsp{i}"] = tuple(t*per for t in candidates[0])
    selected = sorted(set(obs) | {name for name,*_ in card})
    by_layer = {name for name,*_ in card if replay[name][0] < replay[expert_end][1]}
    counts = dict(Counter(kind for _,kind in takes), matched_pi=n_match, unmatched_pi=n_mismatch,
                  matched_rsp=sum(k.startswith("rsp") for k in obs), modeled_sd=len(by_layer),
                  exact_cache_requests=0,
                  wire_sizes=sorted(Counter(z for _,z in append[first:first+len(sizes)]).items()))
    win.unpriced.add("No CPU instruction/cache trace on this physical token, inherited stage CPU used")
    win.unpriced.add("SD grouped commands use the described prices; console CARD_POST is not device issue")
    win.unpriced.add("Legacy join classification and cartridge bank interactions are unresolved at this level")
    return dict(input=win.input(selected), observed=obs, replay={k: replay[k] for k in obs},
                counts=counts, sources=[str(path.relative_to(PROJECT))], ref_kind="console",
                scope="one expert layer with linked PI grants and aggregate CPU/RSP work; work is trace-anchored",
                phase=expert_end)


def n1_layer():
    import plan
    sys.path.insert(0, str(PLANNER))
    import timing

    path = SIM/"general/n1.json"
    desc, machine = read(path), read(SIM/"machine.json")
    desc["score_once"] = True
    plan.configure(desc, machine)
    choice = plan.run((51,1,1,"first",0), emit=True)
    receipt = STUDY/"speed/planner-compare-20261223/console/serial.log"
    con = timing.load(receipt)
    live = {}
    for ms, code, _ in con:
        if 0x10 <= code <= 0x14:
            live[len(live)] = [ms*1000, None, code]
        elif 0x20 <= code <= 0x24:
            row = live[max(live)]
            if row[1] is not None or code-row[2]!=0x10:
                raise ValueError("N1 console launch nesting changed")
            row[1] = ms*1000
    first = [k for k,row in live.items() if row[-1]==0x11][:len(timing.program()[1][0])]
    if len(first)!=len(timing.program()[1][0]):
        raise ValueError("N1 physical pair count differs from model route")
    baseline = timing.machine(timing.Cart)
    runs = timing.speed.replay(*timing.program(), baseline).rsp
    pairs = [k for k,(_,_,kind) in enumerate(runs) if kind == timing.speed.PAIR][:len(first)]
    if len(pairs) != len(first):
        raise ValueError("N1 pair count differs between console and replay")
    lo, hi = pairs[0]+1, pairs[-1]+1
    win, replay, compute, _ = placed_layer("n1-layer0", plan, choice, hi, False)
    obs, exact_replay, remembered = {}, {}, {}
    for k, physical in zip(pairs,first,strict=True):
        name = f"stage{k+1}"
        obs[name] = live[physical][:2]
        a,b,_ = runs[k]
        exact_replay[name] = a*1000,b*1000
        candidates = [f"rsp{i}" for i,(stage,s,_) in compute.items() if stage==k+1 and s["rsp"]]
        before = plan.S[k+1]["pre_rsp"]
        if candidates or before:
            key = candidates[-1] if candidates else name+"/pre-rsp"
            remembered[name] = key
        else:
            # The legacy description omits an RSP job if the CPU ran through
            # it. The detailed timing edge is then unresolved in this input.
            win.unpriced.add(f"{name}: no distinct RSP work in description")
    head, tail = f"stage{lo}", f"stage{hi}"
    win.edges["layer"] = win.edges[head][0], win.edges[tail][1]
    obs["layer"] = obs[head][0],obs[tail][1]
    exact_replay["layer"] = exact_replay[head][0],exact_replay[tail][1]
    win.unpriced.add("No linked CPU/cache, SP DMA or PI destinations in the N1 physical receipt")
    win.unpriced.add("Layer's SystemC span encloses stage work; console encloses first issue to last halt")
    data = win.input(["layer",*remembered.values()])
    for alias,key in remembered.items():
        data["edges"][alias] = data["edges"].pop(key)
    first_scored, last_scored = next(iter(remembered)), next(reversed(remembered))
    data["edges"]["scored-launch-span"] = data["edges"][first_scored][0], data["edges"][last_scored][1]
    obs["scored-launch-span"] = obs[first_scored][0], obs[last_scored][1]
    exact_replay["scored-launch-span"] = exact_replay[first_scored][0], exact_replay[last_scored][1]
    return dict(input=data, observed=obs, replay=exact_replay,
                counts=dict(pair_launches=len(first), distinct_rsp=len(remembered)),
                sources=[str(receipt.relative_to(PROJECT)),str(path.relative_to(PROJECT))], ref_kind="console",
                scope="one N1 expert layer, coarse legacy description; RSP durations calibrated on console trace",
                phase="layer")


def prepare(kind):
    root = PROJECT / "repo"
    sys.path[:0] = [str(EVENTS), str(PLANNER/"whole_token"), str(root/"benchmarks/n64/tinybrain_staged_native")]
    if kind == "packet":
        return raw_expert()
    if kind == "table-layer":
        sys.path.insert(0,str(LAYOUT))
        return table_layer()
    if kind == "n1-layer":
        return n1_layer()
    raise ValueError(kind)


def score(binary, filename):
    with gzip.open(filename, "rt") as file:
        case = json.load(file)
    parameters = case.pop("input")
    result = run(binary, Path.cwd(), parameters)
    origin = case.get("origin")
    if origin:
        at = result[origin][0]
        result = {key: [a-at,b-at] for key,(a,b) in result.items()}
    return dict(case, systemc=result, unpriced=parameters["unpriced"],
                comparisons=errors(result, case["replay"], case["observed"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("kind")
    prep.add_argument("out", type=Path)
    play = commands.add_parser("score")
    play.add_argument("binary", type=Path)
    play.add_argument("input", type=Path)
    play.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        write(args.out, prepare(args.kind))
    else:
        result = score(args.binary.resolve(), args.input)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
