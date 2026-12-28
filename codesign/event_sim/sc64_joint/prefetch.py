"""Bind the b01 fixed and deeper early lists to the joint pin fixture.

The demand part is the existing guest ledger. Its first demand TAIL and
all PI pieces are gated on a full early-list HEAD read. Only prefixes
already owned before this list can be initialized in the memory model.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import json
from pathlib import Path

from .. import v6_early_slates as e
from .ledger import bind, check, run_layer, stem, ticks
from .ledger_score import ERRORS, load


def inputs(root, *, aligned=False, slots=False, first=False):
    def read(name):
        return json.loads((root / name).read_text())
    prefix = "consumer/expert/native/signed/value/a12/"
    folder = "early/folded/"
    donor = "resident1"
    key = e.ARM.format(donor)
    ref = read(prefix+"taper888/prices-trace.json")
    check(ref["id"] == "b01" and ref["step"] == 1, "wrong first position")
    admission = read(prefix+"retain/admission.json")
    owner = e.allocation(admission["arena"])
    initial_state = e.initial(owner, admission["results"][key]["turns"]["b01"])
    with (root / folder / "proxy/early-a12.tsv").open() as f:
        forecast = {}
        for row in csv.DictReader(f, delimiter="\t"):
            if row["id"] == "b01" and int(row["step"]) == 1:
                forecast[int(row["layer"])] = tuple(map(int, row["predicted"].split(",")))
            if len(forecast) == 12:
                break
    upstream = e.p.trial.inputs(root.parents[3])
    clock = dict(active=read("banks/active/score.json")["clocks"],
                 signed=read(root.parents[3].parent /
                    "v6-weight-c128-20261227/reader/packet/active/score.json")["clocks"],
                 donors=upstream["donors"], range_ledger=upstream["ledger"]["range"])
    policies = ("fixed", "wide4", "aligned-fused") if aligned else ("fixed", "wide4")
    group = "fuse" if aligned else "priced"
    if slots:
        group = "slots"
        policies = ("aligned-fused", "stage611")
    if first:
        group = "slots/first"
        policies = ("stage611", "finish12", "finish13")
    for policy in policies:
        # wide_issue installs new persistent pages in its live owner map.
        valid = dict(initial_state)
        release = e.release_for(policy)
        detail = e.new_engine(clock, donor, True, release)
        trace = read(folder+group+"/trace-a12-"+policy+".json")
        check(trace["arm"] == e.KEY.format(donor)+"/"+policy and trace["id"] == "b01" and
              trace["step"] == 1 and trace["hz"] == 46875000 and
              trace["release"] == "d-prefix888-taper-v1", "wrong reader trace")
        cursor = 0
        for i, (orig, ref_layer) in enumerate(zip(ref["results"][key], trace["layers"], strict=True)):
            check(cursor == ref_layer["first_early"] and ref_layer["layer"] == i, "early cursor")
            if not i or policy == "fixed":
                native = orig
            else:
                initial, jobs, _, _ = e.wide_issue(i, cursor, valid, owner[1], forecast[i], 4,
                                                  front=True, align=policy in e.ALIGNED,
                                                  edges=e.staging_edges(policy))
                keys = orig["keys"]
                owners = tuple(tuple(initial[k]) for k in keys)
                depths = tuple(map(len, owners))
                phase = e.p.splits(depths)[(cursor+len(jobs)) % 64]
                down = e.DOWNS[i]
                elapsed, terms, last, info = detail(down, depths, phase, 0, (0,)*4, owners, 0, 0)
                native = e.broad.native_trace((elapsed, terms, last), info, down, e.SOURCES[i],
                                              keys, depths, cursor, jobs, owners, release=release)
                # The shared JSON exporter represents tuple-valued ABI fields as lists.
                native = json.loads(json.dumps(native))
            check(native["first_early"] == cursor and
                  native["count"] == ref_layer["expert_end"]-ref_layer["expert"] and
                  len(native["early_jobs"]) == len(ref_layer["early_endpoints"]),
                  f"clock mismatch at {policy} L{i}, {native['count']} vs "
                  f"{ref_layer['expert_end']-ref_layer['expert']}")
            cursor = native["first_demand"]+len(native["demand_jobs"])
            yield policy, i, native, ref_layer, trace


def landing(trace,i):
    """At most one complete physical PI fragment moves into the W8 hint."""
    held=[s for s in trace["spans"] if s[2]==["pi_owner"] and
          s[3].startswith(f"L{i} ") and s[3].endswith("W8 issue through clear")]
    if not held:
        return None
    (start,end,_,label), = held
    parts = e.projection.parts(i)
    candidates = [(r,b,a,n) for r,b,p in parts for a,n in p if
                  label==f"L{i} {r.upper()}{b} {n} B · 0x{a:x} · W8 issue through clear"]
    check(i and len(candidates)==1 and start<end, "W8 requires one exact projection fragment")
    role,band,addr,size=candidates[0]
    check((role,band)!=("q",0),"W8 reuses Q0")
    return start,end,role,band,addr,size


def projection(trace, row):
    """Resolve the issued Q/K/V/O cuts, including larger fragment first and lifted Q0."""
    i = row["layer"]
    reader = row["reader"]
    spans = [x for x in trace["spans"] if "pi" in x[2] and reader <= x[0] < row["expert"]]
    all_pieces = []
    moved = landing(trace,i)
    for role, band, pieces in e.projection.parts(i):
        base = min(a for a, _ in pieces)
        for ordinal, (a, n) in enumerate(sorted(pieces, key=lambda piece: -piece[1])):
            if moved and moved[2:]==(role,band,a,n):
                continue
            tag = f"L{i} {role.upper()}{band} part {ordinal+1}/{len(pieces)}"
            all_pieces.append((tag, a-base, a, n))
    skip = len(all_pieces)-len(spans)//3
    check(len(spans)%3 == 0 and skip in (0, 1) and
          (not skip or "Q0 part 1/1" in all_pieces[0][0]), "unknown lifted piece")
    for index, (name, offset, a, n) in enumerate(all_pieces[skip:]):
        issue, wire, join = spans[3*index:3*index+3]
        check(issue[1] == wire[0] < wire[1] <= join[0] < join[1] <= row["expert"] and
              (not index or spans[3*index-1][1] <= issue[0]), "invalid body ordering")
        label = issue[3].removesuffix(" issue")
        check(label.startswith(name+" · slot ") and label.endswith(f"+{offset} · {n} B") and
              [s[3] for s in (issue, wire, join)] ==
              [label+" "+suffix for suffix in ("issue", "transfer", "join")],
              "projection does not match physical cut")
        yield a, n, issue[0], wire[0], join[0], join[1]


def owner(addr, size, source, resident, jobs):
    """A live early fill must supply every requested byte from the declared sector."""
    hits = [(s, c, d) for s, c, d in jobs if addr < d+512*c and d < addr+size]
    if not hits:
        return int(resident)
    check(len(hits) == 1 and resident, "ambiguous early owner")
    s, c, d = hits[0]
    check(d <= addr and addr+size <= d+512*c and s*512+addr-d == source,
          "partial or displaced early data")
    return 2


def early_slots(polls, prep, name, need):
    """The first miss can consume a normalized-input span before retrying."""
    skip = 0
    if prep:
        (span,) = prep
        check(len(polls)>1 and span[0]==polls[0][1] and span[2]==["prep"] and
              span[0]<span[1]<=polls[1][0],"prep did not follow a pending HEAD")
        skip = e.RETRY_SLOTS-1
    for k,(a,b,_,label) in enumerate(polls):
        tag = "ready" if k==len(polls)-1 else "pending"
        slot = k+skip if k else 0
        check((b-a,a-polls[0][0],label)==
              (350,slot*2694,f"{name} early HEAD {need} · {tag}"),
              "wrong early read group")
    return skip


def prefetch(source, row, trace, *, fallback_period=None):
    policy = trace["policy"]
    if "+" in policy or "__" in policy:
        policy, _ = e.configuration(policy)
    release = e.release_for(policy)
    # Initial temporary homes need not be adjacent, even with four warm pages.
    if not row["layer"] and release in e.p.v6c.STAGED:
        release = "taper888-fused"
    layer = bind(source, row["layer"], release_mode=release,
                 fallback_period=fallback_period)
    jobs = source["early_jobs"]
    early = len(jobs)
    check(0 < early <= 8 and early+len(layer.descriptors) <= 44 and
          source["first_early"]+early == layer.cursor, "bad early length")
    name = "L"+str(row["layer"])
    post, = [x for x in trace["spans"] if x[3] == name+" list publication"]
    polls = [x for x in trace["spans"] if x[3].startswith(name+" early HEAD ")]
    early_period = skip = 0
    if polls:
        early_period = 2694
        prep = [x for x in trace["spans"] if x[3]==name+" normalized input after short HEAD"]
        skip = early_slots(polls, prep, name, layer.cursor)
    else:
        poll, = [x for x in trace["spans"] if x[3] == name+" HEAD read"]
        polls = [poll]
    poll = polls[0]
    poll_end = polls[-1][1]
    check(post[1] == row["reader"] and poll_end <= row["expert"], "unbound body")
    def tick(t):
        return ticks(int(t-post[0]))
    gate = (0,)*4
    actions = [(0, 0, 0, tick(post[1]), 0, early, 0, *gate)]
    reference = [(0, tick(post[1]))]
    transfers, descriptors = [], []
    times = [post[1], *row["early_endpoints"]]
    for (s, c, d), a, b in zip(jobs, times[:-1], times[1:], strict=True):
        # The early trace supplies successive endpoints, including gaps.
        # Absorb each gap into an effective delay, separate from demand DAT.
        price = round(((b-a)*1000/46.875-22030-(c-1)*20940)/20)
        check(1 <= price <= 100000 and 2 <= c <= 256, "bad early service")
        descriptors.append((d, c, s, price))
    descriptors.extend(layer.descriptors)
    for a, n, start, wire, join, end in projection(trace, row):
        check(all(a+n <= d or a >= d+512*c for d,c,_,_ in descriptors), "body overwritten")
        check(a%131072+n <= 131072, "body page crossing")
        actions.append((3, len(transfers), tick(start)-reference[-1][1], tick(end)-tick(start),
                        0, tick(wire)-tick(start), tick(end)-tick(join), *gate))
        # Use the cart byte address as the body test pattern index.
        transfers.append((a, n, 0, a, 4, 0, 0, 1))
        reference.append((tick(start), tick(end)))
    body = len(transfers)
    gap = tick(poll[0])-reference[-1][1]
    check(gap >= 0, "poll before projection drain")
    span = ticks(350) if early_period else tick(poll[1])-tick(poll[0])
    # Item names extra slots after the first miss only in this early group.
    actions.append((2, skip, gap, span, early, len(polls), gap, *gate))
    reference.append((tick(poll[0]), tick(poll_end)))
    for a, n, need, src, rank, off, ack, resident in layer.fragments:
        state = owner(a, n, src, resident, jobs)
        transfers.append((a, n, need+early, src, rank, off, ack, state))
    for j, (kind, item, gap, span, need, p, q, *fences) in enumerate(layer.actions):
        if kind == 0:
            item += early
        if kind == 3:
            item += body
        if not j:
            check(kind == 0, "wrong first demand action")
            gap += tick(row["expert"])-tick(poll_end)
        actions.append((kind, item, gap, span, need+early, p, q, *fences))
    reference.extend((a+tick(row["expert"]), b+tick(row["expert"])) for a,b in layer.reference)
    return replace(layer, cursor=source["first_early"], early=early, early_period=early_period,
                   descriptors=tuple(descriptors),
                   fragments=tuple(transfers), actions=tuple(actions), reference=tuple(reference))


def quiet(layer):
    """Omit only resident projection traffic, keeping the first HEAD deadline."""
    n = sum(p[4] == 4 for p in layer.fragments)
    check(layer.early and n and all(p[4] == 4 for p in layer.fragments[:n]) and
          all(x[0] == 3 for x in layer.actions[1:n+1]) and layer.actions[n+1][0] == 2,
          "invalid reader actions")
    actions = [layer.actions[0]]
    gap = layer.reference[n+1][0]-layer.reference[0][1]
    for i, (kind, item, delay, span, need, p, q, *fences) in enumerate(layer.actions[n+1:]):
        if not i:
            delay = q = gap
        if kind == 3:
            item -= n
        actions.append((kind, item, delay, span, need, p, q, *fences))
    return replace(layer, fragments=layer.fragments[n:], actions=tuple(actions),
                   reference=(layer.reference[0], *layer.reference[n+1:]))


def source_spans(pieces):
    result = []
    for start, length in sorted(pieces):
        if result and result[-1][1] == start:
            result[-1] = result[-1][0], start+length
        else:
            check(not result or result[-1][1] < start, "overlapping source bytes")
            result.append((start, start+length))
    return tuple(result)


def check_recut(before, after):
    def invariant(layer):
        early = source_spans((lba, n) for _, n, lba, _ in layer.descriptors[:layer.early])
        expert = source_spans((p[3], p[1]) for p in layer.fragments if p[4] != 4)
        body = tuple(p for p in layer.fragments if p[4] == 4)
        gates = [(a[1], *a[4:]) for a in layer.actions if a[0] == 0]
        return (layer.early, layer.cursor, early, layer.descriptors[layer.early:], body, expert, gates)
    check(invariant(before) == invariant(after), "recut changed data or authorization")


def select(root, layers, *, aligned=False):
    studies = {}
    for policy, i, src, row, trace in inputs(root, aligned=aligned):
        if i not in layers:
            continue
        live = prefetch(src, row, trace)
        if not i and policy != "fixed":
            check(live == studies["fixed_00"][0], "changed common initial layer")
            continue
        if policy == "aligned-fused":
            check_recut(studies[f"wide4_{i:02}"][0], live)
        duration = ticks(int(row["early_endpoints"][-1]-row["reader"]))
        studies[f"{policy}_{i:02}"] = (live, duration)
    return studies


def arguments(build, tag, layer):
    for case, entry in (("mixed", layer), ("quiet", quiet(layer))):
        yield case, (build, f"prefetch_{tag}_{case}", entry, "off")


def measure(data, layer, duration):
    n = layer.early
    sd = data["sd"]
    end = data["end"]
    reader = [p for p in data["pi"] if p["rank"] == 4]
    expert = [p for p in data["pi"] if p["rank"] != 4]
    warm = [p for p in expert if p["prefix"] == 2]
    first = data["posts"][0]["end"]
    head = sd[n-1]["head"]
    fence = data["reads"][0]
    check(data["posts"][1]["start"] >= sd[n-1]["visible"] and
          all(p["seen"] >= n and p["issue"] >= sd[n-1]["visible"] for p in expert) and
          all(p["joined"] <= fence["start"] for p in reader), "unobserved early ownership")
    check(fence["start"] >= layer.reference[fence["action"]][0] and
          not end["joins"] and end["stops"] == len(sd), "invalid control")
    writes = sum(x["sectors"]*512 for x in sd[:n])
    return dict(early=n, demand=len(sd)-n, early_bytes=writes,
                early_used=sum(p["size"] for p in warm),
                early_pieces=len(warm), early_111=sum(x["sectors"]==111 for x in sd[:n]),
                early_256=sum(x["sectors"]==256 for x in sd[:n]),
                early_222=sum(x["sectors"]==222 for x in sd[:n]),
                early_225=sum(x["sectors"]==225 for x in sd[:n]),
                early_wrap=sum(x["slot"]==63 for x in sd[:n]),
                early_rx=sd[n-1]["rx"]-first, early_head=head-first,
                head_error=head-first-duration, poll_shift=fence["start"]-layer.reference[fence["action"]][0],
                margin=fence["start"]-head, first_seen=fence["seen"],
                early_polls=data["idle"][0]["iterations"],
                visible=sd[n-1]["visible"]-first,
                body_bytes=sum(p["size"] for p in reader), body_requests=len(reader),
                body_busy=sum(p["end"]-p["launch"] for p in reader),
                expert_bytes=sum(p["size"] for p in expert), expert_requests=len(expert),
                expert_busy=sum(p["end"]-p["launch"] for p in expert),
                demand_window=end["joined"]-data["posts"][1]["start"],
                final_ack=[max(p["ack"] for p in expert if p["rank"] == r) for r in range(4)],
                demand_bytes=end["sd_bytes"]-writes, joined=end["joined"]-first,
                final_head=end["head"]-first, min_fill=end["minimum"],
                lost_fence=int(fence["seen"] < n))


def score(build, studies):
    raw, rows, metrics = {}, {}, {}
    for tag, (layer, duration) in studies.items():
        row = rows[tag] = {}
        for label, args in arguments(build, tag, layer):
            _, bank, entry, mode = args
            case = raw[stem(bank, entry, mode)] = load(*args)
            row[label] = measure(case, entry, duration)
        mixed, control = row["mixed"], row["quiet"]
        for name in ("demand_bytes", "expert_bytes", "early_bytes", "early_used", "expert_requests"):
            check(mixed[name] == control[name], "different demand")
        row["delta"] = {k: mixed[k]-control[k] for k in
                        ("early_rx", "early_head", "visible", "poll_shift", "joined", "final_head")}
    metrics.update(cases=len(raw), pairs=len(rows))
    for k in ERRORS + ["words", "requests", "jobs", "posts", "joins", "wrap", "visits"]:
        metrics[k] = sum(x["end"][k] for x in raw.values())
    policies = ["fixed", "wide4"]
    if any(k.startswith("aligned-fused_") for k in rows):
        policies.append("aligned-fused")
    for policy in policies:
        group = [v for k,v in rows.items() if k.startswith(policy+"_") or k=="fixed_00"]
        if not group:
            continue
        live = [w["mixed"] for w in group]
        for k in ("body_requests", "body_bytes", "early", "early_bytes", "early_used",
                  "early_111", "early_256", "early_222", "early_225", "early_wrap", "early_pieces",
                  "demand", "demand_bytes", "demand_window", "expert_busy", "joined",
                  "expert_bytes", "expert_requests", "lost_fence", "early_polls", "poll_shift"):
            metrics[policy+"_"+k] = sum(x[k] for x in live)
        for k in ("early_rx", "early_head", "visible", "joined"):
            metrics[policy+"_delta_"+k] = sum(w["delta"][k] for w in group)
            metrics[policy+"_abs_max_"+k] = max(abs(w["delta"][k]) for w in group)
        metrics[policy+"_minimum_margin"] = min(x["margin"] for x in live)
        metrics[policy+"_max_poll_shift"] = max(x["poll_shift"] for x in live)
    recut = {}
    for tag, result in rows.items():
        if tag.startswith("aligned-fused_"):
            ref = rows[tag.replace("aligned-fused", "wide4")]["mixed"]
            x = result["mixed"]
            check(x["final_ack"] == ref["final_ack"] and x["expert_bytes"] == ref["expert_bytes"]
                  and x["early_used"] == ref["early_used"], "changed byte delivery")
            recut[tag] = {k: x[k]-ref[k] for k in ("expert_requests", "expert_busy", "early_head",
                                                  "visible", "final_head", "joined", "demand_window")}
    if recut:
        for k in next(iter(recut.values())):
            metrics["recut_delta_"+k] = sum(x[k] for x in recut.values())
    return dict(observed=raw), dict(metrics=metrics, pairs=rows, recut=recut)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "build", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layers", nargs="+", type=int, choices=range(12), default=list(range(12)))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--aligned", action="store_true",
                        help="add aligned-fused to the existing fixed/wide4 native logs")
    args = parser.parse_args()
    build = args.build.resolve()
    studies = select(args.root.resolve(), args.layers, aligned=args.aligned)
    if args.run:
        work = [arg for k,(layer,_) in studies.items()
                if not args.aligned or k.startswith("aligned-fused_")
                for _,arg in arguments(build,k,layer)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            done = list(pool.map(lambda item: run_layer(*item), work))
        check(all(done), "incomplete prefetch replay")
        return
    raw, summary = score(build, studies)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("events", raw), ("summary", summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value, f, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
