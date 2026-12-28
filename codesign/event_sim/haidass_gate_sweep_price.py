"""Price the accepted HGS physical receipt on stdin, in CPU Count.

The six intermediate reads are part of the physical charged interval. The
shared calendars already own them. Only matched slab walls and preparation
belong in a service substitution, with each joint PI inside its slab once.
"""
from collections import Counter
import json
from math import ceil
from pathlib import Path
import sys

from .haidass_pair_active_price import command
from .haidass_qkv_reuse import ROOT, HZ, elapsed, require
from .haidass_row_pair_price import summarize

# The decoder has a shared PI validator and owns the original 29 cut tuples.
REPO = Path(__file__).resolve().parents[2]
SUPPORT = [str(REPO/p) for p in ("scripts", "benchmarks/n64/tinybrain", "codesign/event_sim")]
sys.path[:0] = SUPPORT
try:
    import haidass_gate_sweep_log as hgs
finally:
    del sys.path[:len(SUPPORT)]

PIN = "6392d21170591324ba8ebbc2188f59c5c613ff57ab7a578f3849c7e5dc9d9c6e"
SOURCE = "mac.local:/Volumes/NVM/T64-build/haidass-gate-sweep-hw-20261228/capture.json"
TARGET = "haidass-gate-sweep"
SIZE = 2572288
OUTPUT = Path(__file__).resolve().parents[3] / ROOT / "row-pair/active/sweep/physical"
GATE_PIECES = (0, 1, 2, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 17, 18, 19)
WIDE = 14
PREP = 15
PLAIN = ("setup", "pre_submit", "submit", "wait", "handoff")
CLOCKS = ("reformat", "prep", "wide", "wide_paid", "tail_m", "brackets", "charged", "wall", "full",
          "ingress", "ingress_gaps", "interstitial", "gaps", "setup", "wait", "handoff",
          "issue", "work", "tail", "after_join", "pi", "pack_setup", "pack_wait", "pack_cpu")


def panel_price(row):
    origin = row["pack0"]
    end = elapsed(row["pack1"], origin)
    prep = elapsed(row["slabs"][0]["wall0"], origin)
    require(0 < end == row["reformat"] < prep, "panel endpoints")
    cmd = row["prep"]
    counts = dict(prep=prep, reformat=end, pack_exit=prep-end, pack_cpu=0, pack_edges=0,
                  pack_setup=0, pack_pre_submit=0, pack_submit=0, pack_wait=0)
    if row["arm"] == "c":
        require(cmd is None, "unexpected c preparation command")
        counts["pack_cpu"] = end
    else:
        require((cmd["id"], cmd["slab"], cmd["i"], cmd["imem"]) == (row["id"], PREP, 0, 840),
                "wrong preparation")
        parts = command(cmd, origin)
        start, finish = (elapsed(cmd[k], origin) for k in ("setup0", "end"))
        require(0 < start < finish < end, "preparation outside pack interval")
        counts.update({"pack_"+k: parts[k] for k in PLAIN[:-1]})
        counts["pack_edges"] = start + end - elapsed(cmd["sp1"], origin)
    require(sum(v for k,v in counts.items() if k.startswith("pack_")) == prep, "pack partition")
    return counts


def slab_price(s, n, row, prep):
    piece = hgs.NEIGHBOR[n]
    active = piece != len(hgs.CUTS)
    require((s["id"], s["slab"], s["piece"], s["active"]) == (row["id"], n, piece, active),
            "slab order")
    mask = 5 if active else 7
    require(not s["idle"] & 7 and all(s[k] & mask == active for k in ("first", "at_sp")), "PI status")
    age = lambda t: elapsed(t, s["wall0"])
    len0, len1, wall = (age(s[k]) for k in ("len0", "len1", "wall1"))
    require(0 < len0 < len1 < wall == s["wall"], "wrong PI issue bracket")
    images = (1856, 1856) if n == WIDE else (1816, 1816) if row["arm"] == "c" else (2320,)
    cmds = s["cmds"]
    require(len(cmds) == len(images), "wrong command count")
    parts = Counter(handoff=0)
    for k,(cmd, size) in enumerate(zip(cmds, images, strict=True)):
        require((cmd["id"], cmd["slab"], cmd["i"], cmd["imem"]) == (row["id"], n, k, size),
                "wrong kernel")
        start = age(cmd["setup0"])
        require((age(cmds[k-1]["end"]) if k else len1) < start < age(cmd["end"]) < wall,
                "overlapping commands")
        if k:
            parts["handoff"] += start - age(cmds[k-1]["sp1"])
        parts.update(command(cmd, s["wall0"]))
    pi, width = hgs.pi_observation(s, cmds, age)
    issue = age(cmds[0]["setup0"])
    sp_done = age(cmds[-1]["sp1"])
    work = sp_done - issue
    tail = max(0, pi-sp_done)
    close = wall - max(pi, sp_done)
    require((pi, width) == (s["pi"], s["pi_poll_width"]) and close > 0 and
            work == sum(parts[k] for k in PLAIN) == s["work"] and tail == s["tail"] and
            wall == issue + work + tail + close, "joint partition")
    split = age(cmds[1]["setup0"]) if len(cmds) == 2 else wall
    return dict(wall=wall, prep=prep, charged=wall+prep, issue=issue, pi=pi, wire=max(0, pi-issue),
                poll_pi=width, pi_before_first=int(active and pi <= age(cmds[0]["sp1"])),
                pi_slack=sp_done-pi if active else 0, sp_done=sp_done, work=work, tail=tail,
                after_join=close, cmd0=split, cmd1=wall-split,
                work0=age(cmds[0]["sp1"])-issue, work1=sp_done-split if len(cmds)==2 else 0,
                **parts)


def decompose(row):
    age = lambda t: elapsed(t, row["full0"])
    i = row["id"]
    expected = dict(id=i, words=26624, out_bad=0, carrier_bad=0, panel_bad=0,
                    guard_bad=0, act_bad=0, dmem_bad=0, imem_bad=0, ok=1)
    require(row["check"] == expected and len(row["slabs"]) == 15, "failed matrix checks")
    require(len(row["reads"]) == len(hgs.SERIAL), "missing serial read")
    reads = {}
    for item, piece in zip(row["reads"], hgs.SERIAL, strict=True):
        start, lo, hi, prev, done = (age(item[k]) for k in ("wall0", "len0", "len1", "pi_prev", "pi1"))
        require((item["id"], item["piece"]) == (i, piece) and item["first"] & 5 == 1 and
                not item["idle"] & 7 and start < lo < hi <= prev < done and
                (item["pi"], item["pi_poll_width"]) == (done-start, done-prev), "serial endpoints")
        reads[piece] = dict(piece=piece, start=start, stop=done, wall=done-start, width=done-prev)
    pack = panel_price(row)
    slabs = []
    cursor = -1
    for piece in range(10):
        require(reads[piece]["start"] > cursor, "ingress order")
        cursor = reads[piece]["stop"]
    pack_start = age(row["pack0"])
    require(reads[0]["start"] == 0 and cursor < pack_start, "ingress or preparation boundary")
    cursor = age(row["pack1"])
    gaps = 0
    for n, raw in enumerate(row["slabs"]):
        begin = age(raw["wall0"])
        require(begin > cursor, "serial read crossed slab")
        if n:
            gaps += begin - cursor
        slabs.append(slab_price(raw, n, row, pack["prep"] if n == 0 else 0))
        cursor = age(raw["wall1"])
        if n in hgs.AFTER:
            read = reads[hgs.AFTER[n]]
            require(read["start"] > cursor, "premature PI reissue")
            gaps += read["start"] - cursor
            cursor = read["stop"]
    full = age(row["full1"])
    charged = full - pack_start
    wall = charged - pack["prep"]
    require(cursor == full and (full, charged, wall) == (row["full"], row["charged"], row["wall"]),
            "matrix endpoints")
    ingress = sum(reads[k]["wall"] for k in range(10))
    interstitial = sum(reads[k]["wall"] for k in hgs.AFTER.values())
    wide = sum(x["wall"] for x in slabs[:WIDE])
    wide_paid = wide + pack["prep"]
    tail_m = slabs[WIDE]["wall"]
    brackets = wide_paid + tail_m
    totals = {k:sum(s[k] for s in slabs[:WIDE]) for k in
              (*PLAIN, "issue", "pi", "work", "tail", "after_join", "pi_before_first")}
    require(wide == sum(totals[k] for k in ("issue", "work", "tail", "after_join")) and
            brackets == sum(s["charged"] for s in slabs) and gaps > 0 and
            full == pack_start + brackets + interstitial + gaps, "repeated or missing service")
    counts = dict(**pack, **totals, full=full, charged=charged, wall=wall, ingress=ingress,
                  ingress_gaps=pack_start-ingress, interstitial=interstitial, gaps=gaps,
                  wide=wide, wide_paid=wide_paid, tail_m=tail_m, brackets=brackets,
                  tail_sites=sum(s["tail"]>0 for s in slabs))
    return dict(id=i, arm=row["arm"], warmup=row["warmup"], counts=counts, slabs=slabs,
                reads=list(reads.values()))


def comparison(rows, get):
    arms = {a:summarize([get(r) for r in rows if r["arm"] == a]) for a in "cd"}
    pairs = []
    for j in range(0,12,2):
        pair = {r["arm"]:r for r in rows[j:j+2]}
        c, d = pair["c"], pair["d"]
        x, y = get(c), get(d)
        delta = {k:x[k]-y[k] for k in x}
        require(delta["wall"] == sum(delta[k] for k in ("issue","work","tail","after_join"))
                if "cmd0" in x else delta["charged"] == delta["brackets"] + delta["interstitial"] + delta["gaps"],
                "unbalanced paired intervals")
        pairs.append(dict(ids=[c["id"], d["id"]], difference=delta))
    return dict(arms=arms, paired=dict(pairs=pairs, **summarize([v["difference"] for v in pairs])))


def quote(site, arm):
    """Round cumulative endpoints once. An idle bracket has no scheduled wire."""
    m = site["arms"][arm]["median"]
    launch, done = (ceil(m[k]) for k in ("issue","pi")) if site["cut"] else (0,0)
    wall, charged, split = (ceil(m[k]) for k in ("wall","charged","cmd0"))
    require(0 <= launch <= done < wall <= charged and 0 < split <= wall, "invalid HGS quote")
    return dict(launch=launch, wire=done-launch, run=wall-launch, wall=wall,
                prep=charged-wall, charged=charged, cmd0=split, cmd1=wall-split,
                setup=m["setup"], wait=m["wait"], work=m["work"], tail=m["tail"])


def geometry(cuts, n):
    chunk = cuts[GATE_PIECES[n]:GATE_PIECES[n+1]]
    piece = hgs.NEIGHBOR[n]
    base = chunk[0]["dest"]
    return dict(slab=n, piece=piece, cut=cuts[piece] if piece < len(cuts) else None,
                base=base, out=hgs.PLAN["out"]+n*896, bytes=sum(v["bytes"] for v in chunk),
                outputs=192 if n==WIDE else 224, weight_cuts=[x["piece"] for x in chunk])


def score(capture, source=SOURCE):
    result = capture["result"]
    require(capture["status"] == "complete" and capture["phase"] == "done" and
            capture["action"] == "capture" and capture["evidence"] == "physical-capture" and
            capture["readback_verified"] and capture["sram_before"] == capture["sram_after"],
            "incomplete acquisition")
    require(capture["target"] == TARGET and capture["rom_zhash"] == PIN and
            capture["rom_bytes"] == SIZE and result["terminal"] == capture["terminal"] == hgs.END,
            "wrong HGS capture")
    cuts = result["cuts"]
    require(result["boot"] == dict(build="hgs28r1", memory=8388608, schema=1, cases=14) and
            result["plan"] == hgs.PLAN and result["timing_usable"] and result["units"] == "Count" and
            result["mode"] == result["image"]["mode"] == "image_c" and result["image"]["ok"] and
            cuts == [dict(piece=j, original=v[0], cart=v[1], dest=v[2], bytes=v[3])
                     for j,v in enumerate(hgs.CUTS)], "wrong fixture")
    require(len(result["profiles"]) == len(result["cases"]) == 14 and
            result["warmup_ids"] == [0,1] and result["measured_ids"] == list(range(2,14)),
            "wrong population")
    reduced = []
    for i,(profile, row) in enumerate(zip(result["profiles"], result["cases"], strict=True)):
        require(profile["mode"] == "image_c" and profile["ok"] and
                profile["boot"] == profile["restored"] == result["image"]["boot"] and
                profile["data"] == result["image"]["tuned"] == 0xf0028 and
                profile["fast_on"] >> 16 == profile["fast_end"] >> 16 == 0x5b06 and
                profile["fast_off"] >> 16 == 0x5b00 and 0 < row["full"] < profile["window"] < 2**31 and
                row["id"] == profile["id"] == i and row["warmup"] == (i < 2) and
                row["arm"] == hgs.PLAN["arms"][i], "bad profile or case order")
        reduced.append(decompose(row))
    kept = reduced[2:]
    summary = comparison(kept, lambda x:x["counts"])
    sites = [dict(**geometry(cuts,n), **comparison(kept, lambda x:x["slabs"][n])) for n in range(15)]
    rates = [{arm:quote(site,arm) for arm in "cd"} for site in sites]
    metrics = dict(hz=HZ, cases=14, retained=12, pairs=6, checked_words=14*26624,
                   pi_bytes=hgs.PLAN["bytes"], ingress_bytes=sum(x["bytes"] for x in cuts[:10]),
                   interstitial_bytes=sum(cuts[p]["bytes"] for p in hgs.AFTER.values()),
                   active_bytes=sum(s["cut"]["bytes"] for s in sites if s["cut"]),
                   active=13*12, tail_sites=sum(r["counts"]["tail_sites"] for r in kept),
                   pi_clear_first=sum(r["counts"]["pi_before_first"] for r in kept))
    for k in CLOCKS:
        for arm in "cd":
            metrics[arm+"_"+k] = summary["arms"][arm]["median"][k]
        metrics["cd_"+k] = summary["paired"]["median"][k]
    for k in ("full","charged","brackets","wide_paid","wide","tail_m"):
        for kind in ("min","max"):
            metrics["cd_"+k+"_"+kind] = summary["paired"][kind][k]
        metrics["cd_"+k+"_wins"] = sum(p["difference"][k] > 0 for p in summary["paired"]["pairs"])
    for a in "cd":
        metrics[a+"_quoted_wide_paid"] = sum(rate[a]["charged"] for rate in rates[:WIDE])
        metrics[a+"_quoted_brackets"] = sum(rate[a]["charged"] for rate in rates)
    for n,site in enumerate(sites):
        for a in "cd":
            metrics[f"slab_{n}_{a}_wall"] = site["arms"][a]["median"]["wall"]
        metrics[f"slab_{n}_cd_wall"] = site["paired"]["median"]["wall"]
    return dict(evidence="MEASURED-PHYS", units="Count", hz=HZ, source=source, target=TARGET,
                rom_zhash=PIN, terminal=hgs.END, revision=capture["revision"], firmware=capture["firmware"],
                plan=hgs.PLAN, cuts=cuts, sites=sites, rates=rates, decomposition=reduced,
                sign="Adjacent c minus d. Positive saves time for d. IDs are [c,d].",
                scope="wide_paid includes pack0 through slab 0 return and 13 joint walls. "
                      "brackets adds the M tail. Neither includes standalone reads or gaps.",
                metrics=metrics, **summary)


def main():
    report = score(json.load(sys.stdin))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/"score.json").write_text(json.dumps(report, indent=2)+"\n")
    print({k:report["paired"]["median"][k] for k in
           ("full","charged","brackets","wide_paid","wide","tail_m","interstitial")})


if __name__ == "__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.157
