"""Price HCG from an accepted physical capture on stdin.

Three pairs of four-row groups cover a slab. The PI launch coordinates differ
between arms; only a matching pair or an entire slab has equal output work.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from . import haidass_gate_sweep_price as sweep
from .haidass_pair_active_price import command
from .haidass_qkv_reuse import HZ, elapsed, require
from .haidass_row_pair_price import summarize

sys.path[:0] = sweep.SUPPORT
try:
    import haidass_consecutive_gate_log as hcg
finally:
    del sys.path[:len(sweep.SUPPORT)]


PIN = "932897a46683a8c7c0fa9fc8cf9d9db416228d64eb0dfb4598e864426b45770b"
SOURCE = "mac.local:/Volumes/NVM/T64-build/haidass-consecutive-gate-hw-20261228/capture.json"
TARGET = "haidass-consecutive-gate"
OUTPUT = sweep.OUTPUT.parent / "consecutive/physical"
PARTS = ("setup", "pre_submit", "submit", "wait")
SECOND = (11, 16, 20, 22, 25)


def check_capture(capture):
    x = capture["result"]
    require(capture["status"] == "complete" and capture["phase"] == "done"
            and capture["action"] == "capture" and capture["evidence"] == "physical-capture"
            and capture["readback_verified"] and capture["sram_before"] == capture["sram_after"],
            "incomplete acquisition")
    require(capture["target"] == TARGET and capture["rom_zhash"] == PIN and capture["rom_bytes"] == 2572288
            and x["terminal"] == capture["terminal"] == hcg.END and x["units"] == "Count"
            and x["timing_usable"] and x["mode"] == x["image"]["mode"] == "image_c"
            and x["image"]["ok"] == 1 and x["image"]["boot"] == 0x03071240
            and x["image"]["fast_raw"] >> 16 == 0x5b00 and x["image"]["trace_raw"] >> 16 == 0x0800,
            "wrong HCG capture")
    require(x["boot"] == dict(build="hcg28r1", memory=8388608, schema=1, cases=14) and x["plan"] == hcg.PLAN
            and x["rows"] == [dict(i=i, base=v, panel=4981872+((i-1) % 6)*13312, paired=4981872+(i//2)*8448)
                              for i,v in enumerate(hcg.BASES)]
            and x["cuts"] == [dict(piece=i, original=v[0], cart=v[1], dest=v[2], bytes=v[3])
                              for i,v in enumerate(hcg.CUTS)], "wrong HCG layout")
    require(x["warmup_ids"] == [0, 1] and x["measured_ids"] == list(range(2, 14))
            and len(x["profiles"]) == len(x["cases"]) == 14, "wrong HCG population")
    for i,(p,row) in enumerate(zip(x["profiles"], x["cases"], strict=True)):
        require(p["mode"] == "image_c" and p["ok"] == 1 and p["boot"] == p["restored"] == x["image"]["boot"]
                and p["data"] == x["image"]["tuned"] == 0xf0028 and p["fast_off"] >> 16 == 0x5b00
                and p["fast_on"] >> 16 == p["fast_end"] >> 16 == 0x5b06 and 0 < row["full"] < p["window"] < 2**31
                and p["id"] == row["id"] == i and row["arm"] == hcg.PLAN["arms"][i] and row["warmup"] == (i < 2)
                and (not i or elapsed(row["full0"], x["cases"][i-1]["full1"]) > 0), "wrong HCG case or profile")
    return x


def preparation(pack, prep, case, i, origin, cursor, setup):
    a, b = (elapsed(pack[k], origin) for k in ("pack0", "pack1"))
    require((pack["id"], pack["i"]) == (case, i) and cursor < a < b < setup and pack["reformat"] == b-a,
            "bad packing interval")
    parts = dict.fromkeys(PARTS, 0)
    if prep is not None:
        require((prep["id"], prep["slab"], prep["i"], prep["imem"]) == (case, 15, i, 840)
                and a < elapsed(prep["setup0"], origin) < elapsed(prep["end"], origin) < b, "wrong prep")
        parts = command(prep, origin)
    cpu = 0 if prep is not None else b-a
    return a, dict(prep=setup-a, reformat=b-a, pack_exit=setup-b, pack_cpu=cpu,
                   pack_edges=b-a-cpu-sum(parts[k] for k in PARTS), **{"pack_"+k:parts[k] for k in PARTS})


def reconcile(x):
    """The PI poll interval is nested. Only a late terminal poll extends the wall."""
    require(x["work"] == sum(x[k] for k in PARTS)
            and x["wall"] == x["issue"] + x["work"] + x["tail"] + x["after_join"] + x["handoff"]
            and x["brackets"] == x["wall"] + x["prep"] and x["charged"] == x["brackets"] + x["bridge"]
            and x["prep"] == x["reformat"] + x["pack_exit"]
            and x["reformat"] == x["pack_cpu"] + x["pack_edges"] + sum(x["pack_"+k] for k in PARTS),
            "unbalanced HCG partition")
    return dict(x)


def combine(intervals):
    total = Counter()
    for s in intervals:
        total.update(s)
    return reconcile(total)


def five_reads(row):
    """The five secondary wide launches use distinct slabs. Keep their pairs matched by row."""
    subset = [v for v in row["pi"] if v["piece"] in SECOND]
    slabs = [v["slab"] for v in subset]
    require(slabs == [1,5,8,9,11], "wrong secondary reads")
    return dict(pi=sum(v["pi"] for v in subset), tail=sum(v["tail"] for v in subset),
                issue=sum(v["issue"] for v in subset), min_slack=min(v["slack"] for v in subset),
                slab_charged=sum(row["slabs"][n]["charged"] for n in slabs),
                middle_charged=sum(row["pairs"][3*n+1]["charged"] for n in slabs),
                final_charged=sum(row["pairs"][3*n+2]["charged"] for n in slabs))


def decompose(row):
    case, origin, dual = row["id"], row["full0"], row["arm"] == "d"
    require(row["check"] == dict(id=case, words=79872, out_bad=0, carrier_bad=0, panel_bad=0, guard_bad=0,
                                 act_bad=0, dmem_bad=0, imem_bad=0, ok=1), "failed matrix checks")
    require([len(row[k]) for k in ("reads","packs","prep","pi","cmds")] ==
            ([10,3,3,19,48] if dual else [10,6,0,19,90]), "wrong operation count")

    def at(t):
        return elapsed(t, origin)

    cursor, ingress = -1, 0
    for piece, r in enumerate(row["reads"]):
        start, lo, hi, prev, done = [at(r[k]) for k in ("wall0", "len0", "len1", "pi_prev", "pi1")]
        require((r["id"], r["piece"]) == (case, piece) and cursor < start < lo < hi <= prev < done
                and r["first"] & 5 == 1 and not r["idle"] & 7
                and (r["pi"], r["pi_poll_width"]) == (done-start, done-prev), "bad ingress")
        ingress += done-start
        cursor = done
    start = at(row["start"])
    require(row["reads"][0]["wall0"] == origin and cursor < start == at(row["packs"][0]["pack0"]), "wrong start")
    cursor = start
    commands, pi, pairs, slabs = [], [], [], []
    for n in range(15):
        step = 2 if dual and n < 14 else 1
        imem = 1856 if n == 14 else 2320 if dual else 1816
        slab = Counter()
        for base in (0, 2, 4):
            pair = Counter()
            for i in range(base, base+2, step):
                cmd = row["cmds"][len(commands)]
                require((cmd["id"],cmd["slab"],cmd["i"],cmd["imem"]) == (case,n,i,imem), "wrong command")
                parts = command(cmd, origin)
                setup, sp, end = [at(cmd[k]) for k in ("setup0", "sp1", "end")]
                begin = setup
                piece = hcg.piece_at(n, i, step)
                issue = tail = duration = 0
                if piece is not None:
                    r = row["pi"][len(pi)]
                    require(r == hcg.observation(r, cmd, piece, cursor, at), "wrong PI reduction")
                    begin = at(r["wall0"])
                    issue, tail, duration = setup-begin, r["tail"], r["pi"]
                    pi.append(dict(piece=piece, slab=n, i=i, issue=issue, pi=duration, tail=tail,
                                   slack=sp-at(r["pi1"]), width=r["pi_poll_width"],
                                   setup_clear=int(r["at_sp"] & 7 == 0), cmd_wall=end-begin,
                                   work=sp-setup, after_join=end-max(sp, at(r["pi1"]))))
                elif n == 0:
                    index = i//step
                    begin, pack = preparation(row["packs"][index], row["prep"][index] if dual else None,
                                              case, i, origin, cursor if i else start-1, setup)
                    pair.update(pack)
                gap = begin-cursor
                require(gap == 0 if not commands else gap > 0, "overlapping HCG commands")
                work, after = sp-setup, end-sp-tail
                require(after > 0 and work == sum(parts[k] for k in PARTS), "bad joint interval")
                pair.update(parts)
                pair.update(work=work, issue=issue, tail=tail, pi=duration, after_join=after,
                            bridge=gap if i == base else 0, handoff=gap if i != base else 0,
                            wall=end-setup+issue+(gap if i != base else 0), charged=end-cursor)
                commands.append(dict(slab=n, i=i, piece=piece, gap=gap, issue=issue, work=work, tail=tail,
                                     after_join=after, wall=end-setup+issue, **parts))
                cursor = end
            pair["brackets"] = pair["charged"]-pair["bridge"]
            pairs.append(reconcile(pair))
            slab.update(pair)
        slabs.append(reconcile(slab))
        if n == 13:
            require(at(row["wide1"]) == cursor, "wrong wide endpoint")
    counts = combine(slabs)
    counts.update(ingress=ingress, ingress_gaps=start-ingress, full=cursor, wide=at(row["wide1"])-start,
                  tail_m=slabs[14]["charged"], wide_paid=sum(s["brackets"] for s in slabs[:14]),
                  gaps=counts["bridge"]+counts["handoff"]+counts["pack_exit"],
                  tail_sites=sum(t["tail"] > 0 for t in pi), setup_clear=sum(t["setup_clear"] for t in pi))
    require(all(row[k] == counts[k] for k in ("reformat", "charged", "wide", "full"))
            and cursor == at(row["full1"]) == start+counts["charged"]
            and counts["wide"]+counts["tail_m"] == counts["charged"]
            and [t["piece"] for t in pi] == list(range(10,29)), "wrong case endpoints")
    return dict(id=case, arm=row["arm"], warmup=row["warmup"], counts=counts, slabs=slabs,
                pairs=pairs, pi=pi, commands=commands)


def compare(rows, get):
    arms = {a:summarize([get(r) for r in rows if r["arm"] == a]) for a in "cd"}
    pairs = []
    for j in range(0, len(rows), 2):
        both = {r["arm"]:r for r in rows[j:j+2]}
        c, d = both["c"], both["d"]
        x, y = get(c), get(d)
        require(x.keys() == y.keys(), "different comparison keys")
        delta = {k:x[k]-y[k] for k in x}
        if "brackets" in delta:
            reconcile(Counter(delta))
        pairs.append(dict(ids=[c["id"], d["id"]], difference=delta))
    return dict(arms=arms, paired=dict(pairs=pairs, **summarize([p["difference"] for p in pairs])))


def model_comparison(summary, layout, hgs):
    """Compare the observed interval with the previously frozen job 98 prices."""
    base = layout["c"]["charged"]
    require(layout["groups"] == 6 and layout["c"]["elapsed"]-base == 1689 and
            sum(v["end"]-v["start"] for v in layout["c"]["excluded"]) == 1689, "wrong SD exclusions")
    paid = summary["paired"]["median"]["charged"]
    predictions = {}
    for name, x in layout["projection"].items():
        require(x["count"]+x["saved"] == base, "inconsistent prediction")
        predictions[name] = dict(**x, residual=paid-x["saved"])
    require(hgs["evidence"] == "MEASURED-PHYS" and hgs["hz"] == HZ and hgs["rom_zhash"] == sweep.PIN
            and hgs["terminal"] == sweep.hgs.END and len(hgs["rates"]) == 15, "wrong isolated HGS")
    isolated = {a:sum(r[a]["charged"] for r in hgs["rates"][:14]) for a in "cd"}
    # The old standalone reads become joint launches. Triple only the isolated
    # wide bracket as a diagnostic, never the old ingress or serial read wall.
    transferred = 3*(isolated["c"]-isolated["d"])
    five = {a:summarize([dict(pi=sum(v["wall"] for v in row["reads"] if v["piece"] in SECOND))
                         for row in hgs["decomposition"] if row["arm"] == a and not row["warmup"]])
            for a in "cd"}
    return dict(c=base, omitted_sd=1689, prediction=predictions, isolated_wide=isolated,
                projected_drain=predictions["pair_drain"]["count"]-predictions["pair_mid"]["count"],
                isolated_five_serial=five,
                isolated_three_pair_gain=transferred,
                wide_residual=summary["paired"]["median"]["wide_paid"]-transferred,
                scope="Job 98 comparison only. The six HGS standalone reads now issue inside HCG. "
                      "Every HCG launch and any exposed tail are already paid.")


def score(capture, source=SOURCE, *, layout=None, hgs=None):
    x = check_capture(capture)
    reduced = [decompose(r) for r in x["cases"]]
    kept = reduced[2:]
    summary = compare(kept, lambda r:r["counts"])
    paired = summary["paired"]
    warmup = compare(reduced[:2], lambda r:r["counts"])
    sites = [dict(slab=n, group=2*g, **compare(kept, lambda r:r["pairs"][3*n+g]))
             for n in range(15) for g in range(3)]
    slabs = [dict(slab=n, **compare(kept, lambda r:r["slabs"][n])) for n in range(15)]
    groups = [dict(group=2*g, **compare(kept, lambda r:combine(r["pairs"][g:42:3]))) for g in range(3)]
    disputed = compare(kept, five_reads)
    pi_sites = []
    for j, cut in enumerate(x["cuts"][10:]):
        slab = kept[0]["pi"][j]["slab"]
        # The launch itself covers different row counts. Compare full six-group
        # slabs for an equal-work delta; shared slabs cannot be summed twice.
        def read_site(row):
            data = row["pi"][j]
            return dict(data, slab_charged=row["slabs"][slab]["charged"],
                        middle_charged=row["pairs"][slab*3+1]["charged"],
                        final_charged=row["pairs"][slab*3+2]["charged"])
        pi_sites.append(dict(cut=cut, slab=slab, **compare(kept, read_site)))
    metrics = dict(hz=HZ, cases=14, retained=12, pairs=6, checked_words=14*79872,
                   pi_bytes=hcg.PLAN["bytes"], ingress_bytes=sum(c["bytes"] for c in x["cuts"][:10]),
                   active_bytes=sum(c["bytes"] for c in x["cuts"][10:]), active=12*19,
                   tail_sites=sum(r["counts"]["tail_sites"] for r in kept),
                   setup_clear=sum(r["counts"]["setup_clear"] for r in kept),
                   second_bytes=sum(x["cuts"][p]["bytes"] for p in SECOND),
                   min_slack=min(v["slack"] for r in kept for v in r["pi"]),
                   min_poll=min(v["width"] for r in kept for v in r["pi"]),
                   max_poll=max(v["width"] for r in kept for v in r["pi"]),
                   warmup_cd_charged=warmup["paired"]["median"]["charged"],
                   wide_pair_wins=sum(p["difference"]["charged"] > 0 for site in sites[:42]
                                      for p in site["paired"]["pairs"]))
    for k,v in paired["median"].items():
        metrics["cd_"+k] = v
        for a in "cd":
            metrics[a+"_"+k] = summary["arms"][a]["median"][k]
    for k in ("charged", "full", "wide", "wide_paid", "tail_m", "wall", "brackets"):
        metrics["cd_"+k+"_wins"] = sum(p["difference"][k] > 0 for p in paired["pairs"])
        for stat in ("min", "max"):
            metrics["cd_"+k+"_"+stat] = paired[stat][k]
    for piece in SECOND:
        site = pi_sites[piece-10]
        metrics[f"cd_piece_{piece}_slab"] = site["paired"]["median"]["slab_charged"]
        metrics[f"cd_piece_{piece}_final"] = site["paired"]["median"]["final_charged"]
    for a in "cd":
        metrics[a+"_second_pi"] = disputed["arms"][a]["median"]["pi"]
        metrics[a+"_second_tail"] = disputed["arms"][a]["median"]["tail"]
    # The six adjacent comparisons form three mirrored c,d,d,c blocks.
    paired["blocks"] = []
    for left,right in zip(paired["pairs"][::2], paired["pairs"][1::2], strict=True):
        before, after = left["difference"], right["difference"]
        paired["blocks"].append(dict(ids=left["ids"]+right["ids"][::-1],
                                     difference={k:(before[k]+after[k])/2 for k in before}))
    for p in paired["pairs"]:
        p["deviation"] = p["difference"]["charged"] - paired["median"]["charged"]
    extreme = max(paired["pairs"], key=lambda p: abs(p["deviation"]))
    metrics.update(max_abs_deviation=abs(extreme["deviation"]),
                   cd_charged_ms=metrics["cd_charged"]*1000/HZ,
                   cd_first_median=summarize([q["difference"] for q in paired["pairs"][::2]])["median"]["charged"],
                   dc_first_median=summarize([q["difference"] for q in paired["pairs"][1::2]])["median"]["charged"])
    report = dict(evidence="MEASURED-PHYS", units="Count", hz=HZ, source=source, target=TARGET,
                  rom_zhash=PIN, terminal=hcg.END, revision=capture["revision"], firmware=capture["firmware"],
                  plan=x["plan"], rows=x["rows"], cuts=x["cuts"], decomposition=reduced, warmup=warmup,
                  sites=sites, slabs=slabs, groups=groups, pi_sites=pi_sites, disputed=disputed,
                  extreme=extreme, metrics=metrics, **summary,
                  sign="Adjacent c minus d. Positive saves time on d. IDs in [c,d] order.",
                  scope="First pack through M return. A pair includes its internal handoff. Each bridge precedes "
                        "the pair. Charged = wall + prep + bridge. PI poll intervals overlap work.")
    if layout is not None or hgs is not None:
        report["comparison"] = model_comparison(summary, layout, hgs)
    return report


def main():
    layout = json.loads((OUTPUT.parent/"guest/layout.json").read_text())
    hgs = json.loads((sweep.OUTPUT/"score.json").read_text())
    report = score(json.load(sys.stdin), layout=layout, hgs=hgs)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/"score.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")
    print({k:report["paired"]["median"][k] for k in ("full","charged","wide","tail_m","wall","prep","tail")})


if __name__ == "__main__":
    main()

# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.177
