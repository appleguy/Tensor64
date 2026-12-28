"""Bind Sim's native b01 expert trace to the Image C joint pin fixture.

This is a conditional service replay, not a replacement controller simulator.
Keep the source, fragment order, consumer work, posting order and byte fences.
Only status read results can release transfers. Recompute idle polling while
blocked, with a fixed-cadence control that retains even redundant samples.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess

from ..v6_consumer_pack import StagedCut, bind_staging, offsets, warm
from ..v6_packed_experts import v6c_transfers


def ticks(count):
    """46.875 MHz Count on a 100 MHz clock, rounded at endpoints."""
    return (32*count+7)//15


def check(ok, description):
    if not ok:
        raise ValueError(description)


@dataclass(frozen=True)
class Layer:
    number: int
    cursor: int
    bundle: int
    counts: int
    period: tuple
    descriptors: tuple
    fragments: tuple
    actions: tuple
    reference: tuple
    early: int = 0
    early_period: int = 0

    def render(self):
        header = (self.cursor & 63, len(self.descriptors), len(self.fragments),
                  len(self.actions), self.bundle, *self.period)
        rows = (header, *self.descriptors, *self.fragments, *self.actions)
        return "".join(" ".join(map(str, row))+"\n" for row in rows)


def carry_brackets(x, carried, preparation):
    """Recover the launch and final join cost around independent host work."""
    at, end = x["issue"], x["joined"]
    if x.get("overlap") == "activation":
        lo, hi = x["activation"]
        wire, finish = x["wire"]
        check(x["band"] % 28 == 16 and x["part"] == 0 and x["size"] in (18944,26880)
              and x["issue_span"] == [at,lo] and x["join_span"] == [max(hi,finish),end]
              and (x["rank"],lo,hi) in preparation and at <= wire <= lo < hi <= end
              and wire < finish == x["finish"] <= end, "invalid activation brackets")
        return ticks(wire)-ticks(at),ticks(end)-ticks(max(hi,finish))
    if "probe" in x or x.get("overlap") == "row_low":
        wire, finish = x["wire"]
        start, work = x["issue_span"]
        join, stop = x["join_span"]
        check(start == at <= wire <= work < join < stop == end and
              wire < finish == x["finish"] <= join, "invalid row carry brackets")
        if "probe" in x:
            sample, read = x["probe"]
            check(x["overlap"] == "high" and x["part"] == 1 and
                  work < sample < read <= join and x["probe_idle"] == (finish <= sample)
                  and (not x["probe_idle"] or read == join), "invalid row probe")
        else:
            check(x["part"] == 0, "wrong row suffix")
        return ticks(wire)-ticks(at),ticks(end)-ticks(join)
    _, size, lead_to_len, lead, work = carried[at]
    check(size == x["size"] and x["wire"] == [at+lead_to_len,x["finish"]], "wrong carry")
    before = ticks(x["wire"][0])-ticks(at)
    after = ticks(end)-ticks(max(x["finish"],at+lead+work))
    check(after >= 0, "negative join cost")
    return before,after


def bind(layer, number, *, release_mode="logical", fallback_period=None):
    cursor = layer["first_demand"]
    pi, jobs, posts = (layer[k] for k in ("pi", "demand_jobs", "publications"))
    bundle = sum(p["size"] for p in pi if not p["rank"])
    down, = [d for d in (288, 420) if offsets(d)[-1] == bundle]
    owners = tuple(map(tuple, layer["prefix_owners"]))
    bound = bind_staging(owners, release_mode, tuple(layer.get("short_ranks", ())))
    ends = bound.ends if isinstance(bound, StagedCut) else tuple(warm(111)[len(h)] for h in owners)
    placement, plan = v6c_transfers(down, owners, release=bound)
    check(tuple(layer["depths"]) == tuple(map(len, owners)), "wrong prefix owners")
    source = [min(p["file_byte_offset"] for p in pi if p["rank"] == r) for r in range(4)]
    check(not any(b % 512 for b in source), "misaligned expert")
    descriptors, fragments, events = [], [], []
    for i, (post, release) in enumerate(zip(posts, placement.releases, strict=True)):
        lo, hi = post["tail_before"]-cursor, post["tail_after"]-cursor
        check((lo, hi-lo) == (plan.starts[release.rank]+release.first, release.jobs)
              and lo == len(descriptors) and post["head"]-cursor >= release.head
              and [list(f) for f in release.fence] == post["release"]["fence"]
              and release.head == post["release"]["head"], "wrong TAIL or byte fence")
        for j, claim in enumerate(release.claims, lo):
            w = jobs[j]
            check((w["rank"], w["cart"], w["sectors"]*512, w["file_sector"]*512,
                   w["head"], w["published"]) == (release.rank, claim.address, claim.size,
                   source[release.rank]+claim.offset, cursor+j+1, post["published"]), "wrong job")
            # Equivalent card delay from the donor-based DAT bracket. Do not
            # import its completion, stop, visibility or arbitration time.
            a, b = w["service"]
            price = round(((b-a)*1000/46.875 - 22030 - (w["sectors"]-1)*20940)/20)
            check(0 < price <= 100000 and 2 <= w["sectors"] <= 256, "bad effective price")
            descriptors.append((claim.address, w["sectors"], w["file_sector"], price))
        gates = tuple(dict(release.fence).get(r, 0) for r in range(4))
        events.append((post["issue"], post["published"], 0, lo, release.head, hi-lo, 0, gates))
    check(len(descriptors) == len(jobs) == plan.starts[-1], "incomplete SD trace")
    carried = {x["start"]: x["args"] for x in layer["events"] if x["kind"] == "carry"}
    preparation = {(x["rank"],x["start"],x["end"]) for x in layer.get("prep",())
                   if x["kind"]=="down_activation"}
    no_fence = (0,)*4
    holes = [{} for _ in range(4)]
    ack = [0]*4
    for i, x in enumerate(pi):
        r, at, end = x["rank"], x["issue"], x["joined"]
        need, parts = plan.rows[x["band"]]
        a, length, dest, off = parts[x["part"]]
        prefix = int(off < ends[r]*512)
        check(x["cart_owner"] == ("prefix" if prefix else "scratch"), "wrong SDRAM owner")
        check((x["cart"], x["size"], x["dest"], x["file_byte_offset"], x["required_head"]) ==
              (a, length, dest, source[r]+off, cursor+need) and x["band"]//28 == r and
              a%131072+length <= 131072 and x["head"] >= x["required_head"], "wrong PI claim")
        check(off >= ack[r] and off not in holes[r], "reused expert byte")
        holes[r][off] = off+length
        while ack[r] in holes[r]:
            ack[r] = holes[r].pop(ack[r])
        check(ack[r] == x["ack"], "incorrect contiguous ACK")
        fragments.append((a, length, need, x["file_byte_offset"], r, off, x["ack"], prefix))
        before = after = 0
        if x["wire"] is not None:
            before,after = carry_brackets(x,carried,preparation)
        events.append((at, end, 3, i, need, before, after, no_fence))
    check(ack == [bundle]*4 and not any(holes), "layer incomplete")
    samples = layer["head_reads"]
    waits = {g["first_read"]:g for g in layer["wait_groups"]}
    i = 0
    widths, gaps = set(), set()
    while i < len(samples):
        x = samples[i]
        if i in waits:
            g = waits[i]
            stop = g["stop_read"]
            check(i < stop and samples[stop-1]["head"] >= cursor+g["need"] and
                  all(a["head"] < cursor+g["need"] for a in samples[i:stop-1]), "bad wait")
            widths.update(a["end"]-a["start"] for a in samples[i:stop])
            gaps.update(samples[k]["start"]-samples[k-1]["end"] for k in range(i+1, stop))
            events.append((x["start"], samples[stop-1]["end"], 2, i, g["need"], stop-i, 0, no_fence))
            i = stop
        else:
            events.append((x["start"], x["end"], 1, i, 0, 0, 0, no_fence))
            i += 1
    if gaps:
        width, = widths
        gap, = gaps
        # Round the full measured cadence once. A partial tick can shift a decision.
        period = ticks(width), ticks(width+gap)-ticks(width)
    else:
        # The prepared calendar can have no idle group, or only singleton
        # samples. Only a new hardware stall would require a second poll.
        check(fallback_period is not None and min(fallback_period)>0 and
              all(ticks(w)==fallback_period[0] for w in widths), "missing paired poll period")
        period = fallback_period
    compute = [(e["start"], e["end"]) for e in layer["events"]
               if e["kind"] in ("consume", "gate")]
    # Activation and IMEM prep are independent guest work, even when
    # the next pending HEAD becomes visible before its idle group.
    compute.extend((x["start"],x["end"]) for x in layer.get("prep",()))
    actions, reference = [], []
    prior = 0
    for start, end, kind, item, need, p, q, gates in sorted(events):
        check(start >= prior and end > start, "overlap in guest's ordered bus operations")
        span = period[0] if kind == 2 else ticks(end)-ticks(start)
        if kind == 2:
            # The gap can include a standalone gate and its incoming host
            # transition. Only the last transition into idle is optional.
            through = max((hi for lo, hi in compute if prior <= lo < hi <= start),
                          default=prior)
            q = ticks(through)-ticks(prior)
        if kind == 0:
            for r, gate in enumerate(gates):
                joined = max((x["ack"] for x in pi if x["rank"] == r and x["joined"] <= start),
                             default=0)
                check(joined >= gate, "source released space before ACK")
        actions.append((kind, item, ticks(start)-ticks(prior), span, need, p, q, *gates))
        prior = end
        reference.append((ticks(start), ticks(end)))
    return Layer(number, cursor, bundle, layer["count"], period, tuple(descriptors),
                 tuple(fragments), tuple(actions), tuple(reference))


def layers(trace, bank):
    check(trace["id"] == "b01" and trace["step"] == 1 and trace["tick"] == "Count"
          and trace["schema"] == "broad64-expert-native-trace-v1", "unexpected input")
    return [bind(layer, i) for i, layer in enumerate(trace["results"]["stable213/resident1/"+bank])]

MODES = {"fixed": (0, 0, 1), "off": (0, 0, 0), "free": (4, 0, 0),
         "half": (4, 50, 0), "paid": (4, 100, 0)}


def stem(bank, layer, mode):
    return f"{bank}_{layer.number:02}_{mode}"


def run_layer(build, bank, layer, mode, break_after=None, *, demand_only=False, fault=None, capture=None):
    inject = []
    if capture is not None:
        check(capture in (0,11) and bank.startswith(f"trace{capture}_") and fault is None
              and mode=="off", "invalid trace control")
        inject=[f"+RAM_TRACE={capture}"]
    if fault is not None:
        job, sector, kind = fault
        check(bank.startswith("repair_") and mode=="off" and break_after is None and not demand_only
              and 0<=job<len(layer.descriptors)<44 and 0<=sector<layer.descriptors[job][1]
              and kind in (0,1,2) and (not sector or kind!=1), "invalid card fault")
        inject = [f"+FAIL_JOB={job}",f"+FAIL_SECTOR={sector}",f"+FAIL_KIND={kind}"]
    if demand_only:
        check(bank.startswith("demand_only_") and layer.early and MODES[mode][0] == 4 and
              break_after is None, "invalid demand-only hint control")
    name = stem(bank, layer, mode)
    path = build/(name+".layer")
    if not path.exists():
        with path.open("x") as f:
            f.write(layer.render())
    elif path.read_text() != layer.render():
        raise ValueError("different input to existing layer")
    follow, pct, fixed = MODES[mode]
    line = shlex.join(["./Vtb_chip", "+DIGEST=/dev/null", "+LIMIT=125000000",
                       "+LD="+path.name, f"+FOLLOW={follow}", f"+RETAIN_PCT={pct}"]
                      + inject + (["+FIXED"] if fixed else [])
                      + (["+DEMAND_ONLY"] if demand_only else [])
                      + ([f"+EARLY={layer.early}"] if layer.early else [])
                      + ([f"+EARLY_PERIOD={layer.early_period}"] if layer.early_period else [])
                      + ([f"+BREAK_AFTER={break_after}"] if break_after is not None else []))
    log = name+".log"
    cmd = (f"ulimit -c 0; set -C; if test ! -f {log}; then {line} >{log} 2>&1 || exit 1; fi; "
           f"awk '/^LEDGER_OK$/ {{ok++}} /^LEND,/ {{done++}} "
           f"END {{exit !(done==1 && ok==1)}}' {log}")
    result = subprocess.run(["fleet-ssh", "-C", str(build), "mac.local", cmd])
    print(name, "finished" if not result.returncode else "invalid native log", flush=True)
    return result.returncode == 0


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bank", choices=("single", "dual-q4"), default="single")
    parser.add_argument("--layers", type=int, nargs="+", choices=range(12), default=list(range(12)))
    parser.add_argument("--modes", choices=MODES.keys(), nargs="+", default=list(MODES))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--match", type=Path, help="compare reduced records with this control events.json")
    parser.add_argument("--prior", type=Path, help="compare with legacy wait-group events.json")
    args = parser.parse_args()
    layers_all = layers(json.loads(args.trace.read_text()), args.bank)
    studies = [(args.build.resolve(), args.bank, layers_all[i], mode)
               for i in args.layers for mode in args.modes]
    if args.run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            done = list(pool.map(lambda item: run_layer(*item), studies))
        check(all(done), "failed layer")
        return
    from .ledger_score import score
    raw, summary = score(studies)
    if args.prior:
        from .ledger_score import compare_prior
        compare_prior(raw, summary, json.loads(args.prior.read_text()))
    if args.match:
        reference = json.loads(args.match.read_text())["observed"]
        for name, observed in raw["observed"].items():
            check(observed == reference[name], f"changed pin record for {name}")
        summary["metrics"]["matched"] = len(raw["observed"])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("events", raw), ("summary", summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value, f, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
