"""Export the b01 prediction-zero calendar from archived signed-strip prices.

Run python -m codesign.event_sim.v6_first_readout_trace INTEGRATED.
Add --paid-calendar CALENDAR for the separately measured SD charge and stripe32 V.
All local timestamps are Count from readout entry. The unexpanded prompt
already paid for residency. This is an interval export, never a new credit.
"""
from argparse import ArgumentParser
from math import ceil
from pathlib import Path

from . import v6_discovery, v6_readout_fill as fill, v6_signed_readout as signed
from . import v6_value_layout as layout
from .v6_resource_score import MS, read
from .v6_resource_trace import validate
from .v6_schedule import Service


LANES = ["consumer", "cpu", "host_fixed", "pi", "pi_owner", "prep", "rsp", "sd", "sd_window"]
POLICY = "ringvalue611+row32.lookup__"
NOTE = ("Prediction zero, b01. Modeled Count with physical donors. Consumer combines CPU, "
        "RSP and SP DMA. Host residuals have no finer classification. Opening join is exposed. "
        "Interior PI ends are estimates inside concurrent work. PI ownership ends at join. "
        "Checks are placed at the first publication boundary. SD windows include startup and "
        "gaps. Individual DAT edges and partial HEAD observations are unknown. Only the full "
        "list poll return confirms release. Ownership passes to decode at readout exit. "
        "The PI, PI owner and SD window spans overlay the wall, which includes one CPU wait. "
        "Blank lanes do not establish idle time.")
PAID_NOTE = (" V6HD case 7 minus 6 supplies the full charge even for a short last list. "
             "Stage, post and entry are placed at a joined PI boundary. The unlocated paired "
             "wall change is drawn once before exit through HEAD. Poll midpoint is modeled. "
             "Gap-inclusive SD service and PI intersections are illustrative, with no extra debit.")


def group_tariff(panel):
    """Use one real paired wall and its matching boundaries, without summing marginal medians."""
    fee, _ = layout.group_costs(panel)
    active, control = panel["cases"][7], panel["cases"][6]
    sd = active["sd"]
    parts = dict(stage=active["stage"], post=active["post"], enter=active["enter"],
                 contention=active["total"]-control["total"], exit_to_poll=active["first"],
                 poll=active["poll"])
    if ((active["id"], active["arm"], control["id"], control["arm"]) != (7, "s", 6, "c")
            or not sd["first_complete"] or sd["polls"] != 1 or sd["first_head"] != 8
            or active["exit"] != parts["exit_to_poll"] + parts["poll"]
            or min(parts.values()) <= 0 or sum(parts.values()) != fee):
        raise ValueError("pair 7/6 does not reproduce the paid full-list clock")
    return dict(parts=parts, total=fee, ids=[7, 6], rom_zhash=panel["rom_zhash"],
                excluded_stage_to_post=(sd["post_lo"]-sd["stage_hi"]) % (1 << 32))


def _open(spans, g, now, service, parts):
    if parts:
        g["stage_start"] = now
        spans.append([now, now+parts["stage"], ["cpu"], "Stage 128-byte SD list"])
        now += parts["stage"]
        shift = now + parts["post"] - g["posted"]
        for key in ("posted", "end", "visible"):
            g[key] += shift
        g["enter_end"] = g["posted"]+parts["enter"]
    elif now + service.post[0] != g["posted"]:
        raise ValueError("shifted list publication")
    g["publish_start"] = now
    spans.append([now, g["posted"], ["cpu"], f"Publish SD list · TAIL {g['full_head']}"])
    if parts:
        spans.append([g["posted"], g["enter_end"], ["cpu"], "Enter signed strip work"])
        return g["enter_end"]
    return g["posted"]


def _close(spans, g, now, service, parts):
    poll = service.poll
    if parts:
        g.update(contention_start=now, exit_start=now+parts["contention"])
        spans.append([now, g["exit_start"], ["host_fixed"], "SD contention · paired wall delta, placement unknown"])
        now = g["exit_start"] + parts["exit_to_poll"]
        spans.append([g["exit_start"], now, ["cpu"], "Return to HEAD polling"])
        poll = parts["poll"]
        g["observed"] = now+poll
    g.update(poll_start=now, poll_sample=now+poll//2, updates_end=now+poll+128*g["jobs"])
    if g["observed"] != now+poll or g["visible"] > g["poll_sample"]:
        raise ValueError("poll cannot release the requested HEAD")
    spans.append([now, g["observed"], ["cpu"], f"Observe full HEAD {g['full_head']}"])
    spans.append([g["observed"], g["updates_end"], ["cpu"], f"Record {g['jobs']} page owners"])
    return g["updates_end"]


def job_windows(group, record, endpoints):
    """Subdivide the existing service envelope, preserving its cumulative rounding."""
    off = group["first"] - record["start"]
    jobs = record["jobs"][off:off + group["jobs"]]
    keys = record["keys"][off:off + group["jobs"]]
    edges = fill.limits.raw_service(endpoints, jobs)
    start = group["posted"]
    for i, ((sector, size, cart), (layer, expert), edge) in enumerate(zip(jobs, keys, edges, strict=True)):
        end = group["posted"] + ceil(edge * fill.SERVICE["nominal"][0])
        cursor = group["first"] + i
        yield dict(group=group["group"], cursor=cursor, head=cursor+1, layer=layer,
                   expert=expert, file_sector=sector, sectors=size, cart=cart,
                   start=start, end=end, observed=group["observed"])
        start = end
    if start != group["end"] or len(jobs) != group["jobs"]:
        raise ValueError("SD prefix endpoints disagree with charged list")


def band_windows(spans, stats):
    """Stable join keys for overlays. PI opened while consuming i belongs to i+1."""
    pi = [s for s in spans if s[2] == ["pi"]]
    opens = [s for s in spans if s[3] == "Open first output PI" or s[3].endswith(" open successor")]
    joins = [pi[0]] + [s for s in spans if s[3].endswith(" rows join")]
    work = [s for s in spans if s[2] == ["consumer"]]
    best = [s for s in spans if s[3].endswith(" update best")]
    host = [s for s in spans if s[2] == ["host_fixed"] and s[3].endswith(" unclassified")]
    layout = signed.tied.layout(stats["start"])
    for i, ((cart, rows), op, wire, join, run, pick, rest) in enumerate(
            zip(layout, opens, pi, joins, work, best, host, strict=True)):
        if not (op[1] == wire[0] < wire[1] <= join[1] <= run[0] < run[1] == pick[0]
                and pick[1] == rest[0] and (not i or wire[1] <= join[0])):
            raise ValueError("unmatched signed band or join")
        yield dict(band=i, row0=i*signed.tied.ROWS, rows=rows, cart=cart, bytes=rows*signed.tied.WIDTH,
                   issue_start=op[0], pi_start=wire[0], pi_end=wire[1], join_start=join[0],
                   join_end=join[1], work_start=run[0], work_end=run[1], best_end=pick[1], end=rest[1])


def calendar(head, record, service, endpoints, *, tariff=None):
    """Expand nominal no-retry first_fills without redistributing any strip wall."""
    mode = record["mode"]
    if mode not in ("phase", "all") or record["misses"] or record["drain"]:
        raise ValueError("requires the nominal phase/all calendar without retries or late drain")
    checks = len(fill.pack.slots("stable213")[1])-69 if mode == "all" else 0
    plan = fill.Plan("none" if mode == "phase" else mode, record["start"],
                     record["jobs"], record["keys"], checks, {})
    price = fill.charge(plan, endpoints, service, head)
    if any(record[k] != v for k, v in price.items()):
        raise ValueError("first_fills disagrees with the signed readout calendar")

    groups = [dict(g, group=i) for i, g in enumerate(price["groups"])]
    parts = tariff["parts"] if tariff and groups else None
    terms = price["terms"]
    if parts:
        terms = {k:v for k,v in terms.items() if k not in layout.CHARGES}
        terms.update({k:v*len(groups) for k,v in parts.items()})
    charge = sum(terms.values())
    spans, offset, band = [], 0, 0
    for start, end, lanes, label in head["spans"]:
        if label.endswith(" open successor"):
            # The preceding join completes before a CPU publication or read.
            now = start + offset
            if band == 0 and checks:
                now += price["terms"]["checks"]
                spans.append([start, now, ["cpu"], "Check retained page owners · placement estimated"])
            if band % fill.PERIOD == 0:
                index = band // fill.PERIOD
                if 0 < index <= len(groups):
                    now = _close(spans, groups[index-1], now, service, parts)
                if index < len(groups):
                    g = groups[index]
                    if g["first"] % fill.DEPTH + g["jobs"] > fill.DEPTH:
                        spans.append([now, now+fill.WRAP, ["cpu"], "Wrap SD descriptor ring"])
                        now += fill.WRAP
                    if g["band"] != band:
                        raise ValueError("shifted list publication")
                    now = _open(spans, g, now, service, parts)
            offset = now-start
            band += 1
        spans.append([start+offset, end+offset, lanes, label])

    ticks = head["count"] + charge
    bands = list(band_windows(spans, head["stats"]))
    if offset != charge or bands[-1]["end"] != ticks:
        raise ValueError("unplaced first-readout cost")
    jobs = [j for g in groups for j in job_windows(g, record, endpoints)]
    for j in jobs:
        spans.append([j["start"], j["end"], ["sd_window"],
                      f"HEAD {j['head']} · L{j['layer']} expert {j['expert']} · {j['sectors']} sectors incl gaps"])
    for b in bands:
        spans.append([b["issue_start"], b["join_end"], ["pi_owner"], f"Output {b['band']} · issue to join"])
    joint = sum(max(0, min(b["pi_end"], g["end"]) - max(b["pi_start"], g["posted"]))
                for b in bands for g in groups)
    if (not parts and joint != price["joint_pi"]) or sum(j["end"]-j["start"] for j in jobs) != price["raw"]:
        raise ValueError("unmatched PI intersection or SD envelope")
    cold = bands[0]
    wait = dict(start=cold["join_start"], end=cold["join_end"], resource="cpu", task="Read first output band",
                state="blocked", blocked_by="pi", cause="Opening PI join", release=cold["join_end"],
                confidence="projected from physical first-band join")
    trace = dict(ticks=ticks, ms=ticks/MS, hz=1000*MS, spans=sorted(spans, key=lambda s:s[0]),
                 waits=[wait], resources=LANES, groups=groups, jobs=jobs, bands=bands,
                 readout=head["stats"], head_count=head["count"], head_terms=head["terms"],
                 fill_count=charge, fill_terms=terms, joint_pi=joint,
                 start_cursor=record["start"], cursor=record["cursor"], raw_sd=price["raw"],
                 last_head_return=groups[-1]["observed"] if groups else None)
    if tariff:
        trace.update(tariff=tariff, replaced_count=charge-price["count"])
    trace["empty_resources"] = sorted(set(LANES)-set(validate(trace)))
    wall = [(a,b) for a,b,lane,_ in trace["spans"] if lane[0] not in ("pi", "pi_owner", "sd_window")]
    wall.append((wait["start"], wait["end"]))
    wall.sort()
    if wall[0][0] or wall[-1][1] != ticks or any(a[1] != b[0] for a,b in zip(wall, wall[1:])):
        raise ValueError("first-readout wall has a gap or duplicate charge")
    from .v6_attribution import annotate
    return annotate(trace)


def donor_details(base, endpoints):
    """Original 256-sector gaps are context only. Do not subtract them a second time."""
    folder = base/"console-cycle-20261227/v6/early-window/measured"
    case, = (c for c in read(folder/"score.json")["cases"] if c["ends"] == endpoints)
    raw, = (c for c in read(folder/"comparison.json")["cases"] if c["case"] == case["case"])
    return dict(case=case["case"], sectors=256, endpoints=endpoints,
                gap_ns=[j["gap_ns"] for j in raw["trace"]["jobs"]])


def export(source, out, *, paid_calendar=None):
    root = source.parents[3]
    base = root.parents[3]
    original = read(root/"head/bounded/dual/score.json")
    panel = read(root/"early/folded/readout/pipeline/stream/score.json")
    prices = signed.calibrate(original, panel)[0]["32000"]
    head = prices["strips"]
    tariff = None
    directories = {"body":source, "a12":source}
    if paid_calendar:
        paid = read(paid_calendar/"score.json")
        tariff = group_tariff(read(source/"contention/score.json"))
        if (paid["policy"] != layout.ALL or paid["evidence"] != "SIM-CONDITIONAL"
                or paid["group_count"] != tariff["total"]):
            raise ValueError("unmatched paid calendar")
        directories["body"] = paid_calendar/"stripe32"
    inputs = {}
    for directory in set(directories.values()):
        archive, saved = read(directory/"score.json"), read(directory/"signed/score.json")
        if (saved["heads"]["32000"]["strips"] != {k:v for k,v in head.items() if k != "spans"}
                or archive["evidence"] != saved["evidence"] or saved["evidence"] != "SIM-CONDITIONAL"):
            raise ValueError("source is not the calibrated signed 32K replay")
        inputs[directory] = archive, saved
    clocks = v6_discovery.inputs(base)
    out.mkdir(parents=True, exist_ok=True)
    files, metrics = {}, {}
    for donor in ("resident1", "resident6"):
        service = Service(**next(s for s in clocks["services"] if s["name"] == donor))
        endpoints = clocks["media"]["r"][donor]["8"]
        donor_info = dict(donor_details(base, endpoints), post=service.post[0], poll=service.poll,
                          visibility=service.visibility, raw_scale=fill.SERVICE["nominal"][0])
        if tariff:
            donor_info.update(post=tariff["parts"]["post"], poll=tariff["parts"]["poll"],
                              post_poll_source="V6HD active case 7")
        for reader, directory in directories.items():
            archive, saved = inputs[directory]
            if tariff:
                selected = paid["results"][reader]
                if (selected["selected"] != ("stripe32" if reader == "body" else "previous")
                        or saved["policy"] != layout.ALL
                        or reader == "body" and archive["arms"][reader]["decode_value"]["mode"] != "stripe32"):
                    raise ValueError("different value implementation")
            for mode in ("phase", "all"):
                policy = POLICY+mode
                src = archive["arms"][reader]["results"][donor][policy]
                fills = src["first_fills"]["b01"]
                trace = calendar(head, fills, service, endpoints, tariff=tariff)
                before, = (t for t in src["requests"]["full"]["turns"] if t["id"] == "b01")
                turn = signed.replace_turn(before, prices["legacy"], head)
                arm = "strips" if policy == saved["policy"] else policy
                after, = (t for t in saved["results"][reader]["donors"][donor]["arms"][arm]["turns"]
                          if t["id"] == "b01")
                if (after != turn or fills["mode"] != mode or round(turn["first_fill_ms"]*MS) != fills["count"]
                        or turn["first_fill_bytes"] != fills["sectors"]*512):
                    raise ValueError("prediction zero does not close against the stored turn")
                if tariff:
                    trace["value_layout"] = selected["selected"]
                    if mode == "all":
                        turn = layout.adjust(turn, fills, tariff["total"])
                        charged, = (t for t in selected["donors"][donor]["turns"] if t["id"] == "b01")
                        if turn != charged or round(turn["first_fill_ms"]*MS) != trace["fill_count"]:
                            raise ValueError("prediction zero does not close against the paid calendar")
                total = round(turn["prefill_ms"]*MS)
                trace.update(id="b01", turn="b01", step=0, prediction=0, prompt=turn["prompt"],
                             reader=reader, donor=donor, mode=mode, policy=policy, arm=policy+"/signed-strips",
                             prompt_count=total-trace["ticks"], first_prediction_count=total,
                             origin="Count 0 at first readout entry. Prior prompt including resident claim excluded.",
                             evidence=saved["evidence"], coverage_note=NOTE+(PAID_NOTE if tariff else ""),
                             head_evidence=head["evidence"],
                             sd_donor=donor_info)
                name = f"{reader}-{donor}-{mode}"
                signed.write(out, name+".json", trace)
                files[name] = name+".json"
                summary = dict(ticks=trace["ticks"], prompt_count=trace["prompt_count"],
                               first_prediction_count=total, bands=len(trace["bands"]), groups=len(trace["groups"]),
                               jobs=len(trace["jobs"]), sd_bytes=turn["first_fill_bytes"],
                               joint_pi=trace["joint_pi"], raw_sd=trace["raw_sd"], fill_count=trace["fill_count"],
                               polls=fills["polls"], wraps=fills["wraps"])
                if tariff:
                    summary.update(replaced_count=trace["replaced_count"],
                                   transferred_count=len(trace["groups"])*tariff["total"])
                if trace["groups"]:
                    summary.update(last_head_return=trace["last_head_return"],
                                   min_poll_margin=min(g["poll_sample"]-g["visible"] for g in trace["groups"]))
                metrics.update({name.replace("-", "_")+"_"+k:v for k,v in summary.items()})
    report = dict(evidence=saved["evidence"], files=files, metrics=metrics,
                  head_zhash=saved["rom_zhash"], setup_zhash=saved["legacy_zhash"])
    if tariff:
        report["tariff"] = tariff
        metrics["group_charge"] = tariff["total"]
        metrics.update({"group_"+k:v for k,v in tariff["parts"].items()})
    signed.write(out, "score.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("integrated", type=Path)
    parser.add_argument("--paid-calendar", type=Path, help="stripe32 and paid SD comparison directory")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    export(args.integrated.resolve(), args.out or (args.paid_calendar or args.integrated)/"intervals",
           paid_calendar=args.paid_calendar)

# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.186
