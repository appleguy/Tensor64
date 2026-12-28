"""Reduce observed PI, live command, publication and SDRAM edges by native layer."""
import shlex
import subprocess

from .ledger import MODES, check, stem, ticks
from .replay_score import records, SD

START = "origin ring jobs requests mode paid fixed".split()
POST = "action first tail start end seen ack0 ack1 ack2 ack3".split()
READ = "action kind start returned end seen tail".split()
PI = "action index seen issue launch first end joined minimum ack cart size".split()
END = ("end words wrong memory_bad missing_oe empty dq_bad viol map_bad badgroup early visits "
       "polls catchup posts paused refresh cmds stops joins under_pi").split()
ERRORS = "wrong memory_bad missing_oe empty dq_bad viol map_bad badgroup early".split()


RETRY = ("action job sector reason old_origin slot kept tail prior_seen launch snapshot drain "
         "reposted received accepted written errors extra early_pause ack0 ack1 ack2 ack3 reads origin").split()


def recovery(layer, fault, rows, polls, pi):
    if fault is None:
        check(not rows,"unexpected retry")
        return
    x, = rows
    j, sector, reason = fault
    check((x["job"],x["sector"],x["reason"]) == fault and 0 <= sector < layer.descriptors[j][1]
          and (x["old_origin"],x["slot"],x["kept"],x["origin"]) ==
              (layer.cursor%64,(layer.cursor+j)%64,j,(-j)%64)
          and j < x["tail"] <= len(layer.descriptors), "wrong retry boundary")
    sample, = [p for p in polls if p["start"] == x["launch"]]
    check((sample["action"],sample["seen"],sample["returned"],sample["end"],sample["tail"]) ==
          (x["action"],j,x["drain"],x["reposted"],x["tail"]) and
          x["launch"] < x["snapshot"] <= x["drain"] < x["reposted"] and
          x["written"]%16 == 0 and
          0<=x["written"]<=x["accepted"]<=x["received"]<=512*layer.descriptors[j][1] and
          x["errors"] == int(reason==0 and x["written"]>sector*512+250) and
          x["early_pause"] == (x["extra"] if j<layer.early else 0),
          "incomplete error handling")
    seen = max((r["seen"] for r in polls if r["end"]<=x["launch"]), default=0)
    past = [p for p in pi if p["joined"] <= x["launch"]]
    check(seen == x["prior_seen"] <= j and len(past)==x["reads"] and
          all(p["joined"]<=x["launch"] or p["issue"]>=x["reposted"] for p in pi),
          "PI across restart")
    for r in range(4):
        before=max((p["ack"] for p in past if p["rank"]==r),default=0)
        check(x[f"ack{r}"]==before,"noncontiguous ACK at restart")
    return x


def reduce_layer(layer, mode, text, break_after=None, *, demand_only=False, fault=None):
    check(text.splitlines().count("LEDGER_OK") == 1 and not any(
        k in text for k in ("FAIL", "%Error", "MODEL fifo overflow")), "invalid simulation")
    begin, = records(text, "LSTART", START)
    end, = records(text, "LEND", END)
    check(tuple(begin[k] for k in ("mode", "paid", "fixed")) == MODES[mode]
          and begin["ring"] == layer.cursor % 64, "wrong intervention")
    pi = records(text, "LPI", PI)
    sd = records(text, "RSD", SD)
    posts = records(text, "LPOST", POST)
    polls = records(text, "LREAD", READ)
    events = records(text, "FOLLOW_JOIN", ("slot", "edge"))
    groups = records(text, "LIDLE", ("action", "start", "required", "iterations", "end"))
    first_rx = records(text, "LRX", ("index", "rx_first"))
    retries = records(text, "LRETRY", RETRY)
    waits = [(i, a) for i, a in enumerate(layer.actions) if a[0] == 2]
    for event, (i, a) in zip(groups, waits, strict=True):
        reads = [x for x in polls if x["action"] == i and x["kind"] == 2]
        stop = reads[-1]["end"] if reads else event["start"]+a[6]
        check((event["action"], event["required"], event["iterations"], event["end"]) ==
              (i, a[6], len(reads), stop) and 0 <= a[6] <= a[2] and
              (not reads or reads[0]["start"] == event["start"]+a[2]) and
              (len(reads) == a[5] if begin["fixed"] else
               any(x["seen"] >= a[4] and x["end"] <= stop for x in polls)),
              "missing computation or status in wait group")
        if layer.early_period and event is groups[0]:
            pause = 0
            if a[1]:
                check(reads and reads[0]["seen"]<layer.early,
                      "planned preparation skipped because first HEAD was ready")
            for k, r in enumerate(reads):
                slot = k+a[1] if k else 0
                check(r["start"] == reads[0]["start"]+ticks(slot*layer.early_period)+pause,
                      "wrong early poll cadence")
                extra = sum(x["early_pause"] for x in retries if x["launch"]==r["start"])
                check(r["end"] == r["start"]+a[3]+extra, "wrong early poll width")
                pause += extra
    for i, (r, d) in enumerate(zip(first_rx, sd, strict=True)):
        check(i == r["index"] and 0 <= r["rx_first"] <= d["first"], "invalid first RX")
        d["rx_first"] = r["rx_first"]
    projection_bytes = sum(p[1] for p in layer.fragments if p[4] == 4)
    if layer.early:
        check(posts[0]["tail"] == layer.early and posts[1]["seen"] == layer.early and
              all(p["seen"] == 0 and p["ack"] == 0 for p, f in zip(pi, layer.fragments)
                  if f[4] == 4), "unfenced early publication")
    check(begin["requests"] == len(pi) and begin["jobs"] == len(sd) and
          end["visits"] == sum(w[1]*32 for w in layer.descriptors) and
          end["words"]*2 == 4*layer.bundle+projection_bytes and
          end["posts"] == len(posts) == 7+bool(layer.early) and
          end["polls"] == len(polls) and end["joins"] == len(events) and
          end["stops"]+len(events) == len(sd)+len(retries) and end["cmds"] == 2*end["stops"] and
          all(end[k] == 0 for k in ERRORS), "missing data or completion")
    for i, (p, r) in enumerate(zip(pi, layer.fragments, strict=True)):
        addr, size, need, source, rank, offset, ack, prefix = r
        check((p["index"], p["cart"], p["size"], p["ack"]) == (i, addr, size, ack) and
              p["minimum"] > 0 and p["seen"] >= need and
              p["issue"] <= p["launch"] < p["first"] < p["end"] <= p["joined"] and
              (not i or pi[i-1]["joined"] <= p["issue"]) and
              (not need or sd[need-1]["visible"] <= p["issue"]), "bad PI fragment or ACK")
        check(layer.actions[p["action"]][:2] == (3, i), "mismatched PI order")
        p.update(rank=rank, offset=offset, need=need, source=source, prefix=prefix,
                 launch_age=p["first"]-p["launch"],
                 join_delta=p["joined"]-layer.reference[p["action"]][1])
    retry = recovery(layer, fault, retries, polls, pi)
    # Use only completed bus observations, independently of internal HEAD.
    visibility = []
    for x in polls:
        check(x["start"] < x["returned"] <= x["end"] and len(visibility) <= x["seen"] <= x["tail"],
              "invalid status read")
        visibility.extend([(x["start"], x["end"])]*(x["seen"]-len(visibility)))
    check(len(visibility) == len(sd), "never observed final HEAD")
    posted = []
    for x in posts:
        k, first, _, _, need, count, _, *gates = layer.actions[x["action"]]
        check(k == 0 and first == x["first"] == len(posted) and first+count == x["tail"]
              and x["seen"] >= need and (not need or visibility[need-1][1] <= x["start"]),
              "wrong TAIL or missing predecessor HEAD")
        for r, gate in enumerate(gates):
            actual = max((p["ack"] for p in pi if p["rank"] == r and p["joined"] <= x["start"]),
                         default=0)
            check(actual == x[f"ack{r}"] >= gate, "published before contiguous ACK")
        posted.extend([x["end"]]*count)
    check(len(posted) == len(sd), "unposted command")
    if retry:
        for j in range(retry["kept"],retry["tail"]):
            check(posted[j] <= retry["launch"], "republished an unissued entry")
            posted[j] = retry["reposted"]
    for i, (d, row) in enumerate(zip(layer.descriptors, sd, strict=True)):
        prior = sd[i-1]["head"] if i else 0
        check((row["n"], row["cart"], row["sectors"]) == (i, d[0], d[1])
              and max(prior, posted[i]) <= row["rx_first"] <= row["first"] <= row["rx"] <= row["ack"]
              <= row["commit"] <= row["head"] <= row["visible"]
              and (row["poll"], row["visible"]) == visibility[i], "SD commit or HEAD order")
        origin = retry["origin"] if retry and i>=retry["kept"] else begin["ring"]
        row.update(lba=d[2], price=d[3], posted=posted[i], slot=(i+origin)%64,
                   commit_to_head=row["head"]-row["commit"],
                   head_to_visible=row["visible"]-row["head"], carried=0)
    for event in events:
        head = (event["slot"]-begin["ring"])%64
        check(begin["mode"] == 4 and 0 < head < len(sd), "bad carry ordinal")
        prev, nxt = sd[head-1], sd[head]
        check(prev["lba"] + prev["sectors"] == nxt["lba"] and not prev["carried"] and
              event["edge"]-begin["origin"] == prev["head"], "spurious or mistimed carry")
        prev["carried"] = 1
    adjacent = timely = 0
    for x, y in zip(sd, sd[1:]):
        if x["lba"] + x["sectors"] == y["lba"]:
            adjacent += 1
            timely += y["posted"] <= x["rx"]
    if not begin["mode"]:
        check(not events, "unrequested carry")
    excluded = records(text, "LNOHINT", ("index",))
    check(excluded == ([dict(index=i) for i in range(layer.early)] if demand_only else []),
          "wrong suppressed early hints")
    if demand_only:
        check(layer.early and begin["mode"] == 4 and break_after is None and
              not any(d["carried"] for d in sd[:layer.early]), "unexpected early continuation")
    breaks = records(text, "LBREAK", ("index",))
    check(breaks == ([] if break_after is None else [dict(index=break_after)]),
          "wrong hint override")
    if break_after is not None:
        check(begin["mode"]==4 and 0 <= break_after < len(sd)-1 and
              not sd[break_after]["carried"], "overridden hint was carried")
    # Verify that every released status and PI transaction followed its
    # actual publication. A first HEAD sample can legitimately skip entries.
    for p in pi:
        seen = max((r["seen"] for r in polls if r["end"] <= p["issue"]), default=0)
        check(p["seen"] == seen, "PI request consumed an unobserved HEAD")
    for p in posts:
        seen = max((r["seen"] for r in polls if r["end"] <= p["start"]), default=0)
        check(p["seen"] == seen, "post consumed an unobserved HEAD")
    # A ring wrap occurs when one retirement advances slot 63 to zero,
    # even if it happens on the last entry and there is no carried link.
    wraps = [x for x in sd if x["slot"] == 63]
    result = dict(**end, jobs=len(sd), requests=len(pi), adjacent=adjacent, early_posts=timely,
                  wrap=len(wraps), wrap_join=sum(x["carried"] for x in wraps),
                  blocked=sum(x["kind"] in (2, 4) for x in polls),
                  minimum=min(p["minimum"] for p in pi),
                  head=sd[-1]["head"], visible=sd[-1]["visible"], joined=pi[-1]["joined"],
                  first_head=sd[0]["head"], last_join_delta=pi[-1]["join_delta"],
                  max_join_slip=max(0, max(p["join_delta"] for p in pi)),
                  active_pi=sum(p["end"]-p["launch"] for p in pi),
                  sd_bytes=sum(x["sectors"]*512 for x in sd),
                  shortest_cold=min(p["size"] for p in pi if not p["prefix"]),
                  shortest=min(p["size"] for p in pi), cursor=layer.cursor)
    result["preserved_compute"] = sum(g["required"] for g in groups if not g["iterations"])
    result["skipped_groups"] = sum(not g["iterations"] for g in groups)
    data = dict(start=begin, posts=posts, reads=polls, pi=pi, sd=sd, idle=groups, end=result)
    if retry:
        data["retry"]=retry
    return data


def load(build, bank, layer, mode, break_after=None, *, demand_only=False, fault=None):
    name = stem(bank, layer, mode)
    log = build/(name+".log")
    text = log.read_text() if log.exists() else ""
    if "\x00" in text or "LEDGER_OK" not in text:
        text = subprocess.check_output(["fleet-ssh", "-C", str(build), "mac.local",
                                        "cat "+shlex.quote(log.name)], text=True)
    if (build/(name+".layer")).read_text() != layer.render():
        raise ValueError("replay stimulus differs")
    return reduce_layer(layer, mode, text, break_after, demand_only=demand_only, fault=fault)

def compare_prior(raw, summary, reference):
    """Isolate the effect of honoring gates previously inside an optional wait."""
    differences = {}
    same = 0
    for name, new in raw["observed"].items():
        old = reference["observed"][name]
        recover = new["end"]["preserved_compute"]
        check(new["start"] == old["start"], "different stimulus origin")
        for field in ("jobs", "requests", "words", "visits", "joins", "posts", "sd_bytes"):
            check(new["end"][field] == old["end"][field], "different workload")
        # Compare all previously recorded edges, excluding new instrumentation.
        matched = all(new[field] == old[field] for field in ("posts", "reads", "pi"))
        matched &= all({k: x[k] for k in y} == y for x, y in zip(new["sd"], old["sd"], strict=True))
        matched &= all(new["end"][k] == v for k, v in old["end"].items())
        if matched:
            same += 1
            continue
        check(recover > 0, "unexplained change outside recovered waits")
        differences[name] = dict(recovered=recover, delta={
            k: new["end"][k]-old["end"][k] for k in
            ("head", "joined", "polls", "visible", "active_pi", "catchup")})
    summary["prior_effects"] = differences
    summary["metrics"].update(prior_identical=same, prior_changed=len(differences),
                              prior_recovered_ticks=sum(x["recovered"] for x in differences.values()))


def score(studies):
    raw, cases, inputs, by_mode = {}, {}, {}, {}
    for args in studies:
        build, bank, layer, mode = args
        case = load(*args)
        name = stem(bank, layer, mode)
        raw[name] = case
        cases[name] = case["end"]
        by_mode.setdefault(mode, {})[layer.number] = case["end"]
        inputs[layer.number] = dict(cursor=layer.cursor, bundle=layer.bundle, counts=layer.counts,
                                    period=layer.period, actions=layer.actions, reference=layer.reference)
    metrics, deltas = dict(cases=len(raw), layers=len(inputs)), {}
    for key in ERRORS + ["words", "requests", "jobs", "joins", "posts", "visits"]:
        metrics[key] = sum(c[key] for c in cases.values())
    for mode, rows in by_mode.items():
        for key in ("head", "joined", "polls", "catchup", "requests", "jobs",
                    "visible", "words", "active_pi", "adjacent", "early_posts", "joins",
                    "wrap", "wrap_join", "cmds", "stops", "sd_bytes", "blocked", "last_join_delta"):
            metrics[f"{mode}_{key}"] = sum(r[key] for r in rows.values())
        for key in ("minimum", "shortest", "shortest_cold"):
            metrics[f"{mode}_{key}"] = min(r[key] for r in rows.values())
        metrics[mode+"_max_slip"] = max(r["max_join_slip"] for r in rows.values())
        if mode == "off" or "off" not in by_mode:
            continue
        check(rows.keys() == by_mode["off"].keys(), "incomplete paired layers")
        delta = {i: {k: r[k]-by_mode["off"][i][k] for k in (
            "head", "visible", "joined", "polls", "active_pi", "catchup", "first_head")}
                 for i, r in rows.items()}
        deltas[mode] = delta
        for k in ("head", "visible", "joined", "active_pi", "polls"):
            metrics[f"{mode}_delta_{k}"] = sum(r[k] for r in delta.values())
        metrics[mode+"_faster"] = sum(r["joined"] < 0 for r in delta.values())
        metrics[mode+"_slower"] = sum(r["joined"] > 0 for r in delta.values())
        metrics[mode+"_largest_delta"] = max(r["joined"] for r in delta.values())
    return dict(layers=inputs, observed=raw), dict(cases=cases, changes=deltas, metrics=metrics)
