"""Replay the explicitly ordered two-bundle image C guest against its USB events.

The card produces data in descriptor order. Guest HEAD is a release observation.
A carried PI row spans a nested consumer and the join. Only its exposed time
is charged in the guest partition.
"""

from bisect import bisect_left
from itertools import accumulate
from statistics import mean

import q8_sd_log as sd

NAMES = ("drain0", "head1", "early2", "early3", "head4", "drain5")
SLICE_NAMES = ("dual0", "single1", "single2", "dual3")
FIRST_JOBS = 6
CART = (sd.BASE, 0x02140000)
SECTORS = sd.WINDOW_EXTENTS["hybrid"]
ENDS = tuple(accumulate(n * 512 for n in SECTORS))
BANDS = len(sd.SIZES)
JOBS = len(SECTORS)
FIRST_SECTORS = sum(SECTORS[:FIRST_JOBS])
END = "SDOV,END,mode=image_c,cases=6,errors=0"


def _case(rows, name):
    policy = name[:-1]
    single = policy == "single"
    head = sd.record(next(rows, ""), "CASE", "case bg full look start")
    origin = head["start"]
    if head != dict(case=name, bg=0, full=0, look=1, start=origin):
        raise ValueError("incorrect two-expert case or control")
    observed, polls, published, pi, cpu, ready = [], [], [], [], [], []
    last = 0

    def read(tag, keys):
        row = sd.record(next(rows, ""), tag, "case bg " + keys)
        if row["case"] != name or row["bg"]:
            raise ValueError("interleaved two-expert cases")
        return row

    def span(row, first="lo", final="hi"):
        nonlocal last
        a, b = ((row[k] - origin) & sd.MASK for k in (first, final))
        if not last <= a < b < 2**31:
            raise ValueError("overlap or reversal outside a carried PI")
        last = b
        return a, b

    def publish(band, jobs, retired):
        first = sum(p["jobs"] for p in published)
        row = read("PUB", "first jobs lo hi")
        if row["first"] != first or row["jobs"] != jobs:
            raise ValueError("descriptor publication did not match bundle")
        a, b = span(row)
        published.append(dict(start=a, end=b, count=b-a, first=first,
                              jobs=jobs, band=band, head=len(observed)))
        if name in SLICE_NAMES:
            published[-1]["a_retired_sectors"] = retired

    def poll(reason):
        sent = sum(p["jobs"] for p in published)
        old = len(observed)
        if old == sent:
            if reason == "idle":
                raise ValueError("cannot wait for an unpublished descriptor")
            return
        r = read("HEAD", "first jobs lo hi head sent status ok")
        a, b = span(r)
        new = r["head"]
        status = r["status"]
        if (not old <= new <= sent or r["ok"] != 1 or status >> 30 != 2 or
                (status & 63, status >> 16 & 63) != (sent, new) or
                (r["first"], r["jobs"], r["sent"]) != (old, new-old, sent)):
            raise ValueError("poll disagrees with the two-bundle ring")
        observed.extend([b]*(new-old))
        polls.append(dict(lo=a, hi=b, first=old, head=new, sent=sent,
                          reason=reason, status=status))

    publish(0, JOBS, 0)
    for bundle, base in enumerate((sd.BASE, sd.BASE) if single else CART):
        offset = 0
        part = 0
        for band, size in enumerate(sd.SIZES):
            index = bundle*BANDS + band
            end = sum(sd.SIZES[:band+1])
            fence = bundle*JOBS + bisect_left(ENDS, end) + 1
            while True:
                # The outer loop, including any suffix or idle iteration, is
                # the only place to publish B. A poll inside a turn must finish
                # its current transfer and any resulting compute first.
                due = (index >= BANDS if policy == "drain" else
                       len(observed) >= (JOBS if policy == "head" else 9))
                # offset increases only after the PI ACK or carried join. A
                # HEAD observation alone cannot retire bytes for reuse.
                retired = sum(SECTORS) if bundle else offset//512
                if len(published) == 1 and due:
                    if not single:
                        publish(index, JOBS, retired)
                    elif retired >= FIRST_SECTORS:
                        publish(index, FIRST_JOBS, retired)
                if single and len(published) == 2 and retired == sum(SECTORS):
                    publish(index, JOBS-FIRST_JOBS, retired)
                if len(observed) < fence:
                    poll("idle")
                    continue
                if offset == end:  # whole band carried by the previous launch
                    break
                addr = base + offset
                n = min(sd.BURST, end-offset, sd.PAGE-addr % sd.PAGE)
                r = read("PI", "kind index part offset bytes start end")
                if (r["kind"], r["index"], r["part"], r["offset"], r["bytes"]) != (
                        "expert", index, part, addr, n):
                    raise ValueError("unreleased, misaddressed or incorrectly split PI")
                a, b = span(r, "start", "end")
                pi.append(dict(kind="expert", index=index, part=part, start=a,
                               end=b, offset=addr, bytes=n))
                offset += n
                part += 1
                poll("pi")
                if offset == end:
                    break
            ready.append(pi[-1]["end"])
            r = read("RSP", "band role offset bytes calls lo hi winner bad")
            role = "gate" if band < 8 else "up" if band < 16 else "down"
            if ((r["band"], r["role"], r["offset"], r["bytes"], r["calls"]) !=
                    (index, role, end-size, size, 24 if band < 16 else 16)
                    or r["winner"] >= 64 or r["bad"]):
                raise ValueError("unmatched two-expert consumer")
            previous = last
            a, b = span(r)
            cpu.append(dict(band=index, role=role, start=a, end=b, count=b-a,
                            calls=r["calls"], winner=r["winner"], bytes=size))
            part = 0
            if band+1 < BANDS:
                next_fence = bundle*JOBS + bisect_left(ENDS, end+sd.SIZES[band+1]) + 1
                if len(observed) >= next_fence:
                    addr = base + offset
                    n = min(sd.BURST, sd.SIZES[band+1], sd.PAGE-addr % sd.PAGE)
                    carried = sd._lookahead(rows, name, origin, cpu[-1], addr-sd.BASE, n, previous)
                    pi.append(carried)
                    last = carried["end"]
                    offset += n
                    part = 1
            poll("join" if part else "consume")

    if name in SLICE_NAMES:
        r = sd.record(next(rows, ""), "SLICE", "case policy first_band first_head first_ack "
                      "tail_band tail_head tail_ack")
        first, tail = published[1], published[-1]
        if r != dict(case=name, policy=policy, first_band=first["band"], first_head=first["head"],
                     first_ack=first["a_retired_sectors"], tail_band=tail["band"],
                     tail_head=tail["head"], tail_ack=tail["a_retired_sectors"]):
            raise ValueError("reported ownership boundary differs from acknowledged fragments")
    duo = sd.record(next(rows, ""), "DUO", "case policy dispatch_band dispatch_head a_end "
                    "bands pi calls a_bad b_bad a_guard b_guard")
    a_end = cpu[BANDS-1]["end"]
    if (len(pi) != 74 or len(observed) != 2*JOBS or
            duo != dict(case=name, policy=policy, dispatch_band=published[1]["band"],
                        dispatch_head=published[1]["head"], a_end=(origin+a_end) & sd.MASK,
                        bands=len(cpu), pi=len(pi), calls=sum(c["calls"] for c in cpu),
                        a_bad=0, b_bad=0, a_guard=0, b_guard=0)):
        raise ValueError("invalid two-bundle dispatch, geometry or arithmetic")
    done = read("CASE_END", "end issue observe total polls sd_bad pi_bad disarmed overflow errors rsp_bad")
    issue = sum(p["count"] for p in published)
    observe = sum(p["hi"]-p["lo"] for p in polls)
    if done != dict(case=name, bg=0, end=(origin+last) & sd.MASK, issue=issue,
                    observe=observe, total=last, polls=len(polls), sd_bad=0, pi_bad=0,
                    disarmed=1, overflow=0, errors=0, rsp_bad=0):
        raise ValueError("two-expert timer, validation or disarm mismatch")
    looks = [p for p in pi if "nested_band" in p]
    nested = sum(cpu[p["nested_band"]]["count"] for p in looks)
    compute = sum(t["count"] for t in cpu)
    exposed = sum(p["end"]-p.get("launch_lo", p["start"]) for p in pi)-nested
    unmarked = last-issue-observe-compute-exposed
    if unmarked < 0 or last != cpu[-1]["end"]:
        raise ValueError("two-expert timing components do not close")
    return dict(case=name, policy=policy, origin_count=origin, publications=published,
                published_ticks=[p["end"] for p in published for _ in range(p["jobs"])],
                observed_ticks=observed, poll_spans=polls, polls=len(polls),
                empty_polls=sum(p["first"] == p["head"] for p in polls),
                issue_count=issue, observe_count=observe, transfers=pi, band_ready_ticks=ready,
                consumer_spans=cpu, consumer_count=compute, a_consumer=sum(c["count"] for c in cpu[:BANDS]),
                a_end=a_end, a_last_head=observed[JOBS-1], b_pub=published[1]["end"],
                b_first_head=observed[JOBS], b_first_pi=pi[37]["start"], b_first_ready=ready[BANDS],
                b_last_head=observed[-1], head_gap=observed[JOBS]-observed[JOBS-1],
                b_first_wait=ready[BANDS]-a_end, tail_count=last-observed[-1],
                launch_ids=[p["index"] for p in looks], look_count=len(looks),
                exposed_pi_count=exposed, nested_count=nested, unmarked_count=unmarked,
                total_count=last)


CLEAR = 0x80035000
PLAN = ("SDOV,DUO_PLAN,arms=" + "/".join(NAMES) + ",extent=hybrid,rows=64,"
        "bands=56,pi=74,jobs=22,calls=1152,release=band,depth=1,chunk=file_first,"
        f"poll_us=50,head=all,recorder=off,clear={CLEAR:#010x}")
SLICE_DUO_PLAN = PLAN.replace("/".join(NAMES), "/".join(SLICE_NAMES))
SLICE_PLAN = ("SDOV,SLICE_PLAN,arms=" + "/".join(SLICE_NAMES) +
              ",head=9,prefix_jobs=6,prefix_sectors=1382,tail_jobs=5")
FIELDS = ("total_count", "a_end", "a_consumer", "a_last_head", "b_pub", "b_first_head",
          "b_first_pi", "b_first_ready", "b_last_head", "b_first_wait", "head_gap",
          "tail_count", "consumer_count", "exposed_pi_count", "nested_count",
          "unmarked_count", "issue_count", "observe_count", "polls", "empty_polls", "look_count")


def _prefill(rows, name, file):
    p = sd.record(next(rows, ""), "PREFILL", "case bundle source_lba sectors chunk tail reads bad ok")
    source = file.setdefault("source_lba", p["source_lba"])
    delta = source - file["lba"]
    if (not 0 < delta <= 2448-128 or delta % 128 == 0 or
            p != dict(case=name, bundle=file["bundle"], source_lba=source, sectors=2448,
                      chunk=128, tail=16, reads=20, bad=0, ok=1)):
        raise ValueError("unverified, changed or self-matching bundle prefill")


def _preflight(rows):
    """Take the first read-only window that differs in every descriptor."""
    checks = []
    for offset in (0, 4896):
        item = sd.record(next(rows, ""), "SLICE_PREFLIGHT", "offset whole checked")
        if (item["offset"] != offset or item["whole"] > JOBS or
                item["checked"] not in (0, 1) or (not item["checked"] and
                                                   (offset == 0 or item["whole"]))):
            raise ValueError("invalid slice preflight")
        checks.append(item)
        if item["checked"] and not item["whole"]:
            break
    return checks


def _oracle(rows):
    relative = 0
    descriptors = []
    for job, sectors in enumerate(SECTORS, JOBS):
        r = sd.record(next(rows, ""), "SLICE_ORACLE", "job first sectors equal different")
        if ((r["job"], r["first"], r["sectors"]) != (job, relative, sectors) or
                not r["different"] or r["equal"]+r["different"] != sectors):
            raise ValueError("stale B descriptor cannot be distinguished from A")
        relative += sectors
        descriptors.append(r)
    return descriptors


def verify(lines, *, sliced=False):
    rows = iter(lines)
    plans = (SLICE_DUO_PLAN, SLICE_PLAN) if sliced else (PLAN,)
    for expected in (sd.BOOT, sd.EXTENT_PLAN, sd.WINDOW, *plans):
        if next(rows, "") != expected:
            raise ValueError("incorrect two-bundle plan")
    extra = {}
    second = 0
    if sliced and len(lines) > 5 and lines[5].startswith("SDOV,SLICE_PREFLIGHT,"):
        checks = extra["preflight"] = _preflight(rows)
        second = checks[-1]["offset"]
        if checks[-1]["whole"] or not checks[-1]["checked"]:
            skip = sd.record(next(rows, ""), "SLICE_UNSUPPORTED", "reason jobs")
            whole = checks[-1]["whole"] if checks[-1]["checked"] else checks[0]["whole"]
            if skip != dict(reason="identical_descriptor", jobs=whole):
                raise ValueError("unexplained identical-descriptor fallback")
            extra["unsupported"] = skip
    elif sliced and lines[-1] != sd.FALLBACK:
        raise ValueError("missing slice selection preflight")
    if lines[-1] == sd.FALLBACK:
        reason = sd.record(next(rows, ""), "UNSUPPORTED", "reason")["reason"]
        smoke = [sd.RSP_RAW]*3 + [sd.CACHE_SMOKE, sd.RSP_SMOKE]
        if "unsupported" in extra:
            smoke = []
            supported = reason == "identical_descriptor"
        else:
            supported = reason in sd.REASONS
        if not supported or list(rows) != smoke+[sd.FALLBACK]:
            raise ValueError("invalid two-bundle arithmetic fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False, **extra)
    if "unsupported" in extra:
        raise ValueError("cannot time an indistinguishable descriptor")
    files = []
    for i, bundle in enumerate(("a", "b")):
        f = sd.record(next(rows, ""), "FILE", "bundle lba sectors offset cart contiguous block")
        if (not 0 < f["lba"] <= 2**32-2448 or
                f != dict(bundle=bundle, lba=f["lba"], sectors=2448, offset=second if i else 2448,
                          cart=CART[i], contiguous=1, block=1)):
            raise ValueError("unexpected file window or staging region")
        files.append(f)
    if sliced:
        extra["oracle"] = _oracle(rows)
    equal = sd.record(next(rows, ""), "DUO_ORACLE", "equal_sectors sectors")
    if sliced and equal["equal_sectors"] != sum(r["equal"] for r in extra["oracle"]):
        raise ValueError("bundle and descriptor sector comparisons disagree")
    if (files[0]["lba"] <= 2448 or files[0]["lba"]-2448 != files[1]["lba"]-second or
            not equal["equal_sectors"] <= equal["sectors"] == 2448 or
            next(rows, "") != "SDOV,EXTENT,kind=hybrid,jobs=11"):
        raise ValueError("nonadjacent, incorrect or unverified oracle windows")
    cases = []
    for name in SLICE_NAMES if sliced else NAMES:
        for f in files[:1] if name.startswith("single") else files:
            _prefill(rows, name, f)
        cases.append(_case(rows, name))
    if next(rows, "") != (sd.JOIN_END if sliced else END) or next(rows, None) is not None:
        raise ValueError("incorrect two-bundle terminal")
    if len({tuple(s["winner"] for s in c["consumer_spans"]) for c in cases}) != 1:
        raise ValueError("local winners changed across publication policies")
    summary = {}
    for policy in dict.fromkeys(c["policy"] for c in cases):
        group = [c for c in cases if c["policy"] == policy]
        summary[policy] = {k: mean(c[k] for c in group) for k in FIELDS}
        reference = "dual" if sliced else "drain"
        summary[policy]["saved_vs_"+reference] = summary[reference]["total_count"]-summary[policy]["total_count"]
    return dict(mode="image_c", timing_usable=True, files=files, equal_sectors=equal["equal_sectors"],
                clear=CLEAR, sectors_per_descriptor=SECTORS, cases=cases, summary=summary, **extra)
