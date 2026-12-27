"""Replay the explicitly ordered image C guest against its USB events.

The card produces data in descriptor order. Guest HEAD is a release observation.
A carried PI row spans a nested consumer and the join. Only its exposed time
is charged in the guest partition.
"""

from bisect import bisect_left, bisect_right
from itertools import accumulate
from statistics import mean

import q8_sd_log as sd

NAMES = ("drain0", "head1", "early2", "early3", "head4", "drain5")
SLICE_NAMES = ("dual0", "single1", "single2", "dual3")
GATED_NAMES = ("base0", "gated1", "gated2", "base3")
WATCH_NAMES = GATED_NAMES + ("base4", "gated5", "gated6", "base7")
ORDER_NAMES = ("forward0", "reverse1", "reverse2", "forward3")
LOOK_NAMES = ("serial0", "look1", "look2", "serial3")
LOOK_WATCH_NAMES = LOOK_NAMES + ("serial4", "look5", "look6", "serial7")
TAIL_NAMES = ("early0", "before1", "after2", "after3", "before4", "early5")
TAIL_MIN = (0, 3750000, 4218750, 4218750, 3750000, 0)
BRIDGE_NAMES = ("within0", "bridge1", "bridge2", "within3")
MID_NAMES = ("bridge0", "mid1", "mid2", "bridge3")
CHAIN_NAMES = ("pair0", "chain1", "chain2", "pair3")
CHAIN_WATCH_NAMES = CHAIN_NAMES + ("pair4", "chain5", "chain6", "pair7")
CHAIN_SLOTS_NAMES = ("full0", "slots1", "slots2", "full3")
CHAIN_LENGTHS = (1, 2, 3, 4, 4, 3, 2, 1)
CHAIN_LENGTH_NAMES = tuple(f"len{n}_{i}" for i, n in enumerate(CHAIN_LENGTHS))
CHAIN_TILE_NAMES = ("serial0", "tile1", "tile2", "serial3")
CHAIN_TILE_WATCH_NAMES = CHAIN_TILE_NAMES + ("serial4", "tile5", "tile6", "serial7")
CHAIN_PROBE_NAMES = ("off0", "one1", "all2", "all3", "one4", "off5")
CHAIN_HOT_NAMES = ("serial0", "early1", "early2", "serial3")
PARTITION_NAMES = ("hybrid0", "compact1", "aligned2", "aligned3", "compact4", "hybrid5")
HOT_CART = 0x02400000
FIRST_JOBS = 6
CART = (sd.BASE, 0x02140000)
SECTORS = sd.WINDOW_EXTENTS["hybrid"]
PARTITIONS = {"hybrid": SECTORS, "compact": (144,)+(256,)*9, "aligned": (204,)+(255,)*8+(204,)}
PHASE_CUTS = {f"k{k}": (k,)+(256,)*8+(400-k,) for k in (144, 160, 176, 204)}
PHASE_NAMES = tuple(f"k{k}_{i}" for i, k in enumerate((144, 160, 176, 204, 204, 176, 160, 144)))
DISTINCT_NAMES = ("k144_0", "k160_1", "k160_2", "k144_3")
DISTINCT_SOURCES = "cdef"
DISTINCT_OFFSETS = (9792, 12240, 14688, 17136)
CHAIN_CUTS = {**PARTITIONS, **PHASE_CUTS}
BALANCE_BLOCKS = ("HCSSCH", "CSHHSC", "SHCCHS")
BALANCE_NAMES = tuple(f"{s.lower()}{i}" for i, s in enumerate("".join(BALANCE_BLOCKS)))
BALANCE_KIND = {"h": "hybrid", "c": "k144", "s": "k160"}
BALANCE_PARTS = {"hybrid": "102+8x256+230+68", "k144": "144+8x256+256", "k160": "160+8x256+240"}
BALANCE_END = "SDOV,END,mode=image_c,cases=18,errors=0"
RESIDENT_NAMES = ("tile0", "resident1", "resident2", "tile3")
PREFIX_NAMES = ("cold0", "pin1", "pin2", "cold3")
PREFIX_CART = 0x02200000
RESIDENT_WATCH_NAMES = RESIDENT_NAMES + ("tile4", "resident5", "resident6", "tile7")
HOT_BASES = tuple(sd.BASE + j*0x140000 for j in range(4))
ENDS = tuple(accumulate(n * 512 for n in SECTORS))
BANDS = len(sd.SIZES)
JOBS = len(SECTORS)
FIRST_SECTORS = sum(SECTORS[:FIRST_JOBS])
END = "SDOV,END,mode=image_c,cases=6,errors=0"


def upstream(rows, case=None, ordinal=None, sources="abab"):
    result = {}
    for source in ("ab" if ordinal is None else sources[ordinal]):
        line = next(rows, "")
        label = f"case={case}," if case else ""
        if ordinal is not None:
            label += f"ordinal={ordinal},"
        prefix = f"SDOV,UPSTREAM,{label}source={source},"
        if not line.startswith(prefix):
            raise ValueError("wrong upstream source")
        r = sd.record("SDOV,UPSTREAM," + line[len(prefix):], "UPSTREAM",
                      "rows gate_nonzero up_nonzero cutoff_negative gated_nonzero "
                      "code_nonzero scale_nonzero cutoff_with_up")
        if (r["rows"] != 512 or not r["cutoff_negative"] <= r["gate_nonzero"] <= 512
                or r["up_nonzero"] > 512 or r["scale_nonzero"] > 16
                or not max(0, r["cutoff_negative"] + r["up_nonzero"] - 512)
                <= r["cutoff_with_up"] <= min(r["cutoff_negative"], r["up_nonzero"])
                or not r["code_nonzero"] <= r["gated_nonzero"]
                <= min(r["gate_nonzero"]-r["cutoff_negative"], r["up_nonzero"]-r["cutoff_with_up"])):
            raise ValueError("inconsistent upstream counts")
        result[source] = r
    return result


class _PeekRows:
    """Inspect the next event at an optional publication or poll."""
    def __init__(self, lines):
        self.lines = iter(lines)
        self.current = next(self.lines, None)

    def __iter__(self):
        return self

    def __next__(self):
        if self.current is None:
            raise StopIteration
        item, self.current = self.current, next(self.lines, None)
        return item


def _tail_release(line, name, origin, attempts, minimum):
    if not attempts:
        raise ValueError("missing tail eligibility")
    # The guest uses a signed -1 only for an absent last deferral.
    missing = ",last_band=-1," in line
    r = sd.record(line.replace(",last_band=-1,", ",last_band=0,"), "TAIL_RELEASE",
                  "case min_count eligible_band eligible_count deferred last_band last_count "
                  "release_band release_count idle_waits idle_ticks")
    if r["case"] != name or r["min_count"] != minimum or missing != (r["deferred"] == 0):
        raise ValueError("wrong tail release arm")
    hidden = r["deferred"] - (len(attempts)-1)
    # Once all published jobs retire, no further HEAD reads are made until
    # the next publication. A deadline can pass between the test and wait.
    if (hidden < 0 or (hidden and not attempts[-1]["empty"]) or
            not r["idle_waits"] <= hidden <= r["idle_waits"] + 1 or
            not r["idle_waits"] <= r["idle_ticks"] <= 2344*r["idle_waits"]):
        raise ValueError("unaccounted idle dispatch at tail release")

    def stamp(which, attempt):
        k = which+"_count"
        value = (r[k]-origin) & sd.MASK
        if (r[which+"_band"] != attempt["band"] or not attempt["lo"] <= value <= attempt["hi"]):
            raise ValueError("tail release outside the legal dispatch")
        r[k] = value
        return value

    first = stamp("eligible", attempts[0])
    released = stamp("release", attempts[-1])
    if r["deferred"]:
        last = stamp("last", attempts[-1 if hidden else -2])
        if not first <= last < minimum <= released or r["idle_ticks"] > released-first:
            raise ValueError("tail released before threshold or deferred after it")
    else:
        if r["last_count"] or first != released or released < minimum:
            raise ValueError("incorrect immediate release")
        r["last_band"] = r["last_count"] = None
    r["overshoot"] = released - max(first, minimum)
    return r


def _mid_result(line, name, origin, state, cpu, probe, transfer):
    """Check the one nested poll against its pre-compute release and post-compute join."""
    row = sd.record(line, "MID", "case enabled candidate polled launched head0 head1 sent pi_status lo hi")
    if any(row[k] != v for k, v in state.items()) or row["case"] != name:
        raise ValueError("incorrect pre-probe dispatch or observation")
    active = state["candidate"] and state["enabled"]
    status = row["pi_status"]
    if (status & 4 or (status and not active) or
            bool(probe) != bool(active and not (status & 3))):
        raise ValueError("PI status inconsistent with mid-band read")
    if not state["candidate"]:
        if row["lo"] or row["hi"]:
            raise ValueError("unexpected probe on a regular launch")
        return dict(row, count=0)
    lo, hi = ((row[k]-origin) & sd.MASK for k in ("lo", "hi"))
    if not cpu["start"] <= lo < hi <= cpu["end"]:
        raise ValueError("checkpoint outside band 33")
    if probe and not lo <= probe["lo"] < probe["hi"] <= hi:
        raise ValueError("HEAD read outside checkpoint")
    if state["launched"] and not (probe and transfer["index"] == 34
                                  and probe["hi"] <= transfer["launch_lo"]
                                  and transfer["launch_hi"] <= hi):
        raise ValueError("late prefix launched outside checkpoint")
    return dict(row, lo=lo, hi=hi, count=hi-lo)


def _chain_reports(rows, name, origin, published, cpu, sources):
    for pub in published:
        r = sd.record(next(rows, ""), "CHAIN_RELEASE", "case first jobs band head ack")
        if r != dict(case=name, first=pub["first"], jobs=pub["jobs"], band=pub["band"],
                     head=pub["head"], ack=pub["ack_sectors"]):
            raise ValueError("release disagrees with reconstructed HEAD, publication or PI ACK")
    counts = {}
    for ordinal, source in enumerate(sources):
        report = upstream(rows, name, ordinal, sources)[source]
        if counts.setdefault(source, report) != report:
            raise ValueError("different intermediate activity on repeated expert")
        group = cpu[ordinal*BANDS:(ordinal+1)*BANDS]
        encoded = bytes(c["winner"] for c in group).hex()
        end = (origin + group[-1]["end"]) & sd.MASK
        if next(rows, "") != (f"SDOV,CHAIN_EXPERT,case={name},ordinal={ordinal},source={source},"
                              f"end={end},bytes_bad=0,guard_bad=0,rsp_bad=0,winners={encoded},repeat_bad=0"):
            raise ValueError("incorrect chain completion, payload, guards or arithmetic")
    return counts


def _hot_slot_checks(rows, name, phase, files):
    for ordinal, f in enumerate(files):
        if next(rows, "") != (f"SDOV,HOT_CHECK,case={name},phase={phase},ordinal={ordinal},"
                              f"source={'abab'[ordinal]},lba={f['lba']},cart={f['cart']:#010x},"
                              "sectors=2448,bytes_bad=0,guard_bad=0,cart_guard_bad=0,ok=1"):
            raise ValueError("hot window data, identity or boundary changed")


def _hot_prefixes(rows, name, origin, cpu, gates, pi):
    """Use the actual end of each last RSP, including all preceding hot work."""
    groups = []
    previous = 0
    for j, cart in enumerate(HOT_BASES):
        source = "abab"[j]
        group = cpu[j*BANDS:(j+1)*BANDS]
        end = group[-1]["end"]
        if next(rows, "") != (f"SDOV,CHAIN_HOT_END,case={name},ordinal={j},source={source},"
                              f"cart={cart:#010x},end={(origin+end)&sd.MASK}"):
            raise ValueError("hot prefix disagrees with actual final band")
        parts = [p for p in pi if p["index"]//BANDS == j]
        if len(parts) != 37 or sum("nested_band" in p for p in parts) != BANDS-1:
            raise ValueError("incomplete hot PI or prefix schedule")
        groups.append(dict(ordinal=j, source=source, cart=cart, end=end, elapsed=end-previous,
                           first_ready=parts[0]["end"], consumer_count=sum(b["count"] for b in group),
                           gate_count=gates[j]["count"],
                           join_count=sum(p["end"]-p["join_lo"] for p in parts if "join_lo" in p)))
        previous = end
    return groups


def _chain_probes(rows, name, origin, candidates, cpu, transfers):
    """Reconcile the post-run records with actual nested reads, launches and joins."""
    looks = {p["nested_band"]: p for p in transfers if "nested_band" in p}
    results = []
    for index, required, sent, old, enabled, read in candidates:
        p = sd.record(next(rows, ""), "CHAIN_PROBE",
                      "case from to tile required sent head0 head1 status result lo hi "
                      "head_lo head_hi launch_lo len launch_hi")
        new = read["head"] if read else old
        tile = 12 if cpu[index]["calls"] == 24 else 6
        if ((p["case"], p["from"], p["to"], p["tile"], p["required"], p["sent"], p["head0"], p["head1"])
                != (name, index, index+1, tile, required, sent, old, new)):
            raise ValueError("checkpoint mismatches dispatch release or tile")
        status = p["status"]
        if status & 4 or (not enabled and status) or bool(read) != bool(enabled and not (status & 3)):
            raise ValueError("checkpoint PI status disagrees with observed read")
        result = "off" if not enabled else "busy" if not read else "hit" if new >= required else "miss"
        transfer = looks.get(index)
        if p["result"] != result or bool(transfer) != (result == "hit"):
            raise ValueError("checkpoint result differs from actual PI issue")
        lo, hi = ((p[k]-origin) & sd.MASK for k in ("lo", "hi"))
        if not cpu[index]["start"] <= lo < hi <= cpu[index]["end"]:
            raise ValueError("checkpoint outside consumer")
        if read and not lo <= read["lo"] < read["hi"] <= hi:
            raise ValueError("nested HEAD outside checkpoint")
        if transfer and not read["hi"] <= transfer["launch_lo"] <= transfer["launch_hi"] <= hi:
            raise ValueError("late PI launch outside checkpoint")
        for event, mapping in ((read, (("head_lo", "lo"), ("head_hi", "hi"))),
                               (transfer, (("launch_lo", "launch_lo"), ("len", "start"),
                                           ("launch_hi", "launch_hi")))):
            for field, key in mapping:
                expected = (origin + event[key]) & sd.MASK if event else 0
                if p[field] != expected:
                    raise ValueError("checkpoint stamps differ from events")
                p[field] = event[key] if event else 0
        results.append(dict(p, lo=lo, hi=hi, count=hi-lo))
    return results


def _prefix_check(rows, name, phase, file):
    if next(rows, "") != (f"SDOV,PREFIX_CHECK,case={name},phase={phase},ordinal=0,source=a,"
                          f"lba={file['lba']},cart={PREFIX_CART:#010x},sectors=256,"
                          "bytes_bad=0,guard_bad=0,ok=1"):
        raise ValueError("wrong first-A prefix source, content or guard")


def _case(rows, name, sources=None, active=False, tail_min=None, bridge=False, mid=False, buffers=None,
          probes=False, hot=False, geometry=None, kernel=None, hot_slots=None, prefix_file=None,
          handoff=None):
    chain = name in CHAIN_WATCH_NAMES or buffers is not None
    windows = len(sources) if chain else 2
    cold_windows = 0 if hot_slots else windows - int(hot)
    arm = name.rstrip("0123456789").rstrip("_") if handoff else name[:-1] if kernel else geometry or name[:-1]
    sectors = CHAIN_CUTS[geometry] if geometry else SECTORS
    jobs_per_window = len(sectors)
    ends = tuple(accumulate(n*512 for n in sectors))
    # Early jobs stay on the same ring. Keep array indices local to demand.
    # A joined prefix substitutes bytes without manufacturing a new HEAD.
    pinned = prefix_file is not None and name.startswith("pin")
    bias = handoff.depth(name) if handoff else 0
    pages = handoff.hot(name) if handoff else (int(pinned),)+(0,)*(windows-1)
    first_jobs = jobs_per_window-pages[0]
    job_starts = [0, *accumulate(jobs_per_window-p for p in pages[:cold_windows])]

    def band_fence(cold, end):
        if cold < 0 or end <= pages[cold]*sd.PAGE:
            return 0
        return job_starts[cold] + bisect_left(ends, end-pages[cold]*sd.PAGE) + 1

    def source_address(ordinal, offset):
        if handoff and offset < pages[ordinal]*sd.PAGE:
            return handoff.source_address(name, ordinal, offset)
        if pinned and ordinal == 0 and offset < sd.PAGE:
            return PREFIX_CART + offset
        return bases[ordinal] + offset

    prefix_sectors = sum(sectors[:FIRST_JOBS])
    table_case = handoff and name in handoff.TABLE_NAMES
    range_case = table_case or handoff and name in handoff.RANGE_NAMES
    gating = name in WATCH_NAMES or sources is not None
    policy = "single" if gating else name[:-1]
    prepare = name.startswith("gated") or sources is not None
    gates = []
    single = policy == "single"
    head = sd.record(next(rows, ""), "CASE", "case bg full look start")
    origin = head["start"]
    allow_look = not active or name.startswith("look") or tail_min is not None or bridge or chain
    bridge_state = None
    probe = mid_transfer = None
    if head != dict(case=name, bg=0, full=0, look=int(allow_look), start=origin):
        raise ValueError("incorrect two-expert case or control")
    observed, polls, published, pi, cpu, ready = [], [], [], [], [], []
    attempts = []
    candidates = []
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
        if attempts and "hi" not in attempts[-1]:
            attempts[-1]["hi"] = a
        last = b
        return a, b

    def publish(band, jobs, retired):
        first = bias + sum(p["jobs"] for p in published)
        row = read("PUB", "first jobs lo hi")
        if row["first"] != first or row["jobs"] != jobs:
            raise ValueError("descriptor publication did not match bundle")
        a, b = span(row)
        published.append(dict(start=a, end=b, count=b-a, first=first,
                              jobs=jobs, band=band, head=bias+len(observed)))
        if chain:
            published[-1]["ack_sectors"] = retired
        elif name in SLICE_NAMES or gating:
            published[-1]["a_retired_sectors"] = retired

    def chain_dispatch(bundle, index, offset):
        # The hot slot is independent. Its reads cannot retire cold bytes.
        if hot:
            if not published and index == (0 if name.startswith("early") else BANDS):
                publish(index, JOBS, 0 if not bundle else sum(SECTORS))
            if not bundle:
                return
            bundle -= 1
        # A release can cover only the predecessor's acknowledged prefix.
        # At the next expert's first dispatch that predecessor is fully read.
        while True:
            sent = sum(p["jobs"] for p in published)
            target = bisect_right(job_starts, sent) - 1
            posted = sent - job_starts[target]
            if target == cold_windows:
                return
            retired = sum(SECTORS) if target == bundle else offset//512
            # The previous full list ends exactly where the next list
            # starts. A high-first join never crosses an outstanding hole.
            if (posted == FIRST_JOBS-pages[target] and retired == sum(SECTORS)
                    and (not range_case or len(observed) >= job_starts[target])):
                publish(index, jobs_per_window-FIRST_JOBS, retired)
            elif not posted and target == 2 and name.startswith("pair"):
                if index != 2*BANDS:
                    return
                publish(index, JOBS, retired)
            elif (not posted and target == bundle+1
                  and len(observed) >= (job_starts[bundle]+FIRST_JOBS-pages[bundle]
                                        if table_case or (range_case and name.startswith("r")) else
                                        min(job_starts[bundle]+jobs_per_window-2, job_starts[target]))
                  and retired >= prefix_sectors):
                publish(index, FIRST_JOBS-pages[target], retired)
            else:
                return

    def poll(reason):
        sent = sum(p["jobs"] for p in published)
        old = len(observed)
        if old == sent:
            if reason == "idle":
                raise ValueError("cannot wait for an unpublished descriptor")
            return
        r = read("HEAD", "first jobs lo hi head sent status ok")
        a, b = span(r)
        new = r["head"]-bias
        status = r["status"]
        if (not old <= new <= sent or r["ok"] != 1 or status >> 30 != 2 or
                (status & 63, status >> 16 & 63) != (bias+sent, bias+new) or
                (r["first"], r["jobs"], r["sent"]) != (bias+old, new-old, bias+sent)):
            raise ValueError("poll disagrees with the two-bundle ring")
        observed.extend([b]*(new-old))
        polls.append(dict(lo=a, hi=b, first=bias+old, head=bias+new, sent=bias+sent,
                          reason=reason, status=status))

    if cold_windows and not hot:
        publish(0, first_jobs, 256*pages[0] if handoff else 0)
    bases = (HOT_CART,)+(sd.BASE,)*cold_windows if hot else (sd.BASE,)*windows if single else CART
    if handoff:
        bases = (handoff.SCRATCH,)*windows
    if hot_slots:
        bases = HOT_BASES
    for bundle in range(len(bases)):
        if hot and bundle == 1:
            hot_drained = last
            hot_heads = len(observed)
        cold = -1 if hot_slots else bundle - int(hot)
        offset = bridge_state["b_bytes"] if bundle and bridge else 0
        part = int(offset != 0)
        upper_joined = 0
        longer_first = handoff and bool(handoff.carry_mask(name) & (1 << bundle))
        for band, size in enumerate(sd.SIZES):
            index = bundle*BANDS + band
            end = sum(sd.SIZES[:band+1])
            fence = band_fence(cold, end)
            while True:
                # The outer loop, including any suffix or idle iteration, is
                # the only place to publish B. A poll inside a turn must finish
                # its current transfer and any resulting compute first.
                due = (index >= BANDS if policy == "drain" else
                       len(observed) >= (JOBS if policy == "head" else 9))
                # offset increases only after the PI ACK or carried join. A
                # HEAD observation alone cannot retire bytes for reuse.
                retired = sum(SECTORS) if bundle else offset//512
                if chain:
                    chain_dispatch(bundle, index, offset)
                elif len(published) == 1 and due:
                    if not single:
                        publish(index, JOBS, retired)
                    elif retired >= FIRST_SECTORS:
                        publish(index, FIRST_JOBS, retired)
                if not chain and single and len(published) == 2 and retired == sum(SECTORS):
                    if tail_min is not None:
                        attempts.append(dict(band=index, lo=last,
                                             empty=len(observed) == JOBS+FIRST_JOBS < fence))
                    if tail_min is None or (rows.current or "").startswith("SDOV,PUB,"):
                        publish(index, JOBS-FIRST_JOBS, retired)
                if len(observed) < fence:
                    poll("idle")
                    continue
                if offset == end:  # whole band carried by the previous launch
                    break
                addr = source_address(bundle, offset)
                n = min(sd.BURST, end-offset, sd.PAGE-addr % sd.PAGE)
                r = read("PI", "kind index part offset bytes start end")
                wire = addr-sd.BASE if hot_slots else addr
                if (r["kind"], r["index"], r["part"], r["offset"], r["bytes"]) != (
                        "expert", index, part, wire, n):
                    raise ValueError("unreleased, misaddressed or incorrectly split PI")
                a, b = span(r, "start", "end")
                pi.append(dict(kind="expert", index=index, part=part, start=a,
                               end=b, offset=addr, bytes=n))
                offset += n
                if upper_joined:
                    if part or offset+upper_joined != end:
                        raise ValueError("noncontiguous split PI join")
                    pi[-1]["band_offset"] = 0
                    offset += upper_joined
                    upper_joined = 0
                part += 1
                poll("pi")
                if offset == end:
                    break
            ready.append(pi[-1]["end"])
            nested_read = None
            if allow_look and band+1 < BANDS:
                next_fence = band_fence(cold, end+sd.SIZES[band+1])
                if probes:
                    head0 = len(observed)
                    sent = sum(p["jobs"] for p in published)
                    if head0 < next_fence <= sent:
                        enabled = name.startswith("all") or (name.startswith("one") and
                                                             (index, next_fence) == (89, 37))
                        if enabled and (rows.current or "").startswith("SDOV,HEAD,"):
                            boundary = last
                            poll("probe")
                            nested_read = polls[-1]
                            last = boundary
                        candidates.append((index, next_fence, sent, head0, enabled, nested_read))
            if mid and index == 33:
                head0 = len(observed)
                sent = sum(p["jobs"] for p in published)
                candidate = head0 < 15 <= sent
                enabled = name.startswith("mid")
                if enabled and candidate and (rows.current or "").startswith("SDOV,HEAD,"):
                    # Stored before RSP, but the read occurs inside this consumer.
                    boundary = last
                    poll("mid")
                    probe = polls[-1]
                    nested_read = probe
                    last = boundary
                mid_state = dict(enabled=int(enabled), candidate=int(candidate), sent=sent,
                                 head0=head0, head1=len(observed), polled=int(probe is not None),
                                 launched=int(candidate and len(observed) >= 15))
            r = read("RSP", "band role offset bytes calls lo hi winner bad" + (" input" if gating else ""))
            role = "gate" if band < 8 else "up" if band < 16 else "down"
            if ((r["band"], r["role"], r["offset"], r["bytes"], r["calls"]) !=
                    (index, role, end-size, size, 24 if band < 16 else 16)
                    or r["winner"] >= 64 or r["bad"]):
                raise ValueError("unmatched two-expert consumer")
            previous = last
            a, b = span(r)
            cpu.append(dict(band=index, role=role, start=a, end=b, count=b-a,
                            calls=r["calls"], winner=r["winner"], bytes=size))
            if gating:
                if r["input"] != ("gated" if prepare and role == "down" else "base"):
                    raise ValueError("incorrect activation for expert projection")
                cpu[-1]["input"] = r["input"]
            part = 0
            if bridge and index == BANDS-1:
                # The observed HEAD here precedes the consumer and is the only
                # legal input to this decision. Never use the post-join read.
                sent = sum(p["jobs"] for p in published)
                enabled = mid or name.startswith("bridge")
                if offset != ENDS[-1]:
                    raise ValueError("A still owns unacknowledged cartridge bytes")
                hit = enabled and sent >= JOBS+1 and len(observed) >= JOBS+1
                n = sd.SIZES[0] if hit else 0
                bridge_state = dict(case=name, enabled=int(enabled), hit=int(hit),
                                    head=len(observed), sent=sent, a_acked=offset//512, b_bytes=n)
                if hit:
                    carried = sd._lookahead(rows, name, origin, cpu[-1], 0, n, previous)
                    pi.append(carried)
                    last = carried["end"]
                    part = 1
            elif allow_look and band+1 < BANDS:
                if len(observed) >= next_fence:
                    addr = source_address(bundle, offset)
                    n = min(sd.BURST, sd.SIZES[band+1], sd.PAGE-addr % sd.PAGE)
                    # Decide only after the *whole* band's HEAD fence. Remap
                    # the second cart page independently, including hot/cold.
                    high = longer_first and sd.SIZES[band+1]-n > n
                    if high:
                        addr = source_address(bundle, offset+n)
                        upper_joined = sd.SIZES[band+1]-n
                        n = upper_joined
                    during = nested_read is not None
                    carried = sd._lookahead(rows, name, origin, cpu[-1], addr-sd.BASE, n,
                                            nested_read["hi"] if during else previous, during=during,
                                            relative=bool(hot_slots), part=int(bool(high)))
                    if mid and during:
                        mid_transfer = carried
                    pi.append(carried)
                    last = carried["end"]
                    if high:
                        # Keep the contiguous scratch ACK at the band start
                        # through the poll and next publication decision.
                        carried["band_offset"] = sd.SIZES[band+1]-n
                    else:
                        offset += n
                        part = 1
            poll("join" if part or upper_joined else "consume")
            # The following band's PI may be carried across the last up
            # projection. Its ACK and the ordinary poll both precede prep.
            if prepare and band == 15:
                g = sd.record(next(rows, ""), "GATE",
                              "case expert after before lo hi inputs blocks sp_bytes bad")
                if g != dict(case=name, expert=bundle, after=index, before=index+1,
                             lo=g["lo"], hi=g["hi"], inputs=512, blocks=16, sp_bytes=1024, bad=0):
                    raise ValueError("incorrect gated intermediate or down activation")
                a, b = span(g)
                gates.append(dict(expert=bundle, after=index, before=index+1,
                                  start=a, end=b, count=b-a))

    if chain:
        if kernel:
            activation = _chain_activation(rows, name, origin, kernel, cpu, gates, force_resident=bool(handoff))
        if probes:
            checks = _chain_probes(rows, name, origin, candidates, cpu, pi)
        if buffers:
            _chain_destinations(rows, name, buffers, pi, cpu, source_address)
        if hot_slots:
            prefixes = _hot_prefixes(rows, name, origin, cpu, gates, pi)
        counts = _chain_reports(rows, name, origin, published, cpu, sources)
        if buffers and buffers["mode"] == "slots":
            buffers["retained"] = _slot_checks(rows, name, windows)
        if prefix_file is not None:
            _prefix_check(rows, name, "after", prefix_file)
        if hot_slots:
            _hot_slot_checks(rows, name, "after", hot_slots)
        if hot:
            hot_stats = _hot_report(rows, name, origin, published, cpu, pi, polls,
                                    hot_drained, hot_heads, observed, ready)
    elif name in SLICE_NAMES or gating:
        r = sd.record(next(rows, ""), "SLICE", "case policy first_band first_head first_ack "
                      "tail_band tail_head tail_ack")
        first, tail = published[1], published[-1]
        if r != dict(case=name, policy=policy, first_band=first["band"], first_head=first["head"],
                     first_ack=first["a_retired_sectors"], tail_band=tail["band"],
                     tail_head=tail["head"], tail_ack=tail["a_retired_sectors"]):
            raise ValueError("reported ownership boundary differs from acknowledged fragments")
    if tail_min is not None:
        release = _tail_release(next(rows, ""), name, origin, attempts, tail_min)
    if bridge:
        reported = sd.record(next(rows, ""), "BRIDGE", "case enabled hit head sent a_acked b_bytes")
        if reported != bridge_state:
            raise ValueError("bridge claim differs from A retirement or B release")
    if mid:
        checkpoint = _mid_result(next(rows, ""), name, origin, mid_state, cpu[33], probe, mid_transfer)
    a_end = cpu[BANDS-1]["end"]
    if len(pi) != 37*windows or len(observed) != job_starts[-1]:
        raise ValueError("incomplete transfer geometry")
    if not chain:
        duo = sd.record(next(rows, ""), "DUO", "case policy dispatch_band dispatch_head a_end "
                        "bands pi calls a_bad b_bad a_guard b_guard")
        if duo != dict(case=name, policy=policy, dispatch_band=published[1]["band"],
                        dispatch_head=published[1]["head"], a_end=(origin+a_end) & sd.MASK,
                        bands=len(cpu), pi=len(pi), calls=sum(c["calls"] for c in cpu),
                        a_bad=0, b_bad=0, a_guard=0, b_guard=0):
            raise ValueError("invalid two-bundle dispatch, geometry or arithmetic")
    if active and not chain:
        counts = upstream(rows, name)
    if sources:
        for ordinal, source in enumerate(sources):
            group = cpu[ordinal*BANDS:(ordinal+1)*BANDS]
            encoded = bytes(c["winner"] for c in group).hex()
            label = f"LOOK_WIN,case={name}" if active else f"ORDER_WIN,case={name},ordinal={ordinal}"
            if not chain and next(rows, "") != f"SDOV,{label},source={source},winners={encoded},repeat_bad=0":
                raise ValueError("per-source winners differ from the timed bands")
            for c in group:
                c["source"] = source
            gates[ordinal]["source"] = source
    done = read("CASE_END", "end issue observe total polls sd_bad pi_bad disarmed overflow errors rsp_bad")
    issue = sum(p["count"] for p in published)
    observe = sum(p["hi"]-p["lo"] for p in polls)
    if done != dict(case=name, bg=0, end=(origin+last) & sd.MASK, issue=issue,
                    observe=observe, total=last, polls=len(polls), sd_bad=0, pi_bad=0,
                    disarmed=1, overflow=0, errors=0, rsp_bad=0):
        raise ValueError("two-expert timer, validation or disarm mismatch")
    looks = [p for p in pi if "nested_band" in p]
    # A late launch only overlaps the suffix of the current computation.
    nested = sum(cpu[p["nested_band"]]["end"] -
                 max(cpu[p["nested_band"]]["start"], p["launch_lo"]) for p in looks)
    compute = sum(t["count"] for t in cpu)
    exposed = sum(p["end"]-p.get("launch_lo", p["start"]) for p in pi)-nested
    gate_count = sum(g["count"] for g in gates)
    nested_poll = sum(p["hi"]-p["lo"] for p in polls if p["reason"] in ("mid", "probe"))
    unmarked = last-issue-(observe-nested_poll)-compute-exposed-gate_count
    if unmarked < 0 or last != cpu[-1]["end"]:
        raise ValueError("two-expert timing components do not close")
    extra = dict(arm=arm, gate_spans=gates, gate_count=gate_count) if gating else {}
    if sources:
        extra["sources"] = sources
    if active:
        extra["upstream"] = counts
    if buffers:
        extra["buffers"] = buffers
    if probes:
        extra.update(probes=checks, nested_poll_count=nested_poll,
                     probe_count=sum(p["count"] for p in checks),
                     probe_ids=[p["to"] for p in checks if p["result"] == "hit"])
    if hot_slots:
        extra.update(hot_prefixes=prefixes, **{f"prefix_{p['ordinal']+1}": p["end"] for p in prefixes})
    elif hot:
        extra.update(hot_stats)
    elif windows >= 2:
        extra.update(b_pub=published[1]["end"], b_first_head=observed[job_starts[1]],
                     b_first_pi=pi[37]["start"], b_first_ready=ready[BANDS],
                     b_last_head=observed[job_starts[2]-1],
                     head_gap=observed[job_starts[1]]-observed[job_starts[1]-1],
                     b_first_wait=ready[BANDS]-a_end)
    if not hot and cold_windows >= 3:
        extra.update(b_end=cpu[55]["end"], c_pub=published[3]["end"],
                     c_first_head=observed[job_starts[2]], c_first_pi=pi[74]["start"],
                     c_first_ready=ready[56], c_end=cpu[83]["end"], c_last_head=observed[job_starts[3]-1])
    if not hot and cold_windows == 4:
        extra.update(d_pub=published[-2]["end"], d_first_head=observed[job_starts[3]],
                     d_first_ready=ready[84], d_last_head=observed[-1])
    if geometry:
        extra.update(sectors_per_descriptor=sectors, first_ready=ready[0], first_head=observed[0])
    if prefix_file is not None:
        extra.update(job_starts=job_starts[:-1], first_descriptor_sectors=sectors[:first_jobs],
                     pinned_bytes=sd.PAGE if pinned else 0, prefix_cart=PREFIX_CART)
    if handoff:
        extra.update(job_starts=[bias+j for j in job_starts[:-1]], early_jobs=bias, landed_pages=pages)
    if kernel:
        extra.update(activation, with_kernel=last+kernel["total"])
    if tail_min is not None:
        extra["release"] = release
    if bridge:
        extra["bridge"] = bridge_state
        extra["b2_observed"] = observed[JOBS+1]
    if mid:
        extra.update(mid=checkpoint, nested_poll_count=nested_poll, b4_observed=observed[14],
                     probe_count=checkpoint["count"], b4_at_33=observed[14]-cpu[33]["start"])
    return dict(case=name, policy=policy, origin_count=origin, publications=published,
                published_ticks=[p["end"] for p in published for _ in range(p["jobs"])],
                observed_ticks=observed, poll_spans=polls, polls=len(polls),
                empty_polls=sum(p["first"] == p["head"] for p in polls),
                issue_count=issue, observe_count=observe, transfers=pi, band_ready_ticks=ready,
                consumer_spans=cpu, consumer_count=compute, a_consumer=sum(c["count"] for c in cpu[:BANDS]),
                a_end=a_end, a_last_head=None if hot or hot_slots else observed[first_jobs-1],
                tail_count=last-observed[-1] if observed else None,
                launch_ids=[p["index"] for p in looks], look_count=len(looks),
                exposed_pi_count=exposed, nested_count=nested, unmarked_count=unmarked,
                total_count=last, **extra)


CLEAR = 0x80035000
GATED_CLEAR = 0x80039000
PLAN = ("SDOV,DUO_PLAN,arms=" + "/".join(NAMES) + ",extent=hybrid,rows=64,"
        "bands=56,pi=74,jobs=22,calls=1152,release=band,depth=1,chunk=file_first,"
        f"poll_us=50,head=all,recorder=off,clear={CLEAR:#010x}")
SLICE_DUO_PLAN = PLAN.replace("/".join(NAMES), "/".join(SLICE_NAMES))
SLICE_PLAN = ("SDOV,SLICE_PLAN,arms=" + "/".join(SLICE_NAMES) +
              ",head=9,prefix_jobs=6,prefix_sectors=1382,tail_jobs=5")
GATED_PLANS = (PLAN.replace("/".join(NAMES), "/".join(GATED_NAMES)).replace(hex(CLEAR), hex(GATED_CLEAR)),
               SLICE_PLAN.replace("/".join(SLICE_NAMES), "/".join(GATED_NAMES)),
               "SDOV,GATED_PLAN,policy=single,b_offset=4896,gate_inputs=512,down_blocks=16,"
               "sp_bytes=1024,scales=fp32,after=postjoin_head,weights=synthetic")
GATE_SMOKE = ("SDOV,GATE_SMOKE,experts=2,pairs=1024,codes=1024,scales=32,"
              "logits=3584,edge_bad=0,errors=0")
WATCH_CLEAR = 0x80039800
ORDER_CLEAR = 0x80039800
ORDER_PLANS = tuple(row.replace("/".join(GATED_NAMES), "/".join(ORDER_NAMES))
                    .replace(hex(GATED_CLEAR), hex(ORDER_CLEAR)) for row in GATED_PLANS) + (
    "SDOV,ORDER_PLAN,arms=forward0/reverse1/reverse2/forward3,a_offset=2448,b_offset=4896,"
    "gated=all,slots=ordinal,oracle=source",)
ORDER_SMOKE = ["SDOV,ORDER_SMOKE,experts=4,repeat_winners=56,repeat_bad=0,errors=0",
               "SDOV,GATE_SMOKE,experts=4,pairs=2048,codes=2048,scales=64,logits=7168,edge_bad=0,errors=0"]
LOOK_PLANS = tuple(row.replace("/".join(ORDER_NAMES), "/".join(LOOK_NAMES))
                   .replace("b_offset=4896", "b_offset=7344").replace("weights=synthetic", "weights=file_bytes")
                   for row in ORDER_PLANS[:3]) + (
    "SDOV,GATED_LOOK_PLAN,a_offset=4896,b_offset=7344,gated=all,cross_bundle=0",)
LOOK_SMOKE = [row.replace("ORDER_SMOKE", "LOOK_SMOKE") for row in ORDER_SMOKE]
WATCH_PLANS = tuple(row.replace("/".join(GATED_NAMES), "/".join(WATCH_NAMES))
                    .replace("recorder=off", "recorder=paired")
                    .replace(hex(GATED_CLEAR), hex(WATCH_CLEAR)) for row in GATED_PLANS) + (
                        "SDOV,GATED_WATCH_PLAN,control=0x09,vi_target=178,record=0101/1010",)
LOOK_WATCH_CLEAR = 0x8003a800
LOOK_WATCH_PLANS = tuple(row.replace("/".join(LOOK_NAMES), "/".join(LOOK_WATCH_NAMES))
                         .replace(hex(ORDER_CLEAR), hex(LOOK_WATCH_CLEAR))
                         .replace("recorder=off", "recorder=paired")
                         for row in LOOK_PLANS) + WATCH_PLANS[-1:]
TAIL_CLEAR = 0x8003aa00
TAIL_PLANS = tuple(row.replace("/".join(LOOK_NAMES), "/".join(TAIL_NAMES))
                   .replace(hex(ORDER_CLEAR), hex(TAIL_CLEAR))
                   .replace("recorder=off", "recorder=on") for row in LOOK_PLANS) + (
    "SDOV,GATED_WATCH_PLAN,control=0x09,vi_target=178,record=111111",
    "SDOV,TAIL_RELEASE_PLAN,min_count=" + "/".join(map(str, TAIL_MIN)) + ",idle_us=50")
BRIDGE_CLEAR = 0x8003aa00
BRIDGE_PLANS = tuple(row.replace("/".join(LOOK_NAMES), "/".join(BRIDGE_NAMES))
                     .replace(hex(ORDER_CLEAR), hex(BRIDGE_CLEAR))
                     .replace("recorder=off", "recorder=on")
                     .replace("cross_bundle=0", "cross_bundle=bridge") for row in LOOK_PLANS) + (
    "SDOV,GATED_WATCH_PLAN,control=0x09,vi_target=178,record=1111",
    "SDOV,BRIDGE_PLAN,from_band=27,to_band=28,head=12,bytes=52224,enabled=0110")
MID_CLEAR = 0x8003a200
MID_PLANS = tuple(row.replace("/".join(BRIDGE_NAMES), "/".join(MID_NAMES))
                  .replace(hex(BRIDGE_CLEAR), hex(MID_CLEAR))
                  .replace("enabled=0110", "enabled=1111") for row in BRIDGE_PLANS) + (
    "SDOV,MID_PLAN,from_band=33,to_band=34,tile=6,tiles=24,head=15,enabled=0110",)
FIELDS = ("total_count", "a_end", "a_consumer", "a_last_head", "b_pub", "b_first_head",
          "b_first_pi", "b_first_ready", "b_last_head", "b_first_wait", "head_gap",
          "tail_count", "consumer_count", "exposed_pi_count", "nested_count",
          "unmarked_count", "issue_count", "observe_count", "polls", "empty_polls", "look_count")
CHAIN_CLEAR = 0x8003aa00
CHAIN_WATCH_CLEAR = 0x8003a200
CHAIN_PLAN = ("SDOV,CHAIN_PLAN,arms=" + "/".join(CHAIN_NAMES) + ",windows=4896/7344/4896/7344,"
              "jobs=44,bands=112,pi=148,calls=2304,head=9,prefix_jobs=6,prefix_sectors=1382,"
              f"tail_jobs=5,poll_us=50,recorder=off,clear={CHAIN_CLEAR:#010x}")
CHAIN_FIELDS = ("b_end", "c_pub", "c_first_head", "c_first_pi", "c_first_ready",
                "c_end", "c_last_head", "d_pub", "d_first_head", "d_first_ready", "d_last_head")
CHAIN_WATCH_PLANS = (
    CHAIN_PLAN.replace("/".join(CHAIN_NAMES), "/".join(CHAIN_WATCH_NAMES))
    .replace("recorder=off", "recorder=0101/1010").replace(hex(CHAIN_CLEAR), hex(CHAIN_WATCH_CLEAR)),
    "SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=0101/1010")
CHAIN_SLOTS_CLEAR = 0x8003a200
CHAIN_SLOTS_CODE = 0x800ac1a0
CHAIN_SLOTS_RAM_MIN = 0xa00b3770
CHAIN_SLOTS_PLANS = (
    CHAIN_PLAN.replace("/".join(CHAIN_NAMES), "/".join(CHAIN_SLOTS_NAMES))
    .replace(hex(CHAIN_CLEAR), hex(CHAIN_SLOTS_CLEAR)),
    "SDOV,CHAIN_SLOTS_PLAN,full=4x1253376,slots=2x52224,guard=16,parity=global,chain=always")
CHAIN_LENGTH_CLEAR = 0x8003a200
CHAIN_LENGTH_CODE = 0x800ac1a0
CHAIN_LENGTH_PLANS = (
    CHAIN_PLAN.replace("/".join(CHAIN_NAMES), "/".join(CHAIN_LENGTH_NAMES))
    .replace(hex(CHAIN_CLEAR), hex(CHAIN_LENGTH_CLEAR)), CHAIN_SLOTS_PLANS[1],
    "SDOV,CHAIN_LENGTH_PLAN,order=1/2/3/4/4/3/2/1,mode=slots")
CHAIN_TILE_CLEAR = 0x8003a200
CHAIN_TILE_CODE = 0x800ae1a0
CHAIN_TILE_RAM_MIN = 0xa00b5790
CHAIN_TILE_PLANS = (
    CHAIN_PLAN.replace("/".join(CHAIN_NAMES), "/".join(CHAIN_TILE_NAMES))
    .replace(hex(CHAIN_CLEAR), hex(CHAIN_TILE_CLEAR)), CHAIN_SLOTS_PLANS[1],
    "SDOV,CHAIN_TILE_PLAN,inputs=512/2048,output=256,dmem=0/512/2560,"
    "scratch=1,fill=band,drain=band,order=serial/tile/tile/serial")
CHAIN_TILE_WATCH_CLEAR = 0x8003aa00
CHAIN_HOT_CLEAR = 0x8003aa00
CHAIN_HOT_PLANS = (
    CHAIN_PLAN.replace("/".join(CHAIN_NAMES), "/".join(CHAIN_HOT_NAMES))
    .replace("4896/7344/4896/7344,jobs=44", "7344/4896/7344/4896,jobs=33")
    .replace(hex(CHAIN_CLEAR), hex(CHAIN_HOT_CLEAR)), CHAIN_SLOTS_PLANS[1],
    CHAIN_TILE_PLANS[2].replace("serial/tile/tile/serial", "tile/tile/tile/tile"),
    "SDOV,CHAIN_HOT_PLAN,order=b/a/b/a,hot_cart=0x02400000,cold_cart=0x02000000,serial_band=28,early_band=0")
HOT_FIELDS = ("hot_end", "hot_heads", "cold_start", "cold_count", "first_post_lo", "first_post_hi",
              "first_cold_head", "first_cold_pi", "first_cold_ready", "first_cold_wait", "d_last_head")
CHAIN_TILE_WATCH_CODE = 0x800b01a0
CHAIN_TILE_WATCH_RAM_MIN = 0xa00b7790
PARTITION_CLEAR = 0x8003ae00
PARTITION_CODE = 0x800b01a0
PARTITION_RAM_MIN = 0xa00b7790
PARTITION_PLANS = (
    "SDOV,CHAIN_PLAN,arms=" + "/".join(PARTITION_NAMES) +
    ",windows=4896/7344/4896/7344,jobs=44/40/40,bands=112,pi=148,calls=2304,head=9/8/8,"
    "prefix_jobs=6,prefix_sectors=1382/1424/1479,tail_jobs=5/4/4,poll_us=50,recorder=111111,"
    f"clear={PARTITION_CLEAR:#010x}", CHAIN_SLOTS_PLANS[1],
    CHAIN_TILE_PLANS[2].replace("serial/tile/tile/serial", "tile/tile/tile/tile/tile/tile"),
    "SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=111111",
    "SDOV,CHAIN_PARTITION_PLAN,variants=hybrid/compact/aligned,parts=102+8x256+230+68/144+9x256/204+8x255+204")
PHASE_PLANS = (
    "SDOV,CHAIN_PLAN,arms=" + "/".join(PHASE_NAMES) +
    ",windows=4896/7344/4896/7344,jobs=40/40/40/40,bands=112,pi=148,calls=2304,head=8/8/8/8,"
    "prefix_jobs=6,prefix_sectors=1424/1440/1456/1484,tail_jobs=4/4/4/4,poll_us=50,recorder=11111111,"
    f"clear={PARTITION_CLEAR:#010x}", CHAIN_SLOTS_PLANS[1],
    CHAIN_TILE_PLANS[2].replace("serial/tile/tile/serial", "/".join(["tile"]*8)),
    "SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=11111111",
    "SDOV,CHAIN_PHASE_PLAN,k=144/160/176/204,center=8x256,tail=400-k,jobs=10")
CHAIN_PROBE_CLEAR = 0x8003aa00
DISTINCT_CLEAR = 0x8003ae00
DISTINCT_CODE = 0x800b01a0
DISTINCT_RAM_MIN = 0xa00b7790
DISTINCT_PLANS = (
    "SDOV,CHAIN_PLAN,arms=" + "/".join(DISTINCT_NAMES) +
    ",windows=9792/12240/14688/17136,jobs=40,bands=112,pi=148,calls=2304,head=8,"
    "prefix_jobs=6,prefix_sectors=1424/1440,tail_jobs=4,poll_us=50,recorder=1111,"
    f"clear={DISTINCT_CLEAR:#010x}", CHAIN_SLOTS_PLANS[1],
    CHAIN_TILE_PLANS[2].replace("serial/tile/tile/serial", "all-tile"),
    "SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=1111",
    "SDOV,CHAIN_DISTINCT_PLAN,sources=c/d/e/f,windows=9792/12240/14688/17136,"
    "k=144/160/160/144,center=8x256,tail=400-k,jobs=10,slice=6/4")
RESIDENT_CLEAR = 0x80039800
RESIDENT_CODE = 0x800ae1a0
RESIDENT_RAM_MIN = 0xa00b5790
PREFIX_CLEAR = 0x80039400
PREFIX_CODE = 0x800ae1a0
PREFIX_RAM_MIN = 0xa00b5790
RESIDENT_WATCH_CLEAR = 0x80039000
RESIDENT_WATCH_CODE = 0x800ac1a0
RESIDENT_WATCH_RAM_MIN = 0xa00b3790
ALL_HOT_CLEAR = 0x8003a800
ALL_HOT_CODE = 0x800ac1a0
ALL_HOT_RAM_MIN = 0xa00b3790
RESIDENT_PLANS = (
    "SDOV,CHAIN_PLAN,arms=" + "/".join(RESIDENT_NAMES) +
    ",windows=4896/7344/4896/7344,jobs=40,bands=112,pi=148,calls=2304,head=8,"
    "prefix_jobs=6,prefix_sectors=1424,tail_jobs=4,poll_us=50,recorder=off,"
    f"clear={RESIDENT_CLEAR:#010x}", CHAIN_SLOTS_PLANS[1],
    CHAIN_TILE_PLANS[2].replace("serial/tile/tile/serial", "all-tile"),
    "SDOV,CHAIN_RESIDENT_PLAN,arms=" + "/".join(RESIDENT_NAMES) +
    ",preload_base=1536,preload_down=1024,dmem=0/1536/3584,pc=0/8/16,preloads=4/4")
PREFIX_PLANS = tuple(
    p.replace("/".join(RESIDENT_NAMES), "/".join(PREFIX_NAMES))
     .replace("jobs=40,", "jobs=40/39/39/40,")
     .replace(hex(RESIDENT_CLEAR), hex(PREFIX_CLEAR)) for p in RESIDENT_PLANS
) + (f"SDOV,CHAIN_PREFIX_PLAN,cart={PREFIX_CART:#010x},sectors=256,first_jobs=10/9/9/10,"
     "first_sectors=2448/2192/2192/2448,head=8",)
RESIDENT_WATCH_PLANS = tuple(
    p.replace("/".join(RESIDENT_NAMES), "/".join(RESIDENT_WATCH_NAMES))
     .replace("recorder=off", "recorder=0101/1010")
     .replace(hex(RESIDENT_CLEAR), hex(RESIDENT_WATCH_CLEAR)) for p in RESIDENT_PLANS
) + ("SDOV,CHAIN_WATCH_PLAN,band=0,control=0x0b,record=0101/1010",)
ALL_HOT_PLANS = (
    "SDOV,CHAIN_PLAN,arms=" + "/".join(RESIDENT_NAMES) +
    ",windows=4896/7344/4896/7344,jobs=0,bands=112,pi=148,calls=2304,head=0,"
    "prefix_jobs=0,prefix_sectors=0,tail_jobs=0,poll_us=0,recorder=off,"
    f"clear={ALL_HOT_CLEAR:#010x}", *RESIDENT_PLANS[1:],
    "SDOV,CHAIN_ALL_HOT_PLAN,cart=" + "/".join(f"{addr:#010x}" for addr in HOT_BASES) +
    ",load=once,guard=16,mode=6")
BALANCE_CLEAR = 0x80039800
BALANCE_CODE = 0x800ae1a0
BALANCE_RAM_MIN = 0xa00b5790
BALANCE_PLANS = (
    "SDOV,CHAIN_PLAN,arms=" + "/".join(BALANCE_NAMES) +
    ",windows=4896/7344/4896/7344,jobs=44/40/40,bands=112,pi=148,calls=2304,head=9/8/8,"
    "prefix_jobs=6,prefix_sectors=1382/1424/1440,tail_jobs=5/4/4,poll_us=50,recorder=off,"
    f"clear={BALANCE_CLEAR:#010x}", CHAIN_SLOTS_PLANS[1],
    CHAIN_TILE_PLANS[2].replace("serial/tile/tile/serial", "all-tile"),
    "SDOV,CHAIN_BALANCE_PLAN,blocks=" + "/".join(BALANCE_BLOCKS) + ",kinds=hybrid/k144/k160,cases=18")
CHAIN_PROBE_CODE = 0x800b01a0
CHAIN_PROBE_RAM_MIN = 0xa00b7790
CHAIN_PROBE_PLANS = (
    CHAIN_PLAN.replace("/".join(CHAIN_NAMES), "/".join(CHAIN_PROBE_NAMES))
    .replace(hex(CHAIN_CLEAR), hex(CHAIN_PROBE_CLEAR)), CHAIN_SLOTS_PLANS[1],
    CHAIN_TILE_PLANS[2].replace("serial/tile/tile/serial", "tile/tile/tile/tile/tile/tile"),
    "SDOV,CHAIN_PROBE_PLAN,one=89/90/37,gate_tile=12,down_tile=6")
CHAIN_TILE_WATCH_PLANS = (
    CHAIN_TILE_PLANS[0].replace("/".join(CHAIN_TILE_NAMES), "/".join(CHAIN_TILE_WATCH_NAMES))
    .replace("recorder=off", "recorder=0101/1010").replace(hex(CHAIN_TILE_CLEAR), hex(CHAIN_TILE_WATCH_CLEAR)),
    CHAIN_TILE_PLANS[1], CHAIN_TILE_PLANS[2], CHAIN_WATCH_PLANS[1])


def _prefill(rows, name, file, ordinal=None):
    p = sd.record(next(rows, ""), "PREFILL", "case bundle source_lba sectors chunk tail reads bad ok")
    source = file.setdefault("source_lba", p["source_lba"])
    delta = source - file["lba"]
    if (not 0 < delta <= 2448-128 or delta % 128 == 0 or
            p != dict(case=name, bundle=ordinal or file["bundle"], source_lba=source, sectors=2448,
                      chunk=128, tail=16, reads=20, bad=0, ok=1)):
        raise ValueError("unverified, changed or self-matching bundle prefill")


def _preflight(rows, gated, active=False):
    """The gated pair always rechecks +4896, even when offset zero qualifies."""
    checks = []
    for offset in ((7344,) if active else (0, 4896)):
        item = sd.record(next(rows, ""), "SLICE_PREFLIGHT", "offset whole checked")
        if (item["offset"] != offset or item["whole"] > JOBS or (active and not item["checked"]) or
                item["checked"] not in (0, 1) or (not item["checked"] and
                                                   (offset == 0 or item["whole"]))):
            raise ValueError("invalid slice preflight")
        checks.append(item)
        if not gated and item["checked"] and not item["whole"]:
            break
    return checks


def _distinct_preflight(rows):
    """The FAT allocation can have a break between windows, never inside one."""
    pre = dict(whole=0, transitions=[])
    mapped = {}
    for src, dst in zip(DISTINCT_SOURCES, DISTINCT_SOURCES[1:]):
        prefix = f"SDOV,CHAIN_DISTINCT_PREFLIGHT,from={src},to={dst},"
        line = next(rows, "")
        if not line.startswith(prefix):
            raise ValueError("missing adjacent file-window comparison")
        fields = sd.record("SDOV,MAP,"+line[len(prefix):], "MAP", "from_lba to_lba whole checked")
        if fields["checked"] != 1 or fields["whole"] > 20:
            raise ValueError("invalid distinct-window descriptor counts")
        for key, label in (("from_lba", src), ("to_lba", dst)):
            lba = fields[key]
            if (not 0 < lba <= 2**32-2448 or mapped.setdefault(label, lba) != lba
                    or any(abs(base-lba) < 2448 for k, base in mapped.items() if k != label)):
                raise ValueError("overlapping or inconsistent file windows")
        pre["whole"] += fields["whole"]
        pre["transitions"].append(dict(source=src, target=dst, **fields))
    for label, offset in zip(DISTINCT_SOURCES, DISTINCT_OFFSETS):
        pre[label+"_offset"] = offset
        pre[label+"_lba"] = mapped[label]
    return pre


def _oracle(rows, kind=None, transition=0):
    relative = 0
    descriptors = []
    cuts = CHAIN_CUTS[kind] if kind else SECTORS
    for job, sectors in enumerate(cuts, (transition or 1)*len(cuts)):
        line = next(rows, "")
        if transition:
            a, b = DISTINCT_SOURCES[transition-1:transition+1]
            prefix = f"SDOV,SLICE_ORACLE,from={a},to={b},"
            if not line.startswith(prefix):
                raise ValueError("wrong source transition in slice proof")
            line = "SDOV,SLICE_ORACLE,"+line[len(prefix):]
        r = sd.record(line, "SLICE_ORACLE",
                      ("kind " if kind else "") + "job first sectors equal different")
        if r.get("kind") != kind:
            raise ValueError("wrong partition oracle")
        if ((r["job"], r["first"], r["sectors"]) != (job, relative, sectors) or
                not r["different"] or r["equal"]+r["different"] != sectors):
            raise ValueError("stale descriptor cannot be distinguished from predecessor")
        relative += sectors
        descriptors.append(r)
    return descriptors


def _order_layout(rows, slot_base):
    layout = sd.record(next(rows, ""), "ORDER_LAYOUT", "ram0 ram1 code0 scale0 code1 scale1")
    a, b = layout["ram0"], layout["ram1"]
    if ((a | b) & 4095 or abs(b-a) < 2448*512+32 or min(a,b) < 0xa00a6000
            or max(a,b)+2448*512+16 > 0xa0800000
            or (layout["code0"], layout["scale0"], layout["code1"], layout["scale1"]) !=
            tuple(slot_base + offset for offset in (0x1a0, 0x5a0, 0xde0, 0x11e0))):
        raise ValueError("wrong operand slots or overlapping RDRAM order buffers")
    return layout


def _order_sources(rows, name, layout, files):
    order = files[::-1] if name.startswith("reverse") else files
    for i, f in enumerate(order):
        if next(rows, "") != (f"SDOV,ORDER_SRC,case={name},ordinal={i},source={f['bundle']},"
                              f"offset={f['offset']},lba={f['lba']},ram={layout[f'ram{i}']:#010x},"
                              f"cart={sd.BASE:#010x}"):
            raise ValueError("source order, staging or fixed weight destination changed")
    # The prefill label is by ordinal. The poison window belongs to the file.
    _prefill(rows, name, order[0], ordinal="a")
    return [f["bundle"] for f in order]


def _chain_buffers(rows, name, *, tile=False, watch=False, all_hot=False, distinct=False, handoff=None):
    """Read only the current case's live allocations, with both guards included."""
    first = CHAIN_TILE_WATCH_RAM_MIN if watch else CHAIN_TILE_RAM_MIN if tile else CHAIN_SLOTS_RAM_MIN
    if handoff:
        first = (handoff.WATCH_RAM_MIN if watch else
                 handoff.TABLE_RAM_MIN if name in handoff.TABLE_NAMES else handoff.RAM_MIN)
    elif name in CHAIN_PROBE_NAMES:
        first = CHAIN_PROBE_RAM_MIN
    elif distinct:
        first = DISTINCT_RAM_MIN
    elif name in PARTITION_NAMES or name in PHASE_NAMES:
        first = PARTITION_RAM_MIN
    elif name in BALANCE_NAMES:
        first = BALANCE_RAM_MIN
    elif name in PREFIX_NAMES:
        first = PREFIX_RAM_MIN
    elif name in RESIDENT_WATCH_NAMES:
        first = ALL_HOT_RAM_MIN if all_hot else RESIDENT_WATCH_RAM_MIN if watch else RESIDENT_RAM_MIN
    mode = "slots" if name in CHAIN_LENGTH_NAMES or tile else name[:-1]
    count, size = (4, ENDS[-1]) if mode == "full" else (2, max(sd.SIZES))
    if next(rows, "") != (f"SDOV,CHAIN_BUFFERS,case={name},mode={mode},count={count},"
                          f"bytes={size},total={count*size},oracle={ENDS[-1]}"):
        raise ValueError("incorrect active RDRAM allocation plan")
    addresses = []
    for i in range(count):
        r = sd.record(next(rows, ""), "CHAIN_BUFFER", "case index ram bytes")
        addr = r["ram"]
        if (r != dict(case=name, index=i, ram=addr, bytes=size) or addr % 4096 or
                not first+4096 <= addr <= 0xa0800000-size-16 or
                any(abs(addr-other) < size+4096+16 for other in addresses)):
            raise ValueError("misaligned or overlapping active RDRAM buffers")
        addresses.append(addr)
    return dict(mode=mode, count=count, bytes=size, total=count*size, oracle=ENDS[-1],
                addresses=addresses, requested_bytes=count*(4096+size+16))


def _chain_destinations(rows, name, buffers, transfers, cpu, source_address):
    """Match all RAM ranges to their owner in buffered event order.

    A nested prefix is printed after the current consumer, despite starting
    before it. The shared timing verifier already checks the launch and join.
    """
    addrs = buffers["addresses"]
    slots = buffers["mode"] == "slots"
    previous = [None]*len(addrs)
    incoming = iter(transfers)
    for band, consume in enumerate(cpu):
        slot = band % 2 if slots else band // BANDS
        start = sum(sd.SIZES[:band % BANDS])
        base = addrs[slot] + (0 if slots else start)
        size = consume["bytes"]
        done = 0
        while done < size:
            p = next(incoming, None)
            within = p.get("band_offset", done) if p else done
            if (p is None or p["index"] != band or p["offset"] != source_address(band // BANDS, start+within)
                    or p["bytes"]+done > size):
                raise ValueError("incorrect destination split")
            r = sd.record(next(rows, ""), "CHAIN_DEST", "case kind band part ram bytes")
            if r != dict(case=name, kind="pi", band=band, part=p["part"],
                         ram=base+within, bytes=p["bytes"]):
                raise ValueError("misaddressed PI destination")
            if (slots and previous[slot] is not None and p.get("launch_lo", p["start"]) < previous[slot]
                    or p["end"] > consume["start"]):
                raise ValueError("PI overlaps live RDRAM consumer")
            p["ram"] = r["ram"]
            done += p["bytes"]
        r = sd.record(next(rows, ""), "CHAIN_DEST", "case kind band part ram bytes")
        if r != dict(case=name, kind="rsp", band=band, part=0, ram=base, bytes=size):
            raise ValueError("incorrect consumer slot")
        consume["ram"] = r["ram"]
        previous[slot] = consume["end"]
    if next(incoming, None) is not None:
        raise ValueError("unconsumed PI destination")


def _slot_checks(rows, name, windows):
    retained = []
    for i in range(2):
        r = sd.record(next(rows, ""), "SLOT_CHECK",
                      "case slot band tail_band retained_bad tail_bad guard_bad")
        if r != dict(case=name, slot=i, band=windows*BANDS-2+i, tail_band=(windows-1)*BANDS+14+i,
                     retained_bad=0, tail_bad=0, guard_bad=0):
            raise ValueError("incorrect final slot prefix, tail or guards")
        retained.append(r)
    return retained


def _hot_report(rows, name, origin, pubs, cpu, pi, polls, drained, heads, observed, ready):
    """Separate hot work, the post-consume read, and the three cold experts."""
    first = pubs[0]
    end = cpu[BANDS-1]["end"]
    final = cpu[-1]["end"]
    early = name.startswith("early")
    r = sd.record(next(rows, ""), "CHAIN_HOT",
                  "case mode hot_start hot_end cold_start cold_end post_band post_lo post_hi hot_pi cold_pi")
    cold_start = (r["cold_start"]-origin) & sd.MASK
    # First cold dispatch occurs after the ordinary hot drain poll, when
    # outstanding. In early mode this dispatch can itself require a poll.
    limit = first["start"] if not early else min(
        [pi[37]["start"]] + [p["lo"] for p in polls if p["lo"] >= drained])
    if not drained <= cold_start <= limit or r != dict(
            case=name, mode=name[:-1], hot_start=origin, hot_end=(origin+end) & sd.MASK,
            cold_start=r["cold_start"], cold_end=(origin+final) & sd.MASK,
            post_band=first["band"], post_lo=(origin+first["start"]) & sd.MASK,
            post_hi=(origin+first["end"]) & sd.MASK, hot_pi=37, cold_pi=111):
        raise ValueError("incorrect hot interval, first cold release or transfer counts")
    return dict(hot_end=end, hot_heads=heads, cold_start=cold_start, cold_count=final-cold_start,
                first_post_lo=first["start"], first_post_hi=first["end"], first_cold_head=observed[0],
                first_cold_pi=pi[37]["start"], first_cold_ready=ready[BANDS],
                first_cold_wait=ready[BANDS]-end, d_last_head=observed[-1])


def _chain_activation(rows, name, origin, kernel, cpu, gates, force_resident=False):
    """Selection precedes CASE. Uploads are children of RSP and GATE, never additive."""
    arm = "resident" if force_resident or name in PREFIX_NAMES else name[:-1]
    earlier, later = ((origin-kernel[k]) & sd.MASK for k in ("lo", "hi"))
    if (kernel["case"] != name or kernel["mode"] != arm or
            not later < earlier < 2**31 or kernel["total"] != earlier-later):
        raise ValueError("invalid chain kernel mode or selection interval")
    preloads = []
    if arm == "resident":
        for ordinal, gate in enumerate(gates):
            for kind, size, parent in (("base", 1536, cpu[ordinal*BANDS]), ("down", 1024, gate)):
                r = sd.record(next(rows, ""), "CHAIN_ACT", "case ordinal kind lo hi bytes")
                a, b = ((r[k]-origin) & sd.MASK for k in ("lo", "hi"))
                if ((r["case"], r["ordinal"], r["kind"], r["bytes"]) != (name, ordinal, kind, size)
                        or not parent["start"] <= a < b <= parent["end"]):
                    raise ValueError("incorrect resident preload or timing outside parent interval")
                preloads.append(dict(ordinal=ordinal, kind=kind, bytes=size, start=a, end=b, count=b-a))
    return dict(kernel=kernel, kernel_count=kernel["total"], kernel_gap=later, preloads=preloads,
                base_count=sum(p["count"] for p in preloads if p["kind"] == "base"),
                down_count=sum(p["count"] for p in preloads if p["kind"] == "down"))


def _chain_tile(rows, name, hot=False):
    # Counts describe issue order. They give no length for the actual overlap.
    tiled = CHAIN_PROBE_NAMES + PARTITION_NAMES + PHASE_NAMES + BALANCE_NAMES + RESIDENT_WATCH_NAMES + PREFIX_NAMES
    mode = "tile" if hot or name in tiled or name in DISTINCT_NAMES else name[:-1]
    per_band = [24]*16 + [16]*12
    calls, bands = 4*sum(per_band), 4*len(per_band)
    early = calls-bands if mode == "tile" else 0
    if next(rows, "") != (f"SDOV,CHAIN_TILE,case={name},mode={mode},launches={calls},reads={calls},"
                          f"early={early},fills={bands},drains={bands},ok=1"):
        raise ValueError("incorrect SP launch, result or band drain count")
    return dict(mode=mode, launches=calls, reads=calls, early=early, fills=bands, drains=bands)


def verify_chain(lines, watch=None, *, slots=False, length=False, tile=False, probes=False, hot=False,
                 partition=False, phase_cuts=False, balance=False, resident=False, all_hot=False,
                 distinct=False, prefix=False, handoff=None, rank=False, depth_sweep=False, long_first=False,
                 choice=False, range_release=False, table=False):
    rows = _PeekRows(lines) if probes or handoff else iter(lines)
    resident = resident or prefix or bool(handoff)
    phase_cuts = phase_cuts or distinct
    partition = partition or phase_cuts or balance or resident
    if all_hot:
        tile = slots = resident = True
        names, plans, clear = RESIDENT_NAMES, ALL_HOT_PLANS, ALL_HOT_CLEAR
    elif resident:
        tile = slots = True
        if handoff:
            names = handoff.RANK_NAMES if rank else handoff.NAMES
            clear = handoff.TABLE_CLEAR if table else PREFIX_CLEAR
            if depth_sweep:
                names = (handoff.TABLE_NAMES if table else handoff.RANGE_NAMES if range_release else
                         handoff.CHOICE_NAMES if choice else
                         handoff.LONG_NAMES if long_first else handoff.DEPTH_NAMES)
            if watch:
                names = handoff.WATCH_NAMES
            lengths = "/".join(str(handoff.demand(name)) for name in names)
            plans = tuple(p.replace("/".join(PREFIX_NAMES), "/".join(names))
                          .replace(hex(PREFIX_CLEAR), hex(clear))
                          .replace("40/39/39/40", lengths)
                          for p in PREFIX_PLANS[:-1]) + (handoff.TABLE_PLANS if table else
                                                         handoff.RANGE_PLANS if range_release else
                                                         handoff.CHOICE_PLANS if choice else
                                                         handoff.LONG_PLANS if long_first else
                                                         handoff.DEPTH_PLANS if depth_sweep else
                                                         handoff.RANK_PLANS if rank else (handoff.PLAN,))
            if watch:
                plans = tuple(p.replace("recorder=off","recorder="+handoff.WATCH_PATTERN)
                              for p in plans[:-len(handoff.RANK_PLANS)]) + handoff.WATCH_PLANS
        elif prefix:
            names, plans, clear = PREFIX_NAMES, PREFIX_PLANS, PREFIX_CLEAR
        elif watch:
            names, plans, clear = RESIDENT_WATCH_NAMES, RESIDENT_WATCH_PLANS, RESIDENT_WATCH_CLEAR
        else:
            names, plans, clear = RESIDENT_NAMES, RESIDENT_PLANS, RESIDENT_CLEAR
        layouts = {"k144": CHAIN_CUTS["k144"]}
    elif distinct:
        tile = slots = True
        names, plans, clear = DISTINCT_NAMES, DISTINCT_PLANS, DISTINCT_CLEAR
        layouts = {key: PHASE_CUTS[key] for key in ("k144", "k160")}
    elif balance:
        tile = slots = True
        names, plans, clear = BALANCE_NAMES, BALANCE_PLANS, BALANCE_CLEAR
        layouts = {kind: CHAIN_CUTS[kind] for kind in BALANCE_KIND.values()}
    elif partition:
        tile = slots = True
        clear = PARTITION_CLEAR
        names, plans, layouts = ((PHASE_NAMES, PHASE_PLANS, PHASE_CUTS) if phase_cuts else
                                 (PARTITION_NAMES, PARTITION_PLANS, PARTITIONS))
    elif hot:
        tile = slots = True
        names, plans, clear = CHAIN_HOT_NAMES, CHAIN_HOT_PLANS, CHAIN_HOT_CLEAR
    elif probes:
        tile = slots = True
        names, plans, clear = CHAIN_PROBE_NAMES, CHAIN_PROBE_PLANS, CHAIN_PROBE_CLEAR
    elif tile:
        slots = True
        if watch:
            names, plans, clear = CHAIN_TILE_WATCH_NAMES, CHAIN_TILE_WATCH_PLANS, CHAIN_TILE_WATCH_CLEAR
        else:
            names, plans, clear = CHAIN_TILE_NAMES, CHAIN_TILE_PLANS, CHAIN_TILE_CLEAR
    elif length:
        slots = True
        names, plans, clear = CHAIN_LENGTH_NAMES, CHAIN_LENGTH_PLANS, CHAIN_LENGTH_CLEAR
    elif slots:
        names, plans, clear = CHAIN_SLOTS_NAMES, CHAIN_SLOTS_PLANS, CHAIN_SLOTS_CLEAR
    elif watch:
        names, plans, clear = CHAIN_WATCH_NAMES, CHAIN_WATCH_PLANS, CHAIN_WATCH_CLEAR
    else:
        names, plans, clear = CHAIN_NAMES, (CHAIN_PLAN,), CHAIN_CLEAR
    offset = DISTINCT_OFFSETS[0] if distinct else 4896
    scratch = handoff.SCRATCH if handoff else sd.BASE
    boot = sd.BOOT.replace(f"{sd.BASE:#010x}", f"{scratch:#010x}")
    header = (boot, sd.EXTENT_PLAN, f"SDOV,WINDOW,offset={offset},sectors=2448", *plans)
    if any(next(rows, "") != expected for expected in header):
        raise ValueError("incorrect four-expert plan")
    pre = None
    if distinct and len(lines) > len(header) and lines[len(header)].startswith("SDOV,CHAIN_DISTINCT_PREFLIGHT,"):
        pre = _distinct_preflight(rows)
        if pre["whole"]:
            if list(rows) != [f"SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs={pre['whole']}",
                              "SDOV,UNSUPPORTED,reason=identical_descriptor", sd.FALLBACK]:
                raise ValueError("indistinguishable descriptors cannot be timed")
            return dict(mode="fallback", reason="identical_descriptor", timing_usable=False, preflight=pre)
    elif distinct and lines[len(header):] == ["SDOV,CHAIN_DISTINCT_UNSUPPORTED,reason=poison,source=c",
                                             "SDOV,UNSUPPORTED,reason=gated_window_unavailable", sd.FALLBACK]:
        return dict(mode="fallback", reason="poison", timing_usable=False)
    elif all_hot and lines[-1] != sd.FALLBACK:
        pre = sd.record(next(rows, ""), "HOT_PREFLIGHT", "a_offset b_offset a_lba b_lba sectors contiguous block")
        if (not 4896 < pre["a_lba"] == pre["b_lba"]-2448 <= 2**32-4896 or
                (pre["a_offset"], pre["b_offset"], pre["sectors"], pre["contiguous"], pre["block"])
                != (4896, 7344, 2448, 1, 1)):
            raise ValueError("invalid hot input windows")
    elif (not distinct and not all_hot and len(lines) > len(header)
          and lines[len(header)].startswith("SDOV,CHAIN_PREFLIGHT,")):
        pre = sd.record(next(rows), "CHAIN_PREFLIGHT", "a_offset b_offset a_lba b_lba whole checked")
        if ((pre["a_offset"], pre["b_offset"], pre["checked"]) != (4896, 7344, 1) or
                not 4896 < pre["a_lba"] == pre["b_lba"]-2448 <= 2**32-4896 or
                pre["whole"] > (sum(map(len, layouts.values())) if partition else JOBS)):
            raise ValueError("inconsistent chain window preflight")
        if pre["whole"]:
            if list(rows) != [f"SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs={pre['whole']}",
                              "SDOV,UNSUPPORTED,reason=identical_descriptor", sd.FALLBACK]:
                raise ValueError("cannot use identical descriptors for single-stage timing")
            return dict(mode="fallback", reason="identical_descriptor", timing_usable=False, preflight=pre)
    if lines[-1] == sd.FALLBACK:
        reason = sd.record(next(rows, ""), "UNSUPPORTED", "reason")["reason"]
        smoke = [sd.RSP_RAW]*3 + [sd.CACHE_SMOKE,
                 "SDOV,LOOK_SMOKE,experts=8,repeat_winners=112,repeat_bad=0,errors=0",
                 "SDOV,GATE_SMOKE,experts=8,pairs=4096,codes=4096,scales=128,logits=14336,edge_bad=0,errors=0",
                 sd.RSP_SMOKE]
        if tile:
            gated = smoke[4:6]
            smoke = smoke[:4]
            schedules = (("tile", 4384), ("resident", 4384)) if resident else (("serial", 0), ("tile", 4384))
            for mode, early in schedules:
                if not resident:
                    smoke.append(sd.RSP_RAW)
                smoke.extend(gated)
                if probes:
                    smoke.append(f"SDOV,CHAIN_PROBE_SMOKE,mode={mode},gate={128 if early else 0},"
                                 f"down={96 if early else 0},errors=0")
                smoke.append(f"SDOV,CHAIN_TILE_SMOKE,mode={mode},launches=4608,reads=4608,"
                             f"early={early},fills=224,drains=224,errors=0")
            smoke.append(sd.RSP_SMOKE)
        if reason == "gated_window_unavailable":
            smoke = []
        elif reason not in sd.REASONS:
            raise ValueError("unknown chain fallback")
        if pre or list(rows) != smoke+[sd.FALLBACK]:
            raise ValueError("inconsistent four-expert fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False)
    if pre is None:
        raise ValueError("missing chain preflight")
    files, layout = [], []
    sources = DISTINCT_SOURCES if distinct else "baba" if hot else "abab"
    for j, bundle in enumerate(sources if distinct else "abcd"):
        source = sources[j]
        f = sd.record(next(rows, ""), "FILE", "bundle lba sectors offset cart contiguous block")
        if f != dict(bundle=bundle, lba=pre[source+"_lba"], sectors=2448, offset=pre[source+"_offset"],
                     cart=HOT_BASES[j] if all_hot else HOT_CART if hot and not j else scratch, contiguous=1, block=1):
            raise ValueError("incorrect chain file, extent or cart address")
        files.append(f)
    if distinct:
        oracles, oracle = {}, []
        for j in range(1, 4):
            transition = sources[j-1:j+1]
            pair = oracles[transition] = {k: _oracle(rows, k, j) for k in layouts}
            if len({sum(r["equal"] for r in group) for group in pair.values()}) != 1:
                raise ValueError("partition changed adjacent sector equality")
            oracle.extend(pair["k144"])
    elif partition:
        oracles = {kind: _oracle(rows, kind) for kind in layouts}
        oracle = next(iter(oracles.values()))
        if len({sum(r["equal"] for r in group) for group in oracles.values()}) != 1:
            raise ValueError("partition changed the file overlap")
    else:
        oracle = [] if all_hot else _oracle(rows)
    if not partition and not all_hot and next(rows, "") != "SDOV,EXTENT,kind=hybrid,jobs=11":
        raise ValueError("missing chain extent")
    if table:
        landing = handoff.table_pages(rows, pre["a_lba"])
    elif handoff:
        landing = handoff.pages(rows, pre["a_lba"], handoff.DEPTH_OFFSETS if depth_sweep else handoff.OFFSETS)
    for j in range(4):
        slot = sd.record(next(rows, ""), "CHAIN_LAYOUT", "ordinal ram code scale")
        ram = slot["ram"]
        code = (handoff.WATCH_CODE if handoff and watch else handoff.CODE if handoff else
                PREFIX_CODE if prefix else ALL_HOT_CODE if all_hot else
                RESIDENT_WATCH_CODE if resident and watch else
                RESIDENT_CODE if resident else BALANCE_CODE if balance else
                DISTINCT_CODE if distinct else PARTITION_CODE if partition else
                CHAIN_PROBE_CODE if probes else
                CHAIN_TILE_WATCH_CODE if tile and watch else CHAIN_TILE_CODE if tile else
                CHAIN_LENGTH_CODE if length else CHAIN_SLOTS_CODE if slots else
                0x800aa1a0 if watch else 0x800a81a0) + j*0xc40
        first_ram = 0xa00b1780 if watch else 0xa00ab010
        if slot != dict(ordinal=j, ram=ram, code=code, scale=code+1024):
            raise ValueError("incorrect linked chain activation layout")
        if slots and ram:
            raise ValueError("unexpected destination before per-arm allocation")
        if not slots and (ram % 4096 or not first_ram <= ram <= 0xa0800000-ENDS[-1]-16 or
                          any(abs(ram-p["ram"]) < ENDS[-1]+32 for p in layout)):
            raise ValueError("incorrect linked operands or overlapping guarded destinations")
        layout.append(slot)
    if all_hot:
        _hot_slot_checks(rows, "stage", "load", files)
    cases, activity = [], {}
    for i, name in enumerate(names):
        count = CHAIN_LENGTHS[i] if length else 4
        if partition:
            kind = "k144" if resident else BALANCE_KIND[name[0]] if balance else name[:-1].removesuffix("_")
            cuts = layouts[kind]
            n = len(cuts)
            if balance:
                header = f"CHAIN_BALANCE,case={name},kind={kind},block={i//6},parts={BALANCE_PARTS[kind]}"
            elif phase_cuts:
                header = f"CHAIN_PHASE,case={name},kind={kind},k={cuts[0]},tail={cuts[-1]}"
            else:
                header = f"CHAIN_PARTITION,case={name},kind={kind}"
            total_jobs = (handoff.depth(name)+handoff.demand(name) if handoff else
                          4*n-int(prefix and name.startswith("pin")))
            if (next(rows, "") != f"SDOV,EXTENT,kind={kind},jobs={n}" or
                    next(rows, "") != (f"SDOV,{header},jobs={n},"
                                       f"total_jobs={total_jobs},"
                                       f"head={n-2},prefix_jobs={FIRST_JOBS},"
                                       f"prefix_sectors={sum(cuts[:FIRST_JOBS])},tail_jobs={n-FIRST_JOBS}")):
                raise ValueError("incorrect partition or release geometry")
        if length and next(rows, "") != (f"SDOV,CHAIN_LENGTH,case={name},experts={count},jobs={count*JOBS},"
                                         f"bands={count*BANDS},pi={count*37},calls={count*576}"):
            raise ValueError("wrong chain length or work count")
        buffers = _chain_buffers(rows, name, tile=tile, watch=bool(watch), all_hot=all_hot,
                                 distinct=distinct, handoff=handoff) if slots else None
        if all_hot:
            _hot_slot_checks(rows, name, "before", files)
        else:
            _prefill(rows, name, files[1 if hot else 0])
        if hot:
            for phase in ("before", "after"):
                if next(rows, "") != (f"SDOV,HOT_CHECK,case={name},phase={phase},ordinal=0,source=b,"
                                      f"lba={files[0]['lba']},cart={HOT_CART:#010x},sectors=2448,"
                                      "bytes_bad=0,guard_bad=0,ok=1"):
                    raise ValueError("hot payload, cart address or guard mismatch")
        if prefix:
            _prefix_check(rows, name, "before", files[0])
        if handoff:
            early = handoff.read(rows, name)
        kernel = sd.record(next(rows, ""), "CHAIN_KERNEL", "case mode lo hi total") if resident else None
        if tile:
            tile_counts = _chain_tile(rows, name, hot or bool(handoff))
        cases.append(_case(rows, name, list(sources[:count]), active=True, buffers=buffers,
                           probes=probes, hot=hot, geometry=kind if partition else None, kernel=kernel,
                           hot_slots=files if all_hot else None, prefix_file=files[0] if prefix else None,
                           handoff=handoff))
        if handoff:
            handoff.finish(cases[-1], early)
        if balance:
            cases[-1].update(block=i//6, position=i%6)
        if tile:
            cases[-1]["sp"] = tile_counts
        if length:
            c = cases[-1]
            c.update(arm=f"len{count}", experts=count, final_head=c["observed_ticks"][-1])
        if watch:
            watch(rows, cases[-1], i)
        for src, stats in cases[-1]["upstream"].items():
            if activity.setdefault(src, stats) != stats:
                raise ValueError("different upstream activity across chain arms")
    terminal = f"SDOV,END,mode=image_c,cases={len(names)},errors=0"
    if list(rows) != [terminal]:
        raise ValueError("wrong four-expert terminal")
    extra = dict(preflight=pre, oracle=oracle, layout=layout)
    if partition:
        extra["oracle"] = oracles
    if balance:
        extra["blocks"] = [_balance_block(cases[i:i+6]) for i in range(0, 18, 6)]
    result = _summarize(cases, files, clear, None if all_hot else sum(r["equal"] for r in oracle), extra,
                        gated=True, order=True, chain=True)
    return handoff.summarize(result, landing) if handoff else result


def _balance_block(group):
    """Compare mirror-pair means within a block and retain each launch decision."""
    result = {}
    for kind in BALANCE_KIND.values():
        a, b = (c for c in group if c["arm"] == kind)
        result[kind] = dict(positions=[a["position"], b["position"]],
                            total_count=mean([a["total_count"], b["total_count"]]),
                            second_minus_first=b["total_count"]-a["total_count"],
                            changed_ids=sorted(set(a["launch_ids"]) ^ set(b["launch_ids"])))
    result["saved_k144"] = result["hybrid"]["total_count"]-result["k144"]["total_count"]
    result["saved_k160"] = result["hybrid"]["total_count"]-result["k160"]["total_count"]
    result["k160_minus_k144"] = result["k160"]["total_count"]-result["k144"]["total_count"]
    return result


def verify(lines, *, sliced=False, gated=False, watch=None, order=False, active=False,
           release=False, bridge=False, mid=False):
    rows = _PeekRows(lines) if release or mid else iter(lines)
    bridge = bridge or mid
    active = active or release or bridge
    gated = gated or watch is not None or order or active
    sliced = sliced or gated
    if mid:
        plans, names, clear, terminal = MID_PLANS, MID_NAMES, MID_CLEAR, sd.JOIN_END
    elif bridge:
        plans, names, clear, terminal = BRIDGE_PLANS, BRIDGE_NAMES, BRIDGE_CLEAR, sd.JOIN_END
    elif release:
        plans, names, clear, terminal = TAIL_PLANS, TAIL_NAMES, TAIL_CLEAR, END
    elif active and watch:
        plans, names, clear, terminal = LOOK_WATCH_PLANS, LOOK_WATCH_NAMES, LOOK_WATCH_CLEAR, sd.END
    elif active:
        plans, names, clear, terminal = LOOK_PLANS, LOOK_NAMES, ORDER_CLEAR, sd.JOIN_END
    elif order:
        plans, names, clear, terminal = ORDER_PLANS, ORDER_NAMES, ORDER_CLEAR, sd.JOIN_END
    elif watch:
        plans, names, clear, terminal = WATCH_PLANS, WATCH_NAMES, WATCH_CLEAR, sd.END
    elif gated:
        plans, names, clear, terminal = GATED_PLANS, GATED_NAMES, GATED_CLEAR, sd.JOIN_END
    elif sliced:
        plans, names, clear, terminal = (SLICE_DUO_PLAN, SLICE_PLAN), SLICE_NAMES, CLEAR, sd.JOIN_END
    else:
        plans, names, clear, terminal = (PLAN,), NAMES, CLEAR, END
    first_offset = 4896 if active else 2448
    header = (sd.BOOT, sd.EXTENT_PLAN, f"SDOV,WINDOW,offset={first_offset},sectors=2448", *plans)
    for expected in header:
        if next(rows, "") != expected:
            raise ValueError("incorrect two-bundle plan")
    extra = {}
    second = 0
    if sliced and len(lines) > len(header) and lines[len(header)].startswith("SDOV,SLICE_PREFLIGHT,"):
        checks = extra["preflight"] = _preflight(rows, gated, active)
        second = checks[-1]["offset"]
        if gated and not checks[-1]["checked"]:
            extra["unsupported"] = dict(reason="gated_window_unavailable")
        elif checks[-1]["whole"] or not checks[-1]["checked"]:
            skip = sd.record(next(rows, ""), "SLICE_UNSUPPORTED", "reason jobs")
            whole = checks[-1]["whole"] if checks[-1]["checked"] else checks[0]["whole"]
            if skip != dict(reason="identical_descriptor", jobs=whole):
                raise ValueError("unexplained identical-descriptor fallback")
            extra["unsupported"] = skip
    elif sliced and lines[-1] != sd.FALLBACK:
        raise ValueError("missing slice selection preflight")
    if lines[-1] == sd.FALLBACK:
        reason = sd.record(next(rows, ""), "UNSUPPORTED", "reason")["reason"]
        if active and not extra and reason == "gated_window_unavailable":
            extra["unsupported"] = dict(reason=reason)
        gate_smoke = LOOK_SMOKE if active else ORDER_SMOKE if order else [GATE_SMOKE] if gated else []
        if mid:
            gate_smoke = gate_smoke + ["SDOV,MID_SMOKE,tiles=6,logits=64,errors=0"]
        smoke = [sd.RSP_RAW]*3 + [sd.CACHE_SMOKE] + gate_smoke + [sd.RSP_SMOKE]
        if "unsupported" in extra:
            smoke = []
            supported = reason == extra["unsupported"]["reason"]
        else:
            supported = not extra and reason in sd.REASONS
        if not supported or list(rows) != smoke+[sd.FALLBACK]:
            raise ValueError("invalid two-bundle arithmetic fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False, **extra)
    if "unsupported" in extra:
        raise ValueError("cannot time an indistinguishable descriptor")
    files = []
    for i, bundle in enumerate(("a", "b")):
        f = sd.record(next(rows, ""), "FILE", "bundle lba sectors offset cart contiguous block")
        if (not 0 < f["lba"] <= 2**32-2448 or
                f != dict(bundle=bundle, lba=f["lba"], sectors=2448, offset=second if i else first_offset,
                          cart=sd.BASE if order or active else CART[i], contiguous=1, block=1)):
            raise ValueError("unexpected file window or staging region")
        files.append(f)
    if sliced:
        extra["oracle"] = _oracle(rows)
    equal = sd.record(next(rows, ""), "DUO_ORACLE", "equal_sectors sectors")
    if sliced and equal["equal_sectors"] != sum(r["equal"] for r in extra["oracle"]):
        raise ValueError("bundle and descriptor sector comparisons disagree")
    if (files[0]["lba"] <= first_offset or files[0]["lba"]-first_offset != files[1]["lba"]-second or
            not equal["equal_sectors"] <= equal["sectors"] == 2448 or
            next(rows, "") != "SDOV,EXTENT,kind=hybrid,jobs=11"):
        raise ValueError("nonadjacent, incorrect or unverified oracle windows")
    if order or active:
        extra["layout"] = _order_layout(rows, 0x800a8000 if mid else 0x800a6000 if watch else 0x800a4000)
    cases = []
    for i, name in enumerate(names):
        sources = ["a", "b"] if active else None
        if order:
            sources = _order_sources(rows, name, extra["layout"], files)
        else:
            for f in files[:1] if gated or name.startswith("single") else files:
                _prefill(rows, name, f)
        cases.append(_case(rows, name, sources, active, TAIL_MIN[i] if release else None, bridge, mid))
        if active and cases[-1]["upstream"] != cases[0]["upstream"]:
            raise ValueError("upstream activity changed across policies")
        if watch:
            watch(rows, cases[-1], i)
    if next(rows, "") != terminal or next(rows, None) is not None:
        raise ValueError("incorrect two-bundle terminal")
    return _summarize(cases, files, clear, equal["equal_sectors"], extra,
                      gated=gated, order=order, active=active, release=release, bridge=bridge,
                      mid=mid, sliced=sliced)


def _summarize(cases, files, clear, equal_sectors, extra, *, gated=False, order=False,
               active=False, release=False, bridge=False, mid=False, sliced=False, chain=False):
    # Gated down projections have different inputs. They must agree within
    # each arm. Gate and up must agree across the entire experiment.
    winners = {}
    for case in cases:
        for s in case["consumer_spans"]:
            key = (s["source"], s["band"] % BANDS) if order else (s["band"], s.get("input"))
            if winners.setdefault(key, s["winner"]) != s["winner"]:
                raise ValueError("local winners changed with identical inputs")
    summary = {}
    arm_key = "arm" if gated else "policy"
    fields = FIELDS + (("gate_count",) if gated else ()) + (CHAIN_FIELDS if chain else ())
    partition = "sectors_per_descriptor" in cases[0]
    all_hot = "hot_prefixes" in cases[0]
    if all_hot:
        fields = ("total_count", "consumer_count", "exposed_pi_count", "nested_count", "unmarked_count",
                  "look_count", "gate_count", "prefix_1", "prefix_2", "prefix_3", "prefix_4")
    if partition:
        fields += ("first_ready", "first_head")
    if "kernel" in cases[0]:
        fields += ("kernel_count", "kernel_gap", "base_count", "down_count", "with_kernel")
    if "hot_end" in cases[0]:
        fields = tuple(k for k in FIELDS if not k.startswith(("a_", "b_")) and k != "head_gap")
        fields += ("gate_count",) + HOT_FIELDS
    for policy in dict.fromkeys(c[arm_key] for c in cases):
        group = [c for c in cases if c[arm_key] == policy]
        if chain and "experts" in group[0]:
            n = group[0]["experts"]
            wall = mean(c["total_count"] for c in group)
            summary[policy] = {k: mean(c[k] for c in group)
                               for k in fields + ("experts", "final_head") if k in group[0]}
            summary[policy].update(marginal_count=wall-(summary[f"len{n-1}"]["total_count"] if n > 1 else 0),
                                   spread_count=abs(group[0]["total_count"]-group[1]["total_count"]))
            if n >= 3:
                summary[policy]["saved_vs_separate"] = (summary[f"len{n-2}"]["total_count"]
                                                         + summary["len2"]["total_count"]-wall)
            continue
        summary[policy] = {k: mean(c[k] for c in group) for k in fields}
        reference = "serial" if active else "forward" if order else "base" if gated else "dual" if sliced else "drain"
        if chain:
            reference = "serial" if "sp" in group[0] else "full" if "buffers" in group[0] else "pair"
            if partition or all_hot:
                reference = cases[0]["arm"]
            if "buffers" in group[0]:
                layout = group[0]["buffers"]
                summary[policy].update(payload_bytes=layout["total"], requested_bytes=layout["requested_bytes"],
                                       oracle_bytes=layout["oracle"])
            if "probes" in group[0]:
                reference = "off"
                for k in ("nested_poll_count", "probe_count"):
                    summary[policy][k] = mean(c[k] for c in group)
                for outcome in ("off", "busy", "miss", "hit"):
                    summary[policy]["probes_"+outcome] = sum(p["result"] == outcome
                                                            for c in group for p in c["probes"])
            if "sp" in group[0]:
                summary[policy].update(early_launches=group[0]["sp"]["early"],
                                       spread_count=max(c["total_count"] for c in group) -
                                                    min(c["total_count"] for c in group))
                if "blocks" in extra:
                    summary[policy]["saved_vs_k144"] = mean(c["total_count"] for c in cases
                                                             if c["arm"] == "k144") - summary[policy]["total_count"]
                for k in ("consumer_count", "exposed_pi_count", "d_last_head"):
                    if k not in fields:
                        continue
                    summary[policy]["saved_"+k] = summary[reference][k]-summary[policy][k]
        elif bridge:
            reference = "within"
            summary[policy].update(hits=sum(c["bridge"]["hit"] for c in group),
                                   b2_observed=mean(c["b2_observed"] for c in group))
            if mid:
                reference = "bridge"
                for k in ("nested_poll_count", "probe_count", "b4_observed", "b4_at_33"):
                    summary[policy][k] = mean(c[k] for c in group)
                for k in ("candidate", "polled", "launched"):
                    summary[policy]["mid_"+k] = sum(c["mid"][k] for c in group)
        elif release:
            reference = "early"
            for k in ("eligible_count", "release_band", "release_count", "overshoot", "idle_ticks"):
                summary[policy][k] = mean(c["release"][k] for c in group)
        summary[policy]["saved_vs_"+reference] = summary[reference]["total_count"]-summary[policy]["total_count"]
    return dict(mode="image_c", timing_usable=True, files=files, equal_sectors=equal_sectors,
                clear=clear, sectors_per_descriptor={c["arm"]: c["sectors_per_descriptor"]
                                                    for c in cases} if partition else () if all_hot else SECTORS,
                cases=cases, summary=summary, **extra)
