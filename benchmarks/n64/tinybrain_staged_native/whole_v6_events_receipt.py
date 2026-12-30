"""Physical Q4W phase-2 CPU observations, with the unchanged whole-session decoder."""
from base64 import b64decode
from collections import Counter, defaultdict
from pathlib import Path
import re
from runpy import run_path
from struct import iter_unpack

try:
    from tinybrain_plan_observation_log import _join, _parse, _queue_witness, decode_dense_backing, PARTIAL_PLACEMENT
    from tinybrain_joint_whole_v6_log import _split
except ModuleNotFoundError:
    _plan = run_path(str(Path(__file__).with_name("plan_observation.py")))
    _join, _parse = _plan["_join"], _plan["_parse"]
    _queue_witness = _plan["_queue_witness"]
    decode_dense_backing, PARTIAL_PLACEMENT = _plan["decode_dense_backing"], _plan["PARTIAL_PLACEMENT"]
    _split = run_path(str(Path(__file__).with_name("joint_whole_v6_receipt.py")))["_split"]

EVENT_FIXTURE = "tinybrain-joint-whole-v6-events-wide"
EVENT_ROM = "fe76a4f1fda62d92f74e544ba8ea1f36f5babed7a19fcc574b62609d24ce1c7f"
CAP = 131072
Q6D_EVENTS = "tinybrain-joint-whole-v6-q6d-events"
Q6D_CONTROL_EVENTS = "tinybrain-joint-whole-v6-q6d-control-events"
Q4W_QUEUE_EVENTS = {
    "tinybrain-joint-whole-v6-q4wqueue4-events": ("633b6ea21313ea94640f9bb4e03bbb0a38e34977ad1dac2abe48031945a685a3", 4),
    "tinybrain-joint-whole-v6-q4wqueue8-events": ("b02e07a3868ea28640236ad79ebb7e62708be5ac5d9310f900959b4c39f7a81d", 8),
}
FOLD_EVENTS = {
    "tinybrain-joint-whole-v6-q6dfold27-four": ("2eaf2cc4c344847d4d1cdbe692bd195c7dc319f007a785a0dc9fa5bcce8a32dd", 4),
    "tinybrain-joint-whole-v6-q6dfold27-eight": ("00552f5f35d4d22f3c5f533e4c4fae7e3cba3bce7409a422dc0070be15df8072", 8),
}
QUEUE_EVENTS = {
    **Q4W_QUEUE_EVENTS,
    **FOLD_EVENTS,
    "tinybrain-joint-whole-v6-q6dqueue4-events": ("a4f06dce072e2944c9cb3dfdab860d8f64603e846f39df1d886bd27c4625898d", 4),
    "tinybrain-joint-whole-v6-q6dqueue8-events": ("94165e19abb9730bbcbe702ab6da9638b51080e0262143fbc7ffdda9a83bb09a", 8),
}
IMAGE_PROFILES = {
    **{name: (pin, CAP) for name, (pin, _) in QUEUE_EVENTS.items()},
    Q6D_EVENTS: ("c7ad9665e11490fc5bf008244fc4ce2060a9c4c4dff6476be83f8f47a8fd810c", CAP),
    Q6D_CONTROL_EVENTS: ("414037d5aaa88516c3240a222dce57abe023e62960e8dd405d0e6375afdb482f", CAP),
    EVENT_FIXTURE: (EVENT_ROM, CAP),
    "tinybrain-joint-whole-v6-events": (
        "8594c2961a9dfb0d36a2b7756ba6ebf4dcc49bbd7d67a63232e8ebedff99a279", 114688
    ),
}
KINDS = ("", "operator", "demand", "post", "pending", "ready", "pi_launch",
         "pi_poll", "pi_idle", "restore", "use", "last_use", "cart", "group",
         "commit", "sd_poll", "sp_launch", "dma_launch", "dma_poll", "sp_gate",
         "halt_poll", "signal_poll", "fold", "rolling_group", "ready_call",
         "joined_release", "suffix_status_start", "prefix_project_return")
SPANS = {7, 15, 18, 19, 20, 21, 22, 24}


def iter_events(lines, *, capacity=CAP):
    """Decode wire order. Sort on (tick,index) for a timeline. Values are unsigned."""
    index = 0
    if isinstance(lines, str):
        lines = lines.splitlines()
    for line in lines:
        if not line.startswith("TBDS,EV,"):
            continue
        match = re.fullmatch(r"TBDS,EV,n=([0-9]+),d=([A-Za-z0-9+/]{16,384})", line.strip())
        if not match or int(match[1]) != index or index % 24 or len(match[2]) % 16:
            raise ValueError("invalid or discontinuous event block")
        for tick, value, code in iter_unpack(">III", b64decode(match[2], validate=True)):
            kind = (code >> 8) & 255
            if index >= capacity or not 0 < kind < len(KINDS):
                raise ValueError("invalid event kind or capacity")
            yield dict(index=index, tick=tick, job=code >> 16, kind=kind, arg=code & 255, value=value)
            index += 1


def _rolling(jobs, phase):
    expert = phase["resident_expert"]
    expected = set()
    for layer, (used, hit, prefix) in enumerate(zip(
            expert["used"], expert["hit"], expert["prefix"], strict=True)):
        for e in range(24):
            bit = 1 << e
            if used & bit and (not hit & bit or prefix & bit):
                expected.add((layer, e, 16 if hit & bit else 0))
    packets = set()
    total = future = 0
    for base, group in jobs.items():
        if 23 not in group:
            continue
        context = group[23]
        key = context["value"]
        layer, e, first = key >> 24, key >> 16 & 255, key & 65535
        if (layer, e, first) not in expected or first != context["arg"] * 16 or 13 not in group:
            raise ValueError("unexpected rolling group")
        expected.remove((layer, e, first))
        for ordinal in range(first, 28):
            job = base + ordinal - first
            r = jobs.get(job, {})
            if (job in packets or not {2, 3, 15, 24} <= r.keys() or r[2]["arg"] != 7 or
                    r[2]["value"] != layer << 24 | e << 16 | ordinal or
                    context["tick"] > r[3]["tick"]):
                raise ValueError("missing or misattributed rolling request")
            packets.add(job)
            call, poll = r[24], r[15]
            if (not first <= call["arg"] <= ordinal or poll["arg"] not in (0, 1) or
                    not r[3]["tick"] <= call["tick"] <= poll["tick"] or
                    not poll["tick"] + poll["value"] <= call["tick"] + call["value"] <= r[6]["tick"]):
                raise ValueError("inconsistent READY window")
            total += call["value"]
            if call["arg"] != ordinal:
                future += call["value"]
    if (expected or packets != {j for j,r in jobs.items() if r[2]["arg"] == 7 or 24 in r or 15 in r}
            or len(packets) != phase["ring"]["posted"] or total != phase["ring"]["wait"]
            or future != phase["rpi"]["ready_before_use"]):
        raise ValueError("rolling groups or READY totals disagree with receipt")


def _attention_handoffs(rows, calls, adopted):
    """Decode the two queue ROMs' jvh_launch/adopt wire, leaving raw IDs untouched."""
    # Only Q goes through jv_begin. K/V/O reuse its base; their first PI
    # runs inside the preceding role's final use, outside jv_step. Assign
    # the 20 additional transfers per layer disjoint logical IDs.
    rows = iter(rows)
    layer = 0
    limit = calls - 12 * 20
    for group in rows:
        if group["job"] > limit:
            raise ValueError("out-of-range queue wire job")
        yield group
        if (group["kind"], group["arg"]) != (13, 4):
            continue
        base = group["job"]
        extra = limit + 1 + layer * 20
        if layer >= 12 or not 1 <= base <= limit - 11:
            raise ValueError("invalid attention group")

        def edge(kind, ordinal, arg=None, value=None, *, successor=False):
            row = next(rows, None)
            if (row is None or row["kind"] != kind or row["job"] != base + ordinal
                    or (arg is not None and row["arg"] != arg)
                    or (value is not None and row["value"] != value)):
                raise ValueError(f"invalid attention handoff L{layer} role {role} edge {kind}")
            return dict(row, job=extra if successor else start + ordinal)

        for role, count in enumerate((12, 4, 4, 12)):
            start = extra if role else base
            if role:
                adopted.add(start)
                extra += count
            sectors = 102 if role == 2 else 56
            for i in range(count):
                slot = i % 2
                yield edge(2, i, 4, layer << 24 | role << 16 | i)
                if not role and not i:
                    yield edge(6, i, sectors)
                    yield edge(12, i)
                    yield edge(14, i, 3)
                yield edge(7, i)
                yield edge(8, i)
                yield edge(9, i)
                yield edge(14, i, 4)
                if i + 1 < count:
                    yield edge(6, i+1, sectors)
                    yield edge(12, i+1)
                    yield edge(14, i+1, 3)
                use = edge(10, i, slot)
                yield use
                if i + 1 == count and role < 3:
                    launch = edge(6, i, 102 if role == 1 else 56, successor=True)
                    yield launch
                    yield edge(12, i, successor=True)
                    last = edge(11, i, slot, i)
                    if not use["tick"] <= launch["tick"] <= last["tick"]:
                        raise ValueError("attention PI outside predecessor use")
                else:
                    last = edge(11, i, slot, i)
                yield last
                yield edge(14, i, 5)
                yield edge(14, i, 6)
        layer += 1
    if layer != 12:
        raise ValueError("incomplete attention handoffs")


def _prefix_edges(jobs, hz):
    """Separate project return, joined release and the first suffix HEAD read."""
    observed = []
    markers = {25, 26, 27}
    for job, rows in jobs.items():
        context = rows.get(23)
        if not (context and context["arg"] == 1) and not markers.intersection(rows):
            continue
        if (not context or context["arg"] != 1
                or not (markers | {3, 5, 15, 24}) <= rows.keys()):
            raise ValueError("incomplete retained suffix witness")
        post, ready, poll, window, release, read, project = (
            rows[kind] for kind in (3, 5, 15, 24, 25, 26, 27)
        )
        descriptor = ready["value"]
        if (read["arg"] >= 64 or window["arg"] != 16
                or any(mark["arg"] != 15 or mark["value"] != descriptor
                       for mark in (release, project))
                or read["value"] != descriptor or ready["arg"] != descriptor & 63
                or not context["tick"] <= post["tick"] <= project["tick"] <= release["tick"]
                <= window["tick"] <= poll["tick"] <= read["tick"]
                <= poll["tick"] + poll["value"] <= window["tick"] + window["value"]):
            raise ValueError("invalid retained suffix chronology")
        observed.append(dict(
            layer=context["value"] >> 24, expert=context["value"] >> 16 & 255,
            job=job, descriptor=descriptor, fold_count=project["tick"],
            release_count=release["tick"], first_check_count=read["tick"], first_head=read["arg"],
            fold_to_check_ms=(read["tick"] - project["tick"]) * 1000 / hz,
            fold_to_release_ms=(release["tick"] - project["tick"]) * 1000 / hz,
            release_to_check_ms=(read["tick"] - release["tick"]) * 1000 / hz,
        ))
    if len(observed) != 10:
        raise ValueError("expected ten retained suffix groups")
    return observed


def check(rows, meta, phase, *, capacity=CAP, depth=None, handoffs=False, fold_markers=False):
    ticks = phase["ticks"]
    if (meta["i"] != 2 or meta["hz"] != 46875000 or meta["drop"] or
            not 0 < meta["rows"] <= capacity or meta["ticks"] != ticks or
            not 0 < ticks < 2**32 or meta["base"] >= 2**32 or
            meta["wrap"] != (meta["base"] + ticks) >> 32):
        raise ValueError("incomplete or inconsistent Count timeline")
    jobs = defaultdict(dict)
    counts = Counter()
    opcodes = defaultdict(list)
    adopted = set()
    if handoffs:
        rows = _attention_handoffs(rows, phase["calls"], adopted)
    pi = sd = 0
    for e in rows:
        job, kind, tick, value, arg = (e[k] for k in ("job", "kind", "tick", "value", "arg"))
        if tick + (value if kind in SPANS else 0) > ticks or job > phase["calls"]:
            raise ValueError("event outside measured decision")
        counts[kind] += 1
        if ((depth is None and kind > 22) or (depth is not None and 16 <= kind <= 22)
                or (kind >= 25 and not fold_markers)):
            raise ValueError("event does not belong to this observation profile")
        if kind == 1 or (depth is None and kind >= 15):
            continue
        if not job:
            raise ValueError("transfer without job")
        rec = jobs[job]
        if kind == 4:
            if not 1 <= value <= (depth or 4):
                raise ValueError("invalid pending depth")
            rec[kind] = e
        elif kind == 14:
            opcodes[job].append(arg)
        elif kind in rec:
            raise ValueError("duplicate transfer edge")
        else:
            rec[kind] = e
        if kind == 6:
            pi += arg
        if kind == 3:
            sd += arg
    required = (1, 16, 17, 18, 20, 22) if depth is None else (1,)
    if (sum(counts.values()) != meta["rows"] or len(jobs) != phase["calls"] or
            counts[3] != phase["sd_calls"] or sd * 512 != phase["sd_bytes"] or
            pi * 512 != phase["pi_bytes"] or not all(counts[k] for k in required)):
        raise ValueError("event coverage disagrees with live decision")
    for job, r in jobs.items():
        if not {2, 6, 7, 8, 9, 10, 11, 12} <= r.keys():
            raise ValueError("missing PI or consumer edge")
        demand, launch = r[2], r[6]
        order = [r[k]["tick"] for k in (6, 7, 8, 9, 10, 11)]
        if (order != sorted(order) or demand["tick"] > r[10]["tick"] or
                r[7]["tick"] + r[7]["value"] != r[8]["tick"] or
                r[7]["arg"] != r[8]["arg"] or r[12]["tick"] != launch["tick"] or
                not 1 <= launch["arg"] <= 128 or r[10]["arg"] != r[11]["arg"]):
            raise ValueError("invalid PI, landing or consumer lifetime")
        cold = demand["arg"] in (0, 7)
        if cold != (3 in r) or cold != (5 in r) or (4 in r and not cold):
            raise ValueError("resident or staged dependency mismatch")
        if cold and (not r[3]["tick"] <= r.get(4,r[3])["tick"] <= r[5]["tick"] <= launch["tick"]
                     or any(r[3][k] != launch[k] for k in ("arg", "value"))):
            raise ValueError("invalid SD readiness or payload")
        if demand["arg"]:
            expected = [1, 2, 3, 4, 5, 6] if cold else [3, 4, 5, 6]
            if job in adopted:
                # jvh_issue emits PI and cart edges but no jv_step opcode 3.
                if not launch["tick"] <= demand["tick"] <= r[7]["tick"]:
                    raise ValueError("attention join before adoption")
                expected = [4, 5, 6]
            if opcodes[job] != expected:
                raise ValueError("unclosed planner action sequence")
    if depth is not None:
        _rolling(jobs, phase)
    report = {**meta, "jobs":len(jobs), "counts":{KINDS[i]:n for i,n in sorted(counts.items())}}
    if fold_markers:
        if (phase["input"], phase["output"]) != (31928, 21661):
            raise ValueError("expected b18 first warm decision for suffix markers")
        report["prefix_edges"] = _prefix_edges(jobs, meta["hz"])
    return report


def validate(lines, *, physical=True, rom_zhash, fixture=EVENT_FIXTURE):
    profile = IMAGE_PROFILES.get(fixture)
    if profile is None or rom_zhash != profile[0]:
        raise ValueError("wrong V6 events fixture or image")
    _, capacity = profile
    if isinstance(lines, str):
        lines = lines.splitlines()
    lines = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    start = next((i for i,s in enumerate(lines) if s.startswith("TBDS,EV,")), -1)
    end = next((i for i,s in enumerate(lines) if s.startswith("TBDS,EVMETA,")), -1)
    if not (0 < start < end < len(lines)-1 and lines[end+1].startswith("TBDS,IDS,")
            and all(s.startswith("TBDS,EV,") for s in lines[start:end])):
        raise ValueError("missing or misplaced event dump")
    meta = _parse(lines[end], "EVMETA", "i hz rows drop wrap base ticks")
    raw = lines[:start]+lines[end+1:]
    depth = None
    if fixture in QUEUE_EVENTS:
        depth = QUEUE_EVENTS[fixture][1]
        raw, queue = _queue_witness(raw, depth)
        result = decode_dense_backing(
            raw, physical=physical, rom_zhash=rom_zhash, placement_pin=PARTIAL_PLACEMENT,
            offset=0x480, early_pi=(26,)*12, suffix_early=(11,)*12,
            expert_prefix=dict.fromkeys(range(12), (16, 15)), q6_down=fixture not in Q4W_QUEUE_EVENTS,
        )
        result["queue"] = queue
    else:
        result = _join(raw, 17,
                       lambda body: _split(body, physical, rom_zhash, early_pi=True, offset=0x700,
                                           q6_down=fixture == Q6D_EVENTS),
                       (692,581), dict.fromkeys(range(12),(28,24)))
    if len(result["phases"]) < 3:
        raise ValueError("no warm decision")
    result["events"] = check(iter_events(lines[start:end], capacity=capacity), meta,
                             result["phases"][2], capacity=capacity, depth=depth,
                             handoffs=fixture in QUEUE_EVENTS, fold_markers=fixture in FOLD_EVENTS)
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
