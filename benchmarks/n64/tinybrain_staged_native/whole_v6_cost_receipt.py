"""Physical Count accounting for the instrumented whole V6 rolling schedule."""
import re

try:
    from tinybrain_plan_observation_log import (
        BOTH_ROM, PARTIAL_PLACEMENT, _parse, decode_dense_backing, validate as validate_plan,
    )
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path

    _plan = run_path(str(Path(__file__).with_name("plan_observation.py")))
    BOTH_ROM, _parse, validate_plan = (_plan[k] for k in ("BOTH_ROM", "_parse", "validate"))
    PARTIAL_PLACEMENT = _plan["PARTIAL_PLACEMENT"]
    decode_dense_backing = _plan["decode_dense_backing"]


CONTROLLER_PAIR_ROM = "05e3e0ef590e46cef768960a8bc13c0bbd0735874fc683aa7a9a5df7e5e49af2"
CONTROLLER_ROM = "59686a506880819409e0600d6b2eaa58bdfd9c5b0ffddc03fbb54120395d5e62"
COST_ROM = "0be3c4a9aca80aafc62232d93ce556291a36e9001577d6e398d2aa4fe5b33f3e"
TOKEN_COST_CONTROL_FIXTURE = "tinybrain-joint-whole-v6-token-costctl"
TOKEN_COST_PARTIAL_FIXTURE = "tinybrain-joint-whole-v6-token-costpartial"
TOKEN_COST_ROMS = {
    TOKEN_COST_CONTROL_FIXTURE: "110256e3426ed69dc71e4aef19378fa3069bc893f8a875fb3ffe41ecf73d2ecc",
    TOKEN_COST_PARTIAL_FIXTURE: "21298bbeefde1df07b45531df46a666107045ac9f8f21409543912ea60119368",
}


ROLES = ("q", "k", "o", "gate", "up", "down_q4", "v", "down_half",
         "head_projection", "head_scan", "kv_cpu")
FIELDS = "i r calls wall launch span issue poll dma dspan dpoll fold rsp_fold"
OP_ROLES = {
    "attention": ("q", "k", "o", "v", "kv_cpu"),
    "gate": ("gate", "up"),
    "down": ("down_q4", "down_half"),
    "head": ("head_projection", "head_scan"),
}


def partition(row):
    """Partition kernel wall into observed clock buckets, never hardware service."""
    if (row["dpoll"] > row["dspan"] or row["rsp_fold"] > row["fold"]
            or row["poll"] + row["rsp_fold"] > row["span"]):
        raise ValueError("TBDS COST nested clocks do not close")
    buckets = {
        "cpu_issue": row["issue"],
        "cpu_sp_poll": row["poll"],
        "host_sp_dma_poll": row["dpoll"],
        "host_sp_dma_other_window": row["dspan"] - row["dpoll"],
        "cpu_fold_outside_rsp_window": row["fold"] - row["rsp_fold"],
        "cpu_fold_in_rsp_window": row["rsp_fold"],
        "rsp_window_unresolved": row["span"] - row["poll"] - row["rsp_fold"],
    }
    residual = row["wall"] - sum(buckets.values())
    if residual < 0:
        raise ValueError("TBDS COST disjoint wall does not close")
    if row["r"] == 10:
        if any(row[k] for k in FIELDS.split()[4:]):
            raise ValueError("TBDS COST KV has non-CPU clocks")
        buckets["kv_cpu_window"] = residual
    else:
        buckets["kernel_wall_unattributed"] = residual
    return buckets



CPU_FIELDS = "i op n bytes cb routes dot sel joins pending poll busy"


def controller_windows(phase, rows):
    """Split native reader, route and exposed PI intervals without double counting."""
    operators = phase["operators"]
    result = {}
    previous = -1
    for row in rows:
        idx = row["op"]
        if not previous < idx < len(operators):
            raise ValueError("CPU operator order")
        previous = idx
        name = tuple(operators)[idx]
        w = operators[name]
        if (row["i"] != phase["i"] or row["joins"] != w["chunks"] or
                row["pending"] > row["joins"] or row["busy"] > row["poll"] or
                row["poll"] > w["pi"] or (not row["pending"] and row["busy"]) or
                (row["pending"] == row["joins"] and row["busy"] != row["poll"])):
            raise ValueError("CPU payload PI joins disagree with operator")
        native = name in ("rest", "embed", "norms", "router")
        if (row["n"] != (w["chunks"] if native else 0) or
                not row["n"] <= row["bytes"] <= w["sectors"]*512 or
                bool(row["n"]) != bool(row["bytes"]) or
                (native and row["cb"] < w["rail"]) or
                (not native and (row["cb"] or w["copy"]))):
            raise ValueError("CPU fragment count or callback interval")
        if (row["routes"] and name != "router" or
                not row["routes"] and (row["dot"] or row["sel"]) or
                not row["routes"] and not row["joins"]):
            raise ValueError("CPU route ownership")
        # Poll windows include at least one STATUS read. Busy means the
        # first idle check found a busy bit. This is not device service.
        parts = dict(sd=w["sd"], pi_busy_poll=row["busy"],
                     pi_ready_check=row["poll"]-row["busy"],
                     pi_other=w["pi"]-row["poll"],
                     other_transport=w["rail"]-w["sd"]-w["pi"],
                     callback_other=row["cb"]-w["rail"] if native else 0,
                     copy=w["copy"],
                     reader_other=w["reader"]-w["copy"]-(row["cb"] if native else w["rail"]),
                     route_dot=row["dot"], route_select=row["sel"],
                     outside_other=w["wall"]-w["reader"]-row["dot"]-row["sel"])
        if min(parts.values()) < 0 or sum(parts.values()) != w["wall"]:
            raise ValueError("CPU nested clocks exceed operator wall")
        result[name] = dict(row, disjoint=parts)
    for key, total in (("n", "copies"), ("bytes", "bytes"), ("joins", "calls")):
        if sum(r[key] for r in result.values()) != phase[total]:
            raise ValueError(f"CPU {key} disagree with phase")
    return result


def _with_controller(lines, physical, rom_zhash):
    rows = lines.splitlines() if isinstance(lines, str) else lines
    rows = [s.strip() for s in rows if s.startswith("TB") and s[4:5] == ","]
    stop = next((i for i, s in enumerate(rows) if s.startswith("TBDS,PLAN_DONE,")), -1)
    start = stop
    while start > 0 and rows[start-1].startswith("TBDS,CPU,"):
        start -= 1
    if start <= 0 or start == stop or not rows[start-1].startswith("TBDS,SESSION,"):
        raise ValueError("CPU rows must follow the session")
    result = validate(rows[:start] + rows[stop:], physical=physical, rom_zhash=COST_ROM)
    cpu = [_parse(s, "CPU", CPU_FIELDS) for s in rows[start:stop]]
    pos = 0
    for phase in result["phases"]:
        begin = pos
        while pos < len(cpu) and cpu[pos]["i"] == phase["i"]:
            pos += 1
        phase["controller"] = controller_windows(phase, cpu[begin:pos])
    if pos != len(cpu):
        raise ValueError("CPU phase order")
    return dict(result, rom_zhash=rom_zhash)


SR_CALLS = ((3, 0), (3, 1), (8, 0), (8, 6), (8, 7), (9, 0), (8, 307), (9, 38))
SR_COUNT = 146
COUNT_MASK = 0xffffffff


def _sr_shape(role, call):
    def transfer(address, size):
        return [(6, 12, 0), (4, address, size)]

    launch = [(2, 0, 0)]
    halt = [(3, 15, 3)]
    if role == 3:
        rows = transfer(4096, 832) + transfer(4000, 16) if call == 0 else []
        rows += launch
        for group in range(8):
            signal = 128 << group
            rows += [(3, signal, signal), (5, 1, 0)]
        rows += halt + [(5, 0, 0)]
    elif role == 8:
        rows = transfer(4096, 1720) + transfer(4000, 32) if call == 0 else []
        for slab in range(3):
            rows += transfer(0, 288) + transfer(576, 1664) + launch
            if slab:
                rows.append((5, 1, 0))
            rows += halt
        rows.append((5, 0, 0))
    else:
        rows = transfer(0, 1536 if call == 38 else 3328) + launch + halt
    return rows + [(1, 0, 0)]


def _sample_service(rows, phase_ticks):
    """Decode CPU observations in a common wrap-safe epoch for phase 2."""
    if (len(rows) != SR_COUNT + 1 or
            _parse(rows[-1], "SR_END", "n overflow") != {"n": SR_COUNT, "overflow": 0}):
        raise ValueError("TBDS SR incomplete or overflowing sample")
    parsed = [_parse(line, "SR", "i t lo hi a b c d") for line in rows[:-1]]
    first_shape = _sr_shape(*SR_CALLS[0])
    epoch = parsed[len(first_shape) - 1]["lo"]

    def at(stamp):
        return (stamp - epoch) & COUNT_MASK

    def require(condition, detail):
        if not condition:
            raise ValueError("TBDS SR " + detail)

    calls = []
    index = previous_end = 0
    for role, call in SR_CALLS:
        shape = _sr_shape(role, call)
        group = parsed[index:index + len(shape)]
        start, end = (at(group[-1][k]) for k in ("lo", "hi"))
        require(previous_end <= start < end <= phase_ticks and end < 2**31,
                "call order or Count span")
        cursor = start
        parts, observations, releases = [], [], []
        dma_poll = release = None

        def emit(kind, lo, hi):
            nonlocal cursor
            require(cursor <= lo <= hi <= end, "overlapping or out-of-order CPU span")
            if cursor < lo:
                parts.append(("unassigned", cursor, lo))
            parts.append((kind, lo, hi))
            cursor = hi

        def observation(kind, issue, idle, last_failed, **details):
            earliest = last_failed if last_failed is not None else issue[0]
            return dict(kind=kind, issue=issue, first_ready_at_or_before=idle,
                        last_failed_at_or_after=last_failed,
                        elapsed_bounds=[max(0, earliest - issue[1]), idle - issue[0]],
                        **details)

        for (kind, expected_a, expected_b), row in zip(shape, group, strict=True):
            i, tag, raw_lo, raw_hi, a, b, c, d = row.values()
            require(all(0 <= value <= COUNT_MASK for value in row.values()), "field outside uint32")
            require((i, tag) == (index, (role << 16) | (call << 4) | kind),
                    "unexpected index or tag")
            index += 1
            require((a, c if kind == 4 else b) == (expected_a, expected_b),
                    "incompatible operation or transfer")
            lo, hi = at(raw_lo), at(raw_hi)
            require(start <= lo <= hi <= end, "stamp outside call")
            if kind in (1, 2, 5):
                require(c == d == 0, "unexpected reserved fields")
            if kind in (3, 6):
                require(lo <= at(d) <= hi and (c != 0 or d == raw_lo)
                        and c <= hi - lo, "invalid last failed poll bracket")
                last_failed = at(d) if c else None
            if kind == 6:
                dma_poll = lo, hi, last_failed
            elif kind == 4:
                poll_start, idle, last_failed = dma_poll
                require(d == 0 and b % 8 == 0 and b + c <= 0x800000,
                        "host DMA direction or RDRAM range")
                require(lo <= poll_start <= idle <= hi, "host DMA poll outside DMA")
                emit("host_dma_issue", lo, poll_start)
                emit("host_dma_poll", poll_start, idle)
                emit("host_dma_return", idle, hi)
                observations.append(observation("host_dma", [lo, poll_start], idle, last_failed,
                                                sp=a, ram=b, bytes=c))
                dma_poll = None
            elif kind == 2:
                emit("cpu_issue", lo, hi)
                release = dict(issue=[lo, hi], fold=[])
            elif kind == 3:
                emit("cpu_poll", lo, hi)
                is_halt = a == 15
                observations.append(observation("halt" if is_halt else "signal",
                                                release["issue"], hi, last_failed, mask=a, target=b))
                if is_halt:
                    issue_lo, issue_hi = release["issue"]
                    certain_end = last_failed if last_failed is not None else issue_hi
                    intersection = lambda l, h: sum(max(0, min(h, y) - max(l, x))
                                                    for x, y in release["fold"])
                    release["fold_overlap_bounds"] = [intersection(issue_hi, certain_end),
                                                     intersection(issue_lo, hi)]
                    releases.append(release)
                    release = None
            elif kind == 5:
                require(bool(a) == (release is not None), "invalid release-open flag")
                emit("cpu_fold", lo, hi)
                if release is not None:
                    release["fold"].append([lo, hi])
        if cursor < end:
            parts.append(("unassigned", cursor, end))
        calls.append(dict(role=ROLES[role], call=call, start=start, end=end,
                          cpu_partition=parts, observations=observations, releases=releases))
        previous_end = end
    require(index == len(parsed), "extra records")
    return dict(phase=2, epoch=epoch, calls=calls)


def validate_token_cost(lines, *, physical=True, rom_zhash, fixture):
    if not rom_zhash or TOKEN_COST_ROMS.get(fixture) != rom_zhash:
        raise ValueError("TBDS token COST fixture and linked ROM disagree")

    def decode_base(rows):
        options = {}
        if fixture == TOKEN_COST_PARTIAL_FIXTURE:
            options = dict(placement_pin=PARTIAL_PLACEMENT, offset=0x480, early_pi=(26,) * 12,
                           suffix_early=(11,) * 12, expert_prefix=dict.fromkeys(range(12), (16, 15)))
        return decode_dense_backing(rows, physical=physical, rom_zhash=rom_zhash, **options)

    return _validate_cost(lines, decode_base, rom_zhash=rom_zhash)


def validate(lines, *, physical=True, rom_zhash, service_rom=None):
    if service_rom is not None and (
            rom_zhash != service_rom or re.fullmatch(r"[0-9a-f]{64}", service_rom) is None
            or service_rom in (COST_ROM, CONTROLLER_ROM, CONTROLLER_PAIR_ROM, BOTH_ROM)):
        raise ValueError("TBDS SR requires a separately pinned ROM")
    if rom_zhash in (CONTROLLER_ROM, CONTROLLER_PAIR_ROM):
        return _with_controller(lines, physical, rom_zhash)
    if rom_zhash != COST_ROM and service_rom is None:
        raise ValueError("TBDS COST requires the checked instrumented ROM")

    def decode_base(rows):
        return validate_plan(rows, physical=physical, rom_zhash=BOTH_ROM)

    return _validate_cost(lines, decode_base, rom_zhash=rom_zhash, service_rom=service_rom)


def _validate_cost(lines, decode_base, *, rom_zhash, service_rom=None):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    begin = next((i for i, row in enumerate(rows) if row.startswith("TBDS,COST,")), -1)
    if begin <= 0 or not rows[begin - 1].startswith("TBDS,IMEM_END,"):
        raise ValueError("TBDS COST must follow IMEM")
    end = begin
    while end < len(rows) and rows[end].startswith("TBDS,COST,"):
        end += 1
    clock_index = end
    if service_rom is not None:
        clock_index += SR_COUNT + 1
    if clock_index >= len(rows):
        raise ValueError("TBDS COST missing CLOCK")
    clock = _parse(rows[clock_index], "CLOCK", "n ticks")
    if clock["n"] != 256 or not 0 < clock["ticks"] < 2**32:
        raise ValueError("TBDS CLOCK invalid probe")
    result = decode_base(rows[:begin] + rows[clock_index + 1:])
    phases = result["phases"][1:]
    if end - begin != len(phases) * len(ROLES):
        raise ValueError("TBDS COST incomplete phases")
    for i, phase in enumerate(phases, 1):
        cost = {}
        for r, role in enumerate(ROLES):
            row = _parse(rows[begin + (i - 1) * len(ROLES) + r], "COST", FIELDS)
            if (row["i"], row["r"]) != (i, r) or row["wall"] > phase["ticks"]:
                raise ValueError("TBDS COST invalid role, phase or wall")
            if not row["calls"] and any(row[k] for k in FIELDS.split()[3:]):
                raise ValueError("TBDS COST measured a role with no calls")
            cost[role] = dict(row, disjoint=partition(row))
        proj = phase["projection"]
        expected = {
            ("down_q4", "down_half"): proj["djobs"],
            ("q", "k", "o", "v"): proj["ajobs"],
            ("gate", "up"): phase["mix"]["projects"],
            ("head_projection",): proj["heads"],
            ("head_scan",): proj["scans"],
            ("kv_cpu",): 12,
        }
        if any(sum(cost[r]["calls"] for r in roles) != calls for roles, calls in expected.items()):
            raise ValueError("TBDS COST projection or KV counts disagree with phase receipt")
        ops = {}
        for op, roles in OP_ROLES.items():
            window = phase["operators"][op]
            kernel = sum(cost[role]["wall"] for role in roles)
            residual = window["wall"] - window["reader"] - kernel
            if residual < 0:
                raise ValueError(f"TBDS COST {op} kernels exceed non-reader wall")
            ops[op] = {"wall": window["wall"], "reader": window["reader"],
                       "exposed_pi": window["pi"], "kernel_wall": kernel,
                       "outside_reader_and_kernels": residual,
                       "rsp_cpu_fold_window_intersection": sum(cost[r]["rsp_fold"] for r in roles)}
        phase.update(cost=cost, cost_operators=ops)
    result = dict(result, rom_zhash=rom_zhash, cost_clock=clock)
    if service_rom is not None:
        if len(result["phases"]) <= 2 or result["phases"][2]["i"] != 2:
            raise ValueError("TBDS SR requires warm phase 2")
        phase = result["phases"][2]
        sample = _sample_service(rows[end:clock_index], phase["ticks"])
        for role in ("gate", "head_projection", "head_scan"):
            calls = [c for c in sample["calls"] if c["role"] == role]
            cost = phase["cost"][role]
            if (any(c["call"] >= cost["calls"] for c in calls)
                    or sum(c["end"] - c["start"] for c in calls) > cost["wall"]):
                raise ValueError("TBDS SR sample exceeds parent COST role")
        result["rsp_service"] = sample
    return result
