"""Physical Count accounting for the instrumented whole V6 rolling schedule."""
try:
    from tinybrain_plan_observation_log import BOTH_ROM, _parse, validate as validate_plan
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path

    _plan = run_path(str(Path(__file__).with_name("plan_observation.py")))
    BOTH_ROM, _parse, validate_plan = (_plan[k] for k in ("BOTH_ROM", "_parse", "validate"))


CONTROLLER_PAIR_ROM = "05e3e0ef590e46cef768960a8bc13c0bbd0735874fc683aa7a9a5df7e5e49af2"
CONTROLLER_ROM = "59686a506880819409e0600d6b2eaa58bdfd9c5b0ffddc03fbb54120395d5e62"
COST_ROM = "0be3c4a9aca80aafc62232d93ce556291a36e9001577d6e398d2aa4fe5b33f3e"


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


def validate(lines, *, physical=True, rom_zhash):
    if rom_zhash in (CONTROLLER_ROM, CONTROLLER_PAIR_ROM):
        return _with_controller(lines, physical, rom_zhash)
    if rom_zhash != COST_ROM:
        raise ValueError("TBDS COST requires the checked instrumented ROM")
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    begin = next((i for i, row in enumerate(rows) if row.startswith("TBDS,COST,")), -1)
    if begin <= 0 or not rows[begin - 1].startswith("TBDS,IMEM_END,"):
        raise ValueError("TBDS COST must follow IMEM")
    end = begin
    while end < len(rows) and rows[end].startswith("TBDS,COST,"):
        end += 1
    if end == len(rows):
        raise ValueError("TBDS COST missing CLOCK")
    clock = _parse(rows[end], "CLOCK", "n ticks")
    if clock["n"] != 256 or not 0 < clock["ticks"] < 2**32:
        raise ValueError("TBDS CLOCK invalid probe")
    # The COST link uses the same transfer and lifecycle schema as BOTH.
    result = validate_plan(rows[:begin] + rows[end + 1:], physical=physical, rom_zhash=BOTH_ROM)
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
    return dict(result, rom_zhash=rom_zhash, cost_clock=clock)
