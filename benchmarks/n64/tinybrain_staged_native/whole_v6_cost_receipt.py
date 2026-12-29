"""Physical Count accounting for the instrumented whole V6 rolling schedule."""
try:
    from tinybrain_plan_observation_log import BOTH_ROM, _parse, validate as validate_plan
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path

    _plan = run_path(str(Path(__file__).with_name("plan_observation.py")))
    BOTH_ROM, _parse, validate_plan = (_plan[k] for k in ("BOTH_ROM", "_parse", "validate"))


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


def validate(lines, *, physical=True, rom_zhash):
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
