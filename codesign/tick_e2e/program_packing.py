"""Recover the December page-sharing search for arbitrary ordered RSP visits.

This is pre-link design. A family selects one equivalent implementation across
all visits. It may be replicated on several pages. Costs are supplied in one
integer unit by the model adapter. A new pack still needs linking and pricing
via joint_programs before it can be sent to a guest.
"""
from dataclasses import dataclass

from ortools.sat.python import cp_model


@dataclass(frozen=True)
class Kernel:
    name: str
    code_bytes: int
    dmem_bytes: int  # inclusive requirement for one invocation, including live data
    ticks: int        # cost per invocation


@dataclass(frozen=True)
class Visit:
    roles: tuple[str, ...]
    weight: int = 1
    cyclic: bool = False  # charge last-to-first instead of a cold first load


def _aligned(n):
    return (n + 7) // 8 * 8


def pack(catalog, visits, *, pages, swap, resident=0, imem=4096, dmem=4096, seconds=1):
    """Minimize weighted compute + page loads with a common swap price.

    Return the status and bound even when a timeout yields no design. Pages
    contain aligned byte offsets relative to the start of IMEM. DMEM is reused
    only between serialized invocations. No estimated DMA overlap is credited.
    """
    visits = tuple(visits)
    if (not visits or any(type(n) is not int for n in (pages, swap, resident, imem, dmem))
            or not 0 <= resident < imem <= 4096 or not 0 <= dmem <= 4096
            or pages < 1 or swap < 0 or seconds < 0
            or any(not v.roles or type(v.weight) is not int or v.weight < 1 for v in visits)):
        raise ValueError("invalid page budget or visit")
    roles = tuple(dict.fromkeys(r for v in visits for r in v.roles))
    model = cp_model.CpModel()
    slots = range(pages)
    usage = [[] for _ in slots]
    pick, present = {}, {}
    costs = []
    for role in roles:
        options = tuple(catalog[role])
        if not options or len({k.name for k in options}) != len(options):
            raise ValueError("missing or ambiguous implementation")
        weight = sum(v.roles.count(role)*v.weight for v in visits)
        pick[role] = {}
        for k in options:
            if (any(type(n) is not int or n < 0 for n in (k.code_bytes, k.dmem_bytes, k.ticks))
                    or not k.code_bytes):
                raise ValueError("invalid implementation")
            chosen = model.new_bool_var(f"{role}/{k.name}")
            pick[role][k] = chosen
            if k.dmem_bytes > dmem:
                model.add(chosen == 0)
            costs.append(chosen * weight * k.ticks)
        model.add_exactly_one(pick[role].values())
        for page in slots:
            present[role, page] = model.new_bool_var("")
            for k, chosen in pick[role].items():
                placed = model.new_bool_var("")
                model.add(placed >= chosen + present[role, page] - 1)
                usage[page].append(placed * _aligned(k.code_bytes))
    for terms in usage:
        model.add(sum(terms) + _aligned(resident) <= imem)

    calls = []
    for v in visits:
        row = []
        for role in v.roles:
            on = [model.new_bool_var("") for _ in slots]
            model.add_exactly_one(on)
            for page in slots:
                model.add_implication(on[page], present[role, page])
            row.append(on)
        for i, on in enumerate(row):
            if i == 0 and not v.cyclic:
                costs.append(v.weight * swap)
                continue
            for page in slots:
                load = model.new_bool_var("")
                model.add(load >= on[page] - row[i-1][page])
                costs.append(v.weight * swap * load)
        calls.append(row)
    model.add(calls[0][0][0] == 1)  # pages are interchangeable
    model.minimize(sum(costs))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 1
    status = solver.solve(model)
    result = dict(status=solver.status_name(status), bound=solver.best_objective_bound)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return result

    selected = {role: next(k for k, flag in choices.items() if solver.value(flag))
                for role, choices in pick.items()}
    order = [tuple(next(p for p in slots if solver.value(on[p])) for on in row)
             for row in calls]
    # Rebuild used pages and charge actual transitions, even on a timed incumbent.
    sizes = [_aligned(resident)] * pages
    offsets = [{} for _ in slots]
    loads = compute = 0
    for v, row in zip(visits, order, strict=True):
        prior = row[-1] if v.cyclic else None
        for role, page in zip(v.roles, row, strict=True):
            k = selected[role]
            if role not in offsets[page]:
                offsets[page][role] = sizes[page]
                sizes[page] += _aligned(k.code_bytes)
            compute += k.ticks * v.weight
            loads += (page != prior) * v.weight
            prior = page
    total = compute + swap * loads
    if (max(sizes) > imem or any(k.dmem_bytes > dmem for k in selected.values())
            or total > solver.objective_value
            or (status == cp_model.OPTIMAL and total != solver.objective_value)):
        raise ValueError("page packing or price replay mismatch")
    return dict(result, pages=offsets, sizes=sizes, order=order, loads=loads,
                implementations={r:k.name for r,k in selected.items()},
                ticks=total, compute=compute)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
