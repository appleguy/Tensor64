"""Choose one exact arithmetic image for all uses of a common linked slot."""
from dataclasses import replace

from .joint_programs import choose_program


def choose_kernel_schedule(candidates, incumbent):
    """Rank admissible kernel/schedule pairs by disjoint exposed Count ticks.

    The caller supplies only pairs checked for arithmetic, linked code, and
    transport ownership. Core cycles are diagnostic and never billed again.
    Missing prices keep a pair out of the comparison.
    """
    fields = ("kernel_ticks", "sd_ticks", "pi_ticks", "other_ticks")
    if incumbent not in candidates:
        raise ValueError("incumbent must be an admissible pair")
    audit = {}
    for key, row in candidates.items():
        if (not isinstance(key, tuple) or len(key) != 2
                or any(not isinstance(value, str) or not value for value in key)):
            raise ValueError("expected kernel and schedule IDs")
        prices = {field: row.get(field) for field in fields}
        core = row.get("rsp_cycles")
        if any(n is not None and (type(n) is not int or n < 0)
               for n in (*prices.values(), core)):
            raise ValueError("invalid kernel/schedule price")
        total = None if None in prices.values() else sum(prices.values())
        audit[key] = dict(prices, rsp_cycles=core, total_ticks=total)
    priced = [key for key in audit if audit[key]["total_ticks"] is not None]
    if incumbent not in priced:
        return incumbent, audit
    return min(priced, key=lambda key: (audit[key]["total_ticks"], key != incumbent, key)), audit


def choose_image(windows, slot, catalog, incumbent, model):
    """Price one build-wide decision over a common horizon.

    The caller supplies exact interchangeable images only. The same page size,
    use sequence and residency make upload cost common. Each digest has a
    total RSP cycle count and disjoint *exposed* CP0 intervals. Include any
    non-common CPU, joins or other work in other_ticks. Null means unknown.
    """
    rows = model["images"]
    if not isinstance(model["scope"], str) or not model["scope"].strip():
        raise ValueError("missing issue scope")
    if not rows.keys() <= set(catalog.values()):
        raise ValueError("unlinked image in issue model")
    audit = dict(scope=model["scope"], candidates={}, incumbent=incumbent)
    pages, choices = [], []
    for name in (incumbent, *(k for k in catalog if k != incumbent)):
        digest = catalog[name]
        row = rows.get(digest, {})
        cycles, pi, sd, other = values = tuple(row.get(k) for k in
            ("rsp_cycles", "pi_ticks", "sd_ticks", "other_ticks"))
        if any(x is not None and (type(x) is not int or x < 0) for x in values):
            raise ValueError("invalid issue service")
        if cycles == 0:
            raise ValueError("empty RSP scope")
        ticks = None if cycles is None else (3 * cycles + 3) // 4
        # Inclusive role wall already covers the affine RSP instructions.
        # An explicit unknown window must never silently become pure compute.
        kernel = row.get("kernel_ticks", ticks)
        if kernel is not None and (type(kernel) is not int or kernel <= 0):
            raise ValueError("invalid inclusive kernel wall")
        total = None if None in (kernel, pi, sd, other) else kernel + pi + sd + other
        audit["candidates"][name] = dict(digest=digest, rsp_cycles=cycles,
            rsp_ticks=ticks, pi_ticks=pi, sd_ticks=sd, other_ticks=other, total_ticks=total)
        if "kernel_ticks" in row:
            audit["candidates"][name].update(kernel_ticks=kernel, basis=row.get("basis"))
        if total is not None:
            pages.append(replace(slot, name=name))
            choices.append(((name,), total))
    selected = incumbent
    if audit["candidates"][incumbent]["total_ticks"] is not None and len(choices) > 1:
        # One request per build. The aggregate score is private to this
        # ranking and must never replace the guest's compute service.
        program = choose_program(slot.name, windows, pages, [choices], prepaid=True)
        selected, = program.uses[0]
        audit["status"] = "modeled"
    else:
        audit["status"] = "insufficient prices"
    audit["selected"] = selected
    return selected, audit
