"""Exact fixed-retention selection inside one guarded memory interval."""

from collections import defaultdict
from dataclasses import dataclass

from ortools.sat.python import cp_model

from . import placement
from .event_ir import Event, Graph
from .joint_residency import Grant


@dataclass(frozen=True)
class MediaCharge:
    sd_calls: int = 0
    sd_bytes: int = 0
    pi_calls: int = 0
    pi_bytes: int = 0

    def __post_init__(self):
        fields = (self.sd_calls, self.sd_bytes, self.pi_calls, self.pi_bytes)
        if any(type(field) is not int or field < 0 for field in fields):
            raise ValueError("media charges must be nonnegative integers")


@dataclass(frozen=True)
class Candidate:
    id: str
    size: int
    savings_per_use: int
    uses: int = 1
    calls_avoided_per_use: int = 0
    cold: MediaCharge = MediaCharge()


@dataclass(frozen=True)
class RollingReservation:
    id: str
    size: int


@dataclass(frozen=True)
class Allocation:
    id: str
    size: int
    address: int
    guarded_range: tuple[int, int]
    acquire: str
    release: str


@dataclass(frozen=True)
class CapacityPlan:
    retained: tuple[Allocation, ...]
    rolling: tuple[Allocation, ...]
    savings: int
    calls_avoided: int
    selected_cold_charge: MediaCharge
    guarded_high_water: int


def _aligned(value, align):
    return value + (-value) % align


def _validate(candidates, groups, rolling, grant, acquire, release):
    if len(grant.windows) != 1 or grant.exclusions:
        raise ValueError("fixed retention requires one contiguous, already-carved grant")
    if not acquire or not release or acquire == release:
        raise ValueError("distinct acquisition and release events are required")
    all_objects = (*candidates, *rolling)
    ids = [row.id for row in all_objects]
    if (any(not id for id in ids) or len(set(ids)) != len(ids)
            or any(type(row.size) is not int or row.size <= 0 for row in all_objects)):
        raise ValueError("objects require unique identities and positive byte sizes")
    for row in candidates:
        values = (row.savings_per_use, row.uses, row.calls_avoided_per_use)
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("savings, uses and call counts must be nonnegative integers")
    grouped = [id for group in groups for id in group]
    if (any(not group for group in groups) or len(grouped) != len(set(grouped))
            or not set(grouped) <= {row.id for row in candidates}):
        raise ValueError("groups must be nonempty, disjoint subsets of the candidate identities")


def plan_capacity(candidates, grant: Grant, *, groups=(), rolling=(),
                  acquire: str, release: str, timeout_seconds=2.0) -> CapacityPlan:
    """Select immutable objects in an already-carved grant using CP-SAT.

    Groups are all-or-none. Ungrouped candidates are independently selectable.
    Savings use caller-defined integral units and explicit use counts. Equal
    scores favor more calls avoided. Cold charges are returned for the selected
    subset to account for its initial fill. This model assumes matched cold
    work across arms and gives no overlap credit for rolling storage.
    """
    candidates, groups, rolling = tuple(candidates), tuple(map(tuple, groups)), tuple(rolling)
    _validate(candidates, groups, rolling, grant, acquire, release)
    by_id = {row.id: row for row in candidates}
    grouped = {id for group in groups for id in group}
    units = (*groups, *((row.id,) for row in candidates if row.id not in grouped))
    align = grant.align
    guards = grant.guard_before + grant.guard_after

    def stride(row):
        return _aligned(row.size + guards, align)

    def slack(row):
        return stride(row) - row.size - guards

    # Equivalent units share a count variable. Their identity order is the
    # caller's tie-break within that class.
    classes = defaultdict(list)
    for unit in units:
        rows = tuple(by_id[id] for id in unit)
        key = (sum(stride(row) for row in rows), max(map(slack, rows)),
               sum(row.savings_per_use * row.uses for row in rows),
               sum(row.calls_avoided_per_use * row.uses for row in rows))
        classes[key].append(unit)

    base, limit = grant.windows[0]
    first = _aligned(base + grant.guard_before, align)
    model = cp_model.CpModel()
    counts = {key: model.new_int_var(0, len(items), f"count.{i}")
              for i, (key, items) in enumerate(classes.items())}
    final_slack = [max(map(slack, rolling), default=0)]
    for key, count in counts.items():
        tail = key[1]
        if tail:
            present = model.new_bool_var(f"used.{count.name}")
            model.add(count >= 1).only_enforce_if(present)
            model.add(count == 0).only_enforce_if(present.Not())
            final_slack.append(tail * present)
    trailing = model.new_int_var(0, align - 1, "trailing_alignment")
    model.add_max_equality(trailing, final_slack)
    span = max(0, limit - first + grant.guard_before)
    model.add(sum(key[0] * count for key, count in counts.items())
              + sum(map(stride, rolling)) - trailing <= span)

    savings = sum(key[2] * count for key, count in counts.items())
    avoided = sum(key[3] * count for key, count in counts.items())
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = timeout_seconds

    def maximize(score):
        model.maximize(score)
        status = solver.solve(model)
        if status == cp_model.INFEASIBLE:
            raise ValueError("mandatory rolling reservations do not fit the grant")
        if status != cp_model.OPTIMAL:
            raise placement.StaticPlacementUnavailable(
                "retention optimum not proven: " + solver.status_name(status))
        return solver.value(score)

    best = maximize(savings)
    model.add(savings == best)
    calls = maximize(avoided)
    selected = {id for key, count in counts.items()
                for unit in classes[key][:solver.value(count)] for id in unit}
    retained = tuple(row for row in candidates if row.id in selected)
    allocations = _allocate((*rolling, *retained), grant, first, acquire, release, slack, stride)
    cold = MediaCharge(
        sd_calls=sum(row.cold.sd_calls for row in retained),
        sd_bytes=sum(row.cold.sd_bytes for row in retained),
        pi_calls=sum(row.cold.pi_calls for row in retained),
        pi_bytes=sum(row.cold.pi_bytes for row in retained),
    )
    return CapacityPlan(tuple(allocations[row.id] for row in retained),
                        tuple(allocations[row.id] for row in rolling), best, calls, cold,
                        max((row.guarded_range[1] for row in allocations.values()), default=base))


def _allocate(rows, grant, first, acquire, release, slack, stride):
    # Move the object with the most reclaimable terminal alignment to the end.
    # On an equal-slack layout the original order is preserved.
    order = list(rows)
    if order:
        last = max(range(len(order)), key=lambda i: (slack(order[i]), i))
        order.append(order.pop(last))
    addr = first
    allocations = {}
    buffers = []
    base, limit = grant.windows[0]
    for row in order:
        lo, hi = grant.bounds(addr, row.size)
        if not grant.permits(addr, row.size):
            raise ValueError("retention allocation exceeds the guarded grant")
        allocations[row.id] = Allocation(row.id, row.size, addr, (lo, hi), acquire, release)
        buffers.append(placement.Buffer(row.id, hi-lo, 1, acquire, release, fixed_address=lo-base))
        addr += stride(row)
    graph = Graph((Event(acquire, "retention.acquire", (), (), "capacity"),
                   Event(release, "retention.release", (acquire,), (), "capacity")))
    placement.verify(graph, (acquire, release), buffers, limit-base,
                     {buf.name: buf.fixed_address for buf in buffers})
    return allocations
