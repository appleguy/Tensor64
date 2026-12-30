"""Optimize physical adjacency for a known SD read sequence."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import pairwise

from ortools.sat.python import cp_model


def solve(
    extents: Mapping[str, tuple[int, int]], order: Sequence[str]
) -> dict[str, int]:
    """Return a start LBA per extent, minimizing forward discontinuities.

    Each extent stays intact inside its original contiguous run. A transition
    counts as continuous when the next extent starts immediately after the
    previous one. Repeated transitions count each time they occur in order.
    Extents may be absent from the read sequence.
    """
    runs: list[list[str]] = []
    run_by_name: dict[str, int] = {}
    previous_end = None
    for name in sorted(extents, key=lambda name: extents[name][0]):
        start, sectors = extents[name]
        if start < 0 or sectors <= 0:
            raise ValueError(f"invalid extent {name!r}: {(start, sectors)}")
        if previous_end is not None and start < previous_end:
            raise ValueError(f"overlapping extent {name!r} at LBA {start}")
        if start != previous_end:
            runs.append([])
        run_by_name[name] = len(runs) - 1
        runs[-1].append(name)
        previous_end = start + sectors

    for name in order:
        if name not in extents:
            raise ValueError(f"unknown extent in read order: {name!r}")
    weights = Counter(
        (left, right)
        for left, right in pairwise(order)
        if left != right and run_by_name[left] == run_by_name[right]
    )
    # Break ties by favoring forward adjacency between visits to the same
    # covered run, even across intervening visits to other runs. No sum of
    # tie terms can outweigh a single adjacent pair in the full stream.
    local = defaultdict(list)
    for name in order:
        local[run_by_name[name]].append(name)
    weights = Counter({edge: n * (len(order) + 1) for edge, n in weights.items()})
    for visits in local.values():
        weights.update((a, b) for a, b in pairwise(visits) if a != b)
    if not weights:
        return {name: start for name, (start, _) in extents.items()}

    # Each layout induces a set of read-order adjacencies. Conversely, any
    # vertex-disjoint directed paths within a run can be placed consecutively
    # by concatenating the paths and the unused extents. Extent sizes matter
    # only when converting this permutation to LBAs.
    model = cp_model.CpModel()
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    ranks = {}
    adjacent = {}
    for left, right in weights:
        selected = model.new_bool_var(f"adjacent[{left!r}, {right!r}]")
        adjacent[left, right] = selected
        outgoing[left].append(selected)
        incoming[right].append(selected)
        for name in (left, right):
            if name not in ranks:
                limit = len(runs[run_by_name[name]]) - 1
                ranks[name] = model.new_int_var(0, limit, f"rank[{name!r}]")
        # Directed cycles cannot appear in a physical layout.
        model.add(ranks[right] == ranks[left] + 1).only_enforce_if(selected)
    for edge_lists in (incoming, outgoing):
        for edges in edge_lists.values():
            if len(edges) > 1:
                model.add_at_most_one(edges)
    model.maximize(sum(weight * adjacent[pair] for pair, weight in weights.items()))

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    result = solver.solve(model)
    if result != cp_model.OPTIMAL:
        raise RuntimeError(f"SD layout optimization failed: {solver.status_name(result)}")

    successor = {
        left: right
        for (left, right), selected in adjacent.items()
        if solver.boolean_value(selected)
    }
    has_predecessor = set(successor.values())
    starts = {}
    for run in runs:
        lba = extents[run[0]][0]
        for head in run:
            if head in has_predecessor:
                continue
            name = head
            while name is not None:
                starts[name] = lba
                lba += extents[name][1]
                name = successor.get(name)
    return starts
