"""Lower statically shaped one-position linear calls to PI/RSP/CPU tasks."""
from collections import Counter, deque
from dataclasses import dataclass
from math import ceil, isfinite

from .gemv_layout import Matrix
from .resource_dag import Task, schedule_tasks

TICK_HZ = 46_875_000
PI_MB_S = 49.33
PI_SETUP_US = 1.612
W4_MMAC_S = 120.662
W8_MMAC_S = 65  # Proxy based on 512-input, 128-output bands.
CAPACITIES = {"pi": 1, "rsp": 1, "cpu": 1}


@dataclass(frozen=True)
class Stage:
    """One serial part of an operator, issued after its input values are ready."""
    name: str
    resource: str
    us: float


class _Staging:
    """Contiguous circular DMA slots, or the original two fixed buffers.

    Track occupied intervals on an unwrapped byte axis. When a wrap reuses
    any part of an interval, wait for its last reader. PI issues are chained,
    so subsequent writes inherit that wait even for a partial overwrite.
    """
    def __init__(self, capacity):
        if capacity is not None and (type(capacity) is not int or capacity <= 0 or capacity % 8):
            raise ValueError("staging_bytes must be a positive multiple of 8")
        self.capacity = capacity
        self.position = 0
        self.live = deque()

    def reserve(self, size, reader):
        if self.capacity is None:
            wait = (self.live.popleft(),) if len(self.live) == 2 else ()
            self.live.append(reader)
            return wait, None
        if size > self.capacity:
            raise ValueError("projection slab exceeds staging_bytes")
        offset = self.position % self.capacity
        if offset + size > self.capacity:
            self.position += self.capacity - offset
        start = self.position
        self.position += size
        wait = []
        while self.live and self.live[0][0] < self.position - self.capacity:
            wait.append(self.live.popleft()[1])
        self.live.append((start, reader))
        return tuple(wait), start % self.capacity


def _single_position(shape):
    return (bool(shape) and all(type(dim) is int and dim == 1 for dim in shape[:-1])
            and type(shape[-1]) is int and shape[-1] > 0)


def projection(graph, node):
    """Return a weight identity, geometry and source orientation for a linear call."""
    data = graph.nodes[node]
    edges = list(graph.in_edges(node, data=True))
    if graph.graph["format"] == "keras":
        cfg = graph.graph["layers"][data["layer"]]
        if (data["op"] != "Dense" or len(edges) != 1 or cfg.get("use_bias") is not False
                or cfg.get("activation") != "linear"):
            return None
        shape = edges[0][2].get("shape")
        if not _single_position(shape):
            return None
        name = data["layer"]
        return name, Matrix(name, cfg["units"], shape[-1]), False

    if (data["domain"] not in ("", "ai.onnx") or data["op"] not in ("MatMul", "Gemm")
            or len(edges) != 2):
        return None
    slots = {edge[2]["slot"]: edge for edge in edges}
    if set(slots) != {0, 1}:
        return None
    activation = slots[0][2].get("shape")
    weight = graph.nodes[slots[1][0]]
    if (not _single_position(activation) or weight["op"] != "Initializer"
            or graph.nodes[slots[0][0]]["op"] == "Initializer"):
        return None
    dims = weight["shape"]
    if len(dims) != 2 or min(dims) <= 0:
        return None
    attrs = data["attrs"]
    transpose = attrs.get("transB", 0)
    if data["op"] == "Gemm" and (len(activation) != 2 or attrs.get("transA", 0)
                                  or attrs.get("alpha", 1.0) != 1.0
                                  or transpose not in (0, 1)):
        return None
    rows, columns = dims if transpose else dims[::-1]
    if columns != activation[-1]:
        return None
    name = weight["tensor"]
    return name, Matrix(name, rows, columns), bool(transpose)


def lower(graph, *, w8_weights=(), operator_prices=None, stages=None,
          fetch_after=None, staging_bytes=None, declaration_order=False,
          resident_weights=(), transfers=None, extended_w8=False):
    """Return executable Tick tasks and graph accounting for one position.

    An adapter may supply prices by operator key or ordered stages by call
    (an empty sequence explicitly folds a call into a neighbor). fetch_after
    maps dynamic projections to their address-producing ancestor. Static
    weights remain eligible for prefetch before their activation is ready.
    Supply an empty transfers dict to retain the DMA offsets and reader fences.
    extended_w8 permits hypothetical padded output bands and a 512+64
    split accumulator. The standard 512-input ABI remains the default.
    """
    import networkx as nx

    requested = set(w8_weights)
    resident = set(resident_weights)
    prices = operator_prices or {}
    calls = dict(stages or {})
    fences = dict(fetch_after or {})
    selected = set()
    tasks, staging = [], _Staging(staging_bytes)
    unpriced = Counter()
    cuts, traffic, unique = Counter(), Counter(), {}
    pi_previous = ()
    done = {}

    def add(name, microseconds, resource, deps):
        if not isfinite(microseconds) or microseconds < 0:
            raise ValueError(f"invalid service time for {name}")
        tasks.append(Task(name, ceil(microseconds * TICK_HZ / 1e6),
                          (resource,) if resource else (), tuple(dict.fromkeys(deps))))
        return name

    if declaration_order:
        order = nx.lexicographical_topological_sort(
            graph, key={n: i for i, n in enumerate(graph)}.__getitem__)
    else:
        order = nx.topological_sort(graph)
    for node in order:
        data = graph.nodes[node]
        depends = tuple(done[p] for p in graph.predecessors(node))
        if data["op"] in ("Input", "InputLayer", "Initializer"):
            done[node] = add(f"{node}.ready", 0, None, ())
            continue
        match = projection(graph, node)
        if match is None:
            key = f'{data.get("domain") or graph.graph["format"]}:{data["op"]}'
            cuts[key] += 1
            if node in calls:
                for stage in calls.pop(node):
                    depends = (add(f"{node}.{stage.name}", stage.us, stage.resource, depends),)
                done[node] = add(f"{node}.cut", 0, None, depends)
            else:
                if key not in prices:
                    unpriced[key] += 1
                resource, microseconds = prices.get(key, (None, 0))
                done[node] = add(f"{node}.cut", microseconds, resource, depends)
            continue
        address = ()
        if node in fences:
            source = fences.pop(node)
            if source not in done or not nx.has_path(graph, source, node):
                raise ValueError(f"fetch_after needs an ancestor of {node}")
            address = (done[source],)
        weight, matrix, transpose = match
        w8 = weight in requested
        split = False
        if w8:
            selected.add(weight)
            if (matrix.columns != 512 or matrix.rows % 128) and not (
                    extended_w8 and matrix.columns in (512, 576)):
                raise ValueError(f"unsupported W8 band geometry for {weight}")
            split = matrix.columns == 576
            band = ((128 * (512 + 4), 128 * 512),)
            if split:
                band += ((128 * 64, 128 * 64),)
            slabs = band * ceil(matrix.rows / 128)
        else:
            slabs = tuple(matrix.slabs())
        total = sum(size for size, _ in slabs)
        layout = (total, matrix.rows, matrix.columns, transpose)
        if unique.setdefault(weight, layout) != layout:
            raise ValueError(f"incompatible packed layouts for shared weight {weight}")
        pinned = weight in resident
        traffic["resident_bytes" if pinned else f"w{8 if w8 else 4}_bytes"] += total
        traffic["projection_calls"] += 1
        source_offset = 0
        for i, (size, macs) in enumerate(slabs):
            name = f"{node}.{i}"
            reader = f"{name}.finish"
            if pinned:
                ready = address
            else:
                wait, offset = staging.reserve(size, reader)
                fetch = add(f"{name}.pi", PI_SETUP_US + size / PI_MB_S, "pi",
                            pi_previous + address + wait)
                if transfers is not None:
                    transfers[fetch] = dict(weight=weight, source_offset=source_offset,
                                            staging_offset=offset, size=size, reader=reader,
                                            address_ready=address[0] if address else None)
                source_offset += size
                pi_previous = ready = (fetch,)
            rsp = add(f"{name}.rsp", macs / (W8_MMAC_S if w8 else W4_MMAC_S),
                      "rsp", (*depends, *ready))
            # The first partial consumes the band scales before release.
            # Preserve the 128 scales and partial sums in head scratch.
            finish_us = 18 if w8 else 0
            if split:
                finish_us = 128 * 8 / 38.7 + 128 * 4 / 22.04 + 18 if i % 2 else 128 * 4 / 22.04
            depends = (add(reader, finish_us, "cpu" if w8 else None, (rsp,)),)
        done[node] = add(f"{node}.projected", 0 if w8 else 20 + matrix.rows / 24,
                         None if w8 else "cpu", depends)

    if requested != selected:
        raise ValueError(f"unlowered W8 weights: {sorted(requested - selected)}")
    if resident - unique.keys():
        raise ValueError(f"unlowered resident weights: {sorted(resident - unique.keys())}")
    if prices.keys() - cuts.keys():
        raise ValueError(f"unknown cut prices: {sorted(prices.keys() - cuts.keys())}")
    if calls or fences:
        raise ValueError(f"unused stages or fetch_after: {list(calls)}, {list(fences)}")
    return tasks, {
        "operator_cuts": dict(cuts),
        "unpriced_operator_cuts": dict(unpriced),
        **({"priced_operator_cuts": dict(prices)} if prices else {}),
        "traffic": dict(traffic),
        "unique_projection_bytes": sum(layout[0] for layout in unique.values()),
        "resident_projection_bytes": sum(unique[k][0] for k in resident),
    }


def evaluate(graph, **kwargs):
    """Schedule the priceable subgraph. Unknown operators retain dependencies."""
    tasks, summary = lower(graph, **kwargs)
    schedule = schedule_tasks(tasks, CAPACITIES)
    return {
        "evidence": schedule.evidence,
        "scope": "One warm cart-sourced projection schedule with unknown-cost operator cuts. "
                 "Excludes state, storage placement, SD and shared-RDRAM contention.",
        **summary,
        "resource_service_ms": {k: v / TICK_HZ * 1000
                                for k, v in schedule.resource_busy_ticks.items()},
        "projection_schedule_ms": schedule.makespan_ticks / TICK_HZ * 1000,
    }
