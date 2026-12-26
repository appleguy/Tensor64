"""Lower statically shaped one-position linear calls to PI/RSP/CPU tasks."""
from collections import Counter
from math import ceil

from .gemv_layout import Matrix
from .resource_dag import Task, schedule_tasks

TICK_HZ = 46_875_000
PI_MB_S = 49.33
PI_SETUP_US = 1.612
W4_MMAC_S = 120.662
W8_MMAC_S = 65  # Proxy. Only the existing 512-input, 128-output ABI is modeled.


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


def evaluate(graph, *, w8_weights=(), operator_prices=None):
    """Schedule the priceable subgraph; unpriced cuts keep dependencies at zero cost.

    A shape adapter can supply per-call (resource, microseconds) estimates for
    explicit cut keys such as ``custom.domain:Attention``.
    """
    import networkx as nx

    requested = set(w8_weights)
    prices = operator_prices or {}
    selected = set()
    tasks, pi_readers = [], []
    cuts, traffic, unique = Counter(), Counter(), {}
    pi_previous = ()
    done = {}

    def add(name, microseconds, resource, deps):
        tasks.append(Task(name, ceil(microseconds * TICK_HZ / 1e6),
                          (resource,) if resource else (), tuple(dict.fromkeys(deps))))
        return name

    for node in nx.topological_sort(graph):
        data = graph.nodes[node]
        depends = tuple(done[p] for p in graph.predecessors(node))
        if data["op"] in ("Input", "InputLayer", "Initializer"):
            done[node] = add(f"{node}.ready", 0, None, ())
            continue
        match = projection(graph, node)
        if match is None:
            key = f'{data.get("domain") or graph.graph["format"]}:{data["op"]}'
            cuts[key] += 1
            resource, microseconds = prices.get(key, (None, 0))
            done[node] = add(f"{node}.cut", microseconds, resource, depends)
            continue
        weight, matrix, transpose = match
        w8 = weight in requested
        if w8:
            selected.add(weight)
            if matrix.columns != 512 or matrix.rows % 128:
                raise ValueError(f"unsupported W8 band geometry for {weight}")
            slabs = ((128 * (512 + 4), 128 * 512),) * (matrix.rows // 128)
        else:
            slabs = tuple(matrix.slabs())
        total = sum(size for size, _ in slabs)
        layout = (total, matrix.rows, matrix.columns, transpose)
        if unique.setdefault(weight, layout) != layout:
            raise ValueError(f"incompatible packed layouts for shared weight {weight}")
        traffic[f"w{8 if w8 else 4}_bytes"] += total
        traffic["projection_calls"] += 1
        for i, (size, macs) in enumerate(slabs):
            name = f"{node}.{i}"
            reader = f"{name}.finish"
            fetch = add(f"{name}.pi", PI_SETUP_US + size / PI_MB_S, "pi",
                        pi_previous + tuple(pi_readers[-2:-1]))
            rsp = add(f"{name}.rsp", macs / (W8_MMAC_S if w8 else W4_MMAC_S),
                      "rsp", (*depends, fetch))
            depends = (add(reader, 18 if w8 else 0, "cpu" if w8 else None, (rsp,)),)
            pi_readers.append(depends[0])
            pi_previous = (fetch,)
        done[node] = add(f"{node}.projected", 0 if w8 else 20 + matrix.rows / 24,
                         None if w8 else "cpu", depends)

    if requested != selected:
        raise ValueError(f"unlowered W8 weights: {sorted(requested - selected)}")
    if prices.keys() - cuts.keys():
        raise ValueError(f"unknown cut prices: {sorted(prices.keys() - cuts.keys())}")
    schedule = schedule_tasks(tasks, {"pi": 1, "rsp": 1, "cpu": 1})
    return {
        "evidence": schedule.evidence,
        "scope": "One warm cart-sourced projection schedule with unknown-cost operator cuts. "
                 "Excludes state, storage placement, SD and shared-RDRAM contention.",
        "operator_cuts": dict(cuts),
        **({"priced_operator_cuts": dict(prices)} if prices else {}),
        "traffic": dict(traffic),
        "unique_projection_bytes": sum(layout[0] for layout in unique.values()),
        "resource_service_ms": {k: v / TICK_HZ * 1000
                                for k, v in schedule.resource_busy_ticks.items()},
        "projection_schedule_ms": schedule.makespan_ticks / TICK_HZ * 1000,
    }
