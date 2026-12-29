"""Adapt V8 decode attention and ordinary staged gate/up to Tick."""
from dataclasses import dataclass
from fractions import Fraction

from ..tick_e2e.event_ir import Event, Graph, Lease
from ..tick_e2e.inventory import Quantity
from ..tick_e2e.workload import ModelWorkload
from .tinybrain_v6 import CONSOLE_CONTEXT, KV_BYTES_PER_POSITION, LAYERS


def decode_kv_length(prompt_positions, step):
    """Live rows at the one-based timed decode step, including its input."""
    if (type(prompt_positions) is not int or type(step) is not int
            or prompt_positions < 1 or step < 1 or prompt_positions + step > CONSOLE_CONTEXT):
        raise ValueError("invalid V8 decode position")
    return prompt_positions + step


@dataclass(frozen=True)
class AttentionFoldSlope:
    """Differential Count model for grouped FP16 attention on deployed V8.

    Calibrate using matched outside-reader attention deltas over a whole
    decision. The absolute fixed cost still comes from the caller's anchor.
    """

    first_live: int
    last_live: int
    count_delta: int
    source: str

    def __post_init__(self):
        if (not 1 <= self.first_live < self.last_live <= CONSOLE_CONTEXT
                or self.count_delta <= 0 or not self.source):
            raise ValueError("invalid V8 attention slope calibration")

    def delta_ticks(self, live, reference_live, *, layers=LAYERS):
        if (not 1 <= live <= CONSOLE_CONTEXT or not 1 <= reference_live <= CONSOLE_CONTEXT
                or type(layers) is not int or not 1 <= layers <= LAYERS):
            raise ValueError("invalid V8 attention price scope")
        ticks = Fraction(self.count_delta, (self.last_live - self.first_live) * LAYERS)
        return round(ticks * (live - reference_live) * layers)

    def price_layer(self, binding, reference_live, anchor):
        """Adjust a caller-supplied absolute fold cost for this layer only."""
        if anchor.unit != "cp0_tick":
            raise ValueError("attention anchor must use Count")
        ticks = anchor.value + self.delta_ticks(binding["kv_length"], reference_live, layers=1)
        return Quantity(ticks, "cp0_tick", "v8_kv_length_model",
                        f"{anchor.source}; context slope from {self.source}",
                        f"{self.first_live}–{self.last_live} live rows",
                        "The context slope is inferred from the paid outside-reader domain.")


def simulate(plan, price, *, identity, decode_position=None, resource_attribution=False):
    """Use the live gate order, fanout and padded wire bytes from the plan.

    The price callback supplies cp0_tick quantities per paid event. The input
    plan ends at native down boundaries, whose service must also be supplied.
    """
    model = adapt(plan, price, identity=identity, decode_position=decode_position)
    return model.replay(resource_attribution=resource_attribution)


def adapt(plan, price, *, identity, decode_position=None):
    graph, bindings = build_graph(plan, identity=identity, decode_position=decode_position)
    prices = {event.id: price(event.operation, bindings.get(event.id))
              for event in graph.events if event.service_ref is not None}
    return ModelWorkload(graph, prices, identity, bindings)


def build_graph(plan, *, identity, decode_position=None):
    """Return the dependency graph and its source bindings without pricing.

    With a zero-based decode position, start after Q/K/V are prepared and
    model the grouped FP16 fold before routing. Q/K/V and O projection
    service remain outside this linked reader graph.
    """
    if plan["schema"] != "tick-packed-reader-plan-v1":
        raise ValueError("expected the linked V8 reader plan")
    events = []
    leases = []
    bindings = {}

    def add(key, operation, predecessors, resources=(), binding=None, size=None, *,
            reads=(), writes=()):
        if binding is not None:
            bindings[key] = binding
        events.append(Event(key, operation, tuple(predecessors), resources, identity,
                            operation if resources else None,
                            Quantity(size, "byte", "bound_manifest", identity) if size else None,
                            reads, writes))

    before_route = ()
    if decode_position is not None:
        if (type(decode_position) is not int or not 0 <= decode_position < CONSOLE_CONTEXT
                or len(plan["position_ids"]) != 1):
            raise ValueError("V8 decode fold requires one live input position")
        live = decode_position + 1
        add("attention_fold", "attention_fold", (), ("cpu",), {
            "layer": plan["layer"], "position": decode_position, "kv_length": live,
            "logical_kv_read_bytes": live * (KV_BYTES_PER_POSITION // LAYERS),
        })
        before_route = ("attention_fold",)
    add("route_and_prepare", "route_prepare", before_route, ("cpu",))
    generation = 0
    for expert in plan["experts"]:
        for request in expert["requests"]:
            key = request["op_id"]
            sd, pi, release = (f"{key}.{suffix}" for suffix in ("sd", "pi", "release"))
            bytes_on_wire = request["backing_bytes"]
            cart = f"cart@{generation}"
            ram = f"landing@{generation}"
            add(sd, "sd_stage", (request["synchronous_predecessor"],), ("sd", "cart"),
                request, bytes_on_wire, writes=(cart,))
            add(pi, "pi_transfer", (sd,), ("pi", "cart"),
                request, bytes_on_wire, reads=(cart,), writes=(ram,))
            previous = pi
            for consumer in request["consumers"]:
                use = f"{key}.p{consumer['position_id']}.project"
                add(use, "projection", (previous,), ("rsp",),
                    {"packet_id": request["packet_id"], **consumer}, reads=(ram,))
                previous = use
            add(release, "release", (previous,))
            leases.extend((Lease("cart", generation, sd, pi),
                           Lease("landing", generation, pi, release)))
            generation += 1
        for drain in expert["gate_drains"]:
            add(drain["op_id"], "gate_drain", (drain["predecessor"],), ("rsp",), drain)
        add(expert["completion"], "native_down", (expert["down_predecessor"],), ("cpu",),
            {"expert": expert["expert"], "consumers": expert["consumers"]})
    add("combine", "combine", (plan["combine_predecessor"],), ("cpu",))
    return Graph(tuple(events), tuple(leases), complete=True), bindings


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
