"""Price a whole-expert N1 retention cut at an admitted pair."""

from itertools import accumulate

from codesign.planner import model_n1, pass_n1, shape
from codesign.tick_e2e import joint_assembly, model_description, prefix_timeline, shape_placement
from codesign.tick_e2e.joint_residency import CatalogSpan


def _admitted_pair(wave, catalog, pair_index):
    groups = joint_assembly.groups(wave)
    if type(pair_index) is not int or not 0 <= pair_index < len(groups):
        raise ValueError("pair index outside the admitted visit")
    keys, consumers, _ = groups[pair_index]
    loads = [load for load in wave.assembly.loads if load[0] in keys]
    if len(loads) != 2 or len(consumers) != 1:
        raise ValueError("N1 retention requires two complete operands for one consumer")
    (consumer,) = consumers
    by_id = {request.id: request for request in wave.requests}
    pair = [tuple(by_id[key] for key in load) for load in loads]
    if any(not isinstance(request.band, CatalogSpan) or request.sd is not None
           or request.join is None for load in pair for request in load):
        raise ValueError("N1 retention requires PI-only catalog requests with a restore")

    bound = wave.model.bindings[consumer]["fragments"]
    operands = []
    for load in pair:
        obj = catalog.obj.get(bound[load[0].id]["object"])
        fragments = tuple((request.band.source, request.band.pi_bytes) for request in load)
        offsets = tuple(accumulate((length for _, length in fragments), initial=0))[:-1]
        if (obj is None or obj.kind != "expert" or fragments != tuple(shape.transfers(obj))
                or tuple(bound[request.id]["offset"] for request in load) != offsets
                or any(bound[request.id]["object"] != obj.name or request.band.role != obj.name
                       or request.band.image != catalog.manifest["export_sha256"]
                       for request in load)):
            raise ValueError("PI request fragments do not identify a complete N1 expert")
        packets = [model_description.Packet(request.id, request.band, bound[request.id]["offset"],
                                            request.consumers, request.known_after)
                   for request in load]
        operands.append(dict(expert=obj.name, fragments=fragments, packets=packets,
                             pi=sum(request.pi.value + request.join.value for request in load)))
    if operands[0]["expert"] == operands[1]["expert"]:
        raise ValueError("N1 expert pair requires distinct operands")
    return operands, consumer


def compile_pair(route, slots, *, seconds=1, pair_index=0, operand=0, visits=1, setup_ticks=0):
    """Compare cold and retained pair service within one admitted N1 visit.

    The supplied route is already admitted. The two transient operands are
    reserved by the N1 pass planner. PI fragments are physically distinct
    transfers into one whole expert operand. The paired consumer needs both
    operands, so a PI page edge is never an N1 retention cut.

    ``operand`` selects the first or second load. Use ``None`` to select the
    greater modeled saving in the same guarded slot, with ties in load order.
    visits is an explicit reuse scenario, never a lookup of future routes.
    setup_ticks is the incremental cost of making either whole operand resident.
    """
    if operand is not None and (type(operand) is not int or operand not in (0, 1)):
        raise ValueError("operand must be 0, 1 or None")
    catalog = shape.Shape()
    placement_model, grant, _, transient = pass_n1.inputs(catalog, slots)
    geometry = placement_model["expert_layers"][0]
    wave = model_n1.layer(route)(1)
    pair, consumer = _admitted_pair(wave, catalog, pair_index)

    # Keep the modeled PI and restore gap in one serialized transfer service.
    # The RSP price is counted once, after the last operand has joined.
    use = wave.model.event_prices[consumer].value
    first_pi, second_pi = (load["pi"] for load in pair)

    def price(first, second):
        return prefix_timeline.timeline((prefix_timeline.PacketTime(0, first, 0),
                                         prefix_timeline.PacketTime(0, second, use)),
                                        pages=1, landings=2)

    cold = price(first_pi, second_pi)
    choices = tuple(dict(expert=load["expert"], legal_cuts=(len(load["packets"]),),
                         retained=warm, avoided_ticks=cold["elapsed"]-warm["elapsed"])
                    for load, warm in zip(pair, (price(0, second_pi), price(first_pi, 0))))
    selected = operand
    if selected is None:
        selected = max(range(len(choices)), key=lambda i: choices[i]["avoided_ticks"])
    packets = pair[selected]["packets"]
    group, size = geometry["group"], geometry["payload_bytes"]
    layout = {key: geometry[key] for key in ("alignment", "guard_before", "guard_after")}
    model = shape_placement.describe(placement_model, [(0, group, size, packets)], {0: layout})
    full = len(packets)
    choice = choices[selected]
    service = shape_placement.PrefixTiming(cold["elapsed"], {0:{full:choice["avoided_ticks"]}},
                                           {0:{full:setup_ticks}})
    placement, audit = shape_placement.compile_prefixes(
        model, grant, {0: (1,)}, {0: (full,)}, seconds=seconds,
        profiles=(service,), decisions=visits,
    )
    slot_owner = None
    if placement["slots"]:
        (slot,) = placement["slots"]
        slot_owner = dict(slot=slot["id"], expert=choice["expert"], operand=selected)
    return dict(model=model, placement=placement, placement_audit=audit, transient=transient,
                fragments=[load["fragments"] for load in pair], pair_index=pair_index,
                choices=choices, slot_owner=slot_owner, cold=cold, **choice)
