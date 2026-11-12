"""Frozen scratch copy of opt-in ring-policy structure (not timing calibration).

Copied from a concurrent experimental analyzer with SHA-256
3503cb6392751e74d515508c5d9909736c7beb65bcdb0d31adbf4410507cd44af.
Does not model physical layout/I-cache/RDRAM or guarantee ring timing.
New module only; no shared runtime/compiler modifications.
"""
from dataclasses import replace
import re
from . import g3_recipe
from .event_ir import Graph

def ring_policy(graph: Graph, *, expert_slots: int | None = None,
                whole_slot_release: bool = False) -> Graph:
    """Apply an opt-in ring policy; canonical Graph checks every ownership edge.

    The shared geometry is the RING_SLOTS setting used to compile graph.
    Expert slots may be reduced independently. Full-slot release models the
    G3_RING_REGIONS-off gate while retaining the same two PI phase services.
    No timing or memory-capacity claim is introduced by this transform.
    """
    slots = g3_recipe.RING_SLOTS
    experts = slots if expert_slots is None else expert_slots
    if type(slots) is not int or not 2 <= slots <= 10:
        raise ValueError('ring slots must be between 2 and 10')
    if type(experts) is not int or not 2 <= experts <= slots:
        raise ValueError('expert slots must be between 2 and ring slots')
    if type(whole_slot_release) is not bool:
        raise TypeError('whole_slot_release must be boolean')
    if whole_slot_release and experts != slots:
        raise ValueError('whole-slot release requires matching ring geometries')
    if experts == slots and not whole_slot_release:
        return graph

    def expert_ref(ref):
        match = re.fullmatch(r'ring(\d+)\.expert@(\d+)', ref)
        if not match:
            return ref
        absolute = int(match[2]) * slots + int(match[1])
        return f'ring{absolute % experts}.expert@{absolute // experts}'

    events = []
    for event in graph.events:
        deps = event.prerequisites
        if whole_slot_release and re.fullmatch(r't\d+\.load\d+\.shared', event.id):
            deps = tuple(d.removesuffix('.shared_retired') + '.retired'
                         if d.endswith('.shared_retired') else d for d in deps)
        match = re.fullmatch(r't(\d+)\.load(\d+)\.expert_allowed', event.id)
        if experts != slots and match:
            absolute = int(match[1]) * 10 + int(match[2])
            deps = tuple(d for d in deps if not re.fullmatch(r't\d+\.p\d+\.retired', d))
            if absolute >= experts:
                token, load = divmod(absolute - experts, 10)
                last_pass = 4 * (load // 2) + 2 + load % 2
                deps += (f't{token}.p{last_pass:02d}.retired',)
        events.append(replace(event, prerequisites=deps,
                              reads=tuple(expert_ref(r) for r in event.reads),
                              writes=tuple(expert_ref(r) for r in event.writes)))
    leases = []
    for lease in graph.leases:
        region, generation = expert_ref(f'{lease.region}@{lease.generation}').rsplit('@', 1)
        leases.append(replace(lease, region=region, generation=int(generation)))
    return Graph(tuple(events), tuple(leases), complete=False,
                 omissions=graph.omissions + ('ring topology/release alternative not physically validated',))
