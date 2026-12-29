"""External demand and memory choices for one observed decoder decision.

The deployed factory binds one measurement set. Callers can supply different
geometry, ranked routes and service envelopes without changing the solver.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import description_v8
from native_workload_v6 import sequence


@dataclass(frozen=True)
class TokenInputs:
    description: dict
    routes: tuple
    phase_index: int
    phase: dict
    attention_phase: dict
    score: dict
    ring_price: dict
    physical: dict
    native: dict
    placement: Path
    attention_cart: tuple
    head_cart: tuple
    native_cart: tuple
    offsets: tuple | None = (0,)  # None searches every aligned start in the linked arena.
    landing_count: int = 2
    scratch_guards: tuple = (64, 64)
    prompt_phase: int = 1

    @classmethod
    def deployed(cls, timed, lane, *, phase_index=2, offsets=(0,), landing_count=2,
                 description=None, routes=None):
        """Load the mixed reader's measured controls. Grant no physical memory."""
        def read(name):
            return json.loads((timed/name).read_text())

        def capture(run):
            value, = run['captures'].values()
            return value['result']['phases']

        if description is None:
            description = description_v8.default()
        if routes is None:
            routes = read('staged-route/SIM-ROUTES.json')['positions']
        dense = read('fixed-slots/JOINT-ATTENTION-SCORE.json')
        rolling = read('fixed-slots/JOINT-RING-SCORE.json')
        native = read('fixed-slots/JOINT-RING-NATIVE-CHUNKS.json')['phases'][str(phase_index)]
        return cls(description, tuple(routes), phase_index,
                   capture(read('fixed-slots/DOWN-ACTIVE-SCORE.json'))[phase_index],
                   capture(dense['serial'])[phase_index],
                   capture(rolling['rolling'])[phase_index],
                   capture(rolling['baseline'])[1]['ring'],
                   read('planned-resident/SIM-PHYSICAL-DEMAND.json'), native,
                   lane/'placement.json', (0x12200800, 0x12d94800),
                   (0x10800800, 0x11b3ba00), (0x12000200, 0x12010200),
                   None if offsets is None else tuple(offsets), landing_count)

    def memory(self, layout):
        if len(layout) != self.landing_count:
            raise ValueError('landing count differs from grant')
        return dict(landing_count=len(layout), attention_cart=list(self.attention_cart),
                    head_cart=list(self.head_cart), native_cart=list(self.native_cart))

    def ranked(self):
        """One ranked observation per layer. Masks cannot establish rank."""
        doc = self.description
        rows = [r for r in self.routes if r['phase'] == self.phase_index]
        routed = {r['layer']:r for r in rows}
        if (len(rows) != len(routed) or set(routed) != set(range(doc['layers'])) or
                len({r['position'] for r in rows}) != 1):
            raise ValueError('missing, duplicate or mixed-position observations')
        for row in rows:
            ids = row['ids']
            if (len(ids) != doc['top_k'] or len(set(ids)) != len(ids) or
                    any(type(x) != int or not 0 <= x < doc['experts'] for x in ids)):
                raise ValueError('invalid expert rank vector')
        return routed

    def layers(self):
        from codesign.event_sim.v8_layer_replay import admit_layer
        observations = {'positions':self.routes}
        return [admit_layer(self.physical, observations, layer,
                            description=self.description, phase_index=self.phase_index)
                for layer in range(self.description['layers'])]

    def native_sequence(self, nm):
        if self.native['input'] != self.score['input']:
            raise ValueError('native reads and measured decision disagree')
        low, high = nm['scratch']
        left, right = self.scratch_guards
        if min(left, right) < 0 or low+left >= high-right:
            raise ValueError('invalid native scratch guards')
        scratch = low+left, high-right
        return scratch, sequence(self.native, scratch=scratch, cart=self.native_cart,
                                 buffer=nm['buffer'], phase=self.phase_index)

    def landings(self, nm):
        """Only expose addresses inside the linked, active landing grants."""
        if type(self.landing_count) != int or self.landing_count not in (1, 2):
            raise ValueError('invalid PI landing choices')
        arena = nm['jp_landing_arena']
        base, end = nm['hp_second']
        size = end-base
        start, limit = nm['buffer']
        primary = start, start+size
        if (size <= 0 or start % 64 or base % 64 or base < arena[0] or primary[1] > limit
                or end > arena[1] or (start < arena[1] and arena[0] < primary[1])):
            raise ValueError('invalid linked PI landings')
        if self.landing_count == 1:
            if self.offsets not in (None, (0,)):
                raise ValueError('no offset is available for a single primary landing')
            return (primary,), (('primary', (primary,)),)
        from codesign.tick_e2e.joint_residency import Grant
        grant = Grant((arena,), align=64, guard_before=0, guard_after=0)
        offsets = self.offsets
        if offsets is None:
            offsets = tuple(addr-arena[0] for addr in grant.addresses(size))
        if not offsets or any(type(x) is not int for x in offsets) or len(set(offsets)) != len(offsets):
            raise ValueError('invalid PI landing choices')
        layouts = []
        for x in offsets:
            # Positions are relative to the containing arena, including after
            # the linker has moved hp_second to a previously selected position.
            if not grant.permits(arena[0]+x, size):
                raise ValueError('secondary landing escapes linked grant')
            layouts.append((f'hp+{x:#x}', (primary, (arena[0]+x, arena[0]+x+size))))
        return (primary, arena), tuple(layouts)


def native_groups(rows):
    """Anchor complete native objects at their next packed consumer.

    Dependencies through other native objects inherit that object's anchor.
    This retains chunk order, including multi-read rows within one object.
    """
    groups = {}
    owners = {}
    for row in reversed(rows):
        consumer = row['before_operator']
        owners[row['object']] = owners.get(consumer, consumer)
    visited = set()
    last = None
    for row in rows:
        anchor = owners[row['object']]
        if anchor != last and anchor in visited:
            raise ValueError('native consumer order is not contiguous')
        visited.add(anchor)
        groups.setdefault(anchor, []).append(row)
        last = anchor
    return groups

# Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
