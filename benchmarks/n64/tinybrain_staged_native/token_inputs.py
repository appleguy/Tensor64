"""External demand and memory choices for one observed decoder decision.

The deployed factory binds one measurement set. Callers can supply different
geometry, ranked routes and service envelopes without changing the solver.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import description_v8
from native_workload_v6 import sequence


DEFAULT_BINDING = Path(__file__).with_name('v6_decision_inputs.json')


def decision_options():
    """Share the deployment and retrospective replay search domain."""
    import argparse
    parser = argparse.ArgumentParser()
    for name in ('timed', 'lane', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('link', nargs='?', default=argparse.SUPPRESS)
    parser.add_argument('--binding', type=Path, default=DEFAULT_BINDING)
    parser.add_argument('--sensitivity-only', action='store_true',
                        help='explore proxy scores without a deployment incumbent')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--legacy-offsets', dest='all_offsets', action='store_false',
                      help='reproduce the original 0 and 0x700 experiment')
    mode.add_argument('--all-offsets', action='store_true',
                      help='enumerate every aligned placement in the linked arena (default)')
    parser.set_defaults(all_offsets=None)
    return parser


def decision_inputs(timed, lane, inputs, binding, all_offsets, single=False):
    """Use linked geometry by default. Preserve explicit caller restrictions."""
    from dataclasses import replace
    if inputs is not None:
        return replace(inputs, offsets=None) if all_offsets else inputs
    return TokenInputs.deployed(timed, lane, binding=binding, landing_count=1 if single else 2,
                                offsets=None if all_offsets is not False else
                                ((0,) if single else (0, 0x700)))


def cart_spans(doc, grants):
    """Pack declared dense demands inside external, half-open hardware grants."""
    sizes = {
        'attention': sum(m['bands'] * m['padded_bytes']
                         for layer in doc['attention'] for m in layer.values()),
        'head': sum(b['padded_bytes'] for b in doc['head']),
    }
    spans = {}
    for name in ('attention', 'head', 'native'):
        lo, limit = grants[name]
        end = lo + sizes.get(name, limit - lo)
        if (not 0 <= lo < end <= limit or lo % doc['sector_bytes'] or
                end % doc['sector_bytes']):
            raise ValueError(f'{name} demand outside aligned cartridge grant')
        if any(lo < right and left < end for left, right in spans.values()):
            raise ValueError('concurrent cartridge spans overlap')
        spans[name] = (lo, end)
    return spans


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
    incumbent: dict | None = None
    native_layout: dict | None = None
    read_only_arena: tuple | None = None
    read_only_occupied: tuple = ()

    def startup_reads(self, phase):
        """Expand the loader's ordered spans independently of the calibration trace."""
        if self.native_layout is None:
            raise ValueError("missing native startup layout")
        unit = self.description["sector_bytes"]
        size = self.native_layout["image_bytes"]
        if any(type(x) is not int or x <= 0 for x in (size, unit)):
            raise ValueError("invalid native image geometry")
        reads = []
        names = set()
        for span in self.native_layout["startup"]:
            role, start, n = span["role"], span["offset"], span["bytes"]
            repeat = span.get("repeat", 1)
            if (not isinstance(role, str) or not role or role == "embed" or
                    any(type(x) is not int for x in (start, n, repeat)) or
                    start < 0 or min(n, repeat) < 1 or start + n * repeat > size or
                    repeat > phase["calls"] - len(reads)):
                raise ValueError("invalid native startup span")
            for i in range(repeat):
                name = f"{role}.{i}" if "repeat" in span else role
                if name in names:
                    raise ValueError("duplicate native startup read")
                names.add(name)
                offset = start + n * i
                sectors = (offset % unit + n + unit - 1) // unit
                reads.append((name, role, offset, n, sectors))
        if (len(reads) != phase["calls"] or sum(r[3] for r in reads) != phase["bytes"] or
                sum(r[4] for r in reads) * unit != phase["pi_bytes"]):
            raise ValueError("unverified bootstrap schedule")
        return tuple(reads)

    def timing(self, layouts, *, sensitivity_only=False):
        """The comparison applies only to an existing layout on this image."""
        ref = self.incumbent
        if sensitivity_only or ref is None or ref['image'] != self.description['image']:
            return None
        windows = tuple(map(tuple, ref['windows']))
        if not any(windows == layout for _, layout in layouts):
            return None
        timing = dict(windows=windows, early=ref['early'], margin_ticks=ref['margin_ticks'])
        if "exposed_issue_ticks" in ref:
            timing["exposed_issue_ticks"] = ref["exposed_issue_ticks"]
        return timing

    @classmethod
    def deployed(cls, timed, lane, *, phase_index=2, offsets=(0,), landing_count=2,
                 description=None, routes=None, binding=DEFAULT_BINDING):
        """Load the mixed reader's measured controls. Grant no physical memory."""
        spec = json.loads(Path(binding).read_text())

        def read(name):
            return json.loads((timed/spec[name]).read_text())

        def capture(run):
            value, = run['captures'].values()
            return value['result']['phases']

        if description is None:
            description = (read('description') if 'description' in spec
                           else description_v8.default())
        spans = cart_spans(description, spec['cart'])
        if routes is None:
            routes = read('routes')['positions']
        dense = read('attention')
        rolling = read('ring')
        native = read('native')['phases'][str(phase_index)]
        inputs = cls(description, tuple(routes), phase_index,
                     capture(read('service'))[phase_index],
                     capture(dense['serial'])[phase_index],
                     capture(rolling['rolling'])[phase_index],
                     capture(rolling['baseline'])[1]['ring'],
                     read('physical'), native, lane/spec['placement'],
                     spans['attention'], spans['head'], spans['native'],
                     None if offsets is None else tuple(offsets), landing_count,
                     incumbent=spec.get('incumbent'), native_layout=spec.get('native_layout'))
        if 'read_only_reservation' not in spec:
            return inputs
        reservation = spec['read_only_reservation']
        if isinstance(reservation, str):
            reservation = json.loads((Path(binding).parent/reservation).read_text())
        if not isinstance(reservation, dict) or not isinstance(reservation.get('occupied'), list):
            raise ValueError('missing independent read-only reservation')
        inputs = inputs.with_read_only_arena(arena=reservation.get('arena'),
                                             occupied=reservation['occupied'])
        lo, hi = inputs.read_only_arena
        if 'charge' in reservation and reservation['charge'] != hi-lo:
            raise ValueError('read-only charge differs from reservation')
        # The binding owns the full address-space partition. A symbol map
        # alone omits unallocated, stack and heap ranges and cannot grant them.
        cursor = 0x80000000
        for start, end in sorted((*inputs.read_only_occupied, inputs.read_only_arena)):
            if start > cursor:
                raise ValueError('gap in read-only reservation exclusions')
            cursor = max(cursor, end)
        if cursor != 0x80800000:
            raise ValueError('incomplete read-only reservation exclusions')
        return inputs

    def with_read_only_arena(self, *, arena, occupied):
        """Opt in before comparing implementations that share a linker slot."""
        from dataclasses import replace
        from joint_decision_v8 import plan_read_only_arena
        if self.read_only_arena is not None:
            raise ValueError('duplicate read-only arena reservation')
        spans = tuple(occupied) if occupied is not None else ()
        doc = plan_read_only_arena({}, arena=arena, occupied=spans)
        return replace(self, read_only_arena=tuple(doc['read_only_arena']),
                       read_only_occupied=tuple(map(tuple, spans)))

    def memory(self, layout):
        if len(layout) != self.landing_count:
            raise ValueError('landing count differs from grant')
        memory = dict(landing_count=len(layout), attention_cart=list(self.attention_cart),
                      head_cart=list(self.head_cart), native_cart=list(self.native_cart))
        if self.read_only_arena is not None:
            from joint_decision_v8 import plan_read_only_arena
            return plan_read_only_arena(memory, arena=self.read_only_arena,
                                        occupied=(*self.read_only_occupied, *layout))
        return memory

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
        if self.read_only_arena is not None:
            from joint_decision_v8 import plan_read_only_arena
            plan_read_only_arena({}, arena=self.read_only_arena,
                                 occupied=(nm['buffer'], arena, nm['scratch']))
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
