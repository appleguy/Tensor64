"""G3 Tick recipe imported as unpriced graph structure, not as timing data.

Source: codesign/event_sim/g3_sim.py _simulate, _pass, _gemv, _attention.
This legacy model is not a complete runtime trace: in particular it omits
next-token router work and individual transfer-coherency operations. Those must
be added before this partial graph may be called a complete token DAG.
"""
from __future__ import annotations

import re

from codesign.event_sim import g3_sim as g3

from .event_ir import Event, Graph
from .inventory import Quantity

SOURCE = 'codesign/event_sim/g3_sim.py:_simulate,_pass,_gemv,_attention'
ROUTE_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/stage_trained_router.py:stage'


class KernelRegistry:
    """Recipe registry: plugins expand operations, never choose service costs."""
    def __init__(self):
        self._recipes = {}

    def register(self, name, recipe):
        if not name or name in self._recipes or not callable(recipe):
            raise ValueError('invalid or duplicate kernel')
        self._recipes[name] = recipe

    def expand(self, name, *args, **kwargs):
        if name not in self._recipes:
            raise ValueError('unknown kernel: ' + name)
        return self._recipes[name](*args, **kwargs)


class _Builder:
    def __init__(self):
        self.events = []
        self.names = set()

    def add(self, name, resources, duration_ms=0, deps=(), kind='', size=0):
        # duration_ms is required by the legacy recipe interface but discarded:
        # the historical walls and fitted scale are not service prices.
        resources = (resources,) if isinstance(resources, str) else tuple(resources)
        deps = tuple(dict.fromkeys(x for x in deps if x is not None))
        # CPU epilogues are serialized by the legacy Tick CPU queue; make
        # that numerical tile order explicit rather than relying on a queue.
        tile = re.fullmatch(r'(.+)\.epi(\d+)', name)
        if tile and int(tile.group(2)) > 0:
            previous = f'{tile.group(1)}.epi{int(tile.group(2)) - 1}'
            if previous in self.names and previous not in deps:
                deps += (previous,)
        if name in self.names or any(x not in self.names for x in deps):
            raise ValueError('invalid or out-of-order recipe event: ' + name)
        q = Quantity(size, 'byte', 'SIM-TICK', SOURCE) if size else None
        self.events.append(Event(name, kind or 'operation', deps, resources, SOURCE,
                                 f'g3.{name}' if resources else None, q))
        self.names.add(name)
        return name

    def external(self, name, source):
        self.events.append(Event(name, 'external_input', (), (), source))
        self.names.add(name)
        return name


def compile_g3_reference() -> Graph:
    """Recreate default legacy G3 recipe with explicit route input gating.

    External route input represents the *previous token's* published choices;
    the first-token route setup is a separate, currently unimplemented path.
    """
    cfg = g3.PASS26
    registry = KernelRegistry()
    registry.register('g3.pass', g3._pass)
    registry.register('g3.gemv', g3._gemv)
    b = _Builder()
    begin = b.add('token.begin', (), deps=(), kind='fence')
    routes = b.external('token.prior_routes_published', ROUTE_SOURCE)
    sd = b.add('token.sd_usb', ('pi', 'sd_usb'), deps=(begin,), kind='sd_usb', size=g3.SD_BYTES)
    row = b.add('token.input_pi', 'pi', deps=(sd,), kind='input_pi', size=g3.INPUT_ROW_BYTES)
    inp = b.add('token.input_decode', 'cpu', deps=(row,), kind='cpu')
    load = {}

    def schedule_load(k, shared_release, full_release):
        shared = b.add(f'load{k:02d}.shared', 'pi', deps=(shared_release,),
                       kind='pi_weight', size=g3.SHARED_BYTES)
        addr = b.add(f'load{k:02d}.expert_address', 'cpu', deps=(routes,), kind='expert_address')
        allowed = b.add(f'load{k:02d}.expert_allowed', (), deps=(shared, full_release, addr), kind='ring_fence')
        load[k] = b.add(f'load{k:02d}.expert', 'pi', deps=(allowed,),
                        kind='pi_weight', size=g3.EXPERT_BYTES)

    for k in range(3):
        schedule_load(k, inp, inp)
    prior = inp
    for group in range(g3.GROUPS):
        for visit in range(2):
            for layer in range(2):
                k = group * 2 + layer
                idx = 4 * group + 2 * visit + layer
                ready = b.add(f'pass{idx:02d}.ready', (), deps=(prior, load[k]), kind='fence')
                if visit == 0:
                    ready = b.add(f'pass{idx:02d}.map', 'cpu', deps=(ready,), kind='cpu')
                shared, prior = registry.expand('g3.pass', b, idx, ready, cfg)
                if visit == 1 and k + 3 < g3.GROUPS * 2:
                    schedule_load(k + 3, shared, prior)
    eng_cpu = b.add('token.engram_cpu', 'cpu', deps=(prior, sd), kind='cpu')
    eng = registry.expand('g3.gemv', b, 'token.engram_projection', 1024, g3.D, eng_cpu, cfg)
    head_a = registry.expand('g3.gemv', b, 'token.rank_a', 128, g3.D, eng, cfg)
    prep = b.add('token.head_rank_quant', 'cpu', deps=(head_a,), kind='cpu')
    head_b = registry.expand('g3.gemv', b, 'token.rank_b', 16384, 128, prep, cfg)
    head = b.add('token.head_cpu', 'cpu', deps=(head_b,), kind='cpu')
    b.add('token.bookkeeping_and_sync', (), deps=(head,), kind='fence')
    return Graph(tuple(b.events))
