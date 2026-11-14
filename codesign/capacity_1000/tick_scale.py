"""Geometry-scaled Tick pricing of the validated G3 two-token graph.

The Tick compiler only builds the exact shipped geometry, so a candidate is
priced by replaying the validated cross-token-prefetch graph with every priced
event rescaled by the quantity it actually depends on (tile count, row count,
attention heads, vector width, or PI bytes). Dependency topology, ring policy
and resource contention stay those of the validated graph. Every figure from
this module is SIM-UNVALIDATED / EXTRAPOLATED for any geometry other than the
shipped one; the shipped geometry reproduces the existing Tick cadence exactly.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

from .model import (REFERENCE, TICKS_PER_MS, Geometry, expert_bytes, matrices, pi_transfer_ticks,
                    shared_bytes, tiles)

PHYSICAL_ANCHOR_MS = 778.213142       # fast-PI physical cadence of the shipped build
MAT_RE = re.compile(r'^(?:p\d+|token)\.(?P<m>q|k|v|o|wg|wu|wd|eg|eu|ed|rank_a|rank_b|engram_projection)\.(?P<rest>.+)$')
FFN_TILE_RE = re.compile(r'^tile\d+\.')
SCALES_PRICE_SLOPE = Fraction(5, 4)   # sp_input_dma_scales_2d ticks: 64 B -> 45, 80 B -> 65, 88 B -> 75
SCALES_PRICE_OFFSET = 35
_DIMS = {'q': ('d', 'd'), 'o': ('d', 'd'), 'k': ('kv', 'd'), 'v': ('kv', 'd'), 'wg': ('fs', 'd'),
         'wu': ('fs', 'd'), 'wd': ('d', 'fs'), 'eg': ('fe', 'd'), 'eu': ('fe', 'd'), 'ed': ('d', 'fe'),
         'rank_a': ('hr', 'd'), 'rank_b': ('vocab', 'hr'), 'engram_projection': ('eng', 'd')}


def dims(g: Geometry) -> dict[str, int]:
    return {'d': g.d_model, 'kv': g.kv_dim, 'fs': g.ffn_shared, 'fe': g.ffn_expert, 'hr': g.head_rank,
            'vocab': g.vocab, 'eng': g.engram_dim}


def mat_shape(name: str, g: Geometry) -> tuple[int, int]:
    d = dims(g)
    rows, cols = _DIMS[name]
    return d[rows], d[cols]


def classify(local: str, operation: str) -> str:
    """Scaling class of one semantic event id; 'fixed:*' and 'fallback:*' keep the validated price."""
    match = MAT_RE.match(local)
    if match:
        m, rest = match['m'], match['rest']
        if operation in ('rsp_scaled_i4_group', 'sp_input_dma_weight') or \
                (operation == 'sp_input_dma_activation' and '.chunk' in rest):
            return f'mat:{m}:events'
        if rest.endswith('scales'):
            return f'mat:{m}:scales'
        if rest.endswith(('output', '.dma')) or FFN_TILE_RE.match(rest) or rest.endswith('unpack') \
                or rest.endswith('invalidate'):
            return f'mat:{m}:rows'
        if rest.endswith(('activation_writeback', 'sums_writeback', 'sp.activation')) or operation == 'sp_input_dma_activation':
            return f'mat:{m}:K'
        if operation in ('sp_input_dma_sums', 'cache_writeback'):
            return 'fixed:sums'
        return f'fallback:{m}:{operation}'
    if local.startswith('load') and operation == 'pi_weight':
        return 'pi:shared' if local.endswith('.shared') else 'pi:expert'
    if '.attention.' in local:
        return 'attn'
    for suffix, cls in (('norm_q', 'dim:d'), ('norm_ffn', 'dim:d'), ('o_quant', 'dim:d'),
                        ('expert_requant', 'dim:d'), ('shared_down_quant', 'dim:fs'),
                        ('expert_down_quant', 'dim:fe'), ('swiglu_shared', 'dim:fs'),
                        ('swiglu_expert', 'dim:fe'), ('rope_kv', 'dim:rope'), ('attention_residual', 'dim:d'),
                        ('step_embedding', 'dim:d')):
        if local.endswith('.' + suffix):
            return cls
    if local == 'token.input_pi':
        return 'dim:d'
    if local.startswith('token.sample'):
        return 'dim:vocab'
    if operation in ('fence', 'dma_wait_idle', 'sp_dma_issue', 'rsp_submit', 'external_input'):
        return 'fixed:control'
    return f'fallback:{operation}'


def _ratio(num: int, den: int) -> Fraction:
    return Fraction(num, den)


def class_factor(cls: str, g: Geometry, r: Geometry = REFERENCE) -> Fraction | None:
    """Candidate/reference price ratio of one class; None for classes priced absolutely."""
    kind = cls.split(':', 1)[0]
    if kind in ('fixed', 'fallback'):
        return Fraction(1)
    if cls.startswith('pi:'):
        return None
    if cls == 'attn':
        return _ratio(g.n_heads * g.ctx, r.n_heads * r.ctx)
    if kind == 'dim':
        name = cls.split(':')[1]
        if name == 'rope':
            return _ratio(g.d_model + g.kv_dim, r.d_model + r.kv_dim)
        return _ratio(dims(g)[name], dims(r)[name])
    _, m, what = cls.split(':')
    rows_c, k_c = mat_shape(m, g)
    rows_r, k_r = mat_shape(m, r)
    if what == 'events':
        return _ratio(tiles(rows_c, k_c), tiles(rows_r, k_r))
    if what == 'rows':
        return _ratio(rows_c, rows_r)
    if what == 'K':
        return _ratio(k_c, k_r)
    if what == 'scales':
        return None
    raise ValueError(cls)


def absolute_ticks(cls: str, g: Geometry, r: Geometry, ref_ticks: int) -> int:
    """Per-event ticks for classes priced from the candidate's own size (PI weights, scale-vector DMA)."""
    if cls == 'pi:shared':
        return pi_transfer_ticks(shared_bytes(g))
    if cls == 'pi:expert':
        return pi_transfer_ticks(expert_bytes(g))
    _, m, _ = cls.split(':')
    rows_c, k_c = mat_shape(m, g)
    rows_r, k_r = mat_shape(m, r)
    count = _ratio(rows_c, rows_r)
    if k_c == k_r:
        return -(-(ref_ticks * count).numerator // (ref_ticks * count).denominator)
    size = Fraction(k_c, 8)
    price = max(Fraction(0), SCALES_PRICE_SLOPE * size - SCALES_PRICE_OFFSET)
    scaled = price * count
    return -(-scaled.numerator // scaled.denominator)


def scale_prices(base: dict, classes: dict, g: Geometry, r: Geometry = REFERENCE) -> dict:
    """Rescale one profile's per-event prices (Quantity map keyed by semantic id) to geometry g."""
    factors: dict[str, Fraction | None] = {}
    out = {}
    for local, quantity in base.items():
        cls = classes.get(local, 'fallback:unknown')
        if cls not in factors:
            factors[cls] = class_factor(cls, g, r)
        factor = factors[cls]
        ref = quantity.value
        if factor is None:
            ticks = absolute_ticks(cls, g, r, ref)
        elif factor == 1:
            ticks = ref
        else:
            scaled = ref * factor
            ticks = -(-scaled.numerator // scaled.denominator)
        out[local] = quantity if ticks == ref else replace(quantity, value=ticks)
    return out


def fallback_ledger(base: dict, classes: dict) -> dict:
    """Priced ticks per class that kept the validated price (no geometry dependence modeled)."""
    tally = Counter()
    for local, quantity in base.items():
        cls = classes.get(local, 'fallback:unknown')
        if cls.startswith(('fallback', 'fixed')) and quantity.value:
            tally[cls] += quantity.value
    return {k: v / TICKS_PER_MS for k, v in sorted(tally.items())}


class RefTick:
    """Validated two-token graph for one ring variant, priced under the three Tick profiles."""

    PROFILE_KW = {'none': None, 'lower': 'lower', 'upper': 'upper'}

    def __init__(self, shared_slots: int = 3, expert_slots: int = 3):
        from codesign.tick_e2e import analyze_path_2toks as A
        from codesign.tick_e2e import g3_recipe
        from codesign.tick_e2e.analyze_ring_prefetch import ring_policy
        from codesign.tick_e2e.service_catalog import price_graph
        from codesign.tick_e2e.spec import Spec
        from codesign.tick_e2e.test_compiler import supported
        from codesign.tick_e2e.token_sequence import compile_sequence
        self.A, self.zero = A, A.ZERO
        self.slots = (shared_slots, expert_slots)
        g3_recipe.RING_SLOTS = shared_slots
        graph = compile_sequence(Spec.from_dict(supported()), 2, first_token=False,
                                 expanded_g3=True, cross_token_prefetch=True)
        graph = ring_policy(graph, expert_slots=None if expert_slots == shared_slots else expert_slots)
        self.graph = replace(graph, complete=True, omissions=())
        self.single = tuple(replace(e, id=e.id.split('.', 1)[1]) for e in graph.events if e.id.startswith('t0.'))
        self.classes = {e.id: classify(e.id, e.operation) for e in self.single}
        single = SimpleNamespace(events=self.single, complete=False, omissions=())
        self.base = {}
        for name, group_profile in self.PROFILE_KW.items():
            kw = dict(A.PROFILES, **({'group_profile': group_profile} if group_profile else {}))
            self.base[name] = dict(price_graph(single, **kw).prices)
        self.priced_events = [(e.id, e.id.split('.', 1)[1]) for e in self.graph.events if e.service_ref is not None]

    def cadence(self, profile: str, g: Geometry = REFERENCE) -> dict:
        """Replay the two-token graph with prices scaled to geometry g; cadence of the last interval."""
        from codesign.tick_e2e.replay import replay
        scaled = scale_prices(self.base[profile], self.classes, g)
        prices = {full: scaled.get(local, self.zero) for full, local in self.priced_events}
        spans = replay(self.graph, {}, event_prices=prices)
        ends = {s.event_id: s.end for s in spans if s.event_id.endswith('token.bookkeeping_and_sync')}
        start, end = (ends[f't{i}.token.bookkeeping_and_sync'] for i in (0, 1))
        load = Counter()
        for local, quantity in scaled.items():
            event_resources = self._resources.get(local, ())
            for resource in event_resources:
                load[resource] += quantity.value
        return {'cadence_ms': (end - start) / TICKS_PER_MS,
                'load_ms': {k: v / TICKS_PER_MS for k, v in sorted(load.items())}}

    @property
    def _resources(self):
        if not hasattr(self, '_res_cache'):
            self._res_cache = {e.id: e.resources for e in self.single}
        return self._res_cache
