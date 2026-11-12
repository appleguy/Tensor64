"""G3 Tick recipe imported as unpriced graph structure, not as timing data.

Source: codesign/event_sim/g3_sim.py _simulate, _pass, _gemv, _attention.
The execution recipe is unpriced and models the steady-state cache-miss path.
Optional UI, alternate cache paths, and some memory lifetimes are outside its
scope and must not be assumed free.
"""
from __future__ import annotations

import re
from dataclasses import replace

from codesign.event_sim import g3_sim as g3

from .event_ir import Event, Graph, Lease
from .inventory import Quantity
from .kernels import Kernel, KernelRegistry
from .tile_kernel import tiled_gemv
from .gemv_kernel import gemv
from . import ffn_overlap, attention, shared_scratch, dmem_ownership

# Firmware ring_sched.h frees a slot only after the whole previous occupant (shared+expert) finished its last pass.
WHOLE_SLOT_RELEASE = False
REAR_BYTES = 0  # split ring: this many bytes of each expert load use a 2-deep buffer (hardware split: 495,360)
LAZY_RETIRE = False  # with WHOLE_SLOT_RELEASE: load k+N issues at the start of the next pass
RING_SLOTS = 3  # weight ring slot count; the 4-slot/2-slot sweeps set this before compiling

SOURCE = 'codesign/event_sim/g3_sim.py:_simulate,_pass,_gemv,_attention'
ROUTE_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/stage_trained_router.py:stage'
STREAM_SOURCE = 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:chain_cache_finalize'
INPUT_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_read_input'
ENGRAM_SOURCE = 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:stream_prepare_layer,engram_real'
HEAD_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:g3_rank_head'
SAMPLER_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.c:t64_t75_select'



class _Builder:
    def __init__(self):
        self.events = []
        self.names = set()
        self.extra_leases = []

    def add(self, name, resources, duration_ms=0, deps=(), kind='', size=0, source=SOURCE, reads=(), writes=()):
        # duration_ms is required by the legacy recipe interface but discarded:
        # the historical walls and fitted scale are not service prices.
        resources = (resources,) if isinstance(resources, str) else tuple(resources)
        deps = tuple(dict.fromkeys(x for x in deps if x is not None))
        if name == 'p00.swiglu_expert':
            deps += ('token.next_routes_published',)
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
        self.events.append(Event(name, kind or 'operation', deps, resources, source,
                                 f'g3.{name}' if resources else None, q, tuple(reads), tuple(writes)))
        self.names.add(name)
        if name == 'p00.shared_retired':
            src = self.add('token.router_input', 'cpu', deps=(name,), kind='router_input', source=ROUTE_SOURCE)
            routed = self.add('token.router_next', 'cpu', deps=(src,), kind='trained_router', source=ROUTE_SOURCE)
            self.add('token.next_routes_published', 'cpu', deps=(routed,), kind='route_publish', source=ROUTE_SOURCE)
        return name

    def external(self, name, source):
        self.events.append(Event(name, 'external_input', (), (), source))
        self.names.add(name)
        return name



def _inline_kernel(builder, prefix, dependency, graph):
    for event in graph.events:
        if event.id == prefix + '.input':
            event = replace(event, operation='fence', prerequisites=(dependency,))
        if event.id in builder.names or any(dep not in builder.names for dep in event.prerequisites):
            raise ValueError('invalid kernel insertion: ' + event.id)
        builder.events.append(event)
        builder.names.add(event.id)
    builder.extra_leases.extend(graph.leases)
    return prefix + '.complete'


def _inline_tiled(builder, prefix, rows, cols, dependency):
    """Insert the actual fenced FFN recipe and its kernel-local lifetimes."""
    return _inline_kernel(builder, prefix, dependency, tiled_gemv(prefix, rows, cols))


def _inline_gemv(builder, prefix, rows, cols, dependency, cfg=None, *, convert=True):
    del cfg  # historical service costs are never imported
    return _inline_kernel(builder, prefix, dependency, gemv(prefix, rows, cols, convert=convert))


def _runtime_pass(builder, idx, load, cfg, *, attention_depth=2):
    """G3 pass with second-visit KV reuse and the source FFN overlap order."""
    prefix = f'p{idx:02d}'
    step = builder.add(prefix + '.step_embedding', 'cpu', deps=(load,), kind='step_embedding')
    c = builder.add(prefix + '.norm_q', 'cpu', deps=(step,), kind='norm_quant')
    for name, rows, cols in g3.MATRICES[:(1 if (idx % 4) >= 2 else 3)]:
        c = _inline_gemv(builder, prefix + '.' + name, rows, cols, c, cfg)
    c = builder.add(prefix + '.rope_kv', 'cpu', deps=(c,), kind='rope')
    if (idx % 4) < 2:
        c = builder.add(prefix + '.kv_store', 'cpu', deps=(c,), kind='kv_store')
    c = attention.pipeline(builder, prefix + '.attention', c,
                           depth=attention_depth)
    c = builder.add(prefix + '.o_quant', 'cpu', deps=(c,), kind='activation_quant')
    c = _inline_gemv(builder, prefix + '.o', 512, 512, c, cfg)
    c = builder.add(prefix + '.attention_residual', 'cpu', deps=(c,), kind='residual_add')
    c = builder.add(prefix + '.norm_ffn', 'cpu', deps=(c,), kind='norm_quant')
    c = _inline_tiled(builder, prefix + '.wg', g3.F, 512, c)
    c = _inline_tiled(builder, prefix + '.wu', g3.F, 512, c)
    expert_q = builder.add(prefix + '.expert_snapshot', 'cpu', deps=(c,), kind='quantized_input_snapshot',
                           source='benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:g3_ffn_overlap')
    pending = ffn_overlap.submit(builder, prefix, expert_q)
    sw = builder.add(prefix + '.swiglu_shared', 'cpu', deps=(pending.syncpoint,), kind='cpu')
    wait = builder.add(prefix + '.expert_sync_done', (), deps=(sw, pending.up_done), kind='rsp_syncpoint_wait')
    shared_q = builder.add(prefix + '.shared_down_quant', 'cpu', deps=(wait,), kind='activation_quant')
    down = _inline_gemv(builder, prefix + '.wd', g3.D, g3.F, shared_q, cfg)
    shared = builder.add(prefix + '.shared_retired', (), deps=(down,), kind='ring_fence')
    requant_deps = (shared, 'token.next_routes_published') if idx == 0 else (shared,)
    requant = builder.add(prefix + '.expert_requant', 'cpu', deps=requant_deps, kind='activation_quant')
    expert_outputs = ffn_overlap.consume(builder, pending, requant)
    act = builder.add(prefix + '.swiglu_expert', 'cpu', deps=(expert_outputs,), kind='cpu')
    expert_down_q = builder.add(prefix + '.expert_down_quant', 'cpu', deps=(act,), kind='activation_quant')
    ed = _inline_gemv(builder, prefix + '.ed', g3.D, g3.EXPERT_F, expert_down_q, cfg)
    residual = builder.add(prefix + '.ffn_residual', 'cpu', deps=(ed, shared), kind='routed_residual_add')
    full = builder.add(prefix + '.retired', (), deps=(residual,), kind='ring_fence')
    return shared, full

def compile_g3_reference(*, first_token: bool = False,
                         attention_depth: int = 2) -> Graph:
    """Recreate default legacy G3 recipe with explicit route input gating.

    In steady state route input represents the previous token's published
    choices. First-token mode includes the router's explicit initial pass;
    setup-prefetch publication is a separate external startup dependency.
    """
    if type(first_token) is not bool:
        raise ValueError('first_token must be boolean')
    if attention_depth not in (2, 3, 4, 8) or type(attention_depth) is not int:
        raise ValueError('attention_depth must be 2, 3, 4 or 8')
    cfg = g3.PASS26
    registry = KernelRegistry()
    registry.register(Kernel('g3.pass', '1', SOURCE, 'g3-layer-v1',
                             lambda b, i, l, c: _runtime_pass(
                                 b, i, l, c, attention_depth=attention_depth)))
    registry.register(Kernel('g3.gemv', '1', SOURCE, 'g3-gemv-v1',
                             lambda b, p, r, c, d, cfg: _inline_gemv(b, p, r, c, d, cfg, convert=False)))
    b = _Builder()
    begin = b.add('token.begin', (), deps=(), kind='fence')
    token_id = b.external('token.input_id', INPUT_SOURCE)
    history = b.external('token.input_history', SAMPLER_SOURCE)
    if first_token:
        setup = b.external('token.setup_routes_published', 'benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_setup')
        initial = b.add('token.initial_router', 'cpu', deps=(begin,), kind='trained_router', source=ROUTE_SOURCE)
        routes = b.add('token.initial_routes_published', 'cpu', deps=(initial, setup), kind='route_publish', source=ROUTE_SOURCE)
    else:
        routes = b.external('token.prior_routes_published', ROUTE_SOURCE)
    sd = b.add('token.sd_usb', ('pi', 'sd_usb'), deps=(begin, token_id, history), kind='sd_usb', size=g3.SD_BYTES)
    clean = b.add('token.input_cache_prepare', 'cpu', deps=(sd,), kind='cache_writeback_invalidate', source=INPUT_SOURCE)
    row = b.add('token.input_pi', 'pi', deps=(clean,), kind='input_pi', size=g3.INPUT_ROW_BYTES)
    invalidate = b.add('token.input_cache_invalidate', 'cpu', deps=(row,), kind='cache_invalidate', source=INPUT_SOURCE)
    inp = b.add('token.input_decode', 'cpu', deps=(invalidate,), kind='cpu')
    load = {}
    pending_rear = {}

    def schedule_load(k, shared_release, full_release):
        addr = b.add(f'load{k:02d}.expert_address', 'cpu', deps=(routes,), kind='expert_address', source=STREAM_SOURCE)
        shared = b.add(f'load{k:02d}.shared', 'pi', deps=(shared_release, addr),
                       kind='pi_weight', size=g3.SHARED_BYTES)
        allowed = b.add(f'load{k:02d}.expert_allowed', (), deps=(shared, full_release, addr), kind='ring_fence')
        if g3.EXPERT_BYTES - REAR_BYTES > 0:
            expert = b.add(f'load{k:02d}.expert', 'pi', deps=(allowed,),
                           kind='pi_weight', size=g3.EXPERT_BYTES - REAR_BYTES)
        else:  # the whole expert phase is the 2-deep rear (hardware split ring: 495,360 B)
            expert = allowed
        if REAR_BYTES and k >= 2:
            pending_rear[k] = expert  # rear transfer + finalize are created when load k-2 retires
            return
        if REAR_BYTES:
            expert = b.add(f'load{k:02d}.{"expert" if g3.EXPERT_BYTES - REAR_BYTES <= 0 else "rear"}', 'pi',
                           deps=(expert,), kind='pi_weight', size=REAR_BYTES)
        load[k] = b.add(f'load{k:02d}.cache_finalize', 'cpu', deps=(expert,),
                        kind='cache_invalidate', source=STREAM_SOURCE)

    for k in range(min(RING_SLOTS, g3.GROUPS * 2)):
        schedule_load(k, inp, inp)
    prior = inp
    deferred = []
    for group in range(g3.GROUPS):
        for visit in range(2):
            for layer in range(2):
                k = group * 2 + layer
                idx = 4 * group + 2 * visit + layer
                if idx == 1:
                    eng_cpu = b.add('token.engram_cpu', 'cpu', deps=(prior, sd), kind='cpu', source=ENGRAM_SOURCE)
                    eng = registry.expand('g3.gemv', b, 'token.engram_projection', 1024, g3.D, eng_cpu, cfg)
                    prior = b.add('token.engram_apply', 'cpu', deps=(eng,), kind='engram_apply', source=ENGRAM_SOURCE)
                ready = b.add(f'pass{idx:02d}.ready', (), deps=(prior, load[k]), kind='fence')
                if deferred:
                    # Firmware retires the previous pass lazily at the next pass start, then polls for issue.
                    schedule_load(deferred[0], ready, ready)
                    deferred.clear()
                if visit == 0:
                    ready = b.add(f'pass{idx:02d}.map', 'cpu', deps=(ready,), kind='cpu')
                shared, prior = registry.expand('g3.pass', b, idx, ready, cfg)
                if REAR_BYTES and visit == 1 and k + 2 < g3.GROUPS * 2:
                    # Split ring: the rear part of load k+2 has only two buffers, so it waits for load k to retire.
                    # (A rear transfer for loads 0-1 of the next token is not tied to the previous token here.)
                    whole = g3.EXPERT_BYTES - REAR_BYTES <= 0
                    rear = b.add(f'load{k + 2:02d}.{"expert" if whole else "rear"}', 'pi',
                                 deps=(pending_rear[k + 2], prior), kind='pi_weight', size=REAR_BYTES)
                    load[k + 2] = b.add(f'load{k + 2:02d}.cache_finalize', 'cpu', deps=(rear,),
                                        kind='cache_invalidate', source=STREAM_SOURCE)
                if visit == 1 and k + RING_SLOTS < g3.GROUPS * 2:
                    if LAZY_RETIRE:
                        deferred.append(k + RING_SLOTS)
                    else:
                        schedule_load(k + RING_SLOTS, prior if WHOLE_SLOT_RELEASE else shared, prior)
    token_end = b.add('token.runtime_end', 'cpu', deps=(prior,), kind='runtime_token_end', source='benchmarks/n64/heldout_x5_v6/x5v6_main.c:stream_token_end')
    final_norm = b.add('token.final_norm_quant', 'cpu', deps=(token_end,), kind='norm_quant', source=HEAD_SOURCE)
    head_a = registry.expand('g3.gemv', b, 'token.rank_a', 128, g3.D, final_norm, cfg)
    prep = b.add('token.head_rank_quant', 'cpu', deps=(head_a,), kind='cpu')
    head_b = registry.expand('g3.gemv', b, 'token.rank_b', 16384, 128, prep, cfg)
    head = b.add('token.logits_and_argmax', 'cpu', deps=(head_b,), kind='logits_conversion', source=HEAD_SOURCE)
    sample = b.add('token.sample_t75', 'cpu', deps=(head,), kind='sampler', source=SAMPLER_SOURCE, size=16384 * 4)
    history_out = b.add('token.history_observe', 'cpu', deps=(sample, history), kind='sampler_history', source=SAMPLER_SOURCE)
    b.add('token.bookkeeping_and_sync', (), deps=(history_out, 'token.next_routes_published'), kind='fence')
    leases = []
    for k in range(g3.GROUPS * 2):
        group, layer = divmod(k, 2)
        last_pass = group * 4 + 2 + layer
        for part, acquire, release in (
            ('shared', f'load{k:02d}.shared', f'p{last_pass:02d}.shared_retired'),
            ('expert', f'load{k:02d}.expert', f'p{last_pass:02d}.retired'),
        ):
            leases.append(Lease(f'ring{k % RING_SLOTS}.{part}', k // RING_SLOTS, acquire, release))
    leases.extend(b.extra_leases)
    # Attach versioned ring-region accesses to the DMA writes and RSP weight
    # reads. Other runtime buffers remain deliberately unmodelled.
    events = []
    for event in b.events:
        match = re.fullmatch(r'load(\d+)\.(shared|expert)', event.id)
        if match:
            k, part = int(match.group(1)), match.group(2)
            event = replace(event, writes=(f'ring{k % RING_SLOTS}.{part}@{k // RING_SLOTS}',))
        match = re.fullmatch(r'p(\d+)\.(q|k|v|o|wg|wu|wd|eg|eu|ed)\.rsp\d+', event.id)
        if not match:
            match = re.fullmatch(r'p(\d+)\.(wg|wu)\.tile\d+\.compute', event.id)
        if not match:
            match = re.fullmatch(r'p(\d+)\.(q|k|v|o|wd|ed|eg|eu)\.execute', event.id)
        if match:
            idx = int(match.group(1)); part = 'expert' if match.group(2) in ('eg', 'eu', 'ed') else 'shared'
            k = (idx // 4) * 2 + (idx % 2)
            event = replace(event, reads=event.reads + (f'ring{k % RING_SLOTS}.{part}@{k // RING_SLOTS}',))
        events.append(event)
    return dmem_ownership.attach(shared_scratch.attach(Graph(tuple(events), tuple(leases), omissions=(
        'GEMV and attention internal SP DMA and shared scratch ownership',
        'expert queued-command internal SP DMA',
        'cross-token ring ownership and scheduling',
        'optional UI and tokenizer execution',
    ))))
