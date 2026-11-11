"""Fail-closed architecture-to-reference-IR entry point.

Only the exact G3 operation geometry and declared execution contract have a
recipe. The returned graph is explicitly partial, so it cannot be priced and
replayed as a full token until remaining runtime semantics are represented.
"""
from .g3_recipe import compile_g3_reference
from .spec import Spec, UnpricedService, compile_inventory


def compile_token_graph(spec: Spec, *, first_token: bool = False, expand_dma: tuple[str, ...] = (), dma_overlap: bool = False, full_dma: bool = False,
                        input_row: tuple[int, int] | None = None, sd_job: bool = False, input_cache_hit: bool = False, resident_assets: bool = False, input_priority: bool = False, input_handoff: str = 'irq'):
    if input_handoff not in ('irq', 'polled_idle'):
        raise ValueError('invalid input handoff')
    if input_handoff != 'irq' and input_row is None:
        raise ValueError('input handoff scenario requires a cache miss')
    if type(input_priority) is not bool:
        raise TypeError('input_priority must be boolean')
    if input_priority and not input_cache_hit:
        raise ValueError('input_priority scenario requires an input cache hit')
    if type(resident_assets) is not bool:
        raise TypeError('resident_assets must be boolean')
    if type(input_cache_hit) is not bool:
        raise TypeError('input_cache_hit must be boolean')
    if input_cache_hit and input_row is not None:
        raise ValueError('cache hit and cache miss are mutually exclusive')
    if type(sd_job) is not bool:
        raise TypeError('sd_job must be boolean')
    if input_row is not None and (not isinstance(input_row, tuple) or len(input_row) != 2):
        raise TypeError('input_row must be a (ROM base, token) tuple')
    if type(full_dma) is not bool:
        raise TypeError('full_dma must be boolean')
    if full_dma and expand_dma:
        raise ValueError('full_dma cannot be combined with selective DMA options')
    if type(dma_overlap) is not bool:
        raise TypeError('dma_overlap must be boolean')
    if dma_overlap and not (expand_dma or full_dma):
        raise ValueError('dma_overlap requires expanded kernels')
    if not isinstance(expand_dma, tuple) or any(not isinstance(x, str) for x in expand_dma):
        raise TypeError('expand_dma must be a tuple of kernel ids')
    if len(set(expand_dma)) != len(expand_dma):
        raise ValueError('duplicate DMA expansion')
    if not isinstance(spec, Spec):
        raise TypeError('expected validated architecture Spec')
    inventory = compile_inventory(spec)
    doc = spec.to_dict()
    model, execution = doc['model'], doc['execution']
    required = {
        'routing_policy': 'g3-trained-prior-token-v1',
        'prefetch_policy': 'g3-ring3-v1',
        'tokenizer_mode': 'external-token-id',
        'output_mode': 't75-q6-v1',
    }
    for key, value in required.items():
        if execution[key] != value:
            raise UnpricedService(f'g3 {key}: {execution[key]}')
    if execution['kernel_variants'] != ['g3-pass26-v1'] or execution['ring_modes'] != ['split3']:
        raise UnpricedService('g3 kernel or ring mode')
    if doc['engram']['implementation'] != 'g3-sd-v1':
        raise UnpricedService('engram implementation')
    if ((model['groups'], model['layers_per_group'], model['visits']) != (5, 2, 2)
            or model['vocab_size'] != 16384 or model['context_length'] != 256 or not model['kv_share_visits']
            or model['head']['kind'] != 'rank' or model['head']['rank'] != 128
            or model['head']['packing'] != 'g3-int4-fp16'):
        raise UnpricedService('g3 token graph geometry')
    graph = compile_g3_reference(first_token=first_token)
    transfers = [event for event in graph.events if event.operation == 'pi_weight']
    # Reconcile independently produced graph and ledger, per load and phase.
    expected = [item.size.value for item in inventory.transfers]
    if [item.size.value for item in transfers] != expected:
        raise ValueError('inventory and graph transfer geometry disagree')
    if full_dma:
        from .full_expansion import expand_all
        graph = expand_all(graph, overlap=dma_overlap)
    if expand_dma:
        from .dma_expansion import expand_g3_gemv, expand_g3_tiled, expand_g3_expert
        for prefix in expand_dma:
            if '.attention.' in prefix:
                from .sp_attention import expand_half
                graph = expand_half(graph, prefix, overlap=dma_overlap)
            elif prefix.endswith(('.wg', '.wu')):
                graph = expand_g3_tiled(graph, prefix, overlap=dma_overlap)
            elif prefix.endswith(('.eg', '.eu')):
                graph = expand_g3_expert(graph, prefix, overlap=dma_overlap)
            else:
                graph = expand_g3_gemv(graph, prefix, overlap=dma_overlap)
    if input_row is not None:
        from .input_row import expand_cache_miss
        graph = expand_cache_miss(graph, rom_base=input_row[0], token=input_row[1], handoff=input_handoff)
    if input_cache_hit:
        from .input_row import expand_cache_hit
        graph = expand_cache_hit(graph, input_priority=input_priority)
    if sd_job:
        from .sd_job import expand_sd_job
        graph = expand_sd_job(graph)
    if resident_assets:
        from .resident_assets import attach
        graph = attach(graph)
    return graph
