"""HOST-only checkpoint graph schedule; no arithmetic or target execution."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Step:
    group: int
    loop: int
    layer: int
    step: int
    block: int
    router: int
    route_compute: bool
    kv_reuse: bool
    engram: bool

def schedule(cfg, *, engram_muted=False):
    if not isinstance(engram_muted, bool):
        raise ValueError('engram_muted must be a boolean')
    groups, layers, counts, loops = (cfg['n_groups'], cfg['n_physical_layers'], cfg['loops_per_group'], cfg['loops'])
    if (not isinstance(groups, int) or groups <= 0 or not isinstance(layers, int) or layers <= 0
        or len(counts) != groups or any(not isinstance(n, int) or n <= 0 for n in counts)
        or not isinstance(loops, int) or loops < 0 or cfg['route_mode'] not in ('per_layer', 'per_step')):
        raise ValueError('invalid graph configuration')
    # The v2 memory replaces legacy memory even when use_engram is false.
    # The model configuration defaults use_engram to true when unspecified.
    has_engram = cfg.get('use_engram', True) or cfg.get('engram_v2') is not None
    base = executed = 0
    result = []
    for group, count in enumerate(counts):
        for loop in range(min(loops, count)):
            for layer in range(layers):
                step, block = base + loop * layers + layer, group * layers + layer
                per_step = cfg['route_mode'] == 'per_step'
                result.append(Step(group, loop, layer, step, block, step if per_step else block,
                                   per_step or loop == 0, bool(cfg['kv_share_loops'] and loop > 0),
                                   has_engram and not engram_muted and executed == cfg['engram_after_step']))
                executed += 1
        base += count * layers
    return result
