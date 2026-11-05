"""HOST-only control-flow trace for MoE inference; no model arithmetic."""
from .graph_schedule_v2 import schedule


def trace(cfg, mode, source_present=False, *, engram_muted=False):
    """Return ordered (operation, step, identity) events for one forward.

    `source_present` applies to early-layer lookahead.  A deferred route
    creates a source shared by subsequent steps in this forward.
    """
    if mode not in ('none', 'prev_token', 'early_layer', 'prev_token_early'):
        raise ValueError('unsupported lookahead mode')
    events = []
    source = bool(source_present)
    previous_loop = None
    for s in schedule(cfg, engram_muted=engram_muted):
        loop = (s.group, s.loop)
        if loop != previous_loop and s.loop > 0 and cfg.get('loop_gate', False):
            events.append(('loop_gate', s.step, s.group))
        previous_loop = loop
        events.extend((('step_embed', s.step, s.step), ('attn_norm', s.step, s.block)))
        deferred = s.route_compute and mode in ('early_layer', 'prev_token_early') and not source
        if s.route_compute and not deferred:
            events.append(('route_' + mode, s.step, s.router))
        elif not s.route_compute:
            events.append(('route_reuse', s.step, s.router))
        events.append(('attention_reuse_kv' if s.kv_reuse else 'attention', s.step, s.block))
        events.append(('attention_residual', s.step, s.block))
        events.append(('ffn_norm', s.step, s.block))
        events.append(('shared_ffn', s.step, s.block))
        if deferred:
            events.append(('set_source', s.step, s.block))
            source = True
            events.append(('route_' + mode, s.step, s.router))
        events.append(('experts', s.step, s.block))
        events.append(('ffn_residual', s.step, s.block))
        if s.engram:
            events.append(('engram', s.step, s.block))
    return events


def forward_trace(cfg, mode, source_present=False, *, engram_muted=False,
                  return_head_features=False):
    """Trace the outer inference boundaries as well as the MoE block events.

    Feature mode returns normalized hidden states and head weights, not logits.
    This describes control order only and does not execute either head.
    """
    if not isinstance(return_head_features, bool):
        raise ValueError('return_head_features must be a boolean')
    if return_head_features and cfg.get('eval_head_fp16', False):
        raise ValueError('head features unavailable with FP16 head override')
    events = [('input_embedding', None, None), ('rotary_tables', None, None)]
    events.extend(trace(cfg, mode, source_present, engram_muted=engram_muted))
    events.append(('final_norm', None, None))
    if return_head_features:
        events.append(('head_features', None, None))
    elif cfg.get('head_rank') is None:
        events.append(('head_tied', None, None))
    else:
        events.extend((('head_a', None, None), ('head_b', None, None)))
    return events
