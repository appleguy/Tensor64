"""Experimental host graph executor; operation implementations are supplied by caller.

This provides orchestration only, not an RSP oracle or a numerical ABI.
"""
from .graph_trace_v2 import forward_trace


def execute(cfg, mode, state, operations, *, source_present=False,
            engram_muted=False, return_head_features=False):
    """Execute a single forward trace after validating all required bindings.

    Each operation receives (state, step, identity) and returns the next state.
    The caller owns state isolation and numerical/error semantics.  A missing or
    non-callable binding is rejected before any operation runs.
    """
    events = forward_trace(cfg, mode, source_present, engram_muted=engram_muted,
                           return_head_features=return_head_features)
    missing = sorted({name for name, _, _ in events
                      if not callable(operations.get(name))})
    if missing:
        raise ValueError('missing graph operations: ' + ', '.join(missing))
    for name, step, identity in events:
        state = operations[name](state, step, identity)
    return state
