"""Tensor64 event-based CP0 token simulator (SimPy 4.1.2)."""
from importlib import import_module

__all__ = ["Machine", "ModelError", "OrderedTick", "ReplayResult",
           "replay_recorded", "TraceError", "TraceGraph", "TICKS_HZ",
           "load_trace", "operation_graph", "parse_csv"]


def __getattr__(name):
    # The pricing modules do not need SimPy; load the replay engine only on use.
    if name in __all__:
        module = 'engine' if name in __all__[:5] else 'trace'
        value = getattr(import_module(f'{__name__}.{module}'), name)
        globals()[name] = value
        return value
    raise AttributeError(name)
