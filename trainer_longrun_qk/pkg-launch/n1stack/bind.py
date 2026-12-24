"""Bind validated N1 graph calls to an existing PyTorch stage registry."""
import operator
import threading
import torch
from torch import fx, nn
from .graph import read, layer_type

_LOCK = threading.Lock()


def bind(raw, stages, engine='keras'):
    calls = read(raw)
    if set(stages) != set(range(-1, 16)):
        raise ValueError('stages must contain exactly sites -1 through 15')
    base = getattr(stages[-1], 'base', None)
    if not isinstance(base, nn.Module) or any(not isinstance(stages[i], nn.Module) or getattr(stages[i], 'base', None) is not base for i in range(-1, 16)):
        raise ValueError('all stages must share the stem base module')
    initial_training = base.training
    base_ids = {id(p) for p in base.parameters()}
    buffer_ids = {id(b) for b in base.buffers()}
    if any(not {id(p) for p in stages[i].parameters()} <= base_ids for i in range(-1, 16)):
        raise ValueError('stage parameters must belong to the base')
    if engine == 'fx':
        graph = fx.Graph()
        inputs = {c: graph.placeholder(c[0]) for c in calls[0].inputs}
        modules = {}
        for i, call in enumerate(calls):
            name = 'site_' + str(i)
            modules[name] = stages[i-1]
            value = graph.call_module(name, tuple(inputs[p] for p in call.inputs))
            for j, ref in enumerate(call.outputs):
                inputs[ref] = graph.call_function(operator.getitem, (value, j))
        graph.output(tuple(inputs[o] for o in calls[-1].outputs))
        graph.lint()
        net = fx.GraphModule(modules, graph)
    elif engine == 'keras':
        import keras
        # Registration is process-global: serialize registration and deserialization.
        devices = {p.device for p in base.parameters()} | {b.device for b in base.buffers()}
        if len(devices) != 1:
            raise ValueError('base must reside on one device')
        with _LOCK, keras.device(str(next(iter(devices)))):
            layer_type()
            km = keras.models.model_from_json(raw)
            for layer in km.layers:
                if hasattr(layer, 'bind_stages'):
                    layer.bind_stages(stages)
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = km
                self._base = base
            def train(self, mode=True):
                super().train(mode)
                self._base.train(mode)
                return self
            def forward(self, ids, segment, pos):
                self._base.train(self.training)
                try:
                    # Keras may otherwise choose the host's default GPU at call
                    # time even when all parameters were restored on the CPU.
                    target = next(self._base.parameters()).device
                    if any(x.device != target for x in (ids, segment, pos)):
                        raise ValueError('inputs and bound model must share a device')
                    with keras.device(str(target)):
                        return tuple(self.model([ids, segment, pos], training=self.training))
                finally:
                    self._base.train(self.training)
        net = Model()
    else:
        raise ValueError('engine must be keras or fx')
    expected = {id(p) for p in base.parameters()}
    actual = {id(p) for p in net.parameters()}
    if actual != expected or expected != base_ids or {id(b) for b in base.buffers()} != buffer_ids or len(list(net.parameters())) != len(actual):
        raise ValueError('bound parameters differ from the base registry')
    net.train(initial_training)
    return net
