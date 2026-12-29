"""Run PyTorch operators against checkpoint bytes staged at Tick host addresses."""
from collections import Counter
from itertools import chain
from mmap import mmap

import torch
from torch.utils._pytree import tree_map_only
from torch.utils._python_dispatch import TorchDispatchMode


class WeightBank:
    def __init__(self, model):
        self.names, self.source, self.aliases = {}, {}, {}
        checkpoint_tensors = chain(model.named_parameters(remove_duplicate=False),
                                   model.named_buffers(remove_duplicate=False))
        for name, tensor in checkpoint_tensors:
            if tensor.device.type != "cpu" or not tensor.is_contiguous():
                raise ValueError(f"expected contiguous CPU backing for {name}")
            if not tensor.numel():
                continue
            pointer = tensor.untyped_storage().data_ptr()
            owner = self.names.setdefault(pointer, name)
            if owner in self.source:
                first = self.source[owner]
                if (first.shape, first.dtype, first.storage_offset()) != (
                        tensor.shape, tensor.dtype, tensor.storage_offset()):
                    raise ValueError(f"unsupported partial weight alias {name}")
            else:
                self.source[owner] = tensor
            self.aliases.setdefault(owner, []).append(name)

    def manifest(self):
        return {name: {"shape": list(t.shape), "dtype": str(t.dtype),
                       "bytes": t.nbytes, "aliases": self.aliases[name]}
                for name, t in self.source.items()}


class WeightExecution(TorchDispatchMode):
    def __init__(self, bank, *, calls=None, plan=None):
        super().__init__()
        if (calls is None) != (plan is None):
            raise ValueError("planned execution requires both calls and placement")
        self.bank, self.expected, self.plan = bank, calls, plan
        self.calls, self.live, self.staged_names = [], {}, {}
        self.operators = Counter()
        self.ignore_weights = False
        self.visit = None
        self.next_visit = 0
        self.last_uses = set()
        self.copied = 0
        self.active_bytes = self.peak_bytes = self.loads = 0
        self.arena = mmap(-1, plan["arena_bytes"]) if plan else None

    def __exit__(self, *exc):
        super().__exit__(*exc)
        if exc[0] is None and self.plan and (
                self.calls != self.expected or set(self.live) != self.last_uses
                or self.copied != self.plan["pi_bytes"] or self.loads != self.plan["transfers"]):
            raise ValueError("incomplete planned consumption")
        # These slots are retained by Tick through the forward boundary.
        self.live.clear()
        # torch.frombuffer retains the buffer until the final output view
        # dies. Closing the mapping here could invalidate a returned view.
        self.arena = None
        self.active_bytes = 0

    def owner(self, tensor):
        pointer = tensor.untyped_storage().data_ptr()
        return self.staged_names.get(pointer) or self.bank.names.get(pointer)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        self.operators[name] += 1
        owners = {}

        def find(tensor):
            owner = self.owner(tensor)
            if owner is not None:
                owners[owner] = None
            return tensor

        tree_map_only(torch.Tensor, find, (args, kwargs))
        if self.ignore_weights or (not owners and "attention" not in name):
            return func(*args, **kwargs)
        call = {"operation": name, "weights": list(owners)}
        if self.visit is not None:
            call["visit"] = self.visit
        index = len(self.calls)
        self.calls.append(call)
        if self.plan is None:
            return func(*args, **kwargs)
        if index >= len(self.expected) or call != self.expected[index]:
            raise ValueError(f"observed operator or weight changed at call {index}: {call}")
        uses = self.plan["operations"][index]
        if set(uses) != owners.keys():
            raise ValueError("scheduled consumers omit an observed weight")
        for owner, load in self.plan["scheduled"][index]:
            self.publish(owner, load)
        for owner, use in uses.items():
            expected = use["address"], use["bytes"], use["lease"]
            if (owner not in self.live or owner in self.last_uses
                    or self.live[owner][:3] != expected):
                raise ValueError("use of an unavailable or stale host landing")

        def staged_operand(tensor):
            owner = self.owner(tensor)
            if owner is None:
                return tensor
            source = self.bank.source[owner]
            staged = self.live[owner][-1]
            offset = tensor.storage_offset()
            if tensor.untyped_storage().data_ptr() in self.bank.names:
                offset -= source.storage_offset()
            return staged.as_strided(tensor.shape, tensor.stride(), offset)

        new_args, new_kwargs = tree_map_only(torch.Tensor, staged_operand, (args, kwargs))
        output = func(*new_args, **new_kwargs)
        for owner, use in uses.items():
            if use["last_use"]:
                self.last_uses.add(owner)
        return output


    def publish(self, owner, load):
        address, size, lease = load["address"], load["bytes"], load["lease"]
        if type(address) is not int or not 0 <= address <= self.plan["arena_bytes"] - size:
            raise ValueError("landing outside host arena")
        if owner in self.live or any(
                address < b + n and b < address + size for b, n, *_ in self.live.values()):
            raise ValueError("live host landings overlap")
        source = self.bank.source[owner]
        if size != source.nbytes:
            raise ValueError("landing extent differs from backing")
        staged = torch.frombuffer(self.arena, dtype=source.dtype, count=source.numel(), offset=address)
        staged.copy_(source.reshape(-1))
        self.staged_names[staged.untyped_storage().data_ptr()] = owner
        self.live[owner] = address, size, lease, staged
        self.copied += size
        self.loads += 1
        self.active_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.active_bytes)
