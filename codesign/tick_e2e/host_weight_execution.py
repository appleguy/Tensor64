"""Run PyTorch operators against checkpoint bytes staged at Tick host addresses."""
from collections import Counter
from itertools import chain
from math import prod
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


class HostSession:
    """One persistent CPU arena for planned state and variable per-step weights."""

    @staticmethod
    def _views(layout):
        # Keep the reservation independent of subsequent mutable plan dictionaries.
        return tuple(tuple((view["id"], view["axis"], view["address"], view["bytes"],
                            view["dtype"], tuple(view["shape"])) for view in group)
                     for group in layout["visits"])

    def __init__(self, bank, plan):
        layout = plan["state_layout"]
        self.bank = bank
        self.views = self._views(layout)
        self.image = layout["image"]
        self.start, self.end = layout["start"], layout["end"]
        # Different routes can use different subsets of the weight bank.
        budget = sum((t.nbytes + 63) // 64 * 64 for t in bank.source.values())
        self.arena = mmap(-1, self.end + budget)
        self.positions = 0
        self.state = None
        self.written = 0

    def bind(self, plan):
        layout = plan["state_layout"]
        if (layout["image"] != self.image or layout["before"] != self.positions
                or layout["after"] <= self.positions
                or self._views(layout) != self.views or layout["start"] != self.start
                or layout["end"] != self.end or plan["arena_bytes"] > len(self.arena)):
            raise ValueError("host state moved or decision window changed")
        return self.arena

    def publish(self, plan, state):
        """Publish only new KV rows and the current lag window after the forward."""
        self.bind(plan)
        after = plan["state_layout"]["after"]
        pending, groups, spans = [], [], []
        for tensors, views in zip(state, plan["state_layout"]["visits"], strict=True):
            group = []
            if len(views) not in (2, 3):
                raise ValueError("expected key, value and optional lag views")
            for index, (tensor, spec) in enumerate(zip(tensors, views, strict=True)):
                shape, axis, start = spec["shape"], spec["axis"], spec["address"]
                length = min(after, shape[axis]) if index == 2 else after
                size = prod(shape) * tensor.element_size()
                if (tensor.device.type != "cpu" or str(tensor.dtype) != spec["dtype"]
                        or size != spec["bytes"] or start < self.start or start + size > self.end
                        or start % 64 or length > shape[axis]):
                    raise ValueError("invalid state backing")
                spans.append((start, start + size))
                target = torch.frombuffer(self.arena, dtype=tensor.dtype, count=prod(shape),
                                          offset=start).view(shape).narrow(axis, 0, length)
                if target.shape != tensor.shape:
                    raise ValueError("runtime state shape differs from plan")
                offset = 0 if index == 2 else self.positions
                pending.append((target.narrow(axis, offset, length - offset),
                                tensor.narrow(axis, offset, length - offset)))
                group.append(target)
            groups.append(tuple(group))
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("host state backings overlap")
        for target, source in pending:
            target.copy_(source)
            self.written += target.nbytes
        self.state = tuple(groups)
        self.positions = after
        return self.state


class WeightExecution(TorchDispatchMode):
    def __init__(self, bank, *, calls=None, plan=None, session=None):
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
        self.session = session
        self.arena = None
        if session is not None and (plan is None or session.bank is not bank):
            raise ValueError("host session requires the original weight bank and a plan")
        if plan:
            if bool(plan.get("state_layout")) != (session is not None):
                raise ValueError("planned persistent state requires its host session")
            self.arena = session.bind(plan) if session else mmap(-1, plan["arena_bytes"])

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
        floor = self.session.end if self.session else self.plan.get("ram_base", 0)
        if type(address) is not int or not floor <= address <= self.plan["arena_bytes"] - size:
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
