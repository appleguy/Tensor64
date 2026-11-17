"""Stable leaf-gradient storage for compiled CUDA-graph accumulation."""
from __future__ import annotations

from collections.abc import Iterable

import torch


class StableGradBuffers:
    """Keep grad addresses stable while preserving None-grad optimizer skips."""

    def __init__(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        self.parameters = tuple(dict.fromkeys(parameters))
        self._used: set[torch.nn.Parameter] = set()
        self._hooks = []
        for parameter in self.parameters:
            if not parameter.requires_grad:
                continue
            parameter.grad = torch.zeros_like(parameter, memory_format=torch.preserve_format)
            self._hooks.append(parameter.register_post_accumulate_grad_hook(self._mark_used))

    def _mark_used(self, parameter: torch.nn.Parameter) -> None:
        self._used.add(parameter)

    def zero_grad(self, optimizer: torch.optim.Optimizer) -> None:
        self._used.clear()
        optimizer.zero_grad(set_to_none=False)

    def suspend_unused(self) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
        suspended = []
        for parameter in self.parameters:
            if (parameter.requires_grad and parameter not in self._used
                    and parameter.grad is not None):
                suspended.append((parameter, parameter.grad))
                parameter.grad = None
        return suspended

    @staticmethod
    def restore(suspended: list[tuple[torch.nn.Parameter, torch.Tensor]]) -> None:
        for parameter, gradient in suspended:
            parameter.grad = gradient
