"""Versioned deterministic kernel recipe registry, without timing inference.

Registration describes expansion coverage, not mathematical correctness or
physical service coverage. Missing recipes and prices fail closed.
"""
from dataclasses import dataclass
from typing import Any, Callable

from .spec import UnpricedService


@dataclass(frozen=True)
class Kernel:
    id: str
    version: str
    source: str
    geometry_contract: str
    recipe: Callable[..., Any]

    def __post_init__(self):
        if any(not isinstance(x, str) or not x.strip()
               for x in (self.id, self.version, self.source, self.geometry_contract)):
            raise ValueError('kernel id, version, source and geometry are required')
        if not callable(self.recipe):
            raise ValueError('kernel recipe must be callable')


class KernelRegistry:
    def __init__(self):
        self._recipes: dict[str, Kernel] = {}

    def register(self, kernel: Kernel) -> None:
        if not isinstance(kernel, Kernel) or kernel.id in self._recipes:
            raise ValueError('invalid or duplicate kernel')
        self._recipes[kernel.id] = kernel

    def get(self, name: str) -> Kernel:
        try:
            return self._recipes[name]
        except KeyError as exc:
            raise UnpricedService(f'kernel:{name}') from exc

    def expand(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return self.get(name).recipe(*args, **kwargs)
