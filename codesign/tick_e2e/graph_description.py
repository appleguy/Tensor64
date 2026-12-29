"""Logical call graph shared by importers and planner adapters."""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class ValueRef:
    call: str
    port: int = 0


@dataclass(frozen=True)
class ValueSpec:
    ref: ValueRef
    name: str | None = None
    shape: tuple[int | str | None, ...] | None = None
    dtype: str | int | None = None
    quantization: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class InputUse:
    value: ValueRef
    slot: tuple[str | int, ...]


@dataclass(frozen=True)
class Endpoint:
    name: str
    value: ValueRef


@dataclass(frozen=True)
class Call:
    id: str
    operation: str
    owner: str
    inputs: tuple[InputUse, ...] = ()
    visit: int | None = None
    role: str = "operator"
    domain: str = ""
    name: str = ""
    attributes: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphDescription:
    name: str
    format: str
    calls: tuple[Call, ...]
    values: tuple[ValueSpec, ...]
    inputs: tuple[Endpoint, ...]
    outputs: tuple[Endpoint, ...]
    owners: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    opsets: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self):
        call_ids = {call.id for call in self.calls}
        values = {value.ref for value in self.values}
        roles = {"operator", "input", "initializer"}
        if not self.calls or len(call_ids) != len(self.calls) or any(
                not call.id or not call.operation or not call.owner or call.role not in roles
                or (call.visit is not None and (type(call.visit) is not int or call.visit < 0))
                or (call.role != "operator" and call.inputs) for call in self.calls):
            raise ValueError("invalid or duplicate call")
        if len(values) != len(self.values) or any(
                ref.call not in call_ids or type(ref.port) is not int or ref.port < 0
                for ref in values):
            raise ValueError("invalid or duplicate value")
        if any(len({use.slot for use in call.inputs}) != len(call.inputs)
               or any(not use.slot or use.value not in values for use in call.inputs)
               for call in self.calls):
            raise ValueError("invalid input slot or unknown value")
        if not self.outputs or any(endpoint.value not in values
                                  for endpoint in (*self.inputs, *self.outputs)):
            raise ValueError("missing output or unknown endpoint value")
        sources = {call.id for call in self.calls if call.role != "operator"}
        if any(endpoint.value.call not in sources for endpoint in self.inputs):
            raise ValueError("input endpoint must refer to a source")

    def call_outputs(self) -> dict[str, tuple[ValueSpec, ...]]:
        outputs = defaultdict(list)
        for value in self.values:
            outputs[value.ref.call].append(value)
        return {call.id: tuple(sorted(outputs[call.id], key=lambda value: value.ref.port))
                for call in self.calls}
