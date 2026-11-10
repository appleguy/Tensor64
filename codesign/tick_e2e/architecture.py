"""Declarative, source-bearing packed asset ledger.

The ledger counts backing objects separately from memory reservations. It does
not infer a runtime, routing probabilities, or service times from dimensions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math

from .inventory import Quantity, Transfer

SCHEMA = "t64.tick.ledger.v1"


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True)
class Packing:
    """Fixed complete blocks; partial blocks are not assumed to be padded."""
    elements_per_block: int
    bytes_per_block: int
    source: str
    evidence_class: str

    def __post_init__(self):
        _positive_int(self.elements_per_block, "elements_per_block")
        _positive_int(self.bytes_per_block, "bytes_per_block")
        if not all(isinstance(x, str) and x.strip() for x in (self.source, self.evidence_class)):
            raise ValueError("packing requires source and evidence class")


@dataclass(frozen=True)
class Asset:
    id: str
    dimensions: tuple[int, ...]
    packing: Packing
    # 'backing' is a stored object; 'heap' is an aggregate reservation;
    # 'heap_member' is an allocation inside the aggregate, not another reserve.
    category: str = "backing"
    heap: str | None = None

    def __post_init__(self):
        if not self.id or not self.dimensions:
            raise ValueError("asset needs id and dimensions")
        for dim in self.dimensions:
            _positive_int(dim, "dimension")
        if self.category not in ("backing", "heap", "heap_member"):
            raise ValueError("unknown asset category")
        if (self.category == "heap_member") != (self.heap is not None):
            raise ValueError("only heap members must name a heap")
        if math.prod(self.dimensions) % self.packing.elements_per_block:
            raise ValueError("dimensions do not fill packing blocks")

    @property
    def size(self) -> Quantity:
        n = math.prod(self.dimensions) // self.packing.elements_per_block
        return Quantity(n * self.packing.bytes_per_block, "byte",
                        self.packing.evidence_class, self.packing.source)


@dataclass(frozen=True)
class Architecture:
    groups: int
    layers_per_group: int
    visits: int
    assets: tuple[Asset, ...]
    source: str
    schema: str = SCHEMA

    def __post_init__(self):
        if self.schema != SCHEMA:
            raise ValueError("unsupported schema")
        for label in ("groups", "layers_per_group", "visits"):
            _positive_int(getattr(self, label), label)
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("architecture requires source")
        by_id = {a.id: a for a in self.assets}
        if len(by_id) != len(self.assets):
            raise ValueError("duplicate asset id")
        for asset in self.assets:
            if asset.category == "heap_member" and (
                asset.heap not in by_id or by_id[asset.heap].category != "heap"
            ):
                raise ValueError("heap member references missing aggregate heap")
        for heap in (a for a in self.assets if a.category == "heap"):
            if sum(a.size.value for a in self.assets if a.heap == heap.id) > heap.size.value:
                raise ValueError("heap members exceed aggregate")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, data: str) -> Architecture:
        def unique(pairs):
            out = {}
            for k, v in pairs:
                if k in out:
                    raise ValueError(f"duplicate field: {k}")
                out[k] = v
            return out
        doc = json.loads(data, object_pairs_hook=unique)
        assets = []
        for item in doc.pop("assets"):
            item["packing"] = Packing(**item["packing"])
            item["dimensions"] = tuple(item["dimensions"])
            assets.append(Asset(**item))
        return cls(assets=tuple(assets), **doc)

    def totals(self) -> dict[str, int]:
        """Do not count a heap member again on top of its aggregate."""
        return {category: sum(a.size.value for a in self.assets if a.category == category)
                for category in ("backing", "heap", "heap_member")}


def layer_transfers(arch: Architecture, shared_bytes: Quantity,
                    expert_bytes: Quantity) -> tuple[Transfer, ...]:
    """One shared/expert load per layer, reused across visits.

    Only a reuse contract with two visits is known; refuse other visit counts
    rather than silently inventing traffic. No service duration is calculated.
    """
    if arch.visits != 2:
        raise ValueError("unsupported visit reuse contract")
    if any(q.unit != "byte" or q.value <= 0 for q in (shared_bytes, expert_bytes)):
        raise ValueError("phase sizes must be positive bytes")
    return tuple(Transfer(f"group{g}.layer{l}.{phase}", size)
                 for g in range(arch.groups) for l in range(arch.layers_per_group)
                 for phase, size in (("shared", shared_bytes), ("expert", expert_bytes)))
