"""Logical L1 program shared by training, export, decoding and Tick.

Pure Python so a simulator or checkpoint inspector needs no ML runtime. A
visit identifies both a shared parameter group and a private causal history.
Changing device, layout, prices or precision never edits this program.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json

SCHEMA = "t64.l1.arch.v1"
WIDTH, HEAD, EXPERTS, CONTEXT = 512, 64, 29, 128
VOCAB, Q_HEADS, KV_HEADS, TOP_K = 2048, 8, 4, 2
DENSE_FFN, EXPERT_FFN, ADAPTER = 1152, 512, 64
PASSES, LETTERS, STEMS = 3, "ABCDE", 2
SITES = PASSES * len(LETTERS)
BANKS = (1 << 22, 1 << 20, 1 << 20, 1 << 20, 1 << 18, 1 << 18, 1 << 18, 1 << 18)
HASH_SALTS = (0x47B55D71, 0xAE613E3B, 0x735A2D39, 0xE214C617, 0x236A71CD, 0xBBEF930D, 0x3107FAB9)
ORDERS = (2, 3, 3, 3, 4, 4, 4, 4)
ROW_WIDTH, FILTER_TAPS = 32, 4
FEATURES = ROW_WIDTH * len(BANKS)
ROPE_THETA, RMS_EPS = 10000.0, 1e-5


@dataclass(frozen=True, slots=True)
class Visit:
    tag: str
    weight: str
    history: int  # append K,V once, then use this history for every read
    reads: int
    pass_index: int | None = None
    letter: int | None = None
    route_site: int | None = None
    adapter: int | None = None
    inject_engram: bool = False


def _visits() -> tuple[Visit, ...]:
    visits = [Visit(f"stem{i}", f"dense.{i}", i, 1, inject_engram=(i == 0)) for i in range(STEMS)]
    for p in range(PASSES):
        for i, name in enumerate(LETTERS):
            visits.append(Visit(
                f"p{p}.{name}", f"core.{i}", len(visits), 2 if name == "E" else 1,
                p, i, p * len(LETTERS) + i, p - 1 if p else None,
            ))
    visits.append(Visit("coda", f"dense.{STEMS}", len(visits), 1))
    return tuple(visits)


def canonical(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


@dataclass(frozen=True, slots=True)
class R1Architecture:
    """Only the implemented R1 programs are valid. Introduce new families explicitly."""

    refinement: int = 128
    visits: tuple[Visit, ...] = field(init=False, default_factory=_visits)
    core: tuple[Visit, ...] = field(init=False)
    rereads: tuple[Visit, ...] = field(init=False)

    def __post_init__(self):
        if type(self.refinement) is not int or self.refinement not in (64, 128):
            raise ValueError("R1 refinement must be F64 or F128")
        object.__setattr__(self, "core", tuple(v for v in self.visits if v.route_site is not None))
        object.__setattr__(self, "rereads", tuple(v for v in self.core if v.reads == 2))

    @property
    def reads(self):
        return sum(v.reads for v in self.visits)

    @property
    def projection_mac(self):
        """Visible projection work per token. Router, score/value and filter work are separate."""
        return WIDTH * (
            2 * HEAD * (self.reads * Q_HEADS + len(self.visits) * KV_HEADS)
            + 3 * (STEMS + 1) * DENSE_FFN
            + len(self.core) * 3 * (TOP_K * EXPERT_FFN + 2 * self.refinement)
            + sum(v.adapter is not None for v in self.core) * 2 * ADAPTER
            + 2 * FEATURES + VOCAB
        )

    def document(self):
        return {
            "schema": SCHEMA, "family": "L1-R1", "context": CONTEXT,
            "width": WIDTH, "vocab": VOCAB, "head_weight": "embedding.weight",
            "normalization": {"type": "pre_rms", "epsilon": RMS_EPS, "gain": "per_visit"},
            "attention": {
                "query_heads": Q_HEADS, "kv_heads": KV_HEADS, "head_dim": HEAD,
                "rope_theta": ROPE_THETA, "position": "segment_relative",
                "mask": "causal_same_segment", "writes_per_visit": 1,
                "reread": "new_qo_after_residual_same_history_before_router",
            },
            "dense": {"swiglu_width": DENSE_FFN},
            "recurrent": {
                "passes": PASSES, "weight_order": LETTERS, "adapter_width": ADAPTER,
                "experts_per_letter": EXPERTS, "expert_width": EXPERT_FFN,
                "top_k": TOP_K, "capacity": None, "order": "stable_desc_sigmoid_plus_site_offset",
                "mix": "normalized_selected_sigmoid", "refinement": self.refinement,
                "refinement_weight": "wide", "inputs": ["gate_after_one", "up_after_two"],
            },
            "engram": {
                "rows": list(BANKS), "orders": list(ORDERS), "salts": list(HASH_SALTS),
                "row_width": ROW_WIDTH, "taps": FILTER_TAPS,
                "index": "exact_bigram_then_fnv1a32_ordered", "reset": "segment_start",
            },
            "visits": [asdict(v) for v in self.visits],
        }

    @property
    def digest(self):
        return sha256(canonical(self.document())).hexdigest()

    def identity(self):
        return {"architecture": SCHEMA, "architecture_sha256": self.digest, "ctx": CONTEXT,
                "refinement": self.refinement, "passes": PASSES, "reads": self.reads,
                "slots": len(self.visits), "salts": HASH_SALTS}

    def check_identity(self, fields, *, allow_legacy=False):
        """Validate old fields too. Never silently relabel a mismatched graph."""
        expected = self.identity()
        legacy = allow_legacy and not ({"architecture", "architecture_sha256"} & fields.keys())
        for key, value in expected.items():
            if key not in fields and legacy:
                continue
            if key not in fields or canonical(fields[key]) != canonical(value):
                raise ValueError(f"R1 architecture mismatch in {key}")

    def pack_config(self):
        return {
            **self.identity(), "context": CONTEXT, "width": WIDTH, "vocab": VOCAB,
            "experts": EXPERTS, "heads": Q_HEADS, "kv_heads": KV_HEADS,
            "head_dim": HEAD, "rms_eps": RMS_EPS, "rope_theta": ROPE_THETA,
            "banks": list(BANKS), "salts": list(HASH_SALTS),
        }

    def check_config(self, fields):
        self.check_identity(fields, allow_legacy=True)
        current = "architecture" in fields
        for key, value in self.pack_config().items():
            if key not in fields and not current:
                continue
            if key not in fields or canonical(fields[key]) != canonical(value):
                raise ValueError(f"R1 pack mismatch in {key}")

    @classmethod
    def from_document(cls, document):
        try:
            program = cls(document["recurrent"]["refinement"])
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid R1 architecture document") from exc
        if canonical(document) != canonical(program.document()):
            raise ValueError("unsupported or modified R1 architecture")
        return program


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=int, choices=(64, 128), default=128)
    args = parser.parse_args()
    print(canonical(R1Architecture(args.refinement).document()).decode("ascii"))

