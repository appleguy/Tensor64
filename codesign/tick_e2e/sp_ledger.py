"""Exact completed DMA ranges for a verified, bounded Ares reader window."""
from collections import Counter
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


class Ledger:
    def __init__(self, phase, window, ids, epoch_layers):
        if len(window) != 2 or not 0 <= window[0] < window[1]:
            raise ValueError("invalid DMA observation window")
        self.phase = phase
        self.window = window
        self.ids = ids
        self.epoch_layers = epoch_layers
        self.rows = []

    def record(self, visit, kind, start, end, sp, dram, size, write):
        lo, hi = self.window
        offset = sp & 0xfff
        if not (lo <= start < end <= hi and write in (0, 1)
                and sp in range(8192) and 0 < size <= 4096
                and offset + size <= 4096 and not (sp | dram | size) & 7
                and 0 <= dram < dram + size <= 0x800000):
            raise ValueError("DMA cannot be represented as one completed contiguous range")
        role = visit["role"]
        # An SP weight read is a direct descendant of this PI transfer. Other
        # transfers belong to the visit and may have different data producers.
        parent = self.ids.get(visit["request"]) if kind == "weight" else None
        self.rows.append(dict(seq=len(self.rows), phase=self.phase, owner=role,
            start=start, end=end, layer=self.epoch_layers.get(visit["epoch"]),
            epoch=visit["epoch"], visit_op=visit["op"], packet=visit["request"],
            program=visit["id"], kind=kind, direction="sp_to_rdram" if write else "rdram_to_sp",
            bank="imem" if sp & 0x1000 else "dmem", sp=[offset, offset+size],
            rdram=[dram, dram+size], bytes=size, pi_parent=parent))

    def finish(self, phases, expected_count, expected_bytes):
        phases = set(phases)
        if self.phase not in phases:
            raise ValueError("observation outside declared phases")
        size = sum(r["bytes"] for r in self.rows)
        if len(self.rows) != expected_count or size != expected_bytes:
            raise ValueError("incomplete phase: DMA count or byte count differs from receipt")
        counts, totals = Counter(), Counter()
        for row in self.rows:
            key = tuple(row[k] for k in ("phase", "owner", "direction", "bank"))
            counts[key] += 1
            totals[key] += row["bytes"]
        return dict(schema="ares-sp-dma-ledger-v1", scope_complete=True,
                    window=list(self.window), covered_phases=[self.phase],
                    missing_phases=sorted(phases-{self.phase}),
                    commands=len(self.rows), bytes=size,
                    totals=[dict(zip(("phase", "owner", "direction", "bank"), key),
                                 commands=counts[key], bytes=totals[key]) for key in sorted(counts)],
                    transfers=self.rows)

# sp-traffic · Codex Sol · 01a2c334-45c4-7390-a265-cf97c04a1d81 · trial-r79.1
