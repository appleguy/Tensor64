"""Perfetto transport through the existing Tensor64 plan exporter.

The existing exporter requires complete Chakra plan lineage, predicted
intervals, and stable measurement node IDs. Raw x5v6 events do not carry
those identities, so silently matching events by timestamp/name would be
incorrect. The model-to-Chakra adapter is reserved for increment 2.
"""
import json
from pathlib import Path
from typing import Iterable

from codesign.tensor64_codesign.perfetto import build_perfetto_trace


def export_plan_and_replay(plan: dict, prediction: dict,
                           measurements: Iterable[dict],
                           destination: str | Path) -> dict:
    events, summary = build_perfetto_trace(plan, prediction, measurements)
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(events, indent=2, sort_keys=True) + "\n")
    return summary
