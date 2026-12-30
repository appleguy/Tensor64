"""Shared host/guest bounds for the opt-in two-plane prompt reader."""
from pathlib import Path
import re

# One saved plane plus the current plane in the active runtime.
ACTIVE_TILE_CAPACITY = 2


def tile_capacity(source=None):
    if source is None:
        source = (Path(__file__).resolve().parent.parent/'tinybrain/tinybrain.c').read_text()
    matches = re.findall(r'\benum\s*\{\s*TILE\s*=\s*([0-9]+)\s*\}', source)
    if len(matches) != 1 or not 1 <= int(matches[0]) <= 128:
        raise ValueError('cannot identify the linked tinybrain TILE capacity')
    return int(matches[0])
