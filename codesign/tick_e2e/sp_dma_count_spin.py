"""Opt-in diagnostic SP DMA interval estimate; not exclusive engine occupancy."""
import json
from pathlib import Path

PARAMETERS = json.loads(Path(__file__).with_name('sp_dma_count_spin_calibration.json').read_text())


def estimate_count(direction, size_bytes):
    if direction not in PARAMETERS['directions'] or not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or not 8 <= size_bytes <= 4096:
        raise ValueError('unsupported direction or size')
    fit = PARAMETERS['directions'][direction]
    return fit['intercept_count'] + fit['count_per_byte'] * size_bytes
