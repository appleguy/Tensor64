"""Opt-in physical coordination and memory-window estimates in CPU cycles."""
import json
from pathlib import Path

PARAMETERS = json.loads(Path(__file__).with_name('coord_memory_calibration.json').read_text())


def cycles(kind, case):
    try:
        entry = PARAMETERS[kind][case]
        return entry['midpoint_cycles'] if kind == 'handshake' else entry['median_cycles']
    except KeyError:
        raise ValueError('unmeasured coordination or memory case') from None
