"""Opt-in, workload-specific physical CPU stream estimates."""
import json
from pathlib import Path

PARAMETERS = json.loads(Path(__file__).with_name('cpu_numerics_stream_calibration.json').read_text())


def cycles_per_element(case):
    try:
        return PARAMETERS['cases'][case]['cycles_per_element']
    except KeyError:
        raise ValueError('unmeasured CPU numerics case') from None
