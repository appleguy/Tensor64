"""Opt-in physical RSP vector-stream cost per 16-bit lane."""
import json
from pathlib import Path

PARAMETERS = json.loads(Path(__file__).with_name('rsp_numerics_stream_calibration.json').read_text())


def cycles_per_element(case):
    try:
        return PARAMETERS['cases'][case]['cycles_per_element']
    except KeyError:
        raise ValueError('unmeasured RSP numerics case') from None
