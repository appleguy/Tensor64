"""Opt-in measured window lookup, not a whole-token or per-op cost model."""
import json
from pathlib import Path

_CAL = Path(__file__).with_name('epilogue_cost_calibration.json')
_PATTERN = 'dot[i]=(i*21731 mod 2770255)-1386871'

def price(scale_q31, mode, *, elements=128, outer_loops=64, pattern=_PATTERN, residency='warm', scale_source=None):
    """Return observed full-call and paired-copy-subtracted Count windows.

    Only the exact synthetic probe contract is priced; no extrapolation.
    Spreads are observed extrema, not confidence or future-execution bounds.
    """
    if scale_source != 'precomputed_q31':
        raise ValueError('requires precomputed_q31; float-to-Q31 setup is unpriced')
    if type(scale_q31) is not int or scale_q31 not in (1259513,2097152,3212391):
        raise ValueError('unsupported scale')
    if mode not in ('float','fixed_q16','fixed_q16_to_float'):
        raise ValueError('unsupported format')
    if type(elements) is not int or elements != 128 or type(outer_loops) is not int or outer_loops != 64 or pattern != _PATTERN or residency != 'warm':
        raise ValueError('unsupported measured domain')
    cal = json.loads(_CAL.read_text())
    c = cal['windows'][str(scale_q31)]
    label = {'fixed_q16':'fixed','fixed_q16_to_float':'fixed_to_float'}.get(mode,mode)
    return {'unit':'cp0_count_ticks', 'cycles_per_count':2, 'raw':c['raw'][mode],
            'copy_subtracted_diagnostic':c['control_subtracted'][label],
            'scale_source':'precomputed_q31', 'float_scale_conversion_included':False,
            'scope':'one 128-element vector repeated 64 times; function call and stores included; not complete current-scale ABI'}
