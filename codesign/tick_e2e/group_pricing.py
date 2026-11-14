"""Opt-in size-based prices for SP DMA and CPU/cache groups (profile 'lower' or 'upper').

SP DMA: exact in-situ occupancy rows (paired RSP, PI idle) where a measured shape
matches, else linear interpolation over the 17febece Count-spin size curve.
Cache/unpack/swiglu: the existing affine physical fits (x5t on, clean=lower,
dirty/present=upper), labelled EXTRAPOLATED outside the trained size range.
Prices are conditional diagnostics, never certified bounds; default pricing is
unchanged unless price_graph(group_profile=...) is passed.
"""
from __future__ import annotations

from fractions import Fraction
import json
import re
from pathlib import Path

from .inventory import Quantity

HERE = Path(__file__).parent
PROFILES = ('lower', 'upper')
SPIN = json.loads((HERE / 'sp_dma_count_spin_calibration.json').read_text())
OCC = json.loads((HERE / 'g3_sp_dma_occupancy_calibration.json').read_text())
GEO = json.loads((HERE / 'g3_sp_dma_geometry_calibration.json').read_text())
CACHE_INV = json.loads((HERE / 'cache_wrapper_calibration.json').read_text())
ATTN_INV = json.loads((HERE / 'attention_cache_calibration.json').read_text())
WB = json.loads((HERE / 'cache_wb_calibration.json').read_text())
UNPACK = json.loads((HERE / 'unpack_calibration.json').read_text())
NUMERICS = json.loads((HERE / 'cpu_whole_numerics_calibration.json').read_text())
G3_SIM = 'codesign/event_sim/g3_sim.py:_simulate,_pass,_gemv,_attention'
SWIGLU_ELEMENTS = {'swiglu_shared': 704, 'swiglu_expert': 640}


def _ceil(x: Fraction) -> int:
    return -(-x.numerator // x.denominator)


def _insitu_rows(direction):
    key = {'lower': 'median_busy_lower_ticks', 'upper': 'median_issue_to_observed_idle_upper_ticks'}
    rows = {}
    for rec in (GEO, OCC):
        for x in rec['occupancy']:
            if x['direction'] == direction and x['mode'] == 'pi_idle' and x['height'] == 1:
                rows.setdefault(x['width'], {p: x[k] for p, k in key.items()})
    return rows


def spin_rows(direction):
    """(size, lower, upper) Count-spin medians, ascending size."""
    return [(r['size'], r['median_lower_count'], r['median_upper_count'])
            for r in SPIN['directions'][direction]['rows']]


def interpolate(points, size):
    """Linear interpolation over sorted (x, y); None outside the measured range."""
    if not points or size < points[0][0] or size > points[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= size <= x1:
            return Fraction(y0) + Fraction(size - x0, x1 - x0) * (Fraction(y1) - Fraction(y0))
    return Fraction(points[-1][1])


def sp_dma_ticks(direction, size, profile):
    """(ticks, label, note) or None when the size is outside every measured domain."""
    row = _insitu_rows(direction).get(size)
    if row is not None:
        return (Fraction(str(row[profile])), 'ANALYTIC-from-MEASURED-PHYS',
                'in-situ paired-RSP occupancy row, contiguous %d B, PI idle; poll observation, not exact edge' % size)
    idx = 1 if profile == 'lower' else 2
    ticks = interpolate([(r[0], r[idx]) for r in spin_rows(direction)], size)
    if ticks is None:
        return None
    exact = size in {r[0] for r in spin_rows(direction)}
    return (ticks, 'ANALYTIC-from-MEASURED-PHYS' if exact else 'INTERPOLATED-from-MEASURED-PHYS',
            'Count-spin curve %s, %d B, %s; includes launch/observation overhead, isolated engine, no contention'
            % (direction, size, 'measured row' if exact else 'linear interpolation between measured sizes'))


def sp_dma_leave_one_size_out(direction):
    """Relative error of predicting each interior size's midpoint from its two neighbours."""
    rows = spin_rows(direction)
    mids = [(s, Fraction(lo + hi, 2)) for s, lo, hi in rows]
    out = []
    for i in range(1, len(mids) - 1):
        pred = interpolate([mids[i - 1], mids[i + 1]], mids[i][0])
        out.append({'size': mids[i][0], 'measured_mid': float(mids[i][1]), 'predicted_mid': float(pred),
                    'relative_error': float(abs(pred - mids[i][1]) / mids[i][1])})
    return out


def _affine(model, size, lo, hi):
    ticks = Fraction(str(model['intercept_ticks'])) + size * Fraction(str(model['slope_ticks_per_byte']))
    inside = lo <= size <= hi
    return ticks, ('ANALYTIC-from-MEASURED-PHYS' if inside else 'EXTRAPOLATED-from-MEASURED-PHYS'), inside


def price_group_event(e, profile):
    """Quantity for one graph event, or None if no capture supports it."""
    if profile not in PROFILES:
        raise ValueError('unsupported group profile')
    size = e.size.value if e.size is not None and e.size.unit == 'byte' else None
    if size is None and e.operation == 'cache_invalidate' and re.fullmatch(r'p\d\d\.(eg|eu)\.invalidate', e.id):
        # ffn_overlap.h g3_ffn_expert_cached: kernel_cache_inv(raw, G3_EXPERT_RAW_BYTES);
        # (640 * 4 + 63) & ~63 = 2560 B. Size is source-derived, not recorded on the event.
        size = 2560
    if e.resources == ('sp_dma',) and size and e.operation in (
            'sp_input_dma_activation', 'sp_input_dma_attention_vector', 'sp_input_dma_sums', 'sp_output_dma',
            'sp_input_dma_weight', 'sp_input_dma_attention_bank'):
        got = sp_dma_ticks('from_dmem' if e.operation == 'sp_output_dma' else 'to_dmem', size, profile)
        if got is None:
            return None
        ticks, label, note = got
        return Quantity(_ceil(ticks), 'cp0_tick', label, 'codesign/tick_e2e/sp_dma_count_spin_calibration.json',
                        'contiguous SP DMA by size, profile=' + profile, note)
    if e.resources != ('cpu',):
        return None
    pi = 1 if profile == 'upper' else 0
    if e.operation == 'cache_invalidate' and size:
        rec = ATTN_INV if size >= 512 else CACHE_INV
        mdl = rec['models']['1:%d' % pi]
        ticks, label, inside = _affine(mdl, size, min(rec['training_sizes_bytes']), max(rec['training_sizes_bytes']))
        err = mdl['max_relative_error']
    elif e.operation == 'cache_writeback' and size:
        mdl = WB['models']['1:%d' % pi]
        ticks, label, inside = _affine(mdl, size, min(WB['training_sizes_bytes']), max(WB['training_sizes_bytes']))
        rec, err = WB, mdl['max_relative_error']
    elif e.operation == 'unpack_dots' and size and size % 4 == 0:
        rows = size // 4
        ticks = Fraction(str(UNPACK['intercept_ticks'])) + rows * Fraction(str(UNPACK['slope_ticks_per_row']))
        inside = min(UNPACK['training_rows']) <= rows <= max(UNPACK['training_rows'])
        label = 'ANALYTIC-from-MEASURED-PHYS' if inside else 'EXTRAPOLATED-from-MEASURED-PHYS'
        rec, err = UNPACK, UNPACK['max_relative_error']
    elif e.operation == 'cpu' and e.source == G3_SIM and e.id.rsplit('.', 1)[-1] in SWIGLU_ELEMENTS:
        elements = SWIGLU_ELEMENTS[e.id.rsplit('.', 1)[-1]]
        mdl = NUMERICS['cases']['swiglu']
        ticks = Fraction(str(mdl['intercept_ticks'])) + elements * Fraction(str(mdl['ticks_per_element']))
        return Quantity(_ceil(ticks), 'cp0_tick', 'ANALYTIC-from-MEASURED-PHYS',
                        'codesign/tick_e2e/cpu_whole_numerics_calibration.json',
                        '%d elements, warm; profile=%s' % (elements, profile),
                        'held-out max absolute error %.1f ticks; no cache/contention differences' % mdl['max_heldout_absolute_error_ticks'])
    else:
        return None
    return Quantity(_ceil(ticks), 'cp0_tick', label, rec.get('train_log', 'codesign/tick_e2e/unpack_calibration.json'),
                    '%d B affine fit, profile=%s%s' % (size, profile, '' if inside else '; outside trained sizes'),
                    'held-out max relative error %.6f; %s' % (err, rec['limitation']))
