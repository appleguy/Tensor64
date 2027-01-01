"""Conditional PI-v2 pricing and strict, explicitly mapped edge-trace joins.

Prices are raw DMA issue/poll fits, not complete CPU or bus occupation.  An
unpriced event is never silently assigned zero; partial results are not a
schedulable full-token prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import re
from pathlib import Path
from typing import Mapping

from codesign import pwd0
from codesign.event_sim import g3_edges
from . import group_pricing, imem_paging
from .event_ir import Graph
from .inventory import Quantity

PI_SOURCE = 'docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md'
PI_DOMAIN = 'fast raw PI DMA, isolated issue/poll; excludes ISR, cache and contention'
G3_PI_SOURCE = 'codesign/event_sim/g3_sim.py:_simulate,_pass,_gemv,_attention'
PI_MIN_BYTES, PI_MAX_BYTES = 512, 1048576
SAMPLER_RECORD = json.loads(Path(__file__).with_name('sampler_calibration.json').read_text())
SAMPLER_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.c:t64_t75_select'
CACHE_RECORD = json.loads(Path(__file__).with_name('cache_wrapper_calibration.json').read_text())
ATTENTION_CACHE_RECORD = json.loads(Path(__file__).with_name('attention_cache_calibration.json').read_text())
WB_RECORD = json.loads(Path(__file__).with_name('cache_wb_calibration.json').read_text())
UNPACK_RECORD = json.loads(Path(__file__).with_name('unpack_calibration.json').read_text())
SP_ATTENTION_SOURCE = 'benchmarks/n64/kernels/rsp_attention_kv.S:KeyDot_Run,ValueDot_Run'
ATTENTION_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:g3_attention_pipeline'
TILE_EPI_RECORD = json.loads(Path(__file__).with_name('tile_epilogue_calibration.json').read_text())
TILE_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:g3_tile_epilogue'
SCALED_GROUP_RECORD = json.loads(Path(__file__).with_name('scaled_group_calibration.json').read_text())
WHOLE_NUMERICS_RECORD = json.loads(Path(__file__).with_name('cpu_whole_numerics_calibration.json').read_text())
TILE_COUNTER_RECORD = json.loads(Path(__file__).with_name('rsp_tile_counter_calibration.json').read_text())
DMA_OCCUPANCY_RECORD = json.loads(Path(__file__).with_name('g3_sp_dma_occupancy_calibration.json').read_text())
SOFTMAX_WEIGHT_RECORD = json.loads(Path(__file__).with_name('softmax_weight_calibration.json').read_text())
# Sustained physical profile: index 0..127 => inclusive KV count 128..255.
INSITU_SOFTMAX_MIN_KV, INSITU_SOFTMAX_MAX_KV = 128, 255
ATTENTION_SERVICE_RECORD = json.loads(Path(__file__).with_name('attention_service_calibration.json').read_text())
REMAINING_SERVICES_RECORD = json.loads(Path(__file__).with_name('g3_remaining_services_calibration.json').read_text())
SCALED_GROUP_SOURCE = 'benchmarks/n64/kernels/rsp_scaled_i4.S:ScaledGemv_Batch'


def validate_insitu_softmax_kv(kv: float) -> None:
    if not INSITU_SOFTMAX_MIN_KV <= kv <= INSITU_SOFTMAX_MAX_KV:
        raise ValueError(f'physical-profile replay requires KV counts in '
                         f'[{INSITU_SOFTMAX_MIN_KV}, {INSITU_SOFTMAX_MAX_KV}]')


def missing_attention_probe(event):
    """Identify physical measurements still needed, without treating exposure as occupancy."""
    if event.source != SP_ATTENTION_SOURCE:
        return None
    if event.operation == 'rsp_attention_vector_load' and event.resources == ('rsp',):
        return ('attention_ka_vector_load_probe',
                'no isolated physical KA-to-vector-register service capture; measure 128-byte KeyDot load in situ with two repeats and held-out inputs')
    if event.operation == 'rsp_attention_result_init' and event.resources == ('rsp',):
        return ('attention_ko_result_init_probe',
                'no isolated physical KO initialization service capture; measure ValueDot result initialization in situ with two repeats and held-out inputs')
    if event.operation == 'sp_output_dma' and event.resources == ('sp_dma',):
        return ('attention_sp_output_occupancy_probe',
                'no isolated physical SP output DMA occupancy for 256/512-byte attention transfers; codesign/event_sim/sp_dma_term.py GEMV fit is exposed overhead, not occupancy')
    return None


def pi_v2_ticks(size: int) -> int:
    """Round the fitted raw-DMA law upward to integral CP0 ticks."""
    if type(size) is not int or size <= 0:
        raise ValueError('PI transfer requires positive integral bytes')
    setup, slope = pwd0.count_law("pwd4", "57.967", "2.407765")
    ticks = setup + slope * size
    return -(-ticks.numerator // ticks.denominator)


@dataclass(frozen=True)
class Pricing:
    prices: Mapping[str, Quantity]  # keyed by semantic event ID
    unpriced: tuple[dict, ...]
    graph_complete: bool
    omissions: tuple[str, ...]


def price_graph(graph: Graph, *, contention: str = 'none', cache_profile: str | None = None,
                tile_profile: str | None = None, unpack_profile: str | None = None, wb_profile: str | None = None,
                scaled_group_profile: str | None = None, numerics_profile: str | None = None,
                dma_profile: str | None = None, imem_profile: str | None = None,
                attention_chunk_profile: str | None = None,
                softmax_kv_positions: float | None = None,
                group_profile: str | None = None) -> Pricing:
    if softmax_kv_positions is not None:
        validate_insitu_softmax_kv(softmax_kv_positions)
    if contention != 'none':
        raise ValueError('unsupported contention: no calibrated runtime model')
    if cache_profile not in (None, 'cold-traced', 'hot-traced'):
        raise ValueError('unsupported cache profile')
    if tile_profile not in (None, 'synthetic-cold'):
        raise ValueError('unsupported tile profile')
    if unpack_profile not in (None, 'synthetic-cold'):
        raise ValueError('unsupported unpack profile')
    if wb_profile not in (None, 'clean-traced', 'dirty-traced'):
        raise ValueError('unsupported writeback profile')
    if scaled_group_profile not in (None, 'synthetic-resident'):
        raise ValueError('unsupported scaled group profile')
    if numerics_profile not in (None, 'synthetic-warm', 'synthetic-pi-idle', 'synthetic-pi-stream'):
        raise ValueError('unsupported numerics profile')
    if dma_profile not in (None, 'pi_idle_lower', 'pi_stream_lower', 'pi_idle_upper', 'pi_stream_upper'):
        raise ValueError('unsupported DMA profile')
    if imem_profile not in (None, 'resident-pager'):
        raise ValueError('unsupported IMEM profile')
    if attention_chunk_profile not in (None, 'in-situ-dp'):
        raise ValueError('unsupported attention chunk profile')
    if group_profile not in (None, *group_pricing.PROFILES):
        raise ValueError('unsupported group profile')
    prices, missing = {}, []
    for e in graph.events:
        if e.service_ref is None:
            continue
        if (e.operation == 'pi_weight' and e.resources == ('pi',) and
                e.source == G3_PI_SOURCE and e.size and e.size.unit == 'byte' and
                PI_MIN_BYTES <= e.size.value <= PI_MAX_BYTES and e.size.value % 16 == 0):
            prices[e.id] = Quantity(pi_v2_ticks(e.size.value), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS', PI_SOURCE,
                                    PI_DOMAIN, 'single-session fit; rounded upward; alignment and idle fast bus assumed')
        elif (e.id == 'token.sample_t75' and e.operation == 'sampler' and
              e.source == SAMPLER_SOURCE and e.resources == ('cpu',) and e.size and
              e.size.unit == 'byte' and e.size.value == 16384 * 4):
            # The reference graph has a fixed 16384-entry head. This is a
            # conditional synthetic-input estimate, not a real-logit bound.
            ticks = Fraction(str(SAMPLER_RECORD['nodes']['16384']))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS', SAMPLER_RECORD['training_log'],
                                    SAMPLER_RECORD['domain'],
                                    'held-out input/run max relative error %.6f; leave-one-size-out at 16384 %.6f; %s; held-out: %s' % (
                                        SAMPLER_RECORD['max_relative_error'], SAMPLER_RECORD['leave_one_size_out_max_relative_error']['16384'], SAMPLER_RECORD['limitation'],
                                        SAMPLER_RECORD['heldout_log']))
        elif (cache_profile is not None and e.operation == 'cache_invalidate' and
              e.source == TILE_SOURCE and e.resources == ('cpu',) and
              e.size is not None and e.size.unit == 'byte' and e.size.value == 128 and
              re.fullmatch(r'.+\.tile[0-9]+\.invalidate', e.id)):
            # The tile epilogue always invalidates one 32-row, 128-byte tile.
            # The caller must explicitly select the unobserved cache state.
            model = CACHE_RECORD['models']['1:0' if cache_profile == 'cold-traced' else '1:1']
            ticks = (Fraction(str(model['intercept_ticks'])) +
                     128 * Fraction(str(model['slope_ticks_per_byte'])))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS', CACHE_RECORD['train_log'],
                                    CACHE_RECORD['domain'] + '; explicit profile=' + cache_profile,
                                    'held-out max relative error %.6f; %s; held-out: %s' % (
                                        model['max_relative_error'], CACHE_RECORD['limitation'],
                                        CACHE_RECORD['heldout_log']))
        elif (tile_profile is not None and e.operation == 'tile_epilogue' and
              e.source == TILE_SOURCE and e.resources == ('cpu',) and
              e.size is not None and e.size.unit == 'byte' and e.size.value == 128 and
              re.fullmatch(r'.+\.tile[0-9]+\.epilogue', e.id)):
            # Fixed 32-row tiles; synthetic inputs/layout and cache state are
            # explicit assumptions, not measurements of production traffic.
            ticks = (Fraction(str(TILE_EPI_RECORD['intercept_ticks'])) +
                     32 * Fraction(str(TILE_EPI_RECORD['slope_ticks_per_row'])))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS', TILE_EPI_RECORD['train_log'],
                                    TILE_EPI_RECORD['domain'] + '; explicit profile=' + tile_profile,
                                    'held-out max relative error %.6f; %s; held-out: %s' % (
                                        TILE_EPI_RECORD['max_relative_error'], TILE_EPI_RECORD['limitation'],
                                        TILE_EPI_RECORD['heldout_log']))
        elif (cache_profile is not None and e.operation == 'cache_invalidate' and
              e.source == ATTENTION_SOURCE and e.resources == ('cpu',) and e.size is not None and
              e.size.unit == 'byte' and
              ((e.size.value == 1024 and re.fullmatch(r'.+\.attention\.key[0-7]\.invalidate', e.id)) or
               (e.size.value == 2048 and re.fullmatch(r'.+\.attention\.value\.(first|second)_invalidate', e.id)))):
            model = ATTENTION_CACHE_RECORD['models']['1:0' if cache_profile == 'cold-traced' else '1:1']
            ticks = Fraction(str(model['intercept_ticks'])) + e.size.value * Fraction(str(model['slope_ticks_per_byte']))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS', ATTENTION_CACHE_RECORD['train_log'],
                                    ATTENTION_CACHE_RECORD['domain'] + '; explicit profile=' + cache_profile,
                                    'held-out max relative error %.6f; %s; held-out: %s' % (
                                        model['max_relative_error'], ATTENTION_CACHE_RECORD['limitation'],
                                        ATTENTION_CACHE_RECORD['heldout_log']))
        elif (wb_profile is not None and e.operation == 'cache_writeback' and
              e.source == ATTENTION_SOURCE and e.resources == ('cpu',) and e.size is not None and
              e.size.unit == 'byte' and e.size.value == 512 and
              re.fullmatch(r'.+\.attention\.weights[0-7]\.writeback', e.id)):
            model = WB_RECORD['models']['1:0' if wb_profile == 'clean-traced' else '1:1']
            ticks = Fraction(str(model['intercept_ticks'])) + 512 * Fraction(str(model['slope_ticks_per_byte']))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS', WB_RECORD['train_log'],
                                    WB_RECORD['domain'] + '; explicit profile=' + wb_profile,
                                    'held-out max relative error %.6f; %s; held-out: %s' % (
                                        model['max_relative_error'], WB_RECORD['limitation'], WB_RECORD['heldout_log']))
        elif (unpack_profile is not None and e.operation == 'unpack_dots' and
              e.source == ATTENTION_SOURCE and e.resources == ('cpu',) and e.size is not None and
              e.size.unit == 'byte' and
              ((e.size.value == 1024 and re.fullmatch(r'.+\.attention\.key[0-7]\.unpack', e.id)) or
               (e.size.value == 256 and re.fullmatch(r'.+\.attention\.value[0-7]\.unpack_(first|second)', e.id)))):
            ticks = (Fraction(str(UNPACK_RECORD['intercept_ticks'])) +
                     (e.size.value // 4) * Fraction(str(UNPACK_RECORD['slope_ticks_per_row'])))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS', UNPACK_RECORD['train_log'],
                                    UNPACK_RECORD['domain'] + '; explicit profile=' + unpack_profile,
                                    'held-out max relative error %.6f; %s; held-out: %s' % (
                                        UNPACK_RECORD['max_relative_error'], UNPACK_RECORD['limitation'],
                                        UNPACK_RECORD['heldout_log']))
        elif (dma_profile is not None and e.resources == ('sp_dma',) and e.size is not None and
              e.size.unit == 'byte' and 0 < e.size.value <= 128 and e.source == SCALED_GROUP_SOURCE and
              e.operation == 'sp_input_dma_scales_2d' and
              re.fullmatch(r'.*\.sp\.chunk[0-9]+\.scales', e.id)):
            # Every GEMV chunk emits a strided scales transfer: width 8, pitch
            # 256. 512-column chunks are 8 rows (64 B); 640/704-column chunks
            # are 10/11 rows (80/88 B). Probes measure 8/12/16-row transfers;
            # in-between byte sizes are linearly interpolated between the
            # bracketing measured rows, clearly labelled as interpolation.
            mode, edge = dma_profile.rsplit('_', 1)
            key = ('median_busy_lower_ticks' if edge == 'lower'
                   else 'median_issue_to_observed_idle_upper_ticks')
            rows = {x['height'] * 8: x for x in DMA_OCCUPANCY_RECORD['occupancy']
                    if x['direction'] == 'read_to_sp' and x['mode'] == mode and
                    x['width'] == 8 and x['pitch'] == 256 and x['height'] in (8, 12, 16)}
            size = e.size.value
            if size in rows:
                ticks = Fraction(str(rows[size][key]))
                label = 'ANALYTIC-from-MEASURED-PHYS'
                note = ('poll observations, not exact edges; held-out half median lower %.1f ticks'
                        % rows[size]['heldout_half_median_lower_ticks'])
            elif size < min(rows):
                # Linear in rows through the two smallest measured sizes: the
                # DMA has a large fixed term, so proportional scaling from the
                # smallest row underprices small transfers (upper edge ~2x).
                lo_s, hi_s = sorted(rows)[:2]
                lo, hi = rows[lo_s][key], rows[hi_s][key]
                ticks = max(Fraction(0), Fraction(str(lo)) + Fraction(size - lo_s, hi_s - lo_s) *
                            (Fraction(str(hi)) - Fraction(str(lo))))
                label = 'EXTRAPOLATED-from-MEASURED-PHYS'
                note = ('linear extrapolation below the smallest measured row from %d B (%.1f ticks) and '
                        '%d B (%.1f ticks); not a measurement; a console row for %d B would replace it; '
                        'poll observations, not exact edges' % (lo_s, lo, hi_s, hi, size))
            else:
                below = max(s for s in rows if s < size)
                above = min(s for s in rows if s > size)
                lo, hi = rows[below][key], rows[above][key]
                ticks = (Fraction(str(lo)) + Fraction(size - below, above - below) *
                         (Fraction(str(hi)) - Fraction(str(lo))))
                label = 'INTERPOLATED-from-MEASURED-PHYS'
                note = ('linear interpolation between measured %d B (%.1f ticks) and %d B (%.1f ticks) rows; '
                        'not a measurement; a console row for %d B would replace it; '
                        'poll observations, not exact edges' % (below, lo, above, hi, size))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    label, 'codesign/tick_e2e/g3_sp_dma_occupancy_calibration.json',
                                    'conditional strided synthetic CPU-issued DMA, ' + dma_profile, note)
        elif (dma_profile is not None and e.resources == ('sp_dma',) and e.size is not None and
              e.size.unit == 'byte' and e.size.value in (512, 1024) and
              ((e.source == SCALED_GROUP_SOURCE and e.operation in ('sp_input_dma_weight', 'sp_input_dma_activation')) or
               (e.source == SP_ATTENTION_SOURCE and e.operation in ('sp_input_dma_attention_bank', 'sp_output_dma')))):
            direction = 'write_to_rdram' if e.operation == 'sp_output_dma' else 'read_to_sp'
            mode, edge = dma_profile.rsplit('_', 1)
            row = next(x for x in DMA_OCCUPANCY_RECORD['occupancy']
                       if x['direction'] == direction and x['mode'] == mode and x['height'] == 1 and x['width'] == e.size.value)
            key = 'median_busy_lower_ticks' if edge == 'lower' else 'median_issue_to_observed_idle_upper_ticks'
            ticks = Fraction(str(row[key]))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS',
                                    'codesign/tick_e2e/g3_sp_dma_occupancy_calibration.json',
                                    'conditional synthetic CPU-issued DMA, paired RSP, ' + dma_profile,
                                    'poll observations, not exact edges; held-out half median lower %.1f ticks; real G3 issue and contention differ' % row['heldout_half_median_lower_ticks'])
        elif (numerics_profile is not None and e.source == G3_PI_SOURCE and
              e.resources == ('cpu',) and e.size is None and
              ((e.operation == 'norm_quant' and re.fullmatch(r'p(?:0[0-9]|1[0-9])\.(norm_q|norm_ffn)', e.id)) or
               (e.operation == 'residual_add' and re.fullmatch(r'p(?:0[0-9]|1[0-9])\.attention_residual', e.id)) or
               (e.operation == 'activation_quant' and re.fullmatch(r'p(?:0[0-9]|1[0-9])\.(o_quant|expert_requant|shared_down_quant|expert_down_quant)', e.id)))):
            if e.id.endswith('.shared_down_quant'):
                elements = 704
            elif e.id.endswith('.expert_down_quant'):
                elements = 640
            else:
                elements = 512
            model = WHOLE_NUMERICS_RECORD['cases'][e.operation]
            ticks = Fraction(str(model['intercept_ticks'])) + elements * Fraction(str(model['ticks_per_element']))
            if numerics_profile != 'synthetic-warm':
                mode = numerics_profile.removeprefix('synthetic-').replace('-', '_')
                ratios = {x['elements']: Fraction(str(x['ratio_to_prior_warm']))
                          for x in DMA_OCCUPANCY_RECORD['numerics']
                          if x['operation'] == e.operation and x['mode'] == 'rsp_' + mode}
                if elements in ratios:
                    ticks *= ratios[elements]
                else:
                    lo_e, hi_e = 512, 1024
                    ratio = ratios[lo_e] + Fraction(elements - lo_e, hi_e - lo_e) * (ratios[hi_e] - ratios[lo_e])
                    ticks *= ratio
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS',
                                    'codesign/tick_e2e/cpu_whole_numerics_calibration.json',
                                    '%d elements; conditional profile=%s' % (elements, numerics_profile),
                                    'held-out max absolute error %.1f ticks; excludes runtime cache and contention differences' % model['max_heldout_absolute_error_ticks'])
        elif (numerics_profile is not None and e.operation == 'ordered_softmax_quant' and
              e.source == ATTENTION_SOURCE and e.resources == ('cpu',) and e.size is None):
            ticks = SOFTMAX_WEIGHT_RECORD['bound_ticks_per_head_n256']
            evidence = 'PHYSICAL-CONSOLE-CAPTURE'
            basis = 'n=256 smooth-worst physical capture; warm cache, no RSP/PI contention; profile=' + numerics_profile
            if softmax_kv_positions is not None:
                # In-situ physical mean (same 128-token G3 run, kv 128..255) scaled by the
                # measured-affine kv shape; the n=256 bound prices the last token's worst row.
                ins = SOFTMAX_WEIGHT_RECORD['in_situ']
                evidence = 'ANALYTIC-from-MEASURED-PHYS'
                fit = SOFTMAX_WEIGHT_RECORD['cases']['smooth_worst']
                def shape(n): return fit['intercept_ticks'] + fit['ticks_per_key'] * n
                ticks = round(ins['ticks_per_head_g3_128tok_mean'] * shape(softmax_kv_positions) / shape(ins['mean_kv_positions']))
                basis = 'in-situ physical mean x affine kv shape, kv=%g; software bracket incl. possible IRQ preemption' % softmax_kv_positions
            prices[e.id] = Quantity(ticks, 'cp0_tick', evidence,
                                    'codesign/tick_e2e/softmax_weight_calibration.json',
                                    basis,
                                    'held-out n=32/128/200 max relative error %.4f; smooth worst exceeds old 37133 bound' % SOFTMAX_WEIGHT_RECORD['cases']['smooth_worst']['max_heldout_relative_error'])
        elif (attention_chunk_profile is not None and e.operation == 'rsp_attention_chunk' and
              e.source == SP_ATTENTION_SOURCE and e.resources == ('rsp',) and
              'rsp_attention_chunk_in_situ' in ATTENTION_SERVICE_RECORD):
            m = re.search(r'\.attention\.(key|value)\d+\..*\.compute(\d+)$', e.id)
            if m:
                insitu = ATTENTION_SERVICE_RECORD['rsp_attention_chunk_in_situ']
                arm = insitu['arms']['K' if m.group(1) == 'key' else 'V']
                fit = arm['affine_fit']
                dp = Fraction(str(fit['intercept_dp_clocks'])) + int(m.group(2)) * Fraction(str(fit['slope_dp_clocks_per_chunk_index']))
                ticks = dp * Fraction(46875000) / Fraction(str(insitu['dp_clock_hz']))
                prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                        'MEASURED-PHYS-INSITU-CANDIDATE',
                                        'codesign/tick_e2e/attention_service_calibration.json',
                                        'RSP body incl. stalls, DP clock bridged to Count; profile=' + attention_chunk_profile,
                                        'held-out MAE %.2f DP clocks; null-bracket/perturbation pending' % arm['heldout']['mae_dp_clocks'])
        elif (numerics_profile is not None and e.operation == 'step_embedding' and
              e.source == G3_PI_SOURCE and e.resources == ('cpu',) and e.size is None and
              re.fullmatch(r'p(?:0[0-9]|1[0-9])\.step_embedding', e.id)):
            model = REMAINING_SERVICES_RECORD['cases']['step_embedding']
            ticks = Fraction(str(model['intercept_ticks'])) + 512 * Fraction(str(model['slope_ticks_per_unit']))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'PHYSICAL-CONSOLE-CAPTURE',
                                    'codesign/tick_e2e/g3_remaining_services_calibration.json',
                                    '512-element float add; warm cache, no contention; profile=' + numerics_profile,
                                    'held-out max relative error %.6f' % model['max_heldout_relative_error'])
        elif (e.operation == 'input_pi' and e.source == G3_PI_SOURCE and
              e.resources == ('pi',) and e.size is not None and e.size.unit == 'byte' and
              e.size.value == 272):
            model = REMAINING_SERVICES_RECORD['cases']['input_pi']
            ticks = Fraction(str(model['intercept_ticks'])) + 272 * Fraction(str(model['slope_ticks_per_unit']))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'PHYSICAL-CONSOLE-CAPTURE',
                                    'codesign/tick_e2e/g3_remaining_services_calibration.json',
                                    '272-byte raw PI DMA + cache wbi/inv; idle fast bus',
                                    'held-out max relative error %.6f; excludes deferred SD/chain quiesce' % model['max_heldout_relative_error'])
        elif (numerics_profile is not None and e.operation == 'rope' and
              e.source == G3_PI_SOURCE and e.resources == ('cpu',) and e.size is None and
              re.fullmatch(r'p(?:0[0-9]|1[0-9])\.rope_kv', e.id)):
            idx = int(e.id[1:3])
            heads = 10 if (idx % 4) < 2 else 8
            model = REMAINING_SERVICES_RECORD['cases']['rope']
            ticks = Fraction(str(model['intercept_ticks'])) + heads * Fraction(str(model['slope_ticks_per_unit']))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'PHYSICAL-CONSOLE-CAPTURE',
                                    'codesign/tick_e2e/g3_remaining_services_calibration.json',
                                    '%d heads; warm cache, no contention; profile=%s' % (heads, numerics_profile),
                                    'held-out max relative error %.6f' % model['max_heldout_relative_error'])
        elif (numerics_profile is not None and e.operation == 'tile_counter_publish' and
              e.source == TILE_SOURCE and e.resources == ('rsp',) and e.size is None and
              re.fullmatch(r'p(?:0[0-9]|1[0-9])\.(wg|wu)\.tile[0-9]+\.counter', e.id)):
            ticks = Fraction(str(TILE_COUNTER_RECORD['ticks_per_counter']))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS',
                                    'codesign/tick_e2e/rsp_tile_counter_calibration.json',
                                    'isolated RSP counter instruction; conditional profile',
                                    'held-out max run error %.1f ticks; probe writes countdown, production writes completed count' % TILE_COUNTER_RECORD['max_heldout_absolute_error_ticks'])
        elif (scaled_group_profile is not None and e.operation == 'rsp_scaled_i4_group' and
              e.source == SCALED_GROUP_SOURCE and e.resources == ('rsp',) and e.size is None and
              re.fullmatch(r'.+\.chunk[0-9]+\.compute[0-9]+', e.id)):
            # Each event represents one four-tile group. The intercept is a
            # stopwatch-run overhead, not a per-group cost.
            ticks = Fraction(str(SCALED_GROUP_RECORD['ticks_per_group']))
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS',
                                    'codesign/tick_e2e/scaled_group_calibration.json',
                                    'four 8-row tiles; explicit profile=' + scaled_group_profile,
                                    'held-out max absolute run error %.1f ticks; %s' % (
                                        SCALED_GROUP_RECORD['max_heldout_absolute_error_ticks'],
                                        SCALED_GROUP_RECORD['limitation']))
        elif (imem_profile is not None and e.operation == 'imem_page_load' and
              e.resources == ('rsp',) and e.size is not None and e.size.unit == 'byte' and
              0 < e.size.value <= 4096):
            # One resident-pager page load, issue to entry. Excludes DMEM/PI
            # contention (no pager-mode measurement) and any overlap with compute.
            cost = imem_paging.default_model().load_cost(e.size.value, 'pager')
            ticks = Fraction(cost.total_ticks).limit_denominator(1000)
            prices[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick',
                                    'ANALYTIC-from-MEASURED-PHYS', imem_paging.PAGER_RECEIPT_REL,
                                    'resident pager, issue->entry, 1-3 KiB measured; explicit profile=' + imem_profile,
                                    'median fit; interval %.0f..%.0f ticks; single console run, no contention' % (
                                        cost.low_ticks, cost.high_ticks))
        elif group_profile is not None and (group_price := group_pricing.price_group_event(e, group_profile)) is not None:
            prices[e.id] = group_price
        else:
            item = {'event_id': e.id, 'service_ref': e.service_ref,
                    'operation': e.operation, 'resources': list(e.resources),
                    'source': e.source, 'reason': 'UNPRICED_SERVICE'}
            probe = missing_attention_probe(e)
            if probe:
                item.update(missing_probe=probe[0], detail=probe[1])
            missing.append(item)
    if dma_profile is not None:
        silent = [e.id for e in graph.events if e.service_ref is not None and
                  e.resources == ('sp_dma',) and e.id not in prices and
                  e.operation == 'sp_input_dma_scales_2d' and
                  re.fullmatch(r'.*\.sp\.chunk[0-9]+\.scales', e.id)]
        if silent:
            raise ValueError('unpriced sp_dma events: ' + ', '.join(silent))
    return Pricing(prices, tuple(missing), graph.complete, graph.omissions)


def join_edges(graph: Graph, data: bytes, provenance: g3_edges.Provenance,
               mapping: Mapping[tuple[str, int], str], *, contention: str = 'none') -> dict:
    """Join all edge intervals to IR IDs using an explicit, one-to-one mapping.

    Edge serializer identifiers are not semantic IR IDs.  The caller must supply
    a justified mapping; no inference by stage order is safe. Values remain
    inclusive observed walls, never exclusive service prices.
    """
    if contention != 'none':
        raise ValueError('unsupported contention: no calibrated runtime model')
    capture = g3_edges.ingest(data, provenance)
    ids = {e.id for e in graph.events}
    if not mapping or any(not isinstance(k, tuple) or len(k) != 2 or
                          not isinstance(k[0], str) or type(k[1]) is not int or
                          not isinstance(v, str) or v not in ids
                          for k, v in mapping.items()):
        raise g3_edges.TraceError('invalid semantic ID mapping')
    if len(set(mapping.values())) != len(mapping):
        raise g3_edges.TraceError('duplicate semantic ID mapping')
    result = {}
    seen = set()
    for span in capture.intervals:
        key = (span.name, span.ident)
        if key in seen:
            raise g3_edges.TraceError('duplicate span')
        seen.add(key)
        if key not in mapping:
            raise g3_edges.TraceError('unmapped span')
        result[mapping[key]] = {'begin_tick': span.begin_tick, 'end_tick': span.end_tick,
                                'classification': 'inclusive_cpu_observed_wall',
                                'span': span.name, 'ident': span.ident}
    if seen != set(mapping):
        raise g3_edges.TraceError('missing span')
    return result


def main() -> None:
    """Emit a machine-readable calibration brief for the current G3 IR."""
    import argparse
    import json
    from .g3_recipe import compile_g3_reference
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-profile', choices=('cold-traced', 'hot-traced'))
    parser.add_argument('--tile-profile', choices=('synthetic-cold',))
    parser.add_argument('--unpack-profile', choices=('synthetic-cold',))
    parser.add_argument('--wb-profile', choices=('clean-traced', 'dirty-traced'))
    args = parser.parse_args()
    result = price_graph(compile_g3_reference(), cache_profile=args.cache_profile, tile_profile=args.tile_profile, unpack_profile=args.unpack_profile, wb_profile=args.wb_profile)
    groups = {}
    for item in result.unpriced:
        key = (item['operation'], tuple(item['resources']), item['source'])
        groups.setdefault(key, []).append(item)
    unpriced = [{'operation': op, 'resources': resources, 'source': source,
                 'reason': 'UNPRICED_SERVICE',
                 **({'missing_probe': events[0]['missing_probe'], 'detail': events[0]['detail']}
                    if 'missing_probe' in events[0] else {}),
                 'events': [[e['event_id'], e['service_ref']] for e in events]}
                for (op, resources, source), events in sorted(groups.items())]
    print(json.dumps({'graph_complete': result.graph_complete,
                      'omissions': result.omissions,
                      'priced_event_count': len(result.prices),
                      'unpriced': unpriced}, separators=(',', ':')))



if __name__ == '__main__':
    main()
