# t64_20 G2 held-out cases run through the GLM module's own predict() (schedules written by t64-codesign
# from the B-P2 v2 / R-P3 v2 probe case definitions; grading file t64_20_grading_v1.md, frozen 508c800).
import json, signal, sys, traceback
sys.path.insert(0, '.'); signal.alarm(300)
import rcs_glm as m
P = m.P
hit, pen = P['row_hit_uncached_ns'], P['row_miss_penalty_ns']
conf, bw = P['vi_bank_conflict_ns_per_word'], P['vi_bw_overhead_ns_per_word']
VI = {'name': 'vi', 'kind': 'vi', 'width_px': 640, 'active_lines': 240, 'bpp': 16}   # B-P2 v2 menu scanout, height unrecorded -> 240
rows = []
def one(case, enc, fn, meas):
    try:
        v = fn(); err = (v - meas) / meas * 100
        rows.append(dict(case=case, encoding=enc, model=round(v, 3), measured=meas, err_pct=round(err, 2), verdict='HIT' if abs(err) <= 5 else 'MISS'))
    except Exception as e:
        rows.append(dict(case=case, encoding=enc, model=None, measured=meas, error=f'{type(e).__name__}: {e}', verdict='NOT RUNNABLE'))
def word(n, pattern, extra):
    return m.predict([{'name': 'cpu', 'kind': 'cpu_uncached', 'n_words': n, 'pattern': pattern, 'vi_extra_ns_per_word': extra}])['cpu']['effective_ns'] / n
def fill(nbytes, with_vi):
    sch = [{'name': 'fill', 'kind': 'cpu_fill16', 'bytes': nbytes}] + ([VI] if with_vi else [])
    return m.predict(sch)['fill']['effective_ns'] / (nbytes / 16)
def spdma_ticks(nbytes, with_vi):
    sch = [{'name': 'sp', 'kind': 'sp_dma', 'bytes': nbytes}] + ([VI] if with_vi else [])
    return m.predict(sch)['sp']['effective_ns'] * P['sp_clock_mhz'] / 1000.0
# H1: pair S=512K d0 (same bank 0 = FB bank, other row), VI active
one('H1 row miss d0 VI-on', 'cpu_uncached row_miss + vi_extra=conflict (FB bank, module convention as in calibrate)', lambda: word(1024, 'row_miss', conf), 433.2)
# H2: cached fill 64 KiB VI active; cpu_fill16 has no address/VI field -> VI scanout stream added to the RI arbiter
one('H2 fill 64K d0 VI-on', 'cpu_fill16 64 KiB + vi stream 640x240x16', lambda: fill(65536, True), 441.5)
one('H2 fill 64K d1 VI-on', 'cpu_fill16 64 KiB + vi stream 640x240x16 (no device field)', lambda: fill(65536, True), 427.3)
one('H3 fill stride2K d0 VI-on', 'cpu_fill16 (no stride/row-miss field) + vi stream', lambda: fill(65536, True), 513.9)
one('H3 fill stride2K d1 VI-on', 'cpu_fill16 (no stride/row-miss field) + vi stream', lambda: fill(65536, True), 502.0)
one('H4 SP DMA 1K d0 VI-on (ticks)', 'sp_dma 1 KiB + vi stream', lambda: spdma_ticks(1024, True), 172.2)
one('H4 SP DMA 1K d1 VI-on (ticks)', 'sp_dma 1 KiB + vi stream', lambda: spdma_ticks(1024, True), 165.9)
one('H5 same-row pair d0 bank0 VI-on', 'cpu_uncached row_hits + vi_extra=conflict (pair base in d0 bank 0)', lambda: word(1024, 'row_hits', conf), 354.1)
one('H5 same-row pair d1-d3 VI-on', 'cpu_uncached row_hits + vi_extra=bandwidth', lambda: word(1024, 'row_hits', bw), 354.05)
one('H5 cross-device pair VI-on', 'cpu_uncached row_hits + vi_extra=bandwidth', lambda: word(1024, 'row_hits', bw), 354.05)
one('H6 chip2 seq fill VI-off (MB/s)', 'cpu_fill16 64 KiB, no vi -> 16 B / ns', lambda: 16 / fill(65536, False) * 1000, 37.98)
one('H6 SP DMA 4K VI-off (MB/s)', 'sp_dma 4 KiB, no vi', lambda: 4096 / m.predict([{'name': 'sp', 'kind': 'sp_dma', 'bytes': 4096}])['sp']['effective_ns'] * 1000, 373.6)
# Alternative encodings (reported, not scored): H2/H4 without the vi stream (module has no VI term for fills/SP DMA)
alt = []
for case, fn, meas in (('H2 fill d0 no-vi-stream', lambda: fill(65536, False), 441.5), ('H4 SP DMA d0 no-vi-stream', lambda: spdma_ticks(1024, False), 172.2)):
    try: v = fn(); alt.append(dict(case=case, model=round(v, 3), measured=meas, err_pct=round((v - meas) / meas * 100, 2)))
    except Exception as e: alt.append(dict(case=case, error=str(e)))
out = {'g2_rows': rows, 'alt_encodings': alt}
try:
    gi = m.graphics_interleave(); out['graphics_interleave'] = gi
except Exception: out['graphics_interleave_error'] = traceback.format_exc()[-600:]
try:
    at = m.aggressive_timings(); out['aggressive_timings'] = at
except Exception: out['aggressive_timings_error'] = traceback.format_exc()[-600:]
out['token_ms_vi_blanked'] = m.token_ms(vi_on_in_token=False); out['token_ms_vi_on_256x240'] = m.token_ms(vi_on_in_token=True)
json.dump(out, open('g2_g3_outputs.json', 'w'), indent=1, default=str)
for r in rows: print(r['verdict'], '|', r['case'], '| model', r.get('model'), '| meas', r['measured'], '| err%', r.get('err_pct'), r.get('error', ''))
for a in alt: print('ALT', a)
print('token_ms VI-off', out['token_ms_vi_blanked'], 'VI-on', out['token_ms_vi_on_256x240'])
print('graphics_interleave type', type(out.get('graphics_interleave')).__name__, 'err' if 'graphics_interleave_error' in out else 'ok')
