"""b-7bk.8.16: per-token factorised LM-head scan price at V in {8K,12K,16K} x D in {512,640}; head B RDRAM-resident or streamed over PI.

Head A = D->128 (RSP), requant, head B = 128->V (RSP), then CPU unpack of V rows, cache invalidate, logit epilogue. Prices and sources:
  rsp_ms     b-7bk.8.12 token127.csv tail row (2 RSP commands = head A + head B at D512,V16K): 1056 scaled groups, 14.003 ms window
             -> 13.261 us/scaled group; groups = 128*(D+V)/2048 (1056 checks). Measured only at V16K,D512; other cells scale by groups.
  requant    factorised_head_probe median 0.1409 ms (vocab_whatif.FACTOR_REQUANT_MS), V,D independent.
  unpack/inv e2e read path probe 6d8393d61bfc run_20261023_2138 (cached alias, hit-invalidate), 8K/12K/16K (vocab_whatif.PROBE_E2E_READ_MS).
  epilogue   factorised_head_probe run_20261023_2128 median (vocab_whatif.PROBE_MS), linear in V; probe-level (no e2e capture at V != 8K).
  stream     head B bytes / PI rate. Rates: observed G3 plain run (b-7bk.8.12 raw-5-u: pi_bytes/128 tokens over measured PI busy, assumes the
             byte counter covers only the 128 timed tokens) and the PHYS T64-Q1 double-buffered 11.7 MB/s (multi_position_v1). The token is PI-bound
             (PI busy ~716 of ~777 ms), so streamed PI time is added serially: an upper bound on exposed time, not an overlap model.
D only enters through head A (groups, weight bytes); token tables/embedding rows are SC64-resident already (not head-scan work).
"""
from codesign import pwd0

TAIL_GROUPS, TAIL_MS = 1056, 14.003
US_PER_GROUP = TAIL_MS * 1e3 / TAIL_GROUPS
REQUANT_MS = 0.1409
UNPACK_MS = {8192: 2.6393, 12288: 3.6650, 16384: 4.8829}
INVALIDATE_MS = {8192: 0.1758, 12288: 0.2632, 16384: 0.3505}
EPILOGUE_MS = {8192: 3.2815, 12288: 4.9213, 16384: 6.5604}
OBS_PI_BYTES_PER_TOKEN = 1_761_963_264 / 128
OBS_PI_BUSY_MS = 715.698
OBS_PI_RATE = OBS_PI_BYTES_PER_TOKEN / (OBS_PI_BUSY_MS / 1e3)
Q1_PI_RATE = pwd0.rate("q1-buffered")  # PWD0 unless the old run is named
RANK = 128
# b-7bk.8.17 console ABBA (HEAD_B_PI_PROBE.md): D640 E10, V=16384 head B (1,056,768 B) streamed over PI, 2-slot prefetch (DMA of record c+1
# issued before the RSP scan of record c), 128/128 exact: 286.75 vs 234.98 ms/token. The first comparison (+51.8 ms vs 27.5..45.2) set a
# V=16384 measurement against the V=8192 (528,384 B) price rows; at equal V the delta is below the obs-rate price. Scaled by head B bytes.
MEASURED_V, MEASURED_DELTA_MS = 16384, 286.75 - 234.98


def int4_bytes(rows, cols):
    return rows * cols // 2 + rows * cols // 256


def head_price(V, D):
    if V not in UNPACK_MS or D not in (512, 640):
        raise ValueError('priced cells: V in 8192/12288/16384, D in 512/640')
    groups = RANK * (D + V) // 2048
    rsp = groups * US_PER_GROUP / 1e3
    cpu = REQUANT_MS + UNPACK_MS[V] + INVALIDATE_MS[V] + EPILOGUE_MS[V]
    b_bytes = int4_bytes(V, RANK)
    out = {'V': V, 'D': D, 'scaled_groups': groups, 'rsp_ms': rsp, 'cpu_ms': cpu, 'resident_ms': rsp + cpu,
           'head_a_bytes': int4_bytes(RANK, D), 'head_b_bytes': b_bytes}
    for name, rate in (('obs', OBS_PI_RATE), ('q1', Q1_PI_RATE)):
        pi = b_bytes / rate * 1e3
        out[f'stream_pi_ms_{name}'] = pi
        out[f'streamed_ms_{name}'] = rsp + cpu + pi
    m = MEASURED_DELTA_MS * b_bytes / int4_bytes(MEASURED_V, RANK)
    out['measured_delta_ms_scaled'] = m
    out['hidden_ms_vs_obs'] = out['stream_pi_ms_obs'] - m
    out['hidden_frac_vs_obs'] = out['hidden_ms_vs_obs'] / out['stream_pi_ms_obs']
    return out


def table():
    return [head_price(v, d) for v in (8192, 12288, 16384) for d in (512, 640)]


if __name__ == '__main__':
    import json
    from pathlib import Path
    rows = table()
    Path(__file__).with_name('HEAD_SCAN_PRICE.json').write_text(json.dumps(
        {'rates_bytes_per_s': {'obs': OBS_PI_RATE, 'q1': Q1_PI_RATE}, 'us_per_scaled_group': US_PER_GROUP, 'rows': rows}, indent=1))
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
