"""Observed PI/RSP-wait overlap (b-7bk.8.12 token127.csv + the plain run's G3_BUSY_CHAIN bins) bound into the Tick replay.

Opt-in (compare_pi_timeline.replay_phases(observed_pi_busy_ms=...)); nothing here is a per-kv constant or a fitted residual.
Measured bins (per token, mean of the 128 timed tokens): [neither, RSP-wait only, PI busy only, PI busy and RSP-wait].
The only price change is the PI occupancy of the ring loads: priced `pi_idle_lower` is an idle-bus lower bound, the measured PI busy
(which includes contention with RSP/SP DMA) is higher by one kv-flat factor. Everything else is reported as an observed residual.
"""
import re
from pathlib import Path

HZ = 46_875_000


def load_bins(telemetry_text: str, tokens: int = 128) -> dict:
    """G3_BUSY_CHAIN bins_ticks=a:b:c:d -> per-token ms partition of the token cadence."""
    a, b, c, d = map(int, re.search(r'G3_BUSY_CHAIN,bins_ticks=(\d+):(\d+):(\d+):(\d+)', telemetry_text).groups())
    ms = lambda t: t / tokens / HZ * 1e3
    return {'neither_ms': ms(a), 'wait_only_ms': ms(b), 'pi_only_ms': ms(c), 'overlap_ms': ms(d),
            'pi_busy_ms': ms(c + d), 'rsp_wait_ms': ms(b + d), 'cadence_ms': ms(a + b + c + d)}


def load_csv(path) -> dict:
    """token127.csv: per-token aggregate row and token-127 RSP command-window / scaled-group totals."""
    out = {}
    for line in Path(path).read_text().splitlines():
        f = line.split(',')
        if f[0] == 'token127_total':
            out['rsp_window_ms'], out['scaled_groups'] = float(f[3]), int(f[2])
        elif f[0] == 'agg128_per_token_ms':
            out['rsp_wait_ms'], out['pi_busy_ms'], out['overlap_ms'] = float(f[3]), float(f[4]), float(f[5])
    return out


def pi_scale(observed_pi_busy_ms: float, priced_pi_busy_ms: float) -> float:
    """Single kv-flat PI occupancy factor from the measured aggregate; refuses a scale below 1 (priced is a lower bound)."""
    s = observed_pi_busy_ms / priced_pi_busy_ms
    if s < 1.0:
        raise ValueError('observed PI busy below the priced idle-bus lower bound')
    return s


def residual_causes(bins: dict, priced_pi_ms: float, replay_cadence_ms: float, phys_cadence_ms: float) -> dict:
    """Split phys-replay into observed terms: PI occupancy under-pricing and the exposed (non-PI) time.

    exposed_obs = cadence - PI busy = RSP-wait-only + neither (CPU work not hidden under PI). The replay's exposed time is
    cadence - priced PI busy; the difference is the part of the residual attributed to exposed CPU/RSP time."""
    pi_under = bins['pi_busy_ms'] - priced_pi_ms
    exposed_replay = replay_cadence_ms - priced_pi_ms
    exposed_obs = bins['wait_only_ms'] + bins['neither_ms']
    return {'pi_occupancy_under_ms': pi_under, 'exposed_replay_ms': exposed_replay, 'exposed_obs_ms': exposed_obs,
            'residual_ms': phys_cadence_ms - replay_cadence_ms}


def load_layer_csv(path) -> dict:
    """token127_perlayer.csv (b-s1iu): {layer: {'pi_busy_ms', 'overlap_ms', 'rsp_cmd_window_ms'}} for ROM layers 0..N-1, plus 'tail'."""
    out = {}
    for line in Path(path).read_text().splitlines()[1:]:
        f = line.split(',')
        if f[0].isdigit() or f[0] == 'tail':
            out[int(f[0]) if f[0].isdigit() else 'tail'] = {'pi_busy_ms': float(f[4]), 'overlap_ms': float(f[5]),
                                                            'rsp_cmd_window_ms': float(f[3])}
    return out


def layer_pi_scales(observed_pi_ms: dict, priced_pi_ms: dict) -> dict:
    """Per-ROM-layer PI occupancy factors observed/priced; each refuses < 1 like pi_scale (priced is an idle-bus lower bound)."""
    return {k: pi_scale(observed_pi_ms[k], priced_pi_ms[k]) for k in priced_pi_ms}


def layer_wait_only_ms(telemetry_text: str, tokens: int = 128) -> dict:
    """T64BENCH,BL,<layer>,<wait_only>:<pi_only>:<both> (ticks>>8, idle omitted) -> RSP-wait-only ms per layer (last = 'tail')."""
    rows = re.findall(r'T64BENCH,BL,(\d+),(\d+):\d+:\d+', telemetry_text)
    ms = lambda t: (int(t) << 8) / tokens / HZ * 1e3
    return {(int(i) if n < len(rows) - 1 else 'tail'): ms(w) for n, (i, w) in enumerate(rows)}


def cpu_only_per_layer(layer_spans_ms: dict, layer_csv: dict, wait_only_ms: dict) -> dict:
    """Observed CPU-only (neither PI nor RSP-wait) ms per layer = span (first RSP command of the layer to the first of the next)
    - RSP-wait-only - PI busy. Spans are token-127 stamps; the bins are 128-token means, so single-layer values carry that jitter."""
    return {k: layer_spans_ms[k] - wait_only_ms[k] - layer_csv[k]['pi_busy_ms'] for k in layer_spans_ms}
