"""Re-evaluate G3 Tick against plain-ROM elapsed, with the token-127 CPU-op stamps.

Run with PYTHONPATH=. python3 codesign/tick_e2e/b7bk818/r10_cpu_op_eval.py 255
All four KV positions are replayed identically. The first three targets are the
plain-ROM 16-token-bin means; kv255 is the plain-ROM token-127 total_ticks.
"""
import json
import sys

from codesign.tick_e2e.compare_pi_timeline import replay_phases
from codesign.tick_e2e.cpu_event_pricing import stall_ms_by_window

PHYSICAL_ELAPSED_MS = {135.5: 776.7, 191.5: 777.1, 247.5: 801.6, 255.0: 810.5649706666667}
MEASURED_CPU_STALL_MS = 270.5


def evaluate(kv, profile):
    _, state = replay_phases(False, kv, poll_mode='both', observed_pi_busy_ms=715.77,
                             group_profile=profile, cpu_events=True, cpu_op_stamps=True)
    token_windows = stall_ms_by_window(state['spans'], state['graph'].events)
    idle = state['cadence_ms'] - sum(row['cpu_busy_ms'] for row in token_windows.values())
    physical = PHYSICAL_ELAPSED_MS[kv]
    residual = physical - state['cadence_ms']
    return {
        'kv': kv, 'profile': profile, 'physical_elapsed_ms': round(physical, 3),
        'modeled_elapsed_ms': round(state['cadence_ms'], 3),
        'residual_ms': round(residual, 3), 'residual_pct': round(100 * residual / physical, 3),
        'modeled_idle_ms': round(idle, 3), 'measured_idle_ms': MEASURED_CPU_STALL_MS,
        'idle_delta_ms': round(idle - MEASURED_CPU_STALL_MS, 3),
    }


if __name__ == '__main__':
    kv = float(sys.argv[1])
    if kv not in PHYSICAL_ELAPSED_MS:
        raise SystemExit('kv must be one of: ' + ', '.join(map(str, PHYSICAL_ELAPSED_MS)))
    for profile in ('lower', 'upper'):
        print(json.dumps(evaluate(kv, profile), sort_keys=True), flush=True)
