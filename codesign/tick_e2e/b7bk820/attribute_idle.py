"""Per-window attribution of modeled CPU idle vs measured explicit waits (token 127), all 4 KV, both profiles.
Run: PYTHONPATH=. python3 codesign/tick_e2e/b7bk820/attribute_idle.py > codesign/tick_e2e/b7bk820/idle_by_window.csv"""
import csv, sys
from codesign.tick_e2e.compare_pi_timeline import replay_phases
from codesign.tick_e2e.cpu_event_pricing import stall_ms_by_window, measured_stall_ms, load_layers
from codesign.tick_e2e.b7bk818.r10_cpu_op_eval import PHYSICAL_ELAPSED_MS

meas, lay = measured_stall_ms(), load_layers()
w = csv.writer(sys.stdout)
w.writerow(['kv', 'profile', 'window', 'trace_wall_ms', 'trace_cmd_ms', 'trace_uncovered_ms', 'measured_wait_ms',
            'model_wall_ms', 'model_cpu_busy_ms', 'model_idle_ms', 'idle_minus_wait_ms'])
for kv in PHYSICAL_ELAPSED_MS:
    for prof in ('lower', 'upper'):
        _, st = replay_phases(False, kv, poll_mode='both', observed_pi_busy_ms=715.77, group_profile=prof,
                              cpu_events=True, cpu_op_stamps=True)
        mw = stall_ms_by_window(st['spans'], st['graph'].events)
        tot = [0, 0, 0]
        for name in lay:
            r = mw.get(name)
            if r is None: continue
            w.writerow([kv, prof, name, round(lay[name]['wall_ms'], 3), round(lay[name]['cmd_ms'], 3), round(lay[name]['uncovered_ms'], 3),
                        round(meas[name], 3), round(r['wall_ms'], 3), round(r['cpu_busy_ms'], 3), round(r['idle_ms'], 3), round(r['idle_ms'] - meas[name], 3)])
            tot[0] += meas[name]; tot[1] += r['idle_ms']; tot[2] += r['wall_ms']
        w.writerow([kv, prof, 'SUM_windows', '', '', '', round(tot[0], 3), round(tot[2], 3), '', round(tot[1], 3), round(tot[1] - tot[0], 3)])
        w.writerow([kv, prof, 'cadence', '', '', '', '', round(st['cadence_ms'], 3)])
