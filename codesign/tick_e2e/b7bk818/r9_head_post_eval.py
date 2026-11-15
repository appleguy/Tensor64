import sys
from codesign.tick_e2e.compare_pi_timeline import replay_phases
from codesign.tick_e2e.cpu_event_pricing import stall_ms_by_window
PHYS={135.5:776.7,191.5:777.1,247.5:801.6}
kv=float(sys.argv[1])
for prof in ('lower','upper'):
    _,x=replay_phases(False,kv,poll_mode='both',observed_pi_busy_ms=715.77,group_profile=prof,cpu_events=True,head_post=True)
    st=stall_ms_by_window(x['spans'],x['graph'].events)
    idle=x['cadence_ms']-sum(v['cpu_busy_ms'] for v in st.values())
    r=PHYS.get(kv,875.2)-x['cadence_ms']
    print(kv,prof,round(x['cadence_ms'],2),'resid',round(r,2),round(100*r/PHYS.get(kv,875.2),2),'idle',round(idle,1),flush=True)
