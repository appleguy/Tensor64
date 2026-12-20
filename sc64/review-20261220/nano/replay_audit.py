#!/usr/bin/env python3
"""Independent fixed-order replay and fixed-start slack audit; offline only."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214')
PATHS = {
    'primary': ROOT/'unified-planner-20261217/kernel-args-20261219/sched-k32x3keep0-r51.5-console19-m32.json',
    'secondary': ROOT/'opus-peer-20261218/sched-k32x3keep0-r51.5-measured-m32.json',
}
HERE = Path(__file__).resolve().parent


def merge(iv):
    out=[]
    for a,b in sorted((a,b) for a,b in iv if b>a):
        if out and a<=out[-1][1]: out[-1][1]=max(out[-1][1],b)
        else: out.append([a,b])
    return out


def overlap(iv,a,b):
    return sum(max(0,min(y,b)-max(x,a)) for x,y in iv)


def longest(iv,a,b):
    return max((y-x for x,y in iv if x<b and y>a),default=0) # clipped below


def clipped_longest(iv,a,b):
    return max((min(y,b)-max(x,a) for x,y in iv if x<b and y>a),default=0)


def prepare(path):
    d=json.loads(path.read_text()); ns=d['nodes']; by={n['i']:n for n in ns}; issue=d['issue_us']
    # The supplied node order is topological; verify rather than assume it.
    assert all(p<n['i'] for n in ns for p,_ in n['pred'])
    succ=defaultdict(list)
    for n in ns:
        for p,lag in n['pred']: succ[p].append((n,lag))
    resources=defaultdict(list)
    for n in ns:
        a=n['planned_us']; b=a+n['dur_us']; k=n['kind']
        if k in ('rsp','pair'): resources['RSP'].append((a,b,n['id']))
        elif k=='load':
            resources['PI'].append((a,b,n['id'])); resources['CPU'].append((a,a+issue,n['id']))
        elif k=='cpu': resources['CPU'].append((a,b,n['id']))
        elif k=='sd':
            resources['CPU'].append((a,b,n['id'])); resources['PI'].append((a,b,n['id']))
    for u in resources: resources[u]=merge([(a,b) for a,b,_ in resources[u]])
    return d,ns,by,succ,resources,issue


def replay(d,ns,issue,override=None):
    override=override or {}
    dur={n['i']:(override.get(n['id'],n['dur_us']) if isinstance(n['id'],str) else n['dur_us']) for n in ns}
    start={}
    for n in ns:
        s=0
        for p,lag in n['pred']:
            if lag=='dur': need=start[p]+dur[p]
            elif lag=='issue': need=start[p]+issue
            else: need=start[p]+lag
            s=max(s,need)
        start[n['i']]=s
    return start,dur


def planned_checks(d,ns,by,issue,override=None):
    override=override or {}
    dur={n['i']:(override.get(n['id'],n['dur_us']) if isinstance(n['id'],str) else n['dur_us']) for n in ns}
    bad=[]
    for n in ns:
        for p,lag in n['pred']:
            q=by[p]
            need=q['planned_us']+(dur[p] if lag=='dur' else issue if lag=='issue' else lag)
            if n['planned_us']<need: bad.append((n['id'],q['id'],lag,n['planned_us'],need))
    # Same-resource overlaps at planned starts with substituted durations.
    overlaps=[]
    for u in ('CPU','RSP','PI'):
        iv=[]
        for n in ns:
            a=n['planned_us']; k=n['kind']
            if u not in n['units']: continue
            b=a+(issue if k=='load' and u=='CPU' else dur[n['i']])
            iv.append((a,b,n['id']))
        iv.sort(key=lambda x:(x[0],x[1],str(x[2])))
        for x,y in zip(iv,iv[1:]):
            if x[1]>y[0]: overlaps.append((u,x,y))
    return bad,overlaps


def fixed_start_limits(d,ns,by,succ,resources,issue):
    rows=[]
    for n in ns:
        if n['kind'] not in ('cpu','sd'): continue
        a=n['planned_us']; old=n['dur_us']; limits=[]
        # A successor with a dur lag limits this node's end. issue lag does not
        # depend on this node's duration, but is still listed for diagnosis.
        for q,lag in succ[n['i']]:
            if lag=='dur': limits.append((q['planned_us']-a,'dep:'+str(q['id'])))
        # No later interval on any resource occupied by this node may start
        # before the enlarged node ends.
        for u in n['units']:
            later=[x for x in resources[u] if x[0]>=a+old]
            if later: limits.append((min(later)[0]-a,'next:'+u))
        maxdur=min((x[0] for x in limits),default=10**9)
        rows.append(dict(node=n['id'],start_us=a,old_dur_us=old,max_dur_us=maxdur,
                         slack_us=maxdur-old,limit=min(limits) if limits else ('','')))
    return rows


def window_rows(ns,by,resources):
    rows=[]
    names=['embed','ngram.keys','ngram.sd','ngram.filter','ngram.gate']
    names += [f'{c}{v}.select' for v in range(1,4) for c in 'ABCDE']
    names += ['join','sample']
    for name in names:
        n=by[next(i for i,x in by.items() if x['id']==name)]
        a=n['planned_us']; b=a+n['dur_us']; dur=n['dur_us']
        rsp=overlap(resources['RSP'],a,b); pi=overlap(resources['PI'],a,b)
        both=[]
        for x,y in resources['RSP']:
            for p,q in resources['PI']:
                if max(x,p)<min(y,q): both.append((max(x,p),min(y,q)))
        both=merge(both); either=merge(resources['RSP']+resources['PI'])
        rows.append(dict(node=name,start_us=a,end_us=b,dur_us=dur,
                         rsp_busy_us=rsp,pi_busy_us=pi,both_busy_us=overlap(both,a,b),
                         either_busy_us=overlap(either,a,b),neither_busy_us=dur-overlap(either,a,b),
                         max_rsp_run_us=clipped_longest(resources['RSP'],a,b),
                         max_pi_run_us=clipped_longest(resources['PI'],a,b),
                         max_both_run_us=clipped_longest(both,a,b),
                         max_either_run_us=clipped_longest(either,a,b)))
    return rows


def main():
    allrows={}
    for label,path in PATHS.items():
        d,ns,by,succ,resources,issue=prepare(path)
        base_start,base_dur=replay(d,ns,issue)
        base_end=base_start[ns[-1]['i']]
        planned_end=by[ns[-1]['i']]['planned_us']
        bad,ovs=planned_checks(d,ns,by,issue)
        print('\n',label,'planned_end',planned_end,'replay_end',base_end,'delta',base_end-planned_end,
              'planned_pred_violations',len(bad),'planned_resource_overlaps',len(ovs))
        # Fixed-start limits are a necessary condition for keeping every other
        # planned start unchanged; they are not a proof of feasible overlap.
        limits=fixed_start_limits(d,ns,by,succ,resources,issue)
        windows=window_rows(ns,by,resources)
        byname={r['node']:r for r in windows}
        for r in limits:
            r.update({k:byname[r['node']][k] for k in ('rsp_busy_us','pi_busy_us','both_busy_us','either_busy_us','neither_busy_us','max_rsp_run_us','max_pi_run_us','max_both_run_us','max_either_run_us')})
        allrows[label]=limits
        fields=list(limits[0])
        with (HERE/f'{label}-slack-windows.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(limits)
        for r in limits:
            print(r['node'],'old',r['old_dur_us'],'max_fixed',r['max_dur_us'],'slack',r['slack_us'],
                  'RSP/PI/both/either',r['rsp_busy_us'],r['pi_busy_us'],r['both_busy_us'],r['either_busy_us'],
                  'max_runs',r['max_rsp_run_us'],r['max_pi_run_us'],r['max_both_run_us'],r['max_either_run_us'],
                  'limit',r['limit'])
        scenarios={
            'baseline':{},
            'cpu_x2':{n['id']:2*n['dur_us'] for n in ns if n['kind']=='cpu'},
            'select_600us':{n['id']:600 for n in ns if isinstance(n['id'],str) and n['id'].endswith('.select')},
            'select_1000us':{n['id']:1000 for n in ns if isinstance(n['id'],str) and n['id'].endswith('.select')},
            'join_3000us':{'join':3000},
        }
        for name,override in scenarios.items():
            st,du=replay(d,ns,issue,override)
            pb,po=planned_checks(d,ns,by,issue,override)
            print('scenario',name,'replay_end',st[ns[-1]['i']],'delta_us',st[ns[-1]['i']]-base_end,
                  'planned_start_dep_violations',len(pb),'planned_resource_overlaps',len(po))
            if name!='baseline':
                shifted=[(n['id'],st[n['i']]-n['planned_us']) for n in ns if st[n['i']]!=n['planned_us']]
                print('  shifted_nodes',len(shifted),'first',shifted[:5])
    return allrows

if __name__=='__main__': main()
