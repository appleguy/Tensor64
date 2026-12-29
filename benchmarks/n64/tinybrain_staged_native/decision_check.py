"""Reconcile actions, ordered transfer keys, controller terms and a checked incumbent."""
from pathlib import Path
import sys,json
from collections import Counter
from codesign.tick_e2e.joint_precision import choose


def check_export(lane,name,*,all_offsets=False):
    read=lambda n:json.loads((lane/(n+'.json')).read_text())
    export,waves,plan=read(name),read(name+'_waves'),read(name+'_plan')
    assert export['memory']==waves['memory']==plan['memory']
    assert export['layout']==waves['layout']
    layout=waves['layout']
    count=export['memory']['landing_count']
    assert len(layout)==count and count in (1,2)
    primary=tuple(layout[0])
    audit=waves['audit']
    assert not audit['truncated']
    rows=audit['rows']
    assert rows[audit['index']]['windows']==layout
    if audit['status']=='OPTIMAL':
        assert rows[audit['index']]['delta']==min(r['delta'] for r in rows)
    elif audit['status']=='FEASIBLE':
        assert rows[audit['index']]['delta']<=0
    else:
        assert audit['status']=='UNKNOWN' and audit['index']==0
    # Reconstruct the legal positions independently of the allocator.
    layouts={(primary,)}
    if count==2:
        assert layout[1]==plan['homes']['hp_second']
        start,end=plan['homes']['jp_landing_arena']
        size=primary[1]-primary[0]
        assert size>0 and start%64==0
        offsets=range(0,end-start-size+1,64) if all_offsets else (0,0x700)
        assert all(start+x+size<=end for x in offsets)
        layouts={(primary,(start+x,start+x+size)) for x in offsets}
    modes=(True,False) if count==2 else (False,)
    expected={(windows,(mode,)*len(waves['waves'])) for windows in layouts for mode in modes}
    observed={(tuple(map(tuple,r['windows'])),tuple(r['issues'])) for r in rows}
    assert observed==expected and len(rows)==len(expected)
    print(name, 'dense candidates',len(rows),audit['status'],plan['candidate'])
    return export,waves,plan,layouts


def check(lane,name,*,all_offsets=False):
    read=lambda n:json.loads((lane/(n+'.json')).read_text())
    export,waves,plan,layouts=check_export(lane,name,all_offsets=all_offsets)
    base=read('token_complete')
    doc=read(name+'_full')
    audit=doc['audit']
    rows=audit['rows']
    costs=audit['prices']
    assert audit['status']=='OPTIMAL' and not audit['truncated']
    alternatives={(tuple(map(tuple,r['windows'])),tuple(r['issues'])) for r in rows}
    profiles={issues for _,issues in alternatives}
    assert len(profiles)==len(export['layout'])
    assert alternatives=={(layout,profile) for layout in layouts for profile in profiles}
    assert len(alternatives)==len(rows)
    assert rows[0]['issues']==base['audit']['rows'][0]['issues']
    if name=='decision':
        for k in ('metrics','wall','windows'):
            assert rows[0][k]==base['audit']['rows'][0][k],k
    columns=[dict(r) for r in rows]
    incumbent,status=choose(columns,costs,0.)
    assert status=='UNKNOWN' and incumbent==0
    assert [r['delta'] for r in columns]==[r['delta'] for r in rows]
    best=rows[audit['index']]
    assert best['delta']==min(r['delta'] for r in rows)
    dense=iter(waves['waves'])
    counts=Counter()
    sizes=Counter()
    times=Counter()
    early=Counter()
    loads=visits=0
    for ref,w in zip(base['waves'],doc['summary'],strict=True):
        kind=ref['kind']
        bucket=kind if kind in ('native','resident','rolling','head') else 'attention'
        assert w['after']==sum(stop-start for _,start,stop in ref['after'])
        times[bucket]+=w['wall']
        times['fence']+=w['after']
        loads+=sum(v['load'] for v in w['visits'])
        visits+=len(w['visits'])
        if kind=='native':
            expected=ref['actions']
        elif kind in ('resident','rolling'):
            k='bypass' if kind=='rolling' else w['role']
            expected=export['layers'][ref['layer']][k]['selected']
        else:
            matrix=next(dense)
            assert matrix['layer']==ref['layer'] and matrix['role']==w['role']
            expected=matrix['actions']
        assert expected==w['actions'],(name,kind,ref['layer'])
        order={(i,op):n for n,(i,op,_,_) in enumerate(expected)}
        slots=[slot for _,op,_,slot in expected if op=='PI_ISSUE']
        for i,(r,packet) in enumerate(zip(ref['packets'],w['packets'],strict=True)):
            lba,src,ram,n,valid,row=packet
            assert [lba,src,n,valid,row]==[r[key] for key in ('lba','source','bytes','valid','row')]
            if kind!='native':
                lo,hi=best['windows'][slots[i]]
                assert ram==lo and ram+n<=hi
            counts[bucket]+=1
            sizes[bucket]+=n
            if i and order[i,'PI_ISSUE']<order[i-1,'USE']:
                early[bucket]+=1
    assert next(dense,None) is None and sum(times.values())==best['wall']
    assert len(doc['summary'])==153 and sum(counts.values())==2086 and sum(sizes.values())==68578816
    print(name,doc['seconds'],audit['status'],'timeout',status,incumbent,'export matches best',export['layout']==best['windows'])
    print(counts,sizes,times,early,'visits/loads',visits,loads)
    for x in sorted(rows,key=lambda x:x['delta']):
        diff={k:(x['metrics'].get(k,0)-rows[0]['metrics'].get(k,0))*v for k,v in costs.items() if k!='wall'}
        assert x['delta']==x['wall']-rows[0]['wall']+sum(diff.values())
        print(x['label'],sum(x['issues']),x['wall'],x['delta'],diff)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane',type=Path)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--all-offsets',action='store_true')
    parser.add_argument('--export-only',action='store_true')
    args=parser.parse_args()
    for name in args.names:
        (check_export if args.export_only else check)(args.lane,name,all_offsets=args.all_offsets)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
