"""Reconcile actions, ordered transfer keys, controller terms and a checked incumbent."""
from pathlib import Path
import json
from collections import Counter
from decision_evidence import winner, verify_selection, check_dense, check_observed, challenge, measured


def check_export(lane,name,*,all_offsets=True,description=None,offsets=None):
    read=lambda n:json.loads((lane/(n+'.json')).read_text())
    export,waves,plan=read(name),read(name+'_waves'),read(name+'_plan')
    assert export['memory']==waves['memory']==plan['memory']
    assert export['layout']==waves['layout']
    layout=waves['layout']
    count=export['memory']['landing_count']
    assert len(layout)==count and count in (1,2)
    primary=tuple(layout[0])
    audit=waves['audit']
    rows=audit['rows']
    chosen=winner(audit)
    verify_selection(layout,chosen,waves['waves'])
    for w in waves['waves']:
        field='actions' if w['role']=='head' else w['role']+'_actions'
        if plan[field]!=w['actions']:
            raise ValueError(f"guest {field} differs from selected program")
    if plan['candidate']!=chosen['label']:
        raise ValueError("plan names a different selected row")
    if plan['image']!=export['image']:
        raise ValueError("guest and export refer to different images")
    if description is not None:
        check_dense(description,export,waves['waves'])
    # Reconstruct the legal positions independently of the allocator.
    layouts={(primary,)}
    if count==2:
        assert layout[1]==plan['homes']['hp_second']
        start,end=plan['homes']['jp_landing_arena']
        size=primary[1]-primary[0]
        assert size>0 and start%64==0
        if offsets is None:
            offsets=range(0,end-start-size+1,64) if all_offsets else (0,0x700)
        if any(x<0 or x%64 or start+x+size>end for x in offsets):
            raise ValueError("offset outside legal landing domain")
        layouts={(primary,(start+x,start+x+size)) for x in offsets}
    modes=(True,False) if count==2 else (False,)
    expected={(windows,(mode,)*len(waves['waves'])) for windows in layouts for mode in modes}
    observed={(tuple(map(tuple,r['windows'])),tuple(r['issues'])) for r in rows}
    if observed!=expected or len(rows)!=len(expected):
        raise ValueError(f"expected {len(expected)} legal choices, found {len(rows)} rows")
    print(name, 'dense candidates',len(rows),audit['status'],plan['candidate'])
    return export,waves,plan,layouts


def check(lane,name,*,all_offsets=True,description=None,offsets=None):
    from codesign.tick_e2e.joint_precision import choose
    read=lambda n:json.loads((lane/(n+'.json')).read_text())
    export,waves,plan,layouts=check_export(lane,name,all_offsets=all_offsets,
                                          description=description,offsets=offsets)
    base=read('token_complete')
    doc=read(name+'_full')
    audit=doc['audit']
    rows=audit['rows']
    costs=audit['prices']
    assert audit['status']=='OPTIMAL' and not audit['truncated']
    alternatives={(tuple(map(tuple,r['windows'])),tuple(r['issues'])) for r in rows}
    dense_kinds={w['role'] for w in waves['waves']}
    profiles={tuple(enabled if w['kind'] in dense_kinds else fixed
                    for w,fixed in zip(base['waves'],base['audit']['rows'][0]['issues'],strict=True))
              for enabled in ((True,False) if len(export['layout'])==2 else (False,))}
    assert alternatives=={(layout,profile) for layout in layouts for profile in profiles}
    assert len(alternatives)==len(rows)
    assert rows[0]['issues']==base['audit']['rows'][0]['issues']
    if name=='decision':
        for k in ('metrics','wall','windows'):
            assert rows[0][k]==base['audit']['rows'][0][k],k
    columns=[dict(r) for r in rows]
    timing=audit.get('timing',{})
    incumbent,status=choose(columns,costs,0.,**timing)
    assert status=='UNKNOWN' and incumbent==timing.get('incumbent',0)
    assert [r['delta'] for r in columns]==[r['delta'] for r in rows]
    best=winner(audit)
    if bool(timing)!=('timing' in waves['audit']):
        raise ValueError("inconsistent selection policy")
    if timing:
        reference=rows[timing['incumbent']]
        dense_policy=waves['audit']['timing']
        prior=waves['audit']['rows'][dense_policy['incumbent']]
        if (reference['windows']!=prior['windows'] or timing['margin_ticks']!=dense_policy['margin_ticks']
                or [x for w,x in zip(base['waves'],reference['issues'],strict=True)
                    if w['kind'] in dense_kinds]!=prior['issues']):
            raise ValueError("inconsistent timing reference")
    # A full replay may expose hindsight regret. Never feed its future expert
    # observations into deployment. This check specifically claims agreement.
    if export['layout']!=best['windows']:
        raise ValueError("deployed layout differs from whole-decision replay winner")
    deployed=waves['audit']['rows'][waves['audit']['index']]
    if [flag for w,flag in zip(base['waves'],best['issues'],strict=True)
            if w['kind'] in dense_kinds]!=deployed['issues']:
        raise ValueError("deployed issue order differs from whole-decision replay winner")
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
    assert sum(counts.values())==sum(len(w['packets']) for w in base['waves'])
    assert sum(sizes.values())==sum(base['totals'].values())
    print(name,doc['seconds'],audit['status'],'timeout',status,incumbent,'export matches whole-decision winner')
    print(counts,sizes,times,early,'visits/loads',visits,loads)
    for x in sorted(rows,key=lambda x:x['delta']):
        diff={k:(x['metrics'].get(k,0)-rows[0]['metrics'].get(k,0))*v for k,v in costs.items() if k!='wall'}
        assert x['delta']==x['wall']-rows[0]['wall']+sum(diff.values())
        print(x['label'],sum(x['issues']),x['wall'],x['delta'],diff)
    return export,waves,plan,layouts


def reselect(export,waves,binding):
    """Rescore the archived pre-route rows without changing the historical export."""
    from codesign.tick_e2e.joint_horizon import select_rows
    ref=json.loads(binding.read_text())['incumbent']
    if ref['image']!=export['image']:
        raise ValueError("timing reference belongs to another image")
    original=waves['audit']
    timing=dict(ref,issues=[ref['early']]*len(waves['waves']))
    audit=select_rows([dict(r) for r in original['rows']],original['prices'],1.,timing=timing)
    selected=winner(audit)
    prior=audit['rows'][audit['timing']['incumbent']]
    best=min(r['wall'] for r in audit['rows'])
    print('Timing replay',audit['status'],selected['label'],
          'best available gain',prior['wall']-best,'ticks',
          'required to exceed',ref['margin_ticks'],'ticks')
    return audit


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane',type=Path)
    parser.add_argument('names',nargs='+')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--all-offsets',action='store_true',default=True)
    mode.add_argument('--legacy-offsets',dest='all_offsets',action='store_false',
                      help='check the historical two-offset experiment')
    mode.add_argument('--offsets',type=lambda s:tuple(int(x,0) for x in s.split(',')),
                      help='check a restricted comma-separated domain, e.g. a relink replay')
    parser.add_argument('--export-only',action='store_true')
    parser.add_argument('--description',type=Path,help='independently reconstruct dense packet demand')
    parser.add_argument('--timed',type=Path,help='check routed and native packets in full replay')
    parser.add_argument('--binding',type=Path,help='input paths, cartridge grants and prior deployment')
    parser.add_argument('--reselect',action='store_true',
                        help='also rescore dense rows under the current incumbent policy')
    parser.add_argument('--challenge',help='compare to an all-offsets export in the same directory')
    parser.add_argument('--measured',type=Path,help='compare to the shared paired offset score')
    args=parser.parse_args()
    if args.binding and not (args.timed or args.reselect):
        parser.error('--binding requires --timed or --reselect')
    if args.timed and (args.export_only or not args.description):
        parser.error('--timed requires a full replay and --description')
    if args.measured and not args.description:
        parser.error('--measured requires --description')
    model=json.loads(args.description.read_text()) if args.description else None
    def verify(name):
        export,waves,plan,_=(check_export if args.export_only else check)(
            args.lane,name,all_offsets=args.all_offsets,description=model,offsets=args.offsets)
        if args.timed:
            from token_inputs import TokenInputs, DEFAULT_BINDING
            inp=TokenInputs.deployed(args.timed,args.lane,description=model,
                                     binding=args.binding or DEFAULT_BINDING,
                                     landing_count=len(export['layout']))
            base=json.loads((args.lane/'token_complete.json').read_text())
            check_observed(inp,base,export)
        if args.reselect:
            from token_inputs import DEFAULT_BINDING
            reselect(export,waves,args.binding or DEFAULT_BINDING)
        if args.challenge:
            _,wide,_,_=check_export(args.lane,args.challenge,all_offsets=True,description=model)
            challenge(waves,wide)
        if args.measured:
            measured(waves,plan,json.loads(args.measured.read_text()),model)

    for name in args.names:
        try:
            verify(name)
        except ValueError as error:
            parser.exit(1,f'{name}: {error}\n')
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
