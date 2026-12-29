"""Freeze the known dense choice before admitting the observed expert stream."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys,json
from token_v6 import Token,Symbols,LINK,hv,v,hz,cpu,tiled,Access,placement
from ring_v6 import wave
from joint_precision_v8 import actions_from


class Replay(Token):
    def __init__(self,timed,lane,link):
        super().__init__(timed,lane,link)
        self.layers=v.descriptors(timed)
        slots,start=placement.load(lane/'placement.json',description=self.doc)
        self.fixed=[]
        for i,pin in enumerate(self.phase['resident_expert']['pin']):
            counts=Counter(e for r in self.routes if r['phase']==1 and r['layer']==i for e in r['ids'])
            ranked=sorted(counts,key=lambda e:(-counts[e],e))[:start[i+1]-start[i]]
            assert pin==sum(1<<e for e in ranked)
            self.fixed.append(dict(zip(ranked,slots[start[i]:start[i+1]],strict=True)))
        data=json.loads((timed/'fixed-slots/JOINT-RING-SCORE.json').read_text())
        self.score=next(iter(data['rolling']['captures'].values()))['result']['phases'][2]
        self.price=next(iter(data['baseline']['captures'].values()))['result']['phases'][1]['ring']
        self.fixed_grants=tuple(('cart',base-4,base+n+4) for base,n in slots)
        self.resident=(lane/'horizon_expert.inc').read_text()
        self.bypass=(lane/'ring_pi_cut.inc').read_text()

    def rolling(self,i,requests):
        w=wave(self.layers[i],requests,ram=self.layout[0])
        price=self.price
        rate=(price['wait']-price['posted']*w.ring.poll)/price['bytes']
        setup=round(price['publish']/price['posted'])
        ring=replace(w.ring,split_pi=True,setup=round(price['setup']/price['sessions']),
                     shutdown=round(price['close']/price['sessions']))
        eligible=frozenset(b.id for a,b in zip(requests,requests[1:])
                           if (a.band.role=='down')==(b.band.role=='down'))
        reqs=tuple(replace(t,sd=replace(t.sd,value=round(t.band.sd_bytes*rate),
                       evidence_class='model',source='single-credit prompt wait per byte')) for t in w.requests)
        return replace(w,requests=reqs,eligible=eligible,ring=ring,
                       setup={k:replace(q,value=setup) for k,q in w.setup.items()},
                       grants={**w.grants,'rdram':v.grant(self.layout)})

    def experts(self,i):
        # No decisions may change the frozen QKVO/head plan or the prompt slot map.
        ids=self.route[i]['ids']
        batches=list(v.batches(self.layers[i][2]))
        assert len(set(ids))==len(ids)==self.doc['top_k'] and sorted(ids)==[e for e,_ in batches]
        d=self.d*4
        ffn=self.doc['expert_layers'][i]
        hidden=4*ffn['roles']['down']['cols']
        gate=self.out['q']
        up=gate+hidden
        ranks=up+hidden
        results=ranks+len(ids)*4
        prob=results+len(ids)*d
        assert prob+len(ids)*4<=self.nm['tile'][1]
        finish=f'mix{i}'
        stages=[]
        for n,(e,requests) in enumerate(batches):
            rank=ids.index(e)
            dest=results+rank*d
            output=dict(gate=gate,up=up,down=dest)
            live=hz.Hold(f'L{i}.rank{rank}',dest,dest+d,(finish,))
            trace=tiled(self.nm,self.shapes,output)
            activate=(('R',gate,hidden),('R',up,hidden),('W',up,hidden))
            if e in self.fixed[i]:
                slot=self.fixed[i][e]
                gu,down=hv.expert_waves(self.layers,self.doc,slot,v.grant(self.layout),i,e,
                                        ack=hv.receipt(self.doc,requests,slot))
                key=f'L{i}.E{e}'
                stages.append(self.stage(gu,trace,publish=(hz.Hold(key,gate,ranks,(key+'.activate',)),),
                    after=(cpu('drain.'+key),cpu(key+'.activate',activate,(key,),
                            (hz.Hold(key+'.swiglu',up,ranks,(key+'.down',)),)))))
                stages.append(self.stage(down,trace,finish=((key+'.swiglu',key+'.down',
                             down.requests[-1].consumers[0]),),publish=(live,),after=(cpu('drain.down.'+key),)))
            else:
                v.desc.expert_packets(self.doc,requests)
                w=self.rolling(i,requests)
                keep=n+1<len(batches) and batches[n+1][0] not in self.fixed[i]
                def ring_trace(w,p,d,trace=trace,activate=activate):
                    # The adapter switches owners only after final gate/up USE.
                    # Place activation accesses on that boundary, without extra
                    # transfer overlap or an invented exclusive service time.
                    first=next(k for k,t in enumerate(p.transfers) if t.band.role=='down')
                    a=p.transfers[first-1]
                    end=p.witness[a.events['ram_release']].end
                    b=p.transfers[first]
                    assert p.witness[b.events['sd_ready']].start>=end
                    yield from trace(w,p,d)
                    for op,addr,size in activate:
                        yield Access(end-1,end,op,addr,size)
                stages.append(self.stage(w,ring_trace,continue_after=keep,publish=(live,),
                                         exclusions=self.fixed_grants))
        ops=[('R',prob,len(ids)*4),('R',self.res,d)]
        ops.extend(('R',results+j*d,d) for j in range(len(ids)))
        ops.append(('W',self.res,d))
        mix=cpu(finish,ops,[f'L{i}.rank{r}' for r in range(len(ids))])
        stages[-1]=replace(stages[-1],after=stages[-1].after+(mix,))
        return stages

    def compose(self):
        for s in self.matrices_and_head():
            yield s
            b=s.wave.requests[0].band
            if b.role=='o':
                yield from self.experts(b.layer)

    def record(self,steps,result):
        assert not result.state.pending and not result.state.session
        picked=json.loads((self.lane/'token_waves.json').read_text())
        selected=iter(picked['waves'])
        index=[]
        totals=Counter()
        clock=0
        modes=Counter()
        for step,(w,p,d) in zip(steps,result.waves,strict=True):
            b=w.requests[0].band
            role=b.role
            expert=role in ('gate','down')
            kind='rolling' if w.ring else 'resident' if expert else role
            group=self.doc['expert_layers'][b.layer]['group'].lower() if expert else ''
            if step.fixed_home:
                kind='native'
            elif w.ring:
                shape='jg_roll_'+group
                matches=[arm for arm in ('control','early')
                         if actions_from(self.bypass,shape+'_'+arm)==list(map(tuple,d['actions']))]
                modes[group,tuple(matches)]+=1
            elif expert:
                shape='jg_'+('gate' if role=='gate' else 'down_'+group)+'_resident'
                matches=[arm for arm in ('serial','early')
                         if actions_from(self.resident,shape+'_'+arm)==list(map(tuple,d['actions']))]
                modes[shape,tuple(matches)]+=1
            else:
                compiled=next(selected)
                assert compiled['actions']==list(map(list,d['actions'])) and compiled['role']==role
            totals[kind]+=p.traffic.pi_bytes
            addresses={r.id:r.address for r in p.reservations}
            packets=[]
            for t in p.transfers:
                k=t.events
                times={event:[p.witness[k[event]].start+clock,p.witness[k[event]].end+clock]
                       for event in ('sd_issue','sd_ready','pi_issue','pi_join','ram_ready','ram_release')
                       if k.get(event) in p.witness}
                u=p.witness[t.consumers[0]]
                times['use']=[clock+u.start,clock+u.end]
                packets.append(dict(lba=t.band.lba,source=addresses[t.cart],ram=addresses[t.ram],
                                    bytes=t.band.pi_bytes,valid=t.band.valid_bytes,role=t.band.role,
                                    row=t.band.row,times=times))
            start=clock
            clock+=p.result.makespan
            index.append(dict(kind=kind,layer=b.layer if role!='head' else -1,
                              expert=b.expert if expert else None,
                              rank=self.route[b.layer]['ids'].index(b.expert) if expert else None,
                              start=start,end=clock,packets=packets,actions=d['actions'],
                              holds=[vars(x) for x in step.publish],after=[]))
            for f in step.after:
                index[-1]['after'].append([f.name,clock,clock+f.duration])
                clock+=f.duration
        assert clock==result.state.elapsed and next(selected,None) is None
        assert sum(totals.values())-totals['native']==self.score['direct_bytes']
        print('packed',clock,sum(totals.values()),totals,modes,flush=True)
        return dict(layout=result.state.layout,waves=index,totals=totals,audit=result.audit)

def run(t):
    stages=tuple(t.compose())
    print('admitted',len(stages),flush=True)
    issues=(True,)*len(stages)
    result=hz.select_horizon(stages,orders=(issues,),limit=1,continuous=True)
    doc=t.record(stages,result)
    hv.put(t.lane/'token_packed.json',json.dumps(doc,separators=(',',':')))

if __name__=='__main__':
    run(Replay(Path(sys.argv[1]),Path(sys.argv[2]),Symbols(sys.argv[3] if len(sys.argv)>3 else LINK)))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
