"""Continuous warm decode on linked homes. Adapters supply geometry and conditional prices."""
import json,sys
from dataclasses import replace
from pathlib import Path
import horizon_v6 as hv
from horizon_v6 import pv,v,h,placement
from ring_pi_link import Symbols
from token_inputs import TokenInputs
from codesign.tick_e2e import joint_horizon as hz
from codesign.tick_e2e.joint_precision import Access,choose
from codesign.tick_e2e.horizon_verify import verify

LINK='joint-ring-pi-control-mac-20261229/build/tinybrain_joint_ring_pi_control.nm'

def cpu(name,ops=(),finish=(),publish=()):
    # Ordered unit markers only. They carry addresses but are not a CPU timing fit.
    trace=tuple(Access(i,i+1,*op) for i,op in enumerate(ops))
    return hz.Fence(name,max(1,len(trace)),trace,tuple(finish),tuple(publish))


def tiled(nm,shapes,output):
    """Scale and tile spans from the packed loader. Relative positions within USE are estimates."""
    def events(w,p,d):
        ram={r.id:r.address for r in p.reservations}
        count=0
        for t in p.transfers:
            b=t.band
            shape,=(x for x in shapes.values() if (x['valid'],x['backing'])==(b.valid_bytes,b.pi_bytes))
            addr=ram[t.ram]
            post=p.witness[t.id+('.arm' if w.ring else '.post')]
            pi=p.witness[t.events['pi_issue']]
            use=p.witness[t.consumers[0]]
            assert post.end<=pi.start and pi.end<=use.start
            yield Access(post.start,post.end,'flush',addr,b.pi_bytes)
            yield Access(pi.start,pi.end,'PI',addr,b.pi_bytes)
            n=shape['tiles']
            for i,(a,z) in enumerate(shape['cpu_reads']):
                left=use.start+(use.end-use.start)*i//n
                right=use.start+(use.end-use.start)*(i+1)//n
                first=i*shape['stride']
                assert first<a<z<=b.valid_bytes and left<right
                yield Access(left,right,'SP',addr+first,a-first)
                yield Access(right-1,right,'R',addr+a,z-a)
            rows=shape['rows']
            if b.role=='head':
                meta=w.model.bindings[t.consumers[0]]
                assert rows==meta['rows'] and output+4*(count+rows)<=nm['head_scores'][1]
                yield Access(use.end-2,use.end-1,'W',output+count*4,rows*4)
                count+=rows
                if meta['ordered_reduce']:
                    yield Access(use.end-1,use.end,'R',output,count*4)
                    count=0
            else:
                dest=output[b.role] if isinstance(output,dict) else output
                assert dest+4*(b.row+rows)<=nm['tile'][1]
                yield Access(use.end-1,use.end,'W',dest+b.row*4,rows*4)
        assert count==0
    return events


class Token:
    def __init__(self,timed,lane,link,*,inputs=None):
        self.timed,self.lane=timed,lane
        nm=self.nm=pv.link(link)
        self.inputs=inputs=inputs if inputs is not None else TokenInputs.deployed(timed,lane)
        self.doc=doc=inputs.description
        self.shapes=json.loads((timed/'fixed-slots/SCALE-INTERVALS.json').read_text())['packets']
        cfg=json.loads((lane/'precision_config.json').read_text())
        _,homes,self.program,self.spec,self.sample,_=pv.inputs(timed,nm,cfg,decision=inputs)
        self.layout=self.spec.layouts[0][1]
        for key in ('keys','values','scores','phase_cos','phase_sin','frequency','packed_gate_input'):
            lo,hi=nm[key]
            homes.append(h.Home(key,lo,hi-lo,(lo,)))
        self.homes=tuple(homes)
        self.routes=inputs.routes
        self.route=inputs.ranked()
        self.phase=inputs.phase
        self.matrices=v.desc.attention_catalog(doc,*inputs.attention_cart)
        self.prices=pv.resident_attention_prices(inputs.attention_phase,self.matrices,
                                                 pv.av.project_ticks(timed),self.sample[-1])
        d=doc['attention'][0]['q']['cols']
        a=doc['attention'][0]['k']
        self.d,self.kv=d,a['rows']*a['bands']
        self.res=nm['tile'][0]
        self.x=self.res+d*4
        q=self.x+d*4
        k=q+d*4
        self.out=dict(q=q,k=k,v=k+4*self.kv,o=q,attended=k+8*self.kv)
        self.out['head']=nm['head_scores'][0]
        assert len(self.route)==len(doc['attention']) and len({r['position'] for r in self.route.values()})==1

    def stage(self,w,trace,**kw):
        return hz.Stage(w,self.homes,(replace(self.program,uses=((),)*len(w.requests)),),
                        replace(self.spec,trace=trace),**kw)

    def attention(self,i):
        nm,d,kv,y=self.nm,self.d,self.kv,self.out
        pos=self.route[i]['position']
        dim=(nm['frequency'][1]-nm['frequency'][0])//2
        heads=kv//dim
        context=(nm['keys'][1]-nm['keys'][0])//(2*kv*len(self.doc['attention']))
        assert 0<=pos<context and kv==heads*dim
        ops=[('R',nm['frequency'][0],dim*2),('W',nm['phase_cos'][0],dim*2),
             ('W',nm['phase_sin'][0],dim*2)]
        for role,n in (('q',d),('k',kv)):
            ops.extend([('R',nm['phase_cos'][0],dim*2),('R',nm['phase_sin'][0],dim*2),
                        ('R',y[role],4*n),('W',y[role],4*n)])
        for j in range(heads):
            for role,name in [('k','keys'),('v','values')]:
                a=nm[name][0]+((i*heads+j)*context+pos)*dim*2
                assert a+dim*2<=nm[name][1]
                ops.extend([('R',y[role]+j*dim*4,dim*4),('W',a,dim*2)])
        for j in range(heads):
            scores=nm['scores'][0]
            ops.append(('R',y['q']+j*4*d//heads,4*d//heads))
            for name in ('keys','values'):
                a=nm[name][0]+(i*heads+j)*context*dim*2
                ops.append(('R',a,(pos+1)*dim*2))
                if name=='keys':
                    for group in range(d//kv):
                        score=scores+4*context*group
                        assert score+4*(pos+1)<=nm['scores'][1]
                        ops.extend([('W',score,(pos+1)*4),('R',score,(pos+1)*4)])
            ops.append(('W',y['attended']+j*4*d//heads,4*d//heads))
        return cpu(f'attend{i}',ops,[f'{r}{i}' for r in 'qkv'],
                   [hz.Hold(f'ctx{i}',y['attended'],y['attended']+4*d,(f'o{i}',))])

    def matrices_and_head(self):
        cursor=0
        for matrix in self.matrices:
            b=matrix[0][0]
            i,r=b.layer,b.role
            w=pv.av.wave(matrix,self.prices[cursor:cursor+len(matrix)],self.layout,description=self.doc)
            cursor+=len(matrix)
            a=self.doc['attention'][i][r]
            size=4*a['rows']*a['bands']
            dest=self.out[r]
            name=f'{r}{i}'
            trace=(pv.activity(self.nm,self.sample,'flush',output=dest,upload=True)
                    if r in 'qko' else tiled(self.nm,self.shapes,dest))
            after=[cpu('drain.'+name)]
            finish=()
            user=f'attend{i}' if r!='o' else f'residual{i}'
            if r=='v':
                after.append(self.attention(i))
            if r=='o':
                finish=((f'ctx{i}',name,w.requests[-1].consumers[-1]),)
                router=self.doc['experts']*4*self.d
                assert router<=self.nm['buffer'][1]-self.nm['buffer'][0]
                after.extend((cpu(user,[('R',dest,size),('R',self.res,size),('W',self.res,size)],(name,)),
                              cpu(f'ffn_norm{i}',[('R',self.res,size),('W',self.x,size)]),
                              cpu(f'router{i}',[('R',self.x,size),('R',self.nm['buffer'][0],router)])))
            yield self.stage(w,trace,publish=(hz.Hold(name,dest,dest+size,(user,)),),
                             finish=finish,after=tuple(after))
        assert cursor==len(self.prices)
        head=v.head(self.phase,self.inputs.landing_count,description=self.doc,
                    aperture=self.inputs.head_cart)
        head=replace(head,grants={**head.grants,'rdram':v.grant(self.layout)})
        yield self.stage(head,tiled(self.nm,self.shapes,self.out['head']),after=(cpu('drain.head'),cpu('terminal')))

    def export(self,steps,result,name,*,write=True):
        assert not result.state.pending
        guest=hv.guest_plan(self.nm,result.waves[-1][2]['actions'],replace(result,waves=result.waves[:4]))
        clock=0
        waves=[]
        holds={}
        for s,(w,p,d) in zip(steps,result.waves,strict=True):
            b=w.requests[0].band
            key='actions' if b.role=='head' else b.role+'_actions'
            assert guest[key]==d['actions']
            packets=[dict(lba=r.band.lba,source=c.address,bytes=r.band.pi_bytes,valid=r.band.valid_bytes,
                          row=r.band.row,rows=w.model.bindings[r.consumers[0]]['rows'])
                     for r,c in zip(w.requests,w.carry,strict=True)]
            start=clock
            clock+=p.result.makespan
            for k,*_ in s.finish:
                del holds[k]
            holds.update({x.key:x for x in s.publish})
            waves.append(dict(layer=-1 if b.role=='head' else b.layer,role=b.role,actions=d['actions'],
                         packets=packets,holds=[[x.lo,x.hi,x.users[0]] for x in holds.values()],
                         start=start,end=clock,after=[]))
            for f in s.after:
                waves[-1]['after'].append([f.name,clock,clock+f.duration])
                clock+=f.duration
                for k in f.finish:
                    del holds[k]
                holds.update({x.key:x for x in f.publish})
        assert not holds and clock==result.state.elapsed
        docs={name+'_plan':guest,name+'_waves':dict(layout=result.state.layout,waves=waves,audit=result.audit)}
        if write:
            for stem,doc in docs.items():
                hv.put(self.lane/(stem+'.json'),json.dumps(doc))
            print(name,clock,len(waves),sum(x['bytes'] for w in waves for x in w['packets']),flush=True)
        return docs

def dense(t):
    steps=tuple(t.matrices_and_head())
    profiles=((False,)*len(steps),(True,)*len(steps))
    best=hz.select_horizon(steps,orders=profiles,limit=len(profiles))
    print(best.audit,flush=True)
    t.export(steps,best,'token')
    serial=hz.select_horizon(steps,orders=profiles[:1],limit=1)
    t.export(steps,serial,'token_serial')

if __name__=='__main__':
    dense(Token(Path(sys.argv[1]),Path(sys.argv[2]),Symbols(sys.argv[3] if len(sys.argv)>3 else LINK)))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
