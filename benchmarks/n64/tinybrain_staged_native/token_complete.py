"""Place native bounce chunks and packed wave actions in one checked warm-token order."""
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from collections import Counter
import json,sys
from token_replay import Replay,Symbols,LINK,hz,hv,Access,cpu,v
from head_pi_v8 import distribute
import linked_pages_v8 as pages
from codesign.tick_e2e import joint_homes as homes
from codesign.tick_e2e.joint_programs import choose_program

def operator(role):
    return 'norms' if role.endswith('_norm') else role


class Complete(Replay):
    def __init__(self,timed,lane,link):
        super().__init__(timed,lane,link)
        raw=json.loads((timed/'fixed-slots/JOINT-RING-NATIVE-CHUNKS.json').read_text())
        phase=raw['phases']['2']
        self.jobs=phase['jobs']
        assert phase['input']==self.score['input']
        self.native_price={}
        for op,price in phase['operator_envelopes'].items():
            keys=[j for j,x in enumerate(self.jobs) if operator(x['role'])==op]
            sectors=[self.jobs[j]['sectors'] for j in keys]
            assert sum(sectors)==price['sectors'] and len(keys)==price['chunks']
            elements=[price[k] for k in ('sd','pi','copy')]
            rest=price['reader']-sum(elements)
            # Host post and join shares of the remaining envelope are unknown.
            elements.extend([rest//2,rest-rest//2])
            values=[distribute(n,sectors) for n in elements]
            tails=[j for j in keys if j+1==len(self.jobs) or self.jobs[j+1]['role']!=self.jobs[j]['role']
                   or self.jobs[j+1]['layer']!=self.jobs[j]['layer']]
            assert len(tails)==price['reads']
            service=dict(zip(tails,distribute(price['wall']-price['reader'],[1]*len(tails)),strict=True))
            for j,shares in zip(keys,zip(*values,strict=True),strict=True):
                self.native_price[j]=(*shares,service.get(j,0))
        nm={l.split()[-1]:int(l.split()[0],16) for l in link.read_text().splitlines()
            if len(l.split())==3 and 'tb_pk_' in l}
        self.windows,all_pages=pages.layout()
        self.pages=tuple(p for p in all_pages if p.backing in nm)
        self.back={}
        for p in self.pages:
            a=nm[p.backing]
            assert a%8==0 and nm['tb_pk_'+p.name+'_end']==a+p.size
            self.back[p.name]=a
            if p.name!='q4':
                self.homes+=(homes.Home(p.backing,a,p.size,(a,),kind='code'),)
        a,b=self.nm['q6_constants']
        self.homes+=(homes.Home('q6_constants',a,b-a,(a,)),)
        assert len({j['lba']-j['file_sector'] for j in self.jobs})==1
        self.native_image=f"{hv.pv.REVISION}:native-LBA-{self.jobs[0]['lba']-self.jobs[0]['file_sector']}"
        self.scratch=(self.nm['scratch'][0]+64,self.nm['scratch'][1]-64)
        self.epochs=[]

    def native(self,j,x,dst):
        lo,hi=self.scratch
        role,i=x['role'],x['layer']
        n=x['valid_bytes']
        pad=x['pi_bytes']
        skip=x['skip']
        assert skip+n<=pad<=hi-lo and pad==x['sectors']*self.doc['sector_bytes']
        assert x['file_offset']==x['file_sector']*self.doc['sector_bytes']+skip
        assert self.nm['buffer'][0]<=dst<dst+n<=self.nm['buffer'][1]
        key=f'native.{j}.{role}'
        sd,pi,copy,post,join,service=self.native_price[j]
        def tick(n):
            return v.Quantity(n,'cp0_tick','aggregate_proration','TBRW phase 2 native operator envelope')
        band=v.jr.Band(key,self.native_image,i or 0,None,role,0,x['file_offset']-skip,
                      x['lba'],x['sectors'],pad,n)
        use=key+'.copy'
        r=v.jr.Request(key,band,'route',(use,),tick(sd),tick(pi),tick(join))
        packet=v.md.Packet(key,band,dst-self.nm['buffer'][0],(use,),'route')
        model,reqs=v.bind_model(dict(self.doc,image=self.native_image),key,v.ordered_graph(key,[r]),
                   [packet],[r],{use:tick(copy)},{use:dict(skip=skip,destination=dst)})
        grants={'cart':v.grant([(x['cart'],x['cart']+hi-lo)]),'rdram':v.grant([self.scratch])}
        w=v.Wave(model,reqs,grants,(),v.jr.Policy(mode='fixed'),frozenset(),{key:tick(post)})
        def trace(w,p,d):
            t,=p.transfers
            sdend=p.witness[t.events['sd_ready']].end
            pi=p.witness[t.events['pi_issue']]
            copy=p.witness[use]
            assert sdend<=pi.start and p.witness[t.events['ram_ready']].end<=copy.start
            yield Access(pi.start-1,pi.start,'flush',lo,pad)
            yield Access(pi.start,pi.end,'PI',lo,pad)
            yield Access(copy.start,copy.end,'R',lo+skip,n)
            yield Access(copy.start,copy.end,'W',dst,n)
        after=()
        if service:
            buf=self.nm['buffer'][0]
            size=dst+n-buf
            ops=[('R',buf,size)]
            if role=='embed':
                ops.append(('W',self.res,4*self.d))
            elif role=='router':
                assert size==4*self.d*self.doc['experts']
                ids=self.out['q']+8*self.doc['expert_layers'][i]['roles']['down']['cols']
                ops.extend([('R',self.x,4*self.d),('W',ids,4*self.doc['top_k']),
                            ('W',ids+4*self.doc['top_k']*(1+self.d),4*self.doc['top_k'])])
            else:
                assert size==self.d*4
                ops.extend([('R',self.res,size),('R',self.res,size),('W',self.x,size)])
            after=(replace(cpu(key+'.consume',ops),duration=service),)
        return self.stage(w,trace,fixed_home='scratch',allow_early=False,after=after,
                          exclusions=self.fixed_grants)

    def program_step(self,s):
        w=s.wave
        roles=[]
        for req in w.requests:
            b=req.band
            role=b.role
            if role=='down':
                role='down_q4' if self.doc['expert_layers'][b.layer]['group']=='Q4' else 'down_q6'
            roles.append(role)
        sequences=[]
        drains=[]
        if not s.fixed_home:
            cuts=[0]+[i for i in range(1,len(roles)) if roles[i]!=roles[i-1] and roles[i].startswith('down')]
            for l,r in zip(cuts,cuts[1:]+[len(roles)]):
                epoch=tuple((role,len(list(g))) for role,g in groupby(roles[l:r]))
                self.epochs.append(epoch)
                sequences.extend(seq for _,seq in pages._requests(epoch,0))
                drains.append((r,'low'))
                if roles[l]=='head':
                    drains.append((l,'upper'))
        else:
            sequences=[()]*len(roles)
        program=choose_program('linked',self.windows,self.pages,(((seq,None),) for seq in sequences))
        program=replace(program,drains=tuple(drains))
        base=s.precision.trace
        def trace(w,p,d):
            yield from base(w,p,d)
            for visit in d['visits']:
                if not visit['load']:
                    continue
                page=visit['id']
                t=p.transfers[visit['request']]
                if page=='q4' and t.band.role in ('q','k','o'):
                    continue  # scoped DMA trace already contains both transfers
                begin=p.witness[t.consumers[0]].start
                yield Access(begin,begin+1,'SP',self.back[page],pages.IMAGES[page][0])
                if page in pages.CONSTANTS:
                    name='q4_constants' if page in ('q4','q4s') else 'q6_constants'
                    yield Access(begin+1,begin+2,'SP',self.nm[name][0],pages.CONSTANTS[page])
        return replace(s,programs=(program,),prepaid=True,precision=replace(s.precision,trace=trace))

    def compose_all(self):
        self.epochs=[]
        j=0
        def next_op(role,i):
            nonlocal j
            start=j
            dest=self.nm['buffer'][0]
            while j<len(self.jobs) and (self.jobs[j]['role'],self.jobs[j]['layer'])==(role,i):
                x=self.jobs[j]
                if j>start:
                    y=self.jobs[j-1]
                    assert x['file_offset']==y['file_offset']+y['valid_bytes']
                yield self.native(j,x,dest)
                dest+=x['valid_bytes']
                j+=1
            assert j>start
        yield from next_op('embed',None)
        for s in self.matrices_and_head():
            b=s.wave.requests[0].band
            i=b.layer
            if b.role=='q':
                yield from next_op('attention_norm',i)
            if b.role=='head':
                yield from next_op('output_norm',None)
            if b.role!='o':
                yield s
                continue
            yield replace(s,after=s.after[:2]) # preserve drain and residual, replace native placeholders
            yield from next_op('ffn_norm',i)
            yield from next_op('router',i)
            yield from self.experts(i)
        assert j==len(self.jobs)

    def proof(self,steps,result):
        doc=self.record(steps,result)
        audit=pages.replay(self.epochs,0)
        scoped=[]
        for row,(w,p,d) in zip(doc['waves'],result.waves,strict=True):
            if row['kind']=='native':
                row['binding']=w.model.bindings[w.requests[0].consumers[0]]
            row['visits']=d['visits']
            for visit in d['visits']:
                scoped.append((visit['id'],visit['load']))
        assert scoped==[(r['id'],r['load']) for r in audit['visits']]
        for r in audit['visits']:
            r.update(impl=r['id'],pc=pages.IMAGES[r['id']][1],backing=self.back[r['id']])
        audit['pages']=[p for p in audit['pages'] if p['id'] in self.back]
        doc['imem']=audit
        doc['model']=dict(revision=hv.pv.REVISION,packed=self.doc['image'],native=self.native_image,
                          scratch=self.scratch,input=self.score['input'],position=self.route[0]['position'])
        assert sum(doc['totals'].values())==self.score['pi_bytes']
        native=[row['packets'][0] for row in doc['waves'] if row['kind']=='native']
        for a,b in zip(native,self.jobs,strict=True):
            assert (a['source'],a['lba'],a['bytes'],a['valid'],a['ram'])==(
                b['cart'],b['lba'],b['pi_bytes'],b['valid_bytes'],self.scratch[0])
        print('imem',len(scoped),sum(load for _,load in scoped),len(audit['drains']),flush=True)
        return doc

def run(t,short=False):
    steps=tuple(t.program_step(s) for s in t.compose_all())
    print(len(steps),'waves',flush=True)
    if short:
        steps=steps[:next(i for i,s in enumerate(steps) if s.wave.requests[0].band.id.startswith('native.') and
                           s.wave.requests[0].band.layer==1)]
    result=hz.select_horizon(steps,orders=(tuple(s.allow_early for s in steps),),limit=1,continuous=True)
    if not short:
        doc=t.proof(steps,result)
        hv.put(t.lane/'token_complete.json',json.dumps(doc,separators=(',',':')))

if __name__=='__main__':
    run(Complete(Path(sys.argv[1]),Path(sys.argv[2]),Symbols(LINK)),'--short' in sys.argv)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
