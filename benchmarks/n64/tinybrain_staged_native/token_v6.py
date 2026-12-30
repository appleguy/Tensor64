"""Continuous warm decode on linked homes. Adapters supply geometry and conditional prices."""
import base64,json,sys,zlib
from dataclasses import replace
from pathlib import Path
import horizon_v6 as hv
from horizon_v6 import pv,v,h,placement
from ring_pi_link import Symbols
from token_inputs import TokenInputs
from scale_cache import PACKETS, LINE, INDEX_LINES, prepare
from codesign.tick_e2e import joint_horizon as hz
from codesign.tick_e2e.joint_precision import Access,choose
from codesign.tick_e2e.horizon_verify import verify

LINK='joint-ring-pi-control-mac-20261229/build/tinybrain_joint_ring_pi_control.nm'

def cpu(name,ops=(),finish=(),publish=()):
    # Ordered unit markers only. They carry addresses but are not a CPU timing fit.
    trace=tuple(Access(i,i+1,*op) for i,op in enumerate(ops))
    return hz.Fence(name,max(1,len(trace)),trace,tuple(finish),tuple(publish))


def _footprint(valid, backing):
    key, = (k for k,v in PACKETS.items() if (v["valid"],v["backing"])==(valid,backing))
    return key


def _trailers(keys):
    """Sensitivity only: each possible prior trailer line once, no global eviction."""
    lines = {i for k in keys for a,b in PACKETS[k]["maintenance"] for i in range(a,b,LINE)}
    spans = []
    for i in sorted(lines):
        if spans and spans[-1][1] == i:
            spans[-1] = spans[-1][0], i+LINE
        else:
            spans.append((i,i+LINE))
    return spans


def _posts(wave, plan, shapes):
    windows = wave.grants["rdram"].windows
    slots = {lo:i for i,(lo,_) in enumerate(windows)}
    addresses = {r.id:r.address for r in plan.reservations}
    order = [(plan.witness[t.id+(".arm" if wave.ring else ".post")], t)
             for t in plan.transfers]
    end = 0
    for post,t in sorted(order,key=lambda pair:pair[0].start):
        address = addresses[t.ram]
        if address not in slots:
            raise ValueError("mode-4 preparation requires an identified landing")
        if not end<=post.start<post.end:
            raise ValueError("ambiguous mode-4 preparation order")
        end = post.end
        b = t.band
        (shape,) = (name for name,p in shapes.items()
                    if (p["valid"],p["backing"])==(b.valid_bytes,b.pi_bytes))
        if shape not in PACKETS or shapes[shape]["maintenance"]!=PACKETS[shape]["maintenance"]:
            raise ValueError("unverified mode-4 packet footprint")
        yield post.start,post.end,slots[address],shape


def _contacts(windows, posts, prior, index_marker, mode):
    if mode not in (3,4) or len(prior)!=len(windows):
        raise ValueError("missing mode-4 landing provenance")
    state = list(prior)
    contacts = []
    for start,end,slot,shape in posts:
        address = windows[slot][0]
        old = state[slot] if mode==4 else None
        if old is None:
            contacts.append(Access(start,end,"index",index_marker,1))
        else:
            spans = _trailers(old) if isinstance(old,frozenset) else prepare(old)["intervals"]
            contacts.extend(Access(start,end,"flush",address+lo,hi-lo) for lo,hi in spans)
        state[slot] = shape
    return tuple(contacts),tuple(state)


def cache_prepares(wave, plan, shapes, prior, index_marker, *, mode=4):
    """A None slot is a proven zero, requiring a whole-index clear."""
    return _contacts(wave.grants["rdram"].windows,_posts(wave,plan,shapes),prior,index_marker,mode)


def score_scan(start,end,output,size):
    """WB and SP input read in an existing priced scan interval."""
    if end-start<2 or size<=0 or size%8:
        raise ValueError("missing priced head scan contact interval")
    yield Access(start,start+1,"wb",output,size)
    yield Access(start+1,end,"SP",output,size)


def tiled(nm,shapes,output,*,cache_prior=None,head_rsp=False,final_scan=None,deferred=False):
    """Scale and tile spans from the packed loader. Relative positions within USE are estimates."""
    def events(w,p,d):
        ram={r.id:r.address for r in p.reservations}
        count=0
        if cache_prior is not None:
            prep,_ = cache_prepares(w,p,shapes,cache_prior,nm["buffer"][0])
            yield from prep
        for index,t in enumerate(p.transfers):
            b=t.band
            shape,=(x for x in shapes.values() if (x['valid'],x['backing'])==(b.valid_bytes,b.pi_bytes))
            addr=ram[t.ram]
            post=p.witness[t.id+('.arm' if w.ring else '.post')]
            pi=p.witness[t.events['pi_issue']]
            use=p.witness[t.consumers[0]]
            assert post.end<=pi.start and pi.end<=use.start
            if cache_prior is None and not deferred:
                yield Access(post.start,post.end,'flush',addr,b.pi_bytes)
            yield Access(pi.start,pi.end,'PI',addr,b.pi_bytes)
            n=shape['tiles']
            reduce = tail = False
            if head_rsp and b.role=="head":
                meta = w.model.bindings[t.consumers[0]]
                reduce = meta["ordered_reduce"]
                score_end = output+4*(count+shape["rows"])
                tail = index+1==len(p.transfers) and score_end<nm["head_scores"][1]
                if reduce!=(score_end==nm["head_scores"][1] or tail):
                    raise ValueError("head reduction disagrees with score capacity")
            tile_end = use.end-(3 if reduce and not tail else 1 if head_rsp and b.role=="head" else 0)
            for i,(a,z) in enumerate(shape['cpu_reads']):
                left=use.start+(tile_end-use.start)*i//n
                right=use.start+(tile_end-use.start)*(i+1)//n
                first=i*shape['stride']
                assert first<a<z<=b.valid_bytes and left<right
                yield Access(left,right,'SP',addr+first,a-first)
                yield Access(right-1,right,'R',addr+a,z-a)
            rows=shape['rows']
            if b.role=='head':
                meta=w.model.bindings[t.consumers[0]]
                assert rows==meta['rows'] and output+4*(count+rows)<=nm['head_scores'][1]
                if head_rsp:
                    yield Access(tile_end,tile_end+1,"W",output+count*4,rows*4)
                else:
                    yield Access(use.end-2,use.end-1,'W',output+count*4,rows*4)
                count+=rows
                if meta['ordered_reduce']:
                    if not head_rsp:
                        yield Access(use.end-1,use.end,'R',output,count*4)
                    elif tail and deferred:
                        # The post-release prefix scan lives in the two closed
                        # markers installed by bind_dense_cache below.
                        if p.witness[t.events["ram_release"]].end > p.result.makespan:
                            raise ValueError("late head packet release")
                    elif tail:
                        scan = p.witness.get(final_scan)
                        release = p.witness[t.events["ram_release"]]
                        if scan is None or scan.start<release.end:
                            raise ValueError("partial head scan requires its priced post-release witness")
                        yield from score_scan(scan.start,scan.end,output,count*4)
                    else:
                        yield from score_scan(tile_end+1,use.end,output,count*4)
                    count=0
            else:
                dest=output[b.role] if isinstance(output,dict) else output
                assert dest+4*(b.row+rows)<=nm['tile'][1]
                yield Access(use.end-1,use.end,'W',dest+b.row*4,rows*4)
        assert count==0
    return events


def _after_experts(prior, down, groups, secondary):
    """Resolve only if both already-selected hit and miss templates agree."""
    if groups is None:
        possible = prior if isinstance(prior,frozenset) else {prior} if prior else set()
        return frozenset((*possible,"q4",down))
    def last(stream):
        shape = None
        for g in stream:
            for i,op,_,slot in g["actions"]:
                if op=="PI_ISSUE" and slot==1:
                    r = g["requests"][i]
                    shape = _footprint(r["valid_bytes"],r["pi_bytes"])
                    if r["ram"]!=secondary or shape!=("q4" if r["role"]!="down" else down):
                        raise ValueError("expert contact differs from linked template")
        return shape
    hit = last((groups["gate"],groups["down"]))
    miss = last((groups["bypass"],))
    if hit==miss:
        return hit or prior
    return _after_experts(prior,down,None,secondary)


def _entry_prior(windows, prior, role, layer, doc, schedule, uncertain=None):
    if not prior:
        prior = (frozenset(PACKETS),)*len(windows)
    if role in ("q","head"):
        prior = (None,*prior[1:])
    gap = len(doc["expert_layers"])-1 if role=="head" else layer-1 if role=="q" else -1
    if gap>=0 and len(windows)==2:
        matrix = doc["expert_layers"][gap]["roles"]["down"]
        down = _footprint(matrix["valid_bytes"],matrix["padded_bytes"])
        groups = None
        if schedule is not None:
            groups = {g["role"]:g for g in schedule["groups"]
                      if g["kind"]=="expert" and g["layer"]==gap}
        secondary = _after_experts(prior[1],down,groups,windows[1][0])
        if isinstance(secondary,frozenset) and uncertain is not None:
            uncertain.append(gap)
        return None,secondary
    return prior


def capture_dense(result):
    """Temporary wire payload of the winning post intervals and checked tape only."""
    state = result.state
    posts = [(tuple(_posts(w,p,PACKETS)),d["actions"]) for w,p,d in result.waves]
    tape = [(a.begin,a.end,a.op,a.address,a.size) for a in state.tape]
    payload = (state.layout,vars(state.geometry),posts,tape)
    return base64.b64encode(zlib.compress(json.dumps(payload).encode(),1)).decode()


def replay_dense(capture, dense, whole, doc, marker):
    """Correct only the immutable winner's preparation tape after expert binding.

    Each horizon step prepends prepare() before any static contacts or fences.
    Check those exact original spans before replacing them. No expert transfer
    or time is added to this dense-only sensitivity.
    """
    layout,geometry,batches,raw = json.loads(zlib.decompress(base64.b64decode(capture)))
    audit = dense["audit"]
    selected = audit["rows"][audit["index"]]
    if any(list(map(list,x))!=layout for x in (dense["layout"],whole["layout"],selected["windows"])):
        raise ValueError("dense replay requires the selected linked layout")
    tape = tuple(Access(*args) for args in raw)
    old = new = ()
    cursor = 0
    revised = []
    uncertain = []
    for wave,(posts,actions) in zip(dense["waves"],batches,strict=True):
        if list(map(list,wave["actions"]))!=actions:
            raise ValueError("dense winner actions changed")
        packets = wave["packets"]
        issues = [(slot,_footprint(packets[i]["valid"],packets[i]["bytes"]))
                  for i,op,_,slot in wave["actions"] if op=="PI_ISSUE"]
        if issues!=[(slot,key) for _,_,slot,key in posts]:
            raise ValueError("dense winner issue order changed")
        start = wave["start"]
        while cursor<len(tape) and tape[cursor].begin<start:
            revised.append(tape[cursor])
            cursor += 1
        absolute = [(a+start,b+start,slot,key) for a,b,slot,key in posts]
        role,layer = wave["role"],wave["layer"]
        old = _entry_prior(layout,old,role,layer,doc,None)
        new = _entry_prior(layout,new,role,layer,doc,whole,uncertain)
        before,old = _contacts(layout,absolute,old,marker,4)
        after,new = _contacts(layout,absolute,new,marker,4)
        if tape[cursor:cursor+len(before)]!=before:
            raise ValueError("winning preselection contacts changed")
        cursor += len(before)
        revised.extend(after)
    revised.extend(tape[cursor:])
    metrics = selected["metrics"]
    if tuple(revised)!=tape:
        geometry = hz.jp.Geometry(**geometry)
        metrics = dict(hz.jp.metrics(geometry,revised))
        hz.check(geometry,revised,metrics)
    return dict(scope="selected dense contacts only, initial secondary unknown",
                uncertain_layers=uncertain,metrics=metrics,
                delta={k:metrics.get(k,0)-selected["metrics"].get(k,0)
                       for k in metrics.keys()|selected["metrics"].keys()
                       if metrics.get(k,0)!=selected["metrics"].get(k,0)})


def bind_dense_cache(token, step, mode, *, expert_schedule=None):
    """Bind only the ordinary warm resident HP waves of the V6 producer.

    Native scratch and planned split transfers have their own cache paths.
    They clear primary provenance only. Expert hit and bypass streams can
    overwrite either landing between O and the next norm. The dense search
    precedes route selection, so that secondary history is unknown here.
    """
    g = step.precision.geometry
    if type(mode) is not int or mode not in (3,4) or (g.d_line,g.d_sets)!=(LINE,INDEX_LINES):
        raise ValueError("unsupported resident cache policy or geometry")
    first = step.wave.requests[0].band
    role = first.role
    if role not in ("q","k","v","o","head") or step.wave.ring or step.prepare is not None:
        raise ValueError("expected one unbound dense matrix")
    nm,shapes,output = token.nm,token.shapes,token.out[role]
    marker = nm["buffer"][0]
    doc = token.doc
    def transition(w,p,prior):
        prior = _entry_prior(w.grants["rdram"].windows,prior,role,first.layer,doc,expert_schedule)
        return cache_prepares(w,p,shapes,prior,marker,mode=mode)

    after = step.after
    if role=="head":
        capacity = nm["head_scores"][1]-output
        tail = sum(4*step.wave.model.bindings[r.consumers[0]]["rows"]
                   for r in step.wave.requests) % capacity
        if tail:
            # The head service already includes reduction. Use only the
            # existing drain and terminal markers for ordering, with no
            # extra ticks. Whole-token replay has its own priced scan cut.
            if [(f.name,f.duration,f.trace) for f in after]!=[("drain.head",1,()),("terminal",1,())]:
                raise ValueError("missing closed head scan markers")
            after = tuple(replace(f,trace=(replace(a,begin=0,end=1),))
                          for f,a in zip(after,score_scan(0,2,output,tail),strict=True))
    trace = tiled(nm,shapes,output,head_rsp=True,deferred=True)
    return replace(step,precision=replace(step.precision,trace=trace),after=after,prepare=transition)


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

    def export(self,steps,result,name,*,write=True,prefix_ticks=0):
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
        assert not holds and clock+prefix_ticks==result.state.elapsed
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
