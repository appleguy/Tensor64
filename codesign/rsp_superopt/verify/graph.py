"""Conservative byte/lane resource dependencies and loop-carried edges.

Critical path is unit instruction latency, NOT calibrated RSP cycles. Aliasing
uses exact addresses for this loop ABI; unknown pointers alias all DMEM bytes.
"""
from collections import defaultdict, deque
if __package__:
    from .machine import decode, select, VF
    from .target import reg, WEIGHT, SCALES, OUT, SUM
else:
    from machine import decode, select, VF
    from target import reg, WEIGHT, SCALES, OUT, SUM


def footprints(words, name='batch', iteration=0):
    g = {reg('zero'):0, reg('t8'):WEIGHT+256*iteration,
         reg('t4'):SCALES+2*iteration, reg('t5'):(OUT if name=='batch' else SUM)+32*iteration,
         reg('t9'):OUT+32*iteration, reg('t6'):4-iteration}
    result = []
    for w in words:
        i = decode(w); op,rs,rt,rd,e = i.op,i.rs,i.rt,i.rd,i.e
        reads,writes = set(),set()
        def gr(r):
            if r: reads.add(f'g{r}')
        def gw(r):
            if r: writes.add(f'g{r}')
        def vb(r, bs, write=False):
            (writes if write else reads).update(f'v{r}:{b}' for b in bs)
        def lanes(r, ns, write=False): vb(r,[b for n in ns for b in (2*n,2*n+1)],write)
        def flags(f, write=False): (writes if write else reads).update(f'{f}:{n}' for n in range(16 if f!='VCE' else 8))
        def ac(sl, write=False): (writes if write else reads).update(f'ACC:{s}:{n}' for s in sl for n in range(8))
        if op in {'addiu','andi','ori'}:
            gr(rs); gw(rt)
            g[rt] = ((g[rs]+i.imm) & 0xffffffff) if op=='addiu' and g.get(rs) is not None else (i.imm if rs==0 else None)
        elif op in {'sll','srl','sra'}: gr(rt); gw(rd); g[rd] = None
        elif op in {'addu','xor'}: gr(rs); gr(rt); gw(rd); g[rd] = None
        elif op in {'beq','bne'}: gr(rs); gr(rt); writes.add('CONTROL')
        elif op in {'lqv','sqv','ldv','lw','lhu','sw'}:
            gr(rs)
            addr = ((g[rs]+i.imm)&4095) if g.get(rs) is not None else None
            count = (16-(addr&15) if addr is not None else 16) if op in {'lqv','sqv'} else (8 if op=='ldv' else 2 if op=='lhu' else 4)
            isstore = op in {'sqv','sw'}
            mem = {f'DMEM:{(addr+j)&4095}' for j in range(count)} if addr is not None else {f'DMEM:{j}' for j in range(4096)}
            (writes if isstore else reads).update(mem)
            if op in {'lqv','ldv'}: vb(rt,range(e,min(16,e+count)),True)
            elif op=='sqv': vb(rt,[(e+j)&15 for j in range(count)])
            elif isstore: gr(rt)
            else: gw(rt); g[rt] = None
        elif op in {'mtc2','mfc2'}:
            bs = [e]+([e+1] if e<15 else ([] if op=='mtc2' else [0]))
            if op=='mtc2': gr(rt); vb(rd,bs,True)
            else: vb(rd,bs); gw(rt)
        elif op in {'ctc2','cfc2'}:
            if op=='ctc2': gr(rt); flags(('VCO','VCC','VCE')[rd],True)
            else: gw(rt); flags(('VCO','VCC','VCE')[rd])
        elif op=='vsar':
            if e in (8,9,10): ac(({8:'HI',9:'MD',10:'LO'}[e],))
            lanes(rd,range(8),True)
        elif op in VF and op!='vnop':
            lanes(rs,range(8)); lanes(rt,set(select(e))); lanes(rd,range(8),True)
            if op.startswith(('vmud','vmad')) or op in {'vmulf','vmacf'}:
                if op=='vmadh':
                    # Shifted product cannot read or change ACC_LO.
                    ac(('MD','HI')); ac(('MD','HI'),True)
                else:
                    if op.startswith('vmad') or op=='vmacf': ac(('LO','MD','HI'))
                    ac(('LO','MD','HI'),True)
            else: ac(('LO',),True)
            if op in {'vadd','vsub','vlt'}: flags('VCO')
            if op in {'vadd','vsub','vaddc','vsubc','vlt','vmrg'}: flags('VCO',True)
            if op=='vmrg': flags('VCC')
            if op=='vlt': flags('VCC',True)
        elif op not in {'nop','vnop'}: raise ValueError('no dependency semantics: '+op)
        result.append((reads,writes))
    return result


def dependencies(target):
    n = len(target.words)
    fp = footprints(target.words,target.name)+footprints(target.words,target.name,1)
    edges, last, readers = defaultdict(set), {}, defaultdict(set)
    for j,(rs,ws) in enumerate(fp):
        for r in rs:
            if r in last: edges[(last[r],j)].add('RAW:'+r)
            readers[r].add(j)
        for r in ws:
            if r in last: edges[(last[r],j)].add('WAW:'+r)
            for k in readers[r]:
                if k!=j: edges[(k,j)].add('WAR:'+r)
            readers[r].clear(); last[r]=j
    # End branch and delay slot form a fixed fence, even for not-taken exit.
    branch = n-2
    if decode(target.words[branch]).op not in {'bne','beq'}: raise ValueError('missing terminal branch/delay slot')
    for k in range(branch): edges[(k,branch)].add('control:fence')
    edges[(branch,n-1)].add('control:delay-slot')
    intra, carried = [],[]
    for (a,b),reason in sorted(edges.items()):
        if b<n: intra.append({'from':a,'to':b,'resources':sorted(reason)})
        elif a<n: carried.append({'from':a,'to':b-n,'distance':1,'resources':sorted(reason)})
    paths = [1]*n
    for edge in intra: paths[edge['to']] = max(paths[edge['to']], paths[edge['from']]+1)
    livein, defined = set(),set()
    for rs,ws in fp[:n]: livein |= rs-defined; defined |= ws
    # The loop's continuation and exit ABI: all input regs remain observable;
    # overwritten internal registers are dead unless consumed next iteration.
    liveout = (livein & defined) | {f'g{reg(r)}' for r in ('t0','t4','t5','t6','t7','t8','t9')}
    # Flags/ACC are part of the verified architectural state at the boundary.
    liveout |= {r for r in defined if r.startswith(('VCO:','VCC:','VCE:','ACC:','DMEM:'))}
    counts = {'VU':sum(decode(w).op in VF for w in target.words),
              'SU':sum(decode(w).op not in VF for w in target.words)}
    return {'nodes':n,'edges':intra,'loop_carried':carried,'live_in':sorted(livein),
            'live_out':sorted(liveout),'critical_path_instructions':max(paths),
            'critical_path_units':'unit instruction latency; not RSP cycles',
            'counts':counts,'issue_lower_bound_instructions':max(counts.values()),
            'modeled_resources':['scalar','vector-byte','ACC-LO','ACC-MD','ACC-HI','VCO','VCC','VCE','DMEM-byte','branch-delay']}


def static_check(target, candidate, rename=None):
    """Prove only a dependency-preserving permutation; changes are rewrites.

    Optional global physical register renaming maps reference -> candidate.
    Inputs and live-outs must retain their physical identity. No name inference.
    """
    rename = rename or {}
    expected = target.words[:]
    graph = dependencies(target)
    if rename:
        protected = set(graph['live_in']) | set(graph['live_out'])
        for kind,mapping in rename.items():
            if kind not in {'g','v'}: return {'kind':'rewrite','pass':False,'reason':'unknown rename bank'}
            full = {i:int(mapping.get(str(i),i)) for i in range(32)}
            if sorted(full.values())!=list(range(32)): return {'kind':'rewrite','pass':False,'reason':'renaming is not bijective'}
            if kind=='g' and full[0]!=0: return {'kind':'rewrite','pass':False,'reason':'zero register cannot be renamed'}
            for old,new in full.items():
                prefix = f'{kind}{old}'
                if old!=new and (prefix in protected or any(r.startswith(prefix+':') for r in protected)):
                    return {'kind':'rewrite','pass':False,'reason':'renaming changes input/live-out '+prefix}
            expected = [rename_word(w,kind,full) for w in expected]
    byword = defaultdict(deque)
    for j,w in enumerate(expected): byword[w].append(j)
    order = []
    for w in candidate:
        if not byword[w]: return {'kind':'rewrite','pass':False,'reason':'instruction multiset changed'}
        order.append(byword[w].popleft())
    if len(order)!=len(expected): return {'kind':'rewrite','pass':False,'reason':'instruction count changed'}
    pos = {node:i for i,node in enumerate(order)}
    for edge in graph['edges']:
        if pos[edge['from']] >= pos[edge['to']]:
            return {'kind':'permutation','pass':False,'reason':'dependency order violated', 'edge':edge}
    if order[-2:]!=[len(order)-2,len(order)-1]:
        return {'kind':'permutation','pass':False,'reason':'branch/delay slot moved'}
    return {'kind':'permutation','pass':True,'reason':'dependency-preserving permutation','order':order}


def rename_word(w,kind,m):
    i = decode(w); fields=[]
    if i.op in VF:
        if kind=='v': fields = [6] if i.op=='vsar' else [6,11,16]
    elif i.op in {'lqv','sqv','ldv'}: fields = [16] if kind=='v' else [21]
    elif i.op in {'mtc2','mfc2'}: fields = [11] if kind=='v' else [16]
    elif i.op in {'ctc2','cfc2'}: fields = [16] if kind=='g' else []
    elif kind=='g':
        if i.op in {'sll','srl','sra'}: fields=[11,16]
        elif i.op in {'addu','xor'}: fields=[11,16,21]
        elif i.op not in {'nop','break'}: fields=[16,21]
    for shift in fields: w = w & ~(31 << shift) | m[w >> shift & 31] << shift
    return w
