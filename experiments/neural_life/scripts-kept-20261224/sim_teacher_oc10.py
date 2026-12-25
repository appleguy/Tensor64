#!/usr/bin/env python3
import sys, re, random, struct
from collections import Counter
sys.path.insert(0,'/private/var/folders/kk/8f91x46n0_76hss0y8pjfv7m0000gn/T/opencode')
import sim_apply_asm as S

REG=S.REG_NUM; REG['s8']=30; REG['$s8']=30; REG['fp']=30; MASK32=S.MASK32; MASK64=S.MASK64

class TeacherCache(S.Cache):
    def __init__(self):
        super().__init__()
        self.cde_ops=0
        self.miss_by_cat=Counter(); self.miss_addrs=Counter()
    def access(self,addr,write,cat, ranges=None):
        res=super().access(addr,write,cat)
        if res:
            self.miss_by_cat[cat]+=1; self.miss_addrs[(addr>>4)<<4]+=1
        return res
    def cde(self,addr):
        addr &= MASK32
        idx=(addr>>4)&511; tag=addr>>13
        cur=self.lines[idx]
        if cur is not None and cur[0]==tag:
            self.lines[idx]=(tag,True); return
        if cur is not None:
            self.evictions['cde']+=1
            if cur[1]: self.dirty_wb['cde']+=1
        self.lines[idx]=(tag,True)
        self.cde_ops+=1
    def inval(self,addr):
        addr &= MASK32
        idx=(addr>>4)&511; tag=addr>>13
        cur=self.lines[idx]
        if cur is not None and cur[0]==tag:
            self.lines[idx]=None
def rawname(args):
    return re.findall(r'-?[0-9a-fx]+|\([^)]*\)|\$f\d+|[a-z0-9]+',args)

def run_teacher(insns, mem, start, a3, kill_addr_off=36, sp=0x802f1000, *,
                src=0x8016ff50, dst=0x80178f50, life_steps=0,
                miss_cost=0, cache=None, max_ins=3000000, trace=False):
    # registers
    regs=[0]*32; fpr=[0]*32
    regs[REG['a0']]=src & MASK32
    regs[REG['a1']]=dst & MASK32
    regs[REG['a2']]=life_steps & MASK32
    regs[REG['a3']]=a3 & MASK32
    regs[REG['sp']]=sp & MASK32
    regs[REG['ra']]=0xdeadb000
    # gp from _gp symbol handled by caller via initial_gp arg
    if cache is None: cache=S.Cache()
    total=0; counts=Counter(); stalls=Counter(); executed=0
    prev_fp_dest=None; prev_load_f=None; cc=False
    def read_gpr(r): return regs[r] & MASK64
    def write_gpr(r,v):
        if r==0: return
        regs[r]=v & MASK64
    def s64(v):
        v &= MASK64
        return v-(1<<64) if v & (1<<63) else v
    def fregs(args): return [int(x) for x in re.findall(r'\$f(\d+)',args)]
    def breg(args):
        m=re.search(r'(-?\d+)?\(([^)]+)\)',args)
        if not m: return None,None
        off=int(m.group(1)) if m.group(1) else 0
        return REG.get(m.group(2).strip()),off
    def access_mem(mn,args,total_local):
        if mn not in ('lwc1','swc1','lhu','lw','sw','ld','sd','lbu','sb','sdc1','ldc1','sh','lh'):
            return total_local
        base,off=breg(args)
        if base is None: return total_local
        addr=(read_gpr(base)+off)&MASK32
        write=mn in ('swc1','sw','sd','sb','sdc1','sh')
        miss=cache.access(addr,write,'mem')
        if miss:
            total_local+=miss_cost
        return total_local
    while executed<max_ins:
        if regs[REG['ra']]&MASK32==0xdeadb000 and False: pass
        pc=regs[REG['pc']] if 'pc' in regs else None
        break
    return None

# simpler full interpreter as a class
class TeacherSim:
    def __init__(self, insns, mem, gp, sp=0x802f1000, miss_cost=60, cache=None):
        self.insns=insns; self.mem=mem; self.gp=gp; self.sp=sp; self.miss_cost=miss_cost
        self.cache=cache if cache is not None else TeacherCache()
    def run(self,start,src,dst,life_steps,feed_bits,kill_bits,max_ins=3000000, collect_trace=False):
        insns=self.insns; mem=self.mem; cache=self.cache
        regs=[0]*32; fpr=[0]*32
        regs[REG['a0']]=src&MASK32; regs[REG['a1']]=dst&MASK32
        regs[REG['a2']]=life_steps&MASK32; regs[REG['a3']]=feed_bits&MASK32
        regs[REG['sp']]=self.sp&MASK32; regs[REG['ra']]=0xdeadb000
        regs[REG['gp']]=self.gp&MASK32
        mem.write_u32((self.sp+36)&MASK32, kill_bits)
        total=0; counts=Counter(); stalls=Counter(); executed=0
        prev_fp_dest=None; prev_load_f=None; cc=False
        trace=[]
        def rg(r): return regs[r]&MASK64
        def wg(r,v):
            if r==0: return
            regs[r]=v&MASK64
        def s64(v):
            v&=MASK64
            return v-(1<<64) if v&(1<<63) else v
        def frs(args): return [int(x) for x in re.findall(r'\$f(\d+)',args)]
        def baddr(args):
            m=re.search(r'(-?\d+)?\(([^)]+)\)',args)
            if not m: return None,None
            off=int(m.group(1)) if m.group(1) else 0
            return REG.get(m.group(2).strip()),off
        def fp_reads(mn,args):
            fr=frs(args); reads=set(); writes=None
            if mn in ('add.s','sub.s','mul.s','div.s','abs.s','neg.s','mov.s','trunc.w.s','cvt.w.s','cvt.s.w'):
                if fr:
                    writes=fr[0]; reads.update(fr[1:])
            elif mn in ('c.le.s','c.lt.s','c.eq.s','c.ol.s','c.ule.s','c.ult.s'):
                reads.update(fr)
            elif mn=='lwc1' or mn=='ldc1':
                if fr: writes=fr[0]
            elif mn=='swc1' or mn=='sdc1':
                if fr: reads.add(fr[0])
            elif mn=='mfc1':
                if fr: reads.add(fr[0])
            elif mn=='mtc1':
                if fr: writes=fr[0]
            return reads,writes
        pc=start
        while executed<max_ins:
            if pc not in insns:
                raise RuntimeError(f'pc {pc:08x} not in insns')
            mn,args,tgt,word=insns[pc]
            if mn in ('lwc1','swc1','lw','sw','sb','lbu','lhu','sh','ld','sd','ldc1','sdc1'):
                base,off=baddr(args)
                if base is not None:
                    addr=(rg(base)+off)&MASK32
                    miss=self.cache.access(addr,mn in ('swc1','sw','sb','sh','sd','sdc1'),'mem')
                    if miss: total+=self.miss_cost
            is_branch=mn in ('bnez','bne','beqz','beq','b','bc1fl','bc1t','bc1f','bc1tl','jr','jal')
            if not is_branch:
                reads_f,writes_f=fp_reads(mn,args)
                cost=S.FP_BASE.get(mn,1)
                pen=0
                if prev_fp_dest is not None and prev_fp_dest in reads_f:
                    pen+=1; stalls['fp_dep']+=1
                if prev_load_f is not None and prev_load_f in reads_f:
                    pen+=1; stalls['load_use_fp']+=1
                total+=cost+pen
                counts[mn]+=1
                if collect_trace: trace.append((pc,mn,args,cost+pen))
                # execute
                if mn in ('addiu','addi'):
                    parts=[x.strip() for x in args.split(',')]
                    rt=REG[parts[0]]; rs=REG[parts[1]]; imm=S.decode_s16(int(parts[2],0))
                    wg(rt,S.sext32(rg(rs)+imm))
                elif mn=='lui':
                    parts=[x.strip() for x in args.split(',')]
                    rt=REG[parts[0]]; imm=int(parts[1],0)
                    wg(rt,S.sext32((imm&0xffff)<<16))
                elif mn in ('addu','daddu','or','and','xor','nor','subu'):
                    parts=[REG.get(x.strip()) for x in args.split(',')]
                    a=rg(parts[1]); b=rg(parts[2])
                    if mn=='addu': v=S.sext32(a+b)
                    elif mn=='subu': v=S.sext32(a-b)
                    elif mn=='daddu': v=(a+b)&MASK64
                    elif mn=='or': v=a|b
                    elif mn=='and': v=a&b
                    elif mn=='xor': v=a^b
                    else: v=s64(~(a|b))
                    wg(parts[0],v)
                elif mn=='move':
                    parts=[REG.get(x.strip()) for x in args.split(',')]
                    wg(parts[0],rg(parts[1]))
                elif mn=='li':
                    parts=[x.strip() for x in args.split(',')]
                    wg(REG[parts[0]],S.sext32(int(parts[1],0)))
                elif mn=='nop':
                    pass
                elif mn=='sll':
                    parts=[x.strip() for x in args.split(',')]
                    rt=REG[parts[0]]; rs=REG[parts[1]]; sa=int(parts[2],0)
                    wg(rt,S.sext32((rg(rs)<<sa)&MASK32))
                elif mn=='srl':
                    parts=[x.strip() for x in args.split(',')]
                    rt=REG[parts[0]]; rs=REG[parts[1]]; sa=int(parts[2],0)
                    wg(rt,S.sext32((rg(rs)&MASK32)>>sa))
                elif mn=='andi':
                    parts=[x.strip() for x in args.split(',')]
                    wg(REG[parts[0]],S.sext32(rg(REG[parts[1]])&int(parts[2],0)))
                elif mn=='ori':
                    parts=[x.strip() for x in args.split(',')]
                    wg(REG[parts[0]],S.sext32(rg(REG[parts[1]])|int(parts[2],0)))
                elif mn=='slti':
                    parts=[x.strip() for x in args.split(',')]
                    wg(REG[parts[0]],1 if s64(rg(REG[parts[1]]))<S.decode_s16(int(parts[2],0)) else 0)
                elif mn in ('lw',):
                    rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
                    wg(rt,S.sext32(mem.read_u32((rg(base)+off)&MASK32)))
                elif mn=='lhu':
                    rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
                    wg(rt,mem.read_u16((rg(base)+off)&MASK32))
                elif mn=='lbu':
                    rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
                    wg(rt,mem.read_u8((rg(base)+off)&MASK32))
                elif mn=='ld':
                    rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
                    wg(rt,mem.read_u64((rg(base)+off)&MASK32))
                elif mn in ('sw','sb','sh','sd'):
                    rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
                    addr=(rg(base)+off)&MASK32; v=rg(rt)
                    if mn=='sw': mem.write_u32(addr,v&MASK32)
                    elif mn=='sb': mem.write_u8(addr,v&0xff)
                    elif mn=='sh': mem.write_u16(addr,v&0xffff)
                    else: mem.write(addr,v&MASK64,8)
                elif mn=='lwc1':
                    ft=frs(args)[0]; base,off=baddr(args)
                    fpr[ft]=mem.read_u32((rg(base)+off)&MASK32)
                    writes_f=ft
                elif mn=='swc1':
                    ft=frs(args)[0]; base,off=baddr(args)
                    mem.write_u32((rg(base)+off)&MASK32,fpr[ft]&MASK32)
                elif mn=='ldc1':
                    ft=frs(args)[0]; base,off=baddr(args)
                    addr=(rg(base)+off)&MASK32
                    # big-endian double in one reg model? only used for spills; model low word symmetric
                    fpr[ft]=mem.read_u32(addr)
                    writes_f=ft
                elif mn=='sdc1':
                    ft=frs(args)[0]; base,off=baddr(args)
                    mem.write_u32((rg(base)+off)&MASK32,fpr[ft]&MASK32)
                elif mn=='mtc1':
                    parts=[x.strip() for x in args.split(',')]
                    rt=REG[parts[0]]; ft=frs(args)[0]
                    fpr[ft]=rg(rt)&MASK32; writes_f=ft
                elif mn=='mfc1':
                    ft=frs(args)[0]; rt=REG[args.split(',')[0].strip()]
                    wg(rt,S.sext32(fpr[ft]&MASK32))
                elif mn=='cache':
                    op=int(args.split(',')[0],0); base,off=baddr(args)
                    addr=(rg(base)+off)&MASK32
                    if op==0x0d:
                        self.cache.cde(addr)
                    elif op==0x11:
                        self.cache.inval(addr)
                    writes_f=None
                elif mn=='add.s':
                    ft,fa,fb=frs(args); fpr[ft]=S.bits_from_f32(S.f32_from_bits(fpr[fa])+S.f32_from_bits(fpr[fb]))
                elif mn=='sub.s':
                    ft,fa,fb=frs(args); fpr[ft]=S.bits_from_f32(S.f32_from_bits(fpr[fa])-S.f32_from_bits(fpr[fb]))
                elif mn=='mul.s':
                    ft,fa,fb=frs(args); fpr[ft]=S.bits_from_f32(S.f32_from_bits(fpr[fa])*S.f32_from_bits(fpr[fb]))
                elif mn=='div.s':
                    ft,fa,fb=frs(args); fpr[ft]=S.bits_from_f32(S.f32_from_bits(fpr[fa])/S.f32_from_bits(fpr[fb]))
                elif mn=='mov.s':
                    ft,fs=frs(args)[0],frs(args)[1]; fpr[ft]=fpr[fs]
                elif mn=='abs.s':
                    fs=frs(args)[0]; ft=frs(args)[1]; fpr[ft]=fpr[fs]&0x7fffffff
                elif mn=='neg.s':
                    fs=frs(args)[0]; ft=frs(args)[1]; fpr[ft]=fpr[fs]^0x80000000
                elif mn=='c.le.s':
                    fa,fb=frs(args); cc=(S.f32_from_bits(fpr[fa])<=S.f32_from_bits(fpr[fb]))
                elif mn=='c.lt.s':
                    fa,fb=frs(args); cc=(S.f32_from_bits(fpr[fa])<S.f32_from_bits(fpr[fb]))
                elif mn=='c.eq.s':
                    fa,fb=frs(args); cc=(S.f32_from_bits(fpr[fa])==S.f32_from_bits(fpr[fb]))
                elif mn=='trunc.w.s':
                    ft,fs=frs(args)[0],frs(args)[1]
                    x=S.f32_from_bits(fpr[fs])
                    if x!=x or x in (float('inf'),float('-inf')):
                        iv=0x80000000
                    else:
                        iv=int(x)
                        if iv < -0x80000000 or iv > 0x7fffffff: iv=0x80000000
                    fpr[ft]=iv&MASK32
                else:
                    raise NotImplementedError(f'{pc:08x} {mn} {args}')
                # memory cost/miss
                # dependency state
                if mn in ('add.s','sub.s','mul.s','div.s','abs.s','neg.s','mov.s','trunc.w.s','cvt.w.s','cvt.s.w'):
                    prev_fp_dest=writes_f
                else:
                    prev_fp_dest=None
                if mn=='lwc1' or mn=='ldc1':
                    prev_load_f=writes_f
                else:
                    prev_load_f=None
                executed+=1; pc=pc+4
                if mn=='jr':
                    pass
                continue
            # branches
            taken=False; jump=tgt
            if mn=='bnez':
                rt=REG[args.split(',')[0].strip()]; taken=(rg(rt)!=0)
            elif mn=='beqz':
                rt=REG[args.split(',')[0].strip()]; taken=(rg(rt)==0)
            elif mn=='bne':
                parts=[x.strip() for x in args.split(',')[:2]]
                taken=(rg(REG[parts[0]])!=rg(REG[parts[1]]))
            elif mn=='beq':
                parts=[x.strip() for x in args.split(',')[:2]]
                taken=(rg(REG[parts[0]])==rg(REG[parts[1]]))
            elif mn=='b':
                taken=True
            elif mn=='bc1t':
                taken=cc
            elif mn=='bc1f':
                taken=(not cc)
            elif mn=='bc1fl':
                taken=(not cc)
            elif mn=='jr':
                taken=True; jump=rg(REG[args.strip()])&MASK32
            total+=1; counts[mn]+=1; executed+=1
            if collect_trace: trace.append((pc,mn,args,1))
            if mn=='jr' and taken:
                break
            if mn=='bc1fl':
                if taken:
                    daddr=pc+4
                    if daddr not in insns: raise RuntimeError('missing delay')
                    d=insns[daddr]
                    # emulate delay slot by single step semi-hack: execute via recursive? instead handle common delay ops
                    dc,dm=self._exec_delay(d, regs, fpr, mem, rg, wg)
                    total+=dc+self._last_delay_miss; counts[d[0]]+=1
                    executed+=1
                    prev_fp_dest=None; prev_load_f=None
                    pc=jump
                else:
                    total+=1; counts['annul']+=1
                    prev_fp_dest=None; prev_load_f=None
                    pc=pc+8
                continue
            else:
                daddr=pc+4
                if daddr not in insns: raise RuntimeError('missing delay')
                dc,dm=self._exec_delay(insns[daddr], regs, fpr, mem, rg, wg)
                total+=dc+self._last_delay_miss; counts[insns[daddr][0]]+=1
                executed+=1
                pc=jump if taken else pc+8
                continue
        return total, counts, stalls, executed, self.cache
    def _exec_delay(self, ins, regs, fpr, mem, rg, wg, pc=0):
        mn,args,tgt,word=ins
        def frs(a): return [int(x) for x in re.findall(r'\$f(\d+)',a)]
        def baddr(a):
            m=re.search(r'(-?\d+)?\(([^)]+)\)',a)
            if not m: return None,None
            off=int(m.group(1)) if m.group(1) else 0
            return REG.get(m.group(2).strip()),off
        # model memory access and cost
        if mn in ('lwc1','swc1','lw','sw','sb','lbu','lhu','sh','ld','sd','ldc1','sdc1'):
            base,off=baddr(args)
            if base is not None:
                addr=(rg(base)+off)&MASK32
                miss=self.cache.access(addr,mn in ('swc1','sw','sb','sh','sd','sdc1'),'mem')
                if miss: self._last_delay_miss = self.miss_cost
            else: self._last_delay_miss = 0
        else: self._last_delay_miss = 0
        if mn=='nop': return 1,0
        if mn=='li':
            parts=[x.strip() for x in args.split(',')]
            wg(REG[parts[0]],S.sext32(int(parts[1],0))); return 1,0
        if mn=='andi':
            parts=[x.strip() for x in args.split(',')]
            wg(REG[parts[0]],S.sext32(rg(REG[parts[1]])&int(parts[2],0))); return 1,0
        if mn=='addiu':
            parts=[x.strip() for x in args.split(',')]
            wg(REG[parts[0]],S.sext32(rg(REG[parts[1]])+S.decode_s16(int(parts[2],0)))); return 1,0
        if mn=='move':
            parts=[REG.get(x.strip()) for x in args.split(',')]; wg(parts[0],rg(parts[1])); return 1,0
        if mn=='add.s':
            ft,fa,fb=frs(args); fpr[ft]=S.bits_from_f32(S.f32_from_bits(fpr[fa])+S.f32_from_bits(fpr[fb])); return S.FP_BASE['add.s'],0
        if mn=='sub.s':
            ft,fa,fb=frs(args); fpr[ft]=S.bits_from_f32(S.f32_from_bits(fpr[fa])-S.f32_from_bits(fpr[fb])); return S.FP_BASE['sub.s'],0
        if mn=='mul.s':
            ft,fa,fb=frs(args); fpr[ft]=S.bits_from_f32(S.f32_from_bits(fpr[fa])*S.f32_from_bits(fpr[fb])); return S.FP_BASE['mul.s'],0
        if mn=='mov.s':
            fr=frs(args); fpr[fr[0]]=fpr[fr[1]]; return 1,0
        if mn=='mtc1':
            parts=[x.strip() for x in args.split(',')]
            fpr[frs(args)[0]]=rg(REG[parts[0]])&MASK32; return 1,0
        if mn=='mfc1':
            fr=frs(args); wg(REG[args.split(',')[0].strip()],S.sext32(fpr[fr[0]]&MASK32)); return 1,0
        if mn=='swc1':
            ft=frs(args)[0]; base,off=baddr(args)
            mem.write_u32((rg(base)+off)&MASK32,fpr[ft]&MASK32); return 1,0
        if mn=='lwc1':
            ft=frs(args)[0]; base,off=baddr(args)
            fpr[ft]=mem.read_u32((rg(base)+off)&MASK32); return 1,0
        if mn=='ldc1':
            ft=frs(args)[0]; base,off=baddr(args); addr=(rg(base)+off)&MASK32
            fpr[ft]=mem.read_u32(addr); fpr[(ft+1)&31]=mem.read_u32(addr+4); return 1,0
        if mn=='sdc1':
            ft=frs(args)[0]; base,off=baddr(args); addr=(rg(base)+off)&MASK32
            mem.write_u32(addr,fpr[ft]&MASK32); mem.write_u32(addr+4,fpr[(ft+1)&31]&MASK32); return 1,0
        if mn=='trunc.w.s':
            ft=frs(args)[0]; fs=frs(args)[1]; x=S.f32_from_bits(fpr[fs])
            if x!=x or x in (float('inf'),float('-inf')): iv=0x80000000
            else:
                iv=int(x)
                if iv < -0x80000000 or iv > 0x7fffffff: iv=0x80000000
            fpr[ft]=iv&MASK32; return S.FP_BASE['trunc.w.s'],0
        if mn=='sb':
            rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
            mem.write_u8((rg(base)+off)&MASK32,rg(rt)&0xff); return 1,0
        if mn=='sw':
            rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
            mem.write_u32((rg(base)+off)&MASK32,rg(rt)&MASK32); return 1,0
        if mn=='sd':
            rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
            mem.write((rg(base)+off)&MASK32,rg(rt)&MASK64,8); return 1,0
        if mn=='lw':
            rt=REG[args.split(',')[0].strip()]; base,off=baddr(args)
            wg(rt,S.sext32(mem.read_u32((rg(base)+off)&MASK32))); return 1,0
        if mn=='sll':
            parts=[x.strip() for x in args.split(',')]
            wg(REG[parts[0]],S.sext32((rg(REG[parts[1]])<<int(parts[2],0))&MASK32)); return 1,0
        raise NotImplementedError(f'delay {mn} {args}')

def setup(elf, seed=1234, fill='random'):
    img=S.ELFImage(elf); insns=S.parse_dis(elf)
    syms=img.symbols
    start=syms['life_teacher_image_v2'][0]
    gp=syms['_gp'][0]
    mem=S.Memory()
    for base,blob in img.mem_ranges: mem.add_image(base,blob)
    # init state planes
    rng=random.Random(seed)
    src=0x8016ff50; dst=0x80178f50
    for plane in (src,dst):
        for i in range(1024):
            for c in range(8):
                if fill=='random':
                    v=rng.uniform(-0.05,1.3)
                elif fill=='bounded':
                    v=rng.uniform(0.0,1.25)
                else:
                    v=0.0
                mem.write_u32(plane+i*32+c*4,S.bits_from_f32(S.f32(v)))
    return img,insns,start,gp,mem,src,dst

if __name__=='__main__':
    elf=sys.argv[1]
    img,insns,start,gp,mem,src,dst=setup(elf)
    sim=TeacherSim(insns,mem,gp,miss_cost=60,cache=TeacherCache())
    feed=S.bits_from_f32(S.f32(0.055)); kill=S.bits_from_f32(S.f32(0.062))
    for steps in (0,1):
        # fresh cache and memory per run
        img,insns,start,gp,mem,src,dst=setup(elf)
        sim=TeacherSim(insns,mem,gp,miss_cost=60,cache=TeacherCache())
        cyc,counts,stalls,executed,cache=sim.run(start,src,dst,steps,feed,kill)
        print(f'steps={steps} cycles={cyc} per_cell={cyc/1024:.1f} insns={executed} miss={sum(cache.fills.values())} fills={cache.fills.most_common(5)}')
        print('stalls',stalls,'top',counts.most_common(8)); print('misscats',getattr(cache,'miss_by_cat',None)); print('top_addrs',getattr(cache,'miss_addrs',None).most_common(12) if hasattr(cache,'miss_addrs') else None)
