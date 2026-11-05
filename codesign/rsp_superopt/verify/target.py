"""Extract the actual source loop and encode it with no assembler scheduler."""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .machine import REPO, GPR, VF, base, decode
else:
    from machine import REPO, GPR, VF, base, decode

SOURCE = REPO / 'benchmarks/n64/kernels/rsp_scaled_i4.S'
ACT, WEIGHT, OUT, SUM, SCALES, CONST = 0, 0x400, 0xc00, 0xd00, 0x280, 0x300


def reg(s):
    return GPR.index(s.strip().removeprefix('$'))


def vr(s):
    m = re.fullmatch(r'\$v(\d+)(?:\.e(\d))?', s.strip())
    if not m: raise ValueError('bad vector register '+s)
    return int(m[1]), (8+int(m[2]) if m[2] else 0)


def encode(line, pc, loop_start=0):
    op, *tail = line.split(None,1)
    args = [a.strip() for a in tail[0].split(',')] if tail else []
    if op == 'nop': return 0
    if op == 'break': return 13
    if op in {'bnez','bne'}:
        rs, rt = reg(args[0]), 0 if op == 'bnez' else reg(args[1])
        return base.branch('bne', rs, rt, loop_start-pc-1)
    if op == 'li': return base.alu('ori',reg(args[0]),0,CONST if args[1]=='GV_CONSTS' else int(args[1],0))
    if op == 'addiu':
        rt = reg(args[0]); rs = reg(args[1]) if len(args)==3 else rt
        return base.alu(op,rt,rs,int(args[-1],0))
    if op in {'andi','ori'}:
        return {'andi':12,'ori':13}[op] << 26 | reg(args[1]) << 21 | reg(args[0]) << 16 | int(args[2],0)
    if op in {'sll','srl','sra'}:
        return reg(args[1]) << 16 | reg(args[0]) << 11 | int(args[2],0) << 6 | {'sll':0,'srl':2,'sra':3}[op]
    if op in {'lqv','sqv'}: return base.mem(op,vr(args[0])[0],reg(args[3]),int(args[2],0),int(args[1],0))
    if op == 'lhu':
        m = re.fullmatch(r'(-?(?:0x[\da-f]+|\d+))\((\w+)\)',args[1])
        if not m: raise ValueError('invalid LHU')
        return 37 << 26 | reg(m[2]) << 21 | reg(args[0]) << 16 | int(m[1],0) & 65535
    if op in {'mtc2','mfc2'}:
        vd,e = vr(args[1]); return base.cop(op,reg(args[0]),vd,2*(e-8) if e else 0)
    if op == 'ctc2':
        return base.cop(op,reg(args[0]),{'COP2_CTRL_VCO':0,'COP2_CTRL_VCC':1,'COP2_CTRL_VCE':2}[args[1]])
    if op == 'vsar':
        return base.vec(op,vr(args[0])[0],e={'COP2_ACC_HI':8,'COP2_ACC_MD':9,'COP2_ACC_LO':10}[args[1]])
    if op in VF:
        vd,_ = vr(args[0]); vs,_ = vr(args[1]); vt,e = vr(args[2])
        return base.vec(op,vd,vs,vt,e)
    raise ValueError('unsupported source line '+line)


@dataclass
class Target:
    name: str
    assembly: list
    words: list
    source_sha256: str


def incumbent(name='batch'):
    text = SOURCE.read_text()
    macros, active, collected = {}, None, []
    for raw in text.splitlines():
        s = raw.split('#',1)[0].strip()
        if s.startswith('.macro '): active = s.split()[1]; collected = []
        elif s == '.endm': macros[active] = collected; active = None
        elif active and s: collected.append(s)
    start, end = ('.Lbatch_inner_block:', ' move t0, s3') if name=='batch' else ('.Ls_block:', ' move s0,s2')
    body = text.split(start,1)[1].split(end,1)[0]
    lines, included = [], True
    for raw in body.splitlines():
        s = raw.strip()
        if s.startswith('#if T64_RSP_OPP1'): included = name == 'run-opp1'; continue
        if s == '#else': included = not included; continue
        if s == '#endif': included = True; continue
        s = s.split('#',1)[0].strip()
        if not included or not s: continue
        if s.startswith('unpack_preloaded'): lines.extend(macros['unpack_preloaded'])
        elif s.startswith('unpack_4words'):
            params = [a.strip() for a in s.split(None,1)[1].split(',')]
            for line in macros['unpack_4words']:
                for i,p in enumerate(params): line = line.replace('\\off'+str(i),p)
                lines.append(line)
        else: lines.append(s)
    return Target(name, lines, [encode(s,i) for i,s in enumerate(lines)], hashlib.sha256(text.encode()).hexdigest())


def image(target, words=None):
    """Full 32x64 tile. Prelude loads the specified loop ABI; no DMA occurs."""
    pre = []
    def add(line): pre.append(encode(line,len(pre)))
    for r,value in [('t0',CONST),('t4',SCALES),('t5',OUT if target.name=='batch' else SUM),
                    ('t8',WEIGHT),('t9',OUT),('t6',4)]: add(f'li {r}, {value}')
    for r,off in [(24,0),(25,16),(26,32),(27,48)]: add(f'lqv $v{r:02d}, 0, {off}, t0')
    add(f'li t0, {ACT}')
    for i in range(8): add(f'lqv $v{16+i:02d}, 0, {16*i}, t0')
    # Stored separately so sums cover negative 32-bit values exactly.
    pre.append(base.mem('lw',reg('t2'),0,0x290))
    pre.append(reg('t2') << 16 | reg('t3') << 11 | 16 << 6 | 3)
    if target.name=='batch':
        add('lhu t7, 0(t4)')
        for r,off in [(3,0),(7,16),(11,32),(15,48)]: add(f'lqv $v{r:02d}, 0, {off}, t8')
    body = list(words if words is not None else target.words)
    # Relative branch displacement is invariant under relocating the loop.
    result = pre+body+[13]
    if len(result)>1024: raise ValueError('image exceeds IMEM')
    return result
