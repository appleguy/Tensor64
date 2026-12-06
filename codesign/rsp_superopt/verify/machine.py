"""Final-word functional RSP interpreter extending SCO-191's decoder.

HOST evidence, no timing model. Unsupported opcodes fail closed. All arithmetic
wraps at architectural width; ACC stores all 48 bits, including invisible lows.
"""
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location('pairing_isa', REPO / 'benchmarks/n64/rsp_pairing_ident_probe/isa.py')
base = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = base
_spec.loader.exec_module(base)
sx, GPR, Decoded = base.sx, base.GPR, base.Decoded
base.VF.update(vmudl=4, vmudm=5, vmudn=6, vmadm=13, vmadn=14,
               vmulf=0, vmacf=8, vsub=17, vsubc=21, vor=42)
VF = base.VF
MASK48 = (1 << 48)-1


def decode(w):
    code, rs, rt = w >> 26, w >> 21 & 31, w >> 16 & 31
    if code == 0 and w & 63 in (0, 2, 3):
        if not w: return Decoded('nop')
        if rs: raise ValueError('reserved shift encoding')
        return Decoded({0:'sll', 2:'srl', 3:'sra'}[w & 63], rt=rt, rd=w >> 11 & 31, imm=w >> 6 & 31)
    if code == 0 and w & 63 == 43 and (w >> 6 & 31) == 0:
        return Decoded('sltu', rs, rt, rd=w >> 11 & 31)
    if code in (12, 37):
        return Decoded({12:'andi', 37:'lhu'}[code], rs, rt,
                       imm=(w & 65535) if code == 12 else sx(w, 16))
    return base.decode(w)


def select(e):
    if e < 2: return tuple(range(8))
    if e < 4: return tuple((i & ~1)+(e & 1) for i in range(8))
    if e < 8: return tuple((i & ~3)+(e & 3) for i in range(8))
    return (e-8,)*8


def sat(n): return max(-32768, min(32767, n)) & 65535


def accsat(a, low=False):
    # ACC high and middle must form a sign-extended signed16 value.
    signed = sx(a, 48) >> 16
    if signed < -32768: return 0 if low else 0x8000
    if signed > 32767: return 65535 if low else 0x7fff
    return (a if low else a >> 16) & 65535


@dataclass
class State:
    dmem: bytes
    g: tuple
    v: tuple
    acc: tuple
    flags: tuple
    steps: int


def execute(words, initial, max_steps=4096):
    if len(initial) != 4096 or len(words) > 1024:
        raise ValueError('4KiB DMEM and <=4KiB IMEM required')
    code = [decode(w) for w in words]
    d, g, v, acc, flags = bytearray(initial), [0]*32, [[0]*8 for _ in range(32)], [0]*8, [0]*3
    pc, pending = 0, None
    for step in range(max_steps):
        if not 0 <= pc < len(code): raise ValueError('PC outside supplied image')
        ins, old = code[pc], pending
        op, rs, rt, rd, e, imm = ins.op, ins.rs, ins.rt, ins.rd, ins.e, ins.imm
        pending = None
        if old is not None and op in {'beq','bne','break'}:
            raise ValueError('control instruction in delay slot')
        if op == 'break':
            return State(bytes(d), tuple(g), tuple(map(tuple,v)), tuple(acc), tuple(flags), step+1)
        if op == 'nop': pass
        elif op == 'addiu': g[rt] = (g[rs]+imm) & 0xffffffff
        elif op == 'ori': g[rt] = g[rs] | imm
        elif op == 'andi': g[rt] = g[rs] & imm
        elif op == 'addu': g[rd] = (g[rs]+g[rt]) & 0xffffffff
        elif op == 'sltu': g[rd] = 1 if g[rs] < g[rt] else 0
        elif op == 'xor': g[rd] = g[rs] ^ g[rt]
        elif op in {'sll','srl','sra'}:
            g[rd] = ((g[rt] << imm) if op == 'sll' else
                     ((sx(g[rt],32) if op == 'sra' else g[rt]) >> imm)) & 0xffffffff
        elif op in {'beq','bne'}:
            take = (g[rs] == g[rt]) == (op == 'beq')
            pending = pc+1+imm if take else pc+2
        elif op in {'lw','lhu','sw'}:
            a = (g[rs]+imm) & 4095
            count = 2 if op == 'lhu' else 4
            if a % count: raise ValueError('unaligned scalar memory outside subset')
            if op == 'sw':
                for j in range(count): d[(a+j)&4095] = g[rt] >> (8*(count-1-j)) & 255
            else: g[rt] = int.from_bytes(bytes(d[(a+j)&4095] for j in range(count)), 'big')
        elif op in {'lqv','sqv','ldv'}:
            a = (g[rs]+imm) & 4095
            b = bytearray().join(x.to_bytes(2,'big') for x in v[rt])
            count = min(8,16-e) if op == 'ldv' else 16-(a & 15)
            if op == 'sqv':
                for j in range(count): d[(a+j)&4095] = b[(e+j)&15]
            else:
                count = min(count,16-e)
                b[e:e+count] = bytes(d[(a+j)&4095] for j in range(count))
                v[rt] = [int.from_bytes(b[j:j+2],'big') for j in range(0,16,2)]
        elif op in {'mtc2','mfc2'}:
            b = bytearray().join(x.to_bytes(2,'big') for x in v[rd])
            if op == 'mtc2':
                b[e] = g[rt] >> 8 & 255
                if e < 15: b[e+1] = g[rt] & 255
                v[rd] = [int.from_bytes(b[j:j+2],'big') for j in range(0,16,2)]
            else: g[rt] = sx(b[e] << 8 | b[(e+1)&15],16) & 0xffffffff
        elif op == 'ctc2': flags[rd] = g[rt] & (255 if rd == 2 else 65535)
        elif op == 'cfc2': g[rt] = sx(flags[rd],16) & 0xffffffff
        elif op == 'vnop': pass
        elif op == 'vsar': v[rd] = [(a >> {8:32,9:16,10:0}[e]) & 65535 for a in acc] if e in (8,9,10) else [0]*8
        else:
            vs, vt = v[rs][:], [v[rt][j] for j in select(e)]
            out, co, cc = [], 0, 0
            for n, (a,b) in enumerate(zip(vs,vt)):
                if op in {'vmudl','vmudm','vmudn','vmudh','vmadm','vmadn','vmadh','vmulf','vmacf'}:
                    if op == 'vmudl': product = (a*b) >> 16
                    elif op in {'vmudm','vmadm'}: product = sx(a,16)*b
                    elif op in {'vmudn','vmadn'}: product = a*sx(b,16)
                    elif op in {'vmudh','vmadh'}: product = (sx(a,16)*sx(b,16)) << 16
                    else: product = 2*sx(a,16)*sx(b,16) + (32768 if op == 'vmulf' else 0)
                    acc[n] = (product + (acc[n] if op in {'vmadm','vmadn','vmadh','vmacf'} else 0)) & MASK48
                    if op == 'vmudl': val = acc[n] & 65535
                    elif op == 'vmudn': val = acc[n] & 65535
                    elif op == 'vmudm': val = acc[n] >> 16 & 65535
                    else: val = accsat(acc[n], op == 'vmadn')
                else:
                    if op == 'vand': val = a & b
                    elif op == 'vor': val = a | b
                    elif op == 'vxor': val = a ^ b
                    elif op == 'vaddc':
                        val = a+b
                        co |= (val >> 16) << n
                    elif op == 'vsubc':
                        val = a-b
                        co |= int(val < 0) << n | int(val != 0) << (8+n)
                    elif op in {'vadd','vsub'}:
                        val = sx(a,16)+(sx(b,16) if op == 'vadd' else -sx(b,16))
                        val += ((flags[0] >> n) & 1)*(1 if op == 'vadd' else -1)
                    elif op == 'vlt':
                        choose = sx(a,16) < sx(b,16) or (a == b and flags[0] >> n & 1 and flags[0] >> (n+8) & 1)
                        cc |= int(bool(choose)) << n
                        val = a if choose else b
                    elif op == 'vmrg': val = a if flags[1] >> n & 1 else b
                    else: raise ValueError('unsupported semantics '+op)
                    acc[n] = (acc[n] & ~65535) | (val & 65535)
                    if op in {'vadd','vsub'}: val = sat(val)
                out.append(val & 65535)
            v[rd] = out
            if op in {'vaddc','vsubc'}: flags[0] = co
            if op in {'vadd','vsub','vlt','vmrg'}: flags[0] = 0
            if op == 'vlt': flags[1] = cc
        g[0] = 0
        pc = old if old is not None else pc+1
    raise ValueError('instruction bound exceeded without BREAK')
