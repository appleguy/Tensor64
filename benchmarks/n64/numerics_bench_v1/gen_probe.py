"""HOST deterministic case/assembly generator. No console, model fit or downloads."""
import argparse
import hashlib
import json
from pathlib import Path

SEED = 0x19043064
REPS = 7
SCHEMA = 't64_numerics_cpu_v1'


def xorshift(x):
    x ^= (x << 13) & 0xffffffff
    x ^= x >> 17
    return (x ^ (x << 5)) & 0xffffffff


def order(rep, count):
    state = SEED ^ ((0x9e3779b9 * (rep + 1)) & 0xffffffff)
    indices = list(range(count))
    for i in range(count - 1, 0, -1):
        state = xorshift(state)
        j = state % (i + 1)
        indices[i], indices[j] = indices[j], indices[i]
    return indices


def roles(rep, ci):
    return ('null', 'case') if xorshift(SEED ^ (rep * 65537) ^ ci) & 1 else ('case', 'null')


def families():
    return [f'fpu_{op}_{mode}{suffix}' for suffix in ('', '_d')
            for op in ('add', 'mul', 'div', 'sqrt')
            for mode in ('chain', 'independent')] + [f'fpu_cvt_{mode}' for mode in ('chain', 'independent')]



def kernel(family, n, role):
    """One real instruction per list element; explicit executed-PC trace metadata."""
    asm, ops = [], []

    def emit(text, kind='alu', reads=(), writes=(), address=None, execute=True, target=None):
        index = len(asm)
        asm.append(text)
        if execute:
            ops.append(dict(index=index, kind=kind, reads=reads, writes=writes,
                            address=address, branch_taken=target is not None, target=target))

    for reg in ('t0', 't1', 't2', 't3', 'v0'):
        emit(f'addu ${reg},$a2,$zero', reads=('a2',), writes=(reg,))
    emit('addiu $t1,$zero,3', writes=('t1',))
    # Exact 1.0 inputs avoid NaN/overflow and permit a bitwise result oracle.
    double = family.endswith('_d')
    emit('lui $t0,0x3ff0' if double else 'lui $t0,0x3f80', writes=('t0',))
    if double:
        emit('dsll32 $t0,$t0,0')
    for reg in (0, 2, 4, 6, 8):
        emit(f'{"dmtc1" if double else "mtc1"} $t0,$f{reg}')
    emit(f'{"dmtc1" if double else "mtc1"} $zero,$f10')
    expected = 0x3ff00000 if double else 0x3f800000
    for i in range(n):
        if family.startswith('fpu_'):
            _, op, mode = family.split('_')[:3]
            fmt = 'd' if double else 's'
            for j in range(4):
                reg = 0 if mode == 'chain' else (0, 2, 4, 6)[j]
                if op == 'cvt':
                    scratch = 12 if mode == 'chain' else (12, 14, 16, 18)[j]
                    if role == 'null':
                        emit('nop')
                        emit('nop')
                    else:
                        emit(f'cvt.d.s $f{scratch},$f{reg}')
                        emit(f'cvt.s.d $f{reg},$f{scratch}')
                elif role == 'null':
                    emit('nop')
                elif op == 'sqrt':
                    emit(f'sqrt.{fmt} $f{reg},$f{reg}')
                else:
                    operand = 10 if op == 'add' else 8
                    emit(f'{op}.{fmt} $f{reg},$f{reg},$f{operand}')
        elif family.startswith('alu_'):
            for j in range(4):
                reg = 't0' if family == 'alu_chain' else ('t0', 't1', 't2', 't3')[j]
                if role == 'case': emit(f'addiu ${reg},${reg},1', reads=(reg,), writes=(reg,))
                else: emit('nop')
            expected = 7 + (n * (4 if family == 'alu_chain' else 1) if role == 'case' else 0)
        elif family.split('_')[0] in ('mult', 'dmult', 'div', 'ddiv'):
            op, reg, gap = family.split('_')
            duration = dict(mult=5, dmult=8, div=37, ddiv=69)[op]
            # Raw three-register DIV syntax avoids assembler divide-zero macros.
            instruction = f'{op} $t0,$t1' if 'mult' in op else f'{op} $zero,$t0,$t1'
            if role == 'case': emit(instruction, op, reads=('t0', 't1'), writes=('hi', 'lo'))
            else: emit('nop')
            for _ in range(duration - 1 if gap == 'late' else 0):
                emit('addu $t4,$a2,$zero', reads=('a2',), writes=('t4',))
            if role == 'case': emit(f'mf{reg} $v0', reads=(reg,), writes=('v0',))
            else: emit('nop')
            expected = (21 if reg == 'lo' else 0) if 'mult' in op else (2 if reg == 'lo' else 1)
            if role == 'null': expected = 7
        elif family.startswith('branch_'):
            taken = family.startswith('branch_taken_')
            filled = family.endswith('_filled')
            # Equal EXECUTED instruction counts; taken target skips one poison
            # word. Null is a straight-line three-instruction control.
            if role == 'case':
                target = len(asm) + 3 if taken else None
                emit(f'bne ${"a2" if taken else "zero"},$zero,1f', 'branch',
                     reads=('a2',) if taken else (), target=target)
            else: emit('nop')
            if filled:
                emit('addiu $v0,$v0,1', reads=('v0',), writes=('v0',))
                expected = 7+n
            else: emit('nop')
            if role == 'case' and taken: emit('addiu $v0,$v0,99', execute=False)
            elif role == 'case': emit('nop')
            # For not-taken: extra fallthrough word above is executed in both
            # arms; branch outcome is the only changed instruction.
            elif not taken: emit('nop')
            asm.append('1:')
            # Labels consume no bytes: remove label from positional list below.
            asm.pop()
            # Store a label on the next instruction, preserving word indices.
            emit('1: nop')
        elif family.startswith('icache_'):
            for _ in range(4): emit('nop')
        elif family.startswith('dcache_'):
            if role == 'case':
                emit('lw $t0,0($a1)', 'load', writes=('t0',), address=0)
                emit('nop')
                emit('addu $v0,$t0,$zero', reads=('t0',), writes=('v0',))
                expected = 0x1234
            else:
                for _ in range(3): emit('nop')
            emit('nop')
        elif family.startswith('storeload_'):
            same = '_same_' in family
            offset = 0 if same else 16
            if role == 'case':
                emit('sw $a2,0($a1)', 'store', reads=('a2',), address=0)
                emit(f'lw $t0,{offset}($a1)', 'load', writes=('t0',), address=offset)
                emit('nop')
                emit('addu $v0,$t0,$zero', reads=('t0',), writes=('v0',))
                expected = 7 if same else 0x1234
            else:
                for _ in range(4): emit('nop')
        else: raise ValueError(family)
    if family.startswith('fpu_'):
        emit(f'{"dmfc1" if double else "mfc1"} $v0,$f0', writes=('v0',))
        emit(f'{"dmfc1" if double else "mfc1"} $t3,$f8', writes=('t3',))
        emit('xor $t2,$v0,$t3', reads=('v0', 't3'), writes=('t2',))
        for reg in (2, 4, 6):
            emit(f'{"dmfc1" if double else "mfc1"} $t1,$f{reg}', writes=('t1',))
            emit('xor $t1,$t1,$t3', reads=('t1', 't3'), writes=('t1',))
            emit('or $t2,$t2,$t1', reads=('t2', 't1'), writes=('t2',))
        if double:
            emit('dsrl32 $t1,$t2,0')
            emit('or $t2,$t2,$t1')
            emit('dsrl32 $v0,$v0,0')
        emit('xor $v0,$v0,$t2', reads=('v0', 't2'), writes=('v0',))
    elif family.startswith('alu_'):
        emit('addu $v0,$t0,$zero', reads=('t0',), writes=('v0',))
    emit('jr $ra', 'branch', reads=('ra',), target=-1)
    emit('nop')
    return asm, ops, expected


def build_spec():
    kernels, cases = {}, []
    for family in families():
        counts = (1, 8) if family.split('_')[0] in ('mult', 'dmult', 'div', 'ddiv') else (16, 64)
        for n in counts:
            for role in ('null', 'case'):
                name = f'k_{family}_{n}_{role}'
                asm, ops, expected = kernel(family, n, role)
                kernels[name] = dict(assembly=asm, trace=ops, expected=expected, bytes=len(asm)*4)
            for code in ('cached', 'uncached'):
                cases.append(dict(id=len(cases), name=f'{family}_n{n}_{code}', family=family,
                                  n=n, code=code, data='uncached' if family.endswith('_uncached') else 'cached',
                                  null=f'k_{family}_{n}_null', case=f'k_{family}_{n}_case'))
    return dict(schema=SCHEMA, evidence='HOST / UNCLEAN', seed=SEED, reps=REPS, cases=cases, kernels=kernels)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    spec = build_spec()
    digest = hashlib.sha256(canonical(spec)).hexdigest()
    (out/'case_list.json').write_text(json.dumps(spec, indent=2, sort_keys=True)+'\n')
    assembly = ['.set noreorder', '.set noat', '.set nomacro', '.text']
    h = ['#include <stdint.h>', 'typedef uint32_t (*kernel_fn)(void);',
         'typedef struct { const char *name; kernel_fn target, control; uint32_t target_size, control_size, target_value, control_value; uint8_t code_uncached, data_uncached, i_cold, d_cold, stores; } probe_case;',
         f'#define PROBE_SEED 0x{SEED:08x}u', f'#define PROBE_REPS {REPS}u',
         f'#define PROBE_CASES {len(spec["cases"])}u', f'#define CASE_SHA "{digest}"']
    for name, k in spec['kernels'].items():
        assembly += ['.balign 4096', '.space 1024', f'.globl {name}', f'.type {name},@function', name+':']
        assembly += ['    '+line for line in k['assembly']]
        assembly += [f'.size {name},.-{name}']
        h.append(f'extern uint32_t {name}(void);')
    h.append('static const probe_case cases[PROBE_CASES] = {')
    for c in spec['cases']:
        t, z = spec['kernels'][c['case']], spec['kernels'][c['null']]
        h.append('{"%s",%s,%s,%du,%du,%du,%du,%du,%du,%du,%du,%du},' % (
            c['name'], c['case'], c['null'], t['bytes'], z['bytes'], t['expected'], z['expected'],
            c['code']=='uncached', c['data']=='uncached', c['family']=='icache_cold',
            c['family']=='dcache_miss', c['family'].startswith('storeload_')))
    h.append('};')
    (out/'kernels.S').write_text('\n'.join(assembly)+'\n')
    (out/'cases_gen.h').write_text('\n'.join(h)+'\n')
    print(json.dumps(dict(cases=len(spec['cases']), kernels=len(spec['kernels']), case_sha256=digest)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', type=Path, required=True)
    generate(p.parse_args().outdir)
