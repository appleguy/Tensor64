"""HOST final-ELF opcode audit and ANALYTIC current-model preregistration.

Run before console acquisition. No captures are read. The CPU model is unchanged.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

PROBE = Path(__file__).resolve().parent
ROOT = PROBE.parents[2]
sys.path.insert(0, str(ROOT))
from codesign.pipeline.cpu import CPUInstruction, simulate_cpu
from codesign.pipeline.parameters import CPUParameters, manifest
from gen_probe import build_spec, canonical

REG = {name: n for n, name in enumerate(('zero','at','v0','v1','a0','a1','a2','a3','t0','t1','t2','t3','t4','t5','t6','t7','s0','s1','s2','s3','s4','s5','s6','s7','t8','t9','k0','k1','gp','sp','fp','ra'))}


def digest(b): return hashlib.sha256(b).hexdigest()


def elf_sections(data):
    if data[:6] != b'\x7fELF\x01\x02':
        raise ValueError('expected big-endian ELF32/o64')
    hdr = struct.unpack_from('>16sHHIIIIIHHHHHH', data)
    shoff, shsize, shnum, shstr = hdr[6], hdr[11], hdr[12], hdr[13]
    rows = [struct.unpack_from('>10I', data, shoff+i*shsize) for i in range(shnum)]
    stringrow = rows[shstr]
    strings = data[stringrow[4]:stringrow[4]+stringrow[5]]
    return {strings[r[0]:].split(b'\0',1)[0].decode(): (r, data[r[4]:r[4]+r[5]]) for r in rows}


def encode_instruction(text, index, assembly):
    if text.startswith('1: '): text = text[3:]
    parts = text.replace(',', ' ').replace('$', '').split()
    op, args = parts[0], parts[1:]
    if op == 'nop': return 0
    if op == 'addu':
        rd, rs, rt = map(REG.__getitem__, args)
        return rs<<21 | rt<<16 | rd<<11 | 0x21
    if op == 'addiu':
        rt, rs, imm = REG[args[0]], REG[args[1]], int(args[2], 0)
        return 9<<26 | rs<<21 | rt<<16 | (imm&0xffff)
    if op in ('lw','sw'):
        offset, base = args[1].replace(')','').split('(')
        return (0x23 if op=='lw' else 0x2b)<<26 | REG[base]<<21 | REG[args[0]]<<16 | (int(offset,0)&0xffff)
    if op == 'bne':
        label = next(i for i in range(index+1,len(assembly)) if assembly[i].startswith('1:'))
        return 5<<26 | REG[args[0]]<<21 | REG[args[1]]<<16 | ((label-index-1)&0xffff)
    if op == 'jr': return REG[args[0]]<<21 | 8
    if op in ('mfhi','mflo'): return REG[args[0]]<<11 | (0x10 if op=='mfhi' else 0x12)
    if op in ('mult','dmult','div','ddiv'):
        rs, rt = map(REG.__getitem__, args[-2:])
        return rs<<21 | rt<<16 | dict(mult=0x18,dmult=0x1c,div=0x1a,ddiv=0x1e)[op]
    raise ValueError('unsupported encoding '+op)


def inspect(elf, rom, prefix):
    spec = build_spec()
    elf_bytes, rom_bytes = elf.read_bytes(), rom.read_bytes()
    sections = elf_sections(elf_bytes)
    row, text = sections['.text']
    base = row[3]
    offset = rom_bytes.find(text)
    if offset < 0 or rom_bytes.find(text,offset+1) >= 0:
        raise ValueError('linked .text not unique in uncompressed ROM')
    nm = subprocess.check_output([str(prefix/'bin/mips64-elf-nm'),'-S','--defined-only',str(elf)],text=True)
    symbols, sizes = {}, {}
    for line in nm.splitlines():
        p=line.split()
        if len(p)==4:
            symbols[p[3]]=int(p[0],16); sizes[p[3]]=int(p[1],16)
        elif len(p)==3: symbols[p[2]]=int(p[0],16)
    checks={}
    bracket=bytes.fromhex('401848000320f8090000000040194800')
    bracket_offset=symbols['cpu_count_start']-base
    if text[bracket_offset:bracket_offset+16]!=bracket:
        raise ValueError('Count bracket is not exact MFC0/JALR/NOP/MFC0')
    wrapper_lines={(pc&0x3fff)//32 for pc in range(symbols['cpu_measure'],symbols['cpu_measure']+sizes['cpu_measure'],4)}
    for name,k in spec['kernels'].items():
        address=symbols[name]
        if sizes[name]!=k['bytes']: raise ValueError('unexpected macro expansion '+name)
        expected=b''.join(struct.pack('>I',encode_instruction(s,i,k['assembly'])) for i,s in enumerate(k['assembly']))
        actual=text[address-base:address-base+k['bytes']]
        if actual!=expected: raise ValueError('independent opcode check failed '+name)
        lines={(pc&0x3fff)//32 for pc in range(address,address+k['bytes'],4)}
        if wrapper_lines & lines: raise ValueError('payload conflicts with Count wrapper I lines')
        checks[name]=dict(address=address,bytes=k['bytes'],sha256=digest(actual),independent_encoding_match=True)
    return spec, symbols, dict(elf_sha256=digest(elf_bytes),rom_sha256=digest(rom_bytes),
                               text_sha256=digest(text),text_unique_rom_offset=offset,kernels=checks,
                               wrapper_start=symbols['cpu_count_start'],wrapper_end=symbols['cpu_count_end'],
                               data_address=symbols['data_words'])


def prediction_trace(spec, symbols, c, role):
    name=c[role]; kernel=spec['kernels'][name]; base=symbols[name]
    start,end=symbols['cpu_count_start'],symbols['cpu_count_end']
    trace=[CPUInstruction(start), CPUInstruction(start+4,'branch',branch_taken=True,target=base),CPUInstruction(start+8)]
    for op in kernel['trace']:
        target=op['target']
        if target is not None: target=end if target==-1 else base+4*target
        data=None if op['address'] is None else symbols['data_words']+op['address']
        if data is not None and c['data']=='uncached': data=(data&0x1fffffff)|0xa0000000
        trace.append(CPUInstruction(base+4*op['index'],op['kind'],tuple(op['reads']),tuple(op['writes']),
                                    address=data,cached=c['data']=='cached',branch_taken=op['branch_taken'],target=target))
    trace.append(CPUInstruction(end))
    warm_i=[x.pc for x in trace]
    if role=='case' and c['family']=='icache_cold': warm_i=[start,start+4,start+8,end]
    warm_d=[] if role=='case' and c['family']=='dcache_miss' else [symbols['data_words'],symbols['data_words']+16]
    return simulate_cpu(trace,warm_i=warm_i,warm_d=warm_d)


def build(elf,rom,prefix):
    spec,symbols,audit=inspect(elf,rom,prefix)
    rows=[]
    for c in spec['cases']:
        results={role:prediction_trace(spec,symbols,c,role) for role in ('case','null')}
        delta=(results['case'].cycles-results['null'].cycles)/2
        unsupported=[]
        if c['code']=='uncached': unsupported.append('current CPU model has no uncached instruction-fetch service; no numeric PHYS bound')
        if c['family'].startswith('branch_'): unsupported.append('current model validates executed delay slots but has no branch recovery/speculation charge')
        if c['family'].startswith('storeload_'): unsupported.append('current model has no store-buffer forwarding/drain engine')
        rows.append(dict(case=c['name'],id=c['id'],evidence='ANALYTIC projection of unchanged SIM / UNCLEAN',
                         cached_trace_prediction_delta_count_ticks=delta,
                         prediction_delta_count_ticks=delta if c['code']=='cached' else None,
                         expression='Delta_body_from_current_model + Delta_uncached_instruction_fetch' if c['code']=='uncached' else 'Delta_body_from_current_model',
                         counters={role:r.counters for role,r in results.items()},unsupported=unsupported,
                         acceptance='diagnostic parameter identification; no calibrated pass band',
                         expected={role:spec['kernels'][c[role]]['expected'] for role in ('case','null')}))
    model_paths=['codesign/pipeline/cpu.py','codesign/pipeline/parameters.py','codesign/event_sim/cache_sim.py']
    return dict(schema='t64_cpu_pipeline_ident_prereg_v1',evidence='HOST audit / ANALYTIC / SIM / UNCLEAN',
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                model_sha256={p:digest((ROOT/p).read_bytes()) for p in model_paths},parameters=manifest(CPUParameters()),
                case_sha256=digest(canonical(spec)),audit=audit,cases=rows,
                metric='median of seven within-repetition target-minus-null modular Count deltas; lengths kept separate',
                clock='Count=PClock/2 documented relationship, no conversion to seconds',
                frozen_seed=spec['seed'],reps=spec['reps'],independent_review=False,
                residuals=['No console/emulator/GPU run; host build does not prove guest completion.',
                           'Count MFC0/read placement and call/return overhead cancel only approximately in paired controls.',
                           'n+4 model fill/drain convention is not an absolute Count-bracket prediction.',
                           'Cache service point40/uncached data80 are uncalibrated priors, not measured constants.',
                           'No CPU prediction is calibrated, no timing acceptance band; unsupported mechanisms stay visible.',
                           'No training, lockbox, clean-data, model-quality, speed or fit claim.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--elf',type=Path,required=True); p.add_argument('--rom',type=Path,required=True)
    p.add_argument('--toolchain',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise SystemExit('refusing to overwrite preregistration')
    value=build(a.elf,a.rom,a.toolchain)
    with a.output.open('x') as f: f.write(json.dumps(value,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(output=str(a.output),rom_sha256=value['audit']['rom_sha256'],cases=len(value['cases']))))
