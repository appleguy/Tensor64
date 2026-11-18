"""Native T75 replay: packed Q15 vs losslessly recoded INT4 vs matched INT4."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

import numpy as np

from experiments.t64_quality.assemble_d640_mixed_q15 import (
    HERE, HDR, LEGACY, MIXED, EXPERTS, EXPERT_BYTES, SHAPES,
    append, file_sha, identity, original_group, pinned_json, shape,
)

CORE = Path('benchmarks/n64/e2e_decoder_v1')
PROMPT_SHA = 'b4b57609567b992125205058b80865cd5dbf5db3153dc90fc71189650b5bc0d2'


def recode_i3(data):
    # On disk: tiles x [column octet, plane, row]. Independent NumPy
    # conversion, retaining signed codes by rebiasing from +4 to +8.
    bits = np.unpackbits(np.frombuffer(data, np.uint8).reshape(-1,8,3,8,1), axis=-1)
    code = bits[:,:,0] + 2*bits[:,:,1] + 4*bits[:,:,2] + 4
    quad = code.transpose(0,1,3,2).reshape(-1,8,2,4,8).astype(np.uint16)
    words = (quad * np.array([1,16,256,4096], dtype=np.uint16)[None,None,None,:,None]).sum(axis=3)
    return words.astype('>u2').tobytes()


def recode_group(blob):
    h = HDR.unpack_from(blob)
    if h[:3] != (MIXED,2,EXPERTS) or any(h[-2:]):
        raise ValueError('not mixed')
    dst = bytearray(64)
    records, count = [], 0
    for l, mask in enumerate(h[11:13]):
        start, shared, expert, rec = h[3+4*l:7+4*l]
        cursor, out_start = start, len(dst)
        if mask >> 7 or expert != start+shared or rec != EXPERT_BYTES:
            raise ValueError('invalid source extent')
        for i, (_,rows,cols) in enumerate(SHAPES):
            m = shape(cursor, 3 if mask & (1<<i) else 4, rows, cols)
            codes = blob[m.code_off:m.code_off+m.code_bytes]
            append(dst, recode_i3(codes) if m.bits==3 else codes)
            append(dst, blob[m.scale_off:m.scale_off+m.scale_bytes])
            cursor = m.end
            count += m.bits==3
        dst.extend(blob[cursor:expert])
        out_expert = len(dst)
        dst.extend(blob[expert:expert+EXPERTS*rec])
        records.extend((out_start,out_expert-out_start,out_expert,rec))
    HDR.pack_into(dst,0,LEGACY,2,EXPERTS,*records,0,0,0,0)
    list(original_group(dst))
    return dst, count


def change(src, before, after):
    if src.count(before)!=1:
        raise ValueError(f'staged source mismatch: {before[:110]}')
    return src.replace(before,after)


def build(stage, out, configure_host=None):
    source = stage/'source'
    hashes = {str(p.relative_to(source)):file_sha(p) for p in sorted(source.rglob('*')) if p.is_file()}
    shutil.copytree(source,out/'source')
    c = out/'source'/CORE
    p = c/'host_binding.h'
    p.write_text(change(p.read_text(),'../z3_head_host.bin','z3_head.bin'))
    p = c/'host_engram_replay.c'
    host = p.read_text()
    host = change(host,'static uint8_t *moe_bank;\nstatic size_t moe_bytes, moe_record;',
                  '#include "d640_mixed_replay_host.h"')
    host = change(host,'if (!moe_bank || e >= X5V6_MOE_E || layer >= m->n_layers) return false;\n'
                  '    const uint8_t *p = moe_bank + 16 + ((size_t)layer * X5V6_MOE_E + e) * moe_record;',
                  'if (e >= X5V6_MOE_E || layer >= m->n_layers || !host_expert[layer]) return false;\n'
                  '    const uint8_t *p = host_expert[layer] + (size_t)e * EXP_BYTES;')
    host = change(host,'return align64(o) == moe_record;', 'return align64(o) == EXP_BYTES;')
    host, replacements = re.subn(r'static bool load_experts\([^\n]+\n.*?\n}\n', '', host, flags=re.S)
    if replacements!=1:
        raise ValueError('staged expert loader mismatch')
    host = change(host,'if (argc != 6 + (X5V6_MOE_E != 0)) return 2;',
                  'if (argc != 8 || (strcmp(argv[6],"legacy") && strcmp(argv[6],"packed"))) return 2;\n'
                  '    FILE *q6_file=fopen(argv[7],"wb");\n    if (!q6_file) return 2;')
    host = change(host,'if (!e_model_load(&m, weights, wn) || (m.n_layers != 3 && m.n_layers != 2 * X5V6_G) || !g3_host_setup(&m)) return 4;',
                  'if (!host_bank(&m,getenv("T64_G3_ASSETS"),weights,wn,!strcmp(argv[6],"legacy")) || !g3_host_setup(&m)) return 4;\n'
                  '    host_model=&m;')
    host = change(host,'    if (!load_experts(argv[6], m.n_layers)) return 8;\n','')
    host = change(host,'e_backend be = e_cpu_backend;', 'e_backend be = e_cpu_backend; be.gemv=host_gemv;')
    host = change(host,'            unsigned chosen;',
                  '            for (unsigned i=0;i<E_VOCAB;++i) {\n'
                  '                uint32_t v=(uint32_t)s.q6[i];\n'
                  '                uint8_t be_q6[4]={v>>24,v>>16,v>>8,v};\n'
                  '                if (fwrite(be_q6,1,4,q6_file)!=4) return 14;\n'
                  '            }\n            unsigned chosen;')
    host = change(host,'    free(moe_bank);','    fprintf(stderr,"packed_calls=%u\\n",packed_calls);')
    host = change(host,'    return 0;\n}', '    return fclose(q6_file) ? 14 : 0;\n}')
    p.write_text(host if configure_host is None else configure_host(host))
    cmd = ['cc','-O2','-std=c11','-fno-fast-math','-ffp-contract=off','-DE_F_CFG=576',
           '-DE_D_CFG=640','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10',
           '-DX5V6_MOE_EXPERT=512','-DX5V6_MOE_ROUTER_GEMV=0','-DX5V6_A2=1','-DX5V6_CTX=256',
           '-I'+str(HERE),str(p),str(c/'e2e_core.c'),str(HERE/'dense_int3_q15_reference.c'),
           '-lm','-o',str(out/'replay')]
    subprocess.run(cmd,check=True)
    return hashes


def main(a):
    md = pinned_json(a.mixed,a.mixed_sha)
    bd = pinned_json(a.baseline,md['source_int4_manifest_sha256'])
    for manifest, data in [(a.mixed,md),(a.baseline,bd)]:
        for name, entry in data['files'].items():
            if Path(name).name != name:
                raise ValueError('bad manifest filename')
            identity(manifest.parent/name,entry['bytes'],entry['sha256'])
    if json.loads((a.stage/'source_prompts.json').read_text())['tokenizer_sha256']!=md['tokenizer_sha256']:
        raise ValueError('prompt tokenizer drift')
    prompt=a.stage/'oracle/prompts.bin'
    identity(prompt,276,PROMPT_SHA)
    if max(struct.unpack('>128H',prompt.read_bytes()[20:]))>=8192:
        raise ValueError('prompt token out of range')
    a.out.mkdir()
    pinned_prompt=a.out/'prompts.bin'
    shutil.copyfile(prompt,pinned_prompt)
    source_hashes=build(a.stage,a.out)
    widened=a.out/'widened'
    widened.mkdir()
    recoded=calls_per_position=0
    for name in md['files']:
        src=a.mixed.parent/name
        if name.startswith('x5v6_core_'):
            encoded=src.read_bytes()
            data,n=recode_group(encoded)
            (widened/name).write_bytes(data)
            recoded+=n
            calls_per_position+=sum(1 if i in (1,2) else 2
                                    for mask in HDR.unpack_from(encoded)[11:13]
                                    for i in range(7) if mask & (1<<i))
        else:
            (widened/name).symlink_to(src)
    if recoded!=47:
        raise ValueError('expected 47 recoded matrices')
    arms={}
    for arm,root,fmt in [('packed',a.mixed.parent,'packed'),('widened',widened,'legacy'),
                         ('baseline',a.baseline.parent,'legacy')]:
        q6=a.out/f'{arm}.q6'
        with (a.out/f'{arm}.txt').open('xb') as trace:
            p=subprocess.run([a.out/'replay',root/'x5_resident.bin',pinned_prompt,root/'engram_kv_fused.bin',
                              root/'engram_norms.bin',root/'sol11_bank.bin',fmt,q6],stdout=trace,
                             stderr=subprocess.PIPE,text=True,check=False,
                             env={**os.environ,'T64_G3_ASSETS':str(root)})
        if p.returncode:
            raise RuntimeError(f'{arm}: replay returned {p.returncode}: {p.stderr}')
        calls=int(re.fullmatch(r'packed_calls=([0-9]+)\n',p.stderr)[1])
        if calls!=(255*calls_per_position if arm=='packed' else 0) or q6.stat().st_size!=128*8192*4:
            raise ValueError(f'{arm}: wrong dispatch or Q6 size')
        trace=a.out/f'{arm}.txt'
        rows=[line.split() for line in trace.read_text().splitlines()]
        if len(rows)!=128 or any(len(row)!=9 or int(row[0])!=i for i,row in enumerate(rows)):
            raise ValueError(f'{arm}: incomplete sampler trace')
        arms[arm]=dict(trace_sha256=file_sha(trace),q6_sha256=file_sha(q6),packed_calls=calls)
    for suffix in ['q6','txt']:
        if (a.out/f'packed.{suffix}').read_bytes()!=(a.out/f'widened.{suffix}').read_bytes():
            raise ValueError(f'packed and recoded replay disagree: {suffix}')
    seq=lambda arm: [int(line.split()[2]) for line in (a.out/f'{arm}.txt').read_text().splitlines()]
    first=next((i for i,(a,b) in enumerate(zip(seq('packed'),seq('baseline'),strict=True)) if a!=b),None)
    receipt=dict(schema='tensor64.d640-native-mixed-q15-replay.v1',mixed_manifest_sha256=a.mixed_sha,
                 baseline_manifest_sha256=md['source_int4_manifest_sha256'],prompt_sha256=PROMPT_SHA,
                 source_hashes=source_hashes,arms=arms,
                 replay_sha256=file_sha(a.out/'replay'),
                 adapter_hashes={name:file_sha(HERE/name) for name in (
                     Path(__file__).name, 'd640_mixed_replay_host.h',
                     'dense_int3_q15_reference.c', 'd640_mixed_group_reference.c')},
                 baseline_first_different_sample_zero_based=first,matched_q6_values=128*8192)
    (a.out/'receipt.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='source_hashes'},indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('mixed','baseline','stage','out'):
        cli.add_argument(name,type=lambda p:Path(p).resolve())
    cli.add_argument('mixed_sha')
    main(cli.parse_args())
