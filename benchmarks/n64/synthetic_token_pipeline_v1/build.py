#!/usr/bin/env python3
"""Build a private source-pinned synthetic token resource-envelope ROM."""
from pathlib import Path
import argparse,hashlib,json,math,subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
TOOL=Path('/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain')
QI=ROOT/'benchmarks/n64/q6_integrated_probe'
SHARED=[QI/n for n in ('main.c','contract.h','q6_contract.h','rsp_multipos_q6.S','oracle.json','oracle_generated.h','build_id.h','generate_inputs.c')]
SHARED += [ROOT/'benchmarks/n64'/n for n in ('crash_recovery.c','crash_recovery.h','sc64aux.c','sc64aux.h','rdram_ras_probe/t64_stack_entry.S')]
SHARED += [ROOT/'benchmarks/n64/common'/n for n in ('t64_status.c','t64_status.h')]
SHARED += [ROOT/'scripts'/n for n in ('run_rdram_probe_physical.py','sc64_live.py','sc64_lock.py','sc64_aux_control.py','check_upstream_main_only.sh')]
SHARED += [QI/'state_comparator.py']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(cmd,**kw):return subprocess.run(cmd,check=True,text=True,capture_output=True,**kw)
def identity():
    paths=[p for p in HERE.iterdir() if p.suffix in ('.c','.h','.S','.py','.md','.json') or p.name=='Makefile']+SHARED
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve()
    if out.exists():raise SystemExit('create-only build directory already exists')
    out.mkdir(parents=True);obj=out/'obj';obj.mkdir()
    plans=[]
    for family in ('f2','f3'):
        path=ROOT/f'codesign/candidates/n64-native-v1/{family}/candidate.json';j=json.loads(path.read_text());macs=0
        for op in j['operations']:
            if op['role'] in ('router_scores','embedding_lookup'):continue
            s=op['shape'];macs+=op['invocations_per_token']*s.get('matrix_elements',s.get('rows',0)*s.get('columns',0))
        derived=j['derived_accounting'];plans.append({'family':family,'source_sha256':sha(path),'source_path':str(path),'source_context':j['architecture']['context_length'],'pilot_hot_context':256,'layers':j['architecture']['logical_layer_count'],'logical_matrix_macs':macs,'rsp_tiles':math.ceil(macs/16384),'source_stream_bytes':derived['steady_state_cartridge_bytes_per_token'],'pi_tiles':math.ceil(derived['steady_state_cartridge_bytes_per_token']/8192),'rdram_source_highwater':derived['max_context_resident_plus_transient_bytes']})
    header='#include <stdint.h>\n'
    for field,cname in [('layers','stp_layers'),('pi_tiles','stp_pi_tiles'),('rsp_tiles','stp_rsp_tiles')]:
        header+=f'static const unsigned {cname}[2]={{'+','.join(str(p[field]) for p in plans)+'};\n'
    (obj/'stp_plan.h').write_text(header)
    run(['cc','-std=c11','-O2',str(QI/'generate_inputs.c'),'-o',str(obj/'inputs')])
    run([str(obj/'inputs'),str(obj/'weights.bin'),str(QI/'oracle.json'),str(obj/'oracle_generated.h')])
    run(['cc','-std=c11','-O2','-fno-fast-math','-ffp-contract=off','-I'+str(HERE),'-I'+str(obj),str(HERE/'host_reference.c'),'-o',str(obj/'host_reference')])
    stdout=run([str(obj/'host_reference')]).stdout;(out/'host_reference.txt').write_text(stdout)
    expected={};routes={}
    for line in stdout.splitlines():
        f,rep,value,route=line.split();expected[int(f),int(rep)]=int(value,16);routes[int(f),int(rep)]=int(route,16)
    assert len(expected)==6
    (obj/'stp_expected.h').write_text('static const uint32_t stp_expected[2][3]={'+','.join('{'+','.join('0x%08xu'%expected[f,r] for r in range(3))+'}' for f in range(2))+'};\n')
    sources=identity();source_id=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    (obj/'stp_build_id.h').write_text('#define STP_BUILD_ID "'+source_id+'"\n')
    process=subprocess.run(['make','-C',str(out),'-f',str(HERE/'Makefile'),'all'],text=True,capture_output=True)
    (out/'build.log').write_text(process.stdout+process.stderr)
    if process.returncode:raise SystemExit('build failed; see '+str(out/'build.log'))
    rom=bytearray((out/'synthetic_token_base.z64').read_bytes())
    if len(rom)>0x100000:raise SystemExit('code reaches weight bank')
    rom.extend(bytes(0x400000-len(rom)));rom[0x100000:0x120000]=(obj/'weights.bin').read_bytes();rom[0x3b:0x3e]=b'NZL'
    (out/'synthetic_token.z64').write_bytes(rom)
    nm=run([str(TOOL/'bin/mips64-elf-nm'),'-n',str(obj/'synthetic_token_base.elf')]).stdout
    (out/'linked_symbols.txt').write_text(nm);symbols={line.split()[-1]:int(line.split()[0],16) for line in nm.splitlines() if len(line.split())==3}
    if symbols.get('t64_stack_entry')!=0x80000400 or symbols.get('end',0xffffffff)>=0x80180000:raise SystemExit('layout or stack/heap reserve mismatch')
    manifest={'schema':'tensor64-synthetic-token-resource-envelope-v1','domain':'HOST','source_commit':run(['git','-C',str(ROOT),'rev-parse','HEAD']).stdout.strip(),'build_id':source_id,'sources':sources,'plans':plans,'expected':[{'family':f,'rep':r,'result':'%08x'%expected[f,r],'route_hash':'%08x'%routes[f,r]} for f in range(2) for r in range(3)],'rom_sha256':sha(out/'synthetic_token.z64'),'elf_sha256':sha(obj/'synthetic_token_base.elf'),'rom_bytes':len(rom),'capture_mutable_interval':[0x200000,0x200200],'stack_entry':symbols['t64_stack_entry'],'static_end':symbols['end'],'pinned_arena':[0x80400000,0x80400000+2457600],'hot_kv_bytes':5*256*64*2,'models_are_untrained':True,'repetitions':3,'rows':24,'physical_measurement_performed':False,'limitations':['Uniform layer allocation of manifest totals, not the exact matrix dependency DAG.','Corrected production Q6 kernel uses 32x512 INT4 tiles; mixed-precision per-matrix formats are not emulated.','Sixteen distinct weight banks replayed to match aggregate bytes; this is not capacity or route-locality proof.','Real 256-slot K/V scans and four-way routing; linear positive integer attention, not softmax.','No complete logits head, trained quality or coherent text. Synthetic token rate is not actual LM generation.','PI fast tuple 5/4/15/0 restored to captured boot values.']}
    for name in ('main.c','cpu_contract.h','host_reference.c','Makefile','rsp_multipos_q6.S','build.py'):(out/name).write_bytes((HERE/name).read_bytes())
    for rel in sources:
        target=out/'source'/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/rel).read_bytes())
    manifest['toolchain_sha256']={str(TOOL/n):sha(TOOL/n) for n in ('bin/mips64-elf-gcc','bin/mips64-elf-as','include/n64.mk','mips64-elf/lib/libdragon.a','mips64-elf/lib/n64.ld')}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({k:manifest[k] for k in ('build_id','rom_sha256','rom_bytes','static_end','hot_kv_bytes','plans')},indent=2))
if __name__=='__main__':main()
