#!/usr/bin/env python3
"""Create-only resident-core + unshared streamed-FFN architecture probe (no console)."""
from __future__ import annotations
import argparse,hashlib,json,os,random,shutil,struct,subprocess,tempfile,zlib
from pathlib import Path
from build_sol5_pipeline_v1 import ROOT,PRIVATE,CORE,KERNEL,PINNED,git_bytes,profile_core,sha
STREAM=ROOT/'benchmarks/n64/sol5_stream_ffn'
TASK_TMP=Path('/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign')
def aligned_append(blob,part):
    blob.extend(b'\0'*(-len(blob)%64));off=len(blob);blob.extend(part);return off,len(part)
def compact_core(b):
    if b[:8]!=b'T64E2E01' or struct.unpack_from('>I',b,8)[0]!=50:raise ValueError('expected committed L30 v1 pack')
    parts=[]
    for i in range(50):
        off,n=struct.unpack_from('>II',b,16+8*i)
        if off+n>len(b):raise ValueError('pack bounds')
        parts.append(b[off:off+n])
    # Preserve precisely one 8-row tile across all column groups, retaining token 0.
    parts[42]=b''.join(parts[42][g*1024*256:g*1024*256+256] for g in range(8))
    parts[43]=b''.join(parts[43][g*1024*2:g*1024*2+2] for g in range(8))
    out=bytearray(1024);out[:8]=b'T64SOLK1';struct.pack_into('>I',out,8,50)
    for i,part in enumerate(parts):struct.pack_into('>II',out,16+8*i,*aligned_append(out,part))
    return bytes(out)
def bank(width,seed):
    rng=random.Random(seed);b=bytearray()
    for r,c in [(width,512),(width,512),(512,width)]:
        b.extend(rng.randbytes(r*c//2))
        b.extend(b''.join(struct.pack('>H',128+rng.randrange(128)) for _ in range(r*c//512)))
    if len(b)!=3*width*512*129//256:raise ValueError('bank size')
    return bytes(b)
def hooked_core(src):
    s=profile_core(src.decode()).replace('#include "e2e_core.h"','#include "e2e_core.h"\n#include "stream_contract.h"',1)
    end='            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));'
    if s.count(end)!=1:raise ValueError('resident hook boundary')
    return (s.replace(end,end+'\n            if (!sol5_after_pass(s, r * 3 + l + 1)) return -1;')).encode()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--source-ref',default='8e73370');ap.add_argument('--export-dir',type=Path,default=PRIVATE/'e2e_L30_v1/export_v1')
    ap.add_argument('--gemv-overlay',type=Path,default=ROOT/'benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline.S')
    ap.add_argument('--sol6-gemv',action='store_true',help='build the optional SOL6 repacked-scale GEMV variant')
    ap.add_argument('--n64-inst',type=Path,default=Path.home()/'.local/share/n64-toolchain')
    a=ap.parse_args()
    if a.sol6_gemv:
        if a.gemv_overlay != ROOT/'benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline.S':
            ap.error('--sol6-gemv selects its own overlay')
        a.gemv_overlay=ROOT/'benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_sol6.S'
    subprocess.run([str(ROOT/'scripts/check_upstream_main_only.sh')],cwd=ROOT,check=True)
    ref=subprocess.check_output(['git','rev-parse',a.source_ref+'^{commit}'],cwd=ROOT,text=True).strip()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    b=(a.export_dir/'weights.bin').read_bytes();wm=json.loads((a.export_dir/'manifest.json').read_text())
    if sha(b)!=wm['blob_sha256']:raise ValueError('trained pack digest')
    assets={'core.bin':compact_core(b),'bank0.bin':bank(2048,0x5015),'bank1.bin':bank(4096,0x5016),'bank2.bin':bank(4096,0x5017)}
    for n,v in assets.items():(out/n).write_bytes(v)
    files={p:git_bytes(ref,p) for p in PINNED};files[CORE+'e2e_core.c']=hooked_core(files[CORE+'e2e_core.c'])
    # Snapshot the shared recovery implementation without changing its working files.
    recovery_names=['crash_recovery.c','crash_recovery.h','sc64aux.c','sc64aux.h']
    for name in recovery_names:files['benchmarks/n64/'+name]=(ROOT/'benchmarks/n64'/name).read_bytes()
    files[KERNEL+'rsp_scaled_i4.S']=a.gemv_overlay.read_bytes()
    for name in ['main.c','stream_contract.c','stream_contract.h','host_reference.c']:files[CORE+name]=(STREAM/name).read_bytes()
    files[CORE+'sol5_video.h']=(ROOT/'benchmarks/n64/sol5_pipeline_v1/sol5_video.h').read_bytes()
    if a.sol6_gemv:
        files[CORE+'sol6_adapter.h']=(ROOT/'benchmarks/n64/sol5_pipeline_v1/sol6_adapter.h').read_bytes()
        mk=files[CORE+'Makefile'].decode().replace('CFLAGS +=','CFLAGS += -DSOL6_GEMV=1',1)
        files[CORE+'Makefile']=mk.encode()
    mk=files[CORE+'Makefile'].decode().replace('$(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o','$(BUILD_DIR)/main.o $(BUILD_DIR)/stream_contract.o $(BUILD_DIR)/e2e_core.o')
    mk=mk.replace('$(BUILD_DIR)/fsroot/weights.bin $(BUILD_DIR)/fsroot/prompts.bin',' '.join('$(BUILD_DIR)/fsroot/'+n for n in assets))
    mk=mk.replace('$(BUILD_DIR)/main.o','$(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/main.o',1)
    mk+='\n$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c\n\t@mkdir -p $(dir $@)\n\t$(CC) $(CFLAGS) -c $< -o $@\n'
    if '--wrap=debug_assert_func_f' not in mk:mk+='\nLDFLAGS += --wrap=debug_assert_func_f\n'
    files[CORE+'Makefile']=mk.encode()
    source=out/'source';source.mkdir()
    for p,v in files.items():
        dest=source/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(v)
    for n in ['rsp_scaled_i4.S','rsp_attention_kv.S']:shutil.copyfile(source/KERNEL/n,source/CORE/n)
    chunks=[]
    for i in range(3):
        a_bank=assets[f'bank{i}.bin'];chunks.append([zlib.crc32(a_bank[j:j+65536])&0xffffffff for j in range(0,len(a_bank),65536)])
    diag=('static const unsigned sol5_bank_chunk_crc[3][49]={'+','.join('{'+','.join(hex(v)+'u' for v in c)+'}' for c in chunks)+'};\n').encode()
    files[CORE+'stream_dma_expected.h']=diag;(source/CORE/'stream_dma_expected.h').write_bytes(diag)
    host=out/'host_reference';subprocess.run(['clang','-std=c17','-O2','-fno-fast-math','-ffp-contract=off',
        str(source/CORE/'e2e_core.c'),str(source/CORE/'stream_contract.c'),str(source/CORE/'host_reference.c'),'-lm','-o',str(host)],check=True)
    print('Independent host CPU references: resident control and three inserted knowledge-layer cases',flush=True)
    cp=subprocess.run([str(host)]+[str(out/n) for n in assets],text=True,capture_output=True,check=True)
    (out/'host_reference.log').write_text(cp.stdout+cp.stderr);print(cp.stdout,flush=True)
    expected=[]
    for line in cp.stdout.splitlines():
        row=dict(x.split('=') for x in line.split(','));expected.append({'case':int(row['case']),'crc':row['crc']})
    if [x['case'] for x in expected]!=list(range(4)):raise ValueError('host reference cases')
    bank_crc=[zlib.crc32(assets[f'bank{i}.bin'])&0xffffffff for i in range(3)]
    generated=('static const unsigned sol5_case_crc[4]={'+','.join('0x'+r['crc']+'u' for r in expected)+'};\n'+
        'static const unsigned sol5_bank_crc[3]={'+','.join(hex(v)+'u' for v in bank_crc)+'};\n').encode()
    files[CORE+'stream_expected.h']=generated;(source/CORE/'stream_expected.h').write_bytes(generated)
    expected_bytes=(json.dumps({'cases':expected},indent=2)+'\n').encode();(out/'expected.json').write_bytes(expected_bytes)
    hashes={p:sha(v) for p,v in files.items()};hashes['expected.json']=sha(expected_bytes);hashes.update({n:sha(v) for n,v in assets.items()})
    fp=sha(json.dumps(hashes,sort_keys=True).encode());bid='t64rom1:sol5kn'+fp[:20]
    inst=a.n64_inst.expanduser().absolute();env=dict(os.environ,N64_INST=str(inst));env['PATH']=str(inst/'bin')+os.pathsep+env.get('PATH','')
    TASK_TMP.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='sol5-knowledge-',dir=TASK_TMP) as scratch:
        stage=Path(scratch)/'source';shutil.copytree(source,stage);work=Path(scratch)/'work';fs=work/'obj/fsroot';fs.mkdir(parents=True)
        for n,v in assets.items():(fs/n).write_bytes(v)
        rel_stage=os.path.relpath(stage,work)
        make_env=dict(env,N64_INST=os.path.relpath(inst,work))
        subprocess.run(['make','-f',str(Path(rel_stage)/CORE/'Makefile'),'-j4',f'PROJECT_ROOT={rel_stage}',f'ROM_BUILD_ID={bid}','all'],cwd=work,env=make_env,check=True)
        shutil.copytree(work,out/'native')
        for n in ['e2e_decoder_v1.z64','obj/e2e_decoder_v1.elf']:shutil.copyfile(work/n,out/Path(n).name)
    rom=out/'e2e_decoder_v1.z64';elf=out/'e2e_decoder_v1.elf'
    subprocess.run(['python3',str(ROOT/'benchmarks/n64/patch_telemetry_rom_header.py'),str(rom)],check=True)
    data=bytearray(rom.read_bytes());data[:4]=bytes.fromhex('801f0705');rom.write_bytes(data)
    meta={'schema':'tensor64-sol5-stream-ffn-build-v1','rom_build_id':bid,'rom_sha256':sha(data),'elf_sha256':sha(elf.read_bytes()),'rom_bytes':len(data),'expected_sha256':sha(expected_bytes),
        'baseline_source_commit':ref,'trained_weights_sha256':sha(b),'source_sha256':hashes,'source_fingerprint':fp,'video_heartbeat_hz':1,
        'assets':{n:{'bytes':len(v),'sha256':sha(v),'crc':f'{zlib.crc32(v)&0xffffffff:08x}'} for n,v in assets.items()},
        'contract':'full128_synthetic_KV_trained_resident_core_unit_gamma_synthetic_knowledge_no_head','passes':12,'insertion_passes':[6,12],
        'bank_widths':[2048,4096,4096],'case_bank_indices':[[],[0],[1],[1,2]],'repetitions':3,'pi':{'lat':5,'pwd':5,'pgs':15,'rls':1},
        'physical_upload_performed':False,'physical_measurement_taken':False,
        'gemv_variant':'sol6_repacked_scales_modular_carry' if a.sol6_gemv else 'baseline',
        'gcc':subprocess.check_output([str(inst/'bin/mips64-elf-gcc'),'--version'],text=True).splitlines()[0],
        'libdragon_sha256':sha((inst/'mips64-elf/lib/libdragon.a').read_bytes()),'commit_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    for name in ['main.c','stream_contract.c','stream_contract.h','host_reference.c']:
        if (STREAM/name).read_bytes()!=files[CORE+name]:raise ValueError('input changed during build')
    if a.gemv_overlay.read_bytes()!=files[KERNEL+'rsp_scaled_i4.S']:raise ValueError('overlay changed during build')
    if any((ROOT/'benchmarks/n64'/n).read_bytes()!=files['benchmarks/n64/'+n] for n in recovery_names):raise ValueError('recovery implementation changed during build')
    print(json.dumps({'build':str(out),'rom_sha256':meta['rom_sha256'],'core_bytes':len(assets['core.bin']),'bank_bytes':[len(assets[f'bank{i}.bin']) for i in range(3)]},indent=2),flush=True)
if __name__=='__main__':main()
