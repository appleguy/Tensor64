#!/usr/bin/env python3
"""Create-only SOL5 full-context probe from pinned SOL4 inputs; no console access."""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,struct,subprocess,tempfile,zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working/t64q1')
CORE='benchmarks/n64/e2e_decoder_v1/'
KERNEL='benchmarks/n64/kernels/'
N64='benchmarks/n64/'
HARNESS=ROOT/'benchmarks/n64/sol5_pipeline_v1/main.c'
KERNEL_NAMES=['t64_kernels.h','gemv_i4.c','norm_quant.c','swiglu.c','rope.c','attn_gqa.c',
              'head_argmax.c','kv_store.c','utils.c','rsp_scaled_i4.S','rsp_attention_kv.S']
PINNED=[CORE+n for n in ['Makefile','e2e_core.c','e2e_core.h','host_test.c']]+[
    KERNEL+n for n in KERNEL_NAMES]+[N64+n for n in ['hardware_telemetry.c','hardware_telemetry.h','sc64aux.c','sc64aux.h','rsp/gemv_i4.h']]

def sha(b):return hashlib.sha256(b).hexdigest()
def git_bytes(ref,path):return subprocess.check_output(['git','show',ref+':'+path],cwd=ROOT)

def profile_core(src):
    """Change timing boundaries only; preserve every numerical operation."""
    for suffix,gamma,target in [('attn','attn_norm[l]','s->n'),('ffn','ffn_norm[l]','s->n')]:
        old=(f'            t64_quant tq_{suffix} = {{s->quant.act, s->quant.sums, 0.0f, E_D}};\n'
             f'            TICK(s, S_NORM, ok = t64_norm_quant(s->x, m->{gamma}, E_D, &tq_{suffix}, {target}));\n'
             f'            s->quant.scale = tq_{suffix}.scale;')
        new=(f'            TICK(s, S_NORM, {{\n'
             f'                t64_quant tq_{suffix} = {{s->quant.act, s->quant.sums, 0.0f, E_D}};\n'
             f'                ok = t64_norm_quant(s->x, m->{gamma}, E_D, &tq_{suffix}, {target});\n'
             f'                s->quant.scale = tq_{suffix}.scale;\n'
             f'            }});')
        if src.count(old)!=1:raise ValueError('pinned norm scope differs: '+suffix)
        src=src.replace(old,new)
    old=('        t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};\n'
         '        TICK(s, S_NORM, ok = t64_norm_quant(s->x, m->final_norm, E_D, &tq_final, s->n));\n'
         '        q->scale = tq_final.scale;')
    new=('        TICK(s, S_NORM, {\n'
         '            t64_quant tq_final = {q->act, q->sums, 0.0f, E_D};\n'
         '            ok = t64_norm_quant(s->x, m->final_norm, E_D, &tq_final, s->n);\n'
         '            q->scale = tq_final.scale;\n'
         '        });')
    if src.count(old)!=1:raise ValueError('pinned final norm scope differs')
    src=src.replace(old,new)
    for old,new in [
        ('            for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + se[d];',
         '            TICK(s, S_EMBED, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + se[d]);'),
        ('            for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d];',
         '            TICK(s, S_ACT, for (unsigned d = 0; d < E_D; d++) s->x[d] = s->x[d] + s->o[d]);')]:
        if src.count(old)!=1:raise ValueError('pinned untimed vector loop differs')
        src=src.replace(old,new)
    return src

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--source-ref',default='8e73370')
    ap.add_argument('--kernel-source',choices=['pinned','working'],default='pinned')
    ap.add_argument('--gemv-overlay',type=Path,help='explicit alternate library-ABI GEMV overlay')
    ap.add_argument('--oracle-cache',type=Path,help='reuse exact same committed-core/weights/prompt CPU results')
    ap.add_argument('--export-dir',type=Path,default=PRIVATE/'e2e_L30_v1/export_v1')
    ap.add_argument('--prompts',type=Path,default=PRIVATE/'e2e_L30_v1/prompts_v1.json')
    ap.add_argument('--n64-inst',type=Path,default=Path.home()/'.local/share/n64-toolchain')
    a=ap.parse_args()
    subprocess.run([str(ROOT/'scripts/check_upstream_main_only.sh')],cwd=ROOT,check=True)
    ref=subprocess.check_output(['git','rev-parse',a.source_ref+'^{commit}'],cwd=ROOT,text=True).strip()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    original={p:git_bytes(ref,p) for p in PINNED};files=dict(original)
    original_core=files[CORE+'e2e_core.c']
    files[CORE+'e2e_core.c']=profile_core(original_core.decode()).encode()
    files[CORE+'main.c']=HARNESS.read_bytes()
    if a.kernel_source=='working':
        for n in KERNEL_NAMES:files[KERNEL+n]=(ROOT/KERNEL/n).read_bytes()
    if a.gemv_overlay:files[KERNEL+'rsp_scaled_i4.S']=a.gemv_overlay.read_bytes()
    weights=(a.export_dir/'weights.bin').read_bytes()
    wm=json.loads((a.export_dir/'manifest.json').read_text())
    if sha(weights)!=wm['blob_sha256']:raise ValueError('weights digest differs')
    prompts=json.loads(a.prompts.read_text())
    for p in prompts['prompts']:
        ids=p['ids'];p['ids']=(ids*((128+len(ids)-1)//len(ids)))[:128]
        p['name']+='_full128';p['fixture']='repeated_locked_prefix_not_quality_eval'
    pbin=b'T64PRM01'+struct.pack('>II',len(prompts['prompts']),1)
    for p in prompts['prompts']:
        body=b''.join(struct.pack('>H',x) for x in p['ids'])
        pbin+=struct.pack('>I',128)+body
    hashes={p:sha(b) for p,b in files.items()}
    hashes['weights.bin']=sha(weights);hashes['prompts.bin']=sha(pbin)
    fingerprint=sha(json.dumps(hashes,sort_keys=True).encode());bid='t64rom1:e2e'+fingerprint[:20]
    inst=a.n64_inst.resolve();env=dict(os.environ,N64_INST=str(inst));env['PATH']=str(inst/'bin')+os.pathsep+env.get('PATH','')
    source=out/'source';source.mkdir()
    for p,b in files.items():
        dest=source/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
    # Use library overlays, staged beside the harness as required by n64.mk.
    for n in ['rsp_scaled_i4.S','rsp_attention_kv.S']:shutil.copyfile(source/KERNEL/n,source/CORE/n)
    work=out/'native';work.mkdir()
    fs=work/'obj/fsroot';fs.mkdir(parents=True);(fs/'weights.bin').write_bytes(weights);(fs/'prompts.bin').write_bytes(pbin)
    # Native make cannot parse SOURCE_DIR paths containing spaces.
    with tempfile.TemporaryDirectory(prefix='sol5-native-') as scratch:
        stage=Path(scratch)/'source';shutil.copytree(source,stage)
        tempwork=Path(scratch)/'work';shutil.copytree(work,tempwork)
        subprocess.run(['make','-f',str(stage/CORE/'Makefile'),'-j4',f'PROJECT_ROOT={stage}',f'ROM_BUILD_ID={bid}','all'],cwd=tempwork,env=env,check=True)
        shutil.copytree(tempwork,work,dirs_exist_ok=True)
        for name in ['e2e_decoder_v1.z64','obj/e2e_decoder_v1.elf']:shutil.copyfile(tempwork/name,out/Path(name).name)
    rom=out/'e2e_decoder_v1.z64';elf=out/'e2e_decoder_v1.elf'
    subprocess.run(['python3',str(ROOT/'benchmarks/n64/patch_telemetry_rom_header.py'),str(rom)],check=True)
    data=bytearray(rom.read_bytes());data[:4]=bytes.fromhex('801f0705');rom.write_bytes(data)
    woff=data.find(weights[:1024])
    if woff<0 or data.find(weights[:1024],woff+1)>=0:raise ValueError('nonunique weights ROM offset')
    meta={'schema':'tensor64-e2e-decoder-build-v1','rom_build_id':bid,'rom_sha256':sha(data),
        'elf_sha256':sha(elf.read_bytes()),'rom_bytes':len(data),'weights_rom_offset':woff,
        'weights_sha256':sha(weights),'weights_crc32':f'{zlib.crc32(weights)&0xffffffff:08x}',
        'prompts_sha256':sha(pbin),'prompts_crc32':f'{zlib.crc32(pbin)&0xffffffff:08x}',
        'n_prompts':len(prompts['prompts']),'gen_tokens':1,'ffn':1024,'loops':4,
        'checkpoint_sha256':wm['checkpoint_sha256'],'source_sha256':hashes,'source_fingerprint':fingerprint,
        'baseline_source_commit':ref,'kernel_source':a.kernel_source,'harness':'sol5_full_context_v1',
        'gemv_overlay_origin':str(a.gemv_overlay.resolve()) if a.gemv_overlay else KERNEL+'rsp_scaled_i4.S@'+ref,
        'profile_contract':{'norm':'fused_rmsnorm_quant_including_setup_and_scale_handoff','quant':'standalone_only',
            'embed':'token_plus_step_embeddings','act':'swiglu_plus_both_residuals'},
        'physical_upload_performed':False,'physical_measurement_taken':False,'full_context':128,
        'aux_policy':'IRQ and explicit polls between all prefill/decode tokens and in terminal idle',
        'commit_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    meta['gcc']=subprocess.check_output([str(inst/'bin/mips64-elf-gcc'),'--version'],text=True).splitlines()[0]
    meta['n64_mk_sha256']=sha((inst/'include/n64.mk').read_bytes())
    meta['libdragon_sha256']=sha((inst/'mips64-elf/lib/libdragon.a').read_bytes())
    meta['cflags']='-O2 -fno-fast-math -ffp-contract=off'
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    (out/'prompts.json').write_text(json.dumps(prompts,indent=2)+'\n')
    # Independent CPU oracle uses the unmodified committed core, not the timing patch.
    hostsrc=source/CORE/'reference_core.c';hostsrc.write_bytes(original_core)
    host=out/'host_reference'
    subprocess.run(['clang','-std=c17','-O2','-fno-fast-math','-ffp-contract=off',str(hostsrc),str(source/CORE/'host_test.c'),'-lm','-o',str(host)],check=True)
    expected={'blob_sha256':sha(weights),'results':[],'oracle':'unmodified_committed_SOL4_C_CPU_backend','source_commit':ref}
    cached=json.loads(a.oracle_cache.read_text()) if a.oracle_cache else None
    if cached is not None:
        if cached['blob_sha256']!=sha(weights) or cached['source_commit']!=ref or [p['ids'] for p in cached['results']]!=[p['ids'] for p in prompts['prompts']]:
            raise ValueError('CPU oracle cache input/contract mismatch')
    for i,p in enumerate(prompts['prompts']):
        if cached is not None:
            expected['results'].append(cached['results'][i]);continue
        ids=out/f'prompt_{i}.txt';ids.write_text(' '.join(map(str,p['ids']))+'\n')
        print(f'Host full-context reference {i+1}/{len(prompts["prompts"])}: {p["name"]}',flush=True)
        cp=subprocess.run([str(host),str(a.export_dir/'weights.bin'),str(ids),'1'],text=True,capture_output=True,check=True)
        (out/f'host_reference_{i}.log').write_text(cp.stdout+cp.stderr)
        rows=[line.split() for line in cp.stdout.splitlines()]
        if len(rows)!=1:raise ValueError('host oracle output count')
        expected['results'].append({'name':p['name'],'ids':p['ids'],'tokens':[int(rows[0][0])],'logit_crc32':[rows[0][1]]})
    (out/'expected.json').write_text(json.dumps(expected,indent=2)+'\n')
    if HARNESS.read_bytes()!=files[CORE+'main.c']:raise ValueError('harness changed while building')
    if a.gemv_overlay and a.gemv_overlay.read_bytes()!=files[KERNEL+'rsp_scaled_i4.S']:raise ValueError('GEMV overlay changed while building')
    if a.kernel_source=='working' and any((ROOT/KERNEL/n).read_bytes()!=files[KERNEL+n] for n in KERNEL_NAMES):raise ValueError('working kernels changed during build')
    print(json.dumps({'build':str(out),'rom_sha256':meta['rom_sha256'],'build_id':bid,'expected':str(out/'expected.json')},indent=2),flush=True)

if __name__=='__main__':main()
