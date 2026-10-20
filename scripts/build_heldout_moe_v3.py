#!/usr/bin/env python3
"""Create the held-out MoE v3 ROM (top-2 small experts, wide expert, cheap cache maintenance), random assets and exact host oracle."""
from __future__ import annotations
import argparse, hashlib, json, os, random, shutil, struct, subprocess, sys, zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working/t64q1')
OWN=ROOT/'benchmarks/n64/heldout_moe_v3'
NAME='heldout_moe_v3'
CORE='benchmarks/n64/e2e_decoder_v1/'
KERNEL='benchmarks/n64/kernels/'
N64='benchmarks/n64/'
REQUIRED=['Makefile','e2e_core.c','e2e_core.h']
PINNED=[CORE+n for n in REQUIRED]+[KERNEL+n for n in ['t64_kernels.h','gemv_i4.c','norm_quant.c','swiglu.c','rope.c','attn_gqa.c','head_argmax.c','kv_store.c','utils.c','rsp_scaled_i4.S','rsp_attention_kv.S']]+[N64+n for n in ['hardware_telemetry.c','hardware_telemetry.h','sc64aux.c','sc64aux.h','crash_recovery.c','crash_recovery.h','rsp/gemv_i4.h','sd_probe_geometry.h']]
EXPERT_COUNT=8
F_SMALL,F_WIDE=256,768   # expert hidden widths of the t2 (top-2) and x3w (top-1) families
CASES=('ctrl_resident','t2_moe8','t2_moe8_cr','x3w_moe8')
def bank_bytes(f_e:int)->int:
    return 2*(f_e*512//2+f_e*512//32)+(512*f_e//2+512*f_e//32)
EXPERT_BYTES={'t2_':bank_bytes(F_SMALL),'w_':bank_bytes(F_WIDE)}
TICK_HZ=46875000

def sha(b:bytes)->str:return hashlib.sha256(b).hexdigest()
def git_bytes(ref:str,path:str)->bytes:return subprocess.check_output(['git','show',ref+':'+path],cwd=ROOT)
def aligned_append(blob:bytearray,part:bytes):
    blob.extend(b'\0'*(-len(blob)%64));off=len(blob);blob.extend(part);return off,len(part)

def cart_layout(rom:bytes,dfs:bytes,code:bytes,sym:bytes,asset_names:list[str])->dict:
    toc_positions=[i for i in range(len(rom)) if rom.startswith(b'TOC0',i)]
    if len(toc_positions)!=1:raise ValueError('expected one n64tool TOC')
    toc=toc_positions[0]
    magic,toc_size,entry_size,count=struct.unpack_from('>4sIII',rom,toc)
    if (magic,toc_size,entry_size)!=(b'TOC0',1024,64) or count!=3:raise ValueError('unexpected ROM TOC')
    files={}
    for i in range(count):
        off=struct.unpack_from('>I',rom,toc+16+i*entry_size)[0]
        name=rom[toc+20+i*entry_size:toc+16+(i+1)*entry_size].split(b'\0',1)[0].decode()
        if name in files:raise ValueError('duplicate ROM TOC filename')
        files[name]=off
    dfs_names=[n for n in files if n.endswith('.dfs')]
    code_names=[n for n in files if n.endswith('.elf.stripped')]
    sym_names=[n for n in files if n.endswith('.elf.sym')]
    if not (len(dfs_names)==len(code_names)==len(sym_names)==1):raise ValueError('ROM TOC content set')
    dfs_off,code_off,sym_off=(files[dfs_names[0]],files[code_names[0]],files[sym_names[0]])
    if rom[code_off:code_off+len(code)]!=code or rom[sym_off:sym_off+len(sym)]!=sym or rom[dfs_off:dfs_off+len(dfs)]!=dfs:
        raise ValueError('ROM TOC file bytes mismatch')
    if len(dfs)<256 or dfs[4:8]!=b'\xff\xff\xff\xff' or not dfs[8:252].startswith(b'DragonFS 2.0'):
        raise ValueError('unexpected DragonFS root record')
    lookup_off=struct.unpack_from('>I',dfs,252)[0]
    lookup_size=struct.unpack_from('>I',dfs,0)[0]
    if lookup_off+8>len(dfs):raise ValueError('DragonFS lookup outside image')
    nfiles,path_base=struct.unpack_from('>II',dfs,lookup_off)
    if lookup_size!=8+nfiles*16 or lookup_off+lookup_size>len(dfs) or path_base>=len(dfs):
        raise ValueError('DragonFS lookup geometry invalid')
    ranges={}
    for i in range(nfiles):
        path_hash,path_ofs,data_ofs,size=struct.unpack_from('>IIII',dfs,lookup_off+8+i*16)
        path_len=path_ofs>>20; rel=path_ofs&0xfffff
        if not path_len or path_base+rel+path_len>len(dfs) or data_ofs+size>len(dfs):raise ValueError('DragonFS entry outside image')
        name=dfs[path_base+rel:path_base+rel+path_len].split(b'\0',1)[0].decode()
        if name in ranges:raise ValueError('duplicate DFS asset')
        start=dfs_off+data_ofs
        ranges[name]={'start':start,'end':start+size,'bytes':size,
                      'sha256':sha(rom[start:start+size]),'path_hash':path_hash}
    if set(ranges)!=set(asset_names):raise ValueError('DFS assets differ from build asset list')
    code_end=code_off+len(code);sym_end=sym_off+len(sym);dfs_end=dfs_off+len(dfs)
    if not (toc+toc_size<=code_off<=code_end<=sym_off<=sym_end<=dfs_off<=dfs_end<=len(rom)):
        raise ValueError('ROM ranges overlap or exceed image')
    limit=0x3fe0000
    if len(rom)>limit:raise ValueError('ROM image exceeds cart SDRAM limit')
    return {'address_base':'0x10000000','cart_limit_bytes':limit,'cart_limit_hex':'0x3fe0000',
        'rom_header_and_ipl3':[0,toc],'toc':[toc,toc+toc_size],
        'rom_code_data':[code_off,code_end],'rom_symbols':[sym_off,sym_end],
        'dfs_image':[dfs_off,dfs_end],'dfs_assets':ranges,'rom_image':[0,len(rom)],
        'free_cart_sdram':[len(rom),limit],
        'save_area':'SRAM telemetry/save is a separate cartridge resource, outside the ROM SDRAM address range.'}

def core_shape(src:str)->str:
    src=src.replace('static const unsigned MROWS[E_NMAT] = {512, 128, 128, 512, E_F, E_F, 512};\nstatic const unsigned MCOLS[E_NMAT] = {512, 512, 512, 512, 512, 512, E_F};',
        'static const unsigned MROWS_FIXED[E_NMAT] = {512, 128, 128, 512, 0, 0, 512};\nstatic const unsigned MCOLS_FIXED[E_NMAT] = {512, 512, 512, 512, 512, 512, 0};')
    src=src.replace('bool e_model_load(e_model *m, const uint8_t *b, size_t len) {','bool e_model_load_width(e_model *m, const uint8_t *b, size_t len, unsigned ffn) {',1)
    loader='bool e_model_load_width(e_model *m, const uint8_t *b, size_t len, unsigned ffn) {'
    if src.count(loader)!=1:raise ValueError('dynamic loader signature')
    src=src.replace(loader,loader+'\n    if (ffn != 256 && ffn != 512 && ffn != 1024) return false;\n    m->ffn = ffn;',1)
    src=src.replace('w->rows = MROWS[k]; w->cols = MCOLS[k];','w->rows = (k == M_WG || k == M_WU) ? ffn : MROWS_FIXED[k];\n            w->cols = (k == M_WD) ? ffn : MCOLS_FIXED[k];',1)
    marker='void e_model_set_engram_tables(e_model *m, const uint8_t *blob, uint32_t cart_base) {'
    if src.count(marker)!=1:marker='int e_code(const e_mat *m, unsigned r, unsigned c) {'
    if src.count(marker)!=1:raise ValueError('dynamic loader insertion boundary')
    src=src.replace(marker,'bool e_model_load(e_model *m, const uint8_t *b, size_t len) { return e_model_load_width(m,b,len,E_F); }\n\n'+marker,1)
    step=src.index('int e_step(')
    first=src.index('            TICK(s, S_NORM, {',step)
    ffn=src.index('            TICK(s, S_NORM, {',first+1)
    end_marker='            if (m->is_v2 && r == 0 && l == 0) {'
    if end_marker in src[ffn:]:end=src.index(end_marker,ffn)
    else:
        end_marker='            TICK(s, S_ACT, t64_vec_add(s->x, s->down, E_D));'
        if src.count(end_marker)!=1:raise ValueError('FFN residual insertion boundary')
        end=src.index(end_marker,ffn)+len(end_marker)
    body=src[ffn:end]
    body=body.replace('t64_swiglu(s->gate, s->up, E_F, s->ff);','t64_swiglu(s->gate, s->up, m->ffn, s->ff);')
    new=('            int override = be->ffn_override ? be->ffn_override(be->extension_ctx,m,s,be,l,r) : 0;\n'
         '            if (override < 0) return -1;\n'
         '            if (override == 0) {\n'+body+'            }\n'
         '            if (be->after_layer && !be->after_layer(be->extension_ctx,m,s,l,r)) return -1;\n')
    src=src[:ffn]+new+src[end:]
    return src

def core_header(src:bytes)->bytes:
    s=src.decode()
    s=s.replace('typedef struct e_backend {','typedef struct e_state e_state;\ntypedef struct e_backend {',1)
    s=s.replace('typedef struct {\n    float x[E_D], n[E_D]', 'struct e_state {\n    float x[E_D], n[E_D]',1)
    s=s.replace('    uint32_t (*clock)(void);\n    uint64_t ticks[S_NSTAGE];', '    uint32_t (*clock)(void);\n    uint64_t ticks[S_NSTAGE];',1)
    s=s.replace('    int32_t q6_mid[128] __attribute__((aligned(16)));\n} e_state;','    int32_t q6_mid[128] __attribute__((aligned(16)));\n};',1)
    s=s.replace('\n} e_state;','\n};',1)
    extra=('    void *extension_ctx;\n'
           '    int (*ffn_override)(void *ctx, const e_model *m, e_state *s, const struct e_backend *be,\n'
           '                        unsigned layer, unsigned loop);\n'
           '    bool (*after_layer)(void *ctx, const e_model *m, e_state *s, unsigned layer, unsigned loop);\n')
    if 'void (*cart_read)' in s:
        s=s.replace('    void (*cart_read)(void *ctx, void *dst, uint32_t cart_addr, size_t bytes);\n} e_backend;',
                    '    void (*cart_read)(void *ctx, void *dst, uint32_t cart_addr, size_t bytes);\n'+extra+'} e_backend;',1)
    else:
        s=s.replace('    void (*sync_out)(void *ctx, const void *ptr, size_t bytes);\n} e_backend;',
                    '    void (*sync_out)(void *ctx, const void *ptr, size_t bytes);\n'+extra+'} e_backend;',1)
    s=s.replace('typedef struct {\n    e_mat w[E_LAYERS][E_NMAT];','typedef struct {\n    unsigned ffn;\n    e_mat w[E_LAYERS][E_NMAT];',1)
    s=s.replace('bool e_model_load(e_model *m, const uint8_t *blob, size_t len);','bool e_model_load(e_model *m, const uint8_t *blob, size_t len);\nbool e_model_load_width(e_model *m, const uint8_t *blob, size_t len, unsigned ffn);',1)
    return s.encode()

def core_source(src:bytes)->bytes:
    if str(ROOT/'scripts') not in sys.path:sys.path.insert(0,str(ROOT/'scripts'))
    from build_sol5_pipeline_v1 import profile_core
    return core_shape(profile_core(src.decode())).encode()

def expert_bank(seed:int,f_e:int=F_SMALL)->bytes:
    rng=random.Random(seed);out=bytearray()
    for rows,cols in ((f_e,512),(f_e,512),(512,f_e)):
        out.extend(rng.randbytes(rows*cols//2))
        scales=b''.join(struct.pack('>H',128+rng.randrange(128)) for _ in range(rows*cols//512))
        out.extend(scales*8)  # first copy is consumed by tile scales; seven copies match the SIM byte convention.
    if len(out)!=bank_bytes(f_e):raise ValueError('expert bank length')
    return bytes(out)

def router_blob(seed:int)->bytes:
    rng=random.Random(seed)
    return bytes((rng.randrange(9)-4)&255 for _ in range(3*EXPERT_COUNT*512))

def prompt_blob(path:Path,prompt_tokens:int=123,gen_tokens:int=6):  # context 128: prompt_tokens-1 prefill steps + gen_tokens decode steps <= 128
    obj=json.loads(path.read_text());ps=obj['prompts'];out=bytearray(b'T64PRM01'+struct.pack('>II',len(ps),gen_tokens))
    converted=[]
    for p in ps:
        ids=(p['ids']*((prompt_tokens+len(p['ids'])-1)//len(p['ids'])))[:prompt_tokens]
        converted.append({'name':p['name'],'ids':ids})
        body=b''.join(struct.pack('>H',x) for x in ids);out.extend(struct.pack('>I',prompt_tokens)+body)
        if len(body)&3:out.extend(b'\0'*(4-len(body)%4))
    return bytes(out),converted

def make_expected_header(rows,prompt_count,reps=3,gen=6,prompt_len=123):
    names={n:i for i,n in enumerate(CASES)}
    table=[[[None for _ in range(gen)] for _ in range(prompt_count)] for _ in range(4)]
    observed={}
    for row in rows:
        c=names[row['case']];p=int(row['prompt']);j=int(row['gen'])
        if p>=prompt_count or j>=gen:continue
        key=(c,p,j);value={'id':int(row['id']),'vector_crc':int(row['vector_crc'],16),'logit_crc':int(row['logit_crc'],16)}
        if key in observed and observed[key]!=value:raise ValueError('repetitions differ in offline host oracle')
        observed[key]=value;table[c][p][j]=value
    for c in range(4):
        for p in range(prompt_count):
            for j in range(gen):
                if table[c][p][j] is None:raise ValueError('missing host output row')
    lines=['#ifndef T64_HELDOUT_EXPECTED_H','#define T64_HELDOUT_EXPECTED_H','typedef struct { unsigned id, vector_crc, logit_crc; } heldout_expected_record;',f'#define HELDOUT_PROMPT_COUNT {prompt_count}',f'#define T64_MOE_REPS {reps}',f'#define T64_MOE_PROMPTS {prompt_count}',f'#define T64_MOE_GEN {gen}',f'#define T64_MOE_PROMPT_LEN {prompt_len}',f'static const heldout_expected_record heldout_expected[4][{reps}][{prompt_count}][{gen}] = {{']
    for c in range(4):
        lines.append(' {')
        for r in range(reps):
            lines.append('  {')
            for p in range(prompt_count):
                vals=[]
                for j in range(gen):
                    x=table[c][p][j];vals.append('{%du,0x%08xu,0x%08xu}'%(x['id'],x['vector_crc'],x['logit_crc']))
                lines.append('   {'+','.join(vals)+'},')
            lines.append('  },')
        lines.append(' },')
    lines+=['};','#endif','']
    return '\n'.join(lines).encode()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--source-ref',default='8e73370');ap.add_argument('--prompts-file',dest='prompts_file',type=Path,default=PRIVATE/'e2e_L30_v1/prompts_v1.json')
    ap.add_argument('--n64-inst',type=Path,default=Path('/Users/tech/.local/share/n64-toolchain'))
    ap.add_argument('--reps',type=int,default=3,help='interleaved repetitions per session (T64_MOE_REPS), 1..3')
    ap.add_argument('--prompts',dest='prompt_count',type=int,default=5,help='prompts per session (T64_MOE_PROMPTS), 1..5')
    ap.add_argument('--gen',type=int,default=6,help='generated tokens per prompt (T64_MOE_GEN), 1..16')
    a=ap.parse_args()
    if not 1<=a.reps<=3:raise ValueError('--reps must be in 1..3')
    if not 1<=a.prompt_count<=5:raise ValueError('--prompts must be in 1..5')
    if not 1<=a.gen<=16:raise ValueError('--gen must be in 1..16')
    subprocess.run(['bash',str(ROOT/'scripts/check_upstream_main_only.sh')],cwd=ROOT,check=True)
    if ' ' in str(a.output):raise ValueError('build output path must be under a visible NVM path without spaces for the libdragon make rules')
    ref=subprocess.check_output(['git','rev-parse',a.source_ref+'^{commit}'],cwd=ROOT,text=True).strip()
    out=a.output;out.mkdir(parents=True,exist_ok=False);assets={}
    for width,seed in ((1024,0xc003),(512,0xc512),(256,0xc256)):
        sub=out/f'gen_f{width}';subenv=dict(os.environ,T64_E2E_F=str(width),T64_E2E_LOOPS='4')
        subprocess.run([sys.executable,str(ROOT/'experiments/t64_quality/e2e_decoder_v1/make_synthetic_blob_v1.py'),'--seed',str(seed),'--output',str(sub)],env=subenv,cwd=ROOT,check=True)
        assets[f'weights{width}.bin']=(sub/'weights.bin').read_bytes()
    prompt_len=129-a.gen
    prompt_bytes,prompts=prompt_blob(a.prompts_file,prompt_tokens=prompt_len,gen_tokens=a.gen);assets['prompts.bin']=prompt_bytes;assets['router.bin']=router_blob(0xc0ffee)
    bank_hashes={}
    for prefix,f_e,base in (('t2_',F_SMALL,0xc100),('w_',F_WIDE,0xc400)):
        for l in range(3):
            for e in range(EXPERT_COUNT):
                data=expert_bank(base+l*100+e,f_e);name=f'{prefix}l{l}_e{e:02d}.bin';assets[name]=data;bank_hashes[name]=sha(data)
    for name,data in assets.items():(out/name).write_bytes(data)
    files={p:git_bytes(ref,p) for p in PINNED}
    files[CORE+'e2e_core.h']=core_header(files[CORE+'e2e_core.h'])
    files[CORE+'e2e_core.c']=core_source(files[CORE+'e2e_core.c'])
    files[CORE+'main.c']=(OWN/'main.c').read_bytes()
    OWNREL='benchmarks/n64/'+NAME+'/'
    for n in ('moe_contract.h','moe_contract.c','host_reference.c','slot_test.c'):
        files[OWNREL+n]=(OWN/n).read_bytes()
    for name in ['hardware_telemetry.c','hardware_telemetry.h','sc64aux.c','sc64aux.h','crash_recovery.c','crash_recovery.h']:
        files['benchmarks/n64/'+name]=(ROOT/'benchmarks/n64'/name).read_bytes()
    files[KERNEL+'rsp_scaled_i4.S']=(ROOT/'benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline_cached_wait.S').read_bytes()  # frozen-plan SOL5 profile, as ROM A / X5 / v2.3
    for name,data in files.items():
        dest=out/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
    for n in ['rsp_scaled_i4.S','rsp_attention_kv.S']:
        shutil.copyfile(out/'source'/KERNEL/n,out/'source'/CORE/n)
    mk=files[CORE+'Makefile'].decode()
    mk=mk.replace('CFLAGS += -I$(SOURCE_DIR)', 'CFLAGS += -I$(SOURCE_DIR) -I$(PROJECT_ROOT)/benchmarks/n64/'+NAME)
    # link order main.o e2e_core.o moe_contract.o ..., as v2.3 (I-cache layout)
    mk=mk.replace('OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o', 'OBJS = $(BUILD_DIR)/main.o $(BUILD_DIR)/e2e_core.o $(BUILD_DIR)/moe_contract.o')
    mk=mk.replace('$(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/rsp_scaled_i4.o', '$(BUILD_DIR)/sc64aux.o $(BUILD_DIR)/crash_recovery.o $(BUILD_DIR)/rsp_scaled_i4.o')
    mk+='\nLDFLAGS += --wrap=debug_assert_func_f\n'
    old='$(BUILD_DIR)/fsroot/weights.bin $(BUILD_DIR)/fsroot/prompts.bin'
    fsdeps=' '.join('$(BUILD_DIR)/fsroot/'+n for n in assets)
    if old not in mk:raise ValueError('Makefile fsroot dependency anchor missing')
    mk=mk.replace(old,fsdeps)
    mk+='\n$(BUILD_DIR)/moe_contract.o: $(PROJECT_ROOT)/benchmarks/n64/'+NAME+'/moe_contract.c\n\t@mkdir -p $(dir $@)\n\t$(CC) $(CFLAGS) -c $< -o $@\n'
    mk+='\n$(BUILD_DIR)/crash_recovery.o: $(PROJECT_ROOT)/benchmarks/n64/crash_recovery.c\n\t@mkdir -p $(dir $@)\n\t$(CC) $(CFLAGS) -c $< -o $@\n'
    files[CORE+'Makefile']=mk.encode();(out/'source'/CORE/'Makefile').write_bytes(files[CORE+'Makefile'])
    host=out/'host_reference'
    cflags=['clang','-std=c17','-O2','-fno-fast-math','-ffp-contract=off','-I'+str(out/'source'/CORE),'-I'+str(out/'source'/'benchmarks/n64'/NAME)]
    core_c=str(out/'source'/CORE/'e2e_core.c');contract_c=str(out/'source'/'benchmarks/n64'/NAME/'moe_contract.c')
    subprocess.run(cflags+[core_c,contract_c,str(out/'source'/'benchmarks/n64'/NAME/'host_reference.c'),'-lm','-o',str(host)],check=True)
    slot_exe=out/'slot_test'
    subprocess.run(cflags+[core_c,contract_c,str(out/'source'/'benchmarks/n64'/NAME/'slot_test.c'),'-lm','-o',str(slot_exe)],check=True)
    slot_proc=subprocess.run([str(slot_exe)],capture_output=True,text=True,check=True);(out/'slot_test.log').write_text(slot_proc.stdout)
    bank_dir=out/'banks';bank_dir.mkdir()
    for n in assets:
        if n.startswith(('t2_l','w_l')):(bank_dir/n).write_bytes(assets[n])
    hostp=subprocess.run([str(host),str(out/'weights1024.bin'),str(out/'weights512.bin'),str(out/'weights256.bin'),str(out/'prompts.bin'),str(out/'router.bin'),str(bank_dir)],capture_output=True,text=True,check=True)
    (out/'host_reference.log').write_text(hostp.stdout)
    rows=[dict(x.split('=',1) for x in line.split(',')) for line in hostp.stdout.splitlines() if line]
    if len(prompts)<a.prompt_count:raise ValueError('prompt file has fewer prompts than --prompts')
    rows=[r for r in rows if int(r['prompt'])<a.prompt_count]
    if len(rows)!=4*a.prompt_count*a.gen:raise ValueError('host oracle row count')
    expected={'schema':'tensor64-heldout-moe-v3-host-oracle-v1','prompt_tokens':prompt_len,'generated_tokens':a.gen,'context_length':128,'results':rows,'source_ref':ref}
    (out/'expected.json').write_text(json.dumps(expected,indent=2,sort_keys=True)+'\n')
    files[CORE+'heldout_expected.h']=make_expected_header(rows,a.prompt_count,a.reps,a.gen,prompt_len)
    (out/'source'/CORE/'heldout_expected.h').write_bytes(files[CORE+'heldout_expected.h'])
    source_hashes={p:sha(v) for p,v in files.items()};source_hashes['expected.json']=sha((out/'expected.json').read_bytes())
    source_hashes['builder']=sha(Path(__file__).read_bytes())
    source_hashes.update({n:sha(v) for n,v in assets.items()})
    source_hashes['heldout_expected.h']=sha(files[CORE+'heldout_expected.h'])
    fingerprint=sha(json.dumps(source_hashes,sort_keys=True).encode());build_id='t64rom1:heldM3'+fingerprint[:20]
    work=out/'work';fs=work/'obj/fsroot';fs.mkdir(parents=True)
    for n,v in assets.items():(fs/n).write_bytes(v)
    env=dict(os.environ);env['N64_INST']=str(a.n64_inst);env['PATH']=str(a.n64_inst/'bin')+os.pathsep+env.get('PATH','')
    subprocess.run(['make','-f',str(out/'source'/CORE/'Makefile'),'-j4',f'PROJECT_ROOT={out/"source"}',f'ROM_BUILD_ID={build_id}','all'],cwd=work,env=env,check=True)
    z64,elf=out/(NAME+'.z64'),out/(NAME+'.elf')
    shutil.copy2(work/'e2e_decoder_v1.z64',z64);shutil.copy2(work/'obj/e2e_decoder_v1.elf',elf)
    alias_proc=subprocess.run([sys.executable,str(ROOT/'scripts/check_icache_alias.py'),'--elf',str(elf),'--pair','attention:lrintf','--nm',str(a.n64_inst/'bin/mips64-elf-nm')],capture_output=True,text=True)
    (out/'icache_alias.json').write_text(alias_proc.stdout)
    if alias_proc.returncode!=0:raise RuntimeError('I-cache alias between attention and lrintf; see '+str(out/'icache_alias.json'))
    icache_alias=json.loads(alias_proc.stdout)
    hot_roots=[x for r in ('e_step','attention','gemv_with_quant','linear','t64_norm_quant','t64_rmsnorm','t64_quantize_act','t64_swiglu','t64_vec_add','t64_kv_store','t64_gemv_i4_q6','t64_mat_get_code','rsp_gemv','rsp_key','rsp_val','cpu_key','cpu_val','t64_moe_ffn_override','t64_moe_route_topk','issue_expert','do_linear.isra.0','t64_moe_after_layer','moe_pre_cache','moe_post_cache') for x in ('--root',r)]
    hot_proc=subprocess.run([sys.executable,str(ROOT/'scripts/audit_icache_hotset.py'),'--elf',str(elf)]+hot_roots,capture_output=True,text=True)
    (out/'icache_hotset.txt').write_text(hot_proc.stdout+hot_proc.stderr)
    subprocess.run([sys.executable,str(ROOT/'benchmarks/n64/patch_telemetry_rom_header.py'),str(z64)],check=True)
    rom=bytearray(z64.read_bytes());rom[:4]=bytes.fromhex('801f0705');z64.write_bytes(rom)
    inst=str(a.n64_inst);gcc=subprocess.check_output([inst+'/bin/mips64-elf-gcc','--version'],text=True).splitlines()[0]
    shutil.copyfile(Path(__file__),out/'builder.py')
    layout=cart_layout(bytes(rom),(work/'obj/e2e_decoder_v1.dfs').read_bytes(),
        (work/'obj/e2e_decoder_v1.elf.stripped').read_bytes(),(work/'obj/e2e_decoder_v1.elf.sym').read_bytes(),list(assets))
    slot_t2,slot_w=EXPERT_BYTES['t2_'],EXPERT_BYTES['w_']
    case_spec={'ctrl_resident':{'shared_ffn':1024,'top_k':0,'expert_ffn':0,'slots_per_layer':0,'bank_bytes':0,'cheap_cache':False},
        't2_moe8':{'shared_ffn':512,'top_k':2,'expert_ffn':F_SMALL,'slots_per_layer':2,'bank_bytes':slot_t2,'cheap_cache':False},
        't2_moe8_cr':{'shared_ffn':512,'top_k':2,'expert_ffn':F_SMALL,'slots_per_layer':2,'bank_bytes':slot_t2,'cheap_cache':True},
        'x3w_moe8':{'shared_ffn':256,'top_k':1,'expert_ffn':F_WIDE,'slots_per_layer':1,'bank_bytes':slot_w,'cheap_cache':False}}
    runner='scripts/run_heldout_moe_v3_physical.py'
    manifest={'schema':'tensor64-heldout-moe-v3-build-v1','rom_build_id':build_id,'rom_sha256':sha(rom),'elf_sha256':sha(elf.read_bytes()),'rom_bytes':len(rom),'expected_sha256':sha((out/'expected.json').read_bytes()),'source_sha256':source_hashes,'source_fingerprint':fingerprint,'source_ref':ref,'gemv_overlay':'rsp_gemv_pipeline_cached_wait.S','gemv_overlay_sha256':sha(files[KERNEL+'rsp_scaled_i4.S']),'icache_alias':icache_alias,'icache_hotset_audit':'icache_hotset.txt','prompt_tokens':prompt_len,'generated_tokens':a.gen,'repetitions_per_case':a.reps,'prompt_count':a.prompt_count,'usb_progress':'MOEP debugf lines (v2.1)','context_length':128,'case_order':list(CASES),'case_spec':case_spec,'expert_bank_count':2*3*EXPERT_COUNT,'experts_per_layer':EXPERT_COUNT,'router_seed':0xc0ffee,'weight_seeds':{'1024':0xc003,'512':0xc512,'256':0xc256},'expert_seeds':{'t2_':'0xc100 + layer*100 + expert','w_':'0xc400 + layer*100 + expert'},'pi':{'lat':5,'pwd':5,'pgs':15,'rls':1},'physical_upload_performed':False,'physical_measurement_taken':False,'video_heartbeat_hz':0,'assets':{n:{'bytes':len(v),'sha256':sha(v),'crc32':f'{zlib.crc32(v)&0xffffffff:08x}'} for n,v in assets.items()},'gcc':gcc,'n64_inst':inst,'build_dir':str(out),'hil_command':f"python3 {runner} --build '{out}' --output '/Volumes/NVM/Tensor64-Private/working/{NAME}/captures/<session>'",'cart_sdram_layout':layout,'rdram_layout':{'expert_slots':{'t2_moe8 / t2_moe8_cr':f'3 layers x 2 slots x {slot_t2:,} B = {6*slot_t2:,} B','x3w_moe8':f'3 layers x 1 slot x {slot_w:,} B = {3*slot_w:,} B'},'expert_full_bank_set':'never resident; source is SC64 ROM SDRAM','limit_bytes':7597480}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'build_dir':str(out),'rom_sha256':manifest['rom_sha256'],'rom_bytes':len(rom),'expert_bank_count':manifest['expert_bank_count'],'oracle_rows':len(rows)},indent=2))

if __name__=='__main__':main()
