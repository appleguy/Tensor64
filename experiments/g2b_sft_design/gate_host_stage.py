"""Stage the existing G3 host replay against exported checkpoint assets."""
from pathlib import Path
import os, struct, shutil, subprocess, json, hashlib
import numpy as np
from scripts import build_heldout_x5_v6 as up, build_heldout_x5_pingpong_v3 as base, x5v6_moe as moe, build_g3_champ16k_runtime_v1 as assets
from benchmarks.n64.g3_champ16k_runtime_v1 import stage_decoder, stage_trained_router, configure_sol11, stage_sustained_host, stage_sustained_kv
from codesign.tools.sol11_sd_bank import architecture_geometry
from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles
from benchmarks.n64.g3_champ16k_runtime_v1.validate_export import validate


def stage(out, checkpoint, arch, p, *, sampler_header=None):
    out, checkpoint, arch, p = map(lambda x: Path(x).resolve(), (out, checkpoint, arch, p))
    validate(out, checkpoint, arch)
    if json.loads((out/'manifest.json').read_text())['context'] != 256: raise ValueError('requires ctx256 export')
    geometry = architecture_geometry(arch); width = geometry['shared_ffn_hidden']; expert = geometry['expert_ffn_hidden']
    p.mkdir(parents=True, exist_ok=False); src=p/'host-src'; src.mkdir()
    sections={}; norms=[[],[]]; steps=[None]*20; experts=bytearray(moe.ORACLE_MAGIC+struct.pack('>II',10,10))
    shapes={'wq':(512,512),'wk':(128,512),'wv':(128,512),'wo':(512,512),'wg':(width,512),'wu':(width,512),'wd':(512,width)}
    for g in range(5):
     b=(out/f'x5v6_core_{g}.bin').read_bytes()
     for j,v in enumerate(moe.validate_group(b,10,expert)):
      idx=2*g+j; off=v['shared_off']; end=off+v['shared_bytes']
      for name,(r,c) in shapes.items():
       for part,n in [('codes',moe.code_bytes(r,c)),('scales',moe.scale_bytes(r,c))]:
        off=(off+63)//64*64; sections[f'L{idx}.{name}.{part}']=b[off:off+n]; off+=n
      for dest in [norms[0],norms[1]]:
       off=(off+63)//64*64; dest.append(b[off:off+2048]);off+=2048
      for k in [g*4+j,g*4+2+j]:
       off=(off+63)//64*64;steps[k]=b[off:off+2048];off+=2048
      if off!=end: raise ValueError('shared layer size mismatch')
      experts+=b[v['expert_off']:v['expert_off']+10*v['expert_bytes']]
    rows=np.frombuffer((out/'g3_rows.bin').read_bytes(),dtype=np.uint8).reshape(16384,272)
    c=np.empty((16384,512),dtype=np.int8); c[:,::2]=(rows[:,:256]&15).astype(np.int8)-8;c[:,1::2]=(rows[:,:256]>>4).astype(np.int8)-8
    sc=rows[:,256:].copy().view('>u2').reshape(16384,8)
    if not (sc.reshape(2048,8,8)==sc[::8,None,:]).all(): raise ValueError('input tile scale mismatch')
    sections['emb.codes'],sections['emb.scales']=pack_tiles(c,sc[::8].astype(np.uint16))
    res=(out/'x5_resident.bin').read_bytes();sections.update(attn_norm=b''.join(norms[0]),ffn_norm=b''.join(norms[1]),step_embed=b''.join(steps),final_norm=assets.section(res,2),rope_cos=assets.section(res,3),rope_sin=assets.section(res,4))
    (p/'weights_full.bin').write_bytes(base.make_t64_blob(sections,10));(p/'moe_experts.bin').write_bytes(experts)

    up.staged_source(src,moe_e=10,router_defer=True,vocab=16384,ctx=256)
    stage_decoder.stage(src); stage_trained_router.stage(src)
    cdir=src/up.CORE; here=Path('benchmarks/n64/g3_champ16k_runtime_v1')
    configure_sol11.configure(cdir/'x5v6_engram_real.h',8192,geometry=geometry)
    t75_pins={'t75_sampler.c':'82141bdeefa9f88c9f1786b9804eddca0fd2a3ee83a4685608e5e1a3432fd35f',
              't75_sampler.h':'e74ab8d79972838602749f0a810aea5c3130b7c76c2dc643f54bf4a74b24b7fe'}
    for name,digest in t75_pins.items():
        if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest: raise ValueError('T75 sampler binding mismatch')
    for f in ('input_row.h','host_binding.h','t75_sampler.c','t75_sampler.h'):
        shutil.copyfile(here/f,cdir/('g3_input_row.h' if f=='input_row.h' else f))
    host=cdir/'host_engram_replay.c'; s=host.read_text()
    def once(s, old, new):
        if s.count(old)!=1: raise ValueError('host staging source drift')
        return s.replace(old,new,1)
    s=once(s,'int main(int argc, char **argv) {','#define G3_TRAINED_ROUTER 1\n#include "host_binding.h"\n#include "t75_sampler.c"\nint main(int argc, char **argv) {')
    s=once(s,'|| (m.n_layers != 3 && m.n_layers != 2 * X5V6_G)) return 4;','|| (m.n_layers != 3 && m.n_layers != 2 * X5V6_G) || !g3_host_setup(&m)) return 4;')
    host.write_text(s)
    kv=src/up.N64/'kernels/kv_store.c'; kv.write_text(stage_sustained_kv.patch(kv.read_text())); stage_sustained_host.stage(host)
    s=host.read_text(); start=s.index('    memcpy(sustained_ids, prompts + 20, 256);'); end=s.index('    free(weights); free(prompts); free(fused); free(norms);',start)
    s=s[:start]+(Path(__file__).with_name('gate_host_loop.inc').read_text())+s[end:]
    host.write_text(s)
    exe=p/'host_oracle'; cmd=['cc','-O2','-std=c11','-fno-fast-math','-ffp-contract=off',f'-DE_F_CFG={width}','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10',f'-DX5V6_MOE_EXPERT={expert}','-DX5V6_MOE_ROUTER_GEMV=1','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256','-I'+str(cdir),str(host),str(cdir/'e2e_core.c'),'-lm','-o',str(exe)]
    if sampler_header is not None:
        cmd[1:1] = ['-include', str(Path(sampler_header).resolve(strict=True))]
    subprocess.run(cmd,check=True)
    return exe
