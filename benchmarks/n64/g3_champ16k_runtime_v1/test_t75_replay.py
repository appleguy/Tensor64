"""Differential T75 on actual ffnA full-bank staged e_step output, CPU only."""
import os, struct, subprocess, sys, tempfile
from pathlib import Path
import stage_t75
def reference(q,seen):
    return max(range(len(q)),key=lambda i:(q[i]*(130 if i not in seen else 100 if q[i]>0 else 169),-i))

build,bank=map(Path,sys.argv[1:]); here=Path(__file__).resolve().parent
cdir=build/'source/benchmarks/n64/e2e_decoder_v1'
with tempfile.TemporaryDirectory() as td:
    d=Path(td); host=d/'replay.c'
    host.write_text((cdir/'host_engram_replay.c').read_text())
    stage_t75.host(host)
    s=host.read_text(); anchor='            unsigned chosen;'
    assert s.count(anchor)==1
    host.write_text(s.replace(anchor,'            if (fwrite(s.q6,sizeof(s.q6[0]),E_VOCAB,stderr)!=E_VOCAB) return 14;\n'+anchor))
    for name in ('t75_sampler.h','t75_sampler.c'): (d/name).write_bytes((here/name).read_bytes())
    exe=d/'replay'
    cmd=['cc','-O2','-std=c11','-fno-fast-math','-ffp-contract=off','-DE_F_CFG=448','-DE_LOOPS_CFG=4','-DX5V6_G=5','-DX5V6_R=2','-DX5V6_MOE_E=10','-DX5V6_MOE_EXPERT=384','-DX5V6_MOE_ROUTER_GEMV=1','-DX5V6_A2=1','-DX5V6_VOCAB=16384','-DX5V6_CTX=256','-I'+str(cdir),str(host),str(cdir/'e2e_core.c'),'-lm','-o',str(exe)]
    subprocess.run(cmd,check=True)
    args=[str(exe),str(build/'oracle/weights_full.bin'),str(build/'oracle/prompts.bin'),str(build/'engram_kv_fused.bin'),str(build/'engram_norms.bin'),str(bank),str(build/'oracle/moe_experts.bin')]
    result=subprocess.run(args,env=dict(os.environ,T64_G3_ASSETS=str(build/'build/obj/fsroot')),capture_output=True,check=True)
    rows=[line.split() for line in result.stdout.decode().splitlines()]
    assert len(rows)==128 and len(result.stderr)==128*16384*4
    prompt=(build/'oracle/prompts.bin').read_bytes(); seen=set(struct.unpack('>128H',prompt[20:276]))
    for i,row in enumerate(rows):
        q=struct.unpack_from('=16384i',result.stderr,i*16384*4)
        selected=reference(q,seen)
        assert int(row[0])==i and int(row[2])==selected,(i,row[2],selected)
        if i: assert int(row[1])==int(rows[i-1][2])
        seen.add(selected)
print('PASS: 128 actual synthetic ffnA CPU decoder steps, q6 T75 selections vs independent Python, full SD bank')
