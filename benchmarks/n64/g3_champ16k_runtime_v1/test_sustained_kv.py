"""Host exercise of the actual staged pinned writer across both 128 boundaries."""
import subprocess
import tempfile
from pathlib import Path
from stage_sustained_kv import patch

ROOT = Path(__file__).resolve().parents[3]
def pinned(name):
    return subprocess.check_output(['git','show',f'8e73370:benchmarks/n64/kernels/{name}'], cwd=ROOT)
try:
    patch('void wrong_version(void) {}')
    raise AssertionError('source drift accepted')
except ValueError:
    pass
with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
    d = Path(d)
    (d/'kv_store.c').write_text(patch(pinned('kv_store.c').decode()))
    (d/'t64_kernels.h').write_bytes(pinned('t64_kernels.h'))
    (d/'test.c').write_text(r'''
#include <assert.h>
#include <string.h>
#define E_CTX 256
#include "kv_store.c"
int main(void) {
    static float k[128],v[128],ks[512],vs[512];
    static int8_t kc[32768],vc[32768];
    for(unsigned i=0;i<128;i++){k[i]=i<64?1.0f:-2.0f;v[i]=i<64?-3.0f:4.0f;}
    const unsigned positions[]={0,8,127,128,136,255};
    for(unsigned i=0;i<6;i++){
        memset(kc,0,sizeof kc);memset(vc,0,sizeof vc);memset(ks,0,sizeof ks);memset(vs,0,sizeof vs);
        unsigned p=positions[i];t64_kv_store(k,v,2,64,p,kc,ks,vc,vs);
        for(unsigned h=0;h<2;h++){
            assert(ks[h*256+p]>0 && vs[h*256+p]>0);
            for(unsigned d=0;d<64;d++){
                assert(kc[h*256*64+((p/8)*64+d)*8+p%8]==(h?-127:127));
                assert(vc[h*256*64+p*64+d]==(h?127:-127));
            }
        }
        if(p>=128) assert(kc[(p-128)*64]==0);
    }
    return 0;
}
''')
    subprocess.run(['cc','-O2',str(d/'test.c'),'-lm','-o',str(d/'test')],check=True)
    subprocess.run([str(d/'test')],check=True)
print('staged pinned 256-position KV write head strides: PASS')
