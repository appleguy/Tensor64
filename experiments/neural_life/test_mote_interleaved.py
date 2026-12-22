"""Exact host equivalence of interleaved 16-bit density/trail operations."""
from pathlib import Path
import shutil, subprocess, tempfile, unittest

SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "life_mote_sparse.h"
#define N 2048
#define M 768
static uint8_t dens[N], trail[N], flag[N];
static uint16_t td[N];
static uint8_t tflag[N];
static uint32_t touched[M], ttouch[M], aidx[N], tidx[N];
static unsigned tn, ttn, an, tin;
static uint32_t rng=0x1f2e3d4cu;
static uint32_t roll(void){rng=rng*1664525u+1013904223u;return rng;}
#define V(e) do{if(!(e)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#e);return 1;}}while(0)
int main(void){
  for(int i=0;i<N;i++){
    dens[i]=(uint8_t)(roll()>>24); trail[i]=(uint8_t)(roll()>>24);
    td[i]=(uint16_t)((trail[i]<<8)|dens[i]);
  }
  for(int step=0;step<300;step++){
    /* clear previous density on both layouts */
    life_mote_sparse_clear(dens,touched,tn);
    life_mote_sparse_clear_td(td,ttouch,ttn);
    tn=ttn=0;
    V(memcmp(dens,trail,0)==0);
    /* particles: sparse record + saturation increment; compare active lists */
    for(int k=0;k<M;k++){
      uint32_t idx=(roll()>>8)%N;
      if(dens[idx]<224){
        if(dens[idx]==0)
          life_mote_sparse_record(dens,idx,touched,&tn,flag,NULL,NULL);
        dens[idx]+=28;
      }
      if((td[idx]&255u)<224){
        if((td[idx]&255u)==0)
          life_mote_sparse_record_td(td,idx,ttouch,&ttn,tflag,NULL,NULL);
        td[idx]=(uint16_t)(td[idx]+28u);
      }
    }
    /* compare density bytes immediately */
    for(int i=0;i<N;i++) V((uint8_t)(td[i]&255u)==dens[i]);
    /* construct identical active index lists from nonzero density/trail */
    an=tin=0;
    memset(flag,0,sizeof flag); memset(tflag,0,sizeof tflag);
    for(int i=0;i<N;i++){
      if(trail[i] || dens[i]){
        aidx[an++]=i; tidx[tin++]=i;
      }
    }
    /* sparse decay both, compare compacted lists, flags, and state */
    unsigned keeppe=life_mote_sparse_decay(trail,dens,aidx,flag,an);
    unsigned keept=life_mote_sparse_decay_td(td,tidx,tflag,tin);
    V(keeppe==keept);
    for(unsigned j=0;j<keeppe;j++) V(aidx[j]==tidx[j]);
    for(int i=0;i<N;i++){
      V(trail[i]==(uint8_t)(td[i]>>8));
      V(dens[i]==(uint8_t)(td[i]&255u));
      V(flag[i]==tflag[i]);
    }
  }
  puts("PASS interleaved exact");
  return 0;
}
"""
class MoteInterleavedTests(unittest.TestCase):
    def test_interleaved_exact(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("native compiler missing")
        with tempfile.TemporaryDirectory(prefix="mote-td-") as folder:
            c=Path(folder)/"t.c"; exe=Path(folder)/"t"
            c.write_text(SRC)
            r=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror","-pedantic","-I",str(Path(__file__).parent),str(c),"-o",str(exe)],capture_output=True,text=True,timeout=30)
            self.assertEqual(r.returncode,0,r.stderr)
            p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=20)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn("PASS interleaved exact",p.stdout)
if __name__=="__main__": unittest.main()
