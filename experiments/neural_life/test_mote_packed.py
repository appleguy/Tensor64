"""Exact host equivalence of packed inline row-bucket motes vs dense path."""
from pathlib import Path
import shutil, subprocess, tempfile, unittest

SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "life_mote_sparse.h"
#define W 512
#define H 240
#define N (W*H)
#define M 768
static uint16_t td_ref[N], td_mirror[N];
static uint32_t row_ref[N], touched[M];
static uint16_t count_ref[H], count_pack[H];
static uint32_t row_pack[N];
static uint32_t hash[1024], inserted[M];
static uint16_t pending[M], row_start[H+1], row_cur[H];
static uint32_t rowbuf[W];
static unsigned touched_n;
static uint32_t rng=0x51f2c3d4u;
static uint32_t roll(void){rng=rng*1664525u+1013904223u;return rng;}
#define V(e) do{if(!(e)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#e);return 1;}}while(0)
static int check_step(void){
  V(memcmp(td_ref,td_mirror,sizeof(td_ref))==0);
  V(memcmp(count_ref,count_pack,sizeof(count_ref))==0);
  for(int y=0;y<H;y++){
    unsigned base=(unsigned)y*W,n=count_ref[y];
    unsigned prev=0xffffffffu;
    for(unsigned j=0;j<n;j++){
      uint32_t e=row_pack[base+j];
      unsigned x=life_mote_packed_x(e);
      V(x<W);
      V(x>=prev || j==0);
      prev=x;
      uint16_t w=life_mote_packed_word(e);
      V(w!=0);
      V(td_ref[base+x]==w);
    }
  }
  for(int i=0;i<1024;i++)V(hash[i]==0);
  for(int y=0;y<H;y++){
    unsigned base=(unsigned)y*W;
    for(unsigned x=0;x<W;x++){
      uint16_t w=td_ref[base+x];
      if(!w){int found=0;for(unsigned j=0;j<count_ref[y];j++)if(life_mote_packed_x(row_pack[base+j])==x)found=1;V(!found);}
    }
  }
  return 0;
}
int main(void){
  for(int step=0;step<400;step++){
    life_mote_sparse_clear_td(td_ref,touched,touched_n);
    touched_n=0;
    unsigned inserted_n=0;
    for(int k=0;k<M;k++){
      uint32_t idx;
      unsigned mode=(unsigned)(step%7);
      if(mode==0)idx=(roll()>>8)%N;
      else if(mode==1)idx=(uint32_t)(step%H)*W+((roll()>>8)%W);
      else if(mode==2)idx=(uint32_t)(step%H)*W+(step%W);
      else if(mode==3)idx=(roll()&1)?0u:(uint32_t)(N-1);
      else if(mode==4)idx=((roll()>>8)%N)&~(uint32_t)0;
      else if(mode==5)idx=(uint32_t)((step*37+k*13)%H)*W+((step*11+k*7)%W);
      else idx=(k<600)?12345u:(uint32_t)((k*17)%N);
      if(k<40 && mode!=0)idx=(uint32_t)(step%H)*W+((k*3)%W);
      if((td_ref[idx]&255u)<224u){
        if((td_ref[idx]&255u)==0)
          life_mote_sparse_record_td_rows_nf(td_ref,idx,touched,&touched_n,
              row_ref,count_ref,W);
        td_ref[idx]=(uint16_t)(td_ref[idx]+28u);
      }
      life_mote_packed_add(hash,1023u,inserted,&inserted_n,idx,8u);
    }
    unsigned nr=life_mote_sparse_decay_td_rows_nf(td_ref,row_ref,count_ref,H,W);
    unsigned np=life_mote_packed_merge(td_mirror,row_pack,count_pack,hash,
        inserted,inserted_n,row_start,row_cur,pending,rowbuf,H,W);
    V(nr==np);
    if(check_step())return 1;
    if(step==199){
      memset(td_ref,0,sizeof(td_ref));
      memset(td_mirror,0,sizeof(td_mirror));
      memset(row_ref,0,sizeof(row_ref));
      memset(row_pack,0,sizeof(row_pack));
      memset(count_ref,0,sizeof(count_ref));
      memset(count_pack,0,sizeof(count_pack));
      memset(hash,0,sizeof(hash));
      touched_n=0;
      /* immediately replay reset state for many more steps */
    }
  }
  /* Targeted saturation: 8 increments = 224, all further adds ignored. */
  memset(td_ref,0,sizeof(td_ref));memset(td_mirror,0,sizeof(td_mirror));
  memset(row_ref,0,sizeof(row_ref));memset(row_pack,0,sizeof(row_pack));
  memset(count_ref,0,sizeof(count_ref));memset(count_pack,0,sizeof(count_pack));
  memset(hash,0,sizeof(hash));touched_n=0;
  {
    unsigned inserted_n=0;
    uint32_t idx=17u*W+3u;
    for(int k=0;k<100;k++){
      if((td_ref[idx]&255u)<224u){
        if((td_ref[idx]&255u)==0)
          life_mote_sparse_record_td_rows_nf(td_ref,idx,touched,&touched_n,
              row_ref,count_ref,W);
        td_ref[idx]=(uint16_t)(td_ref[idx]+28u);
      }
      life_mote_packed_add(hash,1023u,inserted,&inserted_n,idx,8u);
    }
    V((td_ref[idx]&255u)==224u);
    V(life_mote_sparse_decay_td_rows_nf(td_ref,row_ref,count_ref,H,W)==
      life_mote_packed_merge(td_mirror,row_pack,count_pack,hash,
        inserted,inserted_n,row_start,row_cur,pending,rowbuf,H,W));
    V(check_step()==0);
  }
  puts("PASS packed motes exact");
  return 0;
}
"""
class MotePackedTests(unittest.TestCase):
    def test_packed_exact(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("native compiler missing")
        with tempfile.TemporaryDirectory(prefix="mote-mp-") as folder:
            c=Path(folder)/"t.c"; exe=Path(folder)/"t"
            c.write_text(SRC)
            r=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror",
                "-pedantic","-I",str(Path(__file__).parent),str(c),"-o",str(exe)],
                capture_output=True,text=True,timeout=60)
            self.assertEqual(r.returncode,0,r.stderr)
            p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=120)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn("PASS packed motes exact",p.stdout)
if __name__=="__main__": unittest.main()
