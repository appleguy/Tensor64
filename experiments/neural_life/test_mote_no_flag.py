"""Exact host equivalence of flag-free row-bucket mote tracking."""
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
static uint16_t td_a[N], td_b[N];
static uint8_t flag[N];
static uint32_t row_a[N], row_b[N], touched_a[M], touched_b[M];
static uint16_t count_a[H], count_b[H];
static unsigned tan, tbn;
static uint32_t rng=0x51f2c3d4u;
static uint32_t roll(void){rng=rng*1664525u+1013904223u;return rng;}
#define V(e) do{if(!(e)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#e);return 1;}}while(0)
int main(void){
  for(int step=0;step<500;step++){
    /* sparse clear keeps trail byte */
    life_mote_sparse_clear_td(td_a,touched_a,tan);
    life_mote_sparse_clear_td(td_b,touched_b,tbn);
    tan=tbn=0;
    for(int k=0;k<M;k++){
      uint32_t idx=(roll()>>8)%N;
      if((roll()&15)==0)idx=(uint32_t)(step%H)*W+((roll()>>8)%W);
      if((td_a[idx]&255u)<224u){
        if((td_a[idx]&255u)==0)
          life_mote_sparse_record_td_rows(td_a,idx,touched_a,&tan,flag,
              row_a,count_a,W);
        td_a[idx]=(uint16_t)(td_a[idx]+28u);
      }
      if((td_b[idx]&255u)<224u){
        if((td_b[idx]&255u)==0)
          life_mote_sparse_record_td_rows_nf(td_b,idx,touched_b,&tbn,
              row_b,count_b,W);
        td_b[idx]=(uint16_t)(td_b[idx]+28u);
      }
    }
    V(tan==tbn);
    V(memcmp(touched_a,touched_b,tan*sizeof(uint32_t))==0);
    V(memcmp(count_a,count_b,sizeof(count_a))==0);
    for(int y=0;y<H;y++){
      unsigned base=(unsigned)y*W;
      V(memcmp(row_a+base,row_b+base,count_a[y]*sizeof(uint32_t))==0);
    }
    unsigned na=life_mote_sparse_decay_td_rows(td_a,row_a,count_a,flag,H,W);
    unsigned nb=life_mote_sparse_decay_td_rows_nf(td_b,row_b,count_b,H,W);
    V(na==nb);
    V(memcmp(td_a,td_b,sizeof(td_a))==0);
    V(memcmp(count_a,count_b,sizeof(count_a))==0);
    for(int y=0;y<H;y++){
      unsigned base=(unsigned)y*W;
      V(memcmp(row_a+base,row_b+base,count_a[y]*sizeof(uint32_t))==0);
    }
  }
  puts("PASS flag-free row buckets exact");
  return 0;
}
"""
class MoteNoFlagTests(unittest.TestCase):
    def test_flag_free_exact(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("native compiler missing")
        with tempfile.TemporaryDirectory(prefix="mote-nf-") as folder:
            c=Path(folder)/"t.c"; exe=Path(folder)/"t"
            c.write_text(SRC)
            r=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror",
                "-pedantic","-I",str(Path(__file__).parent),str(c),"-o",str(exe)],
                capture_output=True,text=True,timeout=30)
            self.assertEqual(r.returncode,0,r.stderr)
            p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=30)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn("PASS flag-free",p.stdout)
if __name__=="__main__": unittest.main()
