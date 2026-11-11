"""Compiled-native exact 512x240 density/trail regression for sparse CPU lanes."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE=r"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "life_mote_sparse.h"
#define W 512
#define H 240
#define N (W*H)
#define M 768
static uint8_t base_density[N+32],base_trail[N+32];
static uint8_t sparse_density[N+32],sparse_trail[N+32];
static uint8_t active_density[N+32],active_trail[N+32],active_flag[N+32];
static uint32_t sparse_touched[M+32],active_touched[M+32],active_idx[N+32];
static unsigned sparse_n,active_touched_n,active_n;
static uint32_t seed=0x12fedcbau;
static uint32_t roll(void){
    seed=seed*1664525u+1013904223u;
    return seed;
}
#define VERIFY(cond) do{if(!(cond)){fprintf(stderr,"FAILED %d %s\n",__LINE__,#cond);return 1;}}while(0)
int main(void){
    unsigned max_active=0;
    for(int step=0;step<640;step++){
        memset(base_density,0,N);
        life_mote_sparse_clear(sparse_density,sparse_touched,sparse_n);
        sparse_n=0;
        life_mote_sparse_clear(active_density,active_touched,active_touched_n);
        active_touched_n=0;
        for(int k=0;k<M;k++){
            /* Correlated paths + duplicates, with occasional uniform jumps. */
            uint32_t r=roll();
            uint32_t idx=((r>>3)%N);
            if(k>0 && (r&7)==0)idx=(r/23u)%W+((unsigned)step%H)*W;
            uint8_t *b=&base_density[idx],*s=&sparse_density[idx],
                    *a=&active_density[idx];
            if(*b<224)*b+=28;
            if(*s<224){
                life_mote_sparse_record(sparse_density,idx,sparse_touched,
                    &sparse_n,NULL,NULL,NULL);
                *s+=28;
            }
            if(*a<224){
                life_mote_sparse_record(active_density,idx,active_touched,
                    &active_touched_n,active_flag,active_idx,&active_n);
                *a+=28;
            }
        }
        VERIFY(sparse_n<=M && active_touched_n<=M);
        for(int i=0;i<N;i++)
            base_trail[i]=life_mote_decay_231_45(base_trail[i],base_density[i]);
        for(int i=0;i<N;i++)
            sparse_trail[i]=life_mote_decay_231_45(sparse_trail[i],sparse_density[i]);
        active_n=life_mote_sparse_decay(active_trail,active_density,
                            active_idx,active_flag,active_n);
        if(active_n>max_active)max_active=active_n;
        if((step%23)==0 || step==639){
            VERIFY(memcmp(base_density,sparse_density,N)==0);
            VERIFY(memcmp(base_density,active_density,N)==0);
            VERIFY(memcmp(base_trail,sparse_trail,N)==0);
            VERIFY(memcmp(base_trail,active_trail,N)==0);
            for(int i=0;i<N;i++)
                VERIFY(!active_flag[i] || active_trail[i] || active_density[i]);
            for(int i=N;i<N+32;i++)VERIFY(!base_density[i]&&!base_trail[i]&&
                !sparse_density[i]&&!sparse_trail[i]&&!active_density[i]&&
                !active_trail[i]&&!active_flag[i]);
        }
    }
    printf("PASS 640 exact 512x240 density/trail macro steps; peak sparse-active=%u\n",max_active);
    return 0;
}
"""
class MoteSparseTests(unittest.TestCase):
    def test_640_steps_byte_exact(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("native compiler missing")
        with tempfile.TemporaryDirectory(prefix="life-v28-motes-") as folder:
            c=Path(folder)/"oracle.c"
            exe=Path(folder)/"oracle"
            c.write_text(SOURCE)
            run=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra",
                "-Werror","-pedantic","-I",str(Path(__file__).parent),
                str(c),"-o",str(exe)],capture_output=True,text=True,timeout=20)
            self.assertEqual(run.returncode,0,run.stderr)
            result=subprocess.run([str(exe)],capture_output=True,text=True,timeout=35)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("PASS 640 exact",result.stdout)
if __name__=="__main__":unittest.main()
