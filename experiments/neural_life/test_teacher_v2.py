"""Host bitwise equivalence for LIFE_TEACHER_V2 row/column-split teacher."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).parent

HARNESS_HEAD = r'''
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#define N 32
#define CELLS (N*N)
#define LIFE_NEURAL_STRIDE 4
typedef struct { float a[8]; } Cell;
static unsigned index_of(int x,int y){return ((unsigned)y&31u)*N+((unsigned)x&31u);}
static float bound(float x){return x<0.f?0.f:(x>1.25f?1.25f:x);}
'''

HARNESS_REF = r'''
static void reference(const Cell *src,Cell *dst,int life_steps,float feed_v,float kill_v){
    for(int y=0;y<N;y++)for(int x=0;x<N;x++){
        unsigned i=index_of(x,y);
        const float *s=src[i].a;
        const float *up=src[index_of(x,y-1)].a,*down=src[index_of(x,y+1)].a;
        const float *left=src[index_of(x-1,y)].a,*right=src[index_of(x+1,y)].a;
        float feat[18], exact[8];
        for(int j=0;j<8;j++){
            feat[j]=s[j];
            feat[j+8]=(up[j]+down[j]+left[j]+right[j]-4.f*s[j]);
        }
        feat[16]=feed_v;feat[17]=kill_v;
        float u=s[0],v=s[1],uvv=u*v*v;
        exact[0]=.16f*feat[8]-uvv+feed_v*(1.f-u);
        exact[1]=.08f*feat[9]+uvv-(feed_v+kill_v)*v;
        exact[2]=.09f*(v-s[2])+.035f*feat[10];
        exact[3]=.035f*(fabsf(feat[9])-s[3])+.025f*feat[11];
        exact[4]=.016f*(1.f-s[4])-.022f*v*s[4]+.055f*feat[12];
        exact[5]=.016f*(.5f-s[5])+.05f*feat[13];
        exact[6]=.027f*(v-s[6])+.02f*feat[14];
        exact[7]=.009f*(v-s[7])+.012f*feat[15];
        const int neural_cell=((i+(unsigned)life_steps)%LIFE_NEURAL_STRIDE)==0;
        for(int c=0;c<8;c++)
            dst[i].a[c]=neural_cell?exact[c]:bound(s[c]+0.f*0.f+1.f*exact[c]);
    }
}
'''

HARNESS_MAIN = r'''
static uint32_t rng=0x9e3779b9u;
static uint32_t next(void){rng=rng*1664525u+1013904223u;return rng;}
static float special[]={
  0.f,-0.f,1.f,-1.f,1.25f,1.2500001f,-1.25f,
  1e-30f,-1e-30f,1e30f,-1e30f,
  INFINITY,-INFINITY,NAN,-NAN
};
int main(void){
    static Cell a[CELLS],b[CELLS],c[CELLS];
    for(int trial=0;trial<800;trial++){
        for(int i=0;i<CELLS;i++)for(int j=0;j<8;j++){
            uint32_t r=next();
            float f;
            if(trial==0)f=special[(i*8+j)%(int)(sizeof special/sizeof special[0])];
            else if(trial==1)f=(float)((int32_t)r>>8)*1e-6f;
            else if(trial<4)f=((float)(int32_t)r)*1e-9f;
            else f=((float)(r>>8)/16777216.f)*2.5f-0.25f;
            a[i].a[j]=f;
        }
        int steps=(int)(next()%64);
        float feedv=((float)(next()>>8)/16777216.f)*.05f+.1f;
        float killv=((float)(next()>>8)/16777216.f)*.05f+.02f;
        memset(b,0xA5,sizeof b);memset(c,0x5A,sizeof c);
        reference(a,b,steps,feedv,killv);
        life_teacher_image_v2(a,c,steps,feedv,killv);
        if(memcmp(b,c,sizeof b)!=0){
            for(int i=0;i<CELLS;i++)for(int j=0;j<8;j++)
                if(memcmp(&b[i].a[j],&c[i].a[j],4)!=0){
                    fprintf(stderr,"MISMATCH trial=%d cell=%d c=%d ref=%a got=%a\n",
                        trial,i,j,(double)b[i].a[j],(double)c[i].a[j]);
                    return 1;
                }
        }
    }
    puts("PASS 800 trials x 1024 x 8 floats bit-exact");
    return 0;
}
'''

class TeacherV2Tests(unittest.TestCase):
    def test_v2_teacher_matches_original_bits(self):
        cc = shutil.which("clang") or shutil.which("cc")
        if not cc:
            self.skipTest("host C compiler missing")
        text = (HERE / "main.c").read_text()
        start = text.index("static __attribute__((noinline)) void life_teacher_image_v2(")
        end = text.index("\n#endif\n#endif\nstatic void sim_step", start)
        helper = text[start:end]
        with tempfile.TemporaryDirectory(prefix="teacher-fast-") as td:
            src = Path(td) / "teacher.c"
            exe = Path(td) / "teacher"
            src.write_text(HARNESS_HEAD + helper + "\n" + HARNESS_REF + HARNESS_MAIN)
            args = [cc, "-std=c11", "-O2", "-ffp-contract=off", "-fno-associative-math",
                    "-fno-vectorize", "-fno-slp-vectorize", "-Wall", "-Wextra", "-Werror",
                    str(src), "-o", str(exe)]
            cp = subprocess.run(args, capture_output=True, text=True, timeout=30)
            self.assertEqual(cp.returncode, 0, cp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("PASS 800", run.stdout)

if __name__ == "__main__":
    unittest.main()
