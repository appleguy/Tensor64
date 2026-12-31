"""The one-pass input codes equal the original ones."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import fast_loops

K = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"
MAIN = """
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static struct tb_pk_input a,b;
void tb_pk_test_tile(const struct tb_pk_input *input, unsigned slab, const uint8_t *packet, uint16_t *raw) {}
static float value(int kind,int j) {
    float v=(float)(rand()-RAND_MAX/2)/(float)RAND_MAX;
    if (kind==1) return j%7 ? 0.0f : v;
    if (kind==2) return v*ldexpf(1,rand()%80-60);
    if (kind==3) return j%9 ? v : (j&1 ? 0.5f : -0.5f);
    return kind==4 ? 0.0f : v*8.0f;
}
int main(void) {
    static float x[768]; unsigned off=0;
    for (int run=0;run<4000;run++) {
        int cols=run&1 ? 768 : 512;
        for (int j=0;j<cols;j++) x[j]=value(run%5,j);
        for (int f=TB_PK_Q4;f<=TB_PK_Q6_HALF;f++) {
            memset(&a,0,sizeof a); memset(&b,0,sizeof b);
            if (tb_pk_prepare(&a,f,x,cols)!=old_prepare(&b,f,x,cols) || memcmp(&a,&b,sizeof a)) return 1;
        }
        if (cols!=768) continue;
        memset(&a,0,sizeof a); memset(&b,0,sizeof b);
        if (tb_pk_prepare(&a,TB_PK_Q8_A12,x,768)!=old_prepare(&b,TB_PK_Q8_A12,x,768) ||
            memcmp(a.act.q8.scale,b.act.q8.scale,sizeof a.act.q8.scale)) return 2;
        for (int j=0;j<768;j++) {
            int d=a.act.q8.code[0][j]-b.act.q8.code[0][j];
            if (d*d>1) return 3;
            off+=d!=0;
        }
    }
    const float bad[]={INFINITY,NAN,1e-40f,-INFINITY,-1e-40f};
    for (int k=0;k<5;k++) for (int j=0;j<768;j+=37) {
        for (int i=0;i<768;i++) x[i]=1.0f;
        x[j]=bad[k];
        if (tb_pk_prepare(&a,TB_PK_Q4,x,768) || tb_pk_prepare(&a,TB_PK_Q8_A12,x,768)) return 4;
    }
    x[0]=1.0f;
    printf("%u\\n",off);
    return 0;
}
"""


class Loops(unittest.TestCase):
    def test_codes(self):
        old = (K / "packed_kernels.c").read_text()
        new = fast_loops.kernels(old)
        at = old.index("bool tb_pk_prepare(")
        at_q8 = old.index("static bool prepare_q8(")
        before = (old[at_q8:old.index("\n}\n", at_q8) + 3] + old[at:old.index("\n}\n", at) + 3]).replace(
            "prepare_q8(", "old_q8(").replace("bool tb_pk_prepare(", "static bool old_prepare(")
        with tempfile.TemporaryDirectory(dir="/Volumes/sNVM/agent-work") as folder:
            subprocess.run(["cc", "-std=gnu11", "-O2", "-ffp-contract=off", "-w", "-DTB_PK_HOST_TEST", "-DTB_PK_ENABLE_Q8", f"-I{K}", f"-I{K.parent}/tinybrain",
                            "-o", folder + "/t", "-x", "c", "-", "-lm"], input=new + before + MAIN, text=True, check=True)
            run = subprocess.run([folder + "/t"], stdout=subprocess.PIPE, text=True)
        self.assertEqual(run.returncode, 0)
        self.assertLess(int(run.stdout), 768 * 2000 // 1000)


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
