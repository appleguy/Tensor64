"""Exactness of optimized macrocell light interpolation, native C."""
from pathlib import Path
import subprocess,shutil,tempfile,unittest
C=r"""
#include <stdint.h>
#include <stdio.h>
#include "life_interp.h"
static int legacy(int a,int b,int c,int d,int fx,int fy){
    int upper=((a*(256-fx)+b*fx)>>8);
    int lower=((c*(256-fx)+d*fx)>>8);
    return ((upper*(256-fy)+lower*fy)>>8);
}
int main(void){
    uint32_t rng=0xdba27610u;
    for(unsigned i=0;i<400000;i++){
        rng=rng*1664525u+1013904223u;int a=rng&255;
        rng=rng*1664525u+1013904223u;int b=rng&255;
        rng=rng*1664525u+1013904223u;int c=rng&255;
        rng=rng*1664525u+1013904223u;int d=rng&255;
        rng=rng*1664525u+1013904223u;int fx=rng&255;
        rng=rng*1664525u+1013904223u;int fy=rng&255;
        int x=life_fast_light_interp(a,b,c,d,fx,fy);
        int y=legacy(a,b,c,d,fx,fy);
        if(x!=y){fprintf(stderr,"FAIL %u %d/%d\n",i,x,y);return 1;}
    }
    puts("PASS 400000 exact bilinear interpolation cases");
}
"""
class ExactInterpTest(unittest.TestCase):
 def test_bilinear_exact(self):
  cc=shutil.which("clang") or shutil.which("cc")
  if not cc:self.skipTest("C compiler missing")
  with tempfile.TemporaryDirectory() as td:
   src=Path(td)/"a.c";exe=Path(td)/"a";src.write_text(C)
   r=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror",
     "-I",str(Path(__file__).parent),str(src),"-o",str(exe)],
     capture_output=True,text=True)
   self.assertEqual(r.returncode,0,r.stderr)
   p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=5)
   self.assertEqual(p.returncode,0,p.stderr)
   self.assertIn("400000",p.stdout)
if __name__=="__main__":unittest.main()
