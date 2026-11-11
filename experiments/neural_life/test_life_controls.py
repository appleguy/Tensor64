"""Behavioral contract for the owner-requested N64 living brush."""
import subprocess
import tempfile
from pathlib import Path
import shutil
import unittest

SOURCE=r"""
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "life_controls.h"
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#x);return 1;}}while(0)
static uint8_t a[LIFE_CTL_CELLS+2],b[LIFE_CTL_CELLS+2],e[LIFE_CTL_CELLS+2];
int main(void){
    life_controls_t ctl;
    life_controls_init(&ctl,1);
    CHECK(ctl.x==64 && ctl.y==60 && ctl.radius==3 && ctl.pulse_age==-1);
    life_controls_input_t held={0},press={0};
    held.stick_x=10;held.stick_y=-12;
    life_controls_step(&ctl,held,press);
    CHECK(ctl.x==64 && ctl.y==60); /* worn-stick deadzone */
    held.stick_x=75; held.stick_y=42;
    life_controls_step(&ctl,held,press);
    CHECK(ctl.x==66 && ctl.y==59); /* positive Y goes UP */
    ctl.x=127;ctl.y=0;
    life_controls_step(&ctl,held,press);
    CHECK(ctl.x==1 && ctl.y==119); /* wrap both axes */
    held=(life_controls_input_t){0};
    held.d_right=1;ctl.x=20;
    for(int i=0;i<6;i++)life_controls_step(&ctl,held,press);
    CHECK(ctl.x==21);
    life_controls_step(&ctl,held,press);
    CHECK(ctl.x==22); /* auto-repeat after delay */
    held=(life_controls_input_t){0};
    press.c_up=1; life_controls_step(&ctl,held,press);
    CHECK(ctl.radius==4);
    for(int i=0;i<12;i++)life_controls_step(&ctl,held,press);
    CHECK(ctl.radius==6);
    press=(life_controls_input_t){.c_right=1};
    life_controls_step(&ctl,held,press);CHECK(ctl.radius==3);
    press=(life_controls_input_t){.l=1};
    life_controls_step(&ctl,held,press);CHECK(ctl.mode==0);
    press=(life_controls_input_t){.r=1};
    life_controls_step(&ctl,held,press);CHECK(ctl.mode==1);
    press=(life_controls_input_t){.c_left=1};
    life_controls_step(&ctl,held,press);CHECK(ctl.paused);
    life_controls_step(&ctl,held,press);CHECK(!ctl.paused);
    /* Real brush edits both phase states with a wrapped circular stamp. */
    for(int i=0;i<LIFE_CTL_CELLS+2;i++)a[i]=b[i]=e[i]=0x3c;
    ctl.x=0;ctl.y=0;
    held=(life_controls_input_t){.a=1};press=(life_controls_input_t){0};
    life_controls_step(&ctl,held,press);
    CHECK(ctl.action==LIFE_CTL_PLANT);
    life_controls_brush(&ctl,a+1,b+1,e+1);
    CHECK(e[1]==224 && e[1+LIFE_CTL_W-1]==224);
    CHECK(e[1+(LIFE_CTL_H-1)*LIFE_CTL_W]==224);
    CHECK(e[1+40*LIFE_CTL_W+40]==0x3c);
    CHECK(a[0]==0x3c && b[LIFE_CTL_CELLS+1]==0x3c);
    held=(life_controls_input_t){.b=1};
    life_controls_step(&ctl,held,press);
    life_controls_brush(&ctl,a+1,b+1,e+1);
    CHECK(e[1]==0 && e[1+LIFE_CTL_W-1]==0);
    CHECK(a[1]==0 && b[1]==0);
    CHECK(a[0]==0x3c && e[LIFE_CTL_CELLS+1]==0x3c);
    held=(life_controls_input_t){0};
    press=(life_controls_input_t){.z=1};
    life_controls_step(&ctl,held,press);
    CHECK(ctl.pulse_age==0 && ctl.action==LIFE_CTL_PULSE);
    ctl.pulse_x=64;ctl.pulse_y=60;
    memset(a+1,0,LIFE_CTL_CELLS);memset(e+1,0,LIFE_CTL_CELLS);
    life_controls_pulse_band(&ctl,a+1,e+1,0,60);
    CHECK(e[1+60*LIFE_CTL_W+66]==0); /* band outside */
    life_controls_pulse_band(&ctl,a+1,e+1,60,60);
    CHECK(e[1+60*LIFE_CTL_W+66]==192);
    CHECK(e[1+60*LIFE_CTL_W+64]==192);
    CHECK(e[1+60*LIFE_CTL_W+100]==0);
    for(int i=0;i<22;i++)life_controls_complete_generation(&ctl);
    CHECK(ctl.pulse_age==-1);
    press=(life_controls_input_t){.start=1};
    life_controls_step(&ctl,held,press);
    CHECK(ctl.x==64 && ctl.y==60 && ctl.mode==1 && ctl.radius==3);
    puts("PASS controller deadzone/wrap/repeat/tools/mode/pause/dual-buffer brush/partial-band pulse/guards");
    return 0;
}
"""
class ControlsTest(unittest.TestCase):
    def test_compiled_exact_c_behavior(self):
        cc=shutil.which("clang") or shutil.which("cc")
        if not cc:self.skipTest("no C compiler")
        with tempfile.TemporaryDirectory(prefix="neural-life-controller-") as td:
            src=Path(td)/"t.c";exe=Path(td)/"t"
            src.write_text(SOURCE)
            p=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror",
              "-pedantic","-I",str(Path(__file__).parent),str(src),"-o",str(exe)],
              text=True,capture_output=True)
            self.assertEqual(p.returncode,0,p.stderr)
            r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=5)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertIn("PASS controller",r.stdout)
if __name__=="__main__":
    unittest.main()
