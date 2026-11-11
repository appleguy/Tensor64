"""Host C tests for status renderer, boot, heartbeat and guard bytes."""
from pathlib import Path
import shutil,subprocess,tempfile,unittest
SRC=r"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "life_status.h"
#define W 256
#define H 240
static uint16_t fb[W*H+48];
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#x);return 1;}}while(0)
int main(void){
 for(int i=0;i<W*H+48;i++)fb[i]=0xf00d;
 life_status_boot(fb,W,H,W,"LIFE V24 256P BOOT");
 for(int i=W*H;i<W*H+48;i++)CHECK(fb[i]==0xf00d);
 CHECK(fb[H/2*W+W/2]!=0xf00d);
 CHECK(fb[1*W+1]==0x0843);
 life_status_line(fb,W,H,W,"LIFE V24 256P LIVE",12345,LIFE_STATUS_OK);
 CHECK(fb[1*W+1]==0x0843);
 int green=0;
 for(int y=3;y<10;y++)for(int x=4;x<110;x++)
   if(fb[y*W+x]==0x07c1)green++;
 CHECK(green>40);
 life_status_line(fb,W,H,W,"LIFE V24 RSP ERROR",1,LIFE_STATUS_ERR);
 int red=0;
 for(int y=3;y<10;y++)for(int x=4;x<110;x++)
   if(fb[y*W+x]==0xf801)red++;
 CHECK(red>40);
 for(int i=W*H;i<W*H+48;i++)CHECK(fb[i]==0xf00d);
 CHECK(fb[(H-1)*W+1]==0x0843);
 puts("PASS boot, live heartbeat, error, one framebuffer, guards");
}
"""
class StatusTest(unittest.TestCase):
 def test_compiled_native(self):
  cc=shutil.which("clang") or shutil.which("cc")
  if not cc:self.skipTest("No C compiler")
  with tempfile.TemporaryDirectory(prefix="life-status-") as td:
   src=Path(td)/"status.c";exe=Path(td)/"status";src.write_text(SRC)
   b=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra",
       "-Werror","-pedantic","-I",str(Path(__file__).parent),
       str(src),"-o",str(exe)],capture_output=True,text=True)
   self.assertEqual(b.returncode,0,b.stderr)
   r=subprocess.run([str(exe)],capture_output=True,text=True,timeout=5)
   self.assertEqual(r.returncode,0,r.stderr)
   self.assertIn("PASS boot",r.stdout)
if __name__=="__main__":unittest.main()
