"""Bit-exact macro light interpolation across all supported tissue dimensions."""
import shutil,subprocess,tempfile,unittest
from pathlib import Path
SRC=r"""
#include <stdint.h>
#include <stdio.h>
#include "life_light_rows.h"
static uint8_t light[1024];
static uint16_t up[512],down[512],split_up[512];
static int16_t split_dn[512];
static uint32_t packed_up[512];
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);return 1;}}while(0)
static int old_light(int x,int y,int w,int h){
 const int mx=x*32/w,my=y*32/h;
 const int nx=(mx+1)&31,ny=(my+1)&31;
 const int fx=(x%(w/32))*256/(w/32);
 const int fy=((y*32)%h)*256/h;
 int a=light[my*32+mx],b=light[my*32+nx];
 int c=light[ny*32+mx],d=light[ny*32+nx];
 int top=(a*(256-fx)+b*fx)>>8;
 int bot=(c*(256-fx)+d*fx)>>8;
 return (top*(256-fy)+bot*fy)>>8;
}
int main(void){
 uint16_t u[1],l[1],su[1];
 int16_t sd[1];
 uint32_t packed[1];
 for(int a=0;a<256;a++)for(int b=0;b<256;b++){
  u[0]=(uint16_t)a;l[0]=(uint16_t)b;
  su[0]=(uint16_t)a;sd[0]=(int16_t)(b-a);
  int d=b-a;
  packed[0]=(uint32_t)(uint16_t)a|((uint32_t)(uint16_t)d<<16);
  for(int fy=0;fy<256;fy++){
   int old=life_light_interpolate_row(u,l,0,fy);
   int fast=life_light_interpolate_row_delta(u,l,0,fy);
   int pfast=life_light_interpolate_rows_packed(packed,0,fy);
   int pdelta=life_light_interpolate_rows_packed_delta(packed,0,fy);
   int sfast=life_light_interpolate_rows_split(su,sd,0,fy);
   if(old!=fast||old!=sfast||old!=pfast||old!=pdelta){
    fprintf(stderr,"light mismatch u=%d l=%d fy=%d old=%d delta=%d split=%d packed=%d pdelta=%d\n",
        a,b,fy,old,fast,sfast,pfast,pdelta);
    return 1;
   }
  }
 }
#if LIFE_TEXTURE_LUT
 life_texture_detail_init();
 for(unsigned phase=0;phase<256;phase++)for(unsigned energy=0;energy<256;energy++){
  int ref=life_phase_energy_light(phase,energy);
#if LIFE_RIDGE_GLOW
  ref+=life_energy_ridge((uint8_t)energy);
#else
  ref+=(int)energy/3;
#endif
  int fast=life_texture_detail(phase,energy);
  if(fast!=ref){
   fprintf(stderr,"texture LUT mismatch phase=%u energy=%u expected=%d got=%d\n",
       phase,energy,ref,fast);
   return 1;
  }
  for(int base=0;base<256;base+=51){
   int density=(int)((phase+energy)&255u);
   int trail=(int)((3u*phase+energy)&255u);
   int old=base+ref+2*trail+density/4;
   int now=base+fast+2*trail+density/4;
   old=old<0?0:(old>255?255:old);
   now=now<0?0:(now>255?255:now);
   CHECK(old==now);
  }
  if(phase<16)CHECK(life_texture_detail_fast(phase,energy)==ref);
 }
#endif
 for(unsigned p=0;p<16;p++){
  CHECK(life_phase_energy_light(p,0)==0);
  CHECK(life_phase_energy_light(p,255)==life_phase_tint(p));
  int prev=life_phase_tint((p+15)&15),d=life_phase_tint(p)-prev;
  CHECK(d<=7&&d>=-7);
  CHECK(life_phase_tint(15)==life_phase_tint(0));
 }
 uint32_t rand=0xf824ab30;
 for(int seed=0;seed<25;seed++){
  for(int i=0;i<1024;i++){
   rand=rand*1664525u+1013904223u;light[i]=(uint8_t)(rand>>23);
  }
  for(int m=0;m<3;m++){
   int w=m==0?128:(m==1?256:512);
   int h=m==0?120:240;
   int last_my=-1;
   for(int y=0;y<h;y++){
    int my=y*32/h,fy=((y*32)%h)*256/h;
    if(my!=last_my){
     life_light_prepare_rows(light,my,w,up,down);
     life_light_prepare_rows_split(light,my,w,split_up,split_dn);
     life_light_prepare_rows_packed(light,my,w,packed_up);
     last_my=my;
    }
    for(int x=0;x<w;x++){
     int got=life_light_interpolate_row(up,down,x,fy);
     int want=old_light(x,y,w,h);
     int sgot=life_light_interpolate_rows_split(split_up,split_dn,x,fy);
     int pgot=life_light_interpolate_rows_packed_delta(packed_up,x,fy);
     int pfull=life_light_interpolate_rows_packed(packed_up,x,fy);
     if(got!=want||sgot!=want||pgot!=want||pfull!=want){
      fprintf(stderr,"FAIL seed=%d world=%d x=%d y=%d got=%d want=%d split=%d packed=%d pfull=%d\n",
       seed,w,x,y,got,want,sgot,pgot,pfull);return 1;
     }
    }
   }
  }
 }
 int previous=-1;
 for(int e=0;e<=255;e++){
   int v=life_energy_ridge((uint8_t)e);
   CHECK(v>=previous && v<=128);
   previous=v;
 }
 CHECK(life_energy_ridge(0)==0);
 CHECK(life_energy_ridge(255)==127);
 puts("PASS exact 128x120/256x240/512x240 macro interpolation, 25 random worlds and monotone glow");
 return 0;
}
"""
class LightRowsTest(unittest.TestCase):
 def test_exact_macro_rows_and_glow(self):
  cc=shutil.which("clang") or shutil.which("cc")
  if not cc:self.skipTest("C compiler unavailable")
  with tempfile.TemporaryDirectory(prefix="life-light-rows-") as d:
   path=Path(d)/"test.c";out=Path(d)/"test";path.write_text(SRC)
   for flags in ([],["-DLIFE_TEXTURE_LUT=1","-DLIFE_RIDGE_GLOW=0"],
                 ["-DLIFE_TEXTURE_LUT=1","-DLIFE_RIDGE_GLOW=1"],
                 ["-DLIFE_TEXTURE_LUT=1","-DLIFE_TEXTURE_V2=1","-DLIFE_CLAMP_BRANCH=0"],
                 ["-DLIFE_TEXTURE_LUT=1","-DLIFE_TEXTURE_V2=1","-DLIFE_CLAMP_BRANCH=1"],
                 ["-DLIFE_TEXTURE_LUT=1","-DLIFE_TEXTURE_V2=1","-DLIFE_TEXTURE_LUT_FOLD=1"],
                 ["-DLIFE_TEXTURE_LUT=1","-DLIFE_TEXTURE_V2=1","-DLIFE_TEXTURE_LUT_FOLD=1","-DLIFE_CLAMP_BRANCH=1"]):
    compile=subprocess.run([cc,"-std=c11","-O2","-Wall","-Wextra","-Werror",
       "-pedantic",*flags,"-I",str(Path(__file__).parent),str(path),"-o",str(out)],
       capture_output=True,text=True,timeout=20)
    self.assertEqual(compile.returncode,0,compile.stderr)
    run=subprocess.run([str(out)],capture_output=True,text=True,timeout=25)
    self.assertEqual(run.returncode,0,run.stderr)
    self.assertIn("PASS exact",run.stdout)
if __name__=="__main__":unittest.main()
