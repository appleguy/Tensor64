/* Host proof of SOL7 affine identity, 48-bit lane accumulator and Q6 floor.
 * Not a substitute for guest RSP numeric verification.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include "sol7_layout.h"
static uint32_t state=0x916b37e1u;
static uint32_t rnd(void){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
static int64_t floor64(int64_t x,int64_t d){return x>=0? x/d : -1-((-1-x)/d);}
static int get_n(const uint8_t *src,unsigned rows,unsigned r,unsigned c) {
 size_t t=(size_t)(c/64)*(rows/8)+r/8;
 size_t p=t*256+((c%64)/4)*16+(r%8)*2;
 unsigned word=((unsigned)src[p]<<8)|src[p+1];
 return (int)((word>>(4*(c%4)))&15u);
}
static int check_case(unsigned rows,unsigned cols,int exhaustive_w,int exhaustive_act,int exhaustive_s) {
 size_t num=(size_t)rows*cols/2;
 uint8_t *canonical=malloc(num),*packed=malloc(num);
 int16_t *act=malloc(cols*sizeof(*act));
 uint16_t *scales=malloc((size_t)rows*cols/512*sizeof(*scales));
 int64_t *outs=calloc(rows,sizeof(*outs)),*refs=calloc(rows,sizeof(*refs));
 if(!canonical||!packed||!act||!scales||!outs||!refs){fprintf(stderr,"alloc failed\n");return 0;}
 for(size_t i=0;i<num;i++)canonical[i]=(exhaustive_w>=0)?(uint8_t)(exhaustive_w*17u):(uint8_t)rnd();
 for(unsigned i=0;i<cols;i++) act[i]=(exhaustive_act>=-8191)?(int16_t)exhaustive_act:(int16_t)((int)(rnd()%16383)-8191);
 for(size_t i=0;i<(size_t)rows*cols/512;i++)
   scales[i]=(exhaustive_s>=0)?(uint16_t)exhaustive_s:(uint16_t)(1+rnd()%32767);
 if(!sol7_repack(packed,canonical,rows,cols))return 0;
 for(unsigned g=0;g<cols/64;g++) {
   int16_t even[32],hi[32],lo[32];
   if(!sol7_preprocess_act(act+g*64,even,hi,lo))return 0;
   int32_t sum=0;for(unsigned j=0;j<64;j++)sum+=act[g*64+j];
   for(unsigned r=0;r<rows;r++) {
     unsigned lane=r%8;unsigned tile=r/8;
     int64_t acc=0,refdot=0;
     for(unsigned pair=0;pair<32;pair++) {
       unsigned col=g*64+pair*2;
       unsigned b=packed[((size_t)g*(rows/8)+tile)*256+pair*8+lane];
       unsigned luv=b<<7; unsigned n1=(luv*32u)>>16; /* VMUDL */
       int64_t p0=(int64_t)luv*even[pair]; /* VMUDN */
       int64_t p1=(int64_t)n1*hi[pair]*65536; /* VMADH */
       int64_t p2=(int64_t)n1*lo[pair]; /* VMADN */
       acc+=p0;acc+=p1;acc+=p2;
       if(acc<-(INT64_C(1)<<47)||acc>=(INT64_C(1)<<47)){
         fprintf(stderr,"accumulator 48-bit overflow\n");return 0;}
       int n0=get_n(canonical,rows,r,col),nx=get_n(canonical,rows,r,col+1);
       if(sol7_byte_code(packed,rows,r,col)!=n0-8||sol7_byte_code(packed,rows,r,col+1)!=nx-8){
         fprintf(stderr,"bad repack\n");return 0;}
       refdot+=(int64_t)(n0-8)*act[col]+(int64_t)(nx-8)*act[col+1];
     }
     int64_t scaled=acc-(int64_t)sum*1024;
     if(scaled!=refdot*128||scaled<INT32_MIN||scaled>INT32_MAX){
       fprintf(stderr,"scaled dot mismatch r=%u g=%u scaled=%"PRId64" ref=%"PRId64"\n",r,g,scaled,refdot*128);return 0;
     }
     uint16_t S=scales[(size_t)g*(rows/8)+tile];
     int64_t dh=floor64(scaled,65536),dl=scaled-dh*65536;
     int64_t q=dh*S+(dl*S)/65536; /* VMUDL followed by VMADM */
     int64_t qr=floor64(refdot*S,512);
     if(q!=qr){fprintf(stderr,"Q6 mismatch row=%u g=%u q=%"PRId64" ref=%"PRId64"\n",r,g,q,qr);return 0;}
     outs[r]+=q;refs[r]+=qr;
   }
 }
 for(unsigned r=0;r<rows;r++){if(outs[r]!=refs[r] || outs[r]<INT32_MIN || outs[r]>INT32_MAX) return 0;}
 free(canonical);free(packed);free(act);free(scales);free(outs);free(refs);
 return 1;
}
static int test_pair_exhaustive(void) {
 const int acts[]={-8191,-8190,-1,0,1,8190,8191};
 const int scales[]={1,2,3,127,128,255,256,511,512,16384,32767};
 unsigned long checked=0;
 for(int n0=0;n0<16;n0++) for(int n1=0;n1<16;n1++)
 for(unsigned a=0;a<7;a++)for(unsigned b=0;b<7;b++){
   int16_t v[64]={0},ev[32],hi[32],lo[32];
   v[0]=(int16_t)acts[a];v[1]=(int16_t)acts[b];
   if(!sol7_preprocess_act(v,ev,hi,lo))return 0;
   unsigned p=(unsigned)n0+16u*(unsigned)n1;
   unsigned H=((p<<7)*32u)>>16;
   int64_t acc=(int64_t)(p<<7)*ev[0]+(int64_t)H*hi[0]*65536+(int64_t)H*lo[0];
   acc-=1024*(int64_t)(v[0]+v[1]);
   int64_t dot=(int64_t)(n0-8)*v[0]+(int64_t)(n1-8)*v[1];
   if(acc!=dot*128) return 0;
   for(unsigned s=0;s<11;s++){
     int64_t head=floor64(acc,65536),low=acc-head*65536,S=scales[s];
     int64_t got=head*S+(low*S)/65536;
     int64_t want=floor64(dot*S,512);
     if(got!=want) return 0;
     checked++;
   }
 }
 printf("HOST exhaustive paired nibbles/activation combinations=%lu\n",checked);
 return checked==137984;
}
int main(void){
 if(!test_pair_exhaustive())return 3;
 const unsigned shapes[][2]={{512,512},{128,512},{1024,512},{512,1024},{8192,128}};
 const int acts[]={-8191,-8190,-1,0,1,8190,8191};
 const int scales[]={1,2,3,127,128,255,256,511,512,16384,32767};
 unsigned long passed=0;
 for(int w=0;w<16;w++)for(unsigned a=0;a<7;a++)for(unsigned s=0;s<11;s++){
   if(!check_case(32,64,w,acts[a],scales[s]))return 1;passed++;
 }
 for(unsigned k=0;k<5;k++)for(unsigned trial=0;trial<3;trial++) {
   if(!check_case(shapes[k][0],shapes[k][1],-1,-32768,-1))return 2;passed++;
 }
 puts("HOST PASS: 16x7x11 boundary + 5 shapes x3 random; SOL7 packed-byte affine ACC/Q6 identity");
 printf("HOST cases=%lu, total-row-results=70528 (39424 exhaustive + 31104 randomized-shape)\n",passed);
 return 0;
}
