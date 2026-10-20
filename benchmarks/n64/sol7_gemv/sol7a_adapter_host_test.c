/* HOST-only integration acceptance for SOL7-A adapter and row layout.
 * Not evidence of VU behavior: guest binary tested separately.
 */
#include <stdint.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sol7_layout.h"
#include "sol7a_tile_adapter.h"
static uint32_t seed=0x4a66dcd1u;
static uint32_t rng(void){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
static int64_t floordiv(int64_t a,int64_t b){return a>=0?a/b:-1-((-1-a)/b);}
static int code(const uint8_t *src,unsigned rows,unsigned r,unsigned c) {
 size_t t=(size_t)(c/64)*(rows/8)+r/8;
 size_t p=t*256+((c%64)/4)*16+(r%8)*2;
 uint16_t w=((uint16_t)src[p]<<8)|src[p+1];
 return ((w>>(4*(c%4)))&15)-8;
}
static uint64_t count;
static void one(unsigned rows,unsigned cols,int w0,int a0,int S0) {
 size_t bytes=(size_t)rows*cols/2;
 uint8_t *canonical=malloc(bytes),*packed=malloc(bytes);
 int16_t *act=malloc(cols*sizeof(int16_t));
 int64_t *acc=calloc(rows,sizeof(int64_t));
 int32_t *result=malloc(rows*sizeof(int32_t));
 if(!canonical||!packed||!act||!acc||!result)abort();
 for(size_t i=0;i<bytes;i++)canonical[i]=(uint8_t)(w0>=0?w0*17u:rng());
 for(unsigned i=0;i<cols;i++)act[i]=(int16_t)(a0>-9000?a0:(int)(rng()%16383)-8191);
 if(!sol7_repack(packed,canonical,rows,cols))abort();
 unsigned groups=cols/64;
 for(unsigned g=0;g<groups;g++) {
   int16_t even[32],hi[32],lo[32];
   if(!sol7_preprocess_act(act+64*g,even,hi,lo))abort();
   int32_t sum=0;for(unsigned c=0;c<64;c++)sum+=act[64*g+c];
   uint16_t S=(uint16_t)(S0>0?S0:1+rng()%32767);
   for(unsigned r=0;r<rows;r+=8) {
     uint8_t raw[32];
     sol7a_raw_from_host_oracle(raw,packed+((size_t)g*(rows/8)+r/8)*256,even,hi,lo);
     if(!sol7a_finish_tile(acc+r,raw,sum,S)) {
       fprintf(stderr,"finish_tile failed %u %u %u %u\n",rows,cols,g,r);
       exit(1);
     }
   }
   /* Recalculate exactly the per-group sum and S for all rows:
      store in row-local reference right now to avoid reusing S RNG. */
   for(unsigned r=0;r<rows;r++){
     int64_t D=0;
     for(unsigned c=0;c<64;c++)D+=(int64_t)code(canonical,rows,r,g*64+c)*act[g*64+c];
     int64_t qr=floordiv(D*S,512);
     result[r] = g==0 ? (int32_t)qr : (int32_t)((int64_t)result[r]+qr);
   }
 }
 int32_t *finished=malloc(rows*sizeof(int32_t));
 if(!finished||!sol7a_finish_rows(finished,acc,rows))abort();
 for(unsigned r=0;r<rows;r++){
   if(finished[r]!=result[r]){
     fprintf(stderr,"BAD shape=%u/%u row=%u got=%"PRId32" want=%"PRId32"\n",
             rows,cols,r,finished[r],result[r]);exit(2);
   }
   count++;
 }
 free(finished);free(result);free(acc);free(act);free(packed);free(canonical);
}
int main(void){
 int acts[]={-8191,-8190,-1,0,1,8190,8191};
 int scales[]={1,2,3,255,256,511,512,513,16383,16384,32767};
 for(int n=0;n<16;n++)for(int a=0;a<7;a++)for(int s=0;s<11;s++)
   one(32,64,n,acts[a],scales[s]);
 const unsigned shapes[][2]={{512,512},{128,512},{1024,512},{512,1024},{8192,128}};
 for(unsigned i=0;i<5;i++)for(unsigned j=0;j<3;j++)
   one(shapes[i][0],shapes[i][1],-1,-9001,-1);
 if(count!=70528){fprintf(stderr,"wrong rows %"PRIu64"\n",count);return 3;}
 printf("HOST SOL7-A adapter PASS rows=%"PRIu64" (exhaustive + 5 shapes x3)\n",count);
}
