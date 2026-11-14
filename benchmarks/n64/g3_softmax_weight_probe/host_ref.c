#include <stdio.h>
#include <string.h>
#include "softmax_weight.h"
static uint32_t hash(const void*p0,unsigned b){const uint8_t*p=p0;uint32_t c=0xffffffffu;while(b--){c^=*p++;for(int k=0;k<8;k++)c=(c>>1)^(0xedb88320u&-(c&1u));}return ~c;}
int main(){int32_t kd[SW_CTX];float ks[SW_CTX],vs[SW_CTX];int16_t w[SW_CTX];unsigned sz[]={32,64,128,200,256};
for(unsigned pat=0;pat<3;pat++)for(int s=0;s<5;s++){unsigned n=sz[s];uint32_t r=12345u+pat;
for(unsigned t=0;t<SW_CTX;t++){r=r*1664525u+1013904223u;kd[t]=pat==0?(int32_t)(t%61)*700-20000:pat==1?(t==n/3?900000:(int32_t)(r>>20)-2048):(int32_t)(r>>12)-(1<<19);ks[t]=0.5f+(float)(t%7)/8.0f;vs[t]=0.25f+(float)(t%5)/4.0f;}
float ws;sw_softmax_weight(n,kd,0.0123f,ks,vs,w,&ws);uint16_t wbe[SW_CTX];for(int i=0;i<SW_CTX;i++){uint16_t u=(uint16_t)w[i];wbe[i]=(uint16_t)((u>>8)|(u<<8));}union{float f;uint32_t u;}c={ws};printf("pat=%u,n=%u,crc=%08x,ws=%08x\n",pat,n,hash(wbe,sizeof wbe),c.u);}}
