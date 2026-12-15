/* Public host fixture. No SDK, model, ROM or console. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint16_t l1_be16(const uint8_t *p) {
    return ((uint16_t)p[0] << 8) | p[1];
}
static float l1_half(uint16_t h) {
    int e = (h >> 10) & 31;
    float m = (float)(h & 1023);
    float v = e ? ldexpf(1024.0f + m, e - 25) : ldexpf(m, -24);
    return h & 0x8000 ? -v : v;
}
#include "router_lut.h"

static uint32_t st=11;
static uint32_t rng(void){st=st*1664525u+1013904223u;return st;}
static void exact(float *dst,const float *z,const uint8_t *p) {
    for (unsigned i=0;i<29;i++) {
        float scale=l1_half(l1_be16(p+29*512+2*i)),s=0;
        const int8_t *row=(const int8_t *)(p+512*i);
        for (unsigned c=0;c<512;c++) s+=z[c]*((float)row[c]*scale);
        dst[i]=s;
    }
}
int main(void){
    uint8_t p[29*514];float z[512],out[29],ref[29];
    uint16_t scale[]={0,0x8000,1,0x3ff,0x400,0x3c00,0x7bff,0x3555,0x8fff,0xc488};
    unsigned reassoc=0;
    for (unsigned a=0;a<512;a++) {
        for(unsigned i=0;i<512;i++)
            z[i]=a==0?0:a<3?(i%2==0?1:-1):a%5==1?(i==a? -3.0f:0.0f):
             (float)((int)(rng()>>8)-0x800000)*0x1.43ap-20f;
        for(unsigned i=0;i<29;i++){
            for (unsigned k=0;k<512;k++)p[512*i+k]=a<32?(k+i+a)&255:a<64?(k%2?0x80:127):rng()>>24;
            unsigned sc=a<60?scale[(a+i)%10]:rng()%0x7c00;
            p[29*512+i*2]=sc>>8;p[29*512+i*2+1]=sc;
        }
        exact(ref,z,p);
        l1_route_dots(out,z,p);
        if(memcmp(ref,out,sizeof ref))return 1;
        /* Bad control. A scale pulled past the reduction is not an exact transformation. */
        for(unsigned i=0;i<29;i++){
            float sum=0;
            for(unsigned j=0;j<512;j++)sum+=z[j]*(float)(int8_t)p[512*i+j];
            sum*=l1_half(l1_be16(p+29*512+2*i));
            reassoc+=memcmp(&sum,&ref[i],4)!=0;
        }
    }
    printf("{\"rows\":%d,\"fail\":0,\"bad_control\":%u}\n",512*29,reassoc);
    return reassoc?0:2;
}
