#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>

/* Held coordinates. Each shape writes one complete K-major slab. */
enum { ROWS=4, SHAPES=3, PER_SHAPE=10, GUARD=64, ACT0=7507952, PITCH=26880,
       LOW=6962928-GUARD, HIGH=7511392+256+PITCH*3+GUARD };
_Static_assert(HIGH<=7597480,"strict arena");
typedef struct {
    char tag;
    unsigned strips,groups,base,out0;
} geometry;
static const geometry panel[]={
    {'w',7,8,6962928,7494640},
    {'m',6,8,7309680,7500016},
    {'l',2,26,7359216,7511392},
};
static unsigned codes(const geometry *g){return g->strips*g->groups*1024;}
static unsigned payload(const geometry *g){return g->strips*g->groups*1032;}
static unsigned sum0(const geometry *g){return ACT0+128*g->groups;}
static unsigned requests(const geometry *g){return 4+g->strips*(11+6*g->groups);}
static unsigned sp_bytes(const geometry *g){
    return payload(g)+g->strips*(g->groups+1)*512+16*g->groups;
}
static uint8_t carrier[57792],activation[ROWS][3328],sums[ROWS][104],answers[ROWS][896];
#include "synthetic.inc"

/* Build independent signed scalar answers. Reject even an intermediate
   overflow, particularly across the 26 groups of the longer projection. */
static bool fixture(const geometry *g)
{
    unsigned n=g->strips,q=g->groups;
    if(payload(g)>sizeof carrier || sum0(g)+4*q>HIGH) return false;
    for(unsigned p=0;p<ROWS;p++)for(unsigned k=0;k<q;k++){
        int sum=0;
        for(unsigned i=0;i<64;i++){
            int value=input(p,k*64+i);
            sum+=value;
            put16(activation[p]+128*k+2*i,(uint16_t)value);
        }
        put32(sums[p]+4*k,(uint32_t)sum);
    }
    for(unsigned k=0;k<q;k++)for(unsigned s=0;s<n;s++){
        unsigned block=k*n+s;
        for(unsigned j=0;j<4;j++){
            put16(carrier+codes(g)+8*block+2*j,scale(s,k,j));
            for(unsigned lane=0;lane<8;lane++)for(unsigned i=0;i<64;i+=4){
                unsigned value=0;
                for(unsigned d=0;d<4;d++)
                    value|=(unsigned)(weight(32*s+8*j+lane,64*k+i+d)+8)<<(4*d);
                put16(carrier+1024*block+256*j+4*i+2*lane,value);
            }
        }
    }
    for(unsigned p=0;p<ROWS;p++)for(unsigned r=0;r<32*n;r++){
        int64_t y=0;
        for(unsigned k=0;k<q;k++){
            int32_t dot=0;
            for(unsigned i=64*k;i<64*k+64;i++)
                dot+=input(p,i)*weight(r,i);
            int64_t prod=(int64_t)dot*scale(r/32,k,(r/8)%4);
            y+=prod<0?-((-prod+511)/512):prod/512;
            if(y<INT32_MIN || y>INT32_MAX) return false;
        }
        unsigned off=32*(r/8)+2*(r%8);
        put16(answers[p]+off,(uint32_t)y);
        put16(answers[p]+off+16,(uint32_t)y>>16);
    }
    return true;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.67 */
