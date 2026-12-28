/* Synthetic signed weights, K-major planes and independent scalar answers. */
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

enum {
    ROWS=4, CHANNELS=64, K=512, GROUPS=8, STRIPS=2, BYTES=16512,
    CODE_BYTES=16384, ROM_AT=6009984, CART=0x10000000+ROM_AT, DRAM=6962928,
    CARRIER_AT=0x81000, ACT0=7507952, SUM0=7508976, OUT0=7496432,
    PITCH=26880, GUARD=64, CASES=10,
};
_Static_assert((ROM_AT % 131072) + BYTES <= 131072, "held must stay inside a page");
_Static_assert(ACT0+1024==SUM0 && OUT0+256<=ACT0 && SUM0+32+3*PITCH<7597480,
               "strict scratch footprint");
static uint8_t carrier[BYTES];
static uint8_t activation[ROWS][1024], sums[ROWS][32], answers[ROWS][256];

static void put16(uint8_t *dst, uint32_t value)
{
    dst[0]=(uint8_t)(value>>8);
    dst[1]=(uint8_t)value;
}
static void put32(uint8_t *dst, uint32_t value)
{
    put16(dst,value>>16);
    put16(dst+2,value);
}

static int weight(unsigned r,unsigned c)
{
    if (r%8==0) return -8;
    if (r%8==1) return 7;
    const unsigned x=(r+3)*0x9e3779b9u ^ (c+17)*0x4f1bbcdcu;
    return (int)(((x>>21)^(x>>13)^x)&15u)-8;
}
static int input(unsigned p,unsigned c)
{
    switch(p){
        case 0: return 8191;
        case 1: return -8191;
        case 2: return (c&1) ? 8191 : -8191;
        default:return (int)(((c+19)*0x06c7cbd5u>>10)%16383u)-8191;
    }
}
static unsigned scale(unsigned strip,unsigned group,unsigned quarter)
{
    const unsigned scales[8]={32767,513,512,0,1,32766,911,2687};
    return scales[(strip+group*3+quarter)&7];
}

static void make_fixture(void)
{
    for(unsigned g=0;g<GROUPS;g++){
        for(unsigned s=0;s<STRIPS;s++){
            unsigned i=2*g+s;
            for(unsigned j=0;j<4;j++){
                put16(carrier+CODE_BYTES+8*i+2*j,scale(s,g,j));
                for(unsigned lane=0;lane<8;lane++){
                    for(unsigned c=0;c<64;c+=4){
                        unsigned digits=0;
                        for(unsigned d=0;d<4;d++)
                            digits|=(unsigned)(weight(32*s+8*j+lane,64*g+c+d)+8)<<(4*d);
                        put16(carrier+1024*i+256*j+4*c+2*lane,digits);
                    }
                }
            }
        }
        for(unsigned p=0;p<ROWS;p++){
            int sum=0;
            for(unsigned c=0;c<64;c++){
                int v=input(p,64*g+c);
                put16(activation[p]+128*g+2*c,(unsigned)v);
                sum+=v;
            }
            put32(sums[p]+4*g,(unsigned)sum);
        }
    }
    for(unsigned p=0;p<ROWS;p++)for(unsigned r=0;r<CHANNELS;r++){
        int64_t y=0;
        for(unsigned g=0;g<GROUPS;g++){
            int dot=0;
            for(unsigned c=64*g;c<64*(g+1);c++) dot+=weight(r,c)*input(p,c);
            int64_t term=(int64_t)dot*scale(r/32,g,(r/8)%4);
            y+=term>=0 ? term/512 : -((-term+511)/512);
        }
        unsigned at=32*(r/8)+2*(r%8);
        put16(answers[p]+at,(uint32_t)y);
        put16(answers[p]+at+16,(uint32_t)y>>16);
    }
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.58 */
