#include "sol7a_full_pack.h"
#include "sol7_layout.h"
#include <limits.h>
#include <string.h>
static void wr16(uint8_t *p,uint16_t v){p[0]=(uint8_t)(v>>8);p[1]=(uint8_t)v;}
static uint16_t rd16(const uint8_t *p){return (uint16_t)(((unsigned)p[0]<<8)|p[1]);}
static bool shape(unsigned rows,unsigned cols) {
    return rows && cols && !(rows&31) && !(cols&63) && cols<=1024;
}
size_t sol7a_full_weight_bytes(unsigned rows,unsigned cols) {
    return shape(rows,cols) ? (size_t)rows*cols/2:0;
}
size_t sol7a_full_meta_bytes(unsigned rows,unsigned cols) {
    return shape(rows,cols) ? (size_t)(rows/32)*(cols/64)*288:0;
}
bool sol7a_full_pack_weights(uint8_t *dst,const uint8_t *canonical,
                             unsigned rows,unsigned cols) {
    if(!dst||!canonical||dst==canonical||!shape(rows,cols))return false;
    unsigned K=cols/64;
    for(unsigned chunk=0;chunk<rows/32;chunk++)
        for(unsigned g=0;g<K;g++)
            for(unsigned sub=0;sub<4;sub++) {
                size_t from=((size_t)g*(rows/8)+chunk*4+sub)*256;
                size_t to=((size_t)chunk*K+g)*1024+sub*256;
                memcpy(dst+to,canonical+from,256);
            }
    return true;
}
bool sol7a_full_pack_metadata(uint8_t *dst,const int16_t *act,
                             const uint16_t *scales,const int32_t *sums,
                             unsigned rows,unsigned cols) {
    if(!dst||!act||!scales||!sums||!shape(rows,cols))return false;
    unsigned K=cols/64;
    for(unsigned chunk=0;chunk<rows/32;chunk++)
      for(unsigned g=0;g<K;g++) {
        uint8_t *m=dst+((size_t)chunk*K+g)*288;
        int16_t even[32],hi[32],lo[32];
        if(!sol7_preprocess_act(act+g*64,even,hi,lo))return false;
        int32_t chk=0;
        for(unsigned i=0;i<64;i++)chk+=act[g*64+i];
        if(chk!=sums[g])return false; /* reject stale/incorrect sums */
        int64_t cbias=-(int64_t)chk*1024;
        if(cbias<INT32_MIN||cbias>INT32_MAX)return false;
        uint32_t bias=(uint32_t)(int32_t)cbias;
        for(unsigned pair=0;pair<32;pair++) {
            wr16(m+2*pair,(uint16_t)even[pair]);
            wr16(m+64+2*pair,(uint16_t)hi[pair]);
            wr16(m+128+2*pair,(uint16_t)lo[pair]);
        }
        for(unsigned lane=0;lane<8;lane++) {
            wr16(m+192+2*lane,(uint16_t)bias);
            wr16(m+208+2*lane,(uint16_t)(bias>>16));
        }
        for(unsigned sub=0;sub<4;sub++) {
            uint16_t s=scales[(size_t)g*(rows/8)+chunk*4+sub];
            if(!s||s>32767)return false;
            for(unsigned lane=0;lane<8;lane++)
                wr16(m+224+sub*16+lane*2,s);
        }
      }
    return true;
}
int32_t sol7a_full_read_output(const uint8_t *raw,unsigned row) {
    unsigned sub=(row%32)/8,lane=row%8,chunk=row/32;
    const uint8_t *p=raw+(size_t)chunk*192+sub*48;
    uint32_t bits=((uint32_t)rd16(p+16+2*lane)<<16)|rd16(p+2*lane);
    /* Avoid implementation-defined uint32 -> signed32 conversion. */
    int64_t v=bits<=INT32_MAX?(int64_t)bits:(int64_t)bits-INT64_C(4294967296);
    return (int32_t)v;
}


bool sol7a_full_read_output_checked(int32_t *out,const uint8_t *raw,unsigned row) {
    if(!out||!raw)return false;
    const unsigned sub=(row%32)/8,lane=row%8,chunk=row/32;
    const uint8_t *p=raw+(size_t)chunk*192+sub*48;
    uint16_t hi48=rd16(p+32+2*lane);
    uint16_t mid=rd16(p+16+2*lane);
    if(hi48!=(mid&0x8000?UINT16_C(0xffff):0))return false;
    *out=sol7a_full_read_output(raw,row);
    return true;
}
bool sol7a_full_decode_checked(int32_t *out,const uint8_t *raw,unsigned rows) {
    if(!out||!raw||!rows||(rows%32))return false;
    /* Two-pass atomic rejection: no output rows modified on failure. */
    for(unsigned r=0;r<rows;r++) {
        const unsigned sub=(r%32)/8,lane=r%8,chunk=r/32;
        const uint8_t *p=raw+(size_t)chunk*192+sub*48;
        uint16_t mid=rd16(p+16+2*lane), hi48=rd16(p+32+2*lane);
        if(hi48!=(mid&0x8000?UINT16_C(0xffff):0))return false;
    }
    for(unsigned r=0;r<rows;r++)out[r]=sol7a_full_read_output(raw,r);
    return true;
}
