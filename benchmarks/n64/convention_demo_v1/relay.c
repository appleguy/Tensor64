#include "demo.h"
#include <string.h>
static unsigned be16(const uint8_t *p) { return ((unsigned)p[0]<<8)|p[1]; }
static uint32_t crc32(const uint8_t *p,size_t n) {
    uint32_t c=~0u;
    while(n--) { c^=*p++; for(unsigned k=0;k<8;k++) c=(c>>1)^(0xedb88320u&-(c&1)); }
    return ~c;
}
bool demo_relay_frame(demo *d,const uint8_t *p,size_t n) {
    if(n<12 || n>DEMO_INPUT_MAX+12 || memcmp(p,"T64K",4) || p[4]!=1 || p[5]!=1) return false;
    unsigned len=be16(p+6);
    if(!len || len>DEMO_INPUT_MAX || n!=len+12) return false;
    uint32_t expected=((uint32_t)p[n-4]<<24)|((uint32_t)p[n-3]<<16)|((uint32_t)p[n-2]<<8)|p[n-1];
    if(crc32(p,n-4)!=expected) return false;
    return demo_submit(d,p+8,len);
}
