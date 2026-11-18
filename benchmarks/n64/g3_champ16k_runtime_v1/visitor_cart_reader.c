#include "visitor_cart_reader.h"
#include <string.h>

static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3];
}
static int fetch(visitor_cart *c, uint32_t off, void *p, size_t n) {
    return off <= c->size && n <= (size_t)(c->size-off) && c->read(c->opaque, off, p, n);
}
int visitor_cart_init(visitor_cart *c, visitor_cart_read read, void *opaque, uint32_t size) {
    uint8_t h[36];
    if (!c || !read) return 0;
    memset(c,0,sizeof *c); c->read=read; c->opaque=opaque; c->size=size;
    c->cached_block=UINT32_MAX;
    if (!fetch(c,0,h,sizeof h) || memcmp(h,"T64TOKC1",8)) return 0;
    c->count=be32(h+8); c->merges=be32(h+12); c->slots=be32(h+16);
    c->byte_off=be32(h+20); c->index_off=be32(h+24);
    c->pool_off=be32(h+28); c->hash_off=be32(h+32);
    if (!c->count || c->count==UINT32_MAX || c->slots<32 ||
        (c->slots & (c->slots-1)) || c->slots > UINT32_MAX/16 ||
        c->merges > c->slots/2 || c->byte_off != 36 ||
        c->index_off != c->byte_off+1024 ||
        c->count > (UINT32_MAX-c->index_off)/8 ||
        c->pool_off != c->index_off+c->count*8 ||
        c->hash_off < c->pool_off || (c->hash_off & 511) ||
        c->hash_off > size || c->slots*16 > size-c->hash_off) return 0;
    c->special_off=c->hash_off+c->slots*16;
    uint8_t raw[4];
    if (!fetch(c,c->special_off,raw,4)) return 0;
    c->special_count=be32(raw);
    if (c->special_off>size-4 || c->special_count>(size-c->special_off-4)/4) return 0;
    return 1;
}
int visitor_cart_special_id(visitor_cart *c, uint32_t index, uint32_t *id) {
    uint8_t raw[4];
    if (!c || !id || index>=c->special_count ||
        !fetch(c,c->special_off+4+index*4,raw,4)) return 0;
    *id=be32(raw); return *id<c->count;
}
int visitor_cart_byte_id(visitor_cart *c, uint8_t byte, uint32_t *id) {
    uint8_t raw[4];
    if (!c || !id || !fetch(c,c->byte_off+4u*byte,raw,sizeof raw)) return 0;
    *id=be32(raw); return *id<c->count;
}
int visitor_cart_pair(visitor_cart *c, uint32_t a, uint32_t b, uint32_t *out, uint32_t *rank) {
    if (!c || !out || !rank || a>=c->count || b>=c->count || !c->slots) return -1;
    uint32_t h=(a*0x9e3779b1u)^(b*0x85ebca6bu); h^=h>>16;
    uint32_t slot=h&(c->slots-1);
    for (uint32_t i=0;i<c->slots;i++,slot=(slot+1)&(c->slots-1)) {
        uint32_t block=slot/VISITOR_CART_HASH_PAGE_SLOTS;
        if (c->cached_block!=block) {
            c->cached_block=UINT32_MAX;
            if (!fetch(c,c->hash_off+block*VISITOR_CART_HASH_PAGE_BYTES,c->block,sizeof c->block)) return -1;
            c->cached_block=block;
        }
        const uint8_t *p=c->block+(slot%VISITOR_CART_HASH_PAGE_SLOTS)*16;
        uint32_t x=be32(p),y=be32(p+4);
        if (x==UINT32_MAX) return 0;
        if (x==a && y==b) {
            *out=be32(p+8); *rank=be32(p+12);
            return *out<c->count && *rank<c->merges ? 1 : -1;
        }
    }
    return -1;
}
int visitor_cart_piece(visitor_cart *c, uint32_t id, uint8_t *dst, size_t cap, size_t *length) {
    uint8_t raw[8];
    if (!c || !length || id>=c->count || !fetch(c,c->index_off+8*id,raw,sizeof raw)) return 0;
    uint32_t off=be32(raw), n=be32(raw+4);
    if (off>c->hash_off-c->pool_off || n>c->hash_off-c->pool_off-off || n>cap || (n && !dst)) return 0;
    if (n && !fetch(c,c->pool_off+off,dst,n)) return 0;
    *length=n; return 1;
}

uint32_t visitor_cart_base_extent(const visitor_cart *c) {
    return c->special_off + 4u + 4u*c->special_count;
}
int visitor_cart_lfm3_index(visitor_cart *c, uint32_t *rows_off, uint32_t *count) {
    uint8_t h[12];
    uint32_t off=visitor_cart_base_extent(c);
    if (!fetch(c,off,h,sizeof h) || memcmp(h,"T64LFM31",8)) return 0;
    uint32_t n=be32(h+8), rest=c->size-off-sizeof h;
    if ((rest%8) || n!=rest/8 || n>c->count) return 0;
    *rows_off=off+sizeof h; *count=n;
    return 1;
}
int visitor_cart_lfm3_whole(visitor_cart *c, uint32_t off, uint32_t count,
                           const uint8_t *src, size_t n, uint32_t *id) {
    uint32_t key=2166136261u;
    for (size_t j=0;j<n;j++) key=(key^src[j])*16777619u;
    uint32_t lo=0, hi=count;
    uint8_t row[8];
    while (lo<hi) {
        uint32_t mid=lo+(hi-lo)/2;
        if (!fetch(c,off+8u*mid,row,sizeof row)) return -1;
        if (be32(row)<key) lo=mid+1; else hi=mid;
    }
    for (;lo<count;lo++) {
        if (!fetch(c,off+8u*lo,row,sizeof row)) return -1;
        if (be32(row)!=key) break;
        uint32_t candidate=be32(row+4);
        uint8_t bytes[512]; size_t len;
        if (!visitor_cart_piece(c,candidate,bytes,sizeof bytes,&len)) return -1;
        if (len==n && !memcmp(bytes,src,n)) { *id=candidate; return 1; }
    }
    return 0;
}
