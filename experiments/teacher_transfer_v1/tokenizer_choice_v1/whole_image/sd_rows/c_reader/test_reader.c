#include "row_reader.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void put32(uint8_t *p, uint32_t n) {p[0]=(uint8_t)(n>>24);p[1]=(uint8_t)(n>>16);p[2]=(uint8_t)(n>>8);p[3]=(uint8_t)n;}
static void sign_sector(uint8_t *p) {put32(p+508,t64_crc32(p,508));}
typedef struct {uint8_t sector[512]; t64_row_status status; size_t size; uint32_t lba,timeout; int calls;} mock;
static t64_row_status fetch(void *c,uint32_t lba,uint8_t *dst,size_t cap,uint32_t timeout,size_t *actual) {
    mock *m=c; assert(cap==512); m->calls++; m->lba=lba; m->timeout=timeout;
    memcpy(dst,m->sector,512); *actual=m->size; return m->status;
}
int main(void) {
    uint8_t w[36]={0}, s[512]={0}, stage[512]; const uint8_t *row=(const uint8_t *)1;
    t64_row_manifest m, saved; mock b={{0},T64_ROW_OK,512,0,0,0}; size_t i;
    assert(t64_crc32((const uint8_t *)"123456789",9)==UINT32_C(0xcbf43926));
    assert(t64_crc32((const uint8_t *)"",0)==0);
    memcpy(w,"T64R",4); put32(w+4,1); put32(w+8,272); put32(w+12,512);
    put32(w+16,2); put32(w+20,UINT32_MAX-1); put32(w+24,2); put32(w+28,1); put32(w+32,UINT32_MAX);
    assert(t64_row_manifest_decode(&m,w,sizeof w)==T64_ROW_OK); saved=m;
    assert(t64_row_manifest_decode(&m,w,35)==T64_ROW_MANIFEST);
    for(i=0;i<36;i+=4) {uint8_t old=w[i+3]; w[i+3]^=1; if(i==28 || i==32) {w[i+3]=old;continue;} assert(t64_row_manifest_decode(&m,w,36)==T64_ROW_MANIFEST); w[i+3]=old;}
    assert(!memcmp(&m,&saved,sizeof m));
    put32(w+20,UINT32_MAX); assert(t64_row_manifest_decode(&m,w,36)==T64_ROW_MANIFEST);
    m=saved; sign_sector(s); assert(t64_row_validate(s,512)==T64_ROW_OK);
    assert(t64_row_validate(s,511)==T64_ROW_SHORT); assert(t64_row_validate(s,513)==T64_ROW_SHORT);
    for(i=0;i<512;i++) {s[i]^=1; assert(t64_row_validate(s,512)==T64_ROW_INTEGRITY); s[i]^=1;}
    s[272]=1; sign_sector(s); assert(t64_row_validate(s,512)==T64_ROW_INTEGRITY); s[272]=0; sign_sector(s);
    memcpy(b.sector,s,512);
    assert(t64_row_fetch(&m,1,stage,512,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_OK && row==stage && b.lba==UINT32_MAX && b.timeout==15);
    assert(t64_row_fetch(&m,0,stage,512,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_OK && b.lba==UINT32_MAX-1);
    assert(t64_row_fetch(&m,2,stage,512,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_BOUNDS && !row && b.calls==2);
    b.status=T64_ROW_TIMEOUT; assert(t64_row_fetch(&m,0,stage,512,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_TIMEOUT && !row);
    b.status=T64_ROW_BACKEND; assert(t64_row_fetch(&m,0,stage,512,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_BACKEND && !row);
    b.status=T64_ROW_OK; b.size=511; assert(t64_row_fetch(&m,0,stage,512,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_SHORT && !row);
    b.size=512; b.sector[0]^=1; assert(t64_row_fetch(&m,0,stage,512,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_INTEGRITY && !row);
    assert(t64_row_fetch(&m,0,stage,511,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_ARGUMENT && !row);
    assert(t64_row_fetch(&m,0,stage,512,fetch,&b,0,1,UINT32_MAX,&row)==T64_ROW_ARGUMENT && !row);
    assert(t64_row_fetch(&m,0,stage,512,fetch,&b,15,2,UINT32_MAX,&row)==T64_ROW_MANIFEST && !row);
    m.count=0; assert(t64_row_fetch(&m,0,stage,512,fetch,&b,15,1,UINT32_MAX,&row)==T64_ROW_MANIFEST && !row);
    puts("C unit tests passed"); return 0;
}
