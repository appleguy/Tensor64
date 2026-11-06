/* Package unchanged Engram rows used by the fixed booth menu. The original
 * CPU kernel discovers addresses through its existing cart_read callback.
 * No generated answers are stored in the ROM or sent to the live backend. */
#include "e2e_core.h"
#include "demo.h"
#include "assets.h"
#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CART_BASE=0x10800000u, ROW_BYTES=66, MAX_ROWS=16384 };
static uint8_t *tables;
static size_t table_bytes;
static uint32_t addresses[MAX_ROWS];
static unsigned row_count;
static void fail(const char *s) { fprintf(stderr,"%s\n",s); exit(1); }
static void *read_file(const char *path,size_t *size) {
    FILE *f=fopen(path,"rb"); if(!f) fail("cannot open input");
    if(fseek(f,0,SEEK_END)) fail("cannot size input");
    long n=ftell(f); if(n<=0 || fseek(f,0,SEEK_SET)) fail("invalid input size");
    *size=(size_t)n; void *p=malloc(*size);
    if(!p || fread(p,1,*size,f)!=*size || fclose(f)) fail("cannot read input");
    return p;
}
static void collect(void *ctx,void *dst,uint32_t address,size_t n) {
    (void)ctx;
    if(address<CART_BASE || n!=ROW_BYTES || address-CART_BASE>table_bytes-n) fail("invalid row read");
    memcpy(dst,tables+(address-CART_BASE),n);
    for(unsigned i=0;i<row_count;i++) if(addresses[i]==address) return;
    if(row_count==MAX_ROWS) fail("menu row map exceeds original G1 limit");
    addresses[row_count++]=address;
}
static int compare(const void *a,const void *b) {
    uint32_t x=*(const uint32_t *)a,y=*(const uint32_t *)b;
    return (x>y)-(x<y);
}
static void be32(uint8_t *p,uint32_t n) { p[0]=n>>24;p[1]=n>>16;p[2]=n>>8;p[3]=n; }
int main(int argc,char **argv) {
    if(argc!=4) return 2;
    size_t weights_bytes; uint8_t *weights=read_file(argv[1],&weights_bytes);
    tables=read_file(argv[2],&table_bytes);
    static e_model model; static e_state state;
    if(!e_model_load(&model,weights,weights_bytes) || !model.is_v2) fail("L110 V2 weights required");
    e_model_set_engram_tables(&model,NULL,CART_BASE);
    e_backend backend=e_cpu_backend; backend.cart_read=collect;
    for(unsigned p=0;p<convention_assets.menu_count;p++) {
        const demo_question *q=&convention_assets.menu[p]; unsigned ids[E_CTX];
        unsigned count=demo_tokenize((const uint8_t *)q->text,strlen(q->text),ids,E_CTX);
        if(!count || count+q->cap>E_CTX) fail("menu context overflow");
        e_state_reset(&state); int token=0;
        for(unsigned i=0;i<count;i++) {
            token=e_step(&model,&state,&backend,ids[i],i+1==count);
            if(token<0) fail("menu prefill failed");
        }
        unsigned generated=0;
        while(token>0 && generated<q->cap) {
            generated++;
            if(generated==q->cap) break;
            e_engram_prefetch(&model,&state,(unsigned)token,&backend);
            token=e_step(&model,&state,&backend,(unsigned)token,true);
            if(token<0) fail("menu generation failed");
        }
        printf("%s rows=%u generated=%u\n",q->id,row_count,generated); fflush(stdout);
    }
    qsort(addresses,row_count,sizeof addresses[0],compare);
    size_t data_offset=(260u+row_count*8u+15u)&~15u;
    size_t bytes=data_offset+row_count*80u;
    uint8_t *compact=calloc(1,bytes); if(!compact) fail("cannot allocate package");
    memcpy(compact,tables,256); memcpy(compact,"T64ENG02",8); be32(compact+256,row_count);
    for(unsigned i=0;i<row_count;i++) {
        be32(compact+260+i*8,addresses[i]);
        be32(compact+264+i*8,CART_BASE+(uint32_t)data_offset+i*80u);
        memcpy(compact+data_offset+i*80u,tables+addresses[i]-CART_BASE,ROW_BYTES);
    }
    FILE *f=fopen(argv[3],"wb");
    if(!f || fwrite(compact,1,bytes,f)!=bytes || fclose(f)) fail("cannot write package");
    printf("{\"menu_questions\":%u,\"rows\":%u,\"map_bytes\":%u,\"package_bytes\":%zu,\"row_bytes_unchanged\":true}\n",convention_assets.menu_count,row_count,row_count*8u,bytes);
    free(compact);free(tables);free(weights); return 0;
}
