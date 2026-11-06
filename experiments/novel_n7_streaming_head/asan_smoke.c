/* Standalone address/UB sanitizer check of native buffers, partial vocab,
 * forced later-block-first ties, fallback and complete two-factor head. */
#include "skip.c"
#include <stdio.h>

int main(void) {
    const unsigned vocabs[] = {1,7,8,9,127,128,129,16383,16384};
    const unsigned sizes[] = {8,32,128,512};
    unsigned calls=0;
    for (unsigned v=0;v<sizeof(vocabs)/sizeof(vocabs[0]);++v) {
        unsigned vocab=vocabs[v], rows=(vocab+7)/8*8;
        uint8_t *codes=malloc(rows*64),*scales=malloc(rows/2);
        memset(codes,0x88,rows*64);memset(scales,0,rows/2);
        for(unsigned t=0;t<rows/4;++t) scales[2*t+1]=1;
        t64_mat m={rows,128,codes,scales};
        int16_t act[128];int32_t sums[2]={0,0};
        for(unsigned c=0;c<128;++c) act[c]=c%2?8191:-8191;
        t64_quant q={act,sums,1,128};
        for(unsigned z=0;z<sizeof(sizes)/sizeof(sizes[0]);++z) {
            unsigned b=sizes[z],nb=(vocab+b-1)/b;
            int64_t *upper=malloc(nb*sizeof(int64_t));uint8_t *skipped=malloc(nb);
            for(int scheme=0;scheme<2;++scheme) {
                int32_t *meta=calloc((size_t)nb*(scheme?132:256),sizeof(int32_t));n7_stats st;
                for(int fallback=0;fallback<2;++fallback) {
                    int got=n7_skip(&m,&q,meta,vocab,b,scheme,(int)nb-1,fallback,upper,skipped,&st);
                    if(got!=0 || st.best_score!=0 || t64_head_argmax(&m,&q,NULL,vocab)!=0) return 1;
                    calls++;
                }
                if(vocab==16384 && b==128) {
                    uint8_t *ac=malloc(32768),*as=malloc(256);float h[512]={0};
                    memset(ac,0x88,32768);memset(as,0,256);
                    for(unsigned t=0;t<128;++t) as[2*t+1]=1;
                    t64_mat a={128,512,ac,as};
                    for(int full=0;full<2;++full) {
                        if(n7_complete(&a,&m,h,meta,vocab,b,scheme,full,upper,skipped,&st)!=0) return 2;
                        calls++;
                    }
                    free(ac);free(as);
                }
                free(meta);
            }
            free(upper);free(skipped);
        }
        free(codes);free(scales);
    }
    printf("HOST ASan+UBSan PASS native_calls=%u; UNCLEAN; synthetic zero/tie buffers only; no PHYS claim\n",calls);
    return 0;
}
