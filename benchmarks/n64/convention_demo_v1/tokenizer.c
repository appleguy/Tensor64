#include "tokenizer.h"
#include "tokenizer_data.h"
#include <string.h>
static int cls(unsigned c) {
    if((c>='A'&&c<='Z')||(c>='a'&&c<='z')) return 1;
    if(c>='0'&&c<='9') return 2;
    if(c==' '||c=='\n'||c=='\r'||c=='\t'||c=='\v'||c=='\f') return 0;
    return 3;
}
static unsigned segment(const uint8_t *s,unsigned n) {
    if(s[0]>=128) return 1; /* byte fallback, no normalization */
    if(s[0]=='\'') {
        static const char *suffix[]={"s","t","re","ve","m","ll","d"};
        for(unsigned i=0;i<7;i++) { unsigned k=strlen(suffix[i]); if(n>=k+1&&!memcmp(s+1,suffix[i],k)) return k+1; }
    }
    unsigned skip=s[0]==' '&&n>1&&cls(s[1])!=0&&s[1]<128?1:0;
    int type=cls(s[skip]); unsigned i=skip+1;
    while(i<n&&s[i]<128&&cls(s[i])==type) i++;
    if(type==0&&i<n&&i>1) i--; /* GPT-2 whitespace lookahead/backtracking */
    return i;
}
static int pair(unsigned a,unsigned b,unsigned *rank) {
    unsigned lo=0,hi=sizeof(demo_merges)/sizeof(demo_merges[0]);
    uint32_t key=(a<<16)|b;
    while(lo<hi) {
        unsigned m=lo+(hi-lo)/2; uint32_t k=((uint32_t)demo_merges[m].a<<16)|demo_merges[m].b;
        if(k<key) lo=m+1; else hi=m;
    }
    if(lo<sizeof(demo_merges)/sizeof(demo_merges[0])&&demo_merges[lo].a==a&&demo_merges[lo].b==b) {
        *rank=demo_merges[lo].rank; return demo_merges[lo].out;
    }
    return -1;
}
unsigned demo_tokenize(const uint8_t *s,size_t n,unsigned *out,unsigned capacity) {
    if(!n||n>512) return 0;
    unsigned count=0,off=0;
    while(off<n) {
        unsigned len=segment(s+off,(unsigned)n-off),ids[512];
        for(unsigned j=0;j<len;j++) ids[j]=demo_byte_ids[s[off+j]];
        unsigned used=len;
        for(;;) {
            unsigned best=~0u,at=0; int merged=-1;
            for(unsigned j=0;j+1<used;j++) {
                unsigned r; int id=pair(ids[j],ids[j+1],&r);
                if(id>=0&&r<best) { best=r; at=j; merged=id; }
            }
            if(merged<0) break;
            ids[at]=(unsigned)merged;
            memmove(ids+at+1,ids+at+2,(used-at-2)*sizeof ids[0]); used--;
        }
        if(count+used>capacity) return 0;
        memcpy(out+count,ids,used*sizeof ids[0]); count+=used; off+=len;
    }
    return count;
}
size_t demo_token_bytes(unsigned id,const uint8_t **p) {
    if(id>=8192) return 0;
    *p=demo_token_pool+demo_token_offsets[id];
    return demo_token_offsets[id+1]-demo_token_offsets[id];
}
