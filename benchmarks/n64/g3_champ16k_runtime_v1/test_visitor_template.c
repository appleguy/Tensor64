#include "visitor_template.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static unsigned encode(const uint8_t *p,size_t n,unsigned *out,unsigned cap) {
    if(n>cap) return 0;
    for(unsigned i=0;i<n;i++) out[i]=p[i]+16;
    return (unsigned)n;
}
static unsigned broken(const uint8_t *p,size_t n,unsigned *out,unsigned cap) {
    (void)p;(void)n;(void)cap;out[0]=1;return 1;
}
int main(void) {
    visitor_controls c={0,1,2,3,4,5,6,7,8};
    unsigned out[VISITOR_CONTEXT], count=999, limit=999;
    const uint8_t text[]="hi", sys[]="ok";
    assert(visitor_chat_prefix(&c,encode,0,0,text,2,128,out,&count,&limit));
    unsigned expected[]={0,5,'h'+16,'i'+16,2,6};
    assert(count==6 && limit==128 && !memcmp(out,expected,sizeof expected));
    assert(visitor_chat_prefix(&c,encode,sys,2,text,2,128,out,&count,&limit));
    unsigned expected_sys[]={0,4,'o'+16,'k'+16,2,5,'h'+16,'i'+16,2,6};
    assert(count==10 && !memcmp(out,expected_sys,sizeof expected_sys));
    uint8_t longtext[253]; memset(longtext,'x',sizeof longtext);
    assert(visitor_chat_prefix(&c,encode,0,0,longtext,252,128,out,&count,&limit));
    assert(count==256 && limit==1);
    out[0]=12345;count=999;limit=999;
    assert(!visitor_chat_prefix(&c,encode,0,0,longtext,253,128,out,&count,&limit));
    assert(out[0]==12345 && count==999 && limit==999);
    assert(!visitor_chat_prefix(&c,broken,0,0,text,2,128,out,&count,&limit));
    c.eos=c.user; assert(!visitor_chat_prefix(&c,encode,0,0,text,2,128,out,&count,&limit));
    puts("PASS: token-bound template, optional system, control rejection, ctx and EOS bound");
}
