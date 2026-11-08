#include "visitor_tokenizer.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    unsigned ids[16]; const uint8_t bad[]={0xc3,0xa9};
    const uint8_t nul[]={'a',0,'b'};
    assert(visitor_encode_ascii((const uint8_t *)"hello",5,ids,16)>0);
    assert(visitor_encode_ascii(bad,sizeof bad,ids,16)==0);
    assert(visitor_encode_ascii(nul,sizeof nul,ids,16)==0);
    assert(visitor_encode_ascii((const uint8_t *)"hello",5,ids,0)==0);
    puts("PASS: ASCII wrapper fails closed on Unicode, NUL and overflow");
}
