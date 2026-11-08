#include "visitor_template.h"
#include <string.h>

static bool append_text(visitor_encode_text encode, const uint8_t *text, size_t n,
                        unsigned *ids, unsigned *count, const unsigned controls[9]) {
    if (!text || !n || *count >= VISITOR_CONTEXT) return false;
    unsigned remaining=VISITOR_CONTEXT-*count;
    unsigned got=encode(text,n,ids+*count,remaining);
    if (!got || got>remaining) return false;
    for (unsigned i=0;i<got;i++) {
        if (ids[*count+i]>=VISITOR_VOCAB) return false;
        for (unsigned j=0;j<9;j++) if (ids[*count+i]==controls[j]) return false;
    }
    *count+=got;
    return true;
}
bool visitor_chat_prefix(const visitor_controls *c, visitor_encode_text encode,
                         const uint8_t *system, size_t system_n,
                         const uint8_t *user, size_t user_n,
                         unsigned requested_output, unsigned *out,
                         unsigned *out_count, unsigned *output_limit) {
    if (!c || !encode || !user || !user_n || !requested_output || !out ||
        !out_count || !output_limit || (!system && system_n)) return false;
    unsigned controls[9]={c->bos,c->eos,c->eot,c->pad,c->system,c->user,
                          c->assistant,c->think_start,c->think_end};
    for (unsigned i=0;i<9;i++) {
        if (controls[i]>=VISITOR_VOCAB) return false;
        for (unsigned j=0;j<i;j++) if (controls[i]==controls[j]) return false;
    }
    unsigned ids[VISITOR_CONTEXT], count=0;
    ids[count++]=c->bos;
    if (system_n) {
        ids[count++]=c->system;
        if (!append_text(encode,system,system_n,ids,&count,controls) || count>=VISITOR_CONTEXT) return false;
        ids[count++]=c->eot;
    }
    if (count>=VISITOR_CONTEXT) return false;
    ids[count++]=c->user;
    if (!append_text(encode,user,user_n,ids,&count,controls) || count>VISITOR_CONTEXT-2) return false;
    ids[count++]=c->eot;
    ids[count++]=c->assistant;
    unsigned remaining=VISITOR_CONTEXT+1-count;
    unsigned cap=requested_output<remaining?requested_output:remaining;
    memcpy(out,ids,count*sizeof(*ids));
    *out_count=count; *output_limit=cap;
    return true;
}
