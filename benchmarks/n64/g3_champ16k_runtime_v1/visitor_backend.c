#include "visitor_backend.h"
#include <string.h>
#ifdef VISITOR_TRACE_PARITY
#include <libdragon.h>
#endif

void visitor_backend_cancel(visitor_backend *b) {
    if (b && b->active) { b->driver.cancel(b->driver.opaque); b->active=false; }
}
bool visitor_backend_begin(visitor_backend *b, const visitor_driver *d,
                           const visitor_controls *c, visitor_encode_text encode,
                           const uint8_t *system, size_t system_n,
                           const uint8_t *user, size_t user_n, unsigned cap) {
    if (!b || !d || !d->reset || !d->step || !d->cancel || !d->token_bytes || !c || b->active) return false;
    unsigned ids[VISITOR_CONTEXT], count, limit;
    if (!visitor_chat_prefix(c,encode,system,system_n,user,user_n,cap,ids,&count,&limit)) return false;
    b->driver=*d; b->controls=*c; b->prompt_count=count; b->count=count;
    b->limit=limit; b->prefilled=0; b->emitted=0; b->eos=false; memcpy(b->history,ids,count*sizeof(*ids));
    if (!t64_t75_init(&b->sampler,VISITOR_VOCAB) || !t64_t75_observe_many(&b->sampler,ids,count)) return false;
    /* Even a failed reset may have allocated or started DMA. */
    b->active=true;
    if (!d->reset(d->opaque)) { visitor_backend_cancel(b); return false; }
    return true;
}
int visitor_backend_next(visitor_backend *b, unsigned *id, char piece[VISITOR_PIECE_MAX]) {
    if (!b || !b->active || !id || !piece) return -1;
    if (b->eos) { *id=b->controls.eos; piece[0]=0; return 2; }
    if (b->prefilled+1<b->prompt_count) {
        if (!b->driver.step(b->driver.opaque,b->history,b->prefilled,false,NULL)) {
            visitor_backend_cancel(b); return -1;
        }
        b->prefilled++; return 0;
    }
    if (b->emitted>=b->limit || b->count>VISITOR_CONTEXT) return 3;
    const int32_t *q=NULL; unsigned token;
    if (!b->driver.step(b->driver.opaque,b->history,b->count-1,true,&q) || !q ||
        !t64_t75_select(&b->sampler,q,VISITOR_VOCAB,&token) ||
        !t64_t75_observe(&b->sampler,token)) { visitor_backend_cancel(b); return -1; }
#ifdef VISITOR_TRACE_PARITY
    debugf("VISITOR,SAMPLE,pos=%u,id=%u\n",b->count-1,token);
#endif
    *id=token; b->emitted++;
    if (token==b->controls.eos) { b->eos=true; piece[0]=0; return 2; }
    const uint8_t *bytes=NULL; size_t n=b->driver.token_bytes(token,&bytes);
    if (!bytes || n>=VISITOR_PIECE_MAX) { visitor_backend_cancel(b); return -1; }
    /* The existing shell is ASCII-only. Never pass embedded NUL/control bytes. */
    for (size_t i=0;i<n;i++) piece[i]=(bytes[i]>=32 && bytes[i]<127)?(char)bytes[i]:'?';
    piece[n]=0;
    if (b->count<VISITOR_CONTEXT) b->history[b->count++]=token;
    else b->count++;
    return 1;
}
