#include "transport.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
typedef struct { model_event events[16]; int n, fail_state, aborting, abort_ok, error; unsigned polls; } fake;
static void event(void *v, model_event e, uint32_t a, uint32_t b) {
    fake *f=v; assert(f->n<16); f->events[f->n++]=e;
    if (e==E_SET) assert(a==101 && b==T64_SC_SECTOR);
    if (e==E_READ) assert(a==T64_SC_BRAM && b==T64_SC_READ);
    if (e==E_ABORT) f->aborting=1;
}
static model_poll poller(void *v, model_state s) {
    fake *f=v; f->polls++;
    if (f->aborting) return f->abort_ok ? P_QUIESCENT : P_BUSY;
    if ((int)s==f->fail_state) return f->error ? P_ERROR : P_BUSY;
    return s==M_SET_WAIT ? P_OK : P_QUIESCENT;
}
int main(void) {
    model_admission a={100,110,200,250,T64_SC_BRAM,T64_SC_BRAM+511,1,1};
    model_transport t={M_IDLE,0}; fake f={0}; model_ops o={event,poller,&f};
    unsigned char dst[512]; size_t bytes=3; int s,err,abortok;
    t64_row_manifest m={11,100,11,0,1000}; const uint8_t *row=(const uint8_t *)1;
    assert(model_begin(&t,&a,101,0x1000,512,3,&o));
    assert(f.n==5 && f.events[0]==E_SET && f.events[1]==E_READ && f.events[2]==E_CACHE_PRE && f.events[3]==E_PI && f.events[4]==E_CACHE_POST && !t.owned);
    for(s=M_SET_WAIT;s<=M_PI_WAIT;s++) for(err=0;err<2;err++) for(abortok=0;abortok<2;abortok++) {
        memset(&f,0,sizeof f); f.fail_state=s; f.error=err; f.abort_ok=abortok;
        assert(!model_begin(&t,&a,101,0x1000,512,3,&o));
        assert(f.events[f.n-1]==E_ABORT && f.polls<=6+2);
        assert(t.owned==!abortok && t.state==(abortok?M_IDLE:M_RETAINED));
        if (!abortok) { int old=f.n; assert(!model_begin(&t,&a,101,0x1000,512,3,&o)); assert(f.n==old); assert(!model_recover(&t,0)); assert(model_recover(&t,1)); }
    }
    memset(&f,0,sizeof f); a.ownership_exclusive=0;
    assert(!model_begin(&t,&a,101,0x1000,512,3,&o)); a.ownership_exclusive=1;
    a.protected_first=110; assert(!model_begin(&t,&a,101,0x1000,512,3,&o)); a.protected_first=200;
    assert(!model_begin(&t,&a,111,0x1000,512,3,&o));
    assert(!model_begin(&t,&a,101,UINTPTR_MAX-15,512,3,&o));
    assert(!model_begin(&t,&a,101,0x1001,512,3,&o));
    a.cart_last=T64_SC_BRAM+510; assert(!model_begin(&t,&a,101,0x1000,512,3,&o));
    assert(f.n==0);
    memset(dst,0x5a,sizeof dst); assert(sc64_fetch_refused(0,101,dst,sizeof dst,1,&bytes)==T64_ROW_BACKEND && !bytes);
    assert(t64_row_fetch(&m,1,dst,sizeof dst,sc64_fetch_refused,0,1,0,1000,&row)==T64_ROW_BACKEND && !row);
    for(s=0;s<512;s++) assert(dst[s]==0x5a);
    puts("SC64 admission, ordering, timeout/error and retained ownership model: PASS");
    return 0;
}
