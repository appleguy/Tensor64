#include "visitor_demo_bridge.h"
#include "demo.h"
#include <string.h>
_Static_assert((int)DEMO_PIECE_MAX == (int)VISITOR_PIECE_MAX, "piece ABI mismatch");
static visitor_backend backend;
static visitor_driver driver;
static visitor_controls controls;
static visitor_encode_text encode;
static const uint8_t *system_text;
static size_t system_size;
static bool configured;
bool visitor_demo_configure(const visitor_driver *d,const visitor_controls *c,
                            visitor_encode_text e,const uint8_t *system,size_t n) {
    if (backend.active || !d || !c || !e || (!system && n) ||
        !d->reset || !d->step || !d->cancel || !d->token_bytes) return false;
    driver=*d; controls=*c; encode=e; system_text=system; system_size=n;
    configured=true; return true;
}
static bool begin(const uint8_t *text,size_t n,unsigned cap) {
    return configured && visitor_backend_begin(&backend,&driver,&controls,encode,
                                                system_text,system_size,text,n,cap);
}
static int next(unsigned *id,char piece[DEMO_PIECE_MAX]) {
    return visitor_backend_next(&backend,id,piece);
}
static void cancel(void) { visitor_backend_cancel(&backend); }
const demo_backend_api demo_backend={begin,next,cancel,"G3 visitor adapter (driver configured externally)"};
