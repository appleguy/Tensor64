#ifndef LEVER9_WIRE_H
#define LEVER9_WIRE_H
/* Explicit big-endian record encoding; call only from quiescent export. */
#include "producer.h"
#define L9_WIRE_RECORD_BYTES 32u
static inline void l9_wire_u32(unsigned char *out, uint32_t n) {
    out[0] = (unsigned char)(n >> 24); out[1] = (unsigned char)(n >> 16);
    out[2] = (unsigned char)(n >> 8); out[3] = (unsigned char)n;
}
static inline void l9_wire_record(unsigned char out[L9_WIRE_RECORD_BYTES], const l9_record *r) {
    l9_wire_u32(out, r->seq); l9_wire_u32(out+4, r->tick);
    l9_wire_u32(out+8, r->token); l9_wire_u32(out+12, r->key);
    l9_wire_u32(out+16, r->pi_status); l9_wire_u32(out+20, r->sp_status);
    l9_wire_u32(out+24, r->irq_status); l9_wire_u32(out+28, r->reserved);
}
#endif
