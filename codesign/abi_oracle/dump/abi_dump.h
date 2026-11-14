/* Opt-in decoder dump hooks (t-train.17.2). Compiled only with -DT64_ABI_DUMP; otherwise every macro is a no-op,
 * so an unpatched-vs-patched build without the flag emits identical object code.
 * Record: 8 x u32 little-endian header {kind,pos,group,loop,layer,dtype(0 f32,1 i32),n,0} then n x 4-byte payload. */
#ifndef T64_ABI_DUMP_H
#define T64_ABI_DUMP_H
#ifdef T64_ABI_DUMP
#include <stdio.h>
#include <stdint.h>
extern FILE *g_abi_dump; extern unsigned g_abi_pos;
static inline void abi_rec(unsigned kind, unsigned g, unsigned r, unsigned l, unsigned dtype, unsigned n, const void *p) {
    if (!g_abi_dump) return;
    uint32_t h[8] = {kind, g_abi_pos, g, r, l, dtype, n, 0};
    fwrite(h, 4, 8, g_abi_dump); fwrite(p, 4, n, g_abi_dump);
}
/* kinds: 0 post-attn x, 1 post-layer (FFN+MoE) x, 2 post-Engram x, 6 pre-Engram x, 7 engram k|v q6 (i32 1024),
 *        3 shared-FFN out, 4 routed expert raw out, 5 current route {expert, gate bits}, 8 router logits+gate (next route),
 *        11 final hidden, 12 logits, 13 q6, 14 winner */
#define ABI_REC(kind,g,r,l,dt,n,p) abi_rec(kind,g,r,l,dt,n,p)
#else
#define ABI_REC(kind,g,r,l,dt,n,p) ((void)0)
#endif
#endif
