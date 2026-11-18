/* Cart tokenizer adapter. Call only while the model PI/SD scheduler is quiescent. */
#include <libdragon.h>
#include <stdint.h>
#include <string.h>
#include "visitor_cart_encode.h"
#include "visitor_tokenizer.h"

#if defined(VISITOR_LFM3) && defined(VISITOR_SUPERBPE)
#error "visitor tokenizer modes are mutually exclusive"
#endif

#define CART_BASE 0x10000000u
#define CART_END  0x13fe0000u
#define USB_BEGIN 0x13800000u
#define USB_END   0x13900000u
static visitor_cart cart;
static uint32_t asset_base, asset_size;
static uint8_t bounce[512] __attribute__((aligned(64)));
static uint8_t piece[128];
#ifdef VISITOR_CART_TRACE
static uint64_t pi_ticks, pi_reads, pi_bytes;
#endif

/* PI requires even cart addresses and lengths, and aligned RDRAM. The bounce
 * also isolates adjacent dirty cache lines from DMA invalidation. */
static int cart_read(void *opaque, uint32_t off, void *dst, size_t n) {
    (void)opaque;
    if (off>asset_size || n>asset_size-off) return 0;
    uint8_t *out=dst;
    while (n) {
        uint32_t src=asset_base+off, aligned=src & ~1u, skip=src-aligned;
        size_t take=n;
        if (take>sizeof bounce-skip) take=sizeof bounce-skip;
        size_t bank=0x10000u-(aligned&0xffffu);
        if (take>bank-skip) take=bank-skip;
        size_t dma=(skip+take+1u)&~1u;
        if (!take || aligned<CART_BASE || (uint64_t)aligned+dma>CART_END ||
            (aligned<USB_END && (uint64_t)aligned+dma>USB_BEGIN)) return 0;
#ifdef VISITOR_CART_TRACE
        uint32_t start=TICKS_READ();
#endif
        data_cache_hit_invalidate(bounce,sizeof bounce);
        dma_read(bounce,aligned,dma);
        data_cache_hit_invalidate(bounce,sizeof bounce);
#ifdef VISITOR_CART_TRACE
        pi_ticks+=(uint32_t)(TICKS_READ()-start); pi_reads++; pi_bytes+=dma;
#endif
        memcpy(out,bounce+skip,take);
        out+=take; off+=(uint32_t)take; n-=take;
    }
    return 1;
}
int visitor_tokenizer_init(void) {
    uint32_t alias=dfs_rom_addr("visitor_tok.bin");
    int size=dfs_rom_size("visitor_tok.bin");
    if (!alias || size<=0) return 0;
    asset_base=alias&0x1fffffffu; asset_size=(uint32_t)size;
#ifdef T64_VISITOR_ASSERT_LAYOUT
#ifndef T64_VISITOR_TOKENIZER_ROM_OFFSET
#error "solver header required for source-bound visitor tokenizer"
#endif
    /* The DFS index and emitted HiGHS address map must describe the same ROM.
       A linker-only assertion cannot verify the cartridge DFS asset offset. */
    if (asset_base != CART_BASE + T64_VISITOR_TOKENIZER_ROM_OFFSET ||
        asset_size != T64_VISITOR_TOKENIZER_BYTES) return 0;
#endif
    if (asset_base<CART_BASE || (uint64_t)asset_base+asset_size>CART_END ||
        (asset_base<USB_END && (uint64_t)asset_base+asset_size>USB_BEGIN)) return 0;
    if (!visitor_cart_init(&cart,cart_read,NULL,asset_size)) return 0;
#ifdef VISITOR_LFM3
    uint32_t off, count;
    return visitor_cart_lfm3_index(&cart,&off,&count);
#else
    return visitor_cart_base_extent(&cart)==asset_size;
#endif
}
unsigned visitor_encode_ascii(const uint8_t *s,size_t n,unsigned *out,unsigned capacity) {
    _Static_assert(sizeof(unsigned)==sizeof(uint32_t),"token ID ABI");
#ifdef VISITOR_CART_TRACE
    uint64_t ticks=pi_ticks, reads=pi_reads, bytes=pi_bytes;
    uint32_t start=TICKS_READ();
#endif
#if defined(VISITOR_LFM3)
    unsigned count=visitor_cart_encode_lfm3(&cart,s,n,(uint32_t *)out,capacity);
#elif defined(VISITOR_SUPERBPE)
    unsigned count=visitor_cart_encode_superbpe(&cart,s,n,(uint32_t *)out,capacity);
#else
    unsigned count=visitor_cart_encode(&cart,s,n,(uint32_t *)out,capacity);
#endif
#ifdef VISITOR_CART_TRACE
    uint32_t elapsed=TICKS_READ()-start;
    debugf("VISITOR,TOK_ENCODE,bytes=%u,ids=%u,pi_ticks=%llu,pi_reads=%llu,pi_bytes=%llu,wall_ticks=%u,ticks_per_sec=%u\n",
           (unsigned)n,count,(unsigned long long)(pi_ticks-ticks),
           (unsigned long long)(pi_reads-reads),(unsigned long long)(pi_bytes-bytes),
           (unsigned)elapsed,(unsigned)TICKS_PER_SECOND);
    for (unsigned i=0;i<count;i++) debugf("VISITOR,TOK_ENCODE_ID,index=%u,id=%u\n",i,out[i]);
#endif
    return count;
}
size_t demo_token_bytes(unsigned id,const uint8_t **p) {
    size_t n;
#ifdef VISITOR_CART_TRACE
    uint64_t ticks=pi_ticks, reads=pi_reads, bytes=pi_bytes;
    uint32_t start=TICKS_READ();
#endif
    if (!p || !visitor_cart_piece(&cart,id,piece,sizeof piece,&n)) return 0;
#ifdef VISITOR_CART_TRACE
    uint32_t elapsed=TICKS_READ()-start;
    char hex[sizeof piece*2+1];
    static const char digits[]="0123456789abcdef";
    for (size_t i=0;i<n;i++) { hex[2*i]=digits[piece[i]>>4]; hex[2*i+1]=digits[piece[i]&15]; }
    hex[2*n]=0;
    debugf("VISITOR,TOK_DECODE,id=%u,bytes=%u,pi_ticks=%llu,pi_reads=%llu,pi_bytes=%llu,wall_ticks=%u,ticks_per_sec=%u,hex=%s\n",
           id,(unsigned)n,(unsigned long long)(pi_ticks-ticks),
           (unsigned long long)(pi_reads-reads),(unsigned long long)(pi_bytes-bytes),
           (unsigned)elapsed,(unsigned)TICKS_PER_SECOND,hex);
#endif
    *p=piece; return n;
}
