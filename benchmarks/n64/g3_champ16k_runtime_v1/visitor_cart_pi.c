/* Cart tokenizer adapter. Call only while the model PI/SD scheduler is quiescent. */
#include <libdragon.h>
#include <stdint.h>
#include <string.h>
#include "visitor_cart_encode.h"
#include "visitor_tokenizer.h"

#define CART_BASE 0x10000000u
#define CART_END  0x13fe0000u
#define USB_BEGIN 0x13800000u
#define USB_END   0x13900000u
static visitor_cart cart;
static uint32_t asset_base, asset_size;
static uint8_t bounce[512] __attribute__((aligned(64)));
static uint8_t piece[128];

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
        data_cache_hit_invalidate(bounce,sizeof bounce);
        dma_read(bounce,aligned,dma);
        data_cache_hit_invalidate(bounce,sizeof bounce);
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
    if (asset_base<CART_BASE || (uint64_t)asset_base+asset_size>CART_END ||
        (asset_base<USB_END && (uint64_t)asset_base+asset_size>USB_BEGIN)) return 0;
    return visitor_cart_init(&cart,cart_read,NULL,asset_size);
}
unsigned visitor_encode_ascii(const uint8_t *s,size_t n,unsigned *out,unsigned capacity) {
    _Static_assert(sizeof(unsigned)==sizeof(uint32_t),"token ID ABI");
    return visitor_cart_encode(&cart,s,n,(uint32_t *)out,capacity);
}
size_t demo_token_bytes(unsigned id,const uint8_t **p) {
    size_t n;
    if (!p || !visitor_cart_piece(&cart,id,piece,sizeof piece,&n)) return 0;
    *p=piece; return n;
}
