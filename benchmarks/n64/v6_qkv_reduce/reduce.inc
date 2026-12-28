enum { QK_STRIP_TILES=24, QK_STRIP_BLOCKS=8, QK_STRIP_SLABS=3 };
_Static_assert(sizeof(slot)==96 && offsetof(slot,words)==16 && sizeof(tile4)==1184 &&
               LANES==8 && QK_STRIP_BLOCKS*QK_STRIP_SLABS==QK_STRIP_TILES,"Q4 strip ABI");

static bool normal_metadata(const tile4 *weight)
{
    for (unsigned t=0;t<QK_STRIP_TILES;++t)
        for (unsigned lane=0;lane<2*LANES;++lane) {
            const uint16_t bits=weight[t].halves[Q4_DMA/2+lane];
            if (bits<0x0400 || bits>=0x7c00)
                return false;
        }
    return true;
}

static inline __attribute__((always_inline)) void invalidate_raw_tile(const slot *raw)
{
#ifdef N64
    /* Synchronized SP writer, clean exclusive CPU alias, exact 16 B lines. */
    __asm__ volatile("cache 0x11,0(%0)\ncache 0x11,16(%0)\n"
                     "cache 0x11,32(%0)\ncache 0x11,48(%0)"
                     :: "r"(raw->words) : "memory");
#else
    (void)raw;
#endif
}

static inline __attribute__((always_inline))
float affine_add(float sum,const slot *raw,const uint16_t *meta,float a,unsigned lane)
{
    const float pos=half(meta[lane])*(float)value(raw,0,lane);
    const float neg=half(meta[LANES+lane])*(float)value(raw,1,lane);
    return sum + a*(pos-neg);
}

static __attribute__((noinline))
void reduce_normal_strip(float *restrict dst,const slot *restrict raw,
                         const tile4 *restrict weight,const float *restrict acts)
{
    for (unsigned block=0;block<QK_STRIP_BLOCKS;++block) {
        for (unsigned slab=0;slab<QK_STRIP_SLABS;++slab)
            invalidate_raw_tile(raw+slab*QK_STRIP_BLOCKS+block);
        for (unsigned lane=0;lane<LANES;lane+=2) {
            float lo=dst[lane], hi=dst[lane+1];
            for (unsigned slab=0;slab<QK_STRIP_SLABS;++slab) {
                const unsigned tile=slab*QK_STRIP_BLOCKS+block;
                const uint16_t *meta=weight[tile].halves+Q4_DMA/2;
                lo=affine_add(lo,raw+tile,meta,acts[slab],lane);
                hi=affine_add(hi,raw+tile,meta,acts[slab],lane+1);
            }
            dst[lane]=lo;
            dst[lane+1]=hi;
        }
        dst+=LANES;
    }
}
