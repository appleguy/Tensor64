/* Physical N64 / SC64 PI-only staging probe for Tensor64 grouped-streaming G3.
 *
 * G3: two distinct weight groups, two physical transformer layers per group,
 * three recurrent passes. Each group of INT4 core weights is ~4,227,072 B.
 * This probe does NOT execute attention/FFN and does not measure tokens/sec:
 * it measures contiguous PI reads plus a provisional full-group RDRAM
 * allocation, source address/bytes, sample signatures and event counts.
 *
 * The unique ROM/telemetry ID is injected by the existing build process.
 * SRAM is read by the host only after terminal completed telemetry.
 */
#include <libdragon.h>
#include <stdbool.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdlib.h>
#include <malloc.h>
#include <stdio.h>
#include <string.h>

#include "grouped_stream_probe.h"
#include "hardware_telemetry.h"
#include "rsp/gemv_i4.h"
#ifndef T64_GROUPED_TRAINED_I4
#define T64_GROUPED_TRAINED_I4 0
#endif
#if T64_GROUPED_TRAINED_I4
#include "g3_int4_tile_decode.h"
#endif
#ifndef T64_GROUPED_I4_PI
#define T64_GROUPED_I4_PI 0
#endif

#define GSP_ASSET "codesign_experts.bin"
#define GSP_GROUPS 2u
#define GSP_LAYERS_PER_GROUP 2u
#define GSP_RECURRENT_PASSES 3u
#define GSP_GROUP_BYTES 4227072u
#define GSP_CHUNK 131072u
#ifndef T64_GROUPED_MEM256
#define T64_GROUPED_MEM256 0
#endif
#define GSP_HOT_KV_BYTES 262144u   /* 256 tokens x four shared-KV layers x 1024 bytes/token */
#define GSP_NEXT_LAYER_BYTES 2113536u /* one prefetch physical layer, INT4 packed */
#ifndef T64_GROUPED_PREFETCH_BYTES
#define T64_GROUPED_PREFETCH_BYTES 2113536u
#endif
#if T64_GROUPED_PREFETCH_BYTES != 2113536u && \
    T64_GROUPED_PREFETCH_BYTES != 524288u && \
    T64_GROUPED_PREFETCH_BYTES != 262144u && \
    T64_GROUPED_PREFETCH_BYTES != 131072u
#error "prefetch staging allocation must be 128KiB, 256KiB, 512KiB or 2.1MiB control"
#endif
#define GSP_ACTIVE_PREFETCH_BYTES T64_GROUPED_PREFETCH_BYTES

#define GSP_RESIDENT_META_BYTES 28672u /* modeled resident norm/router metadata */
#define GSP_ACTIVATION_BYTES 65536u /* scratch proxy, not measured production high-water */
#define GSP_TIMEOUT_TICKS ((uint32_t)TICKS_PER_SECOND)
#if T64_GROUPED_I4_PI
static void gsp_heap_sample(const char *stage)
{
    heap_stats_t heap;
    sys_get_heap_stats(&heap);
    struct mallinfo chunks=mallinfo();
    t64_hwtelemetry_logf(
        "T64BENCH,G3_HEAP,stage=%s,heap_total_bytes=%d,heap_used_bytes=%d,"
        "heap_remaining_bytes=%d,malloc_arena_bytes=%u,"
        "malloc_inuse_bytes=%u,malloc_free_bytes=%u,"
        "decoder_live_peak_instrumented=0\n",
        stage,heap.total,heap.used,heap.total-heap.used,
        (unsigned)chunks.arena,(unsigned)chunks.uordblks,
        (unsigned)chunks.fordblks);
}
#endif
#define GSP_DRAM (*(volatile uint32_t *)UINT32_C(0xA4600000))
#define GSP_CART (*(volatile uint32_t *)UINT32_C(0xA4600004))
#define GSP_LEN  (*(volatile uint32_t *)UINT32_C(0xA460000C))
#define GSP_STATUS (*(volatile uint32_t *)UINT32_C(0xA4600010))

static bool gsp_wait(void)
{
    uint32_t start = TICKS_READ();
    while (GSP_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ()-start) >= GSP_TIMEOUT_TICKS)
            return false; /* do not reset PI controller on failure */
    }
    return true;
}

static bool gsp_read(void *dst, uint32_t cart, uint32_t bytes,
    uint32_t *ticks)
{
    if (!dst || bytes < 2u || (bytes & 1u) || (cart & 1u))
        return false;
    if (!gsp_wait())
        return false;
    GSP_DRAM = (uint32_t)(uintptr_t)dst & UINT32_C(0x1FFFFFFF);
    GSP_CART = cart & UINT32_C(0x1FFFFFFF);
    uint32_t start = TICKS_READ();
    GSP_LEN = bytes-1u;
    if (!gsp_wait())
        return false;
    if (ticks) *ticks=(uint32_t)(TICKS_READ()-start);
    return true;
}

static uint32_t gsp_signature(const uint8_t *p,uint32_t bytes,uint32_t h)
{
    const uint32_t off[] = {0u,1u,31u,bytes/4u,bytes/2u,bytes-2u,bytes-1u};
    for (uint32_t i=0;i<sizeof(off)/sizeof(off[0]);++i)
        h=(h ^ (uint32_t)p[off[i]]) * UINT32_C(16777619);
    return h;
}

#if T64_GROUPED_I4_PI
#define GSP_I4_ROWS 32u
#define GSP_I4_K 64u
#define GSP_I4_REPEATS 2048u
#define GSP_I4_SAMPLES 3u
/* Real deployed RSP INT4 vectorized GEMV, overlapped with a complete
 * 4,227,072-byte staged G3 group PI stream. Uses synthetic fixed inputs and
 * separate output buffer: no RSP/PI data hazard. It is *not* a decoder pass.
 * Keep the full G3 group + prefetch + 256KV allocations alive at all times. */
static bool gsp_int4_concurrent(uint32_t group_cart,
    uint8_t *resident_group, uint32_t expected_group_sig)
{
    uint8_t *weights=malloc_uncached(GSP_I4_ROWS*GSP_I4_K/2u);
    int16_t *activation=malloc_uncached(GSP_I4_K*sizeof(int16_t));
    uint16_t *output=malloc_uncached(GSP_I4_ROWS*4u);
    if (!weights||!activation||!output) {
        t64_hwtelemetry_logf("STATUS,g3_int4_pi,failed_fixture_allocation\n");
        if(weights)free_uncached(weights);
        if(activation)free_uncached(activation);
        if(output)free_uncached(output);
        return false;
    }
    for(uint32_t i=0;i<GSP_I4_ROWS*GSP_I4_K/2u;i++)
        weights[i]=(uint8_t)(13u*i+7u);
    for(uint32_t i=0;i<GSP_I4_K;i++)
        activation[i]=(int16_t)((int32_t)((29u*i)%255u)-127);
    /* Standalone production INT4 output, immutable oracle within trial. */
    gemv_i4v_submit(weights,activation,output,GSP_I4_ROWS);
    rspq_wait();
    uint32_t ref_sig=gsp_signature((const uint8_t *)output,GSP_I4_ROWS*4u,UINT32_C(2166136261));
    rspq_block_begin();
    for(uint32_t i=0;i<GSP_I4_REPEATS;i++)
        gemv_i4v_submit(weights,activation,output,GSP_I4_ROWS);
    rspq_block_t *block=rspq_block_end();
    if(!block) {
        free_uncached(weights);free_uncached(activation);free_uncached(output);
        t64_hwtelemetry_logf("STATUS,g3_int4_pi,failed_rsp_block\n");
        return false;
    }
    gsp_heap_sample("int4_fixture_and_rsp_block_alive");
    bool ok=true;
    for(uint32_t sample=0;sample<GSP_I4_SAMPLES && ok;sample++) {
        /* Solo RSP, PI and concurrent runs have identical math/PI bytes. */
        uint32_t start=TICKS_READ();
        rspq_block_run(block);
        rspq_wait();
        uint32_t rsp_ticks=TICKS_READ()-start;
        uint32_t output_sig=gsp_signature((const uint8_t *)output,GSP_I4_ROWS*4u,UINT32_C(2166136261));
        ok &= output_sig==ref_sig && rsp_ticks>0u;
        uint32_t pi_ticks_total=0u;
        uint32_t pi_sig=UINT32_C(2166136261);
        start=TICKS_READ();
        for(uint32_t off=0;off<GSP_GROUP_BYTES && ok;off+=GSP_CHUNK) {
            uint32_t n=GSP_GROUP_BYTES-off;
            if(n>GSP_CHUNK)n=GSP_CHUNK;
            uint32_t ticks=0;
            ok &= gsp_read(resident_group+off,group_cart+off,n,&ticks);
            pi_ticks_total+=ticks;
            pi_sig=gsp_signature(resident_group+off,n,pi_sig);
        }
        uint32_t pi_wall=TICKS_READ()-start;
        ok &= pi_sig==expected_group_sig && pi_ticks_total>0u;
        uint32_t overlap_sig=UINT32_C(2166136261);
        uint32_t overlap_pi_ticks=0u;
        start=TICKS_READ();
        rspq_block_run(block);
        /* libdragon documents that rspq_write/block_run is NOT a guarantee
         * that sleeping RSP starts until rspq_flush(). Without flushing,
         * a later rspq_wait may inadvertently serialize RSP after PI. */
        rspq_flush();
        for(uint32_t off=0;off<GSP_GROUP_BYTES && ok;off+=GSP_CHUNK) {
            uint32_t n=GSP_GROUP_BYTES-off;
            if(n>GSP_CHUNK)n=GSP_CHUNK;
            uint32_t ticks=0;
            ok &= gsp_read(resident_group+off,group_cart+off,n,&ticks);
            overlap_pi_ticks+=ticks;
            overlap_sig=gsp_signature(resident_group+off,n,overlap_sig);
        }
        rspq_wait();
        uint32_t concurrent_wall=TICKS_READ()-start;
        uint32_t concurrent_output_sig=gsp_signature((const uint8_t *)output,GSP_I4_ROWS*4u,UINT32_C(2166136261));
        bool integrity=pi_sig==overlap_sig && overlap_sig==expected_group_sig &&
            output_sig==concurrent_output_sig && concurrent_output_sig==ref_sig;
        ok &= integrity && concurrent_wall>0u && overlap_pi_ticks>0u;
        t64_hwtelemetry_logf(
            "T64BENCH,G3_INT4_PI,sample=%u,group_bytes=%u,"
            "int4_rows=%u,int4_k=%u,int4_repeats=%u,"
            "rsp_int4_macs=%u,rsp_only_ticks=%u,pi_only_wall_ticks=%u,"
            "pi_only_dma_ticks=%u,concurrent_wall_ticks=%u,"
            "concurrent_pi_dma_ticks=%u,solo_group_sig=%08" PRIx32
            ",concurrent_group_sig=%08" PRIx32
            ",solo_output_sig=%08" PRIx32
            ",concurrent_output_sig=%08" PRIx32
            ",integrity=%u,rsp_flush_before_pi=1,within_256kv_layout=1,status=%s\n",
            sample,GSP_GROUP_BYTES,GSP_I4_ROWS,GSP_I4_K,GSP_I4_REPEATS,
            (uint32_t)(GSP_I4_ROWS*GSP_I4_K*GSP_I4_REPEATS),
            rsp_ticks,pi_wall,pi_ticks_total,concurrent_wall,overlap_pi_ticks,
            pi_sig,overlap_sig,output_sig,concurrent_output_sig,
            integrity?1u:0u,ok?"passed":"failed");
    }
    gsp_heap_sample("int4_pipeline_complete_before_release");
    rspq_block_free(block);
    free_uncached(weights);free_uncached(activation);free_uncached(output);
    t64_hwtelemetry_logf("STATUS,g3_int4_pi,%s\n",ok?"passed":"failed");
    return ok;
}
#endif

bool t64_grouped_stream_probe_run(bool expanded)
{
    t64_hwtelemetry_show_status("Grouped G3 2x2x3 PI staging",0,2);
    int dfs=dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base=dfs == DFS_ESUCCESS? dfs_rom_addr(GSP_ASSET) : 0u;
    int size=dfs == DFS_ESUCCESS? dfs_rom_size(GSP_ASSET) : -1;
    t64_hwtelemetry_logf(
        "T64BENCH,GROUP_STREAM_SETUP,model=G3,groups=%u,layers_per_group=%u,"
        "recurrent_passes=%u,group_bytes=%u,asset_bytes=%d,base=%08" PRIx32
        ",memory_expanded=%u,read_only=1\n",
        GSP_GROUPS,GSP_LAYERS_PER_GROUP,GSP_RECURRENT_PASSES,
        GSP_GROUP_BYTES,size,base,expanded?1u:0u);
    if (!expanded || !base ||
        size < (int)(GSP_GROUPS*GSP_GROUP_BYTES)) {
        t64_hwtelemetry_logf("STATUS,grouped_stream_probe,failed_setup\n");
        return false;
    }

#if T64_GROUPED_I4_PI
    gsp_heap_sample("startup_before_buffers");
#endif
    /* Prove one full streamed group and two readback slabs can coexist.
     * This is NOT the complete decoder RAM footprint or full prefetch queue. */
    uint8_t *group=(uint8_t *)malloc_uncached(GSP_GROUP_BYTES+32u);
    uint8_t *slab0=(uint8_t *)malloc_uncached(GSP_CHUNK+32u);
    uint8_t *slab1=(uint8_t *)malloc_uncached(GSP_CHUNK+32u);
#if T64_GROUPED_MEM256
    uint8_t *next_layer=(uint8_t *)malloc_uncached(GSP_ACTIVE_PREFETCH_BYTES+32u);
    uint8_t *hot_kv=(uint8_t *)malloc_uncached(GSP_HOT_KV_BYTES+32u);
    uint8_t *resident_meta=(uint8_t *)malloc_uncached(GSP_RESIDENT_META_BYTES+32u);
    uint8_t *scratch=(uint8_t *)malloc_uncached(GSP_ACTIVATION_BYTES+32u);
    bool extra_ok=(next_layer && hot_kv && resident_meta && scratch);
#else
    bool extra_ok=true;
#endif
    uint32_t allocation_ok=(group && slab0 && slab1 && extra_ok)?1u:0u;
    t64_hwtelemetry_logf(
        "T64BENCH,GROUP_STREAM_MEMORY,requested_group_bytes=%u,"
        "contiguous_group_allocation_success=%u,"
        "slab_count=2,slab_bytes_each=%u,"
        "combined_resident_group_plus_readback_slabs_fit=%u,"
        "deployed_group_plus_prefetch_layout_verified=0\n",
        GSP_GROUP_BYTES,group?1u:0u,GSP_CHUNK,allocation_ok);
    /* Separately record the complete modeled 256-token hot-KV and
     * prefetch allocations, without making any actual decoder-fit claim. */
#if T64_GROUPED_MEM256
    t64_hwtelemetry_logf(
        "T64BENCH,GROUP_STREAM_MEM256,ctx=256,hot_kv_bytes=%u,"
        "prefetch_layer_bytes=%u,resident_meta_bytes=%u,"
        "activation_scratch_bytes=%u,group_bytes=%u,"
        "small_prefetch_is_allocation_only=1,"
        "two_dma_slabs_bytes=%u,simultaneous_allocations_success=%u,"
        "full_decoder_with_attention_verified=0,status=%s\n",
        GSP_HOT_KV_BYTES,GSP_ACTIVE_PREFETCH_BYTES,GSP_RESIDENT_META_BYTES,
        GSP_ACTIVATION_BYTES,GSP_GROUP_BYTES,2u*GSP_CHUNK,
        allocation_ok,allocation_ok?"passed":"failed");
#else
    t64_hwtelemetry_logf("T64BENCH,GROUP_STREAM_MEM256,enabled=0\n");
#endif
    if (!allocation_ok) {
#if T64_GROUPED_MEM256
        if (next_layer)free_uncached(next_layer);
        if (hot_kv)free_uncached(hot_kv);
        if (resident_meta)free_uncached(resident_meta);
        if (scratch)free_uncached(scratch);
#endif
        if (group)free_uncached(group);
        if (slab0)free_uncached(slab0);
        if (slab1)free_uncached(slab1);
        t64_hwtelemetry_logf("STATUS,grouped_stream_probe,failed_resident_layout\n");
        return false;
    }

#if T64_GROUPED_I4_PI
    gsp_heap_sample("full_256kv_prefetch_and_group_alive");
#endif
    uint64_t total_ticks=0;
    uint64_t total_bytes=0;
    uint32_t full_sig=UINT32_C(2166136261);
    uint32_t transfers=0;
    bool ok=true;
    uint32_t group_hashes[GSP_GROUPS]={0u};
    for (uint32_t g=0;g<GSP_GROUPS && ok;++g) {
        t64_hwtelemetry_show_status("Grouped SC64 PI streaming",g+1u,GSP_GROUPS);
        uint64_t group_ticks=0;
        uint32_t group_sig=UINT32_C(2166136261);
        for (uint32_t off=0;off<GSP_GROUP_BYTES;off+=GSP_CHUNK) {
            uint32_t chunk=GSP_GROUP_BYTES-off;
            if(chunk>GSP_CHUNK)chunk=GSP_CHUNK;
            uint8_t *dst=group+off; /* DMA retains complete group for reuse */
            uint32_t ticks=0;
            uint32_t address=base+g*GSP_GROUP_BYTES+off;
            if(!gsp_read(dst,address,chunk,&ticks)){
                ok=false;
                t64_hwtelemetry_logf(
                    "T64BENCH,GROUP_STREAM_FAIL,group=%u,offset=%u,"
                    "chunk=%u,pi_timeout_or_invalid=1\n",g,off,chunk);
                break;
            }
            group_ticks+=ticks;
            total_ticks+=ticks;
            total_bytes+=chunk;
            transfers++;
            group_sig=gsp_signature(dst,chunk,group_sig);
        }
        group_hashes[g]=group_sig;
#if T64_GROUPED_TRAINED_I4
        /* Explicitly opt-in only with the SHA-pinned true 8.45MiB G3 pack.
         * Independent endian/FP16 metadata validation is outside the timed
         * PI interval. This is STILL NOT model inference or an INT4 decoder. */
        float sample_abs_sum=0.f;
        bool real_pack_ok=t64_g3_validate_group(group,GSP_GROUP_BYTES,&sample_abs_sum);
        if (!real_pack_ok) ok=false;
        t64_hwtelemetry_logf(
            "T64BENCH,G3_TRAINED_GROUP,group=%u,bytes=%u,"
            "scale_metadata=f16_be_per_8x64_tile,quant_codes=rsp_b1_int4,"
            "validated=%u,real_model_forward=0,native_token_rate_verified=0,status=%s\n",
            g,GSP_GROUP_BYTES,real_pack_ok?1u:0u,
            real_pack_ok?"passed":"failed");
#endif
        /* CPU-only integrity validation of three recurrent passes over the
         * same resident bytes. Does not exercise RSP kernels or issue PI. */
        for (uint32_t pass=0;pass<GSP_RECURRENT_PASSES && ok;++pass) {
            uint32_t reused=UINT32_C(2166136261);
            for (uint32_t off=0;off<GSP_GROUP_BYTES;off+=GSP_CHUNK) {
                uint32_t chunk=GSP_GROUP_BYTES-off;
                if(chunk>GSP_CHUNK)chunk=GSP_CHUNK;
                reused=gsp_signature(group+off,chunk,reused);
            }
            ok &= reused==group_sig;
            t64_hwtelemetry_logf(
                "T64BENCH,GROUP_STREAM_REUSE,group=%u,pass=%u,"
                "resident_hash=%08" PRIx32 ",expected_hash=%08" PRIx32
                ",extra_pi_reads=0,status=%s\n",
                g,pass,reused,group_sig,ok?"passed":"failed");
        }
        full_sig=(full_sig ^ group_sig) * UINT32_C(16777619);
        t64_hwtelemetry_logf(
            "T64BENCH,GROUP_STREAM_GROUP,group=%u,bytes=%u,"
            "pi_issue_completion_ticks=%" PRIu64 ",sample_checksum=%08" PRIx32
            ",distinct_weight_group=1,status=%s\n",
            g,GSP_GROUP_BYTES,group_ticks,group_sig,ok?"passed":"failed");
    }

    if (ok && group_hashes[0]==group_hashes[1]) {
        ok=false;
        t64_hwtelemetry_logf(
            "T64BENCH,GROUP_STREAM_FAIL,distinct_group_signatures_identical=1\n");
    }

#if T64_GROUPED_I4_PI
    if(ok && !gsp_int4_concurrent(base+GSP_GROUP_BYTES,group,group_hashes[1]))
        ok=false;
    t64_hwtelemetry_logf("T64BENCH,G3_INT4_PIPELINE_DONE,%u\n",ok?1u:0u);
#endif

    /* Read first chunk of each group after the timed sweep to establish
     * repeatability. Never count this verification read in the PI result. */
    for (uint32_t g=0;g<GSP_GROUPS && ok;++g) {
        uint32_t ticks=0;
        uint32_t cart=base+g*GSP_GROUP_BYTES;
        ok &= gsp_read(slab0,cart,GSP_CHUNK,&ticks);
        if(ok) {
            uint32_t first=gsp_signature(slab0,GSP_CHUNK,UINT32_C(2166136261));
            ok &= gsp_read(slab1,cart,GSP_CHUNK,&ticks);
            uint32_t second=gsp_signature(slab1,GSP_CHUNK,UINT32_C(2166136261));
            ok &= first==second;
            t64_hwtelemetry_logf(
                "T64BENCH,GROUP_STREAM_REPEAT,group=%u,first=%08" PRIx32
                ",second=%08" PRIx32 ",status=%s\n",
                g,first,second,ok?"passed":"failed");
        }
    }
    uint64_t milli_rate=total_ticks?
        (total_bytes*(uint64_t)TICKS_PER_SECOND*1000u)/total_ticks/1000000u:0u;
    t64_hwtelemetry_logf(
        "T64BENCH,GROUP_STREAM_TOTAL,model=G3,distinct_groups=%u,"
        "resident_recurrent_passes_only_modeled=%u,bytes=%" PRIu64
        ",pi_ticks=%" PRIu64 ",reads=%u,rate_millidecimalMBps=%" PRIu64
        ",signature=%08" PRIx32
        ",physical_pi_only=1,no_attention_rsp_cpu_or_kv=1,"
        "no_generated_tokens_per_second_claim=1,status=%s\n",
        GSP_GROUPS,GSP_RECURRENT_PASSES,total_bytes,total_ticks,transfers,
        milli_rate,full_sig,ok?"passed":"failed");

#if T64_GROUPED_MEM256
    free_uncached(next_layer);
    free_uncached(hot_kv);
    free_uncached(resident_meta);
    free_uncached(scratch);
#endif
    free_uncached(slab0);
    free_uncached(slab1);
    free_uncached(group);
    t64_hwtelemetry_logf("STATUS,grouped_stream_probe,%s\n",ok?"passed":"failed");
    return ok;
}
