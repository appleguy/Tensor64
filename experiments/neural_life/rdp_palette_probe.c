/* Independent Neural Life RDP palette probe. NOT a promoted renderer.
 * 64x32 CI8+TLUT tile, 2048 color cells; real RSPQ/RDP framebuffer write.
 * Compare every framebuffer RGB5551 byte to the independent CPU palette.
 */
#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "../../benchmarks/n64/crash_recovery.h"
#ifndef RDP_W
#define RDP_W 64
#endif
#ifndef RDP_H
#define RDP_H 32
#endif
#define PW RDP_W
#define PH RDP_H
#ifndef RDP_TINT
#define RDP_TINT 0
#endif
static uint16_t cpu_tint(uint16_t p){
#if RDP_TINT
    int r=((p>>11)&31)*192/255;
    int g=((p>>6)&31)*160/255;
    int b=((p>>1)&31)*224/255;
    return (uint16_t)((r<<11)|(g<<6)|(b<<1)|1);
#else
    return p;
#endif
}
int main(void){
    t64_crash_recovery_install();
    debug_init(DEBUG_FEATURE_LOG_USB | DEBUG_FEATURE_LOG_EMU);
    timer_init();
    rdpq_init();
    uint8_t *indices=malloc_uncached(PW*PH);
    uint16_t *palette=malloc_uncached(256*2);
    uint16_t *pixels=malloc_uncached_aligned(64,PW*PH*2);
    uint16_t *cpu_pixels=malloc_uncached_aligned(64,PW*PH*2);
    uint16_t *cpu_cached=malloc(PW*PH*2);
    if(!indices || !palette || !pixels || !cpu_pixels || !cpu_cached){
        debugf("LIFE_RDP,FAIL,reason=ALLOC\n");
        for(;;)wait_ms(1000);
    }
    for(int i=0;i<256;i++){
        int r=(i*13)&31,g=(i*7)&31,b=(i*19)&31;
        palette[i]=(uint16_t)((r<<11)|(g<<6)|(b<<1)|1);
    }
    for(int y=0;y<PH;y++)for(int x=0;x<PW;x++)
        indices[y*PW+x]=(uint8_t)((x*3+y*11)&255);
    uint32_t cpu_begin=TICKS_READ();
    for(int i=0;i<PW*PH;i++)cpu_pixels[i]=cpu_tint(palette[indices[i]]);
    uint32_t cpu_ticks=(uint32_t)(TICKS_READ()-cpu_begin);
    uint32_t cached_begin=TICKS_READ();
    for(int i=0;i<PW*PH;i++)cpu_cached[i]=cpu_tint(palette[indices[i]]);
    data_cache_hit_writeback(cpu_cached,PW*PH*2);
    uint32_t cached_ticks=(uint32_t)(TICKS_READ()-cached_begin);
    surface_t src=surface_make_linear(indices,FMT_CI8,PW,PH);
    surface_t fb=surface_make_linear(pixels,FMT_RGBA16,PW,PH);
    memset(pixels,0,PW*PH*2);
    wait_ms(1500);  /* USB debug listener */
    debugf("LIFE_RDP,START,w=%d,h=%d,ci8bytes=%d,tlutbytes=512\n",
        PW,PH,PW*PH);
    uint32_t begin=TICKS_READ();
    rdpq_set_color_image(&fb);
    rdpq_set_mode_standard();
    rdpq_mode_tlut(TLUT_RGBA16);
    rdpq_mode_filter(FILTER_POINT);
#if RDP_TINT
    rdpq_mode_combiner(RDPQ_COMBINER_TEX_FLAT);
    rdpq_set_prim_color(RGBA32(192,160,224,255));
#else
    rdpq_mode_combiner(RDPQ_COMBINER_TEX);
#endif
    rdpq_mode_dithering(DITHER_NONE_NONE);
    rdpq_tex_upload_tlut(palette,0,256);
    for(int y=0;y<PH;y+=32)for(int x=0;x<PW;x+=64){
        int xe=x+64<PW?x+64:PW,ye=y+32<PH?y+32:PH;
        rdpq_tex_upload_sub(TILE0,&src,NULL,x,y,xe,ye);
        rdpq_texture_rectangle(TILE0,x,y,xe,ye,x,y);
    }
    rdpq_sync_full(NULL,NULL);
    rspq_wait();
    uint32_t ticks=(uint32_t)(TICKS_READ()-begin);
    int mismatches=0,first=-1,maxdiff=0;
    for(int i=0;i<PW*PH;i++){
        uint16_t expected=cpu_pixels[i],actual=pixels[i];
#if RDP_TINT
        int er=(expected>>11)&31,eg=(expected>>6)&31,eb=(expected>>1)&31;
        int ar=(actual>>11)&31,ag=(actual>>6)&31,ab=(actual>>1)&31;
        int dr=er>ar?er-ar:ar-er,dg=eg>ag?eg-ag:ag-eg,db=eb>ab?eb-ab:ab-eb;
        int diff=dr>dg?dr:dg;
        if(db>diff)diff=db;
        if(diff>maxdiff)maxdiff=diff;
        if(diff>1){if(mismatches++==0)first=i;}
#else
        if((actual&0xfffe)!=(expected&0xfffe)){
            if(mismatches++==0)first=i;
        }
#endif
    }
    debugf("LIFE_RDP,RESULT,mismatches=%d,first=%d,max_channel_delta=%d,tint=%d,rdp_ticks=%lu,cpu_uncached_ticks=%lu,cpu_cached_flush_ticks=%lu,tiles=%d\n",
        mismatches,first,maxdiff,RDP_TINT,(unsigned long)ticks,(unsigned long)cpu_ticks,
        (unsigned long)cached_ticks,((PW+63)/64)*((PH+31)/32));
    debugf("LIFE_RDP,%s\n",mismatches?"FAIL":"PASS");
    for(;;)wait_ms(1000);
}
