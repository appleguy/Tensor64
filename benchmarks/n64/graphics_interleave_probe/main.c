/*
 * T64 graphics interleave v1. Exactly the 18 frozen a90e5385 probe cases.
 * MEASURED-PHYS only after strict guest/host verification on a physical N64.
 *
 * Deliberately a synthetic PI DMA window, NOT a CDB3 token benchmark.
 * Single 16-bit framebuffer at one of two fixed checked RDRAM addresses;
 * neither second framebuffer nor Z buffer is allocated. Only VI CTRL/ORIGIN/
 * WIDTH/X_SCALE/Y_SCALE are touched, RI timing/refresh are read-only.
 * ROM source contains no runtime predictions, only predetermined workloads.
 * RSPQ owns SP DMEM; raw SP DMA is intentionally NOT run in this graphics
 * probe because it would race the active RDPQ microcode. PI is the stressor.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "cases_gen.h"
#include "ri_identity_v1.h"
#include "../common/t64_status.h"

#define COUNT_HZ 46875000u
#define AUX_REBOOT_ALT UINT32_C(0x54365242)
#define REG32(x) (*(volatile uint32_t *)(uintptr_t)(x))
#define VI_CONTROL REG32(0xA4400000u)
#define VI_ORIGIN REG32(0xA4400004u)
#define VI_WIDTH REG32(0xA4400008u)
#define VI_X_SCALE REG32(0xA4400030u)
#define VI_Y_INTR REG32(0xA440000Cu)
#define VI_V_CURRENT REG32(0xA4400010u)
#define VI_BURST REG32(0xA4400014u)
#define VI_V_SYNC REG32(0xA4400018u)
#define VI_H_SYNC REG32(0xA440001Cu)
#define VI_H_SYNC_LEAP REG32(0xA4400020u)
#define VI_H_VIDEO REG32(0xA4400024u)
#define VI_V_VIDEO REG32(0xA4400028u)
#define VI_V_BURST REG32(0xA440002Cu)
#define VI_Y_SCALE REG32(0xA4400034u)
#define RI_REFRESH REG32(0xA4700010u)
#define RI_LATENCY REG32(0xA4700014u)
#define PI_DRAM REG32(0xA4600000u)
#define PI_CART REG32(0xA4600004u)
#define GFX_PI_WR_LEN REG32(0xA460000Cu)
#define GFX_PI_STATUS REG32(0xA4600010u)
#define PI_BUSY 3u
#define PI_DEST 0x00600000u
#define FB_MAX_BYTES (256u*240u*2u)
#define FB_GUARD 0xC0DEC0DEu
#define PI_GUARD 0xBEEF3456u
#define PRI_SOURCE "gfx_pi.bin"
#define PI_ASSET_BYTES (256u*1024u)
#define VI_ACTIVE_CTRL 0x3202u   /* 16bpp resample, observed B-P2 v2 */
#define KSEG1(x) ((uintptr_t)(0xA0000000u|(uint32_t)(x)))
#define FROZEN_SHORT "a90e5385"

typedef struct {
    uint32_t ticks,baseline_ticks,fb_crc,rect_crc,pi_crc;
    unsigned data_ok,vi_restored,ri_unchanged;
} result_t;
static result_t results[T64_GFX_CASE_COUNT][T64_GFX_REPS];
static uint32_t crc_table[256];
static uint32_t case_output_crc;
static unsigned case_output_records;
static uint32_t pi_source,ri_boot_latency,ri_boot_refresh;
static bool failed;

static void crc_init(void) {
    for (unsigned i=0;i<256;i++) {
        uint32_t c=i;
        for (unsigned k=0;k<8;k++) c=(c>>1)^(0xEDB88320u & (uint32_t)-(int32_t)(c&1));
        crc_table[i]=c;
    }
}
static uint32_t crc_bytes(uint32_t crc,const uint8_t *p,size_t n) {
    crc=~crc;
    for (size_t i=0;i<n;i++) crc=(crc>>8)^crc_table[(crc^p[i])&255u];
    return ~crc;
}
static uint32_t crc_phys(uint32_t phys,uint32_t n) {
    const volatile uint8_t *p=(const volatile uint8_t *)KSEG1(phys);
    uint32_t crc=0xFFFFFFFFu;
    for(uint32_t i=0;i<n;i++)crc=(crc>>8)^crc_table[(crc^p[i])&255u];
    return ~crc;
}
static void write_line(const char *s) {
    debugf("%s",s);
    case_output_crc=crc_bytes(case_output_crc,(const uint8_t*)s,strlen(s));
}
static bool wait_pi(uint32_t limit_ticks) {
    uint32_t t=C0_COUNT();
    while(GFX_PI_STATUS&PI_BUSY) if((uint32_t)(C0_COUNT()-t)>limit_ticks)return false;
    return true;
}
/* Exact 240p NTSC preset in installed libdragon.a (display_init path).
 * Compared against libdragon trunk src/vi.h vi_ntsc_p AND archive bytes.
 * The historical hand-copy in build_sol5_pipeline_v1.py (35..515) is STALE:
 * installed libdragon.a has VI_V_VIDEO=0x002501ff (37..511), not 0x00230203.
 * No framebuffer allocation or VI handler is installed by this probe. */
static void vi_install_cdb3_timing(void) {
    VI_CONTROL=0;
    VI_Y_INTR=2u;
    VI_BURST=0x03E52239u;
    VI_V_SYNC=0x0000020Du;
    VI_H_SYNC=0x00000C15u;
    VI_H_SYNC_LEAP=0x0C150C15u;
    VI_H_VIDEO=0x006C02ECu;
    VI_V_VIDEO=0x002501FFu;
    VI_V_BURST=0x000E0204u;
    VI_ORIGIN=0x00100000u;
    VI_WIDTH=256u;
    VI_X_SCALE=410u; /* (1024*256+320)/640 */
    VI_Y_SCALE=1024u; /* (1024*240+120)/240 */
    VI_CONTROL=0x00003202u;
}
static void vi_log_cdb3_timing(void) {
    debugf("T64GFX,VI,control=%08" PRIx32 ",origin=%08" PRIx32
       ",width=%08" PRIx32 ",v_intr=%08" PRIx32 ",v_current=%08" PRIx32
       ",burst=%08" PRIx32 ",v_sync=%08" PRIx32 ",h_sync=%08" PRIx32
       ",h_sync_leap=%08" PRIx32 ",h_video=%08" PRIx32 ",v_video=%08" PRIx32
       ",v_burst=%08" PRIx32 ",x_scale=%08" PRIx32 ",y_scale=%08" PRIx32 "\n",
       (uint32_t)VI_CONTROL,(uint32_t)VI_ORIGIN,(uint32_t)VI_WIDTH,
       (uint32_t)VI_Y_INTR,(uint32_t)VI_V_CURRENT,(uint32_t)VI_BURST,
       (uint32_t)VI_V_SYNC,(uint32_t)VI_H_SYNC,(uint32_t)VI_H_SYNC_LEAP,
       (uint32_t)VI_H_VIDEO,(uint32_t)VI_V_VIDEO,(uint32_t)VI_V_BURST,
       (uint32_t)VI_X_SCALE,(uint32_t)VI_Y_SCALE);
}
static void vi_configure(const gfx_case_t *c) {
    VI_CONTROL=0;
    VI_ORIGIN=c->fb_phys;
    VI_WIDTH=c->width;
    /* libdragon VI_X_SCALE_SET and VI_Y_SCALE_SET for 640x240 NTSC.
       Baseline 256x240, lower resolutions resampled without extra FB. */
    VI_X_SCALE=(1024u*c->width+320u)/640u;
    VI_Y_SCALE=(1024u*c->height+120u)/240u;
}
static void vi_on(const gfx_case_t *c) {
    if(c->vi_enabled)VI_CONTROL=VI_ACTIVE_CTRL;
}
static void init_fb(const gfx_case_t *c) {
    volatile uint32_t *front=(volatile uint32_t*)KSEG1(c->fb_phys-4u);
    volatile uint32_t *back=(volatile uint32_t*)KSEG1(c->fb_phys+FB_MAX_BYTES);
    *front=FB_GUARD;*back=FB_GUARD;
    volatile uint16_t *pix=(volatile uint16_t*)KSEG1(c->fb_phys);
    for(unsigned i=0;i<c->width*c->height;i++)pix[i]=0x0001u;
}
static bool fb_guard_ok(const gfx_case_t *c) {
    return REG32(KSEG1(c->fb_phys-4u))==FB_GUARD &&
           REG32(KSEG1(c->fb_phys+FB_MAX_BYTES))==FB_GUARD;
}
static uint32_t rect_crc(const gfx_case_t *c) {
    uint32_t crc=0xFFFFFFFFu;
    const volatile uint8_t *base=(const volatile uint8_t*)KSEG1(c->fb_phys);
    for(unsigned y=0;y<c->rect_h;y++) {
        for(unsigned x=0;x<c->rect_w*2u;x++) {
            uint8_t b=base[y*c->width*2u+x];
            crc=(crc>>8)^crc_table[(crc^b)&255u];
        }
    }
    return ~crc;
}
static void draw_cpu(const gfx_case_t *c) {
    volatile uint16_t *p=(volatile uint16_t*)KSEG1(c->fb_phys);
    for(unsigned y=0;y<c->rect_h;y++)
        for(unsigned x=0;x<c->rect_w;x++)p[y*c->width+x]=0xFFFFu;
}
static void draw_graphics(const gfx_case_t *c) {
    if(c->writer==0)return;
    if(c->writer==1){draw_cpu(c);return;}
    if(c->writer==2){
        surface_t surface=surface_make_linear((void*)KSEG1(c->fb_phys),FMT_RGBA16,c->width,c->height);
        rdpq_attach(&surface,NULL);
        rdpq_set_mode_fill(RGBA32(255,255,255,255));
        rdpq_fill_rectangle(0,0,c->rect_w,c->rect_h);
        rdpq_detach_wait();
        return;
    }
    failed=true;
}
static void reset_pi_sentinels(void) {
    REG32(KSEG1(PI_DEST-4u))=PI_GUARD;
    REG32(KSEG1(PI_DEST+T64_GFX_PI_BYTES))=PI_GUARD;
}
static bool pi_sentinels_ok(void) {
    return REG32(KSEG1(PI_DEST-4u))==PI_GUARD &&
           REG32(KSEG1(PI_DEST+T64_GFX_PI_BYTES))==PI_GUARD;
}
static bool measured_window(const gfx_case_t *c,bool write,
                            uint32_t duty_reference_ticks,uint32_t *elapsed) {
    vi_configure(c);
    if(c->vi_enabled && c->duty_permille==1000u)vi_on(c);
    uint32_t start=C0_COUNT();
    GFX_PI_STATUS=2u;
    PI_DRAM=PI_DEST;
    PI_CART=pi_source & 0x1FFFFFFFu;
    GFX_PI_WR_LEN=T64_GFX_PI_BYTES-1u;
    if(c->vi_enabled && c->duty_permille<1000u && c->duty_permille>0u)
        vi_on(c);
    /* Write *while PI DMA is outstanding* only for PI-timed workload. */
    if(write && c->during_pi)draw_graphics(c);
    if(c->vi_enabled && c->duty_permille<1000u) {
        uint32_t duty_ticks=(uint32_t)((uint64_t)duty_reference_ticks*c->duty_permille/1000u);
        uint32_t t=C0_COUNT();
        while((uint32_t)(t-start)<duty_ticks) {
            if((uint32_t)(t-start)>COUNT_HZ){VI_CONTROL=0;return false;}
            t=C0_COUNT();
        }
        VI_CONTROL=0;
    }
    if(!wait_pi(COUNT_HZ*2u)){VI_CONTROL=0;return false;}
    if(write && !c->during_pi)draw_graphics(c);
    *elapsed=C0_COUNT()-start;
    VI_CONTROL=0;
    return true;
}
static bool check_layout(void) {
    uint32_t heap=(uint32_t)((uintptr_t)sbrk(0)&0x1FFFFFFFu);
    uint32_t stack=(uint32_t)((uintptr_t)__builtin_frame_address(0)&0x1FFFFFFFu);
    debugf("T64GFX,MAP,heap=%08" PRIx32 ",stack=%08" PRIx32
           ",pi_dst=%08x,fb_onboard=%08x,fb_pak=%08x\n",
           heap,stack,PI_DEST,0x00100000,0x00500000);
    return heap<0x00080000u && stack>=0x007E0000u;
}
static bool init_pi(void) {
    if(dfs_init(DFS_DEFAULT_LOCATION)!=DFS_ESUCCESS)return false;
    uint32_t base=dfs_rom_addr(PRI_SOURCE);
    if(!base)return false;
    pi_source=base+((0x10000u-(base&0xFFFFu))&0xFFFFu);
    debugf("T64GFX,PI_SOURCE,base=%08" PRIx32 ",source=%08" PRIx32
           ",bytes=%u,expected_crc32=%08x\n",
           base,pi_source,T64_GFX_PI_BYTES,T64_GFX_PI_CRC32);
    return true;
}
static void run_one(unsigned id,unsigned rep) {
    const gfx_case_t *c=&gfx_cases[id];
    result_t *r=&results[id][rep];
    init_fb(c);reset_pi_sentinels();
    uint32_t baseline=0,ticks=0,pilot=0;
    bool ok=true;
    /* Both baseline and graphics case get the SAME VI duty reference.
       A separate PI pilot determines the window size, not a write case. */
    if(c->vi_enabled && c->duty_permille>0u && c->duty_permille<1000u)
        ok=measured_window(c,false,0,&pilot);
    if(ok)ok=measured_window(c,false,pilot,&baseline);
    if(ok)ok=measured_window(c,true,pilot,&ticks);
    VI_CONTROL=0;
    r->baseline_ticks=baseline;r->ticks=ticks;
    r->fb_crc=crc_phys(c->fb_phys,2u*c->width*c->height);
    r->rect_crc=rect_crc(c);
    r->pi_crc=crc_phys(PI_DEST,T64_GFX_PI_BYTES);
    r->vi_restored=(VI_CONTROL==0);
    r->ri_unchanged=t64_graphics_ri_unchanged(ri_boot_latency,ri_boot_refresh,
                                                       RI_LATENCY,RI_REFRESH);
    bool pi_guard_ok=pi_sentinels_ok(), fb_canary_ok=fb_guard_ok(c);
    r->data_ok=ok && r->fb_crc==c->fb_crc32 &&
      r->rect_crc==c->write_crc32 && r->pi_crc==T64_GFX_PI_CRC32 &&
      pi_guard_ok && fb_canary_ok;
    if(!r->data_ok || !r->vi_restored || !r->ri_unchanged) {
        /* First failing case and every independent subcheck go to USB BEFORE
         * fail() parks. All numeric values are guest-observed, not predictions. */
        debugf("T64GFX,ERROR,reason=case_integrity,id=%u,rep=%u,window_ok=%u"
               ",fb_crc32=%08" PRIx32 ",fb_expected=%08" PRIx32
               ",write_crc32=%08" PRIx32 ",write_expected=%08" PRIx32
               ",pi_crc32=%08" PRIx32 ",pi_expected=%08x,pi_guard_ok=%u"
               ",fb_guard_ok=%u,vi_restored=%u,ri_unchanged=%u"
               ",ri_latency_now=%08" PRIx32 ",ri_refresh_now=%08" PRIx32
               ",baseline_ticks=%" PRIu32 ",ticks=%" PRIu32 "\n",
               id,rep,ok?1u:0u,r->fb_crc,c->fb_crc32,
               r->rect_crc,c->write_crc32,r->pi_crc,T64_GFX_PI_CRC32,
               pi_guard_ok?1u:0u,fb_canary_ok?1u:0u,
               r->vi_restored,r->ri_unchanged,(uint32_t)RI_LATENCY,(uint32_t)RI_REFRESH,baseline,ticks);
        failed=true;
    }
}
static void __attribute__((noreturn)) parked(void) {
    VI_CONTROL=0;
    debugf("T64GFX,AUX_IDLE,ready=%u\n",sc64aux_ready()?1u:0u);
    fflush(stderr);
    for(;;) {
        uint32_t m=sc64aux_poll();
        if(m==AUX_REBOOT_ALT || m==SC64_AUX_REBOOT){wait_ms(200);sc64aux_reboot();}
        wait_ms(5);
    }
}
static void __attribute__((noreturn)) fail(const char *reason) {
    VI_CONTROL=0;
    debugf("T64GFX,ERROR,reason=%s\n",reason);
    debugf("T64GFX,DONE,cases=%u,records=%u,status=failed,crc32=%08" PRIx32 "\n",
           T64_GFX_CASE_COUNT,case_output_records,case_output_crc);
    parked();
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("graphics_interleave_probe", T64_BUILD_SHA);
    debug_init_usblog();
    sc64aux_init(NULL);
    /* Do not lose START to USB uploader reattach race. */
    wait_ms(3000);
    crc_init();
    VI_CONTROL=0;           /* previous cart/menu framebuffer must stop */
    if(get_memory_size()!=8u*1024u*1024u)fail("expansion_pak_required");
    rspq_init();
    rdpq_init();
    if(!check_layout())fail("heap_or_stack_overlap");
    if(!init_pi())fail("pi_source_missing");
    if(!wait_pi(COUNT_HZ))fail("pi_initial_busy");
    ri_boot_latency=RI_LATENCY;ri_boot_refresh=RI_REFRESH;
    vi_install_cdb3_timing();
    vi_log_cdb3_timing();
    VI_CONTROL=0;
    debugf("T64GFX,START,schema=t64_graphics_v1,cases=%u,reps=%u,count_hz=%u,freeze=%s,ri_latency=%08" PRIx32 ",ri_refresh=%08" PRIx32 "\n",
           T64_GFX_CASE_COUNT,T64_GFX_REPS,COUNT_HZ,FROZEN_SHORT,ri_boot_latency,ri_boot_refresh);
    for(unsigned i=0;i<T64_GFX_CASE_COUNT;i++) {
        for(unsigned j=0;j<T64_GFX_REPS;j++) {
            run_one(i,j);
            if(failed)fail("first_bad_case_or_crc");
        }
    }
    char line[400];
    for(unsigned i=0;i<T64_GFX_CASE_COUNT;i++)
        for(unsigned j=0;j<T64_GFX_REPS;j++) {
            result_t *r=&results[i][j];
            const gfx_case_t *c=&gfx_cases[i];
            snprintf(line,sizeof(line),"T64GFX,CASE,id=%u,rep=%u,variant=%s,placement=%s,ticks=%" PRIu32
                ",baseline_ticks=%" PRIu32 ",write_crc32=%08" PRIx32
                ",fb_crc32=%08" PRIx32 ",pi_crc32=%08" PRIx32
                ",data_ok=%u,vi_restored=%u,ri_unchanged=%u\n",
                i,j,c->variant,i&1?"pak":"onboard",r->ticks,r->baseline_ticks,
                r->rect_crc,r->fb_crc,r->pi_crc,r->data_ok,r->vi_restored,r->ri_unchanged);
            write_line(line);
            case_output_records++;
        }
    debugf("T64GFX,DONE,cases=%u,records=%u,status=passed,crc32=%08" PRIx32 "\n",
           T64_GFX_CASE_COUNT,case_output_records,case_output_crc);
    parked();
}
