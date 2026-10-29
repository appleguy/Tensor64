/* N3 diagnostic playback. HOST-built only; no PHYS or EMU acceptance.
 * Compile separately for serial libcart and short-chunk BRAM; zero sector cache.
 * SD reads require the exact public sparse fixture to have been provisioned by
 * the Lead under separate explicit owner authorization. This program NEVER
 * writes the SD, firmware, flash or bootloader and NEVER resets the console.
 */
#include <libdragon.h>
#include <libcart/cart.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "playback_fixture.h"
#include "sd_probe_geometry.h"

#define TPS 46875000u
#define TIMEOUT_TICKS (2u * TPS)
#define SC_BASE 0x1FFF0000u
#define SC_STATUS (SC_BASE + 0x00u)
#define SC_DATA0 (SC_BASE + 0x04u)
#define SC_DATA1 (SC_BASE + 0x08u)
#define SC_BUF 0x1FFE0000u
#define SC_BUSY 0x80000000u
#define SC_ERR 0x40000000u
#define SC_SD_SECTOR_SET 'I'
#define SC_SD_READ 's'
#ifdef N3_HOST_TEST
extern uint32_t n3_test_pi_registers[5];
#define PIR_STATUS n3_test_pi_registers[0]
#define PIR_LAT n3_test_pi_registers[1]
#define PIR_PWD n3_test_pi_registers[2]
#define PIR_PGS n3_test_pi_registers[3]
#define PIR_RLS n3_test_pi_registers[4]
#else
#define PIR_STATUS (*(volatile uint32_t *)0xA4600010u)
#define PIR_LAT (*(volatile uint32_t *)0xA4600014u)
#define PIR_PWD (*(volatile uint32_t *)0xA4600018u)
#define PIR_PGS (*(volatile uint32_t *)0xA460001Cu)
#define PIR_RLS (*(volatile uint32_t *)0xA4600020u)
#endif
#define CART 0x10000000u
#define CHUNK 65536u

static uint32_t slow_dom1[4], dom1_bad, err_d0, err_d1;
/* Exact source excerpt pinned by build_playback.py from accepted short probe. */
#include "sc64_read_adapter.h"

typedef struct { uint8_t pre[64], data[512], post[64]; } sector_guard_t;
typedef struct { uint8_t pre[64], data[272], pad[48], post[64]; } rows_guard_t;
static sector_guard_t sector __attribute__((aligned(64)));
static rows_guard_t rowbuf __attribute__((aligned(64)));
static uint8_t weight[65536] __attribute__((aligned(64)));

/* RAM-only event collection: no USB traffic while BRAM/PI are active.
 * One entry per sector plus one consumer. Endpoint observations, not bus-cycle
 * counters. Read validation overhead remains in the diagnostic consumer time.
 */
typedef struct { uint32_t token, lba, begin, issued, copied, done, weight_ticks, exposed_ticks; } event_t;
static event_t events[1024];
static uint32_t nevents;
typedef struct { uint32_t ready, deadline, late, wrong, guards, row_crc[8]; } consumer_t;
static consumer_t consumers[N3_TOKEN_COUNT];
static uint32_t weight_addr, weight_file_offset;

static bool guard_ok(const uint8_t *p, unsigned n) {
    for(unsigned i=0;i<n;i++) if(p[i]!=0xC7) return false;
    return true;
}
static uint32_t crc32(const uint8_t *p,unsigned n) {
    uint32_t c=0xffffffffu;
    while(n--) { c^=*p++;for(unsigned j=0;j<8;j++) c=(c>>1)^((c&1)?0xedb88320u:0); }
    return ~c;
}
static bool weight_ok(void) {
    for(unsigned i=0;i<CHUNK;i++)
        if(weight[i]!=(uint8_t)((i+weight_file_offset)*13u+17u)) return false;
    return true;
}
static bool read_sector(uint32_t token, uint32_t lba, uint32_t epoch) {
    if(nevents>=1024) return false;
    event_t *e=&events[nevents++]; e->token=token;e->lba=lba;
    data_cache_hit_writeback_invalidate(sector.data,512);
    e->begin=TICKS_READ()-epoch;
#if N3_SHORT_BRAM
    issue_t it;
    if(sc_issue(lba,0,&it)!=0) return false;
    e->issued=TICKS_READ()-epoch;
    data_cache_hit_writeback_invalidate(weight,CHUNK);
    uint32_t w0=TICKS_READ();
    dma_read_raw_async(weight,weight_addr,CHUNK);
    dma_wait();
    e->weight_ticks=TICKS_READ()-w0;
    if(sc_wait(NULL)!=1 || !sc_copy(sector.data,0,1,false)) return false;
    e->copied=TICKS_READ()-epoch;
    data_cache_hit_invalidate(weight,CHUNK);
    if(!weight_ok()) return false;
#else
    e->issued=e->begin; /* libcart exposes only the complete-call boundary */
    if(cart_card_rd_dram(sector.data,lba,1)!=0) return false;
    data_cache_hit_invalidate(sector.data,512);
    e->copied=TICKS_READ()-epoch;
    e->weight_ticks=0;
#endif
    e->done=TICKS_READ()-epoch;
    e->exposed_ticks=(e->copied-e->begin)-e->weight_ticks;
    return guard_ok(sector.pre,64)&&guard_ok(sector.post,64);
}

int main(void) {
    if(!debug_init_usblog()) return 1;
    debugf("T64BENCH,N3_BEGIN,layout=%s,mode=%s,tokens=%u,cache_sectors=0,bram_used=1,row_slots=1,diagnostic=1\n",
           N3_LAYOUT,N3_SHORT_BRAM?"short_bram_64K":"serial_libcart",N3_TOKEN_COUNT);
    slow_dom1[0]=PIR_LAT;slow_dom1[1]=PIR_PWD;slow_dom1[2]=PIR_PGS;slow_dom1[3]=PIR_RLS;
    bool ok=true; uint32_t wrong=0,guard_bad=0,missed=0,completed=0;
    if(get_memory_size()!=8388608 || dfs_init(DFS_DEFAULT_LOCATION)!=DFS_ESUCCESS) ok=false;
    uint32_t asset=dfs_rom_addr("/weights.bin");
    if(!asset || dfs_rom_size("/weights.bin")!=131072) ok=false;
    asset &= 0x1fffffff;
    if(asset<0x10000000u || (uint64_t)asset+131072u>0x14000000u) ok=false;
    weight_addr=(asset+65535u)&~65535u;
    weight_file_offset=weight_addr-asset;
    if(weight_file_offset+65536u>131072u) ok=false;
    if(cart_init()!=0 || cart_type!=CART_SC || cart_card_init()!=0) ok=false;
    memset(&sector,0xC7,sizeof sector); memset(&rowbuf,0xC7,sizeof rowbuf);
    data_cache_hit_writeback_invalidate(&sector,sizeof sector);
    if(ok && cart_card_rd_dram(sector.data,0,1)!=0) ok=false;
    data_cache_hit_invalidate(sector.data,512);
    t64_sd_geometry_t geometry;
    if(ok && !t64_sd_geometry_from_sector0(sector.data,N3_MIN_LBA,N3_MAX_LBA,&geometry)) ok=false;
    if(!pi_idle()) ok=false;
    if(ok) dom1_set(5,5,15,1);
    for(uint32_t i=0;ok && i<N3_TOKEN_COUNT;i++) {
        memset(&sector,0xC7,sizeof sector);memset(&rowbuf,0xC7,sizeof rowbuf);
        /* Publish canaries before DMA invalidations; whole cache-line isolation. */
        data_cache_hit_writeback_invalidate(&sector,sizeof sector);
        const n3_token_t *token=&n3_tokens[i];
        uint32_t start=TICKS_READ();
        for(unsigned t=0;ok && t<8;t++) {
            const n3_row_t *r=&token->rows[t];
            unsigned first=512-r->offset;if(first>34) first=34;
            if(!read_sector(i,r->lba,start)) { ok=false; break; }
            memcpy(rowbuf.data+t*34,sector.data+r->offset,first);
            if(first<34) {
                if(!read_sector(i,r->lba+1,start)) { ok=false;break; }
                memcpy(rowbuf.data+t*34+first,sector.data,34-first);
            }
        }
        consumers[i].ready=TICKS_READ()-start;
        consumers[i].deadline=N3_DEADLINE_TICKS;
        consumers[i].late=consumers[i].ready>N3_DEADLINE_TICKS ? consumers[i].ready-N3_DEADLINE_TICKS : 0;
        for(unsigned t=0;ok && t<8;t++) {
            consumers[i].row_crc[t]=crc32(rowbuf.data+t*34,34);
            if(memcmp(rowbuf.data+t*34,token->rows[t].expected,34)) { wrong++;consumers[i].wrong++;ok=false; }
        }
        if(!guard_ok(rowbuf.pre,64)||!guard_ok(rowbuf.pad,48)||!guard_ok(rowbuf.post,64)||
           !guard_ok(sector.pre,64)||!guard_ok(sector.post,64)) { guard_bad++;consumers[i].guards++;ok=false; }
        missed+=consumers[i].late>0;
        if(ok) completed++;
        /* Tokens independently released after the prior consumer/validation.
         * There is no generated-token rate or candidate weight schedule here. */
    }
    /* Never hand BRAM to USB while an SD or PI operation might still own it.
     * On an undrainable timeout retain RAM and park; no automatic reset. */
    if(!pi_idle()) for(;;) {}
#if N3_SHORT_BRAM
    if(nevents && sc_wait(NULL)!=1) for(;;) {}
#endif
    dom1_set(slow_dom1[0],slow_dom1[1],slow_dom1[2],slow_dom1[3]);
    /* Raw private capture only after all service; no bytes from an unprovisioned
     * card are printed. All expected inputs are public deterministic fixtures. */
    for(uint32_t i=0;i<nevents;i++) {
        event_t *e=&events[i];
        debugf("N3_READ,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",(unsigned long)e->token,(unsigned long)e->lba,
               (unsigned long)e->begin,(unsigned long)e->issued,(unsigned long)e->copied,
               (unsigned long)e->done,(unsigned long)e->weight_ticks,(unsigned long)e->exposed_ticks);
    }
    for(uint32_t i=0;i<completed;i++) {
        debugf("N3_CONSUMER,%lu,%lu,%lu,%lu\n",(unsigned long)i,(unsigned long)consumers[i].ready,
               (unsigned long)consumers[i].deadline,(unsigned long)consumers[i].late);
        debugf("N3_ROWS,%lu",(unsigned long)i);
        for(unsigned t=0;t<8;t++) debugf(",%08lX",(unsigned long)consumers[i].row_crc[t]);
        debugf("\n");
    }
    debugf("T64BENCH,N3_DONE,correct=%u,completed=%lu,wrong=%lu,guards=%lu,missed=%lu,dom1_bad=%lu,policy_pass=%u\n",
           ok && dom1_bad==0,(unsigned long)completed,(unsigned long)wrong,(unsigned long)guard_bad,
           (unsigned long)missed,(unsigned long)dom1_bad,ok && dom1_bad==0 && missed==0);
    return ok ? 0 : 1;
}
