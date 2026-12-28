#include <libdragon.h>
#include "fixture.h"

extern const uint8_t program_begin[], program_end[];
enum { DMA_BUSY=SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL,
       HALTED=SP_STATUS_HALTED|SP_STATUS_BROKE };
static _Alignas(16) uint32_t params[4];
static _Alignas(16) uint8_t poison[DMEM], readback[DMEM];

static inline __attribute__((always_inline)) uint32_t stamp(void)
{
    uint32_t v;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                     : "=r"(v) :: "memory");
    return v;
}

static void wait_for(unsigned mask, unsigned value)
{
    const unsigned start=stamp();
    while ((*SP_STATUS & mask)!=value) {
        if ((uint32_t)(stamp()-start)>TICKS_FROM_MS(250)) {
            debugf("TBAQ,FAIL,sp=0x%lx\n",(unsigned long)*SP_STATUS);
            for (;;) {}
        }
    }
}

static void transfer(unsigned sp, const void *p, unsigned bytes, bool write)
{
    *SP_DMA_SPADDR=sp;
    *SP_DMA_RAMADDR=PhysicalAddr(p);
    if (write)
        *SP_DMA_WRLEN=bytes-1;
    else
        *SP_DMA_RDLEN=bytes-1;
    wait_for(DMA_BUSY,0);
}

static void launch(void)
{
    *SP_PC=0;
    *SP_STATUS=SP_WSTATUS_CLEAR_HALT|SP_WSTATUS_CLEAR_BROKE|
               SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_INTR_BREAK;
    wait_for(HALTED,HALTED);
}

static unsigned count_changed(const uint8_t *p, size_t n)
{
    unsigned bad=0;
    while (n--)
        bad+=*p++!=0xa5;
    return bad;
}

static unsigned dmem_check(unsigned wb, unsigned ab, unsigned rb)
{
    data_cache_hit_invalidate(readback,sizeof readback);
    transfer(0,readback,sizeof readback,true);
    return (memcmp(readback,weights+(ROWS-BATCH)*wb/BATCH,wb)!=0) +
        count_changed(readback+wb,ACT-wb) +
        (memcmp(readback+ACT,act,ab)!=0) +
        count_changed(readback+ACT+ab,RAW-ACT-ab) +
        (memcmp(readback+RAW,raw.blocks,rb)!=0) +
        count_changed(readback+RAW+rb,PARAM-RAW-rb) +
        (memcmp(readback+PARAM,params,8)!=0) +
        count_changed(readback+PARAM+8,DMEM-PARAM-8);
}

static unsigned run(unsigned cols, unsigned variant, unsigned mirror, char arm)
{
    const unsigned blocks=cols/WIDTH, wb=BATCH*blocks*GGUF;
    const unsigned ab=blocks*WIDTH*sizeof(int16_t), rb=BATCH*blocks*sizeof(BlockRaw);
    const bool sp=arm=='r';
    data_cache_hit_writeback_invalidate(weights,ROWS*blocks*GGUF);
    memset(&raw,0xa5,sizeof raw);
    memset(&scores,0xa5,sizeof scores);
    data_cache_hit_writeback_invalidate(&raw,sizeof raw);
    if (sp)
        transfer(0,poison,sizeof poison,false);
    const unsigned start=stamp();
    tb_v8_prepare(input,cols,&quant);
    const unsigned prepared=stamp();
    unsigned submitted=prepared, weights_count=0, service=0, returns=0, fold=0;
    if (sp) {
        shifted(blocks);
        params[0]=blocks;
        data_cache_hit_writeback(act,ab);
        data_cache_hit_writeback(params,16);
        data_cache_hit_writeback(weights,ROWS*blocks*GGUF);
        transfer(ACT,act,ab,false);
        transfer(PARAM,params,8,false);
        submitted=stamp();
        for (unsigned r=0;r<ROWS;r+=BATCH) {
            const uint8_t *w=weights+r*wb/BATCH;
            unsigned t=stamp();
            transfer(0,w,wb,false);
            unsigned now=stamp();
            weights_count+=now-t;
            t=now;
            launch();
            now=stamp();
            service+=now-t;
            t=now;
            data_cache_hit_invalidate(raw.blocks,rb);
            transfer(RAW,raw.blocks,rb,true);
            now=stamp();
            returns+=now-t;
            t=now;
            consume(w,blocks,r);
            fold+=stamp()-t;
        }
    } else {
        scalar(cols);
    }
    const unsigned end=stamp();
    const unsigned bad=sp ? float_errors() : 0;
    const unsigned guards=sp ? dmem_check(wb,ab,rb)+
        count_changed(raw.pre,sizeof raw.pre)+count_changed(raw.post,sizeof raw.post)+
        count_changed(scores.pre,sizeof scores.pre)+count_changed(scores.post,sizeof scores.post)+
        count_changed((const uint8_t *)raw.blocks+rb,sizeof raw.blocks-rb) : 0;
    debugf("TBAQ,CASE,cols=%u,fixture=%u,mirror=%u,arm=%c,start=%u,end=%u,prep=%u,setup=%u,w=%u,sp=%u,ret=%u,fold=%u,fp_bad=%u,guard=%u\n",
           cols,variant,mirror,arm,start,end,prepared-start,submitted-prepared,
           weights_count,service,returns,fold,bad,guards);
    return bad+guards;
}

static unsigned oracle_sweep(unsigned cols)
{
    const unsigned b=cols/WIDTH, wb=BATCH*b*GGUF, rb=BATCH*b*sizeof(BlockRaw);
    unsigned bad=0;
    /* First RSP validation checks each returned g32 outside the timing wall. */
    for (unsigned r=0;r<ROWS;r+=BATCH) {
        const uint8_t *w=weights+r*wb/BATCH;
        transfer(0,w,wb,false);
        launch();
        data_cache_hit_invalidate(raw.blocks,rb);
        transfer(RAW,raw.blocks,rb,true);
        bad+=check_raw(w,b,raw.blocks);
    }
    return bad;
}

int main(void)
{
    debug_init_isviewer();
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    const unsigned code=program_end-program_begin;
    if (!code || code>4096 || (code&7)) {
        debugf("TBAQ,FAIL,imem=%u\n",code);
        return 1;
    }
    const unsigned start=stamp();
    transfer(0x1000,program_begin,code,false);
    const unsigned upload=stamp()-start;
    memset(poison,0xa5,sizeof poison);
    data_cache_hit_writeback(poison,sizeof poison);
    debugf("TBAQ,PLAN,rows=%u,batch=%u,imem=%u,upload=%u,order=crrc\n",
           ROWS,BATCH,code,upload);
    unsigned failures=0;
    for (unsigned cols=512;cols<=768;cols+=256) {
        for (unsigned variant=0;variant<3;++variant) {
            make_fixture(cols,variant);
            failures+=run(cols,variant,0,'c');
            failures+=run(cols,variant,0,'r');
            const unsigned dots=oracle_sweep(cols);
            failures+=dots;
            debugf("TBAQ,RAW,cols=%u,fixture=%u,groups=%u,bad=%u\n",
                   cols,variant,ROWS*(cols/WIDTH)*GROUPS,dots);
            failures+=run(cols,variant,1,'r');
            failures+=run(cols,variant,1,'c');
        }
    }
    debugf("TBAQ,END,cases=24,bad=%u\n",failures);
    for (;;) {}
}
