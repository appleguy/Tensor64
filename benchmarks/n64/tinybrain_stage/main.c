#include <libdragon.h>
#include <libcart/cart.h>
#include <fatfs/ff.h>
#include <fatfs/diskio.h>
#include <limits.h>
#include <stdio.h>

#include "plan.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "sc64aux.h"

#define ROM "T64 SD Stage"
enum {
    SC_CMD=0x1fff0000, SC_ARG0=0x1fff0004, SC_ARG1=0x1fff0008,
    SC_ID=0x1fff000c, SC_KEY=0x1fff0010, PI_STATUS_ADDR=0x04600010,
    CMD_TIMEOUT_MS=6500, ROM_WRITE=1,
};

_Static_assert(FF_MIN_SS==SECTOR && FF_MAX_SS==SECTOR && UINT_MAX==UINT32_MAX,
               "512-byte FatFs and 32-bit receipt");
static _Alignas(16) uint8_t oracle[WINDOW*SECTOR], pair[STAGE_BYTES],
    check[STAGE_BYTES], outside[2][SECTOR];
static _Alignas(16) struct {
    uint8_t lower[GUARD], data[STAGE_BYTES], upper[GUARD];
} target;

static FATFS fs;
static bool cart_ready, attempted, ready, saved_config;
static unsigned denied;
static uint32_t original_config, boot;
static unsigned poison;
static volatile struct lease slot;

static inline __attribute__((always_inline)) uint32_t count(void)
{
    uint32_t value;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\n"
                     "nop\nnop\nnop\nnop\n.set pop" : "=r"(value) :: "memory");
    return value;
}

static uint32_t pi_profile(void)
{
    return io_read(0x04600014) | (io_read(0x04600018)<<8) |
        (io_read(0x0460001c)<<16) | (io_read(0x04600020)<<24);
}

static bool sc_idle(uint32_t *status)
{
    const uint32_t start=count();
    do {
        *status=io_read(SC_CMD);
        if (!(*status & UINT32_C(0x80000000)))
            return true;
    } while (count()-start<TICKS_FROM_MS(CMD_TIMEOUT_MS));
    return false;
}

static void sc_issue(unsigned command, uint32_t a0, uint32_t a1)
{
    io_write(SC_ARG0,a0);
    io_write(SC_ARG1,a1);
    io_write(SC_CMD,command);
}

static bool sc_join(uint32_t *sr)
{
    return sc_idle(sr) && !(*sr & UINT32_C(0x40000000));
}

static bool sc_command(unsigned command, uint32_t a0, uint32_t a1)
{
    uint32_t status;
    if (!sc_idle(&status))
        return false;
    sc_issue(command,a0,a1);
    return sc_join(&status);
}

/* No writable filesystem is registered with debug_init_sdfs. */
DSTATUS __wrap_disk_initialize(BYTE drive)
{
    if (drive || !cart_ready)
        return STA_NOINIT|STA_PROTECT;
    if (!attempted) {
        attempted=true;
        ready=sc_command('i',0,1);
    }
    return ready ? STA_PROTECT : STA_NOINIT|STA_PROTECT;
}

DSTATUS __wrap_disk_status(BYTE drive)
{
    return !drive && ready ? STA_PROTECT : STA_NOINIT|STA_PROTECT;
}

DRESULT __wrap_disk_read(BYTE drive, BYTE *dst, LBA_t lba, UINT sectors)
{
    /* FatFs needs boot, directory and chain metadata before the exact extent
       can be pinned; all explicit experimental requests use allowed(). */
    if (drive || !ready || !sectors || lba>UINT32_MAX ||
        (uint64_t)lba+sectors>UINT64_C(0x100000000))
        return RES_PARERR;
    return cart_card_rd_dram(dst,(uint32_t)lba,sectors)==0 ? RES_OK : RES_ERROR;
}

DRESULT __wrap_disk_write(BYTE drive, const BYTE *src, LBA_t lba, UINT sectors)
{
    (void)drive; (void)src; (void)lba; (void)sectors;
    ++denied;
    return RES_WRPRT;
}

DRESULT __wrap_disk_ioctl(BYTE drive, BYTE cmd, void *dst)
{
    (void)drive; (void)dst;
    if (cmd==CTRL_SYNC) {
        ++denied;
        return RES_WRPRT;
    }
    return RES_PARERR;
}

int __wrap_cart_card_wr_dram(const void *src, uint32_t lba, uint32_t sectors)
{
    (void)src; (void)lba; (void)sectors;
    ++denied;
    return -1;
}

int __wrap_cart_card_wr_cart(uint32_t src, uint32_t lba, uint32_t sectors)
{
    (void)src; (void)lba; (void)sectors;
    ++denied;
    return -1;
}

static bool initialize_cart(void)
{
    if (!sc_command('c',ROM_WRITE,0))
        return false;
    original_config=io_read(SC_ARG1);
    saved_config=true;
    cart_type=CART_SC; /* ID already read. Do not probe other cart engines. */
    return cart_init()==0 && cart_size>=CART-UINT32_C(0x10000000)+STAGE_BYTES+SECTOR &&
        pi_profile()==boot;
}

static bool extent_and_oracle(void)
{
    FIL f;
    if (f_open(&f,"Tensor64 N1.z64",FA_READ)!=FR_OK)
        return false;
    bool ok=f.obj.fs==&fs && fs.csize && f_size(&f)>=(FILE_SECTOR+WINDOW)*SECTOR;
    for (unsigned off=0;ok && off<WINDOW;) {
        const unsigned sec=FILE_SECTOR+off;
        const unsigned inside=sec%fs.csize;
        const unsigned to_boundary=fs.csize-inside;
        const unsigned span=to_boundary<WINDOW-off ? to_boundary : WINDOW-off;
        /* At an aligned endpoint FatFs leaves clust on the last cluster
           traversed and need not fetch a partial data sector. */
        const FSIZE_t end=(FSIZE_t)(sec+span)*SECTOR;
        ok=f_lseek(&f,end)==FR_OK && f_tell(&f)==end && f.clust>=2 &&
            f.clust<fs.n_fatent && (uint64_t)fs.database+(uint64_t)(f.clust-2)*fs.csize+inside==
                (uint64_t)FIRST_LBA+off;
        off+=span;
    }
    /* A relocated file never reaches a raw data read. The SDK FatFs
       lookup preceding confirmation reads metadata only. */
    const FRESULT close=f_close(&f);
    if (!ok || close!=FR_OK)
        return false;
    for (unsigned off=0;off<WINDOW;off+=CAPACITY) {
        const uint32_t lba=FIRST_LBA+off;
        if (!allowed(lba,CAPACITY) ||
            cart_card_rd_dram(oracle+off*SECTOR,lba,CAPACITY)!=0)
            return false;
    }
    return true;
}

static bool pi_read(void *dst, uint32_t from, unsigned bytes)
{
    data_cache_hit_writeback_invalidate(dst,bytes);
    dma_read_raw_async(dst,from,bytes);
    dma_wait();
    return !(io_read(PI_STATUS_ADDR)&4);
}

static bool prefill(void)
{
    /* Two stock 128-sector reads, matching the earlier guarded V6HD fill. */
    for (unsigned i=0;i<CAPACITY;i+=CAPACITY/2) {
        const uint32_t lba=FIRST_LBA+poison+i;
        if (!allowed(lba,CAPACITY/2) || !sc_command('I',lba,0) ||
            !sc_command('s',CART+i*SECTOR,CAPACITY/2))
            return false;
    }
    return true;
}

struct stamps { uint32_t meta,set,issued,done,cache,pi,join,sr; unsigned tag; };

static __attribute__((noinline,noclone)) bool staged(struct request r, struct stamps *t)
{
    const uint32_t lba=FIRST_LBA+r.offset;
    const unsigned bytes=r.sectors*SECTOR;
    uint32_t sr;
    if (slot.valid || !allowed(lba,r.sectors))
        return false;
    slot=(struct lease){.lba=lba,.sectors=r.sectors,.tag=r.id+1};
    t->tag=slot.tag;
    t->meta=count();
    if (!sc_command('I',slot.lba,0) || !sc_idle(&sr))
        return false;
    t->set=count();
    sc_issue('s',CART,slot.sectors);
    t->issued=count();
    const bool sd_ok=sc_join(&t->sr);
    t->done=count();
    if (!sd_ok)
        return false;

    slot.valid=true;
    if (!matches(&slot,r))
        return false;
    data_cache_hit_writeback_invalidate(target.data,bytes);
    t->cache=count();
    dma_read_raw_async(target.data,CART,bytes);
    t->pi=count();
    dma_wait();
    const bool pi_ok=!(io_read(PI_STATUS_ADDR)&4);
    t->join=count();
    slot=(struct lease){0};
    return pi_ok;
}

static unsigned differences(const uint8_t *a, const uint8_t *b, unsigned bytes)
{
    unsigned bad=0;
    for (unsigned i=0;i<bytes;++i)
        bad+=a[i]!=b[i];
    return bad;
}

static bool run_case(struct request r)
{
    const unsigned bytes=r.sectors*SECTOR;
    const uint8_t *want=oracle+r.offset*SECTOR;
    memset(target.lower,0x5a,GUARD);
    memset(target.upper,0xa5,GUARD);
    memset(target.data,0xcc,STAGE_BYTES);
    for (unsigned i=0;i<bytes;++i)
        target.data[i]=want[i]^0xff;

    if (!prefill())
        return false;
    struct stamps t={0};
    const uint32_t start=count();
    const bool success=r.arm=='d' ? (allowed(FIRST_LBA+r.offset,r.sectors) &&
        cart_card_rd_dram(target.data,FIRST_LBA+r.offset,r.sectors)==0) : staged(r,&t);
    const uint32_t end=count();

    const unsigned bad=differences(target.data,want,bytes);
    unsigned ram=0;
    for (unsigned i=0;i<GUARD;++i)
        ram+=(target.lower[i]!=0x5a)+(target.upper[i]!=0xa5);
    for (unsigned i=bytes;i<STAGE_BYTES;++i)
        ram+=target.data[i]!=0xcc;
    unsigned cart=0,tail=0,paired=0;
    bool inspect=success;
    if (inspect) {
        inspect=pi_read(check,CART,STAGE_BYTES);
        const uint8_t *neg=oracle+poison*SECTOR;
        const unsigned prefix=r.arm=='s' ? bytes : 0;
        cart=differences(check,want,prefix);
        tail=differences(check+prefix,neg+prefix,STAGE_BYTES-prefix);
        for (unsigned i=0;i<2;++i) {
            inspect=pi_read(check,i ? CART+STAGE_BYTES : CART-SECTOR,SECTOR) && inspect;
            cart+=differences(check,outside[i],SECTOR);
        }
    }
    if (r.id%2)
        paired=differences(target.data,pair,bytes);
    else
        memcpy(pair,target.data,bytes);
    const bool pi=pi_profile()==boot && !(io_read(PI_STATUS_ADDR)&4);
    const bool ok=success && inspect && pi && !(bad|ram|cart|tail|paired);
    debugf("T64STG,CASE,id=%u,arm=%c,n=%u,off=%u,rep=%u,start=%u,end=%u\n",
           r.id,r.arm,r.sectors,r.offset,r.rep,(unsigned)start,(unsigned)end);
    if (r.arm=='s') {
        debugf("T64STG,STAGE,id=%u,meta=%u,set=%u,issued=%u,done=%u,cache=%u,pi=%u,join=%u,sr=0x%08x,tag=%u\n",
               r.id,(unsigned)t.meta,(unsigned)t.set,(unsigned)t.issued,(unsigned)t.done,
               (unsigned)t.cache,(unsigned)t.pi,(unsigned)t.join,(unsigned)t.sr,t.tag);
    }
    debugf("T64STG,CHECK,id=%u,bad=%u,ram=%u,cart=%u,tail=%u,pair=%u,pi=%u,ok=%u\n",
           r.id,bad,ram,cart,tail,paired,pi,ok);
    return ok;
}

static void print_plan(void)
{
    unsigned native_reads=0,bytes=0;
    for (unsigned i=0;i<CASES;++i) {
        const struct request r=request_at(i);
        if (r.arm=='d')
            native_reads+=(r.sectors+15)/16;
        bytes+=r.sectors*SECTOR;
    }
    debugf("T64STG,PLAN,arms=%s,pairs=%u,cases=%u\n",arms,PAIRS,CASES);
    debugf("T64STG,CAL,native_chunks=%u,payload_bytes=%u\n",native_reads,bytes);
}

static bool rom_fallback(void)
{
    const uint32_t rom=0x10000400;
    unsigned bad=0,guards=0;
    for (unsigned shape=0;shape<sizeof sizes/sizeof sizes[0];++shape) {
        const unsigned bytes=sizes[shape]*SECTOR;
        memset(target.lower,0x5a,GUARD);
        memset(target.upper,0xa5,GUARD);
        memset(target.data,0x5c,STAGE_BYTES);
        if (!pi_read(target.data,rom,bytes))
            ++bad;
        for (unsigned i=0;i<bytes;i+=4) {
            const uint32_t word=io_read(rom+i);
            for (unsigned j=0;j<4;++j)
                bad+=target.data[i+j]!=(uint8_t)(word>>(24-j*8));
        }
        for (unsigned i=0;i<GUARD;++i)
            guards+=(target.lower[i]!=0x5a)+(target.upper[i]!=0xa5);
        for (unsigned i=bytes;i<STAGE_BYTES;++i)
            guards+=target.data[i]!=0x5c;
    }
    debugf("T64STG,FALLBACK,n=3,bad=%u,guard=%u,ok=%u\n",bad,guards,!(bad|guards));
    return !(bad|guards);
}

int main(void)
{
    t64_crash_recovery_install();
    debug_init_isviewer();
    const bool usb=debug_init_usblog();
    t64_status_init(ROM,T64_BUILD_SHA);
    t64_status_update(&(t64_status_data){.phase="VERIFY",.reason="READ ONLY"});
    wait_ms(2000);

    const bool sc=io_read(SC_ID)==UINT32_C(0x53437632);
    boot=pi_profile();
    debugf("T64STG,BOOT,build=%s,schema=1,boot=0x%08x,cart=0x%08x,span=%u\n",
           T64_BUILD_SHA,(unsigned)boot,CART,STAGE_BYTES);
    unsigned cases=0,errors=0;
    const char *failure=NULL;
    unsigned unmount=FR_OK,release=2;
    bool config_ok=true;
    if (sc) {
        cart_ready=usb && initialize_cart();
        bool extent=false;
        if (!cart_ready)
            failure="cart";
        else if (f_mount(&fs,"",1)!=FR_OK)
            failure="mount";
        else if (!(extent=extent_and_oracle()))
            failure="extent";
        debugf("T64STG,EXTENT,file_sector=%u,lba=%u,sectors=%u,ok=%u\n",
               FILE_SECTOR,FIRST_LBA,WINDOW,extent);
        if (extent) {
            poison=choose_poison(oracle);
            if (!poison || !pi_read(outside[0],CART-SECTOR,SECTOR) ||
                !pi_read(outside[1],CART+STAGE_BYTES,SECTOR))
                failure="preflight";
        }
        if (!failure) {
            print_plan();
            for (unsigned i=0;i<CASES;++i) {
                if (!run_case(request_at(i))) {
                    failure="case";
                    break;
                }
                ++cases;
            }
        }
        unmount=f_mount(NULL,"",0);
        if (attempted)
            release=sc_command('i',0,0) ? 0 : 1;
        ready=false;
        if (saved_config) {
            config_ok=sc_command('C',ROM_WRITE,original_config) &&
                sc_command('c',ROM_WRITE,0) && io_read(SC_ARG1)==original_config;
        }
    } else {
        print_plan();
        if (!rom_fallback())
            failure="rom";
    }
    const bool restored=config_ok && pi_profile()==boot && release!=1;
    if (failure)
        debugf("T64STG,ERROR,stage=%s\n",failure);
    errors=(failure!=NULL)+(unmount!=FR_OK)+(denied!=0)+(!restored);
    debugf("T64STG,END,mode=%s,cases=%u,errors=%u,unmount=%u,release=%u,denied=%u,restored=%u\n",
           sc ? "native" : "fallback",cases,errors,unmount,release,denied,restored);
    t64_status_update(&(t64_status_data){.phase=errors ? "FAILED" : "DONE",
        .reason=sc ? "READ ONLY" : "NO SC64"});
    for (;;) {
        t64_status_idle(NULL,ROM,T64_BUILD_SHA,errors ? "FAILED" : sc ? "SD STAGE DONE" : "NO SC64");
        for (unsigned i=0;i<100;++i) {
            sc64aux_poll();
            wait_ms(10);
        }
    }
}
