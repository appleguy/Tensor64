#include <libdragon.h>
#include <fatfs/ff.h>
#include <fatfs/diskio.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

#include "inventory.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "sc64aux.h"

#define ROM "T64 inventory"

enum {
    SC_CMD=0x1fff0000, SC_ARG0=0x1fff0004, SC_ARG1=0x1fff0008,
    SC_ID=0x1fff000c, SC_KEY=0x1fff0010, SC_BUFFER=0x1ffe0000,
    IO_TIMEOUT_MS=2000, SCAN_TIMEOUT_MS=120000,
    MAX_ENTRIES=8192, MAX_FILES=32, NAME_CHUNK=96
};

_Static_assert(FF_MIN_SS==INV_SECTOR && FF_MAX_SS==INV_SECTOR &&
               FS_FAT32==INV_FAT32 && FS_EXFAT==INV_EXFAT && UINT_MAX==UINT32_MAX,"FatFs ABI");

static FATFS fs;
static struct inv_scan scan;
static bool available, attempted, ready, limited;
static unsigned denied;
static uint64_t deadline, next_status;
static _Alignas(16) uint8_t bounce[INV_SECTOR*INV_BATCH];

static bool wait_sc(uint32_t *result)
{
    const uint64_t start=get_ticks_ms();
    do {
        *result=io_read(SC_CMD);
        if (!(*result & UINT32_C(0x80000000)))
            return true;
    } while (get_ticks_ms()-start<IO_TIMEOUT_MS);
    return false;
}

static bool sc_command(unsigned command, uint32_t a0, uint32_t a1)
{
    uint32_t status;
    if (!wait_sc(&status))
        return false;
    io_write(SC_ARG0,a0);
    io_write(SC_ARG1,a1);
    io_write(SC_CMD,command);
    return wait_sc(&status) && !(status&UINT32_C(0x40000000));
}

static void unlock_sc(void)
{
    io_write(SC_KEY,0);
    io_write(SC_KEY,UINT32_C(0x5f554e4c));
    io_write(SC_KEY,UINT32_C(0x4f434b5f));
}

static bool sectors_read(void *ctx, uint32_t lba, unsigned count, void *dst)
{
    (void)ctx;
    if (!ready || !count || (uint64_t)lba+count>UINT64_C(0x100000000))
        return false;
    uint8_t *out=dst;
    while (count) {
        const uint64_t now=get_ticks_ms();
        if (now>=deadline) {
            limited=true;
            return false;
        }
        if (now>=next_status) {
            next_status=now+1000;
            t64_status_update(&(t64_status_data){.phase="VERIFY",.reason="READ ONLY"});
        }
        const unsigned take=count<INV_BATCH ? count : INV_BATCH;
        if (!sc_command('I',lba,0) || !sc_command('s',SC_BUFFER,take))
            return false;
        const unsigned bytes=take*INV_SECTOR;
        data_cache_hit_writeback_invalidate(bounce,bytes);
        dma_read(bounce,SC_BUFFER,bytes);
        memcpy(out,bounce,bytes);
        out+=bytes;
        count-=take;
        lba+=take;
    }
    return true;
}

/* Route every FatFs I/O call through this ROM's read-only controller path.
   Write protection is reported even when a read-only mount is healthy. */
DSTATUS __wrap_disk_initialize(BYTE drive)
{
    if (drive || !available)
        return STA_NOINIT | STA_PROTECT;
    if (!attempted) {
        attempted=true;
        ready=sc_command('i',0,1);
    }
    return ready ? STA_PROTECT : STA_NOINIT | STA_PROTECT;
}

DSTATUS __wrap_disk_status(BYTE drive)
{
    return !drive && ready ? STA_PROTECT : STA_NOINIT | STA_PROTECT;
}

DRESULT __wrap_disk_read(BYTE drive, BYTE *dst, LBA_t sector, UINT count)
{
    if (drive || sector>UINT32_MAX || !count ||
        (uint64_t)sector+count>UINT64_C(0x100000000))
        return RES_PARERR;
    return sectors_read(NULL,(uint32_t)sector,count,dst) ? RES_OK : RES_ERROR;
}

DRESULT __wrap_disk_write(BYTE drive, const BYTE *src, LBA_t sector, UINT count)
{
    (void)drive; (void)src; (void)sector; (void)count;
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

int __wrap_cart_card_wr_dram(const void *src, uint32_t lba, uint32_t count)
{
    (void)src; (void)lba; (void)count;
    ++denied;
    return -1;
}

int __wrap_cart_card_wr_cart(uint32_t src, uint32_t lba, uint32_t count)
{
    (void)src; (void)lba; (void)count;
    ++denied;
    return -1;
}

static bool safe_name_byte(unsigned c)
{
    return (c>='A' && c<='Z') || (c>='a' && c<='z') ||
        (c>='0' && c<='9') || c=='.' || c=='_' || c=='-';
}

static void print_name(unsigned id, const char *name, uint64_t bytes)
{
    static const char hex[]="0123456789ABCDEF";
    unsigned part=0;
    do {
        char text[NAME_CHUNK+1];
        unsigned j=0;
        while (*name && j<=NAME_CHUNK-3) {
            unsigned c=(unsigned char)*name++;
            if (safe_name_byte(c)) {
                text[j++]=(char)c;
            } else {
                text[j++]='%';
                text[j++]=hex[c>>4];
                text[j++]=hex[c&15];
            }
        }
        text[j]='\0';
        if (!part)
            debugf("T64INV,FILE,id=%u,name=%s,bytes=%llu\n",id,text,(unsigned long long)bytes);
        else
            debugf("T64INV,NAME,id=%u,part=%u,text=%s\n",id,part,text);
        ++part;
    } while (*name);
}

static enum inv_rc report_map(unsigned id, const FILINFO *info, enum inv_rc geo,
                              const char *directory)
{
    struct inv_map map={0};
    enum inv_rc rc=geo;
    if (geo==INV_OK) {
        char path[sizeof(info->fname)+32];
        int len=snprintf(path,sizeof(path),"%s/%s",directory,info->fname);
        if (len<0 || (size_t)len>=sizeof(path))
            return INV_LIMIT;
        FIL file;
        if (f_open(&file,path,FA_READ)!=FR_OK) {
            rc=limited ? INV_LIMIT : INV_READ;
        } else {
            const bool no_fat=fs.fs_type==FS_EXFAT && (file.obj.stat&3)==2;
            rc=f_size(&file)==info->fsize ?
                inv_map_file(&scan,file.obj.sclust,info->fsize,no_fat,&map) : INV_GEOMETRY;
            FRESULT close=f_close(&file);
            if (rc==INV_OK && close!=FR_OK)
                rc=INV_READ;
        }
    }
    if (rc==INV_READ && limited)
        rc=INV_LIMIT;
    if (rc!=INV_OK)
        map.count=0;
    for (unsigned i=0;i<map.count;++i) {
        debugf("T64INV,EXT,id=%u,i=%u,lba=%u,sectors=%u\n",id,i,
               (unsigned)map.extent[i].lba,(unsigned)map.extent[i].sectors);
    }
    debugf("T64INV,MAP,id=%u,rc=%u,extents=%u,base=%u,contig=%u\n",
           id,rc,(unsigned)map.count,map.count ? (unsigned)map.extent[0].lba : 0,map.count==1);
    return rc;
}

static FRESULT list_dir(enum inv_rc geo, unsigned *files, unsigned *maps,
                        const char *directory, bool *present)
{
    DIR dir;
    FRESULT rc=f_opendir(&dir,directory[0] ? directory : "/");
    if (directory[0] && (rc==FR_NO_PATH || rc==FR_NO_FILE))
        return FR_OK;
    if (rc!=FR_OK)
        return rc;
    *present=true;
    for (unsigned i=0;;++i) {
        FILINFO info;
        rc=f_readdir(&dir,&info);
        if (rc!=FR_OK || !info.fname[0])
            break;
        if (i==MAX_ENTRIES) {
            rc=FR_NOT_ENOUGH_CORE;
            break;
        }
        if ((info.fattrib&AM_DIR) || !inv_candidate(info.fname,info.fsize,!directory[0]))
            continue;
        if (*files==MAX_FILES) {
            rc=FR_NOT_ENOUGH_CORE;
            break;
        }
        const unsigned id=(*files)++;
        print_name(id,info.fname,info.fsize);
        *maps+=report_map(id,&info,geo,directory)!=INV_OK;
    }
    const FRESULT close=f_closedir(&dir);
    return rc==FR_OK ? close : rc;
}

static FRESULT list_models(enum inv_rc geo, unsigned *files, unsigned *maps)
{
    /* /t64 and /T64 address the same exFAT directory. No recursive walk. */
    static const char *const dirs[]={"","/T64","/Tensor64","/t64n1","/TinyBrain","/Haidass"};
    for (unsigned i=0;i<sizeof(dirs)/sizeof(dirs[0]);++i) {
        unsigned first=*files;
        bool present=false;
        FRESULT rc=list_dir(geo,files,maps,dirs[i],&present);
        debugf("T64INV,DIR,id=%u,present=%u,first=%u,count=%u,rc=%u\n",
               i,(unsigned)present,first,*files-first,(unsigned)rc);
        if (rc!=FR_OK)
            return rc;
    }
    return FR_OK;
}

static enum inv_rc geometry(void)
{
    /* SC64 addresses 512-byte sectors via an unsigned 32-bit register. */
    if (fs.volbase>UINT32_MAX || fs.database>UINT32_MAX ||
        fs.fatbase>UINT32_MAX || fs.bitbase>UINT32_MAX || fs.n_fatent<2 ||
        fs.dirbase>UINT32_MAX)
        return INV_GEOMETRY;
    scan.read=sectors_read;
    scan.v=(struct inv_volume){
        .type=fs.fs_type,.vol=(uint32_t)fs.volbase,.heap=(uint32_t)fs.database,
        .fat=(uint32_t)fs.fatbase,.bitmap=(uint32_t)fs.bitbase,.spc=fs.csize,
        .clusters=fs.n_fatent-2,.root=(uint32_t)fs.dirbase,
    };
    const enum inv_rc rc=inv_geometry(&scan);
    return rc==INV_READ && limited ? INV_LIMIT : rc;
}

int main(void)
{
    t64_crash_recovery_install();
    const bool usb=debug_init_usblog();
    t64_status_init(ROM,T64_BUILD_SHA);
    t64_status_update(&(t64_status_data){.phase="VERIFY",.reason="READ ONLY"});
    wait_ms(2000);

    debugf("T64INV,BEGIN,build=%s,target=%u\n",T64_BUILD_SHA,(unsigned)INV_TARGET);
    FRESULT mount=FR_NOT_READY, list=FR_NOT_READY;
    enum inv_rc geo=INV_READ, free_rc=INV_READ;
    struct inv_free space={0};
    unsigned files=0,maps=0;
    if (usb) {
        unlock_sc();
        available=io_read(SC_ID)==UINT32_C(0x53437632);
        if (available) {
            deadline=get_ticks_ms()+SCAN_TIMEOUT_MS;
            mount=f_mount(&fs,"",1);
        }
    }
    if (mount==FR_OK)
        geo=geometry();
    debugf("T64INV,FS,rc=%u,type=%u,spc=%u,sector=512,clusters=%u,vol=%llu,heap=%llu\n",
           mount,fs.fs_type,fs.csize,fs.n_fatent>=2 ? (unsigned)(fs.n_fatent-2) : 0,
           (unsigned long long)fs.volbase,(unsigned long long)fs.database);

    if (mount==FR_OK)
        list=list_models(geo,&files,&maps);
    free_rc=geo;
    if (geo==INV_OK) {
        free_rc=inv_free_space(&scan,&space);
        if (free_rc==INV_READ && limited)
            free_rc=INV_LIMIT;
    }
    FRESULT unmount=f_mount(NULL,"",0);
    /* Even an INIT that failed may have acquired SD ownership. DEINIT is
       attempted once in either case, then leave registers open for USB. */
    const unsigned release=attempted ? (sc_command('i',0,0) ? 0 : 1) : 2;
    ready=false;
    debugf("T64INV,FREE,rc=%u,free=%u,max=%u,lba=%u,need=%u,fits=%u\n",
           free_rc,(unsigned)space.free,(unsigned)space.max,(unsigned)space.lba,(unsigned)space.need,
           free_rc==INV_OK && space.max>=space.need);

    const bool ok=mount==FR_OK && list==FR_OK && maps==0 && free_rc==INV_OK &&
        unmount==FR_OK && release==0 && denied==0;
    debugf("T64INV,END,list=%u,files=%u,maps=%u,free_rc=%u,unmount=%u,release=%u,denied=%u,ok=%u\n",
           list,files,maps,free_rc,unmount,release,denied,ok);
    t64_status_update(&(t64_status_data){.phase=ok ? "DONE" : "FAILED",
                      .reason=ok ? "READ ONLY" : "INVENTORY",.verification=ok ? "ok" : "fail"});
    t64_status_idle(NULL,ROM,T64_BUILD_SHA,ok ? "READ ONLY OK" : "INVENTORY FAILED");
    for (;;) {
        sc64aux_poll();
        const uint64_t now=get_ticks_ms();
        if (now>=next_status) {
            next_status=now+1000;
            t64_status_idle(NULL,ROM,T64_BUILD_SHA,ok ? "READ ONLY OK" : "INVENTORY FAILED");
        }
        wait_ms(10);
    }
}
