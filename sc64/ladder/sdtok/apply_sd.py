#!/usr/bin/env python3
# SD-per-token wrapper for the PWD0 decoder tree copy: apply_sd.py <tree-root>
# Init SD once before the cold boot, clear SC64 cfg id1 (ROM write enable, set to 4 by SD init), then between tokens do 8 random aligned
# 512 B direct sector reads from the contiguous test file (cached start sector) and clear id1 again. execute() re-arms PWD0 per token.
import sys, pathlib, shutil
t = pathlib.Path(sys.argv[1]) / "benchmarks/n64/l1_decoder"
m = (t / "main.c").read_text()
hdr = r'''
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
static uint32_t pwd0_io_r(uint32_t a) { pwd0_idle(); uint32_t v=*(volatile uint32_t *)(uintptr_t)(0xa0000000u+a); pwd0_idle(); return v; }
static int sdt_sc64_cmd(char c,uint32_t d0,uint32_t d1) {
    pwd0_io_w(0x1fff0010u,0); pwd0_io_w(0x1fff0010u,0x5f554e4cu); pwd0_io_w(0x1fff0010u,0x4f434b5fu);
    pwd0_io_w(0x1fff0004u,d0); pwd0_io_w(0x1fff0008u,d1); pwd0_io_w(0x1fff0000u,(uint32_t)c);
    uint32_t sr; for (uint32_t n=2000000; ((sr=pwd0_io_r(0x1fff0000u))&(1u<<31)) && n; n--) {}
    return (sr>>30)&1;
}
static FIL sdt_fil; static uint32_t sdt_base, sdt_ok, sdt_tokens, sdt_reads, sdt_fail, sdt_cfg1; static double sdt_sum_us, sdt_max_us;
static uint8_t sdt_buf[512] __attribute__((aligned(16)));
static uint32_t sdt_rnd(void) { static uint32_t s=0x9e3779b9u; s^=s<<13; s^=s>>17; s^=s<<5; return s; }
static void sdt_setup(void) {
    t64_pi_set(PWD0_SLOW);
    bool ok=debug_init_sdfs("sd:/",-1);
    sdt_sc64_cmd('C',1,0);
    FRESULT fr=ok?f_open(&sdt_fil,"t64_sdtest_512m.bin",FA_READ):FR_NOT_READY;
    if (fr==FR_OK) { FATFS *fs=sdt_fil.obj.fs; sdt_base=fs->database+(sdt_fil.obj.sclust-2)*fs->csize; sdt_ok=1; }
    debugf("LDEC,SDINIT,%d,%d,%lu,%lu\n",ok,(int)fr,U(sdt_base),U(sdt_ok));
}
static void sdt_token(void) {
    if (!sdt_ok) return;
    uint32_t t0=TICKS_READ();
    for (int i=0;i<8;i++) { uint32_t sec=sdt_base+(sdt_rnd()%((512u<<20)/512u)); if (disk_read(0,(BYTE*)UncachedAddr(sdt_buf),sec,1)!=RES_OK) sdt_fail++; sdt_reads++; }
    sdt_sc64_cmd('C',1,0);
    double us=(double)(TICKS_READ()-t0)/46.875; sdt_sum_us+=us; if (us>sdt_max_us) sdt_max_us=us; sdt_tokens++;
}
static void sdt_report(void) {
    uint32_t a=0,b=0; (void)a; (void)b;
    debugf("LDEC,SDTOK,%lu,%lu,%lu,%.0f,%.0f\n",U(sdt_tokens),U(sdt_reads),U(sdt_fail),sdt_tokens?sdt_sum_us/sdt_tokens:0.0,sdt_max_us);
}
'''
k = m.index("static void pwd0_issue(void) {")
m = m[:k] + hdr + m[k:]
m = m.replace("        l1_work *w=l1_reset();\n", "        l1_work *w=l1_reset();\n        sdt_setup();\n", 1) if False else m
# init before cold boot
m = m.replace("        rsp_load(&rsp_l1w4);\n        dma_wait();\n        pi_before=t64_pi_read();\n", "        rsp_load(&rsp_l1w4);\n        dma_wait();\n        sdt_setup();\n        pi_before=t64_pi_read();\n", 1)
m = m.replace("            token_i+=ok;\n            sc64aux_poll();\n        }\n    }\n    debugf(\"LDEC,DONE", "            token_i+=ok;\n            if (ok) sdt_token();\n            sc64aux_poll();\n        }\n        sdt_report();\n    }\n    debugf(\"LDEC,DONE", 1)
assert "sdt_token();" in m and "sdt_setup();" in m
(t / "main.c").write_text(m)
(t / "fatfs").mkdir(exist_ok=True)
for f in ("ff.h","diskio.h","ffconf.h"):
    shutil.copy(sys.argv[2] + "/" + f, t / "fatfs" / f)
print("applied")
