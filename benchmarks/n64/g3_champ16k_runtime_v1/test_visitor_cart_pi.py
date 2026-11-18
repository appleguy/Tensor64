"""Check PI bounce, bank splitting, and reserved-window rejection on the host."""
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
HEADER = '''#include <stddef.h>
#include <stdint.h>
void dma_read(void *, unsigned long, unsigned long);
void data_cache_hit_invalidate(void *, unsigned long);
uint32_t dfs_rom_addr(const char *);
int dfs_rom_size(const char *);
int debugf(const char *, ...);
unsigned fake_tick(void);
#define TICKS_READ() fake_tick()
#define TICKS_PER_SECOND 46875000u
'''
HARNESS = r'''
#include <assert.h>
#include <stdint.h>
#include "visitor_cart_pi.c"
static unsigned calls;
unsigned fake_tick(void) { static unsigned t; return ++t; }
int debugf(const char *fmt, ...) { (void)fmt; return 0; }
void data_cache_hit_invalidate(void *p, unsigned long n) { (void)p; (void)n; }
void dma_read(void *p, unsigned long a, unsigned long n) {
    assert(((uintptr_t)p & 63)==0 && !(a&1) && !(n&1));
    assert((a&0xffff)+n<=0x10000 && n<=512);
    assert(a>=CART_BASE && a+n<=CART_END && !(a<USB_END && a+n>USB_BEGIN));
    for (unsigned i=0;i<n;i++) ((uint8_t *)p)[i]=(uint8_t)(a+i);
    calls++;
}
uint32_t dfs_rom_addr(const char *name) { (void)name; return 0; }
int dfs_rom_size(const char *name) { (void)name; return 0; }
int main(void) {
    uint8_t got[1001];
    asset_base=0x1000fff0u; asset_size=2000;
    assert(cart_read(0,13,got,sizeof got));
    for (unsigned i=0;i<sizeof got;i++) assert(got[i]==(uint8_t)(asset_base+13+i));
    assert(calls>=3);
    assert(!cart_read(0,asset_size,got,1));
    asset_base=USB_BEGIN-10; asset_size=30;
    assert(!cart_read(0,8,got,4));
    asset_base=CART_END-10; asset_size=20;
    assert(!cart_read(0,8,got,4));
    return 0;
}
'''


def main():
    with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as tmp:
        tmp = Path(tmp)
        (tmp/'libdragon.h').write_text(HEADER)
        (tmp/'test.c').write_text(HARNESS)
        for flags in ([], ['-DVISITOR_CART_TRACE=1'], ['-DVISITOR_LFM3=1'],
                      ['-DVISITOR_LFM3=1', '-DVISITOR_CART_TRACE=1']):
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror',*flags,f'-I{tmp}',f'-I{HERE}',
                            str(tmp/'test.c'),str(HERE/'visitor_cart_reader.c'),
                            str(HERE/'visitor_cart_encode.c'),'-o',str(tmp/'test')],check=True)
            subprocess.run([str(tmp/'test')],check=True)
    print('visitor PI bounce/window test PASS')


if __name__=='__main__': main()
