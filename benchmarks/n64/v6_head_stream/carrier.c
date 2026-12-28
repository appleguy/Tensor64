/* Host-only stream, compiled after the pinned V6C core. */
#include "plan.h"

static void zeros(unsigned n)
{
    static const uint8_t zero[4096];
    while (n) {
        unsigned len = n < sizeof zero ? n : sizeof zero;
        fwrite(zero,1,len,stdout);
        n -= len;
    }
}

static int write_carrier(void)
{
    unsigned cursor = ASSET;
    for (unsigned k = 0; k < 3; ++k) {
        char arm = "abt"[k];
        shape p = {"stream",rows(arm),3,1,true};
        for (unsigned b = 0; b < bands(arm); ++b) {
            unsigned off = source(arm,b);
            if (off < cursor)
                return 1;
            zeros(off-cursor);
            fixture_base = arm == 't' ? 31928 : b*p.rows;
            make_fixture(p);
            repack(p);
            for (unsigned i = 0; i < tile_count(p); ++i) {
                fwrite(packed.q6[i].bytes,1,Q6_DMA,stdout);
                for (unsigned l = 0; l < LANES; ++l) {
                    unsigned h = packed.q6[i].halves[Q6_DMA/2+l];
                    fputc(h>>8,stdout);
                    fputc(h&255,stdout);
                }
            }
            cursor = off + p.rows*ROW_BYTES;
        }
    }
    return cursor != ROM_END || ferror(stdout);
}

static int plan_test(void)
{
    const unsigned expected_commands[] = {28,16,1};
    for (unsigned k = 0; k < 3; ++k) {
        char arm = "abt"[k];
        unsigned commands = 0, issued = 0;
        for (unsigned b = 0; b < bands(arm); ++b) {
            unsigned bytes = rows(arm)*ROW_BYTES;
            unsigned src = source(arm,b), dst = target(arm,b);
            for (unsigned off = 0; off < bytes;) {
                unsigned n = fragment(src+off,bytes-off);
                if (!legal(src+off,dst+off,n))
                    return 1;
                ++commands;
                issued += n;
                off += n;
            }
        }
        if (commands != expected_commands[k] || issued != bands(arm)*rows(arm)*ROW_BYTES)
            return 1;
        fprintf(stderr,"V6H,HOST,arm=%c,commands=%u,bytes=%u\n",arm,commands,issued);
    }
    if (legal(SOURCE_A,TARGET,80640) || legal(SOURCE_B+65520,TARGET,65536+8))
        return 1;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return write_carrier();
    return plan_test() || core_main();
}
