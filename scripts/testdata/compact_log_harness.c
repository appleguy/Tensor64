/* Host round-trip harness for t64_rec.h: every RT() line is printed as the compact record and as plain printf text. */
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include "t64_rec.h"

void t64_hwtelemetry_logf(const char *fmt, ...) { va_list ap; va_start(ap, fmt); printf("L:"); vprintf(fmt, ap); va_end(ap); }
void t64_hwtelemetry_rec(uint32_t id, const t64_rec_arg *a)
{
    char buf[4096];
    unsigned n = t64_rec_write(buf, buf + sizeof buf, id, a);
    if (!n) { printf("OVERFLOW\n"); return; }
    fwrite(buf, 1, n, stdout);
}
#define RT(fmt, ...) do { T64_LOG(fmt, ##__VA_ARGS__); printf("P:" fmt, ##__VA_ARGS__); } while (0)

int main(void)
{
    unsigned u = 4000000000u; int neg = -7; unsigned long long big = 0x123456789abcdef0ull; unsigned long ul = 123456ul;
    double d = 12.3456789; float f = 1.5f; const char *name = "p5_sd8_hold_steady"; const char *empty = "";
    RT("T64BENCH,NOARG,fixed=1\n");
    RT("T64BENCH,ONE_U,v=%u\n", 0u);
    RT("T64BENCH,MANY,a=%u,b=%d,c=%08x,d=%llu,e=%lu,f=%s,g=%.3f,h=%s,i=%d:%d:%d\n", u, neg, 0xdeadbeefu, big, ul, name, d, empty, 1, -2, 3);
    RT("T64BENCH,MIX2,x=%5u|%-5d|%+d|%#x|%.2f|%6.1f\n", 42u, 9, 5, 255u, f, d);
    RT("T64BENCH,PERCENT,pct=100%%,v=%u\n", 1u);
    RT("T64BENCH,I64,v=%lld,w=%llx\n", (long long)-5, big);
    RT("ERRORLIKE,x=%u\n", 5u);
    RT("ERROR,PLAIN,step=%s\n", name);
    RT("STATUS,PLAIN,passed\n");
    RT("T64BENCH,LONG,%s,%s,%u\n", name, name, 7u);
    return 0;
}
