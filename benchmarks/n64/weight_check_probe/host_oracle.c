/* Host oracle for the weight-check probe: runs the SAME wc_checks.h the ROM uses on payload.bin and prints
 * the check values per pack and the injection detection matrix, for comparison with the Python references. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wc_checks.h"

static void checks(const uint8_t *b, uint32_t *crc, uint64_t fl[2], uint16_t sig[8]) {
    *crc = wc_crc32(b, WC_PACK_BYTES); wc_fl64(b, WC_PACK_BYTES, fl); wc_sig16(b, WC_PACK_BYTES, sig);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    uint8_t *buf = malloc(WC_PACK_BYTES), *tmp = malloc(WC_PACK_BYTES);
    wc_crc_init();
    for (unsigned p = 0; p < WC_PACKS; ++p) {
        uint32_t crc; uint64_t fl[2]; uint16_t sig[8];
        if (fread(buf, 1, WC_PACK_BYTES, f) != WC_PACK_BYTES) return 3;
        checks(buf, &crc, fl, sig);
        printf("PACK %u crc32=%08x s1=%016llx s2=%016llx sig=", p, crc, (unsigned long long)fl[0], (unsigned long long)fl[1]);
        for (int i = 0; i < 8; ++i) printf("%04x%s", sig[i], i < 7 ? "," : "\n");
        if (p < 3) {
            for (int mode = 1; mode <= 3; ++mode) {
                uint32_t c2; uint64_t f2[2]; uint16_t s2[8];
                memcpy(tmp, buf, WC_PACK_BYTES);
                wc_inject(tmp, mode, p);
                checks(tmp, &c2, f2, s2);
                printf("INJ pack=%u mode=%d crc32=%u fl64=%u sig16=%u\n", p, mode, c2 != crc,
                       f2[0] != fl[0] || f2[1] != fl[1], memcmp(s2, sig, sizeof sig) != 0);
            }
        }
    }
    return 0;
}
