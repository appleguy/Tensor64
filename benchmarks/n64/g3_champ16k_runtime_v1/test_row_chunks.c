#include "input_row.h"
#include <stdio.h>
#include <string.h>
int main(void) {
    unsigned crossing = 0;
    /* Exercise every possible 16-byte base residue, and every row number. */
    for (unsigned base = 0; base < 65536; base += 16) {
        for (unsigned token = 0; token < 256; ++token) {
            uint32_t source = base + token * G3_INPUT_ROW_BYTES;
            uint8_t expected[G3_INPUT_ROW_BYTES], got[G3_INPUT_ROW_BYTES];
            for (unsigned i = 0; i < sizeof expected; ++i) expected[i] = (source + i) * 37u;
            unsigned done = 0, chunks = 0;
            while (done < sizeof got) {
                unsigned n = g3_input_chunk(source, done);
                if (!n || (done & 15u) || n > sizeof got - done ||
                    ((source + done) & 65535u) + n > 65536u) return 1;
                memcpy(got + done, expected + done, n);
                done += n; ++chunks;
            }
            if (chunks > 2 || memcmp(got, expected, sizeof got)) return 2;
            crossing += chunks == 2;
        }
    }
    if (!crossing || g3_input_chunk(0, G3_INPUT_ROW_BYTES) != 0) return 3;
    printf("row DMA 64KiB splits: PASS (%u crossings)\n", crossing);
    return 0;
}
