#include "vocab.h"

#include <string.h>

enum { BLOCK_BYTES = 4096, MAX_PIECE_BYTES = 18, INDEX_STRIDE = 32 };
/* Each GGUF piece has an 8-byte length prefix. Cache one absolute start
 * per group, then walk at most 31 local lengths, with no extra cart I/O. */
_Static_assert(MAX_PIECE_BYTES <= UINT8_MAX, "piece length must fit a byte");
#ifndef TB_NO_VOCAB_INDEX
static uint32_t starts[(TB_VOCAB + INDEX_STRIDE - 1) / INDEX_STRIDE];
static uint8_t lengths[TB_VOCAB];
static _Alignas(16) unsigned char block[BLOCK_BYTES];
static int initialized;

int tb_vocab_init(uint32_t first_string_offset)
{
    uint32_t offset = first_string_offset;
    uint32_t cached_start = UINT32_MAX;
    size_t cached_size = 0;
    initialized = 0;
    for (unsigned token = 0; token < TB_VOCAB; ++token) {
        if (offset > TB_GGUF_BYTES - 8u)
            return -1;
        if (token % INDEX_STRIDE == 0)
            starts[token / INDEX_STRIDE] = offset;
        uint64_t length = 0;
        for (unsigned i = 0; i < 8; ++i) {
            uint32_t at = offset + i;
            uint32_t start = at & ~(uint32_t)(BLOCK_BYTES - 1);
            if (start != cached_start) {
                cached_size = TB_GGUF_BYTES - start;
                if (cached_size > sizeof(block))
                    cached_size = sizeof(block);
                if (tb_read(start, block, cached_size) != 0)
                    return -1;
                cached_start = start;
            }
            length |= (uint64_t)block[at - cached_start] << (8u * i);
        }
        if (length > MAX_PIECE_BYTES || length > TB_GGUF_BYTES - offset - 8u)
            return -1;
        lengths[token] = (uint8_t)length;
        offset += 8u + (uint32_t)length;
    }
    initialized = 1;
    return 0;
}
#else
int tb_vocab_init(uint32_t first_string_offset)
{
    (void)first_string_offset;
    return 0;
}
#endif

#ifndef TB_NO_VOCAB_INDEX
static int hex_digit(unsigned char byte)
{
    if (byte >= '0' && byte <= '9')
        return byte - '0';
    if (byte >= 'A' && byte <= 'F')
        return byte - 'A' + 10;
    return -1;
}

int tb_piece(int token, char *out, int capacity)
{
    if (!initialized || (unsigned)token >= TB_VOCAB || !out || capacity < 1)
        return -1;
    unsigned char raw[MAX_PIECE_BYTES];
    const int group = token / INDEX_STRIDE;
    uint32_t offset = starts[group] + 8u * (1u + token % INDEX_STRIDE);
    for (int i = group * INDEX_STRIDE; i < token; ++i)
        offset += lengths[i];
    size_t length = lengths[token];
    if (length && tb_read(offset, raw, length) != 0)
        return -1;

    if (length == 6 && memcmp(raw, "<0x", 3) == 0 && raw[5] == '>') {
        int high = hex_digit(raw[3]);
        int low = hex_digit(raw[4]);
        if (high >= 0 && low >= 0) {
            if (capacity < 2)
                return -1;
            ((unsigned char *)out)[0] = (unsigned char)(high * 16 + low);
            out[1] = '\0';
            return 1;
        }
    }

    int written = 0;
    for (size_t i = 0; i < length; ++i) {
        if (written == capacity - 1)
            return -1;
        if (length - i >= 3 && memcmp(raw + i, "\xe2\x96\x81", 3) == 0) {
            out[written++] = ' ';
            i += 2;
        } else {
            ((unsigned char *)out)[written++] = raw[i];
        }
    }
    out[written] = '\0';
    return written;
}
#endif
