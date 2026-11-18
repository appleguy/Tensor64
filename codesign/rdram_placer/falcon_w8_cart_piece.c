/* Offline decoder-only cart reader fixture. No ROM target links this file. */
#include "falcon_w8_cart_piece.h"
#include <string.h>

#define POOL (8u + 4u * (FW8_VOCAB + 1u))
#define ROM_START 0x10000000u
#define ROM_END   0x13fe0000u
#define USB_START 0x13800000u
#define USB_END   0x13900000u

static uint32_t be32(const uint8_t *b)
{
    return (uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3];
}

static uint32_t ceil16(uint32_t bytes)
{
    return (bytes + 15u) & ~15u;
}

bool fw8_cart_init(fw8_cart *c, fw8_cart_read read, void *opaque, uint32_t base, uint32_t bytes)
{
    if (!c) return false;
    *c = (fw8_cart){0};
    const uint64_t end = (uint64_t)base + bytes;
    if (!read || (base & 15u) || (bytes & 15u) || bytes < POOL ||
        base < ROM_START || end > ROM_END || (base < USB_END && end > USB_START)) return false;
    _Alignas(16) uint8_t header[16];
    if (!read(opaque, base, header, sizeof(header)) ||
        be32(header) != FW8_VOCAB || be32(header + 8) != 0) return false;
    const uint32_t pool = be32(header + 4);
    if (pool > bytes - POOL || ceil16(POOL + pool) != bytes) return false;
    *c = (fw8_cart){read, opaque, base, POOL + pool, bytes};
    return true;
}

bool fw8_cart_piece(const fw8_cart *c, uint32_t id, uint8_t *dst, uint32_t cap, uint32_t *size)
{
    if (!size) return false;
    *size = 0;
    if (!c || !c->read || id >= FW8_VOCAB || cap > FW8_PIECE_MAX || (!dst && cap)) return false;
    _Alignas(16) uint8_t tmp[FW8_PIECE_MAX + 16];
    const uint32_t off = 8u + 4u * id;
    const uint32_t start = off & ~15u, skip = off - start;
    if (!c->read(c->opaque, c->base + start, tmp, ceil16(skip + 8u))) return false;
    const uint32_t a = be32(tmp + skip), b = be32(tmp + skip + 4u);
    if (a > b || b > c->logical - POOL || b - a > FW8_PIECE_MAX) return false;

    // Compatibility mode mirrors retained guest behavior: long pieces are
    // suppressed when the caller supplies its 48-byte display buffer.
    const uint32_t n = b - a;
    if (n == 0 || n > cap) return true;
    const uint32_t piece = POOL + a, piece_start = piece & ~15u, piece_skip = piece - piece_start;
    const uint32_t len = ceil16(piece_skip + n);
    if (piece_start + len > c->extent || !c->read(c->opaque, c->base + piece_start, tmp, len))
        return false;
    memcpy(dst, tmp + piece_skip, n);
    *size = n;
    return true;
}
