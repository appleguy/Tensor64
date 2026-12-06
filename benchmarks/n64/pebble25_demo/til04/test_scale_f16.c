/* Host unit test for scale_f16.h.
 *
 * Part A: for all 65536 half values, expand with f16_to_f32_bits and compare
 *         the bit pattern against the read-only reference pb_half_from_be
 *         (pebble_internal.h:30-56), copied here verbatim as the oracle.
 * Part B: if two pack paths are given (TIL03, TIL04), parse both containers
 *         and prove that every TIL04 FP16 scale expands to the bit-identical
 *         FP32 word the TIL03 pack held, and that code bytes are untouched.
 *
 * Evidence class: HOST. No console, no SC64.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "scale_f16.h"

/* ---- oracle: copy of pb_half_from_be from pebble_internal.h:30-56 ---- */
static float ref_half_from_be(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    union { uint32_t u; float f; } v;
    if (exp == 0u) {
        if (mant == 0u) {
            v.u = sign << 31;
            return v.f;
        }
        exp = 127u - 15u + 1u;
        while ((mant & 0x400u) == 0u) {
            mant <<= 1;
            exp -= 1u;
        }
        mant &= 0x3FFu;
        v.u = (sign << 31) | (exp << 23) | (mant << 13);
        return v.f;
    }
    if (exp == 31u) {
        v.u = (sign << 31) | 0x7F800000u | (mant << 13);
        return v.f;
    }
    v.u = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    return v.f;
}

static uint32_t rd_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static uint16_t rd_be16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint8_t *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc((size_t)n);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) {
        fclose(f); free(b); return NULL;
    }
    fclose(f);
    *len = (size_t)n;
    return b;
}

int main(int argc, char **argv)
{
    /* ---- Part A: all 65536 halves ---- */
    uint32_t bad = 0;
    for (uint32_t h = 0; h < 65536u; h++) {
        uint32_t mine = f16_to_f32_bits((uint16_t)h);
        float ref = ref_half_from_be((uint16_t)h);
        uint32_t refbits;
        memcpy(&refbits, &ref, 4);
        if (mine != refbits) {
            if (bad < 8)
                fprintf(stderr, "half 0x%04x: mine=0x%08x ref=0x%08x\n",
                        h, mine, refbits);
            bad++;
        }
    }
    printf("partA halves=65536 mismatches=%u %s\n", bad,
           bad == 0 ? "OK" : "FAIL");

    /* ---- Part B: actual pack values ---- */
    if (argc >= 3) {
        size_t la = 0, lb = 0;
        uint8_t *a = read_file(argv[1], &la);
        uint8_t *b = read_file(argv[2], &lb);
        if (!a || !b) { fprintf(stderr, "read failed\n"); return 2; }
        if (memcmp(a, "T64PBL01", 8) != 0 || memcmp(b, "T64PBL01", 8) != 0) {
            fprintf(stderr, "not a T64PBL01 pack\n"); return 2;
        }
        uint32_t count = rd_be32(a + 52);
        uint32_t table_off = rd_be32(a + 56);
        uint32_t data_off = rd_be32(a + 60);
        uint32_t flags_a = rd_be32(a + 68);
        uint32_t count_b = rd_be32(b + 52);
        uint32_t table_off_b = rd_be32(b + 56);
        uint32_t data_off_b = rd_be32(b + 60);
        uint32_t flags_b = rd_be32(b + 68);
        if (count != count_b) { fprintf(stderr, "count differs\n"); return 2; }
        if ((flags_a & 8u) == 0u || (flags_b & 16u) == 0u) {
            fprintf(stderr, "flags: til03=0x%x til04=0x%x (need bit3/bit4)\n",
                    flags_a, flags_b);
            return 2;
        }
        uint64_t records = 0, words = 0, code_bad = 0, scale_bad = 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t oa = table_off + i * 84u;
            uint32_t ob = table_off_b + i * 84u;
            uint32_t kind_a = rd_be32(a + oa + 40u + 3u * 4u);
            uint32_t kind_b = rd_be32(b + ob + 40u + 3u * 4u);
            if (kind_a != 0u) {
                /* f32 tensor: bytes must be identical */
                uint32_t fa = rd_be32(a + oa + 40u + 8u * 4u);
                uint32_t fb = rd_be32(b + ob + 40u + 8u * 4u);
                uint32_t za = rd_be32(a + oa + 40u + 9u * 4u);
                uint32_t zb = rd_be32(b + ob + 40u + 9u * 4u);
                if (za != zb || memcmp(a + data_off + fa, b + data_off_b + fb, za) != 0) {
                    fprintf(stderr, "f32 tensor %u differs\n", i);
                    scale_bad++;
                }
                continue;
            }
            uint32_t rows = rd_be32(a + oa + 40u);
            uint32_t pad = rd_be32(a + oa + 40u + 2u * 4u);
            uint32_t coa = rd_be32(a + oa + 40u + 4u * 4u);
            uint32_t cob = rd_be32(b + ob + 40u + 4u * 4u);
            uint32_t groups = pad / 64u;
            uint32_t nblocks = (rows + 7u) / 8u;
            uint64_t nb = (uint64_t)groups * nblocks;
            for (uint64_t r = 0; r < nb; r++) {
                const uint8_t *ra = a + data_off + coa + r * 416u;
                const uint8_t *rb = b + data_off_b + cob + r * 400u;
                if (memcmp(ra, rb, 384u) != 0) code_bad++;
                for (uint32_t lane = 0; lane < 8u; lane++) {
                    uint32_t want = rd_be32(ra + 384u + 4u * lane);
                    uint16_t h = rd_be16(rb + 384u + 2u * lane);
                    uint32_t got = f16_to_f32_bits(h);
                    if (got != want) scale_bad++;
                    words++;
                }
                records++;
            }
        }
        printf("partB til03=%s til04=%s records=%llu scale_words=%llu "
               "code_mismatch=%llu scale_mismatch=%llu %s\n",
               argv[1], argv[2],
               (unsigned long long)records, (unsigned long long)words,
               (unsigned long long)code_bad, (unsigned long long)scale_bad,
               (code_bad == 0 && scale_bad == 0) ? "OK" : "FAIL");
        free(a); free(b);
        if (code_bad || scale_bad) return 1;
    }

    return bad != 0 ? 1 : 0;
}