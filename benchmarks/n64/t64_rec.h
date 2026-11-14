/* Compact numeric console records for the production (X5V6_PROD) sustained ROM (b-7bk.5.10).
 *
 * T64_LOG(fmt, args...) keeps the call-site shape of a printf-style log line. In a production build the format
 * string literal is never emitted: it is folded at compile time into a 16-bit id (hash of its first 32 characters)
 * and each argument is sent as a hex field. The host decoder (scripts/t64_compact_log.py) rebuilds the original line
 * from the same literal, found in the staged source, so the decoded payload is the text the debug build emits.
 * Lines that start with 'E' (ERROR) or 'S' (STATUS) stay plain text: the telemetry logger echoes them to USB.
 *
 * Record: R,<id:4 hex>[,<arg>]...\n   integers: minimal lowercase hex of the zero-extended value (32-bit for int-sized
 * types, 64-bit for long long, raw IEEE bits for float/double); strings: hex of their bytes (empty string = empty field).
 * The macros below are generated (T64_H1..T64_H32 hash chain, T64_MAP to 32 arguments). */
#ifndef T64_REC_H
#define T64_REC_H
#include <stdint.h>
#include <string.h>

#define T64_REC_UINT 0
#define T64_REC_STR 1
#define T64_REC_END 255
typedef struct { uint8_t kind; uint64_t v; const char *s; } t64_rec_arg;

static inline t64_rec_arg t64_rec_u32(unsigned v) { t64_rec_arg a = { T64_REC_UINT, (uint64_t)(uint32_t)v, 0 }; return a; }
static inline t64_rec_arg t64_rec_u64(unsigned long long v) { t64_rec_arg a = { T64_REC_UINT, (uint64_t)v, 0 }; return a; }
static inline t64_rec_arg t64_rec_dbl(double d) { t64_rec_arg a = { T64_REC_UINT, 0, 0 }; memcpy(&a.v, &d, sizeof d); return a; }
static inline t64_rec_arg t64_rec_str(const char *s) { t64_rec_arg a = { T64_REC_STR, 0, s ? s : "" }; return a; }

void t64_hwtelemetry_rec(uint32_t id, const t64_rec_arg *args); /* hardware_telemetry.c, X5V6_PROD only */

/* Serialize one record into [p, end); returns its length, or 0 if it does not fit. */
static inline unsigned t64_rec_write(char *p, char *end, uint32_t id, const t64_rec_arg *a)
{
    static const char hex[] = "0123456789abcdef";
    char *base = p;
    if (p + 7 > end) return 0;
    *p++ = 'R'; *p++ = ',';
    for (int i = 12; i >= 0; i -= 4) *p++ = hex[(id >> i) & 15u];
    for (; a->kind != T64_REC_END; a++) {
        if (p + 1 > end) return 0;
        *p++ = ',';
        if (a->kind == T64_REC_STR) {
            for (const char *s = a->s; *s; s++) {
                if (p + 2 > end) return 0;
                *p++ = hex[((uint8_t)*s) >> 4]; *p++ = hex[((uint8_t)*s) & 15u];
            }
        } else {
            uint64_t v = a->v;
            int nib = 1;
            for (uint64_t t = v >> 4; t; t >>= 4) nib++;
            if (p + nib > end) return 0;
            for (int i = nib - 1; i >= 0; i--) *p++ = hex[(v >> (4 * i)) & 15u];
        }
    }
    if (p + 1 > end) return 0;
    *p++ = '\n';
    return (unsigned)(p - base);
}

#define T64_A(x) _Generic((x), char *: t64_rec_str, const char *: t64_rec_str, float: t64_rec_dbl, double: t64_rec_dbl, \
    long long: t64_rec_u64, unsigned long long: t64_rec_u64, default: t64_rec_u32)(x),

/* id = fold16(djb2-xor over the first 32 chars of the literal, NUL padded) */
#define T64_PAD(fmt) (fmt "\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0")
#define T64_H0(s) 5381u
#define T64_H1(s) ((uint32_t)(T64_H0(s) * 33u) ^ (uint32_t)(unsigned char)(s)[0])
#define T64_H2(s) ((uint32_t)(T64_H1(s) * 33u) ^ (uint32_t)(unsigned char)(s)[1])
#define T64_H3(s) ((uint32_t)(T64_H2(s) * 33u) ^ (uint32_t)(unsigned char)(s)[2])
#define T64_H4(s) ((uint32_t)(T64_H3(s) * 33u) ^ (uint32_t)(unsigned char)(s)[3])
#define T64_H5(s) ((uint32_t)(T64_H4(s) * 33u) ^ (uint32_t)(unsigned char)(s)[4])
#define T64_H6(s) ((uint32_t)(T64_H5(s) * 33u) ^ (uint32_t)(unsigned char)(s)[5])
#define T64_H7(s) ((uint32_t)(T64_H6(s) * 33u) ^ (uint32_t)(unsigned char)(s)[6])
#define T64_H8(s) ((uint32_t)(T64_H7(s) * 33u) ^ (uint32_t)(unsigned char)(s)[7])
#define T64_H9(s) ((uint32_t)(T64_H8(s) * 33u) ^ (uint32_t)(unsigned char)(s)[8])
#define T64_H10(s) ((uint32_t)(T64_H9(s) * 33u) ^ (uint32_t)(unsigned char)(s)[9])
#define T64_H11(s) ((uint32_t)(T64_H10(s) * 33u) ^ (uint32_t)(unsigned char)(s)[10])
#define T64_H12(s) ((uint32_t)(T64_H11(s) * 33u) ^ (uint32_t)(unsigned char)(s)[11])
#define T64_H13(s) ((uint32_t)(T64_H12(s) * 33u) ^ (uint32_t)(unsigned char)(s)[12])
#define T64_H14(s) ((uint32_t)(T64_H13(s) * 33u) ^ (uint32_t)(unsigned char)(s)[13])
#define T64_H15(s) ((uint32_t)(T64_H14(s) * 33u) ^ (uint32_t)(unsigned char)(s)[14])
#define T64_H16(s) ((uint32_t)(T64_H15(s) * 33u) ^ (uint32_t)(unsigned char)(s)[15])
#define T64_H17(s) ((uint32_t)(T64_H16(s) * 33u) ^ (uint32_t)(unsigned char)(s)[16])
#define T64_H18(s) ((uint32_t)(T64_H17(s) * 33u) ^ (uint32_t)(unsigned char)(s)[17])
#define T64_H19(s) ((uint32_t)(T64_H18(s) * 33u) ^ (uint32_t)(unsigned char)(s)[18])
#define T64_H20(s) ((uint32_t)(T64_H19(s) * 33u) ^ (uint32_t)(unsigned char)(s)[19])
#define T64_H21(s) ((uint32_t)(T64_H20(s) * 33u) ^ (uint32_t)(unsigned char)(s)[20])
#define T64_H22(s) ((uint32_t)(T64_H21(s) * 33u) ^ (uint32_t)(unsigned char)(s)[21])
#define T64_H23(s) ((uint32_t)(T64_H22(s) * 33u) ^ (uint32_t)(unsigned char)(s)[22])
#define T64_H24(s) ((uint32_t)(T64_H23(s) * 33u) ^ (uint32_t)(unsigned char)(s)[23])
#define T64_H25(s) ((uint32_t)(T64_H24(s) * 33u) ^ (uint32_t)(unsigned char)(s)[24])
#define T64_H26(s) ((uint32_t)(T64_H25(s) * 33u) ^ (uint32_t)(unsigned char)(s)[25])
#define T64_H27(s) ((uint32_t)(T64_H26(s) * 33u) ^ (uint32_t)(unsigned char)(s)[26])
#define T64_H28(s) ((uint32_t)(T64_H27(s) * 33u) ^ (uint32_t)(unsigned char)(s)[27])
#define T64_H29(s) ((uint32_t)(T64_H28(s) * 33u) ^ (uint32_t)(unsigned char)(s)[28])
#define T64_H30(s) ((uint32_t)(T64_H29(s) * 33u) ^ (uint32_t)(unsigned char)(s)[29])
#define T64_H31(s) ((uint32_t)(T64_H30(s) * 33u) ^ (uint32_t)(unsigned char)(s)[30])
#define T64_H32(s) ((uint32_t)(T64_H31(s) * 33u) ^ (uint32_t)(unsigned char)(s)[31])
#define T64_ID(fmt) ((uint32_t)((T64_H32(T64_PAD(fmt)) ^ (T64_H32(T64_PAD(fmt)) >> 16)) & 0xFFFFu))
#define T64_PLAIN(fmt) ((fmt)[0] == 'E' || (fmt)[0] == 'S')
#define T64_MAP_0(f)
#define T64_MAP_1(f,a) f(a)
#define T64_MAP_2(f,a1,a2) f(a1) T64_MAP_1(f,a2)
#define T64_MAP_3(f,a1,a2,a3) f(a1) T64_MAP_2(f,a2,a3)
#define T64_MAP_4(f,a1,a2,a3,a4) f(a1) T64_MAP_3(f,a2,a3,a4)
#define T64_MAP_5(f,a1,a2,a3,a4,a5) f(a1) T64_MAP_4(f,a2,a3,a4,a5)
#define T64_MAP_6(f,a1,a2,a3,a4,a5,a6) f(a1) T64_MAP_5(f,a2,a3,a4,a5,a6)
#define T64_MAP_7(f,a1,a2,a3,a4,a5,a6,a7) f(a1) T64_MAP_6(f,a2,a3,a4,a5,a6,a7)
#define T64_MAP_8(f,a1,a2,a3,a4,a5,a6,a7,a8) f(a1) T64_MAP_7(f,a2,a3,a4,a5,a6,a7,a8)
#define T64_MAP_9(f,a1,a2,a3,a4,a5,a6,a7,a8,a9) f(a1) T64_MAP_8(f,a2,a3,a4,a5,a6,a7,a8,a9)
#define T64_MAP_10(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10) f(a1) T64_MAP_9(f,a2,a3,a4,a5,a6,a7,a8,a9,a10)
#define T64_MAP_11(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11) f(a1) T64_MAP_10(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11)
#define T64_MAP_12(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12) f(a1) T64_MAP_11(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12)
#define T64_MAP_13(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13) f(a1) T64_MAP_12(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13)
#define T64_MAP_14(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14) f(a1) T64_MAP_13(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14)
#define T64_MAP_15(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) f(a1) T64_MAP_14(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15)
#define T64_MAP_16(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16) f(a1) T64_MAP_15(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16)
#define T64_MAP_17(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17) f(a1) T64_MAP_16(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17)
#define T64_MAP_18(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18) f(a1) T64_MAP_17(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18)
#define T64_MAP_19(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19) f(a1) T64_MAP_18(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19)
#define T64_MAP_20(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20) f(a1) T64_MAP_19(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20)
#define T64_MAP_21(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21) f(a1) T64_MAP_20(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21)
#define T64_MAP_22(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22) f(a1) T64_MAP_21(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22)
#define T64_MAP_23(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23) f(a1) T64_MAP_22(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23)
#define T64_MAP_24(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24) f(a1) T64_MAP_23(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24)
#define T64_MAP_25(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25) f(a1) T64_MAP_24(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25)
#define T64_MAP_26(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26) f(a1) T64_MAP_25(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26)
#define T64_MAP_27(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27) f(a1) T64_MAP_26(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27)
#define T64_MAP_28(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28) f(a1) T64_MAP_27(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28)
#define T64_MAP_29(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29) f(a1) T64_MAP_28(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29)
#define T64_MAP_30(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30) f(a1) T64_MAP_29(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30)
#define T64_MAP_31(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31) f(a1) T64_MAP_30(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31)
#define T64_MAP_32(f,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32) f(a1) T64_MAP_31(f,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24,a25,a26,a27,a28,a29,a30,a31,a32)
#define T64_NARGS_(_0,_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12,_13,_14,_15,_16,_17,_18,_19,_20,_21,_22,_23,_24,_25,_26,_27,_28,_29,_30,_31,_32,n,...) n
#define T64_NARGS(...) T64_NARGS_(0, ##__VA_ARGS__, 32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0)
#define T64_CAT_(a,b) a##b
#define T64_CAT(a,b) T64_CAT_(a,b)
#define T64_MAPALL(f, ...) T64_CAT(T64_MAP_, T64_NARGS(__VA_ARGS__))(f, ##__VA_ARGS__)
#define T64_REC(fmt, ...) t64_hwtelemetry_rec(T64_ID(fmt), (const t64_rec_arg[]){ T64_MAPALL(T64_A, ##__VA_ARGS__) { T64_REC_END, 0, 0 } })
/* Production log: compact record, except ERROR/STATUS lines which keep their plain text (USB echo). The untaken branch
 * is constant-folded away at -O1 and above, taking its format literal with it. */
#define T64_LOG(fmt, ...) do { if (T64_PLAIN(fmt)) t64_hwtelemetry_logf(fmt, ##__VA_ARGS__); else T64_REC(fmt, ##__VA_ARGS__); } while (0)
#endif
