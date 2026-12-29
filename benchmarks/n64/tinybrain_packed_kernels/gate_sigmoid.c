/* Keep the measured implementations available without modifying them. */
#ifdef TB_PK_GS_HEAD
#include "head.c"
#else
#include "swiglu.c"
#endif
#include "gate_sigmoid.h"

enum { GS_PC=0x800, GS_LUT=0x800, GS_DONE=0x5121 };
static _Alignas(16) uint32_t gs_output[512];

/* Generated and verified in run_gate_sigmoid.py. At each x store
 * round(f(x)) in 24 bits, f(x)=2^24/(1+exp(x)). The upper byte holds
 * round(2*(f(x)+f(x+h)-2*f(x+h/2))). Round once, not per input block.
 * Interval widths 1/64, 1/32, 1/8 starting at 0, 4 and 8. */
static const _Alignas(16) uint32_t gs_lut[468] = {
    0x02800000u, 0x067f0001u, 0x0a7e000bu, 0x0e7d0024u, 0x127c0055u, 0x167b00a7u, 0x1a7a0120u,
    0x1e7901c9u, 0x227802aau, 0x267703cau, 0x2a760532u, 0x2e7506e9u, 0x317408f8u, 0x35730b65u,
    0x39720e39u, 0x3d71117bu, 0x41701533u, 0x446f1969u, 0x486e1e23u, 0x4c6d2369u, 0x4f6c2944u,
    0x536b2fb8u, 0x566a36d0u, 0x5a693e90u, 0x5d684700u, 0x61675028u, 0x64665a0eu, 0x676564b9u,
    0x6b647030u, 0x6e637c79u, 0x7162899au, 0x7461979bu, 0x7760a681u, 0x7a5fb653u, 0x7d5ec717u,
    0x805dd8d3u, 0x835ceb8du, 0x865bff4au, 0x895b1410u, 0x8b5a29e5u, 0x8e5940cfu, 0x915858d2u,
    0x935771f3u, 0x96568c39u, 0x9855a7a7u, 0x9a54c443u, 0x9d53e212u, 0x9f530117u, 0xa1522158u,
    0xa35142d9u, 0xa550659eu, 0xa74f89abu, 0xa94eaf04u, 0xab4dd5adu, 0xad4cfdaau, 0xae4c26fdu,
    0xb04b51acu, 0xb14a7db9u, 0xb349ab27u, 0xb448d9f9u, 0xb6480a33u, 0xb7473bd6u, 0xb8466ee7u,
    0xba45a367u, 0xbb44d958u, 0xbc4410beu, 0xbd43499au, 0xbe4283efu, 0xbf41bfbeu, 0xbf40fd09u,
    0xc0403bd2u, 0xc13f7c1bu, 0xc23ebde4u, 0xc23e0130u, 0xc33d4600u, 0xc33c8c54u, 0xc43bd42eu,
    0xc43b1d8fu, 0xc43a6877u, 0xc539b4e7u, 0xc53902e0u, 0xc5385263u, 0xc537a36fu, 0xc536f604u,
    0xc5364a24u, 0xc5359fceu, 0xc534f702u, 0xc5344fc0u, 0xc533aa08u, 0xc43305d9u, 0xc4326334u,
    0xc431c217u, 0xc4312282u, 0xc3308474u, 0xc32fe7edu, 0xc22f4cecu, 0xc22eb370u, 0xc12e1b78u,
    0xc12d8503u, 0xc02cf010u, 0xbf2c5c9eu, 0xbf2bcaabu, 0xbe2b3a36u, 0xbd2aab3du, 0xbc2a1dc0u,
    0xbc2991bdu, 0xbb290732u, 0xba287e1du, 0xb927f67eu, 0xb8277051u, 0xb726eb96u, 0xb626684au,
    0xb525e66cu, 0xb42565f9u, 0xb324e6f0u, 0xb224694fu, 0xb123ed14u, 0xb023723bu, 0xaf22f8c4u,
    0xae2280adu, 0xad2209f2u, 0xac219492u, 0xaa21208au, 0xa920add8u, 0xa8203c79u, 0xa71fcc6cu,
    0xa61f5daeu, 0xa41ef03du, 0xa31e8415u, 0xa21e1935u, 0xa11daf9au, 0x9f1d4741u, 0x9e1ce029u,
    0x9d1c7a4eu, 0x9b1c15adu, 0x9a1bb245u, 0x991b5013u, 0x981aef14u, 0x961a8f45u, 0x951a30a4u,
    0x9419d32eu, 0x921976e1u, 0x91191bbau, 0x9018c1b6u, 0x8e1868d3u, 0x8d18110du, 0x8c17ba63u,
    0x8a1764d1u, 0x89171056u, 0x8816bcedu, 0x86166a95u, 0x8516194cu, 0x8415c90du, 0x821579d7u,
    0x81152ba7u, 0x8014de7bu, 0x7e14924fu, 0x7d144721u, 0x7c13fceeu, 0x7a13b3b5u, 0x79136b71u,
    0x78132421u, 0x7712ddc2u, 0x75129852u, 0x741253cdu, 0x73121032u, 0x7111cd7du, 0x70118bacu,
    0x6f114abdu, 0x6e110aaeu, 0x6c10cb7bu, 0x6b108d22u, 0x6a104fa0u, 0x691012f4u, 0x680fd71bu,
    0x660f9c12u, 0x650f61d7u, 0x640f2867u, 0x630eefc1u, 0x620eb7e1u, 0x600e80c6u, 0x5f0e4a6du,
    0x5e0e14d4u, 0x5d0ddff8u, 0x5c0dabd7u, 0x5b0d7870u, 0x5a0d45bfu, 0x590d13c2u, 0x570ce278u,
    0x560cb1deu, 0x550c81f2u, 0x540c52b1u, 0x530c241au, 0x520bf62bu, 0x510bc8e1u, 0x500b9c3au,
    0x4f0b7035u, 0x4e0b44ceu, 0x4d0b1a05u, 0x4c0aefd8u, 0x4b0ac643u, 0x4a0a9d46u, 0x490a74ddu,
    0x480a4d09u, 0x470a25c5u, 0x4609ff12u, 0x4509d8ecu, 0x4509b351u, 0x44098e41u, 0x430969b9u,
    0x420945b8u, 0x4109223bu, 0x4008ff41u, 0x3f08dcc8u, 0x3e08baceu, 0x3e089952u, 0x3d087853u,
    0x3c0857cdu, 0x3b0837c0u, 0x3a08182bu, 0x3a07f90bu, 0x3907da5fu, 0x3807bc25u, 0x37079e5cu,
    0x36078102u, 0x36076415u, 0x35074795u, 0x34072b80u, 0x34070fd4u, 0x3306f490u, 0x3206d9b2u,
    0x3106bf39u, 0x3106a524u, 0x30068b71u, 0x2f06721fu, 0x2f06592cu, 0x2e064097u, 0x2d062860u,
    0x2d061083u, 0x2c05f901u, 0x2c05e1d8u, 0x2b05cb07u, 0x2a05b48cu, 0x2a059e67u, 0x29058895u,
    0x29057316u, 0x28055deau, 0x2705490du, 0x27053480u, 0x26052042u, 0x26050c50u, 0x2504f8abu,
    0x2504e550u, 0x2404d23fu, 0x2404bf78u, 0x2304acf8u, 0x89049abfu, 0x8604771cu, 0x82045489u,
    0x7e0432fdu, 0x7a041271u, 0x7703f2ddu, 0x7303d43au, 0x7003b682u, 0x6d0399adu, 0x6a037db4u,
    0x67036292u, 0x64034840u, 0x61032eb8u, 0x5e0315f5u, 0x5b02fdf0u, 0x5802e6a3u, 0x5602d00au,
    0x5302ba1fu, 0x5102a4deu, 0x4e029040u, 0x4c027c41u, 0x4a0268ddu, 0x4802560fu, 0x460243d2u,
    0x43023222u, 0x410220fcu, 0x3f02105au, 0x3e020039u, 0x3c01f095u, 0x3a01e16bu, 0x3801d2b6u,
    0x3701c473u, 0x3501b69fu, 0x3301a937u, 0x32019c37u, 0x30018f9cu, 0x2f018363u, 0x2d01778au,
    0x2c016c0cu, 0x2b0160e8u, 0x2901561bu, 0x28014ba2u, 0x2701417bu, 0x260137a3u, 0x25012e18u,
    0x240124d7u, 0x22011bdfu, 0x2101132cu, 0x20010abeu, 0x1f010291u, 0x1e00faa4u, 0x1e00f2f5u,
    0x1d00eb83u, 0x1c00e44au, 0x1b00dd4au, 0x1a00d681u, 0x1900cfedu, 0x1900c98cu, 0x1800c35du,
    0x1700bd5fu, 0x1600b790u, 0x1600b1eeu, 0x1500ac78u, 0x1400a72du, 0x1400a20cu, 0x13009d12u,
    0x13009840u, 0x12009394u, 0x11008f0cu, 0x11008aa8u, 0x10008666u, 0x10008245u, 0x0f007e45u,
    0x0f007a65u, 0x0f0076a2u, 0x0e0072feu, 0x0e006f75u, 0x0d006c09u, 0x0d0068b7u, 0x0c006580u,
    0x0c006262u, 0x0c005f5cu, 0x0b005c6eu, 0x0b005997u, 0x0b0056d6u, 0x0a00542bu, 0x0a005195u,
    0x0a004f13u, 0x09004ca5u, 0x09004a4au, 0x09004802u, 0x090045cbu, 0x080043a6u, 0x08004192u,
    0x08003f8eu, 0x08003d9au, 0x07003bb5u, 0x070039dfu, 0x07003818u, 0x0700365eu, 0x060034b2u,
    0x06003314u, 0x06003182u, 0x06002ffcu, 0x06002e82u, 0x06002d14u, 0x05002bb1u, 0x05002a59u,
    0x0500290cu, 0x050027c9u, 0x05002690u, 0x05002560u, 0x0400243au, 0x0400231du, 0x04002208u,
    0x040020fdu, 0x04001ff9u, 0x04001efdu, 0x04001e09u, 0x04001d1du, 0x03001c38u, 0x03001b59u,
    0x03001a82u, 0x030019b1u, 0x030018e7u, 0x03001823u, 0x03001765u, 0x030016adu, 0x290015fau,
    0x24001365u, 0x2000111eu, 0x1c000f1bu, 0x19000d55u, 0x16000bc4u, 0x14000a62u, 0x1100092au,
    0x0f000816u, 0x0d000723u, 0x0c00064cu, 0x0a00058fu, 0x090004e8u, 0x08000454u, 0x070003d2u,
    0x0600035fu, 0x060002fau, 0x050002a0u, 0x04000251u, 0x0400020bu, 0x030001ceu, 0x03000198u,
    0x03000168u, 0x0200013eu, 0x02000118u, 0x020000f7u, 0x020000dau, 0x010000c1u, 0x010000aau,
    0x01000096u, 0x01000084u, 0x01000075u, 0x01000067u, 0x0100005bu, 0x01000050u, 0x01000047u,
    0x0000003fu, 0x00000037u, 0x00000031u, 0x0000002bu, 0x00000026u, 0x00000021u, 0x0000001eu,
    0x0000001au, 0x00000017u, 0x00000014u, 0x00000012u, 0x00000010u, 0x0000000eu, 0x0000000cu,
    0x0000000bu, 0x0000000au, 0x00000008u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00000005u,
    0x00000005u, 0x00000004u, 0x00000004u, 0x00000003u, 0x00000003u, 0x00000002u, 0x00000002u,
    0x00000002u, 0x00000002u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u,
    0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
};
_Static_assert(sizeof gs_output==GS_LUT && GS_LUT+sizeof gs_lut==0xf50, "DMEM");
_Static_assert(sizeof(float)==4 && FLT_MANT_DIG==24, "binary32");

#ifdef TB_PK_GS_AUDIT
const uint32_t *tb_pk_gs_encoded(void) { return gs_output; }
#ifdef TB_PK_HOST_TEST
bool tb_pk_gs_drop;
#endif
#endif
#if defined(TB_PK_GS_CLOCK) && !defined(TB_PK_HOST_TEST)
struct tb_pk_gs_stamps tb_pk_gs_times;
#define GS_MARK(x) (tb_pk_gs_times.x = pk_count())
#else
#define GS_MARK(x) ((void)0)
#endif

typedef uint32_t gs_word __attribute__((__may_alias__));
static enum tb_pk_sw_result gs_domain(const float *g, const float *u)
{
    uint32_t maximum=0, tiny=0;
    for (unsigned i=0; i<512; ++i) {
        uint32_t a = *(const gs_word *)(g+i) & 0x7fffffffu;
        uint32_t b = *(const gs_word *)(u+i) & 0x7fffffffu;
        if (a>maximum) maximum=a;
        if (b>maximum) maximum=b;
        tiny |= (a-1u < 0x2b7fffffu) | (b-1u < 0x2b7fffffu);
    }
    if (maximum>=0x7f800000u) return TB_PK_SW_ERROR;
    return tiny || maximum>=0x43000000u ? TB_PK_SW_CPU : TB_PK_SW_OK;
}

#ifdef TB_PK_HOST_TEST
static uint32_t gs_model(uint32_t raw)
{
    unsigned a = raw & 0x7fffffffu, e = a>>23;
    unsigned m = (a & 0x7fffffu) | 0x800000u;
    unsigned z = e<97 ? 0 : e<129 ? m>>(128-e) : e==129 ? (128u<<16)+m :
                 a<0x41900000u ? (320u<<16)+(m>>(131-e)) : (464u<<16);
    unsigned i=z>>16, u=z&65535, p=(u*(65536u-u))>>16;
    unsigned base=gs_lut[i]&0xffffff, delta=base-(gs_lut[i+1]&0xffffff);
    unsigned y=base-((u*delta+p*(gs_lut[i]>>24)+32768u)>>16);
    return (raw & 0x80000000u) | (0x3f800000u-y);
}
#else
extern const uint8_t tb_pk_gs_start[], tb_pk_gs_end[];
static bool gs_keeps(unsigned loaded)
{
#define GS_FITS(sym) ((uintptr_t)tb_pk_##sym##_end - (uintptr_t)tb_pk_##sym##_start <= GS_PC)
    switch (loaded) {
    case CODE_Q4: return GS_FITS(q4);
    case CODE_Q6: return GS_FITS(q6);
#ifdef TB_PK_ENABLE_STRIP
    case CODE_STRIP: return GS_FITS(strip);
#endif
#ifdef TB_PK_ENABLE_Q8
    case CODE_Q8: return GS_FITS(q8);
#endif
    default: return false;
    }
#undef GS_FITS
}
#endif

enum tb_pk_sw_result tb_pk_gate_sigmoid(struct tb_pk_sp *sp,
                                        const float *gate, float *up)
{
    GS_MARK(start);
    uintptr_t g=(uintptr_t)gate, u=(uintptr_t)up;
    if (!sp || sp->failed || !gate || !up || ((g|u)&3) ||
        (g>u ? g-u : u-g)<sizeof gs_output)
        return TB_PK_SW_ERROR;
    if (g&15)
        return TB_PK_SW_CPU;
    enum tb_pk_sw_result eligible;
#ifdef TB_PK_HOST_TEST
    eligible=gs_domain(gate,up);
#ifdef TB_PK_GS_AUDIT
    if (tb_pk_gs_drop) {
        sp->failed=true;
        return TB_PK_SW_ERROR;
    }
#endif
    if (eligible!=TB_PK_SW_OK)
        return eligible;
    for (unsigned i=0; i<512; ++i)
        gs_output[i]=gs_model(*(const gs_word *)(gate+i));
#else
    const unsigned done=SP_STATUS_HALTED|SP_STATUS_BROKE;
    size_t n=(uintptr_t)tb_pk_gs_end-(uintptr_t)tb_pk_gs_start;
    if (!gs_keeps(sp->loaded)) sp->loaded=0;
    if (!n || n>4096-GS_PC || (n&7) || ((uintptr_t)tb_pk_gs_start&7) ||
        !transfer(0x1000+GS_PC,tb_pk_gs_start,n,false) ||
        !transfer(GS_LUT,gs_lut,sizeof gs_lut,false))
        goto fault;
    GS_MARK(loaded);
    data_cache_hit_writeback(gate,sizeof gs_output);
    data_cache_hit_writeback_invalidate(gs_output,sizeof gs_output);
    if (!transfer(0,gate,sizeof gs_output,false))
        goto fault;
    GS_MARK(staged);
    SP_DMEM[CONFIG/4]=0;
    start_tile(GS_PC);
    GS_MARK(launched);
    eligible=gs_domain(gate,up);
    GS_MARK(checked);
    if (!wait_sp(done|DMA_MASK,done) || SP_DMEM[CONFIG/4]!=GS_DONE)
        goto fault;
    GS_MARK(halted);
    if (eligible!=TB_PK_SW_OK)
        return eligible;
    if (!transfer(0,gs_output,sizeof gs_output,true))
        goto fault;
    data_cache_hit_invalidate(gs_output,sizeof gs_output);
    GS_MARK(returned);
#endif
    /* Encoded magnitude is exactly 1-y/2^24 in [0.5,1].
     * Adding one to its negative is exact, including the zero tail. */
    for (unsigned i=0; i<512; ++i) {
        float factor;
        memcpy(&factor,gs_output+i,sizeof factor);
        if (gs_output[i]>>31) factor+=1.f;
        up[i] *= gate[i]*factor;
    }
    GS_MARK(end);
    return TB_PK_SW_OK;
#ifndef TB_PK_HOST_TEST
fault:
    sp->failed=true;
    return TB_PK_SW_ERROR;
#endif
}
#undef GS_MARK
