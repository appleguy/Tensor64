/* TBZD only. Use the reserved area of the workload frame. Retain calls
 * only the renderer below, with no display flip, register read or I/O. */
#ifndef TBZD_STRIP_H
#define TBZD_STRIP_H
#include <stdint.h>
#include <stdbool.h>
extern volatile uint16_t *zd_surface(void);
static volatile uint16_t *zd_fb;
static volatile uint32_t zd_stage,zd_arm,zd_job,zd_list,zd_lba,zd_n,zd_edge;
static volatile uint32_t zd_words[8] __attribute__((aligned(64),used));

static __attribute__((noinline)) void zd_draw(bool fault)
{
    /* 3x5 hex digits, top octal group first. Two columns, four rows. */
    static const uint16_t digits[16]={
        075557,026227,071747,071717,055711,074717,074757,071111,
        075757,075717,075755,065656,074447,065556,074747,074744
    };
    volatile uint16_t *base=zd_fb;
    if (!base) return;
    for (unsigned w=0;w<8;w++) {
        uint32_t v=zd_words[w];
        unsigned col=20+(w&1)*160;
        unsigned line=48+(w>>1)*19;
        for (unsigned k=0;k<10;k++) {
            unsigned bits=k==0 ? digits[w] : k==1 ? 0 : digits[(v>>(4*(9-k)))&15];
            for (unsigned y=0;y<15;y++) {
                unsigned row=bits>>(3*(4-y/3));
                for (unsigned x=0;x<12;x++) {
                    unsigned p=(line+y)*320+col+12*k+x;
                    base[p]=row&(4u>>(x/3)) ? (k ? 0xffff : 0xffc1) : (fault ? 0x8001 : 0x0201);
                }
            }
        }
    }
}

static bool zd_prepare(void)
{
    zd_fb=zd_surface();
    if (!zd_fb) return false;
    for (unsigned i=0;i<8;i++) zd_words[i]=0x01234567u+(i&1)*0x88888888u;
    zd_draw(false);
    return true;
}

static __attribute__((noinline,cold)) void zd_fault(struct v8_image_c *ctx,unsigned why)
{
    zd_words[0]=(zd_stage<<24)|(zd_arm<<16)|(zd_job<<8)|zd_n;
    zd_words[1]=why;
    zd_words[2]=ctx->first_pi;
    zd_words[3]=ctx->last_pi;
    zd_words[4]=zd_list;
    zd_words[5]=zd_lba;
    zd_words[6]=(ctx->armed<<16)|ctx->restored;
    zd_words[7]=zd_edge;
    zd_draw(true);
}
#endif
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
