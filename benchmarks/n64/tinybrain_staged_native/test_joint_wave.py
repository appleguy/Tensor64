"""Whole-wave reader on the timed card and PI model: the bytes of every packet,
today's card layout and the read-order layout, first token and later ones."""
import os
from pathlib import Path
import unittest

import test_pi_queue as queue

HERE = Path(__file__).resolve().parent

STUBS = r"""
#include <stdio.h>
#undef TAG
#define TAG "T"
#define debugf printf
enum { JP_PHASES=8, MR_COUNT=48, MRD_EXPERTS=24, MRD_PACKETS=28, MRD_GATE_PACKETS=16, MRD_DOWN=2, MR_EMPTY=24 };
enum { VS_SLOT_A=23, VS_SLOT_B=47 };
struct mrd_transfer { unsigned lba,sectors,padded,role,offset; };
static struct v8_image_c controller;
static _Alignas(64) unsigned char landing0[65536],hp_second[65536];
void *tbmd_packet(void) { return landing0; }
static struct { unsigned active,layer,slot,count,next,limit,started; unsigned char batch[24],slot_by_expert[24];
    unsigned joined[24],released[24]; } mr_wave;
static unsigned mr_ready[MR_COUNT],mr_base[MR_COUNT],mr_size[MR_COUNT];
static unsigned char mf_length[MR_COUNT];
static struct { unsigned base,size; } mf_down[MR_COUNT];
static struct { unsigned phase; } rh;
static struct { unsigned reads; } current;
static unsigned owner,readies,hits,fills,misses,layout;
static uint64_t jvs_bytes;
static unsigned sc_previous[2];
static const struct sc_shape { unsigned bytes,stride,offset,tiles; } sc_shapes[]={
    {0,0,0,0},{28672,1184,1152,24},{18944,1184,1152,16},{27136,1680,1664,16}};
static unsigned lines;
#define SC_LINE(p) (++lines,(void)(p))
#define MR_SP_JOINED 1
static void tbmt_read_begin(void) {}
static void tbmt_read_end(void) {}
static void jvs_boundary(void) { v8c_roll_boundary(&controller); }
static void packet_ready(void *c,void *ram,unsigned n) { (void)c; (void)ram; (void)n; ++readies; }
static void mr_guard(struct v8_image_c *c,unsigned slot,bool check) { (void)c; (void)slot; (void)check; }
static unsigned down_sectors(unsigned layer) { return layer ? 37 : 53; }
static bool mrd_lookup(unsigned layer,unsigned e,unsigned j,struct mrd_transfer *p) {
    unsigned d=down_sectors(layer),base=V8C_PACKED_FIRST+layer*60000u;
    if (layer>1 || e>=24 || j>=28) return false;
    if (j<16) {
        p->sectors=56; p->role=j&1; p->offset=j*28672u;
        p->lba=layout ? base+e*(16*56+12*d)+j*56 : base+(j&1)*24*8*56+(e*8+j/2)*56;
    } else {
        p->sectors=d; p->role=2; p->offset=0;
        p->lba=layout ? base+e*(16*56+12*d)+16*56+(j-16)*d : base+2*24*8*56+(e*12+j-16)*d;
    }
    p->padded=p->sectors*512;
    return true;
}
static bool mr_slot_source(unsigned slot,const struct mrd_transfer *p,unsigned *a) {
    if (p->offset+p->padded>mr_size[slot]) return false;
    *a=mr_base[slot]+p->offset; return true;
}
static void mr_join(int kind,bool hit,unsigned bytes) {
    unsigned id=mr_wave.slot_by_expert[mr_wave.batch[mr_wave.next/28]];
    (void)bytes;
    if (kind==4) { mr_wave.joined[id]|=1u<<mr_wave.next%28; if (hit) ++hits; else ++fills; } else ++misses;
    ++mr_wave.next;
}
"""

# Replaces the page checks of test_pi_queue with the contents of all cartridge memory.
CARD = r"""
static unsigned started,sd_rate,sd_end,dma_from,dma_to;
static unsigned cart[131072];
static unsigned held[2],expect[2];
static void card(void) {
    while (on && head<tail) {
        unsigned *p=ring+4*(head&63),at=(p[1]&0x3ffffffu),n=p[2]/512;
        assert(!(at&511u) || at%512u==0);
        if (!sd_end) sd_end=tick+500+n*sd_rate;
        /* The card may write at any time up to its end. */
        for (unsigned i=0;i<n;i++) cart[at/512+i]=0;
        assert(!(pi_status&1) || at+n*512<=dma_from || at>=dma_to);
        if ((int)(tick-sd_end)<0) return;
        for (unsigned i=0;i<n;i++) cart[at/512+i]=p[3]+i;
        sd_end=0; ++head;
    }
}
"""

DRIVE = r"""
static void want(unsigned at,struct mrd_transfer *p) {
    assert(mrd_lookup(mr_wave.layer,mr_wave.batch[at/28],at%28,p));
}
static void dma_read_raw_async(void *ram,unsigned a,unsigned n) {
    struct mrd_transfer p;
    unsigned at=started++,l=at&1;
    want(at,&p);
    assert(tuple==V8C_PWD0 && !pi_status && ram==(l ? (void *)hp_second : (void *)landing0) && n==p.padded && !held[l]);
    card();
    dma_from=a&0x3ffffffu; dma_to=dma_from+n;
    for (unsigned i=0;i<p.sectors;i++) assert(cart[dma_from/512+i]==p.lba+i);
    held[l]=1; expect[l]=at;
    pi_status=1; pi_end=tick+n*46875/50000;
}
static unsigned rnd(unsigned n) { static unsigned s=7; s=s*1103515245u+12345u; return (s>>16)%n; }
static void wave(unsigned layer,unsigned experts,unsigned work) {
    memset(&mr_wave,0,sizeof mr_wave);
    mr_wave.active=1; mr_wave.layer=layer; mr_wave.slot=layer*24; mr_wave.count=24;
    mr_wave.limit=experts*28;
    for (unsigned i=0;i<24;i++) mr_wave.slot_by_expert[i]=mr_wave.batch[i]=(i*7+layer)%24;
    for (unsigned i=0;i<24;i++) { unsigned j=rnd(24),t=mr_wave.batch[i]; mr_wave.batch[i]=mr_wave.batch[j]; mr_wave.batch[j]=t; }
    started=0;
    unsigned puts=vq.pi_put,reads=current.reads;
    vs_begin();
    assert(puts==0 || vs.first==puts);
    for (unsigned at=0;at<mr_wave.limit;at++) {
        owner=at%28<16 ? 5 : 7;
        const void *p=vs_read(mr_wave.batch[at/28],at%28);
        assert(p==(at&1 ? hp_second : landing0) && held[at&1] && expect[at&1]==at);
        for (unsigned t=0;t<work;t+=50) v8c_clock();
        held[at&1]=0;
        vs_release();
    }
    vs_end();
    assert(!pi_irq && started==mr_wave.limit && current.reads-reads==16*experts);
    for (unsigned i=0;i<experts;i++) {
        unsigned e=mr_wave.batch[i],id=mr_wave.slot_by_expert[e],s=mr_wave.slot+id;
        assert(mr_wave.released[id]==(1u<<28)-1);
        assert(mr_wave.joined[id]==(((1u<<mf_length[s])-1)|(mf_down[s].base ? 1u<<16 : 0)));
        mr_ready[s]=e;
    }
    mr_wave.active=0;
    jvs_boundary();
}
int main(void) {
    controller=(struct v8_image_c){.active=true,.acquired=true};
    for (layout=0;layout<2;layout++) for (sd_rate=20;sd_rate<=1300;sd_rate+=1280)
        for (unsigned work=100;work<=40000;work*=20) {
            irq=pi_irq=pi_status=on=head=tail=sd_end=irq_off=in_irq=pi_raised=0;
            tuple=V8C_BOOT; mode=0x5b00; handler=0;
            v8c_roll=(struct v8c_roll_state){0};
            memset(&vs,0,sizeof vs); memset(&vq,0,sizeof vq); memset(vs_total,0,sizeof vs_total);
            memset(cart,0,sizeof cart);
            unsigned at=0x10800200u;
            for (unsigned i=0;i<48;i++) {
                unsigned r=i%24;
                mf_length[i]=r<3 ? 16 : r==23 ? 0 : 2; mr_ready[i]=MR_EMPTY;
                mr_base[i]=at; mr_size[i]=r<3 ? 458752 : 57344; at+=mr_size[i]+512;
                mf_down[i].base=r<2 ? at : 0; mf_down[i].size=down_sectors(i/24)*512;
                if (r<2) at+=mf_down[i].size+512;
            }
            v8c_roll_begin_pi(&controller,landing0,65536,hp_second,V8R_SIZE);
            hits=fills=misses=0;
            for (rh.phase=1;rh.phase<=6;rh.phase++) for (unsigned l=0;l<2;l++)
                wave(l,rh.phase==1 ? 24 : 4+rnd(8),work);
            assert(hits && fills==2*(3*16+20*2+2) && misses);
            vs_close();
            v8c_roll_finish(&controller);
            assert(!controller.failure && !handler);
            printf("order %u sd %u work %u: ",layout,sd_rate,work);
            vs_report(1);
        }
    puts("ok");
}
"""


class TestWave(unittest.TestCase):
    def test_wave(self):
        head, rest = queue.MODEL.split("#define PAGES")
        body = rest[rest.index("static uint32_t v8c_read("):rest.index("/* What each PI read must find")]
        self.assertIn("card()", body)
        queue.run_model(self, head + CARD + body + STUBS
                        + (HERE / "joint_wave_v8.inc").read_text() + DRIVE)


# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
