"""Whole-token reader on the timed card and PI model: the bytes of every packet,
today's card layout and the read-order layout, the prompt's waves and later tokens
with attention and head."""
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
#define JV_LEN(a) (sizeof(a)/sizeof *(a))
static const unsigned short vs_slots[]={23,47};
struct mrd_transfer { unsigned lba,sectors,padded,role,offset; };
static struct v8_image_c controller;
static _Alignas(64) unsigned char landing0[65536],hp_second[65536];
static struct vs_block { _Alignas(64) unsigned char bytes[65536]; } vs_more[VS_LANDINGS>2 ? VS_LANDINGS-2 : 1],vs_heads[VS_HEADS+1];
static bool vs_landing(const void *,unsigned);
void *tbmd_packet(void) { return landing0; }
static struct { unsigned active,layer,slot,count,next,limit,started; unsigned char batch[24],slot_by_expert[24];
    unsigned joined[24],released[24]; } mr_wave;
static unsigned mr_ready[MR_COUNT],mr_reserved[MR_COUNT],mr_base[MR_COUNT],mr_size[MR_COUNT];
static unsigned char mf_length[MR_COUNT];
static struct { unsigned base,size; } mf_down[MR_COUNT];
static struct { unsigned phase,visited; } rh;
static const unsigned mr_start[]={0,24,48};
enum { MRP_LAYERS=2, RQ_BANDS=8, HP_COUNT=9, JPK_HIT=1 };
struct jvt_packet { uint32_t lba,source,bytes; };
static struct jvt_packet jvt_attn_keys[RQ_BANDS],jvt_head_keys[HP_COUNT];
struct jpk_band { unsigned index; };
static const struct jpk_band jpk_bands[1]={{5}},*jpk_active,*jpk_by_index[RQ_BANDS]={[5]=jpk_bands};
static unsigned jpk_ready[1]={1},jpk_kind;
static struct { unsigned filled,visited,hits; uint64_t hit_bytes; } rq={.filled=RQ_BANDS};
struct jv_counts { unsigned pi,join,use,release,slot0,slot1; };
static struct { struct jv_counts traffic; uint64_t bytes; } jva_counts[16];
static const struct jpk_band *jpk_find(uint32_t lba,uint32_t source,uint32_t bytes) {
    (void)lba; (void)bytes; return source==jvt_attn_keys[5].source ? jpk_bands : 0;
}
static bool jpk_guard(const struct jpk_band *b,bool open) { (void)b; (void)open; return true; }
static const void *jpk_addr(const struct jpk_band *b) { return b; }
static void jpk_release(void) { assert(jpk_active); jpk_active=0; }
static void rh_publish(bool ok,uint32_t bytes) { (void)ok; (void)bytes; ++rh.visited; }
static struct { unsigned reads; } current;
static unsigned owner,readies,hits,fills,misses,layout;
static uint64_t jvs_bytes;
static unsigned sc_previous[2];
static const struct sc_shape { unsigned bytes,stride,offset,tiles; } sc_shapes[]={
    {0,0,0,0},{28672,1184,1152,24},{18944,1184,1152,16},{27136,1680,1664,16},{65536,32768,32752,2}};
static unsigned lines;
#define SC_LINE(p) (++lines,(void)(p))
#define MR_SP_JOINED 1
static void tbmt_read_begin(void) {}
static void tbmt_read_end(void) {}
static bool vs_running(void);
static void jvs_boundary(void) { if (!vs_running()) v8c_roll_boundary(&controller); }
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
        p->sectors=d; p->role=2; p->offset=(16*56+(j-16)*d)*512u;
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
static unsigned started,sd_rate,sd_end,sd_failed,dma_from,dma_to;
static unsigned cart[131072];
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

# The reader's own event marks the moment between dropping guesses and going on.
HOOKS = r"""
enum { VR_ROUTED=1, VR_FILL, VR_CODE, VR_TAKE, VR_GIVE, VR_RESIDENT, VR_WAIT, VR_PI_START, VR_PI_END, VR_CARD_POST };
static void event(int);
#define VQ_EVENT(code) event(code)
#define VQ_EVENT_ONE(code,value) ((void)0)
#define VQ_EVENT_LOOK(count) ((void)0)
#define VQ_EVENT_STATE(state,code) ((void)0)
#define VQ_EVENT_CLEAR(state) ((void)0)
#define VQ_EVENT_GIVE() ((void)0)
#define VQ_EVENT_STEP(ticks) ((void)0)
"""

DRIVE = r"""
/* The packets in the order of use: first sector's content, bytes. */
static struct { unsigned tag,bytes; const unsigned char *ram; bool dead; } due[4096];
static unsigned dues,used,origin;       /* queue position of the phase's first */
static void add(unsigned tag,unsigned bytes) { assert(dues<4096); due[dues].tag=tag; due[dues].dead=false; due[dues++].bytes=bytes; }
static bool kept(unsigned i) { return vs_head_ready && vs_head_home(i); }
static void add_dense(unsigned from,unsigned to) {
    for (unsigned i=from;i<to;i++) if (i>=RQ_BANDS ? !kept(i-RQ_BANDS) : !jpk_by_index[i]) {
        const struct jvt_packet *p=i<RQ_BANDS ? jvt_attn_keys+i : jvt_head_keys+(i-RQ_BANDS);
        add(p->lba,p->bytes);
    }
}
static unsigned most;
static void dma_read_raw_async(void *ram,unsigned a,unsigned n) {
    unsigned at=vq.pi_done-origin;
    ++started;
    assert(!due[at].dead);
    const unsigned char *to=ram;
    assert(at<dues && tuple==V8C_PWD0 && !pi_status && vs_landing(ram,n) &&
           n==due[at].bytes && !((uintptr_t)ram&15));
    /* No packet that is not used yet may lie there, nor a block that stays. */
    for (unsigned i=used;i<at;i++) assert(due[i].dead || to+n<=due[i].ram || to>=due[i].ram+due[i].bytes);
    for (unsigned i=0;i<VS_HEADS && vs_head_ready;i++)
        assert(to+n<=vs_heads[i].bytes || to>=vs_heads[i].bytes+65536);
    due[at].ram=to;
    if (at-used>most) most=at-used;
    card();
    dma_from=a&0x3ffffffu; dma_to=dma_from+n;
    for (unsigned i=0;i<n/512;i++) assert(cart[dma_from/512+i]==due[at].tag+i);
    pi_status=1; pi_end=tick+n*46875/50000;
}
static void use(const void *p,unsigned work) {
    while (used<dues && due[used].dead) ++used;
    assert(used+origin<vq.pi_done && p==due[used].ram);
    for (unsigned t=0;t<work;t+=50) v8c_clock();
    ++used;
}
static unsigned rnd(unsigned n) { static unsigned s=7; s=s*1103515245u+12345u; return (s>>16)%n; }
/* Guesses for the coming wave: each right with chance `sure` in 4. */
static unsigned char order[24],guessed[VS_GUESSES];
static unsigned sure,early_at,early_kept,early_dead,early_undone;
static bool early;
static void add_experts(unsigned layer,const unsigned char *e,unsigned from,unsigned to) {
    for (unsigned at=from;at<to;at++) {
        struct mrd_transfer p;
        assert(mrd_lookup(layer,e[at/28],at%28,&p));
        add(p.lba,p.padded);
    }
}
static bool in_wave(unsigned e,unsigned experts) {
    for (unsigned i=0;i<experts;i++) if (order[i]==e) return true;
    return false;
}
static void plan(unsigned layer,unsigned experts) {
    for (unsigned i=0;i<24;i++) order[i]=i;
    for (unsigned i=0;i<24;i++) { unsigned j=rnd(24),t=order[i]; order[i]=order[j]; order[j]=t; }
    early=false;
    if (!VS_EARLY || rh.phase<2) return;
    unsigned right=0;
    for (unsigned k=0;k<VS_GUESSES;k++)
        guessed[k]=rnd(4)<sure ? order[right++] : order[23-k];
    early_at=dues;
    add_experts(layer,guessed,0,VS_GUESSES*28);
    early=vs_early(layer,guessed);
    assert(early);
}
/* The routing is known and the reader has dropped what is wrong. */
static void settled(void) {
    if (!early) return;
    unsigned put=vq.pi_put-origin,live=0,experts=mr_wave.limit/28;
    assert(put>=early_at && put<=dues);
    for (unsigned i=early_at;i<put;i++) {
        due[i].dead=!in_wave(guessed[(i-early_at)/28],experts);
        if (due[i].dead) ++early_dead; else { ++live; ++early_kept; }
    }
    early_undone+=dues-put;
    dues=put;
    add_experts(mr_wave.layer,mr_wave.batch,live,mr_wave.limit);
    add_dense(mr_wave.layer ? RQ_BANDS : 4,mr_wave.layer ? RQ_BANDS+HP_COUNT : RQ_BANDS);
}
static void event(int code) { if (code==VR_ROUTED) settled(); }
static void wave(unsigned layer,unsigned experts,unsigned work) {
    memset(&mr_wave,0,sizeof mr_wave);
    mr_wave.active=1; mr_wave.layer=layer; mr_wave.slot=layer*24; mr_wave.count=24;
    mr_wave.limit=experts*28;
    for (unsigned i=0;i<24;i++) mr_wave.slot_by_expert[i]=(i*7+layer)%24;
    memcpy(mr_wave.batch,order,24);
#ifdef SWAP
    if (early && sure==4) { mr_wave.batch[0]=order[1]; mr_wave.batch[1]=order[0]; }
#endif
    if (!early) add_experts(layer,order,0,mr_wave.limit);
    if (vs_running() && !early) add_dense(layer ? RQ_BANDS : 4,layer ? RQ_BANDS+HP_COUNT : RQ_BANDS);
    unsigned puts=vq.pi_put,reads=current.reads;
    vs_begin();
    assert(puts==0 || early || vs.first==puts);
    for (unsigned at=0;at<mr_wave.limit;at++) {
        owner=at%28<16 ? 5 : 7;
        use(vs_read(mr_wave.batch[at/28],at%28),work);
        vs_release();
    }
    vs_end();
    if (!vs_running()) assert(!pi_irq && vq.pi_done==origin+dues);
    assert(current.reads-reads==16*experts);
    for (unsigned i=0;i<experts;i++) {
        unsigned e=mr_wave.batch[i],id=mr_wave.slot_by_expert[e],s=mr_wave.slot+id;
        assert(mr_wave.released[id]==(1u<<28)-1);
        assert(mr_wave.joined[id]==(((1u<<mf_length[s])-1)|(mf_down[s].base ? 1u<<16 : 0)));
        mr_ready[s]=e;
        assert(mr_reserved[s]==e);
    }
    mr_wave.active=0;
    jvs_boundary();
}
static void attention(unsigned layer,unsigned experts,unsigned work) {
    owner=3;
    if (rh.phase>1 && !layer) { rq.visited=0; add_dense(0,4); }
    for (unsigned role=0;role<2;role++) {
        if (rh.phase<2) { if (!role) plan(layer,experts); assert(!vs_attention(layer,role,2)); continue; }
        assert(vs_attention(layer,role,2) && vs_running());
        if (!role) plan(layer,experts);
        for (unsigned i=0;i<2;i++) {
            unsigned at=rq.visited;
            const void *p=vs_attention_read();
            if (at==5) assert(p==jpk_bands); else use(p,work);
            vs_attention_release();
        }
    }
}
static void output(unsigned work) {
    if (rh.phase<2) return;
    owner=9; rh.visited=0;
    for (unsigned i=0;i<HP_COUNT;i++) {
        const void *p=vs_head_read(i);
        if (kept(i)) assert(p==vs_head_home(i)); else use(p,work);
        vs_head_release();
    }
    vs_head_end();
    assert(!vs_running() && !pi_irq && vq.pi_done==origin+dues);
    while (used<dues && due[used].dead) ++used;
    assert(used==dues && !ve.open);
    jvs_boundary();
}
#ifdef T64_READ_ORDER
enum { FIRST=1 };
#else
enum { FIRST=0 };
#endif
static unsigned all_kept,all_dead,all_undone;
int main(void) {
    controller=(struct v8_image_c){.active=true,.acquired=true};
    for (sure=0;sure<(VS_EARLY ? 5 : 1);sure++) for (layout=FIRST;layout<2;layout++) for (sd_rate=20;sd_rate<=1300;sd_rate+=1280)
        for (unsigned work=100;work<=40000;work*=20) {
            irq=pi_irq=pi_status=on=head=tail=sd_end=irq_off=in_irq=pi_raised=0;
            tuple=V8C_BOOT; mode=0x5b00; handler=0;
            v8c_roll=(struct v8c_roll_state){0};
            memset(&ve,0,sizeof ve); memset(ve_total,0,sizeof ve_total); early_kept=early_dead=early_undone=0;
            memset(&vs,0,sizeof vs); memset(&vq,0,sizeof vq); memset(vs_total,0,sizeof vs_total);
            memset(cart,0,sizeof cart);
            unsigned at=0x10800200u;
            for (unsigned i=0;i<48;i++) {
                unsigned r=i%24;
                mr_reserved[i/24*24+r]=0;
                for (unsigned e=0;e<24;e++) if ((e*7+i/24)%24==r) mr_reserved[i]=e;
                mf_length[i]=r<3 ? 16 : r==23 ? 0 : 2; mr_ready[i]=MR_EMPTY;
                mr_base[i]=at; mr_size[i]=r<3 ? 458752 : r==23 ? 114688 : 57344; at+=mr_size[i]+512;
                mf_down[i].base=r<2 ? at : 0; mf_down[i].size=down_sectors(i/24)*512;
                if (r<2) at+=mf_down[i].size+512;
            }
            for (unsigned i=0;i<RQ_BANDS+HP_COUNT;i++) {
                struct jvt_packet *p=i<RQ_BANDS ? jvt_attn_keys+i : jvt_head_keys+(i-RQ_BANDS);
                p->lba=0x4000000u+i*256; p->source=0x12100000u+i*66048u; p->bytes=i<RQ_BANDS ? i&1 ? 28672 : 18944 : 65536;
                for (unsigned j=0;j<p->bytes/512;j++) cart[(p->source&0x3ffffffu)/512+j]=p->lba+j;
            }
#if VS_HEADS
            vs_head_ready=false;
#endif
#ifdef T64_READ_ORDER
            for (unsigned i=0;i<2;i++) { vo_first[i]=V8C_PACKED_FIRST+i*60000u; vo_step[i]=16*56+12*down_sectors(i); }
#endif
            v8c_roll_begin_pi(&controller,landing0,65536,hp_second,V8R_SIZE);
            hits=fills=misses=0;
            for (rh.phase=1;rh.phase<=6;rh.phase++) {
                dues=used=started=0; origin=vq.pi_put;
                for (unsigned l=0;l<2;l++) {
                    unsigned experts=rh.phase==1 ? 24 : 4+rnd(8);
                    attention(l,experts,work);
                    wave(l,experts,work);
                }
                output(work);
            }
            assert(hits && fills==2*(3*16+20*2+2) && misses);
            vs_close();
            v8c_roll_finish(&controller);
            assert(!controller.failure && !handler);
            assert(!VS_EARLY || (early_kept+early_dead && (sure!=0 || !early_kept) && (sure!=4 || !early_dead)));
            all_kept+=early_kept; all_dead+=early_dead; all_undone+=early_undone;
            printf("order %u sd %u work %u: ",layout,sd_rate,work);
            vs_report(2);
        }
    assert(most>=(VS_LANDINGS>2 ? 7 : 3));      /* small packets share a block */
    assert(!VS_EARLY || (all_kept && all_dead && all_undone));
    puts("ok");
}
"""


class TestWave(unittest.TestCase):
    def test_wave(self):
        for area in ("", """#define T64_READ_ORDER 1
#define VQ_ADMITTED(lba,n) ((n) && (n)<=256u && (lba)>=V8C_PACKED_FIRST)
static uint32_t vo_first[2];
static uint16_t vo_step[2];
"""):
            for landings, heads, early in ((2, 0, 0), (4, 0, 0), (4, 2, 0), (8, 2, 0), (9, 2, 0), (9, 2, 56), (2, 0, 16), (4, 2, 16), (4, 2, 50), (4, 2, 112)):
                with self.subTest(read_order=bool(area), landings=landings, heads=heads, early=early):
                    self.run_token(f"#define VS_LANDINGS {landings}u\n#define VS_HEADS {heads}u\n"
                                   f"#define VS_EARLY {early}u\n#define VS_WRAP (10u*VS_RING)\n" + area + HOOKS)

    def test_wrong_order(self):
        """A plan that does not run the right guess first is refused."""
        with self.assertRaises(AssertionError):
            self.run_token("#define VS_LANDINGS 4u\n#define VS_HEADS 2u\n#define VS_EARLY 16u\n#define SWAP 1\n" + HOOKS)

    def run_token(self, area):
        head, rest = queue.MODEL.split("#define PAGES")
        body = rest[rest.index("static uint32_t v8c_read("):rest.index("/* What each PI read must find")]
        self.assertIn("card()", body)
        queue.run_model(self, area + head + CARD + body + STUBS
                        + (HERE / "joint_wave_v8.inc").read_text() + DRIVE)


# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
