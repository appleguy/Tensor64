"""PI queue: timed card, PI and interrupt model; order, custody, faults and SD retries."""
import os
from pathlib import Path
import subprocess
import unittest

import sd_retry

HERE = Path(__file__).resolve().parent

HOOKS = r"""
static void v8c_tune(uint32_t v) { assert(!pi_status && (in_irq || irq_off)); tuple=v; }
static void (*handler)(void);
static unsigned irq_off,in_irq,pi_end,pi_raised;
static void run_irq(void) {
    if (!pi_raised || irq_off || in_irq || !pi_irq || !handler) return;
    pi_raised=0; in_irq=1; handler(); in_irq=0;
}
static uint32_t v8c_clock(void) {
    tick+=in_irq ? 20 : 50;
    if (pi_status&2) { pi_status&=~2u; pi_raised=0; }  /* write 2: clear interrupt */
    if ((pi_status&1) && (int)(tick-pi_end)>=0) { pi_status&=4; pi_raised=1; }
    run_irq();
    return tick;
}
static void disable_interrupts(void) { ++irq_off; }
static void enable_interrupts(void) { assert(irq_off); --irq_off; run_irq(); }
static void register_PI_handler(void (*f)(void)) { assert(!handler); handler=f; }
static void unregister_PI_handler(void (*f)(void)) { assert(handler==f); handler=0; }
"""

MODEL = r"""
#define V8C_ROLL_SESSION 1
#define V8C_ROLL_PREFETCH 1
#define V8C_ROLL_PLANNED 1
static bool v8c_hp_pending(void) { return false; }
#include "v8_image_c_ahead.h"
#include "v8_image_c_roll.h"
#include "v8_image_c_queue.h"
#define PAGES 0x12100800u
static struct v8_image_c c;
static _Alignas(64) unsigned char ram[4][65536];
static unsigned held[4],landed[4],pages,lands,sd_rate,sd_end,page_lba[8],page_busy[8];
static unsigned started,used_n;
static unsigned jobs_run,bad_job[8],bad_count,sd_failed;  /* the card fails its n-th read */
/* The card works alone: advance it to the present tick on every register read. */
static void card(void) {
    while (on && head<tail && !sd_failed) {
        unsigned *p=ring+4*(head&63),pg=(p[1]+0x10000000u-PAGES)>>16;
        if (!sd_end) {
            assert(pg<pages && !page_busy[pg]);
            page_lba[pg]=0;
            sd_end=tick+500+p[2]/512*sd_rate;
        }
        if ((int)(tick-sd_end)<0) return;
        sd_end=0;
        for (unsigned i=0;i<bad_count;i++) if (bad_job[i]==jobs_run) sd_failed=1;
        ++jobs_run;
        if (sd_failed) return;
        page_lba[pg]=p[3]; ++head;
    }
}
static uint32_t v8c_read(uint32_t a) {
    assert(!pi_status && tuple==V8C_BOOT);
    if (a==V8C_MODE) { if (fault==2 && started>40) return 0x5b000000; return mode<<16; }
    if (a!=V8C_LIST) return a;
    if (!on) return 0;
    if (fault==3 && started>40) return V8R_ON|0x40000000u|(tail&63);
    if (fault!=4 || head<30) card();
    if (sd_failed) return V8R_ON|0x5f000000u|((head&63)<<16)|(tail&63);
    return V8R_ON|((head&63)<<16)|(tail&63)|(head==tail?0:0x08008000);
}
static void v8c_write(uint32_t a,uint32_t v) {
    assert(!pi_status && tuple==V8C_BOOT);
    if (a==V8C_MODE) mode=0x5b00|(v&255);
    else if (a==V8C_LIST) { assert(!v || !on); on=!!v; if (v) head=tail=sd_failed=0; }
    else if (a==V8R_TAIL) { card(); assert(on && v==((tail+1)&63) && tail-head<63); ++tail; }
    else { assert(on && (a-V8R_RING)/16==(tail&63)); ring[(a-V8R_RING)/4]=v; }
}
/* What each PI read must find: the planned page contents and a free landing. */
struct want { unsigned lba,source,bytes,land,sd,need; };
static struct want want[4096];
static unsigned wants;
static void dma_read_raw_async(void *p,unsigned a,unsigned n) {
    struct want *w=&want[started++];
    assert(tuple==V8C_PWD0 && !pi_status && p==ram[w->land] && a==w->source && n==w->bytes);
    assert(!held[w->land]);
    if (w->sd) {
        unsigned pg=(a-PAGES)>>16;
        card();
        assert(page_lba[pg]==w->lba);
        page_busy[pg]=1;
    }
    held[w->land]=1; landed[w->land]=started;
    pi_status=fault==5 && started>40 ? 5 : 1;
    pi_end=tick+n*46875/50000;                       /* 50 MB/s */
}
static unsigned seed;
static unsigned rnd(unsigned n) { unsigned s=seed; s=seed=s*1103515245u+12345u; return (s>>16)%n; }
struct sdjob { unsigned lba,n,source,after; };
static struct sdjob job[2048];
static unsigned jobs;
static void plan(unsigned experts) {
    unsigned last[8]={0},lba=V8C_PACKED_FIRST;
    wants=jobs=0; seed=7;
    for (unsigned e=0;e<experts;e++) {
        unsigned hot=rnd(3)==0;
        for (unsigned j=0;j<28;) {
            unsigned n=j<16 ? 56 : 37,k=j<16 ? 2 : 3;
            if (!e && !j) k=1;
            if (k>28-j) k=28-j;
            if (j<16 && j+k>16) k=16-j;
            unsigned pg=jobs%pages;
            if (!hot) { job[jobs++]=(struct sdjob){lba,n*k,PAGES+(pg<<16),last[pg]}; }
            for (unsigned i=0;i<k;i++,j++) {
                unsigned q=wants;
                want[wants++]=(struct want){lba,hot ? 0x10800800u+n*512*i : PAGES+(pg<<16)+n*512*i,
                    n*512,q%lands,hot ? 0 : jobs,q>=lands ? q-lands+1 : 0};
            }
            if (!hot) last[pg]=wants;
            lba+=n*k;
        }
    }
}
/* A page is free once its last planned PI read has ended. */
static void pages_free(void) {
    for (unsigned p=0;p<pages;p++) page_busy[p]=0;
    for (unsigned i=vq.pi_done;i<started;i++)
        if (want[i].sd) page_busy[(want[i].source-PAGES)>>16]=1;
}
static void feed(unsigned *s,unsigned *p) {
    while (*p<wants) {
        while (*s<jobs && *s<want[*p].sd)
            if (vq_sd(job[*s].lba,job[*s].n,job[*s].source,job[*s].after)) ++*s; else return;
        struct want *w=&want[*p];
        if (!vq_pi(ram[w->land],w->source,w->bytes,w->sd,w->need)) return;
        ++*p;
    }
}
static void run(unsigned experts,unsigned work) {
    unsigned s=0,p=0;
    plan(experts);
    started=used_n=0;
    memset(held,0,sizeof held);
    vq_kick();
    for (unsigned i=0;i<wants;i++) {
        feed(&s,&p);
        assert(p>i);
        vq_wait(i);
        assert(held[want[i].land] && landed[want[i].land]==i+1);
        for (unsigned t=0;t<work;t+=50) { v8c_clock(); }
        if (fault==1 && i==40) ++epoch;
        held[want[i].land]=0;
        vq_release();
        if (fault==6 && i==40) vq_release();
        if (fault==7 && i==40) vq_wait(i+VQ_SLOTS);
    }
    assert(s==jobs && p==wants && started==wants);
}
static void begin(void) {
    started=0;
    irq=pi_irq=epoch=pi_status=on=head=tail=sd_end=sd_failed=jobs_run=irq_off=in_irq=pi_raised=0;
    tuple=V8C_BOOT; mode=0x5b00; handler=0;
    c=(struct v8_image_c){.active=true,.acquired=true};
    v8c_roll=(struct v8c_roll_state){0};
    vq.owner=0;
    v8c_roll_begin_pi(&c,ram[0],65536,ram[1],65536);
    vq_open(&c);
}
int main(void) {
    static const int why[]={0,252,292,252,297,291,298,296,294,295,295,299};
    for (fault=0;fault<sizeof why/sizeof *why;fault++) {
        int reason=setjmp(failed);
        if (reason) {
            if (reason!=why[fault]) { printf("fault %u gave %d\n",fault,reason); return 1; }
            continue;
        }
        pages=4; lands=2; sd_rate=1300;
        begin();
        if (fault==8) vq_sd(V8C_PACKED_FIRST,112,0x14000000u-1024,0);
        if (fault==9) vq_pi(ram[0],PAGES,28672,1,0);
        if (fault==10) vq_pi(ram[0],PAGES,28672,0,1);
        if (fault==11) { vq_pi(ram[0],PAGES,28672,0,0); want[0]=(struct want){0,PAGES,28672,0,0,0};
            started=0; held[0]=0; vq_close(); }
        run(12,3000);
        assert(!fault);
        vq_close();
        v8c_roll_finish(&c);
        for (pages=4;pages<=8;pages+=4) for (lands=2;lands<=4;lands++)
            for (sd_rate=20;sd_rate<=1300;sd_rate+=1280)
                for (unsigned work=100;work<=60000;work*=20) {
                    begin();
                    run(12,work);
                    vq_drain();
                    /* Hand LIST to an older reader and take it back. */
                    vq_resume();
                    unsigned n=vq.irqs;
                    assert(n==wants && vq.pi_done==vq.pi_put && !vq.busy);
                    uint64_t sum=vq.busy_ticks;
                    for (unsigned i=0;i<VQ_STALLS;i++) sum+=vq.idle[i];
                    printf("pages %u landings %u sd %u work %u: pi busy %u%%, card %u%%, landing %u%%, kicks %u\n",
                        pages,lands,sd_rate,work,(unsigned)(vq.busy_ticks*100/sum),
                        (unsigned)(vq.idle[VQ_CARD]*100/sum),(unsigned)(vq.idle[VQ_LANDING]*100/sum),vq.kicks);
                    vq_close();
                    v8c_roll_finish(&c);
                    assert(c.stages==c.calls && c.calls==c.armed && c.calls==c.restored && !pi_irq);
                }
    }
#ifdef V8C_ROLL_RETRY
    fault=0;
    /* One error, two on one job, the last tries of a job, a scatter, the first job. */
    static const unsigned bad[][8]={{40},{40,41},{70,71,72},{1,9,64,65,90,91},{0},{0,1}};
    static const unsigned count[]={1,2,3,6,1,2};
    for (unsigned k=0;k<6;k++) for (sd_rate=20;sd_rate<=1300;sd_rate+=1280)
        for (unsigned work=100;work<=60000;work*=20) {
            if (setjmp(failed)) return 1;
            pages=4; lands=4;
            v8r.errors=v8r.slow=0; v8r.start=0x5353u;
            begin();
            memcpy(bad_job,bad[k],sizeof bad_job); bad_count=count[k];
            run(12,work);
            vq_close();
            v8c_roll_finish(&c);
            assert(v8r.errors==count[k] && v8r.slow==(count[k]>1));
            assert(c.stages==c.calls && c.calls==c.restored);
            bad_count=0;
        }
    memcpy(bad_job,(unsigned[8]){40,41,42,43},sizeof bad_job); bad_count=4;
    v8r.errors=0;
    int reason=setjmp(failed);
    if (!reason) { begin(); run(12,3000); return 1; }
    if (reason!=252) return 1;
#endif
    puts("ok");
}
"""


def run_model(test, model):
    """Compile the reader model with this timed card and PI, and run it."""
    code = (HERE / "expert_list_model.c").read_text().split('#include "packed_kernels.h"')[0]
    code = code.replace("n==28672", "n<=65536")
    start = code.index("static uint32_t v8c_clock(void)")
    end = code.index("static uint32_t v8c_tuple(void)")
    code = code[:start] + code[end:]
    tune = next(l for l in code.splitlines() if l.startswith("static void v8c_tune("))
    lines = HOOKS.strip().splitlines()
    code = code.replace(tune, "\n".join(lines[1:3] + lines[:1] + lines[3:]))
    code = code.replace("static uint32_t v8c_tuple(void) {",
                        "static uint32_t v8c_clock(void);\nstatic uint32_t v8c_tuple(void) {", 1)
    folder = Path(os.environ.get("T64_TEST_DIR", HERE))
    exe = folder / f"pi-queue-{os.getpid()}"
    test.addCleanup(exe.unlink, missing_ok=True)
    subprocess.run(["cc", "-std=c11", "-Werror", "-x", "c", "-I", str(HERE.parent / "tinybrain"),
                    "-o", str(exe), "-"], check=True, input=code + model, text=True,
                   env=dict(os.environ, TMPDIR=str(folder)))
    done = subprocess.run([str(exe)], capture_output=True, text=True)
    if os.environ.get("T64_TEST_SHOW"):
        print(done.stdout)
    test.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-2000:])
    test.assertTrue(done.stdout.endswith("ok\n"))



class TestQueue(unittest.TestCase):
    def test_queue(self):
        # The card may not write a page that a PI read still needs.
        run_model(self, MODEL.replace("static void card(void) {\n",
            "static void pages_free(void);\nstatic void card(void) {\n    pages_free();\n", 1))


    def test_retry(self):
        header = (HERE.parent / "tinybrain/v8_image_c_roll.h").read_text()
        rates = "static struct v8c_roll_state v8c_roll;\n"
        header = sd_retry.retry(header).replace(rates, "enum { V8R_SLOW_START=0x5353u, V8R_SLOW_ECHO=V8R_ON };\n" + rates)
        self.assertIn('#include "v8_image_c_roll.h"\n', MODEL)
        run_model(self, MODEL.replace('#include "v8_image_c_roll.h"\n', header).replace("static void card(void) {\n",
            "static void pages_free(void);\nstatic void card(void) {\n    pages_free();\n", 1))


# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
