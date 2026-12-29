"""Test emitted resident-head scheduling with the pinned head selector model."""

import argparse
from pathlib import Path
import subprocess
import tempfile

from head_pi_resident_build import build, configuration, options, variant
from projection_build import donor


REGISTERS = r"""
#include <assert.h>
#include <float.h>
#include <limits.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "head.h"
#define V8C_HOST_TEST
#define V8C_ENABLE_PACKED
#define TB_PK_HOST_TEST
#define MEMORY_BARRIER() ((void)0)
#define TICKS_FROM_MS(ms) ((ms)*10u)
#define PI_STATUS (&pi_status)
struct v8_image_c;
static uint32_t pi_status, ticks, ready_at, tuple, hw_mode;
static uint8_t *dst_live;
static unsigned dma_ordinal;
static bool fault_consumer, fault_pi;
static jmp_buf retained;
static uint32_t v8c_clock(void);
static uint32_t v8c_tuple(void);
static uint32_t v8c_read(uint32_t);
static void v8c_write(uint32_t,uint32_t);
static void v8c_tune(uint32_t);
static bool v8c_landing(void *,uint32_t);
static _Noreturn void v8c_retain(struct v8_image_c *,uint32_t);
static uint32_t sc64aux_pi_reset_count(void) { return 0; }
static void data_cache_hit_writeback_invalidate(void *,unsigned);
static void dma_read_raw_async(void *,unsigned,unsigned);
"""

GUEST_STUBS = r"""
#define TAG "HOST"
#define debugf printf
#define MR_SP_JOINED true
static struct v8_image_c controller;
static _Alignas(64) uint8_t primary[65536];
static void *tbmd_packet(void) { return primary; }
static unsigned owner=9, phase_index;
static struct { unsigned reads; } clocks[5][10];
static unsigned ready_count;
static bool wrong_landing;
static void tbmt_read_begin(void) {}
static void tbmt_read_end(void) { ++clocks[phase_index][owner].reads; }
static bool v8c_ahead_pending(void) { return false; }
static bool allowed(unsigned n) { return n==65536 || n==45568; }
static uint32_t get_ticks(void) { return ticks; }
"""

FIXTURE = r"""
static void advance(unsigned n)
{
    ticks+=n;
    if (pi_status==2) pi_status=0;
    if (pi_status==1 && ticks>=ready_at) {
        memcpy(dst_live,&dma_ordinal,sizeof dma_ordinal);
        dst_live=NULL;
        pi_status=8;
    }
}
static uint32_t v8c_clock(void) { advance(1); return ticks; }
static uint32_t v8c_tuple(void) { return tuple; }
static bool v8c_landing(void *p,uint32_t bytes)
{ return (p==primary || p==hp_second) && bytes<=sizeof primary; }
static _Noreturn void v8c_retain(struct v8_image_c *c,uint32_t reason)
{
    c->failure=reason;
    assert(!c->quiesced);
    longjmp(retained,(int)reason);
}
static uint32_t v8c_read(uint32_t address)
{ assert(address==V8C_MODE && tuple==V8C_BOOT && !(pi_status&7)); return hw_mode<<16; }
static void v8c_write(uint32_t address,uint32_t data)
{
    assert(address==V8C_MODE && tuple==V8C_BOOT && !(pi_status&7));
    assert(data==0x53430006u || data==0x53430000u);
    hw_mode=(data&6) ? 0x5b06 : 0x5b00;
}
static void v8c_tune(uint32_t value)
{ assert(!(pi_status&7) && hw_mode==0x5b06); tuple=value; }
static void data_cache_hit_writeback_invalidate(void *p,unsigned bytes)
{ assert(tuple==V8C_BOOT && v8c_landing(p,bytes)); }
static void dma_read_raw_async(void *p,unsigned source,unsigned bytes)
{
    unsigned i=(source-RH_CART)/65536;
    assert(tuple==V8C_PWD0 && hw_mode==0x5b06 && !dst_live &&
           source==hp_cart(i) && bytes==hp_sectors(i)*512 && p==hp_ram(i));
    dma_ordinal=i;
    dst_live=p;
    ready_at=ticks+(i%2 ? 90u : 30u);
    pi_status=fault_pi ? 4 : 1;
    printf("PI,%u,%08x,%u,%u\n",i,source,bytes,p==hp_second);
}

enum { TB_VOCAB=32000, D=768, V8_HEAD=9, V8_Q6_HALF=2 };
static struct {unsigned heads,scans,head_done;} measured;
static _Alignas(64) struct tb_pk_input projection_input[1];
static _Alignas(64) float head_scores[TB_PK_HEAD_MAX];
static struct tb_pk_sp packed_sp;
static unsigned cold_ordinal, consumed, selection_case;

static const void *fetch_projection(unsigned layer,unsigned role,unsigned expert,
                                    unsigned row,unsigned rows,unsigned cols,unsigned format)
{
    assert(rh.phase==1 && layer==0 && role==V8_HEAD && expert==0 && cols==D &&
           format==V8_Q6_HALF && row==hp_row(cold_ordinal) && rows==hp_rows(cold_ordinal));
    unsigned source;
    bool hot;
    unsigned i=cold_ordinal++;
    assert(rh_address(hp_lba(i),hp_sectors(i),&source,&hot)==1 && !hot);
    memcpy(primary,&i,sizeof i);
    rh_publish(false,hp_sectors(i)*512);
    return primary;
}
static int fail(const char *reason) { (void)reason; return -1; }
bool tb_pk_prepare(struct tb_pk_input *p,enum tb_pk_format f,const float *x,unsigned cols)
{
    (void)x;
    memset(p,0,sizeof *p);
    p->format=f;
    p->cols=cols;
    return true;
}
bool tb_pk_drain(struct tb_pk_sp *sp) { return !sp->failed; }

bool tb_pk_project(struct tb_pk_sp *sp,const struct tb_pk_input *p,const void *packet,
                   size_t bytes,unsigned rows,float *out)
{
    (void)sp; (void)p;
    unsigned i;
    memcpy(&i,packet,sizeof i);
    assert(i==consumed && rows==hp_rows(i) && bytes==hp_valid(i));
    if (rh.phase>1) {
        assert(hp_scan.consuming && packet==hp_ram(i) && dst_live!=packet);
        bool early=hp_mode==1 && i+1<HP_COUNT;
        assert(early==v8c_hp_pending());
        assert(early ? (tuple==V8C_PWD0 && dma_ordinal==i+1) : tuple==V8C_BOOT);
    }
    for (unsigned j=0;j<rows;j++) {
        unsigned row=hp_row(i)+j;
        /* Exercise both tail-wins and earlier equal maxima. */
        out[j]=row==31999 || (selection_case==2 && row==103) ? 9.0f : -1.0f;
    }
    ++consumed;
    if (fault_consumer) return false;
    advance(55);
    return true;
}
"""

MAIN = r"""
int main(void)
{
    controller.active=controller.acquired=true;
    tuple=V8C_BOOT;
    hw_mode=0x5b00;
    for (unsigned i=1;i<=4;i++) {
        rh.phase=phase_index=selection_case=i;
        rh.visited=consumed=0;
        uint32_t start=ticks;
        int token=output_head(NULL);
        assert(token==(i==2 ? 103 : 31999) && consumed==HP_COUNT && rh.filled==HP_COUNT);
        assert(!v8c_hp_pending() && !hp_scan.active && !hp_scan.consuming && tuple==V8C_BOOT);
        assert(clocks[i][9].reads==(i>1 ? HP_COUNT : 0));
        printf("PICK,%u,%d,%u\n",i,token,measured.scans);
        printf("MODEL,%u,%u\n",i,ticks-start);
    }
    assert(measured.head_done==4 && measured.heads==1232 && measured.scans==156);
    assert(controller.calls==924 && controller.calls==ready_count && !wrong_landing &&
           controller.calls==controller.armed && controller.calls==controller.restored &&
           controller.sectors==3u*(307u*128u+89u) && !controller.stages);
    assert(!hp_counts[1].reads && !hp_counts[1].issue && !hp_counts[1].span);
    for (unsigned i=2;i<=4;i++) {
        const struct hp_counts *a=&hp_counts[i];
        assert(a->reads==308 && a->ahead==(hp_mode==1 ? 307 : 0) &&
               a->slot0==154 && a->slot1==154 && a->bytes==20165120 && a->tail==1);
    }
    hp_report(4);
    puts("SUCCESS");
    if (hp_mode==1) {
        rh.visited=consumed=0;
        fault_consumer=true;
        if (!setjmp(retained)) {
            output_head(NULL);
            assert(false);
        }
        assert(controller.failure==231 && v8c_hp_pending() && hp_scan.consuming &&
               v8c_hp.ram==hp_second && dst_live==hp_second && tuple==V8C_PWD0 &&
               controller.calls==925 && !controller.quiesced);
        puts("consumer failure retained both slots and pending PI");
    } else {
        rh.visited=consumed=0;
        fault_pi=true;
        if (!setjmp(retained)) {
            output_head(NULL);
            assert(false);
        }
        assert(controller.failure==226 && v8c_hp_pending() && v8c_hp.ram==primary &&
               tuple==V8C_PWD0 && controller.calls==924 && !controller.quiesced);
        puts("PI fault retained unpublished destination");
    }
}
"""


def extract(source, begin, end):
    start = source.index(begin)
    return source[start:source.index(end, start)]


def run(native, tinybrain):
    base = extract(native, "#ifndef T64_V8_IMAGE_C_H", "static inline bool v8c_mapping(")
    resident = extract(native, "/* Exact contiguous packed head range", "#ifndef T64_V8_IMAGE_C_HEAD_PI_H")
    resident = resident[:resident.index("/* Author")] if "/* Author" in resident else resident
    # The resident header precedes other adapters. Keep only its six declarations.
    resident = resident[:resident.index("\n}", resident.index("static void rh_publish("))+2]
    controller = extract(native, "#ifndef T64_V8_IMAGE_C_HEAD_PI_H", "void hp_abort(void);")
    ready = extract(native, "static _Alignas(64) uint8_t hp_second[65536];", "static int bind_packets(")
    guest = extract(native, "#define HP_MODE ", "static void report_ops(")
    head = donor("head.c")
    head = extract(head, "_Static_assert(307*104", "#ifdef TB_PK_HEAD_AUDIT\nbool tb_pk_head_test_scores")
    output = extract(tinybrain, "static int output_head(", "extern void da_begin(")
    test = (REGISTERS + base + "\n#endif\n" + resident + "\n" + controller +
            GUEST_STUBS + ready + guest + FIXTURE + head + output + MAIN)
    with tempfile.TemporaryDirectory(prefix="head-pi-resident-", dir="/Volumes/sNVM/agent-work") as folder:
        exe = str(Path(folder) / "reader")
        subprocess.run(["cc", "-O2", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", "-I", str(build.N64 / "tinybrain_packed_kernels"),
                        "-x", "c", "-", "-o", exe], input=test, text=True, check=True)
        return subprocess.check_output([exe], text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    args = parser.parse_args()
    args.head_mode = "active"
    cfg = configuration(args)
    units = (build.HERE / "native.c", build.CORE / "tinybrain.c")
    bodies = [build.source(unit) for unit in units]
    logs = []
    for mode in ("active", "serial"):
        cfg["head_mode"] = mode
        logs.append(run(*(variant(unit, body, **cfg) for unit, body in zip(units, bodies))))
    completed = [log.split("SUCCESS\n", 1)[0] for log in logs]

    def rows(log, prefix):
        return [s for s in log.splitlines() if s.startswith(prefix)]

    assert rows(completed[0], "PI,")==rows(completed[1], "PI,")
    assert rows(completed[0], "PICK,")==rows(completed[1], "PICK,")
    assert len(rows(completed[0], "PI,"))==924
    projects = [rows(log, "MODEL,") for log in completed]
    for i, (a,b) in enumerate(zip(*projects, strict=True), 1):
        active, serial = (int(row.split(",")[-1]) for row in (a,b))
        assert active==serial if i==1 else active<serial
        print(f"phase {i}: host head ticks {active} active / {serial} serial")
    print("\n".join(rows(completed[0], "PICK,") + rows(completed[0], "PI,")[-2:]))
    for log in completed:
        print("\n".join(rows(log, "HOST,HEADPI,")))
    for log in logs:
        print(log.splitlines()[-1])


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
