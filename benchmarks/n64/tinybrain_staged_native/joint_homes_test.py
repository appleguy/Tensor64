"""Check the same V8 rails and selected IMEM upload code on a host."""

import argparse
import json
from pathlib import Path

import ahead_resident_test as ahead
import joint_guest_build as guest
import joint_homes_v8 as homes
from joint_guest_test import compile_run, emitted_sd, emitted_head


def clock_and_pages(data):
    extracts = (("extern uint32_t pk_timeout_ticks;", "static bool transfer("),
                ("enum { CODE_Q4", "static void start_tile("),
                ("enum { HEAD_PC", "static bool head_finite("))
    snippets = [data[data.index(start):data.index(end,data.index(start))] for start,end in extracts]
    snippets[2] = snippets[2].replace("extern const uint8_t tb_pk_head_start[], tb_pk_head_end[];", "")
    mock = r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include "head.h"
static unsigned count, next_count, sp_status, transfers, fault;
static bool ique, complete_at_deadline;
#define TB_PK_ENABLE_STRIP 1

#define SP_STATUS (&sp_status)
#define TICKS_FROM_MS(ms) ((ms) * (ique ? 72000u : 46875u))
uint32_t pk_timeout_ticks;
static uint32_t pk_count(void)
{
    if (!count++) return 0;
    if (complete_at_deadline) sp_status=1;
    return next_count;
}
static unsigned last_address, last_bytes;
static bool transfer(unsigned address,const void *src,unsigned bytes,bool receive)
{
    assert(src && !((uintptr_t)src & 7u) && !receive);
    if (address >= 0x1000) {
        ++transfers;
        last_address=address;
        last_bytes=bytes;
    }
    return !fault;
}
static const _Alignas(8) uint8_t q4_constants[32], q6_constants[32];
static const _Alignas(8) uint8_t tb_pk_strip_start[928], tb_pk_head_start[536];
#define tb_pk_strip_end (tb_pk_strip_start+sizeof tb_pk_strip_start)
#define tb_pk_head_end (tb_pk_head_start+sizeof tb_pk_head_start)
'''
    main = r'''
int main(void)
{
    for (unsigned mode=0;mode<2;++mode) {
        ique=mode;
        jh_timeout_init();
        assert(pk_timeout_ticks==(mode ? 18000000u : 11718750u));
        next_count=pk_timeout_ticks+1;
        sp_status=0;
        count=0;
        assert(!wait_sp(1,1));
        complete_at_deadline=true;
        next_count=pk_timeout_ticks;
        count=0;
        assert(wait_sp(1,1));
        complete_at_deadline=false;
    }
    static const _Alignas(8) uint8_t q4[512], q6[672];
    struct tb_pk_sp sp={0};
    assert(upload_code(&sp,CODE_Q4,q4,q4+sizeof q4));
    assert(transfers==1 && last_address==0x1000 && last_bytes==512);
    assert(upload_code(&sp,CODE_Q4,q4,q4+sizeof q4) && transfers==1);
    assert(!upload_code(&sp,CODE_Q6,q6,q6+sizeof q6-8) && sp.loaded==CODE_Q4);
    fault=1;
    assert(!upload_code(&sp,CODE_Q6,q6,q6+sizeof q6) && sp.loaded==CODE_Q4);
    fault=0;
    assert(upload_code(&sp,CODE_Q6,q6,q6+sizeof q6));
    assert(last_address==0x1000 && last_bytes==672 && sp.loaded==CODE_Q6);
    assert(upload_code(&sp,CODE_STRIP,tb_pk_strip_start,tb_pk_strip_end));
    assert(last_address==0x1000 && last_bytes==928);
    unsigned before=transfers;
    static const _Alignas(16) struct tb_pk_input input={.format=TB_PK_Q6_HALF,.cols=768};
    static _Alignas(16) float scores[104];
    struct tb_pk_head head={0};
    assert(tb_pk_head_begin(&head,&sp,&input,scores,104,TB_PK_HEAD_RSP));
    assert(transfers==before+1 && last_address==0x1800 && last_bytes==536);
    assert(sp.loaded==CODE_STRIP && head.active);
    assert(upload_code(&sp,CODE_STRIP,tb_pk_strip_start,tb_pk_strip_end));
    assert(transfers==before+1);
    puts("V8 wait deadlines, exact low/upper upload spans, mode reuse and failure custody pass");
}
'''
    return compile_run(mock+"\n"+"\n".join(snippets)+main)


def g3(path):
    doc = json.loads(path.read_text())
    assert doc["schema"] == "tick-homes-v1"
    admitted = tuple(homes.Page(name,0x200,size,0x200,"paging_blob_"+name) for name,size in (
        ("generic",2392),("cached",2328),("wide",2320)))
    pages = homes.pages_from(doc, admitted)
    source = "#include <assert.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n"
    ids = {page.id:i for i,page in enumerate(pages)}
    demand = ",".join(str(ids[name]) for name in doc["trace"])
    loads = ",".join(str(int(load)) for load in doc["loads"])
    source += homes.page_c(pages) + f"static const unsigned sequence[]={{{demand}}}, issued[]={{{loads}}};\n" + r'''
int main(void)
{
    static const _Alignas(8) uint8_t image[2392];
    const unsigned sizes[]={2392,2328,2320};
    _Static_assert(sizeof issued == sizeof sequence, "one decision per request");
    unsigned previous=3, loads=0;
    for (unsigned i=0;i<sizeof sequence/sizeof sequence[0];++i) {
        unsigned ordinal=sequence[i], addr, bytes;
        assert(issued[i]==(previous!=ordinal));
        printf("G3 use %u\n",i);
        if (!issued[i]) continue;
        assert(jh_page(ordinal,(uintptr_t)image,(uintptr_t)image+sizes[ordinal],&addr,&bytes));
        assert(addr==0x1200 && bytes==sizes[ordinal] && addr+bytes<=0x2000);
        previous=ordinal;
        ++loads;
        printf("G3 mapped request %u to SP %04x bytes %u\n",ordinal,addr,bytes);
    }
    assert(loads==JH_EXPECTED_LOADS);
}
'''
    return compile_run(f"#define JH_EXPECTED_LOADS {sum(doc['loads'])}u\n"+source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    for argument in ("plan-a","plan-b","routes","score","g3","g3-alternate"):
        parser.add_argument("--"+argument,type=Path,required=True)
    args=parser.parse_args()
    cfg=guest.configuration(args)
    feed=ahead.feed(args.routes,args.score)[1]
    raw = [(guest.build.HERE/"native.c"), (guest.build.CORE/"tinybrain.c"),
           (guest.build.N64/"tinybrain_packed_kernels"/"packed_kernels.c")]
    native, tiny, packed = [guest.variant(unit,guest.build.source(unit),**cfg) for unit in raw]
    plans=[homes.load(path,args.head_grants) for path in (args.plan_a,args.plan_b)]
    assert plans[0][0] != plans[1][0] and plans[0][1] == plans[1][1]
    sources=[homes.apply(raw[0],native,plan) for plan in plans]
    assert sources[0]==sources[1]  # Only the linked home symbol's address moves.
    for test in (lambda src:emitted_sd(src,feed),lambda src:emitted_head(src,tiny)):
        baseline=test(native).replace("TBJP,WAVE,","TBJH,WAVE,").replace("TBJG,WAVE,","TBJH,WAVE,")
        actual=test(sources[0])
        assert baseline==actual
    print("b18 shared SD and resident PI emissions, keys, picks and injected faults match base")
    print(clock_and_pages(homes.apply(raw[2],packed,plans[0])),end="")
    first, second = g3(args.g3), g3(args.g3_alternate)
    assert [row for row in first.splitlines() if row.startswith("G3 use")] == [
        row for row in second.splitlines() if row.startswith("G3 use")]
    print(first,end="")
    print(second,end="")


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
