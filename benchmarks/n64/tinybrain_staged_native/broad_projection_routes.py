"""Collect two natural TBMA host traces without changing last-layer pruning."""
import argparse
import json
from pathlib import Path
import subprocess

import broad_projection as panel
from route_build import edit

OPS = "rest embed norms attn router gate activate down combine head prep".split()
CASES = {"b42": 3, "b10": 12}
IMAGE = "/mnt/d/t64/packed-v8-20261228/v8.bin"

# Same observation site as route_build.route_variant. In the final layer mix
# receives only tile[0], which forward just populated from the last prompt row.
BEFORE = "static int mix(int layer, int count) {"
ROUTE = r"""
#if !defined(TB_LAST_ONLY) || defined(TB_ROUTE)
#error tracing must retain final layer pruning
#endif
#include <stdio.h>
static int prompt_length;
_Static_assert(SELECTED==4 && LAYERS==12 && TILE==32, "TBMA layout");
"""
TAP = r"""
        int absolute=position+t;
        if (!position && layer==11) absolute=prompt_length-1;
        printf("@0 %d %d %d %d %d %d\n",absolute,layer,
               tile[t].ffn.ids[0],tile[t].ffn.ids[1],tile[t].ffn.ids[2],tile[t].ffn.ids[3]);
"""
READS = r"""
static unsigned traffic[PREP+1][4];
static int trace_read(uint32_t off,void *dst,size_t n) {
    ++traffic[domain][0]; traffic[domain][1]+=n;
    return v8_staged_read_at(off,dst,n);
}
static void flush_reads(void) {
    for (unsigned i=0;i<=PREP;++i) {
        unsigned *a=traffic[i];
        if (a[0] || a[2]) printf("@1 %u %u %u %u %u\n",i,a[0],a[1],a[2],a[3]);
    }
    memset(traffic,0,sizeof traffic);
    printf("@2\n");
    fflush(stdout);
}
"""


def trace_hook(src):
    src = edit(src, BEFORE, ROUTE + BEFORE)
    src = edit(src, "route(&tile[t]);", "route(&tile[t]);" + TAP)
    src = edit(src, "static size_t requested;", "static size_t requested;" + READS)
    src = edit(src, "assert(n && n<=128);",
               "assert(n && n<=128); ++traffic[domain][2]; traffic[domain][3]+=n*512;")
    src = edit(src, "requested=n;", "requested=n; ++traffic[domain][0]; traffic[domain][1]+=n;")
    src = edit(src, "assert(!tb_init(v8_staged_read_at));", "assert(!tb_init(trace_read));")
    src = edit(src, "int token=tb_prompt_step(prompt,p);",
               "assert(p<=TILE); prompt_length=p; flush_reads(); int token=tb_prompt_step(prompt,p);")
    return edit(src, "assert(position==p+n);", "assert(position==p+n); flush_reads();")


def unpack(key, prompt, output, events):
    assert len(output) == CASES[key] and output[-1] == 7
    assert not set(output[:-1]).intersection((1, 7))
    phases, routes, reads = [], [], {}
    for code, *fields in events:
        if code == 0:
            pos, layer, *ids = fields
            assert len(ids) == len(set(ids)) == 4 and 0 <= min(ids) <= max(ids) < 24
            routes.append(dict(position=pos, layer=layer, experts=ids))
        elif code == 1:
            op, count, size, calls, transferred = fields
            assert OPS[op] not in reads and transferred % 512 == 0
            reads[OPS[op]] = dict(requests=count, bytes=size, sector_requests=calls,
                                  sector_bytes=transferred)
        else:
            assert code == 2 and not fields
            i = len(phases)-1
            positions = list(range(len(prompt))) if i == 0 else [len(prompt)+i-1]
            expected = [(pos,l) for l in range(12) for pos in positions
                        if l != 11 or pos == positions[-1]] if i >= 0 else []
            assert [(r["position"],r["layer"]) for r in routes] == expected
            phase = dict(phase="init" if i < 0 else "prefill" if i == 0 else "decode",
                         reads=reads, routes=routes)
            if i >= 0:
                assert {"attn","router","gate","down","head"} <= reads.keys()
                phase.update(decision=i, input_ids=prompt if i == 0 else [output[i-1]],
                             output_id=output[i], stop=i == len(output)-1)
            phases.append(phase)
            routes, reads = [], {}
    assert len(phases) == len(output)+1 and not routes and not reads
    return dict(id=key, input_ids=prompt, output_ids=output, stop_id=output[-1], phases=phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("saved", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    prompts, _ = panel.dec.controls(args.control)
    subset = {k:prompts[k] for k in CASES}
    saved = panel.read(args.saved, prompts)
    image_hash = subprocess.check_output(["fleet-ssh","flux","zhash",IMAGE],text=True).split()[0]
    assert image_hash == "bd8fae0b29570d3965a3b109dc3b1d9486c29f6ce03eecea3555b8edb510b32b"
    raw = panel.evaluate(subset, subprocess.PIPE, trace_hook=trace_hook)
    cases = {}
    for line in raw.splitlines():
        key, ids, events = json.loads(line)
        assert key not in cases and ids == saved[key]
        cases[key] = unpack(key, subset[key], ids, events)
    assert cases.keys() == CASES.keys()
    doc = dict(evidence="TBMA all-role host tile model on Flux CPU, no physical timing",
               context=128, TB_LAST_ONLY=True, TB_ROUTE=False, fanout=4,
               packed_image=IMAGE, packed_zhash=image_hash, decoder_ref=panel.build.REF,
               transport_ref=panel.build.TRANSPORT,
               saved_zhash=subprocess.check_output(["zhash",args.saved],text=True).split()[0],
               conventions="Zero-based decision, position, layer and expert IDs. Experts in rank order. "
               "Prefill predicts output 0. Final decision predicts STOP, which is not consumed. "
               "Reads count logical reader calls and bytes, then sector callback calls and bytes. "
               "Gate includes up. Attn combines Q/K/V/O. Initialization is separate.",
               cases=cases)
    with args.output.open("x") as f:
        json.dump(doc, f, separators=(",",":"))
        f.write("\n")
    for k,case in cases.items():
        print(k,case["output_ids"],sum(len(p["routes"]) for p in case["phases"]))


if __name__=="__main__":
    main()

# Tensor64 Training Lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.3
