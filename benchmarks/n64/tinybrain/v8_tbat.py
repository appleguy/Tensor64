"""Isolate the full TBAT arithmetic on native V8, using its integer host path."""
import argparse
import json
from pathlib import Path
import subprocess

from active_experts import source
from v6_packet_parity import READER, panel
from v8_decode import FLUX, controls, program, render, vocabulary
from v8_four_rank import convert_reader, divergence, program as weight_program

ATT = "285541de0ac451ca355d20451ab54df1391bb843"


def kernel(file):
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).parents[3]), "show",
         f"{ATT}:benchmarks/n64/tinybrain_packed_kernels/{file}"], text=True)


def build():
    # Only signed_half is needed from the projection unit. Leave all
    # projections on the original reader path, including the V8 value path.
    packed = kernel("packed_kernels.c")
    a = packed.index("static int signed_half(")
    signed = packed[a:packed.index("\n}", a)+2]
    head = kernel("attention.h").replace('#include "packed_kernels.h"', kernel("packed_kernels.h"))
    body = kernel("attention.c").replace('#include "packed_kernels.c"', signed).replace(
        '#include "attention.h"', head)
    return ("""#define TB_PK_HOST_TEST
#define TB_V8
#define TB_ALL_PROMPT_ROWS
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
""" + body + r"""
static struct tb_pk_kv histories[12];
static struct tb_pk_sp host_sp;
static unsigned visits[12];
static int replace_attention(int layer, int pos, float *q, float *k, float *v, float *out,
                             void (*normalize)(float *, int)) {
    if (layer<0 || layer>=12 || (unsigned)pos!=visits[layer] ||
        !tb_pk_kv_append(histories+layer, pos, k, v) ||
        !tb_pk_attend(&host_sp, histories+layer, pos+1, q, out, normalize)) abort();
    ++visits[layer];
    return 1;
}
#define TB_CACHE_ATTENTION(l,p,q,k,v,o) replace_attention(l,p,q,k,v,o,softmax)
""" + source("tinybrain.c", READER) + "\n#define initialized vocab_initialized\n"
            + source("vocab.c", READER) + "\n#undef initialized\n#define main original_main\n"
            + source("host.c", READER) + r"""
#undef main
_Static_assert(SELECTED==4 && TB_CONTEXT==128, "four experts, 128 total");
int main(int argc, char **argv) {
    int p, ids[128], token=0;
    if (argc!=2 || !(model=fopen(argv[1],"rb")) || tb_init(read_card)) return 1;
    if (scanf("%d",&p)!=1 || p<1 || p>=128) return 2;
    for (int i=0;i<p;++i) if (scanf("%d",&ids[i])!=1) return 3;
    for (int i=0; i<128-p; ++i) {
        token=i ? tb_step(token) : tb_prompt_step(ids,p);
        if (token<0 || position!=p+i) return 4;
        for (int l=0;l<12;++l) if (visits[l]!=(unsigned)position) return 5;
        printf("%d ",token);
        if (TB_IS_STOP(token)) break;
    }
    putchar('\n');
    return 0;
}
""")


def finish(control, output, tied=False):
    prompts, _ = controls(control)
    native = panel((control/"native.tsv").read_text(),
                   json.loads((control/"native-lengths.json").read_bytes())["v6"])
    reference = {key[1:]: list(row[1]) for key, row in native.items()}
    results = {}
    for line in (output/"predictions.jsonl").read_text().splitlines():
        record = json.loads(line)
        if tied:
            index, *record = record
            if index != 0:
                raise ValueError("Unexpected down conversion")
        key, (ids,) = record
        total = len(prompts[key]) + len(ids)
        if (key in results or not ids or total > 128 or not all(0 <= i < 32000 for i in ids)
                or set(ids[:-1]) & {1, 7} or (total < 128 and ids[-1] not in (1, 7))):
            raise ValueError("Bad ID, stop or length")
        results[key] = ids
    pairs = divergence(reference, results)
    pieces = vocabulary({i for seq in results.values() for i in seq})
    text = render(prompts, {k: [ids] for k, ids in results.items()}, 4, pieces)
    label = "tied-tbat" if tied else "tbat"
    (output/f"{label}.tsv").write_text(text)
    (output/"counts.json").write_text(json.dumps(dict(pairs={label:pairs}),indent=2)+"\n")
    print({k:len(v) for k,v in pairs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--q4-tied", action="store_true", help="Only change the shared embedding/readout")
    args = parser.parse_args()
    prompts, _ = controls(args.control)
    requests = {} if args.compile_only else prompts
    if args.q4_tied:
        code = weight_program(requests, tied_reader=convert_reader(build(), False))
    else:
        code = program(requests, reader=build())
    if args.compile_only:
        subprocess.run(FLUX, input=code, text=True, check=True)
    else:
        args.output.mkdir()
        with (args.output/"predictions.jsonl").open("x") as out:
            subprocess.run(FLUX, input=code, text=True, stdout=out, check=True)
        finish(args.control, args.output, args.q4_tied)
