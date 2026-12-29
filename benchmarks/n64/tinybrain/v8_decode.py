"""Compare reduced decode routing on the saved native V8 Broad64 prompts."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from active_experts import BLOB, MODEL, compile_probe, source
from export_v8 import IMAGE_BYTES, VALUES, v8_image
from v6_packet_parity import READER, panel
from v6_packet_parity_bytes import vocabulary
from visitor_review import affine
from weight_mix import LAYOUTS, mixed_models
from weight_pair import Q4

NATIVE = "8e91b91a3693c43ea374a9defac82c16396ab1ce083cc646126396ffb0169e29"
FLUX = ["fleet-ssh", "flux", "nice", "-n", "10", "/mnt/d/t64/lmeval-20261226/venv/bin/python", "-B", "-"]


def build():
    # Preserve four physical slots. Limit selection, normalization, dispatch
    # and accumulation to live ranks. Keep all 24 router logits in both phases.
    reader = source("tinybrain.c", READER)
    for key, new, n in (
        ("r < SELECTED;", "r < live_ranks;", 3),
        ("softmax(s->ffn.prob, SELECTED);", "softmax(s->ffn.prob, live_ranks);", 1),
        ("rank[n] = r;", "rank[n] = r; ++expert_calls;", 1),
    ):
        if reader.count(key) != n:
            raise ValueError("Pinned reader changed at " + key)
        reader = reader.replace(key, new)
    return ("""
#define TB_V8
#define TB_ALL_PROMPT_ROWS
static int live_ranks=4, expert_calls;
static int prefill[128][12][4];
#define TB_ROUTE(pos,layer,ids,prob) do { if (live_ranks==4) \\
    memcpy(prefill[pos][layer], ids, 4*sizeof(int)); } while(0)
""" + reader + "\n#define initialized vocab_initialized\n" + source("vocab.c", READER)
            + "\n#undef initialized\n#define main original_host_main\n" + source("host.c", READER)
            + r"""
#undef main
int main(int argc, char **argv) {
    int p, prompt[128];
    if (argc!=2 || !(model=fopen(argv[1],"rb")) || tb_init(read_card)) return 1;
    if (scanf("%d",&p)!=1 || p<1 || p>=128) return 2;
    for (int i=0;i<p;i++) if (scanf("%d",&prompt[i])!=1) return 3;
    int first=tb_prompt_step(prompt,p);
    if (first<0 || position!=p || expert_calls!=p*12*4) return 4;
    for (int i=0;i<p;i++) for (int l=0;l<12;l++) for (int j=0;j<4;j++)
        printf("%d ",prefill[i][l][j]);
    putchar('\n');
    // The prompt bank is read-only during decode. Subsequent rows are
    // overwritten by each causal step before they enter attention.
    for (live_ranks=3;live_ranks>=2;live_ranks--) {
        position=p;
        int token=first;
        printf("%d",token);
        while (!TB_IS_STOP(token) && position+1<TB_CONTEXT) {
            expert_calls=0;
            token=tb_step(token);
            if (token<0 || expert_calls!=12*live_ranks) return 5;
            printf(" %d",token);
        }
        putchar('\n');
    }
    return 0;
}
""")


def execute_pair(src, prompts):
    from concurrent.futures import ThreadPoolExecutor
    q4 = MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))
    exe = compile_probe(src)
    try:
        if not prompts:
            return
        with v8_image(q4, MODEL) as (image, fd):
            def worker(item):
                name, ids = item
                wire = " ".join(map(str, (len(ids), *ids))) + "\n"
                raw = subprocess.check_output([f"/proc/self/fd/{exe}", str(image)],
                                              input=wire, text=True, pass_fds=(exe, fd))
                print(json.dumps([name, [list(map(int, row.split())) for row in raw.splitlines()]]),
                      flush=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(worker, prompts.items()))
    finally:
        os.close(exe)


def program(prompts, *, reader=None):
    return ("import json,os,subprocess,sys,struct\nfrom pathlib import Path\n"
            "from contextlib import contextmanager\n"
            + f"MODEL=Path({str(MODEL)!r})\nIMAGE_BYTES={IMAGE_BYTES}\nVALUES={VALUES!r}\n"
            + f"Q4={Q4!r}\nBLOB={BLOB!r}\nLAYOUTS={LAYOUTS!r}\n"
            + "\n".join(inspect.getsource(f) for f in (compile_probe, mixed_models, v8_image, execute_pair))
            + f"\nexecute_pair({build() if reader is None else reader!r}, {prompts!r})\n")


def controls(root):
    saved = root / "native.tsv"
    if subprocess.check_output(["zhash", saved], text=True).split()[0] != NATIVE:
        raise ValueError("Wrong native full-four reference")
    rows = panel(saved.read_text(), json.loads((root/"native-lengths.json").read_bytes())["v6"])
    prompts = {key[1:]: ids for key, (ids, _) in rows.items()}
    reference = {}
    for line in (root/"native-routes.tsv").read_text().splitlines():
        tag, key, k, mode, index, token, winner, ranks = line.split("\t")
        if index != "0":
            continue
        if ((tag, k, mode) != ("STEP", "4", "free") or key in reference
                or int(token) != prompts[key][-1] or int(winner) != rows["R" + key][1][0]):
            raise ValueError("Mismatched native prefill")
        reference[key] = list(map(int, ranks.split(","))), int(winner)
    if len(prompts) != 64 or prompts.keys() != reference.keys():
        raise ValueError("Incomplete native prompts")
    return prompts, reference


def validate(prompt, reference, row):
    routes, three, two = row
    expected, first = reference
    if routes != expected or len(routes) != len(prompt) * 48:
        raise ValueError("Different prefill routes")
    room = 128 - len(prompt)
    for ids in (three, two):
        if (not ids or ids[0] != first or not all(0 <= v < 32000 for v in ids)
                or len(ids) > room or set(ids[:-1]) & {1, 7}
                or (len(ids) < room and ids[-1] not in (1, 7))):
            raise ValueError("Inconsistent first ID, stop or budget")


def render(prompts, results, rank, pieces):
    lines = []
    for key, prompt in prompts.items():
        ids = results[key][4-rank]
        raw = [pieces[i] for i in ids]
        lines += ["PROMPT\t" + key + "\t" + ",".join(map(str, prompt)),
                  "OUT\t" + key + "\t" + ",".join(map(str, ids)) + "\t" + b"".join(raw).hex(),
                  "BYTES\t" + key + "\t" + "\t".join(str(len(b)) for b in raw)]
    text = "\n".join(lines) + "\n"
    parsed = affine(SimpleNamespace(read_text=lambda: text))
    if parsed.keys() != prompts.keys():
        raise ValueError("Missing result")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompts, expected = controls(args.control)
    args.output.mkdir()
    cache = args.output / "predictions.jsonl"
    with cache.open("x") as out:
        subprocess.run(FLUX, input=program(prompts), text=True, stdout=out, check=True)
    results = {}
    for line in cache.read_text().splitlines():
        key, row = json.loads(line)
        if key in results:
            raise ValueError("Duplicate result")
        validate(prompts[key], expected[key], row)
        results[key] = row
    if results.keys() != prompts.keys():
        raise ValueError("Incomplete results")
    parts = vocabulary({i for row in results.values() for ids in row[1:] for i in ids})
    for rank in (3, 2):
        text = render(prompts, results, rank, parts)
        (args.output / f"top{rank}.tsv").write_text(text)
        print(rank, len(results), sum(len(row[4-rank]) for row in results.values()))


if __name__ == "__main__":
    main()
