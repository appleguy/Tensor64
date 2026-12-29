"""Replay only combined Q4, four experts for prefill and three during decode."""
import argparse
import json
from pathlib import Path
import subprocess

import v8_decode as decode
import v8_four_rank as weights

BOTH = "c3dc0b800c891e527d5dbe47189a5c63ff76b2f773977f9a94b7eeca5004274b"


def build():
    # Reuse the live-rank routing, softmax and accumulation from the native study.
    src = weights.convert_reader(decode.build(), True)
    src, main = src.rsplit("int main(int argc, char **argv)", 1)
    if "live_ranks=3" not in main:
        raise ValueError("Changed decode reader")
    start = src.index("static int prefill[128]")
    end = src.index("while(0)", start) + len("while(0)")
    # Keep traversal order and the real tile start. A negative first field marks a route.
    hook = r"""
#define TB_ROUTE(pos,layer,ids,prob) do { \
    printf("-1 %d %d %d", position, (pos), (layer)); \
    for (int r=0; r<live_ranks; ++r) printf(" %d",(ids)[r]); \
    putchar('\n'); \
} while(0)
"""
    return src[:start] + hook + src[end:] + r"""
int main(int argc, char **argv) {
    int p, prompt[128], token=0;
    if (argc!=2 || !(model=fopen(argv[1],"rb")) || tb_init(read_card)) return 1;
    if (scanf("%d",&p)!=1 || p<1 || p>=128) return 2;
    for (int i=0;i<p;i++) if (scanf("%d",&prompt[i])!=1) return 3;
    for (int i=0; i<128-p; i++) {
        live_ranks=i ? 3 : 4;
        expert_calls=0;
        bytes=transfer_bytes=0;
        token=i ? tb_step(token) : tb_prompt_step(prompt,p);
        if (token<0 || position!=p+i || expert_calls!=(i?1:p)*12*live_ranks) return 4;
        printf("%d %llu %llu\n",token,bytes,transfer_bytes);
        if (TB_IS_STOP(token)) break;
    }
    return 0;
}
"""


def parse(prompt, first, rows):
    steps, routes, ids = [], [], []
    start, end, fanout = 0, len(prompt), 4
    for row in rows:
        if row[0] == -1:
            _, batch, pos, layer, *experts = row
            if (len(experts) != fanout or len(set(experts)) != fanout
                    or not all(0 <= e < 24 for e in experts) or not start <= batch <= pos < end):
                raise ValueError("Bad route")
            routes.append(dict(batch_start=batch, position=pos, layer=layer, experts_by_rank=experts))
            continue
        token, requested, sector = row
        if sorted((r['position'], r['layer']) for r in routes) != [
                (p, l) for p in range(start, end) for l in range(12)]:
            raise ValueError("Incomplete or duplicate route")
        steps.append(dict(phase='decode' if ids else 'prefill', output_step=len(ids),
                          position_start=start, position_end=end, output_id=token, fanout=fanout,
                          requested_bytes=requested, sector_bytes=sector, routes=routes))
        ids.append(token)
        start, end, fanout, routes = end, end+1, 3, []
    total = len(prompt)+len(ids)
    if (routes or not ids or ids[0] != first or total > 128 or not all(0 <= t < 32000 for t in ids)
            or {1,7}.intersection(ids[:-1]) or (total < 128 and ids[-1] not in (1,7))):
        raise ValueError("Bad first prediction, stop or budget")
    return ids, steps


def controls(control, both):
    prompts, _ = decode.controls(control)
    if subprocess.check_output(['zhash', both], text=True).split()[0] != BOTH:
        raise ValueError("Wrong combined-four baseline")
    rows = [line.split('\t') for line in both.read_text().splitlines()]
    def field(tag):
        return {key: list(map(int, raw.split(','))) for kind, key, raw, *_ in rows if kind == tag}
    saved = field('OUT')
    if field('PROMPT') != {k:list(v) for k,v in prompts.items()} or saved.keys() != prompts.keys():
        raise ValueError("Mismatched prompts")
    return prompts, saved


def finish(root, prompts, saved):
    generated = {}
    for line in (root/'predictions.jsonl').read_text().splitlines():
        down, key, rows = json.loads(line)
        if down != 1 or key in generated:
            raise ValueError("Unexpected arm or duplicate")
        ids, steps = parse(prompts[key], saved[key][0], rows)
        generated[key] = ids
        if key == 'b18':
            trace = dict(case=key, reader_commit=decode.READER, prompt_ids=prompts[key],
                         converted_bytes=weights.size(True), changed_down_layers=[0,3,6,9,10,11],
                         layer11_pruned=False, stop='token' if ids[-1] in (1,7) else 'cap',
                         generated_ids=ids, steps=steps)
    changes = weights.divergence(saved, generated)
    (root/'b18-live.json').write_text(json.dumps(trace)+'\n')
    parts = decode.vocabulary({i for seq in generated.values() for i in seq})
    out = decode.render(prompts, {k:[None,v] for k,v in generated.items()}, 3, parts)
    (root/'top3.tsv').write_text(out)
    (root/'changes.json').write_text(json.dumps(changes, indent=2)+'\n')
    print({k:len(v) for k,v in changes.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('control','both','output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--finish-only', action='store_true')
    args = parser.parse_args()
    prompts, saved = controls(args.control, args.both)
    if not args.finish_only:
        program = weights.program(prompts, combined_reader=build())
        args.output.mkdir()
        with (args.output/'predictions.jsonl').open('x') as out:
            subprocess.run(decode.FLUX, input=program, text=True, stdout=out, check=True)
    finish(args.output, prompts, saved)


if __name__ == '__main__':
    main()
