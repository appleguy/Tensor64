"""Observe the existing router before attention on saved V8 token histories."""
from argparse import ArgumentParser
from collections import defaultdict
import inspect
import json
from pathlib import Path
import struct
import subprocess
import sys

from v6_packet_parity_a12 import a12_reader, replace_exact
import v6_packet_parity_value as value


def observe(transform, *, a12):
    code = transform(value.build(free=True, full=True))
    # Duplicate the exact score loop into the observer and leave route() intact.
    scores = code.split("static void route(struct token_state *s) {\n", 1)[1]
    scores = scores.split("    /* Softmax of the top four logits", 1)[0]
    anchor = "static int forward(const int *ids, int count, int predict) {"
    code = replace_exact(code, anchor, """
static int observe_decode;
static uint8_t early_order[LAYERS][EXPERTS];

static int early_rank(int layer, const struct token_state *s) {
    const struct layer *l = &layers[layer];
    if (norm(l->ffn_norm, 1) || tb_read(l->router, buffer, EXPERTS * D * 4))
        return -1;
""" + scores + """
    for (int e = 0; e < EXPERTS; ++e)
        if (!isfinite(weights[e])) return -1;
    for (int r = 0; r < EXPERTS; ++r) {
        int best = 0;
        for (int e = 1; e < EXPERTS; ++e)
            if (weights[e] > weights[best]) best = e;
        early_order[layer][r] = best;
        weights[best] = -INFINITY;
    }
    return 0;
}

""" + anchor)
    anchor = "            if (attention_rows(i, n, first)) return -1;"
    # Original attention immediately rewrites x and buffer with its own norm.
    code = replace_exact(code, anchor, """
            if (observe_decode && (n != 1 || early_rank(i, &tile[0]))) return -1;
""" + anchor)
    start = code.index("    /* The ordinary last-query-only reader")
    visits = " || value_visits!=position*LAYERS" if a12 else ""
    return code[:start] + """
    int n;
    if (scanf("%d",&n)!=1 || n<1 || n+p>TB_CONTEXT || down_variant!=1) return 5;
    fwrite(&token,sizeof token,1,stdout);
    fwrite(observed_routes,sizeof observed_routes[0],p,stdout);
    observe_decode = 1;
    for (int i=1; i<n; ++i) {
        int saved;
        if (scanf("%d",&saved)!=1) return 6;
        token=tb_step(saved);
        if (token<0 || position!=p+i""" + visits + """) return 7;
        fwrite(&token,sizeof token,1,stdout);
        fwrite(observed_routes+position-1,sizeof observed_routes[0],1,stdout);
        fwrite(early_order,sizeof early_order,1,stdout);
    }
    return ferror(stdout) ? 8 : 0;
}
#endif
"""


def execute(code, cases):
    """Runs on Flux with the same read-only packet construction as the value probe."""
    from concurrent.futures import ThreadPoolExecutor

    q4 = MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))
    with v8_image(q4, MODEL) as (image, fd):
        planes = pack_body(image)
        exe = compile_probe(code)
        try:
            def worker(case):
                name, prompt, inputs = case
                data = " ".join(map(str, [len(prompt), *prompt, len(inputs) + 1, *inputs])).encode()
                raw = subprocess.check_output(
                    ["nice", "-n", "10", f"/proc/self/fd/{exe}", str(image), "1", str(planes)],
                    input=data, pass_fds=(exe, fd, planes))
                return name, raw.hex()

            with ThreadPoolExecutor(max_workers=4) as pool:
                print(json.dumps(list(pool.map(worker, cases))))
        finally:
            os.close(exe)
            os.close(planes)


def wire(code, cases):
    helpers = (value.compile_probe, value.mixed_models, value.v8_image, execute)
    return (
        "import json,os,struct,subprocess,sys\nfrom pathlib import Path\n"
        "from contextlib import contextmanager\n"
        f"IMAGE_BYTES={value.IMAGE_BYTES}\nVALUES={value.VALUES!r}\nMODEL=Path({str(value.MODEL)!r})\n"
        f"BLOB={value.BLOB!r}\nQ4={value.Q4!r}\nLAYOUTS={value.LAYOUTS!r}\n"
        + "\n".join(inspect.getsource(helper) for helper in helpers)
        + "\n" + value.packet_encoder() + f"\nexecute({code!r},{cases!r})\n"
    )


def compare(name, raw, saved_prompt, history):
    """Check the observed winners and route order at every saved position."""
    p = len(saved_prompt) // 48
    start = struct.Struct(f"<{1+p*48}i")
    row = struct.Struct("<49i288B")
    if len(raw) != start.size + (len(history) - 1) * row.size:
        raise ValueError(f"{name}: wrong observation length")
    first, *prefill = start.unpack_from(raw)
    if first != history[0].next_id or tuple(prefill) != saved_prompt:
        raise ValueError(f"{name}: prefill route or next ID mismatch")
    for step, (observed, expected) in enumerate(
            zip(row.iter_unpack(raw[start.size:]), history[1:], strict=True), 1):
        if observed[0] != expected.next_id:
            raise ValueError(f"{name}/{step}: next ID mismatch")
        for layer, actual in enumerate(expected.layers):
            if observed[1+4*layer:5+4*layer] != actual:
                raise ValueError(f"{name}/{step}/{layer}: actual top-four order mismatch")
            predicted = observed[49+24*layer:49+24*(layer+1)]
            if set(predicted) != set(range(24)):
                raise ValueError(f"{name}/{step}/{layer}: invalid ranking")
            yield name, step, layer, predicted, actual


def summarize(rows):
    limits = (1, 2, 4, 6, 8, 12)
    groups = defaultdict(list)
    for _, _, layer, predicted, actual in rows:
        positions = tuple(predicted.index(expert) + 1 for expert in actual)
        groups[str(layer)].append(positions)
        groups["all"].append(positions)
    result = {}
    for layer, positions in groups.items():
        n = len(positions)
        top4_hist = [0] * 5
        for ranks in positions:
            top4_hist[sum(r <= 4 for r in ranks)] += 1
        result[layer] = dict(
            records=n, top1_exact=sum(r[0] == 1 for r in positions),
            top4_order_exact=positions.count((1, 2, 3, 4)),
            top4_overlap_hist=top4_hist,
            topk={k: dict(hits=sum(r <= k for ranks in positions for r in ranks),
                          all_four=sum(max(ranks) <= k for ranks in positions),
                          actual_first=sum(ranks[0] <= k for ranks in positions),
                          any_hit=sum(min(ranks) <= k for ranks in positions))
                  for k in limits},
        )
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("broad", type=Path)
    parser.add_argument("parity", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=("a12", "body"))
    args = parser.parse_args()
    sys.path.insert(0, str(value.HERE.parents[2]))
    prompts, body_tape, _, body = value.controls(args.broad, args.parity)
    a12 = args.arm == "a12"
    if a12:
        base = args.parity / "value/a12"
        tape = (base / "routes.tsv").read_text()
        lengths = json.loads((base / "lengths.json").read_bytes())["v6"]
        history = value.validate(tape, lengths, prompts)
    else:
        tape, history = body_tape, body
    expected_steps = 2720 if a12 else 2673
    if sum(len(seq) - 1 for seq in history.values()) != expected_steps:
        raise ValueError("unexpected decode coverage")
    prefill = {}
    for line in tape.splitlines():
        fields = line.split("\t")
        if fields[0] == "STEP" and fields[4] == "0":
            prefill[fields[1]] = tuple(map(int, fields[7].split(",")))
    cases = [(name, prompt, [step.input_id for step in history[name][1:]])
             for name, prompt in prompts.items()]
    code = observe(a12_reader if a12 else value.body_reader, a12=a12)
    raw = subprocess.check_output(value.FLUX, input=wire(code, cases), text=True)
    metadata, samples = map(json.loads, raw.splitlines())
    if metadata != json.loads((args.parity / "body-planes.json").read_bytes()):
        raise ValueError("unexpected packet body")
    if list(prompts) != [name for name, _ in samples]:
        raise ValueError("unexpected replay record IDs")
    rows = [row for name, data in samples
            for row in compare(name, bytes.fromhex(data), prefill[name], history[name])]
    if len(rows) != expected_steps * 12:
        raise ValueError("unexpected ranking count")
    with (args.output / f"early-{args.arm}.tsv").open("w") as out:
        out.write("id\tstep\tlayer\tpredicted\n")
        for name, step, layer, predicted, _ in rows:
            out.write(f"{name}\t{step}\t{layer}\t" + ",".join(map(str, predicted)) + "\n")
    (args.output / f"metrics-{args.arm}.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")
    print(f"{args.arm}: {len(cases)} prompts, {expected_steps} decode rows, {len(rows)} verified rankings")


if __name__ == "__main__":
    main()


# Author · codex-01a2b8b2-33da-7662-b757-fa985195b01d · Codex GPT-6 · trial-dlq.12.45.24.64
