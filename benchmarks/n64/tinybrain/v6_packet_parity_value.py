"""Broad64 host sensitivity. Change only the packet reader's Q8_0 V activation."""
from argparse import ArgumentParser
import inspect
import json
from pathlib import Path
import subprocess
import sys

from active_experts import source
from v6_packet_parity import (BLOB, HERE, IMAGE_BYTES, LAYOUTS, MODEL, Q4, READER,
                              SCALE, VALUES, build, compile_probe, mixed_models, panel, v8_image)
from v6_packet_parity_body import body_reader, first_routes, packet_encoder
from v6_packet_parity_bytes import render, vocabulary
from v6_packet_parity_free import alignment, check, describe, validate, wire

FLUX = ["fleet-ssh", "flux", "/mnt/d/t64/lmeval-20261226/venv/bin/python", "-B", "-"]


def value_reader(reader):
    """Keep the packet body and the original reader's offset, row stride and output."""
    reader = body_reader(reader)

    def once(key, replacement):
        nonlocal reader
        if reader.count(key) != 1:
            raise ValueError("missing unique V hook: "+key)
        reader = reader.replace(key, replacement)

    anchor = "static int project_as("
    once(anchor, source("q8_head_dot.h", READER) + """
static int8_t value_codes[TILE][Q8_HEAD_COLUMNS];
static float value_scales[TILE][Q8_HEAD_BLOCK_COUNT];
static unsigned value_visits;
""" + anchor)
    anchor = "    const int stride = row_size(type, cols);"
    once(anchor, anchor + """
    if (type == Q8_0) {
        if (rows != KV || cols != D || stride != Q8_HEAD_ROW_BYTES ||
            count < 1 || count > TILE) abort();
        for (int t = 0; t < count; ++t) {
            if (jobs[t].in != tile[t].x || jobs[t].out != tile[t].attn.v) abort();
            q8_head_prepare(jobs[t].in, value_codes[t], value_scales[t]);
        }
        value_visits += count;
    }""")
    once("y = dot(row, jobs[t].in, cols);", """{
                        if (type != Q8_0) abort();
                        y = q8_head_dot(row, value_codes[t], value_scales[t]);
                        if (!isfinite(y)) abort();
                    }""")
    for line in ("    if (token<0 || position!=p || body_checks!=3*LAYERS) return 4;",
                 "        if (token<0 || position!=p+i) return 5;"):
        once(line, line.replace(") return", " || value_visits!=position*LAYERS) return"))
    return reader


def controls(broad, parent):
    records = panel((broad/"v6.tsv").read_text(), json.loads((broad/"lengths.json").read_bytes())["v6"])
    prompts = {k[1:]: v[0] for k, v in records.items()}
    if len(prompts) != 64:
        raise ValueError("incomplete Broad64")
    tape = (parent/"body-routes.tsv").read_text()
    lengths = json.loads((parent/"body-lengths.json").read_bytes())["v6"]
    baseline = validate(tape, lengths, prompts)
    ids = panel((parent/"body.tsv").read_text(), lengths)
    for key, seq in baseline.items():
        if ids["R"+key] != (prompts[key], tuple(step.next_id for step in seq)):
            raise ValueError("body IDs differ from input or route tape")
    return prompts, tape, lengths, baseline


def generate(prompts, output):
    probe = wire(prompts, value_reader, packet_encoder())
    raw = subprocess.check_output(FLUX, input=probe, text=True)
    metadata, samples = raw.splitlines()
    arm, rows = json.loads(samples)
    if arm != "body" or json.loads(metadata) != json.loads((output.parent/"body-planes.json").read_bytes()):
        raise ValueError("unexpected packet body")
    tape, _ = check(rows, prompts)
    output.mkdir(parents=True, exist_ok=True)
    (output/"routes.tsv").write_text(tape)
    (output/"lengths.json").write_text(json.dumps(dict(v6=[r for r, _ in rows]), indent=2)+"\n")
    print(describe(rows), flush=True)


def report(control, output, *, render_ids):
    prompts, before, base_lengths, base = control
    tape = (output/"routes.tsv").read_text()
    lengths = json.loads((output/"lengths.json").read_bytes())["v6"]
    after = validate(tape, lengths, prompts)
    predictions = {k: tuple(r.next_id for r in seq) for k, seq in after.items()}
    if render_ids:
        pieces = vocabulary({t for seq in predictions.values() for t in seq})
        (output/"value.tsv").write_text(render(prompts, predictions, pieces, lengths))
    if panel((output/"value.tsv").read_text(), lengths) != {
            "R"+k: (prompts[k], predictions[k]) for k in prompts}:
        raise ValueError("value tape IDs differ from routes")
    vs = alignment(base, after)
    stages, details = first_routes(before, tape, base, after)
    if sum(stages[k]["sets"] for k in ("first", "decode")) != vs["sets_changed"]:
        raise ValueError("inconsistent common-history comparison")
    score = dict(evidence="Free host arithmetic only", q4=Q4, q8=BLOB, reader=READER, scale=SCALE,
                 context=128, kv="FP16", sampling="greedy, first maximum, stops 1 or 7, no suppression",
                 change="V only: q8_head_prepare and q8_head_dot, 32-column FP32 activation scales",
                 body=describe([(r, None) for r in base_lengths]),
                 value=describe([(r, None) for r in lengths]), body_vs_value=vs, stages=stages,
                 coordinate="Zero-based [input row, layer] for prefill and omitted, [prediction, layer] otherwise.",
                 first_by_record=details)
    (output/"summary.json").write_text(json.dumps(score, indent=2)+"\n")
    return score


def matched_reader(transform):
    """Keep the first-query shortcut. Drive later steps with saved body IDs."""
    reader = transform(build(free=True))
    marker = "static int attention_rows("
    project = "    if (project_as(l->v, D, KV, jobs, count, Q8_0)) return -1;"
    if reader.count(marker) != 1 or reader.count(project) != 1:
        raise ValueError("no unique value projection")
    reader = reader.replace(marker, "static float x0[128][D], v0[128][KV];\n"+marker)
    reader = reader.replace(project, project+"""
    if (!layer) for (int i=0; i<count; ++i) {
        memcpy(x0[position+i],tile[i].x,sizeof x0[0]);
        memcpy(v0[position+i],tile[i].attn.v,sizeof v0[0]);
    }""")
    start = reader.index("    /* The ordinary last-query-only reader")
    end = reader.index("    return ferror(stdout)", start)
    return reader[:start]+"""
    int n;
    if (scanf("%d",&n)!=1 || n<1 || n+p>TB_CONTEXT || down_variant!=1) return 5;
    for (int i=0; i<n; ++i) {
        if (i) {
            int next;
            if (scanf("%d",&next)!=1 || tb_step(next)<0 || position!=p+i) return 6;
        }
        fwrite(head[0],sizeof head[0],1,stdout);
        fwrite(observed_routes[position-1],sizeof observed_routes[0],1,stdout);
    }
    fwrite(x0,sizeof x0[0],position,stdout);
    fwrite(v0,sizeof v0[0],position,stdout);
    for (int l=0; l<LAYERS; ++l) for (int h=0; h<KV_HEADS; ++h) {
        fwrite(keys[l][h],sizeof keys[l][h][0],position,stdout);
        fwrite(values[l][h],sizeof values[l][h][0],position,stdout);
    }
""" + reader[end:]


def split(raw, p, n):
    import numpy as np
    m = p+n-1
    width = 32000+12*4
    if len(raw) != n*width*4 + m*(768+256)*4 + 12*4*2*m*64*2:
        raise ValueError("wrong fixed-history output size")
    decisions = np.frombuffer(raw, "<i4", n*width).reshape(n, width)
    logits = decisions[:, :32000].view("<f4")
    routes = decisions[:, 32000:].reshape(n, 12, 4)
    x = np.frombuffer(raw, "<u4", m*768, n*width*4)
    v = np.frombuffer(raw, "<f4", m*256, n*width*4+x.nbytes)
    kv = np.frombuffer(raw, "<u2", offset=n*width*4+x.nbytes+v.nbytes).reshape(12, 4, 2, m, 64)
    if (not np.isfinite(logits).all() or not np.isfinite(v).all()
            or not np.isfinite(kv.view("<f2")).all() or routes.min()<0 or routes.max()>=24
            or (np.diff(np.sort(routes, axis=2), axis=2)==0).any()):
        raise ValueError("invalid fixed-history output")
    return logits, routes, x, v, kv


def differences(base, candidate, saved, common):
    import numpy as np
    a, b = base[0].argmax(axis=1), candidate[0].argmax(axis=1)
    if not np.array_equal(a, saved) or not np.array_equal(b[:len(common)], common):
        raise ValueError("fixed-history predictions differ from saved free histories")
    if not np.array_equal(base[2], candidate[2]) or not np.array_equal(base[4][0,:,0], candidate[4][0,:,0]):
        raise ValueError("layer-zero input or keys changed")
    def difference(x, y):
        d = x.astype(np.float64)-y
        return dict(size=x.size, absolute=float(np.abs(d).sum()), maximum=float(np.abs(d).max()),
                    squared=float(np.sum(d*d)), reference=float(np.sum(np.square(x, dtype=np.float64))))
    left, right = base[1], candidate[1]
    changes = (base[4]!=candidate[4]).sum(axis=(1, 3, 4))
    return dict(n=len(a), top1=int((a!=b).sum()), first=int(a[0]!=b[0]),
                ordered=int((left!=right).any(axis=2).sum()),
                sets=int((np.sort(left, axis=2)!=np.sort(right, axis=2)).any(axis=2).sum()),
                k=int(changes[:,0].sum()), v=int(changes[:,1].sum()), v0_changed=int(changes[0,1]),
                v0=difference(base[3], candidate[3]), logits=difference(base[0], candidate[0]))


def measure(codes, histories):
    from concurrent.futures import ThreadPoolExecutor
    q4 = MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))
    with v8_image(q4, MODEL) as (image, fd):
        planes = pack_body(image)
        programs = [compile_probe(code) for code in codes]
        def worker(case):
            prompt, saved, common = case
            p, n = len(prompt), len(saved)
            data = " ".join(map(str, [p, *prompt, n, *saved[:-1]])).encode()
            def invoke(exe):
                raw = subprocess.check_output(
                    ["nice", "-n", "10", f"/proc/self/fd/{exe}", str(image), "1", str(planes)],
                    input=data, pass_fds=(exe, fd, planes))
                return split(raw, p, n)
            return differences(*(invoke(exe) for exe in programs), saved, common)
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                print(json.dumps(list(pool.map(worker, histories)), allow_nan=False))
        finally:
            for item in [planes, *programs]:
                os.close(item)


def aggregate(rows):
    result = {k: sum(r[k] for r in rows) for k in
              ("n", "top1", "first", "ordered", "sets", "k", "v", "v0_changed")}
    for field in ("v0", "logits"):
        sums = {k: sum(r[field][k] for r in rows) for k in ("size", "absolute", "squared", "reference")}
        result[field] = dict(size=sums["size"], mae=sums["absolute"]/sums["size"],
                             maximum=max(r[field]["maximum"] for r in rows),
                             relative_rms=(sums["squared"]/sums["reference"])**0.5)
    return result


def matched(control, output, score):
    prompts, _, _, base = control
    ids = panel((output/"value.tsv").read_text(), json.loads((output/"lengths.json").read_bytes())["v6"])
    histories = []
    for name, seq in base.items():
        changed = score["first_by_record"][name]["first_changed_prediction"]
        common = len(seq) if changed is None else changed+1
        histories.append((prompts[name], [r.next_id for r in seq], ids["R"+name][1][:common]))
    codes = [matched_reader(f) for f in (body_reader, value_reader)]
    probe = ("import json,os,struct,subprocess,sys\nfrom pathlib import Path\nfrom contextlib import contextmanager\n"
             +f"IMAGE_BYTES={IMAGE_BYTES}\nVALUES={VALUES!r}\nMODEL=Path({str(MODEL)!r})\n"
             +f"BLOB={BLOB!r}\nQ4={Q4!r}\nLAYOUTS={LAYOUTS!r}\n"
             +"\n".join(inspect.getsource(f) for f in
                       (compile_probe, mixed_models, v8_image, split, differences, measure))
             +"\n"+packet_encoder()+f"\nmeasure({codes!r},{histories!r})\n")
    raw = subprocess.check_output(FLUX, input=probe, text=True)
    metadata, samples = map(json.loads, raw.splitlines())
    if metadata != json.loads((output.parent/"body-planes.json").read_bytes()) or len(samples)!=len(prompts):
        raise ValueError("unexpected matched packet output")
    totals = aggregate(samples)
    if totals["n"] != score["body"]["generated"] or totals["first"] != score["body_vs_value"]["changed_first"]:
        raise ValueError("matched decision coverage changed")
    result = dict(history="body", records=len(samples), totals=totals,
                  per_record=dict(zip(prompts, samples, strict=True)))
    (output/"matched.json").write_text(json.dumps(result, indent=2)+"\n")
    print(totals)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2]))
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("broad", type=Path)
    parser.add_argument("output", type=Path, help="value subdirectory of the body results")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--summary-only", action="store_true")
    action.add_argument("--render-only", action="store_true")
    action.add_argument("--matched-only", action="store_true", help="force saved body histories on both readers")
    args = parser.parse_args()
    control = controls(args.broad, args.output.parent)
    if not args.summary_only and not args.render_only and not args.matched_only:
        generate(control[0], args.output)
    score = report(control, args.output, render_ids=not args.summary_only and not args.matched_only)
    print(score["body_vs_value"])
    if args.matched_only:
        matched(control, args.output, score)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.48
