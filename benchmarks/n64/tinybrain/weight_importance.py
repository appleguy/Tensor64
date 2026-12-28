"""Measure importance-weighted Q4_K experts on the V8 PC path, entirely in RAM.

On Studio, pipe the pinned 256 short-finish JSONL records to stdin. Only
their user text is used. The two held TSVs supply IDs and questions; their
rubrics remain on Studio. Output files must be in a fresh result directory.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

F16_BLOB = "560fefef1957b50e65232a82e7d275c84137bfe0904d6952bfd5a303689c4954"
PRACTICE_SHA = "c286a6a8032232612dec998fb2b6f53f909f32c2a8b64a469c18168aa6eab5c0"
PRACTICE_N = 128
Q4_SLICE = 768*512//256*144


def practice(lines):
    prompts = []
    for line in lines:
        prompt = json.loads(line)["prompt"]
        text = prompt.removeprefix("Question: ").removesuffix("\nAnswer:")
        if prompt != "Question: "+text+"\nAnswer:" or len(text.splitlines()) != 1:
            raise ValueError("Expected one complete practice turn")
        prompts.append(text)
    data = "".join(p+"\n" for p in prompts)
    if len(set(prompts)) != 256 or subprocess.check_output(
            ["zhash", "-"], input=data, text=True).split()[0] != PRACTICE_SHA:
        raise ValueError("Wrong practice questions")
    return data


def moments(src, fp16, data, flags):
    """Read the 36 per-projection, per-expert sum-of-squares arrays from a RAM fd."""
    import numpy as np
    fd = os.memfd_create("moments")
    matrices, counts, skipped_rows = {}, {}, []
    try:
        result = execute(src, [fp16, str(fd), str(PRACTICE_N)], data, 1, [fd], flags)
        for line in result.splitlines():
            tag, *parts = line.split("\t")
            if tag == "SKIP":
                skipped_rows.append(int(parts[0]))
                continue
            if tag == "CAL":
                used, tokens, skipped, longest = map(int, parts)
                continue
            name, width, offset, *numbers = parts
            n = int(width)
            if tag != "INPUT" or name in counts or n not in (512, 768):
                raise ValueError("Wrong tensor in imatrix")
            counts[name] = list(map(int, numbers))
            raw = os.pread(fd, 24*n*4, int(offset))
            x = np.frombuffer(raw, dtype=np.float32).reshape(24, n)
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError(name)
            matrices[name] = x
    finally:
        os.close(fd)
    if used != PRACTICE_N or longest >= 128 or len(matrices) != 36:
        raise ValueError("Incomplete FP16 calibration")
    for layer in range(12):
        groups = [counts[f"blk.{layer}.ffn_{kind}_exps.weight"] for kind in ("gate", "up", "down")]
        if groups[0] != groups[1] or groups[0] != groups[2]:
            raise ValueError("Inconsistent layer routing")
        if len(groups[0]) != 24 or sum(groups[0]) != tokens*4 or min(groups[0]) < 0:
            raise ValueError("Wrong expert counts")
    return matrices, dict(counts=counts, tokens=tokens, used=used, skipped=skipped,
                          skipped_indices=skipped_rows, longest=longest)


def scale_exceptions(data):
    """Count unrepresentable inputs to the positive-normal fast half converter."""
    import numpy as np
    blocks = np.frombuffer(data, dtype="<u2").reshape(-1, 72)
    result = {}
    for i, key in enumerate(("d", "dmin")):
        half = blocks[:,i]
        other = half[(half < 0x0400) | (half > 0x7bff)]
        result[key] = Counter(f"0x{int(v):04x}" for v in other)
    return result


def quantizer(llama):
    import numpy as np
    quantize = ct.CDLL(str(llama/"build/bin/libggml-base.so")).ggml_quantize_chunk
    quantize.argtypes = (ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64,
                         ct.c_int64, ct.c_int64, ct.c_void_p)
    quantize.restype = ct.c_size_t

    def quantize_expert(dtype, values, weights):
        m, n = values.shape
        if not values.flags.c_contiguous or values.dtype != np.float32 or n*m != 768*512:
            raise ValueError("Unexpected expert matrix")
        ptr = None
        if weights is not None:
            if (weights.shape != (n,) or not weights.flags.c_contiguous or weights.dtype != np.float32
                    or not np.isfinite(weights).all() or not (weights > 0).any()):
                raise ValueError("Invalid expert importance")
            ptr = weights.ctypes.data
        packed = np.empty(Q4_SLICE, dtype=np.uint8)
        if quantize(int(dtype), values.ctypes.data, packed.ctypes.data, 0, m, n, ptr) != Q4_SLICE:
            raise ValueError("Q4_K packed size mismatch")
        return packed
    return quantize_expert


def reweight(paths, target, fd, arrays, stats, llama, workers):
    """Write only affected expert slices into the private V8 memfd."""
    import numpy as np
    from gguf import GGUFReader
    quantize = quantizer(llama)
    readers = {k: GGUFReader(str(paths[k])) for k in ("Q4", "Q8", "F16")}
    src = {k: {t.name: t for t in r.tensors} for k, r in readers.items()}
    mixed = GGUFReader(str(target))
    dest = {t.name: t for t in mixed.tensors}
    affected = [name for name, t in dest.items()
                if "_exps." in name and t.tensor_type.name == "Q4_K"]
    if len(affected) != 30 or not os.path.samefile(target, f"/proc/self/fd/{fd}"):
        raise ValueError("Expect the V8 RAM descriptor and 30 Q4_K tensors")

    def pack(name):
        t = dest[name]
        source = src["F16"][name]
        shape = tuple(map(int, t.shape))
        n, m, experts = shape
        if (source.tensor_type.name != "F16" or source.data.shape != (24, m, n)
                or t.n_bytes != 24*Q4_SLICE or experts != 24 or arrays[name].shape != (24,n)):
            raise ValueError("Unexpected expert layout")
        original = src["Q4"][name].data.reshape(24, -1)
        if not np.array_equal(t.data.reshape(24, -1), original):
            raise ValueError("V8 controls must start with publisher Q4_K")
        report = dict(matched=0, changed=0, uncovered=[], d=Counter(), dmin=Counter())
        for expert, count in enumerate(stats["counts"][name]):
            x = source.data[expert].astype(np.float32, order="C")
            ref = quantize(t.tensor_type, x, None)
            if not np.array_equal(ref, original[expert]):
                # Never reuse saved controls from a non-equivalent baseline.
                raise ValueError(f"Unweighted byte mismatch at {name} expert {expert}")
            report["matched"] += 1
            if count:
                importance = arrays[name][expert] / np.float32(count)
                packed = quantize(t.tensor_type, x, importance)
                report["changed"] += int(not np.array_equal(ref, packed))
                offset = t.data_offset + expert*Q4_SLICE
                if os.pwrite(fd, packed, offset) != Q4_SLICE:
                    raise OSError("Short expert write")
            else:
                packed = ref
                report["uncovered"].append(expert)
            for field, exc in scale_exceptions(packed).items():
                report[field].update(exc)
        return name, report

    with ThreadPoolExecutor(max_workers=workers) as pool:
        stats["tensors"] = dict(pool.map(pack, affected))
    for name, t in dest.items():
        if name not in affected:
            ref = src["Q8" if ".attn_v.weight" in name else "Q4"][name]
            if ref.tensor_type != t.tensor_type or not np.array_equal(t.data, ref.data):
                raise ValueError("Change outside the target tensors: "+name)
    if os.fstat(fd).st_size != stats["layout"]["bytes"]:
        raise ValueError("Model size changed")


def run_importance(capture, affine_src, practice_data, evaluation, workers):
    llama = Path.home()/"llama.cpp"
    version = subprocess.check_output(["git","--no-optional-locks","-C",llama,
                                       "rev-parse","HEAD"], text=True).strip()
    if version != LLAMA_PIN:
        raise ValueError(version)
    paths = {k:MODEL.with_name(MODEL.name.replace("Q8_0", kind)) for k,kind in (
        ("Q4","Q4_K_M"), ("F16","F16"), ("Q8","Q8_0"))}
    pins = dict(Q4=Q4, Q8=BLOB, F16=F16_BLOB)
    for name, location in paths.items():
        if subprocess.check_output(["zhash",location],text=True).split()[0] != pins[name]:
            raise ValueError(location)
    flags = ["-march=native", "-ffp-contract=off", f"-I{llama}/ggml/src"]
    began = time.monotonic()
    arrays, stats = moments(capture, paths["F16"], practice_data, flags)
    calibrated = time.monotonic()
    models, layouts, fds = mixed_models(paths, ["V8"])
    def decode(rows):
        data = "".join(f"{k}\t{v}\n" for k,v in rows.items())
        return execute(affine_src, [models["V8"],"request-routes"], data,
                       workers, fds, flags)
    try:
        stats.update(layout=layouts["V8"], weights=pins, llama=version, revision=REVISION,
                     practice=PRACTICE_SHA, calibration_seconds=calibrated-began)
        if stats["layout"]["swaps"] != [f"blk.{i}.attn_v.weight" for i in range(12)]:
            raise ValueError("Expected exactly twelve Q8 V projections")
        # Existing affine grades and answers cover the 128 short questions.
        ordinary = {k:v for k,v in evaluation.items() if k.startswith("v32-")}
        base = decode(ordinary)
        before = time.monotonic()
        reweight(paths, models["V8"], fds[0], arrays, stats, llama, workers)
        packed = time.monotonic()
        updated = decode(evaluation)
        end = time.monotonic()
        stats.update(ordinary_control_seconds=before-calibrated, packing_seconds=packed-before,
                     weighted_seconds=end-packed)
        print(json.dumps(dict(stats=stats, reference=base, weighted=updated)))
    finally:
        for fd in fds:
            os.close(fd)


def split_routes(text, ids):
    prompts, outputs, steps = {}, {}, {}
    answers = []
    for line in text.splitlines():
        tag, key, *parts = line.split("\t")
        if tag == "STEP":
            i, predicted, route = parts
            bucket = steps.setdefault(key, [])
            if len(bucket) != int(i):
                raise ValueError("Missing or duplicate route")
            bucket.append((int(predicted), route))
        else:
            if tag == "PROMPT":
                prompts[key] = [int(x) for x in parts[0].split(",")]
            elif tag == "OUT":
                outputs[key] = [int(x) for x in parts[0].split(",")]
            elif tag not in ("BYTES","STAT"):
                raise ValueError(tag)
            answers.append(line)
    if set(ids) != prompts.keys() or prompts.keys() != outputs.keys() or steps.keys() != prompts.keys():
        raise ValueError("Missing free generation")
    routes = []
    for key in ids:
        prompt, reply = prompts[key], outputs[key]
        if [p for p,_ in steps[key]] != reply or len(prompt)+len(reply)>128:
            raise ValueError("Mismatched route history")
        for i,(predicted,route) in enumerate(steps[key]):
            used = len(prompt) if i==0 else 1
            values = list(map(int,route.split(",")))
            if len(values) != used*48 or min(values)<0 or max(values)>=24:
                raise ValueError("Bad layer, expert or position count")
            token = prompt[-1] if i==0 else reply[i-1]
            routes.append(f"STEP\t{key}\t4\tfree\t{i}\t{token}\t{predicted}\t{route}")
    return "\n".join(answers)+"\n", "\n".join(routes)+"\n"


def launch(data, questions, workers):
    root = Path(__file__).parent
    def code(name):
        return (root/name).read_text().rsplit('\nif __name__ == "__main__":',1)[0]
    payload = "\n".join(code(name) for name in (
        "active_experts.py","weight_pair.py","weight_mix.py","weight_affine.py","weight_importance.py"))
    sources = [code(f).replace('#include "weight_pair.cpp"',code("weight_pair.cpp"))
               for f in ("weight_importance.cpp","weight_affine.cpp")]
    payload += f"\nrun_importance(*{sources!r}, {data!r}, {questions!r}, {workers})\n"
    result = subprocess.check_output(["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python",
                                      "-B","-"],input=payload,text=True)
    return json.loads(result)


if __name__ == "__main__":
    from weight_affine import read_requests
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", required=True, type=Path)
    parser.add_argument("--ordinary", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=range(1,5))
    args = parser.parse_args()
    old, new = (read_requests(p.read_text()) for p in (args.confirm, args.ordinary))
    if (len(old)!=128 or len(new)!=32 or any(k.startswith("v32-") for k in old)
            or any(not k.startswith("v32-") for k in new)):
        parser.error("Require the two disjoint prompt sets")
    rows = {**old, **new}
    inputs = practice(sys.stdin)
    if set(inputs.splitlines()).intersection(rows.values()):
        parser.error("Calibration/test overlap")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out/p).exists() for p in ("summary.json","reference.tsv","weighted.tsv",
                                         "reference-routes.tsv","weighted-routes.tsv")):
        parser.error("Select a fresh output directory")
    result = launch(inputs, rows, args.workers)
    for arm, selected in (("reference", new), ("weighted", rows)):
        generated, routes = split_routes(result[arm], selected)
        (args.out/(arm+".tsv")).write_text(generated)
        (args.out/(arm+"-routes.tsv")).write_text(routes)
    (args.out/"summary.json").write_text(json.dumps(result["stats"],indent=2)+"\n")

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
