"""Run the bounded expert-count pilot in memory on Flux.

Invoke the local entry from the workspace. Only the native source is sent
to Flux. Inputs and comparison with the saved native trace stay on Flux.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


DIRECTORY = Path("/mnt/d/t64/tbb360-oracle-20261226")
REVISION = "97075ade5107b384c1587ae6365dc40ecb754d72"
BLOB = "de98dd608aa353f24a2811cb0b543602713f177471e5509c9c46dd84cebddcca"
REPO = "nkthebass--tinybrainbot-360m-a75m-v6-think"
MODEL = (Path(f"/mnt/d/t64/hf/hub/models--{REPO}/snapshots") / REVISION
         / "tinybrainbot-360m-a75m-v6-think-Q8_0.gguf")
STOP = (1, 7)
BASE = ("sky", "E1", "E2", "E3", "E4", "E5", "E6")
POLICIES = (3, 2, 95)
EXPERT_MAC = 3 * 768 * 512
EXPERT_BYTES = EXPERT_MAC * 34 // 32
ROUTER_MAC = 12 * 24 * 768
METRICS = ("positions", "expert_calls", "expert_bundles", "requested_bytes", "reads",
           "sector_bytes", "sector_reads")
WORK = (*METRICS, "expert_mac", "expert_payload", "router_mac")


def source(name, ref):
    """Inline only quoted includes within the existing tinybrain source dir."""
    if ref:
        value = subprocess.check_output(
            ["git", "-C", str(Path(__file__).parents[3]), "show",
             f"{ref}:benchmarks/n64/tinybrain/{name}"], text=True)
    else:
        value = Path(__file__).with_name(name).read_text()
    return re.sub(r'^#include "([a-zA-Z0-9_.]+)"$',
                  lambda match: source(match[1], ref), value, flags=re.MULTILINE)


def compile_probe(build, sanitize=False):
    obj = os.memfd_create("active-experts.o")
    exe = os.memfd_create("active-experts")
    obj_name, exe_name = f"/proc/self/fd/{obj}", f"/proc/self/fd/{exe}"
    checks = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if sanitize else []
    try:
        subprocess.run(["cc", "-std=c11", "-O3", "-ffp-contract=off", "-fno-fast-math",
                        "-pipe", *checks, "-x", "c", "-", "-c", "-o", obj_name],
                       input=build.encode(), pass_fds=(obj,), check=True)
        subprocess.run(["cc", *checks, "-o", exe_name, obj_name, "-lm"],
                       pass_fds=(obj, exe), check=True)
    except BaseException:
        os.close(exe)
        raise
    finally:
        os.close(obj)
    return exe


def decode(exe, prompt, policy, gold=None):
    rows = [prompt]
    if gold is not None:
        rows.append(gold)
    data = "".join(f"{len(ids)} " + " ".join(map(str, ids)) + "\n" for ids in rows)
    raw = subprocess.check_output(
        ["nice", "-n", "10", f"/proc/self/fd/{exe}", str(MODEL), str(policy),
         "free" if gold is None else "matched"], input=data, text=True, pass_fds=(exe,))
    result = []
    for line in raw.splitlines():
        *fields, routes, piece = line.split("\t")
        token, next_id, *counts = map(int, fields)
        result.append(dict(zip(METRICS, counts), token=token, next_id=next_id,
                           routes=routes, piece=piece))
    return result


def accepted():
    oracle = json.loads((DIRECTORY / "oracle-showcase.json").read_text())
    if oracle["gguf_sha256"] != BLOB or MODEL.resolve(strict=True).name != BLOB:
        raise ValueError("wrong checkpoint identity")
    inputs = {row["name"]: row for row in oracle["results"]}
    traces = {name: [] for name in BASE}
    with (DIRECTORY / "bram-v6.tsv").open() as file:
        for line in file:
            row = line.rstrip("\n").split("\t")
            label, name, precision, mode = row[:4]
            if label != "STEP" or precision != "8" or mode != "free":
                raise ValueError("wrong accepted control format")
            if int(row[4]) != len(traces[name]):
                raise ValueError("out-of-order accepted control")
            traces[name].append(row)
    if not all(traces.values()) or set(inputs) != set(BASE):
        raise ValueError("wrong accepted panel")
    return inputs, traces


def verify_control(name, rows, saved):
    if len(rows) != len(saved):
        raise ValueError(f"{name}: native length {len(rows)} versus {len(saved)}")
    for step, (new, old) in enumerate(zip(rows, saved, strict=True)):
        fields = ("token", "next_id", "requested_bytes", "reads", "sector_bytes", "sector_reads")
        for key, at in zip(fields, (5, 6, 8, 9, 10, 11), strict=True):
            if new[key] != int(old[at]):
                raise ValueError(f"{name} {step}: native {key} {new[key]} versus {old[at]}")
        if new["routes"] != old[7]:
            raise ValueError(f"{name} {step}: native routes differ")


def counts(rows):
    data = {metric: sum(x[metric] for x in rows) for metric in METRICS}
    return dict(data, expert_mac=data["expert_calls"] * EXPERT_MAC,
                expert_payload=data["expert_bundles"] * EXPERT_BYTES,
                router_mac=data["positions"] * ROUTER_MAC)


def summarize(rows, gold, free):
    if not rows:
        raise ValueError("empty decode")
    ids = [row["next_id"] for row in rows]
    common = min(len(ids), len(gold))
    differences = [i for i in range(common) if ids[i] != gold[i]]
    if not free and len(ids) != len(gold):
        raise ValueError("missing forced-history outputs")
    report = dict(steps=len(ids), first_difference=differences[0] if differences else
                  (common if len(ids) != len(gold) else None),
                  prefill=counts(rows[:1]), decode=counts(rows[1:]))
    if free:
        report.update(stop=ids[-1] if ids[-1] in STOP else None,
                      exact=ids == gold, reply=bytes.fromhex("".join(
                          row["piece"] for row in rows)).decode("utf-8", "replace"))
    else:
        report.update(changed=len(differences), prefill_changed=int(0 in differences))
    return report


def aggregate(pilot):
    """Paired work uses native history. Free work includes length changes."""
    panel = list(pilot["panel"].values())
    metrics = {"prompts": len(panel), "native.verified_steps": sum(
        row["native"]["steps"] for row in panel)}

    def total(tag, phase, runs):
        for key in WORK:
            metrics[f"{tag}.{phase}.{key}"] = sum(run[phase][key] for run in runs)

    for phase in ("prefill", "decode"):
        total("native", phase, [row["native"] for row in panel])
    for mode in map(str, POLICIES):
        prefix = f"route{mode}"
        matched = [row[mode]["matched"] for row in panel]
        free = [row[mode]["free"] for row in panel]
        for phase in ("prefill", "decode"):
            total(f"{prefix}.matched", phase, matched)
            total(f"{prefix}.free", phase, free)
        metrics.update({
            f"{prefix}.changed": sum(run["changed"] for run in matched),
            f"{prefix}.prefill_changed": sum(run["prefill_changed"] for run in matched),
            f"{prefix}.free_exact": sum(run["exact"] for run in free),
            f"{prefix}.free_eos": sum(run["stop"] is not None for run in free),
            f"{prefix}.free_steps": sum(run["steps"] for run in free),
            f"{prefix}.free_stop_changed": sum(
                (run["steps"], run["stop"]) != (row["native"]["steps"], row["native"]["stop"])
                for run, row in zip(free, panel, strict=True)),
        })
    return metrics


def remote(build, names, sanitize):
    inputs, traces = accepted()
    exe = compile_probe(build, sanitize)
    try:
        panel = {}
        for name in names:
            prompt, saved = inputs[name]["prompt_ids"], traces[name]
            native = decode(exe, prompt, 4)
            verify_control(name, native, saved)
            gold = [row["next_id"] for row in native]
            row = dict(question=inputs[name]["question"], native=summarize(native, gold, True))
            for mode in POLICIES:
                row[str(mode)] = {
                    "matched": summarize(decode(exe, prompt, mode, gold), gold, False),
                    "free": summarize(decode(exe, prompt, mode), gold, True),
                }
            panel[name] = row
            print(f"Verified native and completed all arms for {name}", file=sys.stderr, flush=True)
        print(json.dumps(dict(revision=REVISION, native_control="bram-v6.tsv", panel=panel),
                         ensure_ascii=False, separators=(",", ":")))
    finally:
        os.close(exe)


def self_test(build):
    exe = compile_probe(build, sanitize=True)
    try:
        subprocess.run([f"/proc/self/fd/{exe}"], pass_fds=(exe,), check=True)
    finally:
        os.close(exe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", help="read all C source from this Git revision")
    parser.add_argument("--prompts", nargs="+", choices=BASE, default=BASE)
    parser.add_argument("--sanitize", action="store_true", help="enable UBSan")
    parser.add_argument("--self-test", action="store_true", help="test the route hook without GGUF reads")
    parser.add_argument("--summarize", type=Path, help="aggregate an existing pilot JSON locally")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(aggregate(json.loads(args.summarize.read_text())), indent=2, sort_keys=True))
        return
    entry = "test_active_experts.c" if args.self_test else "active_experts.c"
    build = source(entry, args.ref) + source("vocab.c", args.ref)
    driver = Path(__file__).read_text().rsplit('\nif __name__ == "__main__":', 1)[0]
    call = (f"self_test({build!r})" if args.self_test else
            f"remote({build!r}, {args.prompts!r}, {args.sanitize!r})")
    payload = driver + "\n" + call + "\n"
    subprocess.run(["fleet-ssh", "flux", "python3", "-B", "-"],
                   input=payload.encode(), check=True)


if __name__ == "__main__":
    main()

# Author · tensor64-console-active-experts · Codex GPT-6 · 01a2b940-b277-7f71-b448-cd0915ad0de2 · trial-dlq.12.45.11.17
