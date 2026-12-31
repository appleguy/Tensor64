#!/usr/bin/env python3
"""Check the C implementation against the golden PyTorch outputs.

Builds check_main from haidass.c, runs it on the prompts from golden.json,
reads the binary captures, and compares with golden.npz. Prints one line
per prompt: tokens matched / 32, the largest absolute logit difference
over the captured positions, and the first layer whose residual differs
by more than 1e-2 (or "none"). Passes when all generated tokens match
and the largest logit difference is below 0.02.

Usage (run on flux; BIG_DIR holds haidass-f32.bin and the golden files):
  python3 check.py [SRC_DIR] [BIG_DIR]
SRC_DIR defaults to this script's directory; BIG_DIR defaults to
/mnt/d/t64/haidass-n64-20261230.
"""
import json
import os
import subprocess
import sys

import numpy as np

VOCAB = 36864
N_LAYERS = 31
HIDDEN = 512


def main():
    src_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    big_dir = sys.argv[2] if len(sys.argv) > 2 else "/mnt/d/t64/haidass-n64-20261230"
    with open(os.path.join(big_dir, "golden.json")) as f:
        golden = json.load(f)
    prompts_path = os.path.join(big_dir, "prompts.txt")
    with open(prompts_path, "w") as f:
        for p in golden["prompts"]:
            f.write(" ".join(str(i) for i in p["prompt_ids"]) + "\n")
    exe = os.path.join(big_dir, "check_main")
    subprocess.run(["gcc", "-O2", "-std=c11", "-Wall", "-Wextra",
                    "-o", exe,
                    os.path.join(src_dir, "check_main.c"),
                    "-lm"], check=True)
    subprocess.run([exe, os.path.join(big_dir, "haidass-f32.bin"),
                    prompts_path, os.path.join(big_dir, "c_results.bin")],
                   check=True)
    with open(os.path.join(big_dir, "c_results.bin"), "rb") as f:
        data = f.read()
    npz = np.load(os.path.join(big_dir, "golden.npz"))
    off = 0
    all_ok = True
    for pi, p in enumerate(golden["prompts"]):
        n_gen, n_capture = np.frombuffer(data, dtype="<i4", count=2, offset=off).tolist()
        off += 8
        c_gen = np.frombuffer(data, dtype="<i4", count=n_gen, offset=off).tolist()
        off += 4 * n_gen
        matched = sum(1 for a, b in zip(c_gen, p["generated_ids"]) if a == b)
        max_logit_diff = 0.0
        first_bad_layer = None
        for k in range(n_capture):
            c_logits = np.frombuffer(data, dtype="<f4", count=VOCAB, offset=off).astype(np.float64)
            off += 4 * VOCAB
            c_resid = np.frombuffer(data, dtype="<f4",
                                    count=N_LAYERS * HIDDEN, offset=off).reshape(N_LAYERS, HIDDEN)
            off += 4 * N_LAYERS * HIDDEN
            g_logits = npz[f"logits_{pi}_{k}"]
            max_logit_diff = max(max_logit_diff, float(np.max(np.abs(c_logits - g_logits))))
            if first_bad_layer is None:
                for layer in range(N_LAYERS):
                    if np.max(np.abs(c_resid[layer] - npz[f"resid_{pi}_{k}_{layer}"])) > 1e-2:
                        first_bad_layer = layer
                        break
        ok = matched == len(p["generated_ids"]) and max_logit_diff < 0.02
        if not ok:
            all_ok = False
        print(f"prompt {pi}: tokens matched {matched}/{len(p['generated_ids'])} "
              f"(generated {n_gen}), max |logit diff| {max_logit_diff:.6f}, "
              f"first layer resid diff > 1e-2: {first_bad_layer if first_bad_layer is not None else 'none'}")
    print("PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
