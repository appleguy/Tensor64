"""Calibrate W4 input second moments for an n1z/n1lr-family checkpoint.

Reads the resolved CPU settings before importing trainer_core.l1.model.
Supports the hybrid expert form: gate/up/down per-expert Hessians plus the
shared up_shared projection Hessian per core layer.

CPU only. Writes an uncompressed npz with:
  module_keys, cnt_mod, H_mod_<i>  (all W4 nn.Linear modules except routers)
  H_final, cnt_final               (post-final-norm hidden, used for embedding)
  embed_freq                       (token frequency over vocab)
  H_exp_gate/H_exp_up/H_exp_down, cnt_exp_*  (per layer, expert)
  up_shared_keys, H_up_shared, cnt_up_shared  (per core layer)

For the two-source "0 xdown=1 attention=1" recipe, --mix-side web or qa
writes only the moments used from that source. Merge with mix_calib.py.
The default remains the standalone full archive.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def load_rows(path, context):
    rows = np.load(path, mmap_mode="r")
    if rows.ndim != 3 or rows.shape[1] < 4 or rows.shape[2] != context:
        raise ValueError(
            f"Expected token, label, segment and position channels with context {context}"
        )
    return rows[:, :4, :]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, type=Path)
    ap.add_argument("--run-meta", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--row-start", type=int, required=True)
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mix-side", choices=("web", "qa"), default=None)
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args(argv)
    web = args.mix_side != "qa"
    qa = args.mix_side != "web"

    meta = json.loads(Path(args.run_meta).read_text(encoding="utf-8"))
    rows = load_rows(args.data, meta["ctx"])
    if (
        args.rows <= 0
        or not 0 <= args.row_start <= len(rows) - args.rows
        or args.batch <= 0
    ):
        raise ValueError("Invalid calibration row window or batch size")
    env = meta["env"]
    for key in tuple(os.environ):
        if key.startswith("T64_"):
            del os.environ[key]
    os.environ.update(env, CUDA_VISIBLE_DEVICES="", KERAS_BACKEND="torch")
    print("env", env, file=sys.stderr, flush=True)
    torch_threads = int(args.threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(torch_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(torch_threads))

    import torch
    from torch.nn import functional as F

    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)

    sys.path.insert(0, str(args.tree.resolve()))
    import trainer_core.l1.model as M
    from trainer_core.l1.model import (
        EXPERT_FORM,
        EXPERT_HIDDEN,
        EXPERTS,
        HYBRID_SHARED,
        R1,
        WIDTH,
    )

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
    model = R1(
        gqa=meta["gqa"], grouped=False, backend="torch", refinement=meta["refinement"]
    )
    model.load_state_dict(state["model"])
    model.eval()
    del state

    # W4 linear modules: every nn.Linear except the 5 core routers.
    mod_keys = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and not name.endswith(".router"):
            mod_keys[id(mod)] = name + ".weight"
    keys = sorted(mod_keys.values())
    print(
        f"linear W4 keys {len(keys)} expert_form={EXPERT_FORM} experts={EXPERTS} "
        f"hidden={EXPERT_HIDDEN} hybrid_shared={HYBRID_SHARED} width={WIDTH}",
        file=sys.stderr,
        flush=True,
    )
    H_mod = {}
    cnt_mod = {}
    for k in keys:
        if qa if "attention" in k else web:
            w = model.get_parameter(k)
            H_mod[k] = np.zeros((w.shape[1], w.shape[1]), dtype=np.float32)
        cnt_mod[k] = 0

    H_final = np.zeros((WIDTH, WIDTH), dtype=np.float32)
    cnt_final = [0]

    H_gate = np.zeros((5, EXPERTS, WIDTH, WIDTH), dtype=np.float32) if web else None
    H_up = np.zeros((5, EXPERTS, WIDTH, WIDTH), dtype=np.float32) if web else None
    H_down = (
        np.zeros((5, EXPERTS, EXPERT_HIDDEN, EXPERT_HIDDEN), dtype=np.float32)
        if qa
        else None
    )
    cnt_gate = np.zeros((5, EXPERTS), dtype=np.int64)
    cnt_up = np.zeros((5, EXPERTS), dtype=np.int64)
    cnt_down = np.zeros((5, EXPERTS), dtype=np.int64)
    use_hybrid = EXPERT_FORM in ("hybrid", "hybridpass")
    if use_hybrid and web:
        H_up_shared = np.zeros((5, WIDTH, WIDTH), dtype=np.float32)
        cnt_up_shared = np.zeros(5, dtype=np.int64)
    else:
        H_up_shared = None
        cnt_up_shared = None
    gate_map = {id(layer.gate): i for i, layer in enumerate(model.core)}

    def hook_factory(key):
        def hook(module, inputs):
            x = inputs[0]
            if x is None or x.numel() == 0:
                return
            if key not in H_mod:
                # The merged file retains the first pass's counts even for
                # attention matrices whose moments come from the other pass.
                cnt_mod[key] += x.numel() // x.shape[-1]
                return
            x = x.detach().float()
            if x.ndim > 2:
                x = x.reshape(-1, x.shape[-1])
            x = x.contiguous()
            x64 = x.double()
            G = (x64.T @ x64).numpy().astype(np.float32)
            H_mod[key] += G
            cnt_mod[key] += int(x.shape[0])

        return hook

    handles = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and not name.endswith(".router"):
            handles.append(
                mod.register_forward_pre_hook(hook_factory(name + ".weight"))
            )

    orig_norm = M.norm

    def capture_norm(x, weight):
        y = orig_norm(x, weight)
        if web and weight is model.final_gain:
            yf = y.detach().float()
            if yf.ndim > 2:
                yf = yf.reshape(-1, yf.shape[-1])
            y64 = yf.double()
            H_final.__iadd__((y64.T @ y64).numpy().astype(np.float32))
            cnt_final[0] += int(yf.shape[0])
        return y

    M.norm = capture_norm

    def collect_experts(gate_in, up_in, expert, gate, up, down, qat=None):
        if not expert.numel():
            return gate_in
        assert qat is None, "calibration runs without QAT"
        l = gate_map[id(gate)]
        if use_hybrid and web:
            u2_rows = up_in[:, :WIDTH].detach().double()
            H_up_shared[l] += (u2_rows.T @ u2_rows).numpy().astype(np.float32)
            cnt_up_shared[l] += int(u2_rows.shape[0])
        counts = torch.bincount(expert, minlength=EXPERTS).tolist()
        order = expert.argsort(stable=True)
        results = []
        for ei, (indices, gw, uw, dw) in enumerate(
            zip(order.split(counts), gate.unbind(), up.unbind(), down.unbind())
        ):
            if indices.numel():
                gin = gate_in[indices]
                g = F.linear(gin, gw)
                if use_hybrid:
                    x = up_in[indices]
                    u2 = x[:, :WIDTH]
                    hidden = F.silu(g) * torch.cat(
                        [F.linear(u2, uw), x[:, WIDTH:]], dim=-1
                    )
                else:
                    hidden = F.silu(g) * F.linear(up_in[indices], uw)
                results.append(F.linear(hidden, dw))
                if web:
                    gin64 = gin.detach().double()
                    uin64 = (
                        (u2 if use_hybrid else up_in[indices][:, :WIDTH])
                        .detach()
                        .double()
                    )
                    H_gate[l, ei] += (gin64.T @ gin64).numpy().astype(np.float32)
                    H_up[l, ei] += (uin64.T @ uin64).numpy().astype(np.float32)
                if qa:
                    hid64 = hidden.detach().double()
                    H_down[l, ei] += (hid64.T @ hid64).numpy().astype(np.float32)
                n = int(indices.numel())
                cnt_gate[l, ei] += n
                cnt_up[l, ei] += n
                cnt_down[l, ei] += n
        output = gate_in.new_zeros(gate_in.shape)
        return output.index_copy(0, order, torch.cat(results).float())

    M.reference_experts = collect_experts

    embed_freq = np.zeros(meta["vocab"], dtype=np.float64)
    t0 = time.time()
    for off in range(0, args.rows, args.batch):
        n = min(args.batch, args.rows - off)
        a = np.asarray(
            rows[args.row_start + off : args.row_start + off + n], dtype=np.int64
        )
        ids = a[:, 0]
        embed_freq += np.bincount(ids.reshape(-1), minlength=meta["vocab"])
        x = torch.from_numpy(ids)
        seg = torch.from_numpy(a[:, 2])
        pos = torch.from_numpy(a[:, 3])
        with torch.no_grad():
            model(x, seg, pos)
        print(
            f"batch {off}+{n}/{args.rows} elapsed {time.time() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    for h in handles:
        h.remove()
    M.norm = orig_norm

    arrays = {
        "module_keys": np.array(keys),
        "cnt_mod": np.array([cnt_mod[k] for k in keys], dtype=np.int64),
    }
    if args.mix_side:
        arrays["mix_side"] = np.array(args.mix_side)
    for i, k in enumerate(keys):
        if k not in H_mod:
            continue
        H = H_mod[k] / max(int(cnt_mod[k]), 1)
        H = 0.5 * (H + H.T)
        arrays[f"H_mod_{i}"] = H.astype(np.float32)
    if web:
        arrays["H_final"] = (H_final / max(cnt_final[0], 1)).astype(np.float32)
    arrays["cnt_final"] = np.array([cnt_final[0]], dtype=np.int64)
    for name, H, c in (
        ("gate", H_gate, cnt_gate),
        ("up", H_up, cnt_up),
        ("down", H_down, cnt_down),
    ):
        if H is None:
            arrays[f"cnt_exp_{name}"] = c
            continue
        cc = np.maximum(c, 1)
        Hm = H / cc[..., None, None]
        Hm = 0.5 * (Hm + np.swapaxes(Hm, -1, -2))
        arrays[f"H_exp_{name}"] = Hm.astype(np.float32)
        arrays[f"cnt_exp_{name}"] = c
    if use_hybrid and web:
        keys_us = [f"core.{i}.up_shared" for i in range(5)]
        arrays["up_shared_keys"] = np.array(keys_us)
        cc = np.maximum(cnt_up_shared, 1)
        Hm = H_up_shared / cc[:, None, None]
        Hm = 0.5 * (Hm + np.swapaxes(Hm, -1, -2))
        arrays["H_up_shared"] = Hm.astype(np.float32)
        arrays["cnt_up_shared"] = cnt_up_shared
    arrays["embed_freq"] = embed_freq / embed_freq.sum()
    info = {
        "tree": str(args.tree),
        "run_meta": args.run_meta,
        "ckpt": args.ckpt,
        "data": args.data,
        "row_start": args.row_start,
        "rows": args.rows,
        "batch": args.batch,
        "torch": torch.__version__,
        "dtype": "float32",
        "threads": torch_threads,
        "env": env,
        "note": "Hessian means E[x x^T] on training rows of the n1lr dataset; float32 CPU forward",
    }
    arrays["meta_json"] = np.frombuffer(
        json.dumps(info, sort_keys=True).encode(), dtype=np.uint8
    )
    outp = Path(args.out_npz)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "wb") as f:
        np.savez(f, **arrays)
    print(
        f"wrote {outp} bytes {outp.stat().st_size} elapsed {time.time() - t0:.1f}s",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()

# Selective collection by tensor64-lead, Codex GPT-6.
