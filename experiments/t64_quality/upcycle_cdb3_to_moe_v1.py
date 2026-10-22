#!/usr/bin/env python3
"""Sparse upcycling of a dense CDB3 checkpoint into CDB3-MoE (ledger A2 pair arm shape).

Dense shared FFN (1344) is split by neuron: rows [:S] stay the shared FFN (S=704), rows [S:] (F=640 neurons)
are copied into all E experts. The expert gate is the softmax probability (top-1 raw gate), exactly 1/E when the
router is zero, so w_down of every expert is scaled by E: with a zero router the upcycled model is
FUNCTION-PRESERVING (shared(704) + (1/E) * E * expert(640) = dense FFN). Router noise (default std 0.002) and
relative expert noise (default 0.02 x weight std) break the symmetry; --self-test reports the init-loss change.

usage: upcycle_cdb3_to_moe_v1.py --arch-json-from CMD --src DENSE.pt --out OUT.pt [--router-std 0.002] [--expert-noise 0.02] [--seed 1996]
       upcycle_cdb3_to_moe_v1.py --self-test --arch-json-from CMD_MOE --dense-arch-from CMD_DENSE
"""
import argparse, json, re, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import t64cs_hybrid as H


def arch_from_cmd(path):
    s = open(path).read()
    a = re.findall(r'--arch "((?:[^"\\]|\\.)*)"', s)[-1].replace('\\"', '"')
    c = json.loads(a)
    c.setdefault("vocab_size", 8192)
    c.setdefault("max_seq_len", 512)
    return c


def calib_perms(dense_model, tokens):
    """Per block: neuron order by mean|silu(g)*u| x ||down[:, j]|| on a calibration batch, highest first (stay shared)."""
    acts = {}
    hooks = []
    for i, blk in enumerate(dense_model.blocks):
        def hook(m, inp, i=i):
            x = inp[0].detach().float()
            act = torch.nn.functional.silu(x @ m.gate_proj.weight.float().T) * (x @ m.up_proj.weight.float().T)
            score = act.abs().reshape(-1, act.shape[-1]).mean(0) * m.down_proj.weight.float().norm(dim=0)   # mean|act_j| x ||down[:, j]||
            acts[i] = acts.get(i, 0) + score
        hooks.append(blk.shared_ffn.register_forward_pre_hook(hook))
    with torch.no_grad():
        dense_model.eval()(tokens)
    for h in hooks:
        h.remove()
    return {i: torch.argsort(a, descending=True) for i, a in acts.items()}


def upcycle_state(dense_sd, moe_cfg, router_std=0.002, expert_noise=0.02, seed=1996, perms=None, gate_mode="raw"):
    """Return a MoE state_dict for moe_cfg (dict) from a dense state_dict; keys not in the dense model are created."""
    g = torch.Generator().manual_seed(seed)
    model = H.build_model(moe_cfg)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    S, F, E = moe_cfg["shared_ffn_hidden"], moe_cfg["expert_ffn_hidden"], moe_cfg["num_experts"]
    D = moe_cfg["d_model"]
    if S + F != dense_sd["blocks.0.shared_ffn.gate_proj.weight"].shape[0]:
        raise ValueError("shared + expert width must equal the dense FFN width")
    n_blocks = moe_cfg["n_physical_layers"] * moe_cfg["n_groups"]
    copied, bad = [], []
    for k, v in dense_sd.items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v.clone(); copied.append(k)
        elif ".shared_ffn." not in k:
            bad.append((k, tuple(v.shape), tuple(sd[k].shape) if k in sd else None))
    if bad:
        raise ValueError(f"dense keys neither copied nor shared_ffn.* (would stay at random init): {bad}")
    print(f"copied {len(copied)} dense keys unchanged; {sum('.shared_ffn.' in k for k in dense_sd)} shared_ffn keys re-split; "
          f"{len([k for k in sd if k not in dense_sd])} new keys (experts/routers/lookahead)")
    for i in range(n_blocks):
        p = f"blocks.{i}."
        gate, up, down = (dense_sd[p + f"shared_ffn.{n}.weight"] for n in ("gate_proj", "up_proj", "down_proj"))
        if perms is not None:   # most broadly active neurons stay shared, selective ones go to the experts (exact at init)
            gate, up, down = gate[perms[i]], up[perms[i]], down[:, perms[i]]
        sd[p + "shared_ffn.gate_proj.weight"] = gate[:S].clone()
        sd[p + "shared_ffn.up_proj.weight"] = up[:S].clone()
        sd[p + "shared_ffn.down_proj.weight"] = down[:, :S].clone()
        wgu = torch.cat((gate[S:].T, up[S:].T), dim=1)            # (D, 2F): g = [:F], u = [F:]
        # raw gate: the top-1 gate is the softmax prob = 1/E at a zero router, so w_down x E; st gate: gate value is exactly 1, no rescale
        wdn = down[:, S:].T * (float(E) if gate_mode == "raw" else 1.0)  # (F, D)
        gu = wgu.unsqueeze(0).repeat(E, 1, 1)
        dn = wdn.unsqueeze(0).repeat(E, 1, 1)
        if expert_noise > 0:
            gu = gu + expert_noise * wgu.float().std() * torch.randn(gu.shape, generator=g).to(gu.dtype)
            dn = dn + expert_noise * wdn.float().std() * torch.randn(dn.shape, generator=g).to(dn.dtype)
        sd[p + "experts.w_gate_up"] = gu.contiguous()
        sd[p + "experts.w_down"] = dn.contiguous()
    for i in range(n_blocks):
        sd[f"routers.{i}.weight"] = router_std * torch.randn(E, D, generator=g)
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch-json-from", required=True, help="a launcher .cmd whose --arch is the MoE arch")
    ap.add_argument("--dense-arch-from")
    ap.add_argument("--src"); ap.add_argument("--out")
    ap.add_argument("--router-std", type=float, default=0.002)
    ap.add_argument("--expert-noise", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--gate", choices=("raw", "st"), default="raw", help="raw: w_down x E (arch moe_top1_raw_gate); st: straight-through gate (arch moe_top1_st_gate), no rescale")
    ap.add_argument("--calib-tokens", help=".npy of int token ids (N,); 32 random 256-token windows form the calibration batch")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    moe_cfg = arch_from_cmd(a.arch_json_from)
    if a.self_test:
        torch.manual_seed(0)
        dense = H.build_model(arch_from_cmd(a.dense_arch_from)).eval()
        x = torch.randint(0, moe_cfg["vocab_size"], (2, 96))
        with torch.no_grad():
            ref = dense(x)[0]
            perms = calib_perms(dense, x)
            for rs, en in ((0.0, 0.0), (a.router_std, 0.0), (a.router_std, a.expert_noise)):
                sd = upcycle_state(dense.state_dict(), moe_cfg, rs, en, a.seed, perms, a.gate)
                cfg_t = {**moe_cfg, "moe_top1_st_gate": True} if a.gate == "st" else moe_cfg
                m = H.build_model(cfg_t).eval(); m.load_state_dict(sd, strict=True)
                out = m(x)[0]
                print(f"router_std={rs} expert_noise={en}: max|dlogit|={float((out - ref).abs().max()):.3e} "
                      f"mean|dlogit|={float((out - ref).abs().mean()):.3e} (logit std {float(ref.std()):.3f})")
        return
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    dense_sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
    perms = None
    if a.calib_tokens:
        import numpy as np
        arr = np.load(a.calib_tokens, mmap_mode="r")
        rng = np.random.default_rng(a.seed)          # >= 32 random windows across the shard, not the first contiguous tokens
        starts = rng.integers(0, len(arr) - 256, size=32)
        t = torch.from_numpy(np.stack([np.asarray(arr[s0:s0 + 256]) for s0 in starts]).astype("int64"))
        dense_cfg = arch_from_cmd(a.dense_arch_from) if a.dense_arch_from else {
            **moe_cfg, "use_moe": False, "moe_route_source": "current", "moe_telemetry": False, "moe_top1_raw_gate": False,
            "shared_ffn_hidden": dense_sd["blocks.0.shared_ffn.gate_proj.weight"].shape[0]}
        dense = H.build_model(dense_cfg)
        dense.load_state_dict(dense_sd, strict=True)
        perms = calib_perms(dense, t)
    sd = upcycle_state(dense_sd, moe_cfg, a.router_std, a.expert_noise, a.seed, perms, a.gate)
    # Keep everything a resume needs (step, tokens_seen, sampler_state, torch_rng, lr_schedule ...) so both arms of a pair
    # continue the same data stream; drop the optimizer (run the trainer with --reset-optimizer --rewarm-steps N).
    out = {k: v for k, v in ck.items() if k not in ("model_state_dict", "optimizer")}
    out.update(model_state_dict=sd, upcycled_from=a.src, upcycle_gate=a.gate, router_std=a.router_std,
               expert_noise=a.expert_noise, upcycle_seed=a.seed)
    torch.save(out, a.out)
    print("wrote", a.out, "step", ck.get("step"), "keys", sorted(out))


if __name__ == "__main__":
    main()
