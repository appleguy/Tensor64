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


def upcycle_state(dense_sd, moe_cfg, router_std=0.002, expert_noise=0.02, seed=1996):
    """Return a MoE state_dict for moe_cfg (dict) from a dense state_dict; keys not in the dense model are created."""
    g = torch.Generator().manual_seed(seed)
    model = H.build_model(moe_cfg)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    S, F, E = moe_cfg["shared_ffn_hidden"], moe_cfg["expert_ffn_hidden"], moe_cfg["num_experts"]
    D = moe_cfg["d_model"]
    if S + F != dense_sd["blocks.0.shared_ffn.gate_proj.weight"].shape[0]:
        raise ValueError("shared + expert width must equal the dense FFN width")
    n_blocks = moe_cfg["n_physical_layers"] * moe_cfg["n_groups"]
    for k, v in dense_sd.items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v.clone()
    for i in range(n_blocks):
        p = f"blocks.{i}."
        gate, up, down = (dense_sd[p + f"shared_ffn.{n}.weight"] for n in ("gate_proj", "up_proj", "down_proj"))
        sd[p + "shared_ffn.gate_proj.weight"] = gate[:S].clone()
        sd[p + "shared_ffn.up_proj.weight"] = up[:S].clone()
        sd[p + "shared_ffn.down_proj.weight"] = down[:, :S].clone()
        wgu = torch.cat((gate[S:].T, up[S:].T), dim=1)            # (D, 2F): g = [:F], u = [F:]
        wdn = down[:, S:].T * float(E)                             # (F, D), gate prob is 1/E at a zero router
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
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    moe_cfg = arch_from_cmd(a.arch_json_from)
    if a.self_test:
        torch.manual_seed(0)
        dense = H.build_model(arch_from_cmd(a.dense_arch_from)).eval()
        x = torch.randint(0, moe_cfg["vocab_size"], (2, 96))
        with torch.no_grad():
            ref = dense(x)[0]
            for rs, en in ((0.0, 0.0), (a.router_std, 0.0), (a.router_std, a.expert_noise)):
                sd = upcycle_state(dense.state_dict(), moe_cfg, rs, en, a.seed)
                m = H.build_model(moe_cfg).eval(); m.load_state_dict(sd, strict=True)
                out = m(x)[0]
                print(f"router_std={rs} expert_noise={en}: max|dlogit|={float((out - ref).abs().max()):.3e} "
                      f"mean|dlogit|={float((out - ref).abs().mean()):.3e} (logit std {float(ref.std()):.3f})")
        return
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    dense_sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
    sd = upcycle_state(dense_sd, moe_cfg, a.router_std, a.expert_noise, a.seed)
    torch.save({"model_state_dict": sd, "upcycled_from": a.src, "router_std": a.router_std,
                "expert_noise": a.expert_noise, "seed": a.seed, "step": ck.get("step")}, a.out)
    print("wrote", a.out, "step", ck.get("step"))


if __name__ == "__main__":
    main()
