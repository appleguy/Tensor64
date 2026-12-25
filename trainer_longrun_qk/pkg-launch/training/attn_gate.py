"""Load a save that has no attention gate into a gated model (T64_ATTN_GATE_START=graft).

With gate weights and bias zero every gate is sigmoid(0) = 0.5, so doubling the o weights leaves each attention block's output
unchanged. The o gradient is then half the old one at the same point, so its optimizer moments are scaled to match. The gate's
optimizer groups are new and sit after all old groups. A save that already holds the gate is returned untouched: once only.
"""
from __future__ import annotations

GATE = (".attention.gate_weight", ".attention.gate_bias")


def graft_weights(state: dict, named: dict, prefix: str = "") -> None:
    """Zero gate tensors plus doubled o weights: the same function as the save without a gate."""
    import torch

    for name, p in named.items():
        if name.endswith(".attention.o.weight"):
            state[prefix + name] = state[prefix + name] * 2
        elif name.endswith(GATE):
            state[prefix + name] = torch.zeros_like(p.detach().cpu())


def graft(checkpoint: dict, model, optimizers, start: str) -> bool:
    """Edit a Lightning checkpoint in place. model keys carry the "model." prefix; optimizers as configure_optimizers returns."""
    state = checkpoint["state_dict"]
    named = dict(model.named_parameters())
    wanted = [n for n in named if n.endswith(GATE)]
    missing = [n for n in wanted if "model." + n not in state]
    extra = [k for k in state if k.endswith(GATE) and k[len("model."):] not in named]
    if extra:
        raise RuntimeError("Checkpoint holds an attention gate and this run has T64_ATTN_GATE unset")
    if not missing:
        return False
    if len(missing) != len(wanted):
        raise RuntimeError("Checkpoint holds only part of the attention gate")
    if start != "graft":
        raise RuntimeError("Checkpoint has no attention gate: load it with T64_ATTN_GATE_START=graft")
    names = {id(p): n for n, p in named.items()}
    saved = checkpoint["optimizer_states"]
    if len(saved) != len(optimizers):
        raise RuntimeError("Checkpoint optimizer count differs")
    o_names = {n for n in named if n.endswith(".attention.o.weight")}
    halved = set()
    for optimizer, old in zip(optimizers, saved):
        live = optimizer.param_groups
        groups = old["param_groups"]
        # Empty groups (for example, no router tensors) are existing slots.
        fresh = [bool(g["params"]) and all(names[id(p)].endswith(GATE) for p in g["params"])
                 for g in live]
        kept = [g for g, new in zip(live, fresh) if not new]
        # old groups first, gate groups after them: positions of every saved state are unchanged
        if (fresh != sorted(fresh) or len(groups) != len(kept)
                or any(len(a["params"]) != len(b["params"]) for a, b in zip(groups, kept))):
            raise RuntimeError("Checkpoint optimizer groups differ from this run")
        for group, current in zip(groups, kept):
            for index, p in zip(group["params"], current["params"]):
                name = names[id(p)]
                if name not in o_names or index not in old["state"]:
                    continue
                entry = old["state"][index]
                for key, factor in (("momentum_buffer", .5), ("exp_avg", .5), ("exp_avg_sq", .25)):
                    if key in entry:
                        entry[key] = entry[key] * factor
                halved.add(name)
        used = [i for g in groups for i in g["params"]]
        next_id = max(used, default=-1) + 1
        for current in live[len(kept):]:
            ids = list(range(next_id, next_id + len(current["params"])))
            next_id += len(ids)
            groups.append({**{k: v for k, v in current.items() if k != "params"}, "params": ids})
    graft_weights(state, named, "model.")
    print('{"event": "attn_gate_graft", "gate_tensors": %d, "o_doubled": %d, "o_moments_scaled": %d}'
          % (len(wanted), len(o_names), len(halved)), flush=True)
    return True
