"""Eval-time recurrence-depth override for T64CSHybrid (no change to default behaviour).

depth <= trained loops : just model.active_loops = depth (a prefix of the trained recurrence).
depth  > trained loops : the model is extended in place. Block weights are shared across loops so they
  are reused as-is; the per-step tables are sized by n_steps, so each NEW loop r >= trained reuses the
  row of the LAST TRAINED loop (trained-1) for the same group/layer, i.e. step_embed, per-step routers
  and loop_gate (clamp-to-last). kv_share_loops stays well defined: later loops attend over loop-0 K/V.
Models with loops_per_group are rejected for depth > trained.
"""
from __future__ import annotations

import dataclasses

import torch
import torch.nn as nn


def set_depth(model, depth: int) -> dict:
    cfg = model.cfg
    trained = cfg.loops
    if depth < 1:
        raise ValueError("depth must be >= 1")
    info = {"trained_loops": trained, "eval_loops": depth, "extended": depth > trained}
    if depth <= trained:
        model.active_loops = depth
        return info
    if cfg.loops_per_group is not None:
        raise ValueError("depth > trained is unsupported with loops_per_group")
    P, G = cfg.n_physical_layers, cfg.n_groups
    # new step index -> source (old) step index, clamped to the last trained loop
    src = [g * trained * P + min(r, trained - 1) * P + layer
           for g in range(G) for r in range(depth) for layer in range(P)]
    idx = torch.tensor(src, dtype=torch.long)
    with torch.no_grad():
        se = nn.Embedding(len(src), cfg.d_model).to(model.step_embed.weight.device, model.step_embed.weight.dtype)
        se.weight.copy_(model.step_embed.weight[idx.to(se.weight.device)])
        model.step_embed = se
        if model.routers is not None and cfg.route_mode == "per_step":
            old = list(model.routers)
            new = nn.ModuleList()
            for i in src:
                m = nn.Linear(cfg.d_model, cfg.num_experts, bias=False).to(old[0].weight.device, old[0].weight.dtype)
                m.weight.copy_(old[i].weight)
                new.append(m)
            model.routers = new
        if model.loop_gate is not None:
            gsrc = [g * trained + min(r, trained - 1) for g in range(G) for r in range(depth)]
            model.loop_gate = nn.Parameter(model.loop_gate.detach()[torch.tensor(gsrc)].clone())
    model.cfg = dataclasses.replace(cfg, loops=depth)
    model.active_loops = depth
    return info
