"""Describe the optimizer groups the trainer actually built (no model compute)."""
from __future__ import annotations

import hashlib


def group_table(base, dense, sparse) -> list:
    """One row per optimizer parameter group, plus the sparse Engram row optimizer.

    Read from the live optimizer objects, so it reports what trains rather than what is documented.
    """
    names = {id(p): n for n, p in base.named_parameters()}
    rows = []
    for label, optimizer in (("muon", dense.muon), ("adamw", dense.adamw)):
        for index, group in enumerate(optimizer.param_groups):
            members = sorted(names[id(p)] for p in group["params"])
            row = dict(optimizer=type(optimizer).__name__, name=f"{label}.{index}", tensors=len(members),
                       elements=sum(p.numel() for p in group["params"]),
                       weight_decay=group["weight_decay"], lr_mult=group.get("lr_mult", 1.0),
                       names_sha256=hashlib.sha256("\n".join(members).encode()).hexdigest())
            if label == "muon":
                row.update(momentum=group["momentum"], nesterov=group["nesterov"], ns_steps=group["ns_steps"])
            else:
                row.update(betas=list(group["betas"]), eps=group["eps"])
            rows.append(row)
    table = sparse.table
    rows.append(dict(optimizer=type(sparse).__name__, name="sparse.engram.rows.weight", tensors=1,
                     elements=(sparse.rows.master if hasattr(sparse, "rows") else table).numel(), weight_decay=0.0, lr_mult=None,
                     names_sha256=hashlib.sha256(names[id(table)].encode()).hexdigest(),
                     betas=[0.9, 0.95], eps=1e-8))
    return rows


def dense_sparse_split(rows) -> dict:
    sparse = sum(r["elements"] for r in rows if r["name"].startswith("sparse."))
    dense = sum(r["elements"] for r in rows) - sparse
    return dict(dense_elements=dense, sparse_elements=sparse)
