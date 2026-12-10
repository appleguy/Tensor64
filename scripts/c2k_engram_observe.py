"""Bounded CPU Engram telemetry. Not used by the legacy trainer by default."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


class EngramObservation:
    def __init__(self, tables, *, row_sample=1024, norm_sample=4096):
        if row_sample < 1 or norm_sample < 1:
            raise ValueError("Engram observation sample sizes must be positive")
        self.row_sample = row_sample
        self.updates = [torch.zeros(len(t), dtype=torch.int32) for t in tables]
        rng = np.random.default_rng(761)
        self.norm_ids = [torch.from_numpy(rng.choice(len(t), min(len(t), norm_sample), replace=False))
                         for t in tables]
        self.origin = self.norms(tables)
        self.previous = self.origin
        self.keys = [Counter() for _ in tables]
        self.gates = []
        self.sample_gate = False

    @torch.no_grad()
    def norms(self, tables):
        return [t.index_select(0, ids).float().norm(dim=-1) for t, ids in zip(tables, self.norm_ids)]

    @torch.no_grad()
    def observe_lookup(self, table, rows, keys):
        # Select rows, not positions, so the sample preserves *every* competing
        # key in the sampled row over a window. Use the original radix key, not
        # the hash being tested or the approximate legacy fingerprint.
        x = rows.cpu().numpy()
        h = x.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        keep = (h >> np.uint64(32)) % self.row_sample == 0
        if keep.any():
            self.keys[table].update(zip(x[keep].tolist(), keys.reshape(-1).cpu().numpy()[keep].tolist()))

    @torch.no_grad()
    def observe_update(self, table, rows):
        # Sparse coalesced gradient means one actual optimizer row write per
        # index, independent of repeated occurrences in the batch/accumulation.
        self.updates[table][rows] += 1

    @torch.no_grad()
    def observe_gate(self, host, x, mem, k, gate):
        full = gate.detach().float().mean()
        hn = host.h_norm(x)
        values = {"gate_mean": float(full)}
        offset = 0
        for order, count in zip(host.orders, host.head_counts):
            width = count * host.d_head
            sl = slice(offset, offset + width)
            part = torch.nn.functional.linear(mem[..., sl], host.k_proj.weight[:, sl])
            removed = torch.sigmoid((hn * host.k_norm(k - part)).sum(-1, keepdim=True) * host.scale)
            values[f"o{order}_gate_mean_without"] = float(removed.float().mean())
            values[f"o{order}_gate_abs_change"] = float((gate.float() - removed.float()).abs().mean())
            offset += width
        self.gates.append(values)

    def save_update_counts(self, out, step, segment_start_step):
        # Full per-row counters for offline analysis. Retain just the latest
        # snapshot; the JSONL histograms preserve the trajectory.
        out = Path(out)
        tmp = out.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, step=step, segment_start_step=segment_start_step,
                                **{f"table_{i}": counts.numpy() for i, counts in enumerate(self.updates)})
        tmp.replace(out)

    @torch.no_grad()
    def report(self, host):
        now = self.norms(host.tables)
        rec = {"row_sample_denominator": self.row_sample, "tables": []}
        if self.gates:
            rec["gate"] = {k: sum(g[k] for g in self.gates) / len(self.gates) for k in self.gates[0]}
            self.gates.clear()
        table = 0
        for order, count in zip(host.orders, host.head_counts):
            for head in range(count):
                total, top = defaultdict(int), defaultdict(int)
                for (row, _), seen in self.keys[table].items():
                    total[row] += seen
                    top[row] = max(top[row], seen)
                # Exclude singletons from the mean row dominance by default. They
                # are reported distinctly so sparse windows don't look collision-free.
                shares = [top[r] / n for r, n in total.items() if n > 1]
                hist = np.bincount(self.updates[table].numpy())
                baseline, prev, curr = self.origin[table], self.previous[table], now[table]
                touched = self.updates[table][self.norm_ids[table]] > 0
                rec["tables"].append(dict(
                    order=order, head=head, rows=len(self.updates[table]),
                    cumulative_update_count_hist={int(k): int(hist[k]) for k in hist.nonzero()[0]},
                    window_sampled_rows=len(total), window_singleton_rows=len(total) - len(shares),
                    window_sampled_lookups=sum(total.values()),
                    window_mean_top1_share=float(np.mean(shares)) if shares else None,
                    window_dominant_token_share=sum(top.values()) / sum(total.values()) if total else None,
                    norm_sampled_rows=len(curr), norm_sampled_touched_rows=int(touched.sum()),
                    norm_mean=float(curr.mean()), norm_from_start_abs_mean=float((curr - baseline).abs().mean()),
                    norm_window_abs_mean=float((curr - prev).abs().mean()),
                    norm_touched_from_start_abs_mean=(float((curr - baseline)[touched].abs().mean())
                                                      if touched.any() else None),
                ))
                self.keys[table].clear()
                table += 1
        self.previous = now
        return rec
