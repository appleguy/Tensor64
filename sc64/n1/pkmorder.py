#!/usr/bin/env python3
"""Card order for the learned lookup's value file: which entry sits next to which on the SD card.

The table has n*n entries, one 512-byte sector each; entry i*n+j is picked by first-book key i and second-book key j.
Renumbering the second-book keys (the same renumbering in every head, keys and value rows together) changes no pick, so
the exporter is free to number keys that are picked together next to each other, and one card read then fetches several.

  collect TREE RESOLVED.json CKPT SET.npy OUT.npz [WINDOWS]   picks of a trained lookup on held-out documents (torch)
  decode TREE RESOLVED.json CKPT TOKENIZER GEN SAVED OUT.npz  P1c fixed-history decode, [prompt, step, site, head, rank]
  order OUT.npz PERM.npy                                      the renumbering, built on every other document and
                                                              measured on the rest (numpy only)

Sector of entry (i, j) in the file: i*n + perm[j].

The order: spectral seriation (Atkins, Boman and Hendrickson 1998) and a greedy chain of the strongest pairs, over how
often two second keys are picked under one first key; the better one on the build half is kept.
Author: tensor64-speed (Claude Sonnet 5.6), session cef2972d-18e0-42a8-a2d2-1e113da8d055.
"""
import json
import os
import sys
from collections import OrderedDict

import numpy as np

# ms for a new card command, ms for each further sector in it: FPGA image C (measured), stock firmware path (image A)
CARD = {"C": (0.375, 0.044), "A": (0.842, 0.044)}
# image A card time a token already hides, by number of searches: 128 or 384 reads of 0.8 ms less astra's replayed wait
HIDDEN_A = {1: 56.6, 3: 187.5}
CACHE = 1024  # sectors kept from earlier tokens, to report how many picks are already in memory


def collect(tree, resolved, ckpt, data, out, windows=256):
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.update(json.load(open(resolved))["env"])
    rows = np.load(data, mmap_mode="r")
    os.environ["T64_CONTEXT"] = str(rows.shape[2])
    if dev.type == "cpu":  # the ragged expert kernels need a GPU; the padded path gives the same sums
        os.environ.update(T64_TILE="64", TORCH_COMPILE_DISABLE="1")
    sys.path.insert(0, tree)
    from trainer_core.l1.model import R1
    from trainer_core.l1.pkm import PKM

    st = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    state = st["model"] if "model" in st else {k.removeprefix("model."): v for k, v in st["state_dict"].items()}
    model = R1(gqa=True, grouped=True, backend="torch").to(dev)
    model.load_state_dict(state)
    model.eval()
    found = [m for m in model.modules() if isinstance(m, PKM)]
    assert len(found) == 1, f"{len(found)} lookups in the model"
    pkm = found[0]
    seen, now = [], {}
    pick, forward = pkm.pick, pkm.forward

    def picked(q, k):
        index, score = pick(q, k)
        seen.append((now["search"], now["window"], index.cpu().numpy().astype(np.uint32)))
        return index, score

    def looked(x, live, onto=None, search=0):
        now["search"], now["window"] = search, now["at"] + live.cpu().numpy() // x.shape[1]
        return forward(x, live, onto, search)

    pkm.pick, pkm.forward = picked, looked
    take = np.arange(windows) * (len(rows) // windows)
    with torch.no_grad():
        for a in range(0, windows, 16):
            now["at"] = a
            x, _, seg, pos, _ = torch.as_tensor(np.array(rows[take[a:a + 16]]), device=dev, dtype=torch.long).unbind(1)
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                model(x, seg, pos)
            print(f"{min(a + 16, windows)}/{windows} documents", flush=True)
    keep = {}
    for s in sorted({s for s, _, _ in seen}):
        keep[f"index{s}"] = np.concatenate([i.reshape(len(i), -1) for t, _, i in seen if t == s])
        keep[f"window{s}"] = np.concatenate([w for t, w, _ in seen if t == s])
    np.savez(out, n=pkm.n, ckpt=str(ckpt), **keep)


def decode_picks(model, prompts, saved):
    """Replay the original full batch that has eight reply inputs for every row.

    Step 1 consumes the first saved reply token, predicting piece 2. Keep only
    the last real input per history. panel.Model right-pads with live zeros.
    """
    from unittest.mock import patch

    batch = range(192, 224)
    steps = range(1, 9)
    if any(len(saved["tokens"][i]) < 8 or saved["length"][i] < 9 for i in batch):
        raise ValueError("incomplete decode histories for rows 192–223")
    early, late = model.m.pkm, model.m.pkm.deep
    picks = np.empty((len(batch), len(steps), 2, 4, 32), dtype=np.uint32)
    match = np.empty((len(batch), len(steps)), dtype=bool)

    def observe(pick, site):
        def picked(q, k):
            index, score = pick(q, k)
            if index.shape != (len(batch) * width, 4, 32) or site in seen:
                raise ValueError("unexpected P1c lookup geometry or repeated site")
            seen.add(site)
            picks[:, step - 1, site] = index[last].cpu().numpy()
            return index, score
        return picked

    with patch.object(early, "pick", observe(early.pick, 0)), patch.object(late, "pick", observe(late.pick, 1)):
        for step in steps:
            hist = [prompts[i] + saved["tokens"][i][:step] for i in batch]
            width = max(map(len, hist))
            last = [b * width + len(h) - 1 for b, h in enumerate(hist)]
            seen = set()
            predicted = model.step(hist).argmax(-1)
            if seen != {0, 1}:
                raise ValueError("missing P1c lookup")
            expected = [saved["tokens"][i][step] if step < len(saved["tokens"][i]) else saved["stop"][i]
                        for i in batch]
            match[:, step - 1] = predicted == expected
    if picks.max() >= 512 * 512:
        raise ValueError("row outside the shared P1c value bank")
    return dict(ids=picks, prompt_id=np.array(batch), step=np.array(steps), site=np.array([3, 7]),
                n=512, next_match=match)


def decode(tree, resolved, ckpt, tokenizer, gen, saved_path, out):
    """Use the frozen long317 BF16 scorer with its saved tokens and batch order."""
    with open(resolved) as f:
        os.environ.update({key: str(value) for key, value in json.load(f)["env"].items()})
    os.environ.update(T64_FLEX_ATTN="0", T64_COMPILE_ATTN="0", T64_COMPILE_ROUTE="0",
                      T64_COMPILE_TAIL="0", T64_COMPILE_VISIT="0")
    sys.path.insert(0, os.path.dirname(tokenizer))
    from panel import Model

    with open(gen) as f:
        prompts = [list(map(int, line.split()[2:])) for line in f]
    with open(saved_path) as f:
        saved = json.load(f)
    if len(prompts) != 317 or saved["cap"] != 40 or not os.path.samefile(saved["ckpt"], ckpt):
        raise ValueError("expected matching long317 cap40 history and export")
    result = decode_picks(Model(tree, ckpt, tokenizer, "cuda", 4), prompts, saved)
    np.savez(out, **result)
    print("rows", result["ids"].shape, "matched predictions", int(result["next_match"].sum()), "/ 256")


def cooccur(index, n):
    """How often two second keys are picked under the same first key by one token's heads."""
    token = np.repeat(np.arange(len(index)), index.shape[1])
    flat = index.ravel()
    _, group = np.unique(token * n + flat // n, return_inverse=True)
    pairs = np.unique(group * n + flat % n)  # a key counts once per group; sorted by group
    group, j = pairs // n, pairs % n
    w = np.zeros((n, n))
    for a in range(0, int(group[-1]) + 1, 4096):
        lo, hi = np.searchsorted(group, (a, a + 4096))
        m = np.zeros((4096, n), np.float32)
        m[group[lo:hi] - a, j[lo:hi]] = 1
        w += m.T @ m
    np.fill_diagonal(w, 0)
    return w


def spectral(w):
    d = 1 / np.sqrt(np.maximum(w.sum(1), 1e-9))
    _, vectors = np.linalg.eigh(np.eye(len(w)) - d[:, None] * w * d[None, :])
    return np.argsort(vectors[:, 1] * d)


def greedy(w):
    """Join the strongest pairs into paths (no key with three neighbours, no loop), then put the paths end to end."""
    n = len(w)
    near = [[] for _ in range(n)]
    root = list(range(n))

    def top(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    a, b = np.triu_indices(n, 1)
    for x, y in zip(*(v[np.argsort(-w[a, b], kind="stable")].tolist() for v in (a, b))):
        if len(near[x]) < 2 and len(near[y]) < 2 and top(x) != top(y):
            near[x].append(y)
            near[y].append(x)
            root[top(x)] = top(y)
    order, done = [], [False] * n
    for start in range(n):
        if done[start] or len(near[start]) == 2:
            continue
        at = start
        while at is not None:
            order.append(at)
            done[at] = True
            at = next((v for v in near[at] if not done[v]), None)
    return np.array(order)


def measure(index, window, n, perm, card):
    """Per token and search: card commands, sectors read off the card, card busy ms."""
    command, further = CARD[card]
    gap = int(command / further) - 1  # reading through this many unwanted sectors beats a new command
    sectors = np.sort((index // n) * n + perm[index % n], axis=1)
    step = np.diff(sectors, axis=1)
    new = step > gap + 1
    jobs = 1 + new.sum(1)
    unique = 1 + (step > 0).sum(1)
    moved = unique + np.where(~new & (step > 0), step - 1, 0).sum(1)
    hits = wanted = 0
    cache, last = OrderedDict(), None
    for w, row in zip(window, sectors):
        if w != last:
            cache, last = OrderedDict(), w
        for s in set(row.tolist()):
            wanted += 1
            if s in cache:
                hits += 1
                cache.move_to_end(s)
            else:
                cache[s] = None
                if len(cache) > CACHE:
                    cache.popitem(last=False)
    return dict(picks=index.shape[1], sectors=unique.mean(), commands=jobs.mean(), moved=moved.mean(),
                busy_ms=(jobs * command + (moved - jobs) * further).mean(), cached=hits / wanted)


def order(picks, out):
    z = np.load(picks)
    n = int(z["n"])
    searches = sorted(int(k[5:]) for k in z.files if k.startswith("index"))
    build = {s: z[f"window{s}"] % 2 == 0 for s in searches}
    w = sum(cooccur(z[f"index{s}"][build[s]].astype(np.int64), n) for s in searches)
    identity = np.arange(n)
    best = None
    for name, path in (("spectral", spectral(w)), ("greedy", greedy(w))):
        perm = np.empty(n, np.int64)
        perm[path] = identity
        busy = sum(measure(z[f"index{s}"][build[s]].astype(np.int64), z[f"window{s}"][build[s]], n, perm, "C")["busy_ms"]
                   for s in searches)
        print(f"build half, {name}: card busy {busy:.2f} ms a token on image C")
        if best is None or busy < best[0]:
            best = (busy, name, perm)
    _, name, perm = best
    np.save(out, perm)
    report = dict(ckpt=str(z["ckpt"]), searches=len(searches), order=name)
    for card in CARD:
        for label, p in (("identity", identity), (name, perm)):
            got = [measure(z[f"index{s}"][~build[s]].astype(np.int64), z[f"window{s}"][~build[s]], n, p, card)
                   for s in searches]
            total = {k: sum(g[k] for g in got) for k in ("sectors", "commands", "moved", "busy_ms")}
            total["cached"] = sum(g["cached"] for g in got) / len(got)
            if card == "A" and len(searches) in HIDDEN_A:
                total["wait_ms_estimate"] = max(0.0, total["busy_ms"] - HIDDEN_A[len(searches)])
            report[f"{card} {label}"] = {k: round(float(v), 3) for k, v in total.items()}
    rows = [np.sort(z[f"index{s}"][~build[s]].astype(np.int64) // n, axis=1) for s in searches]
    report["commands_if_every_first_key_were_one_read"] = float(sum((1 + (np.diff(r) > 0).sum(1)).mean() for r in rows))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(*sys.argv[2:7], *(int(a) for a in sys.argv[7:8]))
    elif sys.argv[1] == "decode":
        decode(*sys.argv[2:])
    else:
        order(sys.argv[2], sys.argv[3])
