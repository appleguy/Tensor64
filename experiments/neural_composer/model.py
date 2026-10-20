"""Optional PyTorch GRU training and evaluation for 24 Hz four-voice scores.

CPU-only by default; never claims N64 feasibility or touches shared GPUs.
"""
from __future__ import annotations
import json
import math
import random
from pathlib import Path
from .dataset import iter_scores
from .score import validate


def _torch():
    try:
        import torch
        from torch import nn
        return torch, nn
    except ImportError as exc:
        raise RuntimeError("PyTorch unavailable in this interpreter; use a pre-existing isolated CPU environment") from exc


def build_model(hidden=128, embed=16, layers=2):
    torch, nn = _torch()
    if hidden not in (64, 128, 192, 256) or embed not in (8, 16, 32) or layers not in (1, 2, 3):
        raise ValueError("unsupported model shape")
    class ComposerGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(128, embed) for _ in range(4)])
            self.rnn = nn.GRU(4 * embed, hidden, num_layers=layers, batch_first=True)
            self.output = nn.Linear(hidden, 4 * 128)
        def forward(self, x, state=None):
            emb = torch.cat([self.embeddings[v](x[:, :, v]) for v in range(4)], dim=-1)
            h, state = self.rnn(emb, state)
            return self.output(h).reshape(*h.shape[:2], 4, 128), state
    return ComposerGRU()


def _songs(manifest, split, limit):
    if limit < 1:
        raise ValueError("max_songs must be positive")
    songs = []
    for _, rows in iter_scores(manifest, split):
        if len(rows) > 2:
            songs.append(rows)
        if len(songs) >= limit:
            break
    if not songs:
        raise ValueError("no usable songs in " + split)
    return songs[:limit]


def _batch(songs, sequence, batch_size, rng):
    usable = [s for s in songs if len(s) > sequence]
    if not usable:
        raise ValueError("no songs longer than sequence length")
    clips = []
    for _ in range(batch_size):
        s = rng.choice(usable)
        offset = rng.randrange(len(s) - sequence)
        clips.append(s[offset:offset + sequence + 1])
    torch, _ = _torch()
    x = torch.tensor([[c[t] for t in range(sequence)] for c in clips], dtype=torch.long)
    y = torch.tensor([[c[t + 1] for t in range(sequence)] for c in clips], dtype=torch.long)
    return x, y


def train(manifest, checkpoint, *, hidden=128, embed=16, layers=2,
          steps=20, sequence=48, batch_size=4, learning_rate=0.001,
          max_songs=64, seed=1996):
    torch, nn = _torch()
    if not 1 <= steps <= 100000 or not 4 <= sequence <= 512 or not 1 <= batch_size <= 256:
        raise ValueError("invalid training limits")
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rng = random.Random(seed)
    train_rows = _songs(manifest, "train", max_songs)
    valid_rows = _songs(manifest, "valid", max_songs)
    model = build_model(hidden, embed, layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    for _ in range(steps):
        x, y = _batch(train_rows, sequence, batch_size, rng)
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 128), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    eval_result = evaluate_rows(model, valid_rows, sequence=sequence, max_batches=16, seed=seed + 1)
    config = {"hidden": hidden, "embed": embed, "layers": layers, "seed": seed,
              "steps": steps, "sequence": sequence, "batch_size": batch_size,
              "max_songs": max_songs, "train_songs": len(train_rows),
              "valid_songs": len(valid_rows)}
    torch.save({"schema": "t64composer-gru-v1", "config": config,
                "state_dict": model.state_dict()}, str(checkpoint))
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "training_last_nll": float(loss.detach().item()), "validation": eval_result, "config": config}


def load_checkpoint(path):
    torch, _ = _torch()
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if obj.get("schema") != "t64composer-gru-v1":
        raise ValueError("invalid GRU checkpoint schema")
    conf = obj["config"]
    model = build_model(conf["hidden"], conf["embed"], conf["layers"])
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return model


def evaluate_rows(model, songs, *, sequence=48, max_batches=16, seed=1997):
    torch, nn = _torch()
    rng = random.Random(seed)
    nll, correct, tokens = 0.0, 0, 0
    model.eval()
    with torch.no_grad():
        for _ in range(max_batches):
            x, y = _batch(songs, sequence, 1, rng)
            logits, _ = model(x)
            target = y.reshape(-1)
            logits = logits.reshape(-1, 128)
            nll += float(nn.functional.cross_entropy(logits, target, reduction="sum"))
            correct += int((logits.argmax(dim=-1) == target).sum())
            tokens += target.numel()
    return {"tokens": tokens, "nll_nats": nll / tokens, "perplexity": math.exp(nll / tokens),
            "top1_accuracy": correct / tokens, "evaluation": "fixed-seed sampled teacher-forced windows"}


def evaluate(manifest, checkpoint, *, split="valid", max_songs=64, sequence=48, seed=1997):
    if split not in ("valid", "test"):
        raise ValueError("evaluate only on non-training splits")
    model = load_checkpoint(checkpoint)
    return evaluate_rows(model, _songs(manifest, split, max_songs), sequence=sequence, seed=seed)


def generate(checkpoint, context, *, steps=192, seed=1996, temperature=1.0):
    torch, _ = _torch()
    if not 1 <= steps <= 24000 or not 0.2 <= temperature <= 3.0:
        raise ValueError("invalid generation controls")
    validate(context)
    torch.manual_seed(seed)
    model = load_checkpoint(checkpoint)
    row = context
    with torch.no_grad():
        logits, h = model(torch.tensor([row], dtype=torch.long))
        out = []
        for _ in range(steps):
            probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1).flatten().tolist()
            out.append(tuple(nxt))
            logits, h = model(torch.tensor([[nxt]], dtype=torch.long), h)
    return out
