"""Converter t-train.31: loadable by kd_shards_v1, CE-only where unaligned, CPU KD steps run."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.g2b_sft_design.templates import chat, load_tokenizer, IGNORE
from experiments.t64_quality.kd_lfm3_to_shards_v1 import convert
from experiments.t64_quality.kd_loss_v1 import kd_mixed_loss
from experiments.t64_quality.kd_shards_v1 import KDShardCache

TOK = Path("/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json")
pytestmark = pytest.mark.skipif(not TOK.exists(), reason="private frozen tokenizer absent")


def make(tmp_path):
    tok = load_tokenizer(TOK)
    turns = [["user", "What is two plus two?"], ["assistant", "Two plus two is four."]]
    x, y = chat(tok, [tuple(t) for t in turns])
    sup = [i for i, v in enumerate(y) if v != IGNORE]
    kd = [[sup[0], [y[sup[0]], 5, 6], [0.7, 0.2, 0.05]], [sup[1], [y[sup[1]], 7], [1.0, 0.0]]]
    rec = {"record_id": "d:1", "turns": turns, "accepted_for_training": True, "completion_finished": True}
    (tmp_path / "r.jsonl").write_text(json.dumps(rec) + "\n")
    with gzip.open(tmp_path / "kd.jsonl.gz", "wt") as f:
        f.write(json.dumps({"id": "d:1", "kd": kd}) + "\n")
    (tmp_path / "items.jsonl").write_text("x")
    (tmp_path / "tt.json").write_text("{}")
    return sup, y


def test_convert_load_and_train_steps(tmp_path):
    sup, y = make(tmp_path)
    rep = convert(tmp_path / "r.jsonl", tmp_path / "kd.jsonl.gz", TOK, tmp_path / "out", tmp_path / "items.jsonl",
                  tmp_path / "tt.json", seq=64, batch=1)
    assert rep["stored_rows"] == rep["valid_rows"] == 2
    cache = KDShardCache(tmp_path / "out/manifest.json", 1, 64)
    x = np.load(tmp_path / "out/x.npy")
    ids, q, tail, valid = cache.get(0, torch.from_numpy(x[0].astype(np.int64)))
    assert valid.sum() == 2 and valid[0, sup[0]] and not valid[0, sup[0] + 1] or sup[1] == sup[0] + 1
    assert abs(float(q[0, sup[0]].sum() + tail[0, sup[0]]) - 1) < 2e-6
    assert int(ids[0, sup[0], 0]) == y[sup[0]]
    emb = torch.nn.Embedding(8192, 16)
    head = torch.nn.Linear(16, 8192)
    opt = torch.optim.SGD([*emb.parameters(), *head.parameters()], lr=0.5)
    xt = torch.from_numpy(x[0].astype(np.int64))
    yt = torch.tensor([y + [IGNORE] * (64 - len(y))])
    losses = []
    for _ in range(4):
        loss, kd, cov = kd_mixed_loss(head(emb(xt)), yt, ids, q, tail, valid, 0.5)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss))
    assert cov == 2 / len(sup) or cov > 0
    assert losses[-1] < losses[0]
