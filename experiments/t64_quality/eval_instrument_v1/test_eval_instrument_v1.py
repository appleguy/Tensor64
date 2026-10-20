import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.t64_quality.eval_instrument_v1 import nll_dump as N, paired_stats as P
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

EOS = 0
CPU = torch.device("cpu")


class CharTok:
    """encode(text) -> ids 1..31 by char; decode inverse (lossy but fine)."""
    def encode(self, text, add_special_tokens=False):
        class R: pass
        r = R(); r.ids = [1 + (ord(c) % 30) for c in text]
        return r


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = T64CSConfig(vocab_size=32, d_model=32, n_heads=2, n_kv_heads=1, head_dim=16, max_seq_len=128,
                      n_physical_layers=1, loops=1, shared_ffn_hidden=32, use_moe=False, use_engram=False)
    return T64CSHybrid(cfg).eval()


class Uniform(torch.nn.Module):
    def forward(self, x, left_ctx=None):
        return torch.zeros(x.shape[0], x.shape[1], 32), None


def test_bpb_hand_checked():
    # uniform over 32 tokens: 5 bits/token. "abcd" = 4 tokens, 4 bytes -> BPB 5 bits * 4 tokens / 4 bytes = 5.0
    tok = CharTok()
    rows = N.score_answer_span(Uniform(), tok, EOS, [{"id": "x", "source": "s", "category": "c",
                                                      "context": "ab", "answer": "cd"}], CPU, 4)
    r = rows[0]
    assert r["n_tokens"] == 5 and r["span_tokens"] == 3  # " cd" = 3 tokens; context "ab" + first answer? see below
    assert math.isclose(r["nll"], 5 * math.log(32), rel_tol=1e-5)
    assert math.isclose(r["span_nll"], 3 * math.log(32), rel_tol=1e-5)
    assert r["span_bytes"] == 3 and r["ctx_bytes"] == 2
    s = N.summarize("answer_span", rows)
    assert math.isclose(s["bpb"], 5 * math.log(32) / math.log(2) / 5, rel_tol=1e-5)  # 5 tokens over 5 bytes = 5 bits/byte
    assert math.isclose(s["span_bpb"], 5.0, rel_tol=1e-5)


def test_blimp_three_synthetic_pairs():
    class Prefer(torch.nn.Module):  # token 1 likely, others unlikely
        def forward(self, x, left_ctx=None):
            lg = torch.full((x.shape[0], x.shape[1], 32), -5.0); lg[..., 1] = 5.0
            return lg, None
    tok = CharTok()
    ones = chr(0x21 + 0)  # ord%30: pick chars mapping to id 1
    c1 = next(c for c in "abcdefghijklmnopqrstuvwxyz" if tok.encode(c).ids == [1])
    c2 = "b" if c1 != "b" else "c"
    pairs = [{"id": "p/0", "paradigm": "A", "good": c1 * 3, "bad": c2 * 3},    # good wins
             {"id": "p/1", "paradigm": "A", "good": c2 * 3, "bad": c1 * 3},    # bad wins -> wrong
             {"id": "p/2", "paradigm": "B", "good": c1 * 2, "bad": c2 * 4}]    # good wins
    rows = N.score_blimp(Prefer(), tok, EOS, pairs, CPU, 2)
    assert [r["correct"] for r in rows] == [1, 0, 1]
    s = N.summarize("blimp", rows)
    assert math.isclose(s["acc_pooled"], 2 / 3) and math.isclose(s["per_paradigm"]["A"]["acc"], 0.5)
    assert rows[0]["margin"] > 0 > rows[1]["margin"]


def test_dump_end_to_end_tiny_random_model(tmp_path):
    model, tok = tiny(), CharTok()
    items = [{"id": f"i{k}", "source": "s", "category": "c", "context": "abc" * (k + 1), "answer": "xy"} for k in range(5)]
    r1 = N.score_answer_span(model, tok, EOS, items, CPU, 2)
    r2 = N.score_answer_span(model, tok, EOS, items, CPU, 2)
    r3 = N.score_answer_span(model, tok, EOS, items, CPU, 1)
    assert r1 == r2  # deterministic
    for a, b in zip(r1, r3):  # batch-invariant for non-MoE model (up to float noise)
        assert math.isclose(a["nll"], b["nll"], rel_tol=1e-3)
    assert all(math.isfinite(r["nll"]) and r["span_tokens"] == 3 for r in r1)
    assert all(math.isclose(r["nll"], r["span_nll"] + r["ctx_nll"], rel_tol=1e-9) for r in r1)
    N.write_items(tmp_path / "a.items.jsonl", {"set": "answer_span", "set_sha256": "h"}, r1)
    hdr, rows = P.load(tmp_path / "a.items.jsonl")
    assert len(rows) == 5 and hdr["set_sha256"] == "h"


def test_left_truncation_keeps_answer():
    tok, model = CharTok(), Uniform()
    rows = N.score_answer_span(model, tok, EOS, [{"id": "l", "source": "s", "category": "c",
                                                  "context": "a" * 300, "answer": "bb"}], CPU, 1)
    assert rows[0]["span_tokens"] == 3 and rows[0]["n_tokens"] <= N.CONTEXT_LEN - 1


def _runs(delta, n=400, seed=1, noise=0.0):
    rng = np.random.default_rng(seed)
    nb = rng.integers(20, 60, n)
    base = nb * 0.5 + rng.normal(0, 0.3, n)
    mk = lambda off, sd: ({"set_sha256": "h"}, {f"i{k}": {"nll": float(base[k] + off + sd[k]), "n_bytes": int(nb[k]),
                                                          "n_tokens": 10} for k in range(n)})
    z = np.zeros(n)
    return mk, z, rng


def test_bootstrap_determinism_and_rule():
    mk, z, rng = _runs(0)
    a, b = mk(0.0, z), mk(0.0 + 0.5, z)  # candidate worse by 0.5 nats/item everywhere
    r1 = P.evaluate([a], b, "bpb", reps=500, seed=3)
    r2 = P.evaluate([a], b, "bpb", reps=500, seed=3)
    assert r1 == r2
    assert r1["delta_vs_baseline_mean"] > 0 and r1["paired_vs_each_baseline"][0]["excludes_zero"]
    assert r1["ACCEPT"] is None  # single baseline: seed SD not evaluable
    # three seeds with tiny spread -> accept; with huge spread -> reject although CI excludes zero
    tight = [mk(0.0, rng.normal(0, 0.01, 400) * 0 + off) for off in (0.0, 0.001, -0.001)]
    r = P.evaluate(tight, b, "bpb", reps=500, seed=3)
    assert r["ACCEPT"] is True
    loose = [mk(0.0, z + off) for off in (0.0, 0.3, -0.3)]
    r = P.evaluate(loose, b, "bpb", reps=500, seed=3)
    assert r["rule_ci_excludes_zero_all_runs"] is False or r["rule_delta_gt_3sd"] is False
    assert r["ACCEPT"] is False


def test_mismatched_sets_refused():
    mk, z, _ = _runs(0)
    a = mk(0.0, z); b = ({"set_sha256": "other"}, a[1])
    try:
        P.evaluate([a], b, "bpb", reps=10)
        raise AssertionError("should refuse")
    except ValueError:
        pass


def test_val_anchor_with_fake_sampler():
    class Tok(CharTok):
        def decode(self, ids): return "".join("é" for _ in ids)  # 2 bytes per token
    class S:
        val = {"general": True, "stories": True}
        def val_batches(self, name, n, bs, device):
            g = torch.Generator().manual_seed(7)
            for i in range(0, n, bs):
                m = min(bs, n - i)
                x = torch.randint(1, 32, (m, 8), generator=g); y = torch.randint(1, 32, (m, 8), generator=g)
                y[:, :2] = -100
                yield x, y, None
    rows, sha = N.score_val_anchor(Uniform(), S(), Tok(), CPU, 5, 2)
    rows2, sha2 = N.score_val_anchor(Uniform(), S(), Tok(), CPU, 5, 2)
    assert sha == sha2 and len(rows) == 10 and rows[0]["n_tokens"] == 6 and rows[0]["n_bytes"] == 12
    assert math.isclose(rows[0]["nll"], 6 * math.log(32), rel_tol=1e-5)
    s = N.summarize("val_anchor", rows)
    assert math.isclose(s["bpb"], 6 * math.log(32) / math.log(2) / 12, rel_tol=1e-5)
    assert set(s["stratified"]) == {"general", "stories"}


def test_real_blimp_file_smoke():
    d = N.DEFAULT_DATA
    if not (d / "sets" / "blimp.jsonl").exists():
        return
    items, _ = N.load_set(d, "blimp")
    assert len(items) == 67000 and len({i["paradigm"] for i in items}) == 67
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(__file__).resolve().parents[1] / "tokenizer.json"))
    model = tiny(); model.cfg.vocab_size  # vocab 32 < 8192: only check scoring plumbing with a clamp tokenizer
    class Clamp:
        def encode(self, t, add_special_tokens=False):
            class R: pass
            r = R(); r.ids = [i % 31 + 1 for i in tok.encode(t, add_special_tokens=False).ids]; return r
    rows = N.score_blimp(model, Clamp(), 0, items[:4] + items[40000:40004], CPU, 4)
    assert len(rows) == 8 and all(math.isfinite(r["margin"]) for r in rows)
