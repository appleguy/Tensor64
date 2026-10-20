import math, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.t64_quality import eval_factual_likelihood_v1 as E


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        class R: pass
        r = R(); r.ids = [2 + (ord(c) % 20) for c in text]
        return r


class UniformModel(torch.nn.Module):
    def forward(self, x):
        return torch.zeros(x.shape[0], x.shape[1], 32), None


def test_uniform_model_logp_is_log_vocab():
    sc = E.Scorer(UniformModel(), FakeTok())
    s, n = sc.cont_logp("User: hi\nAssistant:", "abc")
    assert n == 4 and math.isclose(s, -4 * math.log(32), rel_tol=1e-5)


def test_mc_can_normalize_by_utf8_bytes_or_characters():
    sc = E.Scorer(UniformModel(), FakeTok())
    score_b, bytes_n = sc.cont_logp_normalized("prompt", "é", "bytes")
    score_c, chars_n = sc.cont_logp_normalized("prompt", "é", "chars")
    assert math.isclose(score_b, score_c)
    assert bytes_n == 3  # the leading continuation space plus the two UTF-8 bytes
    assert chars_n == 2


def test_metrics_and_chance():
    recs = [{"cat": "a", "n": 4, "norm": [-1, -2, -3, -4], "sum": [-1, -2, -3, -4], "ans": 0},
            {"cat": "a", "n": 2, "norm": [-5, -2], "sum": [-5, -2], "ans": 0}]
    m = E.mc_metrics(recs)["all"]
    assert m["acc_norm"] == 0.5 and math.isclose(m["chance"], 0.375) and math.isclose(m["mean_margin"], (1 - 3) / 2)


def test_item_files_valid():
    import json
    d = Path(__file__).resolve().parent / "factual_likelihood_v1"
    items = [json.loads(l) for l in open(d / "items_v1.jsonl")]
    assert len({i["id"] for i in items}) == len(items)
    assert all(0 <= i["answer_index"] < len(i["choices"]) and len(i["choices"]) >= 2 for i in items)
    ff = [json.loads(l) for l in open(d / "freeform_v1.jsonl")]
    assert {f["id"] for f in ff} <= {i["id"] for i in items}


def test_factual_eval_loads_tokenizer_json_file_path():
    path = Path(__file__).resolve().parent / "tokenizer.json"
    tokenizer = E.load_eval_tokenizer(path)
    assert tokenizer.get_vocab_size(with_added_tokens=True) == 8192


def test_bpb_rescore_tokenizer_loader_accepts_tokenizer_json_file_path():
    from tokenizers import Tokenizer
    path = Path(__file__).resolve().parent / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    assert tokenizer.get_vocab_size(with_added_tokens=True) == 8192
