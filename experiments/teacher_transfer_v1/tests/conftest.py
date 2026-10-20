import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEXT = ("the quick brown fox jumps over the lazy dog. " * 40 + "Wörld ünïcode ✓ text, naïve café 日本語. " * 20
        + "numbers 12345 and punctuation!? (ok) " * 30)


def train_bpe(vocab_size, texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<|endoftext|>"],
                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tk


@pytest.fixture(scope="session")
def toks(tmp_path_factory):
    """teacher (vocab 700) and a student whose merges are a strict prefix of the teacher's (vocab 400)."""
    import json
    from tokenizers import Tokenizer
    teacher = train_bpe(700, [TEXT])
    d = json.loads(teacher.to_str())
    nmerge = 400 - 256 - 1
    sv = {t: i for t, i in d["model"]["vocab"].items() if i < 400}
    sd = json.loads(teacher.to_str())
    sd["model"]["vocab"] = sv
    sd["model"]["merges"] = d["model"]["merges"][:nmerge]
    sd["added_tokens"] = [a for a in sd["added_tokens"] if a["id"] < 400]
    student = Tokenizer.from_str(json.dumps(sd))
    p = tmp_path_factory.mktemp("tok")
    teacher.save(str(p / "teacher.json"))
    student.save(str(p / "student.json"))
    return teacher, student, p / "teacher.json", p / "student.json"


@pytest.fixture(scope="session")
def tiny_lm():
    """Randomly initialised 2-layer causal transformer with the HF call contract (.logits).
    Pure torch: `import transformers` fails in the Mac anaconda env (scipy dlopen error), so a real
    HF tiny model cannot be built here; the scorer only needs model(input_ids, attention_mask).logits."""
    import types
    import torch
    import torch.nn as nn

    class Tiny(nn.Module):
        def __init__(self, v=700, d=32):
            super().__init__()
            self.emb = nn.Embedding(v, d)
            self.pos = nn.Embedding(4096, d)
            layer = nn.TransformerEncoderLayer(d, 2, 64, dropout=0.0, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.head = nn.Linear(d, v, bias=False)
            nn.init.normal_(self.emb.weight, std=0.02)
            self.head.weight = self.emb.weight

        def forward(self, input_ids, attention_mask=None):
            L = input_ids.shape[1]
            x = self.emb(input_ids) + self.pos(torch.arange(L))
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
            return types.SimpleNamespace(logits=self.head(self.enc(x, mask=causal)))

    torch.manual_seed(0)
    return Tiny().eval()
