import hashlib
import json
from types import SimpleNamespace

import pytest

from experiments.g2b_sft_design.sft_open import load_raw_story_documents, pack_documents
from experiments.g2b_sft_design.templates import BOS, EOS, IGNORE


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(ids=[ord(ch) for ch in text])


def test_story_no_chat_template_and_exact_eos(tmp_path):
    p = tmp_path / "raw.jsonl"
    text = "Once a miller found a seed."
    p.write_text(json.dumps(dict(record_id=hashlib.sha256(text.encode()).hexdigest(), text=text)) + "\n")
    docs = load_raw_story_documents(p, Tokenizer())
    assert docs[0]["x"] == [BOS, *map(ord, text)]
    assert docs[0]["y"] == [*map(ord, text), EOS]
    packed, kd = pack_documents(docs, {}, 16, 2, "test")
    labels = [t for w in packed for t in w["y"] if t != IGNORE]
    assert labels == docs[0]["y"]
    assert kd == {}
    assert packed[1]["left"] == docs[0]["x"][14:16]


@pytest.mark.parametrize("text,mode", [(" ", "empty"), ("real story", "changed"), ("real story", "repeat"), ("\x02text", "control")])
def test_bad_story_refusal(tmp_path, text, mode):
    p = tmp_path / "raw.jsonl"
    h = hashlib.sha256(text.encode()).hexdigest()
    row = json.dumps(dict(record_id=h if mode != "changed" else "0"*64, text=text)) + "\n"
    p.write_text(row * (2 if mode == "repeat" else 1))
    with pytest.raises(ValueError):
        load_raw_story_documents(p, Tokenizer())
