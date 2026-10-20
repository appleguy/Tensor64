import json

import pytest
from tokenizers import Tokenizer

import pruned_qwen_tokenizer as pq
from conftest import TEXT, train_bpe


def _corpus():
    import random
    rnd = random.Random(0)
    syl = ["ka", "to", "mi", "ren", "sol", "qu", "ber", "an", "ith", "or", "ex", "dun", "lo", "vi", "mar", "zen"]
    words = ["".join(rnd.choice(syl) for _ in range(rnd.randint(1, 4))) for _ in range(1500)]
    return TEXT + " ".join(rnd.choice(words) for _ in range(40000))


CORPUS = _corpus()


@pytest.fixture(scope="module")
def qwenlike():
    tk = train_bpe(1500, [CORPUS])
    d = json.loads(tk.to_str())
    d["normalizer"] = {"type": "NFC"}
    return Tokenizer.from_str(json.dumps(d)), d


def test_closure_contains_parents_and_bytes(qwenlike):
    _, d = qwenlike
    q = pq.QwenBPE(d)
    for t in list(q.producer)[:200]:
        c = q.closure(t)
        assert t in c
        for x in c:
            _, a, b = q.producer[x]
            assert (a in c or a in q.bytes) and (b in c or b in q.bytes)


def test_pruned_vocab_is_closed_and_a_qwen_subset(qwenlike):
    tk, d = qwenlike
    q = pq.QwenBPE(d)
    freq = pq.count_tokens(tk, [CORPUS])
    v = 800
    pd = pq.build_pruned(q, freq, v)
    vocab = pd["model"]["vocab"]
    assert len(vocab) == v and sorted(vocab.values()) == list(range(v))
    assert all(s in q.vocab for s in vocab if s not in pq.SPECIALS)
    assert all(b in vocab for b in q.bytes)
    for s in vocab:
        if s in pq.SPECIALS or s in q.bytes:
            continue
        _, a, b = q.producer[s]
        assert a in vocab and b in vocab
    # merges are a subsequence of the original in the same order
    it = iter(d["model"]["merges"])
    assert all(m in it for m in pd["model"]["merges"])


def test_roundtrip_bytes_and_every_token_in_qwen(qwenlike):
    tk, d = qwenlike
    q = pq.QwenBPE(d)
    freq = pq.count_tokens(tk, [CORPUS])
    pt = Tokenizer.from_str(json.dumps(pq.build_pruned(q, freq, 700)))
    unseen = "zebra qxj ✓ 日本語 ünï\n\n  tabs\t!"
    for text in (CORPUS[:5000], unseen):
        ids = pt.encode(text, add_special_tokens=False).ids
        assert pt.decode(ids, skip_special_tokens=False) == text
        assert {pt.id_to_token(i) for i in ids} <= set(q.vocab)


def test_patch_ours_keeps_ids(qwenlike):
    tk, d = qwenlike
    q = pq.QwenBPE(d)
    freq = pq.count_tokens(tk, [CORPUS])
    ours = json.loads(pq.Tokenizer.from_str(json.dumps(pq.build_pruned(q, freq, 600))).to_str())
    # make ours contain one non-Qwen token in the last slot
    last = max(ours["model"]["vocab"].values())
    victim = [s for s, i in ours["model"]["vocab"].items() if i == last][0]
    del ours["model"]["vocab"][victim]
    ours["model"]["vocab"][pq.bytes_to_unicode()[0x41] * 2 + "ZZ#"] = last  # not a Qwen token
    pd, st = pq.patch_ours(q, ours, freq)
    assert sorted(pd["model"]["vocab"].values()) == list(range(600))
    assert st["ours_non_qwen_slots"] == 1
    for s in ours["model"]["vocab"]:
        if s in pd["model"]["vocab"]:
            assert pd["model"]["vocab"][s] == ours["model"]["vocab"][s]
