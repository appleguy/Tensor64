import json
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from conftest import TEXT
import teacher_p1_map as pm

PRIV = Path("/Volumes/NVM/Tensor64-Private/working")
FROZEN_SHA = "3e895319596c64cf4f9103f4dc1dc12d657c6421152291bad7a0a7894ddac255"
LFM_TOK = PRIV / "training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/tokenizer_compat_v3_20261024/pinned_tokenizers/lfm25.tokenizer.json"
LFM_TOK_SHA = "c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"


def _corpus(n=3000, seed=3):
    rng = np.random.default_rng(seed)
    letters = np.array(list("etaoinshrdlucmfwypvbgkjqxz"))
    w = [("".join(letters[np.minimum(rng.geometric(0.12, size=rng.integers(2, 9)) - 1, 25)])) for _ in range(n)]
    return TEXT + " ".join(w)


def _bpe(vocab, specials, texts=None):
    texts = texts or (_corpus(),)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(list(texts), trainers.BpeTrainer(vocab_size=vocab, special_tokens=specials,
                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tk


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Nemotron-like teacher (no <|endoftext|>; <unk>=0 <s>=1 </s>=2 <think>) and a student with <|endoftext|>=0 <|pad|>=1."""
    teacher = _bpe(700, ["<unk>", "<s>", "</s>", "<think>"])
    student = _bpe(330, ["<|endoftext|>", "<|pad|>"])
    p = tmp_path_factory.mktemp("p1")
    teacher.save(str(p / "t.json"))
    student.save(str(p / "s.json"))
    return teacher, student, p / "t.json", p / "s.json"


def test_all_teacher_added_tokens_excluded_without_pairs(pair):
    teacher, _, tp, sp = pair
    dim = teacher.get_vocab_size(with_added_tokens=True) + 20
    proj, meta = pm.build_p1(sp, tp, dim)
    assert (proj[:4] == -1).all() and meta["teacher_added_excluded"] == 4 and meta["shared_special_kept"] == {}
    assert (proj[teacher.get_vocab_size(with_added_tokens=True):] == -1).all()          # padded logit rows
    assert meta["unmapped_padded_rows"] == 20 and meta["unmapped_rows"] == 4 + 20
    assert proj.dtype == np.int64 and proj.shape == (dim,)
    assert (proj[proj >= 0] < 330).all()


def test_eos_pair_is_kept_and_other_specials_stay_excluded(pair):
    teacher, student, tp, sp = pair
    dim = teacher.get_vocab_size(with_added_tokens=True)
    proj, meta = pm.build_p1(sp, tp, dim, {2: 0})
    assert proj[2] == 0 and (proj[[0, 1, 3]] == -1).all()
    assert meta["shared_special_kept"] == {"2": 0} and meta["shared_special_names"] == {"2": "</s>"} and meta["policy"].endswith("eos-pair")
    base, _ = pm.build_p1(sp, tp, dim)
    keep = np.ones(dim, bool)
    keep[2] = False
    assert np.array_equal(proj[keep], base[keep])                                       # nothing else changed


def test_first_piece_contract_for_regular_tokens(pair):
    teacher, student, tp, sp = pair
    from tt_common import token_bytes
    proj, _ = pm.build_p1(sp, tp, teacher.get_vocab_size(with_added_tokens=True), {2: 0})
    tv = teacher.get_vocab()
    sv = student.get_vocab()
    n_expanded = 0
    for s_, t_ in tv.items():
        if t_ < 4:
            continue
        assert token_bytes(s_) is not None
        if s_ in sv:
            assert proj[t_] == sv[s_]
        else:
            assert proj[t_] == student.model.tokenize(s_)[0].id
            n_expanded += 1
    assert n_expanded > 20


@pytest.mark.parametrize("bad", [{5: 0}, {2: 7}, {10 ** 6: 0}])
def test_eos_pair_must_be_added_tokens_inside_the_logit_width(pair, bad):
    teacher, _, tp, sp = pair
    with pytest.raises(ValueError):
        pm.build_p1(sp, tp, teacher.get_vocab_size(with_added_tokens=True), bad)


def test_cli_writes_map_meta_and_checks_expected_sha(pair, tmp_path):
    teacher, _, tp, sp = pair
    dim = teacher.get_vocab_size(with_added_tokens=True)
    argv = ["--teacher-tokenizer", str(tp), "--student-tokenizer", str(sp), "--logits-dim", str(dim), "--eos-pair", "2:0",
            "--label", "t", "--out", str(tmp_path)]
    assert pm.main(argv) == 0
    meta = json.loads((tmp_path / "t.P1_meta.json").read_text())
    assert pm.sha256_file(tmp_path / "t.P1_projection.npy") == meta["projection_sha256"]
    assert np.array_equal(np.load(tmp_path / "t.P1_projection.npy"), pm.build_p1(sp, tp, dim, {2: 0})[0])
    assert pm.main(argv + ["--expect-sha256", "0" * 64]) == 2
    assert pm.main(argv + ["--expect-sha256", meta["projection_sha256"]]) == 0


@pytest.mark.skipif(not (PRIV / "teacher_transfer_v1/qwen38/Qwen_Qwen3.8-Flash-Next/tokenizer.json").exists(), reason="Private Qwen tokenizer absent")
def test_reproduces_the_frozen_qwen_map_byte_for_byte():
    """Method check: same producer contract as the frozen B2-50 map 3e895319... (content-shared <|endoftext|>, 32 added excluded)."""
    root = Path(__file__).resolve().parents[3]
    proj, meta = pm.build_p1(root / "experiments/t64_quality/tokenizer.json",
                             PRIV / "teacher_transfer_v1/qwen38/Qwen_Qwen3.8-Flash-Next/tokenizer.json", 248320)
    assert meta["projection_sha256"] == FROZEN_SHA
    assert meta["shared_special_kept"] == {"248044": 0} and meta["mapped_rows"] == 248045 and meta["unmapped_rows"] == 275


@pytest.fixture(scope="module")
def shared_pair(tmp_path_factory):
    """Teacher whose added tokens share CONTENT with the student's (<|endoftext|>, <|pad|>): the default policy keeps them."""
    teacher = _bpe(700, ["<|pad|>", "<|endoftext|>", "<|im_end|>"])
    student = _bpe(330, ["<|endoftext|>", "<|pad|>"])
    p = tmp_path_factory.mktemp("p1shared")
    teacher.save(str(p / "t.json"))
    student.save(str(p / "s.json"))
    return teacher, p / "t.json", p / "s.json"


def test_text_no_added_policy_drops_content_shared_specials_the_default_keeps(shared_pair):
    teacher, tp, sp = shared_pair
    dim = teacher.get_vocab_size(with_added_tokens=True)
    base, bmeta = pm.build_p1(sp, tp, dim)
    assert bmeta["policy"] == "shared-specials-v1" and bmeta["shared_special_kept"] == {"0": 1, "1": 0}   # default unchanged
    proj, meta = pm.build_p1(sp, tp, dim, policy="text-no-added-v1")
    assert meta["policy"] == "text-no-added-v1" and meta["shared_special_kept"] == {}
    assert meta["teacher_added_excluded"] == 3 and (proj[:3] == -1).all()
    assert np.array_equal(proj[3:], base[3:])                                           # only added ids differ
    assert meta["projection_sha256"] != bmeta["projection_sha256"]


def test_text_no_added_policy_rejects_eos_pairs_and_unknown_policy(shared_pair):
    teacher, tp, sp = shared_pair
    dim = teacher.get_vocab_size(with_added_tokens=True)
    with pytest.raises(ValueError, match="forbids EOS pairs"):
        pm.build_p1(sp, tp, dim, {2: 0}, policy="text-no-added-v1")
    with pytest.raises(ValueError, match="unknown projection policy"):
        pm.build_p1(sp, tp, dim, policy="nope")


def test_cli_policy_flag_is_opt_in(shared_pair, tmp_path):
    teacher, tp, sp = shared_pair
    dim = teacher.get_vocab_size(with_added_tokens=True)
    argv = ["--teacher-tokenizer", str(tp), "--student-tokenizer", str(sp), "--logits-dim", str(dim), "--out", str(tmp_path)]
    assert pm.main(argv + ["--label", "d"]) == 0
    assert pm.main(argv + ["--label", "n", "--policy", "text-no-added-v1"]) == 0
    d = json.loads((tmp_path / "d.P1_meta.json").read_text())
    n = json.loads((tmp_path / "n.P1_meta.json").read_text())
    assert d["policy"] == "shared-specials-v1" and n["policy"] == "text-no-added-v1"


@pytest.mark.skipif(not LFM_TOK.exists(), reason="pinned LFM tokenizer absent from Private")
def test_lfm_policy_digests_reproduce_chatgpt_d01_audit():
    """d01 turn 8/9 acceptance digests (re-run by t64-codesign 2026-10-24): historical eos-pair map and the text-only map."""
    root = Path(__file__).resolve().parents[3]
    assert pm.sha256_file(LFM_TOK) == LFM_TOK_SHA
    student = root / "experiments/t64_quality/tokenizer.json"
    hist, hmeta = pm.build_p1(student, LFM_TOK, 128000, {124900: 0})
    assert hmeta["projection_sha256"] == "dbb39d2aac0acfa796d33a5c8c5b1a0f1c64fedcaa89ca878b3ef609df8c0b32"
    text, tmeta = pm.build_p1(student, LFM_TOK, 128000, policy="text-no-added-v1")
    assert tmeta["projection_sha256"] == "d796d7ffbe71752e082a2d66fc462b978c3d542dd8539e134d2b4cd23077f850"
    assert tmeta["mapped_rows"] == 124893 and tmeta["teacher_added_excluded"] == 124 and tmeta["shared_special_kept"] == {}
    assert np.flatnonzero(hist != text).tolist() == [124893, 124895, 124900]


def test_logits_dim_below_the_tokenizer_vocab_is_refused(pair):
    """d10 F07: a head narrower than the tokenizer used to map the first `logits_dim` ids and report 0 unmapped rows."""
    teacher, _, tp, sp = pair
    size = teacher.get_vocab_size(with_added_tokens=True)
    with pytest.raises(ValueError, match="below the teacher tokenizer size"):
        pm.build_p1(sp, tp, size - 1)
    proj, meta = pm.build_p1(sp, tp, size)                       # equal width stays legal
    assert proj.shape == (size,) and meta["unmapped_padded_rows"] == 0
