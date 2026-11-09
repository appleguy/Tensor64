import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

from test_teacher_p1_map import _bpe
import teacher_cache_packet as cp
import teacher_p1_map as pm
import t64_cache_hf as ch

PRIV = Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
BOS, EOS = 1, 2


@pytest.fixture(scope="module")
def toks(tmp_path_factory):
    """Nemotron-like teacher (<unk>=0 <s>=1 </s>=2 <think>=3) and student (<|endoftext|>=0 <|pad|>=1), file paths included."""
    teacher = _bpe(700, ["<unk>", "<s>", "</s>", "<think>"])
    student = _bpe(330, ["<|endoftext|>", "<|pad|>"])
    p = tmp_path_factory.mktemp("cp")
    teacher.save(str(p / "t.json"))
    student.save(str(p / "s.json"))
    return teacher, student, p / "t.json", p / "s.json"


def _enc(student, text):
    return student.encode(text, add_special_tokens=False).ids


def test_plan_window_prompt_and_alignment(toks):
    teacher, student, _, _ = toks
    a, b = "the quick brown fox jumps", "over the lazy dog"
    ids = _enc(student, a) + [0] + _enc(student, b)
    prompt, loc = cp.plan_window(ids, student, teacher, BOS, EOS)
    assert prompt[0] == BOS and prompt.count(EOS) == 1 and prompt[1 + len(teacher.encode(a, add_special_tokens=False).ids)] == EOS
    assert prompt == [BOS] + teacher.encode(a, add_special_tokens=False).ids + [EOS] + teacher.encode(b, add_special_tokens=False).ids
    assert len(loc) == len(ids) and loc[len(_enc(student, a))] == prompt.index(EOS)        # the EOS token's row is the </s> prompt index
    assert loc[-1] == len(prompt) - 1


def test_student_token_ending_inside_a_teacher_token_has_no_row(toks):
    teacher, student, _, _ = toks
    text = "the quick brown fox jumps over the lazy dog and the lazy dog"
    ids = _enc(student, text)
    prompt, loc = cp.plan_window(ids, student, teacher, BOS, EOS)
    t_ends = set(np.cumsum([len(cp.token_bytes(teacher.id_to_token(t))) for t in prompt[1:]]).tolist())
    s_ends = np.cumsum([len(cp.token_bytes(student.id_to_token(t))) for t in ids]).tolist()
    for e, l in zip(s_ends, loc):
        assert (l >= 0) == (e in t_ends)


def test_rejections(toks):
    teacher, student, _, _ = toks
    with pytest.raises(ValueError, match="unexpected_teacher_control_in_text"):
        cp.plan_window(_enc(student, "a <think> b"), student, teacher, BOS, EOS)
    with pytest.raises(ValueError, match="unsupported_student_special_or_id"):
        cp.plan_window([1, 5], student, teacher, BOS, EOS)                                  # <|pad|> in a window
    lead = [i for i in range(330) if cp.token_bytes(student.id_to_token(i)) == bytes([0xE6])]   # first byte of a 3-byte UTF-8 sequence
    assert lead
    with pytest.raises(UnicodeDecodeError):                                                       # a window cut inside it
        cp.plan_window(_enc(student, "ab") + lead, student, teacher, BOS, EOS)


def _record(tmp, student, n_micro=2):
    rng = np.random.default_rng(0)
    text = "the quick brown fox jumps over the lazy dog. numbers 12345 and punctuation!? (ok) naive cafe. " * 6
    base = _enc(student, text)
    x = np.zeros((n_micro, 32, 256), np.uint16)
    y = np.full((n_micro, 32, 256), cp.PAD_LABEL, np.uint16)
    lens = np.zeros((n_micro, 32), np.int64)
    for m in range(n_micro):
        for r in range(32):
            off = int(rng.integers(0, 20))
            w = base[off:off + 100]
            if r % 5 == 0:
                w = w[:30] + [0] + w[30:]
            n = len(w) - 1
            x[m, r, :len(w)] = w
            y[m, r, :n] = w[1:]
            lens[m, r] = n
    sha = np.stack([np.frombuffer(cp.micro_sha(x[i]), dtype=np.uint8) for i in range(n_micro)])
    rec = tmp / "rec"
    rec.mkdir()
    for name, a in dict(x=x, y=y, left=np.zeros((n_micro, 32, 2), np.uint16), y_len=lens, sha=sha).items():
        np.save(rec / f"{name}.npy", a)
    return rec


@pytest.fixture()
def built(toks, tmp_path):
    teacher, student, tp, sp = toks
    rec = _record(tmp_path, student)
    pdir = tmp_path / "map"
    assert pm.main(["--teacher-tokenizer", str(tp), "--student-tokenizer", str(sp), "--logits-dim", str(teacher.get_vocab_size(True)),
                    "--eos-pair", "2:0", "--label", "m", "--out", str(pdir)]) == 0
    out = tmp_path / "packet"
    argv = ["--record", str(rec), "--student-tokenizer", str(sp), "--teacher-tokenizer", str(tp), "--bos-id", "1", "--eos-id", "2",
            "--projection", str(pdir / "m.P1_projection.npy"), "--projection-meta", str(pdir / "m.P1_meta.json"), "--model-id", "tiny",
            "--chunk-out-dir", str(tmp_path / "chunks"), "--out", str(out)]
    return out, argv, rec, pdir


def test_packet_layout_plan_spec_and_request_validation(built, toks):
    out, argv, rec, pdir = built
    teacher, student, _, _ = toks
    assert cp.main(argv) == 0
    plan = json.loads((out / "PLAN.json").read_text())
    spec = json.loads((out / "SPEC_CANDIDATE_NOT_ADMITTED.json").read_text())
    assert plan["n_micro"] == 2 and len(plan["chunks"]) == 1 and plan["teacher_bos_id"] == 1 and plan["teacher_eos_id"] == 2
    assert plan["aligned_labelled_positions"] == int(np.load(out / "valid.npy").sum()) > 0
    sent = json.loads((out / "requests/sentinel.json").read_bytes())
    chunk = json.loads((out / "requests/chunk-000.json").read_bytes())
    assert {s["sample_id"].split(":")[0] for s in sent["samples"]} == {"0"} and len(chunk["samples"]) > len(sent["samples"])
    for name, want in ((plan["chunks"][0]["request"], plan["chunks"][0]["request_sha256"]), ("sentinel.json", plan["sentinel"]["request_sha256"])):
        assert hashlib.sha256((out / "requests" / name).read_bytes()).hexdigest() == want
    assert set(spec["request_sha256"]) == set(spec["cache"]["chunks"]) and len(spec["cache"]["chunks"]) == 2
    assert spec["teacher_bos_id"] == 1 and spec["shared_special_map"] == {"2": 0} and spec["teacher_vocab"] == teacher.get_vocab_size(True)
    assert spec["cache"]["top_k"] == 64
    assert spec["excluded_teacher_special_ids"] == [0, 1, 3]                       # every added token except the kept </s>
    meta = json.loads((pdir / "m.P1_meta.json").read_text())
    assert spec["projection_sha256"] == meta["projection_sha256"] == pm.sha256_file(pdir / "m.P1_projection.npy")
    ch.validate_request(chunk, spec, spec["teacher_vocab"])
    ch.validate_request(sent, spec, spec["teacher_vocab"])
    # every selected row's teacher token ends where the labelled student token ends: replay the binding independently
    index, valid = np.load(out / "canonical_logit_index.npy"), np.load(out / "valid.npy")
    x = np.load(rec / "x.npy")
    for s in chunk["samples"][:12]:
        m, b = map(int, s["sample_id"].split(":"))
        assert s["student_positions"] == np.flatnonzero(valid[m, b]).tolist()
        assert s["logit_rows"] == index[m, b, valid[m, b] == 1].tolist()
        labels = np.load(rec / "y.npy")[m, b]
        n = int(np.flatnonzero(labels != cp.PAD_LABEL).max()) + 1
        prompt, _ = cp.plan_window(np.concatenate((x[m, b, :n], np.asarray([labels[n - 1]], dtype=x.dtype))),
                                   student, teacher, 1, 2)
        assert s["prompt_ids"] == prompt
        assert s["gold_teacher_ids"] == [s["prompt_ids"][r + 1] for r in s["logit_rows"]]
        assert s["gold_student_ids"] == [int(labels[pos]) for pos in s["student_positions"]]


def test_packet_is_never_overwritten(built):
    out, argv, _, _ = built
    assert cp.main(argv) == 0
    with pytest.raises(SystemExit):
        cp.main(argv)


def test_n_micro_limit_builds_a_prefix_and_one_is_refused(built, toks, tmp_path):
    out, argv, rec, _ = built
    with pytest.raises(SystemExit):
        cp.main(argv + ["--n-micro", "1"])                                                   # sentinel == chunk-000 body
    (tmp_path / "x").mkdir()
    big = _record(tmp_path / "x", toks[1], n_micro=3)
    argv = [str(big) if v == str(rec) else v for v in argv]
    assert cp.main(argv + ["--n-micro", "2"]) == 0
    plan = json.loads((out / "PLAN.json").read_text())
    assert plan["n_micro"] == 2 and np.load(out / "valid.npy").shape[0] == 2


@pytest.mark.skipif(not (PRIV / "distillation_tokenizer_20261022/cache_writer_20261023/requests/chunk-000.json").exists(), reason="Private packet absent")
def test_qwen_ids_reproduce_the_existing_chunk_000_and_sentinel_bytes(tmp_path):
    root = Path(__file__).resolve().parents[3]
    rec = PRIV / "evidence_20261023/kd_record6096_replay"
    teacher = PRIV.parent / "teacher_transfer_v1/qwen38/Qwen_Qwen3.8-Flash-Next/tokenizer.json"
    if not (rec.exists() and teacher.exists()):
        pytest.skip("Private record or Qwen tokenizer absent")
    student = Tokenizer.from_file(str(root / "experiments/t64_quality/tokenizer.json"))
    cp.build_plan(rec, student, Tokenizer.from_file(str(teacher)), 248044, 248044, tmp_path, n_micro=40, log=lambda *_: None)
    old = PRIV / "distillation_tokenizer_20261022/cache_writer_20261023/requests"
    for name in ("chunk-000.json", "sentinel.json"):
        before = json.loads((old / name).read_bytes())
        after = json.loads((tmp_path / "requests" / name).read_bytes())
        old_samples = {s["sample_id"]: s for s in before["samples"]}
        for s in after["samples"]:
            assert s["gold_teacher_ids"] == [s["prompt_ids"][r + 1] for r in s["logit_rows"]]
            assert len(s["gold_student_ids"]) == len(s["student_positions"])
            prior = old_samples.get(s["sample_id"])
            if prior is None:
                continue
            prior_rows = dict(zip(prior["student_positions"], prior["logit_rows"]))
            current_rows = dict(zip(s["student_positions"], s["logit_rows"]))
            for student_pos in set(prior_rows) & set(current_rows):
                old_r, new_r = prior_rows[student_pos], current_rows[student_pos]
                assert prior["prompt_ids"][:old_r + 1] == s["prompt_ids"][:new_r + 1]


@pytest.fixture(scope="module")
def wide_toks(tmp_path_factory):
    """Student vocab 600: neither 8192 nor the 330 of `toks`, so any hardcoded student width shows."""
    teacher = _bpe(700, ["<unk>", "<s>", "</s>", "<think>"])
    student = _bpe(600, ["<|endoftext|>", "<|pad|>"])
    p = tmp_path_factory.mktemp("cpw")
    teacher.save(str(p / "t.json"))
    student.save(str(p / "s.json"))
    return teacher, student, p / "t.json", p / "s.json"


def _packet_argv(tmp_path, teacher, tp, sp, rec, name):
    pdir = tmp_path / f"map-{name}"
    assert pm.main(["--teacher-tokenizer", str(tp), "--student-tokenizer", str(sp), "--logits-dim", str(teacher.get_vocab_size(True)),
                    "--eos-pair", "2:0", "--label", "m", "--out", str(pdir)]) == 0
    return ["--record", str(rec), "--student-tokenizer", str(sp), "--teacher-tokenizer", str(tp), "--bos-id", "1", "--eos-id", "2",
            "--projection", str(pdir / "m.P1_projection.npy"), "--projection-meta", str(pdir / "m.P1_meta.json"), "--model-id", "tiny",
            "--chunk-out-dir", str(tmp_path / "chunks"), "--out", str(tmp_path / f"packet-{name}")]


def test_spec_and_label_check_follow_the_actual_student_vocab(wide_toks, tmp_path):
    """d10 F03: the producer certified 8192 student bins for any student (a 16K head winner would pass unchecked)."""
    teacher, student, tp, sp = wide_toks
    width = student.get_vocab_size(with_added_tokens=True)
    assert width not in (8192, 16384)
    rec = _record(tmp_path, student)
    assert cp.main(_packet_argv(tmp_path, teacher, tp, sp, rec, "ok")) == 0
    spec = json.loads((tmp_path / "packet-ok" / "SPEC_CANDIDATE_NOT_ADMITTED.json").read_text())
    assert spec["student_vocab"] == width
    # a label id outside this student's vocabulary but below the old 8192 constant is now refused
    y = np.array(np.load(rec / "y.npy"))
    y[0, 0, 0] = width + 5
    np.save(rec / "y.npy", y)
    with pytest.raises(ValueError, match="invalid_label_id"):
        cp.main(_packet_argv(tmp_path, teacher, tp, sp, rec, "bad"))


def test_packet_accepts_production_microbatch_16(toks, tmp_path):
    teacher, student, _, _ = toks
    rec = _record(tmp_path, student)
    for name in ("x", "y", "left", "y_len"):
        path = rec / (name + ".npy")
        arr = np.load(path)[:, :16].copy()
        np.save(path, arr)
    x = np.load(rec / "x.npy")
    np.save(rec / "sha.npy", np.stack([np.frombuffer(cp.micro_sha(row), dtype=np.uint8) for row in x]))
    out = tmp_path / "packet"
    plan = cp.build_plan(rec, student, teacher, BOS, EOS, out, log=lambda *_: None)
    assert np.load(out / "valid.npy").shape == (2, 16, 256)
    assert plan["aligned_labelled_positions"] > 0
    req = json.loads((out / "requests" / "chunk-000.json").read_text())
    assert max(int(s["sample_id"].split(":")[1]) for s in req["samples"]) == 15


def test_g2b_student_eos_translates_in_prompt(toks):
    teacher = toks[0]
    student = Tokenizer.from_file(str(Path(__file__).resolve().parents[2] / 'g2b_tokenizer' / 'p1_v1' / 'tokenizer.json'))
    eos = student.token_to_id('<|t64_eos|>')
    assert eos == 1
    ids = student.encode('ordinary text', add_special_tokens=False).ids + [eos]
    prompt, locations = cp.plan_window(ids, student, teacher, BOS, EOS)
    assert prompt[-1] == EOS and locations[-1] == len(prompt) - 1
