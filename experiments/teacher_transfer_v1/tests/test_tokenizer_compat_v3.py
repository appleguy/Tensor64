"""tokenizer_compat_v3: self-pair is 1.0 everywhere; a bytes-only student has teacher_ends_kept 1.0 and coverage = teacher/student tokens."""
import json
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

TOOL = Path(__file__).resolve().parents[1] / "tokenizer_compat_v3.py"
TEXTS = ["the cat sat on the mat. the cat ran.", "numbers 12345 and 6789, then the end.", "naïve café – déjà vu"] * 4


def _bpe(vocab_size: int, path: Path) -> Path:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(TEXTS, trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok.save(str(path))
    return path


def _run(tmp_path, teacher: Path, student: Path) -> dict:
    texts = tmp_path / "t.jsonl"
    texts.write_text("\n".join(json.dumps({"text": t}) for t in TEXTS))
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, str(TOOL), "--texts", str(texts), "--out", str(out), "--student", f"s={student}", "--teacher", f"t={teacher}"],
                   check=True, capture_output=True)
    return json.loads(out.read_text())["teachers"]["t"]["pairs"]["s"]


def test_self_pair_is_one(tmp_path):
    t = _bpe(400, tmp_path / "a.json")
    r = _run(tmp_path, t, t)
    assert r["boundary_coverage"] == 1.0 and r["teacher_ends_kept"] == 1.0 and r["occ_exact"] == 1.0 and r["vocab_exact"] == r["vocab_checked"]


def test_bytes_only_student(tmp_path):
    teacher = _bpe(400, tmp_path / "t.json")
    student = _bpe(256, tmp_path / "s.json")  # no merges: one token per byte
    r = _run(tmp_path, teacher, student)
    assert r["teacher_ends_kept"] == 1.0  # every teacher end is a byte boundary
    assert abs(r["boundary_coverage"] - r["teacher_tokens"] / r["student_tokens"]) < 1e-12
    assert r["boundary_coverage"] < 1.0
