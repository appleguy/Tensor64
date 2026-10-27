"""Map a 16K student BPE vocabulary onto a teacher BPE vocabulary (both byte-level).

For every student token (a byte-level string) report the teacher pieces that BPE gives the
same string. Used to initialise a zero-training tokenizer transplant (stage T0)."""
import json, collections
from tokenizers import Tokenizer


def build(student_path, teacher_path):
    st = json.load(open(student_path))
    tt = Tokenizer.from_file(teacher_path)
    tv = tt.get_vocab()
    sv = st["model"]["vocab"]  # token string -> id
    pieces = {}
    for s, sid in sv.items():
        if s in tv:
            pieces[sid] = [tv[s]]
        else:
            pieces[sid] = [t.id for t in tt.model.tokenize(s)]
    return sv, pieces, tv


if __name__ == "__main__":
    import sys
    sv, pieces, tv = build(sys.argv[1], sys.argv[2])
    c = collections.Counter(len(v) for v in pieces.values())
    exact = sum(1 for s, i in sv.items() if s in tv)
    print("student tokens", len(sv), "exact teacher tokens", exact, "pieces-per-token histogram", sorted(c.items()))
    multi = [(s, pieces[i]) for s, i in sv.items() if len(pieces[i]) > 1][:12]
    print(multi)
