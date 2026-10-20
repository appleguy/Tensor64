import json

import torch

import subset_exact_scorer as sx
import transfer_init as ti
from tt_common import bytes_to_token_str


def _vocab_sizes(teacher):
    return teacher.get_vocab_size()


def test_copied_rows_bit_identical_and_fvt(toks, tmp_path):
    teacher, student, tp, sp = toks
    d = json.loads(student.to_str())
    odd = bytes_to_token_str(b"qxzjvk")
    d["model"]["vocab"][odd] = 400
    d["model"]["vocab"]["<|pad|>"] = 401
    d["added_tokens"].append({"id": 401, "content": "<|pad|>", "single_word": False, "lstrip": False,
                              "rstrip": False, "normalized": False, "special": True})
    p = tmp_path / "s2.json"
    p.write_text(json.dumps(d))
    m = sx.build_map(p, tp, teacher)
    g = torch.Generator().manual_seed(1)
    for dt in (torch.float32, torch.bfloat16):
        T = torch.randn(_vocab_sizes(teacher), 16, generator=g).to(dt)
        sl, src = ti.build_slice(T, m)
        assert sl.dtype == dt and sl.shape == (402, 16)
        ex = [i for i, t in enumerate(m.exact) if t >= 0]
        assert len(ex) == len(student.get_vocab())
        assert torch.equal(sl[ex], T[torch.tensor([m.exact[i] for i in ex])])      # bit identical
        assert (sl[ex].view(torch.int16 if dt == torch.bfloat16 else torch.int32)
                == T[torch.tensor([m.exact[i] for i in ex])].view(torch.int16 if dt == torch.bfloat16 else torch.int32)).all()
        assert int(src[400]) == ti.SRC_FVT and int(src[401]) == ti.SRC_MEAN
        assert (src == ti.SRC_EXACT).sum() == len(ex)
        want = T[torch.tensor(m.expansion[400])].float().mean(0).to(dt)
        assert torch.equal(sl[400], want)
        assert torch.equal(sl[401], sl[ex].float().mean(0).to(dt))
