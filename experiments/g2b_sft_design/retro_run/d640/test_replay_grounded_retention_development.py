import json

import pytest

from experiments.g2b_sft_design.retro_run.d640 import replay_grounded_retention_development as g


def test_exact_target_prefix_and_chat_abi(monkeypatch):
    monkeypatch.setattr(g, "text_ids", lambda _, s: [x+10 for x in s.encode()])
    rows = [dict(id=i, context=f"Note {i}: blue.", question="What color?", stem="It is", answer="blue")
            for i in range(12)]
    _, (chat, raw) = g.prepare(rows, None)[0]
    assert chat[:2] == [g.BOS, g.USER]
    assert chat[-2:] == [g.EOT, g.ASSISTANT]
    assert raw == [g.BOS, *g.text_ids(None, "Note 0: blue.\nIt is")]
    rows[1]["stem"] = "The answer is blue"
    with pytest.raises(ValueError):
        g.prepare(rows, None)


def test_separate_content_and_unsupported_axes(tmp_path):
    rows = [dict(id=i, form=f) for i in range(12) for f in g.FORMS]
    grades = [dict(**r, target_correct=r["id"]<6, unsupported_claim=r["id"]%2==0,
                   reason="diagnostic") for r in rows]
    files = [tmp_path/"outputs", tmp_path/"ratings"]
    for p, content in zip(files, [rows, grades], strict=True):
        p.write_text("".join(json.dumps(x)+"\n" for x in content))
    r = g.rate(files[0],g.file_sha(files[0]),files[1],g.file_sha(files[1]))
    assert r["by_form"]["chat"] == dict(target_correct=6,no_unsupported=6,both=3)
    files[1].write_text("{}")
    with pytest.raises(ValueError):
        g.rate(files[0],g.file_sha(files[0]),files[1],r["ratings_sha256"])
