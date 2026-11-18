from copy import deepcopy

import pytest

from experiments.g2b_sft_design.retro_run.d640 import score_prospective_story as s


class Tok:
    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


def inputs():
    panel = [dict(id=f"{family}-{i}", family=family,
                  parts={"prompt": f"Start {family} {i}", "reference": "not sent"})
             for family, n in s.COUNTS.items() for i in range(n)]
    control = [dict(id=r["id"], prompt=r["parts"]["prompt"], ids=[10, 1],
                    stop="eos", text="10") for r in panel if r["family"] != "retention"]
    return panel, control, deepcopy(control)


def freeze(panel, control, candidate):
    return s.freeze_rows(panel, control, candidate, Tok(), b"k" * 32)


def ratings(packet, key):
    result = []
    by_id = {k["id"]: k for k in key}
    for row in packet:
        side = by_id[row["id"]]["continued_side"]
        result.append({"id": row["id"], **{
            label: dict.fromkeys(row["rubric"], label == side) for label in ("A", "B")}})
    return result


def test_blinding_and_termination():
    p, old, new = inputs()
    eos = next(r for r in new if r["id"] == "eos-0")
    eos.update(ids=[11] * s.CAP, stop="cap", text=" ".join(["11"] * s.CAP))
    unexpected = next(r for r in new if r["id"] == "eos-1")
    unexpected.update(ids=[11, 2], stop="unexpected_control", text="11")
    packet, key = freeze(p, old, new)
    assert len(packet) == 24
    assert all(set(r) == {"id", "prompt", "A", "B", "rubric"} for r in packet)
    assert not ({r["id"] for r in p} & {r["id"] for r in packet})
    assert "not sent" not in str(packet)
    report = s.score_rows(key, ratings(packet, key))
    assert report["primary_joint"]["paired_delta"] == 1
    assert report["primary_joint"]["exact_two_sided_discordant_p"] == 2 / 4096
    assert report["stop"]["premature_eos"]["control"] == 12
    assert report["stop"]["resolved_eos"]["candidate"] == 10
    assert report["stop"]["cap"]["candidate"] == 1
    assert report["stop"]["unexpected_control"]["candidate"] == 1


@pytest.mark.parametrize("change", [
    dict(ids=[10, 1, 11, 1]), dict(ids=[True, 1]), dict(ids=[8192, 1]),
    dict(stop="cap"), dict(text="wrong"), dict(prompt="wrong"),
])
def test_bad_inference_input(change):
    p, old, new = inputs()
    new[0].update(change)
    with pytest.raises(ValueError):
        freeze(p, old, new)


def test_require_exact_ratings():
    packet, key = freeze(*inputs())
    review = ratings(packet, key)
    with pytest.raises(ValueError):
        s.score_rows(key, review[:-1])
    review[0]["A"]["complete_ending"] = 1
    with pytest.raises(ValueError):
        s.score_rows(key, review)


def test_exact_discordant_comparison():
    assert s.tabulate([(True, True), (False, False)])["exact_two_sided_discordant_p"] == 1
    assert s.tabulate([(True, False)] * 5 + [(False, True)])["exact_two_sided_discordant_p"] == 14/64
