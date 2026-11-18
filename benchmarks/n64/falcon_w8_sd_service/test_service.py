import hashlib
import json
from pathlib import Path

import pytest

from audit_capture import audit
from gen_cases import header

PLAN = (Path(__file__).resolve().parents[3] /
        "codesign/event_sim/falcon_w8_calibration_cases_receipt.json").read_bytes()


def capture():
    cases = json.loads(PLAN)["cases"]
    h = hashlib.sha256(PLAN).hexdigest()
    lines = [f"T64SD16,BEGIN,plan={h},cases={len(cases)},rounds=4,tick_hz=46875000"]
    for c in cases:
        for r in range(4):
            for p in range(2):
                arm = "direct" if p == r % 2 else "bounce"
                lines.append(f"T64SD16,ROW,case={c['case']},round={r},pos={p},arm={arm},"
                             f"lba={c['lba']},sector={c['sector_crc32']},useful={c['useful_crc32']},"
                             "rc=0,cart=30,raw=32,wrapper=50")
    lines.append(f"T64SD16,END,pass=1,reason=none,samples={len(cases)*8}")
    return "\n".join(lines)


def test_full_capture_and_header():
    assert len(audit(capture(), PLAN)["rows"]) == 128
    assert header(PLAN).count("    {") == 16


@pytest.mark.parametrize("old,new", [
    ("arm=direct", "arm=bounce"), ("cart=30", "cart=33"),
    ("sector=cb3711a2", "sector=deadbeef"), ("rc=0", "rc=-1"),
    ("T64SD16,END", "omitted,END"), ("case=0", "case=0,case=0"),
])
def test_reject_capture(old, new):
    with pytest.raises(ValueError):
        audit(capture().replace(old, new, 1), PLAN)


def test_reject_plan():
    altered = json.loads(PLAN)
    altered["cases"][0]["useful_offset"] = 512
    with pytest.raises(ValueError):
        header(json.dumps(altered).encode())
