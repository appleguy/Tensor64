import json

import admission_policy as ap


def base(**kw):
    r = {"license": "Public Domain", "language": "English", "language_type": "Written"}
    r.update(kw)
    return r


def test_admit_ok():
    assert ap.admit(base()) == (True, "ok")
    assert ap.admit(base(license="CC0"))[0]


def test_rights():
    assert ap.admit(base(license=None)) == (False, "rights:missing_license")
    assert ap.admit(base(license="")) == (False, "rights:missing_license")
    assert ap.admit(base(license="MIT")) == (False, "rights:license_not_allowed")
    assert ap.admit(base(license="public domain"))[1] == "rights:license_not_allowed"
    assert ap.admit({})[1] == "rights:missing_license"


def test_language():
    assert ap.admit(base(language="French"))[1] == "language:not_english"
    assert ap.admit(base(language_type="Code"))[1] == "language:not_written"
    assert ap.admit(base(language_confidence=0.5))[1] == "language:low_confidence"
    assert ap.admit(base(language_confidence=0.95))[0]
    assert ap.admit({"license": "CC0"})[0]  # manifest row without language field


def test_ocr_quality():
    assert ap.admit(base(ocr_confidence=0.3))[1] == "quality:low_ocr_confidence"
    assert ap.admit(base(ocr_score=float("nan")))[1] == "quality:low_ocr_confidence"
    assert ap.admit(base(ocr_confidence=0.9))[0]
    assert ap.admit(base(quality_score=None))[0]
    assert ap.admit(base(quality_score=0.1))[1] == "quality:low_quality_score"


def test_cli(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    rows = [dict(base(), tok_counts={"x": 10}), dict(base(license="MIT"), tok_counts={"x": 5})]
    (d / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "s.json"
    assert ap.main(["--manifest-dir", str(d), "--summary-out", str(out)]) == 0
    s = json.loads(out.read_text())
    assert s["admit"] == 1 and s["refuse"] == 1
    assert s["tokens_by_reason"] == {"ok": 10, "rights:license_not_allowed": 5}
    assert "ocr_confidence" in s["fields_absent_in_all_rows"]
