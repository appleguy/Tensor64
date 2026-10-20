from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import normalize_common_corpus_sources_v1 as cc
import normalize_common_pile_sources_v1 as cp
from normalize_quality_sources_v3 import prepare


def test_common_corpus_filters_to_english_written_long_form_open_types():
    row = {
        "identifier": "https://example.org/doc/1",
        "text": "A careful history of public libraries and the people who built them. " * 1000,
        "open_type": "Open Culture",
        "language": "English",
        "language_type": "Written",
        "collection": "OpenCulture",
        "word_count": 1100,
        "token_count": 1500,
        "license": "Public Domain",
        "date": "1901-01-01",
        "title": "The Library",
    }
    got = cc.normalize_row(row, "subset_2_1.parquet", 7)
    assert got["id"] == "common_corpus:https://example.org/doc/1"
    assert got["source_group"] == got["id"]
    assert got["meta"]["origin_url"] == row["identifier"]
    assert got["meta"]["license"] == "Public Domain"
    assert got["meta"]["date"] == row["date"]
    assert got["meta"]["title"] == row["title"]
    assert cc.normalize_row({**row, "open_type": "Open Web"}, "x", 1) is None
    assert cc.normalize_row({**row, "language": "French"}, "x", 1) is None
    assert cc.normalize_row({**row, "word_count": 999}, "x", 1) is None


@pytest.mark.parametrize(
    ("source", "metadata"),
    [
        ("stackexchange_filtered", {"site": "history.stackexchange.com", "url": "https://history.stackexchange.com/q/1", "license": "CC BY-SA"}),
        ("pubmed_filtered", {"journal": "Example Journal", "url": "https://pmc.example/1", "license": "CC BY"}),
        ("pre_1929_books_filtered", {"title": "A Book", "year": 1901, "language": "English", "hathi_url": "https://hdl.example/1", "license": "Public Domain"}),
    ],
)
def test_common_pile_normalizes_provenance_without_edu_score(source, metadata):
    row = {"id": "item-1", "source": source, "text": "English prose from the selected source.", "created": "2020-01-01", "metadata": metadata}
    got = cp.normalize_row(source, row, "shard-0001.json.gz")
    assert got["text"] == row["text"]
    assert got["id"] == f"{source}:item-1"
    assert got["source_group"] == f"{source}:item-1"
    assert got["meta"]["source_revision"] == cp.REVISIONS[source]
    assert got["meta"]["license"] == metadata["license"]
    assert got["meta"]["origin_url"]
    assert "rights_note" in got["meta"]
    assert "edu_int_score" not in got


def test_g1_generic_prepare_accepts_normalized_row_without_edu():
    row = {"id": "pubmed_filtered:PMC1", "text": "One English article.", "source_group": "pubmed_filtered:PMC1", "meta": {"license": "CC BY"}}
    got = prepare("normalized_g1_v1", row, 1)
    assert got[0] == {"text": row["text"]}
    assert got[1] == row["text"]
    assert got[2] == row["source_group"]
    assert got[3] == row["meta"]
    assert prepare("normalized_g1_v1", {**row, "source_group": ""}, 2) is None


def test_g1_screen_runs_normalized_jsonl_without_edu_threshold(tmp_path):
    text = ("The quiet library opened its doors to readers after the morning rain. "
            "Neighbors found books, letters, and patient help at the long wooden desk. ") * 24
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({
        "id": "stackexchange_filtered:42", "text": text,
        "source_group": "stackexchange_filtered:42",
        "meta": {"origin_url": "https://example.org/q/42", "license": "CC BY-SA", "source_revision": "rev1", "rights_note": "retain terms"},
    }) + "\n")
    out = tmp_path / "screened"
    script = HERE / "g1_screen_v1.py"
    subprocess.run([sys.executable, str(script), "normalized_g1_v1", str(source), str(out), "--workers", "1"], check=True, capture_output=True, text=True)
    screened = json.loads((out / "source.jsonl").read_text().splitlines()[0])
    assert screened["text"] == text.strip()
    assert screened["meta"]["license"] == "CC BY-SA"
    assert screened["meta"]["source_revision"] == "rev1"


def test_common_pile_jsonl_gzip_writer_maps_a_probe_row(tmp_path):
    source_path = tmp_path / "one.json.gz"
    with gzip.open(source_path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"id": "x", "text": "A useful question and answer from the community.", "metadata": {"url": "https://example.org/q/1", "license": "CC BY-SA"}}) + "\n")
    output = tmp_path / "normalized.jsonl"
    counts = cp.run("stackexchange_filtered", [source_path], output, max_rows=1)
    assert counts["kept"] == 1
    item = json.loads(output.read_text().splitlines()[0])
    assert item["meta"]["origin_url"] == "https://example.org/q/1"


@pytest.mark.parametrize("source", sorted(cp.REVISIONS))
def test_real_common_pile_probe_sample_normalizes(source):
    probe_dir = Path(os.environ.get("T64_G4A_PROBE_DIR", "/missing/g4a-probes"))
    path = probe_dir / f"{source}.jsonl"
    if not path.is_file():
        pytest.skip("set T64_G4A_PROBE_DIR to the temporary 1–5 MB probe directory")
    assert 1_000_000 <= path.stat().st_size <= 5_000_000
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert rows
    normalized = [cp.normalize_row(source, row, path.name, i + 1) for i, row in enumerate(rows)]
    kept = [item for item in normalized if item is not None]
    assert kept
    assert all(item["text"] and item["id"] and item["source_group"] for item in kept)
    assert all("source_revision" in item["meta"] and "license" in item["meta"] for item in kept)
