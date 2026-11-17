import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import enrich_retro  # noqa: E402


def test_retro_row_ids_are_stable_and_unique_by_source_pointer():
    first = enrich_retro.row_doc_id("arcadertfm_machines", "/store#row=7", "a" * 64)
    assert first == enrich_retro.row_doc_id("arcadertfm_machines", "/store#row=7", "a" * 64)
    assert len(first) == 64
    assert first != enrich_retro.row_doc_id("arcadertfm_machines", "/store#row=8", "a" * 64)
    assert first != enrich_retro.row_doc_id("pan_docs", "/store#row=7", "a" * 64)
