import json
from pathlib import Path

import pytest

from benchmarks.n64.g3_champ16k_runtime_v1.audit_lfm3_fixture_pi import audit, summary

ROOT = Path("/Volumes/NVM/Tensor64-Private/results/lfm3-utf8-cart-link-fixtures-20261118")
RECEIPT = Path("experiments/g2b_sft_design/retro_run/d640/tok4k8k/lfm3_cart_pi_requests.json")


def test_summary_separates_calls_bytes_and_probe_count():
    rows = [(20, 10, 50, 500, 3, 12, 5, 128, 1),
            (10, 5, 80, 400, 7, 28, 7, 256, 0)]
    result = summary(rows)
    assert result["cases"] == 2
    assert result["max_transfer_calls"] == 80
    assert result["max_transfer_bytes"] == 500
    assert result["totals"]["transfer_bytes"] == 900
    assert result["totals"]["hash_split_continuations"] == 1


@pytest.mark.parametrize("n", [2048, 4096, 8192])
def test_reproduce_linked_request_counts(n):
    fixture = ROOT / str(n)
    if not fixture.exists():
        pytest.skip("private unbooted linked fixture unavailable")
    receipt = json.loads(RECEIPT.read_text())["sizes"][str(n)]
    assert audit(fixture) == receipt
