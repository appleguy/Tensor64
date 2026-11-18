import json
from pathlib import Path

import pytest

from benchmarks.n64.g3_champ16k_runtime_v1.audit_lfm3_linked_page_pair import MATCH, pair

ROOT = Path("/Volumes/NVM/Tensor64-Private")
FIXTURES = ROOT / "results/lfm3-utf8-cart-page-ab-trace-20261118"
TOKENIZERS = ROOT / "working/tok-match/best/LFM3-1.7B"
RECEIPT = Path("experiments/g2b_sft_design/retro_run/d640/tok4k8k/lfm3_linked_page_pair.json")


def test_pair_refuses_address_mismatch_before_accessing_rom(tmp_path):
    r = dict.fromkeys(MATCH, 42)
    for page, off in [(512, 0x40210), (128, 0x40220)]:
        p = tmp_path / f"8192-page{page}"
        p.mkdir()
        (p / "link_receipt.json").write_text(json.dumps({**r, "asset_rom_offset": off}))
    with pytest.raises(ValueError, match="address"):
        pair(tmp_path, tmp_path, 8192)


@pytest.mark.parametrize("n", [2048, 4096, 8192])
def test_replay_exact_trace_pair(n):
    if not (FIXTURES / f"{n}-page128").is_dir():
        pytest.skip("private target fixture unavailable")
    reference = json.loads(RECEIPT.read_text())["sizes"][str(n)]
    assert pair(FIXTURES, TOKENIZERS, n) == reference
