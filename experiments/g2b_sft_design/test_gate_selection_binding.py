import hashlib,json
import pytest
from experiments.g2b_sft_design.gate_dry_run import check_selection


def test_gate_checkpoint_must_be_dev_selected(tmp_path):
    p=tmp_path/'selection.json';p.write_text(json.dumps({'schema':'g2b-dev-selection-v1','selected':{'checkpoint_sha256':'a'*64}}))
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    check_selection(p,h,'a'*64)
    with pytest.raises(ValueError,match='selected'): check_selection(p,h,'b'*64)
    with pytest.raises(ValueError,match='hash'): check_selection(p,'0'*64,'a'*64)
