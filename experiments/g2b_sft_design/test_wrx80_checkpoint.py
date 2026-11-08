import hashlib

import pytest
import torch

from experiments.g2b_sft_design.wrx80.checkpoint import check


def test_checkpoint_gate(tmp_path):
    p = tmp_path / 'latest.pt'
    ck = {'step': 8, 'g2b_production_bundle_sha256': 'a' * 64,
          'g2b_production_update_contract': {'seed': 1996},
          'sampler_state': {'phase': 'stable'},
          'g2b_production_boundaries': {'branch_saved': True}}
    torch.save(ck, p)
    assert check(p, 'a' * 64, 1996, 8, 'stable')['sha256'] == hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        check(p, 'a' * 64, 1997, 8, 'stable')
    with pytest.raises(ValueError):
        check(p, 'b' * 64, 1996, 8, 'stable')
    ck.update(qat_enabled=True, g2b_branch_bundle_sha256='c' * 64,
              g2b_sft_main_sha256='d' * 64, sampler_state={'phase': 'sft'})
    torch.save(ck, p)
    assert check(p, 'a' * 64, 1996, 8, 'sft', 'c' * 64, 'd' * 64)['step'] == 8
    with pytest.raises(ValueError):
        check(p, 'a' * 64, 1996, 8, 'sft', 'c' * 64, 'e' * 64)
