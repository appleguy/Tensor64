import pytest
import torch

from experiments.g2b_sft_design.posttrain.audit_d640_regroup_dispatch import compare, trace_routes


def test_padding_does_not_reserve_first_come_slots():
    routes, dropped = trace_routes(torch.tensor([[1], [1], [0], [1], [0]]),
                                   torch.tensor([False, True, True, True, True]), 1, 2)
    assert routes.tolist() == [1, 0, 1, 0]
    assert dropped.tolist() == [False, False, True, True]


def test_compare_alignment_and_label_eos_trades():
    def row(route, drop, y, top, nll):
        return dict(routes=torch.tensor([route]), drops=torch.tensor([drop], dtype=torch.bool),
                    targets=torch.tensor(y), top1=torch.tensor(top), nll=nll)
    a = row([0, 0, 1], [False, False, True], [-100, 1, 10], [5, 10], 4.)
    b = row([0, 0, 0], [False, True, False], [-100, 1, 10], [1, 10], 2.)
    out = compare({"frame": a}, {"frame": b})
    assert out["scopes"]["ce_labels"] == dict(positions=2, routes_changed=1, accepted_to_dropped=1,
                                              dropped_to_accepted=1)
    assert out["scopes"]["eos_labels"]["accepted_to_dropped"] == 1
    assert out["scopes"]["eos_labels"]["dropped_to_accepted"] == 0
    assert out["labeled_top1_changed"] == 1 and out["ce_regrouped"] == 1.
    with pytest.raises(ValueError, match="memberships"):
        compare({"a": a}, {"b": b})
    with pytest.raises(ValueError, match="labels changed"):
        compare({"a": a}, {"a": dict(b, targets=torch.tensor([-100, 1, 5]))})


def test_bad_top1_inputs_fail():
    with pytest.raises(ValueError, match="invalid"):
        trace_routes(torch.tensor([[2]]), torch.tensor([True]), 1, 2)
    with pytest.raises(ValueError, match="invalid"):
        trace_routes(torch.tensor([[0]]), torch.tensor([True]), 0, 2)
