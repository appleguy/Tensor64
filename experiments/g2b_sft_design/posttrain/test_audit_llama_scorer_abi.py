import ctypes as c

import pytest

from experiments.g2b_sft_design.posttrain import audit_llama_scorer_abi as a


def baseline():
    return {name: {"-": [c.sizeof(cls), c.alignment(cls)],
                   **{f: [getattr(cls, f).offset, c.sizeof(t)] for f, t in cls._fields_}}
            for name, cls in a.STRUCTS.items()}


def test_optional_padding_does_not_move_fields():
    report = baseline()
    assert not a.reconcile(report)["llama_context_params"]["retired_defrag_padding"]
    del report["llama_context_params"]["defrag_thold"]
    assert a.reconcile(report)["llama_context_params"]["retired_defrag_padding"]
    report["llama_context_params"]["cb_eval"][0] -= 4
    with pytest.raises(ValueError, match="padding"):
        a.reconcile(report)


@pytest.mark.parametrize("name,field", [("llama_model_params", "-"),
                                        ("llama_context_params", "n_outputs_max_per_seq"),
                                        ("llama_batch", "token")])
def test_reject_wrong_sizes_and_offsets(name, field):
    report = baseline()
    report[name][field][0] += 8
    with pytest.raises(ValueError, match=name):
        a.reconcile(report)


def test_generator_uses_retired_member_only_for_old_header():
    assert "offsetof(struct llama_context_params, defrag_thold)" not in a.c_source(b"")
    assert "offsetof(struct llama_context_params, defrag_thold)" in a.c_source(b"float defrag_thold;")
