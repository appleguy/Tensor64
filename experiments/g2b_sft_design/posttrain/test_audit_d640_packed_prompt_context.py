from experiments.g2b_sft_design.posttrain.audit_d640_packed_prompt_context import next_fit_screen, verify_packer
from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOS, EOT, IGNORE, USER


def document(id_, user, answer, final=EOS):
    prefix = [BOS, USER, *user, EOT, ASSISTANT]
    x = prefix + answer
    return {"id": id_, "x": x, "y": [IGNORE] * (len(prefix) - 1) + answer + [final]}


def test_attended_prefix_is_not_engram_left_history():
    doc = document("a", [11, 12, 13], [21, 22])
    r = verify_packer([doc], 4, 2, "test")
    assert r["answer_user_partial"] == 2  # starts after first two user tokens
    assert r["eos_user_none"] == 1
    assert r["clipped_labels_with_any_user_in_engram_left"] == 2
    assert r["first_position_labels"] == 1
    assert r["documents_with_clipped_user_for_any_label"] == 1


def test_packed_prior_record_visible_and_masked_eos_stays_masked():
    a = document("a", [11], [21], IGNORE)
    b = document("b", [31], [41])
    r = verify_packer([a, b], 16, 2, "test")
    assert r["answer_user_full"] == 2
    assert r["eos_user_full"] == 1
    assert r["labels_with_prior_record_in_attention"] == 2
    assert r["documents_with_clipped_user_for_any_label"] == 0


def test_next_fit_preserves_boundary_and_reports_oversize_exclusions():
    a = document("a", [11], [21])
    b = document("b", [12], [22])
    huge = document("huge", [13], [23] * 12)
    assert next_fit_screen([a, huge, b], 13) == dict(
        windows=1, oversize_docs_excluded_from_fit=1,
        oversize_labels_excluded_from_fit=13, fit_labels=4)
    assert next_fit_screen([a, b], 12)["windows"] == 2
