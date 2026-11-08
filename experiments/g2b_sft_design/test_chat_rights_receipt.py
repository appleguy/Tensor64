from experiments.g2b_sft_design.chat_rights_receipt import check_records


def test_p2_train_citations_and_forbidden_dev():
    roles = {'TRAIN': {'train': True}, 'DEV': {'dev'}, 'EVAL': set(), 'EXCLUDED': set()}
    good = {'kind': 'chat', 'accepted_for_training': True, 'record_id': 'good', 'p2_doc_ids': ['train']}
    bad = {'kind': 'chat', 'accepted_for_training': True, 'record_id': 'bad', 'p2_doc_ids': ['train', 'dev']}
    assert check_records([good], roles) == []
    assert check_records([bad], roles) == [{'record_id': 'bad', 'reasons': ['forbidden_dev:dev', 'not_admitted_train:dev']}]
    assert check_records([{**good, 'p2_doc_ids': []}], roles)[0]['reasons'] == ['missing_or_invalid_p2_doc_ids']
