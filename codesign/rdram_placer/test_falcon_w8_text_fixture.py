import pytest

from codesign.rdram_placer.falcon_w8_text_fixture import BANK_SHA, TextFrontend, verify_retained_input


def test_literal_precedence_without_cart():
    doc = {'pre_tokenizer': {'pretokenizers': [None, {'pattern': {'Regex': r'\p{L}+|\p{N}'}}]},
           'added_tokens': [{'content': r'\item', 'id': 3}, {'content': r'\itemize', 'id': 4}]}
    text = TextFrontend(doc)
    assert text.encode('x\\itemize中1\\item', lambda span: [span]) == [b'x', 4, '中'.encode(), b'1', 3]


def test_previously_qualified_input_requires_exact_full_ids_and_both_results():
    row = dict(bank_sha256=BANK_SHA, prompt_marker={'index': 1, 'tokens': 2}, prompt_ids=[3, 5],
               context=64, max_prompt=19, max_new=32, ids_match=32, crc_match=32)
    verify_retained_input(row, [3, 5])
    with pytest.raises(ValueError, match="do not bind"):
        verify_retained_input(row, [3, 6])
    with pytest.raises(ValueError, match="do not bind"):
        verify_retained_input(row | {'crc_match': 31}, [3, 5])
    with pytest.raises(ValueError, match="do not bind"):
        verify_retained_input(row | {'max_prompt': 1}, [3, 5])
