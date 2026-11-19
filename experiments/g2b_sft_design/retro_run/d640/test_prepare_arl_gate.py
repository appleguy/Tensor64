import pytest

from experiments.g2b_sft_design.retro_run.d640.prepare_arl_gate import gate_rows
from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import INSTRUCTION
from experiments.g2b_sft_design.test_sft_open_execution import toy_tokenizer
from experiments.g2b_sft_design.templates import load_tokenizer


def test_complete_panel_emits_only_opening_and_pinned_story_cap(tmp_path):
    tok = load_tokenizer(toy_tokenizer(tmp_path / 'tok.json'))
    rows = [{'source_record_id': str(i), 'source': 'ARL-Creative-Visual-Storytelling',
             'text': 'toy question about the number answer word toy question. SECRET ENDING.'} for i in range(60)]
    result = gate_rows(rows, tok)
    assert len(result) == 60 and all(r['answer_cap_tokens'] == 96 for r in result)
    assert all(r['question'].startswith(INSTRUCTION) and 'SECRET ENDING' not in str(r) for r in result)
    rows[0]['source'] = 'other'
    with pytest.raises(ValueError, match='source'):
        gate_rows(rows, tok)


def test_convert_checks_item_binding_and_stop():
    from experiments.g2b_sft_design.retro_run.d640.convert_arl_answers import convert
    gate = [{'id': str(i), 'question': INSTRUCTION + 'opening', 'answer_cap_tokens': 96} for i in range(60)]
    answers = [{'id': r['id'], 'question': r['question'], 'cap': 96, 'stop': 'eos',
                'n_tokens': 4, 'answer': 'ending'} for r in gate]
    result = convert(gate, answers)
    assert len(result) == 60 and result[0]['opening'] == 'opening' and result[0]['text'] == 'ending'
    answers[0]['stop'] = 'unexpected'
    with pytest.raises(ValueError, match='not bound'):
        convert(gate, answers)
