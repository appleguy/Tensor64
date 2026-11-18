import json
import sys

import pytest

from experiments.g2b_sft_design import sft_open as s


@pytest.mark.parametrize('blank', ['', '\t\n', '\u200b\ufeff', '\u00a0'])
def test_blank_user_requires_continuation(blank):
    turns = [['user', blank], ['assistant', 'a document']]
    with pytest.raises(ValueError, match='empty user'):
        s.check_record_objective(turns,'instruction')
    s.check_record_objective(turns,'continuation')


def test_objective_not_mixable():
    turns = [['system','style'], ['user','Calculate 4+1.'], ['assistant','5'],
             ['user','And 4+2?'], ['assistant',{'think':'4+2=6','text':'6'}]]
    s.check_record_objective(turns,'instruction')
    with pytest.raises(ValueError, match='exactly one empty'):
        s.check_record_objective(turns,'continuation')
    turns[3][1]=''
    with pytest.raises(ValueError, match='empty user'):
        s.check_record_objective(turns,'instruction')


def test_validation_is_before_tokenizing_any_accepted_row(tmp_path, monkeypatch):
    p=tmp_path/'mixed.jsonl'
    p.write_text('\n'.join(json.dumps(dict(record_id=i,turns=[['user',q],['assistant','text']]))
                           for i,q in enumerate(['valid question',''])))
    monkeypatch.setattr(s,'chat',lambda *a,**kw:pytest.fail('must not tokenize before validating file'))
    with pytest.raises(ValueError, match='record 1: empty user'):
        s.load_documents(p,None,objective='instruction')


def test_d640_cli_default_guards_extra_records_before_checkpoint(tmp_path, monkeypatch):
    main=tmp_path/'main.jsonl'
    main.write_text(json.dumps(dict(record_id='a',turns=[['user','question'],['assistant','answer']])))
    extra=tmp_path/'extra.jsonl'
    extra.write_text(json.dumps(dict(record_id='b',turns=[['user',''],['assistant','doc']])))
    out=tmp_path/'unused'
    monkeypatch.setattr(s,'load_tokenizer',lambda _:None)
    monkeypatch.setattr(s,'chat',lambda *a,**kw:([0,1],[1,1]))
    monkeypatch.setattr(sys,'argv',['sft_open','--d640','--seq-len','512','--base','never',
        '--base-sha','0'*64,'--tokenizer','never','--records',str(main),'--extra-records',str(extra),
        '--out',str(out),'--device','cpu'])
    with pytest.raises(ValueError,match='extra.jsonl: record b: empty user'):
        s.main()
    assert not out.exists()


def test_excluded_empty_row_is_not_part_of_instruction_objective(tmp_path, monkeypatch):
    p=tmp_path/'selected.jsonl'
    p.write_text('\n'.join([
        json.dumps(dict(record_id='bad',accepted_for_training=False,turns=[['user',''],['assistant','doc']])),
        json.dumps(dict(record_id='ok',turns=[['user','why?'],['assistant','because']]))]))
    monkeypatch.setattr(s,'chat',lambda *a,**kw:([0,1],[1,1]))
    assert [d['id'] for d in s.load_documents(p,None,objective='instruction')]==['ok']
