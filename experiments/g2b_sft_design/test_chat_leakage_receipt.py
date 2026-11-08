import sys
from pathlib import Path
from experiments.g2b_sft_design.chat_leakage_receipt import filter_records


def test_real_p2_panel_index_detects_13gram():
    root = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
    sys.path.insert(0, str(root))
    from admission_lib import PanelIndex
    answer = 'one two three four five six seven eight nine ten eleven twelve thirteen fourteen'
    index = PanelIndex([{'set': 'test', 'item': '1', 'field': 'neutral_reference', 'text': answer}])
    class Screen:
        def scan(self, text):
            hits = index.scan(text)
            return ('benchmark_or_panel_lexical_overlap', {'hits': hits}) if hits else (None, {})
    good = {'record_id': 'good', 'kind': 'chat', 'turns': [['user', 'completely unrelated'], ['assistant', 'distinct brief answer']]}
    bad = {'record_id': 'bad', 'kind': 'chat', 'turns': [['user', 'question'], ['assistant', answer]]}
    kept, dropped = filter_records([good, bad], Screen())
    assert [r['record_id'] for r in kept] == ['good']
    assert [r['record_id'] for r in dropped] == ['bad']
    assert any('13' in method for hit in dropped[0]['hits'] for h in hit['detail']['hits'] for method in h['methods'])
