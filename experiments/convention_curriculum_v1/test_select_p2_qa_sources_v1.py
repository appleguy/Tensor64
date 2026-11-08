import hashlib
import io
import pytest
from experiments.convention_curriculum_v1.select_p2_qa_sources_v1 import extract


def test_p2_excerpt_binding_and_exclusions():
    raw = ('Valid source material. ' * 100).encode()
    row = {'role': 'train', 'split': 'TRAIN', 'topic_class': 'science_nature_stable_knowledge',
           'rights': {'status': 'not_flagged_by_pinned_gate'}, 'exclusion': None,
           'original_utf8': {'offset': 0, 'length': len(raw)}, 'sha256': hashlib.sha256(raw).hexdigest(),
           'source_family': 'family', 'doc_id': 'doc'}
    result = extract(row, io.BytesIO(raw), 200)
    assert result['doc_id'] == 'doc' and result['excerpt_end'] == 200
    assert result['excerpt_sha256'] == hashlib.sha256(raw[:200]).hexdigest()
    for key, value in [('role', 'eval'), ('split', 'DEV'), ('sha256', 'bad'), ('exclusion', 'held')]:
        bad = dict(row, **{key: value})
        with pytest.raises(ValueError):
            extract(bad, io.BytesIO(raw))


def test_child_safety_screen():
    from experiments.convention_curriculum_v1.select_p2_qa_sources_v1 import unsuitable_reason
    assert unsuitable_reason('Human trafficking and exploitation') == 'trafficking'
    assert unsuitable_reason('The console uses a cartridge.') is None
    assert unsuitable_reason('SELF-HARM is dangerous') == 'self-harm'
