import json
from pathlib import Path
p=Path(__file__).parent;d=json.loads((p/'prereg_live_gate_test.json').read_text())
old='It needs a fresh admission and canonical lease, and its new CE-gate logic needs negative tests before use.'
new=('It needs a fresh admission and canonical lease. Its CE-gate statements passed four isolated CPU tests: success binds the CE initialization, while failed CE exit, absent final checkpoint, missing lease release, release error and wrong seed are refused. Test `sco339/test_j4_kd_gate_cpu.py`; this does not exercise Windows leasing or a full KD GPU launch.')
if d['body'].count(old)!=1:raise ValueError('document revision changed')
(p/'prereg_gate_test_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body'].replace(old,new),'baseRevisionId':d['latestRevisionId']}))
