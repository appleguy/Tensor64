"""SHA- and tokenizer-bound provisional control IDs; no console required."""
import hashlib
import json
import tempfile
from pathlib import Path
from stage_visitor_tokenizer import stage
root = Path(__file__).resolve().parents[3]
tokenizer = root/'experiments/g2b_tokenizer/p1_v1/tokenizer.json'
idmap = root/'experiments/g2b_tokenizer/p1_v1/id_map.json'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp); out=tmp/'out'
    stage(tokenizer,sha(tokenizer),out,idmap,sha(idmap))
    assert '{0,1,2,3,4,5,6,7,8}' in (out/'visitor_controls.h').read_text()
    wrong=json.loads(idmap.read_text()); wrong['controls']['eos']['id']=2
    bad=tmp/'bad.json'; bad.write_text(json.dumps(wrong))
    for candidate, expected in ((bad,sha(bad)), (idmap,'0'*64)):
        try: stage(tokenizer,sha(tokenizer),tmp/'badout',candidate,expected)
        except ValueError: pass
        else: raise AssertionError('invalid control map accepted')
    stage(tokenizer,sha(tokenizer),out)
    assert not (out/'visitor_controls.h').exists()
print('visitor control binding PASS (provisional map)')
