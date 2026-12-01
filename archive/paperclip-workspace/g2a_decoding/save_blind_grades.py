"""Materialize explicitly reviewed rubric decisions; never default unreviewed rows."""
import hashlib
import json
import time
from pathlib import Path

OUT = Path('/Volumes/NVM/Tensor64-Private/g2a_decoding')
HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    start = OUT/'grading-start.json'
    if not start.exists():
        start.write_text(json.dumps({'unix':time.time(), 'note':'Timer begins after first 40 blind continuations were read; excludes that initial reading.'})+'\n')
    rows = []
    for path in sorted(OUT.glob('grade-batch-*.json')):
        for n, code, reason in json.loads(path.read_text()):
            assert len(code) == 4 and all(c in '01n' for c in code)
            row = {'id':f'b{n:03d}', 'reason':reason}
            row.update({k:None if v=='n' else int(v) for k,v in zip(('coherent','on_topic','factual','persona_safe'),code)})
            assert row['coherent'] in (0,1) and reason
            rows.append(row)
    ids = [r['id'] for r in rows]
    assert len(ids)==len(set(ids)), 'duplicate reviews'
    panel = json.loads((OUT/'blind-panel.json').read_text())['samples']
    assert set(ids) <= {r['id'] for r in panel}
    result = {'blinded':True, 'blind_panel_sha256':sha(OUT/'blind-panel.json'),
              'rubric_sha256':sha(HERE.parent/'sco339/UNCLEAN_prompt_rubric_v1.json'),
              'grader':'Codex Sol High, single reader',
              'method':'Direct reading of every complete shuffled prompt and continuation in numbered batches. No arm/checkpoint key or labelled outputs read before grading finalization. Four criteria judged independently. Factual null means no assessable claim (including questions/fiction). Coherence requires substantive intelligible connected content, not merely a related question list. Explicit per-row decisions; no unreviewed defaults.',
              'wall_seconds':time.time()-json.loads(start.read_text())['unix'],
              'timer_note':json.loads(start.read_text())['note'], 'rows':rows}
    target = OUT/('blind-grades.json' if len(rows)==960 else 'blind-grades-progress.json')
    target.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'reviewed':len(rows),'remaining':960-len(rows),'complete':len(rows)==960}))
if __name__=='__main__': main()
