"""Small host binding checks. Uses the published model and lowering's exact reader seam."""
import json,sys
from pathlib import Path
from token_mixed import calibrated,profiles,Replay,Symbols,v
import joint_precision_v8 as precision
import joint_token_v8 as token
import mixed_issue_v8 as mixed


def bind(lane,path):
    doc=json.loads(path.read_text())
    template=(lane/'joint_actions.inc').read_text(),(lane/'attention_actions.inc').read_text()
    pin=precision.bind_plan(json.loads(path.with_name(path.stem+'_plan.json').read_text()),*template)
    desc=v.desc.default()
    waves=token.load(path.with_name(path.stem+'_waves.json'),desc,pin,*template,memory=doc.get('memory'))
    assert doc['image']==desc['image'] and len(doc['layers'])==desc['layers']
    assert all(set(x)=={'group','bypass','gate','down'} for x in doc['layers'])
    a,b=[mixed.load(doc,desc,waves,arm,doc['q4s_mask']) for arm in ('control','selected')]
    assert a.layout==b.layout and a.bypass==b.bypass and a.expert!=b.expert
    def reject(bad):
        try:
            mixed.load(bad,desc,waves,'selected',doc['q4s_mask'])
        except ValueError:
            return
        raise AssertionError('invalid image, program, landing or order accepted')
    reject(dict(doc,image='wrong-image'))
    reject(dict(doc,q4s_mask=0))
    reject(dict(doc,layout=doc['layout'][::-1]))
    for kind in ('bypass','gate','down'):
        bad=json.loads(path.read_text())
        rows=bad['layers'][0][kind]['selected']
        # Force the wrong release or the wrong ticket.
        rows[2],rows[3]=rows[3],rows[2]
        reject(bad)
    print(path,[[hex(x),hex(y)] for x,y in a.layout],len(waves.waves))
    return doc


def compare_links(first, second):
    """Hold actions and prices constant to expose changes from relinking."""
    a, b = (json.loads(path.read_text()) for path in (first, second))
    assert a['audit']['prices'] == b['audit']['prices']
    for x, y in zip(a['waves'], b['waves'], strict=True):
        assert x['packets'] == y['packets'] and x['actions'] == y['actions']
    for label, doc in (('original', a), ('relinked', b)):
        # Each row describes a distinct issue policy. Keep their totals separate.
        metrics = ('D_miss', 'writeback', 'row_change', 'PI_SP_conflict')
        for row in doc['audit']['rows']:
            print(label, row['wall'], {key: row['metrics'].get(key) for key in metrics})


def run(timed,lane,reader):
    original=bind(lane,lane/'token_mixed.json')
    other=bind(lane,reader/'mixed-final'/'placed.json')
    assert original['layout']!=other['layout'] and original['layers']==other['layers']
    assert original['prices']==other['prices']
    compare_links(lane/'token_mixed_waves.json',reader/'mixed-final'/'placed_waves.json')
    t=Replay(timed,lane,Symbols(original['linked']))
    # Change the representative supplied by calibration. No future router or
    # current token is read when choosing a table from these shape witnesses.
    t.route={}
    t.routes=[]
    t.layers=[(*layer[:2],tuple(r for _,batch in reversed(list(v.batches(layer[2])))
                                for r in batch),*layer[3:]) for layer in t.layers]
    mask,rates=calibrated(timed)
    layers,prices=profiles(t,rates)
    assert original['q4s_mask']==mask and original['layers']==layers and original['prices']==prices
    print('same actions and prices after changing calibration order and link, rejected bad leases')

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
