"""Build conditional six-image role choices, independently of any routed expert IDs."""
from pathlib import Path
from collections import Counter
import sys,json
import linked_pages_v8 as lp
import joint_strip_v8 as js
from codesign.tick_e2e.joint_programs import Invocation, choose_program
from ring_pi_link import Symbols
from horizon_v6 import v,put

LINK='joint-imem-cache-early-20261229/build/tinybrain_joint_ring_pi_early_cache_strip.nm'

def epochs(doc):
    for attn,ffn in zip(doc['attention'],doc['expert_layers'],strict=True):
        for r in 'qkvo':
            yield ((r,attn[r]['bands']),)
        gu=tuple((p['role'],1) for p in ffn['packets'] if p['role']!='down')
        down='down_q4' if ffn['group']=='Q4' else 'down_q6'
        for _ in range(doc['top_k']):
            yield gu
            yield ((down,ffn['roles']['down']['bands']),)
    yield (('head',len(doc['head'])),)


def select(ordered,prices,addresses,penalty,phase=2):
    # All alternatives in a role use the same linked images and calibrated
    # per-call cost. The DP's computed choice must agree with one role mask.
    windows,pages=lp.layout()
    picked={}
    costs=Counter()
    for epoch in dict.fromkeys(ordered):
        rows=list(lp._requests(epoch,0))
        if rows[0][0] not in lp.Q4_ROLES:
            continue
        choices=[]
        for role,_ in rows:
            width=js.ROLES[role][0]
            calls=[]
            for image,arm in [('q4','stock'),('q4s','strip')]:
                call=Invocation(image,lp.dmem(image,width))
                ticks=prices[arm][phase,role,width].estimate(1)
                calls.append(((call,),ticks+(penalty if arm=='strip' else 0)))
            choices.append(tuple(calls))
        program=choose_program('six',windows,pages,choices,prepaid=True)
        for (role,_),(image,),amount in zip(rows,program.uses,program.compute,strict=True):
            if picked.setdefault(role,image)!=image:
                raise ValueError("not expressible by a guest role mask")
            costs[role]+=amount*ordered.count(epoch)
    mask=sum((picked.get(k)=='q4s')<<i for i,k in enumerate(lp.Q4_ROLES))
    result=lp.replay(ordered,mask)
    for x in result['visits']:
        page=x['id']
        if x['role'] in picked:
            assert picked[x['role']]==page
        x.update(impl=page,pc=lp.IMAGES[page][1],backing=addresses[page])
    result.update(epochs=ordered,penalty=penalty,linked=LINK,phase=phase,
                  inclusive_q4_ticks=costs,scope='static per-role conditional prices; page ticks already included')
    return result


def run(timed,lane):
    link=Symbols(LINK)
    nm={x.split()[-1]:int(x.split()[0],16) for x in link.text.splitlines()
        if len(x.split()) in (3,4) and 'tb_pk_' in x}
    addresses={}
    for key,(size,*_) in lp.IMAGES.items():
        name='tb_pk_'+key
        a=nm[name+'_start']
        assert nm[name+'_end']-a==size and not a%8
        addresses[key]=a
    scored=json.loads((timed/'fixed-slots/JOINT-STRIP-SCORE.json').read_text())
    prices=js.profiles(*(next(iter(scored[arm]['captures'].values()))['result'] for arm in ('baseline','strip')))
    ordered=list(epochs(v.desc.default()))
    for tag,penalty,work in [('default',0,ordered),('stress',5200,ordered),
                             ('short',0,[(('q',2),),(('down_q4',3),)])]:
        doc=select(work,prices,addresses,penalty)
        if work is ordered:
            quote=js.price_linked_decode(prices,doc['phase'],doc['q4s_mask'])
            if quote['unpriced_roles']:
                raise ValueError(f"uncalibrated Q4 page load pattern: {quote['unpriced_roles']}")
            if ([(r['id'],r['load']) for r in doc['visits']] !=
                    [(r['id'],r['load']) for r in quote['visits']]):
                raise ValueError("linked decode differs from calibration")
        put(lane/f'token_program_{tag}.json',json.dumps(doc,separators=(',',':')))
        print(tag,doc['q4s_mask'],len(doc['visits']),sum(v['load'] for v in doc['visits']),
              sum(doc['inclusive_q4_ticks'].values()))

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
