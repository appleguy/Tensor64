"""Frozen-prior Broad64 expert calendars, in native Count units."""
from collections import Counter
from . import v6_packed_replay as p
from .v6_schedule import LAYERS


def prepare(data, training, scored):
    """Fit exactly once on prior prompts; build independent prompt lifetimes."""
    if len(training) != 7 or len(scored) != 64:
        raise ValueError("expected seven training and 64 evaluation prompts")
    if sum(len(seq)-1 for seq in scored.values()) != 2683:
        raise ValueError("unexpected decode cohort")
    if any(seq[0].n_input + len(seq) > 128 for seq in scored.values()):
        raise ValueError("128 total positions exceeded")
    predictor = p.depth.Tables(list(training.values()), data['weights'])
    prompts = list(scored.values())
    positions = [[fold, step, [[list(keys), [0]*4, 0] for keys in item.layers]]
                 for fold, seq in enumerate(prompts)
                 for step, item in enumerate(seq[1:], 1)]
    tapes = {str(cap): p.selection(prompts, data['weights'], cap, predictor=predictor)
             for cap in (62, 213)}
    return positions, tapes


def calculate(data, positions, tapes, prompt_names, name, donor, *, consumer=None):
    """Return per-layer expert clock and traffic; no body, cache or prefill."""
    p.STATE = data
    arm = p.ARMS[name]
    tape = tapes[str(arm.cap)]
    refs, admissions = p.ownership(arm, tape, positions, data['sources'])
    run = p.engine(donor, 0, arm.width, 'long', arm.mode, 'center', 'inline0',
                   consumer=consumer)
    kinds = p.audit.cs.kinds(data)
    requirements = [max(data['limits'][donor+'/'+c]['required'][i] for c in ('wide','donor'))
                    for i in range(LAYERS)]
    rows=[]
    sums=Counter()
    for j, ((seq, fees), (fold, step, layers)) in enumerate(zip(refs, tape['rows'], strict=True)):
        patch, wraps, tariff = fees
        calculated = [0, 0, 0]
        for layer, ((owners,jobs), (keys, depths, cursor, slate)) in enumerate(zip(seq, layers, strict=True)):
            d=tuple(depths)
            phase=p.splits(d)[(cursor+8)%64]
            total, components, terminal = run(kinds[layer],d,phase,0,(0,0,0,0),
                                              p.clock_equivalent(owners,arm.width),0,0)
            fields=dict(zip(p.TERMS+p.EXTRA,components,strict=True))
            arrivals=tape['early_landing'][j][layer]
            page_checks=sum(page==0 for _,page in slate)
            fee=16*page_checks+128*len(arrivals)+(192 if step==1 and layer==0 else 0)
            deep=p.PATCH*sum(page>=2 for _,page in slate)
            wrap=p.WRAP*(cursor%64+8>64)
            calculated[0]+=deep; calculated[1]+=wrap; calculated[2]+=fee
            requirement=requirements[layer+1] if layer+1<LAYERS else None
            rows.append(dict(id=prompt_names[fold],step=step,layer=layer,keys=keys,depths=depths,
                early_slate=slate,cursor=cursor,early_jobs=jobs,owners=owners,
                expert_count=total+deep+fee,body_wrap_count=wrap,
                terminal_window=terminal,terminal_required=requirement,
                terminal_eligible=(terminal>=requirement if requirement is not None else False),
                combine_count=22500,components=fields,controller_count=deep+fee,
                admitted=[dict(slot=x[0],key=x[1],required_head=x[3],full_head=x[4]) for x in arrivals]))
            sums.update(fields); sums.update(expert_count=total+deep+fee,body_wrap_count=wrap)
        if tuple(calculated)!=(patch,wraps,tariff):
            raise ValueError('per-layer controller fee does not sum')
    return dict(arm=name,donor=donor,rows=rows,totals=dict(sums),admissions=admissions)
