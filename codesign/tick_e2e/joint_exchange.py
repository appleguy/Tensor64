"""Price complete cart owner changes in joint_guest.plan on a routed miss."""
from dataclasses import dataclass, replace
from codesign.tick_e2e import joint_guest as guest, joint_residency as jr


@dataclass(frozen=True)
class Exchange:
    # One alternative per acknowledged owner, in physical sublease order.
    owners: tuple
    old_value: tuple   # expected reuse counts, in units of denominator
    new_value: int
    denominator: int
    fee: int           # additional exposed ticks per replacement
    fill_eligible: frozenset = frozenset()
    protected: frozenset = frozenset()
    # For matched schedule comparisons. Never override an occupied owner.
    locked_slot: int | None = None


def price_exchange(wave, x, budget, refine):
    """One group admission. Compare priced streams, including future service
    of the same shape. No future identities or route masks are accepted.
    The input is a fixed incumbent retaining all owners. A protected index
    denotes a group demanded elsewhere in this wave. All owner positions
    must have identical per-band geometry and be ready as a unit.
    """
    ids = tuple(r.band.id for r in wave.requests)
    prior = {r.band.id:r for r in wave.carry}
    flat = [b for group in x.owners for b in group]
    if (not ids or len(flat)!=len(set(flat)) or set(flat)!=set(prior)
            or set(ids)&set(flat) or wave.policy.mode!="fixed"
            or set(wave.policy.keep)!={("cart",b) for b in flat}
            or len(x.old_value)!=len(x.owners) or x.denominator<=0
            or not x.protected<=set(range(len(x.owners)))
            or any(type(i)!=int or i<0 for i in (*x.old_value,x.new_value,x.fee,x.denominator))
            or not x.fill_eligible <= {r.id for r in wave.requests}):
        raise ValueError("require acknowledged owners, miss and nonnegative prices")
    for group in x.owners:
        if (len(group)!=len(ids) or len({prior[b].ready_event for b in group})!=1
                or any((prior[b].band.sd_bytes,prior[b].band.pi_bytes,prior[b].band.image)
                       != (r.band.sd_bytes,r.band.pi_bytes,r.band.image)
                       for b,r in zip(group,wave.requests))):
            raise ValueError("incompatible group or partial publication")
    lock = x.locked_slot
    if lock is not None and (type(lock)!=int or not 0<=lock<len(x.owners)
                             or lock in x.protected):
        raise ValueError("locked owner unavailable")
    groups = (*x.owners,ids)
    baseline = replace(wave,policy=replace(wave.policy,groups=groups))
    fixed,serial,audit = guest.plan(baseline,budget,refine=refine)
    base = fixed.result.makespan
    trials = []
    unknown = fixed.candidates_unknown
    selected = (0,-1,fixed,baseline)
    indices = (lock,) if lock is not None else range(min(len(x.owners),budget.max_candidates))
    for i in indices:
        group = x.owners[i]
        if i in x.protected:
            continue
        # Pay controller bookkeeping on the first exposed post. A serial
        # fill also loses any overlap priced in the incumbent's witness.
        setup = dict(wave.setup)
        first = wave.requests[0].id
        setup[first] = replace(setup[first],value=setup[first].value+x.fee)
        addresses = tuple(("cart",k,prior[old].address) for k,old in zip(ids,group))
        keep = tuple(("cart",k) for k in (*flat,*ids) if k not in group)
        policy = jr.Policy(mode="fixed",keep=keep,groups=groups,fixed_addresses=addresses)
        trial = replace(wave,policy=policy,eligible=x.fill_eligible,setup=setup)
        try:
            filled,fill_serial,_ = guest.plan(trial,budget,refine=refine)
        except jr.SearchIncomplete:
            unknown += 1
            continue
        # Bind the actual output receipts to a conditional same-service hit.
        # Its only use is a marginal continuation price. Never emit it as
        # authorization to transfer in a subsequent wave.
        repeat = replace(trial,carry=filled.next_carry,setup=wave.setup,eligible=frozenset(),
                         model=replace(wave.model,identity=wave.model.identity+".repeat"))
        hit,_,_ = guest.plan(repeat,budget,refine=refine)
        if hit.traffic.sd_bytes or len(filled.evictions)!=len(ids):
            raise ValueError("incomplete exchange")
        unknown += filled.candidates_unknown + hit.candidates_unknown
        saved = base-hit.result.makespan
        delta = x.denominator*(filled.result.makespan-base)+(x.old_value[i]-x.new_value)*saved
        trials.append(dict(slot=i,fill=filled.result.makespan,hit=hit.result.makespan,
                           serial_fill=fill_serial.result.makespan,
                           delta=delta,addresses=[a for _,_,a in addresses]))
        if lock is not None:
            serial = fill_serial
        if lock is not None or delta<selected[0]:
            selected = delta,i,filled,trial
    if lock is not None and selected[1]!=lock:
        raise jr.SearchIncomplete("locked exchange has no verified plan")
    delta,index,best,bound = selected
    return (replace(best,candidates_unknown=unknown),serial,
            dict(incumbent=audit,base=base,trials=trials,chosen=index,delta=delta,
                 bounded=(lock is None and len(x.owners)>budget.max_candidates) or unknown>0,
                 selected_wave=bound))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
