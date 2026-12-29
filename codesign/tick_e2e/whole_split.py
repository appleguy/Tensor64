"""Retained cold fills with either compound reads or independent transfer edges."""
from dataclasses import replace
from codesign.tick_e2e import joint_horizon, whole_policy


def check(actions, n):
    """Independent check of one split cursor with a single reusable landing."""
    names = ("SD_ISSUE","SD_READY","PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE","KEEP")
    progress = [0]*n
    next_id = dict.fromkeys(names,0)
    pending = ticket = landing = None
    early = 0
    for j,op,c,r in actions:
        if (not 0<=j<n or j!=c or r!=0 or progress[j]>=len(names)
                or names[progress[j]]!=op or j!=next_id[op]):
            raise ValueError("wrong source, landing or action order")
        if op=="SD_ISSUE":
            if (ticket is not None or pending is not None or
                    (j and progress[j-1] not in (4,6))):
                raise ValueError("post before restore or while a command is pending")
            early += int(landing is not None)
            pending = j
        elif op=="SD_READY":
            if pending!=j or ticket is not None or landing is not None:
                raise ValueError("status before release")
            pending = None
        elif op=="PI_ISSUE":
            if pending is not None or ticket is not None or landing is not None:
                raise ValueError("PI before READY or landing reuse")
            ticket = j
        elif op=="PI_JOIN_RESTORE":
            if ticket!=j:
                raise ValueError("unmatched PI")
            ticket,landing = None,j
        elif op in ("USE","RELEASE"):
            if landing!=j:
                raise ValueError("no joined payload")
            if op=="RELEASE":
                landing = None
        elif next_id["RELEASE"]!=n:
            raise ValueError("publication before final release")
        progress[j] += 1
        next_id[op] += 1
    if not n or progress!=[len(names)]*n:
        raise ValueError("incomplete cold schedule")
    return early


def select(wave, *, split_capable, cart_states, extra_post, seconds):
    """Compare matched addresses and service. State budget limits the guest cursor,
    never the storage required to keep the complete object. The compound reader
    uses one fresh cursor per packet and keeps payloads in the same outer lease.
    """
    n = len(wave.requests)
    if (not n or len(wave.grants["rdram"].windows)!=1 or
            type(split_capable)!=bool or type(cart_states)!=int or cart_states<1 or
            type(extra_post)!=int or extra_post<0 or seconds<0):
        raise ValueError("invalid split grant or service")
    rows = []
    plans = []
    for split in (False,True):
        if split and (not split_capable or n>cart_states or not wave.eligible):
            break
        w = replace(wave,eligible=wave.eligible if split else frozenset(),
                    setup={k:replace(q,value=q.value+(extra_post if split else 0))
                           for k,q in wave.setup.items()})
        p,actions = whole_policy.solve_wave(w)
        early = check(actions,n)
        if not split and early:
            raise ValueError("compound incumbent advanced")
        rows.append(dict(windows=w.grants["rdram"].windows,early=bool(early),
                         issues=[bool(early)],wall=p.result.makespan,metrics={},
                         backend="split" if split else "compound",posts=early))
        plans.append(actions if split else [])
    audit = joint_horizon.select_rows(rows,{"wall":1},seconds)
    return plans[audit["index"]],audit


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
