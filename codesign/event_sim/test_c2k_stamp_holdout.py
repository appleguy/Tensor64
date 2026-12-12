from copy import deepcopy

from codesign.event_sim.c2k_stamp_holdout import PRIMARY, score


def fixture():
    tokens, loads = [], {}
    for id_ in range(4):
        base = 100 + id_*10
        beg = 1000 * id_
        items = []
        for k in range(10):
            issue = beg - 90 + 50*k
            loads[str(base+k)] = dict(issue=issue, complete=issue+49, L=49, issue_src=1)
            items.extend([dict(kind="fence",k=k,dur=5,blocked=False,after_complete=None),
                          dict(kind="cpu",dur=5,by={"act":5}),
                          dict(kind="rsp",rk=1,stage="gemv",dur=10),
                          dict(kind="release",k=k,dur=0)])
        tokens.append(dict(arg=id_,base=base,beg=beg,end=beg+350,items=items))
    return {PRIMARY: dict(tokens=tokens,loads=loads)}


def test_fit_does_not_read_holdout_timings():
    original = fixture()
    changed = deepcopy(original)
    changed[PRIMARY]["tokens"][3]["end"] += 700
    changed[PRIMARY]["tokens"][3]["items"][1]["by"]["act"] *= 50
    changed[PRIMARY]["loads"]["132"]["L"] *= 20
    a, b = map(score, (original, changed))
    assert a["fit_priors_count"] == b["fit_priors_count"]
    assert a["prediction_ops"] == b["prediction_ops"]
    assert a["primary"][0] == b["primary"][0]
    assert a["primary"][1]["wall"]["phys_count"] != b["primary"][1]["wall"]["phys_count"]
    assert a["primary"][1]["wall"]["sim_count"] == b["primary"][1]["wall"]["sim_count"]
