"""Map the guest's supported matrix transitions onto adjacent resident waves."""

ROLES = ("q","k","v","o")


def records(dense):
    """Derive handoffs from selected PI actions, never a fixed packet count."""
    result = {}
    waves = dense["waves"]
    for prior,cur in zip(waves,waves[1:]):
        if (prior["role"],cur["role"]) not in zip(ROLES,ROLES[1:]):
            continue
        layer = cur["layer"]
        if prior["layer"] != layer:
            continue
        final = len(prior["packets"])-1
        start,join = cur["actions"][:2]
        slot = start[3]
        if (start[:2]!=[0,"PI_ISSUE"] or join[:2]!=[0,"PI_JOIN_RESTORE"]
                or join[3]!=slot or prior["actions"][-1][:2]!=[final,"RELEASE"]):
            raise ValueError("invalid resident transition cursor")
        if slot == prior["actions"][-1][3]:
            continue
        packet = cur["packets"][0]
        key = (layer,cur["role"])
        if key in result:
            raise ValueError("duplicate matrix successor")
        result[key] = (layer,ROLES.index(prior["role"]),ROLES.index(cur["role"]),
                       final,0,packet["source"],slot)
    return result


def opportunities(token,dense):
    rows = records(dense)
    found = {}
    for i,(name,plan,_) in enumerate(token.streams):
        tx = plan.transfers[0]
        key = (tx.band.layer,tx.band.role)
        if key not in rows:
            continue
        row = rows[key]
        previous = token.streams[i-1][1]
        last = previous.transfers[-1]
        src, = (r for r in plan.reservations if r.id==tx.cart)
        dst, = (r for r in plan.reservations if r.id==tx.ram)
        if (not i or last.band.layer!=key[0] or last.band.role!=ROLES[row[1]]
                or len(previous.transfers)!=row[3]+1 or src.address!=row[5]
                or dst.address!=dense["layout"][row[6]][0]):
            raise ValueError("handoff does not match the bound wave")
        found[name] = row
    if len(found)!=len(rows):
        raise ValueError("incomplete resident transfer stream")
    return found


def validate(dense,rows):
    if not isinstance(rows, (tuple, list)):
        raise ValueError("missing resident handoff rows")
    allowed = set(records(dense).values())
    chosen = set()
    for row in rows:
        if (not isinstance(row, (tuple, list)) or any(type(x) is not int for x in row)
                or tuple(row) not in allowed):
            raise ValueError("handoff not in selected PI program")
        allowed.remove(tuple(row))
        chosen.add(tuple(row))
    return chosen


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
