"""Self-contained TBMG decoder for local and streamed capture."""
END = "TBMG,END,prompt=23,steps=1,bad=0,drain=1,release=1"


def validate(lines, *, physical=True, prompt=23, direct=False, projection=None, series=None, grouped=False,
             sd_hits=0, tiles=(), decision_cap=None):
    tag = "TBMD" if direct else "TBMG"
    end = END.replace("TBMG",tag)
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    if not physical and rows == [tag+",NO_CART,issued=0"]:
        return dict(physical=False, terminal=rows[0], issued=0)
    count = 3 if series is None else 2+series
    if not physical or len(rows) != 5+count*(4 if direct else 3) or rows[-1] != end:
        raise ValueError("TBMG missing rows or unsuccessful terminal")
    it = iter(rows)

    def record(kind, keys):
        row = next(it).split(",")
        if row[:2] != [tag,kind] or [x.partition("=")[0] for x in row[2:]] != keys.split():
            raise ValueError("TBMG malformed "+kind)
        d = {}
        for x in row[2:]:
            key, value = x.split("=")
            if key == "build":
                if value != tag.lower()+"28":
                    raise ValueError("TBMG build")
                d[key] = value
            else:
                d[key] = int(value, 0)
                if not 0 <= d[key] < 2**64:
                    raise ValueError("TBMG unsigned count")
        return d

    m = record("MEDIA","build lba n size flags c1 init after aux")
    b = record("PACK","lba n size paired")
    if ((m["lba"],m["n"],m["size"],m["aux"],m["after"]) !=
            (15668224,467552,239386336,1,m["c1"]) or m["flags"] & 7 != 7 or
            b != dict(lba=16136448,n=480042,size=245781504,paired=1)):
        raise ValueError("TBMG allocations, SD, config or AUX")
    # Four experts per position, batched separately within each tile.
    # The predicting last layer contributes one four-expert wave.
    prefill = tiles or (prompt,)
    max_batches = 4 + 11*sum(min(24, 4*n) for n in prefill)
    phases = []
    for i in range(count):
        p = record("PHASE","i ticks calls sectors copies bytes")
        rail = record("RAIL","i select sd cache arm pi join restore")
        mix = record("MIX","i exec batches packets projects drains wb")
        landed = 0
        if direct:
            extra, backing = projection[i] if projection else (0, 0)
            d = record("LAND","i packets")
            if d["i"] != i or d["packets"] != mix["packets"]+extra or mix["wb"]:
                raise ValueError("TBMD incoherent direct grant or packet copy")
            landed = d["packets"]
            p.update(direct_bytes=mix["packets"]*(28416 if grouped else 28672)+backing,direct_calls=landed)
        if (p["i"] != i or rail.pop("i") != i or mix.pop("i") != i or min(rail.values()) <= 0
                or sum(rail.values())+mix["wb"] > p["ticks"]):
            raise ValueError("TBMG phase clocks")
        if (not 0 < p["copies"] == p["calls"]-landed or
                not p["calls"] <= p["sectors"] <= 128*p["calls"] or
                not p["copies"] <= p["bytes"] <= 512*p["sectors"]-p.get("direct_bytes",0)
                -(256*mix["packets"] if grouped else 0)):
            raise ValueError("TBMG transfer envelope")
        batches = mix["batches"]
        j = min(i,2)
        executions = (0,11*len(prefill)+1,12)[j]
        if (mix["exec"] != executions or mix["projects"] != (0,(11*prompt+1)*64,12*64)[j]
                or not 4*executions <= batches <= (0,max_batches,48)[j]
                or mix["drains"] != batches or mix["packets"] != batches*16
                or bool(mix["wb"]) != (bool(i) and not direct) or mix["packets"] >= p["calls"]
                or (not direct and mix["packets"]*28672 >= p["bytes"])):
            raise ValueError("TBMG live execution, fanout or drain")
        phases.append(dict(**p,rail=rail,mix=mix))
    if series is None:
        ids = record("IDS","prefill input next setup finish total")
        if ids["prefill"] != ids["input"] or max(ids["input"],ids["next"]) >= 32000:
            raise ValueError("TBMG token dependency")
    else:
        cap = {24: 2, 25: 11}.get(prompt, 3) if decision_cap is None else decision_cap
        names = [f"t{n+1}" for n in range(cap)]
        ids = record("IDS","prefill steps stop "+" ".join(names)+" setup finish total")
        outputs = [ids["prefill"]]+[ids[k] for k in names]
        if (series not in range(cap+1) or ids["steps"]!=series or max(outputs)>=32000 or
                any(outputs[series+1:]) or any(t in (1,7) for t in outputs[:series]) or
                ids["stop"]!=int(outputs[series] in (1,7)) or (series<cap and not ids["stop"])):
            raise ValueError("TBM3 stopping rule")
        for i,p in enumerate(phases[2:]):
            p.update(input=outputs[i], output=outputs[i+1])
    if ids["total"] != ids["setup"] + sum(p["ticks"] for p in phases) + ids["finish"]:
        raise ValueError("TBMG token dependency or wall")
    state = record("STATE","calls stages arms restores mode boot quiesced error")
    calls = sum(p["calls"] for p in phases)
    if grouped:
        calls -= sum(p["mix"]["packets"] for p in phases)
    if (state["stages"] + sd_hits != calls or
            any(state[k] != calls for k in ("calls","arms","restores")) or
            (state["mode"] >> 16,state["boot"],state["quiesced"],state["error"]) !=
            (0x5b06,0x03071240,1,0)):
        raise ValueError("TBMG handback")
    return dict(physical=True,terminal=end,hz=46875000,media=m,packed=b,phases=phases,
                ids=ids,state=state)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
