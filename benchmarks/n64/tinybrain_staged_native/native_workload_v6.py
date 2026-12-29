"""Export measured V6 native transport input without choosing a phase or grant."""
from collections import defaultdict
from dataclasses import asdict
from itertools import groupby
import json
from pathlib import Path
import sys

from codesign.tick_e2e import model_description as md
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.joint_residency import Band
from description_v8 import default as deployed_description
from head_pi_v8 import distribute


def scope(role, layer):
    if role == "embed" and layer is None:
        return "token.input", "embed", "attention_norm.0"
    if role == "output_norm" and layer is None:
        return "output_norm.input", "output_norm", "head"
    before, after = {
        "attention_norm": (f"layer.{layer}.input", f"q.{layer}"),
        "ffn_norm": (f"attention.residual.{layer}", f"router.{layer}"),
        "router": (f"ffn_norm.{layer}", f"experts.{layer}"),
    }[role]
    return before, f"{role}.{layer}", after


def sequence(receipt, *, scratch, cart, buffer, phase):
    """Assemble same-object chunks and apportion only the observed envelopes."""
    jobs = receipt["jobs"]
    source = "TBRW phase " + str(phase)
    rows, by_operator, tails = [], defaultdict(list), defaultdict(list)
    for (role, layer), chunks in groupby(jobs, lambda j: (j["role"], j["layer"])):
        chunks = list(chunks)
        before, consume, after = scope(role, layer)
        category = "norms" if role.endswith("_norm") else role
        offset = 0
        for j, chunk in enumerate(chunks):
            if j and chunk["file_offset"] != chunks[j-1]["file_offset"]+chunks[j-1]["valid_bytes"]:
                raise ValueError("nonconsecutive bytes in native object")
            size = chunk["pi_bytes"]
            if not (cart[0] == chunk["cart"] and size <= cart[1]-cart[0]
                    and size <= scratch[1]-scratch[0]
                    and chunk["skip"]+chunk["valid_bytes"] <= size
                    and chunk["file_sector"]*512+chunk["skip"] == chunk["file_offset"]
                    and chunk["sectors"]*512 == size
                    and offset+chunk["valid_bytes"] <= buffer[1]-buffer[0]):
                raise ValueError("invalid native bounce binding")
            key = f"native.{len(rows)}.{role}"
            last_chunk = j+1 == len(chunks)
            next_event = consume if last_chunk else f"native.{len(rows)+1}.{role}.copy"
            rows.append(dict(chunk, id=key, after=before, before=next_event, before_operator=after,
                             object=consume, object_offset=offset, last_chunk=last_chunk,
                             cart_payload=[cart[0], cart[0]+size],
                             scratch_payload=[scratch[0], scratch[0]+size],
                             destination=buffer[0]+offset, timing_source=source))
            by_operator[category].append(rows[-1])
            before = key+".copy"
            offset += chunk["valid_bytes"]
        tails[category].append(rows[-1])
    if by_operator.keys() != receipt["operator_envelopes"].keys():
        raise ValueError("missing native operator envelope")
    for category, batch in by_operator.items():
        envelope = receipt["operator_envelopes"][category]
        sectors = [x["sectors"] for x in batch]
        ends = tails[category]
        if (sum(sectors),len(batch),len(ends)) != tuple(envelope[k] for k in ("sectors","chunks","reads")):
            raise ValueError("native job counts disagree with operator envelope")
        names = ("sd", "pi", "copy", "reader_other")
        costs = [envelope[k] for k in names[:-1]]
        costs.append(envelope["reader"]-sum(costs))
        for row, shares in zip(batch, zip(*(distribute(n, sectors) for n in costs), strict=True), strict=True):
            row["ticks"] = dict(zip(names, shares, strict=True), after_copy_operator=0)
        for row, use in zip(ends, distribute(envelope["wall"]-envelope["reader"], [1]*len(ends)), strict=True):
            row["ticks"]["after_copy_operator"] = use
    return rows


def bind_packet(description, row):
    """Return the real shared ModelWorkload/Request and an explicit post price."""
    key = row["id"]
    copy = key+".copy"
    anchor = row["after"]
    graph = Graph((Event(anchor,"admitted",(),(),key),
                   Event(copy,"bounce_copy",(anchor,),("cpu",),key,copy)), complete=True)
    band = Band(key, description["image"], row["layer"] or 0, None, row["role"], 0,
                row["file_sector"]*512, row["lba"], row["sectors"], row["pi_bytes"],
                row["valid_bytes"])
    packet = md.Packet(key, band, row["object_offset"], (copy,), anchor)
    by = row["ticks"]

    def price(value):
        return Quantity(value,"cp0_tick","aggregate_proration",row["timing_source"])

    # This split preserves the measured reader remainder but is not observed.
    post = by["reader_other"]//2
    join = by["reader_other"]-post
    model, requests = md.bind(description,key,graph,(packet,),prices={copy:price(by["copy"])},
                              services={key:(price(by["sd"]),price(by["pi"]),price(join))},
                              bindings={copy:{k:row[k] for k in
                                             ("skip","destination","cart_payload","scratch_payload")}})
    return model, requests, price(post)


if __name__ == "__main__":
    source, linked, *phases = sys.argv[1:]
    data = json.loads(Path(source).read_text())
    witness = json.loads(Path(linked).read_text())
    phase2 = [w for w in witness["waves"] if w["kind"]=="native"]
    scratch = witness["model"]["scratch"]
    cart_start = phase2[0]["packets"][0]["source"]
    cart = [cart_start,cart_start+scratch[1]-scratch[0]]
    dest0 = phase2[0]["binding"]["destination"]
    buffer = [dest0,max(w["binding"]["destination"]+w["packets"][0]["valid"] for w in phase2)]
    deployed = deployed_description()
    description = {key: deployed[key] for key in ("schema", "layers", "experts", "top_k")}
    description.update(architecture="v6", image=witness["model"]["native"])
    out = {}
    for phase in phases:
        record = data["phases"][phase]
        rows = sequence(record,scratch=scratch,cart=cart,buffer=buffer,phase=phase)
        assert len(rows)==len(record["jobs"])
        for row in rows:
            model, requests, post = bind_packet(description,row)
            row["model_input"] = model.bindings[row["id"]+".copy"]
            row["service_ticks"] = {k:asdict(q) for k,q in
                                    (("sd",requests[0].sd),("pi",requests[0].pi),
                                     ("join",requests[0].join),("post",post))}
        for k in ("wall","reader"):
            if k == "wall":
                observed = sum(sum(row["ticks"].values()) for row in rows)
            else:
                observed = sum(sum(row["ticks"].values())-row["ticks"]["after_copy_operator"] for row in rows)
            assert observed == sum(e[k] for e in record["operator_envelopes"].values())
        out[phase] = dict(input=record["input"], jobs=rows,
                          operator_envelopes=record["operator_envelopes"])
    print(json.dumps(dict(source=source,link_witness=linked,cart=cart,scratch=scratch,
                          buffer=buffer,description=description,phases=out),indent=2))

# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-r79.1
