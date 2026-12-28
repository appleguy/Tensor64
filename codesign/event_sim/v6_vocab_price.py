"""Tied vocabulary economics. Token inflation is a sensitivity, never a measured tokenizer rate."""
import argparse
import gzip
import json
from pathlib import Path

from .v6_tied import project, MS


def thresholds(head_old,head_new,prompt,decisions,requests,prefill_body_ms,decode_body_ms):
    """One prediction in the prompt and N-1 later steps, including the stop."""
    if not (decisions>=requests>0 and prompt>=requests and head_old>head_new>0
            and prefill_body_ms>0 and decode_body_ms>0):
        raise ValueError("invalid price or cohort")
    saved=(head_old-head_new)*decisions
    extra_prompt=prompt*prefill_body_ms
    extra_decode=decisions*(decode_body_ms+head_new)
    wall=extra_prompt+decisions*head_old+(decisions-requests)*decode_body_ms
    return dict(head_saved_ms_per_request=saved/requests,reference_turn_ms=wall/requests,
                prompt_only_pct=100*saved/extra_prompt,generated_only_pct=100*saved/extra_decode,
                growth_both_pct=100*saved/(extra_prompt+extra_decode),
                added_prompt_tokens=saved/prefill_body_ms,added_generated_ids=saved/(decode_body_ms+head_new))


def price(score,lengths,prefill,decode=None):
    table={bank:{str(n):project(score,bank,n) for n in (32000,16384)} for bank in ("single","dual")}
    n=len(lengths)
    p=sum(r["prompt"] for r in lengths)
    g=sum(r["generated"] for r in lengths)
    names={r["id"] for r in lengths}
    if len(names)!=n or n!=64 or any(r["generated"]<1 or r["prompt"]+r["generated"]>128 for r in lengths):
        raise ValueError("expected the 64 complete V6 responses")
    metrics=dict(prompts=n,inputs=p,decisions=g,steps=g-n)
    prices={}
    for bank,arms in table.items():
        full,small=arms["32000"]["ms"],arms["16384"]["ms"]
        metrics.update({bank+"_32k_ms":full,bank+"_16k_ms":small,bank+"_saved_ms":full-small})
        prices[bank]={}
        for donor,turns in prefill["turns"]["32"].items():
            if names!=set(turns) or any(turns[r["id"]]["staged"]["rows"]!=r["prompt"] for r in lengths):
                raise ValueError("wrong prefill workload")
            # Use the same graph without its readout. Old 128-band test
            # exports can instead supply a conservative prompt upper bound.
            body=sum(r["staged"]["ms"]-(r["staged"].get("readout_count") or 0)/MS for r in turns.values())/p
            rates={"body_"+str(ref):ref for ref in (1200,1500,1800,2100,2400)}
            if decode is not None:
                if decode["evidence"]!="SIM-CONDITIONAL" or decode["lengths"]!=lengths and {
                        r["id"]:(r["prompt"],r["generated"]) for r in lengths}!={
                        r["id"]:(r["prompt"],r["generated"]) for r in decode["lengths"]}:
                    raise ValueError("conditional same-cohort schedule required")
                for key,d in decode["results"].items():
                    if donor in key.split("/"):
                        rates[key]=sum(v for k,v in d["wall_ms"].items() if k!="readout")
            entries={}
            for key,decode_ms in rates.items():
                entries[key]=dict(prefill_body_ms=body,decode_body_ms=decode_ms,
                    **thresholds(full,small,p,g,n,body,decode_ms))
            prices[bank][donor]=entries
            if bank=="dual":
                for k,v in entries.items():
                    if k!="body_1800" and k.startswith("body_"):
                        continue
                    for f in ("prompt_only_pct","generated_only_pct","growth_both_pct","head_saved_ms_per_request"):
                        metrics[donor+"_"+k.replace("/","_")+"_"+f]=v[f]
    return dict(evidence="SIM-CONDITIONAL",metrics=metrics,table=table,prices=prices,
                prompt_upper_bound=not next(iter(prefill["turns"]["32"]["resident1"].values()))["staged"].get("readout_count"),
                scope=["Sensitivity under fixed 768-wide body and V6 Broad64 mix, including failed replies.",
                       "Prompt marginal cost uses cohort mean. Generated elasticity is per generated ID, including stop.",
                       "No cap truncation counted as speed. New length and route distributions remain unknown.",
                       "No savings assumed from freed cart capacity. Native gate and scale arithmetic remains conditional."])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",type=Path)
    parser.add_argument("lengths",type=Path)
    parser.add_argument("prefill",type=Path)
    parser.add_argument("--decode",type=Path)
    a=parser.parse_args()
    def read(p):
        return json.loads(gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes())
    print(json.dumps(price(read(a.panel),read(a.lengths)["v6"],read(a.prefill),read(a.decode) if a.decode else None),
                     indent=2,allow_nan=False))

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
