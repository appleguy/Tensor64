"""Make the prefill rank prior executable without storing a route or future mask."""


def bind(policy, experts, tie="lower_id"):
    decision = policy["selection"]
    row = decision["rows"][decision["index"]]
    plan = policy["placement"]
    layers = plan["layers"]
    if ([g["layer"] for g in layers]!=list(range(len(layers))) or
            [s for g in layers for s in g["slots"]]!=list(range(row["slots"])) or
            len(plan["slots"])!=row["slots"]):
        raise ValueError("selected quotas do not match placement")
    rule = dict(candidate=row["label"],quotas=[len(g["slots"]) for g in layers],
                experts=experts,empty=experts,metric="prefill_fanout",tie=tie,
                lifetime=plan["publication"])
    _validate(rule)
    return rule


def _validate(rule):
    n = rule["experts"]
    if (type(n)!=int or not 0<n<=255 or rule["empty"]!=n or
            rule["metric"]!="prefill_fanout" or rule["tie"] not in ("lower_id","higher_id") or
            rule["lifetime"]!="prefill_once_through_stop" or not rule["quotas"] or
            any(type(q)!=int or not 0<=q<=n for q in rule["quotas"])):
        raise ValueError("unsupported prefill selector")


def emit(rule):
    _validate(rule)
    n = rule["experts"]
    order = "i" if rule["tie"]=="lower_id" else f"{n}-1u-i"
    # Keep the incumbent single-word path when possible. The caller owns
    # per-layer count, publication after final use and immutable decode pins.
    return f"""#include <stdint.h>
/* Once on admitted prefill fanout. Empty on zero support. */
static inline void mr_choose(const unsigned fan[{n}], const uint8_t *prior,
                             uint8_t *next, unsigned count)
{{
    (void)prior;
    uint32_t used[{(n+31)//32}]={{0}};
    for (unsigned rank=0;rank<count;++rank) {{
        unsigned best={n}, score=0;
        for (unsigned i=0;i<{n};++i) {{
            const unsigned e={order};
            if (fan[e]>score && !(used[e/32] & (1u<<(e%32)))) {{
                score=fan[e];
                best=e;
            }}
        }}
        next[rank]=(uint8_t)best;
        if (best<{n}) used[best/32]|=1u<<(best%32);
    }}
}}
"""


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
