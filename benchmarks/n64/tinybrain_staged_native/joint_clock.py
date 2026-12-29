"""Charge select/SD differences only when the ordinary reader issued I+s."""
from resident_frequency_build import edit


def ordinary_clock(data):
    """A hit, detached claim or already-paid ahead join has no I+s interval.

    Preserve READY's real wait and the existing cache bracket. Form elapsed
    deltas only between distinct command timestamps, never two copies of one
    Count sample. Leave 64-bit phase accumulation and validation unchanged.
    """
    data=edit(data,"    uint32_t t=v8c_clock(),selected=t,ready=t;",
              "    uint32_t t=v8c_clock(),ready=t,select_cost=0,sd_cost=0;")
    if "t=selected=ready=v8c_clock();" not in data:
        raise ValueError("expected a joint reader claim")
    data=data.replace("t=selected=ready=v8c_clock();","ready=v8c_clock();")
    data=edit(data,"        selected=v8c_clock();","        uint32_t selected=v8c_clock();")
    data=edit(data,"        ready=v8c_clock();\n        ++c->stages;",
              """        ready=v8c_clock();
        select_cost=selected-t;
        sd_cost=ready-selected;
        ++c->stages;""")
    return edit(data,"    c->select_ticks+=selected-t;\n    c->sd_ticks+=ready-selected;",
                "    c->select_ticks+=select_cost;\n    c->sd_ticks+=sd_cost;")


def timed_pages(data,arm):
    old,new,stem=("TBJW","TBW2","control") if arm=="control" else ("TBJY","TBY2","overlap")
    return (ordinary_clock(data).replace(old,new).replace(old.lower()+"29",new.lower()+"29")
            .replace("tinybrain_joint_pages_"+stem,"tinybrain_pages_"+stem))
