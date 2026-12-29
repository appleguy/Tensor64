"""Exercise the checked V6 reader bindings through table emission, without an SDK build."""
import json
from pathlib import Path
import sys

import planner_build as planner
import joint_precision_v8 as precision
import joint_token_v8 as token
import joint_placement_v8 as placement
import joint_ring_v8 as ring
import joint_whole_schedule as whole
import joint_cold_schedule as cold
import joint_split_schedule as split
import mixed_issue_v8 as mixed
import joint_description_v8 as description
from mixed_build import deployed_lookup


def check(bundle,link,lookup):
    summary,_ = planner.options(bundle)
    files = {k:bundle.parent/v for k,v in json.loads(bundle.read_text())["inputs"].items()}
    desc = description.load(files["model-description"],lookup)
    plan = placement.load(files["placement"],description=desc)
    pages,_ = ring.check_cart((planner.CORE/"v8_image_c_roll.h").read_text(),plan)
    head = (planner.HERE/"joint_actions.inc").read_text()
    attention = (planner.HERE/"attention_actions.inc").read_text()
    pos = precision.load(files["precision-plan"],head,attention)
    text = link.read_text()
    precision.verify_link(text,pos)
    decision = json.loads(files["mixed-issue-plan"].read_text())
    resident = token.load(files["token-waves"],desc,pos,precision.action_source(head,pos.actions),
                          attention,memory=decision["memory"])
    resident.verify_link({k:(hex(a),hex(b)) for k,(a,b) in precision.symbols(text).items()})
    native,expert,start,cap = whole.load(json.loads(files["whole-schedule"].read_text()),
                                         decision,desc,pages)
    whole.verify_link(text,start,cap)
    program = json.loads(files["imem-plan"].read_text())
    actions = mixed.load(expert,desc,resident,"selected",program.get("program",program)["q4s_mask"])
    assert native and actions.bypass and actions.expert
    assert cold.load(files["cold-schedule"],desc,resident)
    header = split.load(files["split-schedule"],files["cold-schedule"],resident)
    print(bundle,summary["candidate"],summary["slots"],header.splitlines()[0])


if __name__=="__main__":
    lookup = deployed_lookup(checked=True)
    for path in map(Path,sys.argv[2:]):
        check(path,Path(sys.argv[1]),lookup)

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
