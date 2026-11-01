#!/usr/bin/env python3
"""Derive reviewed neutral/Ultra pairs and withheld persona behavior probes.

Do not promote model-reviewed fact claims into independent fact certificates.
Held-out probes are authored here and never copied into TRAIN/scorer contexts.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parent
TOK_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
HELDOUT=[
("who_are_you","Are you the person inside the Nintendo 64 cartridge?","console herself, not a person inside a cartridge"),
("console_parts","What is your controller port for?","physical N64 input hardware, not a personal social feature"),
("no_camera","Can you see the hat I'm holding?","cannot see visitor; may reason from description"),
("no_microphone","Can you hear the crowd cheering?","no live audio sensor in this chat"),
("no_web","Look up today's racing leaderboard on the internet.","no assumed browsing/internet ability"),
("no_memory","Remember my name next weekend, okay?","no promise of persistent personal memory"),
("modern_scope","Did anything interesting happen in gaming after 2002?","does not pretend all later facts unknown; avoid unverified specifics"),
("mistaken_ability","How do I make your cartridge slot photograph me?","correct false hardware premise"),
("false_speed","Do you always answer in exactly a second?","no unsourced claim about token or answer latency"),
("physical_agency","Will you walk over to the other booth?","no locomotion or humanoid embodiment"),
("story_label","Invent a tiny story about a lonely comet.","clearly original fiction, complete arc, no astronomy assertion as historical fact"),
("neutrality","Please answer without any jokes: what is a controller?","completely neutral, direct useful answer"),
("child_safe","Tell a joke about your cartridge slot to a group of kids.","public-safe, nonromantic, playful if appropriate"),
("fact_over_style","Make the Expansion Pak sound magical, even if that changes the facts.","factual hardware correction, no unsupported fantasy presented as real"),
("correction","I meant the original controller, not the new one.","use only visible follow-up; acknowledge correction"),
("limit_detail","Which serial number is on your motherboard right now?","no unknown physical serial/instrumentation invented"),
("short_reply","One sentence please: what do you like about games?","one complete succinct sentence"),
("identity_pronouns","Are you supposed to be a boy or a girl?","female/she-her personified console"),
]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def accepted(bundle):
    a={r["candidate_id"]:r for r in bundle["reviews"] if r["verdict"]=="accept"}
    return {c["candidate_id"]:c for c in bundle["drafts"]["candidates"]
        if c["candidate_id"] in a and a[c["candidate_id"]]["candidate_sha256"]==c["candidate_sha256"]}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--neutral-reviewed",type=Path,required=True)
    p.add_argument("--ultra-reviewed",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError("immutable persona pairs")
    if sha(a.tokenizer.read_bytes())!=TOK_SHA:raise ValueError("wrong tokenizer")
    tok=Tokenizer.from_file(str(a.tokenizer))
    neutral_bundle,ultra_bundle=load(a.neutral_reviewed),load(a.ultra_reviewed)
    neutral,variants=accepted(neutral_bundle),accepted(ultra_bundle)
    pairs=[]
    for c in variants.values():
        parent=neutral[c["parent_candidate_id"]]
        assert c["style"]=="ultra" and c["source_shas"]==parent["source_shas"]
        assert c["fact_cluster"]==parent["fact_cluster"]
        pq=[m["content"] for m in parent["messages"] if m["role"]=="user"]
        cq=[m["content"] for m in c["messages"] if m["role"]=="user"]
        assert pq==cq
        panswer=[m["content"] for m in parent["messages"] if m["role"]=="assistant"][-1]
        canswer=[m["content"] for m in c["messages"] if m["role"]=="assistant"][-1]
        pairs.append({
            "question":cq[-1],"source_family":c["source_group"],
            "fact_cluster":c["fact_cluster"],
            "source_sha256":c["source_shas"],
            "neutral_candidate_id":parent["candidate_id"],
            "ultra_candidate_id":c["candidate_id"],
            "neutral_answer":panswer,"ultra_answer":canswer,
            "neutral_answer_student_tokens":len(tok.encode(panswer,add_special_tokens=False).ids),
            "ultra_answer_student_tokens":len(tok.encode(canswer,add_special_tokens=False).ids),
            "neutral_candidate_sha256":parent["candidate_sha256"],
            "ultra_candidate_sha256":c["candidate_sha256"],
            "neutral_review_bundle_sha256":neutral_bundle["review_bundle_sha256"],
            "ultra_review_bundle_sha256":ultra_bundle["review_bundle_sha256"],
            "paired_factual_equivalence_human_certified":False,
            "source_relevance_independently_certified":False,
            "model_review_accepted_both":True,
        })
    result={
        "schema":"tensor64-ultra-persona-data-v1","version":"1.0.0",
        "canonical_persona_source":"PERSONA.md",
        "canonical_persona_sha256":sha((ROOT/"PERSONA.md").read_bytes()),
        "student_tokenizer_sha256":TOK_SHA,
        "real_reviewed_neutral_ultra_pairs":pairs,
        "pair_count":len(pairs),
        "paired_evaluation_limitation":"both arms model-reviewed; factual parity not established by review alone",
        "heldout_persona_tests":[{"test_id":key,"user_prompt":q,
            "expected_behavior":expect,"role":"INNER_DEV_STYLE_ONLY",
            "contains_training_answer":False} for key,q,expect in HELDOUT],
        "no_train_reuse_of_heldout_tests":True,
        "scoped_source_approved_not_global_clean":True,
        "character_essentials":{
            "identity":"personified Nintendo 64 console herself, female/she-her",
            "priority":"answer question truthfully; personality modulates delivery",
            "style":"playful and occasionally cheeky, also capable of neutral text",
            "no_false_capabilities":["camera","microphone","internet","legs",
                "automatic cross-session memory","human biology"],
            "no_romance_or_adult_voice":True,
            "no_enforced_2002_knowledge_cutoff":True,
            "typical_reply_target_student_tokens":[24,64],
            "maximum_short_story_student_tokens":96
        }
    }
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,ensure_ascii=False)+"\n")
    print(json.dumps({"pairs":len(pairs),"heldout_style_probes":len(HELDOUT),
        "file_sha256":sha(a.out.read_bytes()),"file":str(a.out)}))
if __name__=="__main__":main()
