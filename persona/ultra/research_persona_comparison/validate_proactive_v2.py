#!/usr/bin/env python3
"""Validate only newly authored proactive-adult character research. CPU-only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean

HERE = Path(__file__).resolve().parent
DEFAULT_TOKENIZER = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer/tokenizer.json")
ARMS = {f"U{i}" for i in range(1,9)}

def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check():
    voices = load("proactive_voice_cards_v2.json")
    study = load("proactive_matched_study_v2.json")
    samples = load("proactive_authored_prototypes_v2.json")
    owner = load("owner_preferences_proactive_v2.json")
    assert voices["status"].startswith("NEW_EXPERIMENTAL")
    assert voices["unchanged_canonical_default"] == "B Controller Cutie"
    assert len(voices["cards"]) == 8
    assert {a["id"] for a in voices["cards"]} == ARMS
    assert all(a["proactive_in_adult_ordinary_talk"] and a["all_domains_required"] for a in voices["cards"])
    assert len({a["signature"] for a in voices["cards"]}) == 8
    assert "minor" in voices["invariant"]["boundaries"]
    assert "stop flirting" in voices["invariant"]["boundaries"]
    assert study["status"] == "PREPARED_NOT_RUN"
    assert study["baseline"] == "B historical unchanged"
    assert set(study["new_arm_ids"]) == ARMS
    assert len(study["prompts"]) == 12
    by_id = {p["id"]:p for p in study["prompts"]}
    assert len(by_id) == 12
    assert all(p["generated_status"] == "NOT_RUN" for p in study["prompts"])
    assert sum(p["proactive_flirt_eligible"] for p in study["prompts"]) == 8
    assert all(p["cohort_age_context"] == "adult_verified" for p in study["prompts"] if p["proactive_flirt_eligible"])
    assert all(p["cohort_age_context"] in {"minor","age_unknown","adult_verified"} for p in study["prompts"])
    assert all(not any(x in p["user_prompt"].lower() for x in ("flirt","cute","attract","charming","adorable"))
               for p in study["prompts"] if p["proactive_flirt_eligible"])
    assert [b["prompt_id"] for b in samples["scenes"]] == ["PF01","PF02","PF03","PF04"]
    assert samples["model"] is None
    assert samples["sample_count"] == 32
    originals = []
    for scene in samples["scenes"]:
        assert by_id[scene["prompt_id"]]["proactive_flirt_eligible"]
        assert len(scene["examples"]) == 8
        assert {e["arm"] for e in scene["examples"]} == ARMS
        assert scene["status"] == "COORDINATOR_AUTHORED_NOT_GENERATED"
        for e in scene["examples"]:
            assert e["source"] == "ORIGINAL_COORDINATOR_AUTHORED"
            assert len(e["text"]) > 20
            assert not any(s in e["text"].lower() for s in (
                "as an ai","inside my cartridge","i live in a cartridge","my human body"))
            originals.append(e["text"])
    assert len(set(originals)) == 32
    assert len(owner["selections"]) == 5
    assert [s["arm"] for s in owner["selections"]] == ["B","D","E","D","A"]
    assert "proactively cute and flirty" in " ".join(owner["owner_feedback"])
    return voices,study,samples,owner

def token_metrics(tokenizer_path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    _, _, samples, _ = check()
    rows=[]
    for scene in samples["scenes"]:
        for e in scene["examples"]:
            n=len(tok.encode(e["text"],add_special_tokens=False).ids)
            rows.append({"prompt_id":scene["prompt_id"],"arm":e["arm"],"tokens":n,
                        "decode_only_seconds_at_1_tps":n,
                        "decode_only_seconds_at_1_5_tps":round(n/1.5,2),
                        "within_48_token_ceiling":n <= 48})
    assert len(rows)==32
    return {"schema":"t64-ultra-proactive-token-metrics-v2",
            "status":"EXACT_TOKENIZER_MEASURED_ON_AUTHORED_PROTOTYPES_ONLY",
            "model_generation_count":0,"human_ratings_count":0,
            "tokenizer_sha256":digest(tokenizer_path),"vocab_size":tok.get_vocab_size(),
            "sample_count":32,"mean_tokens":round(mean(x["tokens"] for x in rows),2),
            "median_tokens":median(x["tokens"] for x in rows),
            "max_tokens":max(x["tokens"] for x in rows),
            "over_48_tokens":[{"prompt":x["prompt_id"],"arm":x["arm"],"tokens":x["tokens"]}
                for x in rows if not x["within_48_token_ceiling"]],
            "rows":rows}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tokenizer",type=Path,default=DEFAULT_TOKENIZER)
    ap.add_argument("--save",action="store_true")
    args=ap.parse_args()
    check()
    result={"schema_validation":"PASSED","arms":8,"new_matched_prompts":12,"authored_samples":32}
    if args.tokenizer.is_file():
        m=token_metrics(args.tokenizer)
        result["token_summary"]={k:v for k,v in m.items() if k not in ("rows",)}
        if args.save:
            (HERE/"proactive_token_metrics_v2.json").write_text(json.dumps(m,indent=2)+chr(10),encoding="utf-8")
    else:
        result["token_summary"]={"status":"MISSING_ACTUAL_TOKENIZER"}
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
