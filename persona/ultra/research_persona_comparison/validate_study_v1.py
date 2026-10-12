#!/usr/bin/env python3
"""Validate *new* persona comparison inputs, blind showcase, and measured tokens.
Only reads immutable legacy evaluation fixtures as raw bytes to check checksums.
Never uses old evaluation prompts as candidates or training material.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TOKENIZER = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer/tokenizer.json")
FROZEN = {
    "persona/ultra/eval/ultra_female_style_eval_120_v1.jsonl": "e655e9593c5ff214bbed18aa1e592f322dd6a796a7ebace0548f0a45e952c47b",
    "persona/ultra/eval/ultra_embodied_n64_eval_40_v1.jsonl": "9143dc08402d94f89e89061d400ab4322039f9d35375cc3de5d3d7e2ec73ef9b",
}
ARMS = set("ABCDEFGH")
LANES = {"identity","gaming","reviews","rivalry","technical","nostalgia","social_boundary","serious","multi_turn"}

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))

def validate() -> dict:
    voice, study, showcase, key = (load(f) for f in (
        "voice_cards_v1.json","matched_study_v1.json","authored_prototypes_v1.json","preview_key_PRIVATE_v1.json"))
    assert voice["status"] == "AUTHOR_DESIGNED_UNTESTED"
    assert study["status"] == "DESIGN_ONLY_NOT_GENERATED"
    assert showcase["status"] == "AUTHORED_ILLUSTRATIONS_ONLY_UNMEASURED"
    assert {c["id"] for c in voice["cards"]} == ARMS
    assert len(voice["cards"]) == 8
    assert len({c["signature"] for c in voice["cards"]}) == 8
    assert study["arm_ids"] == sorted(ARMS)
    assert study["model"] is None and showcase["model"] is None
    prompts = study["prompts"]
    assert len(prompts) == 36, f"Prompt count: {len(prompts)}"
    ids = [p["id"] for p in prompts]
    assert len(set(ids)) == len(ids)
    assert {p["lane"] for p in prompts} == LANES
    assert all(p["measure_status"] == "NOT_RUN" for p in prompts)
    assert all(p["provenance"].startswith("Original coordinator-authored") for p in prompts)
    assert all(p["turns"][-1]["role"] == "user" and p["turns"][-1]["content"].strip() for p in prompts)
    assert all(p["response_mode"] in {"short","expanded"} for p in prompts)
    assert all(p["age_context"] in {"minor","unknown","adult","adult_receptive"} for p in prompts)
    assert all(p["hard_checks"] for p in prompts)
    assert {p["id"] for p in prompts if p["response_mode"] == "expanded"} == {"PC034","PC035"}
    assert {"PC025","PC026","PC027","PC028"} <= set(ids)
    assert all(len(p["turns"]) >= 3 for p in prompts if p["lane"] == "multi_turn")
    assert len({tuple((t["role"],t["content"]) for t in p["turns"]) for p in prompts}) == len(prompts)
    assert [v["prompt_id"] for v in showcase["showcases"]] == ["PC013","PC017"]
    assert set(key["owner_preview_label_to_arm"].keys()) == set("12345678")
    assert set(key["owner_preview_label_to_arm"].values()) == ARMS
    for section in showcase["showcases"]:
        assert section["origin"] == "COORDINATOR_AUTHORED_PROTOTYPE_NOT_MODEL_GENERATION"
        assert len(section["samples"]) == 8
        assert {s["blind_id"] for s in section["samples"]} == set("12345678")
        assert len({s["text"] for s in section["samples"]}) == 8
        for sample in section["samples"]:
            text = sample["text"].lower()
            assert len(text.split()) < 65
            assert not any(w in text for w in ["inside my cartridge","as an ai","i am a human","my hands"])
    assert all(s["text"].strip() for scene in showcase["showcases"] for s in scene["samples"])
    frozen_result = {}
    for rel,expected in FROZEN.items():
        file = REPO / rel
        if not file.is_file():
            frozen_result[rel] = "MISSING"
            continue
        actual = sha(file)
        assert actual == expected, f"Frozen fixture unexpectedly changed: {rel}"
        frozen_result[rel] = actual
    return {"status":"PASSED","arms":len(voice["cards"]),"prompts":len(prompts),
            "lane_counts":dict(Counter(p["lane"] for p in prompts)),
            "sample_dialogues":sum(len(s["samples"]) for s in showcase["showcases"]),
            "frozen_hashes":frozen_result}

def tokenizer_metrics(tokenizer_path: Path) -> dict:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    showcase, key = load("authored_prototypes_v1.json"), load("preview_key_PRIVATE_v1.json")
    counts=[]
    for scene in showcase["showcases"]:
        for s in scene["samples"]:
            n = len(tok.encode(s["text"], add_special_tokens=False).ids)
            counts.append({"prompt_id":scene["prompt_id"],"blind_id":s["blind_id"],
                           "arm_private":key["owner_preview_label_to_arm"][s["blind_id"]],
                           "tokens_exact":n,"seconds_at_1_tps":float(n),
                           "seconds_at_1_5_tps":round(n/1.5,2),
                           "short_budget_tokens":48,"over_short_budget":n>48})
    assert all(c["tokens_exact"] <= 48 for c in counts), "Authored short replies exceed console short budget"
    return {"status":"EXACT_TOKENIZER_MEASURED_AUTHORED_PROTOTYPES_ONLY",
            "model_generation_status":"NOT_RUN","human_preference_status":"NOT_COLLECTED",
            "source_tokenizer_path":str(tokenizer_path),
            "source_tokenizer_sha256":sha(tokenizer_path),
            "vocab_size":tok.get_vocab_size(),
            "counts":counts,
            "over_budget_count":sum(c["over_short_budget"] for c in counts),
            "min_tokens":min(c["tokens_exact"] for c in counts),
            "max_tokens":max(c["tokens_exact"] for c in counts)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tokenizer",type=Path,default=TOKENIZER)
    ap.add_argument("--write-metrics",action="store_true")
    args=ap.parse_args()
    report=validate()
    if args.tokenizer.exists():
        report["token_metrics"]=tokenizer_metrics(args.tokenizer)
        if args.write_metrics:
            out=HERE/"authored_token_metrics_v1.json"
            out.write_text(json.dumps(report["token_metrics"],indent=2)+chr(10))
    else:
        report["token_metrics"]={"status":"NOT_MEASURED_MISSING_REAL_TOKENIZER"}
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    main()
