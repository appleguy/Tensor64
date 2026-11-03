#!/usr/bin/env python3
"""Separate UTF-8 student-tokenizer comparison verifier on WRX80/CPU.

No producer imports. Confirms original students unchanged, all 96 source rows,
Unicode byte reconstruction, per-family totals and no silent training role.
"""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from tokenizers import Tokenizer

CURR_SHA="a50eb914130170bc910bc90f6db9eae6def50449d37c1086bfd7557b08b595d3"
ROLE="assistant_authored_tokenizer_diagnostic_only_NOT_LM_train_or_lockbox"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    for k in ("curriculum","manifest","aggregate"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    if sha(args.curriculum)!=CURR_SHA:
        raise ValueError("Curriculum source changed after authoring")
    rows=[json.loads(line) for line in args.curriculum.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows)!=96 or len({row["id"] for row in rows})!=96:
        raise ValueError("Curriculum row population drift")
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    aggregate=json.loads(args.aggregate.read_text(encoding="utf-8"))
    if (manifest.get("schema")!="t64-utf8-curriculum-student-comparison-input-v1" or
        manifest.get("new_student_weights_trained") is not False or
        aggregate.get("schema")!="t64-utf8-tensor64-curriculum-tokenizer-comparison-v1" or
        aggregate.get("teacher_model_logits_used") is not False or
        aggregate.get("source_clean_independent_quality_lockbox") is not False):
        raise ValueError("Tokenizer comparison evidence overstated")
    if set(manifest["students"])!=set(aggregate["per_student"]) or len(manifest["students"])!=10:
        raise ValueError("Comparison dropped or added a student")
    for name,model_src in sorted(manifest["students"].items()):
        source=Path(model_src["path"])
        if sha(source)!=model_src["sha256"]:
            raise ValueError("Selected student/private alternative changed: "+name)
        model=Tokenizer.from_file(str(source))
        if model.get_vocab_size(with_added_tokens=True)!=16384:
            raise ValueError("Student vocabulary ID count wrong")
        family=defaultdict(Counter)
        total=Counter()
        for row in rows:
            if row["role"]!=ROLE or row["fresh_independent_lockbox"] is not False or row["rights_reviewed_for_model_weight_training"] is not False:
                raise ValueError("Curriculum sample wrongly promoted")
            expected="User: "+row["prompt"]+"\nAssistant: "+row["illustrative_reference"]
            if row["rendered_text"]!=expected or hashlib.sha256(expected.encode("utf8")).hexdigest()!=row["text_sha256"]:
                raise ValueError("Author-owned sample bytes diverge")
            enc=model.encode(expected,add_special_tokens=False)
            if (model.decode(enc.ids,skip_special_tokens=False)!=expected or
                any(id_<2 or id_>=16384 for id_ in enc.ids)):
                raise ValueError("Tokenizer emitted invalid EOS/PAD or Unicode bytes")
            count=len(enc.ids)
            b=len(expected.encode("utf-8"))
            f=family[row["family"]]
            f["rows"]+=1;f["tokens"]+=count;f["source_bytes"]+=b
            total["rows"]+=1;total["student_tokens"]+=count;total["utf8_source_bytes"]+=b
            if not expected.isascii():
                total["unicode_rows"]+=1
                total["unicode_tokens"]+=count
                total["unicode_bytes"]+=b
        reported=aggregate["per_student"][name]
        for k in ("student_tokens","utf8_source_bytes"):
            if total[k]!=reported[k]:raise ValueError("Independent source metric mismatch "+name+"/"+k)
        if total["rows"]!=96 or total["unicode_rows"]!=21:
            raise ValueError("Missing strict source example population")
        for fam,srcstats in reported["family_metrics"].items():
            if dict(family[fam])!={k:srcstats[k] for k in ("rows","tokens","source_bytes")}:
                raise ValueError("Family comparison output differs: "+name+"/"+fam)
        if set(family)!=set(reported["family_metrics"]) or len(family)!=12:
            raise ValueError("Missing authored topic group")
        print("INDEPENDENT_UTF8_CURRICULUM_STUDENT_OK",json.dumps({
            "teacher_candidate":name,"validated_rows":total["rows"],
            "student_tokens":total["student_tokens"],
            "utf8_rows":total["unicode_rows"],
            "source_sha":model_src["sha256"]},sort_keys=True))
    print("TEN_UTF8_STUDENTS_INDEPENDENT_OK",json.dumps({
        "panel_SHA":CURR_SHA,"reported_sha":sha(args.aggregate),
        "samples":96,"students":10,"student_model_weights_trained":False},sort_keys=True))
if __name__=="__main__":main()
