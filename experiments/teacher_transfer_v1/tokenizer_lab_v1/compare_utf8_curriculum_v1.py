#!/usr/bin/env python3
"""Source-only UTF-8 curriculum comparison for six selected + Mellum alternatives.

WRX80 native Windows or Mac. Assesses exact byte roundtrip and compression,
not model quality, independent lockbox or language-model training.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import argparse,hashlib,json
from pathlib import Path
from tokenizers import Tokenizer

EXPECTED_PANEL="a50eb914130170bc910bc90f6db9eae6def50449d37c1086bfd7557b08b595d3"
EXPECTED_ROLES="assistant_authored_tokenizer_diagnostic_only_NOT_LM_train_or_lockbox"
N=96
def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def load_curriculum(path):
    if file_sha(path)!=EXPECTED_PANEL:raise ValueError("Curriculum source changed")
    results=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(results)!=N or len({x["id"] for x in results})!=N:
        raise ValueError("Expected 96 distinct authored curriculum tasks")
    for row in results:
        if row.get("role")!=EXPECTED_ROLES or row.get("fresh_independent_lockbox") is not False or row.get("rights_reviewed_for_model_weight_training") is not False:
            raise ValueError("Curriculum source roles changed")
        exact="User: "+row["prompt"]+"\nAssistant: "+row["illustrative_reference"]
        if row.get("rendered_text")!=exact or hashlib.sha256(exact.encode("utf-8")).hexdigest()!=row.get("text_sha256"):
            raise ValueError("Curriculum prompt/reference bytes changed")
    return results
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--curriculum",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError("Curriculum comparison aggregate write-once")
    rows=load_curriculum(args.curriculum)
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    if (manifest.get("schema")!="t64-utf8-curriculum-student-comparison-input-v1" or
        manifest.get("research_only") is not True or
        manifest.get("new_student_weights_trained") is not False or
        len(manifest.get("students",{}))!=10):
        raise ValueError("Manifest not six active plus four Mellum research variants")
    per_model={}
    total_bytes=sum(len(row["rendered_text"].encode("utf-8")) for row in rows)
    utf8_rows=sum(not row["rendered_text"].isascii() for row in rows)
    for name,decl in sorted(manifest["students"].items()):
        path=Path(decl["path"])
        if file_sha(path)!=decl["sha256"]:
            raise ValueError("Private student source artifact SHA changed: "+name)
        tok=Tokenizer.from_file(str(path))
        if tok.get_vocab_size(with_added_tokens=True)!=16384:
            raise ValueError("Student vocab width drift")
        grand=Counter()
        by_family=defaultdict(Counter)
        bytes_of_unseen=0
        for row in rows:
            text=row["rendered_text"]
            enc=tok.encode(text,add_special_tokens=False)
            decoded=tok.decode(enc.ids,skip_special_tokens=False)
            if decoded!=text:
                raise ValueError("Unicode byte roundtrip failed for "+name+"/"+row["id"])
            if any(not(2<=int(i)<16384) for i in enc.ids):
                raise ValueError("EOS/PAD injected by encoding ordinary curriculum text")
            n_tokens=len(enc.ids)
            n_bytes=len(text.encode("utf-8"))
            n_unicode=not text.isascii()
            if not n_tokens or not n_bytes:
                raise ValueError("Empty UTF-8 source")
            grand["rows"]+=1
            grand["student_tokens"]+=n_tokens
            grand["utf8_bytes"]+=n_bytes
            grand["unicode_rows"]+=int(n_unicode)
            grand["unicode_tokens"]+=n_tokens if n_unicode else 0
            grand["unicode_bytes"]+=n_bytes if n_unicode else 0
            by_family[row["family"]]["rows"]+=1
            by_family[row["family"]]["student_tokens"]+=n_tokens
            by_family[row["family"]]["utf8_bytes"]+=n_bytes
        if grand["rows"]!=N or grand["utf8_bytes"]!=total_bytes or grand["unicode_rows"]!=utf8_rows:
            raise ValueError("Cross-student source membership mismatch")
        per_model[name]={
            "tokenizer_sha256":decl["sha256"],
            "student_tokens":grand["student_tokens"],
            "utf8_source_bytes":grand["utf8_bytes"],
            "bytes_per_student_token":grand["utf8_bytes"]/grand["student_tokens"],
            "student_tokens_per_1000_utf8_bytes":1000*grand["student_tokens"]/grand["utf8_bytes"],
            "unicode_rows":grand["unicode_rows"],
            "unicode_example_tokens":grand["unicode_tokens"],
            "unicode_example_bytes":grand["unicode_bytes"],
            "unicode_only_bytes_per_token":grand["unicode_bytes"]/grand["unicode_tokens"],
            "exact_roundtrip_rows":grand["rows"],
            "family_metrics":{fam:{
                "rows":m["rows"],"tokens":m["student_tokens"],"source_bytes":m["utf8_bytes"],
                "bytes_per_token":m["utf8_bytes"]/m["student_tokens"]}
                for fam,m in sorted(by_family.items())},
            "model_quality_evaluated":False
        }
        print("UTF8_CURRICULUM_STUDENT_OK",json.dumps({"name":name,
              "exact_rows":N,"bytes_per_token":round(per_model[name]["bytes_per_student_token"],4),
              "student_tokens":grand["student_tokens"]},sort_keys=True),flush=True)
    report={
        "schema":"t64-utf8-tensor64-curriculum-tokenizer-comparison-v1",
        "source_sha256":EXPECTED_PANEL,"source_kind":EXPECTED_ROLES,
        "curriculum_rows":N,"utf8_non_ascii_rows":utf8_rows,
        "source_utf8_bytes":total_bytes,
        "teacher_model_logits_used":False,"student_model_weights_trained":False,
        "source_clean_independent_quality_lockbox":False,
        "N64_physical_runtime_measured":False,
        "no_tokenizer_translation_weights_at_runtime":True,
        "per_student":per_model
    }
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("UTF8_CURRICULUM_COMPLETE",json.dumps({
       "models":len(per_model),"curriculum_rows":N,"utf8_examples":utf8_rows,
       "output_sha256":file_sha(args.output)},sort_keys=True))
if __name__=="__main__":main()
