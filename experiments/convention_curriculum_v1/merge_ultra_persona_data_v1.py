#!/usr/bin/env python3
"""Merge separately reviewed fact-family persona pairs without changing their lineage."""
import argparse,hashlib,json
from pathlib import Path

def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,action="append",required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    inputs=[json.loads(p.read_text()) for p in a.input]
    ref=inputs[0]
    assert all(x["student_tokenizer_sha256"]==ref["student_tokenizer_sha256"] and
               x["canonical_persona_sha256"]==ref["canonical_persona_sha256"] and
               x["heldout_persona_tests"]==ref["heldout_persona_tests"] for x in inputs)
    pairs=[p for block in inputs for p in block["real_reviewed_neutral_ultra_pairs"]]
    ids=[p["ultra_candidate_id"] for p in pairs]
    assert len(pairs)==len(set(ids))
    out={**ref,
         "schema":"tensor64-ultra-persona-data-c1-merged-v1",
         "real_reviewed_neutral_ultra_pairs":pairs,"pair_count":len(pairs),
         "source_record_sha256":[sha(p.read_bytes()) for p in a.input],
         "heldout_style_probes_not_train":len(ref["heldout_persona_tests"]),
         "source_scoped_factuality_not_independently_certified":True}
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,ensure_ascii=False)+"\n")
    print(json.dumps({"pairs":len(pairs),"heldout":len(ref["heldout_persona_tests"]),
          "sha256":sha(a.out.read_bytes())}))
if __name__=="__main__":main()
