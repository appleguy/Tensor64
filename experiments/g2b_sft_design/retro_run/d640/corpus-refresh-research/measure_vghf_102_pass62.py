from pathlib import Path
from tokenizers import Tokenizer
import csv, hashlib, json
ROOT=Path("/Volumes/NVM/AI_Agent_Runtime/tmp/vghf_full_pass62")
TOK=Path("/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json")
rows=list(csv.DictReader((ROOT/"manifest.tsv").open(),delimiter="\t"))
assert len(rows)==102 and all(r["status"]=="ok" for r in rows)
tok=Tokenizer.from_file(str(TOK));seen=set();total=0;dups=0
for f in sorted(ROOT.glob("*.txt")):
 s=f.read_text(errors="replace");total+=len(tok.encode(s,add_special_tokens=False).ids)
 h=hashlib.sha256(s.encode()).hexdigest()
 if h in seen:dups+=1
 seen.add(h)
print(json.dumps({"docs":len(rows),"chars":sum(int(r["extracted_chars"]) for r in rows),"bytes":sum(int(r["actual_pdf_bytes"]) for r in rows),"d640_tokens_pre_exact_doc_dedup":total,"exact_duplicates":dups,"d640_tokens_post_exact_doc_dedup":total,"tokenizer_sha256":hashlib.sha256(TOK.read_bytes()).hexdigest()},indent=2))
