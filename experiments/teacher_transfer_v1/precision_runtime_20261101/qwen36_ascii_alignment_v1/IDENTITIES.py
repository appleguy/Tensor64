import json,hashlib
from pathlib import Path
root=Path(r"F:\Tensor64-TeacherEval")
items={"Qwen36":root/"TOKENIZER_COMPARISON_ASCII_20261101/QWEN36_CHECK_V1/Official/tokenizer.json",
"Groot":root/"GROOT_NEMOTRON_COMPARE_20261101/TOKENIZERS_AND_TEMPLATES_V1/Groot_BF16/tokenizer.json",
"Qwen38":Path(r"F:\Tensor64-TeacherModels\Qwen3.8-27B-native-tokenizer-1d4bf0f2\tokenizer.json"),
"Nemotron":root/"GROOT_NEMOTRON_COMPARE_20261101/TOKENIZERS_AND_TEMPLATES_V1/Nemotron_3_5_BF16/tokenizer.json",
"Ultra":Path(r"E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json")}
for name,p in items.items():
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 j=json.loads(p.read_text(encoding="utf8"))
 m=j["model"]
 print("TOKENIZER_IDENTITY",json.dumps({"name":name,"SHA256":h,
  "bytes":p.stat().st_size,"type":m.get("type"),"merges":len(m.get("merges",[])),
  "ordinary_vocabulary":len(m.get("vocab",{})),
  "special_entries":len(j.get("added_tokens",[])),
  "same_Groot":h=="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
 }),flush=True)
