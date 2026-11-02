"""Read-only 11 partial real Qwen3.8 rows and previous failed parent receipts.

Prints only aggregate probabilities, failure classes, SHA256, counts. Private
prompt hashes/token IDs, text, model outputs and raw server logs remain private.
"""
import collections,hashlib,json,math,re,statistics
from pathlib import Path
R=Path(r"E:\Tensor64\sco301\run_qwen38_full_logit_20261031T1721Z_retry02")
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
source=R/"UNCLEAN_qwen38_full_logit_rows.jsonl"
exit_path=R/"SEQUENCE_EXIT.json"
r=json.loads(exit_path.read_text(encoding="utf8"))
j=r["jobs"][0]
assert j["exitCode"]==1 and r["holder"].endswith("retry02")
assert j["expected"][str(R/"UNCLEAN_qwen38_full_logit.json")]==False
rows=[json.loads(x) for x in source.read_text(encoding="utf8").splitlines() if x.strip()]
assert 0<len(rows)<50 and len({x["row"] for x in rows})==len(rows)
stat={
 "rows":len(rows),
 "full_output_widths":dict(collections.Counter(str(x.get("returned_ids")) for x in rows)),
 "all_row_flags_valid":all(x.get("valid_full_probability_row") is True for x in rows),
 "all_projected_mass_normalized":all(abs(x.get("projected_probability_sum",0)-1)<5e-5 for x in rows),
 "all_source_mass_normalized":all(abs(x.get("source_probability_sum",0)-1)<5e-5 for x in rows),
 "residual_mean":statistics.mean(x["residual_mass"] for x in rows),
 "residual_max":max(x["residual_mass"] for x in rows),
 "top32_mass_median":statistics.median(x["projected_top32_mass"] for x in rows),
 "top32_mass_min":min(x["projected_top32_mass"] for x in rows),
 "prompt_decode_seconds_mean":statistics.mean(x["request_wall_seconds"] for x in rows),
 "qwen_prompt_tokens_median":statistics.median(x["qwen_prompt_tokens"] for x in rows),
 "raw_probability_sum_error_max":max(abs(x["raw_source_probability_sum"]-1) for x in rows),
 "source_sha256":sha(source),
 "failed_exit_sha256":sha(exit_path),
 "failed_child_exit":j["exitCode"],
 "expected_complete_artifact":False,
 "C1_or_training_authorized":False,
}
log=R/"llama-server-full-logit.log"
if log.exists():
 lines=log.read_text(encoding="utf8",errors="replace").splitlines()
 stat["server_log_lines"]=len(lines)
 stat["server_log_size_bytes"]=log.stat().st_size
 patterns={
 "cuda_oom":r"out.of.memory|CUDA.*out of memory|cudaMalloc.*fail",
 "explicit_allocation_failure":r"malloc failed|failed to allocate|allocation failed|std::bad_alloc|not enough memory",
 "server_stopping":r"server.*(stopped|stopping|shutdown|shutting down)|llama_server_context::shutdown",
 "slot_or_ctx_error":r"slot.*(failed|error)|context.*(error|failed)",
 "http_failure":r"request.*(failed|error)|send.*(failed|error)|recv.*(failed|error)",
 "fatal":r"fatal|exception|abort|terminate",
 }
 stat["server_log_categories"]={
  name:sum(bool(re.search(pattern,s,flags=re.I)) for s in lines)
  for name,pattern in patterns.items()
 }
else:stat["server_log_exists"]=False
childstderr=R/"qwen38_full_vocabulary_projection.stderr.log"
if childstderr.exists():
 strerr=childstderr.read_text(encoding="utf8",errors="replace")
 stat["client_connection_reset"]=bool(re.search(r"ConnectionResetError|WinError 10054",strerr))
 stat["client_errno22"]=bool(re.search(r"Invalid argument|OSError\(22",strerr))
print("QWEN_PARTIAL_FAILURE_AUDIT",json.dumps(stat,sort_keys=True))
