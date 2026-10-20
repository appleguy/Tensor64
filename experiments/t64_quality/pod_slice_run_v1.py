import subprocess, sys, time
from pathlib import Path
# waits for the G2 locked-eval pass to finish, then builds the train view and exports the public-only pod slice (tokens only)
PY = r"F:\Tensor64\tools\g2_venv\Scripts\python.exe"; Q = Path(r"F:\Tensor64\g2\repo\experiments\t64_quality")
LOG = Path(r"F:\Tensor64\g2\logs\g2_locked_eval.log"); ROOT = r"F:\Tensor64\g2\out\g2_root_a"; TOK = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1"
VIEW = Path(r"F:\Tensor64\g2\out\pod_view_train"); OUT = r"F:\Tensor64\g2\out\pod_slice_v1"
while not (LOG.exists() and "LOCKED_EVAL" in LOG.read_text(errors="ignore")): time.sleep(60)
print("locked eval done", time.ctime(), flush=True)
r = subprocess.run([PY, str(Q / "document_corpus_view_v1.py"), "--root", ROOT, "--split", "train", "--family", "general", "--spec", str(Q / "view_spec_pod_train_v1.json"), "--output-dir", str(VIEW)], creationflags=0x4000)
print("view rc", r.returncode, time.ctime(), flush=True)
if r.returncode == 0:
    r = subprocess.run([PY, str(Q / "export_view_slice_v1.py"), "--root", ROOT, "--view-receipt", str(VIEW / "train_general.view_receipt.json"), "--tokenizer", TOK, "--output", OUT, "--train-tokens", "2000000000", "--val-tokens", "75000000"], creationflags=0x4000)
    print("POD_SLICE_DONE rc", r.returncode, time.ctime(), flush=True)
