import os, subprocess, sys, time
from pathlib import Path
# usage: g4a_screen_driver.py WORKERS ; claim-lock cooperative; normalize -> screen -> delete normalized temp
PY = r"F:\Tensor64\tools\g2_venv\Scripts\python.exe"
T = Path(r"F:\Tensor64\g2\tools"); RAW = Path(r"F:\Tensor64\g2\raw_g4a"); OUT = Path(r"F:\Tensor64\g2\screened_g4a"); NORM = Path(r"F:\Tensor64\g2\norm_g4a")
OUT.mkdir(parents=True, exist_ok=True); NORM.mkdir(parents=True, exist_ok=True)
WORKERS = sys.argv[1] if len(sys.argv) > 1 else "4"
JOBS = []
for f in sorted((RAW / "common_corpus").glob("*.parquet")): JOBS.append((f, "cc", None))
for d in ("stackexchange_filtered", "pubmed_filtered", "pre_1929_books_filtered"):
    for f in sorted((RAW / d).glob("*.json.gz")): JOBS.append((f, "cp", d))
def stem(f): return f.name.split(".")[0]
while True:
    did = False
    for f, kind, src in JOBS:
        st = stem(f)
        if (OUT / (st + ".counts.json")).exists(): continue
        lock = OUT / (st + ".lock")
        try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError: continue
        nj = NORM / (st + ".jsonl")
        if kind == "cc": cmd = [PY, str(T / "normalize_common_corpus_sources_v1.py"), "--input", str(f), "--output", str(nj)]
        else: cmd = [PY, str(T / "normalize_common_pile_sources_v1.py"), "--source", src, "--input", str(f), "--output", str(nj)]
        print("NORM", f, time.ctime(), flush=True)
        r = subprocess.run(cmd, creationflags=0x4000)
        if r.returncode == 0:
            r = subprocess.run([PY, str(T / "g1_screen_v1.py"), "normalized_g1_v1", str(nj), str(OUT), "--skip-sha", str(T / "empty_sha.txt"), "--workers", WORKERS], creationflags=0x4000)
        print("END", f, r.returncode, time.ctime(), flush=True); did = True
        nj.unlink(missing_ok=True)
        if r.returncode != 0: lock.unlink(missing_ok=True); time.sleep(30)
    if not did:
        print("G4A_SCREEN_DONE", time.ctime(), flush=True); break
