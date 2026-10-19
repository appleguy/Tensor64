import os, subprocess, sys, time
from pathlib import Path
# usage: g3b_screen_driver.py WORKERS   (several instances cooperate through O_EXCL .lock claims; BelowNormal)
PY = r"F:\Tensor64\tools\g2_venv\Scripts\python.exe"
T = Path(r"F:\Tensor64\g2\tools"); RAW = Path(r"F:\Tensor64\g2\raw_g3b"); OUT = Path(r"F:\Tensor64\g2\screened_g3b"); LOGS = Path(r"F:\Tensor64\g2\logs")
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"dclm_edu": "dclm_edu0", "fineweb_dedup": "fineweb_dedup0", "cosmopedia": "cosmopedia0"}
WORKERS = sys.argv[1] if len(sys.argv) > 1 else "4"
def fetch_done():
    return all((LOGS / f"g3b_fetch_p{i}.log").exists() and "G3B_FETCH_DONE" in (LOGS / f"g3b_fetch_p{i}.log").read_text(errors="ignore") for i in range(4))
while True:
    did = False
    for d, nm in NAMES.items():
        for f in sorted((RAW / d).glob("*.parquet")):
            if (OUT / (f.stem + ".counts.json")).exists(): continue
            lock = OUT / (f.stem + ".lock")
            try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError: continue
            cmd = [PY, str(T / "g1_screen_v1.py"), nm, str(f), str(OUT), "--skip-sha", str(T / "empty_sha.txt"), "--workers", WORKERS]
            if d == "dclm_edu": cmd += ["--min-edu", "3"]
            print("START", f, time.ctime(), flush=True)
            r = subprocess.run(cmd, creationflags=0x4000)
            print("END", f, r.returncode, time.ctime(), flush=True); did = True
            if r.returncode != 0: lock.unlink(missing_ok=True); time.sleep(30)
    if not did:
        if fetch_done() and not list(RAW.rglob("*.part")):
            print("G3B_SCREEN_DONE", time.ctime(), flush=True); break
        time.sleep(60)
