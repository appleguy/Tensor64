import os, subprocess, sys, time
from pathlib import Path
# Mac G3 screen driver: screens completed parquet shards from RAW into OUT (claim locks; utility QoS set by the launcher).
# usage: mac_screen_driver_v1.py RAW OUT WORKERS DONE_MARKER_GLOB_COUNT
RAW, OUT, WORKERS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
HERE = Path(__file__).resolve().parent; EMPTY = OUT / "empty_sha.txt"
OUT.mkdir(parents=True, exist_ok=True); EMPTY.write_text("")
NAMES = {"dclm_edu": "dclm_edu0", "fineweb_dedup": "fineweb_dedup0", "cosmopedia": "cosmopedia0", "wikipedia_en": "wikipedia_en0"}
EXPECT = int(sys.argv[4]) if len(sys.argv) > 4 else 0
while True:
    did = False
    for d, nm in NAMES.items():
        for f in sorted((RAW / d).glob("*.parquet")):
            if (OUT / (f.stem + ".counts.json")).exists(): continue
            lock = OUT / (f.stem + ".lock")
            try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError: continue
            cmd = [sys.executable, "-I", str(HERE / "g1_screen_v1.py"), nm, str(f), str(OUT), "--skip-sha", str(EMPTY), "--workers", WORKERS]
            if d == "dclm_edu": cmd += ["--min-edu", "3"]
            print("START", f.name, time.ctime(), flush=True)
            r = subprocess.run(cmd)
            print("END", f.name, r.returncode, time.ctime(), flush=True); did = True
            if r.returncode != 0: lock.unlink(missing_ok=True); time.sleep(30)
    n = len(list(OUT.glob("*.counts.json")))
    if not did:
        if EXPECT and n >= EXPECT: print("MAC_SCREEN_DONE", n, time.ctime(), flush=True); break
        time.sleep(60)
