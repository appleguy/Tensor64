import subprocess, sys, time
# usage: g3b_launch.py PART  (one resumable pinned fetch stream; run 4 parts in parallel)
part = sys.argv[1]
PY = r"F:\Tensor64\tools\g2_venv\Scripts\python.exe"
for i in range(60):
    r = subprocess.run([PY, r"F:\Tensor64\g2\tools\g1_fetch_v1.py", r"F:\Tensor64\g2\raw_g4a", "--list", r"F:\Tensor64\g2\tools\g4a_fetch_list_%s_v1.json" % part, "--min-free-gib", "600"])
    if r.returncode == 0:
        print("G4A_FETCH_DONE part", part, time.ctime(), flush=True); break
    print("retry", i, r.returncode, time.ctime(), flush=True); time.sleep(20)
