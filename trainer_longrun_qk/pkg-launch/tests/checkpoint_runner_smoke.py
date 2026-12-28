# Combine with the runner definitions before its __main__ block in a CPU Slurm job.
# Exercise the executable Slurm spool path and fd streams with invented data.
import tempfile

REAL_LATEST = latest
REAL_SSH = SSH
REAL_BLOB = blob
REAL_SOURCE = source_for
FAKE_NEW = tuple(("b" * 40 if i % 2 == 0 else "e" * 64) for i in range(6))


def latest(pins):
    return FAKE_NEW if "T1_PINS" in os.environ else pins


def blob(rev, name):
    return ["printf", "%s", name]


SSH = ["printf", "%s"]


def source_for(pins):
    return b"""
import os, sys, json, pathlib, subprocess
root = pathlib.Path(sys.argv[sys.argv.index('--root')+1])
def arg(k):
    return sys.argv[sys.argv.index(k)+1]
assert pathlib.Path(arg('--engine')).read_bytes()==b'v6_throughput.py'
assert pathlib.Path(arg('--varlen')).read_bytes()==b't1_varlen.py'
assert pathlib.Path(arg('--tokenizer')).read_bytes().startswith(b'fluxcat')
start = int(arg('--resume'))
assert arg('--until')=='8192' and arg('--source-mix')=='compass'
if start == 6144:
    assert '--recover' in sys.argv
    (root/'step-006656.pt').write_bytes(b'synthetic')
    (root/'held-006656.json').write_text(json.dumps(dict(step=6656)))
    assert subprocess.check_output([os.environ['T1_CHECK_RELEASE'], '6656'])==b'upgrade'
    sys.exit(75)
assert start==6656 and os.environ['T1_REVISION']=='b'*40 and '--recover' not in sys.argv
assert subprocess.check_output([os.environ['T1_CHECK_RELEASE'], '7168'])==b''
assert subprocess.check_output([os.environ['T1_CHECK_RELEASE'], '8192'])==b''
print("Synthetic child restored 6656, immutable terminal, split exit successful")
"""


if __name__ == "__main__":
    if len(sys.argv)==2 and sys.argv[1].isdigit():
        sys.exit(main())
    print("Capture", __file__, oct(os.stat(__file__).st_mode), "job", os.environ.get("SLURM_JOB_ID"), flush=True)
    assert os.access(__file__,os.X_OK)
    SSH, blob = REAL_SSH, REAL_BLOB
    assert validate(subprocess.check_output(
        [*SSH, "studio", "python3", "-B", f"{REPO}/{PKG}/workflow/checkpoint_release.py",
         "t1", "--current", START], timeout=18).decode().split()) == BASE
    assert b"T1_CHECK_RELEASE" in REAL_SOURCE(BASE)
    for command, expected in (
        (blob(BASE[2], "v6_throughput.py"), BASE[3]),
        (blob(BASE[4], "t1_varlen.py"), BASE[5]),
        ([*SSH, "flux", "cat", TOKEN], "1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711")
    ):
        content = subprocess.check_output(command, timeout=15)
        assert subprocess.check_output(["zhash", "-"], input=content).decode().split()[0] == expected
    print("Live resolver, trainer and all three input pins matched")
    SSH = ["printf", "%s"]
    blob = lambda rev, name: ["printf", "%s", name]
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="synthetic-upgrade-") as root:
        folder = Path(root)
        (folder/"step-006144.pt").write_bytes(b"synthetic")
        (folder/"held-006144.json").write_text(json.dumps(dict(step=6144)))
        sys.argv = [__file__, "--root", root, "--recover"]
        assert main()==0
        assert not list(folder.glob("release-*.json"))
        train = lambda *a: 11
        assert main()==11
    print("PASS synthetic checkpoint and non-handoff exit")
