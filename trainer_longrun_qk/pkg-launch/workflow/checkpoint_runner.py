#!/srv/wNVM/t64/n1-stack/venv-train/bin/python -B
"""Submit this executable itself to Slurm. The same allocation owns all restarts."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = "/Volumes/sNVM/workspaces/Tensor64/repo"
PKG = "trainer_longrun_qk/pkg-launch"
TOKEN = ("/mnt/d/t64/hf/hub/models--EmotionMachine--PyraLM-100M/snapshots/"
         "3e718b7d2d6ea32dbd0d7d8abbca540c0864ecf7/tokenizer.json")
START = "5d539f7201aacb645345756417fe82a041747e4d"
BASE = (START, "923601ddc783a17ff6ea3d78026713643bfe6f10e2d4a42bd4e868f9d9b6e1cf",
        START, "05367a9b33d7b11d573de7694b66abc797bdb1c529664215fba9c4afa5c8000f",
        START, "d157a8fbbf6ad327117b5a06adf0ef9dd455d533b5f2fc8fc2129abbfe9d10bd")
ROOT = Path("/srv/wNVM/t64/t1-pretraining-primary-20261227")
ALERT_DIR = Path('/home/tech/psu-prom')
SSH = ["ssh", "-n", "-oBatchMode=yes", "-oConnectTimeout=5",
       "-oServerAliveInterval=10", "-oServerAliveCountMax=2"]


def validate(pins):
    if len(pins) != 6 or len(set(pins[::2])) != 1 or any(
            not re.fullmatch("[a-f0-9]{%d}" % (64 if i % 2 else 40), token)
            for i, token in enumerate(pins)):
        raise ValueError("expected one coherent T1 release")
    return tuple(pins)


def release_alert(failed):
    """Report release-check health without interrupting the current trainer."""
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdecimal():
        return
    target = ALERT_DIR / f't64-release-check-{job}.prom'
    temporary = target.with_suffix(f'.{os.getpid()}.tmp')
    try:
        if failed:
            temporary.write_text('# HELP t64_checkpoint_release_check_failed Tensor64 checkpoint release check failed.\n'
                                 '# TYPE t64_checkpoint_release_check_failed gauge\n'
                                 f't64_checkpoint_release_check_failed{{slurm_job="{job}"}} 1\n')
            temporary.chmod(0o644)
            temporary.replace(target)
        else:
            target.unlink(missing_ok=True)
    except OSError as exc:
        print(f'T1 release alert unavailable: {type(exc).__name__}', file=sys.stderr)


def latest(pins):
    validate(pins)
    try:
        data = subprocess.check_output(
            [*SSH, "studio", "python3", "-B", f"{REPO}/{PKG}/workflow/checkpoint_release.py",
             "t1", "--current", pins[0]], timeout=18)
        candidate = validate(data.decode("ascii").split())
        release_alert(False)
        if candidate[1::2] != pins[1::2] and candidate[0] != pins[0]:
            return candidate
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"T1 keeping {pins[0]} after {type(exc).__name__}", file=sys.stderr)
        release_alert(True)
    return pins


def ready(root, step):
    held = json.loads((root / f"held-{step:06d}.json").read_text())
    saved = root / f"step-{step:06d}.pt"
    if held["step"] != step or not saved.is_file() or not saved.stat().st_size:
        raise ValueError("incomplete T1 checkpoint")


def check(step):
    # This process is spawned by the trainer only after save and held publication.
    start, stop = int(os.environ["T1_FROM"]), int(os.environ["T1_TO"])
    if not start < step < stop or step % 512:
        return
    current = validate(os.environ["T1_PINS"].split())
    choice = latest(current)
    if choice == current:
        return
    marker = Path(os.environ["T1_NEXT"])
    ready(marker.parent, step)
    staging = marker.with_suffix(".writing")
    with staging.open("w") as output:
        json.dump(dict(step=step, start=start, current=current, next=choice), output)
        output.flush()
        os.fsync(output.fileno())
    staging.replace(marker)
    sys.stdout.write("upgrade")


def blob(rev, name):
    return [*SSH, "studio", "git", "-C", REPO, "show", f"{rev}:{PKG}/experiments/{name}"]


def source_for(pins):
    code = subprocess.check_output(blob(pins[0], "t1.py"), timeout=15)
    value = subprocess.check_output(["zhash", "-"], input=code, timeout=5).decode().split()[0]
    if value != pins[1]:
        raise ValueError("wrong trainer source")
    return code


def train(root, start, stop, pins, marker, recovery):
    env = dict(os.environ, PYTHONPATH="/srv/wNVM/t64/h1-20261226/fla-site",
               HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               RAYON_NUM_THREADS="6", T1_REVISION=pins[0], T1_SOURCE_SHA=pins[1],
               T1_CHECK_RELEASE=str(Path(__file__).resolve()), T1_PINS=" ".join(pins),
               T1_FROM=str(start), T1_TO=str(stop), T1_NEXT=str(marker))
    command = [sys.executable, "-B", "-", "--root", str(root), "--resume", str(start),
               "--until", str(stop), "--source-mix", "compass"]
    if recovery:
        command.append("--recover")
    source = source_for(pins)
    print(f"T1 resume {start} through {stop} release {' '.join(pins)}", flush=True)
    # Open all producers concurrently. The trainer checks their complete byte
    # streams against its pinned engine, Pyra tokenizer and attention digests.
    with ExitStack() as stack:
        readers = []
        for flag, argv in (("--engine", blob(pins[2], "v6_throughput.py")),
                           ("--tokenizer", [*SSH, "flux", "cat", TOKEN]),
                           ("--varlen", blob(pins[4], "t1_varlen.py"))):
            child = stack.enter_context(subprocess.Popen(argv, stdout=subprocess.PIPE))
            readers.append(child)
            command.extend((flag, f"/dev/fd/{child.stdout.fileno()}"))
        result = subprocess.run(command, env=env, input=source,
                                pass_fds=tuple(p.stdout.fileno() for p in readers))
    if any(p.returncode for p in readers):
        raise RuntimeError("T1 input producer failed")
    return result.returncode


def supervise(root, start, stop, pins, recover=False):
    if not 0 < start < stop:
        raise ValueError("invalid T1 interval")
    ready(root, start)
    with (root / "managed-training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = root / f"release-{os.environ.get('SLURM_JOB_ID', 'local')}-{os.getpid()}.json"
        pins = latest(pins)
        while True:
            marker.unlink(missing_ok=True)
            rc = train(root, start, stop, pins, marker, recover)
            if rc != 75:
                return rc
            # A bare 75, stale request, missing receipt or unrelated checkpoint
            # must never silently start another writer.
            request = json.loads(marker.read_text())
            step = request["step"]
            choice = validate(request["next"])
            if (request["start"] != start or tuple(request["current"]) != pins
                    or choice[0] == pins[0] or not start < step < stop or step % 512):
                raise ValueError("invalid checkpoint handoff")
            ready(root, step)
            start, pins, recover = step, choice, False


def main():
    if len(sys.argv) == 2 and sys.argv[1].isdecimal():
        check(int(sys.argv[1]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--resume", type=int, default=6144)
    parser.add_argument("--until", type=int, default=8192)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--pins", nargs=6, default=BASE)
    args = parser.parse_args()
    if not os.access(__file__, os.X_OK):
        raise RuntimeError("submit the executable as the Slurm batch script")
    return supervise(args.root, args.resume, args.until, validate(args.pins), args.recover)


if __name__ == "__main__":
    sys.exit(main())
