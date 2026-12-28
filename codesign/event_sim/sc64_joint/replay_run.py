"""Run the generated traffic plans on the native Mac through the project route."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess

from .traffic import plans


def run(build, plan, costs=None, *, follow=None, capture=None):
    plan_name = plan.name + ".plan"
    log = plan.name + ".log"
    runline = shlex.join(["./Vtb_chip", "+DIGEST=/dev/null", "+LIMIT=125000000",
                          "+RP=" + plan_name])
    if capture is not None:
        if capture not in (0,11) or not plan.name.endswith(f"_capture{capture}"):
            raise ValueError("require a separate trace log for each RAM capture")
        runline += f" +RAM_TRACE={capture}"
    if costs is not None:
        schedule = plan.name + ".cost"
        if (build / schedule).read_text() != costs:
            raise ValueError("wrong card service schedule")
        runline += " " + shlex.quote("+COST=" + schedule)
    if follow is not None:
        enabled, retained = follow
        if costs is None or enabled not in (0, 4) or retained not in range(101) or (not enabled and retained):
            raise ValueError("invalid continuation stimulus")
        runline += f" +FOLLOW={enabled} +RETAIN_PCT={retained}"
    if (build / plan_name).read_text() != plan.manifest():
        raise ValueError(f"wrong plan for {plan.name}")
    # Report the native file's completion marker even when an SMB reader
    # has not yet seen all the data. Never overwrite a previous attempt.
    cmd = (f"ulimit -c 0; set -C; "
           f"if test ! -f {log}; then {runline} >{log} 2>&1 || exit 1; fi; "
           f"awk '/^REPLAY_OK$/ {{ok++}} /^REND,/ {{done++}} "
           f"END {{exit !(done==1 && ok==1)}}' {log}")
    result = subprocess.run(["fleet-ssh", "-C", str(build), "mac.local", cmd], check=False)
    print(plan.name, "finished" if result.returncode == 0 else "check native log", flush=True)
    return result.returncode == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    cases = plans(json.loads(args.comparison.read_text()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        passed = list(pool.map(lambda n: run(args.build.resolve(), cases[n]), args.only or list(cases)))
    raise SystemExit(0 if all(passed) else 1)
