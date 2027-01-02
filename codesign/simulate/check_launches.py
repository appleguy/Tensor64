"""RSP launches beside a cartridge read: the event simulator against the console (kernel probe 3, 20 whole-matrix launches).

    check_launches.py PROBE_DIR --memory-run BINARY

Only each launch's own idle time and bytes go in. What the busy bus adds, to the launch and to its transfers, is forecast."""
import argparse, json
from pathlib import Path
from statistics import median

from replay_plan import Board, PS

COUNT = 1e9 / 46.875e6                               # ns of a console tick


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("probe", type=Path); ask.add_argument("--memory-run", required=True, type=Path)
    args = ask.parse_args()
    board, known, seen = Board(args.memory_run, 128), {}, {}
    for job in json.loads((args.probe / "probe-jobs.json").read_text())["jobs"]:
        weights, *rest = [part["bytes"] for part in job["inputs"] + job["outputs"]]
        positions = int(job["id"].rsplit("x", 1)[1])
        known[job["id"].replace(" ", "-")] = weights * -(-positions // 3) + sum(rest)      # one load serves three positions
    for line in (args.probe / "console.tsv").read_text().splitlines()[2:]:
        job, arm, _, quiet, _, _, _, moving, *_ = line.split()
        seen[job, int(arm)] = float(quiet) * COUNT, float(moving) * COUNT
    misses = []
    print("launch                 where        launch longer, console / events     transfers longer")
    for (name, arm), (busy, moving) in seen.items():
        if not arm:
            continue
        alone, moved = seen[name, 0]
        size = known[name]
        job = dict(alone=round(alone), moves=size * 2.85)
        row = dict(board.lower(job, 0x100000), id="sp")
        pi = dict(board.traffic(dict(carries=262144, pace=16000), {1: 0x600000, 2: 0x1b0020}[arm], 0), id="pi")
        quiet, both = board.ask([row])["sp"], board.ask([row, pi])["sp"]
        share = lambda a, b: 100 * (a / b - 1)
        found = share(both["end_ps"], quiet["end_ps"])
        cost = lambda row: row["bus_wait_ps"] + row["bus_service_ps"]
        slower = share(cost(both), cost(quiet))
        misses.append(found - share(busy, alone))
        print(f"{name:22} {'other bank' if arm == 1 else 'same bank ':11} {share(busy, alone):+6.2f}% {found:+6.2f}%          {share(moving, moved):+6.1f}% {slower:+6.1f}%")
    print(f"launches: middle error {median(misses):+.2f} points, worst {max(misses, key=abs):+.2f}")


if __name__ == "__main__":
    main()
