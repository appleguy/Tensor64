"""Score recorded console runs of several models with today's prices, all with the same prices and nothing fitted.

    check_console.py CHECKS.json [--beside COLUMN ...]

Each check names an imported work list, its expert picks, the plan the console program really follows, and the console's
times. --beside takes columns of planner/inputs/beside.json, to compare prices of work beside transfers ("console",
"event-forecast-128"); without it the column console.json uses.
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "planner/whole_token")]


def score(check, machine):
    import price_join, score_plan
    priced = price_join.envelope(json.loads(Path(check["work"]).read_text()), machine, start=check["start"], prompt_positions=check["positions"],
                                 words=check["words"], picks=json.loads(Path(check["picks"]).read_text()))
    found = score_plan.score(priced, check["plan"], check["program"], check.get("order", "listed"))
    return {part: found[f"{part}_ms"] for part in check["console_ms"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path)
    parser.add_argument("--beside", nargs="+", default=[None])
    args = parser.parse_args()
    from price_join import CONSOLE
    machine = json.loads(CONSOLE.read_text())
    runs = [(check, column or machine["beside"]["use"]) for check in json.loads(args.checks.read_text()) for column in args.beside]
    with ProcessPoolExecutor() as pool:
        found = list(pool.map(score, [check for check, _ in runs], [dict(machine, beside=dict(machine["beside"], use=column)) for _, column in runs]))
    for (check, column), ms in zip(runs, found):
        print(f"{check['name']:16} {column:20}" + "".join(f"  {part} {ms[part]:7.0f} ({100 * (ms[part] / real - 1):+5.1f}%)"
                                                          for part, real in check["console_ms"].items()))


if __name__ == "__main__":
    main()
