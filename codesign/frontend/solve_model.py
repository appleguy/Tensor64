"""One command from a model description to a planned reply: import, prices, solve, addresses, report.

    python solve_model.py MODEL.json --out DIR [--start cold|preloaded] [--prompt-positions N] [--words N] [--picks PICKS.json]
                          [--minutes M] [--link-minutes M] [--host here|x570|flux] [--workers N] [--from PLAN.json] [--no-solve]
                          [--memory-run BINARY]

DIR gets work.json (what the model needs), priced.json (the same with costs), plan.json (the solved reply), addresses.json,
with --memory-run (built from detail/) events.json, the plan replayed as events, and REPORT.md. Every price comes from planner/inputs/console.json and the kernel library. Without --picks every item a router can
choose is taken as equally likely. The command ends with 0 only if a whole plan came out.
"""
import argparse
import json
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path[:0] = [str(CODE / "planner/whole_token"), str(CODE / "simulate")]
import price_join

REMOTE = """#!/bin/bash
# planner on another host: solve.sh SOLVER-FLAGS...
set -e -o pipefail
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
H=$PWD; mkdir -p code out; tar xzf code.tgz -C code
cd code/planner/whole_token
run="nice -n 10 uv run --no-project --python 3.12 --with ortools==9.15.6755 --with numpy python -B -W ignore"
systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 -- $run solve_reply.py $H/priced.json --output $H/out/plan.json "$@" | tee $H/out/solve.txt
"""


def uniform(work, count):
    """Every item of a group in turn, when nobody recorded real choices."""
    groups = work["choices"]
    return [{g: [(n * c["take"] + k) % c["items"] for k in range(c["take"])] for g, c in groups.items()} for n in range(count)]


def solve(out, host, flags):
    """Runs solve_reply.py here or on another host; the plan lands in out/plan.json."""
    if host == "here":
        with open(out / "solve.txt", "w") as log:
            done = subprocess.run([sys.executable, "-B", str(CODE / "planner/whole_token/solve_reply.py"), str(out / "priced.json"), "--output", str(out / "plan.json"), *flags],
                                  stdout=log, stderr=subprocess.STDOUT)
        return done.returncode == 0
    stage = out / "remote"
    stage.mkdir(exist_ok=True)
    with tarfile.open(stage / "code.tgz", "w:gz") as tar:
        for part in ("planner", "kernels", "event_sim", *(x.name for x in CODE.iterdir() if x.suffix in (".py", ".json"))):
            tar.add(CODE / part, part, filter=lambda x: None if "__pycache__" in x.name else x)
    (stage / "priced.json").write_bytes((out / "priced.json").read_bytes())
    (stage / "solve.sh").write_text(REMOTE)
    if "--from" in flags:
        at = flags.index("--from") + 1
        (stage / "from.json").write_bytes(Path(flags[at]).read_bytes())
        flags = [*flags[:at], "../../../from.json", *flags[at + 1:]]
    before = set(stage.glob("run-on-out/*"))
    done = subprocess.run(["/Volumes/sNVM/Ops/tools/run-on", host, str(stage), "--exclude", "run-on-out", "--back", "out", "--", "bash", "solve.sh", *flags])
    for run in sorted(set(stage.glob("run-on-out/*")) - before):
        for name in ("plan.json", "solve.txt"):
            for found in run.rglob(name):
                found.replace(out / name)
    return done.returncode == 0 and (out / "plan.json").exists()


def report(out, priced, plan):
    work, used = priced["work"], priced["work"]["prices"]
    say = [f"# Planned reply: {work.get('model')}", "",
           f"{priced['start'].capitalize()} start, {priced['prompt_positions']} prompt positions, {priced['words']} words. Times are the planner's, not console runs.", ""]
    if plan:
        later = plan["words_ms"]
        say += ["| First word | Later word | Whole reply | No plan can beat |", "|---:|---:|---:|---:|",
                f"| {later[0]:,.0f} ms | {(later[-1] - later[0]) / max(len(later) - 1, 1):,.0f} ms | {plan['whole_ms']:,.0f} ms | {plan['floor_ms']:,.0f} ms |", "",
                f"Gap {plan['gap_ms']:,.0f} ms, {100 * plan['gap_ms'] / plan['floor_ms']:.1f}%. Proof: {plan['proof']}.", "",
                "## Choices", "", "| Choice | Option | | Change, ms |", "|---|---|---|---:|"]
        from speedups import table
        rows = table(plan)
        for row in rows:
            if row["option"] is not None:
                change = "" if row["state"] == "on" else row["why"] if row["change_ms"] is None else f"{row['change_ms']:+,.1f}"
                say.append(f"| {row['choice']} | {row['option']} | {row['state']} | {change} |")
        say += ["", "A change is what that one option does to this plan with its other choices as they are.", "", "## Not chosen by the solver", ""]
        say += [f"- {row['choice']} ({row['state']}): {row['why']}" for row in rows if row["option"] is None] or ["- nothing"]
        say += ["", "## The plan replayed as events", ""]
        if (out / "events.json").exists():
            got = json.loads((out / "events.json").read_text())
            say += ["Every transfer and cache miss asks for the memory itself, in the plan's order. The plan uses fixed prices for that.", "",
                    "| | Plan, ms | Events, ms | Change |", "|---|---:|---:|---:|"]
            say += [f"| {name} | {said:,.0f} | {ms:,.0f} | {100 * (ms / said - 1):+.2f}% |" for name, said, ms in
                    (("First word", got["plan_ms"][0], got["words_ms"][0]), ("Whole reply", got["plan_ms"][-1], got["words_ms"][-1]))]
            say += [f"| {lane.upper()} work | {row['plan']:,.0f} | {row['events']:,.0f} | {100 * (row['events'] / row['plan'] - 1):+.2f}% |" for lane, row in got["lanes_ms"].items() if row["plan"]]
            say += ["", f"CPU time whose cache traffic is not known: {100 * got['cpu_time_without_known_traffic']:.0f}%."] + [f"- {note}: {n} kinds of job" for note, n in got["notes"].items()]
        else:
            say += ["Not done: give --memory-run."]
        if (out / "addresses.json").exists():
            say += ["", "## Addresses", ""] + [f"- {line}" for line in json.loads((out / "addresses.json").read_text())["said"]]
    else:
        say += ["**No plan: the solver did not finish.** See solve.txt."]
    say += ["", "## Ways without a price, so not offered", ""] + ([f"- {name} ({count} places)" for name, count in work["missing_prices"].items()] or ["- none"])
    kinds = Counter(row["source"].split(":")[0].split(",")[0] for row in used.values())
    say += ["", f"## Prices used: {len(used)} ({', '.join(f'{n} {kind}' for kind, n in kinds.most_common())})", "", "| Price | us | From |", "|---|---:|---|"]
    say += [f"| {name} | {row['us']:,.3f} | {row['source']} |" for name, row in used.items()]
    (out / "REPORT.md").write_text("\n".join(say) + "\n")


def addresses(out, plan, seconds):
    """An address for every block: in the landing slots with the homes of weights that come to stay, and in the cartridge pages,
    counted from the start of each. Small blocks share the last landing slot. A weight with its own home is not listed."""
    import addresses as place
    said, found = [], {}
    for space, count in (("rdram", plan["plan"][0]), ("cartridge", plan["plan"][1])):
        rows = {name: row for name, row in plan["buffers"].items() if row["space"] == space}
        large = {name: row for name, row in rows.items() if row["slot"]}
        small = {name: row for name, row in rows.items() if not row["slot"] and row["readers"]}
        if not large:
            continue
        size = max(row["slot"] for row in large.values())
        count += sum(not row["readers"] and not row.get("lent") or bool(row.get("work")) for row in large.values()) - bool(small)     # Homes serve other blocks first (window.pool).
        try:
            at = place.slots(large, size, count)
            areas = sorted(at[name] for name, row in large.items() if row.get("work"))
            if areas and areas[-1] - areas[0] != (len(areas) - 1) * size:
                raise ValueError("the working areas of the prompt are not side by side")
            here = {name: dict(row, address=at[name]) for name, row in large.items()}
            if small:
                got = place.assign({"buffers": small}, {"memory": {space: dict(base=count * size, capacity=size, alignment=16)}}, seconds=seconds)
                here.update(got["buffers"])
            found.update(here)
            said.append(f"{space}: {len(large)} blocks in {count} slots of {size:,} bytes" + (f", {len(small)} small ones in one more" if small else "") + ", no clash")
        except ValueError as problem:
            said.append(f"{space}: {len(rows)} blocks, no addresses: {problem}")
    (out / "addresses.json").write_text(json.dumps(dict(said=said, buffers=found)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", choices=("cold", "preloaded"), default="cold")
    parser.add_argument("--prompt-positions", type=int, default=20); parser.add_argument("--words", type=int, default=10)
    parser.add_argument("--picks", type=Path); parser.add_argument("--machine", type=Path, default=price_join.CONSOLE)
    parser.add_argument("--minutes", type=float, default=60); parser.add_argument("--link-minutes", type=float, default=60)
    parser.add_argument("--seconds", type=float, default=30, help="most for one stretch of the order search")
    parser.add_argument("--workers", type=int); parser.add_argument("--host", default="here")
    parser.add_argument("--from", dest="begin", type=Path); parser.add_argument("--address-seconds", type=float, default=120)
    parser.add_argument("--no-solve", action="store_true"); parser.add_argument("--memory-run", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import whole
    work = whole.build(a.model)
    (a.out / "work.json").write_text(json.dumps(work, indent=1) + "\n")
    need = a.prompt_positions + a.words - 1
    picks = json.loads(a.picks.read_text()) if a.picks else uniform(work, need) if work.get("choices") else None
    if picks is not None and len(picks) < need:
        parser.error(f"{len(picks)} positions of picks, {need} needed")
    priced = price_join.envelope(work, json.loads(a.machine.read_text()), start=a.start, prompt_positions=a.prompt_positions, words=a.words, picks=picks)
    (a.out / "priced.json").write_text(json.dumps(priced))
    if a.no_solve:
        return report(a.out, priced, None) or 2
    flags = ["--minutes", str(a.minutes), "--link-minutes", str(a.link_minutes), "--seconds", str(a.seconds)]
    flags += ["--workers", str(a.workers)] if a.workers else []
    flags += ["--from", str(a.begin)] if a.begin else []
    plan = json.loads((a.out / "plan.json").read_text()) if solve(a.out, a.host, flags) else None
    if plan:
        addresses(a.out, plan, a.address_seconds)
        (a.out / "events.json").unlink(missing_ok=True)
        if a.memory_run:
            import replay_plan
            (a.out / "events.json").write_text(json.dumps(replay_plan.whole(a.out, a.memory_run), indent=1))
    report(a.out, priced, plan)
    print(a.out / "REPORT.md")
    return 0 if plan else 2


if __name__ == "__main__":
    raise SystemExit(main())
