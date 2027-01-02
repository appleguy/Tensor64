"""What each option is worth to one plan: a table from plan.json (solve_reply.py). python speedups.py plan.json [--output table.json]

Every option of every choice is listed: on, off with what it would cost or why it does not fit, and then what the solver cannot choose yet.
A difference is an estimate for this plan with its other choices as they are, not the option's best possible effect."""
import argparse
import json
from pathlib import Path


def table(found):
    rows = []
    for choice, options in found["options"].items():
        on = [row for row in options.values() if row["chosen"]]
        if len(on) != 1:
            raise ValueError(f"{choice}: {len(on)} options are chosen, not one")
        for name, row in options.items():
            known = row["ms"] is not None and on[0]["ms"] is not None
            rows.append(dict(choice=choice, option=name, state="on" if row["chosen"] else "off",
                             change_ms=round(row["ms"] - on[0]["ms"], 2) if known else None,
                             change_first_ms=round(row["first_ms"] - on[0]["first_ms"], 2) if known else None,
                             why=row.get("why") or (None if known else "the chosen plan has no estimate")))
    rows += [dict(choice=row["part"], option=None, state=row["standing"], change_ms=None, change_first_ms=None, why=row["why"])
             for row in found["coverage"] if row["standing"] not in ("chosen", "no choice")]
    return rows


def lines(rows):
    for row in rows:
        if row["option"] is None:
            yield f"{row['state']:11} {row['choice']}: {row['why']}"
        elif row["state"] == "on":
            yield f"on          {row['choice']}: {row['option']}"
        elif row["change_ms"] is None:
            yield f"off         {row['choice']}: {row['option']}: not estimated, {row['why']}"
        else:
            better = " (shorter here: search longer)" if row["change_ms"] < 0 else ""
            yield f"off         {row['choice']}: {row['option']}: {row['change_ms']:+.1f} ms, first word {row['change_first_ms']:+.1f}{better}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan"); parser.add_argument("--output")
    args = parser.parse_args()
    rows = table(json.loads(Path(args.plan).read_text()))
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=1))
    print("\n".join(lines(rows)))


if __name__ == "__main__":
    main()
