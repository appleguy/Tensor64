"""Time a playable list (whole_reply.py --traffic) with given bus and card prices.

play_list.py LIST [--token N] [--repeat K] [--pi FIXED_US RATE] [--sd FIXED_US RATE]

Uses only the list: its order, its waits and its processor times. So it checks
that the list says everything the planner used, and it prices the list for a
guest that plays it. --token plays one token alone, K times over.
"""
import argparse
from pathlib import Path


def parse(text):
    """Rows by kind, each (token, number, fields)."""
    rows, token = dict(card=[], move=[], work=[]), 0
    for line in text:
        word = line.split(None, 7)
        if not word or word[0] == "#":
            continue
        if word[0] == "token":
            token = int(word[1])
        elif word[0] in rows:
            rows[word[0]].append((token, int(word[1]), word))
        elif word[0] == "step":
            rows["work"].append((token, int(word[1]), word))
        else:
            raise ValueError(f"unknown line: {line}")
    return rows


def play(text, pi=(19.3, 50.8), sd=(257., 45.24), token=None, repeat=1):
    """Milliseconds at the end of each token, and busy milliseconds per resource."""
    source, rows, offset = parse(text), dict(card=[], move=[], work=[]), {}
    counts = {kind: sum(token is None or at == token for at, _, _ in lines) for kind, lines in source.items()}
    for turn in range(repeat):
        for kind, lines in source.items():
            for at, number, word in lines:
                if token is None or at == token:
                    rows[kind].append((turn if token is not None else at, turn, number, word))
    for kind, lines in source.items():
        offset[kind] = min((n for at, n, _ in lines if token is None or at == token), default=0)
    done = dict(card=[], move=[], work=[], buffer=[])
    free = dict(card=0., move=0.)
    busy = dict(card=0., move=0., rsp=0., cpu=0.)
    cpu = rsp = 0.
    marks = {}

    def wait(kind, field, turn):
        """Ready time of a named line, or None while it has not been placed."""
        if field == "-":
            return 0.
        index = int(field) - offset["work" if kind == "buffer" else kind]
        if index < 0:
            # A single token played again waits for the same line one turn ago.
            index += counts["work" if kind == "buffer" else kind]
            turn -= 1
        if turn < 0 or index < 0:
            return 0.
        index += turn * counts["work" if kind == "buffer" else kind]
        return done[kind][index] if index < len(done[kind]) else None

    at = dict(card=0, move=0, work=0)
    while any(at[kind] < len(rows[kind]) for kind in rows):
        moved = False
        for kind in rows:
            while at[kind] < len(rows[kind]):
                mark, turn, _, word = rows[kind][at[kind]]
                needs = ([("move", word[5]), ("work", word[6])] if kind == "card" else
                         [("card", word[5]), ("buffer", word[6]), ("work", word[7])] if kind == "move" else
                         [("move", word[6])] if word[0] == "work" else [])
                ready = [wait(k, v.strip(), turn) for k, v in needs]
                if None in ready:
                    break
                ready = max(ready, default=0.)
                if kind != "work":
                    fixed, rate = sd if kind == "card" else pi
                    size = int(word[3] if kind == "card" else word[4])
                    span = fixed + size / rate
                    free[kind] = max(free[kind], ready) + span
                    busy[kind] += span
                    done[kind].append(free[kind])
                elif word[0] == "step":
                    cpu = max(cpu, rsp) + float(word[2])
                    rsp = cpu + float(word[3])
                    busy["cpu"] += float(word[2])
                    busy["rsp"] += float(word[3])
                    done["work"].append(rsp)
                    done["buffer"].append(rsp)
                else:
                    first, plus, after = word[4].partition("+")
                    first, after, job = float(first), float(after or 0), float(word[5])
                    begin = max(ready, rsp, cpu if plus else cpu - job)
                    rsp = begin + job
                    cpu = max(rsp, begin + first) + after if plus else max(cpu, begin) + first
                    busy["cpu"] += first + after
                    busy["rsp"] += job
                    done["work"].append(max(cpu, rsp))
                    done["buffer"].append(rsp)
                if kind == "work":
                    marks[mark] = max(cpu, rsp) / 1000
                at[kind] += 1
                moved = True
        if not moved:
            raise ValueError("the list waits on itself")
    return [marks[key] for key in sorted(marks)], {key: value / 1000 for key, value in busy.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("list", type=Path)
    parser.add_argument("--token", type=int)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--pi", type=float, nargs=2, default=(19.3, 50.8))
    parser.add_argument("--sd", type=float, nargs=2, default=(257., 45.24))
    args = parser.parse_args()
    from check_list import check
    text = args.list.read_text().splitlines()
    if problems := check(text):
        raise SystemExit("not timed, the list is not safe:\n" + "\n".join(problems[:20]))
    ends, busy = play(text, args.pi, args.sd, args.token, args.repeat)
    print("tokens, ms:", " ".join(f"{b-a:.1f}" for a, b in zip([0., *ends], ends)))
    print("busy, ms:  ", " ".join(f"{name} {value:.1f}" for name, value in busy.items()))
