"""Replay a solved plan as events: every transfer, RSP load and cache miss asks for RDRAM itself, in the plan's order.

    replay_plan.py PLAN_DIR --memory-run BINARY [--turn 128|256] [--jobs 900] [--words 2] [--out FILE]

PLAN_DIR holds plan.json (solve_reply.py) and addresses.json (solve_model.py). Nothing is fitted to a total. Each job keeps
its own price when alone: the simulator's time for its traffic is taken out of that price, and the rest is time without the
bus. So the replay differs from the plan only where jobs meet on the bus, or wait for one another because of it. The plan's
rules for work beside transfers are not used; this is the check on them, and on what they leave out (the RSP and the
cartridge transfers also wait).

The plan fixes each lane's order, what waits for what, and who uses a buffer next; no planned time is used.
The reply runs in stretches of --jobs jobs: a job waits for the simulated ends of earlier stretches, but the traffic of
two stretches does not meet. Try another size to see how much that matters.
Known only by count: where a CPU step's misses fall (evenly), and the address of its data (a range of its own)."""
import argparse, json, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

from event_memory import console

PS = 1000                                            # a ns
LANES = {"CPU": "cpu", "RSP": "rsp", "PI": "pi", "SD": "sd"}
RSP_NS_A_BYTE = 2.85                                 # kernels/programs.py LOAD_BYTE: how `moves` was priced
RSP_LOAD, RSP_BUFFERS = 1088, 2                      # bytes of one RSP transfer; the next loads while this one is worked on
# The cartridge bus fills its one 128-byte buffer at 62.5 MB/s and stops until RDRAM has taken it. The stop beyond that is set by
# one quiet 256 KB read (51.32 MB/s, kernel probe 3). Beside an RSP that copies without a break this forecasts 45.7 to 49.2; console 45.3.
CART_BURST, CART_BUFFERS, CART_PS_A_BYTE = 128, 1, 16000 + 167_000 // 128
LANDING, HOMES, CPU_DATA = 0x100000, 0x500000, (0x700000, 0x10000)


class Board:
    def __init__(self, binary, turn, rate=None):
        self.rate = rate                             # MB/s the plan priced cartridge bytes at; the stops now decide that
        self.run = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.machine, self.turn, self.rest, self.over = console(), turn, {}, Counter()

    def ask(self, jobs):
        self.run.stdin.write(json.dumps(dict(work=dict(jobs=jobs), machine=self.machine), separators=(",", ":")) + "\n")
        self.run.stdin.flush()
        for line in self.run.stdout:
            if line.startswith("{"):
                return json.loads(line)
        raise RuntimeError("the event simulator stopped")

    def traffic(self, job, address, spare):
        """The job's traffic, with `spare` ps of its time off the bus."""
        if "carries" in job:
            return dict(agent="pi", burst_bytes=CART_BURST, staging_bursts=CART_BUFFERS, source_ps_per_byte=job["pace"],
                        transfers=[dict(address=address, bytes=job["carries"], direction="write", before_ps=spare)])
        if job.get("moves"):
            size = max(8, round(job["moves"] / RSP_NS_A_BYTE / 8) * 8)
            count = -(-size // RSP_LOAD)
            return dict(agent="rsp", burst_bytes=self.turn, buffers=RSP_BUFFERS, transfers=[
                dict(address=address + k * RSP_LOAD, bytes=min(RSP_LOAD, size - k * RSP_LOAD), direction="read",
                     work_ps=spare * (k + 1) // count - spare * k // count) for k in range(count)])
        return dict(agent="cpu", in_cache_ps=spare, lines=dict(refills=job["refills"], writebacks=min(job.get("writebacks", 0), job["refills"]),
                                                               address=CPU_DATA[0], span=CPU_DATA[1]))

    def lower(self, job, address):
        """One job for the simulator: alone it takes exactly its price, if its traffic fits in that."""
        if "carries" in job:
            job = dict(job, pace=CART_PS_A_BYTE)
            if self.rate:
                return self.traffic(job, address, max(0, job["alone"] * PS - round(job["carries"] / self.rate * 1e6)))
        if not any(job.get(key) for key in ("carries", "moves", "refills")) or not job["alone"]:
            return dict(agent="wait", ps=job["alone"] * PS)
        shape = tuple(job.get(key) for key in ("alone", "carries", "moves", "refills", "writebacks"))
        if shape not in self.rest:
            alone = lambda spare: self.ask([dict(self.traffic(job, 0, spare), id="x")])["x"]["end_ps"]
            price = job["alone"] * PS
            left = price - alone(0)
            if left > 0 and job.get("moves"):        # work hides part of the loads: find the work that gives the price
                low, left = left, price
                for _ in range(12):
                    over = alone(left) - price
                    if abs(over) <= price * 1e-4:
                        break
                    left = max(low, left - over)
            if left < 0:
                self.over["more traffic than its price holds: " + ("cartridge" if "carries" in job else "RSP" if job.get("moves") else "CPU")] += 1
            self.rest[shape] = max(0, left)
        return self.traffic(job, address, self.rest[shape])


def tenants(buffers):
    """{writer: jobs that must have ended before its buffer is free}, from addresses: the readers of those there before it."""
    spaces, free = defaultdict(list), {}
    for name, row in buffers.items():
        if "address" in row:
            spaces[row["space"]].append((row["start"], row["address"], row["address"] + row["bytes"], name, row["readers"] or [name]))
    for rows in spaces.values():
        here = []                                    # (from, to, last readers) of the newest in every place
        for _, low, high, name, readers in sorted(rows):
            meets = [row for row in here if row[0] < high and low < row[1]]
            free[name] = [job for row in meets for job in row[2]]
            here = [row for row in here if row not in meets] + [(low, high, readers)]
    return free


def replay(plan, buffers, board, size, words=None, traffic=True):
    jobs, free = plan["jobs"], tenants(buffers)
    place = {reader: row["address"] + LANDING for row in buffers.values() if "address" in row and row["space"] == "rdram" for reader in row["readers"]}
    place |= {name: row["address"] + LANDING for name, row in buffers.items() if "address" in row and row["space"] == "rdram"}
    last = plan["words_ms"][min(words or 99, len(plan["words_ms"])) - 1] * 1e6
    order = [name for name in sorted(jobs, key=lambda name: (jobs[name]["start"], jobs[name]["end"])) if jobs[name]["end"] <= last + 1]
    begun, ended, lane, waits = {}, {}, {}, Counter()
    for at in range(0, len(order), size):
        part, rows, ready = order[at:at + size], [], {}
        inside = set(part)
        for name in part:
            job = jobs[name]
            needs = () if "at" in job else (*job["after"], *free.get(name, ()))
            own = [LANES[x] for x in job["lanes"]] if job["end"] > job["start"] else []
            row = dict(board.lower(job, place.get(name, HOMES)) if traffic else dict(agent="wait", ps=(job["end"] - job["start"]) * PS),
                       id=name, lanes=own, after=[other for other in needs if other in inside])
            known = [ended[other] for other in needs if other in ended] + [lane[x] for x in own if x in lane]
            if "at" in job:
                other = job["after"][0]
                row["ps"] = job["at"] * PS
                if other in inside:
                    row["after_start"] = [other]
                else:
                    known.append(begun[other])
            ready[name] = max(known, default=0)
            rows.append(row)
        base = min(ready.values())
        for row in rows:
            row["release_ps"] = ready[row["id"]] - base
        found = board.ask(rows)
        for name, row in zip(part, rows):
            begun[name], ended[name] = base + found[name]["start_ps"], base + found[name]["end_ps"]
            for x in row["lanes"]:
                lane[x] = max(lane.get(x, 0), ended[name])
            for x in row["lanes"][:1]:
                waits[x, "plan"] += jobs[name]["end"] - jobs[name]["start"]
                waits[x, "alone"] += jobs[name]["alone"]
                waits[x, "events"] += (ended[name] - begun[name]) / PS
    ends = {name: time / PS for name, time in ended.items()}
    return ends, waits


def whole(folder, binary, turn=128, size=900, count=None, traffic=True):
    """The words, lanes and notes of a whole replay of the plan in `folder`."""
    plan, places = (json.loads((folder / name).read_text()) for name in ("plan.json", "addresses.json"))
    buffers = {name: dict(row, address=places["buffers"][name]["address"]) for name, row in plan["buffers"].items() if "address" in places["buffers"].get(name, ())}
    board = Board(binary, turn, plan.get("pi_rate"))
    ends, waits = replay(plan, buffers, board, size, count, traffic)
    marks, words = [ms * 1e6 for ms in plan["words_ms"]], []
    for mark in marks[:count]:
        words.append(max(ends[name] for name, job in plan["jobs"].items() if name in ends and job["end"] <= mark + 1) / 1e6)
    lanes = {x: {key: waits[x, key] / 1e6 for key in ("alone", "plan", "events")} for x in LANES.values()}
    cpu = [job for name, job in plan["jobs"].items() if name in ends and "CPU" in job["lanes"]]
    unknown = sum(job["alone"] for job in cpu if not job.get("refills")) / max(1, sum(job["alone"] for job in cpu))
    carried = sum(job.get("carries", 0) for name, job in plan["jobs"].items() if name in ends)
    result = dict(cartridge_MBps={key: carried / lanes["pi"][key] / 1e3 for key in ("plan", "events")} if carried else None, words_ms=words, plan_ms=plan["words_ms"][:len(words)], lanes_ms=lanes, cpu_time_without_known_traffic=unknown, notes=dict(board.over))
    return result


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("plan", type=Path); ask.add_argument("--memory-run", required=True, type=Path)
    ask.add_argument("--turn", type=int, default=128); ask.add_argument("--jobs", type=int, default=900)
    ask.add_argument("--words", type=int); ask.add_argument("--out", type=Path)
    ask.add_argument("--no-traffic", action="store_true", help="planned times as waits: must give the plan back")
    args = ask.parse_args()
    result = whole(args.plan, args.memory_run, args.turn, args.jobs, args.words, not args.no_traffic)
    words, plan, lanes, unknown = result["words_ms"], result, result["lanes_ms"], result["cpu_time_without_known_traffic"]
    for k, (got, said) in enumerate(zip(words, plan["plan_ms"])):
        print(f"word {k + 1:2}  events {got:10,.1f} ms   plan {said:10,.1f} ms   {100 * (got / said - 1):+.2f}%")
    for name, row in lanes.items():
        print(f"{name:4} work, ms   alone {row['alone']:9,.1f}   in the plan {row['plan']:9,.1f}   by events {row['events']:9,.1f}")
    if result["cartridge_MBps"]:
        print("cartridge bus, starts included: plan {plan:.2f} MB/s, by events {events:.2f}".format(**result["cartridge_MBps"]))
    print(f"CPU time whose cache traffic is not known: {100 * unknown:.0f}%", *(f"\n{text}: {count} kinds of job" for text, count in result["notes"].items()))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
