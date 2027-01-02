"""Schedule an RSP loop so that one turn overlaps the next, and give its values registers.

The loop body is a list of Ops on named values. CP-SAT places every op at a cycle;
turns start `period` cycles apart. Issue rules are those of codesign/event_sim/rsp_pipe.py:
one vector and one scalar instruction a cycle, a vector result after 4 cycles, a scalar one
after 1, a single instruction in the delay slot and one empty cycle after a taken branch.

Modulo scheduling as in Rau, "Iterative Modulo Scheduling" (MICRO 1994), solved exactly:
period fixed, cycle = free variable, one op per unit and cycle modulo the period, values
alive at once limited by the register file. A value may not live longer than a period, so
no register needs renaming between turns.
"""
from dataclasses import dataclass, field

from ortools.sat.python import cp_model


@dataclass
class Op:
    text: str                       # {name} for a value, {@0} for a byte offset off a moving pointer
    unit: str                       # "SU" or "VU"
    reads: tuple = ()
    writes: tuple = ()
    offset: tuple = None            # (pointer, byte offset)
    advance: tuple = None           # (pointer, bytes a turn)
    after: tuple = ()               # names that only order two ops (carry), not registers
    acc: tuple = ()                 # (chain, "open", "add" or "read"): use of the accumulator


@dataclass
class Loop:
    ops: list
    period: int
    at: list
    register: dict
    length: int
    status: str
    stages: int = 2
    pairs: dict = field(default_factory=dict)

    def line(self, i):
        op = self.ops[i]
        text = op.text
        for name, number in self.register.items():
            text = text.replace("{" + name + "}", f"$v{number:02d}")
        if op.offset:
            pointer, offset = op.offset
            j, step = next((j, o.advance[1]) for j, o in enumerate(self.ops) if o.advance and o.advance[0] == pointer)
            text = text.replace("{@}", str(offset - step * (self.at[i] > self.at[j])))
        return text

    def part(self, stages, branch=None):
        """Instructions of the given stages in issue order; `branch` closes the loop."""
        rows = {}
        for i, op in enumerate(self.ops):
            if self.at[i] // self.period in stages:
                rows.setdefault(self.at[i] % self.period, []).append((op.unit == "VU", self.line(i)))
        if branch:
            rows.setdefault(self.period - 3, []).append((False, branch))
        out = []
        for cycle in sorted(rows):
            # The branch goes second in its pair so that only the last cycle is its delay slot.
            out += [text for _, text in sorted(rows[cycle], key=lambda x: (x[1] == branch, x[0]))]
        return out


def solve(ops, period, registers, seconds=300, workers=8, hint=None, log=False):
    """`registers`: numbers free for the loop's values. Cycle period-1 is the bubble, period-2 the
    delay slot (vector only), and the branch sits at period-3."""
    m = cp_model.CpModel()
    end = 2 * period
    at = [m.new_int_var(0, end - 1, f"t{i}") for i in range(len(ops))]
    slot = []
    for i, op in enumerate(ops):
        last = period - 2 if op.unit == "VU" else period - 4
        s, turn = m.new_int_var(0, last, f"s{i}"), m.new_bool_var(f"k{i}")
        m.add(at[i] == s + period * turn)
        if op.advance:
            m.add(turn == 0)
        slot.append(s)
    for unit in ("VU", "SU"):
        m.add_all_different([slot[i] for i, op in enumerate(ops) if op.unit == unit])
    for j, op in enumerate(ops):
        for name in op.after:
            i = next(i for i, other in enumerate(ops) if name in other.writes)
            m.add(at[j] > at[i])
            m.add(at[j] < at[i] + period)
    only_order = {name for op in ops for name in op.after}
    writer = {}
    for i, op in enumerate(ops):
        for name in set(op.writes) - only_order:
            writer.setdefault(name, []).append(i)
    spans, names = [], []
    for name, sources in writer.items():
        users = [j for j, op in enumerate(ops) if name in op.reads]
        for i in sources:
            for j in users:
                m.add(at[j] >= at[i] + 4)
        first, last = at[sources[0]], m.new_int_var(0, end, "last " + name)
        if len(sources) > 1:
            first = m.new_int_var(0, end, "first " + name)
            m.add_min_equality(first, [at[i] for i in sources])
        m.add_max_equality(last, [at[j] for j in users])
        size = m.new_int_var(1, period, "size " + name)
        m.add(size == last - first + 1)
        begin, turn = m.new_int_var(0, period - 1, "begin " + name), m.new_bool_var("turn " + name)
        m.add(first == begin + period * turn)
        for shift in (0, -period):
            stop = m.new_int_var(-period, 2 * period, "")
            spans.append(m.new_interval_var(begin + shift, size, stop, ""))
        names.append((name, first, last))
    m.add_cumulative(spans, [1] * len(spans), len(registers))
    for pointer in {op.offset[0] for op in ops if op.offset}:
        step = next(i for i, op in enumerate(ops) if op.advance and op.advance[0] == pointer)
        for i, op in enumerate(ops):
            if op.offset and op.offset[0] == pointer:
                m.add(at[i] <= at[step] + period)       # later would count an advance the last turn lacks
    # Uses of the accumulator: a chain opens it, adds and reads; no other chain may touch it in between.
    chains = {}
    for i, op in enumerate(ops):
        if op.acc:
            chains.setdefault(op.acc[0], []).append(i)
    held = []
    for name, members in chains.items():
        role = {i: ops[i].acc[1] for i in members}
        opener = next(i for i in members if role[i] == "open")
        reads = [i for i in members if role[i] == "read"]
        for i in members:
            if role[i] == "read":
                m.add(at[i] > at[opener])
            if role[i] == "add":
                m.add(at[i] > at[opener])
                for r in reads:
                    m.add(at[i] < at[r])
        last = m.new_int_var(0, end, "")
        m.add_max_equality(last, [at[i] for i in members])
        size = m.new_int_var(1, period, "")
        m.add(size == last - at[opener] + 1)
        for shift in (0, -period):
            held.append(m.new_interval_var(slot[opener] + shift, size, m.new_int_var(-period, 2 * period, ""), ""))
    m.add_no_overlap(held)
    length = m.new_int_var(0, end, "length")
    m.add_max_equality(length, [t + 1 for t in at])
    m.minimize(length)
    if hint:
        for t, h in zip(at, hint):
            m.add_hint(t, h)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds, s.parameters.num_workers, s.parameters.log_search_progress = seconds, workers, log
    status = s.solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("no schedule: " + s.status_name(status))
    found = {name: (s.value(a), s.value(b)) for name, a, b in names}
    return Loop(ops, period, [s.value(t) for t in at], assign(found, period, registers), s.value(length), s.status_name(status))


def assign(spans, period, registers):
    """Registers for values alive over [first, last] in every period."""
    busy = {name: {c % period for c in range(a, b + 1)} for name, (a, b) in spans.items()}
    m = cp_model.CpModel()
    place = {(n, r): m.new_bool_var(f"{n} {r}") for n in busy for r in registers}
    for n in busy:
        m.add_exactly_one(place[n, r] for r in registers)
    for c in range(period):
        alive = [n for n in busy if c in busy[n]]
        for r in registers:
            m.add_at_most_one(place[n, r] for n in alive)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds, s.parameters.num_workers = 60, 8
    if s.solve(m) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("values fit by count but not by register; give the schedule one register less")
    return {n: r for (n, r), x in place.items() if s.value(x)}
