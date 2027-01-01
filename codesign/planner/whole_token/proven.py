"""One way to run CP-SAT: until proven or stopped, saving the best plan and bound so far.

    solver, status = solve(model, name)          no time limit
    solve(model, name, seconds=60)               a test or a quick look; the status then says "stopped early"

T64_SOLVE_STATE=FOLDER keeps FOLDER/name.json up to date and starts from it if the same model is solved again.
Stop a long solve with Ctrl-C or SIGINT: the best plan so far is returned, with its gap.
"""

import json
import os
import re
import threading
import time
from pathlib import Path

from ortools.sat.python import cp_model

RUNS = []          # one row for each solve of this process, for the result's own report


class Keep(cp_model.CpSolverSolutionCallback):
    def __init__(self, path, size, began):
        super().__init__()
        self.path, self.size, self.began, self.saved = path, size, began, 0.
        self.values, self.objective, self.lock = None, None, threading.Lock()

    def on_solution_callback(self):
        self.objective = self.objective_value
        self.values = list(self.response_proto.solution)
        self.write(self.best_objective_bound)

    def write(self, bound, final=False):
        if self.path is None or self.values is None or not (final or time.time() - self.saved > 5):
            return
        with self.lock:
            self.saved = time.time()
            part = self.path.with_suffix(".part")
            part.write_text(json.dumps(dict(size=self.size, objective=self.objective, bound=bound,
                                            seconds=self.saved - self.began, values=self.values)))
            part.replace(self.path)


def solve(model, name, *, seconds=None, workers=None, log=False):
    """(solver, status). Every call leaves a row in RUNS."""
    proto = model.proto
    size = [len(proto.variables), len(proto.constraints)]
    folder = os.environ.get("T64_SOLVE_STATE")
    path = Path(folder) / (re.sub(r"[^\w.-]+", "-", name) + ".json") if folder else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and (old := json.loads(path.read_text()))["size"] == size:
            model.clear_hints()
            for index, value in enumerate(old["values"]):
                model.add_hint(model.get_int_var_from_proto_index(index), value)
    solver = cp_model.CpSolver()
    if seconds is not None:
        solver.parameters.max_time_in_seconds = seconds
    if workers:
        solver.parameters.num_workers = workers
    solver.parameters.log_search_progress = log
    keep = Keep(path, size, time.time())
    status = solver.solve(model, keep)
    found = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    goal = found and model.has_objective()
    if found:
        keep.values = list(solver.response_proto.solution)
        keep.objective = solver.objective_value if goal else None
        keep.write(solver.best_objective_bound if goal else None, final=True)
    RUNS.append(dict(name=name, status=solver.status_name(status), seconds=round(solver.wall_time, 2), limit=seconds,
                     proven=status in (cp_model.OPTIMAL, cp_model.INFEASIBLE),
                     **(dict(best=solver.objective_value, bound=solver.best_objective_bound) if goal else {})))
    return solver, status


def report():
    """One line for each solve that ended without a proof, or the fact that there was none."""
    open_ = [row for row in RUNS if not row["proven"]]
    return [f'{len(RUNS)} solves, {len(RUNS) - len(open_)} proven',
            *(f'  stopped early: {row["name"]} after {row["seconds"]} s, {row["status"]}'
              + (f', best {row["best"]:.0f}, bound {row["bound"]:.0f}' if "best" in row else "") for row in open_)]
