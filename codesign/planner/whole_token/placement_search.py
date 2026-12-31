"""Replay-ranked large-neighborhood search for linked layouts."""
from math import isfinite
from statistics import mean


def search(seed, neighbors, replay, fit_routes, *, passes=1):
    """Restart each neighborhood around the latest improving layout.

    The caller supplies physical candidates and a checked replay. The
    neighborhood generator reads the incumbent through its callback. A rejected
    placement returns None. The search ranks feasible candidates by mean wall
    time, then mean CPU time. Holdout routes are deliberately absent.
    """
    fit_routes = tuple(fit_routes)
    if not fit_routes or passes < 1:
        raise ValueError("need fit routes and at least one pass")

    def score(layout):
        rows = []
        for route in fit_routes:
            result = replay(layout, route)
            if result is None:
                return None
            wall, cpu = result
            if not all(map(isfinite, (wall, cpu))):
                raise ValueError("nonfinite replay")
            rows.append((wall, cpu))
        return tuple(map(mean, zip(*rows, strict=True)))

    best = score(seed)
    if best is None:
        raise ValueError("seed placement failed replay")
    layout = seed
    history = []
    attempts = 0
    for _ in range(passes):
        improved = False
        for candidates in neighbors(lambda: layout):
            for trial in candidates:
                attempts += 1
                result = score(trial)
                if result is not None and result < best:
                    layout, best = trial, result
                    history.append(best)
                    improved = True
        if not improved:
            break
    return layout, best, attempts, history
