"""Small audit exercise. A single writer saves the latest training step, then a named copy, then a receipt.

Assume a crash can occur between any two writes. Training can resume from
an earlier step. No optimizer or training work is simulated by this exercise.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    latest: int
    copy: int | None = None
    receipt: int | None = None


def resume(latest, stop):
    if latest >= stop:
        raise ValueError("The trainer only accepts a later stop")
    return stop


def restart(state, stop):
    if state.receipt is not None:
        if state.copy != state.receipt or state.receipt != stop or state.latest < stop:
            raise ValueError("Invalid receipt")
        return state
    if state.copy is not None:
        if state.copy != stop or state.latest != stop:
            raise ValueError("Mismatched copy")
        return State(state.latest, state.copy, stop)
    step = resume(state.latest, stop)
    return State(step, step, step)
