"""Shared host/guest bounds for the opt-in two-plane prompt reader."""
from pathlib import Path
import re

# One saved plane plus the current plane in the active runtime.
ACTIVE_TILE_CAPACITY = 2


def tile_capacity(source=None):
    if source is None:
        source = (Path(__file__).resolve().parent.parent/'tinybrain/tinybrain.c').read_text()
    matches = re.findall(r'\benum\s*\{\s*TILE\s*=\s*([0-9]+)\s*\}', source)
    if len(matches) != 1 or not 1 <= int(matches[0]) <= 128:
        raise ValueError('cannot identify the linked tinybrain TILE capacity')
    return int(matches[0])


def first_tile_rows(options, prompt_rows):
    """Return an explicit two-tile cut, or None for the ordinary reader."""
    if 'first_tile_rows' not in options:
        return None
    first = options['first_tile_rows']
    capacity = tile_capacity()
    if (options.get('active_demand') is not True or type(prompt_rows) is not int
            or type(first) is not int or not 1 <= first <= capacity
            or not 1 <= prompt_rows - first <= capacity):
        raise ValueError('first_tile_rows requires active demand and two nonempty tiles within TILE')
    return first


def planned_cut(schedule, workload_rows=None):
    """Bind the planner's cut to the input length before emitting guest code."""
    rows = schedule.get('prompt_rows')
    first = first_tile_rows(schedule, rows)
    if first is None:
        if 'prompt_rows' in schedule:
            raise ValueError('prompt_rows requires an explicit cut')
        return None
    if workload_rows is not None and rows != workload_rows:
        raise ValueError('planned prompt length differs from the workload')
    return rows, first
