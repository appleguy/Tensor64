import pytest

from .cpsat_pipeline import solve_pipeline
from .resource_dag import ScheduleError, Task, schedule_tasks


def test_optimization_replays_and_improves_greedy():
    tasks = [Task('short', 2, ('cpu',)), Task('long', 5, ('cpu',)),
             Task('tail', 8, ('rsp',), ('long',))]
    capacities = {'cpu': 1, 'rsp': 1}
    result = solve_pipeline(tasks, capacities)
    assert schedule_tasks(tasks, capacities).makespan_ticks == 15
    assert result.optimal and result.makespan_ticks == result.bound_ticks == 13
    assert result.replay.makespan_ticks == 13
    assert result.starts['long'] == 0
    assert result.utilization['cpu'] == pytest.approx(7 / 13)


def test_capacity_release_and_zero_duration_fence():
    tasks = [Task('a', 3, ('bus',)), Task('b', 3, ('bus',)),
             Task('fence', 0, ('bus',), ('a', 'b')),
             Task('c', 2, ('bus',), ('fence',), ready_tick=4)]
    result = solve_pipeline(tasks, {'bus': 2})
    assert result.makespan_ticks == result.replay.makespan_ticks == 6
    assert result.starts['c'] == 4


def test_reject_cycle_and_handle_empty():
    with pytest.raises(ScheduleError, match='cycle'):
        solve_pipeline([Task('a', 1, depends_on=('a',))], {})
    assert solve_pipeline([], {}).makespan_ticks == 0
