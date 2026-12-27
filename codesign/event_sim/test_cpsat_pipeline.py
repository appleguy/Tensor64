import pytest

from .cpsat_pipeline import solve_pipeline
from .resource_dag import Poll, ScheduleError, Task, schedule_tasks


@pytest.mark.parametrize("warm", [False, True])
def test_deferred_read_bound_excludes_optional_retries_but_replay_charges_them(warm):
    from .cpsat_pipeline import replay_with_effects

    tasks = [Task("signal", 6, ("sd",)),
             Poll("head", 2, ("cpu", "pi"), ("signal",), retry_ticks=3),
             Task("body", 7, ("cpu",)), Task("read", 3, ("pi",), ("head",))]
    cap = {"sd": 1, "cpu": 1, "pi": 1}
    result = solve_pipeline(tasks, cap, warm_start=warm)
    assert result.deferred_polls == ("head",)
    assert result.makespan_ticks == result.bound_ticks == 12
    assert result.starts["head"] == 7
    assert result.replay.resource_busy_ticks["pi"] == 5
    delayed = [Task("signal", 8, ("sd",)), *tasks[1:]]
    observed = replay_with_effects(result, delayed, cap)["schedule"]
    assert observed.span("head.empty.0").start == 7
    assert observed.span("head").start == 12
    assert observed.resource_busy_ticks["pi"] == 7
    assert observed.makespan_ticks == 17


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


def test_buffer_lifetime_limits_prefetch_and_candidate_search():
    from .cpsat_pipeline import BufferLease, PipelineCase, search_pipelines

    tasks = [Task('load0', 2, ('pi',)), Task('compute0', 5, ('rsp',), ('load0',)),
             Task('load1', 2, ('pi',)), Task('compute1', 5, ('rsp',), ('load1',))]
    leases = [BufferLease('load0', 'compute0', 4), BufferLease('load1', 'compute1', 4)]
    cases = [PipelineCase('single', tasks, {'pi': 1, 'rsp': 1}, leases, 4),
             PipelineCase('double', tasks, {'pi': 1, 'rsp': 1}, leases, 8)]
    ranked = search_pipelines(cases)
    assert [(case.name, result.makespan_ticks) for case, result in ranked] == [
        ('double', 12), ('single', 14)]
    assert all(result.optimal and result.replay.makespan_ticks == result.makespan_ticks
               for _, result in ranked)
    with pytest.raises(ScheduleError, match='buffer lease'):
        search_pipelines([PipelineCase('too-small', tasks, {'pi': 1, 'rsp': 1}, leases, 3)])


def test_profile_calibration_uses_independent_capture(tmp_path):
    from .life_profile_calibration import evaluate

    template = ('LIFE,PROFILE,frames=48,bands=10,macro_ticks_per_frame={},'
                'fine_ticks_per_frame=2,texture_ticks_per_frame=3,paint_flush_ticks_per_frame=4\n')
    train = tmp_path / 'train'
    heldout = tmp_path / 'heldout'
    train.write_text(template.format(1))
    heldout.write_text(template.format(3))
    result = evaluate(train, heldout)
    assert result['tick_profiled_ticks_per_frame'] == 10
    assert result['heldout_median_ticks_per_frame'] == 12
    with pytest.raises(ValueError, match='must differ'):
        evaluate(train, train)


def test_effect_replay_reports_contention_and_unpinned_issue():
    from .cpsat_pipeline import replay_with_effects

    ideal = [Task('pi', 5, ('pi',)), Task('rsp', 7, ('rsp',))]
    result = solve_pipeline(ideal, {'pi': 1, 'rsp': 1})
    # Both tasks compete for a shared memory bus in the refined Tick model.
    actual = [Task('pi', 5, ('pi', 'rdram')),
              Task('rsp', 7, ('rsp', 'rdram'))]
    report = replay_with_effects(result, actual, {'pi': 1, 'rsp': 1, 'rdram': 1})
    assert report['planned_makespan_ticks'] == 7
    assert report['tick_makespan_ticks'] == 12
    assert report['gap_to_plan_ticks'] == 5
    assert report['gap_to_bound_ticks'] == 5
    with pytest.raises(ScheduleError, match='all planned tasks'):
        replay_with_effects(result, actual[:1], {'pi': 1, 'rdram': 1})
