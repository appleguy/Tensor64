import pytest
from codesign.event_sim.observed_overlap import load_bins, load_csv, pi_scale, residual_causes

TEL = 'x G3_BUSY_CHAIN,bins_ticks=%d:%d:%d:%d y'


def test_bins_partition_the_cadence():
    hz = 46_875_000
    b = load_bins(TEL % (45 * hz * 128 // 1000, 23 * hz * 128 // 1000, 485 * hz * 128 // 1000, 230 * hz * 128 // 1000))
    assert b['pi_busy_ms'] == pytest.approx(715, abs=0.01) and b['rsp_wait_ms'] == pytest.approx(253, abs=0.01)
    assert b['neither_ms'] + b['wait_only_ms'] + b['pi_only_ms'] + b['overlap_ms'] == pytest.approx(b['cadence_ms'])


def test_csv_and_scale(tmp_path):
    p = tmp_path / 't.csv'
    p.write_text('layer,commands,scaled_groups,rsp_cmd_window_ms,pi_busy_ms,overlap_ms\n'
                 'token127_total,183,27232,424.155,NA,NA\nagg128_per_token_ms,,,253.537,715.698,230.176\n')
    c = load_csv(p)
    assert c['scaled_groups'] == 27232 and c['pi_busy_ms'] == 715.698
    assert pi_scale(715.698, 708.3) == pytest.approx(1.01044, abs=1e-5)
    with pytest.raises(ValueError):
        pi_scale(700.0, 708.3)


def test_residual_causes():
    b = {'pi_busy_ms': 715.7, 'wait_only_ms': 23.3, 'neither_ms': 45.0}
    r = residual_causes(b, 708.3, 736.3, 777.1)
    assert r['pi_occupancy_under_ms'] == pytest.approx(7.4) and r['exposed_replay_ms'] == pytest.approx(28.0)
    assert r['exposed_obs_ms'] == pytest.approx(68.3) and r['residual_ms'] == pytest.approx(40.8)


def test_group_profile_is_opt_in_and_only_adds_priced_cpu_groups():
    from codesign.tick_e2e.compare_pi_timeline import replay_phases
    base = replay_phases(False, 191.5)[1]['cadence_ms']
    low = replay_phases(False, 191.5, group_profile='lower')[1]['cadence_ms']
    up = replay_phases(False, 191.5, group_profile='upper')[1]['cadence_ms']
    assert low >= base and up >= low


def test_cpu_only_per_layer_is_span_minus_wait_and_pi():
    from codesign.event_sim.observed_overlap import cpu_only_per_layer, layer_wait_only_ms, load_layer_csv
    hz = 46_875_000
    tel = 'T64BENCH,BL,0,%d:1:1\nT64BENCH,BL,1,1:1:1' % (int(10e-3 * hz * 128) >> 8)
    w = layer_wait_only_ms(tel)
    assert w[0] == pytest.approx(10.0, abs=0.01) and 'tail' in w
    csv = {0: {'pi_busy_ms': 50.0, 'overlap_ms': 5.0, 'rsp_cmd_window_ms': 40.0}}
    assert cpu_only_per_layer({0: 80.0}, csv, w)[0] == pytest.approx(20.0, abs=0.01)
