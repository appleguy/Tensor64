import pytest

from codesign.tick_e2e.b7bk820 import replay_aligned_pair as a
from codesign.tick_e2e.b7bk820 import screen_aligned_steady as s
from codesign.tick_e2e.compare_pi_timeline import replay_phases


def synthetic_runs():
    for rom in "abba":
        inputs = {k: "0" * 64 for k in a.IDENTITIES}
        inputs.update(rom_sha256=rom * 64, synthetic=False)
        result = dict(physical=True, passed=True, synthetic_untrained=False, errors=[], mismatches=[],
                      done="T64BENCH,G3_SUSTAINED_DONE,tokens=128,prompt=128,kv_positions=255,"
                           "rdram_highwater_bytes=1,heap_peak_used_bytes=1,transfers=5100,synthetic=0",
                      tokens=[dict(index=i, input=i, id=i + 1, crc="1ba6c8dd",
                                   total_ticks=(750 if rom == "a" else 760) * 46875,
                                   ticks_per_sec=46875000) for i in range(128)])
        yield (result, inputs)


def test_positions_follow_decode_instead_of_prefill_offset_twice():
    rows = a.align(list(synthetic_runs()))
    assert [(p["index"], p["position"], p["kv_count"]) for p in rows] == [
        (0, 127, 128), (63, 190, 191), (127, 254, 255)]
    assert rows[1]["plain_ms"] == 750.0 and rows[1]["trace_arm_ms"] == 760.0


@pytest.mark.parametrize("alter,result", [
    (lambda r: r[1][0]["tokens"][63].update(crc="bad"), "IDs/CRCs"),
    (lambda r: r[1][0]["tokens"][63].update(ticks_per_sec=1), "clock"),
    (lambda r: r[1][0]["tokens"][63].update(index=64), "decode index"),
    (lambda r: r[1][1].update(rom_sha256="c" * 64), "ABBA arms"),
    (lambda r: r[1][1].update(bank_sha256="d" * 64), "bank_sha256"),
    (lambda r: r[1][0].update(done=r[1][0]["done"].replace("255", "318")), "runtime range"),
])
def test_alignment_refuses_unmatched_captures(alter, result):
    runs = list(synthetic_runs())
    alter(runs)
    with pytest.raises(ValueError, match=result):
        a.align(runs)


@pytest.mark.parametrize("kv", [127, 255.01, 318, float("nan"), float("inf")])
def test_physical_profile_refuses_extrapolation(kv):
    with pytest.raises(ValueError, match="KV counts"):
        replay_phases(False, kv)


def test_steady_screen_uses_the_whole_corrected_axis_excluding_startup(monkeypatch):
    monkeypatch.setattr(s, "load_runs", lambda _: (list(synthetic_runs()), {"a": "pin"}))
    calls = []

    def model(kv, profile):
        calls.append((kv, profile))
        return 770 if kv == 191 and profile == "upper" else 750

    monkeypatch.setattr(s, "existing_model", model)
    out = s.screen(None)
    assert calls == [(kv, p) for p in ("lower", "upper") for kv in range(129, 256)]
    assert out["excluded_startup_index"] == 0
    assert out["profiles"]["lower"]["all_steady"]["overruns_gt_2pct"] == 0
    assert out["profiles"]["upper"]["middle"]["overruns_gt_2pct"] == 1
    assert out["profiles"]["upper"]["middle"]["worst_index"] == 63
    assert out["profiles"]["upper"]["late"]["overruns_gt_2pct"] == 0
