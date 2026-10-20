from experiments.t64_quality.grade_tokenizer_cmp_v1 import floor_bpb, grade, verdict


def _bpb(vocab, nll_per_byte_nats, bytes_per_token, sha):
    fam = {}
    for name, nbytes in (("general", 1000), ("simplewiki", 500), ("facts", 500)):
        fam[name] = {"nll_nats": nll_per_byte_nats * nbytes, "target_utf8_bytes": nbytes,
                     "target_tokens": int(nbytes / bytes_per_token), "bits_per_byte": nll_per_byte_nats / 0.6931471805599453}
    g1 = {"nll_nats": nll_per_byte_nats * 800, "target_utf8_bytes": 800, "target_tokens": int(800 / bytes_per_token),
          "bits_per_byte": nll_per_byte_nats / 0.6931471805599453, "bytes_per_target_token": bytes_per_token}
    return {"tokenizer_sha256": sha, "checkpoint_sha256": sha, "tokenizer_vocab_size": vocab,
            "results": {"val_rescore": fam, "g1_val": g1}}


def _items(correct_ids):
    return {"chat": [{"id": i, "norm": [1.0, 0.0] if i in correct_ids else [0.0, 1.0], "ans": 0} for i in range(200)],
            "plain": [{"id": i, "norm": [1.0, 0.0], "ans": 0} for i in range(200)]}


def test_floor_conversion_uses_bytes_per_token():
    assert abs(floor_bpb(0.0057, 4.0) - 2 * 0.0057 / 4.0 / 0.6931471805599453) < 1e-12


def test_verdict_rule_branches():
    assert verdict(0.05, 0.05, 0.01, 0.01, [-0.02, 0.03])[0] == "ADOPT-SIGNAL"
    assert verdict(0.05, 0.05, 0.01, 0.01, [-0.05, -0.01])[0] == "INCONCLUSIVE"
    assert verdict(-0.05, 0.05, 0.01, 0.01, [-0.02, 0.03])[0] == "REJECT"
    assert verdict(0.005, 0.005, 0.01, 0.01, [-0.05, -0.01])[0] == "REJECT"
    assert verdict(0.005, 0.02, 0.01, 0.01, [-0.02, 0.02])[0] == "INCONCLUSIVE"


def test_grade_end_to_end_reports_gain_and_adopt_signal():
    ctl = {"bpb": _bpb(8192, 0.60, 4.0, "a" * 64), "mc_items": _items(set(range(100)))}
    t12 = {"bpb": _bpb(12288, 0.57, 4.4, "b" * 64), "mc_items": _items(set(range(100)))}
    report = grade("T08", {"T08": ctl, "T12": t12}, 0.0057, reps=200)
    row = report["arms"]["T12"]
    assert row["d_val"] > report["floor_bpb_val"] and row["d_g1"] > report["floor_bpb_g1"]
    assert abs(row["bytes_per_token_gain_val"] - 0.1) < 0.02
    assert report["verdicts"]["T12"][0] == "ADOPT-SIGNAL"


def test_measured_seed_pair_raises_the_floor_per_view_only_when_larger():
    ctl = {"bpb": _bpb(8192, 0.60, 4.0, "a" * 64), "mc_items": _items(set(range(100)))}
    t12 = {"bpb": _bpb(12288, 0.57, 4.4, "b" * 64), "mc_items": _items(set(range(100)))}
    base = grade("T08", {"T08": ctl, "T12": t12}, 0.0057, reps=200)
    assert base["floor_basis"] == {"val": "borrowed", "g1": "borrowed"} and base["seed_pair_spreads_bpb"] == {}
    # pair A/B differs by 0.004 nats/byte on G1 only (val identical): G1 floor must follow the pair, val stays borrowed
    a = _bpb(8192, 0.60, 4.0, "c" * 64)
    b = _bpb(8192, 0.60, 4.0, "d" * 64)
    b["results"]["g1_val"]["nll_nats"] += 0.004 * 800
    b["results"]["g1_val"]["bits_per_byte"] += 0.004 / 0.6931471805599453
    rep = grade("T08", {"T08": ctl, "T12": t12}, 0.0057, reps=200, seed_pairs={"L255": (a, b)})
    pair_g1 = 0.004 / 0.6931471805599453
    assert rep["floor_basis"] == {"val": "borrowed", "g1": "L255"}
    assert abs(rep["floor_bpb_g1"] - 2 * pair_g1) < 1e-9
    assert rep["floor_bpb_val"] == base["floor_bpb_val"]
    assert rep["seed_pair_spreads_bpb"]["L255"]["val"] == 0.0
