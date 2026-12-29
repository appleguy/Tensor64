"""Small invented trajectories for the Broad64 reducer."""
import unittest

from broad64_review import (CATEGORIES, REVIEWERS, alternatives, apply_round,
                            decode, pairs, read_arm, report, sheet, verify_sheet)


def completion(ids, text, end="lf", p=19):
    return dict(ids=ids, text=text, end=end, prompt_ids=[18]*p,
                terminal_id=None if end in ("context", "cap") else ids[-1])


class Broad64Test(unittest.TestCase):
    def test_lean_pairs_share_inputs_and_reuse_only_matching_replies(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, PYRA

        rows, inputs, source = {"b01": {}}, {}, Mock()
        state = dict(step=4096, seed=181218, train=list(range(32)), held="held",
                     cursor_after_4096=[1], optimizer="adam", model_sha="m", pilot_sha="p",
                     stream_revision="s", precision="bf16", steps_per_batch=128, train_length=512,
                     rows=4, micro=4, balance="layer", phrases=False, pkm=False)
        sample = dict(completion([12000, 206], "word"), id="b01")
        raw = dict(panel_sha256=PANEL, tokenizer_sha256=PYRA, context=128, precision="bf16",
                   generated=64, policy="greedy-eos-or-lf-after-content", records=[sample])
        arms = {}
        for host, arm, kind, q, kv in (("flux", "haidass", "haidass", 8, 8),
                                      ("flux", "v6", "plain", 12, 4),
                                      ("wrx80", "h12kv4", "haidass", 12, 4),
                                      ("wrx80", "h8kv4", "haidass", 8, 4)):
            name = f"lean-{host}-{arm}"
            state.update(arm=arm, config=dict(attention=kind, q_heads=q, kv_heads=kv))
            if host == "wrx80":
                state.update(host=host, seed=181219)
            source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=state)).encode()
            arms[name] = read_arm(name, source, rows, inputs)
        self.assertEqual(dict(alternatives(rows, arms, {})), {"b01": [("b01", False, "word")]})
        self.assertFalse(dict(alternatives(rows, arms, {("b01", False, "word"): "P"})))
        for bad in (dict(seed=181218), dict(phrases=True), dict(pkm=True), dict(step=2048),
                    dict(config=dict(state["config"], kv_heads=8)), dict(cursor_after_4096=[2]),
                    dict(train=list(reversed(state["train"])))):
            source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=dict(state, **bad))).encode()
            with self.assertRaisesRegex(ValueError, "Mismatched lean"):
                read_arm(name, source, rows, inputs)

    def test_lean_endpoint_and_compact_share_stream_but_not_format(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, PYRA

        rows, inputs, source = {"b01": {}}, {}, Mock()
        state = dict(step=16384, seed=181218, arm="off", train=list(range(128)), held="held",
                     cursor_after_4096=[1], cursor_after_16384=[3], optimizer="adam",
                     model_sha="m", pilot_sha="p", stream_revision="s", precision="bf16",
                     steps_per_batch=128, train_length=512, rows=4, micro=2, balance="layer",
                     phrases=False, pkm=False, config=dict(attention="haidass", q_heads=8, kv_heads=8))
        raw = dict(panel_sha256=PANEL, tokenizer_sha256=PYRA, context=128, precision="bf16",
                   generated=64, policy="greedy-eos-or-lf-after-content", checkpoint=state,
                   records=[dict(completion([12000, 206], "word"), id="b01")])
        source.read_bytes.return_value = json.dumps(raw).encode()
        name = "lean-flux-haidass-16384"
        original = read_arm(name, source, rows, inputs)
        raw.update(compact_body="q4_K", compact_tied="q6_K", body_compact_bytes=33619968,
                   tied_compact_bytes=6881280)
        source.read_bytes.return_value = json.dumps(raw).encode()
        self.assertEqual(read_arm(name+"-q4k-q6k", source, rows, inputs), original)
        for bad in (name, name+"-q4k-q4k"):
            with self.assertRaises(ValueError):
                read_arm(bad, source, rows, inputs)
        state.update(arm="h12kv4", host="flux", config=dict(attention="haidass", q_heads=12, kv_heads=4))
        source.read_bytes.return_value = json.dumps(raw).encode()
        self.assertEqual(read_arm("lean-flux-h12kv4-16384-q4k-q6k", source, rows, inputs), original)
        state["cursor_after_16384"] = [4]
        source.read_bytes.return_value = json.dumps(raw).encode()
        with self.assertRaises(ValueError):
            read_arm("lean-flux-h12kv4-16384-q4k-q6k", source, rows, inputs)
        for key in ("compact_body", "compact_tied", "body_compact_bytes", "tied_compact_bytes"):
            del raw[key]
        state.update(step=32768, train=list(range(256)), cursor_after_16384=[3])
        late = "lean-flux-h12kv4-32768"
        source.read_bytes.return_value = json.dumps(raw).encode()
        with self.assertRaises(ValueError):
            read_arm(late, source, rows, inputs)
        state["cursor_after_32768"] = [7]
        source.read_bytes.return_value = json.dumps(raw).encode()
        self.assertEqual(read_arm(late, source, rows, inputs), original)
        with self.assertRaises(ValueError):
            read_arm(late+"-cool", source, rows, inputs)
        state["cooldown"] = dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear")
        source.read_bytes.return_value = json.dumps(raw).encode()
        self.assertEqual(read_arm(late+"-cool", source, rows, inputs), original)
        with self.assertRaises(ValueError):
            read_arm(late, source, rows, inputs)
        del state["cooldown"]
        state.update(host="wrx80", seed=181219, cursor_after_32768=[8])
        source.read_bytes.return_value = json.dumps(raw).encode()
        with self.assertRaises(ValueError):
            read_arm("lean-wrx80-h12kv4-32768", source, rows, inputs)
        state["cursor_after_32768"] = [7]
        for host, seed, arm, q, kv in (("wrx80", 181219, "haidass", 8, 8),
                                       ("wrx80", 181219, "h12kv4", 12, 4),
                                       ("flux", 181218, "h12kv4", 12, 4)):
            state.update(host=host, seed=seed, arm=arm)
            state["config"].update(q_heads=q, kv_heads=kv)
            base = f"lean-{host}-{arm}-32768"
            for bits, size in ((6, 6881280), (4, 4718592)):
                raw.update(compact_body="q4_K", compact_tied=f"q{bits}_K",
                           body_compact_bytes=33619968, tied_compact_bytes=size)
                source.read_bytes.return_value = json.dumps(raw).encode()
                self.assertEqual(read_arm(f"{base}-q4k-q{bits}k", source, rows, inputs), original)
                with self.assertRaises(ValueError):
                    read_arm(base, source, rows, inputs)

    def test_reply_child_cannot_replace_native_parent(self):
        from broad64_review import check_lean, QA2, PANEL, PYRA
        name = "lean-flux-h12kv4-16384"
        state = dict(step=16384, seed=181218, arm="h12kv4", train=list(range(128)), held="held",
                     cursor_after_4096=[1], cursor_after_16384=[3], optimizer="adam",
                     model_sha="m", pilot_sha="p", stream_revision="s", precision="bf16",
                     steps_per_batch=128, train_length=512, rows=4, micro=2, balance="layer",
                     phrases=False, pkm=False, config=dict(attention="haidass", q_heads=12, kv_heads=4))
        raw = dict(panel_sha256=PANEL, tokenizer_sha256=PYRA, context=128, precision="bf16",
                   generated=64, policy="greedy-eos-or-lf-after-content", checkpoint=state)
        inputs = {}
        check_lean(name, raw, inputs)
        with self.assertRaises(ValueError):
            check_lean(name+"-qa2", raw, inputs)
        raw["adaptation"] = dict(stream=QA2, turns=8261, targets=379141, updates=1033,
                                 labels="answer-and-eos", passes=1, seed=181218)
        state.update(reply_updates=1033, parent_result="original")
        check_lean(name+"-qa2", raw, inputs)
        short = dict(raw, checkpoint=dict(state, reply_updates=325),
                     adaptation=dict(raw["adaptation"], turns=2596, targets=34204, updates=325,
                                     max_reply_including_eos=24))
        check_lean(name+"-short", short, inputs)
        late = "lean-flux-h12kv4-32768"
        cooldown = dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear")
        steady = dict(short["checkpoint"], step=32768, train=list(range(256)),
                      cursor_after_32768=[7], parent_result="late")
        cooled = dict(steady, cooldown=cooldown, parent_result="cooled")
        for kind, recipe in (("short", short["adaptation"]), ("uniform", dict(
                short["adaptation"], targets=119714, max_reply_including_eos=None,
                selection="uniform-without-replacement", population=8261, short_overlap=815,
                indices_sha256="13d963cc4e38d7406c0c1224e13d571676d81854ea36946cd7fb93df4e076d31"))):
            sample = dict(short, adaptation=recipe)
            for label, parent, wrong in (("", steady, cooled), ("-cool", cooled, steady)):
                child_name = f"{late}{label}-{kind}"
                check_lean(child_name, dict(sample, checkpoint=parent), inputs)
                with self.assertRaises(ValueError):
                    check_lean(child_name, dict(sample, checkpoint=wrong), inputs)
                with self.assertRaises(ValueError):
                    check_lean(child_name, dict(sample, checkpoint=dict(parent, parent_result="wrong")), inputs)
        with self.assertRaises(ValueError):
            check_lean(name+"-short", raw, inputs)
        with self.assertRaises(ValueError):
            check_lean(name+"-qa2", short, inputs)
        with self.assertRaises(ValueError):
            check_lean(name+"-short", dict(short, checkpoint=dict(short["checkpoint"], parent_result="other")), inputs)
        with self.assertRaises(ValueError):
            check_lean(name, raw, inputs)
        with self.assertRaises(ValueError):
            check_lean(name+"-qa2", dict(raw, adaptation=dict(raw["adaptation"], seed=3)), inputs)
        for bits, size in [(6, 6881280), (4, 4718592)]:
            child = name + f"-qa2-q4k-q{bits}k"
            compact = dict(raw, compact_body="q4_K", compact_tied=f"q{bits}_K",
                           body_compact_bytes=33619968, tied_compact_bytes=size)
            check_lean(child, compact, inputs)
            off = dict(state, arm="haidass", config=dict(state["config"], q_heads=8, kv_heads=8))
            check_lean(child.replace("h12kv4", "haidass"), dict(compact, checkpoint=off), inputs)
            short_name = child.replace("-qa2-", "-short-")
            short_compact = dict(compact, **short)
            check_lean(short_name, short_compact, inputs)
            check_lean(short_name.replace("h12kv4", "haidass"),
                       dict(short_compact, checkpoint=dict(off, reply_updates=325)), inputs)
            with self.assertRaises(ValueError):
                check_lean(short_name, compact, inputs)
            with self.assertRaises(ValueError):
                check_lean(child, short_compact, inputs)
            with self.assertRaises(ValueError):
                check_lean(child, dict(compact, checkpoint=off), inputs)
            with self.assertRaises(ValueError):
                check_lean(child, dict(compact, checkpoint=dict(state, parent_result="wrong")), inputs)
            with self.assertRaises(ValueError):
                check_lean(name+f"-q4k-q{bits}k", compact, inputs)
        late = "lean-flux-h12kv4-32768-qa2"
        with self.assertRaises(ValueError):
            check_lean(late, raw, inputs)
        state.update(step=32768, cursor_after_32768=[7], train=list(range(256)),
                     parent_result="late")
        check_lean(late, raw, inputs)
        with self.assertRaises(ValueError):
            check_lean(name+"-qa2", raw, inputs)

    def test_recurrent_pair_matches_training_stream_and_uses_pyra(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, PYRA

        source = Mock()
        rows, inputs = {"b01": {}}, {}
        state = dict(step=16384, phrases=False, config={"attention": "haidass"},
                     train=list(range(128)), seed=123)
        sample = dict(completion([37, 1], "word", "eos"), id="b01")
        for arm in ("off", "on"):
            state.update(arm=arm, pkm=arm == "on", path=arm+".pt")
            raw = dict(checkpoint=state, panel_sha256=PANEL, tokenizer_sha256=PYRA, context=128,
                       precision="bf16", generated=64, policy="greedy-eos-or-lf-after-content",
                       records=[sample])
            source.read_bytes.return_value = json.dumps(raw).encode()
            result = read_arm("haidass-16384-"+arm, source, rows, inputs)
            self.assertEqual(result["b01"]["text"], "word")
        source.read_bytes.return_value = json.dumps(dict(raw, memory_control="bypass")).encode()
        self.assertEqual(read_arm("haidass-16384-bypass", source, rows, inputs), result)
        with self.assertRaises(ValueError):
            read_arm("haidass-16384-on", source, rows, inputs)
        for bad in (dict(step=4096), dict(pkm=False), dict(seed=42), dict(train=list(reversed(range(128))))):
            source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=dict(state, **bad))).encode()
            with self.assertRaisesRegex(ValueError, "Mismatched Haidass"):
                read_arm("haidass-16384-on", source, rows, inputs)
        state.update(step=32768, train=list(range(256)), cursor_after_32768=[7],
                     cooldown=dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear"))
        for arm in ("off", "on"):
            state.update(arm=arm, pkm=arm == "on", path=arm+".pt")
            source.read_bytes.return_value = json.dumps(raw).encode()
            read_arm("haidass-32768-cool-"+arm, source, rows, inputs)
        steady = dict(state, arm="off", pkm=False)
        source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=steady)).encode()
        with self.assertRaises(ValueError):
            read_arm("haidass-32768-steady-off", source, rows, inputs)
        del steady["cooldown"]
        source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=steady)).encode()
        self.assertEqual(read_arm("haidass-32768-steady-off", source, rows, inputs), result)
        with self.assertRaises(ValueError):
            read_arm("haidass-32768-cool-off", source, rows, inputs)
        bypass = dict(raw, checkpoint=dict(steady, arm="on", pkm=True, path="on.pt"))
        source.read_bytes.return_value = json.dumps(bypass).encode()
        with self.assertRaises(ValueError):
            read_arm("haidass-32768-steady-bypass", source, rows, inputs)
        bypass["memory_control"] = "bypass"
        source.read_bytes.return_value = json.dumps(bypass).encode()
        self.assertEqual(read_arm("haidass-32768-steady-bypass", source, rows, inputs), result)
        with self.assertRaises(ValueError):
            read_arm("haidass-32768-cool-bypass", source, rows, inputs)
        bypass["checkpoint"]["seed"] += 1
        source.read_bytes.return_value = json.dumps(bypass).encode()
        with self.assertRaises(ValueError):
            read_arm("haidass-32768-steady-bypass", source, rows, inputs)
        for bad in (dict(pkm_until=16384), dict(cursor_after_32768=[8]), dict(train=list(reversed(range(256))))):
            source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=dict(steady, **bad))).encode()
            with self.assertRaises(ValueError):
                read_arm("haidass-32768-steady-off", source, rows, inputs)
        early = dict(state, arm="off", pkm=False, pkm_until=16384)
        source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=early)).encode()
        self.assertEqual(read_arm("haidass-32768-cool-early", source, rows, inputs), result)
        with self.assertRaises(ValueError):
            read_arm("haidass-32768-cool-off", source, rows, inputs)
        quarter = dict(early, pkm_until=24576,
                       pkm_parent_zhash="f0832f902220eb21433d7c384e6a80009b24709f5e22bc74eb9f1ea758c6414b")
        name = "haidass-32768-cool-three-quarter"
        source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=quarter)).encode()
        self.assertEqual(read_arm(name, source, rows, inputs), result)
        with self.assertRaises(ValueError):
            read_arm("haidass-32768-cool-early", source, rows, inputs)
        for bad in (dict(pkm_until=16384), dict(pkm_parent_zhash=None), dict(train=list(reversed(range(256))))):
            source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=dict(quarter, **bad))).encode()
            with self.assertRaises(ValueError):
                read_arm(name, source, rows, inputs)
        for cutoff in (None, 32768):
            source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=dict(early, pkm_until=cutoff))).encode()
            with self.assertRaises(ValueError):
                read_arm("haidass-32768-cool-early", source, rows, inputs)
        for bad in (dict(cooldown=None), dict(step=16384), dict(cursor_after_32768=[8])):
            source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=dict(state, **bad))).encode()
            with self.assertRaises(ValueError):
                read_arm("haidass-32768-cool-on", source, rows, inputs)
        paired = {}
        original = dict(state, seed=181218)
        source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=original)).encode()
        read_arm("haidass-32768-cool-on", source, rows, paired)
        replica = dict(original, seed=181220)
        replica_raw = dict(raw, checkpoint=replica, memory_control="bypass")
        source.read_bytes.return_value = json.dumps(replica_raw).encode()
        name = "haidass-32768-cool-bypass-replica"
        self.assertEqual(read_arm(name, source, rows, paired), result)
        with self.assertRaises(ValueError):
            read_arm("haidass-32768-cool-bypass", source, rows, paired)
        for bad in (dict(seed=181218), dict(train=list(reversed(range(256)))), dict(cooldown=None)):
            source.read_bytes.return_value = json.dumps(dict(replica_raw, checkpoint=dict(replica, **bad))).encode()
            with self.assertRaises(ValueError):
                read_arm(name, source, rows, paired)

    def test_v6_host_readers_retain_same_prompts(self):
        from unittest.mock import patch

        rows, inputs = {"b01": {"prompt": "request"}}, {}
        item = dict(prompt=2, input_ids=[18, 19], generated=3, reasoning=0, stop=True, text="A pad")
        with patch("broad64_review.affine", return_value={"b01": item}):
            ref = read_arm("v6", None, rows, inputs)
            self.assertEqual(read_arm("v6-native", None, rows, inputs), ref)
            self.assertEqual(read_arm("v6-value", None, rows, inputs), ref)
            self.assertEqual(read_arm("v6-a12", None, rows, inputs), ref)
            item["input_ids"] = [18, 20]
            with self.assertRaisesRegex(ValueError, "V6 reader"):
                read_arm("v6-packet", None, rows, inputs)

    def test_base_charges_first_blank_and_merged_stop(self):
        ids = [201, 12, 917]
        native = decode("s5", completion(ids, "\nword."))
        public = decode("base", completion(ids, "\nword.\n", "lf_after_content"))
        self.assertEqual(native, public)
        self.assertEqual((native["text"], native["first_lf"], native["generated"]), ("word.", 1, 3))
        self.assertEqual(decode("base", completion([2], "<eos>", "eos_or_eot"))["text"], "")
        for ids, content in [([201], " "), ([201, 12, 201], "yes\nno"),
                             ([0, 201], "<pad>"), ([2, 201], "x")]:
            with self.assertRaises(ValueError):
                decode("s5", completion(ids, content))

    def test_t1_pyra_keeps_leading_blank_and_distinguishes_same_step(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, PYRA, PYRA_BREAKS

        name = "t1-layer-compass-1024"
        sample = dict(completion([682, 16383, 3511], "\n\nword"), first_lf=1, id="b01")
        raw = dict(checkpoint=dict(router="layer", step=1024, source_mix="compass",
                                   study="t1.pretraining.compass"),
                   panel_sha256=PANEL, tokenizer_sha256=PYRA, context=128, precision="bf16",
                   generated=64, policy="greedy-eos-or-lf-after-content", records=[sample])
        source = Mock()
        source.read_bytes.return_value = json.dumps(raw).encode()
        inputs, rows = {}, {"b01": {"prompt": "request"}}
        result = read_arm(name, source, rows, inputs)["b01"]
        self.assertEqual((result["text"], result["generated"], result["first_lf"]), ("word", 3, 1))
        for alternate in ("t1-pooled-compass-1024", "t1-layer-wiki16-1024", "t1-layer-compass-2048"):
            with self.assertRaisesRegex(ValueError, "Wrong T1"):
                read_arm(alternate, source, rows, inputs)
        for token in PYRA_BREAKS:
            self.assertEqual(decode(name, completion([201, 2, token], "reply"))["first_lf"], 3)
        self.assertEqual(decode(name, completion([1], "", "eos"))["text"], "")
        for tokens in ([1, 206], [16384, 206], [12, 201]):
            with self.assertRaises(ValueError):
                decode(name, completion(tokens, "reply"))

    def test_t1_mix_preserves_study_and_parent_identity(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, PYRA

        rows = {"b01": {"prompt": "request"}}
        source = Mock()
        inputs = {}
        for arm, step, mix, study in (("steady", 10240, "compass", "t1.compass.steady"),
                                      ("control", 12288, "compass", "t1.mix.control"),
                                      ("wiki8", 12288, "wiki8", "t1.mix.wiki8"),
                                      ("span2048", 12800, "compass", "t1.mix.span2048"),
                                      ("span2048", 13312, "compass", "t1.mix.span2048"),
                                      ("span2048", 13824, "compass", "t1.mix.span2048"),
                                      ("span2048", 14336, "compass", "t1.mix.span2048"),
                                      ("span2048", 14848, "compass", "t1.mix.span2048"),
                                      ("taper2048", 13824, "compass", "t1.mix.taper2048"),
                                      ("span128", 12800, "compass", "t1.mix.span128"),
                                      ("dose8", 12800, "wiki8", "t1.mix.dose8"),
                                      ("dose16", 12800, "wiki8+8", "t1.mix.dose16")):
            name = f"t1-{arm}-{step}"
            state = dict(router="layer", step=step, source_mix=mix, study=study)
            raw = dict(checkpoint=state, panel_sha256=PANEL, tokenizer_sha256=PYRA,
                       context=128, precision="bf16", generated=64, policy="greedy-eos-or-lf-after-content",
                       records=[dict(completion([201, 2, 206], "reply"), first_lf=3, id="b01")])
            source.read_bytes.return_value = json.dumps(raw).encode()
            self.assertEqual(read_arm(name, source, rows, inputs)["b01"]["text"], "reply")
            for wrong in (dict(step=step-512), dict(study="t1.pretraining.compass"),
                          dict(router="pooled"), dict(source_mix="wiki16")):
                source.read_bytes.return_value = json.dumps(dict(raw, checkpoint=dict(state, **wrong))).encode()
                with self.assertRaisesRegex(ValueError, "Wrong T1"):
                    read_arm(name, source, rows, inputs)
            source.read_bytes.return_value = json.dumps(dict(raw, adaptation={"arm": "short"})).encode()
            with self.assertRaisesRegex(ValueError, "Wrong T1"):
                read_arm(name, source, rows, inputs)

    def test_guidance_is_never_the_plain_t1_arm(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, PYRA
        from broad64_t1_guidance import BLANK, CONTROL, EVALUATOR

        source = Mock()
        for step, digest in CONTROL.items():
            name = f"t1-layer-compass-{step}"
            raw = dict(checkpoint=dict(router="layer", step=step, source_mix="compass",
                                       study="t1.pretraining.compass"),
                       panel_sha256=PANEL, tokenizer_sha256=PYRA, context=128, precision="bf16",
                       generated=64, policy="greedy-eos-or-lf-after-content",
                       records=[dict(completion([18, 206], "reply"), id="b01")],
                       diagnostic="t1.question.guidance", scale=1.5, blank=BLANK, guidance={},
                       control_sha256=digest, evaluator_sha256=EVALUATOR)
            source.read_bytes.return_value = json.dumps(raw).encode()
            rows = {"b01": {}}
            self.assertEqual(read_arm(name+"-guided", source, rows, {})["b01"]["text"], "reply")
            with self.assertRaisesRegex(ValueError, "Wrong T1"):
                read_arm(name, source, rows, {})
            for change in (dict(scale=1.0), dict(control_sha256="other"), dict(blank="")):
                source.read_bytes.return_value = json.dumps(dict(raw, **change)).encode()
                with self.assertRaisesRegex(ValueError, "Wrong T1"):
                    read_arm(name+"-guided", source, rows, {})

    def test_compact_arms_preserve_t1_control_and_tied_precision(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, PYRA

        base = "t1-layer-compass-4096"
        q6, q4 = base+"-q4k-q6k", base+"-q4k-q4k"
        row = dict(completion([11, 206], "x"), first_lf=2, id="b01")
        raw = dict(checkpoint=dict(router="layer", step=4096, source_mix="compass",
                                   study="t1.pretraining.compass"),
                   panel_sha256=PANEL, tokenizer_sha256=PYRA, context=128, precision="bf16",
                   generated=64, policy="greedy-eos-or-lf-after-content", records=[row])
        inputs, source = {}, Mock()

        def read(name, **extra):
            source.read_bytes.return_value = json.dumps(dict(raw, **extra)).encode()
            return read_arm(name, source, {"b01": {}}, inputs)

        original = read(base)
        for key, tied in [(q6, "q6_K"), (q4, "q4_K")]:
            self.assertEqual(read(key, compact_tied=tied), original)
            for wrong in (base, q4 if key == q6 else q6):
                with self.assertRaisesRegex(ValueError, "Wrong T1"):
                    read(wrong, compact_tied=tied)
            with self.assertRaisesRegex(ValueError, "Wrong T1"):
                read(key)
        with self.assertRaisesRegex(ValueError, "Wrong T1"):
            read(q4, compact_tied="q5_K")
        row["prompt_ids"] = [99, 100]
        with self.assertRaisesRegex(ValueError, "Mismatched input"):
            read(q4, compact_tied="q4_K")
        raw["checkpoint"]["step"] = 6144
        with self.assertRaisesRegex(ValueError, "Wrong T1"):
            read(q4, compact_tied="q4_K")
        row["prompt_ids"] = completion([11, 206], "x")["prompt_ids"]
        for step in (6144, 8192):
            raw["checkpoint"]["step"] = step
            for label, tied in ((q4, "q4_K"), (q6, "q6_K")):
                self.assertEqual(read(label.replace("4096", str(step)), compact_tied=tied), original)

    def test_compass_keeps_klm_control_numbers_as_text(self):
        row = decode("compass-parent", completion([2, 201, 917, 649], "blue"))
        self.assertEqual((row["generated"], row["first_lf"], row["reason"]), (4, 4, "lf"))
        row = decode("compass-a", completion([1319, 0], "\n ", "eos"))
        self.assertEqual((row["text"], row["generated"]), ("", 2))
        with self.assertRaises(ValueError):
            decode("compass-a", completion([2048, 0], "", "eos"))

    def test_chat_keeps_lines_and_charges_header(self):
        out = decode("haidass", completion([27179, 1938, 26, 9, 10, 36801],
                    "Final answer: x\ny<|im_end|>", "eos_or_eot", 122))
        self.assertEqual((out["reason"], out["header"], out["generated"], out["text"]),
                         ("eos", 3, 6, "x\ny"))
        with self.assertRaises(ValueError):
            decode("smol", completion([201], "something"))
        for p in (126, 128):
            with self.assertRaises(ValueError):
                decode("smol", completion([77], "z", "context", p))

    def test_haidass_precision_pair_shares_the_complete_template(self):
        import json
        from unittest.mock import Mock, patch

        source, inputs = Mock(), {}
        req = {"b01": {"prompt": "request"}}
        sample = dict(completion([27179, 1938, 26, 22, 36801], "Final answer: x<|im_end|>",
                                 "eos_or_eot"), prompt_hash="test", id="b01")
        with patch("broad64_review.subprocess.check_output", return_value=b"test -"):
            source.read_bytes.return_value = json.dumps([sample]).encode()
            ref = read_arm("haidass", source, req, inputs)
            self.assertEqual(read_arm("haidass-float", source, req, inputs), ref)
            self.assertEqual(ref["b01"]["text"], "x")
            sample["prompt_ids"][0] += 1
            source.read_bytes.return_value = json.dumps([sample]).encode()
            with self.assertRaisesRegex(ValueError, "Mismatched input IDs"):
                read_arm("haidass-float", source, req, inputs)

    def test_haidass_qa_charges_merged_lines_and_the_full_vocabulary(self):
        for name in ("haidass-base-qa", "haidass-instruct-qa"):
            merged = dict(completion([460, 8942, 732], "\n\nx.\n\n", "lf_after_content"), first_lf=1)
            row = decode(name, merged)
            self.assertEqual((row["reason"], row["first_lf"], row["text"], row["generated"]),
                             ("lf", 1, "x.", 3))
            for token, end in ((0, "<|endoftext|>"), (36801, "<|im_end|>")):
                out = decode(name, completion([27179, 1938, 26, 8573, token],
                                              "Final answer: x" + end, "eos_or_eot"))
                self.assertEqual((out["header"], out["text"], out["generated"]), (3, "x", 5))
            for change in ({"first_lf": 4}, {"text": "\n\n"}, {"text": "x\ny\n"},
                           {"text": "\nx"}, {"ids": [0, 732]}, {"ids": [36864, 732]}):
                with self.assertRaises(ValueError):
                    decode(name, {**merged, **change})

    def test_haidass_qa_pins_only_the_two_completion_prefixes_together(self):
        import json
        from unittest.mock import Mock, patch

        source, inputs = Mock(), {}
        req = {"b01": {"prompt": "request"}}
        sample = dict(completion([0], "<|endoftext|>", "eos_or_eot"), prompt_hash="test", id="b01")
        with patch("broad64_review.subprocess.check_output", return_value=b"test -"):
            source.read_bytes.return_value = json.dumps([sample]).encode()
            ref = read_arm("haidass-base-qa", source, req, inputs)
            self.assertEqual(read_arm("haidass-instruct-qa", source, req, inputs), ref)
            sample["prompt_ids"][0] += 1
            source.read_bytes.return_value = json.dumps([sample]).encode()
            read_arm("haidass-float", source, req, inputs)
            with self.assertRaisesRegex(ValueError, "Mismatched input IDs"):
                read_arm("haidass-instruct-qa", source, req, inputs)

    def test_same_visible_text_different_stop(self):
        rows = {"b01": {}}
        stop = decode("s5", completion([9, 201], "x"))
        cap = decode("smol", completion([9], "x", "context", 127))
        d = {}
        arms = {"s5": {"b01": stop}}
        apply_round(rows, arms, d, {"b01": "F"})
        arms["v6"] = arms["s5"]
        self.assertEqual(list(alternatives(rows, arms, d)), [])
        arms["smol"] = {"b01": cap}
        with self.assertRaises(ValueError):
            apply_round(rows, arms, d, {"b01": "F"})
        apply_round(rows, arms, d, {"b01": "P"})
        self.assertEqual(len(d), 2)

    def test_frozen_sheet_prevents_remapping(self):
        rows = {"b01": dict(category="knowledge", prompt="q", full="x", partial="y")}
        arms = {a: {"b01": decode(a, completion([12, 201], a))} for a in ("s1", "s5")}
        original = sheet(rows, alternatives(rows, arms, {})).encode()
        verify_sheet(rows, arms, {}, original)
        with self.assertRaises(ValueError):
            verify_sheet(rows, dict(reversed(arms.items())), {}, original)
        with self.assertRaises(ValueError):
            decode("smol", completion([9, 2], "<think>example</think>x<|im_end|>", "eos_or_eot"))

    def test_bare_and_question_prefixes_never_share_a_pair(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, TOKENIZER

        req = {"b01": {"prompt": "request"}}
        sample = dict(completion([9, 201], "x"), id="b01")
        source = Mock()
        data = dict(panel_sha256=PANEL, tokenizer_sha256=TOKENIZER, step=8192, generated=64,
                    context=128, precision="bf16", policy="greedy-eos-or-lf-after-content", records=[sample])
        source.read_bytes.return_value = json.dumps(data).encode()
        inputs = {}
        read_arm("s5", source, req, inputs)
        with self.assertRaises(ValueError):
            read_arm("s5-bare", source, req, inputs)
        data["interface"] = "base_request_lf"
        sample["prompt_ids"] = [3, 917]
        source.read_bytes.return_value = json.dumps(data).encode()
        read_arm("s5-bare", source, req, inputs)
        self.assertEqual(len(inputs), 2)
        sample["prompt_ids"] = [4, 917]
        source.read_bytes.return_value = json.dumps(data).encode()
        with self.assertRaises(ValueError):
            read_arm("s5-bare", source, req, inputs)

    def test_answer_pass_uses_child_step_and_exact_parent(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, TOKENIZER, SHORT_TURNS, S5_EXPORT

        req = {"b01": {"prompt": "request"}}
        sample = dict(completion([9, 201], "x"), id="b01")
        data = dict(panel_sha256=PANEL, tokenizer_sha256=TOKENIZER, step=16, generated=64,
                    context=128, precision="bf16", policy="greedy-eos-or-lf-after-content",
                    mode="treatment", study="s5.english.short128", manifest_sha256=SHORT_TURNS,
                    parent_export_sha256=S5_EXPORT, parent_step=8192, records=[sample])
        source = Mock()
        source.read_bytes.return_value = json.dumps(data).encode()
        self.assertEqual(read_arm("s5-short128", source, req, {})["b01"]["text"], "x")
        with self.assertRaises(ValueError):
            read_arm("s5", source, req, {})
        for k, v in (("step", 8192), ("parent_step", 16), ("manifest_sha256", "wrong"),
                     ("parent_export_sha256", "different"), ("mode", "preflight")):
            source.read_bytes.return_value = json.dumps({**data, k: v}).encode()
            with self.assertRaises(ValueError):
                read_arm("s5-short128", source, req, {})

    def test_s1_duration_uses_the_12288_export_and_the_same_requests(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, TOKENIZER, S1_CONTINUATION

        req = {"b01": {"prompt": "request"}}
        sample = dict(completion([9, 201], "x"), id="b01")
        data = dict(panel_sha256=PANEL, tokenizer_sha256=TOKENIZER, step=12288, generated=64,
                    context=128, precision="bf16", policy="greedy-eos-or-lf-after-content",
                    export_sha256=S1_CONTINUATION, records=[sample])
        source = Mock()
        source.read_bytes.return_value = json.dumps(data).encode()
        inputs = {("klm", False, "b01"): sample["prompt_ids"]}
        self.assertEqual(read_arm("s1-12288", source, req, inputs)["b01"]["text"], "x")
        with self.assertRaises(ValueError):
            read_arm("s1", source, req, inputs)
        for key, value in (("step", 8192), ("export_sha256", "other"),
                           ("records", [dict(sample, prompt_ids=[8, 9])])):
            source.read_bytes.return_value = json.dumps({**data, key: value}).encode()
            with self.assertRaises(ValueError):
                read_arm("s1-12288", source, req, inputs)

    def test_memory_uses_compass_and_cannot_be_relabelled_s1(self):
        import json
        from unittest.mock import Mock
        from broad64_review import PANEL, COMPASS_TOKENIZER, MEMORY_EXPORT

        req = {"b01": {"prompt": "request"}}
        sample = dict(completion([2, 201, 649], "x"), id="b01")
        data = dict(panel_sha256=PANEL, tokenizer_sha256=COMPASS_TOKENIZER, generated=64,
                    context=128, precision="bf16", policy="greedy-eos-or-lf-after-content",
                    records=[sample])
        source = Mock()
        inputs = {("compass", False, "b01"): sample["prompt_ids"]}
        mid = dict(data, memory_arm="pkm-507-mid", step=245760, memory_reads=3, recovery_sha256="a"*64)
        source.read_bytes.return_value = json.dumps(mid).encode()
        self.assertEqual(read_arm("pkm-507-mid", source, req, inputs)["b01"]["generated"], 3)
        for change in (dict(recovery_sha256=""), dict(export_sha256="a"*64), dict(step=262144)):
            source.read_bytes.return_value = json.dumps({**mid, **change}).encode()
            with self.assertRaises(ValueError):
                read_arm("pkm-507-mid", source, req, inputs)
        for key, n, reads in (("pkm-507", 229376, 3), ("pkm-p1c", 32768, 2),
                              ("pkm-507-264192", 264192, 3), ("pkm-507-266240", 266240, 3),
                              ("pkm-507-values-264192", 264192, 3), ("pkm-507-values-266240", 266240, 3),
                              ("pkm-507-next", 262144, 3), ("pkm-507-294912", 294912, 3)):
            env = dict(data, memory_arm=key, step=n, memory_reads=reads,
                       export_sha256=MEMORY_EXPORT.get(key, "a"*64))
            source.read_bytes.return_value = json.dumps(env).encode()
            self.assertEqual(read_arm(key, source, req, inputs)["b01"]["generated"], 3)
            with self.assertRaises(ValueError):
                read_arm("compass-parent", source, req, inputs)
            for change in (dict(memory_reads=1), dict(export_sha256="other"), dict(step=n+1),
                           dict(recovery_sha256="a"*64), dict(step=245760),
                           dict(records=[dict(sample, prompt_ids=[4, 3])])):
                source.read_bytes.return_value = json.dumps({**env, **change}).encode()
                with self.assertRaises(ValueError):
                    read_arm(key, source, req, inputs)

    def test_paired_contrasts_have_their_own_control(self):
        rows = {f"b{i+1:02}": dict(category=c) for i, c in enumerate(CATEGORIES*8)}
        yes = decode("s5", completion([9, 201], "x"))
        empty = decode("s5", completion([2], "", "eos"))
        names = ("s5", "base", "base-bare", "compass-parent", "compass-a", "compass-education",
                 "s1", "s1-12288", "haidass-base-qa", "haidass-instruct-qa",
                 "v6", "v6-native", "v6-packet", "v6-body", "v6-value", "v6-a12")
        arms = {name: {k: yes if k == f"b{i:02}" else empty for k in rows}
                for i, name in enumerate(names, 1)}
        votes = {w: {(k, False, "x"): "F" for k in list(rows)[:len(names)]} for w in REVIEWERS}
        models = report(rows, arms, votes, "s5")["models"]
        self.assertEqual(models["v6-a12"]["reference"], "v6-body")
        self.assertEqual(models["v6-a12"]["reviewers"]["data"]["losses"], ["b14"])
        for i in (2, 4, 5, 7, 9, 11, 12, 13, 14):
            model = models[names[i]]
            self.assertEqual(model["reference"], names[i-1])
            for v in model["reviewers"].values():
                self.assertEqual(v["gains"], [f"b{i+1:02}"])
                self.assertEqual(v["losses"], [f"b{i:02}"])
        del arms["compass-a"]
        with self.assertRaisesRegex(ValueError, "compass-a"):
            report(rows, arms, votes, "s5")

    def test_all_categories_empty_misses_and_independent_gains(self):
        rows = {f"b{i+1:02}": dict(category=c) for i, c in enumerate(CATEGORIES*8)}
        answer = decode("s5", completion([9, 201], "x"))
        empty = decode("s5", completion([2], "", "eos"))
        arms = {"s5": {k: answer if k != "b01" else empty for k in rows},
                "s1": {k: empty if k == "b02" else answer for k in rows}}
        votes = {w: {} for w in REVIEWERS}
        for w in REVIEWERS:
            apply_round(rows, arms, votes[w], {k: "P" if k == "b01" and w == "data" else "F" for k in rows})
        out = report(rows, arms, votes, "s5")["models"]["s1"]
        self.assertEqual(out["disagreements"], ["b01"])
        d, e = (out["reviewers"][w] for w in REVIEWERS)
        self.assertEqual((d["complete"], d["empty"], d["floor"], d["equal_mean"]), (62, 1, 7, 62/64))
        self.assertEqual((d["gains"], e["gains"], e["losses"]), ([], ["b01"], ["b02"]))
        self.assertEqual(out["counts"]["positions"], 64*21-1)
        with self.assertRaises(ValueError):
            pairs(["s5=file1", "s5=file2"])


if __name__ == "__main__":
    unittest.main()
