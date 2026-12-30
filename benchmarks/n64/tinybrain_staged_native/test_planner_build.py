"""The production builder must consume one consistent planner export."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import planner_build as entry


class WholeTokenEntryTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("T64_OPERATOR_PAIR"),"optional instrumented link pair")
    def test_rebind_keeps_matched_controller_actions(self):
        import rebind_link
        root = Path(os.environ["T64_OPERATOR_PAIR"]).resolve()
        def inputs(bundle):
            doc = json.loads(bundle.read_text())
            return {k:json.loads((bundle.parent/v).read_text())
                    for k,v in doc["inputs"].items() if v.endswith(".json")}
        def actions(obj):
            if isinstance(obj,list):
                for item in obj:
                    yield from actions(item)
            elif isinstance(obj,dict):
                for key,value in obj.items():
                    if "actions" in key:
                        yield value
                    else:
                        yield from actions(value)
        for arm,source in (("ctl","sd-physical-20261230/stock"),
                           ("partial","retention-20261230/linked-guest")):
            baseline = root/source/"bundle.json"
            nm = root/"operator-pair-20261230"/(arm+"-scout.nm")
            with TemporaryDirectory(dir=Path.cwd()) as tmp:
                changed = inputs(rebind_link.bind(baseline,nm,Path(tmp)/arm))
                original = inputs(baseline)
                self.assertNotEqual(original["whole-schedule"]["layout"],changed["whole-schedule"]["layout"])
                self.assertTrue(list(actions(original)))
                self.assertEqual(list(actions(original)),list(actions(changed)))
                self.assertEqual(original["placement"]["placement"],changed["placement"]["placement"])

    def test_only_linked_prefix_queue_is_lowered(self):
        proposal = dict(audit=dict(status="OPTIMAL",service=dict(pages=4),setup_ticks=8),
                        placement=dict(slots=[]))
        with TemporaryDirectory(dir=Path.cwd()) as tmp, \
                patch("token_search_v6.split_search",return_value=proposal) as solve, \
                patch("token_search_v6.emit_prefix") as emit, patch("builtins.print"):
            args = ["--bundle","base","--score","measured","--sd-Bps","100",
                    "--decisions","3","--partial-setup","8","--output"]
            output = Path(tmp)/"bound"
            entry.prefix_plan([*args,str(output)])
            self.assertEqual(solve.call_args.kwargs["decisions"],3)
            self.assertEqual(solve.call_args.kwargs["partial_setup"],8)
            emit.assert_called_once_with(Path("base"),output/"proposal.json",output/"guest")
            study = Path(tmp)/"study"
            entry.prefix_plan([*args,str(study),"--study-max-pages","8"])
            self.assertEqual(solve.call_args.kwargs["max_pages"],8)
            self.assertEqual(json.loads((study/"proposal.json").read_text()),proposal)
            self.assertEqual(emit.call_count,1)

    def test_physical_sd_posts_translate_only_packed_sectors(self):
        import dense_sd
        import subprocess
        first, count = dense_sd.PACKED_LBA, dense_sd.PACKED_SECTORS
        with TemporaryDirectory(dir=Path.cwd()) as root:
            for identity, base in ((True, first), (False, first + count + 256)):
                moves = Path(root) / f"moves-{base}.json"
                out = Path(root) / str(base)
                dense_sd.main(["sd-plan", "--bundle", str(entry.DEFAULT), "--output", str(moves)]
                              + (["--identity"] if identity else []))
                digest = subprocess.check_output(["zhash", str(moves)], text=True).split()[0]
                image = dense_sd.PACKED_HASH if identity else "a" * 64
                other = "a" * 64 if identity else dense_sd.PACKED_HASH
                with self.assertRaisesRegex(ValueError, "SD moves differ"):
                    dense_sd.bind(entry.DEFAULT, moves, out, digest, other, physical_packed_lba=base)
                self.assertFalse(out.exists())
                dense_sd.main(["sd-bind", "--bundle", str(entry.DEFAULT), "--output", str(out),
                               "--moves", str(moves), "--manifest-digest", digest,
                               "--packed-digest", image, "--physical-packed-lba", str(base)])
                bundle = out / "bundle.json"
                self.assertEqual(entry.options(bundle)[0]["physical_packed_lba"], base)
                apply = dense_sd.physical_pass(bundle)
                # Exercise the actual descriptor write from the controller header.
                header = (entry.CORE / "v8_image_c_roll.h").read_text()
                start = header.index("static inline void v8c_roll_post(")
                post = header[start:header.index("\n}", start) + 2]
                with self.assertRaisesRegex(ValueError, "planned LIST"):
                    apply(Path("native.c"), post)
                c = apply(Path("native.c"), f"""
#include <stdint.h>
#include <stdbool.h>
#define V8C_ROLL_SESSION 1
#define V8C_ROLL_PLANNED 1
enum {{ V8C_PACKED_FIRST={first}, V8C_PACKED_COUNT={count}, V8R_RING=0, V8R_TAIL=128 }};
struct v8_image_c {{ unsigned stages; }};
static struct {{ unsigned posted; }} v8c_roll;
static unsigned words[33];
static void v8c_poke(struct v8_image_c *c,unsigned addr,unsigned v) {{ words[addr/4]=v; }}
{post}
int main(void) {{
    struct v8_image_c c={{0}};
    v8c_roll_post(&c,15668224,128,0x12000200,false);
    v8c_roll_post(&c,{first},56,0x12000200,false);
    v8c_roll_post(&c,{first+count-1},1,0x12000200,false);
    return words[3]!=15668224 || words[7]!={base} || words[11]!={base+count-1}
        || words[6]!=56*512 || words[32]!=3 || c.stages!=3;
}}
""")
                exe = out / "post"
                subprocess.run(["cc", "-std=c11", "-O2", "-x", "c", "-", "-o", str(exe)],
                               input=c, text=True, check=True)
                subprocess.run([str(exe)], check=True)

    def test_physical_sd_rejects_protected_or_wrapping_extents(self):
        import dense_sd
        paths = dense_sd.inputs(entry.DEFAULT)
        for base in (0, 15668224, dense_sd.PACKED_LBA, dense_sd.PACKED_LBA + 1,
                     2**32 - dense_sd.PACKED_SECTORS + 1, True):
            with self.subTest(base=base), self.assertRaisesRegex(ValueError, "physical packed"):
                dense_sd.physical_base(paths, dict(image="a"*64, physical_packed_lba=base))

    def test_dense_sd_binding_reaches_all_matrix_schedules(self):
        import dense_sd
        import subprocess
        with TemporaryDirectory(dir=Path.cwd()) as root:
            path = Path(root)
            moves = path / "moves.json"
            out = path / "relocated"
            dense_sd.main(["sd-plan", "--bundle", str(entry.DEFAULT), "--output", str(moves)])
            digest = subprocess.check_output(["zhash", str(moves)], text=True).split()[0]
            # A synthetic image identity exercises the build path without reading any weights.
            image = "a" * 64
            dense_sd.main(["sd-bind", "--bundle", str(entry.DEFAULT), "--output", str(out),
                           "--moves", str(moves), "--manifest-digest", digest, "--packed-digest", image])
            bundle = out / "bundle.json"
            self.assertNotIn("reference_rom", dense_sd.read(bundle))
            summary, flags = entry.options(bundle)
            self.assertEqual(summary["image"], image)
            self.assertEqual(flags[flags.index("--dense-backing") + 1], str(bundle.resolve()))
            _, by_key = dense_sd.binding(bundle)
            files = dense_sd.inputs(bundle)
            model = dense_sd.read(files["model-description"])
            self.assertEqual(by_key, {k: start for _, rows in dense_sd.matrices(model)
                                      for k, start, _ in rows})
            waves = dense_sd.read(files["token-waves"])["waves"]
            cold = dense_sd.read(files["cold-schedule"])["groups"]
            self.assertCountEqual(by_key.values(), [p["lba"] for w in waves for p in w["packets"]])
            self.assertCountEqual(by_key.values(), [p["lba"] for g in cold for p in g["requests"]
                                                    if p["lba"] in by_key.values()])
            moves.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SD manifest"):
                entry.options(bundle)

    def test_dense_cart_placement_spans_banks_and_preserves_logical_order(self):
        import dense_cart
        # A long first transfer crosses a bank boundary. Only it is exposed.
        head = dict(role="head", start=3, end=15,
                    packets=[dict(source=512, bytes=1024, lba=7),
                             dict(source=1536, bytes=512, lba=20)],
                    actions=[[0,"PI_ISSUE",0,0], [1,"PI_ISSUE",0,1],
                             [0,"USE",0,0], [1,"USE",0,1]])
        other = dict(role="q", start=0, end=3, packets=[dict(source=4096, bytes=512)],
                     actions=[[0,"PI_ISSUE",0,0], [0,"USE",0,0]])
        dense = dict(waves=[other, head])
        memory = dict(head_cart=[512,2048], attention_cart=[4096,4608])
        def select(prices):
            return dense_cart.select(dense,memory,512,prices,1,bank_bytes=1024)["head_cart"]
        self.assertEqual(select({})["relocated"], 0)
        priced = select({"0x0": 7})
        self.assertEqual(priced["relocated"], 2)
        self.assertEqual(priced["rows"][0]["metrics"]["exposure"], 7)
        self.assertEqual(priced["rows"][priced["index"]]["metrics"]["exposure"], 0)
        self.assertEqual([(x["lba"],x["source"]) for x in head["packets"]], [(7,1024),(20,512)])
        head["packets"][0]["source"] = 512
        with self.assertRaisesRegex(ValueError, "alias"):
            select({})

    def test_n1_host_uses_native_route_and_window_options(self):
        args = ["image", "--ram-window", "128", "65536", "--retained-slots", "2"]
        with patch("sys.argv", ["planner_build.py", "n1-host", *args]), \
                patch("codesign.planner.n1_live_host.main") as host:
            self.assertEqual(entry.main(), 0)
            host.assert_called_once_with(args)

    @patch.dict(os.environ, T64_SCOUT_OUTPUT="1", T64_CART_POLICY="solve")
    def test_unseeded_automatic_ring_still_solves_the_whole_token(self):
        with TemporaryDirectory(dir=Path.cwd()) as root:
            base = Path(root)
            config = base / 'spec.json'
            config.write_text(json.dumps(dict(schema='tinybrain-search-v1', adapter='mixed-v6',
                timed='timed', lane='lane', link='link', score='score', whole_token_seconds=3,
                options=dict(position=25, imem_plan='link'))))
            for issue in (None, 'auto', 'serial'):
                out = base / str(issue)
                def solve(*args, **kwargs):
                    target = out / 'whole.json'
                    target.write_text('{}')
                    return ({'whole-schedule': target},
                            dict(candidate='c', slots=1, early_sd=0, ring_issue=issue or 'auto'))
                summary = dict(candidate='c', slots=1, planned_early_sd=0)
                with (patch('planned_session.rebind'), patch('plan_measurements.solve', solve),
                      patch.object(entry, 'options', return_value=(summary, [])),
                      patch('token_search_v6.lower') as lower, patch('builtins.print')):
                    entry.produce(config, out, link=base/'link', route_cpu='paired',
                                  producer=object(), ring_issue=issue, observe=True,
                                  bind=lambda *a, **k: SimpleNamespace(description={}))
                if issue == 'serial':
                    lower.assert_not_called()
                    self.assertEqual(json.loads((out/'whole.json').read_text())['matrix_handoffs'], [])
                else:
                    lower.assert_called_once()
                    self.assertEqual(lower.call_args.kwargs, dict(
                        seconds=3, handoffs='attention', cart_policy='solve'))


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.cold = dict(image='x', landing=[32, 96], groups=[
            dict(id='m', layer=7, role='other', requests=[{}, {}])])
        self.waves = [dict(layer=7, role='other', packets=[{}, {}])]
        self.chunk = dict(id='m', first=0, count=2, backend='split')
        first = ['SD_ISSUE', 'SD_READY', 'PI_ISSUE', 'PI_JOIN_RESTORE']
        seq = [(0, op) for op in first] + [(1, first[0]), (0, 'USE'), (0, 'RELEASE')]
        seq.extend((1, op) for op in first[1:]+['USE','RELEASE'])
        self.chunk['actions'] = [[i, op, i, 0] for i, op in seq+[(0,'KEEP'),(1,'KEEP')]]
        self.split = dict(schema='tick-split-v1', image='x', landing=[32, 96],
                          chunks=[self.chunk])

    def test_split_choice_changes_order(self):
        self.assertEqual(entry.reconcile_split(self.split, self.cold, self.waves)['planned_early_sd'], 1)
        self.chunk.update(backend='compound', actions=[])
        self.assertEqual(entry.reconcile_split(self.split, self.cold, self.waves)['planned_early_sd'], 0)

    def test_partial_or_early_publish(self):
        a = self.chunk['actions']
        a[-3], a[-2] = a[-2], a[-3]
        self.assertRaises(ValueError, entry.reconcile_split, self.split, self.cold, self.waves)
        self.split['chunks'] = []
        self.assertRaises(ValueError, entry.reconcile_split, self.split, self.cold, self.waves)

    def test_generated_experts_must_respect_activation(self):
        self.cold['groups'].extend(dict(layer=0, role=role, requests=[dict(ordinal=i)])
                                   for i, role in enumerate(('gate', 'up', 'down')))
        tail = dict(first=2, count=1, backend='compound', actions=[])
        chunks = [self.chunk, tail]
        self.split['experts'] = [dict(layer=0, chunks=chunks)]
        summary = entry.reconcile_split(self.split, self.cold, self.waves)
        self.assertEqual(summary['early_expert_sd_templates'], 1)
        self.assertEqual(summary['expert_split_packets'], 2)
        chunks[:] = [dict(tail, first=0, count=3)]
        self.assertRaisesRegex(ValueError, 'fence', entry.reconcile_split,
                               self.split, self.cold, self.waves)
        chunks[:] = [self.chunk]
        self.assertRaisesRegex(ValueError, 'incomplete', entry.reconcile_split,
                               self.split, self.cold, self.waves)


class AttentionRunsTest(unittest.TestCase):
    def test_cold_choice_reaches_reader_and_observer(self):
        from codesign.tick_e2e.test_whole_split_joint import task
        from joint_split_schedule import selected_chunks
        from plan_observation import _scheduled
        from planner_producer import _prefill_attention
        from whole_split_v6 import compile_rows

        # An uneven six-packet layer with a compiler cut inside Q. All addresses
        # stay fixed. Only the allowed ordering across consumers changes.
        work, groups, waves = [], [], []
        ordinal = 0
        for role, sizes in zip("qkvo", ((1, 2), (1,), (1,), (1,))):
            name = f"cold.0.{role}"
            packets = []
            for count in sizes:
                _, _, wave = task(role, len(packets), count, ordinal)
                work.append((name, len(packets), wave))
                for _ in range(count):
                    packets.append(dict(cart=0x10200000 + ordinal*1024, pi_bytes=1024))
                    ordinal += 1
            groups.append(dict(id=name, layer=0, role=role, requests=packets))
            waves.append(dict(layer=0, role=role, packets=packets))
        chunks, costs = compile_rows(work, 2, 0, 1)
        split = dict(schema="tick-split-v1", image="tiny", landing=[0x80010000,0x80010800],
                     chunks=chunks)
        cold = dict(schema="tick-cold-v1", image="tiny", landing=split["landing"], groups=groups)
        for local, budget, expected, posts in ((True,1,[6],5), (False,1,[5,1],4), (True,0,[],1)):
            runs, trials = _prefill_attention(work, chunks, costs, 6, local, budget)
            self.assertEqual([r["count"] for r in runs], expected)
            self.assertEqual(trials[0]["extra"], posts-1)
            doc = dict(split, attention_runs=runs)
            # On timeout the four singleton requests use the compound reader.
            split_count = 6 if runs else 2
            self.assertEqual(_scheduled(selected_chunks(doc)), (split_count, posts))
            summary = entry.reconcile_split(doc, cold, waves)
            self.assertEqual(summary["split_packets"], split_count)
            self.assertEqual(summary["planned_early_sd"], posts)
        self.assertEqual(len(chunks), 5)


class HistoryTest(unittest.TestCase):
    def test_checked_history_uses_linked_symbols(self):
        from codesign.tick_e2e import joint_kv_v6 as v6
        import planned_session as session
        with TemporaryDirectory(dir=Path.cwd()) as root:
            nm = Path(root)/'linked.nm'
            nm.write_text('80100000 000c0000 b keys\n80200000 000c0000 b values\n')
            spec = dict(required=128, budget=1572864, choices=[[64,128], [128,0]])
            path = session.history(spec, nm, Path(root))
            history = session.read_history(path)
            self.assertEqual(history.capacity, 128)
            v6.verify_link(history, nm.read_text())
            self.assertRaises(ValueError, v6.verify_link, history,
                              nm.read_text().replace('80200000', '80200100'))
            data = json.loads(path.read_text())
            data['selected']['bases'][1] += 128
            path.write_text(json.dumps(data))
            self.assertRaises(ValueError, session.read_history, path)
            spec['budget'] -= 1
            self.assertRaises(ValueError, session.history, spec, nm, Path(root))


class DevelopmentTest(unittest.TestCase):
    def test_secondary_candidates_follow_the_entire_sized_arena(self):
        from token_inputs import TokenInputs
        from types import SimpleNamespace
        search = json.loads(entry.DEFAULT.with_name("tinybrain-search.json").read_text())
        request = SimpleNamespace(landing_count=2, offsets=search.get("offsets"), read_only_arena=None)
        for slack in (0x840, 0x83, 0):
            nm = dict(jp_landing_arena=(0x20000, 0x30000+slack),
                      hp_second=(0x20000, 0x30000), buffer=(0x40000, 0x50000))
            _, layouts = TokenInputs.landings(request, nm)
            self.assertEqual([pair[1][0] for _, pair in layouts],
                             list(range(0x20000, 0x20000+slack+1, 64)))

    def test_default_and_lookahead_preserve_offsets(self):
        from unittest.mock import Mock
        config = entry.DEFAULT.with_name("tinybrain-search.json")
        spec = json.loads(config.read_text())
        self.assertIsNone(spec["offsets"])
        class Bound(Exception):
            pass

        with patch.dict(entry.os.environ, {}, clear=True), TemporaryDirectory(dir=Path.cwd()) as root:
            for issue, offsets in ((None, None), ("lookahead", None), ("lookahead", [0, 64])):
                probe = Mock(side_effect=Bound)
                with patch.object(entry.json, "loads", return_value=dict(spec, offsets=offsets)):
                    with self.assertRaises(Bound):
                        entry.produce(config, Path(root)/"plan", ring_issue=issue, bind=probe)
                self.assertEqual(probe.call_args.kwargs["offsets"], tuple(offsets) if offsets else None)

    def test_kernel_input_path_and_transitive_offers(self):
        from joint_kernel_choices import expand_offers
        config = entry.DEFAULT.with_name("tinybrain-search.json")
        spec = json.loads(config.read_text())
        self.assertTrue(entry.kernel_inputs_available(config, spec))
        symbols = (config.parent/spec["kernel_incumbent"]["link"]).read_text()
        self.assertTrue({"tb_pk_project", "jv_step", "reduce", "project_matrix", "jpa_prepare",
                         "tb_pk_prepare_rsp", "jpa_boundary"} <= {line.split()[-1] for line in symbols.splitlines()})
        kernel = dict(spec["kernel_options"])
        for key in ("price_table", "schedule_table"):
            missing = dict(spec, kernel_options=dict(kernel, **{key:"absent.json"}))
            with self.assertRaisesRegex(FileNotFoundError, key + ".*absent.json"):
                entry.kernel_inputs_available(config, missing)
            kernel[key] = config.parent / kernel[key]
        with TemporaryDirectory(dir=Path.cwd()) as root:
            result = expand_offers(kernel, Path(root))
            evidence = json.loads(Path(result["v_evidence"]).read_text())
            self.assertEqual(set(evidence["schedules"]), {"base", "t4", "t5", "t4+t5"})
            for name, rel in evidence["schedules"].items():
                self.assertEqual(Path(rel).name, rel)
                split = json.loads((Path(root)/rel).read_text())
                self.assertEqual("attention_runs" in split, "t4" in name)
                self.assertEqual(len(split["experts"]), 12)
                self.assertIsInstance(split["chunks"][0]["actions"], list)
            from codesign.tick_e2e.router_choice import price_table
            from router_choice_v6 import default_workload
            router = json.loads(Path(result["router_prices"]).read_text())
            self.assertEqual(len(price_table(router, default_workload().prompt)), 11)
            ap = json.loads(Path(result["ap_prices"]).read_text())
            self.assertEqual(len(ap["rows"]), 144)
            self.assertTrue(any(r["rsp"]["sd_ticks"] for r in ap["rows"]))

    def test_planned_router_alias_does_not_relax_final_map(self):
        from router_choice_v6 import _planned_symbols
        base = 0x800a3000
        original = base+0x3c0, base+0x103c0
        new = base+0x700, base+0x10700
        sized = dict(jp_landing_arena=(base,base+0x10840), hp_second=original,
                     projection_input=(0x800cafc0,0x800d81c0))
        self.assertEqual(_planned_symbols(sized, new), dict(sized,hp_second=new))
        self.assertEqual(_planned_symbols(sized, None)["hp_second"], original)
        for bad in ((base+0x880,base+0x10880), (base+1,base+0x10001), (base,base+0xffc0)):
            with self.assertRaisesRegex(ValueError, "outside sized arena"):
                _planned_symbols(sized,bad)

    def test_router_alias_only_for_two_landing_sizing(self):
        import joint_router_v6
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            stub = Path(directory) / "inputs.json"
            stub.write_text("{}")
            args = SimpleNamespace(router_linked=stub, kernel_choices=stub, whole_schedule=stub,
                                   split_schedule=stub, cold_schedule=stub, token_waves=stub,
                                   router_prices=stub, router_grant=None)
            layout = ((0,65536), (65536,131072))
            answer = {"tiles":[dict(rows=23, tile=0, start=0, mask=0)]}
            with patch("router_choice_v6.select_router", return_value=answer) as select:
                for count, nm, expected in ((1,None,None), (2,None,layout[1]), (2,"actual",None)):
                    with self.subTest(count=count, nm=nm):
                        memory = SimpleNamespace(layout=layout[:count], count=count)
                        self.assertEqual(joint_router_v6.choice(args, memory, None, nm), ((23,),0))
                        self.assertEqual(select.call_args.kwargs["planned_landing"], expected)

    def test_b10_router_offer_is_prompt_bound(self):
        from joint_kernel_choices import expand_offers
        from codesign.tick_e2e.router_choice import price_table
        config = entry.DEFAULT.with_name("tinybrain-search.json")
        kernel = json.loads(config.read_text())["kernel_options"]
        kernel["price_table"] = config.parent / kernel["price_table"]
        work = config.with_name("b10-workload.json")
        prompt = json.loads(work.read_text())
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            result = expand_offers(dict(kernel, workload=work), root)
            prices = json.loads(Path(result["router_prices"]).read_text())
            self.assertEqual(result["router_grant"],[0x800cafc0,0x800d81c0])
            self.assertEqual(len(price_table(prices, tuple(prompt["prompt"]))), 11)
            self.assertEqual({row["rows"] for row in prices["rows"]}, {25})
            self.assertTrue(set(result).isdisjoint({"v_prices", "v_evidence", "ap_prices"}))
            changed = root/"changed.json"
            prompt["prompt"][0] += 1
            changed.write_text(json.dumps(prompt))
            with self.assertRaisesRegex(ValueError, "no router prices"):
                expand_offers(dict(kernel, workload=changed), root)

    def test_eligible_default_prices_both_passes(self):
        with (patch.dict(entry.os.environ, {}, clear=True),
              patch.object(entry, "kernel_inputs_available", return_value=True),
              patch.object(entry.sys, "argv", ["planner_build.py", "--output", "/sdk/example"]),
              patch.object(entry.subprocess, "call", return_value=0) as invoke):
            self.assertEqual(entry.main(), 0)
        command = invoke.call_args.args[0]
        self.assertIn("solve-link", command)
        self.assertIn("T64_OUTPUT=/sdk/example", command)
        self.assertFalse(any(x.startswith(("T64_SEED", "T64_SCOUT", "T64_CART_POLICY")) for x in command))

    def test_paired_observation_keeps_full_domain(self):
        with (patch.dict(entry.os.environ, {}, clear=True),
              patch.object(entry.sys, "argv", ["planner_build.py", "--route-cpu", "paired", "--observe"]),
              patch.object(entry.subprocess, "call", return_value=0) as invoke):
            self.assertEqual(entry.main(), 0)
        command = invoke.call_args.args[0]
        self.assertIn("T64_ROUTE_CPU=paired", command)
        self.assertIn("T64_OBSERVE=1", command)
        self.assertFalse(any(x.startswith(("T64_SEED", "T64_SCOUT")) for x in command))

    def test_text_placement_reaches_sdk(self):
        config = json.loads(entry.DEFAULT.read_text())
        with TemporaryDirectory(dir=Path.cwd()) as root:
            target = Path(root) / "text-placement.json"
            config["inputs"]["text-placement"] = str(target)
            selection = dict(schema="exec-down-v1", offset=32, reservation=32,
                             reason="forced singleton", priced=False)
            target.write_text(json.dumps(selection))
            summary, flags = entry.options(entry.DEFAULT, config=config)
            self.assertEqual(summary["text_placement"], selection)
            self.assertEqual(flags[flags.index("--text-placement")+1], str(target))
            target.write_text(json.dumps(dict(selection, offset=64)))
            with self.assertRaisesRegex(ValueError, "exec-down-v1"):
                entry.options(entry.DEFAULT, config=config)

    def test_measured_text_requires_exact_rom_and_map(self):
        from joint_kernel_choices import text_link_mismatch, text_placement
        from plan_measurements import _identity
        with TemporaryDirectory(dir=Path.cwd()) as root:
            path = Path(root)/"choice.json"
            row = dict(schema="exec-down-v1", offset=32, reservation=32, reason="priced",
                       incumbent_offset=0, priced=True, rom="a"*64)
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "requires measured"):
                text_placement(path)
            path.write_text(json.dumps(dict(row, symbols=_identity("sized"))))
            selected = text_placement(path)
            self.assertFalse(text_link_mismatch(selected, "sized", "a"*64))
            self.assertEqual(set(text_link_mismatch(selected, "sized", "b"*64)), {"rom"})
            self.assertEqual(set(text_link_mismatch(selected, "other", "a"*64)), {"symbols"})

    def test_matching_text_link_publishes_at_requested_path(self):
        with (patch("build_stream.remote") as remote, patch("builtins.print"),
              patch.object(entry.subprocess, "call", return_value=0) as link):
            output = Path("/sdk/image")
            summary = dict(text_placement=dict(priced=True, incumbent_offset=0))
            self.assertEqual(entry.link_guest(Path("bundle.json"),summary,[],output,{}),0)
            trial = link.call_args.args[0][-1]
            self.assertNotEqual(trial,str(output))
            self.assertEqual(remote.call_args.args[-2:], (trial,str(output)))

    def test_data_slot_forwards_unpriced_bundle_and_final_map(self):
        spec = dict(schema="data-slot-v1", object="native.o", section=".bss.sample", symbol="sample",
                    capacity=36, alignment=8, row_base=0x80300000, reservation=2012,
                    legal_offsets=[8,24], offset=24)
        text = dict(schema="section-slot-v1", object="kernel.o", prefix=[".text.first"],
                    section=".text.next", capacity=64, alignment=32, reservation=96,
                    legal_offsets=[0,32,96], offset=32)
        with (TemporaryDirectory(dir=Path.cwd()) as folder, patch("builtins.print"),
              patch.dict(os.environ, {}, clear=True), patch.object(entry, "options", side_effect=lambda *a,**k: ({}, [])),
              patch.object(entry.subprocess, "call", return_value=0) as sdk):
            root = Path(folder)
            bundle, data, section, final = (root / s for s in ("bundle.json","data.json","slot.json","final.nm"))
            bundle.write_text(json.dumps(dict(reference_rom="a"*64)))
            data.write_text(json.dumps(spec))
            section.write_text(json.dumps(text))
            args = ["planner_build", "--bundle", str(bundle), "--final-map", str(final)]
            for extra in ([], ["--section-slot",str(section)]):
                with patch.object(entry.sys, "argv", args + ["--data-slot", str(data)] + extra):
                    self.assertEqual(entry.main(), 0)
                command = sdk.call_args.args[0]
                self.assertEqual(json.loads(command[command.index("--data-slot")+1]), spec)
                if extra:
                    self.assertEqual(json.loads(command[command.index("--section-slot")+1]), text)
                self.assertEqual(command[command.index("--final-map")+1], str(final))
                self.assertNotIn("--reference-rom", command)
                context = json.loads(command[command.index("--sdk-selection")+1])
                self.assertIsNone(context["selected"]["rom"])
                self.assertEqual(context["reason"], "unpriced CPU BSS experiment")
            indirect = ["planner_build", "--produce", "x", "--plan-out", "out", "--data-slot", str(data)]
            with (patch.object(entry.sys, "argv", indirect), patch.dict(os.environ, T64_PLAN=str(bundle)),
                  patch.object(entry, "produce") as produce, patch.object(entry.sys, "stderr"),
                  self.assertRaises(SystemExit)):
                entry.main()
            produce.assert_not_called()
            data.write_text(json.dumps(dict(spec,offset=16)))
            with (patch.object(entry.sys, "argv", args + ["--data-slot", str(data)]),
                  patch.object(entry.sys, "stderr"), self.assertRaises(SystemExit)):
                entry.main()
            self.assertEqual(sdk.call_count, 2)

    def test_fixed_section_slot(self):
        from whole_run_link import recipe_flags, section_slot, slot_link, verify_slot
        spec = dict(schema="section-slot-v1", object="kernel.o", prefix=[".text.first"],
                    section=".text.next", capacity=64, alignment=32, reservation=96,
                    legal_offsets=[0, 32, 96], offset=32)
        row = dict(measured_reference="a"*64, final_symbols="b"*64, text_placement=spec)
        flags = recipe_flags(row)
        self.assertEqual(json.loads(flags[flags.index("--section-slot")+1]), spec)
        rules = "OBJECTS = $(addprefix build/,main.o kernel.o last.o)"
        args = ["awk -v insert=arena '{print insert}'", "staged", rules]
        script = slot_link(args, "sdk", spec=spec, base=lambda cmd, sdk: cmd)[0]
        self.assertIn("build/main.o(.text.*) build/kernel.o(.text.first)", script)
        self.assertIn("KEEP(build/kernel.o(.text.next))", script)
        self.assertNotIn("build/last.o", script)
        self.assertIn("__t64_slot_lo + 160", script)
        self.assertIn("insert=arena", script)
        with self.assertRaisesRegex(ValueError, "absent"):
            slot_link(args, "sdk", spec=dict(spec, object="other.o"))
        for change in (dict(offset=64), dict(offset=True), dict(alignment=24),
                       dict(legal_offsets=[32, 32]), dict(capacity=33), dict(reservation=64),
                       dict(section=".text.*"), dict(prefix=[".text.next"]), dict(object="../a.o")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                section_slot(dict(spec, **change))
        nm = ("80001000 T __t64_slot_lo\n80001020 T __t64_section_lo\n"
              "ffffffff80001020 00000030 t next\n80001050 T __t64_section_hi\n"
              "800010a0 T __t64_slot_hi\n")
        self.assertEqual(verify_slot(nm, spec)["indices"], [129, 130])
        for bad in (nm+nm, nm.replace("t next", "t other"), nm.replace("30 t", "34 t"),
                    nm.replace("T __", "D __"), nm.replace("T __", "4 T __"),
                    nm.replace("T __", "__"),
                    nm.replace("1020 T", "1040 T"), nm.replace("10a0", "10c0"),
                    nm.replace("ffffffff", "eeeeeeee")):
            with self.assertRaises(ValueError):
                verify_slot(bad, spec)
        with self.assertRaises(ValueError):
            verify_slot(nm, dict(spec, offset=0))

    def test_whole_run_replays_complete_incumbent_only_on_link_drift(self):
        from whole_run_link import STALE_WHOLE_LINK, recipe_flags
        incumbent = dict(bundle=str(entry.DEFAULT), measured_reference="a"*64,
                         final_symbols="b"*64, guest_mode=None, text_placement=None)
        placement = dict(schema="b10-exec-down-v1", offset=1024, reservation=1024)
        winner = dict(schema="whole-run-v1", bundle="other.json", fallback=incumbent,
                      guest_mode="q6-down-pair", text_placement=placement,
                      measured_reference="c"*64, final_symbols="d"*64)
        flags = ["--kernel-choices", "other", *recipe_flags(winner), "--final-map", "map"]
        for codes in ([1], [0], [STALE_WHOLE_LINK, 0], [STALE_WHOLE_LINK, STALE_WHOLE_LINK]):
            with (self.subTest(codes=codes), patch("build_stream.remote") as publish,
                  patch("builtins.print"), patch.object(entry.subprocess, "call", side_effect=codes) as sdk,
                  patch.object(entry, "options", return_value=({}, ["--imem-plan", "auto"]))):
                rc = entry.link_guest(Path("other.json"), dict(measured_bundle=winner), flags,
                                      Path("/sdk/image"), {"T64_Q6D_PAIR": "1"})
                self.assertEqual(rc, codes[-1])
                self.assertEqual(publish.call_count, int(rc == 0))
                self.assertEqual(sdk.call_count, len(codes))
                if len(codes) == 2:
                    command = sdk.call_args.args[0]
                    self.assertNotIn("T64_Q6D_PAIR", sdk.call_args.kwargs["env"])
                    self.assertNotIn("--kernel-choices", command)
                    self.assertNotIn("--b10-exec-offset", command)
                    self.assertIn("auto", command)
                    self.assertIn("map", command)
                    self.assertIn("a"*64, command)
                    self.assertIn("b"*64, command)
        with self.assertRaises(ValueError):
            recipe_flags(dict(winner, text_placement=dict(placement, offset=32)))

    def test_ordinary_fallback_skips_measured_conflict_on_bad_price_or_drift(self):
        from whole_run_link import STALE_WHOLE_LINK
        for priced, codes in ((False, [0]), (True, [STALE_WHOLE_LINK, 0]),
                              (True, [1]), (True, [0])):
            choice = dict(schema="whole-run-v1", variant="clear", incumbent="conflict",
                          clocks={"clear": 42} if priced else {},
                          reason="lower count" if priced else "invalid price",
                          fallback=dict(bundle="conflict.json"))
            flags = ["--section-slot", "clear", "--final-map", "out.nm"]
            with (self.subTest(priced=priced, codes=codes), patch("build_stream.remote"),
                  patch.object(entry.subprocess, "call", side_effect=codes) as sdk,
                  patch.object(entry, "options", return_value=({}, ["--imem-plan", "base"])) as rebuilt,
                  patch("builtins.print") as log):
                rc = entry.link_guest(Path("clear.json"), dict(measured_bundle=choice),
                                      flags, Path("/sdk/image"), {}, ordinary_fallback=entry.DEFAULT)
                self.assertEqual(rc, codes[-1])
                self.assertEqual(sdk.call_count, len(codes))
                if priced and len(codes) == 1:
                    rebuilt.assert_not_called()
                    continue
                rebuilt.assert_called_once_with(entry.DEFAULT.resolve())
                command = sdk.call_args.args[0]
                self.assertIn("out.nm", command)
                self.assertNotIn("--section-slot", command)
                self.assertNotIn("--whole-run-symbols", command)
                self.assertEqual(sdk.call_args.kwargs["env"]["T64_Q6D_PAIR"], "1")
                context = json.loads(command[command.index("--sdk-selection")+1])
                self.assertEqual(context["recipe"]["variant"], "ordinary")
                self.assertTrue(context["fallback"])
                self.assertNotIn("clocks", context)
                self.assertTrue(any("WARNING: SDK fallback" in str(c) for c in log.call_args_list))

    def test_sdk_outcome_distinguishes_reproduction_and_timing(self):
        from joint_guest_build import sdk_outcome
        from plan_measurements import linked_status
        from whole_run_link import STALE_WHOLE_LINK, recipe_flags
        import io
        base = dict(bundle=str(entry.DEFAULT), measured_reference="a"*64,
                    final_symbols="b"*64, guest_mode=None, text_placement=None)
        winner = dict(bundle="fast.json", measured_reference="c"*64,
                      final_symbols="d"*64, guest_mode=None, text_placement=None)
        for mode in ("winner", "stale", "invalid"):
            with self.subTest(mode=mode):
                failed = mode == "stale"
                valid = mode != "invalid"
                choice = winner if valid else base
                selected = dict(choice, schema="whole-run-v1", incumbent="base",
                                variant="fast" if valid else "base", fallback=base,
                                clocks={"fast": {"handback_count": 77}} if valid else {},
                                reason="lower count" if valid else "unpriced, retained incumbent")
                codes = [STALE_WHOLE_LINK, 0] if failed else [0]
                with (patch("build_stream.remote") as promote, patch("sys.stderr", new_callable=io.StringIO) as err,
                      patch("sys.stdout", new_callable=io.StringIO),
                      patch.object(entry.subprocess, "call", side_effect=codes) as sdk,
                      patch.object(entry, "options", return_value=({}, []))):
                    self.assertEqual(entry.link_guest(Path(choice["bundle"]), dict(measured_bundle=selected),
                                                      recipe_flags(choice), Path("/sdk/linked"), {}), 0)
                promote.assert_called_once()
                command = sdk.call_args.args[0]
                ctx = json.loads(command[command.index("--sdk-selection")+1])
                built = winner if mode == "winner" else base
                rom = built["measured_reference"]
                status = dict(linked_status(rom, rom), final_symbols=built["final_symbols"])
                result = sdk_outcome(ctx, status, "guest")
                self.assertEqual(result["selected"]["variant"], selected["variant"])
                self.assertEqual(result["built"]["variant"], "fast" if mode == "winner" else "base")
                self.assertEqual(result["built"]["rom"], rom)
                self.assertEqual(result["built"]["symbols"], built["final_symbols"])
                self.assertEqual(result["output"], "/sdk/linked")
                self.assertTrue(result["reproduced"])
                self.assertEqual(result["fallback"], mode != "winner")
                self.assertEqual(result["timing_applicable"], mode == "winner")
                self.assertEqual(bool(result["timing_scope"]), mode == "winner")
                self.assertEqual("WARNING:" in err.getvalue(), mode != "winner")
                self.assertNotIn("handback_count", json.dumps(result))
                self.assertTrue(result["reason"])

    def test_unpriced_sdk_build_reports_actual_identity(self):
        from joint_guest_build import sdk_outcome
        from plan_measurements import linked_status
        ctx = entry.sdk_selection(Path("plain.json"), {}, [], Path("/sdk/ordinary"))
        status = dict(linked_status(None, "a"*64), final_symbols="b"*64)
        result = sdk_outcome(dict(ctx, recipe=ctx["selected"]), status, "plain")
        self.assertEqual(result["measurement_status"], "unpriced")
        self.assertEqual(result["built"]["file"], "plain.z64")
        self.assertFalse(result["timing_applicable"])
        self.assertFalse(result["fallback"])
        ctx = entry.sdk_selection(Path("plain.json"), {"fallback_reason": "offer missing"}, [], Path("/sdk"))
        self.assertTrue(ctx["fallback"])
        self.assertEqual(ctx["reason"], "offer missing")

    def test_text_link_retries_only_stale_price_and_drops_reference(self):
        from joint_kernel_choices import STALE_TEXT_LINK
        with TemporaryDirectory(dir=Path.cwd()) as tmp, patch("builtins.print"):
            root = Path(tmp)
            bundle, output = root/"source.json", root/"image"
            proposal = dict(reference_rom="a"*64, inputs={"text-placement":"choice.json"},
                            workload_info={"name":"b18"})
            bundle.write_text(json.dumps(proposal))
            summary = dict(text_placement=dict(priced=True, incumbent_offset=0))
            flags = ["--text-placement","choice.json","--reference-rom","a"*64,"--observe"]
            with patch.object(entry.subprocess, "call", return_value=1) as run:
                self.assertEqual(entry.link_guest(bundle, summary, flags, output, {}), 1)
                run.assert_called_once()
            with patch.object(entry.subprocess, "call", side_effect=[STALE_TEXT_LINK, 0]) as run:
                self.assertEqual(entry.link_guest(bundle, summary, flags, output, {}), 0)
                cmd = run.call_args.args[0]
            self.assertNotIn("--reference-rom",cmd)
            self.assertIn("--observe",cmd)
            self.assertNotEqual(run.call_args_list[0].args[0][-1],str(output))
            self.assertEqual(cmd[-1],str(output))
            final = json.loads((root/"image-incumbent.json").read_text())
            self.assertNotIn("reference_rom",final)
            self.assertEqual(final["workload_info"],proposal["workload_info"])
            row = json.loads((root/final["inputs"]["text-placement"]).read_text())
            self.assertEqual((row["priced"],row["offset"]),(False,0))
            self.assertEqual(json.loads(bundle.read_text()),proposal)

    def test_default_sizes_guest_before_final_solve(self):
        with patch.object(entry, "kernel_inputs_available", return_value=False), \
             patch.dict(entry.os.environ, {}, clear=True), \
             patch.object(entry.sys, "argv", ["planner_build.py", "--output", "/sdk/example"]), \
             patch.object(entry.subprocess, "call", return_value=0) as invoke:
            self.assertEqual(entry.main(), 0)
            command = invoke.call_args.args[0]
            self.assertIn("solve-link", command)
            self.assertFalse(any(x.startswith("T64_SEED=") for x in command))
            self.assertIn("T64_SEED_OFFSET=0", command)
            self.assertFalse(any(x.startswith("T64_STEP5_OFFSET=") for x in command))
            self.assertIn("T64_ROUTE_CPU=paired", command)
            self.assertIn("T64_HEAD_STRIP=auto", command)
            self.assertIn("T64_SCOUT_OUTPUT=1", command)
            self.assertIn("T64_CART_POLICY=solve", command)
            self.assertIn(f"T64_SCOUT_PAGES={entry.DEFAULT.with_name('tinybrain-search.json')}", command)
            self.assertIn("T64_OUTPUT=/sdk/example", command)

    def test_router_override_and_diagnostic_are_not_automatically_paired(self):
        for args in (["--route-cpu", "stock"], ["--controller-costs"], ["--no-observe"]):
            with patch.dict(entry.os.environ, {}, clear=True), \
                 patch.object(entry.sys, "argv", ["planner_build.py", *args]), \
                 patch.object(entry.subprocess, "call", return_value=0) as invoke:
                self.assertEqual(entry.main(), 0)
                self.assertNotIn("T64_ROUTE_CPU=paired", invoke.call_args.args[0])
                if "stock" in args:
                    self.assertIn("T64_ROUTE_CPU=stock", invoke.call_args.args[0])

    def test_default_binding_accepts_only_named_calibrations(self):
        root = entry.HERE
        compact = root / "development/v6/calibration/binding.json"
        entry.check_binding(None, None)
        with patch.object(Path, "read_text", return_value="{}"):
            entry.check_binding(None, root / "v6_decision_inputs.json")
            entry.check_binding(None, compact)
            with self.assertRaisesRegex(ValueError, "alternate route binding"):
                entry.check_binding(None, root / "development/v6/other/binding.json")
        with patch.object(Path, "read_text", return_value='{"workload_info":{"position":25}}'):
            with self.assertRaisesRegex(ValueError, "does not match"):
                entry.check_binding(None, compact)

    def test_workload_follows_sizing_and_final_link(self):
        workload = entry.DEFAULT.with_name("b10-workload.json")
        scratch = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(scratch.cleanup)
        binding = Path(scratch.name) / "binding.json"
        binding.write_text(json.dumps({"workload_info": entry.workload_info(workload)}))
        base = ["planner_build.py", "--workload", str(workload), "--binding", str(binding)]
        with patch.dict(entry.os.environ, {}, clear=True), \
             patch.object(entry.sys, "argv", base), \
             patch.object(entry.subprocess, "call", return_value=0) as invoke:
            self.assertEqual(entry.main(), 0)
            command = invoke.call_args.args[0]
            self.assertIn(f"T64_WORKLOAD={workload}", command)
            self.assertIn(f"T64_BINDING={binding}", command)
        with patch.dict(entry.os.environ, {"PATH": entry.os.environ["PATH"]}, clear=True), \
             patch.object(entry.sys, "argv", base + ["--scout", "sizing.nm"]), \
             patch.object(entry.subprocess, "call", return_value=0) as invoke, patch("builtins.print"):
            self.assertEqual(entry.main(), 0)
            command = invoke.call_args.args[0]
            self.assertEqual(command[command.index("--workload")+1], str(workload))
            self.assertNotIn("--reference-rom", command)
        config = json.loads(entry.DEFAULT.read_text())
        config.update(workload=workload.name, workload_info=entry.workload_info(workload),
                      binding=str(binding))
        summary, flags = entry.options(entry.DEFAULT, config=config)
        self.assertEqual(summary["workload"]["position"], 25)
        self.assertEqual(summary["workload"]["cap"], 11)
        self.assertEqual(flags[flags.index("--workload")+1], str(workload))
        config["workload_info"]["prompt_id"] = "stale"
        with self.assertRaisesRegex(ValueError, "workload changed"):
            entry.options(entry.DEFAULT, config=config)
        with self.assertRaisesRegex(ValueError, "replan"):
            entry.options(entry.DEFAULT, workload=workload)

    def test_sizing_rejects_cross_prompt_observations(self):
        workload = entry.DEFAULT.with_name("b10-workload.json")
        with self.assertRaisesRegex(ValueError, "matching route binding"):
            entry.options(entry.DEFAULT, workload=workload, sizing=True)
        with self.assertRaisesRegex(ValueError, "identity"):
            entry.options(entry.DEFAULT, workload=workload, sizing=True,
                          binding=entry.HERE / "v6_decision_inputs.json")
        with TemporaryDirectory() as directory:
            binding = Path(directory) / "other.json"
            for key, wrong in (("prompt_id", "same-length-other-tokens"), ("cap", 10)):
                info = entry.workload_info(workload)
                info[key] = wrong
                binding.write_text(json.dumps({"workload_info": info}))
                with self.assertRaisesRegex(ValueError, "identity"):
                    entry.options(entry.DEFAULT, workload=workload, binding=binding, sizing=True)
                with self.assertRaisesRegex(ValueError, "requires a workload"):
                    entry.options(entry.DEFAULT, binding=binding, sizing=True)

    def test_explicit_plan_links_once(self):
        with patch.dict(entry.os.environ, {"T64_PLAN": str(entry.DEFAULT)}), \
             patch.object(entry.sys, "argv", ["planner_build.py", "--final-map", "final.nm"]), \
             patch.object(entry.subprocess, "call", return_value=0) as invoke, \
             patch("builtins.print"):
            self.assertEqual(entry.main(), 0)
            self.assertIn(str(entry.HERE / "joint_guest_build.py"), invoke.call_args.args[0])
            self.assertNotIn("solve-link", invoke.call_args.args[0])
            flags = invoke.call_args.args[0]
            self.assertEqual(flags[flags.index("--final-map")+1], str(Path("final.nm").resolve()))
            self.assertNotIn("--mixed-link-scout", flags)

    def test_provisional_map_cannot_be_published_as_final(self):
        with patch.object(entry.sys, "argv", ["planner_build.py", "--bundle", str(entry.DEFAULT),
                                              "--scout", "sizing.nm", "--final-map", "final.nm"]), \
             patch("sys.stderr"), self.assertRaises(SystemExit):
            entry.main()

    def setUp(self):
        bundle = entry.DEFAULT
        paths = json.loads(bundle.read_text())['inputs']
        self.assertTrue(all((bundle.parent / path).resolve().is_relative_to(entry.REPO)
                            for path in paths.values()))
        self.docs = [json.loads((bundle.parent / paths[name]).read_text())
                     for name in ('placement', 'whole-schedule', 'token-waves', 'mixed-issue-plan')]

    def test_selection(self):
        self.assertEqual(entry.reconcile(*self.docs)['matrices'], len(self.docs[2]['waves']))
        self.docs[0]['selection']['index'] = -1
        self.assertRaisesRegex(ValueError, 'feasible', entry.reconcile, *self.docs)

    def test_display_scanout_accounting_in_bundle_receipt(self):
        summary, _ = entry.options(entry.DEFAULT)
        video = summary["video"]
        self.assertTrue(video["enabled"])
        self.assertEqual(video["active_from"], "lifecycle.display_init")
        self.assertEqual(video["active_through"], "terminal")
        self.assertEqual(video["shared_resource"], "rdram")
        self.assertEqual((video["width"], video["height"], video["bits"], video["buffers"]),
                         (320, 128, 16, 1))
        self.assertEqual(video["framebuffer_bytes"], 81920)
        self.assertEqual(video["nominal_scanout_bytes_per_frame"], 81920)
        self.assertIsNone(video["scanout_origin"])
        self.assertIsNone(video["bus_bytes"])
        self.assertIsNone(video["service_ticks"])

    def test_native_file_identity(self):
        from types import SimpleNamespace
        import joint_lifecycle
        inputs = json.loads(entry.DEFAULT.read_text())["inputs"]
        paths = {name: entry.DEFAULT.parent / path for name, path in inputs.items()}
        whole = self.docs[1]
        def bind():
            return joint_lifecycle.select(paths["lifecycle"], model_description=paths["model-description"],
                                          whole_schedule=SimpleNamespace(read_text=lambda: json.dumps(whole)),
                                          mixed_issue_plan=paths["mixed-issue-plan"])
        bind()
        native = [g for g in whole["groups"] if g["kind"] == "native"]
        req = next(g for g in native if g["relocation"] == "fixed")["requests"][0]
        req["lba"] += 1
        self.assertRaisesRegex(ValueError, "native LBA", bind)
        req["lba"] -= 1
        window = next(g for g in native if g["relocation"] == "window")
        window["rows"] = 100000
        self.assertRaisesRegex(ValueError, "exceeds the backing", bind)

    def test_action_order(self):
        self.docs[2]['waves'][0]['actions'].reverse()
        self.assertRaisesRegex(ValueError, 'action order', entry.reconcile, *self.docs)

    def test_link(self):
        self.docs[1]['layout'][1][0] += 64
        self.assertRaisesRegex(ValueError, 'landings', entry.reconcile, *self.docs)

    def test_packet(self):
        self.docs[2]['waves'][0]['packets'][0]['valid'] -= 1
        self.assertRaisesRegex(ValueError, 'transfer', entry.reconcile, *self.docs)


if __name__ == '__main__':
    unittest.main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
