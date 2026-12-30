"""Host-only binding checks. The existing V6 actions are loaded in place."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import planner_kernel_choices as pc
from v_kernel_choice import STOCK, PAIRED, FOLD, DIGESTS
from planner_producer import _dense_timing, _dense_comparison, _emit_text_placement
from token_inputs import TokenInputs


class TextPlacement(unittest.TestCase):
    def test_unpriced_controls(self):
        for offsets,incumbent,expected in (([0],32,0),([32],0,32),([32,0],0,0),([0,32],32,32)):
            files, audit = {}, {}
            offer = dict(allowed_offsets=offsets,incumbent_offset=incumbent,reservation=32)
            with patch("planner_producer.v6.save") as save:
                _emit_text_placement({"text_placement":offer},files,Path("out"),audit)
            target, doc = save.call_args.args
            self.assertEqual(files,{"text-placement":target})
            self.assertEqual(target,Path("out/text-placement.json"))
            self.assertEqual(doc,dict(schema="exec-down-v1",offset=expected,reservation=32,
                reason=("forced singleton" if len(offsets)==1 else "no activation prices, retained incumbent"),
                priced=False))
            self.assertEqual(audit["text_placement"]["offset"],expected)

    def test_missing_unknown_and_malformed_offers(self):
        files, audit = {}, {}
        with patch("planner_producer.v6.save") as save:
            _emit_text_placement({},files,Path("out"),audit)
            save.assert_not_called()
            self.assertEqual((files,audit),({},{}))
            offer = dict(reservation=32,allowed_offsets=[32,0],prices="unmatched.json")
            _emit_text_placement({"text_placement":offer},files,Path("out"),audit)
            self.assertEqual(audit["text_placement"]["offset"],0)
            self.assertFalse(audit["text_placement"]["priced"])
            for bad in (dict(allowed_offsets=[]),dict(allowed_offsets=[0,0]),dict(allowed_offsets=[16]),
                        dict(allowed_offsets=[False]),dict(incumbent_offset=64),dict(reservation=64)):
                with self.assertRaises(ValueError):
                    _emit_text_placement({"text_placement":dict(offer,**bad)},files,Path("out"),audit)


class DenseIncumbent(unittest.TestCase):
    def setUp(self):
        from test_joint_horizon import A
        self.nm = dict(buffer=(A,A+512), hp_second=(A+1024,A+1536),
                       jp_landing_arena=(A+1024,A+1600))
        self.inputs = SimpleNamespace(landing_count=2,offsets=None,read_only_arena=None,
                                      timing=lambda _: None)
        self.offer = dict(rom="measured",offset=64,early=True,margin_ticks=0)

    def run_table(self, early_cost, seconds=.5, eligible=True, provider=None, probe=False):
        from test_joint_horizon import stages, select_horizon
        from decision_evidence import winner
        envelopes,layouts = TokenInputs.landings(self.inputs,self.nm)
        stage = stages()[0]
        ram = replace(stage.wave.grants["rdram"],windows=layouts[0][1],align=64)
        wave = replace(stage.wave,grants=dict(stage.wave.grants,rdram=ram),
                       eligible=frozenset(["cmd1","cmd2","cmd3"] if eligible else []))
        stage = replace(stage,wave=wave,publish=(),precision=replace(stage.precision,
                        layouts=layouts,envelopes=envelopes,guards=((0,0),(0,0)),seconds=seconds))
        if probe:
            # Only +64 aliases the fixed CPU line in this synthetic trace.
            from codesign.tick_e2e.joint_precision import Access
            g = stage.precision.geometry
            hot = self.nm["jp_landing_arena"][0]+64+g.d_line*g.d_sets
            def trace(w,p,d):
                t = p.witness["cmd1.use"].start
                slot, = (s for i,op,_,s in d["actions"] if op=="USE" and i==1)
                for n,address in enumerate((hot,w.grants["rdram"].windows[slot][0],hot)):
                    yield Access(t+n,t+n+1,"R",address,4)
            stage = replace(stage,precision=replace(stage.precision,trace=trace))
        timing, admission = _dense_timing(self.inputs,self.nm,layouts,self.offer,
                                          bind_contact_prices=provider)
        if timing:
            timing = dict(timing,issues=(timing["early"],))
        result = select_horizon([stage],orders=((True,),(False,)),timing=timing,
                                share_dense=True,issue_costs=((0,early_cost),))
        self.assertIs(winner(result.audit),result.audit["rows"][result.audit["index"]])
        self.assertTrue(all("contact_trace" not in r for r in result.audit["rows"]))
        row = dict(role="q",layer=0,actions=result.waves[0][2]["actions"])
        return _dense_comparison(dict(audit=result.audit,waves=[row]),self.nm,self.offer,admission)

    def test_exposed_contact_reverses_address_only(self):
        # A controlled price per incremental miss, never a physical calibration.
        admitted = {}
        def provider(rows,origin):
            keys = [(r["program"],r["windows"],r["issues"],r["contact_trace"]) for r in rows]
            if not admitted:
                admitted.update((k,r["metrics"]["D_miss"]) for k,r in zip(keys,rows,strict=True))
                return None
            if set(keys)!=admitted.keys():
                return dict(reason="different action or landing")
            return dict(basis="controlled D_miss",exposed_contact_ticks=[
                (admitted[k]-admitted[keys[origin]])*rate for k in keys])

        def run(**params):
            return self.run_table(5,provider=provider,probe=True,**params)

        rate = 0
        unpriced = run()
        self.assertEqual(unpriced["selected"],self.run_table(5,probe=True)["selected"])
        self.assertEqual(run()["selected"]["offset"],64)
        rate = 7
        moved = run()
        self.assertEqual(moved["selected"]["offset"],0)
        self.assertEqual(moved["modeled_saving"],rate)
        self.assertEqual(moved["changed_actions"],[])
        for key in ("wall_ticks","exposed_issue_ticks","early_posts"):
            self.assertEqual(moved["selected"][key],unpriced["selected"][key])
        self.assertEqual(run(seconds=0)["selected"]["offset"],64)
        self.offer["margin_ticks"] = rate
        self.assertEqual(run()["selected"]["offset"],64)
        self.offer["margin_ticks"] = 0
        self.inputs.offsets = (64,0)
        self.assertEqual(run()["selected"]["offset"],0)
        self.assertFalse(run(eligible=False)["contact_prices"]["priced"])
        self.inputs.offsets = (64,)
        self.assertFalse(run()["contact_prices"]["priced"])

    def test_incomplete_contact_sets_stay_unpriced(self):
        for deltas in ((-1,),(-1,0,None,0),(-1,0,1,0),(-1,0,False,0),(-5000,0,0,0)):
            result = self.run_table(5,provider=lambda *_: dict(basis="test",exposed_contact_ticks=deltas))
            self.assertFalse(result["contact_prices"]["priced"])
            self.assertNotIn("exposed_contact_ticks",result["selected"])
            self.assertEqual(result["selected"]["offset"],64)
        with self.assertRaises(ValueError):
            self.run_table(5,provider={"exposed_contact_ticks":[-1,0,0,0]})

    def test_tie_timeout_and_faster_replacement(self):
        tie = self.run_table(0)
        self.assertEqual((tie["candidates"],tie["selected"]["offset"]),(4,64))
        self.assertEqual(tie["changed_actions"],[])
        self.assertEqual(tie["selected"]["early_posts"],3)
        self.assertIn("tie",tie["reason"])
        timeout = self.run_table(1000,seconds=0)
        self.assertEqual(timeout["selected"]["offset"],64)
        self.assertIn("timeout",timeout["reason"])
        faster = self.run_table(1000)
        self.assertEqual(faster["selected"]["offset"],0)
        self.assertFalse(faster["selected"]["early"])
        self.assertGreater(faster["modeled_saving"],0)
        self.assertEqual(faster["changed_actions"][0]["first"][1][1],"PI_ISSUE")
        self.assertTrue(faster["incumbent"]["early_permitted"])
        self.assertFalse(self.run_table(0,eligible=False)["selected"]["early"])

    def test_excluded_or_missing_does_not_expand_search(self):
        self.inputs.offsets = (0,)
        result = self.run_table(0)
        self.assertEqual(result["candidates"],2)
        self.assertIn("explicit offsets",result["reason"])
        self.inputs.offsets = None
        self.offer["offset"] = 128
        self.assertIn("outside",self.run_table(0)["reason"])
        self.offer = None
        self.assertIn("no relative",self.run_table(0)["reason"])


class RouterLanding(unittest.TestCase):
    nm = ("800a3000 00010840 b jp_landing_arena\n"
          "800a33c0 00010000 B hp_second\n"
          "80323f80 00019a00 b buffer\n")
    grant = (0x800cafc0,0x800d81c0)

    def setUp(self):
        self.scout = pc.symbols(self.nm)
        self.position = SimpleNamespace(arena=self.scout["jp_landing_arena"],
                                        landing=(0x800a3700,0x800b3700))
        self.memory = SimpleNamespace(count=2)

    def test_only_move_prelink_alias(self):
        from router_choice_v6 import _planned_symbols
        from joint_precision_v8 import verify_link
        landing = pc._router_landing(self.scout, self.position, self.memory, self.grant)
        self.assertEqual(_planned_symbols(self.scout,landing)["hp_second"],self.position.landing)
        self.assertEqual(self.scout,pc.symbols(self.nm))
        with self.assertRaisesRegex(ValueError,"differs"):
            verify_link(self.nm,self.position)
        verify_link(self.nm.replace("800a33c0","800a3700"),self.position)

    def test_no_grant_missing_symbol_or_single_landing(self):
        for symbol in self.scout:
            if symbol != "buffer":
                incomplete = {k:v for k,v in self.scout.items() if k!=symbol}
                self.assertIsNone(pc._router_landing(incomplete,self.position,self.memory,self.grant))
        self.assertIsNone(pc._router_landing(self.scout,self.position,self.memory,None))
        self.memory.count = 1
        self.assertIsNone(pc._router_landing(self.scout,self.position,self.memory,self.grant))

    def test_moved_arena_and_out_of_range_landing(self):
        from router_choice_v6 import _planned_symbols
        self.position.landing = (0x800a3880,0x800b3880)
        with self.assertRaisesRegex(ValueError,"outside"):
            _planned_symbols(self.scout,pc._router_landing(
                self.scout,self.position,self.memory,self.grant))
        self.position.arena = (0x800a3800,0x800b4040)
        with self.assertRaisesRegex(ValueError,"arena"):
            pc._router_landing(self.scout,self.position,self.memory,self.grant)


class KernelBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent / "development/v6"
        paths = {k:root/p for k,p in pc._read(root/"bundle.json")["inputs"].items()}
        cls.program = pc._read(paths['imem-plan'])
        cls.model = pc._read(paths["model-description"])
        cls.waves = pc._read(paths["token-waves"])
        cls.whole = pc._read(paths["whole-schedule"])
        homes = pc._read(paths["precision-plan"])["homes"]
        cls.memory = pc.Memory.bind(cls.waves["memory"], cls.whole["layout"],
            SimpleNamespace(arena=tuple(homes["jp_landing_arena"]), landing=tuple(homes["hp_second"])))
        cls.split = pc._read(paths["split-schedule"])
        cls.schedule = paths["split-schedule"]
        cls.cold = paths["cold-schedule"]
        cls.workload = pc.default_workload()
        cls.table = [0x80090000,0x80090400]
        cls.nm = "80090000 00000400 r tb_pk_value_parts\n"

    def test_q6h_emits_only_admitted_plan(self):
        from contextlib import nullcontext
        from io import StringIO
        root = Path(__file__).parent / "development/v6"
        inputs = {k:root/v for k,v in pc._read(root/"bundle.json")["inputs"].items()}
        written = {}

        def capture(path, mode="r", *args, **kwargs):
            if mode != "x":
                return open(path, mode, *args, **kwargs)
            written[path.name] = StringIO()
            return nullcontext(written[path.name])

        def emit(**extra):
            opts = dict(prompt=len(self.workload.prompt), steps=self.workload.cap, **extra)
            audit = {}
            written.clear()
            with patch.object(Path, "open", capture):
                pc.bind_kernel_choices(files=dict(inputs), options=dict(kernel_options=opts),
                    link=inputs["imem-plan"].parent/"link.nm", out=root, audit=audit)
            return json.loads(written["kernel-choices.json"].getvalue()), audit["kernels"]["basis"]

        with patch("plan_measurements.select_q6h", autospec=True) as select:
            stock, basis = emit()
            select.assert_not_called()
            self.assertNotIn("q6h", stock)
            self.assertNotIn("q6h", basis)
            offer = {"live":[]}
            select.return_value = None, {"reason":"no applicable price"}
            unavailable, basis = emit(q6h=offer)
            self.assertEqual(basis["q6h"], select.return_value[1])
            self.assertEqual(unavailable, stock)
            plan = {"epochs":[5, 7], "live":[]}
            select.return_value = plan, {"reason":"fixture"}
            selected, basis = emit(q6h=offer)
            self.assertEqual(selected, dict(stock, q6h=plan))
            self.assertEqual(basis["q6h"], select.return_value[1])
            self.assertEqual(select.call_count, 2)
            request = select.call_args.kwargs
            for key, expected in dict(offer=offer, program=dict(self.program, v_kernel=STOCK),
                    description=self.model, workload=self.workload, split=self.split, whole=self.whole,
                    linked=(inputs["imem-plan"].parent/"link.nm").read_text()).items():
                self.assertTrue(request[key] == expected, key)
            select.side_effect = ValueError("invalid offer")
            with self.assertRaisesRegex(ValueError, "invalid offer"):
                emit(q6h={"live":False})

    def test_warm_router(self):
        from joint_warm_router import bind, PADDED
        base = self.memory.layout[0][0]
        grant = [base, base + PADDED]
        view = dict(mode="view", grant=grant)
        groups = self.whole["groups"]
        group = next(g for g in groups if g["role"] == "router")
        scratch = group["requests"][0]["ram"] - 64
        nm = f"{base:08x} 00019a00 b buffer\n{scratch:08x} 00010080 b scratch\n"

        def choose(offer, *, cap=3, sizing=False, linked=nm, whole=self.whole):
            return pc._warm_router(offer, workload=SimpleNamespace(cap=cap), description=self.model,
                whole=whole, linked=linked, memory=self.memory, sizing=sizing)

        scout = choose(dict(mode="view"), sizing=True)
        self.assertEqual(scout, {"mode":"view","steps":3})
        with self.assertRaises(ValueError):
            bind(scout, cap=3, sizing=False, nm=nm)
        self.assertEqual(choose(dict(mode="copy"), cap=11), {"mode":"copy","steps":11})
        self.assertEqual(choose(view), dict(view, steps=3))
        self.assertEqual(choose(view, cap=11), dict(view, steps=11))
        self.assertNotIn("steps", view)
        for bad in (dict(mode="copy", grant=grant), dict(mode="view"), dict(view, steps=11),
                    dict(view, grant=[base,grant[1]-64]), dict(view, grant=[base+64,grant[1]+64])):
            with self.assertRaises(ValueError):
                choose(bad)
        with self.assertRaises(ValueError):
            choose(view, sizing=True)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            choose(view, linked=nm+f"{base+65536:08x} 00000040 b active\n")
        with self.assertRaisesRegex(ValueError, "linked buffer"):
            choose(view, linked=nm.replace("00019a00", "00010000"))
        for update in (dict(requests=[dict(p,lba=p["lba"]+1) for p in group["requests"]]),
                       dict(bootstrap=True), dict(actions=group["actions"][:-1])):
            with self.assertRaises(ValueError):
                choose(view, whole=dict(self.whole, groups=[
                    dict(g, **update) if g is group else g for g in groups]))

    def bind(self, kernel, *, schedule=None, nm=None, prior=None, **opts):
        program = dict(v_kernel=kernel)
        if kernel == FOLD:
            program.update(v_fold_table=self.table)
        memory = dict(self.waves["memory"])
        if prior:
            memory["read_only_arena"] = prior
        return pc._value(opts,program,self.model,schedule or self.split,self.cold,
                         dict(self.waves,memory=memory),self.workload,list(self.waves["layout"]),
                         self.nm if nm is None else nm)

    def test_unpriced_preserves_admitted_incumbent(self):
        for kernel in (STOCK, PAIRED, FOLD):
            selected, split, _ = self.bind(kernel,prior=self.table)
            self.assertEqual(selected["v_kernel"],kernel)
            self.assertEqual(selected.get("v_fold_table"),self.table if kernel==FOLD else None)
            self.assertIs(split,self.split)
        selected,_,_ = self.bind(FOLD,prior=self.table,v_policy="stock")
        self.assertEqual(selected,dict(v_kernel=STOCK))

    def test_table_requires_both_plan_and_link(self):
        for kw in (dict(),dict(prior=self.table,v_arena=None),
                   dict(prior=self.table,v_arena=[0x80091000,0x80091400]),
                   dict(prior=self.table,nm=""),dict(prior=self.table,nm=self.nm+"80090200 00000010 B live\n")):
            self.assertEqual(self.bind(FOLD,**kw)[0],dict(v_kernel=STOCK))

    def test_invalid_fold_without_evidence_relinks_stock(self):
        import joint_imem_v8 as imem
        selected, split, info = self.bind(FOLD, prior=self.table, nm="")
        self.assertIn("stock requires ordinary relink", info["reason"])
        self.assertIs(split, self.split)
        class Plan:
            def read_text(self):
                return json.dumps(dict(KernelBinding.program, **selected))
        bound = imem.load(Plan(), self.model)
        self.assertEqual(bound.v_kernel, STOCK)
        self.assertIsNone(bound.v_fold_table)

    def test_selected_schedule_and_changed_prices(self):
        evidence = {k:dict(ordered=True,linked_zhash=d) for k,d in DIGESTS.items()}
        evidence[FOLD].update(fold_linked=True,fold_symbol=self.table[0])
        proof = dict(evidence=evidence,occupied=[[0x80010000,0x80020000]],
                     schedules={"base":str(self.schedule.resolve())})
        rows = [dict(value_kernel=k,schedule="base",kernel_ticks=t,sd_ticks=1,pi_ticks=2,other_ticks=3)
                for k,t in ((STOCK,300),(PAIRED,200),(FOLD,100))]
        read = pc._read
        def inputs(path):
            if str(path)=="prices":
                return dict(fitted=dict(candidates=rows))
            return proof if str(path)=="proof" else read(path)
        opts = dict(v_prices="prices",v_evidence="proof",v_arena=self.table)
        with patch.object(pc,"_read",side_effect=inputs):
            self.assertEqual(self.bind(STOCK,**opts)[0]["v_kernel"],FOLD)
            rows[2]["kernel_ticks"] = 400
            self.assertEqual(self.bind(STOCK,**opts)[0]["v_kernel"],PAIRED)
            rows[0]["kernel_ticks"] = 1
            self.assertEqual(self.bind(PAIRED,**opts)[0]["v_kernel"],STOCK)
            chosen, _, record = self.bind(FOLD,prior=self.table,nm="",**opts)
            self.assertEqual(chosen,dict(v_kernel=STOCK))
            self.assertIn(STOCK+" requires ordinary relink",record["reason"])
            unmatched = dict(self.split,active_demand=True)
            self.assertEqual(self.bind(PAIRED,schedule=unmatched,**opts)[0]["v_kernel"],PAIRED)
            rows.pop(1)
            proof["schedules"]["t4"] = "not-present"
            selected,_,info = self.bind(PAIRED,**opts)
            self.assertEqual(selected["v_kernel"],PAIRED)
            self.assertEqual(info["reason"],"unpriced incumbent retained")
            self.assertIn("incomplete price",info["rejected"][PAIRED+"/base"])
            self.assertEqual(info["rejected"]["t4"],"schedule file missing")
            self.assertEqual(info["rejected"]["t5"],"no schedule offered")

    def test_ap_skips_unjoined_schedule(self):
        for whole in (dict(rolling_pages=[0]),dict(rolling_pages=[0]*4,matrix_handoffs=[1])):
            self.assertIsNone(pc._prep({},self.split,None,None,None,None,None,whole,True)[0])


# Author · Console active_runtime · Codex GPT-6 · session ID unavailable

