"""Exercise the observed wire and derive its counts from the development plan."""
import json
import unittest

import joint_whole_v6_receipt as whole
from joint_placement_receipt import placement_pin
from mixed_issue_receipt import _program
import plan_observation as observe
import planner_build
from test_joint_decision_receipt import sample as decision


def sample(tokens=(31928, 21661, 25, 7)):
    raw = decision(tokens, landings=2).replace("TBDL", "TBDS")
    rows = raw.replace("tbdl29", "tbds29").replace("5442444c", "54424453").splitlines()
    rows.insert(2, "TBDS,PLAN_ARM,grants=1")
    at = next(i for i, r in enumerate(rows) if r.startswith("TBDS,DCACHE,"))
    snapshots = ["TBDS,PLAN_DONE,events=17"]
    for i in range(len(tokens)+1):
        snapshots.append(f"TBDS,GRANTS,i={i},native=2,native_bytes=1536,compound=0,compound_bytes=0")
        for expert, count, early, size in ((0, 692, 581, 32305664), (1, 896, 768, 23724032)):
            if i != 1:
                count = early = size = 0
            snapshots.append(f"TBDS,ISSUE,i={i},expert={expert},sd={count},early={early},"
                             f"bytes={size},ready={count},pi={count},joined={count},"
                             f"used={count},released={count},kept={count}")
    return "\n".join(rows[:at]+snapshots+rows[at:])+"\n"


def early_wire(serial):
    rows = serial.splitlines()
    for i, row in enumerate(rows):
        if row.startswith("TBDS,RPI,"):
            n = int(row.split("busy_join=")[1].split(",")[0])
            early = 26 * (n // 28)
            rows[i] = (row.replace("early=0", f"early={early}")
                       .replace("busy_use=0", f"busy_use={early}")
                       .replace("busy_release=0", f"busy_release={early}")
                       .replace("ready_before_use=0", "ready_before_use=1"))
    return "\n".join(rows) + "\n"


def signed_wire(control):
    # The selected page replaces all HALF epochs. The head still loads once.
    signed = "\n".join(row for row in control.splitlines() if not (
        row.startswith("TBDS,IMEM,") and ",id=2," in row))
    signed = (signed.replace("id=3,load=1,reuse=307,ticks=1",
                             "id=3,load=76,reuse=5800,ticks=76", 1)
              .replace("id=3,load=1,reuse=307,ticks=1", "id=3,load=25,reuse=571,ticks=25")
              .replace("0ad28351", "fbf07136").replace("25e5757f", "e7406c7f"))
    return signed


class Observation(unittest.TestCase):
    def test_first_down_follows_actual_bypass(self):
        phases = [{}, {}, {"operators": {"down": {"sd": 7}}}]
        result = dict(phases=phases, waves=[dict(phase=1, layer=2, bypass=1),
                                          dict(phase=2, layer=2, bypass=8)])
        row = dict(i=2, l=2, e=3, w=0, n=37, status=1, seq=16, head=20, sd=7)
        observe._check_first_down(result, [row])
        for rows in ([], [row, row], [dict(row, e=4)], [dict(row, n=53)],
                     [dict(row, status=5)], [dict(row, sd=8)], [dict(row, head=21)]):
            with self.assertRaises(ValueError):
                observe._check_first_down(result, rows)

    def test_split_requires_the_selected_guarded_placement(self):
        rows = sample().splitlines()
        positions = [i for i, row in enumerate(rows) if row.startswith("TBDS,PLACE,")]
        first, second = positions[:2]
        a, b = (rows[i].split(",base=", 1) for i in (first, second))
        rows[first] = a[0] + ",base=" + b[1]
        rows[second] = b[0] + ",base=" + a[1]
        pin = placement_pin(["TBJP," + rows[i][5:] for i in positions])

        def decode(selected=None):
            return observe._join(
                rows, 17, lambda body: whole._split(body, True, observe.OBSERVED_ROM,
                                                    placement_pin=selected),
                (692, 581), dict.fromkeys(range(12), (28, 24)),
            )

        with self.assertRaisesRegex(ValueError, "layout differs"):
            decode()
        result = decode(pin)
        self.assertEqual(result["placement"]["pin"], pin)
        first_wave = next(i for i, row in enumerate(rows) if row.startswith("TBDS,WAVE,"))
        rows[first_wave] = rows[first_wave].replace(",q=3,", ",q=4,")
        with self.assertRaisesRegex(ValueError, "slot count"):
            decode(pin)

    def test_25_token_prefill_through_session_and_imem(self):
        digits = "0123456789abcdefghijklmnop"
        rows = sample((7,)).splitlines()
        waves = []
        for j, row in enumerate(rows):
            if row.startswith("TBDS,WAVE,i=1,"):
                prefix, encoded = row.rsplit(",fan=", 1)
                layer = len(waves)
                fanout = [int(c, 36) for c in encoded]
                if layer < 11:
                    for expert in sorted(range(24), key=lambda e: (-fanout[e], e))[:4]:
                        fanout[expert] += 2
                    rows[j] = prefix + ",fan=" + "".join(digits[n] for n in fanout)
                waves.append(dict(layer=layer, fanout=fanout))
            elif row.startswith("TBDS,IDS,"):
                rows[j] = row.replace("setup=", "".join(f"t{i}=0," for i in range(4, 12)) + "setup=")
            elif row.startswith("TBDS,END,"):
                rows[j] = row.replace("prompt=23", "prompt=25")
            elif row.startswith("TBDS,PROJ,i=1,"):
                rows[j] = row.replace("djobs=12192", "djobs=13248").replace("ajobs=8304", "ajobs=9024")
            elif row.startswith("TBDS,MIX,i=1,"):
                rows[j] = row.replace("projects=16256", "projects=17664")
        counts, drains, digest = _program(waves, True, prompt=25)
        early = sum(26 * (sum(n > 0 for n in waves[layer]["fanout"]) - 3)
                    for layer in (0, 3, 6, 9, 10, 11))
        for j, row in enumerate(rows):
            if row.startswith("TBDS,IMEM,i=1,"):
                page = int(row.split(",")[3].split("=")[1])
                load, reuse = counts[page]
                rows[j] = f"TBDS,IMEM,i=1,id={page},load={load},reuse={reuse},ticks={load}"
            elif row.startswith("TBDS,IMEM_END,i=1,"):
                rows[j] = f"TBDS,IMEM_END,i=1,drain={drains},hash={digest}"
            elif row.startswith("TBDS,RPI,i=1,"):
                groups = int(row.split(",slot0=")[1].split(",")[0]) // 14
                rows[j] = (row.replace("early=0", f"early={early}")
                           .replace("busy_use=0", f"busy_use={early}")
                           .replace(f"busy_join={groups * 28}", f"busy_join={groups * 28 - early}")
                           .replace("ready_before_use=0", "ready_before_use=1"))

        def decode(prompt):
            fixture = observe.TOKEN_VO_B10_FIXTURE if prompt == 25 else observe.TOKEN_VO_FIXTURE
            return observe.validate(rows, fixture=fixture, rom_zhash=observe.TOKEN_ROMS[fixture])

        result = decode(25)
        self.assertEqual((result["ids"]["prefill"], result["ids"]["steps"]), (7, 0))
        self.assertEqual(sum(sum(w["fanout"]) for w in result["waves"]), 276 * 4)
        self.assertEqual(result["phases"][1]["projection"]["ajobs"], 9024)
        with self.assertRaises(ValueError):
            decode(23)
        with self.assertRaisesRegex(ValueError, "fixture and linked ROM disagree"):
            observe.validate(rows, fixture=observe.TOKEN_VO_B10_FIXTURE,
                             rom_zhash=observe.TOKEN_ROMS[observe.TOKEN_VO_FIXTURE])

        # The frozen layouts start all 26 eligible bypass transfers per expert.
        # This synthetic prefill has a 32-slot PLACE table and stops immediately.
        for i, row in enumerate(rows):
            if row.startswith("TBDS,RPI,i=1,"):
                groups = int(row.split(",slot0=")[1].split(",")[0]) // 14
                rows[i] = (row.replace(f"early={early}", f"early={26 * groups}")
                           .replace(f"busy_use={early}", f"busy_use={26 * groups}")
                           .replace(f"busy_join={28 * groups - early}", f"busy_join={2 * groups}"))
            elif row.startswith("TBDS,ISSUE,i=1,"):
                rows[i] = row.replace("early=581,", "early=641,").replace("early=768,", "early=832,")
        def frozen(name, pin):
            return observe.validate(rows, fixture=name, rom_zhash=pin)
        control, prefix = observe.B10_CONTROL, observe.B10_PREFIX
        pins = observe.B10_RETENTION
        answer = frozen(control, pins[control])
        self.assertEqual((answer["offset"], answer["ids"]["steps"]), (0x480, 0))
        with self.assertRaisesRegex(ValueError, "layout differs"):
            frozen(prefix, pins[prefix])
        common = observe.B10_COMMON_CONTROL
        self.assertEqual(frozen(common, pins[common]), dict(answer, rom_zhash=pins[common]))
        with self.assertRaisesRegex(ValueError, "layout differs"):
            frozen(observe.B10_COMMON_PREFIX, pins[observe.B10_COMMON_PREFIX])
        for name in (prefix, common, None, observe.TOKEN_VO_B10_FIXTURE):
            with self.assertRaisesRegex(ValueError, "fixture and linked ROM disagree"):
                frozen(name, pins[control])

    def test_b18_common_retention(self):
        wire = (early_wire(sample()).replace("early=581,", "early=641,")
                .replace("early=768,", "early=832,").replace("overlap=336,", "overlap=372,"))
        name, other = observe.B18_COMMON_CONTROL, observe.B18_COMMON_PREFIX
        pin = observe.B18_RETENTION[name]
        answer = observe.validate(wire, fixture=name, rom_zhash=pin)
        self.assertEqual((answer["ids"]["steps"], answer["offset"]), (3, 0x480))
        for wrong in (observe.B10_COMMON_CONTROL, other, None):
            with self.assertRaisesRegex(ValueError, "fixture and linked ROM disagree"):
                observe.validate(wire, fixture=wrong, rom_zhash=pin)
        with self.assertRaisesRegex(ValueError, "layout differs"):
            observe.validate(wire, fixture=other, rom_zhash=observe.B18_RETENTION[other])

    def test_streaming_matches_selected_program(self):
        summary, _ = planner_build.options(planner_build.DEFAULT)
        split = json.loads((planner_build.DEFAULT.parent / "whole_split.json").read_text())
        for ids in ((7,), (31928, 7), (31928, 21661, 25, 7)):
            with self.subTest(ids=ids):
                raw = sample(ids)
                result = observe.validate(raw, rom_zhash=observe.OBSERVED_ROM)
                self.assertEqual(result, observe.reconcile(
                    raw, split, events=summary["lifecycle_events"],
                    decode=lambda lines: whole._split(lines, True, observe.OBSERVED_ROM)))
                self.assertEqual(result["phases"][1]["issued"]["expert"]["early"], 768)

    def test_rolling_issue_is_bound_to_the_selected_binary(self):
        serial = sample()
        active = early_wire(serial)
        result = observe.validate(active, rom_zhash=observe.LOOKAHEAD_ROM)
        self.assertEqual(result["phases"][1]["rpi"]["early"], 26 * 118)
        for fixture, pin in observe.BANK_ROMS.items():
            with self.subTest(fixture=fixture):
                bank = observe.validate(active, rom_zhash=pin, fixture=fixture)
                self.assertEqual(bank, dict(result, rom_zhash=pin, offset=0))
                other, = set(observe.BANK_ROMS.values()) - {pin}
                with self.assertRaises(ValueError):
                    observe.validate(active, rom_zhash=other, fixture=fixture)
                with self.assertRaises(ValueError):
                    observe.validate(serial, rom_zhash=pin, fixture=fixture)
        for fixture, pin, offset in (
                (observe.Q6SCHED_FIXTURE, observe.Q6SCHED_ROM, 0x700),
                (observe.Q6EQUAL_FIXTURE, observe.Q6EQUAL_ROM, 0x700),
                (observe.IMEM_DMA_FIXTURE, observe.IMEM_DMA_ROM, 0x700),
                (observe.IMEM_PAIR_FIXTURE, observe.IMEM_PAIR_ROM, 0x700),
                (observe.QI_PAIR_FIXTURE, observe.QI_PAIR_ROM, 0x700),
                (observe.FULL_PAIR_FIXTURE, observe.FULL_PAIR_ROM, 0x300),
                (observe.PHASE800_FIXTURE, observe.PHASE800_ROM, 0x800)):
            with self.subTest(fixture=fixture):
                self.assertEqual(observe.validate(active, rom_zhash=pin, fixture=fixture),
                                 dict(result, rom_zhash=pin, offset=offset))
                with self.assertRaises(ValueError):
                    observe.validate(active, rom_zhash=observe.BOTH_ROM, fixture=fixture)
                with self.assertRaises(ValueError):
                    observe.validate(active, rom_zhash=pin, fixture=None)
        with self.assertRaises(ValueError):
            observe.validate(active, rom_zhash=observe.IMEM_PAIR_ROM, fixture=observe.IMEM_DMA_FIXTURE)
        with self.assertRaises(ValueError):
            observe.validate(active, rom_zhash=observe.IMEM_DMA_ROM, fixture=observe.IMEM_PAIR_FIXTURE)
        for pin in (observe.QI_ROM, observe.SD_ROM, observe.BOTH_ROM):
            with self.subTest(pin=pin):
                self.assertEqual(observe.validate(active, rom_zhash=pin), dict(result, rom_zhash=pin))
                with self.assertRaises(ValueError):
                    observe.validate(serial, rom_zhash=pin)
        with self.assertRaises(ValueError):
            observe.validate(serial, rom_zhash=observe.LOOKAHEAD_ROM)
        with self.assertRaises(ValueError):
            observe.validate(active, rom_zhash=observe.OBSERVED_ROM)

    def test_queue_profiles(self):
        from unittest.mock import patch
        profiles = {observe.PARTIAL_FIXTURE: observe.PARTIAL_ROM, **observe.QUEUE_ROMS}
        with patch.object(observe, "decode_dense_backing") as decode:
            for name, pin in profiles.items():
                observe.validate([], fixture=name, rom_zhash=pin)
                decode.assert_called_once_with(
                    [], physical=True, rom_zhash=pin, placement_pin=observe.PARTIAL_PLACEMENT,
                    offset=0x480, early_pi=(26,)*12, suffix_early=(11,)*12,
                    expert_prefix=dict.fromkeys(range(12), (16, 15)), q6_down=False)
                decode.reset_mock()
                for other in [None, *profiles]:
                    if other != name:
                        with self.assertRaises(ValueError):
                            observe.validate([], fixture=other, rom_zhash=pin)
                decode.assert_not_called()

    def test_matched_queue_witness(self):
        from unittest.mock import patch
        for name, (pin, active) in observe.QUEUE_PAIR.items():
            mask = (1 << active)-1
            row = f"TBDS,QUEUE,active={active},mask={mask},peak={active}"
            edges = ["TBDS,RPI,i=4", "TBDS,SESSION_EDGE,i=0"]
            wire = [edges[0], row, edges[1]]
            with patch.object(observe, "decode_dense_backing", return_value={}) as decode:
                result = observe.validate(wire, fixture=name, rom_zhash=pin)
                self.assertEqual(result["queue"], dict(active=active, mask=mask, peak=active))
                self.assertEqual(decode.call_args.args[0], edges)
                self.assertEqual(decode.call_args.kwargs["q6_down"], name in observe.Q6D_QUEUE_PAIR)
                for other in observe.QUEUE_PAIR:
                    if other != name:
                        with self.assertRaises(ValueError):
                            observe.validate(wire, fixture=other, rom_zhash=pin)
                for invalid in (edges, [row, *edges], [edges[0], row, row, edges[1]],
                                [edges[0], row.replace(f"mask={mask}", "mask=3"), edges[1]],
                                [edges[0], row.replace(f"peak={active}", "peak=1"), edges[1]]):
                    with self.assertRaises(ValueError):
                        observe.validate(invalid, fixture=name, rom_zhash=pin)
                with self.assertRaises(ValueError):
                    observe.validate(wire, fixture=name, rom_zhash=observe.PARTIAL_ROM)

    def test_queue_reservation(self):
        from joint_queue_v8 import envelope
        full = dict(image="model", rolling_pages=list(range(8)), rolling_domain={"grants": []})
        for count in (4, 8):
            selection = dict(full, rolling_pages=list(range(count)))
            self.assertEqual(envelope(selection, full), full["rolling_pages"])
        for change in (dict(image="unrelated"), dict(rolling_pages=[0, 1, 2, 4]),
                       dict(rolling_domain={}), dict(rolling_pages=[0, 1])):
            with self.assertRaises(ValueError):
                envelope(dict(full, **change), full)

    def test_whole_signed_queue(self):
        wire = signed_wire(early_wire(sample()))
        for name, (pin, active) in observe.Q6D_FULL_QUEUE.items():
            if name in observe.Q6D_T5 or name in observe.Q6D_VALUE or name in observe.Q6D_SELECTED:
                continue
            witness = f"TBDS,QUEUE,active={active},mask={(1 << active)-1},peak={active}"
            rows = wire.replace("TBDS,SESSION_EDGE,", witness + "\nTBDS,SESSION_EDGE,", 1)
            result = observe.validate(rows, fixture=name, rom_zhash=pin)
            self.assertEqual(result["queue"]["active"], active)
            self.assertEqual(result["offset"], 0 if name == "tinybrain-qw-handoff-zero" else 0x700)
            self.assertEqual(result["rom_zhash"], pin)
            for invalid in (wire, rows.replace(witness, witness + "\n" + witness),
                            rows.replace(f"peak={active}", "peak=1")):
                with self.assertRaises(ValueError):
                    observe.validate(invalid, fixture=name, rom_zhash=pin)
            with self.assertRaises(ValueError):
                observe.validate(rows, fixture=observe.Q6D_FIXTURE, rom_zhash=pin)

    def test_value_phase_windows(self):
        for name, (pin, mode) in observe.Q6D_VALUE.items():
            for tokens in ((7,), (31928, 21661, 25, 7)):
                wire = signed_wire(early_wire(sample(tokens)))
                # Give the synthetic one-tick warm attention window a nested body.
                for i in range(2, len(tokens)+1):
                    wire = wire.replace(f"TBDS,OP,i={i},op=0,wall=61,", f"TBDS,OP,i={i},op=0,wall=60,")
                    wire = wire.replace(f"TBDS,OP,i={i},op=3,wall=1,", f"TBDS,OP,i={i},op=3,wall=2,")
                rows = [f"TBDS,VALUE,mode={mode},i={i},matrices=12,bands=48,"
                        f"jobs={1104 if i == 1 else 48},body=1,total=2"
                        for i in range(1, len(tokens)+1)]
                wire = wire.replace("TBDS,SESSION_EDGE,", "\n".join(rows) +
                                    "\nTBDS,QUEUE,active=4,mask=15,peak=4\nTBDS,SESSION_EDGE,", 1)
                result = observe.validate(wire, fixture=name, rom_zhash=pin)
                self.assertEqual(len(result["value"]), len(tokens))
                for before, after in ((rows[0]+"\n", ""), ("bands=48", "bands=47"),
                                      ("jobs=1104", "jobs=48"), ("body=1,total=2", "body=3,total=2"),
                                      ("body=1,total=2", "body=1,total=3"),
                                      (f"mode={mode},", "mode=9,")):
                    with self.assertRaises(ValueError):
                        observe.validate(wire.replace(before, after, 1), fixture=name, rom_zhash=pin)

    def test_selected_queue(self):
        for name, (pin, dense, expert) in observe.Q6D_SELECTED.items():
            base = signed_wire(early_wire(sample())).replace(
                "TBDS,SESSION_EDGE,", "TBDS,QUEUE,active=4,mask=15,peak=4\nTBDS,SESSION_EDGE,", 1)
            rows = base.replace("sd=896,early=768,", f"sd=896,early={32*expert},").replace(
                "sd=692,early=581,", f"sd=692,early={dense},")
            result = observe.validate(rows, fixture=name, rom_zhash=pin)
            self.assertEqual(result["queue"]["active"], 4)
            self.assertFalse({"t4", "t5", "value"}.intersection(result))
            for wrong in (rows.replace(f"sd=692,early={dense},", "sd=692,early=0,"),
                          rows.replace(f"sd=896,early={32*expert},", "sd=896,early=0,")):
                with self.assertRaises(ValueError):
                    observe.validate(wrong, fixture=name, rom_zhash=pin)
            with self.assertRaises(ValueError):
                observe.validate(rows, fixture=name, rom_zhash=observe.Q6D_FIXTURE)

    def test_t5_prefill_boundaries(self):
        for name, (pin, states) in observe.Q6D_T5.items():
            wire = signed_wire(early_wire(sample()))
            if states == 16:
                wire = wire.replace("sd=896,early=768,", "sd=896,early=832,")
            rows = []
            if name in observe.Q6D_T4:
                mode = observe.Q6D_T4[name][1]
                if mode & 1:
                    wire = wire.replace("sd=692,early=581,", "sd=692,early=641,")
                early = 2147483647 if mode & 1 else 2012706687
                for l in range(12):
                    qo = 12 if l == 11 else 276
                    rows.append(f"TBDS,T4,mode={mode},l={l},joined=4294967295,used=4294967295,"
                                f"released=4294967295,early={early},q={qo},k=92,v=92,o={qo}")
            slot = 0
            for layer, (gate, down, n) in enumerate(observe._T5_BANDS):
                for expert in range((3,3,3,3,2,2,3,2,2,3,3,3)[layer]):
                    for band, lba, sectors in ((7, gate+224+448*expert, 56),
                                               (23, down+8*n+12*n*expert, n)):
                        post = 2 if states == 16 else 10
                        rows.append(f"TBDS,T5,states={states},slot={slot},l={layer},e={expert},"
                                    f"band={band},lba={lba},n={sectors},join=4294967294,"
                                    f"post={post},use=4,release=8")
                    slot += 1
            if name in observe.Q6D_VC:
                for i in range(1, 5):
                    if i > 1:
                        wire = wire.replace(f"TBDS,OP,i={i},op=0,wall=61,", f"TBDS,OP,i={i},op=0,wall=60,")
                        wire = wire.replace(f"TBDS,OP,i={i},op=3,wall=1,", f"TBDS,OP,i={i},op=3,wall=2,")
                    rows.append(f"TBDS,VALUE,mode=2,i={i},matrices=12,bands=48,"
                                f"jobs={1104 if i == 1 else 48},body=1,total=2")
            wire = wire.replace("TBDS,SESSION_EDGE,", "\n".join(rows) +
                                "\nTBDS,QUEUE,active=4,mask=15,peak=4\nTBDS,SESSION_EDGE,", 1)
            result = observe.validate(wire, fixture=name, rom_zhash=pin)
            self.assertEqual(len(result["t5"]), 64)
            if name in observe.Q6D_VC:
                self.assertEqual(len(result["value"]), 4)
                for bad in (wire.replace("VALUE,mode=2", "VALUE,mode=1", 1),
                            wire.replace(rows[-1]+"\n", "")):
                    with self.assertRaises(ValueError):
                        observe.validate(bad, fixture=name, rom_zhash=pin)
            if name in observe.Q6D_T4:
                self.assertEqual(len(result["t4"]), 12)
                for before, after in (("q=12,", "q=276,"), ("v=92,o=12", "v=4,o=12"),
                                      ("joined=4294967295", "joined=2147483647"),
                                      (f"early={early},", f"early={early ^ 128},"),
                                      (f"mode={mode},", f"mode={mode ^ 2},"),
                                      ("sd=692,early=", "sd=692,early=9")):
                    with self.assertRaises(ValueError):
                        observe.validate(wire.replace(before, after, 1), fixture=name, rom_zhash=pin)
            for bad in (wire.replace(rows[0]+"\n", ""), wire.replace(rows[1], rows[0]),
                        wire.replace("lba=16194808", "lba=16194809"),
                        wire.replace("use=4,release=8", "use=9,release=8"),
                        wire.replace("join=4294967294", "join=4294967296"),
                        wire.replace("n=53,join=", "n=37,join="),
                        wire.replace("post=2,", "post=10,") if states == 16
                        else wire.replace("post=10,", "post=2,")):
                with self.assertRaises(ValueError):
                    observe.validate(bad, fixture=name, rom_zhash=pin)

    def test_down_preparation_control_and_early_stop(self):
        for mode in (0, 1):
            for steps in (0, 1, 3):
                block = []
                for i in range(1, steps+2):
                    q, h = (552, 464) if i == 1 else (24, 24)
                    block.append(f"TBDS,DPREP,i={i},q4={q},half={h},tq4=13,thalf=17,"
                                 f"loads={mode*(q+h)},joined={q+h}")
                base = ["TBDS,AP,i=1", f"TBDS,END,prompt=23,steps={steps},stop=1"]
                clean, rows = observe._down_rows(block+base, mode)
                self.assertEqual((clean, len(rows)), (base, steps+1))
                with self.assertRaises(ValueError):
                    observe._down_rows(block+base, 1-mode)
                for invalid in (block[1:], [block[0].replace("joined=1016", "joined=1015")]+block[1:],
                                [block[0].replace("tq4=13", "tq4=0")]+block[1:]):
                    with self.assertRaises(ValueError):
                        observe._down_rows(invalid+base, mode)

    def test_signed_down_pair(self):
        control = early_wire(sample())
        signed = signed_wire(control)
        for fixture, wire, other in ((observe.Q6D_FIXTURE, signed, control),
                                     *((name, signed, control) for name in observe.Q6D_SHIFT),
                                     (observe.Q6D_CONTROL, control, signed)):
            pin = observe.IMEM_ROMS[fixture]
            result = observe.validate(wire, fixture=fixture, rom_zhash=pin)
            self.assertEqual(result["phases"][2]["imem_end"]["drain"], 145)
            with self.assertRaises(ValueError):
                observe.validate(other, fixture=fixture, rom_zhash=pin)
            with self.assertRaises(ValueError):
                observe.validate(wire, fixture=fixture, rom_zhash=observe.Q4W_ROM)
        for malformed in (signed.replace("load=25,", "load=24,", 1),
                          signed.replace("e7406c7f", "25e5757f", 1)):
            with self.assertRaises(ValueError):
                observe.validate(malformed, fixture=observe.Q6D_FIXTURE,
                                 rom_zhash=observe.IMEM_ROMS[observe.Q6D_FIXTURE])

    def test_incomplete_or_wrong_observation(self):
        raw = sample()
        for key in ("early=581", "joined=692", "used=896", "released=692", "kept=896",
                    "events=17", "native_bytes=1536", "bytes=23724032", "grants=1",
                    "compound=0", "ready=896", "pi=896", "expert=1,sd=896"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                observe.validate(raw.replace(key, key[:-1]+"9", 1), rom_zhash=observe.OBSERVED_ROM)
        with self.assertRaises(ValueError):
            observe.validate(raw, rom_zhash=whole.REBOUND_ROM)
        with self.assertRaises(ValueError):
            observe.validate(raw.replace("TBDS,PLAN_ARM,grants=1\n",""), rom_zhash=observe.OBSERVED_ROM)


if __name__ == "__main__":
    unittest.main()
