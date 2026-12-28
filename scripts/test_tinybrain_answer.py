"""Offline TBA receipt, free output, SD timing and terminal tests."""
import unittest

from scripts import tinybrain_answer_log as answer


def receipt(ids=(31928, 21661, 25, 7), pieces=(b"A", b" hive", b"\n", b""), mode="sd", reason="stop"):
    host = mode == "host"
    clock = 1_000_000_000 if host else 46_875_000
    rows = [
        f"TBA,BOOT,build=tbans28,memory={0 if host else 8388608},context=128,prompt=23,"
        f"model_bytes=239386336,hz={clock}",
        "TBA,PROMPT,id=b18,ids=31899/4/25/3276/692/272/22436/17436/859/276/2529/"
        "764/272/16345/304/18330/2929/31957/25/7/25/5/25",
    ]

    def meter(values):
        ticks, calls, sectors, sd = values
        return f"ticks={ticks},calls={calls},sectors={sectors},sd={sd},errors=0"

    empty = (0, 0, 0, 0)
    first = (2**33 + 17, 2001, 350000, 2**32 + 6)
    step = (17, 3, 9, 13)
    rendered = (8, 1, 1, 4)
    count = len(ids)
    later = max(count - 1, 0)
    pieces_count = sum(t not in (1, 7) for t in ids)
    phases = [
        ("mount", (11, 0, 0, 0)),
        ("init", (101, 3, 32, 80) if count else empty),
        ("prefill", first if count else empty),
        ("decode", tuple(n * later for n in step)),
        ("piece", tuple(n * pieces_count for n in rendered)),
        ("cleanup", (13, 0, 0, 0)),
    ]
    rows.extend(f"TBA,PHASE,name={name}," + meter(m) for name, m in phases)
    for i, (token, raw) in enumerate(zip(ids, pieces, strict=True)):
        rows.append(f"TBA,TOKEN,i={i},id={token}," + meter(step if i else first))
        m = rendered if token not in (1, 7) else empty
        rows.append(f"TBA,PIECE,i={i},bytes={len(raw)}," + meter(m))
        for off in range(0, len(raw), 48):
            rows.append(f"TBA,DATA,i={i},off={off},hex=" + raw[off:off+48].hex())
    rows.append("TBA,CLOCK,samples=64,min=1,sum=66,format=" + str(105 if pieces_count else 0))
    infer = sum(m[0] for _, m in phases[2:5]) + (2 if count else 0)
    total = infer + 11 + phases[1][1][0] + 13 + 5
    rows.append(f"TBA,END,mode={mode},reason={reason},generated={count},positions={count+23},"
                f"infer={infer},total={total},release=0,reopen=0,restored=1,ok=1")
    return rows


def fast_receipt(ids=(31928, 21661, 25, 7), pieces=(b"A", b" hive", b"\n", b""),
                 mode="sd", reason="stop", available=True):
    """Synthetic meters only. Account for a mount read and a native init bounce."""
    rows = [s.replace("TBA,", "TBAF,").replace("tbans28", "tbaf28")
            for s in receipt(ids, pieces, mode, reason)]
    native = fast = (0, 0, 0)
    if mode == "unsupported":
        available = False
    elif ids:
        rows[2] = "TBAF,PHASE,name=mount,ticks=11,calls=1,sectors=1,sd=6,errors=0"
        later = len(ids) - 1
        rendered = sum(t not in (1, 7) for t in ids)
        # One native mount sector, 14 + 1 native init sectors, one
        # one-sector prediction call per ID and separate piece reads.
        native = (4 + later + rendered, 17 + later + rendered, 41 + later*3 + rendered*4)
        fast = (2001 + 2*later, 350016 + 8*later, 2**32 + 51 + 10*later)
        if not available:
            native = tuple(a+b for a, b in zip(native, fast))
            fast = (0, 0, 0)
    for arm, (calls, sectors, ticks) in (("native", native), ("fast", fast)):
        rows.insert(-1, f"TBAF,READS,arm={arm},calls={calls},sectors={sectors},sd={ticks},errors=0")
    rows.insert(-1, f"TBAF,FAST,available={int(available)},restored=1,error=0,denied=0")
    return rows


class TinyBrainAnswer(unittest.TestCase):
    def reject(self, rows, edits, decoder=answer.verify):
        for key, edit in edits:
            with self.subTest(field=key, replacement=edit):
                data = "\n".join(rows)
                self.assertIn(key, data)
                with self.assertRaises(ValueError):
                    decoder(data.replace(key, edit, 1).splitlines())

    def test_count_and_time_partition(self):
        r = answer.verify(receipt())
        self.assertTrue(r["completed_sd_answer"] and r["timing_usable"])
        self.assertTrue(r["reference"]["ids_equal"] and r["reference"]["pieces_equal"])
        self.assertEqual(r["piece_bytes"], [1, 5, 1, 0])
        self.assertEqual(bytes.fromhex(r["answer_hex"]), b"A hive\n")
        a = r["accounting"]
        self.assertEqual(a["prompt_to_first_id_ticks"], 2**33 + 17)
        self.assertEqual(a["first_piece_ticks"], 8)
        self.assertEqual((a["later_predictions"], a["decode_ticks"], a["piece_ticks"]), (3, 51, 24))
        self.assertEqual((a["inference_gap_ticks"], a["outer_gap_ticks"]), (2, 5))
        self.assertEqual(a["inference_total_ticks"], 2**33 + 94)
        self.assertEqual(a["wall_ticks"], a["inference_total_ticks"] + 130)
        self.assertEqual(a["reads"]["calls"], 2001 + 9 + 3 + 3)
        self.assertEqual(a["read_bytes"], (350000 + 27 + 3 + 32)*512)
        self.assertEqual(a["reads"]["sd"], 2**32 + 6 + 39 + 12 + 80)
        self.assertEqual(r["tokens"][1]["outside_read_ticks"], 4)

    def test_free_answer_raw_hex_and_alt_stop(self):
        raw = bytes(range(120)) + b"\xff\x00"
        rows = receipt((0, 31999, 1), (raw, b"", b""))
        r = answer.verify(rows)
        self.assertTrue(r["completed_sd_answer"])
        self.assertEqual(r["answer_hex"], raw.hex())
        self.assertFalse(r["reference"]["ids_equal"] or r["reference"]["pieces_equal"])
        self.assertEqual(r["reference"]["equal_prefix"], 0)
        self.reject(rows, [("off=48", "off=47"), ("off=96", "off=0"),
                           ("bytes=122", "bytes=121"), ("hex=0001", "hex=01")])

    def test_reference_is_descriptive(self):
        rows = receipt(pieces=(b"q", b"\xff", b"!", b""))
        r = answer.verify(rows)
        self.assertTrue(r["reference"]["ids_equal"])
        self.assertFalse(r["reference"]["bytes_equal"])
        self.assertTrue(r["completed_sd_answer"])

    def test_termination(self):
        immediate = answer.verify(receipt((1,), (b"",)))
        self.assertEqual(immediate["ids"], [1])
        self.assertEqual(immediate["accounting"]["later_predictions"], 0)
        self.assertEqual(immediate["answer_hex"], "")
        at_cap = receipt((25,)*105, (b"a",)*105, reason="cap")
        cap = answer.verify(at_cap)
        self.assertFalse(cap["completed_sd_answer"])
        self.assertTrue(cap["timing_usable"])
        self.assertEqual(cap["end"]["positions"], 128)
        last = receipt((25,)*104+(7,), (b"a",)*104+(b"",))
        self.assertTrue(answer.verify(last)["completed_sd_answer"])
        for rows in (receipt((1, 7), (b"", b"")), receipt((3,), (b"a",)),
                     receipt((4,), (b"a",), reason="cap"), receipt((7,), (b"x",)),
                     receipt((1,), (b"",), reason="cap"), receipt((25,)*106, (b"x",)*106, reason="cap"),
                     receipt((1,), (b"",), reason="piece"), receipt((), ())):
            with self.assertRaises(ValueError):
                answer.verify(rows)

    def test_unmeasured_modes(self):
        for r in (answer.verify(receipt(mode="host")),
                  answer.verify(receipt((), (), mode="unsupported", reason="mount"))):
            self.assertFalse(r["timing_usable"] or r["completed_sd_answer"])
        self.assertIsNone(r["reference"])
        self.assertIsNone(r["accounting"]["prompt_to_first_id_ticks"])
        self.reject(receipt((), (), mode="unsupported", reason="mount"),
                    [("reason=mount", "reason=stop"), ("infer=0", "infer=1"),
                     ("mode=unsupported", "mode=sd"), ("init,ticks=0", "init,ticks=1")])

    def test_strict_contract(self):
        rows = receipt()
        self.reject(rows, [
            ("build=tbans28", "build=tbans29"), ("context=128", "context=129"),
            ("memory=8388608", "memory=0"), ("hz=46875000", "hz=1000000000"),
            ("239386336", "239386338"), ("id=b18", "id=b19"), ("31957", "31958"),
            ("name=decode", "name=prefill"), ("TOKEN,i=0", "TOKEN,i=1"),
            ("id=31928", "id=32000"), ("PIECE,i=1", "PIECE,i=0"),
            ("DATA,i=1", "DATA,i=0"), ("hex=41", "hex=4"), ("hex=41", "hex=fg"),
            ("min=1", "min=4"), ("samples=64", "samples=63"),
            ("ticks=11", "ticks=-1"), ("ticks=11", "ticks=" + str(2**64)),
            ("ticks=11", "ticks=1_1"), ("ticks=11", "time=11"), ("errors=0", "errors=1"),
            ("errors=0", "errors=0,errors=0"), ("mode=sd", "mode=host"),
            ("generated=4", "generated=3"), ("positions=27", "positions=26"),
            ("release=0", "release=-1"), ("reopen=0", "reopen=-2"), ("restored=1", "restored=0"),
            ("ok=1", "ok=0"), ("reason=stop", "reason=decode"),
        ])
        for subset in ([], rows[:-1], rows[1:], rows + [rows[-1]], rows[:4]+rows[5:]):
            with self.assertRaises(ValueError):
                answer.verify(subset)

    def test_reject_double_count_or_missing_reads(self):
        rows = receipt()
        self.reject(rows, [
            ("calls=2001", "calls=2002"), ("sd=80", "sd=102"), ("sd=80", "sd=0"),
            ("sectors=32", "sectors=2"), ("sectors=350000", "sectors=349999"),
            ("decode,ticks=51", "decode,ticks=50"), ("piece,ticks=24", "piece,ticks=48"),
            ("calls=0,sectors=0,sd=0", "calls=0,sectors=0,sd=2"),
            ("bytes=0,ticks=0", "bytes=0,ticks=1"),
            ("infer=" + str(2**33 + 94), "infer=" + str(2**33 + 91)),
            ("total=" + str(2**33 + 224), "total=" + str(2**33 + 218)),
        ])

    def test_fast_partition(self):
        mixed = answer.verify_fast(fast_receipt())
        all_native = answer.verify_fast(fast_receipt(available=False))
        self.assertTrue(mixed["fast_timing_usable"] and mixed["fast_used"])
        self.assertFalse(all_native["fast_timing_usable"] or all_native["fast_used"])
        self.assertTrue(all_native["timing_usable"] and all_native["completed_sd_answer"])
        self.assertEqual(mixed["accounting"], all_native["accounting"])
        self.assertEqual(mixed["reads"]["native"], dict(calls=10, sectors=23, sd=62, errors=0))
        self.assertEqual(mixed["reads"]["fast"]["sd"], 2**32 + 81)
        self.assertEqual(mixed["accounting"]["prompt_to_first_id_ticks"], 2**33 + 17)
        self.assertEqual(mixed["accounting"]["first_piece_ticks"], 8)
        self.assertEqual(mixed["accounting"]["wall_ticks"], 2**33 + 224)
        for key, count in mixed["accounting"]["reads"].items():
            self.assertEqual(sum(arm[key] for arm in mixed["reads"].values()), count)
            self.assertEqual(all_native["reads"]["native"][key], count)
            self.assertEqual(all_native["reads"]["fast"][key], 0)

    def test_fast_free_answers(self):
        output = bytes(range(127))
        changed = answer.verify_fast(fast_receipt((31, 1), (output, b"")))
        self.assertFalse(changed["reference"]["ids_equal"])
        self.assertTrue(changed["completed_sd_answer"])
        self.assertEqual(changed["answer_hex"], output.hex())
        self.assertTrue(answer.verify_fast(fast_receipt((7,), (b"",)))["completed_sd_answer"])
        cap = answer.verify_fast(fast_receipt((25,)*105, (b"x",)*105, reason="cap"))
        self.assertFalse(cap["completed_sd_answer"])
        self.assertTrue(cap["fast_timing_usable"])
        unsupported = fast_receipt((), (), mode="unsupported", reason="mount")
        u = answer.verify_fast(unsupported)
        self.assertFalse(u["completed_sd_answer"] or u["timing_usable"] or u["fast_used"])
        self.assertEqual(u["accounting"]["read_bytes"], 0)
        self.reject(unsupported, [("available=0", "available=1"),
                                  ("reason=mount", "reason=stop")], answer.verify_fast)
        for bad in (receipt(), fast_receipt(mode="host"), fast_receipt((7,), (b"x",)),
                    fast_receipt((1, 4), (b"", b"four")), fast_receipt((31,), (b"z",), reason="cap")):
            with self.assertRaises(ValueError):
                answer.verify_fast(bad)
        with self.assertRaises(ValueError):
            answer.verify(fast_receipt())

    def test_fast_faults_and_counter_rails(self):
        rows = fast_receipt()
        self.reject(rows, [
            ("build=tbaf28", "build=tbans28"), ("TBAF,DATA", "TBA,DATA"),
            ("arm=native", "arm=fast"), ("arm=fast", "arm=native"),
            ("native,calls=10,", "native,calls=11,"), ("fast,calls=2007", "fast,calls=2006"),
            (",sectors=350040,", ",sectors=350041,"), ("sd=4294967377", "sd=4294967378"),
            ("sd=62,errors=0", "sd=62,errors=1"), ("available=1", "available=0"),
            ("available=1", "available=2"), ("restored=1,error=", "restored=0,error="),
            ("error=0", "error=1"), ("error=0", "error=2"), ("error=0", "error=3"),
            ("denied=0", "denied=1"), ("release=0", "release=-1"), ("reopen=0", "reopen=-1"),
            ("reason=stop", "reason=mount"), ("id=31928", "id=32000"),
        ], answer.verify_fast)
        for broken in (rows[:-4]+rows[-3:], rows[:-3]+rows[-2:], rows[:-2]+rows[-1:],
                       rows[:-4]+[rows[-3], rows[-4]]+rows[-2:], rows[:-2]+rows[-3:]):
            with self.assertRaises(ValueError):
                answer.verify_fast(broken)

        # Preserve every phase sum while violating an arm constraint.
        for calls, sectors, sd in ((2007, 2007, 10), (1, 257, 10),
                                   (0, 0, 1), (2007, 350040, 4294967438),
                                   (2017, 350063, 4294967439)):
            with self.subTest(fast=(calls, sectors, sd)):
                modified = list(rows)
                modified[-4] = (f"TBAF,READS,arm=native,calls={2017-calls},sectors={350063-sectors},"
                                f"sd={4294967439-sd},errors=0")
                modified[-3] = f"TBAF,READS,arm=fast,calls={calls},sectors={sectors},sd={sd},errors=0"
                with self.assertRaises(ValueError):
                    answer.verify_fast(modified)


if __name__ == "__main__":
    unittest.main()
