"""Both diagnostics must carry the complete asynchronous lease in V6QW/V6QR."""
import unittest

from scripts.test_v6_qkv_concurrent import receipt as concurrent_receipt, layer, runner
from scripts.test_v6_paired_runs import packet


FIXTURES = {"V6QW": ("v6qw28", "cwwcwccwcw"), "V6QR": ("v6qr28", "crrcrccrcr")}


def receipt(prefix, physical=True, origin=0):
    build, arms = FIXTURES[prefix]
    lines, emit = packet(prefix)
    base = concurrent_receipt(physical, origin).decode().splitlines()
    shifted = concurrent_receipt(physical, origin-50000).decode().splitlines()
    for line in base:
        if ",id=8," in line:
            if line.startswith("V6QC,PROFILE,"):
                # Make case 8 a complete concurrent diagnostic, including
                # publication clocks, in its own earlier timing window.
                lines.extend(t.replace("V6QC,", prefix+",").replace(",id=9,", ",id=8,")
                             for t in shifted if ",id=9," in t)
            continue
        _, tag, *pairs = line.split(",")
        fields = dict(kv.split("=") for kv in pairs)
        if tag == "BOOT":
            fields.update(build=build)
        if tag == "PLAN":
            fields.update(arms=arms)
        if tag == "CASE":
            fields.update(arm=arms[int(fields["id"])])
        emit(tag, **fields)
    return ("\n".join(lines)+"\n").encode()


class Variants(unittest.TestCase):
    def test_pins_and_terminal_dispatch(self):
        pins = (
            ("V6QW", "v6-qkv-wide", 8175616, "fc8dbc83507c6a97a3875821054df4d30e9ca6a965d169aeb8bfc68427c38dfc"),
            ("V6QR", "v6-qkv-reduce", 8175616, "cc5443a0a35460041632b7bda06920551b94af3470c7f4bdd4648347448bf62a"),
        )
        for prefix, target, length, digest in pins:
            self.assertEqual(runner.IMAGES[target], (length, digest))
            for physical in (True, False):
                wire = runner.Wire(None, None, target)
                wire.text.extend(receipt(prefix, physical))
                checked = wire.result(target, 0)
                self.assertEqual(checked["timing_usable"], physical)
                self.assertEqual(len(checked["cases"][8]["async_rows"]), 16)
            wire = runner.Wire(None, None, target)
            wire.text.extend(f"{prefix},FAIL,reason=raw_pending\n".encode())
            with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
                wire.result(target, 0)

    def test_both_diagnostic_leases(self):
        for prefix, (_, arms) in FIXTURES.items():
            for physical, origin in ((False, -403060), (True, -453040)):
                raw = receipt(prefix, physical, origin).decode()
                r = layer.verify_variant(raw.splitlines(), prefix)
                self.assertEqual(r["timing_usable"], physical)
                self.assertEqual("".join(c["arm"] for c in r["cases"]), arms)
                self.assertEqual([len(c["async_rows"]) for c in r["cases"]], [0]*8+[16,16])
                for i in (8, 9):
                    c = r["cases"][i]
                    self.assertEqual(len(c["pi"]), 37)
                    self.assertEqual([d["id"] for d in c["async_rows"]], [i]*16)
                    self.assertEqual([d["seg"] for d in c["async_rows"] if d["head_groups"] == 8], [0,12,17])

    def test_no_serial_fallback(self):
        for prefix in FIXTURES:
            raw = receipt(prefix).decode()
            for i in (8, 9):
                missing = [s for s in raw.splitlines() if not s.startswith(f"{prefix},ASYNC,id={i},")]
                with self.assertRaises(ValueError):
                    layer.verify_variant(missing, prefix)
                illegal = raw.replace(f"ASYNC,id={i},band=0,seg=0,", f"ASYNC,id={i},band=0,seg=1,")
                with self.assertRaises(ValueError):
                    layer.verify_variant(illegal.splitlines(), prefix)
            with self.assertRaises(ValueError):
                layer.verify_variant(raw.replace(FIXTURES[prefix][0], "v6qc28").splitlines(), prefix)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.264
