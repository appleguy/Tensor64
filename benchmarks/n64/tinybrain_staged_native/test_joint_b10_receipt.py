"""Synthetic b10 transcripts. One idle HALF rank is reused per eligible layer."""
import unittest

from joint_b10_receipt import validate
from test_joint_carry_receipt import layout, sample as carry
from test_joint_receipt import sample as fixed
from test_resident_attention_receipt import sample as attention
from test_resident_b10_receipt import OUTPUT


def sample(tokens=OUTPUT, *, active):
    tag = "TBJZ" if active else "TBJK"
    source = (carry() if active else fixed()).splitlines()
    rows, waves, actions, fills = [], [], [], []
    hits = 0
    for line in attention(tokens).splitlines():
        if ",IDS," in line:
            rows.extend(row[5:] for row in layout())
            rows.extend(waves + actions + fills)
            tail = "".join(f"t{i}={tokens[i] if i < len(tokens) else 0}," for i in range(4, 12))
            line = line.replace("setup=", tail + "setup=")
        if ",STATE," in line:
            stages = int(line.split("stages=")[1].split(",")[0])
            line = line.replace(f"stages={stages}", f"stages={stages-hits}")
        if ",i=1," in line:
            line = (line.replace("projects=16256", "projects=17664")
                    .replace("djobs=12192", "djobs=13248").replace("ajobs=8304", "ajobs=9024"))
        rows.append(line[5:].replace("tbrq28", tag.lower()+"29").replace("prompt=23", "prompt=25"))
        if ",QKV," not in line:
            continue
        i = int(line.split(",i=")[1].split(",")[0])
        # Repeat the stable fourth wave to cover two-digit phase indices.
        key = f",i={min(i, 4)},"
        for row in source:
            if key not in row:
                continue
            record = row[5:].replace(key, f",i={i},")
            if record.startswith("EXP,"):
                hits += int(record.split("hits=")[1].split(",")[0])
                rows.append(record)
            elif record.startswith("WAVE,"):
                layer = int(record.split(",l=")[1].split(",")[0])
                if i == 1 and layer < 11:
                    # 100 assignments. Preserve demand and exercise fanouts 25 and 24.
                    n = len(record.split("fan=")[1].rstrip("0")) - 2
                    fan = "po" + "".join(str(51//n + (j < 51 % n)) for j in range(n))
                    record = record.split("fan=")[0] + "fan=" + fan.ljust(24, "0")
                if i >= 4 and layer in (0, 3, 6, 9, 10, 11):
                    record = record.split("fan=")[0] + "fan=111000000000000000001000"
                waves.append(record)
            elif record.startswith("JOINT,"):
                actions.append(record)
        if i:
            groups = 6 if active and i == 3 else 0
            n = 26*groups
            fills.append(f"FILL,i={i},groups={groups},submit={n},ready={n},claim={n}")
    return "\n".join(tag + "," + r for r in rows)


class TestJointB10(unittest.TestCase):
    def test_moved_fixed(self):
        for tokens in ((1,), (2, 7), OUTPUT, tuple(range(10, 22))):
            original = sample(tokens, active=False)
            moved = original.replace("TBJK", "TBJM").replace("tbjk29", "tbjm29")
            expected = validate(original, active=False)
            expected["media"]["build"] = "tbjm29"
            expected["terminal"] = expected["terminal"].replace("TBJK", "TBJM")
            self.assertEqual(validate(moved, active=False, moved=True), expected)

    def test_moved_rejects_wrong_build_or_policy(self):
        original = sample(active=False)
        moved = original.replace("TBJK", "TBJM").replace("tbjk29", "tbjm29")
        replacement = sample(active=True).replace("TBJZ", "TBJM").replace("tbjz29", "tbjm29")
        for bad in (original, moved.replace("tbjm29", "tbjk29"), replacement,
                    moved.replace("TBJM,WAVE,", "TBJK,WAVE,", 1),
                    moved.replace("claim=0", "claim=1", 1)):
            with self.assertRaises(ValueError):
                validate(bad, active=False, moved=True)
        for active, relocated in ((False, False), (True, False), (True, True)):
            with self.assertRaises(ValueError):
                validate(moved, active=active, moved=relocated)

    def test_natural_stop_and_cap(self):
        for tokens in ((1,), (2, 7), (4, 6, 1), OUTPUT, tuple(range(10, 22))):
            a, b = [validate(sample(tokens, active=x), active=x) for x in (False, True)]
            self.assertEqual([w["fanout"] for w in a["waves"]], [w["fanout"] for w in b["waves"]])
            self.assertEqual(a["waves"][:12], b["waves"][:12])
            for result in (a, b):
                self.assertEqual(len(result["waves"]), 12*len(tokens))
                self.assertEqual([p["output"] for p in result["phases"][2:]], list(tokens[1:]))
                self.assertEqual(result["state"]["stages"], sum(p["sd_calls"] for p in result["phases"]))
            if len(tokens) >= 3:
                self.assertEqual(a["phases"][3]["fill"]["claim"], 0)
                self.assertEqual(b["phases"][3]["fill"]["claim"], 156)

    def test_bad_policy_and_history(self):
        for active in (False, True):
            raw = sample(active=active)
            other = sample(active=not active)
            relabeled = other.replace(other[:4], raw[:4]).replace(other[:4].lower(), raw[:4].lower())
            for bad in (other, relabeled, raw.replace("fan=po", "fan=oo", 1),
                        raw.replace("WAVE,i=12,", "WAVE,i=11,", 1),
                        raw.replace("FILL,i=12,", "FILL,i=11,", 1),
                        raw.replace("claim=0", "claim=1", 1), raw.replace("prompt=25", "prompt=23"),
                        raw.replace("t10=25", "t10=1"), raw.replace("overlap=307", "overlap=306", 1),
                        sample((8, 9), active=active), sample((7, 1), active=active),
                        sample((1,), active=active).replace("t11=0", "t11=8"), raw.splitlines()[-1]):
                with self.assertRaises(ValueError):
                    validate(bad, active=active)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
