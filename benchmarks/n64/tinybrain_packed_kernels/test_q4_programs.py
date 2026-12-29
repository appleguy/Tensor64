"""Synthetic Tick checks, including identical aggregate work with different drains."""
from types import SimpleNamespace
import unittest

from codesign.tick_e2e.joint_homes import page_actions
from benchmarks.n64.tinybrain_packed_kernels import q4_programs as qp


def fixture():
    score = dict(matched=True, run_mismatches=[])
    for i, (key, arm, build) in enumerate((("baseline","stock","tb4c29"),
                                            ("strip","strip","tb4s29"))):
        phases = [{}]
        for n in range(1,5):
            calls = (144,48,144,384,384,288)
            bins = {}
            for j, (r, (_, tiles)) in enumerate(qp.measured.ROLES.items()):
                bins[r] = dict(calls=calls[j], ticks=(30000-i*5000+j+n)*calls[j]+n,
                               tiles=tiles, first=31000, fold=12000)
            phases.append(dict(i=n, sd_bytes=80, pi_bytes=160, sd_calls=4, qstrip=bins,
                               projection=dict(attn=384, d4=288, d6=288, drains=96),
                               mix=dict(batches=48, drains=48, packets=768)))
        result = dict(physical=True, hz=46875000, media=dict(build=build), phases=phases,
                      placement=dict(pin="same"), packed=dict(paired=1),
                      ids=dict(prefill=4, steps=3, stop=1, t1=2, t2=3, t3=1),
                      qcheck=dict(strip=i, mask=63, words=384, diff=0))
        score[key] = {"captures": {"strip-"+arm: dict(rom=qp.ROMS[arm], result=result,
                                                       runner="test", usb="test")}}
    return score


def wall(program):
    return sum(program.compute) + sum(r["ticks"] for r in page_actions(program))


class Cold(unittest.TestCase):
    def test_geometry(self):
        arms = qp.export(fixture())["arms"]
        for arm, dma in (("stock", (34,51)), ("strip", (27,36))):
            for width, commands in zip((512,768),dma):
                p = arms[arm]["packet"][width]
                self.assertEqual(p["dma_count"], commands)
                self.assertEqual(p["valid_bytes"], width//32*1184)
                self.assertEqual(p["pi_bytes"], 18944 if width==512 else 28672)

    def test_matched_replay(self):
        score = fixture()
        profiles = qp.measured.profiles(*(next(iter(x["captures"].values()))["result"]
                                         for x in (score["baseline"], score["strip"])))
        for roles in (["gate","up"]*8, ["q"]*12, ["down_q4"]*12, ["k"]*4):
            wave = SimpleNamespace(requests=[
                SimpleNamespace(consumers=(i,), band=SimpleNamespace(
                    role="down" if r=="down_q4" else r,
                    valid_bytes=qp.measured.VALID_BYTES[qp.measured.ROLES[r][0]]))
                for i, r in enumerate(roles)])
            inclusive = qp.measured.linked_programs(wave, profiles, 2, {
                i: (r, qp.measured.ROLES[r][0], 1) for i,r in enumerate(roles)})
            for c in qp.SCENARIOS:
                opts = qp.programs(score, "d1", [(r,1) for r in roles], constant=c)
                for p, ref in zip(opts, inclusive):
                    self.assertEqual(p.name, ref.name)
                    self.assertEqual(wall(p), wall(ref))
                    self.assertEqual(sum(r["load"] for r in page_actions(p)), 1)
                    self.assertEqual(set(p.uses), {(qp.PAGES[p.name].name,)})

    def test_breaking_residency(self):
        # Two one-use K matrices versus one matrix with two consumers.
        # Same calls, one additional IMEM + constants charge after drain.
        score = fixture()
        for key in ("baseline","strip"):
            rows = next(iter(score[key]["captures"].values()))["result"]["phases"]
            rows[2]["qstrip"]["k"]["ticks"] = 48*28000
        for n, c in enumerate((152,192)):
            for constant in qp.SCENARIOS:
                single = qp.programs(score, "d1", [("k",1)]*4, constant=constant)[n]
                double = qp.programs(score, "d1", [("k",2)]*4, constant=constant)[n]
                self.assertEqual(wall(single)*2-wall(double), c+constant)

    def test_rejections(self):
        score = fixture()
        for req in ([], [("k",1)]*8, [("k",1)]*3+[("q",1)], [("gate",1)]*16,
                    [("up",1),("gate",1)]*8, [("down_q6",1)]*12, [("q",0)]*12,
                    [("q",True)]*12, [("k",1)]*3+[("k",2)]):
            with self.assertRaises(ValueError):
                qp.programs(score, "decode", req)
        bad = score["strip"]["captures"]["strip-strip"]["result"]
        bad["phases"][2]["mix"]["drains"] -= 1
        with self.assertRaises(ValueError):
            qp.programs(score, "decode", [("k",1)]*4)
        bad["phases"][2]["mix"]["drains"] += 1
        bad["placement"]["pin"] = "moved"
        with self.assertRaises(ValueError):
            qp.programs(score, "decode", [("k",1)]*4)
        bad["placement"]["pin"] = "same"
        bad["physical"] = False
        with self.assertRaises(ValueError):
            qp.programs(score, "decode", [("k",1)]*4)


if __name__ == "__main__":
    unittest.main()

# Codex GPT-6 · codex-01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
