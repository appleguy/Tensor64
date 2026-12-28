"""Check measured joints, overcharge protection, downstream gates and transfer scopes."""
import unittest
from . import haidass_hpi_propagation as h, haidass_decode_reissue as d
from .resource_dag import TaskSpan


def row(sparse=False):
    # Two adjacent physical Held receipts. Absolute clocks never enter this test.
    if sparse:
        return dict(arm="s", moved=1, launch=72, first_observed_at=17808, issue_at=17932,
                    len_at=17943, fence_at=42168, work=45734, output_at=45806,
                    tail=8869, wall=54675)
    return dict(arm="c", moved=0, launch=72, first_observed_at=45748, issue_at=45830,
                len_at=45872, fence_at=42494, work=45638, output_at=45710, tail=36253, wall=81963)


def template():
    return {k:TaskSpan(k,0,0,lanes,deps,0) for k,lanes,deps in (
        (h.A, ("cpu","pi"), ()), (h.LINK, ("pi",), (h.A,)),
        (h.B, ("cpu","pi"), (h.LINK,)), (h.KEY, ("pi",), (h.B,)),
        (h.SITE, ("cpu","rsp"), ()))}


def run(case, head=0):
    original = template()
    work = h.packet(original,case)
    work.extend([TaskSpan("ready",0,head,("sd",),(),0),
                 TaskSpan("head",0,94,("pi","cpu"),("ready",h.KEY),0),
                 TaskSpan("sample",0,20,("cpu",),(h.SITE,"head"),0)])
    result, moves, _ = d.simulate((work,original,{}, {}, {}),d.PAID)
    assert not moves
    return {s.name:s for s in result}


class Propagation(unittest.TestCase):
    def test_visible_joint_and_full_exclusive_cpu(self):
        for sparse in (False,True):
            case = row(sparse)
            spans = run(case)
            self.assertEqual(spans[h.A].start,0)
            self.assertEqual(spans[h.A].end,case["launch"])
            self.assertEqual(spans[h.SITE].end,case["output_at"])
            self.assertEqual(spans[h.B].start,case["issue_at"])
            self.assertEqual(spans[h.KEY].start,case["len_at"])
            self.assertEqual(spans[h.KEY].end,case["wall"])
            self.assertEqual(spans[h.DRAIN].end,case["wall"])
            busy = sum(s.end-s.start for s in spans.values() if "cpu" in s.resources)
            self.assertEqual(busy,case["wall"]+114)

    def test_advance_survives(self):
        a,b = run(row()),run(row(True))
        self.assertEqual(a["sample"].end-b["sample"].end,27288)
        self.assertFalse(h.progression(a,b,81963,27288))

    def test_head_absorbs_part(self):
        a,b = run(row(),60000),run(row(True),60000)
        self.assertEqual(a["sample"].end-b["sample"].end,21963)
        changes = h.progression(a,b,81963,27288)
        self.assertEqual(changes[0]["consumed"],5325)
        self.assertEqual(changes[0]["released_by"],["ready"])

    def test_head_absorbs_all(self):
        a,b = run(row(),82000),run(row(True),82000)
        self.assertEqual(a["sample"].end,b["sample"].end)

    def test_reject_early_or_double_launch(self):
        for change in (dict(first_observed_at=17964),dict(launch=71),dict(tail=8880),
                       dict(fence_at=17940),dict(moved=0)):
            with self.assertRaises(ValueError):
                h.packet(template(),dict(row(True),**change))

    def test_no_control_overlap_credit(self):
        with self.assertRaises(ValueError):
            h.packet(template(),dict(row(),issue_at=45691,first_observed_at=45631))

    def test_replacement_not_sum(self):
        charges = h.costs(dict(paired=dict(pairs=[
            dict(included=True,work=-448,unpack=-402),
            dict(included=False,work=-1200,unpack=-300)])))
        self.assertEqual(charges["work_instead"],448)
        self.assertEqual(charges["gate_return"],466)
        self.assertEqual(charges["all_return"],466)

    def test_original_geometry_has_a_unique_phase(self):
        witness = {"prior_issue":[0,80],"prior_wire":[80,23497],"sp":[80,44635],
                   "pi_issue":[44635,44714],"pi_wire":[44714,74284]}
        old = getattr(h,"WITNESSES",None)
        h.WITNESSES={"split":{"cases":{"sync":witness}}}
        try:
            offers = {h.SITE:(h.B,h.LINK,(8,7))}
            spans = template()
            for k,label in zip((h.A,h.LINK,h.SITE,h.B,h.KEY),
                               ("prior_issue","prior_wire","sp","pi_issue","pi_wire")):
                start,end=witness[label]
                spans[k]=h.replace(spans[k],start=start+404,end=end+404)
            graph=(spans.values(),spans,offers,{}, {})
            self.assertEqual(h.mismatch("split",graph),"")
            spans[h.SITE]=h.replace(spans[h.SITE],start=485)
            self.assertEqual(h.mismatch("split",graph),"phase_sp")
            del offers[h.SITE]
            self.assertEqual(h.mismatch("split",graph),"not_next")
        finally:
            h.WITNESSES=old

    def test_late_transfer_scoping(self):
        original = template()
        src = {"body":{h.SITE[:-3]+"pi":dict(weight="l00.gate_up.weight")}}
        offers = {h.SITE:(h.B,h.LINK,(8,7))}
        compiled = ([],original,offers,{}, {h.B:h.KEY})
        self.assertFalse(h.eligible_gates(src,compiled))
        original[h.KEY]=h.replace(original[h.KEY], end=36000)
        self.assertEqual(h.eligible_gates(src,compiled),offers)
        offers[h.SITE] = (h.B,h.LINK,(8,6))
        self.assertFalse(h.eligible_gates(src,compiled))


# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.212
