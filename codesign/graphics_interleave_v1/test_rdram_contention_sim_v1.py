#!/usr/bin/env python3
"""Deterministic unit tests. No canonical-repo writes or physical console I/O."""
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import unittest
from dataclasses import asdict

import rdram_contention_sim_v1 as sim

ROOT=pathlib.Path(__file__).resolve().parent


class SplitTests(unittest.TestCase):
    def test_split_is_predeclared_and_verified(self):
        d=sim.measurement_manifest()
        self.assertEqual(d['counts']['all'],45)
        self.assertEqual(d['counts']['heldout'],18)
        self.assertGreaterEqual(d['counts']['holdout_fraction'],.30)
        sums=(ROOT/'SHA256SUMS').read_text()
        expected=next(x.split()[0] for x in sums.splitlines()
                      if x.endswith('  heldout_declaration_v1.json'))
        self.assertEqual(hashlib.sha256((ROOT/'heldout_declaration_v1.json').read_bytes()).hexdigest(),expected)

    def test_calibration_cannot_read_heldout(self):
        d=sim.measurement_manifest()
        fit=sim.calibrate(d)
        for row in d['cases']:
            if row['partition']=='heldout':
                row['observed']=1e20
        self.assertEqual(fit,sim.calibrate(d))

    def test_fit_and_score_finite(self):
        fit=sim.calibrate()
        scored=sim.score_holdout(fit)
        self.assertEqual(scored['n'],18)
        self.assertTrue(math.isfinite(scored['max_abs_pct']))
        self.assertTrue(all(math.isfinite(r['predicted']) for r in scored['cases']))


class GeometryTests(unittest.TestCase):
    def test_eight_independent_banks(self):
        self.assertEqual(sim.address_geometry(0x000800),(0,0,1,0))
        self.assertEqual(sim.address_geometry(0x100800),(0,1,1,0))
        self.assertEqual(sim.address_geometry(0x200800),(1,0,1,0))
        self.assertEqual(sim.address_geometry(0x400800),(2,0,1,0))
        self.assertEqual(sim.address_geometry(0x600800),(3,0,1,0))
        with self.assertRaises(ValueError):sim.address_geometry(sim.RDRAM_BYTES)

    def test_open_row_is_per_bank_per_die(self):
        a=sim.Arbiter(sim.calibrate(),sim.VIConfig(enabled=False))
        a.run([sim.Request('cpu_uncached',0x000100,4),
               sim.Request('cpu_uncached',0x000900,4),
               sim.Request('cpu_uncached',0x100100,4),
               sim.Request('cpu_uncached',0x000900,4),
               sim.Request('cpu_uncached',0x001100,4)])
        self.assertEqual(a.row_misses,2)

    def test_same_bank_row_miss_fixed_wait(self):
        f=sim.calibrate()
        a=sim.Arbiter(f,sim.VIConfig(enabled=False))
        r=a.run([sim.Request('cpu_uncached',0x100,4),
                 sim.Request('cpu_uncached',0x900,4),
                 sim.Request('cpu_uncached',0x1100,4)])
        self.assertGreaterEqual(r['service_ns']['cpu_uncached'],
                                3*f['metrics']['lw_ns']['off']+sim.RI_ROW_MISS_WAIT_NS)

    def test_request_bounds(self):
        with self.assertRaises(ValueError):sim.Request('sp_dma',sim.RDRAM_BYTES-1,16)
        with self.assertRaises(ValueError):sim.Request('fake',0,4)


class ContentionTests(unittest.TestCase):
    def test_arbiter_priority_simultaneous(self):
        f=sim.calibrate()
        r=sim.Arbiter(f).run([
             sim.Request('cpu_uncached',0,4,0),
             sim.Request('vi_scanout',0x200000,16,0),
             sim.Request('pi_dma_write',0x400000,16,0)])
        self.assertEqual(r['transactions']['vi_scanout'],1)
        self.assertGreater(r['wait_ns']['cpu_uncached'],0)

    def test_vi_scanout_width_and_off(self):
        fit=sim.calibrate()
        off=sim.Arbiter(fit,sim.VIConfig(enabled=False)).vi_requests(16.7)
        on=sim.Arbiter(fit,sim.VIConfig(width=160,height=120,active_lines=120)).vi_requests(16.7)
        self.assertEqual(len(off),0)
        self.assertEqual(len(on),120)
        self.assertTrue(all(x.size==320 for x in on))

    def test_refresh_scheduled_and_accounted(self):
        a=sim.Arbiter(sim.calibrate())
        refresh=a.refresh_requests(.5)
        self.assertGreaterEqual(len(refresh),7)
        r=a.run(refresh)
        self.assertEqual(r['transactions']['refresh'],len(refresh))

    def test_ri_nonphysical_sensitivity_exposed(self):
        alt=sim.RITiming(latency_reg=0x10,miss_wait_ns=95)
        p=sim.token_prediction(sim.VIConfig(),ri=alt)
        self.assertTrue(p['ri_timing_unvalidated_override'])
        self.assertEqual(p['ri_latency_reg'],0x10)


class GraphicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit=sim.calibrate()
        cls.sims=sim.graphics_interleave(cls.fit)
    def test_four_loads_three_variants_both_placements(self):
        self.assertEqual(len(self.sims),24)
        for key in ('token_text','vi_windows','small_animation','fade_indicator'):
            rows=[r for r in self.sims if r['load']==key]
            self.assertEqual(len(rows),6)
            self.assertEqual({r['placement'] for r in rows},{'onboard','pak'})
            self.assertEqual(len({r['variant'] for r in rows}),3)

    def test_exact_baseline_and_blanking_direction(self):
        p=sim.token_prediction(sim.VIConfig(),fit=self.fit)
        self.assertAlmostEqual(p['sim_ms_token'],sim.BASE_CDB3_MS,places=3)
        off=sim.token_prediction(sim.VIConfig(enabled=False),fit=self.fit)
        self.assertLess(off['delta_ms_token'],0)
        self.assertLess(off['uncertainty_interval_ms'][0],sim.BASE_CDB3_MS)
        self.assertGreater(off['uncertainty_interval_ms'][1],off['uncertainty_interval_ms'][0])

    def test_placement_symmetry_is_an_explicit_testable_hypothesis(self):
        for name in {r['variant'] for r in self.sims}:
            rows=[r for r in self.sims if r['variant']==name]
            self.assertEqual(rows[0]['sim_ms_token'],rows[1]['sim_ms_token'])

    def test_single_framebuffer_and_memory_capacity(self):
        for p in self.sims:
            self.assertLess(p['rdram_peak_bytes_if_realloc_in_place'],sim.RDRAM_BYTES)
            self.assertGreater(p['fb_size_bytes'],0)
            self.assertTrue(p['requires_expansion_pak'])

    def test_frozen_probe_budget(self):
        d=sim.frozen_predictions(self.fit)
        self.assertEqual(len(d['probe_cases']),18)
        self.assertEqual(len({(r['load'],r['variant'],r['placement']) for r in d['probe_cases']}),18)
        self.assertEqual(d['heldout']['n'],18)

    def test_pi_hidden_is_explicit_assumption(self):
        p=sim.token_prediction(sim.VIConfig(),64,'cpu',write_during='pi',fit=self.fit)
        self.assertTrue(p['graphics_hidden_under_pi_sim'])
        exposed=sim.token_prediction(sim.VIConfig(),64,'cpu',write_during='between_tokens',fit=self.fit)
        self.assertFalse(exposed['graphics_hidden_under_pi_sim'])
        self.assertGreater(exposed['delta_ms_token'],p['delta_ms_token'])


if __name__=='__main__':
    unittest.main(verbosity=2)
