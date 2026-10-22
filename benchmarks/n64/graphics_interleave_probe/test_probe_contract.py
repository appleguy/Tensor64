#!/usr/bin/env python3
"""HOST-ONLY synthetic fixtures. No mock log is a physical measurement."""
import hashlib
import json
import pathlib
import sys
import unittest
import zlib
import subprocess
import tempfile

from generate_cases import FROZEN,HASH,generate,output
from verify_capture import verify

HERE=pathlib.Path(__file__).resolve().parent
SIM_DIR=(HERE/'../../../codesign/graphics_interleave_v1').resolve()
EXPECTED=json.loads((HERE/'expected_data.json').read_text())
PRED=json.loads((SIM_DIR/'predictions_frozen_v1.json').read_text())

def fake_trace():
    lines=[]
    lines.append('T64GFX,MAP,heap=00040000,stack=007ffff0,pi_dst=00600000,fb_onboard=00100000,fb_pak=00500000\n')
    lines.append('T64GFX,PI_SOURCE,base=01200000,source=01200000,bytes=131072,expected_crc32=d090d3be\n')
    vi=EXPECTED['vi_ntsc_240p_expected']
    lines.append('T64GFX,VI,'+','.join(f'{k}={v}' for k,v in vi.items())+',v_current=00000004\n')
    lines.append('T64GFX,START,schema=t64_graphics_v1,cases=18,reps=5,count_hz=46875000,freeze=a90e5385,ri_latency=0000000f,ri_refresh=007f3634\n')
    crc=0
    for e in EXPECTED['cases']:
        for rep in range(5):
            line=('T64GFX,CASE,id={id},rep={rep},variant={variant},placement={placement},'
                  'ticks=414000,baseline_ticks=413000,write_crc32={write_crc32},'
                  'fb_crc32={fb_crc32},pi_crc32={pi_crc32},data_ok=1,vi_restored=1,ri_unchanged=1\n').format(**e,rep=rep)
            lines.append(line)
            crc=zlib.crc32(line.encode(),crc)
    lines.append(f'T64GFX,DONE,cases=18,records=90,status=passed,crc32={crc:08x}\n')
    return ''.join(lines)

class ProbeTests(unittest.TestCase):
    def test_frozen_sha_and_matrix(self):
        self.assertEqual(hashlib.sha256(FROZEN.read_bytes()).hexdigest(),HASH)
        self.assertEqual(generate(),EXPECTED['cases'])
        self.assertEqual(len(generate()),18)
        self.assertEqual({x['placement'] for x in generate()},{'onboard','pak'})
    def test_oracle_files_regenerate_byte_identical(self):
        before={name:(HERE/name).read_bytes() for name in ('cases_gen.h','expected_data.json')}
        output()
        self.assertEqual(before,{name:(HERE/name).read_bytes() for name in before})
    def test_exact_oracle_all_cases(self):
        self.assertEqual(verify(fake_trace(),EXPECTED,PRED)['pixel_oracle'],'PASS')
    def test_reject_bad_pixel(self):
        bad=fake_trace().replace('write_crc32='+EXPECTED['cases'][0]['write_crc32'],
                                'write_crc32=00000001',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_reject_bad_pi_crc(self):
        bad=fake_trace().replace('pi_crc32=d090d3be','pi_crc32=00000000',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_reject_wider_than_frozen_matrix(self):
        cp=json.loads(json.dumps(EXPECTED))
        cp['cases'][0]['width']=320
        self.assertNotEqual(cp['cases'],generate())
    def test_reject_lost_record(self):
        bad=fake_trace().replace('T64GFX,CASE,id=0,rep=0','DROP,CASE,id=0,rep=0',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_reject_missing_vi(self):
        bad=fake_trace().replace('T64GFX,VI,','SKIP,VI,',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_reject_wrong_vi_video(self):
        bad=fake_trace().replace('v_video=002501ff','v_video=00230203',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_reject_vi_snapshot_current_out_of_range(self):
        bad=fake_trace().replace('v_current=00000004','v_current=000003ff',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_reject_bad_map(self):
        bad=fake_trace().replace('heap=00040000','heap=00140000',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_reject_bad_freeze_id(self):
        bad=fake_trace().replace('freeze=a90e5385','freeze=deadbeef',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_reject_ri_changed(self):
        bad=fake_trace().replace('ri_unchanged=1','ri_unchanged=0',1)
        with self.assertRaises(ValueError):verify(bad,EXPECTED,PRED)
    def test_ri_refresh_bank_phase_regression_compiled_host(self):
        # MEASURED-PHYS 2nd probe failed at case 2 rep1 with ri_unchanged=0.
        # RI_REFRESH bank phase bit16 legitimately toggles; other changes fail.
        src = r"""#include "ri_identity_v1.h"
        int main(void){
          if(!t64_graphics_ri_unchanged(15,0x007e3634,15,0x007f3634))return 1;
          if(!t64_graphics_ri_unchanged(15,0x007e3634,15,0x007e3634))return 2;
          if(t64_graphics_ri_unchanged(15,0x007e3634,16,0x007e3634))return 3;
          if(t64_graphics_ri_unchanged(15,0x007e3634,15,0x007f3635))return 4;
          return 0;
        }"""
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td)
            (path/'check.c').write_text(src)
            subprocess.run(['cc','-std=c99','-Wall','-Wextra','-Werror',
                '-I',str(HERE),str(path/'check.c'),'-o',str(path/'check')],check=True)
            subprocess.run([str(path/'check')],check=True)
    def test_failing_guest_diagnostic_has_case_and_crcs(self):
        src=(HERE/'main.c').read_text()
        for field in ('reason=case_integrity,id=%u,rep=%u','fb_expected=%08','write_expected=%08',
                      'pi_expected=%08x','pi_guard_ok=%u','fb_guard_ok=%u',
                      'vi_restored=%u','ri_unchanged=%u'):
            self.assertIn(field,src)
    def test_rom_is_single_fb_no_timing_register_writes(self):
        source=(HERE/'main.c').read_text()
        self.assertIn('t64_crash_recovery_install();',source)
        self.assertNotIn('display_init(',source)
        self.assertNotIn('surface_alloc(',source)
        self.assertNotRegex(source,r'RI_REFRESH\s*=(?!=)')
        self.assertNotRegex(source,r'RI_LATENCY\s*=(?!=)')
        self.assertEqual(source.count('int main(void)'),1)
        assert source.index('t64_crash_recovery_install();')>source.index('int main(void)')
        self.assertNotIn('SP_RD_LEN=',source)

if __name__=='__main__':unittest.main(verbosity=2)
