import json
import pathlib
import unittest
import zlib
from verify_graphics_interleave_capture import verify
ROOT=pathlib.Path(__file__).resolve().parent
PRED=json.loads((ROOT/'predictions_frozen_v1.json').read_text())

def synthetic():
    lines=['T64GFX,START,schema=t64_graphics_v1,cases=18,reps=5,count_hz=46875000\n']
    for i,p in enumerate(PRED['probe_cases']):
        for rep in range(5):
            lines.append(f"T64GFX,CASE,id={i},rep={rep},variant={p['variant']},placement={p['placement']},ticks=100000,baseline_ticks=99900,write_crc32=01234567,fb_crc32=89abcdef,data_ok=1,vi_restored=1,ri_unchanged=1\n")
    crc=0
    for line in lines[1:]:crc=zlib.crc32(line.encode(),crc)
    lines.append(f'T64GFX,DONE,cases=18,records=90,status=passed,crc32={crc:08x}\n')
    return ''.join(lines)


class StrictVerifier(unittest.TestCase):
    def test_valid_synthetic_is_not_a_physical_capture(self):
        p=verify(synthetic(),PRED)
        self.assertEqual((p['case_count'],p['records']),(18,90))
    def test_reject_lost_case(self):
        s=synthetic()
        s=s.replace('T64GFX,CASE,id=0,rep=0,','DROP,CASE,id=0,rep=0,')
        with self.assertRaises(ValueError):verify(s,PRED)
    def test_reject_bad_crc(self):
        s=synthetic().replace('write_crc32=01234567','write_crc32=01234568',1)
        with self.assertRaises(ValueError):verify(s,PRED)
    def test_reject_safety_failure(self):
        s=synthetic().replace('ri_unchanged=1','ri_unchanged=0',1)
        with self.assertRaises(ValueError):verify(s,PRED)
    def test_reject_wrong_placement(self):
        s=synthetic().replace('placement=onboard','placement=pak',1)
        with self.assertRaises(ValueError):verify(s,PRED)
    def test_reject_duplicate_header(self):
        s=synthetic().replace('T64GFX,START,','T64GFX,START,',1)
        s='T64GFX,START,schema=t64_graphics_v1,cases=18,reps=5,count_hz=46875000\n'+s
        with self.assertRaises(ValueError):verify(s,PRED)


if __name__=='__main__':unittest.main()
