"""Synthetic wire/control tests. Fixtures are HOST, never PHYS receipts."""
import copy,json,subprocess,sys,tempfile,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import verify as v

class ContractTests(unittest.TestCase):
    def manifest(self):
        return {'build_id':'a'*64,'plans':[{'family':'f2','pi_tiles':1769,'rsp_tiles':2524},{'family':'f3','pi_tiles':1559,'rsp_tiles':1783}], 'expected':[{'family':f,'rep':r,'result':'00000001','route_hash':'00000002'} for f in (0,1) for r in range(3)],'limitations':['HOST synthetic fixture']}
    def text(self):
        m=self.manifest();states=[0]*45;states[35:39]=[64,18,7,3]
        words=':'.join('%08x'%x for x in states)
        lines=['T64STP,START,build='+m['build_id']+',token=0000000000000001,context=256,dim=384', 'T64STP,STATE,phase=boot,words='+words]
        for f in (0,1):
            for r in range(3):
                for mode in range(4):
                    p=m['plans'][f];pt=p['pi_tiles'] if mode else 0;rt=p['rsp_tiles'] if mode in (1,2) else 0
                    lines.append(f'T64STP,ROW,rep={r},family={f},mode={mode},start=100,end=110,start_end_ticks=10,route_ticks=1,state_ticks=2,pi_wait_ticks=3,rsp_span_ticks=4,pi_tiles={pt},rsp_tiles={rt},pi_bytes={pt*8192},result=00000001,route_hash=00000002,ok=1')
        lines+=['T64STP,STATE,phase=end,words='+words,'T64STP,DONE,build='+m['build_id']+',token=0000000000000001,ok=1,cases=24,errors=0,saved=1,restore=1']
        return '\n'.join(lines)+'\n'
    def test_complete_fixture(self):
        out=v.parse_text(self.text(),self.manifest())
        self.assertTrue(out['strict_payload_passed']);self.assertFalse(out['coherent_lm_generation']);self.assertEqual(len(out['rows']),24)
    def test_duplicate_and_missing_rows_rejected(self):
        text=self.text();row=next(x for x in text.splitlines() if ',ROW,' in x)
        for altered in (text+row+'\n',text.replace(row+'\n','',1)):
            with self.assertRaises(ValueError):v.parse_text(altered,self.manifest())
    def test_oracle_and_restore_rejected(self):
        for old,new in [('result=00000001','result=ffffffff'),('restore=1','restore=0'),('context=256','context=128'),('route_hash=00000002','route_hash=00000003')]:
            with self.assertRaises(ValueError):v.parse_text(self.text().replace(old,new,1),self.manifest())
    def test_count_and_work_ledger_rejected(self):
        for old,new in [('end=110','end=111'),('pi_tiles=1769','pi_tiles=1768'),('rsp_tiles=2524','rsp_tiles=2523'),('pi_bytes=14491648','pi_bytes=1')]:
            altered=self.text().replace(old,new,1)
            self.assertNotEqual(altered,self.text())
            with self.assertRaises(ValueError):v.parse_text(altered,self.manifest())
    def test_plan_ceiling_and_layer_allocation(self):
        for total,layers in [(1769,20),(2524,20),(1559,16),(1783,16)]:
            self.assertEqual(sum(total//layers+(l<total%layers) for l in range(layers)),total)
        self.assertLess(1769*8192-14489296,8192);self.assertLess(1559*8192-12767952,8192)
    def test_cpu_router_independent_formula(self):
        program='#include <stdio.h>\n#include "cpu_contract.h"\nstatic stp_cpu s;int main(void){stp_init(&s,1);for(unsigned l=0;l<16;l++)printf("%u\\n",stp_route(&s,l));return 0;}\n'
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'t.c';path.write_text(program);exe=Path(tmp)/'test'
            subprocess.run(['cc','-std=c11','-O2','-I'+str(HERE),str(path),'-o',str(exe)],check=True,capture_output=True)
            got=[int(x) for x in subprocess.check_output([str(exe)],text=True).split()]
        q=[((j*7+3)%16)-8 for j in range(384)]
        expected=[max(range(4),key=lambda e:sum(q[j]*((e*13+j*7+l)%15-7) for j in range(384))) for l in range(16)]
        self.assertEqual(got,expected)
if __name__=='__main__':unittest.main()
