"""Focused soundness tests. Engine tests require explicit existing libraries."""
import os
import unittest
from machine import base, decode, execute, sat, accsat
from target import incumbent, image, reg
from graph import dependencies, footprints, static_check, rename_word
from engines import Ares, References
from tiles import tiles, reference
from rsp_equiv import difference, verify


class StaticTests(unittest.TestCase):
    def setUp(self): self.t=incumbent()

    def test_real_body_and_counts(self):
        g=dependencies(self.t)
        self.assertEqual(len(self.t.words),218)
        self.assertEqual(g['counts'],{'SU':34,'VU':184})
        self.assertTrue(g['loop_carried'])
        self.assertTrue(static_check(self.t,self.t.words)['pass'])
        self.assertEqual(g['critical_path_instructions'],177)

    def test_all_vector_acc_flag_and_memory_resources(self):
        f=footprints(self.t.words)
        self.assertIn('ACC:HI:0',set.union(*(w for r,w in f)))
        self.assertIn('ACC:MD:0',set.union(*(w for r,w in f)))
        self.assertIn('ACC:LO:0',set.union(*(w for r,w in f)))
        self.assertTrue(any(any(r.startswith('DMEM:') for r in rs) for rs,ws in f))
        self.assertTrue(any('VCO:0' in rs for rs,ws in f))
        for flag in range(3):
            ws=[base.cop('ctc2',10,flag),base.cop('cfc2',11,flag)]
            fp=footprints(ws)
            self.assertEqual(fp[0][1],fp[1][0])

    def test_partial_mtc2_and_selector(self):
        r,w=footprints([base.cop('mtc2',10,3,e=2)])[0]
        self.assertEqual(w,{'v3:2','v3:3'})
        r,w=footprints([base.vec('vmudh',28,3,16,e=9)])[0]
        self.assertEqual({s for s in r if s.startswith('v16:')},{'v16:2','v16:3'})

    def test_vmadh_preserves_acc_low(self):
        r,w=footprints([base.vec('vmadh',28,30,2,8)])[0]
        self.assertFalse(any(s.startswith('ACC:LO:') for s in r|w))
        self.assertIn('ACC:HI:0',r&w)

    def test_composite_mask_clobbers_live_accumulator_low(self):
        # A logical nibble mask cannot be moved inside a live VMADN chain:
        # it replaces ACC_LO even when its vector destination is independent.
        words = [base.vec('vmudn', 3, 1, 2), base.vec('vand', 4, 1, 5),
                 base.vec('vmadn', 3, 1, 2)]
        fs = footprints(words)
        self.assertIn('ACC:LO:0', fs[1][1])
        self.assertIn('ACC:LO:0', fs[2][0])

    def test_liveout_rewrite_does_not_pass_on_output_only(self):
        ws=self.t.words[:]
        # The final preload's scale may be unused for output; it remains a
        # scalar live-out and an altered load must not receive a static proof.
        j=next(j for j in reversed(range(len(ws))) if decode(ws[j]).op=='lhu')
        ws[j]+=2
        self.assertEqual(static_check(self.t,ws)['kind'],'rewrite')

    def test_dependent_swap_reason(self):
        ws=self.t.words[:]
        j=next(i for i,w in enumerate(ws) if decode(w).op=='vaddc')
        ws[j],ws[j+1]=ws[j+1],ws[j]
        st=static_check(self.t,ws)
        self.assertFalse(st['pass']); self.assertEqual(st['kind'],'permutation')
        self.assertTrue(any('VCO' in r for r in st['edge']['resources']))

    def test_independent_su_permutation(self):
        ws=self.t.words[:]
        j=next(i for i,w in enumerate(ws) if decode(w).op=='addiu')
        ws[j],ws[j+1]=ws[j+1],ws[j]
        self.assertTrue(static_check(self.t,ws)['pass'])

    def test_changed_encoding_is_rewrite(self):
        ws=self.t.words[:]; ws[0]^=1<<21
        self.assertEqual(static_check(self.t,ws)['kind'],'rewrite')

    def test_branch_and_delay_slot_fence(self):
        ws=self.t.words[:]; ws[-3],ws[-1]=ws[-1],ws[-3]
        self.assertFalse(static_check(self.t,ws)['pass'])

    def test_rename_internal_registers(self):
        m={i:i for i in range(32)}; m[28],m[31]=31,28
        ws=[rename_word(w,'v',m) for w in self.t.words]
        self.assertTrue(static_check(self.t,ws,{'v':{'28':31,'31':28}})['pass'])
        self.assertFalse(static_check(self.t,ws,{'v':{'28':31}})['pass'])

    def test_rename_inputs_or_zero_forbidden(self):
        self.assertFalse(static_check(self.t,self.t.words,{'v':{'16':17,'17':16}})['pass'])
        self.assertFalse(static_check(self.t,self.t.words,{'g':{'0':1,'1':0}})['pass'])

    def test_wrapped_dmem_alias(self):
        words=[base.alu('ori',reg('t8'),0,4090),base.mem('lqv',1,reg('t8'),0)]
        rs,ws=footprints(words)[1]
        self.assertEqual({r for r in rs if r.startswith('DMEM:')},{f'DMEM:{i}' for i in range(4090,4096)})


@unittest.skipUnless(os.environ.get('ARES_EQUIV_LIBRARY') and os.environ.get('RSP_REFERENCE_LIBRARY'),'set explicit pinned engine paths')
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ares=Ares(os.environ['ARES_EQUIV_LIBRARY']); cls.refs=References(os.environ['RSP_REFERENCE_LIBRARY'])

    def test_all_variants_adversarial_and_random(self):
        for name in ('batch','run-opp1','run-padded'):
            t=incumbent(name)
            result=verify(t,t.words,self.ares,self.refs,count=3)
            self.assertTrue(result['dynamic_pass'],result)
            self.assertFalse(result['pass']) # a smoke run cannot certify

    def test_independent_schedule_and_internal_renaming(self):
        t=incumbent(); ws=t.words[:]
        j=next(i for i,w in enumerate(ws) if decode(w).op=='addiu')
        ws[j],ws[j+1]=ws[j+1],ws[j]
        self.assertTrue(verify(t,ws,self.ares,self.refs,count=2)['dynamic_pass'])
        m={i:i for i in range(32)}; m[28],m[31]=31,28
        ws=[rename_word(w,'v',m) for w in t.words]
        result=verify(t,ws,self.ares,self.refs,count=2,rename={'v':{'28':31,'31':28}})
        self.assertTrue(result['dynamic_pass'],result)

    def test_math_matches_both_c_references(self):
        for t in tiles(count=4):
            self.assertEqual(reference(t.weights,t.act,t.scales),self.refs.evaluate(t.weights,t.act,t.scales))

    def test_saturation_and_flags_independently(self):
        # Force signed16 VADD overflow and carry/borrow boundaries, distinct
        # from the GEMV domain where final high-half saturation is forbidden.
        d=bytearray(4096)
        inputs=[32767,32768,65535,0,1,32766,65534,7]
        d[:16]=b''.join(v.to_bytes(2,'big') for v in inputs)
        d[16:32]=b''.join(v.to_bytes(2,'big') for v in [1,65535,1,1,65535,2,2,65535])
        pre=[base.mem('lqv',1,0,0),base.mem('lqv',2,0,16)]
        for op in ('vadd','vsub','vaddc','vsubc','vmudh','vmadh','vmudm','vmudn','vmadn','vmadm','vlt','vmrg'):
            words=pre+[base.vec('vaddc',3,1,2),base.vec(op,4,1,2)]+[13]
            py=execute(words,d); emu=self.ares.execute(words,d)
            self.assertIsNone(difference(py,emu),(op,difference(py,emu)))
        self.assertEqual(sat(32768),32767)
        self.assertEqual(sat(-32769),32768)
        self.assertEqual(accsat((1<<47)-1),32767)
        self.assertEqual(accsat(1<<47),32768)

    def test_composite_mask_replaces_accumulator_low(self):
        d = bytearray(4096)
        d[0:16] = b'\x88\x00' * 8   # unsigned packed bytes << 8
        d[16:32] = b'\x00\x01' * 8  # signed activations
        d[32:48] = b'\x0f\x00' * 8  # low nibble mask
        pre = [base.mem('lqv', 1, 0, 0), base.mem('lqv', 2, 0, 16),
               base.mem('lqv', 5, 0, 32)]
        words = pre + [base.vec('vmudn', 3, 1, 2), base.vec('vand', 4, 1, 5),
                       base.vec('vmadn', 3, 1, 2), 13]
        py, emu = execute(words, d), self.ares.execute(words, d)
        self.assertIsNone(difference(py, emu))
        self.assertEqual(py.acc, (0x9000,) * 8)
        # Without the mask the two full products would sum to 0x11000.
        self.assertNotEqual(py.acc, (0x11000,) * 8)

    def test_mask_then_vor_restores_full_accumulator(self):
        # SGI RSP Programmer's Guide, VAND/VOR Operations, pp. 239/300:
        # logical results write ACC[15:0] only, retaining ACC[47:16].
        d = bytearray(4096)
        d[:16] = b'\xff\xff' * 8
        d[16:32] = b'\x7f\xff' * 8
        d[32:48] = b'\x0f\x00' * 8
        pre = [base.mem('lqv', 1, 0, 0), base.mem('lqv', 2, 0, 16),
               base.mem('lqv', 5, 0, 32)]
        seed = pre + [base.vec('vmudn', 3, 1, 2)]
        original = self.ares.execute(seed + [13], d)
        words = seed + [base.vec('vsar', 6, e=10),
                        base.vec('vand', 4, 1, 5), 13]
        masked = self.ares.execute(words, d)
        self.assertEqual(masked.acc, tuple((x & ~0xffff) | 0x0f00 for x in original.acc))
        words[-1:] = [base.vec('vor', 4, 6, 6), 13]
        restored = self.ares.execute(words, d)
        self.assertEqual(restored.acc, original.acc)
        self.assertIsNone(difference(execute(words, d), restored))

    def test_delay_slot_executes_on_both_outcomes(self):
        for value in (0,1):
            words=[base.alu('ori',1,0,value),base.branch('bne',1,0,2),base.alu('ori',2,0,7),base.alu('ori',3,0,9),13]
            py=execute(words,bytes(4096)); emu=self.ares.execute(words,bytes(4096))
            self.assertIsNone(difference(py,emu)); self.assertEqual(py.g[2],7)
            self.assertEqual(py.g[3],0 if value else 9)

    def test_acc48_wrap_and_all_slices(self):
        d=bytearray(4096); d[:32]=b'\x80\x00'*16
        words=[base.mem('lqv',1,0,0),base.mem('lqv',2,0,16),base.vec('vmudh',3,1,2),
               base.vec('vmadh',3,1,2),base.vec('vmadh',3,1,2)]
        words += [base.vec('vsar',4+j,e=e) for j,e in enumerate((8,9,10))]+[13]
        py=execute(words,d); emu=self.ares.execute(words,d)
        self.assertIsNone(difference(py,emu))
        self.assertEqual(py.acc,(3<<46,)*8)
        self.assertEqual(py.v[3],(32768,)*8)
        self.assertEqual(py.v[4],(0xc000,)*8)
        self.assertEqual(py.v[5],(0,)*8); self.assertEqual(py.v[6],(0,)*8)


if __name__=='__main__': unittest.main()
