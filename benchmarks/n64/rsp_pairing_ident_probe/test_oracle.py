"""HOST: discriminating tests against hand-calculated values and encodings."""
import unittest
from gen_cases import build_manifest, image, prologue, SEED, REPS
from isa import alu, branch, cop, mem, vec, decode
from oracle import execute, fixture


def run(*body): return execute(image(list(body)),fixture(SEED))


class OracleTests(unittest.TestCase):
    def test_fixed_machine_encodings(self):
        # Architectural bit-field examples, independent of decoder roundtrip.
        self.assertEqual(alu("addiu",8,0,0x400),0x24080400)
        self.assertEqual(mem("lw",12,8,4),0x8d0c0004)
        self.assertEqual(mem("lqv",4,8),0xc9042000)
        self.assertEqual(mem("sqv",4,8),0xe9042000)
        self.assertEqual(vec("vand",4,1,2),0x4a020928)
        self.assertEqual(cop("mtc2",12,4),0x488c2000)
        self.assertEqual(branch("bne",16,0,-10),0x1600fff6)

    def test_scalar_load_arithmetic_and_endian_store(self):
        initial=fixture(SEED)
        value=int.from_bytes(initial[0x400:0x404],"big")
        r=run(mem("lw",12,8),alu("addiu",13,12,7),mem("sw",13,10))
        self.assertEqual(r.dmem[0x600:0x604],((value+7)&0xffffffff).to_bytes(4,"big"))
        self.assertEqual(r.registers[0],0)

    def test_taken_branch_retires_slot_and_skips_one_word(self):
        r=run(alu("addiu",12,0,0),branch("beq",0,0,2),
              alu("addiu",12,12,1),alu("addiu",12,12,100),alu("addiu",12,12,2))
        self.assertEqual(r.registers[12],3)
        pc=4*(len(prologue())+1)
        seen=[s for s in r.trace if s.pc==pc]
        self.assertTrue(seen[0].taken)

    def test_vector_quad_partial_load_preserves_unfilled_bytes(self):
        base=run()
        r=run(alu("addiu",8,0,0x408),mem("lqv",4,8))
        before=base.dmem[0x840:0x850]
        self.assertEqual(r.dmem[0x840:0x850],fixture(SEED)[0x408:0x410]+before[8:])

    def test_element15_move_boundary_and_sign_extension(self):
        r=run(alu("ori",12,0,0xabcd),cop("mtc2",12,4,15),cop("mfc2",13,4,15))
        b=r.dmem[0x840:0x850]
        expected=(0xab << 8)|b[0]
        self.assertEqual(b[15],0xab)
        self.assertEqual(r.registers[13],expected | 0xffff0000)

    def test_vector_add_carry_accumulator_and_merge(self):
        r=run(alu("ori",12,0,65535),cop("mtc2",12,1),cop("mtc2",12,2),
              vec("vaddc",4,1,2),vec("vadd",5,31,31),
              vec("vlt",6,31,1),vec("vmrg",7,1,2))
        self.assertEqual(int.from_bytes(r.dmem[0x840:0x842],"big"),65534)
        self.assertEqual(int.from_bytes(r.dmem[0x850:0x852],"big"),1)
        self.assertEqual(int.from_bytes(r.dmem[0x870:0x872],"big"),65535)

    def test_multiplier_accumulator_slices(self):
        r=run(alu("ori",12,0,2),cop("mtc2",12,1),alu("ori",12,0,3),cop("mtc2",12,2),
              vec("vmudh",4,1,2),vec("vmadh",5,1,2),vec("vsar",6,0,0,9))
        self.assertEqual(int.from_bytes(r.dmem[0x860:0x862],"big"),12)
        self.assertEqual(int.from_bytes(r.dmem[0xad0:0xad2],"big"),12)

    def test_decoder_refuses_unexpected_cop0_and_reserved_words(self):
        for w in (0x40800000,0xffffffff,0x480c3800 | 1):
            with self.assertRaises(ValueError): decode(w)

    def test_branch_in_delay_slot_rejected(self):
        with self.assertRaisesRegex(ValueError,"delay slot"):
            run(branch("beq",0,0,1),branch("beq",0,0,1),0)

    def test_all_cases_halt_with_deterministic_equal_retired_nulls(self):
        manifest,images,outputs,traces=build_manifest()
        self.assertGreater(len(manifest["cases"]),100)
        self.assertEqual(manifest["reps"],7)
        for c in manifest["cases"]:
            a,b=(c["roles"][r]["symbol"] for r in ("case","null"))
            self.assertEqual(len(images[a]),4096)
            self.assertEqual(len(traces[a]),len(traces[b]))
            self.assertEqual(len(traces[a]),c["retired_words"])
            null_start=c["body_pc"]
            null_words=images[b][null_start:null_start+4*c["body_retired_words"]]
            self.assertEqual(null_words,b"\0"*len(null_words))
            self.assertEqual(outputs[a][0xa8c:0xa90],b"\0\0PA")
            self.assertTrue(all(0 <= s.address < 4096 for s in traces[a] if s.address is not None))
        loop=next(c for c in manifest["cases"] if c["name"]=="imem_short_loop")
        self.assertEqual(loop["body_retired_words"],704)
        self.assertEqual(loop["body_static_words"],11)


if __name__=="__main__": unittest.main()
