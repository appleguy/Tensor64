import os
import pathlib
import subprocess
import tempfile
import unittest
from sc64_openflow_preflight import INOUT_LINKS, INOUT_WIDTHS, inspect_conversion, repair_inouts, audit_lpf, normalize_allports, top_port_bits, unsupported_hardcells


def fixture():
    lines = ["module top(\n);"]
    lines.extend(f"inout [{INOUT_WIDTHS[name]-1}:0] {name};" if name in INOUT_WIDTHS else f"inout {name};" for name in INOUT_LINKS)
    lines.append("wire clk;")
    lines.extend(f"assign {net} = {inst}.{net};" for net, instances in INOUT_LINKS.items() for inst in instances)
    return "\n".join(lines) + "\nendmodule\n"


class ConversionGuardTest(unittest.TestCase):
    def test_repairs_all_known_links(self):
        source = fixture()
        self.assertEqual(inspect_conversion(source), 13)
        result = repair_inouts(source)
        self.assertEqual(inspect_conversion(result), 0)
        self.assertEqual(result.count("tran"), 13)

    def test_rejects_missing_duplicate_and_new_inouts(self):
        source = fixture()
        for changed in [source.replace('assign n64_pi_ad = n64_pi_inst.n64_pi_ad;', ''),
                        source.replace('wire clk;', 'inout mystery;\nwire clk;'),
                        source.replace('wire clk;', 'wire clk;\nassign n64_pi_ad = unknown_inst.n64_pi_ad;'),
                        source.replace('inout [15:0] n64_pi_ad;', 'inout [7:0] n64_pi_ad;'),
                        source.replace('wire clk;', 'wire clk;\nassign n64_pi_ad = n64_pi_inst.n64_pi_ad;')]:
            with self.assertRaises(ValueError):
                repair_inouts(changed)

    def test_repaired_hierarchical_pi_connections(self):
        ports = ', '.join(INOUT_LINKS)
        lines = [f"module top(\n{ports}\n);"]
        for net in INOUT_LINKS:
            width = INOUT_WIDTHS.get(net, 1)
            lines.append(f"inout [{width-1}:0] {net};" if width > 1 else f"inout {net};")
        lines.append("wire clk;")
        for inst in sorted({i for instances in INOUT_LINKS.values() for i in instances}):
            lines.append(f"if (1) begin : {inst}")
            for net, instances in INOUT_LINKS.items():
                if inst in instances:
                    width = INOUT_WIDTHS.get(net, 1)
                    lines.append(f"wire [{width-1}:0] {net};" if width > 1 else f"wire {net};")
            if inst == 'n64_pi_inst':
                lines.append("reg enable; reg [15:0] data; assign n64_pi_ad = enable ? data : 16'hzzzz;")
            lines.append('end')
        lines.extend(f"assign {net} = {inst}.{net};" for net, instances in INOUT_LINKS.items() for inst in instances)
        lines.append('endmodule')
        top = repair_inouts('\n'.join(lines))
        tb = """module tb;
          tri [15:0] pad; reg enable; reg [15:0] data;
          assign pad = enable ? data : 16'hzzzz;
          top dut(.n64_pi_ad(pad));
          initial begin
            enable=1; data=16'hcafe; dut.n64_pi_inst.enable=0; dut.n64_pi_inst.data=16'h1234;
            #1 if (dut.n64_pi_inst.n64_pi_ad !== 16'hcafe || dut.n64_top_inst.n64_pi_ad !== 16'hcafe) $fatal(1, "input");
            enable=0; dut.n64_pi_inst.enable=1;
            #1 if (pad !== 16'h1234 || dut.n64_top_inst.n64_pi_ad !== 16'h1234) $fatal(1, "output");
            dut.n64_pi_inst.enable=0; #1 if (pad !== 16'hzzzz) $fatal(1, "release");
            $finish;
          end
        endmodule"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'test.v'
            path.write_text(top + '\n' + tb)
            exe = str(path.with_suffix('.out'))
            subprocess.run(['iverilog', '-g2012', '-s', 'tb', '-o', exe, str(path)], check=True)
            subprocess.run(['vvp', exe], check=True)

    def test_lpf_fails_closed_on_electrical_and_timing_commands(self):
        lpf = 'LOCATE COMP "clk" SITE "3"; IOBUF PORT "clk" IO_TYPE=LVCMOS33; FREQUENCY NET "clk" 100 MHz; IOBUF ALLPORTS IO_TYPE=LVCMOS33; INPUT_SETUP GROUP "data" INPUT_DELAY 5 ns; BLOCK ASYNCPATHS; BANK 0 VCCIO 3.3 V;'
        self.assertEqual([x.split()[0] for x in audit_lpf(lpf)], ['IOBUF', 'INPUT_SETUP', 'BLOCK', 'BANK'])
        with self.assertRaises(ValueError):
            audit_lpf('LOCATE COMP "clk" SITE "3"')

    def test_allports_requires_complete_matching_pin_and_type_coverage(self):
        v = 'module top(\na, b\n);\ninput a;\ninout [1:0] b;\nwire clk;\nendmodule'
        ports = top_port_bits(v)
        self.assertEqual(ports, {'a', 'b[0]', 'b[1]'})
        lpf = 'IOBUF ALLPORTS IO_TYPE=LVCMOS33;\n' + ''.join(
            f'IOBUF PORT "{p}" IO_TYPE=LVCMOS33 PULLMODE=UP;\nLOCATE COMP "{p}" SITE "{i}";\n' for i, p in enumerate(sorted(ports))) + 'INPUT_SETUP GROUP "d" INPUT_DELAY 5 ns;\n'
        result = normalize_allports(lpf, ports)
        self.assertNotIn('IOBUF ALLPORTS', result)
        self.assertIn('INPUT_SETUP GROUP "d" INPUT_DELAY 5 ns;', result)
        self.assertEqual(len(audit_lpf(result)), 1)
        for bad in [lpf.replace('LOCATE COMP "a" SITE "0";', ''),
                    lpf.replace('IOBUF PORT "a"', 'IOBUF PORT "other"'),
                    lpf.replace('LOCATE COMP "a" SITE "0"', 'LOCATE COMP "a" SITE "1"'),
                    lpf.replace('IO_TYPE=LVCMOS33 PULLMODE', 'IO_TYPE=LVCMOS18 PULLMODE', 1),
                    lpf + 'IOBUF PORT "a" IO_TYPE=LVCMOS33;\n',
                    lpf.replace('ALLPORTS', 'OTHER')]:
            with self.assertRaises(ValueError):
                normalize_allports(bad, ports)
        with self.assertRaises(ValueError):
            top_port_bits(v.replace('input a;', 'input c;'))

    def test_hard_blockers_are_not_tied_off(self):
        self.assertEqual(unsupported_hardcells('ODDRXE d();\nEFB e();\nEHXPLLJ p();\n'), ['EFB', 'EHXPLLJ', 'ODDRXE'])

    @unittest.skipUnless(os.environ.get('SC64_LATTICE_ODDRXE_MODEL'), 'private Lattice simulation model not provided')
    def test_vendor_oddrxe_samples_both_data_on_rising_edge(self):
        # Vendor library is supplied externally; never copied into this repo.
        bench = """`timescale 1ns/1ps
        module globals; wire GSRNET = 1'b1; wire PURNET = 1'b1; endmodule
        module tb;
          globals GSR_INST(); globals PUR_INST();
          reg d0=0,d1=0,rst=1,clk=0; wire q;
          ODDRXE dut(.D0(d0),.D1(d1),.RST(rst),.SCLK(clk),.Q(q));
          initial begin
            #3; if(q !== 0) $fatal(1,"reset");
            rst=0; d0=1; d1=0; #2 clk=1; #2;
            if(q !== 1) $fatal(1,"rise D0");
            d0=0; d1=1; #2 clk=0; #2;
            if(q !== 0) $fatal(1,"fall captures earlier D1");
            #2 clk=1; #2; if(q !== 0) $fatal(1,"next rise D0");
            d1=0; #2 clk=0; #2; if(q !== 1) $fatal(1,"next fall D1");
            rst=1; #2; if(q !== 0) $fatal(1,"async reset");
            $finish;
          end
        endmodule"""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'tb.v'
            path.write_text(bench)
            exe = str(path.with_suffix('.out'))
            subprocess.run(['iverilog', '-g2012', '-s', 'tb', '-o', exe, str(path), os.environ['SC64_LATTICE_ODDRXE_MODEL']], check=True)
            subprocess.run(['vvp', exe], check=True)

    def test_tran_simulates_both_directions_and_release(self):
        source = '''module tb;
          tri [1:0] pad; wire [1:0] internal_net;
          reg [1:0] external_data, internal_data;
          reg external_en, internal_en;
          assign pad = external_en ? external_data : 2'bzz;
          assign internal_net = internal_en ? internal_data : 2'bzz;
          tran pass_link [1:0] (pad, internal_net);
          initial begin
            external_data=2'b10; internal_data=2'b01; external_en=1; internal_en=0;
            #1 if (internal_net !== 2'b10) $fatal(1, "input");
            external_en=0; internal_en=1;
            #1 if (pad !== 2'b01) $fatal(1, "output");
            internal_en=0; #1 if (pad !== 2'bzz || internal_net !== 2'bzz) $fatal(1, "release");
            $finish;
          end
        endmodule'''
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'test.v'
            path.write_text(source)
            exe = str(path.with_suffix('.out'))
            subprocess.run(['iverilog', '-g2012', '-s', 'tb', '-o', exe, str(path)], check=True)
            subprocess.run(['vvp', exe], check=True)


if __name__ == '__main__':
    unittest.main()
