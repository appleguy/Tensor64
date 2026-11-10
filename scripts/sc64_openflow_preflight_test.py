import pathlib
import subprocess
import tempfile
import unittest
from sc64_openflow_preflight import INOUT_LINKS, INOUT_WIDTHS, inspect_conversion, repair_inouts, audit_lpf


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
