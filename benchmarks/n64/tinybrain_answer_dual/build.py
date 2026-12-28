"""Use the shared Image C Verilator generator with two disjoint test pages."""
import os
import subprocess
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "codesign/event_sim"))
from sc64_joint import build


def fixture(path):
    source = build.source(path)
    if path.name != "tb_chip.sv":
        return source
    edit = build.tail.change
    fw = []
    for name in ("firmware_read.svh", "firmware_join.svh"):
        fw.append(subprocess.check_output(["git", "show",
            "c217c54ba:codesign/event_sim/sc64_joint/" + name], cwd=HERE, text=True))
    text = edit(source.decode(), "    task fburst(",
                "\n".join(fw) + "\n    task fburst(")
    text = edit(text, "25'h1000000 + fw_words",
                "25'h1000000 + (tb_dual_sd_page<<16) + fw_words")
    text = edit(text, "dst = staged ? 32'h02000000 :",
                "dst = staged ? 32'h02000000+(tb_dual_sd_page<<17) :")
    text = edit(text, "2: begin lat=40; pwd=0;  pgs=15; rls=0; pi_addr=32'h12000000; end",
                "2: begin lat=40; pwd=0; pgs=15; rls=0; pi_addr=32'h12000000+(tb_dual_pi_page<<17); end")
    text = edit(text, "    task share_tests;",
                (HERE / "pins.svh").read_text() + "\n    task share_tests;")
    # Keep the donor pin and SPI tasks, but avoid compiling unrelated
    # firmware, package and save stress loops into this fixture.
    init = text.index("    initial begin\n        void'($value$plusargs(\"PAGES=")
    return (text[:init] + """
    initial begin
        #300000;
        card.gap=10;
        card.lat=10000;
        rset(6,0); rset(16,3); n64_reset=1; #5000; unlock();
        tb_dual_suite();
        $finish;
    end
endmodule
""").encode()



if __name__ == "__main__":
    os.environ.pop("SC64_FW_READ", None)
    if sys.argv[1:] == ["--filter"]:
        build.tail.source = fixture
        build.tail.filter_inputs()
    else:
        build.tail.HERE = HERE
        build.tail.main()
