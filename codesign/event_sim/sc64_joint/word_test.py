"""Check a 512-word local RAM implementation using only fabricated data and programs."""
import argparse
import json
from pathlib import Path
import subprocess

from .capacity import modify
from .ledger import check
from .replay_score import records


SEPARATE = ("word-adjacent-decode", "word-bytes-decode",
            "word-pending-decode", "word-pending-decode-short",
            "word-pair-decode", "word-pair-decode-short")


def wrapper(body,name):
    mem=body.split("// CPU memory")[1].split("// Bus controller")[0].split("    initial begin")[0]
    bus=body.split("// Bus controller")[1]
    ack=next(x for x in bus.splitlines() if "dbus_ack <=" in x)
    store=bus[bus.index("        if (dbus_cycle && dbus_write) begin"):bus.index("                2'b11: begin")]
    return f"""
module {name}(input logic clk,ibus_cycle,dbus_cycle,dbus_write,
       input logic [31:0] ibus_addr,dbus_addr,dbus_wdata,
       input logic [3:0] dbus_wmask,
       output logic ibus_ack,dbus_ack,output wire [31:0] ibus_rdata,dbus_rdata);
{mem}
    always_ff @(posedge clk) begin
{ack}
{store}
                default: ;
            endcase
        end
    end
    assign dbus_rdata = dbus_addr[31:30]==2'b10 ? ram_output : 32'd0;
endmodule
"""


def source(fpga,option,bench_file="word_ram_tb.sv"):
    rtl=fpga/"rtl-e"
    path=rtl/"n64/n64_cic.sv"
    reference=path.read_text()
    target=modify(path.name,reference,option)
    pair = option.startswith("word-pair-")
    check(reference!=target and reference.count("$readmemh")==1 and target.count("$readmemh")==int(not pair),
          "expected a RAM-only change")
    core=reference.split("// SERV RISC-V CPU")[1].split("// CPU memory")[0]
    parts=[p.read_text() for p in sorted((rtl/"serv").glob("*.v"))]
    parts.extend((wrapper(reference,"original_ram"),wrapper(target,"candidate_ram")))
    bench=Path(__file__).with_name(bench_file).read_text()
    if option in SEPARATE:
        parts.append("`define CHECK_OTHER_WORD")
    if pair:
        from .word_pair import fixture, model
        parts.append(model())
        bench = fixture(bench)
        parts.append("`define CHECK_DIRECT_PAIR")
    if option == "word-bytes-decode" or pair:
        parts.append("`define CHECK_REQUEST_WRITE")
    if option.startswith("word-pending-"):
        parts.append("`define CHECK_PENDING")
    parts.append(bench.replace("// LOCAL_CORE",core))
    check(not any("$readmem" in x for x in parts),"fixture must use only generated words")
    return "\n".join(parts)


def run(fpga,build,option):
    command="export TMPDIR=$PWD; iverilog -g2012 -s tb_ram -o word_test /dev/stdin && vvp word_test"
    process=subprocess.run(["fleet-ssh","-C",str(build),"mac.local",command],
                           input=source(fpga,option),text=True,stdout=subprocess.PIPE)
    text=process.stdout
    check(not process.returncode and text.splitlines().count("WORD_OK")==1,text[-1100:])
    metrics,=records(text,"RAM","addresses masks stores reads fetches sw sh sb lw cycles reboots".split())
    check(metrics["stores"]==512*16 and metrics["reads"]==metrics["stores"] and
          all(metrics[k]==n for k,n in dict(sw=32,sh=64,sb=128,lw=224,reboots=1).items()),
          "missing test cases")
    if option in SEPARATE:
        probe, = records(text, "SEPARATE", ["other_word_reads"])
        edges = 2 if option == "word-bytes-decode" or option.startswith("word-pair-") else 1
        total = metrics["stores"] + sum(metrics[x] for x in ("sw", "sh", "sb"))
        check(probe["other_word_reads"] == edges * total, "unused read port not exercised")
        metrics.update(probe)
    return dict(metrics=metrics,option=option)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fpga",type=Path)
    cli.add_argument("build",type=Path)
    cli.add_argument("--option",default="word-decode")
    args=cli.parse_args()
    print(json.dumps(run(args.fpga,args.build,args.option),indent=2))
