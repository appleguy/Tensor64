"""Compare the original PI decode and split reservation across the full high word."""
import argparse
import json
from pathlib import Path
import subprocess

from .capacity import modify
from .ledger import check
from .replay_score import records


def module(text,name):
    body=text.split("// Address decoding")[1].split("// Mem bus read FIFO controller")[0]
    body=body.replace("const bit","localparam").replace("n64_scb.","").replace("reg_bus.","")
    body=body.replace("logic fast_new;","")
    return f"""
module {name}(input clk,reset,pi_reset,end_op,aleh_op,
      input [15:0] n64_pi_dq_in,input [11:0] cfg,output [41:0] answer);
    localparam [1:0] PORT_NONE=0,PORT_MEM=1,PORT_REG=2;
    logic [1:0] read_port,write_port;
    logic pi_sdram_active,pi_flash_active,dd_select,flashram_select,cfg_select;
    wire bootloader_enabled,rom_shadow_enabled,rom_extended_enabled,cfg_unlock;
    wire dd_enabled,ddipl_enabled,flashram_enabled,flashram_read_mode;
    wire rom_write_enabled,sram_banked,sram_enabled,fast_new;
    assign {{fast_new,sram_enabled,sram_banked,rom_write_enabled,flashram_read_mode,
             flashram_enabled,ddipl_enabled,dd_enabled,cfg_unlock,rom_extended_enabled,
             rom_shadow_enabled,bootloader_enabled}}=cfg;
{body}
    assign answer={{read_port,write_port,mem_offset,sram_selected,dd_select,flashram_select,
                   cfg_select,pi_sdram_active,pi_flash_active}};
endmodule
"""


def run(fpga,build):
    path=fpga/"rtl-e/n64/n64_pi.sv"
    original=path.read_text()
    new=modify(path.name,original,"word-window-decode")
    check(new==modify(path.name,original,"stage-window-decode"),"PI transforms differ")
    stream=module(original,"before_pi")+module(new,"after_pi")
    stream+=Path(__file__).with_name("pi_window_tb.sv").read_text()
    cmd="export TMPDIR=$PWD; iverilog -g2012 -s tb_windows -o pi_window_test /dev/stdin && vvp pi_window_test"
    r=subprocess.run(["fleet-ssh","-C",str(build),"mac.local",cmd],input=stream,text=True,stdout=subprocess.PIPE)
    check(r.returncode==0 and r.stdout.splitlines().count("WINDOW_OK")==1,r.stdout[-500:])
    m,=records(r.stdout,"WINDOW","addresses enables comparisons sticky asserted".split())
    check(m["comparisons"]==65536*16 and m["asserted"]==8*(30+2+224+2) and m["sticky"]>0,
          "missing PI test combinations")
    return dict(metrics=m)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fpga",type=Path)
    p.add_argument("build",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.fpga,args.build),indent=2))
