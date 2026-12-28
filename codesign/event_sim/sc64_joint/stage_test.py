"""Drive staging arbitration directly, including conflicts excluded by normal firmware."""
import argparse
import json
from pathlib import Path
import subprocess

def check(ok,description):
    if not ok:
        raise ValueError(description)


def source(fpga,option):
    from .capacity import modify
    path=fpga/"rtl-e/mcu/mcu_top.sv"
    body=modify(path.name,path.read_text(),option)
    section=body.split("// Mem bus controller")[1].split("// Register list")[0]
    check(section.count("mem_buffer[")==2 and "stage_raddr" in section,"wrong staging profile")
    test=Path(__file__).with_name("stage_tb.sv").read_text()
    return test.replace("// MCU_CONTROLLER",section.replace("mem_bus.","bus_"))


def run(fpga,build,option):
    from .replay_score import records
    command="export TMPDIR=$PWD; iverilog -g2012 -s tb_stage -o stage_test /dev/stdin && vvp stage_test"
    process=subprocess.run(["fleet-ssh","-C",str(build),"mac.local",command],
                           input=source(fpga,option),text=True,stdout=subprocess.PIPE)
    text=process.stdout
    check(not process.returncode and text.splitlines().count("STAGE_OK")==1,text[-900:])
    key="starts stops resets tx rx scans read_retries saved_returns deferred duplicates waits puts"
    result,=records(text,"STAGE",key.split())
    check(result["deferred"]==result["puts"]>0 and all(result.values()),"missing scenario")
    return dict(metrics=result,profile=option)


def compare_logs(root,option,pair=False):
    """Only the Verilator footer contains host-dependent or source line data."""
    metrics={}
    for scenario in ("recovery","readback","cancel","both64"):
        def lines(case):
            log=(root/case/(scenario+".log")).read_text()
            first,sep,last=log.partition("\n- /")
            check(sep and "Verilog $finish" in last and "FAIL" not in first and
                  "Error" not in first,"incomplete "+scenario)
            return first.splitlines()
        origin=lines("dq-only-short" if option.endswith("-short") else "full-mcu")
        now=lines(option)
        if pair:
            from .word_pair import reference_lines
            origin = reference_lines(origin)
            metrics["control_init_warnings"] = metrics.get("control_init_warnings", 0) + 1
        check(origin==now,"control mismatch: "+scenario)
        metrics["equal_"+scenario+"_lines"]=len(now)
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fpga",type=Path)
    p.add_argument("build",type=Path)
    p.add_argument("--option",default="stage-decode")
    p.add_argument("--compare",action="store_true")
    p.add_argument("--pair", action="store_true", help="Check reference-only memory-file warning")
    args=p.parse_args()
    value=(dict(metrics=compare_logs(args.build.parent,args.build.name,args.pair)) if args.compare
           else run(args.fpga,args.build,args.option))
    print(json.dumps(value,indent=2))
