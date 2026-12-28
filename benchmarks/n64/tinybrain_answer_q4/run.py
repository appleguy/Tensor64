"""Offline stock answer build with the native whole-band Q4 prompt traversal."""
import argparse
import importlib.util
from pathlib import Path
import subprocess

N64 = Path(__file__).resolve().parents[1]
STOCK_REF = "fc5852975257ec97d375715e6c7967afa9101bbb"
PAIR_REF = "b109640877b2a827c7ad4a69c5c313a54a051048"
MAC = "/Volumes/NVM/T64-build/tinybrain-answer-q4-20261228"
PAIR = "tinybrain_q4_pair/"
NATIVE = PAIR + "spacing/bands/native/"


def blob(ref, name):
    return subprocess.check_output(
        ["git", "show", f"{ref}:benchmarks/n64/{name}"], cwd=N64, text=True
    )


def check_inputs(ref, paths):
    for path in paths:
        if (N64 / path).read_text() != blob(ref, path):
            raise ValueError(f"pinned donor drift: {path}")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, N64 / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure():
    check_inputs(STOCK_REF, ["tinybrain_answer/" + p for p in
                             ("run.py", "answer.c", "Makefile")])
    check_inputs(PAIR_REF, [PAIR + "q4_pair.h", PAIR + "spacing/order.h",
                            NATIVE + "transform.py", NATIVE + "whole.h"])
    stock = load_module("stock_answer", "tinybrain_answer/run.py")
    pair = load_module("whole_band", NATIVE + "transform.py")
    stock_source = stock.source

    def source(path):
        code = stock_source(path)
        if path == stock.UNITS["tinybrain.o"]:
            return pair.transform(code)
        if path == stock.UNITS["answer.o"]:
            return (code.replace('"TBA,', '"TBAQ,').replace("tbans28", "tbaq28")
                    .replace('"tinybrain_answer"', '"tinybrain_answer_q4"'))
        return code

    stock.MAC = MAC
    stock.source = source
    return stock, stock_source


def host(stock, stock_source, evidence):
    driver = blob(PAIR_REF, NATIVE + "test.c")
    core = stock.UNITS["tinybrain.o"]
    logs = []
    for opt, source in enumerate((stock_source, stock.source)):
        code = (f"#define TB_V8\n#define TEST_OPT {opt}\n"
                "void test_whole(int,int,int);\n#define TB_Q4_PAIR_OBSERVE test_whole\n"
                + source(core) + driver)
        binary = evidence / f"q4-stock-host-{opt}"
        try:
            subprocess.run(["clang", "-O2", "-std=c11", "-ffp-contract=off", "-fno-fast-math",
                            "-ffunction-sections", "-fdata-sections", "-Wl,-dead_strip",
                            "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                            "-x", "c", "-", "-lm", "-o", str(binary)],
                           input=code, text=True, check=True)
            logs.append(subprocess.check_output([binary], text=True))
        finally:
            binary.unlink(missing_ok=True)
    if logs[0] != logs[1] or not logs[1].endswith("Q4NATIVE,END,ok=1\n"):
        raise ValueError("stock path trace or arithmetic differs")
    print(logs[1], end="")


def ares(stock):
    script = blob(stock.CORE_REF, "v6_k3_stripe/ares.sh")
    script = (script.replace("/Volumes/NVM/T64-build/v6-k3-stripe-20261228", MAC)
              .replace("v6_k3_stripe", "tinybrain_answer")
              .replace("V6KV,END,mode=fallback,cases=12,errors=0,restored=1",
                       "TBAQ,END,mode=unsupported,reason=mount,generated=0,positions=23")
              .replace("V6KV", "TBAQ")
              .replace("not in tail:", "not in tail or b'restored=1,ok=1' not in tail:"))
    subprocess.run(["bash", "-ec", script], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "host", "ares"))
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    stock, stock_source = configure()
    if args.action == "build":
        stock.build()
    elif args.action == "ares":
        ares(stock)
    elif args.evidence:
        host(stock, stock_source, args.evidence)
    else:
        parser.error("host requires --evidence")


if __name__ == "__main__":
    main()
