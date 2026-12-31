#!/usr/bin/env python3
"""Run on flux after build_fixed.py and export_fixed.py: runs check_fixed on the
four golden prompts, writes BIG_DIR/check_fixed.log and prints it with the
replies decoded."""
import json
import os
import subprocess
import sys

from transformers import AutoTokenizer

MODEL_DIR = ("/mnt/d/t64/hf/hub/models--DALabCommunity--Haidass-2.0-146M-Instruct/"
             "snapshots/860af548450cdbc4d5d7f90325a86b1dad95f53b")


def main():
    big = sys.argv[1] if len(sys.argv) > 1 else "/mnt/d/t64/haidass-n64-20261230"
    with open(os.path.join(big, "golden.json")) as f:
        golden = json.load(f)["prompts"]
    prompts = os.path.join(big, "prompts.txt")
    with open(prompts, "w") as f:
        for p in golden:
            f.write(" ".join(map(str, p["prompt_ids"])) + "\n")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    proc = subprocess.Popen([os.path.join(big, "build/check_fixed"), os.path.join(big, "haidass-f32.bin"),
                             os.path.join(big, "haidass-fixed.bin"), prompts],
                            stdout=subprocess.PIPE, text=True)
    with open(os.path.join(big, "check_fixed.log"), "w") as log:
        for line in proc.stdout:
            parts = line.split()
            if parts[0] == "REPLY":
                ids = [int(x) for x in parts[3:]]
                same = ids == golden[int(parts[2])]["generated_ids"]
                line = (f"REPLY {parts[1]} {parts[2]} same_as_golden={same} "
                        f"{tok.decode(ids, skip_special_tokens=True)!r}\n")
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
    return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
